#define SD_CUDA_VENDOR_HIP 1
#include "convrot_kernel.h"
#include "core/ggml_compat.h"
#include "core/vae_tile.h"
#include "hip_wmma.cuh"

#include <algorithm>
#include <cstring>
#include <unordered_map>

namespace sd_hip {
    namespace wmma::bias {
        // The first tile tells us which resident parameters actually use WMMA.
        // Restrict reuse to the same backend stream within a single tiled call.
        struct Cache final : sd::VAETileCache {
            struct Entry {
                const void* source = nullptr;
                Block* packed      = nullptr;
                bool ready         = false;
            };

            ggml_backend_t backend;
            CUDAStream stream;
            bool bound = false;
            std::unordered_map<const ggml_tensor*, Entry> entries;
            static thread_local Cache* active;

            ~Cache() override { active = nullptr; }

            void bind(void* base) override {
                bound   = true;
                auto* w = static_cast<Block*>(base);
                for (auto& item : entries) {
                    if (!item.second.source)
                        continue;
                    item.second.packed = w;
                    w += ggml_nbytes(item.first) / sizeof(Block);
                }
            }

            bool lookup(const ggml_tensor* weight, Block*& target) {
                auto it = entries.find(weight);
                if (it == entries.end())
                    return false;
                auto& entry = it->second;
                if (!bound && !entry.source) {
                    if (weight->buffer && ggml_backend_buffer_get_type(weight->buffer) == ggml_backend_get_default_buffer_type(backend)) {
                        entry.source = weight->data;
                        bytes += ggml_nbytes(weight);
                    }
                    return false;
                }
                if (!entry.packed || entry.source != weight->data)
                    return false;
                target = entry.packed;
                if (entry.ready)
                    return true;
                entry.ready = true;
                return false;
            }
        };
        thread_local Cache* Cache::active = nullptr;
    }

    std::unique_ptr<sd::VAETileCache> tile_cache(ggml_backend_t backend, ggml_context* params) {
        using namespace wmma::bias;
        ggml_ext_gpu_context context;
        if (!params || Cache::active || !cuda_context(backend, &context))
            return {};
        auto cache     = std::make_unique<Cache>();
        cache->backend = backend;
        cache->stream  = static_cast<CUDAStream>(context.stream);
        for (auto* w = ggml_get_first_tensor(params); w; w = ggml_get_next_tensor(params, w)) {
            if (!w->view_src && w->op == GGML_OP_NONE && wmma::weight_type(w->type) && ggml_is_matrix(w))
                cache->entries.try_emplace(w);
        }
        Cache::active = cache.get();
        return cache;
    }

    namespace wmma::bias {
        constexpr int waves            = 2;
        constexpr int threads_per_tile = waves * wave32::lanes;
        constexpr int tile_cols        = waves * fragments * fragment;
        constexpr int glu_cols         = tile_cols / 2;
        constexpr int wide_threshold   = 4096;
        constexpr int rms_max_threads  = 1024;
        constexpr int rms_max_width    = rms_max_threads * projection_vector;
        static_assert(rms_max_threads / wave32::lanes <= wave32::lanes);

        struct BiasNodes {
            enum { Input,
                   Bias,
                   Glu,
                   Down,
                   DownBias,
                   Count };
            static constexpr int projection      = Bias + 1;
            static constexpr int with_residual   = projection + 1;
            static constexpr int geglu_residual  = Count + 1;
            static constexpr int norm_prefix     = 2;
            static constexpr int residual_suffix = 2;
        };

        static __device__ float warp_sum(float x) {
#pragma unroll
            for (int i = wave32::lanes / 2; i > 0; i /= 2)
                x = __fadd_rn(x, cuda_shuffle_xor(x, i, wave32::lanes));
            return x;
        }

        // Reproduce ggml's vectorized four-element reduction and store the
        // normalized activations directly in the input layout used by WMMA.
        template <bool fp16>
        static __global__ void rms_pack(const float4* x, const float4* weight, Block* dst, int k, float eps) {
            __shared__ float partial[wave32::lanes];
            const int i = threadIdx.x, row = blockIdx.x;
            const int width = k / projection_vector;
            float4 v = {}, w = {};
            if (i < width) {
                v = x[row * width + i];
                w = weight[i];
            }
            float sum = __fmul_rn(v.y, v.y);
            sum       = __fmaf_rn(v.x, v.x, sum);
            sum       = __fmaf_rn(v.z, v.z, sum);
            sum       = __fmaf_rn(v.w, v.w, sum);
            sum       = warp_sum(sum);
            if (i % wave32::lanes == 0)
                partial[i / wave32::lanes] = sum;
            __syncthreads();
            sum = warp_sum(i % wave32::lanes < blockDim.x / wave32::lanes ? partial[i % wave32::lanes] : 0.f);
            if (i >= width)
                return;
            const float inv = rsqrtf(__fadd_rn(__fdiv_rn(sum, float(k)), eps));
            using Short4    = short __attribute__((ext_vector_type(projection_vector)));
            Short4 result;
#pragma unroll
            for (int j = 0; j < projection_vector; j++) {
                float t = __fmul_rn(__fmul_rn(inv, v[j]), w[j]);
                // A mixed-precision FMA would skip the FP32 rounding before conversion.
                asm("" : "+v"(t));
                result[j] = encode<fp16>(t);
            }
            reinterpret_cast<Short4*>(dst)[2 * panel(row, i * projection_vector, k) + i % 2] = result;
        }

        struct Epilogue {
            const Acc* bias;
            const Acc* scale;
            const Acc* residual;
            unsigned* peaks = nullptr;
            uint8_t* shifts = nullptr;
            bool keep_f32   = false;
        };

        enum class Output { Bias,
                            SwiGLU,
                            Residual,
                            ScaledResidual,
                            GEGLU,
                            Down };

        // Each wave can only see part of the gate. Align its packed blocks to the
        // largest exponent in the row before the down projection consumes them.
        static __global__ void rescale_rows(Block* hidden, const uint8_t* shifts, const unsigned* peaks, int n) {
            const int row  = blockIdx.x;
            const int peak = peaks[row];
            if (!peak)
                return;
            for (int i = threadIdx.x; i < n / block_elements; i += blockDim.x) {
                const int at    = panel(row, i * block_elements, n);
                const int shift = shifts[at];
                if (shift == peak)
                    continue;
                const float scale = ldexpf(1.f, shift - peak);
                using Half        = _Float16 __attribute__((ext_vector_type(block_elements)));
                const Acc values  = __builtin_convertvector(__builtin_bit_cast(Half, hidden[at]), Acc);
                hidden[at]        = __builtin_bit_cast(Block, __builtin_convertvector(values * scale, Half));
            }
        }

        template <bool fp16, Output output>
        static __global__ __launch_bounds__(threads_per_tile) void project(const Block* __restrict__ weights, const Block* __restrict__ input, void* dst, int m, int n, int k, int mask, Epilogue post) {
#ifdef SD_HIP_WMMA_16
            constexpr bool glu  = output == Output::SwiGLU || output == Output::GEGLU;
            constexpr int width = glu ? glu_cols : tile_cols;
            constexpr int group = glu ? 16 : 4;
            const int first     = blockIdx.y / group * group;
            const int height    = min(group, int(gridDim.y) - first);
            const int tile      = (blockIdx.y - first) * gridDim.x + blockIdx.x;
            const int tid = threadIdx.x, wave = tid / wave32::lanes;
            const int row0 = (first + tile % height) * panel_rows;
            const int col0 = tile / height * width + wave * (width / waves);
            if (row0 >= m)
                return;
            // Follow the library's staggered K traversal for wide and narrow projections.
            const int pos                  = (((glu || n > wide_threshold ? col0 : row0) / tile_cols) & mask) * stagger_steps;
            const auto* a                  = input + row0 * (k / block_elements) + tid % operand_lanes;
            const auto* b                  = weights + panel(col0, 0, k) + tid % operand_lanes;
            Acc sums[fragments][fragments] = {};
            product<fp16, true, glu>(a, b, k, pos, sums, n * (k / block_elements));
#pragma unroll
            for (int i = 0; i < fragments; i++) {
                const int row = row0 + i * fragment + tid % fragment;
                if (row >= m)
                    continue;
#pragma unroll
                for (int j = 0; j < width / (waves * fragment); j++) {
                    const int col = col0 + j * fragment + tid / fragment % blocks_per_row * block_elements;
                    const int at  = (row * n + col) / block_elements;
                    Acc sum       = sums[i][j];
                    // Explicit FP32 down projections bypass gfx11's usual output rounding.
                    if (output != Output::Down || !post.keep_f32)
                        sum = projection_result<fp16>(sum);
                    if constexpr (output == Output::Down) {
                        const int peak = post.peaks[row];
                        if (peak)
                            sum *= ldexpf(1.f, peak);
                    }
                    const Acc value = sum + post.bias[col / block_elements];
                    if constexpr (glu) {
                        const Acc up = projection_result<fp16>(sums[i][j + fragments / 2]) + post.bias[(n + col) / block_elements];
                        Block packed;
                        if constexpr (output == Output::GEGLU) {
                            Acc vals;
                            float peak = 0.f;
#pragma unroll
                            for (int t = 0; t < block_elements; ++t) {
                                vals[t] = __fmul_rn(value[t], sd_convrot::gelu_tanh(up[t]));
                                peak    = fmaxf(peak, fabsf(vals[t]));
                            }
                            const unsigned shift = geglu_shift(peak);
                            if (shift) {
                                vals *= ldexpf(1.f, -int(shift));
                                atomicMax(post.peaks + row, shift);
                            }
                            post.shifts[panel(row, col, n)] = shift;
#pragma unroll
                            for (int t = 0; t < block_elements; ++t)
                                packed[t] = encode<true>(vals[t]);
                        } else {
#pragma unroll
                            for (int t = 0; t < block_elements; t++)
                                packed[t] = gated<fp16, true>(value[t], up[t]);
                        }
                        static_cast<Block*>(dst)[panel(row, col, n)] = packed;
                    } else if constexpr (output == Output::Residual || output == Output::Down) {
                        static_cast<Acc*>(dst)[at] = value + post.residual[at];
                    } else if constexpr (output == Output::ScaledResidual) {
                        static_cast<Acc*>(dst)[at] = add_residual(value, post.scale[col / block_elements], post.residual[at]);
                    } else {
                        static_cast<Acc*>(dst)[at] = value;
                    }
                }
            }
#elif defined(__HIP_DEVICE_COMPILE__)
            __builtin_trap();
#endif
        }

        static bool row_vector(const ggml_tensor* t, int n) {
            return dense(t, GGML_TYPE_F32, sizeof(Acc)) && t->ne[0] == n && t->ne[1] == 1;
        }

        static bool projection(const ggml_tensor* p, const ggml_tensor* bias) {
            if (!wmma::projection(p) ||
                bias->op != GGML_OP_ADD || (bias->view_src && bias->view_src != p) || bias->src[0] != p || !row_vector(bias->src[1], p->ne[0]) ||
                !dense(bias, GGML_TYPE_F32, sizeof(Acc)) || !ggml_are_same_shape(p, bias))
                return false;
            const int m = p->ne[1], n = p->ne[0], k = p->src[0]->ne[0];
            if (n % tile_cols || k % stagger_depth)
                return false;
            // Legacy hipBLAS dispatch bounds, independent of the WMMA tile.
            constexpr int min_extent     = 1024;
            constexpr int max_rows       = 2560;
            constexpr int narrow_cols    = 3072;
            constexpr int wide_stride    = 1024;
            constexpr int max_wide_depth = 4096;
            if (m < min_extent || m > max_rows || n < min_extent || k < min_extent)
                return false;
            // hipBLAS changes its K traversal near the row/column crossover
            // and for deep or very wide products. Keep those on the native path.
            return n <= narrow_cols || (n > wide_threshold && n % wide_stride == 0 && n <= 16 * m && k <= max_wide_depth);
        }

        // Each K start is 128 elements apart. The two GLU halves must
        // wrap around to the same start for a wave to compute both together.
        static int phases(int k) {
            int count = 32;
            while (count * stagger_depth > k)
                count /= 2;
            return count;
        }

        static int match_residual(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void*) {
            auto* g = const_cast<ggml_cgraph*>(graph);
            if (first + BiasNodes::with_residual > ggml_graph_n_nodes(g))
                return 0;
            const auto* up   = ggml_graph_node(g, first);
            const auto* gate = ggml_graph_node(g, first + BiasNodes::Glu);
            const bool geglu = gate->op == GGML_OP_GLU;
            if (geglu) {
                const auto* add = ggml_graph_node(g, first + BiasNodes::Bias);
                if (first + BiasNodes::geglu_residual > ggml_graph_n_nodes(g) ||
                    !wmma::projection(up, true) || up->src[3] || up->src[0]->type != GGML_TYPE_F16 ||
                    add->op != GGML_OP_ADD || add->src[0] != up || add->view_src || !ggml_are_same_shape(up, add) ||
                    !row_vector(add->src[1], up->ne[0]) || gate->src[0] != add || gate->src[1] || gate->view_src ||
                    ggml_get_glu_op(gate) != GGML_GLU_OP_GEGLU || gate->op_params[1] != 1 || gate->ne[0] * 2 != up->ne[0] ||
                    up->src[0]->ne[0] < stagger_depth || up->src[0]->ne[0] % stagger_depth || up->ne[0] / pack_rows > max_grid_yz ||
                    gate->ne[0] % (tile_cols * phases(up->src[0]->ne[0])))
                    return 0;
                first += BiasNodes::Down;
            }
            const auto* mat  = ggml_graph_node(g, first);
            const auto* bias = ggml_graph_node(g, first + BiasNodes::Bias);
            const auto* dst  = ggml_graph_node(g, first + BiasNodes::projection);
            if (bias->op != GGML_OP_ADD || bias->src[0] != mat || bias->view_src || dst->op != GGML_OP_ADD ||
                dst->view_src || dst->data || (dst->src[0] != bias && dst->src[1] != bias) ||
                ggml_is_matrix(mat) || mat->src[3] || !wmma::projection(mat, true, geglu) ||
                (geglu && (mat->src[1] != gate || mat->src[0]->type != up->src[0]->type)))
                return 0;
            const auto* skip = dst->src[0] == bias ? dst->src[1] : dst->src[0];
            const auto m = ggml_nrows(mat), n = mat->ne[0], k = mat->src[0]->ne[0];
            // Short products do not amortize packing both operands.
            constexpr int min_rows = 1024;
            if (m < min_rows || n <= 0 || k <= 0 || n % tile_cols || k % stagger_depth ||
                n / pack_rows > max_grid_yz || (m + panel_rows - 1) / panel_rows * (panel_rows / pack_rows) > max_grid_yz)
                return 0;
            return skip != bias && row_vector(bias->src[1], n) && ggml_are_same_shape(mat, bias) &&
                           ggml_are_same_shape(mat, dst) && ggml_are_same_shape(mat, skip) &&
                           dense(skip, GGML_TYPE_F32, sizeof(Acc), true) && dense(dst, GGML_TYPE_F32, sizeof(Acc), true)
                       ? (geglu ? BiasNodes::geglu_residual : BiasNodes::with_residual)
                       : 0;
        }

        static int match(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void*) {
            auto* g         = const_cast<ggml_cgraph*>(graph);
            const int left  = ggml_graph_n_nodes(g) - first;
            const auto node = [&](int i) { return ggml_graph_node(g, first + i); };
            if (left < BiasNodes::projection)
                return 0;
            const auto* input = node(BiasNodes::Input);
            const auto* bias  = node(BiasNodes::Bias);
            if (!projection(input, bias))
                return 0;
            int i            = BiasNodes::projection;
            const auto* gate = left > BiasNodes::Glu ? node(BiasNodes::Glu) : nullptr;
            if (gate && gate->op == GGML_OP_GLU && gate->src[0] == bias) {
                if (left < BiasNodes::Count || !swiglu(gate, bias))
                    return 0;
                const auto* down = node(BiasNodes::Down);
                if (!projection(down, node(BiasNodes::DownBias)) || down->src[1] != gate ||
                    down->src[0]->type != input->src[0]->type || input->ne[0] <= wide_threshold ||
                    gate->ne[0] % (tile_cols * phases(input->src[0]->ne[0])))
                    return 0;
                i = BiasNodes::Count;
            }
            if (left >= i + BiasNodes::residual_suffix && node(i)->op == GGML_OP_MUL && node(i)->src[0] == node(i - 1) && !node(i)->view_src &&
                row_vector(node(i)->src[1], node(i)->ne[0]) && node(i + 1)->op == GGML_OP_ADD && !node(i + 1)->view_src &&
                node(i + 1)->src[1] == node(i) && dense(node(i + 1)->src[0], GGML_TYPE_F32, sizeof(Acc)) &&
                ggml_are_same_shape(node(i + 1)->src[0], node(i)) && dense(node(i + 1), GGML_TYPE_F32, sizeof(Acc)))
                i += BiasNodes::residual_suffix;
            return i;
        }

        static int match_norm(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void* user) {
            auto* g = const_cast<ggml_cgraph*>(graph);
            if (first + BiasNodes::norm_prefix + BiasNodes::Bias >= ggml_graph_n_nodes(g))
                return 0;
            const auto* norm = ggml_graph_node(g, first);
            const auto* mul  = ggml_graph_node(g, first + 1);
            if (norm->op != GGML_OP_RMS_NORM || !dense(norm->src[0], GGML_TYPE_F32, alignof(float4)) || norm->ne[0] > rms_max_width ||
                mul->op != GGML_OP_MUL || mul->src[0] != norm || !row_vector(mul->src[1], norm->ne[0]) ||
                ggml_graph_node(g, first + BiasNodes::norm_prefix)->src[1] != mul)
                return 0;
            const int fused = match(device, graph, first + BiasNodes::norm_prefix, user);
            return fused ? fused + BiasNodes::norm_prefix : 0;
        }

        static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int count, void**, size_t* bytes, void*) {
            if (nodes[0]->op == GGML_OP_RMS_NORM) {
                nodes += BiasNodes::norm_prefix;
                count -= BiasNodes::norm_prefix;
            }
            const auto* p = nodes[0];
            size_t temp   = panel_size(int(ggml_nrows(p)), p->src[0]->ne[0]) * sizeof(Block) + ggml_nbytes(p->src[0]);
            if (count >= BiasNodes::Count) {
                temp                = std::max(temp, ggml_nbytes(nodes[BiasNodes::Down]->src[0]));
                const size_t blocks = panel_size(int(ggml_nrows(p)), nodes[BiasNodes::Glu]->ne[0]);
                temp += blocks * sizeof(Block);
                if (count == BiasNodes::geglu_residual)
                    temp += blocks * sizeof(uint8_t) + ggml_nrows(p) * sizeof(unsigned);
            }
            *bytes = temp;
            return GGML_STATUS_SUCCESS;
        }

        template <bool fp16>
        static ggml_status run(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count) {
            ggml_ext_gpu_context context;
            if (!cuda_context(e->backend, &context) || (!e->workspace && !e->scratch))
                return GGML_STATUS_FAILED;
            size_t bytes;
            prepare(e->backend, nodes, count, nullptr, &bytes, nullptr);
            if ((e->scratch ? ggml_nbytes(e->scratch) : ggml_backend_buffer_get_size(e->workspace)) < bytes)
                return GGML_STATUS_FAILED;
            auto stream  = static_cast<CUDAStream>(context.stream);
            auto* hidden = static_cast<Block*>(e->scratch ? e->scratch->data : ggml_backend_buffer_get_base(e->workspace));
            auto* norm   = nodes[0]->op == GGML_OP_RMS_NORM ? nodes : nullptr;
            if (norm) {
                nodes += BiasNodes::norm_prefix;
                count -= BiasNodes::norm_prefix;
            }
            const int m = int(ggml_nrows(nodes[0])), k = nodes[0]->src[0]->ne[0];
            const bool glu = count >= BiasNodes::Count;
            auto* x        = hidden + (glu ? panel_size(m, nodes[BiasNodes::Glu]->ne[0]) : 0);
            auto* w        = x + panel_size(m, k);
            if (norm) {
                float eps;
                std::memcpy(&eps, norm[0]->op_params, sizeof(float));
                const int vectors         = k / projection_vector;
                constexpr int min_threads = 256;
                const int threads         = vectors <= min_threads ? min_threads : (vectors <= rms_max_threads / 2 ? rms_max_threads / 2 : rms_max_threads);
                rms_pack<fp16><<<m, threads, 0, stream>>>(static_cast<const float4*>(norm[0]->src[0]->data),
                                                          static_cast<const float4*>(norm[1]->src[1]->data), x, k, eps);
            } else
                pack_input<fp16>(stream, nodes[0]->src[1], x);
            if (cuda_last_error() != cuda_success)
                return GGML_STATUS_FAILED;
            auto weights = [&](const ggml_tensor* mat, Block*& target) {
                auto* cache = count == BiasNodes::with_residual || count == BiasNodes::geglu_residual ? nullptr : Cache::active;
                if (cache && cache->backend == e->backend && cache->stream == stream && cache->lookup(mat->src[0], target))
                    return true;
                return pack_weights(stream, mat, target);
            };
            if (!weights(nodes[0], w))
                return GGML_STATUS_FAILED;
            unsigned* peaks = nullptr;
            if (glu) {
                const int n = nodes[BiasNodes::Glu]->ne[0];
                Epilogue post{static_cast<const Acc*>(nodes[BiasNodes::Bias]->src[1]->data), nullptr, nullptr};
                const dim3 grid(n / glu_cols, (m + panel_rows - 1) / panel_rows);
                if (count == BiasNodes::geglu_residual) {
                    peaks       = reinterpret_cast<unsigned*>(reinterpret_cast<char*>(hidden) + bytes) - m;
                    post.peaks  = peaks;
                    post.shifts = reinterpret_cast<uint8_t*>(peaks) - panel_size(m, n);
                    if (hipMemsetAsync(peaks, 0, m * sizeof(unsigned), stream) != hipSuccess)
                        return GGML_STATUS_FAILED;
                    project<fp16, Output::GEGLU><<<grid, threads_per_tile, 0, stream>>>(w, x, hidden, m, n, k, phases(k) - 1, post);
                    rescale_rows<<<m, pack_threads, 0, stream>>>(hidden, post.shifts, peaks, n);
                } else {
                    project<fp16, Output::SwiGLU><<<grid, threads_per_tile, 0, stream>>>(w, x, hidden, m, n, k, phases(k) - 1, post);
                }
                if (cuda_last_error() != cuda_success || !weights(nodes[BiasNodes::Down], x))
                    return GGML_STATUS_FAILED;
                w = x;
                x = hidden;
                nodes += BiasNodes::Down;
                count -= BiasNodes::Down;
            }
            auto* dst   = nodes[count - 1];
            const int n = dst->ne[0], depth = nodes[0]->src[0]->ne[0];
            const dim3 grid(n / tile_cols, (m + panel_rows - 1) / panel_rows);
            Epilogue post{static_cast<const Acc*>(nodes[BiasNodes::Bias]->src[1]->data), nullptr, nullptr};
            if (count == BiasNodes::with_residual) {
                const auto* skip = dst->src[0] == nodes[BiasNodes::Bias] ? dst->src[1] : dst->src[0];
                post.residual    = static_cast<const Acc*>(skip->data);
                if (peaks) {
                    post.peaks    = peaks;
                    post.keep_f32 = ggml_prec_get_acc(nodes[0]) == GGML_PREC_F32;
                    project<fp16, Output::Down><<<grid, threads_per_tile, 0, stream>>>(w, x, dst->data, m, n, depth, phases(depth) - 1, post);
                } else {
                    project<fp16, Output::Residual><<<grid, threads_per_tile, 0, stream>>>(w, x, dst->data, m, n, depth, phases(depth) - 1, post);
                }
            } else if (count == BiasNodes::projection + BiasNodes::residual_suffix) {
                post.scale    = static_cast<const Acc*>(nodes[BiasNodes::projection]->src[1]->data);
                post.residual = static_cast<const Acc*>(dst->src[0]->data);
                project<fp16, Output::ScaledResidual><<<grid, threads_per_tile, 0, stream>>>(w, x, dst->data, m, n, depth, phases(depth) - 1, post);
            } else {
                project<fp16, Output::Bias><<<grid, threads_per_tile, 0, stream>>>(w, x, dst->data, m, n, depth, phases(depth) - 1, post);
            }
            return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, void*, void*) {
            const auto* mat = nodes[nodes[0]->op == GGML_OP_RMS_NORM ? BiasNodes::norm_prefix : 0];
            return mat->src[0]->type == GGML_TYPE_F16 ? run<true>(e, nodes, count) : run<false>(e, nodes, count);
        }
    }

    void wmma::register_bias(ggml_backend_dev_t device) {
        // A tile cache belongs to a single decode. Capturing its pointers would
        // let a replay access released storage on the next decode.
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.wmma_bias.hip.v1";
        desc.op                   = GGML_OP_MUL_MAT;
        desc.priority             = 300;
        desc.match                = bias::match;
        desc.prepare              = bias::prepare;
        desc.destroy              = [](void*, void*) {};
        desc.execute              = bias::execute;
        GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
        desc.name                = "sd.wmma_bias_residual.hip.v1";
        desc.match               = bias::match_residual;
        constexpr uint32_t flags = GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE | GGML_EXT_KERNEL_GRAPH_SCRATCH;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, flags));
        desc.name     = "sd.wmma_bias_rms.hip.v1";
        desc.op       = GGML_OP_RMS_NORM;
        desc.match    = bias::match_norm;
        desc.priority = 410;
        GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    }
}
