#define SD_CUDA_VENDOR_HIP 1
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
        static __device__ float warp_sum(float x) {
#pragma unroll
            for (int i = 16; i > 0; i /= 2)
                x = __fadd_rn(x, cuda_shuffle_xor(x, i, 32));
            return x;
        }

        // Reproduce ggml's vectorized four-element reduction and store the
        // normalized activations directly in the input layout used by WMMA.
        template <bool fp16>
        static __global__ void rms_pack(const float4* x, const float4* weight, Block* dst, int k, float eps) {
            __shared__ float partial[32];
            const int i = threadIdx.x, row = blockIdx.x;
            const int width = k / 4;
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
            if (i % 32 == 0)
                partial[i / 32] = sum;
            __syncthreads();
            sum = warp_sum(i % 32 < blockDim.x / 32 ? partial[i % 32] : 0.f);
            if (i >= width)
                return;
            const float inv = rsqrtf(__fadd_rn(__fdiv_rn(sum, float(k)), eps));
            using Short4    = short __attribute__((ext_vector_type(4)));
            Short4 result;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float t = __fmul_rn(__fmul_rn(inv, v[j]), w[j]);
                // A mixed-precision FMA would skip the FP32 rounding before conversion.
                asm(""
                    : "+v"(t));
                result[j] = encode<fp16>(t);
            }
            reinterpret_cast<Short4*>(dst)[2 * panel(row, i * 4, k) + i % 2] = result;
        }

        struct Epilogue {
            const Acc* bias;
            const Acc* scale;
            const Acc* residual;
        };

        template <bool fp16, bool glu, bool skip>
        static __global__ __launch_bounds__(64) void project(const Block* __restrict__ weights, const Block* __restrict__ input, void* dst, int m, int n, int k, int mask, Epilogue post) {
#if __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12)
            constexpr int width = glu ? 64 : 128;
            constexpr int group = glu ? 16 : 4;
            const int first     = blockIdx.y / group * group;
            const int height    = min(group, int(gridDim.y) - first);
            const int tile      = (blockIdx.y - first) * gridDim.x + blockIdx.x;
            const int tid = threadIdx.x, wave = tid / 32;
            const int row0 = (first + tile % height) * 64;
            const int col0 = tile / height * width + wave * (width / 2);
            if (row0 >= m)
                return;
            // Follow the library's staggered K traversal for wide and narrow projections.
            const int pos  = (((glu || n > 4096 ? col0 : row0) / 128) & mask) * 8;
            const auto* a  = input + row0 * (k / 8) + tid % 32;
            const auto* b  = weights + panel(col0, 0, k) + tid % 32;
            Acc sums[4][4] = {};
            product<fp16, true, glu>(a, b, k, pos, sums, n * (k / 8));
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int row = row0 + i * 16 + tid % 16;
                if (row >= m)
                    continue;
#pragma unroll
                for (int j = 0; j < width / 32; j++) {
                    const int col   = col0 + j * 16 + tid / 16 % 2 * 8;
                    const int at    = (row * n + col) / 8;
                    const Acc value = sums[i][j] + post.bias[col / 8];
                    if constexpr (glu) {
                        const Acc up = sums[i][j + 2] + post.bias[(n + col) / 8];
                        Block packed;
#pragma unroll
                        for (int t = 0; t < 8; t++)
                            packed[t] = gated<fp16, true>(value[t], up[t]);
                        static_cast<Block*>(dst)[panel(row, col, n)] = packed;
                    } else if constexpr (skip) {
                        static_cast<Acc*>(dst)[at] = add_residual(value, post.scale[col / 8], post.residual[at]);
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
            return dense(t, GGML_TYPE_F32, 32) && t->ne[0] == n && t->ne[1] == 1;
        }

        static bool projection(const ggml_tensor* p, const ggml_tensor* bias) {
            if (!wmma::projection(p) ||
                bias->op != GGML_OP_ADD || (bias->view_src && bias->view_src != p) || bias->src[0] != p || !row_vector(bias->src[1], p->ne[0]) ||
                !dense(bias, GGML_TYPE_F32, 32) || !ggml_are_same_shape(p, bias))
                return false;
            const int m = p->ne[1], n = p->ne[0], k = p->src[0]->ne[0];
            if (n % 128 || k % 128 || m < 1024 || m > 2560 || n < 1024 || k < 1024)
                return false;
            // hipBLAS changes its K traversal near the row/column crossover
            // and for deep or very wide products. Keep those on the native path.
            return n <= 3072 || (n > 4096 && n % 1024 == 0 && n <= 16 * m && k <= 4096);
        }

        // Each K start is 128 elements apart. The two SwiGLU halves must
        // wrap around to the same start for a wave to compute both together.
        static int phases(int k) {
            int count = 32;
            while (count * 128 > k)
                count /= 2;
            return count;
        }

        static int match(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void*) {
            auto* g         = const_cast<ggml_cgraph*>(graph);
            const int left  = ggml_graph_n_nodes(g) - first;
            const auto node = [&](int i) { return ggml_graph_node(g, first + i); };
            if (left < 2 || !projection(node(0), node(1)))
                return 0;
            int i = 2;
            if (left > 2 && node(2)->op == GGML_OP_GLU && node(2)->src[0] == node(1)) {
                const auto* gate = node(2);
                if (left < 5 || !swiglu(gate, node(1)) || !projection(node(3), node(4)) || node(3)->src[1] != gate ||
                    node(3)->src[0]->type != node(0)->src[0]->type || node(0)->ne[0] <= 4096 ||
                    gate->ne[0] % (128 * phases(node(0)->src[0]->ne[0])))
                    return 0;
                i = 5;
            }
            if (left >= i + 2 && node(i)->op == GGML_OP_MUL && node(i)->src[0] == node(i - 1) && !node(i)->view_src &&
                row_vector(node(i)->src[1], node(i)->ne[0]) && node(i + 1)->op == GGML_OP_ADD && !node(i + 1)->view_src &&
                node(i + 1)->src[1] == node(i) && dense(node(i + 1)->src[0], GGML_TYPE_F32, 32) &&
                ggml_are_same_shape(node(i + 1)->src[0], node(i)) && dense(node(i + 1), GGML_TYPE_F32, 32))
                i += 2;
            return i;
        }

        static int match_norm(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void* user) {
            auto* g = const_cast<ggml_cgraph*>(graph);
            if (first + 3 >= ggml_graph_n_nodes(g))
                return 0;
            const auto* norm = ggml_graph_node(g, first);
            const auto* mul  = ggml_graph_node(g, first + 1);
            if (norm->op != GGML_OP_RMS_NORM || !dense(norm->src[0], GGML_TYPE_F32, 16) || norm->ne[0] > 4096 ||
                mul->op != GGML_OP_MUL || mul->src[0] != norm || !row_vector(mul->src[1], norm->ne[0]) ||
                ggml_graph_node(g, first + 2)->src[1] != mul)
                return 0;
            const int fused = match(device, graph, first + 2, user);
            return fused ? fused + 2 : 0;
        }

        static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int count, void**, size_t* bytes, void*) {
            if (nodes[0]->op == GGML_OP_RMS_NORM) {
                nodes += 2;
                count -= 2;
            }
            const auto* p = nodes[0];
            size_t temp   = panel_size(p->ne[1], p->src[0]->ne[0]) * sizeof(Block) + ggml_nbytes(p->src[0]);
            if (count >= 5) {
                temp = std::max(temp, ggml_nbytes(nodes[3]->src[0]));
                temp += panel_size(p->ne[1], nodes[2]->ne[0]) * sizeof(Block);
            }
            *bytes = temp;
            return GGML_STATUS_SUCCESS;
        }

        template <bool fp16>
        static ggml_status run(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count) {
            ggml_ext_gpu_context context;
            if (!cuda_context(e->backend, &context) || !e->workspace)
                return GGML_STATUS_FAILED;
            size_t bytes;
            prepare(e->backend, nodes, count, nullptr, &bytes, nullptr);
            if (ggml_backend_buffer_get_size(e->workspace) < bytes)
                return GGML_STATUS_FAILED;
            auto stream  = static_cast<CUDAStream>(context.stream);
            auto* hidden = static_cast<Block*>(ggml_backend_buffer_get_base(e->workspace));
            auto* norm   = nodes[0]->op == GGML_OP_RMS_NORM ? nodes : nullptr;
            if (norm) {
                nodes += 2;
                count -= 2;
            }
            const int m = nodes[0]->ne[1], k = nodes[0]->src[0]->ne[0];
            const bool glu = count >= 5;
            auto* x        = hidden + (glu ? panel_size(m, nodes[2]->ne[0]) : 0);
            auto* w        = x + panel_size(m, k);
            if (norm) {
                float eps;
                std::memcpy(&eps, norm[0]->op_params, sizeof(float));
                const int threads = k <= 1024 ? 256 : (k <= 2048 ? 512 : 1024);
                rms_pack<fp16><<<m, threads, 0, stream>>>(static_cast<const float4*>(norm[0]->src[0]->data),
                                                          static_cast<const float4*>(norm[1]->src[1]->data), x, k, eps);
            } else
                pack_input<fp16>(stream, nodes[0]->src[1], x);
            if (cuda_last_error() != cuda_success)
                return GGML_STATUS_FAILED;
            auto weights = [&](const ggml_tensor* mat, Block*& target) {
                auto* cache = Cache::active;
                if (cache && cache->backend == e->backend && cache->stream == stream && cache->lookup(mat->src[0], target))
                    return true;
                return pack_weights(stream, mat, target);
            };
            if (!weights(nodes[0], w))
                return GGML_STATUS_FAILED;
            if (glu) {
                const int n = nodes[2]->ne[0];
                Epilogue post{static_cast<const Acc*>(nodes[1]->src[1]->data), nullptr, nullptr};
                project<fp16, true, false><<<dim3(n / 64, (m + 63) / 64), 64, 0, stream>>>(w, x, hidden, m, n, k, phases(k) - 1, post);
                if (cuda_last_error() != cuda_success || !weights(nodes[3], x))
                    return GGML_STATUS_FAILED;
                w = x;
                x = hidden;
                nodes += 3;
                count -= 3;
            }
            auto* dst   = nodes[count - 1];
            const int n = dst->ne[0], depth = nodes[0]->src[0]->ne[0];
            const dim3 grid(n / 128, (m + 63) / 64);
            Epilogue post{static_cast<const Acc*>(nodes[1]->src[1]->data), nullptr, nullptr};
            if (count == 4) {
                post.scale    = static_cast<const Acc*>(nodes[2]->src[1]->data);
                post.residual = static_cast<const Acc*>(dst->src[0]->data);
                project<fp16, false, true><<<grid, 64, 0, stream>>>(w, x, dst->data, m, n, depth, phases(depth) - 1, post);
            } else {
                project<fp16, false, false><<<grid, 64, 0, stream>>>(w, x, dst->data, m, n, depth, phases(depth) - 1, post);
            }
            return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, void*, void*) {
            const auto* mat = nodes[nodes[0]->op == GGML_OP_RMS_NORM ? 2 : 0];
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
        desc.name     = "sd.wmma_bias_rms.hip.v1";
        desc.op       = GGML_OP_RMS_NORM;
        desc.match    = bias::match_norm;
        desc.priority = 410;
        GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    }
}
