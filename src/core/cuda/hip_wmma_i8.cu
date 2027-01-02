#define SD_CUDA_VENDOR_HIP 1
#include "convrot_kernel.h"
#include "core/ggml_compat.h"
#include "core/indexed_modulation.h"
#include "hip_wmma_i8.cuh"
#include "int8_common.h"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>

namespace sd_hip {
    namespace wmma_i8 {
        using Pair = int __attribute__((ext_vector_type(2)));
        using Acc  = int __attribute__((ext_vector_type(wave32::outputs)));
        using F32  = float __attribute__((ext_vector_type(wave32::outputs)));

        constexpr int outputs         = wave32::outputs;
        constexpr int vectors_per_row = pack_depth / vector_bytes;
        constexpr int pack_threads    = tile * vectors_per_row;
        constexpr int waves_x         = block_cols / tile;
        constexpr int waves_y         = block_rows / tile;
        constexpr int threads         = waves_x * waves_y * wave32::lanes;
        constexpr int max_product     = INT8_MIN * INT8_MIN;
        static_assert(vector_bytes == fragment && pack_depth % vector_bytes == 0);
        static_assert(vectors_per_row % 2 == 0 && fragments % 2 == 0);

#if __has_builtin(__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12)
#define SD_HIP_WMMA_I8
        constexpr bool replicate = false;
#elif __has_builtin(__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32)
#define SD_HIP_WMMA_I8
        constexpr bool replicate = true;
#endif

        template <bool wide, bool weight, bool paired = false>
        static __global__ void pack(const Vec* src, Vec* dst, int m, int k) {
#ifdef SD_HIP_WMMA_I8
            __shared__ Vec data[tile][vectors_per_row + 1];
            const int t = threadIdx.x;
            int row     = blockIdx.y * tile + t / vectors_per_row;
            if constexpr (paired && wide)
                row = blockIdx.y / wave64::panels * tile + t / vectors_per_row + blockIdx.y % wave64::panels * (m / 2);
            else if constexpr (paired)
                row = blockIdx.y * (tile / 2) + t / vectors_per_row % (tile / 2) + t / (pack_threads / 2) * (m / 2);
            data[t / vectors_per_row][t % vectors_per_row] = row < m ? src[row * (k / vector_bytes) + blockIdx.x * vectors_per_row + t % vectors_per_row] : Vec{};
            __syncthreads();
            const int index = blockIdx.y * (tile / vector_bytes * k) + blockIdx.x * pack_threads + t;
            if constexpr (wide) {
                // Adjacent weight panels supply the two halves of a Wave64 output tile.
                static_assert(pack_threads == fragments * wave64::lanes && vectors_per_row == wave64::parts);
                constexpr int panels = weight ? wave64::panels : 1;
                const int base       = blockIdx.y / panels * panels * (tile / vector_bytes * k);
                const int offset     = (blockIdx.x * panels + blockIdx.y % panels) * pack_threads;
                const int r          = t / wave64::lanes * fragment + t % fragment;
                const int part       = wave64::quarter(t % wave64::lanes);
                Vec values;
#pragma unroll
                for (int i = 0; i < vectors_per_row; ++i)
                    values[i] = data[r][i][part];
                dst[base + offset + t] = values;
            } else if constexpr (replicate) {
                // gfx11 repeats a full K fragment in both half-waves. Interleave
                // weight rows so its even/odd accumulators hold contiguous columns.
                const int col = weight ? wave32::half_wave_index(t % fragment) : t % fragment;
                dst[index]    = data[t / fragment % fragments * fragment + col][t / tile];
            } else {
                const int r    = t / wave32::lanes % fragments * fragment + t % fragment;
                const int col  = t / (pack_threads / 2) * 2;
                const int half = t / fragment % 2 * 2;
                const Vec a = data[r][col], b = data[r][col + 1];
                dst[index] = Vec{a[half], a[half + 1], b[half], b[half + 1]};
            }
#elif defined(__HIP_DEVICE_COMPILE__)
            __builtin_trap();
#endif
        }

        template <Pass pass>
        static __global__ __launch_bounds__(threads) void project(const Vec* x, const Vec* w, const float* xs, const F32* ws, F32* dst, int m, int n, int k, Epilogue epilogue) {
#ifdef SD_HIP_WMMA_I8
            constexpr bool glu = is_swiglu<pass>;
            const int tid = threadIdx.x, lane = tid % wave32::lanes, wave = tid / wave32::lanes;
            const int2 origin = block_origin();
            const int row0    = origin.y + wave / waves_x * tile;
            const int col0    = origin.x + wave % waves_x * tile;
            if (row0 >= m)
                return;
            constexpr int step = replicate ? fragment : wave32::lanes;
            x += row0 * (k / vector_bytes) + lane % step;
            w += col0 * (k / vector_bytes) + lane % step;
            Acc sums[fragments][fragments] = {};
            Vec a[fragments], b[fragments];
#pragma unroll
            for (int i = 0; i < fragments; ++i) {
                a[i] = x[i * step];
                b[i] = w[i * step];
            }
#pragma nounroll
            for (int it = 0; it < k / step; it += 2) {
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    // Overlap the next panel with WMMA on the current one.
                    const int next = min(it + q + 1, k / step - 1);
                    __builtin_amdgcn_sched_barrier(0);
                    Vec u[fragments], v[fragments];
#pragma unroll
                    for (int i = 0; i < fragments; ++i) {
                        u[i] = a[i];
                        v[i] = b[i];
                        a[i] = x[next * fragments * step + i * step];
                        b[i] = w[next * fragments * step + i * step];
                    }
                    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                    for (int t = 0; t < step / fragment; ++t) {
#pragma unroll
                        for (int i = 0; i < fragments; ++i) {
#pragma unroll
                            for (int j = 0; j < fragments; ++j) {
#if __has_builtin(__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12)
                                const Pair activation = {u[i][2 * t], u[i][2 * t + 1]};
                                const Pair weight     = {v[j][2 * t], v[j][2 * t + 1]};
                                sums[i][j]            = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, weight, true, activation, sums[i][j], false);
#else
                                sums[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, v[j], true, u[i], sums[i][j], false);
#endif
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < fragments; ++i) {
                const int row = row0 + i * fragment + lane % fragment;
                if (row >= m)
                    continue;
                const int col = col0 / (glu ? 2 * outputs : outputs) + lane / fragment;
                store<pass>(sums[i], ws, dst, row, col, n, xs[row], epilogue);
            }
#elif defined(__HIP_DEVICE_COMPILE__)
            __builtin_trap();
#endif
        }

        static size_t packed_rows(int64_t rows) {
            return (rows + tile - 1) / tile * tile;
        }

        static bool fits_accumulator(const ggml_tensor* mat) {
            const auto m = ggml_nrows(mat), n = mat->ne[0], k = mat->src[0]->ne[0];
            return (packed_rows(m) + n) * k <= size_t(sd_convrot::padded_rows(m)) * n * sizeof(int32_t);
        }

        static bool describe(const ggml_tensor* mat, SDI8Operation& op, bool standalone = true) {
            if (!sd_ggml_i8_describe(mat, &op) || !op.packed || !op.weight_scale || op.codebook ||
                mat->view_src || mat->data || mat->buffer || !i8::aligned(op.input, sizeof(Vec)) || !i8::aligned(op.weight, sizeof(Vec)) ||
                !i8::aligned(op.weight_scale, sizeof(F32)) || !i8::aligned(op.bias, sizeof(F32)))
                return false;
            const auto k = op.k(), n = mat->ne[0], m = ggml_nrows(mat);
            return k % pack_depth == 0 && n % block_cols == 0 && k <= INT_MAX / max_product &&
                   k * n <= INT_MAX && packed_rows(m) * k <= INT_MAX && m * n <= INT_MAX &&
                   (!standalone || fits_accumulator(mat));
        }

        static __global__ void quantize_panels(const float* src, Vec* dst, float* scales, int rows, int k) {
            using namespace sd_convrot;
            extern __shared__ float values[];
            __shared__ float maxima[logical_warp];
            const int row = blockIdx.x, tid = threadIdx.x;
            const int lane = tid % logical_warp, warp = tid / logical_warp;
            const int base = row / tile * (tile / vector_bytes * k) + row % tile / fragment * wave64::lanes + row % fragment;
            if (row >= rows) {
                for (int i = tid; i < k / vector_bytes; i += blockDim.x)
                    dst[base + i / wave64::parts * pack_threads + i % wave64::parts * fragment] = Vec{};
                return;
            }
            float maximum = 0.f;
            for (int g = warp; g < k / rotation_group; g += blockDim.x / logical_warp) {
                float v[rotation_group / logical_warp];
#pragma unroll
                for (int j = 0; j < rotation_group / logical_warp; ++j)
                    v[j] = src[row * k + g * rotation_group + j * logical_warp + lane] * h256_scale;
                rotate_h256(v, lane);
#pragma unroll
                for (int j = 0; j < rotation_group / logical_warp; ++j) {
                    values[g * rotation_group + j * logical_warp + lane] = v[j];
                    maximum                                              = fmaxf(maximum, fabsf(v[j]));
                }
            }
            maximum = warp_reduce_max<logical_warp>(maximum);
            if (lane == 0)
                maxima[warp] = maximum;
            __syncthreads();
            // Round through shared memory as in ConvRot. Folding 1/(max/127)
            // into 127/max can change the nearest INT8 value.
            if (!warp) {
                maximum = warp_reduce_max<logical_warp>(lane < blockDim.x / logical_warp ? maxima[lane] : 0.f);
                if (!lane)
                    scales[row] = maxima[0] = maximum / 127.f;
            }
            __syncthreads();
            const float scale = maxima[0];
            const float inv   = scale == 0.f ? 0.f : 1.f / scale;
            using Bytes       = int8_t __attribute__((ext_vector_type(sizeof(int))));
            static_assert(vectors_per_row == wave64::parts && vector_bytes == wave64::parts * sizeof(Bytes));
            // Each lane consumes the same quarter of four consecutive K fragments.
            for (int i = tid; i < k / vector_bytes; i += blockDim.x) {
                const int part = wave64::quarter(i % wave64::parts * fragment);
                const int col  = i / wave64::parts;
                Vec packed;
#pragma unroll
                for (int j = 0; j < vectors_per_row; ++j) {
                    Bytes bytes;
#pragma unroll
                    for (int b = 0; b < int(sizeof(Bytes)); ++b) {
                        const float v = values[col * pack_depth + j * vector_bytes + part * sizeof(Bytes) + b];
                        bytes[b]      = max(-127, min(127, __float2int_rn(v * inv)));
                    }
                    packed[j] = __builtin_bit_cast(int, bytes);
                }
                dst[base + col * pack_threads + i % wave64::parts * fragment] = packed;
            }
        }

        // Both panels are graph inputs to every chunk. Their lifetime and residency
        // follow the graph, even when the scheduler recycles the source addresses.
        static ggml_ext_op_t panels_op() {
            static const ggml_ext_op_desc desc = {
                GGML_EXT_ABI_VERSION, "sd.wmma_i8.panels.hip.v1", sizeof(bool),
                [](ggml_tensor* const* src, int count, const void*, ggml_ext_tensor_desc* out) {
                    if (count != 1 || src[0]->type != GGML_TYPE_I8 || !ggml_is_matrix(src[0]) || !ggml_is_contiguous(src[0]) ||
                        src[0]->ne[0] % pack_depth || src[0]->ne[1] % block_cols)
                        return false;
                    *out = {GGML_TYPE_I8, {src[0]->ne[0], src[0]->ne[1], 1, 1}};
                    return true;
                }};
            static auto op = ggml_ext_register_op(&desc);
            return op;
        }

        struct FFN {
            int64_t shape[3];
            int32_t up_bias;
            int32_t down_bias;
        };

        static ggml_ext_op_t ffn_op() {
            static const ggml_ext_op_desc desc = {
                GGML_EXT_ABI_VERSION, "sd.wmma_i8.ffn.hip.v1", sizeof(FFN),
                [](ggml_tensor* const* src, int count, const void* attrs, ggml_ext_tensor_desc* out) {
                    const auto& p = *static_cast<const FFN*>(attrs);
                    if (count != 5 + p.up_bias + p.down_bias || src[0]->ne[0] != src[1]->ne[0] || src[1]->ne[1] != 2 * src[2]->ne[0])
                        return false;
                    *out = {GGML_TYPE_F32, {src[2]->ne[1], p.shape[0], p.shape[1], p.shape[2]}};
                    return true;
                }};
            static auto op = ggml_ext_register_op(&desc);
            return op;
        }

        static size_t ffn_scratch(int64_t rows, int64_t k, int64_t hidden) {
            const size_t intermediate = size_t(rows) * hidden * sizeof(float);
            return intermediate + std::max(packed_rows(rows) * k, packed_rows(rows) * hidden + rows * sizeof(float));
        }

        static int ffn_batch_rows(const ggml_tensor* dst) {
            const auto* up   = dst->src[1];
            const auto* down = dst->src[2];
            // Bound the transient hidden matrix by the larger of the output and
            // packed weights. Use whole row blocks except for the final batch.
            const size_t budget = std::max(ggml_nbytes(dst), ggml_nbytes(up) + ggml_nbytes(down));
            const size_t blocks = budget / ffn_scratch(block_rows, up->ne[0], down->ne[0]);
            return int(std::min<size_t>(ggml_nrows(dst), std::max<size_t>(1, blocks) * block_rows));
        }

        ggml_tensor* build_ffn(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* down, ggml_tensor*& previous) {
            auto* quant = down->src[1];
            auto* glu   = quant->src[0];
            auto* up    = glu->src[0];
            SDI8Operation a, b;
            int group;
            if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->src[1] || glu->op_params[1] || glu->view_src ||
                ((up->flags | glu->flags | quant->flags) & GGML_TENSOR_FLAG_OUTPUT) ||
                !sd_ggml_convrot_describe(quant, &group) || group != sd_convrot::rotation_group ||
                !describe(up, a) || !describe(down, b, false) || up->ne[0] != 2 * b.k() ||
                a.weight->op != GGML_OP_NONE || b.weight->op != GGML_OP_NONE || a.weight->view_src || b.weight->view_src)
                return down;
            // Keep standalone WMMA when it already fits. Moving the full hidden
            // matrix into plan scratch would extend its allocation across steps.
            if (fits_accumulator(down))
                return down;
            const int64_t m = ggml_nrows(up);
            const auto info = cuda_device_info(ggml_backend_get_device(backend));
            // The paired plan replaces the up projection accumulator and its
            // SwiGLU output. Charge both cached weights against that budget.
            const size_t budget = size_t(sd_convrot::padded_rows(m)) * up->ne[0] * sizeof(int32_t) + ggml_nbytes(glu);
            if (m != ggml_nrows(down) || info.device < 0 || size_t(b.k()) * sizeof(float) + sd_convrot::reduction_bytes > info.shared_memory ||
                std::max({m, up->ne[0], down->ne[0]}) > int64_t(max_grid_yz) * tile ||
                ffn_scratch(m, a.k(), b.k()) + ggml_nbytes(a.weight) + ggml_nbytes(b.weight) > budget)
                return down;
            auto panels = [&](ggml_tensor* weight, bool paired) {
                auto* cached = previous ? previous->src[paired ? 1 : 2] : nullptr;
                if (cached && cached->src[0] == weight)
                    return cached;
                return ggml_ext_op_create(ctx, panels_op(), &weight, 1, &paired);
            };
            const FFN p           = {{down->ne[1], down->ne[2], down->ne[3]}, a.bias != nullptr, b.bias != nullptr};
            ggml_tensor* inputs[] = {up->src[1], panels(up->src[0], true), panels(down->src[0], false),
                                     up->src[2], down->src[2], p.up_bias ? up->src[3] : down->src[3], down->src[3]};
            auto* result          = ggml_ext_op_create(ctx, ffn_op(), inputs, 5 + p.up_bias + p.down_bias, &p);
            if (!result || !ggml_backend_supports_op(backend, result))
                return down;
            previous = result;
            return result;
        }

        static bool supports_ffn(ggml_backend_dev_t device, const ggml_tensor* node, void*) {
            if (ggml_ext_op_get(node) == panels_op())
                return i8::aligned(node->src[0], sizeof(Vec)) && i8::aligned(node, sizeof(Vec));
            for (int i = 0; i < 3; ++i)
                if (!i8::aligned(node->src[i], sizeof(Vec)))
                    return false;
            for (int i = 3; node->src[i]; ++i)
                if (!i8::aligned(node->src[i], sizeof(F32)))
                    return false;
            return i8::aligned(node, sizeof(F32)) &&
                   size_t(node->src[2]->ne[0]) * sizeof(float) + sd_convrot::reduction_bytes <= cuda_device_info(device).shared_memory;
        }

        static int match_residual(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void*) {
            auto* g = const_cast<ggml_cgraph*>(graph);
            if (first + 2 >= ggml_graph_n_nodes(g))
                return 0;
            const auto* mat   = ggml_graph_node(g, first);
            const auto* next  = ggml_graph_node(g, first + 1);
            const bool scaled = next->op == GGML_OP_SCALE;
            if (scaled && (first + 3 >= ggml_graph_n_nodes(g) || next->src[0] != mat || next->op_params[1] ||
                           next->view_src || next->data || next->buffer || next->type != GGML_TYPE_F32 ||
                           !ggml_are_same_shape(next, mat) || !ggml_is_contiguous(next)))
                return 0;
            const auto* projected = scaled ? next : mat;
            const auto* mul       = ggml_graph_node(g, first + 1 + scaled);
            const auto* add       = ggml_graph_node(g, first + 2 + scaled);
            if (mul->op != GGML_OP_MUL || mul->src[0] != projected || add->op != GGML_OP_ADD || add->src[1] != mul ||
                mat->data || mul->data || mat->buffer || mul->buffer ||
                mat->view_src || mul->view_src || add->view_src || mul->type != GGML_TYPE_F32 ||
                !ggml_are_same_shape(mul, mat) || !ggml_is_contiguous(mul))
                return 0;
            const auto* scale = mul->src[1];
            const auto* skip  = add->src[0];
            if (scale == projected || skip == projected || scale == mat || skip == mul || skip == mat ||
                ggml_nelements(scale) != mat->ne[0] || scale->ne[0] != mat->ne[0] ||
                !ggml_are_same_shape(skip, mat) || !ggml_are_same_shape(add, mat))
                return 0;
            for (const auto* t : {scale, skip, add})
                if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !i8::aligned(t, sizeof(F32)))
                    return 0;
            if (add->data || add->buffer) {
                // A preallocated output can overwrite inputs still needed by later row batches.
                auto may_alias = [&](const ggml_tensor* t) {
                    return t->view_src || (t->buffer && t->buffer == add->buffer) || (t->data && !t->buffer);
                };
                if (!add->buffer || may_alias(scale) || may_alias(skip))
                    return 0;
                for (const auto* input : mat->src)
                    if (input && may_alias(input))
                        return 0;
            }
            if (ggml_ext_op_get(mat) == ffn_op()) {
                return !scaled && supports_ffn(device, mat, nullptr) ? 3 : 0;
            }
            SDI8Operation op;
            if (!describe(mat, op))
                return 0;
            if (scaled)
                return op.bias ? 0 : 4;
            return op.bias ? 3 : 0;
        }

        static Pass gated_residual(ggml_tensor* const* nodes, int count, Epilogue& post) {
            post.table = nodes[count - 2]->src[1]->data;
            post.skip  = nodes[count - 1]->src[0]->data;
            if (count == 4) {
                std::memcpy(&post.output_scale, nodes[1]->op_params, sizeof(post.output_scale));
                return Pass::ScaledResidual;
            }
            return post.bias ? Pass::BiasResidual : Pass::Residual;
        }

        static ggml_status prepare_ffn(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* workspace, void*) {
            const auto* dst = nodes[0];
            *workspace      = ggml_ext_op_get(dst) == panels_op() ? 0 : ffn_scratch(ffn_batch_rows(dst), dst->src[1]->ne[0], dst->src[2]->ne[0]);
            return GGML_STATUS_SUCCESS;
        }

        static ggml_status execute_ffn(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int count, void*, void*) {
            ggml_ext_gpu_context context;
            if (!cuda_context(execution->backend, &context))
                return GGML_STATUS_FAILED;
            const auto stream = static_cast<CUDAStream>(context.stream);
            auto* dst         = nodes[0];
            auto data         = [&](int i) { return dst->src[i]->data; };
            if (ggml_ext_op_get(dst) == panels_op()) {
                const bool paired = *static_cast<const bool*>(ggml_ext_op_attributes(dst));
                auto kernel       = paired ? pack<true, true, true> : pack<true, true>;
                const int k = dst->ne[0], n = dst->ne[1];
                kernel<<<dim3(k / pack_depth, n / tile), pack_threads, 0, stream>>>(static_cast<const Vec*>(data(0)), static_cast<Vec*>(dst->data), n, k);
                return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
            }
            FFN p;
            std::memcpy(&p, ggml_ext_op_attributes(dst), sizeof(p));
            const int m = ggml_nrows(dst), k = dst->src[1]->ne[0], hidden = dst->src[2]->ne[0], n = dst->ne[0];
            const int batch = ffn_batch_rows(dst);
            auto* h         = static_cast<float*>(ggml_backend_buffer_get_base(execution->workspace));
            auto* x         = reinterpret_cast<Vec*>(h + size_t(batch) * hidden);
            auto* scales    = reinterpret_cast<float*>(x + packed_rows(batch) * (hidden / vector_bytes));
            const auto* src = static_cast<const Vec*>(data(0));
            const auto* xs  = reinterpret_cast<const float*>(src + sd_convrot::padded_rows(m) * (k / vector_bytes));
            auto* output    = static_cast<float*>(nodes[count - 1]->data);
            Epilogue up{}, down{};
            up.bias          = p.up_bias ? data(5) : nullptr;
            down.bias        = p.down_bias ? data(5 + p.up_bias) : nullptr;
            const Pass pass  = count == 3 ? gated_residual(nodes, count, down) : p.down_bias ? Pass::DenseBias
                                                                                             : Pass::Dense;
            const auto* skip = static_cast<const float*>(down.skip);
            for (int row = 0; row < m; row += batch) {
                const int rows = std::min(batch, m - row);
                pack<true, false><<<dim3(k / pack_depth, packed_rows(rows) / tile), pack_threads, 0, stream>>>(
                    src + row * (k / vector_bytes), x, rows, k);
                if (cuda_last_error() != cuda_success ||
                    wave64::launch(stream, p.up_bias ? Pass::SwigluBias : Pass::Swiglu, x, static_cast<const Vec*>(data(1)), xs + row, data(3), h, rows, 2 * hidden, k, up) != GGML_STATUS_SUCCESS)
                    return GGML_STATUS_FAILED;
                quantize_panels<<<unsigned(packed_rows(rows)), sd_convrot::gelu_threads(hidden), hidden * sizeof(float), stream>>>(h, x, scales, rows, hidden);
                if (skip)
                    down.skip = skip + row * n;
                if (cuda_last_error() != cuda_success ||
                    wave64::launch(stream, pass, x, static_cast<const Vec*>(data(2)), scales, data(4), output + row * n, rows, n, hidden, down) != GGML_STATUS_SUCCESS)
                    return GGML_STATUS_FAILED;
            }
            return GGML_STATUS_SUCCESS;
        }

        static bool supports(ggml_backend_dev_t, const ggml_tensor* mat, void*) {
            SDI8Operation op;
            return describe(mat, op);
        }

        static int match(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void*) {
            auto* g = const_cast<ggml_cgraph*>(graph);
            if (first + 1 >= ggml_graph_n_nodes(g))
                return 0;
            const auto* mat = ggml_graph_node(g, first);
            const auto* dst = ggml_graph_node(g, first + 1);
            SDI8Operation op;
            if (dst->src[0] != mat || dst->view_src || !describe(mat, op))
                return 0;
            if (!dst->data && !dst->buffer && dst->op == GGML_OP_GLU && ggml_get_glu_op(dst) == GGML_GLU_OP_SWIGLU && !dst->src[1] &&
                !dst->op_params[1] && dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) && dst->ne[0] * 2 == mat->ne[0] &&
                first + 2 < ggml_graph_n_nodes(g) && ggml_graph_use_count(g, dst) == 1 && !(dst->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                int group;
                const auto* quant = ggml_graph_node(g, first + 2);
                if (quant->src[0] == dst && sd_ggml_convrot_describe(quant, &group) && group == sd_convrot::rotation_group &&
                    size_t(dst->ne[0]) * sizeof(float) + sd_convrot::reduction_bytes <= cuda_device_info(device).shared_memory)
                    return 2;
            }
            if (!op.bias && ggml_ext_op_get(dst) == sd_ggml_indexed_modulation_op(true) && dst->src[1] != mat && dst->src[2] != mat &&
                !sd_ggml_modulate_workspace_size(dst) && i8::aligned(dst, sizeof(F32)) &&
                i8::aligned(dst->src[1], sizeof(F32)) && i8::aligned(dst->src[2], sizeof(F32)) && i8::aligned(dst->src[3]) &&
                dst->src[1]->nb[1] % sizeof(F32) == 0) {
                if (dst->data) {
                    for (const auto* input : mat->src)
                        if (input && (input->view_src || (input->data && (!input->buffer || dst->buffer == input->buffer))))
                            return 0;
                }
                return 2;
            }
            return 0;
        }

        static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* workspace, void*) {
            const auto* mat = nodes[0];
            *workspace      = (packed_rows(ggml_nrows(mat)) + mat->ne[0]) * mat->src[0]->ne[0];
            return GGML_STATUS_SUCCESS;
        }

        template <bool wide>
        static ggml_status execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int count, void*, void*) {
            ggml_ext_gpu_context context;
            SDI8Operation op;
            if (!cuda_context(execution->backend, &context) || !sd_ggml_i8_describe(nodes[0], &op))
                return GGML_STATUS_FAILED;
            const auto stream = static_cast<CUDAStream>(context.stream);
            const int m = ggml_nrows(nodes[0]), n = nodes[0]->ne[0], k = op.k();
            auto* dst      = nodes[count - 1];
            const bool glu = count == 2 && dst->op == GGML_OP_GLU;
            auto* x        = static_cast<Vec*>(ggml_backend_buffer_get_base(execution->workspace));
            auto* w        = x + packed_rows(m) * (k / vector_bytes);
            const auto* xs = reinterpret_cast<const float*>(static_cast<const int8_t*>(op.input->data) + size_t(sd_convrot::padded_rows(m)) * k);
            const auto* ws = static_cast<const F32*>(op.weight_scale->data);
            pack<wide, false><<<dim3(k / pack_depth, packed_rows(m) / tile), pack_threads, 0, stream>>>(static_cast<const Vec*>(op.input->data), x, m, k);
            auto pack_w = glu ? pack<wide, true, true> : pack<wide, true>;
            pack_w<<<dim3(k / pack_depth, n / tile), pack_threads, 0, stream>>>(static_cast<const Vec*>(op.weight->data), w, n, k);
            if (cuda_last_error() != cuda_success)
                return GGML_STATUS_FAILED;
            Epilogue post{};
            Pass pass = op.bias ? Pass::DenseBias : Pass::Dense;
            post.bias = op.bias ? op.bias->data : nullptr;
            if (count >= 3) {
                pass = gated_residual(nodes, count, post);
            } else if (glu) {
                pass = op.bias ? Pass::SwigluBias : Pass::Swiglu;
            } else if (count == 2) {
                pass              = Pass::Residual;
                post.table        = dst->src[1]->data;
                post.stride_bytes = dst->src[1]->nb[1];
                post.skip         = dst->src[2]->data;
                post.ids          = static_cast<const int32_t*>(dst->src[3]->data);
            }
            if constexpr (wide) {
                return wave64::launch(stream, pass, x, w, xs, ws, dst->data, m, n, k, post);
            }
            auto kernel = pass == Pass::SwigluBias ? project<Pass::SwigluBias> : pass == Pass::DenseBias ? project<Pass::DenseBias>
                                                                             : pass == Pass::Swiglu      ? project<Pass::Swiglu>
                                                                             : pass == Pass::Residual    ? project<Pass::Residual>
                                                                                                         : project<Pass::Dense>;
            kernel<<<project_grid(m, n), threads, 0, stream>>>(x, w, xs, ws, static_cast<F32*>(dst->data), m, n, k, post);
            return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
    }

    void register_wmma_i8(ggml_backend_dev_t device) {
        using namespace wmma_i8;
        const auto info      = cuda_device_info(device);
        const auto* disabled = std::getenv("GGML_CUDA_DISABLE_FUSION");
        int previous;
        if ((disabled && std::atoi(disabled)) || info.device < 0 || info.warp_size != wave32::lanes ||
            hipGetDevice(&previous) != hipSuccess || hipSetDevice(info.device) != hipSuccess)
            return;
        hipFuncAttributes attributes{};
        const auto status   = hipFuncGetAttributes(&attributes, reinterpret_cast<const void*>(pack<false, false>));
        const bool wide     = wmma_i8::wave64::supported();
        const auto restored = hipSetDevice(previous);
        if (status != hipSuccess || restored != hipSuccess || !attributes.sharedSizeBytes || attributes.maxThreadsPerBlock < pack_threads)
            return;
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.wmma_i8.hip.v1";
        desc.op                   = GGML_OP_CUSTOM;
        desc.custom_op            = sd_ggml_i8_op();
        desc.priority             = 200;
        desc.supports             = supports;
        desc.prepare              = prepare;
        desc.execute              = wide ? execute<true> : execute<false>;
        desc.destroy              = [](void*, void*) {};
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        desc.name     = "sd.wmma_i8.epilogue.hip.v1";
        desc.priority = 250;
        desc.supports = nullptr;
        desc.match    = match;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        if (wide) {
            desc.name  = "sd.wmma_i8.bias_residual.hip.v1";
            desc.match = match_residual;
            GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
            desc.match     = nullptr;
            desc.supports  = supports_ffn;
            desc.prepare   = prepare_ffn;
            desc.execute   = execute_ffn;
            desc.name      = "sd.wmma_i8.panels.hip.v1";
            desc.custom_op = panels_op();
            GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
            desc.name      = "sd.wmma_i8.ffn.hip.v1";
            desc.custom_op = ffn_op();
            desc.match     = match_residual;
            GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        }
    }
}
