#define SD_CUDA_VENDOR_HIP 1
#include "convrot_layout.h"
#include "core/ggml_compat.h"
#include "core/indexed_modulation.h"
#include "hip_wmma_wave32.cuh"
#include "int8_common.h"

#include <climits>
#include <cstdlib>

namespace sd_hip {
    namespace wmma_i8 {
        using Pair = int __attribute__((ext_vector_type(2)));
        using Vec  = int __attribute__((ext_vector_type(4)));
        using Acc  = int __attribute__((ext_vector_type(wave32::outputs)));
        using F32  = float __attribute__((ext_vector_type(wave32::outputs)));

        constexpr int fragment        = wave32::tile;
        constexpr int outputs         = wave32::outputs;
        constexpr int vector_bytes    = sizeof(Vec);
        constexpr int fragments       = 4;
        constexpr int tile            = fragments * fragment;
        constexpr int pack_depth      = 64;
        constexpr int vectors_per_row = pack_depth / vector_bytes;
        constexpr int pack_threads    = tile * vectors_per_row;
        constexpr int waves_x         = 2;
        constexpr int waves_y         = 2;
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

        enum class Pass { Dense,
                          Swiglu,
                          Residual };

        struct Residual {
            const F32* table;
            const F32* skip;
            const int32_t* ids;
            size_t stride;
        };

        // SwiGLU pairs 32 gate columns with their corresponding up columns.
        template <bool weight, bool paired = false>
        static __global__ void pack(const Vec* src, Vec* dst, int m, int k) {
#ifdef SD_HIP_WMMA_I8
            __shared__ Vec data[tile][vectors_per_row + 1];
            const int t = threadIdx.x;
            int row     = blockIdx.y * tile + t / vectors_per_row;
            if constexpr (paired)
                row = blockIdx.y * (tile / 2) + t / vectors_per_row % (tile / 2) + t / (pack_threads / 2) * (m / 2);
            data[t / vectors_per_row][t % vectors_per_row] = row < m ? src[row * (k / vector_bytes) + blockIdx.x * vectors_per_row + t % vectors_per_row] : Vec{};
            __syncthreads();
            const int index = blockIdx.y * (tile / vector_bytes * k) + blockIdx.x * pack_threads + t;
            if constexpr (replicate) {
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
        static __global__ __launch_bounds__(threads) void project(const Vec* x, const Vec* w, const float* xs, const F32* ws, F32* dst, int m, int n, int k, Residual residual) {
#ifdef SD_HIP_WMMA_I8
            constexpr bool glu  = pass == Pass::Swiglu;
            constexpr int group = 8;
            const int tid = threadIdx.x, lane = tid % wave32::lanes, wave = tid / wave32::lanes;
            const int first  = blockIdx.y / group * group;
            const int height = min(group, int(gridDim.y) - first);
            const int index  = (blockIdx.y - first) * gridDim.x + blockIdx.x;
            const int row0   = ((first + index % height) * waves_y + wave / waves_x) * tile;
            const int col0   = (index / height * waves_x + wave % waves_x) * tile;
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
                const float scale = xs[row];
#pragma unroll
                for (int j = 0; j < (glu ? fragments / 2 : fragments); ++j) {
                    const int col = col0 / (glu ? 2 * outputs : outputs) + j * (fragment / outputs) + lane / fragment;
                    const int at  = row * (n / (glu ? 2 * outputs : outputs)) + col;
                    F32 value     = __builtin_convertvector(sums[i][j], F32) * scale * ws[col];
                    if constexpr (glu) {
                        F32 up = __builtin_convertvector(sums[i][j + fragments / 2], F32) * scale * ws[col + n / (2 * outputs)];
#pragma unroll
                        for (int t = 0; t < outputs; ++t)
                            value[t] = (value[t] / (1.f + expf(-value[t]))) * up[t];
                    } else if constexpr (pass == Pass::Residual) {
                        F32 gate = residual.table[residual.ids[row] * residual.stride + col];
                        F32 skip = residual.skip[at];
#pragma unroll
                        for (int t = 0; t < outputs; ++t)
                            value[t] = __fadd_rn(skip[t], __fmul_rn(value[t], gate[t]));
                    }
                    dst[at] = value;
                }
            }
#elif defined(__HIP_DEVICE_COMPILE__)
            __builtin_trap();
#endif
        }

        static size_t packed_rows(int64_t rows) {
            return (rows + tile - 1) / tile * tile;
        }

        static bool supports(ggml_backend_dev_t, const ggml_tensor* mat, void*) {
            SDI8Operation op;
            if (!sd_ggml_i8_describe(mat, &op) || !op.packed || !op.weight_scale || op.bias || op.codebook ||
                mat->view_src || mat->data || mat->buffer || !i8::aligned(op.input, sizeof(Vec)) || !i8::aligned(op.weight, sizeof(Vec)) ||
                !i8::aligned(op.weight_scale, sizeof(F32)))
                return false;
            const auto k = op.k(), n = mat->ne[0], m = ggml_nrows(mat);
            // Packing must fit within the original padded INT32 accumulator.
            return k % pack_depth == 0 && n % (waves_x * tile) == 0 && k <= INT_MAX / max_product &&
                   k * n <= INT_MAX && packed_rows(m) * k <= INT_MAX && m * n <= INT_MAX &&
                   (packed_rows(m) + n) * k <= size_t(sd_convrot::padded_rows(m)) * n * sizeof(int32_t);
        }

        static int match(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void*) {
            auto* g = const_cast<ggml_cgraph*>(graph);
            if (first + 1 >= ggml_graph_n_nodes(g))
                return 0;
            const auto* mat = ggml_graph_node(g, first);
            const auto* dst = ggml_graph_node(g, first + 1);
            if (dst->src[0] != mat || dst->view_src || !supports(device, mat, nullptr))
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
            if (ggml_ext_op_get(dst) == sd_ggml_indexed_modulation_op(true) && dst->src[1] != mat && dst->src[2] != mat &&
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
            pack<false><<<dim3(k / pack_depth, packed_rows(m) / tile), pack_threads, 0, stream>>>(static_cast<const Vec*>(op.input->data), x, m, k);
            auto pack_w = glu ? pack<true, true> : pack<true>;
            pack_w<<<dim3(k / pack_depth, n / tile), pack_threads, 0, stream>>>(static_cast<const Vec*>(op.weight->data), w, n, k);
            if (cuda_last_error() != cuda_success)
                return GGML_STATUS_FAILED;
            Residual r{};
            if (count == 2 && !glu) {
                r.table  = static_cast<const F32*>(dst->src[1]->data);
                r.stride = dst->src[1]->nb[1] / sizeof(F32);
                r.skip   = static_cast<const F32*>(dst->src[2]->data);
                r.ids    = static_cast<const int32_t*>(dst->src[3]->data);
            }
            const dim3 grid(n / (waves_x * tile), (m + waves_y * tile - 1) / (waves_y * tile));
            auto kernel = glu ? project<Pass::Swiglu> : count == 2 ? project<Pass::Residual>
                                                                   : project<Pass::Dense>;
            kernel<<<grid, threads, 0, stream>>>(x, w, xs, ws, static_cast<F32*>(dst->data), m, n, k, r);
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
        const auto status   = hipFuncGetAttributes(&attributes, reinterpret_cast<const void*>(pack<false>));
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
        desc.execute              = execute;
        desc.destroy              = [](void*, void*) {};
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        desc.name     = "sd.wmma_i8.epilogue.hip.v1";
        desc.priority = 250;
        desc.supports = nullptr;
        desc.match    = match;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }
}
