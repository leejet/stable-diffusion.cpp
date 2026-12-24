#define SD_CUDA_VENDOR_HIP 1
#include "core/ggml_compat.h"
#include "core/indexed_modulation.h"
#include "hip_wmma.cuh"
#include "rms_affine.h"

#include <algorithm>
#include <climits>
#include <cstdlib>

namespace sd_hip {
    namespace wmma {
        constexpr int rows    = 128;
        constexpr int cols    = 128;
        constexpr int depth   = 64;
        constexpr int threads = 128;
        constexpr int group   = 8;
        constexpr int phases  = 32;

        // hipBLAS staggers the output projection by 64 or 128 columns.
        // In the transition region the library choice depends on the exact shape.
        constexpr int short_rows = 6144;
        constexpr int long_rows  = 9216;

        enum class Pass { Project,
                          Up,
                          Down,
                          Output };

        struct Residual {
            const Acc* table;
            const Acc* skip;
            const int32_t* ids;
            size_t stride;
        };

        template <Pass P>
        static constexpr int tile_cols = P == Pass::Down ? cols / 2 : cols;

        template <Pass P>
        static constexpr int tile_threads = threads * tile_cols<P> / cols;

        template <bool fp16, Pass P>
        static __global__ __launch_bounds__(tile_threads<P>) void project(const Block* __restrict__ w, const Block* __restrict__ x, void* dst, int m, int n, int k, const Acc* gate, bool packed = false, Residual residual = {}) {
#if __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12)
            constexpr bool down = P == Pass::Down;
            const int tid = threadIdx.x, wave = tid / 32, lane = tid % 16, half = tid / 16 % 2;
            // Neighboring row tiles share weight panels in L2.
            constexpr int row_group = down ? group / 2 : group;
            const int first         = blockIdx.y / row_group * row_group;
            const int height        = min(row_group, int(gridDim.y) - first);
            const int tile          = (blockIdx.y - first) * gridDim.x + blockIdx.x;
            const int row0          = (first + tile % height) * rows;
            constexpr int waves_x   = tile_cols<P> / 64;
            const int col0          = tile / height * tile_cols<P> + wave % waves_x * 64;
            const int y             = wave / waves_x * 64;
            if (row0 + y >= m)
                return;
            Acc sums[4][4] = {};
            const Block* a = x + unsigned(row0 + y) * (k / 8) + tid % 32;
            const Block* b = w + unsigned(col0) * (k / 8) + tid % 32;
            // Keep the original K stagger even when splitting the two halves of SwiGLU.
            const int step = P == Pass::Output && m <= short_rows ? 64 : tile_cols<P>;
            const int pos  = ((col0 + (P == Pass::Up ? n : 0)) / step % phases) * 8;
            product<fp16, !down>(a, b, k, pos, sums);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = row0 + y + i * 16 + lane;
                if (row >= m)
                    continue;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = col0 + j * 16 + half * 8;
                    const int at  = row * n + col;
                    Acc value     = sums[i][j];
                    if constexpr (P == Pass::Up) {
                        const Acc values = gate[at / 8];
                        Block result;
#pragma unroll
                        for (int t = 0; t < 8; ++t)
                            result[t] = gated<fp16>(values[t], value[t]);
                        const int index                 = packed ? panel(row, col, n) : at / 8;
                        static_cast<Block*>(dst)[index] = result;
                    } else {
                        if constexpr (down || P == Pass::Output) {
                            if (residual.ids) {
                                const Acc scale = residual.table[residual.ids[row] * residual.stride + col / 8];
                                value           = add_residual(value, scale, residual.skip[at / 8]);
                            }
                        }
                        static_cast<Acc*>(dst)[at / 8] = value;
                    }
                }
            }
#elif defined(__HIP_DEVICE_COMPILE__)
            __builtin_trap();
#endif
        }

        // On short or narrow products the library can use smaller tiles
        // and different K traversal. Keep those products on the native path.
        static bool supports(ggml_backend_dev_t, const ggml_tensor* mat, void*) {
            if (!projection(mat))
                return false;
            const int k = mat->src[0]->ne[0];
            return k % depth == 0 && k >= phases * 128 && mat->ne[0] % cols == 0 &&
                   mat->ne[0] >= 4LL * k && mat->ne[1] >= 4096;
        }

        static bool packed_down(const ggml_tensor* down) {
            const auto out = down->ne[0];
            return out >= 4480 && out % cols == 0 && down->src[0]->ne[0] >= 2 * out;
        }

        static bool can_add(const ggml_tensor* down, const ggml_tensor* add) {
            if (add->src[0] != down || ggml_ext_op_get(add) != sd_ggml_indexed_modulation_op(true) ||
                add->view_src || sd_ggml_modulate_workspace_size(add) || !aligned(add, 32) ||
                !aligned(add->src[2], 32) || !aligned(add->src[1], 32) || add->src[1]->nb[1] % 32)
                return false;
            if (add->data && (!add->buffer || !down->src[0]->buffer || add->buffer == down->src[0]->buffer))
                return false;
            return true;
        }

        static Residual get_residual(const ggml_tensor* dst) {
            Residual residual{};
            residual.table  = static_cast<const Acc*>(dst->src[1]->data);
            residual.skip   = static_cast<const Acc*>(dst->src[2]->data);
            residual.ids    = static_cast<const int32_t*>(dst->src[3]->data);
            residual.stride = dst->src[1]->nb[1] / sizeof(Acc);
            return residual;
        }

        bool attention_projection_match(const ggml_tensor* mat, const ggml_tensor* add) {
            if (!projection(mat) || !can_add(mat, add))
                return false;
            const auto n = mat->ne[0], k = mat->src[0]->ne[0];
            const auto m = mat->ne[1];
            return m >= 4096 && (m <= short_rows || m >= long_rows) && k % depth == 0 && n % cols == 0 &&
                   n >= 5120 && n <= 6144 && k > n && k * 2 <= 3 * n;
        }

        ggml_status attention_projection(CUDAStream stream, const ggml_tensor* mat, const ggml_tensor* add, void* weights, const Block* input) {
            const int m = mat->ne[1], n = mat->ne[0], k = mat->src[0]->ne[0];
            auto* w = static_cast<Block*>(weights);
            if (!pack_weights(stream, mat, w))
                return GGML_STATUS_FAILED;
            const dim3 grid(n / cols, (m + rows - 1) / rows);
            const auto residual = get_residual(add);
            if (mat->src[0]->type == GGML_TYPE_F16)
                project<true, Pass::Output><<<grid, threads, 0, stream>>>(w, input, add->data, m, n, k, nullptr, false, residual);
            else
                project<false, Pass::Output><<<grid, threads, 0, stream>>>(w, input, add->data, m, n, k, nullptr, false, residual);
            return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        static int match(ggml_backend_dev_t dev, const ggml_cgraph* graph, int first, void*) {
            auto* g         = const_cast<ggml_cgraph*>(graph);
            const auto* mat = ggml_graph_node(g, first);
            if (!supports(dev, mat, nullptr) || first + 2 >= ggml_graph_n_nodes(g) ||
                ggml_graph_use_count(g, mat) != 1 || (mat->flags & GGML_TENSOR_FLAG_OUTPUT))
                return 0;
            auto* next = ggml_graph_node(g, first + 1);
            if (!swiglu(next, mat) || (next->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                ggml_graph_use_count(g, next) != 1 || mat->ne[0] % (2 * cols))
                return 0;
            auto* down = ggml_graph_node(g, first + 2);
            if (!projection(down) || down->src[0]->type != mat->src[0]->type || down->src[1] != next)
                return 0;
            if (!packed_down(down) || first + 3 >= ggml_graph_n_nodes(g) ||
                ggml_graph_use_count(g, down) != 1 || (down->flags & GGML_TENSOR_FLAG_OUTPUT))
                return 3;
            return can_add(down, ggml_graph_node(g, first + 3)) ? 4 : 3;
        }

        static int match_norm(ggml_backend_dev_t dev, const ggml_cgraph* graph, int first, void*) {
            auto* g          = const_cast<ggml_cgraph*>(graph);
            const int prefix = rms_modulate_match(graph, first);
            if (!prefix || first + prefix >= ggml_graph_n_nodes(g))
                return 0;
            const auto* mat = ggml_graph_node(g, first + prefix);
            if (mat->src[1] != ggml_graph_node(g, first + prefix - 1) || !supports(dev, mat, nullptr))
                return 0;
            for (int i = 0; i < prefix; ++i) {
                const auto* node = ggml_graph_node(g, first + i);
                if (ggml_graph_use_count(g, node) != 1 || (node->flags & GGML_TENSOR_FLAG_OUTPUT))
                    return 0;
            }
            const int fused = match(dev, graph, first + prefix, nullptr);
            return prefix + (fused ? fused : 1);
        }

        // Reuse the FP32 gate scratch in strips. Keep the full packed
        // hidden matrix for the down projection.
        static constexpr int strip = 4 * group * rows;

        static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int count, void**, size_t* bytes, void*) {
            const int prefix = nodes[0]->op == GGML_OP_RMS_NORM ? 3 : 0;
            const auto* mat  = nodes[prefix];
            const int m = mat->ne[1], k = mat->src[0]->ne[0];
            size_t temp = ggml_nbytes(mat->src[0]);
            temp += panel_size(m, k) * sizeof(Block);
            if (count - prefix >= 3) {
                const auto* glu = nodes[prefix + 1];
                temp += strip * glu->nb[1];
                if (packed_down(nodes[prefix + 2]))
                    temp = std::max(temp, ggml_nbytes(nodes[prefix + 2]->src[0]));
                temp += panel_size(m, glu->ne[0]) * sizeof(Block);
            }
            *bytes = temp;
            return GGML_STATUS_SUCCESS;
        }

        template <bool fp16>
        static ggml_status run(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count) {
            ggml_ext_gpu_context context;
            size_t bytes;
            prepare(e->backend, nodes, count, nullptr, &bytes, nullptr);
            if (!cuda_context(e->backend, &context) || !e->workspace || ggml_backend_buffer_get_size(e->workspace) < bytes)
                return GGML_STATUS_FAILED;
            auto stream     = static_cast<CUDAStream>(context.stream);
            const bool norm = nodes[0]->op == GGML_OP_RMS_NORM;
            auto* mat       = nodes[norm ? 3 : 0];
            const bool glu  = count >= (norm ? 6 : 3);
            const int m = mat->ne[1], n = mat->ne[0] / (glu ? 2 : 1), k = mat->src[0]->ne[0];
            auto* hidden = static_cast<Block*>(ggml_backend_buffer_get_base(e->workspace));
            auto* x      = hidden + (glu ? panel_size(m, n) : 0);
            auto* gate   = reinterpret_cast<Acc*>(x + panel_size(m, k));
            auto* w      = reinterpret_cast<Block*>(gate + (glu ? size_t(strip) * (n / 8) : 0));
            if (norm) {
                if (rms_modulate_pack(stream, nodes, x, fp16) != GGML_STATUS_SUCCESS)
                    return GGML_STATUS_FAILED;
                nodes += 3;
                count -= 3;
            } else {
                pack_input<fp16>(stream, mat->src[1], x);
                if (cuda_last_error() != cuda_success)
                    return GGML_STATUS_FAILED;
            }
            if (!pack_weights(stream, mat, w))
                return GGML_STATUS_FAILED;
            auto* dst = nodes[count - 1];
            if (count == 1) {
                const dim3 grid(n / cols, (m + rows - 1) / rows);
                project<fp16, Pass::Project><<<grid, threads, 0, stream>>>(w, x, dst->data, m, n, k, nullptr);
                return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
            }
            const int out     = dst->ne[0];
            const bool packed = packed_down(nodes[2]);
            for (int first = 0; first < m; first += strip) {
                const int size = m - first < strip ? m - first : strip;
                const dim3 grid(n / cols, (size + rows - 1) / rows);
                auto* part = x + first * k / 8;
                project<fp16, Pass::Project><<<grid, threads, 0, stream>>>(w, part, gate, size, n, k, nullptr);
                if (cuda_last_error() != cuda_success)
                    return GGML_STATUS_FAILED;
                auto* target = hidden + first * n / 8;
                project<fp16, Pass::Up><<<grid, threads, 0, stream>>>(w + n * k / 8, part, target, size, n, k, gate, packed);
                if (cuda_last_error() != cuda_success)
                    return GGML_STATUS_FAILED;
            }
            if (packed) {
                if (!pack_weights(stream, nodes[2], x))
                    return GGML_STATUS_FAILED;
                const auto residual = count == 4 ? get_residual(dst) : Residual{};
                const dim3 grid(out / tile_cols<Pass::Down>, (m + rows - 1) / rows);
                project<fp16, Pass::Down><<<grid, tile_threads<Pass::Down>, 0, stream>>>(x, hidden, dst->data, m, out, n, nullptr, false, residual);
                return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
            }
            auto reg    = ggml_backend_dev_backend_reg(ggml_backend_get_device(e->backend));
            auto query  = reinterpret_cast<ggml_ext_gpu_blas_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_gpu_blas_v1"));
            auto handle = query ? query(e->backend) : nullptr;
            return handle ? sd_bf16::gemm(handle, dst->src[0], hidden, m, dst->data, stream, false) : GGML_STATUS_FAILED;
        }

        static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, void*, void*) {
            const auto* mat = nodes[nodes[0]->op == GGML_OP_RMS_NORM ? 3 : 0];
            return mat->src[0]->type == GGML_TYPE_F16 ? run<true>(e, nodes, count) : run<false>(e, nodes, count);
        }
    }

    bool register_wmma(ggml_backend_dev_t device) {
        using namespace wmma;
        const auto info = cuda_device_info(device);
        int previous;
        const char* disabled = std::getenv("GGML_CUDA_DISABLE_FUSION");
        if ((disabled && std::atoi(disabled)) || std::getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE") ||
            !ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_ext_gpu_blas_v1") ||
            info.device < 0 || hipGetDevice(&previous) != hipSuccess || hipSetDevice(info.device) != hipSuccess)
            return false;
        hipFuncAttributes attributes{};
        const auto status   = hipFuncGetAttributes(&attributes, reinterpret_cast<const void*>(pack<false>));
        const auto restored = hipSetDevice(previous);
        if (status != hipSuccess || restored != hipSuccess || !attributes.sharedSizeBytes || attributes.maxThreadsPerBlock < 256)
            return false;
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.wmma.hip.v1";
        desc.op                   = GGML_OP_MUL_MAT;
        desc.priority             = 200;
        desc.supports             = supports;
        desc.preferred            = supports;
        desc.match                = match;
        desc.prepare              = prepare;
        desc.destroy              = [](void*, void*) {};
        desc.execute              = execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        desc.name      = "sd.wmma_rms_modulate.hip.v1";
        desc.op        = GGML_OP_RMS_NORM;
        desc.priority  = 410;
        desc.supports  = nullptr;
        desc.preferred = nullptr;
        desc.match     = match_norm;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        register_bias(device);
        return true;
    }
}
