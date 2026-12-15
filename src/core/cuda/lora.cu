#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include "runtime.h"
#ifdef SD_CUDA_BF16_CUTLASS
#include "bf16_gemm.h"
#endif

namespace sd_cuda {
    namespace lora {
        static float scale_param(const ggml_tensor* node, int index) {
            float value;
            std::memcpy(&value, node->op_params + index, sizeof(value));
            return value;
        }

        static bool disabled() {
            static const bool value = [] {
                const char* env = std::getenv("GGML_CUDA_DISABLE_FUSION");
                return env && std::atoi(env) != 0;
            }();
            return value;
        }

        static const ggml_tensor* storage(const ggml_tensor* tensor) {
            while (tensor->view_src)
                tensor = tensor->view_src;
            return tensor;
        }

        static bool contiguous_f32(const ggml_tensor* tensor) {
            return tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor);
        }

        static bool aligned(const ggml_tensor* tensor) {
            size_t offset = 0;
            while (!tensor->data && tensor->view_src) {
                offset += tensor->view_offs;
                tensor = tensor->view_src;
            }
            return (reinterpret_cast<uintptr_t>(tensor->data) + offset) % 16 == 0;
        }

        // Allow cuBLASLt the same algorithm workspace as ggml's Ampere/Ada SGEMM.
        static constexpr size_t blas_workspace = 4 * 1024 * 1024;

        static size_t f32_workspace(const ggml_tensor* weight) {
            return blas_workspace + (weight->type == GGML_TYPE_F32 ? 0 : ggml_nelements(weight) * sizeof(float));
        }

        static ggml_ext_gpu_blas_fn blas_query(ggml_backend_dev_t device) {
            return reinterpret_cast<ggml_ext_gpu_blas_fn>(ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_ext_gpu_blas_v1"));
        }

        static bool scale_add(const ggml_tensor* scale, const ggml_tensor* add) {
            if (scale->op != GGML_OP_SCALE || add->op != GGML_OP_ADD || add->src[1] != scale ||
                scale->view_src || add->view_src || add->data || add->buffer || scale_param(scale, 1) != 0.f)
                return false;
            const auto* delta = scale->src[0];
            const auto* base  = add->src[0];
            return delta->op == GGML_OP_MUL_MAT && !delta->view_src && storage(base) != delta &&
                   contiguous_f32(delta) && contiguous_f32(base) && contiguous_f32(add) &&
                   ggml_are_same_shape(delta, add) && ggml_are_same_shape(base, add) &&
                   ggml_nelements(add) <= INT_MAX;
        }

        static int match_scale_add(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void*) {
            auto* g = const_cast<ggml_cgraph*>(graph);
            return !disabled() && first + 1 < ggml_graph_n_nodes(g) &&
                           scale_add(ggml_graph_node(g, first), ggml_graph_node(g, first + 1))
                       ? 2
                       : 0;
        }

        static int match_up(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void*) {
            static const bool compute_override = std::getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE") != nullptr;
            auto* g                            = const_cast<ggml_cgraph*>(graph);
            if (disabled() || compute_override || first + 2 >= ggml_graph_n_nodes(g))
                return 0;
            const auto* up    = ggml_graph_node(g, first);
            const auto* scale = ggml_graph_node(g, first + 1);
            const auto* add   = ggml_graph_node(g, first + 2);
            if (scale->src[0] != up || !scale_add(scale, add))
                return 0;
            const auto* h      = up->src[1];
            const auto* weight = up->src[0];
            const auto* base   = storage(add->src[0]);
            const auto rank    = weight->ne[0];
            if (h->op != GGML_OP_MUL_MAT || h->view_src || weight->view_src || base == h || base == weight ||
                !contiguous_f32(h) || !ggml_is_contiguous(weight) || weight->ne[2] != 1 || weight->ne[3] != 1 ||
                up->ne[0] <= rank || h->ne[1] < 32 || ggml_nrows(h) > 32 * 65535 ||
                ggml_prec_get_src(up, 1) != GGML_PREC_UNDEFINED)
                return 0;

            if (ggml_prec_get_acc(up) == GGML_PREC_F32) {
                const float s = scale_param(scale, 0);
                // Keep batched and chunked GEMMs on the native path. The scratch must fit in the eliminated projection.
                if ((weight->type != GGML_TYPE_BF16 && weight->type != GGML_TYPE_F16 && weight->type != GGML_TYPE_F32) ||
                    h->ne[2] != 1 || h->ne[3] != 1 || h->ne[1] < 512 || rank % 8 || up->ne[0] % 8 ||
                    !aligned(weight) || !aligned(add->src[0]) || !std::isfinite(s) || s == 0.f ||
                    ggml_nelements(weight) > 512 * 1024 * 1024 / sizeof(float) ||
                    f32_workspace(weight) >= ggml_nbytes(up) || !blas_query(device))
                    return 0;
                return 3;
            }

            // FP16 WMMA can overflow before cancellation when its reduction order differs from cuBLAS.
            if (weight->type != GGML_TYPE_BF16 || ggml_prec_get_acc(up) != GGML_PREC_UNDEFINED || rank % 8 != 0)
                return 0;
            if (rank <= 128)
                return 3;
#ifdef SD_CUDA_BF16_CUTLASS
            if (rank <= 256 && up->ne[0] % 4 == 0 &&
                h->ne[1] >= 512 && aligned(weight) && aligned(add->src[0]))
                return 3;
#endif
            return 0;
        }

        static __device__ float add_scaled(float base, float delta, float scale) {
            return __fadd_rn(base, __fmul_rn(delta, scale));
        }

        static __global__ void scale_add_kernel(const float* base, const float* delta, float* out, int count, float scale) {
            const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < count)
                out[i] = add_scaled(base[i], delta[i], scale);
        }

#ifdef SD_CUDA_BF16_CUTLASS
        static __global__ void pack_bf16(const float* h, nv_bfloat16* dst, int count) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < count)
                dst[i] = __float2bfloat16_rn(h[i]);
        }
#endif

        static ggml_status prepare_up(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* workspace, void*) {
            const auto* up = nodes[0];
            *workspace     = 0;
            if (ggml_prec_get_acc(up) == GGML_PREC_F32)
                *workspace = f32_workspace(up->src[0]);
#ifdef SD_CUDA_BF16_CUTLASS
            else if (up->src[1]->ne[0] > 128)
                *workspace = ggml_nelements(up->src[1]) * sizeof(nv_bfloat16);
#endif
            return GGML_STATUS_SUCCESS;
        }

        template <typename T>
        static __global__ void unpack_weight(const T* weight, float* dst, int count) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < count)
                dst[i] = float(weight[i]);
        }

        static ggml_status up_f32(const ggml_ext_execution_context* execution, CUDAStream stream, const ggml_tensor* weight, const float* h, const float* base, float* out, int rows, float scale) {
            const auto query = blas_query(ggml_backend_get_device(execution->backend));
            auto handle      = query ? static_cast<cublasHandle_t>(query(execution->backend)) : nullptr;
            cublasMath_t math;
            if (!execution->workspace || !handle || cublasGetMathMode(handle, &math) != CUBLAS_STATUS_SUCCESS)
                return GGML_STATUS_FAILED;

            auto* scratch  = static_cast<char*>(ggml_backend_buffer_get_base(execution->workspace));
            const float* w = static_cast<const float*>(weight->data);
            if (weight->type != GGML_TYPE_F32) {
                auto* converted = reinterpret_cast<float*>(scratch + blas_workspace);
                const int n     = int(ggml_nelements(weight));
                if (weight->type == GGML_TYPE_BF16)
                    unpack_weight<<<(n + 255) / 256, 256, 0, stream>>>(static_cast<const nv_bfloat16*>(weight->data), converted, n);
                else
                    unpack_weight<<<(n + 255) / 256, 256, 0, stream>>>(static_cast<const half*>(weight->data), converted, n);
                if (cuda_last_error() != cuda_success)
                    return GGML_STATUS_FAILED;
                w = converted;
            }

            // cuBLASLt accepts the borrowed cuBLAS handle and separate residual and output pointers.
            const int rank                = int(weight->ne[0]);
            const int columns             = int(weight->ne[1]);
            const cublasOperation_t trans = CUBLAS_OP_T;
            const auto compute            = math == CUBLAS_TF32_TENSOR_OP_MATH ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
            cublasLtMatmulDescOpaque_t op;
            cublasLtMatrixLayoutOpaque_t a, b, d;
            if (cublasLtMatmulDescInit(&op, compute, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutInit(&a, CUDA_R_32F, rank, columns, rank) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutInit(&b, CUDA_R_32F, rank, rows, rank) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutInit(&d, CUDA_R_32F, columns, rows, columns) != CUBLAS_STATUS_SUCCESS)
                return GGML_STATUS_FAILED;
            const float one = 1.f;
            auto status     = cublasLtMatmul(reinterpret_cast<cublasLtHandle_t>(handle), &op, &scale, w, &a, h, &b,
                                             &one, base, &d, out, &d, nullptr, scratch, blas_workspace, stream);
            if (status == CUBLAS_STATUS_NOT_SUPPORTED) {
                if (out != base && cuda_copy_async(out, base, size_t(columns) * rows * sizeof(float), stream) != cuda_success)
                    return GGML_STATUS_FAILED;
                status = cublasSgemm(handle, trans, CUBLAS_OP_N, columns, rows, rank, &scale, w, rank, h, rank, &one, out, columns);
            }
            return status == CUBLAS_STATUS_SUCCESS ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        static __global__ void up_wmma(const float* h, const nv_bfloat16* weight, const float* base, float* out, int rows, int columns, int rank, float scale) {
#if __CUDA_ARCH__ >= 800
            namespace wmma     = nvcuda::wmma;
            constexpr int tile = 32, k_tile = 16, pitch = 24;
            __shared__ __align__(32) nv_bfloat16 h_tile[tile][pitch];
            __shared__ __align__(32) nv_bfloat16 w_tile[tile][pitch];
            __shared__ __align__(32) float output[tile][tile];
            const int warp_row = (threadIdx.x / 64) * 16;
            const int warp_col = ((threadIdx.x / 32) % 2) * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> accum;
            wmma::fill_fragment(accum, 0.f);
            for (int k = 0; k < rank; k += k_tile) {
                for (int i = threadIdx.x; i < tile * k_tile; i += blockDim.x) {
                    const int row      = i / k_tile;
                    const int inner    = i % k_tile;
                    const int token    = blockIdx.y * tile + row;
                    const int column   = blockIdx.x * tile + row;
                    h_tile[row][inner] = __float2bfloat16_rn(token < rows && k + inner < rank ? h[int64_t(token) * rank + k + inner] : 0.f);
                    w_tile[row][inner] = column < columns && k + inner < rank ? weight[int64_t(column) * rank + k + inner] : nv_bfloat16(0.f);
                }
                __syncthreads();
                wmma::fragment<wmma::matrix_a, 16, 16, 16, nv_bfloat16, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, nv_bfloat16, wmma::col_major> b;
                wmma::load_matrix_sync(a, &h_tile[warp_row][0], pitch);
                wmma::load_matrix_sync(b, &w_tile[warp_col][0], pitch);
                wmma::mma_sync(accum, a, b, accum);
                __syncthreads();
            }
            wmma::store_matrix_sync(&output[warp_row][warp_col], accum, tile, wmma::mem_row_major);
            __syncthreads();
            for (int i = threadIdx.x; i < tile * tile; i += blockDim.x) {
                const int row    = blockIdx.y * tile + i / tile;
                const int column = blockIdx.x * tile + i % tile;
                if (row < rows && column < columns) {
                    const int64_t dst = int64_t(row) * columns + column;
                    out[dst]          = add_scaled(base[dst], output[i / tile][i % tile], scale);
                }
            }
#endif
        }

        static ggml_status execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int count, void*, void*) {
            ggml_ext_gpu_context context;
            if (!cuda_context(execution->backend, &context))
                return GGML_STATUS_FAILED;
            const auto stream = static_cast<CUDAStream>(context.stream);
            auto* add         = nodes[count - 1];
            const auto* scale = nodes[count - 2];
            const auto* base  = static_cast<const float*>(add->src[0]->data);
            auto* out         = static_cast<float*>(add->data);
            const float s     = scale_param(scale, 0);
            // The scheduler keeps external inputs live. The fresh ADD output can only reuse the full base allocation.
            if (count == 2) {
                const auto* delta = static_cast<const float*>(scale->src[0]->data);
                const int n       = int(ggml_nelements(add));
                scale_add_kernel<<<(int64_t(n) + 255) / 256, 256, 0, stream>>>(base, delta, out, n, s);
            } else {
                const auto* h      = static_cast<const float*>(nodes[0]->src[1]->data);
                const auto* weight = nodes[0]->src[0];
                const int rank     = int(weight->ne[0]);
                const int columns  = int(add->ne[0]);
                const int rows     = int(ggml_nrows(add));
                if (ggml_prec_get_acc(nodes[0]) == GGML_PREC_F32)
                    return up_f32(execution, stream, weight, h, base, out, rows, s);
#ifdef SD_CUDA_BF16_CUTLASS
                if (rank > 128) {
                    if (!execution->workspace)
                        return GGML_STATUS_FAILED;
                    auto* input = static_cast<nv_bfloat16*>(ggml_backend_buffer_get_base(execution->workspace));
                    const int n = rows * rank;
                    pack_bf16<<<(n + 255) / 256, 256, 0, stream>>>(h, input, n);
                    if (cuda_last_error() != cuda_success)
                        return GGML_STATUS_FAILED;
                    const auto result = sd_cuda_bf16_lora_gemm(weight->data, input, base, out, rows, columns, rank, s, stream);
                    return result == SDBF16GemmResult::Success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
                }
#endif
                const unsigned x = unsigned((int64_t(columns) + 31) / 32);
                up_wmma<<<dim3(x, (rows + 31) / 32), 128, 0, stream>>>(
                    h, static_cast<const nv_bfloat16*>(weight->data), base, out, rows, columns, rank, s);
            }
            return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
    }

    void register_lora(ggml_backend_dev_t device) {
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.lora_scale_add.cuda.v1";
        desc.op                   = GGML_OP_SCALE;
        desc.priority             = 200;
        desc.match                = lora::match_scale_add;
        desc.execute              = lora::execute;
        const uint32_t flags      = GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, flags));

        const auto info = cuda_device_info(device);
        int previous;
        cudaDeviceProp properties;
        cudaFuncAttributes attributes;
        if (info.device < 0 || cudaGetDeviceProperties(&properties, info.device) != cudaSuccess || properties.major < 8 ||
            cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(info.device) != cudaSuccess)
            return;
        const auto error = cudaFuncGetAttributes(&attributes, lora::up_wmma);
        if (cudaSetDevice(previous) != cudaSuccess || error != cudaSuccess ||
            attributes.binaryVersion < 80 || attributes.ptxVersion < 80)
            return;

        desc.name    = "sd.lora_up.cuda.v1";
        desc.op      = GGML_OP_MUL_MAT;
        desc.match   = lora::match_up;
        desc.prepare = lora::prepare_up;
        desc.destroy = [](void*, void*) {};
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, flags));
    }
}
