#include "bf16.h"
#if defined(SD_CUDA_VENDOR_HIP)
#include <hipblas/hipblas.h>
#elif defined(SD_CUDA_VENDOR_MUSA)
#include <mublas.h>
#else
#include <cublas_v2.h>
#endif
#include <climits>
#include <cstdlib>
#include <cstring>
#include "rms_affine.h"
#include "runtime.h"
#ifdef SD_CUDA_BF16_CUTLASS
#include "bf16_gemm.h"
#endif

namespace SD_CUDA_NAMESPACE {
    namespace sd_bf16 {
        static float scale_value(const ggml_tensor* node) {
            float value;
            std::memcpy(&value, node->op_params, sizeof(value));
            return value;
        }

        static bool matrix(const ggml_tensor* node, ggml_type type) {
            return node && node->type == type && ggml_is_contiguous(node) &&
                   node->ne[2] == 1 && node->ne[3] == 1 && node->ne[0] <= INT_MAX && node->ne[1] <= INT_MAX;
        }

        constexpr int min_rows     = 32;
        constexpr int pack_threads = 256;

        struct Layout {
            static constexpr int norm   = sd_rms_affine::residual_nodes - 1;
            static constexpr int gate   = norm + 1;
            static constexpr int up     = gate + 1;
            static constexpr int single = gate + 1;
            static constexpr int prefix = up + 1;

            bool normalized;
            int glu;
            int down;

            Layout(ggml_tensor* const* nodes, int count)
                : normalized(nodes[0]->op == GGML_OP_RMS_NORM),
                  glu(normalized ? prefix : 0),
                  down(count - 1) {}

            bool has_glu() const { return glu < down; }
            bool scaled() const { return down == glu + 2; }
        };

        struct Config {
            ggml_type weight;
            bool tiled;
            bool narrow;
        };

        static bool projection(const ggml_tensor* mat, const ggml_tensor* input, ggml_type weight) {
            return mat->op == GGML_OP_MUL_MAT && mat->src[1] == input && ggml_prec_get_acc(mat) == GGML_PREC_UNDEFINED &&
                   ggml_prec_get_src(mat, 1) == GGML_PREC_UNDEFINED && matrix(input, GGML_TYPE_F32) &&
                   input->ne[1] >= min_rows && ggml_nelements(input) <= INT_MAX &&
                   matrix(mat, GGML_TYPE_F32) && matrix(mat->src[0], weight) && !mat->view_src &&
                   !mat->src[2] && !mat->src[3] && ggml_nelements(mat) <= INT_MAX;
        }

        static int match(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void* data) {
            // An explicit cuBLAS compute override must retain the native conversion path.
            static const bool disabled = [] {
                const char* value = std::getenv("GGML_CUDA_DISABLE_FUSION");
                return (value && std::atoi(value)) || std::getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
            }();
            if (disabled)
                return 0;
            const auto weight = static_cast<const Config*>(data)->weight;
            auto* g           = const_cast<ggml_cgraph*>(graph);
            if (first + 1 >= ggml_graph_n_nodes(g))
                return 0;
            const auto* glu = ggml_graph_node(g, first);
            int offset      = 0;
            if (glu->op == GGML_OP_RMS_NORM) {
                if (!rms_affine_match(graph, first) || first + Layout::gate >= ggml_graph_n_nodes(g))
                    return 0;
                const auto* input = ggml_graph_node(g, first + Layout::norm);
                const auto* gate  = ggml_graph_node(g, first + Layout::gate);
                if (!projection(gate, input, weight))
                    return 0;
                if (first + Layout::prefix >= ggml_graph_n_nodes(g))
                    return Layout::single;
                const auto* up = ggml_graph_node(g, first + Layout::up);
                glu            = ggml_graph_node(g, first + Layout::prefix);
                if (!projection(up, input, weight) || glu->op != GGML_OP_GLU || glu->src[0] != gate || glu->src[1] != up)
                    return Layout::single;
                offset = Layout::prefix;
            }
            if (first + offset + 1 >= ggml_graph_n_nodes(g))
                return 0;
            if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU ||
                !matrix(glu, GGML_TYPE_F32) || !matrix(glu->src[0], GGML_TYPE_F32) ||
                !matrix(glu->src[1], GGML_TYPE_F32) || !ggml_are_same_shape(glu, glu->src[0]) ||
                !ggml_are_same_shape(glu, glu->src[1]) || glu->ne[1] < min_rows || ggml_nelements(glu) > INT_MAX)
                return 0;
            int down          = offset + 1;
            const auto* input = glu;
            const auto* mat   = ggml_graph_node(g, first + down);
            if (mat->op == GGML_OP_SCALE) {
                float bias;
                std::memcpy(&bias, mat->op_params + 1, sizeof(bias));
                if (mat->src[0] != glu || bias != 0.f || first + down + 1 >= ggml_graph_n_nodes(g))
                    return 0;
                input = mat;
                ++down;
                mat = ggml_graph_node(g, first + down);
            }
            if (!projection(mat, input, weight))
                return 0;
            return down + 1;
        }

        struct Workspace {
            size_t norm = 0, gate = 0, up = 0, packed = 0, output = 0, size = 0;
            Workspace(ggml_tensor* const* nodes, const Layout& layout, bool narrow) {
                const size_t result_bytes = narrow ? sizeof(half) : sizeof(float);
                if (layout.normalized) {
                    norm = reserve(ggml_nelements(nodes[Layout::norm]) * sizeof(CUDABFloat16));
                    if (layout.has_glu()) {
                        gate = reserve(ggml_nelements(nodes[Layout::gate]) * result_bytes);
                        up   = reserve(ggml_nelements(nodes[Layout::up]) * result_bytes);
                    }
                }
                if (layout.has_glu())
                    packed = reserve(ggml_nelements(nodes[layout.glu]) * sizeof(CUDABFloat16));
                output = reserve(ggml_nelements(nodes[layout.down]) * result_bytes);
            }
            size_t reserve(size_t bytes) {
                const size_t offset = size;
                size += GGML_PAD(bytes, projection_alignment);
                return offset;
            }
        };

        static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int count, void**, size_t* workspace, void* data) {
            *workspace = Workspace(nodes, Layout(nodes, count), static_cast<const Config*>(data)->narrow).size;
            return GGML_STATUS_SUCCESS;
        }

        static void destroy(void*, void*) {}

        static __device__ __forceinline__ float swiglu(float x, float up, float scale) {
            return __fmul_rn(__fmul_rn(x / (1.f + expf(-x)), up), scale);
        }

        template <typename Input, typename Output>
        static __global__ void pack_swiglu(const Input* gate, const Input* up, Output* dst, int64_t size, float scale) {
            const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < size)
                dst[i] = Output(swiglu(float(gate[i]), float(up[i]), scale));
        }

        template <typename Pair>
        static __global__ void pack_swiglu4(const float4* gate, const float4* up, Pair* dst, int64_t size, float scale) {
            const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < size) {
                const float4 x = gate[i], y = up[i];
                dst[2 * i]     = pack_activation_pair<Pair>(swiglu(x.x, y.x, scale), swiglu(x.y, y.y, scale));
                dst[2 * i + 1] = pack_activation_pair<Pair>(swiglu(x.z, y.z, scale), swiglu(x.w, y.w, scale));
            }
        }

        template <typename T>
        static __global__ void widen(const T* src, float* dst, int64_t size) {
            const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < size)
                dst[i] = float(src[i]);
        }

        ggml_status blas_gemm(void* handle, const ggml_tensor* w, const void* input, int rows, void* output,
                              bool narrow, ggml_prec acc, int batches) {
#if !defined(SD_CUDA_VENDOR_MUSA)
            const bool half_compute = narrow && w->type == GGML_TYPE_F16 && acc == GGML_PREC_UNDEFINED;
            const float alpha = 1.f, beta = 0.f;
            const half alpha16 = __float2half(1.f), beta16 = __float2half(0.f);
            const void* a = half_compute ? static_cast<const void*>(&alpha16) : static_cast<const void*>(&alpha);
            const void* b = half_compute ? static_cast<const void*>(&beta16) : static_cast<const void*>(&beta);
#endif
#if defined(SD_CUDA_VENDOR_HIP)
#if HIP_VERSION >= 60500000 || defined(HIPBLAS_V2)
            constexpr auto f32_compute = HIPBLAS_COMPUTE_32F, f16_compute = HIPBLAS_COMPUTE_16F;
#else
            constexpr auto f32_compute = HIPBLAS_R_32F, f16_compute = HIPBLAS_R_16F;
#endif
#if HIP_VERSION >= 70000000 || defined(HIPBLAS_V2)
            const auto input_type   = w->type == GGML_TYPE_F16 ? HIP_R_16F : HIP_R_16BF;
            constexpr auto f32_type = HIP_R_32F;
#else
            const auto input_type   = w->type == GGML_TYPE_F16 ? HIPBLAS_R_16F : HIPBLAS_R_16B;
            constexpr auto f32_type = HIPBLAS_R_32F;
#endif
            return hipblasGemmEx(static_cast<hipblasHandle_t>(handle), HIPBLAS_OP_T, HIPBLAS_OP_N,
                                 int(w->ne[1]), rows * batches, int(w->ne[0]), a,
                                 w->data, input_type, int(w->ne[0]), input, input_type, int(w->ne[0]),
                                 b, output, narrow ? input_type : f32_type, int(w->ne[1]),
                                 half_compute ? f16_compute : f32_compute, HIPBLAS_GEMM_DEFAULT) == HIPBLAS_STATUS_SUCCESS
                       ? GGML_STATUS_SUCCESS
                       : GGML_STATUS_FAILED;
#elif defined(SD_CUDA_VENDOR_MUSA)
            const float alpha = 1.f, beta = 0.f;
            return mublasGemmEx(static_cast<mublasHandle_t>(handle), MUBLAS_OP_T, MUBLAS_OP_N,
                                int(w->ne[1]), rows, int(w->ne[0]), &alpha,
                                w->data, MUSA_R_16BF, int(w->ne[0]), input, MUSA_R_16BF, int(w->ne[0]),
                                &beta, output, MUSA_R_32F, int(w->ne[1]), MUSA_R_32F, MUBLAS_GEMM_DEFAULT) == MUBLAS_STATUS_SUCCESS
                       ? GGML_STATUS_SUCCESS
                       : GGML_STATUS_FAILED;
#else
            const auto type    = w->type == GGML_TYPE_F16 ? CUDA_R_16F : CUDA_R_16BF;
            const auto result  = narrow ? type : CUDA_R_32F;
            const auto compute = half_compute ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F;
            const int n = int(w->ne[1]), k = int(w->ne[0]);
            if (batches > 1) {
                // Flattening batches can change cuBLAS's FP16 accumulation order.
                return cublasGemmStridedBatchedEx(static_cast<cublasHandle_t>(handle), CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k,
                                                  a, w->data, type, k, 0, input, type, k, k * rows,
                                                  b, output, result, n, n * rows, batches, compute, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS
                           ? GGML_STATUS_SUCCESS
                           : GGML_STATUS_FAILED;
            }
            return cublasGemmEx(static_cast<cublasHandle_t>(handle), CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k,
                                a, w->data, type, k, input, type, k, b, output, result, n,
                                compute, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS
                       ? GGML_STATUS_SUCCESS
                       : GGML_STATUS_FAILED;
#endif
        }

        static ggml_status gemm(void* handle, const ggml_tensor* w, const void* input, int rows, void* output, CUDAStream stream, const Config& config) {
#ifdef SD_CUDA_BF16_CUTLASS
            if (config.tiled) {
                const auto result = sd_cuda_bf16_gemm(w->data, input, static_cast<float*>(output), rows, w->ne[1], w->ne[0], stream);
                if (result == SDBF16GemmResult::Success)
                    return GGML_STATUS_SUCCESS;
                if (result == SDBF16GemmResult::Failed)
                    return GGML_STATUS_FAILED;
            }
#else
            (void)stream;
#endif
            return blas_gemm(handle, w, input, rows, output, config.narrow);
        }

        template <typename T, typename Pair>
        static ggml_status execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int count, void*, void* user_data) {
            const auto& config = *static_cast<const Config*>(user_data);
            ggml_ext_gpu_context context;
            if (!cuda_context(execution->backend, &context))
                return GGML_STATUS_FAILED;
            const auto reg    = ggml_backend_dev_backend_reg(ggml_backend_get_device(execution->backend));
            const auto query  = reinterpret_cast<ggml_ext_gpu_blas_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_gpu_blas_v1"));
            const auto handle = query ? query(execution->backend) : nullptr;
            if (!handle)
                return GGML_STATUS_FAILED;
            const auto stream = static_cast<CUDAStream>(context.stream);
            const Layout layout(nodes, count);
            const bool norm = layout.normalized;
            const auto* glu = layout.has_glu() ? nodes[layout.glu] : nullptr;
            auto* dst       = nodes[layout.down];
            const auto* w   = dst->src[0];
            const Workspace work(nodes, layout, config.narrow);
            if (!execution->workspace || ggml_backend_buffer_get_size(execution->workspace) < work.size)
                return GGML_STATUS_FAILED;
            auto* base       = static_cast<char*>(ggml_backend_buffer_get_base(execution->workspace));
            auto* packed     = reinterpret_cast<T*>(base + work.packed);
            const bool alias = projection_overlaps_weight(dst);
            void* output     = config.narrow || alias ? base + work.output : dst->data;
            if (norm) {
                if (rms_affine_pack(stream, nodes, base + work.norm, config.weight) != GGML_STATUS_SUCCESS)
                    return GGML_STATUS_FAILED;
                const int rows = int(nodes[Layout::norm]->ne[1]);
                if (gemm(handle, nodes[Layout::gate]->src[0], base + work.norm, rows, glu ? base + work.gate : output, stream, config) != GGML_STATUS_SUCCESS)
                    return GGML_STATUS_FAILED;
                if (glu && gemm(handle, nodes[Layout::up]->src[0], base + work.norm, rows, base + work.up, stream, config) != GGML_STATUS_SUCCESS)
                    return GGML_STATUS_FAILED;
            }
            if (glu) {
                const auto size   = ggml_nelements(glu);
                const void* gate  = norm ? base + work.gate : glu->src[0]->data;
                const void* up    = norm ? base + work.up : glu->src[1]->data;
                const float scale = layout.scaled() ? scale_value(nodes[layout.glu + 1]) : 1.f;
                // Standalone GLU inputs are always FP32, even when GEMM returns a narrow result.
                if (norm && config.narrow) {
                    pack_swiglu<<<unsigned((size + pack_threads - 1) / pack_threads), pack_threads, 0, stream>>>(
                        static_cast<const T*>(gate), static_cast<const T*>(up), packed, size, scale);
                } else if (size % projection_vector == 0 && (reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(up)) % alignof(float4) == 0) {
                    pack_swiglu4<<<unsigned((size / projection_vector + pack_threads - 1) / pack_threads), pack_threads, 0, stream>>>(
                        static_cast<const float4*>(gate), static_cast<const float4*>(up), reinterpret_cast<Pair*>(packed), size / projection_vector, scale);
                } else {
                    pack_swiglu<<<unsigned((size + pack_threads - 1) / pack_threads), pack_threads, 0, stream>>>(
                        static_cast<const float*>(gate), static_cast<const float*>(up), packed, size, scale);
                }
                if (cuda_last_error() != cuda_success || gemm(handle, w, packed, int(glu->ne[1]), output, stream, config) != GGML_STATUS_SUCCESS)
                    return GGML_STATUS_FAILED;
            }
            if (config.narrow) {
                const auto size = ggml_nelements(dst);
                widen<<<unsigned((size + pack_threads - 1) / pack_threads), pack_threads, 0, stream>>>(static_cast<const T*>(output), static_cast<float*>(dst->data), size);
                return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
            }
            return !alias || cuda_copy_async(dst->data, output, ggml_nbytes(dst), stream) == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
    }

    void register_bf16(ggml_backend_dev_t device) {
        const auto info = cuda_device_info(device);
        if (info.device < 0 || !ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_ext_gpu_blas_v1"))
            return;
        bool tiled = false;
#if defined(SD_CUDA_VENDOR_HIP)
        const HipProjectionCaps caps(info.device);
        if (!caps.bf16)
            return;
#elif !defined(SD_CUDA_VENDOR_MUSA)
        cudaDeviceProp props;
        if (cudaGetDeviceProperties(&props, info.device) != cuda_success || props.major < 8)
            return;
        tiled = props.major >= 8;
#endif
        static sd_bf16::Config configs[] = {{GGML_TYPE_BF16, false, false}, {GGML_TYPE_BF16, true, false}};
        ggml_ext_kernel_desc desc        = {};
        desc.user_data                   = &configs[tiled];
        desc.abi_version                 = GGML_EXT_ABI_VERSION;
        desc.name                        = "sd.swiglu_bf16_matmul." SD_CUDA_NAME ".v1";
        desc.op                          = GGML_OP_GLU;
        desc.priority                    = 200;
        desc.match                       = sd_bf16::match;
        desc.prepare                     = sd_bf16::prepare;
        desc.destroy                     = sd_bf16::destroy;
        desc.execute                     = sd_bf16::execute<CUDABFloat16, CUDABFloat162>;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        desc.name     = "sd.rms_affine_bf16_matmul." SD_CUDA_NAME ".v1";
        desc.op       = GGML_OP_RMS_NORM;
        desc.priority = 400;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
#if !defined(SD_CUDA_VENDOR_MUSA)
#if defined(SD_CUDA_VENDOR_HIP)
        if (!caps.rdna_wmma)
            return;
        const bool narrow = !caps.fp32_output;
#else
        constexpr bool narrow = true;
#endif
        static sd_bf16::Config fp16[] = {{GGML_TYPE_F16, false, false}, {GGML_TYPE_F16, false, true}};
        desc.user_data                = &fp16[narrow];
        desc.execute                  = sd_bf16::execute<half, half2>;
        desc.name                     = "sd.rms_affine_f16_matmul." SD_CUDA_NAME ".v1";
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        desc.name     = "sd.swiglu_f16_down." SD_CUDA_NAME ".v1";
        desc.op       = GGML_OP_GLU;
        desc.priority = 200;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
#endif
    }
}
