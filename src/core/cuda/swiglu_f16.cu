#include "core/cuda/runtime.h"

#if defined(SD_CUDA_VENDOR_HIP)
#include <hipblas/hipblas.h>
#else
#include <cublas_v2.h>
#endif

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>

namespace SD_CUDA_NAMESPACE {

#if defined(SD_CUDA_VENDOR_HIP)
    using BlasHandle = hipblasHandle_t;
#else
    using BlasHandle = cublasHandle_t;
#endif

    static bool matrix(const ggml_tensor* tensor, ggml_type type) {
        return tensor && tensor->type == type && ggml_is_contiguous(tensor) && tensor->ne[2] == 1 &&
               tensor->ne[3] == 1 && ggml_nelements(tensor) > 0 && ggml_nelements(tensor) <= INT_MAX;
    }

    static bool projection(const ggml_tensor* mat) {
        return mat->op == GGML_OP_MUL_MAT && ggml_prec_get_acc(mat) == GGML_PREC_UNDEFINED &&
               matrix(mat, GGML_TYPE_F32) && !mat->view_src && matrix(mat->src[0], GGML_TYPE_F16) &&
               matrix(mat->src[1], GGML_TYPE_F32) && mat->ne[0] % 8 == 0 && mat->src[0]->ne[0] % 8 == 0;
    }

    static bool aligned(const ggml_tensor* tensor, size_t alignment) {
        size_t offset = 0;
        while (!tensor->data && tensor->view_src) {
            offset += tensor->view_offs;
            tensor = tensor->view_src;
        }
        return (reinterpret_cast<uintptr_t>(tensor->data) + offset) % alignment == 0;
    }

    static int swiglu_match(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void*) {
        static const bool disabled = [] {
            const char* fusion = std::getenv("GGML_CUDA_DISABLE_FUSION");
            return (fusion && std::atoi(fusion)) || std::getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
        }();
        auto* g = const_cast<ggml_cgraph*>(graph);
        if (disabled || first + 3 >= ggml_graph_n_nodes(g))
            return 0;
        const auto* w1  = ggml_graph_node(g, first);
        const auto* add = ggml_graph_node(g, first + 1);
        const auto* glu = ggml_graph_node(g, first + 2);
        const auto* w2  = ggml_graph_node(g, first + 3);
        if (!projection(w1) || !projection(w2) || w1->ne[1] < 128 || w1->ne[1] > 65535 ||
            add->op != GGML_OP_ADD || add->src[0] != w1 || !ggml_are_same_shape(w1, add) ||
            glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->op_params[1] != 0 ||
            glu->src[0] != add || glu->src[1] || w2->src[1] != glu)
            return 0;
        const auto* bias = add->src[1];
        return matrix(bias, GGML_TYPE_F32) && bias->ne[0] == w1->ne[0] && bias->ne[1] == 1 &&
                       aligned(bias, alignof(float2)) && aligned(w1->src[1], alignof(float4))
                   ? 4
                   : 0;
    }

    static size_t activation_half_count(ggml_tensor* const* nodes) {
        return GGML_PAD(size_t(std::max(ggml_nelements(nodes[0]->src[1]), ggml_nelements(nodes[2]))), 128);
    }

    static ggml_status swiglu_prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* workspace, void* user_data) {
        const bool fp32_result        = *static_cast<const bool*>(user_data);
        const size_t projection_bytes = fp32_result ? sizeof(float) * ggml_nelements(nodes[0])
                                                    : sizeof(half) * std::max(ggml_nelements(nodes[0]), ggml_nelements(nodes[3]));
        *workspace                    = sizeof(half) * activation_half_count(nodes) + projection_bytes;
        return GGML_STATUS_SUCCESS;
    }

    static void swiglu_destroy(void*, void*) {}

    static __global__ void f32_to_f16(const float4* src, half2* dst, int vectors) {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < vectors) {
            const float4 value = src[i];
            dst[2 * i]         = __floats2half2_rn(value.x, value.y);
            dst[2 * i + 1]     = __floats2half2_rn(value.z, value.w);
        }
    }

    static __global__ void f16_to_f32(const half2* src, float2* dst, int pairs) {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < pairs)
            dst[i] = __half22float2(src[i]);
    }

    static __device__ __forceinline__ float swiglu_bias(float gate, float up, float gate_bias, float up_bias) {
        gate = __fadd_rn(gate, gate_bias);
        up   = __fadd_rn(up, up_bias);
        return __fmul_rn(gate / (1.f + expf(-gate)), up);
    }

    static __device__ __forceinline__ float2 to_float2(half2 value) {
        return __half22float2(value);
    }
    static __device__ __forceinline__ float2 to_float2(float2 value) {
        return value;
    }

    template <typename Pair>
    static __global__ void swiglu_bias_f16(const Pair* src, const float2* bias, half2* dst, int pairs) {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= pairs)
            return;
        const size_t row       = size_t(blockIdx.y) * pairs;
        const float2 gate      = to_float2(src[2 * row + i]);
        const float2 up        = to_float2(src[2 * row + pairs + i]);
        const float2 gate_bias = bias[i];
        const float2 up_bias   = bias[pairs + i];
        dst[row + i]           = __floats2half2_rn(swiglu_bias(gate.x, up.x, gate_bias.x, up_bias.x),
                                                   swiglu_bias(gate.y, up.y, gate_bias.y, up_bias.y));
    }

    static bool gemm_f16(BlasHandle handle, const ggml_tensor* mat, const half* input, void* output, bool fp32_result) {
        const auto* weight = mat->src[0];
        const int n = int(mat->ne[0]), rows = int(mat->ne[1]), k = int(weight->ne[0]);
        const half alpha = __float2half(1.f), beta = __float2half(0.f);
#if defined(SD_CUDA_VENDOR_HIP)
#if HIP_VERSION >= 60500000 || defined(HIPBLAS_V2)
        constexpr auto f32_compute = HIPBLAS_COMPUTE_32F, f16_compute = HIPBLAS_COMPUTE_16F;
#else
        constexpr auto f32_compute = HIPBLAS_R_32F, f16_compute = HIPBLAS_R_16F;
#endif
#if HIP_VERSION >= 70000000 || defined(HIPBLAS_V2)
        constexpr auto f32_type = HIP_R_32F, f16_type = HIP_R_16F;
#else
        constexpr auto f32_type = HIPBLAS_R_32F, f16_type = HIPBLAS_R_16F;
#endif
        const float alpha_f32 = 1.f, beta_f32 = 0.f;
        const void* a = fp32_result ? static_cast<const void*>(&alpha_f32) : static_cast<const void*>(&alpha);
        const void* b = fp32_result ? static_cast<const void*>(&beta_f32) : static_cast<const void*>(&beta);
        return hipblasGemmEx(handle, HIPBLAS_OP_T, HIPBLAS_OP_N, n, rows, k, a, weight->data, f16_type, k,
                             input, f16_type, k, b, output, fp32_result ? f32_type : f16_type, n,
                             fp32_result ? f32_compute : f16_compute, HIPBLAS_GEMM_DEFAULT) == HIPBLAS_STATUS_SUCCESS;
#else
        GGML_ASSERT(!fp32_result);
        return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k, &alpha, weight->data, CUDA_R_16F, k,
                            input, CUDA_R_16F, k, &beta, output, CUDA_R_16F, n, CUBLAS_COMPUTE_16F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
#endif
    }

    static ggml_status swiglu_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void* user_data) {
        ggml_ext_gpu_context context;
        if (!cuda_context(execution->backend, &context))
            return GGML_STATUS_FAILED;
        const auto reg    = ggml_backend_dev_backend_reg(ggml_backend_get_device(execution->backend));
        const auto query  = reinterpret_cast<ggml_ext_gpu_blas_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_gpu_blas_v1"));
        const auto handle = query ? static_cast<BlasHandle>(query(execution->backend)) : nullptr;
        if (!handle)
            return GGML_STATUS_FAILED;

        const bool fp32_result = *static_cast<const bool*>(user_data);
        const auto stream      = static_cast<CUDAStream>(context.stream);
        auto* activation       = static_cast<half*>(ggml_backend_buffer_get_base(execution->workspace));
        auto* projection       = activation + activation_half_count(nodes);
        const auto* input      = nodes[0]->src[1];
        auto* dst              = nodes[3];
        constexpr int block    = 256;
        const int vectors      = int(ggml_nelements(input) / 4);
        f32_to_f16<<<(vectors + block - 1) / block, block, 0, stream>>>(
            static_cast<const float4*>(input->data), reinterpret_cast<half2*>(activation), vectors);
        if (cuda_last_error() != cuda_success || !gemm_f16(handle, nodes[0], activation, projection, fp32_result))
            return GGML_STATUS_FAILED;

        // Apply bias and SwiGLU in FP32 to the native GEMM's rounded output.
        const int gate_pairs = int(nodes[2]->ne[0] / 2);
        const dim3 grid((gate_pairs + block - 1) / block, unsigned(dst->ne[1]));
        const auto* bias = static_cast<const float2*>(nodes[1]->src[1]->data);
        auto* packed     = reinterpret_cast<half2*>(activation);
        if (fp32_result) {
            swiglu_bias_f16<<<grid, block, 0, stream>>>(reinterpret_cast<const float2*>(projection), bias, packed, gate_pairs);
        } else {
            swiglu_bias_f16<<<grid, block, 0, stream>>>(reinterpret_cast<const half2*>(projection), bias, packed, gate_pairs);
        }
        void* output = fp32_result ? dst->data : projection;
        if (cuda_last_error() != cuda_success || !gemm_f16(handle, dst, activation, output, fp32_result))
            return GGML_STATUS_FAILED;
        if (fp32_result)
            return GGML_STATUS_SUCCESS;

        const int out_pairs = int(ggml_nelements(dst) / 2);
        f16_to_f32<<<(out_pairs + block - 1) / block, block, 0, stream>>>(
            reinterpret_cast<const half2*>(projection), static_cast<float2*>(dst->data), out_pairs);
        return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    void register_swiglu_f16(ggml_backend_dev_t device) {
        const auto info = cuda_device_info(device);
        if (info.device < 0 || !ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_ext_gpu_blas_v1"))
            return;
        bool fp32_result = false;
#if defined(SD_CUDA_VENDOR_HIP)
        hipDeviceProp_t props;
        if (hipGetDeviceProperties(&props, info.device) != hipSuccess || std::strncmp(props.gcnArchName, "gfx", 3))
            return;
        char* suffix;
        const auto arch = std::strtoul(props.gcnArchName + 3, &suffix, 16);
        if (arch < 0x803 || (*suffix && *suffix != ':'))
            return;
        // Match ggml's FP32 result path on CDNA and gfx1200+ (gfx909/gfx90c are GCN APUs).
        fp32_result = arch >= 0x1200 || (arch >= 0x908 && arch < 0x1010 && arch != 0x909 && arch != 0x90c);
#else
        cudaDeviceProp props;
        if (cudaGetDeviceProperties(&props, info.device) != cudaSuccess || props.major < 8)
            return;
#endif
        static bool fp32_modes[]  = {false, true};
        ggml_ext_kernel_desc desc = {};
        desc.user_data            = &fp32_modes[fp32_result];
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.swiglu_f16_matmul." SD_CUDA_NAME ".v1";
        desc.op                   = GGML_OP_MUL_MAT;
        desc.priority             = 200;
        desc.match                = swiglu_match;
        desc.prepare              = swiglu_prepare;
        desc.destroy              = swiglu_destroy;
        desc.execute              = swiglu_execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }

}
