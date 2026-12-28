#include "bf16.h"
#include "convrot_kernel.h"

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

    struct GLUNodes {
        enum { Input,
               Bias,
               Glu,
               Down,
               Count };
    };

    static bool matrix(const ggml_tensor* tensor, ggml_type type, bool batched = false) {
        return tensor && tensor->type == type && ggml_is_contiguous(tensor) && (batched || ggml_is_matrix(tensor)) &&
               ggml_nelements(tensor) > 0 && ggml_nelements(tensor) <= INT_MAX;
    }

    static bool projection(const ggml_tensor* mat, ggml_type weight, bool batched) {
        return mat->op == GGML_OP_MUL_MAT && ggml_prec_get_acc(mat) == GGML_PREC_UNDEFINED &&
               ggml_prec_get_src(mat, 1) == GGML_PREC_UNDEFINED && matrix(mat, GGML_TYPE_F32, batched) &&
               !mat->src[2] && !mat->src[3] && !mat->view_src && matrix(mat->src[0], weight) &&
               matrix(mat->src[1], GGML_TYPE_F32, batched) && mat->ne[0] % 8 == 0 && mat->src[0]->ne[0] % 8 == 0;
    }

    static bool aligned(const ggml_tensor* tensor, size_t alignment) {
        size_t offset = 0;
        while (!tensor->data && tensor->view_src) {
            offset += tensor->view_offs;
            tensor = tensor->view_src;
        }
        return (reinterpret_cast<uintptr_t>(tensor->data) + offset) % alignment == 0;
    }

    template <ggml_type Weight, ggml_glu_op Op = GGML_GLU_OP_SWIGLU>
    static int glu_match(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void*) {
        static const bool disabled = [] {
            const char* fusion = std::getenv("GGML_CUDA_DISABLE_FUSION");
            return (fusion && std::atoi(fusion)) || std::getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
        }();
        auto* g                = const_cast<ggml_cgraph*>(graph);
        constexpr int min_rows = 128;
        if (disabled || first + GLUNodes::Down >= ggml_graph_n_nodes(g))
            return 0;
        const auto* w1             = ggml_graph_node(g, first + GLUNodes::Input);
        const auto* add            = ggml_graph_node(g, first + GLUNodes::Bias);
        const auto* glu            = ggml_graph_node(g, first + GLUNodes::Glu);
        const auto* w2             = ggml_graph_node(g, first + GLUNodes::Down);
        constexpr bool allow_batch = Op == GGML_GLU_OP_GEGLU;
        if (!projection(w1, Weight, allow_batch) || !projection(w2, Weight, allow_batch) ||
            w1->ne[1] < min_rows || ggml_nrows(w1) > max_grid_yz ||
            add->op != GGML_OP_ADD || add->src[0] != w1 || !ggml_are_same_shape(w1, add) ||
            glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != Op || glu->op_params[1] != int(Op == GGML_GLU_OP_GEGLU) ||
            glu->src[0] != add || glu->src[1] || w2->src[1] != glu)
            return 0;
        const auto* bias = add->src[1];
        return matrix(bias, GGML_TYPE_F32) && bias->ne[0] == w1->ne[0] && bias->ne[1] == 1 &&
                       aligned(bias, alignof(float2)) && aligned(w1->src[1], alignof(float4))
                   ? GLUNodes::Count
                   : 0;
    }

    static size_t activation_bytes(ggml_tensor* const* nodes) {
        const auto elements = std::max(ggml_nelements(nodes[GLUNodes::Input]->src[1]), ggml_nelements(nodes[GLUNodes::Glu]));
        return GGML_PAD(size_t(elements) * sizeof(half), projection_alignment);
    }

    static ggml_status glu_prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* workspace, void* user_data) {
        const bool fp32_result        = *static_cast<const bool*>(user_data);
        const size_t projection_bytes = (fp32_result ? sizeof(float) : sizeof(half)) *
                                        std::max(ggml_nelements(nodes[GLUNodes::Input]), ggml_nelements(nodes[GLUNodes::Down]));
        *workspace = activation_bytes(nodes) + projection_bytes;
        return GGML_STATUS_SUCCESS;
    }

    static void glu_destroy(void*, void*) {}

    template <typename Pair>
    static __global__ void pack_input(const float4* src, Pair* dst, int vectors) {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < vectors) {
            const float4 value = src[i];
            dst[2 * i]         = pack_activation_pair<Pair>(value.x, value.y);
            dst[2 * i + 1]     = pack_activation_pair<Pair>(value.z, value.w);
        }
    }

    template <ggml_glu_op Op>
    static __device__ __forceinline__ float glu_bias(float first, float second, float first_bias, float second_bias) {
        first  = __fadd_rn(first, first_bias);
        second = __fadd_rn(second, second_bias);
        if constexpr (Op == GGML_GLU_OP_GEGLU) {
            // Match ggml_geglu_swapped: the second half is the GELU gate.
            return __fmul_rn(sd_convrot::gelu_tanh(second), first);
        }
        return __fmul_rn(first / (1.f + expf(-first)), second);
    }

    static __device__ __forceinline__ float2 to_float2(half2 value) {
        return __half22float2(value);
    }
#if defined(SD_CUDA_VENDOR_HIP)
    static __device__ __forceinline__ float2 to_float2(CUDABFloat162 value) {
        return __bfloat1622float2(value);
    }
#endif
    static __device__ __forceinline__ float2 to_float2(float2 value) {
        return value;
    }

    template <typename Pair>
    static __global__ void unpack_output(const Pair* src, float2* dst, int pairs) {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < pairs)
            dst[i] = to_float2(src[i]);
    }

    template <ggml_glu_op Op, typename Input, typename Pair>
    static __global__ void pack_glu_bias(const Input* src, const float2* bias, Pair* dst, int pairs) {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= pairs)
            return;
        const size_t row    = size_t(blockIdx.y) * pairs;
        const float2 a      = to_float2(src[2 * row + i]);
        const float2 b      = to_float2(src[2 * row + pairs + i]);
        const float2 bias_a = bias[i];
        const float2 bias_b = bias[pairs + i];
        dst[row + i]        = pack_activation_pair<Pair>(glu_bias<Op>(a.x, b.x, bias_a.x, bias_b.x),
                                                  glu_bias<Op>(a.y, b.y, bias_a.y, bias_b.y));
    }

    static bool glu_gemm(BlasHandle handle, const ggml_tensor* mat, const void* input, void* output, bool fp32_result) {
        const auto* weight = mat->src[0];
#if defined(SD_CUDA_VENDOR_HIP)
        return sd_bf16::hip_gemm(handle, weight, input, int(mat->ne[1]), output, !fp32_result) == GGML_STATUS_SUCCESS;
#else
        const int n = int(mat->ne[0]), rows = int(mat->ne[1]), k = int(weight->ne[0]);
        const half alpha = __float2half(1.f), beta = __float2half(0.f);
        GGML_ASSERT(!fp32_result);
        const int batches = int(mat->ne[2] * mat->ne[3]);
        if (batches > 1) {
            // Broadcast the same weight over batches, preserving the original GEMM dimensions.
            return cublasGemmStridedBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k,
                                              &alpha, weight->data, CUDA_R_16F, k, 0,
                                              input, CUDA_R_16F, k, k * rows, &beta, output, CUDA_R_16F, n, n * rows,
                                              batches, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
        }
        return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k, &alpha, weight->data, CUDA_R_16F, k,
                            input, CUDA_R_16F, k, &beta, output, CUDA_R_16F, n, CUBLAS_COMPUTE_16F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
#endif
    }

    template <typename Pair, ggml_glu_op Op = GGML_GLU_OP_SWIGLU>
    static ggml_status glu_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void* user_data) {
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
        auto* activation       = static_cast<Pair*>(execution->scratch ? execution->scratch->data : ggml_backend_buffer_get_base(execution->workspace));
        auto* projection       = activation + activation_bytes(nodes) / sizeof(Pair);
        const auto* input      = nodes[GLUNodes::Input]->src[1];
        auto* dst              = nodes[GLUNodes::Down];
        constexpr int block    = 256;
        const int vectors      = int(ggml_nelements(input) / projection_vector);
        pack_input<<<(vectors + block - 1) / block, block, 0, stream>>>(
            static_cast<const float4*>(input->data), activation, vectors);
        if (cuda_last_error() != cuda_success || !glu_gemm(handle, nodes[GLUNodes::Input], activation, projection, fp32_result))
            return GGML_STATUS_FAILED;

        // Apply bias and GLU in FP32 to the native GEMM's rounded output.
        const int gate_pairs = int(nodes[GLUNodes::Glu]->ne[0] / 2);
        const dim3 grid((gate_pairs + block - 1) / block, unsigned(ggml_nrows(dst)));
        const auto* bias = static_cast<const float2*>(nodes[GLUNodes::Bias]->src[1]->data);
        if (fp32_result) {
            pack_glu_bias<Op><<<grid, block, 0, stream>>>(reinterpret_cast<const float2*>(projection), bias, activation, gate_pairs);
        } else {
            pack_glu_bias<Op><<<grid, block, 0, stream>>>(projection, bias, activation, gate_pairs);
        }
        // The first projection is dead after packing GLU, so it can hold an aliased result.
        void* output = fp32_result && !projection_overlaps_weight(dst) ? dst->data : projection;
        if (cuda_last_error() != cuda_success || !glu_gemm(handle, dst, activation, output, fp32_result))
            return GGML_STATUS_FAILED;
        if (fp32_result)
            return output == dst->data || cuda_copy_async(dst->data, output, ggml_nbytes(dst), stream) == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;

        const int out_pairs = int(ggml_nelements(dst) / 2);
        unpack_output<<<(out_pairs + block - 1) / block, block, 0, stream>>>(
            projection, static_cast<float2*>(dst->data), out_pairs);
        return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    void register_swiglu_f16(ggml_backend_dev_t device) {
        const auto info = cuda_device_info(device);
        if (info.device < 0 || !ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_ext_gpu_blas_v1"))
            return;
        bool fp32_result = false;
#if defined(SD_CUDA_VENDOR_HIP)
        const HipProjectionCaps caps(info.device);
        if (!caps.fp16)
            return;
        fp32_result = caps.fp32_output;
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
        desc.match                = glu_match<GGML_TYPE_F16>;
        desc.prepare              = glu_prepare;
        desc.destroy              = glu_destroy;
        desc.execute              = glu_execute<half2>;
        constexpr uint32_t flags = GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE | GGML_EXT_KERNEL_GRAPH_SCRATCH;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, flags));
#if defined(SD_CUDA_VENDOR_CUDA)
        desc.name    = "sd.geglu_f16_matmul.cuda.v1";
        desc.match   = glu_match<GGML_TYPE_F16, GGML_GLU_OP_GEGLU>;
        desc.execute = glu_execute<half2, GGML_GLU_OP_GEGLU>;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, flags));
#elif defined(SD_CUDA_VENDOR_HIP)
        if (caps.rdna_wmma) {
            desc.name    = "sd.swiglu_bias_bf16_matmul.hip.v1";
            desc.match   = glu_match<GGML_TYPE_BF16>;
            desc.execute = glu_execute<CUDABFloat162>;
            GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, flags));
        }
#endif
    }

}
