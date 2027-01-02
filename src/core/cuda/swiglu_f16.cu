#include "bf16.h"
#include "convrot_kernel.h"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>

namespace SD_CUDA_NAMESPACE {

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

    static bool projection(const ggml_tensor* mat, ggml_type weight, bool batched, bool fp32_acc = false) {
        return mat->op == GGML_OP_MUL_MAT && (ggml_prec_get_acc(mat) == GGML_PREC_UNDEFINED || (fp32_acc && ggml_prec_get_acc(mat) == GGML_PREC_F32)) &&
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

    static bool projection_disabled() {
        static const bool disabled = [] {
            const char* fusion = std::getenv("GGML_CUDA_DISABLE_FUSION");
            return (fusion && std::atoi(fusion)) || std::getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
        }();
        return disabled;
    }

    static bool shared_projection(ggml_backend_dev_t, const ggml_tensor* mat, void*) {
#if defined(SD_CUDA_VENDOR_CUDA)
        // Leave ggml's small FP32-output MMVF/MMF kernels in place (ggml_cuda_should_use_mmf).
        constexpr int max_mmf_columns = 16;
        if (mat->ne[1] <= max_mmf_columns)
            return false;
#endif
        return !projection_disabled() && !ggml_is_matrix(mat) && projection(mat, GGML_TYPE_F16, true) &&
               aligned(mat->src[1], alignof(float4)) && aligned(mat->src[0], alignof(half2));
    }

    static int shared_projection_cast(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void* data) {
        auto* g = const_cast<ggml_cgraph*>(graph);
        if (first + 1 >= ggml_graph_n_nodes(g))
            return 0;
        const auto* mat  = ggml_graph_node(g, first);
        const auto* cast = ggml_graph_node(g, first + 1);
        return cast->op == GGML_OP_CPY && cast->src[0] == mat && cast->src[1] == cast && !cast->view_src &&
                       matrix(cast, GGML_TYPE_F16, true) && ggml_are_same_shape(mat, cast) && aligned(cast, alignof(half2)) &&
                       shared_projection(device, mat, data)
                   ? 2
                   : 0;
    }

    template <ggml_type Weight, ggml_glu_op Op = GGML_GLU_OP_SWIGLU>
    static int glu_match(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void* user_data) {
        auto* g                = const_cast<ggml_cgraph*>(graph);
        constexpr int min_rows = 128;
        if (projection_disabled() || first + GLUNodes::Down >= ggml_graph_n_nodes(g))
            return 0;
        const auto* w1             = ggml_graph_node(g, first + GLUNodes::Input);
        const auto* add            = ggml_graph_node(g, first + GLUNodes::Bias);
        const auto* glu            = ggml_graph_node(g, first + GLUNodes::Glu);
        const auto* w2             = ggml_graph_node(g, first + GLUNodes::Down);
        constexpr bool allow_batch = Op == GGML_GLU_OP_GEGLU;
        const bool fp32_down       = allow_batch && *static_cast<const bool*>(user_data);
        if (!projection(w1, Weight, allow_batch) || !projection(w2, Weight, allow_batch, fp32_down) ||
            w1->ne[1] < min_rows || ggml_nrows(w1) > max_grid_yz ||
            add->op != GGML_OP_ADD || add->src[0] != w1 || !ggml_are_same_shape(w1, add) ||
            glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != Op || glu->op_params[1] != int(Op == GGML_GLU_OP_GEGLU) ||
            glu->src[0] != add || glu->src[1] || w2->src[1] != glu)
            return 0;
        if (allow_batch && size_t(glu->ne[0]) * sizeof(float) + sd_convrot::reduction_bytes > cuda_device_info(device).shared_memory)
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

    static size_t projection_elements(ggml_tensor* const* nodes) {
        const auto* up = nodes[GLUNodes::Input];
        auto elements  = ggml_nelements(up);
#if defined(SD_CUDA_VENDOR_HIP)
        // Chunk the wider hipBLAS output. CUDA keeps the batched up projection for FP16 rounding.
        if (ggml_get_glu_op(nodes[GLUNodes::Glu]) == GGML_GLU_OP_GEGLU)
            elements = up->ne[0] * up->ne[1];
#endif
        return std::max(elements, ggml_nelements(nodes[GLUNodes::Down]));
    }

    static size_t projection_bytes(ggml_tensor* const* nodes, bool fp32_result) {
        return projection_elements(nodes) * (fp32_result ? sizeof(float) : sizeof(half));
    }

    static ggml_status glu_prepare(ggml_backend_t, ggml_tensor* const* nodes, int count, void**, size_t* workspace, void* user_data) {
        if (count == 1 || nodes[count - 1]->op == GGML_OP_CPY) {
            *workspace = ggml_nelements(nodes[0]->src[1]) * sizeof(half);
            return GGML_STATUS_SUCCESS;
        }
        const bool fp32_result = *static_cast<const bool*>(user_data);
        *workspace             = activation_bytes(nodes) + projection_bytes(nodes, fp32_result);
        if (ggml_get_glu_op(nodes[GLUNodes::Glu]) == GGML_GLU_OP_GEGLU)
            *workspace += ggml_nrows(nodes[GLUNodes::Down]) * sizeof(float);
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
    static __device__ __forceinline__ float2 to_float2(CUDABFloat162 value) {
        return __bfloat1622float2(value);
    }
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

    template <typename Input>
    static __global__ void pack_geglu_rows(const Input* src, const float2* bias, half2* dst, float* scales, int pairs) {
        using namespace sd_convrot;
        extern __shared__ float2 values[];
        __shared__ float maxima[logical_warp];
        const int lane = threadIdx.x % logical_warp;
        const int row  = blockIdx.x * pairs;
        float peak     = 0.f;
        for (int i = threadIdx.x; i < pairs; i += blockDim.x) {
            const float2 a = to_float2(src[2 * row + i]), b = to_float2(src[2 * row + pairs + i]);
            const float2 u = bias[i], v = bias[pairs + i];
            const float x = glu_bias<GGML_GLU_OP_GEGLU>(a.x, b.x, u.x, v.x);
            const float y = glu_bias<GGML_GLU_OP_GEGLU>(a.y, b.y, u.y, v.y);
            values[i]     = make_float2(x, y);
            peak          = fmaxf(peak, fmaxf(fabsf(x), fabsf(y)));
        }
        peak = warp_reduce_max<logical_warp>(peak);
        if (!lane)
            maxima[threadIdx.x / logical_warp] = peak;
        __syncthreads();
        peak                 = warp_reduce_max<logical_warp>(lane < blockDim.x / logical_warp ? maxima[lane] : 0.f);
        const unsigned shift = geglu_shift(peak);
        const float scale    = shift ? ldexpf(1.f, int(shift)) : 1.f;
        if (!threadIdx.x)
            scales[blockIdx.x] = scale;
        for (int i = threadIdx.x; i < pairs; i += blockDim.x)
            dst[row + i] = __floats2half2_rn(values[i].x / scale, values[i].y / scale);
    }

    template <typename Input>
    static __global__ void restore_geglu_rows(const Input* src, float* dst, const float* scales, int width) {
        const float scale = scales[blockIdx.x];
        if (scale == 1.f && static_cast<const void*>(src) == dst)
            return;
        const int row = blockIdx.x * width;
        for (int i = threadIdx.x; i < width; i += blockDim.x)
            dst[row + i] = float(src[row + i]) * scale;
    }

    static bool glu_gemm(void* handle, const ggml_tensor* mat, const void* input, void* output, bool fp32_result, bool cast = false) {
        const auto acc = cast && fp32_result ? GGML_PREC_F32 : GGML_PREC_UNDEFINED;
        return sd_bf16::blas_gemm(handle, mat->src[0], input, int(mat->ne[1]), output, cast || !fp32_result,
                                  acc, int(mat->ne[2] * mat->ne[3])) == GGML_STATUS_SUCCESS;
    }

    template <typename Pair, ggml_glu_op Op = GGML_GLU_OP_SWIGLU>
    static ggml_status glu_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int count, void*, void* user_data) {
        ggml_ext_gpu_context context;
        if (!cuda_context(execution->backend, &context))
            return GGML_STATUS_FAILED;
        const auto reg    = ggml_backend_dev_backend_reg(ggml_backend_get_device(execution->backend));
        const auto query  = reinterpret_cast<ggml_ext_gpu_blas_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_gpu_blas_v1"));
        const auto handle = query ? query(execution->backend) : nullptr;
        if (!handle)
            return GGML_STATUS_FAILED;

        const bool fp32_result = *static_cast<const bool*>(user_data);
        const auto stream      = static_cast<CUDAStream>(context.stream);
        auto* activation       = static_cast<Pair*>(execution->scratch ? execution->scratch->data : ggml_backend_buffer_get_base(execution->workspace));
        const auto* input      = nodes[GLUNodes::Input]->src[1];
        constexpr int block    = 256;
        const int vectors      = int(ggml_nelements(input) / projection_vector);
        pack_input<<<(vectors + block - 1) / block, block, 0, stream>>>(
            static_cast<const float4*>(input->data), activation, vectors);
        if (cuda_last_error() != cuda_success)
            return GGML_STATUS_FAILED;
        const bool cast = nodes[count - 1]->op == GGML_OP_CPY;
        if (count == 1 || cast)
            return glu_gemm(handle, nodes[0], activation, nodes[count - 1]->data, fp32_result, cast)
                       ? GGML_STATUS_SUCCESS
                       : GGML_STATUS_FAILED;
        auto* projection = activation + activation_bytes(nodes) / sizeof(Pair);
        auto* dst        = nodes[GLUNodes::Down];

        // Apply bias and GLU in FP32 to the native GEMM's rounded output.
        const int gate_pairs = int(nodes[GLUNodes::Glu]->ne[0] / 2);
        const dim3 grid((gate_pairs + block - 1) / block, unsigned(ggml_nrows(dst)));
        const auto* bias = static_cast<const float2*>(nodes[GLUNodes::Bias]->src[1]->data);
        // The first projection is dead after packing GLU, so it can hold an aliased result.
        void* output = fp32_result && !projection_overlaps_weight(dst) ? dst->data : projection;
        if constexpr (Op == GGML_GLU_OP_GEGLU) {
            const auto* up     = nodes[GLUNodes::Input];
            const int in_pairs = int(input->ne[0] / 2);
            const int capacity = int(projection_elements(nodes) / up->ne[0]);
            auto* scales       = reinterpret_cast<float*>(reinterpret_cast<char*>(projection) + projection_bytes(nodes, fp32_result));
            // Fill the space reserved for one up projection or the full down projection.
            // Expanding the packed input from the end keeps unread rows intact.
            for (int remaining = int(grid.y); remaining > 0;) {
                const int rows    = std::min(remaining, capacity);
                const int row     = gate_pairs > in_pairs ? remaining - rows : int(grid.y) - remaining;
                const int batches = rows == int(grid.y) ? int(up->ne[2] * up->ne[3]) : 1;
                if (sd_bf16::blas_gemm(handle, up->src[0], activation + row * in_pairs, rows / batches, projection,
                                       !fp32_result, GGML_PREC_UNDEFINED, batches) != GGML_STATUS_SUCCESS)
                    return GGML_STATUS_FAILED;
                const size_t shared = gate_pairs * sizeof(float2);
                if (fp32_result)
                    pack_geglu_rows<<<rows, block, shared, stream>>>(reinterpret_cast<const float2*>(projection), bias, activation + row * gate_pairs, scales + row, gate_pairs);
                else
                    pack_geglu_rows<<<rows, block, shared, stream>>>(projection, bias, activation + row * gate_pairs, scales + row, gate_pairs);
                if (cuda_last_error() != cuda_success)
                    return GGML_STATUS_FAILED;
                remaining -= rows;
            }
            if (!glu_gemm(handle, dst, activation, output, fp32_result))
                return GGML_STATUS_FAILED;
            if (fp32_result)
                restore_geglu_rows<<<grid.y, block, 0, stream>>>(static_cast<const float*>(output), static_cast<float*>(dst->data), scales, int(dst->ne[0]));
            else
                restore_geglu_rows<<<grid.y, block, 0, stream>>>(static_cast<const half*>(output), static_cast<float*>(dst->data), scales, int(dst->ne[0]));
            return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
        if (!glu_gemm(handle, nodes[GLUNodes::Input], activation, projection, fp32_result))
            return GGML_STATUS_FAILED;
        if (fp32_result) {
            pack_glu_bias<Op><<<grid, block, 0, stream>>>(reinterpret_cast<const float2*>(projection), bias, activation, gate_pairs);
        } else {
            pack_glu_bias<Op><<<grid, block, 0, stream>>>(projection, bias, activation, gate_pairs);
        }
        if (cuda_last_error() != cuda_success || !glu_gemm(handle, dst, activation, output, fp32_result))
            return GGML_STATUS_FAILED;
        if (fp32_result)
            return output == dst->data || cuda_copy_async(dst->data, output, ggml_nbytes(dst), stream) == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;

        const int out_pairs = int(ggml_nelements(dst) / 2);
        unpack_output<<<(out_pairs + block - 1) / block, block, 0, stream>>>(
            projection, static_cast<float2*>(dst->data), out_pairs);
        return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

#if defined(SD_CUDA_VENDOR_CUDA)
    static bool configure_geglu(const ggml_ext_gpu_device_info& info) {
        // ggml reports the opt-in limit, which can exceed the default per-block allocation.
        int previous;
        if (info.shared_memory <= sd_convrot::reduction_bytes ||
            cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(info.device) != cudaSuccess)
            return false;
        const auto status = cuda_set_shared_memory(pack_geglu_rows<half2>, int(info.shared_memory - sd_convrot::reduction_bytes));
        return cudaSetDevice(previous) == cudaSuccess && status == cudaSuccess;
    }
#endif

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
        constexpr uint32_t flags  = GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE | GGML_EXT_KERNEL_GRAPH_SCRATCH;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, flags));
#if defined(SD_CUDA_VENDOR_HIP)
        if (!caps.rdna_wmma)
            return;
        const bool geglu         = fp32_result;
        const bool shared_weight = fp32_result;
#else
        const bool geglu             = configure_geglu(info);
        constexpr bool shared_weight = true;
#endif
        if (geglu) {
            desc.name    = "sd.geglu_f16_matmul." SD_CUDA_NAME ".v1";
            desc.match   = glu_match<GGML_TYPE_F16, GGML_GLU_OP_GEGLU>;
            desc.execute = glu_execute<half2, GGML_GLU_OP_GEGLU>;
            GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, flags));
        }
        if (shared_weight) {
            auto shared    = desc;
            shared.name    = "sd.shared_f16_matmul." SD_CUDA_NAME ".v1";
            shared.match   = shared_projection_cast;
            shared.execute = glu_execute<half2>;
            // Standalone matmul writes FP32. Narrow GEMMs require a following cast.
            shared.supports = fp32_result ? shared_projection : nullptr;
            GGML_ASSERT(ggml_ext_register_kernel_ex(device, &shared, flags));
        }
#if defined(SD_CUDA_VENDOR_CUDA)
        desc.user_data = &fp32_modes[true];
#endif
        desc.name    = "sd.swiglu_bias_bf16_matmul." SD_CUDA_NAME ".v1";
        desc.match   = glu_match<GGML_TYPE_BF16>;
        desc.execute = glu_execute<CUDABFloat162>;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, flags));
    }

}
