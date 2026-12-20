#include "core/ggml_extensions.h"
#include "runtime.h"

#if __CUDACC_VER_MAJOR__ >= 12

#include <algorithm>
#include <climits>
#include <cstring>
#include <initializer_list>
#include <map>
#include "sage_kernels.cuh"

static constexpr int sage_cuda_version = __CUDACC_VER_MAJOR__ * 1000 + __CUDACC_VER_MINOR__ * 10;

namespace sd_cuda {

    struct SageDevice {
        int cc;
        int compiled_cc;
        bool fp4;
    };

    static ggml_sage_attn_mode sage_mode(const SageDevice& device, ggml_sage_attn_mode requested) {
        if (requested != GGML_SAGE_ATTN_AUTO)
            return requested;
        if (device.fp4)
            return GGML_SAGE_ATTN_3;
        if (sage_cuda_version >= 12040 && device.cc >= 89 && device.compiled_cc >= 89) {
            if (sage_cuda_version >= 12080 && device.cc != 90)
                return GGML_SAGE_ATTN_2_PLUS_PLUS;
            return GGML_SAGE_ATTN_2;
        }
        return GGML_SAGE_ATTN_1;
    }

    static sage::Kernel sage_kernel(ggml_sage_attn_mode mode) {
        switch (mode) {
            case GGML_SAGE_ATTN_3:
                return sage::Kernel::Fp4;
            case GGML_SAGE_ATTN_2:
                return sage::Kernel::Fp8;
            case GGML_SAGE_ATTN_2_PLUS_PLUS:
                return sage::Kernel::Fp8PlusPlus;
            case GGML_SAGE_ATTN_INT8:
                return sage::Kernel::Int8;
            default:
                return sage::Kernel::Fp16Pv;
        }
    }

    static sage::Input sage_input(const ggml_tensor* t) {
        sage::Input input;
        input.data  = t->data;
        input.f16   = t->type == GGML_TYPE_F16;
        input.token = int64_t(t->nb[1] / t->nb[0]);
        input.head  = int64_t(t->nb[2] / t->nb[0]);
        input.batch = int64_t(t->nb[3] / t->nb[0]);
        return input;
    }

    static sage::Problem sage_problem(const ggml_tensor* dst, const SDSageAttentionParams& params) {
        const ggml_tensor* q    = dst->src[0];
        const ggml_tensor* k    = dst->src[1];
        const ggml_tensor* mask = dst->src[3];
        sage::Problem problem;
        problem.q        = sage_input(q);
        problem.k        = sage_input(k);
        problem.v        = sage_input(dst->src[2]);
        problem.out      = static_cast<float*>(dst->data);
        problem.head_dim = int(q->ne[0]);
        problem.lq       = int(q->ne[1]);
        problem.lk       = int(k->ne[1]);
        problem.hq       = int(q->ne[2]);
        problem.hk       = int(k->ne[2]);
        problem.batch    = int(q->ne[3]);
        problem.scale    = params.scale;
        problem.v_scale  = params.v_scale;
        if (mask) {
            problem.mask        = static_cast<const half*>(mask->data);
            problem.mask_class  = static_cast<const uint8_t*>(dst->src[4]->data);
            problem.mask_rows   = int(mask->ne[1]);
            problem.mask_planes = int(mask->ne[2]);
        }
        return problem;
    }

    static bool sage_supports(ggml_backend_dev_t, const ggml_tensor* op, void* user_data) {
        const auto& device = *static_cast<const SageDevice*>(user_data);
        SDSageAttentionParams params;
        if (!sd_ggml_sage_attn_describe(op, &params))
            return false;
        const auto mode = sage_mode(device, params.mode);
        const auto* q   = op->src[0];
        const auto* k   = op->src[1];
        const auto* v   = op->src[2];
        if (mode == GGML_SAGE_ATTN_INT8) {
            // The SM75 path splits each m16n8k32 INT8 MMA into four m8n8k16 instructions.
            // The kernel takes row maxima on raw QK sums, which needs a positive softmax scale.
            if (device.cc < 75 || device.compiled_cc < 75 || q->ne[0] > 256 || !(params.scale > 0.0f))
                return false;
        } else {
            if (device.cc < 80 || device.compiled_cc < 80 || op->src[3] || q->ne[0] > 128)
                return false;
            if (mode == GGML_SAGE_ATTN_3 && !device.fp4)
                return false;
            if (mode != GGML_SAGE_ATTN_1 && (sage_cuda_version < 12040 || device.cc < 89 || device.compiled_cc < 89))
                return false;
            if (mode == GGML_SAGE_ATTN_2_PLUS_PLUS && (sage_cuda_version < 12080 || device.cc == 90))
                return false;
        }
        for (const ggml_tensor* t : std::initializer_list<const ggml_tensor*>{q, k, v, op, op->src[3]}) {
            if (t && ggml_nelements(t) > INT_MAX)
                return false;
        }
        if ((reinterpret_cast<uintptr_t>(op->data) & 15) || q->ne[2] * q->ne[3] > 65535 || k->ne[2] * k->ne[3] > 65535)
            return false;
        const int64_t padded = sage::padded_head_dim(int(q->ne[0]));
        const int64_t tile   = mode == GGML_SAGE_ATTN_3 ? 128 : 64;
        return padded * GGML_PAD(k->ne[1], tile) * k->ne[2] * k->ne[3] <= INT_MAX && padded * GGML_PAD(q->ne[1], 128) * q->ne[2] * q->ne[3] <= INT_MAX;
    }

    static ggml_status sage_prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* workspace, void* user_data) {
        SDSageAttentionParams params;
        if (!sd_ggml_sage_attn_describe(nodes[0], &params))
            return GGML_STATUS_FAILED;
        const auto kernel = sage_kernel(sage_mode(*static_cast<const SageDevice*>(user_data), params.mode));
        *workspace        = sage::Workspace(sage_problem(nodes[0], params), kernel).size;
        return GGML_STATUS_SUCCESS;
    }

    static void sage_destroy(void*, void*) {}

    static ggml_status sage_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void* user_data) {
        ggml_ext_gpu_context context;
        if (!cuda_context(execution->backend, &context))
            return GGML_STATUS_FAILED;
        SDSageAttentionParams params;
        if (!sd_ggml_sage_attn_describe(nodes[0], &params))
            return GGML_STATUS_FAILED;
        const auto mode   = sage_mode(*static_cast<const SageDevice*>(user_data), params.mode);
        const auto kernel = sage_kernel(mode);
        auto* data        = static_cast<char*>(ggml_backend_buffer_get_base(execution->workspace));
        auto stream       = static_cast<cudaStream_t>(context.stream);
        const bool rotate = kernel == sage::Kernel::Int8 && sage::int8_attention_rotation;
        if (!sage::launch(stream, sage_problem(nodes[0], params), kernel, rotate, data))
            return GGML_STATUS_FAILED;
        return cudaGetLastError() == cudaSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    static bool mask_class_supports(ggml_backend_dev_t, const ggml_tensor* op, void*) {
        SDSageMaskClassParams params;
        return sd_ggml_sage_mask_class_describe(op, &params) && ggml_nelements(op->src[0]) <= INT_MAX &&
               op->ne[0] <= INT_MAX && op->ne[1] <= 65535 && op->ne[2] <= 65535;
    }

    static ggml_status mask_class_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void*) {
        ggml_ext_gpu_context context;
        if (!cuda_context(execution->backend, &context))
            return GGML_STATUS_FAILED;
        SDSageMaskClassParams params;
        const ggml_tensor* node = nodes[0];
        if (!sd_ggml_sage_mask_class_describe(node, &params))
            return GGML_STATUS_FAILED;
        const ggml_tensor* mask = node->src[0];
        sage::classify_mask(static_cast<cudaStream_t>(context.stream), static_cast<const half*>(mask->data), static_cast<uint8_t*>(node->data),
                            int(mask->ne[0]), int(mask->ne[1]), int(mask->ne[2]), params.block_rows);
        return cudaGetLastError() == cudaSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    void register_sage_attention(ggml_backend_dev_t device) {
        const auto info = cuda_device_info(device);
        if (info.device < 0)
            return;
        int previous;
        cudaDeviceProp properties;
        cudaFuncAttributes attributes;
        if (cudaGetDeviceProperties(&properties, info.device) != cudaSuccess || cudaGetDevice(&previous) != cudaSuccess ||
            cudaSetDevice(info.device) != cudaSuccess)
            return;
        const auto error = cudaFuncGetAttributes(&attributes, sage::sage_output);
        bool fp4         = false;
#if __CUDACC_VER_MAJOR__ * 1000 + __CUDACC_VER_MINOR__ * 10 >= 12080
        // A generic SM120 image has the same binaryVersion as SM120a but lacks NVFP4 MMA.
        if (error == cudaSuccess && properties.major == 12) {
            if (cudaMemcpyFromSymbol(&fp4, sage::fp4_compiled, sizeof(fp4)) != cudaSuccess)
                fp4 = false;
        }
#endif
        if (cudaSetDevice(previous) != cudaSuccess || error != cudaSuccess)
            return;
        // PTX compiled for an older target retains that target's instruction guards after JIT.
        static std::map<int, SageDevice> devices;
        auto& data                = devices[info.device];
        data                      = {properties.major * 10 + properties.minor, std::min(attributes.binaryVersion, attributes.ptxVersion), fp4};
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.sage_attn.cuda.v3";
        desc.op                   = GGML_OP_CUSTOM;
        desc.custom_op            = sd_ggml_sage_attn_op();
        desc.priority             = 100;
        desc.supports             = sage_supports;
        desc.prepare              = sage_prepare;
        desc.destroy              = sage_destroy;
        desc.execute              = sage_execute;
        desc.user_data            = &data;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));

        ggml_ext_kernel_desc classes = {};
        classes.abi_version          = GGML_EXT_ABI_VERSION;
        classes.name                 = "sd.sage_mask_class.cuda.v1";
        classes.op                   = GGML_OP_CUSTOM;
        classes.custom_op            = sd_ggml_sage_mask_class_op();
        classes.priority             = 100;
        classes.supports             = mask_class_supports;
        classes.execute              = mask_class_execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &classes, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }

}
#else
namespace sd_cuda {
    void register_sage_attention(ggml_backend_dev_t) {}
}
#endif
