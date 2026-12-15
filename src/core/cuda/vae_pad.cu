#include "core/cuda/runtime.h"
#include "core/ggml_extensions.h"

namespace SD_CUDA_NAMESPACE {

    static __global__ void vae_pad_3d(const float* src, float* dst, int width, int height, int frames, int out_width, int out_height, int out_frames, SDVAEPad3DParams pad) {
        const int x = blockIdx.x * blockDim.x + threadIdx.x;
        const int y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= out_width || y >= out_height)
            return;
        const int plane  = blockIdx.z;
        const int frame  = plane % out_frames - pad.front;
        const size_t out = (size_t(plane) * out_height + y) * out_width + x;
        if (frame < 0) {
            dst[out] = 0.f;
            return;
        }

        int src_x         = x - pad.left;
        int src_y         = y - pad.top;
        src_x             = src_x < 0 ? 1 : src_x == width ? width - 2
                                                           : src_x;
        src_y             = src_y < 0 ? 1 : src_y == height ? height - 2
                                                            : src_y;
        const int channel = plane / out_frames;
        dst[out]          = src[((size_t(channel) * frames + frame) * height + src_y) * width + src_x];
    }

    static bool vae_pad_supports(ggml_backend_dev_t, const ggml_tensor* dst, void*) {
        SDVAEPad3DParams pad;
        return sd_ggml_vae_pad_3d_describe(dst, &pad) &&
               dst->ne[0] < INT32_MAX - 32 && dst->ne[1] <= 65535 && dst->ne[2] <= 65535 / dst->ne[3];
    }

    static ggml_status vae_pad_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void*) {
        ggml_ext_gpu_context context;
        auto* dst = nodes[0];
        SDVAEPad3DParams pad;
        if (!cuda_context(execution->backend, &context) || !sd_ggml_vae_pad_3d_describe(dst, &pad))
            return GGML_STATUS_FAILED;

        const auto* src = dst->src[0];
        const dim3 block(32, 8);
        const dim3 grid((dst->ne[0] + block.x - 1) / block.x, (dst->ne[1] + block.y - 1) / block.y, dst->ne[2] * dst->ne[3]);
        vae_pad_3d<<<grid, block, 0, static_cast<CUDAStream>(context.stream)>>>(
            static_cast<const float*>(src->data), static_cast<float*>(dst->data), int(src->ne[0]), int(src->ne[1]), int(src->ne[2]),
            int(dst->ne[0]), int(dst->ne[1]), int(dst->ne[2]), pad);
        return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    void register_vae_pad(ggml_backend_dev_t device) {
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.vae_pad_3d." SD_CUDA_NAME ".v1";
        desc.op                   = GGML_OP_CUSTOM;
        desc.custom_op            = sd_ggml_vae_pad_3d_op();
        desc.priority             = 100;
        desc.supports             = vae_pad_supports;
        desc.execute              = vae_pad_execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }
}
