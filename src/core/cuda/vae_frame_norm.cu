#include "core/cuda/runtime.h"
#include "core/ggml_extensions.h"

#include <cstdlib>

namespace SD_CUDA_NAMESPACE {

    constexpr int norm_threads = 1024;
    constexpr int norm_warp    = 32;

    static __device__ __forceinline__ float block_sum(float value, float* partials) {
        const int lane = threadIdx.x % norm_warp;
#pragma unroll
        for (int offset = norm_warp / 2; offset > 0; offset >>= 1)
            value += cuda_shuffle_xor(value, offset, norm_warp);
        if (lane == 0)
            partials[threadIdx.x / norm_warp] = value;
        __syncthreads();
        value = partials[lane];
#pragma unroll
        for (int offset = norm_warp / 2; offset > 0; offset >>= 1)
            value += cuda_shuffle_xor(value, offset, norm_warp);
        return value;
    }

    static __global__ void vae_frame_norm(const float* src, const float* weight, const float* bias, float* dst, int spatial, int frames, int groups, int group_channels, float eps) {
        const int group         = blockIdx.x % groups;
        const int frame         = blockIdx.y;
        const int first_channel = group * group_channels;
        const int plane_stride  = frames * spatial;
        const int base          = (blockIdx.x / groups * groups * group_channels + first_channel) * plane_stride + frame * spatial;
        src += base;
        dst += base;

        // Keep the native GroupNorm reduction order over the logical [spatial, channels] group.
        __shared__ float sums[2][norm_threads / norm_warp];
        float sum = 0.f;
        for (int channel = 0; channel < group_channels; ++channel)
            for (int pixel = threadIdx.x; pixel < spatial; pixel += norm_threads)
                sum += src[channel * plane_stride + pixel];
        const int group_size = spatial * group_channels;
        const float mean     = block_sum(sum, sums[0]) / group_size;
        float squares        = 0.f;
        for (int channel = 0; channel < group_channels; ++channel) {
            for (int pixel = threadIdx.x; pixel < spatial; pixel += norm_threads) {
                const float centered = src[channel * plane_stride + pixel] - mean;
                squares += centered * centered;
            }
        }
        const float scale = rsqrtf(block_sum(squares, sums[1]) / group_size + eps);
        for (int channel = 0; channel < group_channels; ++channel) {
            const float gain   = weight[first_channel + channel];
            const float offset = bias[first_channel + channel];
            for (int pixel = threadIdx.x; pixel < spatial; pixel += norm_threads) {
                const int index        = channel * plane_stride + pixel;
                const float normalized = (src[index] - mean) * scale;
                const float value      = __fadd_rn(__fmul_rn(normalized, gain), offset);
                dst[index]             = value / (1.f + expf(-value));
            }
        }
    }

    static bool frame_norm_supports(ggml_backend_dev_t, const ggml_tensor* dst, void*) {
        SDVAEFrameNormParams params;
        return sd_ggml_vae_frame_norm_describe(dst, &params) && ggml_nelements(dst) <= INT32_MAX &&
               dst->ne[0] * dst->ne[1] % norm_threads == 0 && dst->ne[2] <= max_grid_yz;
    }

    static ggml_status frame_norm_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void*) {
        ggml_ext_gpu_context context;
        auto* dst = nodes[0];
        SDVAEFrameNormParams params;
        if (!cuda_context(execution->backend, &context) || !sd_ggml_vae_frame_norm_describe(dst, &params))
            return GGML_STATUS_FAILED;

        const int channels = int(dst->src[1]->ne[0]);
        const dim3 grid(unsigned(dst->ne[3] / channels * params.groups), unsigned(dst->ne[2]));
        vae_frame_norm<<<grid, norm_threads, 0, static_cast<CUDAStream>(context.stream)>>>(
            static_cast<const float*>(dst->src[0]->data), static_cast<const float*>(dst->src[1]->data),
            static_cast<const float*>(dst->src[2]->data), static_cast<float*>(dst->data),
            int(dst->ne[0] * dst->ne[1]), int(dst->ne[2]), params.groups, channels / params.groups, params.eps);
        return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    void register_vae_frame_norm(ggml_backend_dev_t device) {
        const char* disabled = std::getenv("GGML_CUDA_DISABLE_FUSION");
        if (disabled && std::atoi(disabled))
            return;
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.vae_frame_norm." SD_CUDA_NAME ".v1";
        desc.op                   = GGML_OP_CUSTOM;
        desc.custom_op            = sd_ggml_vae_frame_norm_op();
        desc.priority             = 100;
        desc.supports             = frame_norm_supports;
        desc.execute              = frame_norm_execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }
}
