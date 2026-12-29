#include "core/cuda/runtime.h"
#include "core/ggml_extensions.h"

#include <cmath>

namespace SD_CUDA_NAMESPACE {
    constexpr int audio_tile = 256;

    static __device__ __forceinline__ int64_t replicate_index(int64_t t, int64_t length) {
        if (t < 0)
            return 0;
        return t < length ? t : length - 1;
    }

    static __global__ void audio_activation1d_kernel(const float* __restrict__ input,
                                                     const float* __restrict__ up_filter,
                                                     const void* __restrict__ down_filter,
                                                     const float* __restrict__ alpha,
                                                     const float* __restrict__ beta,
                                                     float* __restrict__ output,
                                                     int length,
                                                     bool down_f16) {
        constexpr int ratio          = SDAudioActivation1D::ratio;
        constexpr int taps           = SDAudioActivation1D::taps;
        constexpr int phase_taps     = taps / ratio;
        constexpr int halo           = phase_taps - 1;
        constexpr int pad            = (taps - ratio) / 2;
        constexpr int upsampled_size = (audio_tile - 1) * ratio + taps;
        static_assert(ratio == 2 && taps % ratio == 0);

        __shared__ float up[taps];
        __shared__ float down[taps];
        __shared__ float a;
        __shared__ float inv_b;
        __shared__ float x[audio_tile + 2 * halo];
        __shared__ float y[upsampled_size];

        const int tid       = threadIdx.x;
        const int channel   = blockIdx.y;
        const size_t offset = size_t(channel) * length;
        const int64_t start = int64_t(blockIdx.x) * audio_tile;
        if (tid < taps) {
            up[tid]   = up_filter[tid] * ratio;
            down[tid] = down_f16 ? __half2float(static_cast<const half*>(down_filter)[tid])
                                 : static_cast<const float*>(down_filter)[tid];
        }
        if (tid == 0) {
            a     = expf(alpha[channel]);
            inv_b = 1.f / (expf(beta[channel]) + SDAudioActivation1D::eps);
        }
        for (int i = tid; i < audio_tile + 2 * halo; i += audio_tile) {
            x[i] = input[offset + replicate_index(start + i - halo, length)];
        }
        __syncthreads();

        // The downsampling left pad cancels the upsampling crop. Clamp before
        // choosing the filter phase to replicate the first and last upsampled values.
        const int64_t up_start  = start * ratio;
        const int64_t up_length = int64_t(length) * ratio;
        for (int i = tid; i < upsampled_size; i += audio_tile) {
            const int64_t t = replicate_index(up_start + i - pad, up_length);
            const int local = int(t - up_start) + pad;
            const int phase = local % ratio;
            const int base  = local / ratio + halo;
            float value     = 0.f;
#pragma unroll
            for (int p = 0; p < phase_taps; ++p) {
                value += up[ratio * p + phase] * x[base - p];
            }
            const float sn = sinf(value * a);
            y[i]           = value + sn * sn * inv_b;
        }
        __syncthreads();

        if (start + tid < length) {
            float sum = 0.f;
#pragma unroll
            for (int d = 0; d < taps; ++d) {
                sum += down[d] * y[ratio * tid + d];
            }
            output[offset + start + tid] = sum;
        }
    }

    static bool audio_activation1d_supports(ggml_backend_dev_t, const ggml_tensor* dst, void*) {
        return sd_ggml_audio_activation1d_describe(dst) && dst->ne[0] <= INT32_MAX && dst->ne[1] <= max_grid_yz;
    }

    static ggml_status audio_activation1d_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void*) {
        ggml_ext_gpu_context context;
        auto* dst = nodes[0];
        if (!cuda_context(execution->backend, &context) || !sd_ggml_audio_activation1d_describe(dst))
            return GGML_STATUS_FAILED;

        const dim3 grid((dst->ne[0] + audio_tile - 1) / audio_tile, dst->ne[1]);
        audio_activation1d_kernel<<<grid, audio_tile, 0, static_cast<CUDAStream>(context.stream)>>>(
            static_cast<const float*>(dst->src[0]->data), static_cast<const float*>(dst->src[1]->data),
            dst->src[2]->data, static_cast<const float*>(dst->src[3]->data), static_cast<const float*>(dst->src[4]->data),
            static_cast<float*>(dst->data), int(dst->ne[0]), dst->src[2]->type == GGML_TYPE_F16);
        return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    void register_audio_activation1d(ggml_backend_dev_t device) {
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.audio_activation1d." SD_CUDA_NAME ".v1";
        desc.op                   = GGML_OP_CUSTOM;
        desc.custom_op            = sd_ggml_audio_activation1d_op();
        desc.priority             = 100;
        desc.supports             = audio_activation1d_supports;
        desc.execute              = audio_activation1d_execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }
}
