#include "core/cuda/runtime.h"
#include "core/ggml_extensions.h"

#include <climits>
#include <cmath>
#include <cuda_fp16.h>

namespace sd_cuda {
    static constexpr int ACT1D_TILE_T = 256;

    // Fused BigVGAN Activation1D: Up2 (12-tap polyphase FIR, stride=2, scale=2x)
    // + SnakeBeta(x) = x + sin^2(exp(alpha)*x) / (exp(beta) + 1e-9)
    // + Down2 (12-tap anti-aliasing lowpass FIR, stride=2)
    // All in shared memory in FP32 — replaces ~8,200 GGML launches with 1 kernel per layer.
    template <bool DOWN_F16>
    static __global__ void audio_activation1d_kernel(
        const float* __restrict__ x,
        const float* __restrict__ up_f,
        const void* __restrict__ down_f_raw,
        const float* __restrict__ alpha_in,
        const float* __restrict__ beta_in,
        float* __restrict__ out,
        int T,
        int C) {
        const int c = blockIdx.y;
        if (c >= C)
            return;
        const int t0  = blockIdx.x * ACT1D_TILE_T;
        const int tid = threadIdx.x;

        __shared__ float s_up[12];
        __shared__ float s_down[12];
        __shared__ float s_a;
        __shared__ float s_inv_b;
        __shared__ float s_x[ACT1D_TILE_T + 14];      // covers [t0 - 6 .. t0 + 263]
        __shared__ float s_y[2 * ACT1D_TILE_T + 12];  // covers m in [2*t0 - 5 .. 2*t0 + 516]

        if (tid < 12) {
            // Up2 stride=2 filter gain factor (2.0f) matches UpSample1D::forward
            s_up[tid] = up_f[tid] * 2.0f;
            if constexpr (DOWN_F16) {
                s_down[tid] = __half2float(static_cast<const __half*>(down_f_raw)[tid]);
            } else {
                s_down[tid] = static_cast<const float*>(down_f_raw)[tid];
            }
        }
        if (tid == 0) {
            s_a     = expf(alpha_in[c]);
            s_inv_b = 1.0f / (expf(beta_in[c]) + 1e-9f);
        }

        const float* x_ch = x + (size_t)c * T;
        const int x_base  = t0 - 6;
        for (int i = tid; i < ACT1D_TILE_T + 14; i += ACT1D_TILE_T) {
            int xi = x_base + i;
            if (xi < 0)
                xi = 0;
            else if (xi >= T)
                xi = T - 1;
            s_x[i] = x_ch[xi];
        }
        __syncthreads();

        const float a     = s_a;
        const float inv_b = s_inv_b;
        const int m0      = 2 * t0 - 5;
        const int max_m   = 2 * T - 1;

        for (int ky = tid; ky < 2 * ACT1D_TILE_T + 10; ky += ACT1D_TILE_T) {
            int m = m0 + ky;
            if (m < 0)
                m = 0;
            else if (m > max_m)
                m = max_m;
            const int tm = m >> 1;
            float val    = 0.0f;
            if ((m & 1) == 0) {
                const int base_idx = (tm + 2) - x_base;
#pragma unroll
                for (int p = 0; p < 6; ++p) {
                    val += s_up[2 * p + 1] * s_x[base_idx - p];
                }
            } else {
                const int base_idx = (tm + 3) - x_base;
#pragma unroll
                for (int p = 0; p < 6; ++p) {
                    val += s_up[2 * p] * s_x[base_idx - p];
                }
            }
            const float sn = sinf(val * a);
            s_y[ky]        = val + (sn * sn) * inv_b;
        }
        __syncthreads();

        const int t = t0 + tid;
        if (t < T) {
            float acc       = 0.0f;
            const int y_idx = 2 * tid;
#pragma unroll
            for (int d = 0; d < 12; ++d) {
                acc += s_down[d] * s_y[y_idx + d];
            }
            out[(size_t)c * T + t] = acc;
        }
    }

    static bool audio_act1d_supports(ggml_backend_dev_t, const ggml_tensor* dst, void*) {
        return sd_ggml_audio_activation1d_describe(dst) &&
               dst->ne[0] > 0 && dst->ne[0] <= INT32_MAX / 2 &&
               dst->ne[1] > 0 && dst->ne[1] <= 65535 &&
               (dst->ne[0] + ACT1D_TILE_T - 1) / ACT1D_TILE_T <= 65535;
    }

    static ggml_status audio_act1d_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void*) {
        ggml_ext_gpu_context context;
        auto* dst = nodes[0];
        if (!cuda_context(execution->backend, &context) || !sd_ggml_audio_activation1d_describe(dst))
            return GGML_STATUS_FAILED;

        const auto* x      = dst->src[0];
        const auto* up_f   = dst->src[1];
        const auto* down_f = dst->src[2];
        const auto* alpha  = dst->src[3];
        const auto* beta   = dst->src[4];

        const int T = int(x->ne[0]);
        const int C = int(x->ne[1]);
        const dim3 block(ACT1D_TILE_T);
        const dim3 grid((T + ACT1D_TILE_T - 1) / ACT1D_TILE_T, C);
        auto stream = static_cast<CUDAStream>(context.stream);

        if (down_f->type == GGML_TYPE_F16) {
            audio_activation1d_kernel<true><<<grid, block, 0, stream>>>(
                static_cast<const float*>(x->data),
                static_cast<const float*>(up_f->data),
                down_f->data,
                static_cast<const float*>(alpha->data),
                static_cast<const float*>(beta->data),
                static_cast<float*>(dst->data),
                T, C);
        } else {
            audio_activation1d_kernel<false><<<grid, block, 0, stream>>>(
                static_cast<const float*>(x->data),
                static_cast<const float*>(up_f->data),
                down_f->data,
                static_cast<const float*>(alpha->data),
                static_cast<const float*>(beta->data),
                static_cast<float*>(dst->data),
                T, C);
        }
        return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    void register_audio_activation1d(ggml_backend_dev_t device) {
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.audio_activation1d.cuda.v1";
        desc.op                   = GGML_OP_CUSTOM;
        desc.custom_op            = sd_ggml_audio_activation1d_op();
        desc.priority             = 100;
        desc.supports             = audio_act1d_supports;
        desc.execute              = audio_act1d_execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }
}
