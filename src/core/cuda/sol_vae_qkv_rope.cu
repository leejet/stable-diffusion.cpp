#include "core/cuda/runtime.h"
#include "core/ggml_extensions.h"

#include <climits>

namespace sd_cuda {

    static __device__ __forceinline__ float sol_qkv_warp_sum(float v) {
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            v = __fadd_rn(v, cuda_shuffle_xor(v, mask));
        return v;
    }

    // Bit-exact fused QKV split + Q/K RMSNorm(eps=1e-5) + non-interleaved RoPE -> [dim, seq, 3].
    // Replaces 192x (chunk + rms_norm(q,k) + rope(q,k) + permute(q,k) + cont(q,k,v)) in Sol-H3-VAE.
    static __global__ void sol_vae_qkv_rope_f32_kernel(
        const float* __restrict__ qkv,
        const float* __restrict__ pe,
        float* __restrict__ dst,
        int num_heads,
        int seq,
        int rot_half) {
        const int lane      = threadIdx.x;
        const int warp      = threadIdx.y;
        const int64_t row   = (int64_t)blockIdx.x * 4 + warp;
        const int64_t total = (int64_t)seq * num_heads;
        if (row >= total)
            return;

        const int head       = int(row % num_heads);
        const int token      = int(row / num_heads);
        const int dim        = num_heads * 64;
        const float* in_base = qkv + (size_t)row * 192;
        const float* pe_row  = pe + (size_t)token * (rot_half * 4);
        const size_t plane   = (size_t)seq * dim;
        const size_t out_off = (size_t)token * dim + (size_t)head * 64;

        __shared__ float sm[4][64];

        // ---- Q (offset 0) ----
        {
            const float v0      = in_base[lane];
            const float v1      = in_base[lane + 32];
            const float s0      = sol_qkv_warp_sum(__fmul_rn(v0, v0));
            const float s1      = sol_qkv_warp_sum(__fmul_rn(v1, v1));
            const float scale   = rsqrtf(__fadd_rn(s0, s1) * (1.0f / 64.0f) + 1e-5f);
            sm[warp][lane]      = __fmul_rn(scale, v0);
            sm[warp][lane + 32] = __fmul_rn(scale, v1);
            __syncwarp();

            float* out_q = dst + out_off;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int col = j * 32 + lane;
                float val     = sm[warp][col];
                if (col < 2 * rot_half) {
                    const int partner = col < rot_half ? col + rot_half : col - rot_half;
                    const float other = sm[warp][partner];
                    const float* m    = pe_row + 4 * (col < rot_half ? col : col - rot_half);
                    val               = col < rot_half
                                            ? __fsub_rn(__fmul_rn(val, m[0]), __fmul_rn(other, m[2]))
                                            : __fadd_rn(__fmul_rn(other, m[2]), __fmul_rn(val, m[0]));
                }
                out_q[col] = val;
            }
            __syncwarp();
        }

        // ---- K (offset 64) ----
        {
            const float* k_in   = in_base + 64;
            const float v0      = k_in[lane];
            const float v1      = k_in[lane + 32];
            const float s0      = sol_qkv_warp_sum(__fmul_rn(v0, v0));
            const float s1      = sol_qkv_warp_sum(__fmul_rn(v1, v1));
            const float scale   = rsqrtf(__fadd_rn(s0, s1) * (1.0f / 64.0f) + 1e-5f);
            sm[warp][lane]      = __fmul_rn(scale, v0);
            sm[warp][lane + 32] = __fmul_rn(scale, v1);
            __syncwarp();

            float* out_k = dst + plane + out_off;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int col = j * 32 + lane;
                float val     = sm[warp][col];
                if (col < 2 * rot_half) {
                    const int partner = col < rot_half ? col + rot_half : col - rot_half;
                    const float other = sm[warp][partner];
                    const float* m    = pe_row + 4 * (col < rot_half ? col : col - rot_half);
                    val               = col < rot_half
                                            ? __fsub_rn(__fmul_rn(val, m[0]), __fmul_rn(other, m[2]))
                                            : __fadd_rn(__fmul_rn(other, m[2]), __fmul_rn(val, m[0]));
                }
                out_k[col] = val;
            }
        }

        // ---- V (offset 128) ----
        {
            const float* v_in = in_base + 128;
            float* out_v      = dst + 2 * plane + out_off;
            out_v[lane]       = v_in[lane];
            out_v[lane + 32]  = v_in[lane + 32];
        }
    }

    static bool sol_vae_qkv_rope_supports(ggml_backend_dev_t, const ggml_tensor* dst, void*) {
        if (!sd_ggml_sol_vae_qkv_rope_describe(dst))
            return false;
        const int64_t total = (dst->ne[0] / 64) * dst->ne[1];
        return total > 0 && (total + 3) / 4 <= INT32_MAX;
    }

    static ggml_status sol_vae_qkv_rope_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void*) {
        ggml_ext_gpu_context context;
        auto* dst = nodes[0];
        if (!cuda_context(execution->backend, &context) || !sd_ggml_sol_vae_qkv_rope_describe(dst))
            return GGML_STATUS_FAILED;

        const auto* qkv     = dst->src[0];
        const auto* pe      = dst->src[1];
        const int num_heads = int(dst->ne[0] / 64);
        const int seq       = int(dst->ne[1]);
        const int rot_half  = int(pe->ne[2]);
        const int64_t total = (int64_t)seq * num_heads;

        auto stream = static_cast<CUDAStream>(context.stream);
        sol_vae_qkv_rope_f32_kernel<<<unsigned((total + 3) / 4), dim3(32, 4), 0, stream>>>(
            static_cast<const float*>(qkv->data),
            static_cast<const float*>(pe->data),
            static_cast<float*>(dst->data),
            num_heads,
            seq,
            rot_half);
        return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    void register_sol_vae_qkv_rope(ggml_backend_dev_t device) {
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.sol_vae_qkv_rope.cuda.v1";
        desc.op                   = GGML_OP_CUSTOM;
        desc.custom_op            = sd_ggml_sol_vae_qkv_rope_op();
        desc.priority             = 100;
        desc.supports             = sol_vae_qkv_rope_supports;
        desc.execute              = sol_vae_qkv_rope_execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }
}
