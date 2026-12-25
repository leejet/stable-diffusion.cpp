#pragma once

#include "../../hip_sage_kernels.cuh"

namespace sd_hip::sage {
    using RotaryRow = float __attribute__((ext_vector_type(4)));
    struct RotaryInput {
        Input x;
        const float *weight, *pe;
        float eps;
        int half_dim;
    };

    // Match the reduction used by the fast-math HIP RMSNorm + RoPE kernel on
    // gfx12. Its last XOR step sums the four local terms before the peer terms.
    // Reordering them can move a quantized value across a rounding boundary.
    static __device__ __forceinline__ RotaryRow rotate_row(RotaryInput in, int plane, int heads, int token) {
        const int lane  = threadIdx.x % 32;
        const auto* src = static_cast<const float*>(in.x.data) + in.x.offset(plane, heads, token, 0);
        RotaryRow part, x;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[j]      = src[j * 32 + lane];
            float sum = __fmul_rn(x[j], x[j]);
#pragma unroll
            for (int shift = 16; shift > 1; shift /= 2)
                sum = __fadd_rn(sum, __shfl_xor(sum, shift, 32));
            part[j] = sum;
        }
        float norm = (part[0] + part[1]) + (part[2] + part[3]);
        norm += __shfl_xor(part[0], 1, 32);
        norm += __shfl_xor(part[2], 1, 32) + __shfl_xor(part[1], 1, 32);
        norm += __shfl_xor(part[3], 1, 32);
        const float scale = rsqrtf(norm / 128.f + in.eps);
        RotaryRow y;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c   = j * 32 + lane;
            const float v = __fmul_rn(__fmul_rn(scale, x[j]), in.weight[c]);
            y[j]          = v;
            if (c < 2 * in.half_dim) {
                const bool low    = c < in.half_dim;
                const int partner = low ? c + in.half_dim : c - in.half_dim;
                const float r     = __fmul_rn(__fmul_rn(scale, src[partner]), in.weight[partner]);
                const float* m    = in.pe + 4 * (token * in.half_dim + (low ? c : partner));
                y[j]              = low ? __fsub_rn(__fmul_rn(v, m[0]), __fmul_rn(r, m[2])) : __fadd_rn(__fmul_rn(r, m[2]), __fmul_rn(v, m[0]));
            }
        }
        return y;
    }

    template <bool Key>
    static __global__ void rotary_quantize(RotaryInput in, Workspace w, int heads, int length, int padded) {
        // Visit adjacent heads first so the waves reuse the same QKV pages.
        const int plane = blockIdx.x;
        const int lane  = threadIdx.x % 32;
        const int token = blockIdx.y * 8 + threadIdx.x / 32;
        RotaryRow a     = {};
        if (token < length)
            a = rotate_row(in, plane, heads, token);
        float peak = 1e-12f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            if constexpr (Key) {
                if (token < length)
                    a[i] -= w.k_mean[plane * 128 + i * 32 + lane];
            }
            peak = fmaxf(peak, fabsf(a[i]));
        }
#pragma unroll
        for (int shift = 16; shift > 0; shift /= 2)
            peak = fmaxf(peak, __shfl_xor(peak, shift, 32));
        const int index = plane * padded + token;
        if (lane == 0)
            (Key ? w.k_scale : w.q_scale)[index] = peak / 127.f;
        const int offset = index / 16 * 2048 + lane / 16 * 256 + token % 16 * 16 + lane % 16;
#pragma unroll
        for (int i = 0; i < 4; i++)
            (Key ? w.k : w.q)[offset + i * 512] = int8_t(rintf(a[i] * (127.f / peak)));
    }

    // Each wave visits one residue modulo eight in the original 512-token reduction.
    static __global__ void rotary_key_stats(RotaryInput in, Workspace w, int heads, int length) {
        const int plane = blockIdx.y;
        const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
        RotaryRow sum = {};
        const int end = min(length, int(blockIdx.x + 1) * chunk_size);
        for (int t = blockIdx.x * chunk_size + wave; t < end; t += 8) {
            sum += rotate_row(in, plane, heads, t);
        }
        __shared__ float partial[8][128];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            partial[wave][lane + j * 32] = sum[j];
        __syncthreads();
        const int c = threadIdx.x;
        if (c < 128) {
            const float a                                                             = (partial[0][c] + partial[4][c]) + (partial[2][c] + partial[6][c]);
            const float b                                                             = (partial[1][c] + partial[5][c]) + (partial[3][c] + partial[7][c]);
            reinterpret_cast<float*>(w.k)[(plane * gridDim.x + blockIdx.x) * 512 + c] = a + b;
        }
    }

    static void launch_rotary(hipStream_t stream, Problem p, Workspace w, RotaryInput q, RotaryInput k) {
        const int nq     = (p.lq + 15) / 16 * 16;
        const int nk     = (p.lk + 63) / 64 * 64;
        const int chunks = (p.lk + chunk_size - 1) / chunk_size;
        const int planes = p.hk * p.batch;
        rotary_quantize<false><<<dim3(p.hq * p.batch, nq / 8), 256, 0, stream>>>(q, w, p.hq, p.lq, nq);
        // Recompute rotated K after smoothing instead of allocating an FP32 K tensor.
        rotary_key_stats<<<dim3(chunks, planes), 256, 0, stream>>>(k, w, p.hk, p.lk);
        reduce_stats<128, Kernel::FP16><<<planes, 128, 0, stream>>>(p, w, chunks);
        rotary_quantize<true><<<dim3(planes, nk / 8), 256, 0, stream>>>(k, w, p.hk, p.lk, nk);
        pack_fp8_values<128>(stream, p, w, nk);
        attention<128, Kernel::FP8><<<dim3((nq + 63) / 64, p.hq * p.batch), 128, 0, stream>>>(p, w, nq, nk);
    }
}
