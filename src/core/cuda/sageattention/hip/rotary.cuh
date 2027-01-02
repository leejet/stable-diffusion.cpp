#pragma once

#include "../../hip_sage_kernels.cuh"

namespace sd_hip::sage {
    constexpr int rotary_dim   = large_dim;
    constexpr int rotary_items = rotary_dim / wave32::lanes;
    constexpr int rotary_rows  = quant_threads / wave32::lanes;
    static_assert(rotary_items == 4 && stats_waves == 8, "Rotary reduction order is unrolled");
    static_assert(tile % rotary_rows == 0 && key_group % rotary_rows == 0);
    using RotaryRow = float __attribute__((ext_vector_type(rotary_items)));
    struct RotaryInput {
        Input x;
        const float *weight, *pe;
        float eps;
        int half_dim;
    };

    // Match the reduction used by the fast-math HIP RMSNorm + RoPE kernel on
    // gfx11 and gfx12. Its last XOR step sums the four local terms before the peer terms.
    // Reordering them can move a quantized value across a rounding boundary.
    static __device__ __forceinline__ RotaryRow rotate_row(RotaryInput in, int plane, int heads, int token) {
        const int lane  = threadIdx.x % wave32::lanes;
        const auto* src = static_cast<const float*>(in.x.data) + in.x.offset(plane, heads, token, 0);
        RotaryRow part, x;
#pragma unroll
        for (int j = 0; j < rotary_items; ++j) {
            x[j]      = src[j * wave32::lanes + lane];
            float sum = __fmul_rn(x[j], x[j]);
#pragma unroll
            for (int shift = wave32::lanes / 2; shift > 1; shift /= 2)
                sum = __fadd_rn(sum, __shfl_xor(sum, shift, wave32::lanes));
            part[j] = sum;
        }
        float norm = (part[0] + part[1]) + (part[2] + part[3]);
        norm += __shfl_xor(part[0], 1, wave32::lanes);
        norm += __shfl_xor(part[2], 1, wave32::lanes) + __shfl_xor(part[1], 1, wave32::lanes);
        norm += __shfl_xor(part[3], 1, wave32::lanes);
        const float scale = rsqrtf(norm / float(rotary_dim) + in.eps);
        RotaryRow y;
#pragma unroll
        for (int j = 0; j < rotary_items; ++j) {
            const int c   = j * wave32::lanes + lane;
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
        const int lane  = threadIdx.x % wave32::lanes;
        const int token = blockIdx.y * rotary_rows + threadIdx.x / wave32::lanes;
        RotaryRow a     = {};
        if (token < length)
            a = rotate_row(in, plane, heads, token);
        float peak = 1e-12f;
#pragma unroll
        for (int i = 0; i < rotary_items; i++) {
            if constexpr (Key) {
                if (token < length)
                    a[i] -= w.k_mean[plane * rotary_dim + i * wave32::lanes + lane];
            }
            peak = fmaxf(peak, fabsf(a[i]));
        }
#pragma unroll
        for (int shift = wave32::lanes / 2; shift > 0; shift /= 2)
            peak = fmaxf(peak, __shfl_xor(peak, shift, wave32::lanes));
        const int index = plane * padded + token;
        if (lane == 0)
            store_scale<Key>(w, index, peak / 127.f);
#pragma unroll
        for (int i = 0; i < rotary_items; i++) {
            const int offset          = quant_offset<rotary_dim>(index, token, lane + i * wave32::lanes, w.wave64);
            (Key ? w.k : w.q)[offset] = int8_t(rintf(a[i] * (127.f / peak)));
        }
    }

    // Each wave visits one residue modulo eight in the original 512-token reduction.
    static __global__ void rotary_key_stats(RotaryInput in, Workspace w, int heads, int length) {
        const int plane = blockIdx.y;
        const int lane = threadIdx.x % wave32::lanes, wave = threadIdx.x / wave32::lanes;
        RotaryRow sum = {};
        const int end = min(length, int(blockIdx.x + 1) * chunk_size);
        for (int t = blockIdx.x * chunk_size + wave; t < end; t += stats_waves) {
            sum += rotate_row(in, plane, heads, t);
        }
        __shared__ float partial[stats_waves][rotary_dim];
#pragma unroll
        for (int j = 0; j < rotary_items; ++j)
            partial[wave][lane + j * wave32::lanes] = sum[j];
        __syncthreads();
        const int c = threadIdx.x;
        if (c < rotary_dim) {
            const float a                                                                                        = (partial[0][c] + partial[4][c]) + (partial[2][c] + partial[6][c]);
            const float b                                                                                        = (partial[1][c] + partial[5][c]) + (partial[3][c] + partial[7][c]);
            reinterpret_cast<float*>(w.k)[(plane * gridDim.x + blockIdx.x) * stats_per_channel * rotary_dim + c] = a + b;
        }
    }

    template <Kernel Mode>
    static void launch_rotary(hipStream_t stream, Problem p, Workspace w, RotaryInput q, RotaryInput k, bool wave64 = false) {
        const int nq     = padded_queries(p.lq);
        const int nk     = padded_keys(p.lk);
        const int chunks = (p.lk + chunk_size - 1) / chunk_size;
        const int planes = p.hk * p.batch;
        w.wave64         = use_wave64<rotary_dim, Mode>(p, wave64);
        if (q.x.data)
            rotary_quantize<false><<<dim3(p.hq * p.batch, nq / rotary_rows), quant_threads, 0, stream>>>(q, w, p.hq, p.lq, nq);
        else
            quantize_rows<rotary_dim, false><<<dim3(nq / quant_rows<rotary_dim>, p.hq * p.batch), quant_threads, 0, stream>>>(p, w, nq);
        // Recompute rotated K after smoothing instead of allocating an FP32 K tensor.
        rotary_key_stats<<<dim3(chunks, planes), stats_threads, 0, stream>>>(k, w, p.hk, p.lk);
        if constexpr (Mode == Kernel::INT8) {
            // Use the three free slots beside each K sum before quantization overwrites the scratch.
            channel_stats<rotary_dim, Mode, true><<<dim3(chunks * rotary_items, planes), stats_threads, 0, stream>>>(p, w);
            reduce_stats<rotary_dim, Mode><<<planes, rotary_dim, 0, stream>>>(p, w, chunks);
        } else {
            reduce_stats<rotary_dim, Kernel::FP16><<<planes, rotary_dim, 0, stream>>>(p, w, chunks);
        }
        rotary_quantize<true><<<dim3(planes, nk / rotary_rows), quant_threads, 0, stream>>>(k, w, p.hk, p.lk, nk);
        if constexpr (Mode != Kernel::FP8)
            transpose_values<rotary_dim, Mode><<<dim3(nk / tile * rotary_items, planes), transpose_threads, 0, stream>>>(p, w, nk);
        else
            pack_fp8_values<128>(stream, p, w, nk);
        launch_attention<rotary_dim, Mode>(stream, p, w, nq, nk);
    }
}
