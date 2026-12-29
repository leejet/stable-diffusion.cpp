// SageAttention3, adapted from thu-ml/SageAttention (Apache-2.0).
// Copyright (c) 2025 by SageAttention team. See sageattention/README.md and sageattention/LICENSE.
#ifndef __SD_CORE_CUDA_SAGE_FP4_CUH__
#define __SD_CORE_CUDA_SAGE_FP4_CUH__

#include <cuda_fp4.h>

namespace sd_cuda::sage {

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
    (defined(__CUDA_ARCH_SPECIFIC__) && (__CUDA_ARCH_SPECIFIC__ == 1200 || __CUDA_ARCH_SPECIFIC__ == 1210))
#define SD_SAGE_NVFP4
    static __device__ __constant__ bool fp4_compiled = true;
#else
    static __device__ __constant__ bool fp4_compiled = false;
#endif

    struct FP4Matrix {
        uint32_t* values;
        uint32_t* scales;

        FP4Matrix(char* data, size_t values_offset, size_t scales_offset)
            : values(reinterpret_cast<uint32_t*>(data + values_offset)),
              scales(reinterpret_cast<uint32_t*>(data + scales_offset)) {}
    };

    static __device__ __forceinline__ uint32_t pack_fp4(const float* x, float inv) {
        const auto lo = __nv_fp4x4_e2m1(make_float4(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv));
        const auto hi = __nv_fp4x4_e2m1(make_float4(x[4] * inv, x[5] * inv, x[6] * inv, x[7] * inv));
        return lo.__x | (uint32_t(hi.__x) << 16);
    }

    // Involution within each group of 32 keys. Each lane's four QK accumulator
    // pairs then form eight consecutive P values in the PV input fragment.
    static __device__ __forceinline__ int permute_key(int i) {
        return (i & ~30) | ((i & 6) << 2) | ((i & 24) >> 2);
    }

    template <int D>
    static __global__ void fp4_query_mean(Problem p, float* mean) {
        const int d       = threadIdx.x;
        const int first   = blockIdx.x * 128;
        const size_t base = plane_offset(p.q, p.hq, blockIdx.y) + d;
        float sum         = 0.f;
        if (d < p.head_dim) {
            for (int t = first; t < min(first + 128, p.lq); ++t)
                sum += load(p.q, base + size_t(t) * p.q.token);
        }
        mean[(blockIdx.y * gridDim.x + blockIdx.x) * D + d] = sum / 128.f;
    }

    enum class FP4Operand { Query,
                            Key,
                            Value };

    // All three operands use row-major 64x64 tiles. V is tiled after transposition
    // so its groups of 16 run along the key sequence, not the head dimension.
    template <int D, FP4Operand OP>
    static __global__ void fp4_quantize(Input input, int heads, int length, int dim, const float* mean, FP4Matrix out) {
        __shared__ float tile[16][D + 1];
        const int first    = blockIdx.x * 16;
        const int plane    = blockIdx.y;
        const size_t base  = plane_offset(input, heads, plane);
        const int d        = threadIdx.x;
        const int mean_row = OP == FP4Operand::Query ? plane * (gridDim.x / 8) + first / 128 : plane;
        const float offset = OP == FP4Operand::Value ? 0.f : mean[mean_row * D + d];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int t = first + i;
            tile[i][d]  = t < length && d < dim ? load(input, base + size_t(t) * input.token + d) - offset : 0.f;
        }
        __syncthreads();

        const int row = d / (D / 16);
        const int col = d % (D / 16) * 16;
        float x[16], amax = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            x[i] = OP == FP4Operand::Value ? tile[i][d] : tile[row][col + i];
            amax = fmaxf(amax, fabsf(x[i]));
        }
        const __nv_fp8_e4m3 scale(amax / 6.f);
        const float inv                               = float(scale) > 0.f ? 1.f / float(scale) : 0.f;
        const int t                                   = OP == FP4Operand::Key ? permute_key(first + row) : first + row;
        const int channel                             = OP == FP4Operand::Value ? d : col;
        const int tile_id                             = (plane * (gridDim.x / 4) + first / 64) * (D / 64) + channel / 64;
        const int r                                   = OP == FP4Operand::Value ? d % 64 : t % 64;
        const int group                               = OP == FP4Operand::Value ? first % 64 / 16 : col % 64 / 16;
        const int index                               = (tile_id * 64 + r) * 4 + group;
        reinterpret_cast<uint8_t*>(out.scales)[index] = scale.__x;
        reinterpret_cast<uint2*>(out.values)[index]   = make_uint2(pack_fp4(x, inv), pack_fp4(x + 8, inv));
    }

    // Compute mean(Q) dot centered K before FP4 rounding. Reuse each key
    // across up to eight query blocks, stopping at KV head boundaries.
    template <int D>
    static __global__ void fp4_delta(Problem p, int first, int count, int groups_per_kv, const float* qm, const float* km, float* delta) {
        __shared__ float means[8][D];
        const int row  = blockIdx.y * 8;
        const int rows = min(8, count - row);
        for (int i = threadIdx.x; i < rows * D; i += blockDim.x)
            means[i / D][i % D] = qm[(first + row) * D + i];
        __syncthreads();

        const int t    = blockIdx.x * 32 + threadIdx.x / 8;
        const int lane = threadIdx.x % 8;
        for (int begin = 0; begin < rows;) {
            const int group   = first + row + begin;
            const int kv      = group / groups_per_kv;
            const int end     = min(rows, begin + groups_per_kv - group % groups_per_kv);
            const size_t base = plane_offset(p.k, p.hk, kv) + size_t(t) * p.k.token;
            float key[D / 8];
#pragma unroll
            for (int j = 0; j < D / 8; ++j) {
                const int d = j * 8 + lane;
                key[j]      = t < p.lk && d < p.head_dim ? load(p.k, base + d) - km[kv * D + d] : 0.f;
            }
            for (int i = begin; i < end; ++i) {
                float sum = 0.f;
#pragma unroll
                for (int j = 0; j < D / 8; ++j)
                    sum += means[i][j * 8 + lane] * key[j];
#pragma unroll
                for (int j = 4; j; j /= 2)
                    sum += __shfl_down_sync(0xffffffff, sum, j, 8);
                if (!lane)
                    delta[(row + i) * gridDim.x * 32 + t] = t < p.lk ? sum : -INFINITY;
            }
            begin = end;
        }
    }

    struct FP4Fragment {
        uint32_t a[4];
        uint32_t scale;
    };

    static __device__ __forceinline__ FP4Fragment fp4_left(FP4Matrix m, int row, int lane) {
        const int i   = row + lane / 4;
        const auto* a = m.values + i * 8 + lane % 4;
        return {{a[0], a[64], a[4], a[68]}, m.scales[i + (lane & 1) * 8]};
    }

    static __device__ __forceinline__ void fp4_mma_smem(float* c, const FP4Fragment& a, const uint32_t* s_vals, const uint32_t* s_scales, int row, int lane) {
#ifdef SD_SAGE_NVFP4
        const int i   = row + lane / 4;
        const auto* b = s_vals + i * 8 + lane % 4;
        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%11}, {0,0};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a.a[0]), "r"(a.a[1]), "r"(a.a[2]), "r"(a.a[3]), "r"(b[0]), "r"(b[4]), "r"(a.scale), "r"(s_scales[i]));
#else
        asm volatile("trap;");
#endif
    }

    static __device__ __forceinline__ void fp4_cp_async_16(void* smem_ptr, const void* gmem_ptr) {
#ifdef SD_SAGE_NVFP4
        const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(smem_addr), "l"(gmem_ptr));
#endif
    }

    static __device__ __forceinline__ FP4Fragment fp4_probabilities(const float scores[8][4], const float* maximum, float* sums, int lane) {
        FP4Fragment p;
        uint32_t scales = 0;
#pragma unroll
        for (int half_tile = 0; half_tile < 2; ++half_tile) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                float x[8], amax = 0.f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float score = scores[half_tile * 4 + i / 2][2 * r + i % 2];
                    x[i]              = exp2f(score - maximum[r]) * (448.f * 6.f);
                    amax              = fmaxf(amax, x[i]);
                    sums[r] += x[i];
                }
                const float scale      = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1)) / 6.f;
                p.a[2 * half_tile + r] = pack_fp4(x, scale > 0.f ? 1.f / scale : 0.f);
                scales |= uint32_t(__nv_fp8_e4m3(scale).__x) << (half_tile * 16 + r * 8);
            }
        }
        // Lanes 0/1 share the first 16 keys and 2/3 share the next 16.
        // The MMA scale operand instead assigns even/odd lanes to rows 0/8.
        const uint32_t lo = __shfl_sync(0xffffffff, scales, 0, 4);
        const uint32_t hi = __shfl_sync(0xffffffff, scales, 2, 4);
        p.scale           = __byte_perm(lo, hi, (lane & 1) ? 0x7351 : 0x6240);
        return p;
    }

    template <int D>
    static __global__ __launch_bounds__(256, 2) void fp4_attention(Problem p, int first, int groups, int nk, FP4Matrix q, FP4Matrix k, FP4Matrix v, const float* delta) {
#ifdef SD_SAGE_NVFP4
        constexpr int tiles        = D / 64;
        constexpr int kv_vals_u32  = tiles * 512;  // 64 keys * D/8 uint32 (512 for D=64, 1024 for D=128)
        constexpr int kv_scale_u32 = tiles * 64;   // 64 keys * D/64 uint32 (64 for D=64, 128 for D=128)
        static_assert(kv_vals_u32 <= 256 * 4, "fp4_attention assumes D <= 128 for single-pass cp.async");
        __shared__ alignas(16) uint32_t s_k_vals[2][kv_vals_u32];
        __shared__ alignas(16) uint32_t s_v_vals[2][kv_vals_u32];
        __shared__ alignas(16) uint32_t s_k_scales[2][kv_scale_u32];
        __shared__ alignas(16) uint32_t s_v_scales[2][kv_scale_u32];
        __shared__ alignas(16) float s_delta[2][64];

        const int group   = first + blockIdx.x;
        const int plane   = group / groups;
        const int kv      = plane / (p.hq / p.hk);
        const int tid     = threadIdx.x;
        const int warp    = tid / 32;
        const int lane    = tid % 32;
        const bool active = (group % groups) * 128 + warp * 16 < p.lq;
        const int row     = warp * 16 + lane / 4;
        const int token   = (group % groups) * 128 + row;
        const float scale = p.scale * sageattention::math::log2e;
        FP4Fragment query[tiles];
        if (active) {
#pragma unroll
            for (int d = 0; d < tiles; ++d)
                query[d] = fp4_left(q, ((group * 2 + row / 64) * tiles + d) * 64 + (warp % 4) * 16, lane);
        }

        auto prefetch_tile = [&](int buf, int start) {
            const size_t tile_idx = (size_t(kv) * nk + start) / 64;
            if (tid < kv_vals_u32 / 4) {
                fp4_cp_async_16(s_k_vals[buf] + tid * 4, k.values + tile_idx * kv_vals_u32 + tid * 4);
                fp4_cp_async_16(s_v_vals[buf] + tid * 4, v.values + tile_idx * kv_vals_u32 + tid * 4);
            }
            if (tid < kv_scale_u32 / 4) {
                fp4_cp_async_16(s_k_scales[buf] + tid * 4, k.scales + tile_idx * kv_scale_u32 + tid * 4);
                fp4_cp_async_16(s_v_scales[buf] + tid * 4, v.scales + tile_idx * kv_scale_u32 + tid * 4);
            }
            if (tid < 16) {
                fp4_cp_async_16(s_delta[buf] + tid * 4, delta + size_t(blockIdx.x) * nk + start + tid * 4);
            }
            asm volatile("cp.async.commit_group;\n" ::);
        };

        float out[D / 8][4] = {};
        float maximum[2]    = {-INFINITY, -INFINITY};
        float sums[2]       = {};

        const int num_tiles = (p.lk + 63) / 64;
        int buf             = 0;
        if (num_tiles > 0)
            prefetch_tile(buf, (num_tiles - 1) * 64);

        for (int ti = num_tiles - 1; ti >= 0; --ti) {
            const int cur = buf;
            const int nxt = buf ^ 1;
            if (ti > 0) {
                prefetch_tile(nxt, (ti - 1) * 64);
                asm volatile("cp.async.wait_group 1;\n" ::);
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
            }
            __syncthreads();

            if (active) {
                const uint32_t* sk_v = s_k_vals[cur];
                const uint32_t* sk_s = s_k_scales[cur];
                const uint32_t* sv_v = s_v_vals[cur];
                const uint32_t* sv_s = s_v_scales[cur];
                const float* sd      = s_delta[cur];

                float scores[8][4];
                float next[2] = {maximum[0], maximum[1]};
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    const int local_key = n * 8;
                    const int t         = permute_key(local_key + (lane % 4) * 2);
                    const float2 bias   = *reinterpret_cast<const float2*>(sd + t);
                    scores[n][0] = scores[n][2] = bias.x;
                    scores[n][1] = scores[n][3] = bias.y;
#pragma unroll
                    for (int d = 0; d < tiles; ++d)
                        fp4_mma_smem(scores[n], query[d], sk_v, sk_s, d * 64 + local_key, lane);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        scores[n][j] *= scale;
                        next[j / 2] = fmaxf(next[j / 2], scores[n][j]);
                    }
                }
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    next[r]             = fmaxf(next[r], __shfl_xor_sync(0xffffffff, next[r], 1));
                    next[r]             = fmaxf(next[r], __shfl_xor_sync(0xffffffff, next[r], 2));
                    const float rescale = (maximum[r] == next[r]) ? 1.f : exp2f(maximum[r] - next[r]);
                    maximum[r]          = next[r];
                    sums[r] *= rescale;
#pragma unroll
                    for (int d = 0; d < D / 8; ++d) {
                        out[d][2 * r] *= rescale;
                        out[d][2 * r + 1] *= rescale;
                    }
                }
                const auto prob = fp4_probabilities(scores, maximum, sums, lane);
#pragma unroll
                for (int d = 0; d < D / 8; ++d)
                    fp4_mma_smem(out[d], prob, sv_v, sv_s, d * 8, lane);
            }
            __syncthreads();
            buf = nxt;
        }
        if (active && num_tiles > 0) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                sums[r] += __shfl_xor_sync(0xffffffff, sums[r], 1);
                sums[r] += __shfl_xor_sync(0xffffffff, sums[r], 2);
                const int t = token + 8 * r;
                if (t < p.lq) {
                    const int base = ((plane / p.hq * p.lq + t) * p.hq + plane % p.hq) * p.head_dim;
#pragma unroll
                    for (int j = 0; j < D / 8; ++j) {
                        const int d = j * 8 + (lane % 4) * 2;
                        if (d < p.head_dim)
                            p.out[base + d] = out[j][2 * r] / sums[r];
                        if (d + 1 < p.head_dim)
                            p.out[base + d + 1] = out[j][2 * r + 1] / sums[r];
                    }
                }
            }
        }
#else
        asm volatile("trap;");
#endif
    }

    template <int D>
    static bool run_fp4(cudaStream_t stream, const Problem& p, char* data, const Workspace& work) {
        const int nq     = pad_to(p.lq, 128);
        const int nk     = pad_to(p.lk, 128);
        const int groups = nq / 128;
        const int qp = p.hq * p.batch, kp = p.hk * p.batch;
        const FP4Matrix q(data, work.q, work.q_scale), k(data, work.k, work.k_scale), v(data, work.v, work.v_scale);
        auto* qm    = reinterpret_cast<float*>(data + work.q_mean);
        auto* km    = reinterpret_cast<float*>(data + work.k_mean);
        auto* delta = reinterpret_cast<float*>(data + work.delta);
        run_stats<D>(stream, p, data, work, Buffers(data, work), ValueQuant::None, 0.f);
        fp4_query_mean<D><<<dim3(groups, qp), D, 0, stream>>>(p, qm);
        fp4_quantize<D, FP4Operand::Query><<<dim3(nq / 16, qp), D, 0, stream>>>(p.q, p.hq, p.lq, p.head_dim, qm, q);
        fp4_quantize<D, FP4Operand::Key><<<dim3(nk / 16, kp), D, 0, stream>>>(p.k, p.hk, p.lk, p.head_dim, km, k);
        fp4_quantize<D, FP4Operand::Value><<<dim3(nk / 16, kp), D, 0, stream>>>(p.v, p.hk, p.lk, p.head_dim, nullptr, v);
        for (int first = 0; first < groups * qp; first += work.delta_rows) {
            const int count = std::min(work.delta_rows, groups * qp - first);
            fp4_delta<D><<<dim3(nk / 32, (count + 7) / 8), 256, 0, stream>>>(p, first, count, groups * (p.hq / p.hk), qm, km, delta);
            fp4_attention<D><<<count, 256, 0, stream>>>(p, first, groups, nk, q, k, v, delta);
        }
        return cudaPeekAtLastError() == cudaSuccess;
    }

#undef SD_SAGE_NVFP4
}  // namespace sd_cuda::sage

#endif
