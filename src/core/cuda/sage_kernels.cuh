#ifndef SD_CORE_CUDA_SAGE_KERNELS_CUH
#define SD_CORE_CUDA_SAGE_KERNELS_CUH

// Quantization kernels and launchers for SageAttention and INT8 attention. This header has
// no ggml dependency so operator-level tests can drive every kernel directly.

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "sageattention/attn.cuh"
#include "sageattention/attn_fp8.cuh"
#include "sageattention/attn_int8.cuh"

namespace sd_cuda::sage {

    // The fixed Hadamard rotation reduces INT8 error on outlier-heavy activations.
    inline constexpr bool int8_attention_rotation = true;

    enum class Kernel {
        Fp16Pv,
        Fp8,
        Fp8PlusPlus,
        Int8,
        Fp4,
    };

    // FP32 or FP16 [head_dim][len][heads][batch] with element strides for the token, head and
    // batch dimensions; channels are contiguous.
    struct Input {
        const void* data    = nullptr;
        bool f16            = false;
        int64_t token       = 0;
        int64_t head        = 0;
        int64_t batch       = 0;
        const int* order    = nullptr;
        const float* prefix = nullptr;
        int prefix_tokens   = 0;
        int prefix_head     = 0;
    };

    // q, k and v are read in place. head_dim is the real head dimension; the kernels zero-pad
    // it to 64, 128 or 256 and write only the real channels of the FP32 output
    // [batch][lq][hq][head_dim]. mask, when set, is an additive FP16 [planes][rows][lk] tensor;
    // query plane batch * hq + head reads mask plane (batch * hq + head) % mask_planes, and rows
    // is either 1 (shared by all queries) or lq. mask_class optionally holds the
    // sage_mask_classify result for the INT8 kernel's query block size. v_scale multiplies V
    // before the FP16 conversion of the FP16 PV kernel and divides its output. The FP8 kernels
    // scale only a staged FP16 output; the other quantized kernels ignore it.
    struct Problem {
        Input q;
        Input k;
        Input v;
        const half* mask          = nullptr;
        const uint8_t* mask_class = nullptr;
        float* out                = nullptr;
        int head_dim              = 0;
        int lq                    = 0;
        int lk                    = 0;
        int hq                    = 0;
        int hk                    = 0;
        int batch                 = 0;
        int mask_rows             = 0;
        int mask_planes           = 0;
        float scale               = 0.0f;
        float v_scale             = 1.0f;
        bool query_quantized      = false;
        bool key_quantized        = false;
        int kv_groups             = 1;
    };

    inline int pad_to(int value, int multiple) {
        return (value + multiple - 1) / multiple * multiple;
    }

    inline int padded_head_dim(int head_dim) {
        return head_dim <= 64 ? 64 : head_dim <= 128 ? 128
                                                     : 256;
    }

    inline int int8_cta_q(int head_dim) {
        return padded_head_dim(head_dim) == 256 ? 64 : 128;
    }

    struct Workspace {
        size_t q          = 0;
        size_t k          = 0;
        size_t q_scale    = 0;
        size_t k_scale    = 0;
        size_t k_mean     = 0;
        size_t q_mean     = 0;
        size_t delta      = 0;
        int delta_rows    = 0;
        size_t v          = 0;
        size_t v_scale    = 0;
        size_t v_mean     = 0;
        size_t stats      = 0;
        size_t counters   = 0;
        size_t output     = SIZE_MAX;
        size_t mask_class = 0;
        size_t size       = 0;

        Workspace(const Problem& p, Kernel kernel) {
            const size_t D         = padded_head_dim(p.head_dim);
            const size_t q_planes  = size_t(p.hq) * p.batch;
            const size_t kv_planes = size_t(p.hk) * p.batch;
            if (kernel == Kernel::Fp4) {
                const size_t nq = pad_to(p.lq, 128) * q_planes;
                const size_t nk = pad_to(p.lk, 128) * kv_planes;
                q               = reserve(D * nq / 2);
                k               = reserve(D * nk / 2);
                v               = reserve(D * nk / 2);
                q_scale         = reserve(D * nq / 16);
                k_scale         = reserve(D * nk / 16);
                v_scale         = reserve(D * nk / 16);
                q_mean          = reserve(D * (nq / 128) * sizeof(float));
                k_mean          = reserve(D * kv_planes * sizeof(float));
                stats           = reserve(D * 3 * stat_chunks(p) * kv_planes * sizeof(float));
                counters        = reserve(kv_planes * sizeof(uint32_t));
                // Stream the query-block corrections in batches to bound quadratic scratch space.
                constexpr int max_delta_elements = 64 * 1024 * 1024 / sizeof(float);
                const int stride                 = pad_to(p.lk, 128);
                delta_rows                       = std::min(int(nq / 128), std::max(1, max_delta_elements / stride));
                delta                            = reserve(size_t(delta_rows) * stride * sizeof(float));
                return;
            }
            q       = reserve(D * p.lq * q_planes);
            k       = reserve(D * p.lk * kv_planes);
            q_scale = reserve(size_t(pad_to(p.lq, 128)) / 32 * 8 * q_planes * sizeof(float));
            k_scale = reserve(size_t(pad_to(p.lk, 64)) / 64 * 4 * kv_planes * sizeof(float));
            k_mean  = reserve(D * kv_planes * sizeof(float));
            // INT8 and FP8 V, or the FP16 copy of V for the FP16 PV kernel.
            v        = reserve(D * pad_to(p.lk, 64) * kv_planes * (kernel == Kernel::Fp16Pv ? sizeof(half) : 1));
            v_scale  = reserve(D * kv_planes * sizeof(float));
            v_mean   = reserve(D * kv_planes * sizeof(float));
            stats    = reserve(D * 3 * 2 * stat_chunks(p) * kv_planes * sizeof(float));
            counters = reserve(2 * kv_planes * sizeof(uint32_t));
            if (kernel == Kernel::Fp16Pv || (kernel != Kernel::Int8 && p.head_dim != int(D)))
                output = reserve(D * p.lq * q_planes * sizeof(half));
            if (p.mask && !p.mask_class)
                mask_class = reserve(size_t(p.mask_planes) * mask_q_blocks(p) * mask_k_tiles(p));
        }

        static int mask_q_blocks(const Problem& p) {
            return p.mask_rows == 1 ? 1 : pad_to(p.lq, int8_cta_q(p.head_dim)) / int8_cta_q(p.head_dim);
        }

        // Token chunks per plane of the K/V statistics pass.
        static int stat_chunks(const Problem& p) {
            return std::max(1, std::min(32, p.lk / 256));
        }

        static int mask_k_tiles(const Problem& p) {
            return pad_to(p.lk, 64) / 64;
        }

        size_t reserve(size_t bytes) {
            const size_t offset = size;
            size += (bytes + 255) / 256 * 256;
            return offset;
        }
    };

    static __device__ __forceinline__ float warp_reduce_max(float x) {
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, offset));
        return x;
    }

    static __device__ __forceinline__ size_t plane_offset(const Input& t, int heads, int plane) {
        return size_t(plane / heads) * t.batch + size_t(plane % heads) * t.head;
    }

    static __device__ __forceinline__ float load(const Input& t, size_t offset) {
        return t.f16 ? __half2float(static_cast<const half*>(t.data)[offset]) : static_cast<const float*>(t.data)[offset];
    }

    // Both parts have the same token stride. The head stride can differ when tokens
    // are contiguous within each head. Split inputs have a single batch.
    template <bool Split>
    static __device__ __forceinline__ float load_kv(const Input& in, int plane, size_t base, int token, int channel) {
        if constexpr (Split) {
            if (token < in.prefix_tokens)
                return in.prefix[plane * in.prefix_head + token * int(in.token) + channel];
            return static_cast<const float*>(in.data)[base + (token - in.prefix_tokens) * int(in.token) + channel];
        }
        return load(in, base + size_t(token) * in.token + channel);
    }

    template <bool REORDER>
    static __device__ __forceinline__ int input_token(const Input& input, int plane, int length, int token) {
        if constexpr (REORDER)
            return input.order[size_t(plane) * length + token];
        return token;
    }

    // Converts the padded FP16 output to FP32 [rows][head_dim].
    static __global__ void sage_output(const half* input, float* output, int head_dim, int padded, int count, float scale) {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < count)
            output[i] = __half2float(input[size_t(i / head_dim) * padded + i % head_dim]) * scale;
    }

    // Fixed +-1 diagonal of the Hadamard rotation; Q and K must use the same signs.
    static __device__ __forceinline__ float sage_rotation_sign(uint32_t channel) {
        uint32_t h = channel * 0x9E3779B1u;
        h ^= h >> 15;
        h *= 0x2C1B3C6Du;
        h ^= h >> 12;
        return (h & 1u) ? -1.0f : 1.0f;
    }

    // Applies x <- H * S * x / sqrt(D) to one token whose channel lane + 32 * j is held in x[j]
    // by every lane of the warp. Strides of 32 and above stay in registers; lower strides
    // exchange values between lanes.
    template <int D>
    static __device__ __forceinline__ void sage_hadamard(float* x, int lane) {
        constexpr int N = D / 32;
#pragma unroll
        for (int j = 0; j < N; ++j)
            x[j] *= sage_rotation_sign(uint32_t(lane + 32 * j));
#pragma unroll
        for (int s = 1; s < N; s <<= 1) {
#pragma unroll
            for (int j = 0; j < N; ++j) {
                if ((j & s) == 0) {
                    const float a = x[j];
                    const float b = x[j + s];
                    x[j]          = a + b;
                    x[j + s]      = a - b;
                }
            }
        }
#pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const float other = __shfl_xor_sync(0xffffffff, x[j], s);
                x[j]              = (lane & s) ? other - x[j] : x[j] + other;
            }
        }
        const float norm = rsqrtf(float(D));
#pragma unroll
        for (int j = 0; j < N; ++j)
            x[j] *= norm;
    }

    enum class ValueQuant {
        None,
        Int8,
        Fp8,
    };

    struct StatsArgs {
        Input k;
        Input v;
        int heads;
        int head_dim;
        int length;
        float* partial;
        uint32_t* counters;
        float* k_mean;
        float* v_mean;
        float* v_scale;
        ValueQuant value;
        float fp8_max;
        int first_plane = 0;
    };

    // blockIdx.z 0 reduces K to its channel mean; 1 reduces V to the per-channel INT8 mean and
    // scale of V - mean, or the FP8 scale of V. Each block covers one token chunk of a plane
    // and the last block of the plane combines the chunk partials in a fixed order.
    template <int D, bool ValueOnly = false, bool Split = false>
    static __global__ void __launch_bounds__(256) sage_kv_stats(const StatsArgs a) {
        constexpr int ROWS = 256 / D;
        const bool value   = ValueOnly || blockIdx.z == 1;
        const Input& in    = value ? a.v : a.k;
        const int plane    = blockIdx.y + a.first_plane;
        const int channel  = threadIdx.x % D;
        const int row      = threadIdx.x / D;
        const int chunks   = gridDim.x;
        const int per      = (a.length + chunks - 1) / chunks;
        const int begin    = blockIdx.x * per;
        const int end      = min(a.length, begin + per);
        float sum = 0.0f, lo = INFINITY, hi = -INFINITY;
        if (channel < a.head_dim) {
            const size_t base = plane_offset(in, a.heads, plane);
            int token         = begin + row;
            // Batches of independent loads keep enough reads in flight.
            for (; token + 7 * ROWS < end; token += 8 * ROWS) {
                float x[8];
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    x[j] = load_kv<Split>(in, plane, base, token + j * ROWS, channel);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sum += x[j];
                    lo = fminf(lo, x[j]);
                    hi = fmaxf(hi, x[j]);
                }
            }
            for (; token < end; token += ROWS) {
                const float x = load_kv<Split>(in, plane, base, token, channel);
                sum += x;
                lo = fminf(lo, x);
                hi = fmaxf(hi, x);
            }
        }
        if constexpr (ROWS > 1) {
            __shared__ float rows[3][256];
            rows[0][threadIdx.x] = sum;
            rows[1][threadIdx.x] = lo;
            rows[2][threadIdx.x] = hi;
            __syncthreads();
            if (row == 0) {
                for (int i = 1; i < ROWS; ++i) {
                    sum += rows[0][threadIdx.x + i * D];
                    lo = fminf(lo, rows[1][threadIdx.x + i * D]);
                    hi = fmaxf(hi, rows[2][threadIdx.x + i * D]);
                }
            }
        }
        if (chunks > 1) {
            // Split K/V have one batch. Each group owns a slice of both counter arrays.
            const int slot = blockIdx.z * (Split ? a.heads : gridDim.y) + plane;
            float* partial = a.partial + (size_t(slot) * chunks + blockIdx.x) * 3 * D + channel;
            if (row == 0) {
                partial[0]     = sum;
                partial[D]     = lo;
                partial[2 * D] = hi;
            }
            __threadfence();
            __shared__ bool last;
            __syncthreads();
            if (threadIdx.x == 0)
                last = atomicAdd(&a.counters[slot], 1u) == uint32_t(chunks - 1);
            __syncthreads();
            if (!last)
                return;
            __threadfence();
            if (row == 0) {
                const float* src = partial - size_t(blockIdx.x) * 3 * D;
                sum = 0.0f, lo = INFINITY, hi = -INFINITY;
                for (int chunk = 0; chunk < chunks; ++chunk, src += 3 * D) {
                    sum += __ldcg(src);
                    lo = fminf(lo, __ldcg(src + D));
                    hi = fmaxf(hi, __ldcg(src + 2 * D));
                }
            }
        }
        if (row != 0)
            return;
        const size_t out = size_t(plane) * D + channel;
        if (!value) {
            a.k_mean[out] = sum / a.length;
            return;
        }
        if (a.value == ValueQuant::Int8) {
            const float mean = sum / a.length;
            a.v_mean[out]    = mean;
            a.v_scale[out]   = fmaxf(fmaxf(hi - mean, mean - lo), 1e-7f) / 127.0f;
        } else {
            a.v_scale[out] = fmaxf(fmaxf(hi, -lo), 1e-7f) / a.fp8_max;
        }
    }

    struct QuantArgs {
        Input q;
        Input k;
        Input v;
        int head_dim;
        int lq;
        int lk;
        int hq;
        int hk;
        int padded_kv;
        int q_blocks;
        int k_blocks;
        int v_blocks;
        int q_planes;
        int kv_planes;
        int8_t* q_out;
        int8_t* k_out;
        int8_t* v_out;
        float* q_scale;
        float* k_scale;
        const float* k_mean;
        const float* v_scale;
        const float* v_mean;
        int first_plane;
    };

    // Per-thread INT8 groups matching upstream sageattention/triton/quant_per_thread.py: eight
    // groups of four tokens per 32 queries, one warp per group. With ROTATE, every token is
    // multiplied by the shared orthogonal Hadamard rotation; QK^T is unchanged while channel
    // outliers are spread before taking amax.
    template <int D, bool ROTATE, bool REORDER>
    static __device__ __forceinline__ void sage_quantize_query(const QuantArgs& a, int plane, int block) {
        constexpr int VALUES = D / 8;
        const int group      = threadIdx.x / 32;
        const int lane       = threadIdx.x % 32;
        const size_t base    = plane_offset(a.q, a.hq, plane);
        float values[VALUES];
#pragma unroll
        for (int i = 0; i < VALUES; ++i) {
            const int index   = lane + i * 32;
            const int channel = index % D;
            const int token   = block * 32 + index / D * 8 + group;
            values[i]         = token < a.lq && channel < a.head_dim ? load(a.q, base + size_t(input_token<REORDER>(a.q, plane, a.lq, token)) * a.q.token + channel) : 0.0f;
        }
        if constexpr (ROTATE) {
#pragma unroll
            for (int row = 0; row < 4; ++row)
                sage_hadamard<D>(values + row * (D / 32), lane);
        }
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < VALUES; ++i)
            amax = fmaxf(amax, fabsf(values[i]));
        const float scale = warp_reduce_max(amax) / 127.0f + 1e-7f;
        if (lane == 0)
            a.q_scale[(size_t(plane) * a.q_blocks + block) * 8 + group] = scale;
        int8_t* out = a.q_out + size_t(plane) * a.lq * D;
#pragma unroll
        for (int i = 0; i < VALUES; ++i) {
            const int index = lane + i * 32;
            const int token = block * 32 + index / D * 8 + group;
            if (token < a.lq) {
                const float value                  = values[i] / scale;
                out[size_t(token) * D + index % D] = int8_t(__float2int_rz(value + copysignf(0.5f, value)));
            }
        }
    }

    // Four per-thread groups of 16 keys per 64-key tile after K smoothing; two warps share a
    // group and combine their maxima through shared memory.
    template <int D, bool ROTATE, bool REORDER, bool Split>
    static __device__ __forceinline__ void sage_quantize_key(const QuantArgs& a, int plane, int block) {
        constexpr int VALUES = D / 4;
        const int warp       = threadIdx.x / 32;
        const int group      = warp / 2;
        const int lane       = threadIdx.x % 32;
        const size_t base    = plane_offset(a.k, a.hk, plane);
        const float* mean    = a.k_mean + size_t(plane) * D;
        float values[VALUES];
#pragma unroll
        for (int i = 0; i < VALUES; ++i) {
            const int index   = lane + i * 32;
            const int channel = index % D;
            const int row     = warp % 2 * 8 + index / D;
            const int token   = block * 64 + row / 2 * 8 + group * 2 + row % 2;
            values[i]         = token < a.lk && channel < a.head_dim ? load_kv<Split>(a.k, plane, base, input_token<REORDER>(a.k, plane, a.lk, token), channel) - mean[channel] : 0.0f;
        }
        if constexpr (ROTATE) {
#pragma unroll
            for (int row = 0; row < 8; ++row)
                sage_hadamard<D>(values + row * (D / 32), lane);
        }
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < VALUES; ++i)
            amax = fmaxf(amax, fabsf(values[i]));
        __shared__ float maxima[8];
        amax = warp_reduce_max(amax);
        if (lane == 0)
            maxima[warp] = amax;
        __syncthreads();
        const float scale = fmaxf(maxima[group * 2], maxima[group * 2 + 1]) / 127.0f + 1e-7f;
        if (lane == 0 && warp % 2 == 0)
            a.k_scale[(size_t(plane) * a.k_blocks + block) * 4 + group] = scale;
        int8_t* out = a.k_out + size_t(plane) * a.lk * D;
#pragma unroll
        for (int i = 0; i < VALUES; ++i) {
            const int index = lane + i * 32;
            const int row   = warp % 2 * 8 + index / D;
            const int token = block * 64 + row / 2 * 8 + group * 2 + row % 2;
            if (token < a.lk) {
                const float value                  = values[i] / scale;
                out[size_t(token) * D + index % D] = int8_t(__float2int_rz(value + copysignf(0.5f, value)));
            }
        }
    }

    // V [plane][head_dim][padded_kv] in the permuted, transposed token order that the 8-bit
    // MMA consumes: INT8 of V - mean, or FP8 E4M3.
    template <int D, ValueQuant VALUE, bool REORDER, bool Split>
    static __device__ __forceinline__ void sage_quantize_value(const QuantArgs& a, int plane, int block) {
        __shared__ uint8_t tile[32][D + 4];
        const int first    = block * 32;
        const size_t base  = plane_offset(a.v, a.hk, plane);
        const float* scale = a.v_scale + size_t(plane) * D;
        const float* mean  = a.v_mean + size_t(plane) * D;
#pragma unroll
        for (int i = threadIdx.x; i < 32 * D; i += 256) {
            const int token   = first + i / D;
            const int channel = i % D;
            float value       = 0.0f;
            if (token < a.lk && channel < a.head_dim) {
                value = load_kv<Split>(a.v, plane, base, input_token<REORDER>(a.v, plane, a.lk, token), channel);
                if constexpr (VALUE == ValueQuant::Int8)
                    value -= mean[channel];
                value /= scale[channel];
            }
            const int row      = i / D;
            const int permuted = row / 16 * 16 + row % 16 / 8 * 2 + row % 8 / 2 * 4 + row % 2;
            if constexpr (VALUE == ValueQuant::Int8) {
                tile[permuted][channel] = uint8_t(int8_t(__float2int_rn(fminf(fmaxf(value, -127.0f), 127.0f))));
            } else {
                tile[permuted][channel] = __nv_cvt_float_to_fp8(value, __NV_SATFINITE, __NV_E4M3);
            }
        }
        __syncthreads();
        int8_t* out = a.v_out + size_t(plane) * D * a.padded_kv;
        for (int i = threadIdx.x; i < 32 * D; i += 256)
            out[size_t(i / 32) * a.padded_kv + first + i % 32] = tile[i % 32][i / 32];
    }

    // Consume split K/V while the statistics pass is still hot in L2, before streaming Q.
    template <int D, bool ROTATE, ValueQuant VALUE, bool REORDER, bool Split = false>
    static __global__ void __launch_bounds__(256) sage_quantize_qkv(const QuantArgs a) {
        int block = Split ? gridDim.x - 1 - blockIdx.x : blockIdx.x;
        if (block < a.q_blocks * a.q_planes) {
            sage_quantize_query<D, ROTATE, REORDER>(a, block / a.q_blocks, block % a.q_blocks);
            return;
        }
        block -= a.q_blocks * a.q_planes;
        if (block < a.k_blocks * a.kv_planes) {
            sage_quantize_key<D, ROTATE, REORDER, Split>(a, a.first_plane + block / a.k_blocks, block % a.k_blocks);
            return;
        }
        if constexpr (VALUE != ValueQuant::None) {
            block -= a.k_blocks * a.kv_planes;
            sage_quantize_value<D, VALUE, REORDER, Split>(a, a.first_plane + block / a.v_blocks, block % a.v_blocks);
        }
    }

    // Per-warp INT8 groups of TOKENS tokens for the FP16 PV kernel.
    template <int D, int TOKENS, bool SMOOTH>
    static __global__ void sage_quantize(const Input input, int heads, int head_dim, const float* mean, int8_t* output, float* scales, int length) {
        constexpr int VALUES = D * TOKENS / 256;
        const int plane      = blockIdx.y;
        const int first      = blockIdx.x * TOKENS;
        const size_t base    = plane_offset(input, heads, plane);
        float values[VALUES];
        float amax = 1e-7f;
#pragma unroll
        for (int i = 0; i < VALUES; ++i) {
            const int index   = threadIdx.x + i * 256;
            const int token   = first + index / D;
            const int channel = index % D;
            float value       = 0.0f;
            if (token < length && channel < head_dim) {
                value = load(input, base + size_t(token) * input.token + channel);
                if constexpr (SMOOTH)
                    value -= mean[size_t(plane) * D + channel];
            }
            values[i] = value;
            amax      = fmaxf(amax, fabsf(value));
        }
        amax = warp_reduce_max(amax);
        __shared__ float maxima[8];
        if (threadIdx.x % 32 == 0)
            maxima[threadIdx.x / 32] = amax;
        __syncthreads();
        if (threadIdx.x < 32) {
            amax = threadIdx.x < 8 ? maxima[threadIdx.x] : 1e-7f;
            amax = warp_reduce_max(amax);
            if (threadIdx.x == 0) {
                maxima[0]                                      = amax;
                scales[size_t(plane) * gridDim.x + blockIdx.x] = amax / 127.0f;
            }
        }
        __syncthreads();
        const float inverse_scale = 127.0f / maxima[0];
        int8_t* out               = output + size_t(plane) * length * D;
#pragma unroll
        for (int i = 0; i < VALUES; ++i) {
            const int index = threadIdx.x + i * 256;
            const int token = first + index / D;
            if (token < length)
                out[size_t(token) * D + index % D] = int8_t(__float2int_rn(values[i] * inverse_scale));
        }
    }

    // FP16 copy of V [plane][length][D] for the FP16 PV kernel.
    template <int D>
    static __global__ void sage_value_half(const Input v, int heads, int head_dim, int length, float scale, half* output) {
        const int index = blockIdx.x * 256 + threadIdx.x;
        const int token = index / D;
        if (token >= length)
            return;
        const int channel = index % D;
        const int plane   = blockIdx.y;
        float value       = 0.0f;
        if (channel < head_dim)
            value = load(v, plane_offset(v, heads, plane) + size_t(token) * v.token + channel) * scale;
        output[(size_t(plane) * length + token) * D + channel] = __float2half(value);
    }

    // Classifies each (query block, 64-key tile) of an additive mask as all zero, mixed, or
    // fully masked so the attention kernel can skip mask reads and fully masked tiles.
    static __global__ void sage_mask_classify(const half* mask, uint8_t* classes, int length, int rows, int block_rows, int q_blocks, int k_tiles) {
        const int tile  = blockIdx.x;
        const int qb    = blockIdx.y;
        const int plane = blockIdx.z;
        const int r0    = qb * block_rows;
        const int r1    = min(rows, r0 + block_rows);
        const int c0    = tile * 64;
        const int width = min(length, c0 + 64) - c0;
        bool all_inf    = true;
        bool all_zero   = true;
        for (int i = threadIdx.x; i < (r1 - r0) * width; i += blockDim.x) {
            const half x = mask[(size_t(plane) * rows + r0 + i / width) * length + c0 + i % width];
            all_inf      = all_inf && __hisinf(x) < 0;
            all_zero     = all_zero && __half2float(x) == 0.0f;
        }
        all_inf  = __syncthreads_and(all_inf);
        all_zero = __syncthreads_and(all_zero);
        if (threadIdx.x == 0)
            classes[(size_t(plane) * q_blocks + qb) * k_tiles + tile] =
                all_inf ? sageattention::kInt8BlockSkip : all_zero ? sageattention::kInt8BlockPlain
                                                                   : sageattention::kInt8BlockMixed;
    }

    // Classifies mask [planes][rows][length] into [planes][q_blocks][64-key tiles] for query
    // blocks of block_rows rows; a mask with one row has a single query block.
    inline void classify_mask(cudaStream_t stream, const half* mask, uint8_t* classes, int length, int rows, int planes, int block_rows) {
        const int q_blocks = rows == 1 ? 1 : (rows + block_rows - 1) / block_rows;
        sage_mask_classify<<<dim3(pad_to(length, 64) / 64, q_blocks, planes), 256, 0, stream>>>(
            mask, classes, length, rows, rows == 1 ? 1 : block_rows, q_blocks, pad_to(length, 64) / 64);
    }

    struct Buffers {
        int8_t* q;
        int8_t* k;
        int8_t* v;
        float* q_scale;
        float* k_scale;
        float* k_mean;
        float* v_scale;
        float* v_mean;

        Buffers(char* data, const Workspace& work)
            : q(reinterpret_cast<int8_t*>(data + work.q)),
              k(reinterpret_cast<int8_t*>(data + work.k)),
              v(reinterpret_cast<int8_t*>(data + work.v)),
              q_scale(reinterpret_cast<float*>(data + work.q_scale)),
              k_scale(reinterpret_cast<float*>(data + work.k_scale)),
              k_mean(reinterpret_cast<float*>(data + work.k_mean)),
              v_scale(reinterpret_cast<float*>(data + work.v_scale)),
              v_mean(reinterpret_cast<float*>(data + work.v_mean)) {}
    };

    // Reduces K, and V unless value is None, to the statistics the quantizers need.
    template <int D>
    static void run_stats(cudaStream_t stream, const Problem& p, char* data, const Workspace& work, const Buffers& b, ValueQuant value, float fp8_max, int first = 0, int count = 0) {
        const int kv_planes = p.hk * p.batch;
        const int chunks    = Workspace::stat_chunks(p);
        const int tensors   = value == ValueQuant::None ? 1 : 2;
        auto* counters      = reinterpret_cast<uint32_t*>(data + work.counters);
        if (chunks > 1 && first == 0)
            cudaMemsetAsync(counters, 0, size_t(tensors) * kv_planes * sizeof(uint32_t), stream);
        const StatsArgs args = {p.k, p.v, p.hk, p.head_dim, p.lk, reinterpret_cast<float*>(data + work.stats), counters,
                                b.k_mean, b.v_mean, b.v_scale, value, fp8_max, first};
        if (p.key_quantized)
            sage_kv_stats<D, true><<<dim3(chunks, count ? count : kv_planes), 256, 0, stream>>>(args);
        else if (p.k.prefix)
            sage_kv_stats<D, false, true><<<dim3(chunks, count ? count : kv_planes, tensors), 256, 0, stream>>>(args);
        else
            sage_kv_stats<D><<<dim3(chunks, kv_planes, tensors), 256, 0, stream>>>(args);
    }

    template <int D, bool ROTATE, ValueQuant VALUE, bool REORDER = false>
    static void run_quantize(cudaStream_t stream, const Problem& p, const Buffers& b, int first = 0, int count = 0) {
        const int padded = pad_to(p.lk, 64);
        QuantArgs args   = {};
        args.q           = p.q;
        args.k           = p.k;
        args.v           = p.v;
        args.head_dim    = p.head_dim;
        args.lq          = p.lq;
        args.lk          = p.lk;
        args.hq          = p.hq;
        args.hk          = p.hk;
        args.padded_kv   = padded;
        args.q_blocks    = pad_to(p.lq, 128) / 32;
        args.k_blocks    = p.key_quantized ? 0 : padded / 64;
        args.v_blocks    = padded / 32;
        args.q_planes    = p.query_quantized || first != 0 ? 0 : p.hq * p.batch;
        args.kv_planes   = count ? count : p.hk * p.batch;
        args.first_plane = first;
        args.q_out       = b.q;
        args.k_out       = b.k;
        args.v_out       = b.v;
        args.q_scale     = b.q_scale;
        args.k_scale     = b.k_scale;
        args.k_mean      = b.k_mean;
        args.v_scale     = b.v_scale;
        args.v_mean      = b.v_mean;
        const int blocks = args.q_blocks * args.q_planes + args.k_blocks * args.kv_planes +
                           (VALUE == ValueQuant::None ? 0 : args.v_blocks * args.kv_planes);
        if constexpr (VALUE == ValueQuant::Fp8) {
            if (p.k.prefix) {
                sage_quantize_qkv<D, ROTATE, VALUE, REORDER, true><<<blocks, 256, 0, stream>>>(args);
                return;
            }
        }
        sage_quantize_qkv<D, ROTATE, VALUE, REORDER><<<blocks, 256, 0, stream>>>(args);
    }

    inline int fp8_kv_groups(const Problem& p, int l2_bytes, int sm_count) {
        if ((!p.k.prefix && !(p.query_quantized && p.key_quantized)) || p.v.f16 || l2_bytes <= 0 || sm_count <= 0)
            return 1;

        // Split K/V reuse both inputs. When K is already packed, grouping V
        // alone only pays off for larger working sets.
        const size_t tensors          = p.key_quantized ? 1 : 2;
        const size_t min_input_caches = p.key_quantized ? 3 : 1;
        const int planes              = p.hk * p.batch;
        const size_t input_bytes      = tensors * p.head_dim * p.lk * sizeof(float);
        if (input_bytes * planes < min_input_caches * l2_bytes)
            return 1;
        const size_t packed_bytes = tensors * padded_head_dim(p.head_dim) * pad_to(p.lk, 64);
        const int fit             = int(l2_bytes / (input_bytes + packed_bytes));
        if (fit == 0)
            return 1;

        // Even the smallest group should supply one statistics block per SM.
        const int groups = 1 + (planes - 1) / fit;
        return int64_t(planes / groups) * Workspace::stat_chunks(p) >= sm_count ? groups : 1;
    }

    // A staged FP16 output of the FP8 kernels holds O times this scale, because O can exceed the
    // FP16 range. A scale above one would only move O closer to that limit.
    static float fp8_output_scale(const Problem& p) {
        return std::min(p.v_scale, 1.0f);
    }

    template <int D, bool PLUS_PLUS, bool ROTATE>
    static void run_fp8(cudaStream_t stream, const Problem& p, char* data, const Workspace& work) {
        const int lq = p.lq, lk = p.lk, padded = pad_to(lk, 64);
        const int hq = p.hq, hk = p.hk, batch = p.batch;
        const Buffers b(data, work);
        const int planes = p.hk * p.batch;
        const int groups = p.kv_groups;
        for (int i = 0; i < groups; ++i) {
            const int first = i * (planes / groups) + std::min(i, planes % groups);
            const int count = planes / groups + (i < planes % groups);
            // The smaller V range keeps the FP16 instruction accumulator finite in SageAttention2++.
            run_stats<D>(stream, p, data, work, b, ValueQuant::Fp8, PLUS_PLUS ? 2.25f : 448.0f, first, count);
            run_quantize<D, ROTATE, ValueQuant::Fp8>(stream, p, b, first, count);
        }
        const float out_scale = work.output == SIZE_MAX ? 1.0f : fp8_output_scale(p);

        auto launch = [&](auto* out) {
            using Output = std::remove_pointer_t<decltype(out)>;
            auto kernel  = sageattention::qk_int_sv_f8_attn_kernel<128, 64, 32, 64, D,
                                                                   sageattention::DataType::kInt8, sageattention::QuantGranularity::kPerThread,
                                                                   sageattention::QuantGranularity::kPerThread, float, true, Output,
                                                                   sageattention::ComputeUnit::kCudaCore, sageattention::MaskMode::kNone, false, true, false, PLUS_PLUS>;
            kernel<<<dim3(pad_to(lq, 128) / 128, hq, batch), dim3(32, 4), 256 * D, stream>>>(
                b.q, b.k, b.v, out, nullptr, b.q_scale, b.k_scale, b.v_scale, nullptr, lq, lk, hq / hk,
                D * lq * hq, D, D * lq, D * lk * hk, D, D * lk,
                D * padded * hk, D * padded, padded, D * lq * hq, D * hq, D, p.scale, out_scale);
        };
        if (work.output == SIZE_MAX)
            launch(p.out);
        else
            launch(reinterpret_cast<half*>(data + work.output));
    }

    template <int D>
    static void run_fp16_pv(cudaStream_t stream, const Problem& p, char* data, const Workspace& work) {
        const int lq = p.lq, lk = p.lk;
        const int hq = p.hq, hk = p.hk, batch = p.batch;
        const Buffers b(data, work);
        auto* v   = reinterpret_cast<half*>(data + work.v);
        auto* out = reinterpret_cast<half*>(data + work.output);

        run_stats<D>(stream, p, data, work, b, ValueQuant::None, 0.0f);
        sage_quantize<D, 32, false><<<dim3(pad_to(lq, 128) / 32, hq * batch), 256, 0, stream>>>(p.q, hq, p.head_dim, nullptr, b.q, b.q_scale, lq);
        sage_quantize<D, 64, true><<<dim3(pad_to(lk, 64) / 64, hk * batch), 256, 0, stream>>>(p.k, hk, p.head_dim, b.k_mean, b.k, b.k_scale, lk);
        sage_value_half<D><<<dim3((lk * D + 255) / 256, hk * batch), 256, 0, stream>>>(p.v, hk, p.head_dim, lk, p.v_scale, v);

        constexpr size_t shared_bytes = (128 + 64 + 64 * 2) * D;
        auto kernel                   = sageattention::qk_int_sv_f16_attn_kernel<128, 64, 32, 64, D,
                                                                                 sageattention::DataType::kInt8, sageattention::QuantGranularity::kPerWarp,
                                                                                 sageattention::QuantGranularity::kPerWarp, float, false, half,
                                                                                 sageattention::ComputeUnit::kTensorCore, sageattention::MaskMode::kNone, false, false>;
        kernel<<<dim3(pad_to(lq, 128) / 128, hq, batch), dim3(32, 4), shared_bytes, stream>>>(
            b.q, b.k, v, out, nullptr, b.q_scale, b.k_scale, nullptr,
            lq, lk, hq / hk,
            D * lq * hq, D, D * lq,
            D * lk * hk, D, D * lk,
            D * lk * hk, D, D * lk,
            D * lq * hq, D * hq, D,
            p.scale);
    }

    template <int D, int CTA_Q, sageattention::Int8MaskMode MASK, bool ROUTED = false>
    static bool launch_int8_kernel(cudaStream_t stream, const sageattention::Int8AttnParams& params, int lq, int hq, int batch) {
        constexpr int WARP_Q  = D == 256 ? 16 : 32;
        constexpr size_t smem = sageattention::int8_attn_smem_bytes<CTA_Q, D>();
        auto kernel           = sageattention::qk_int8_sv_int8_attn_kernel<CTA_Q, WARP_Q, D, MASK, ROUTED>;
        if constexpr (smem > 48 * 1024) {
            if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)) != cudaSuccess)
                return false;
        }
        kernel<<<dim3(pad_to(lq, CTA_Q) / CTA_Q, hq, batch), dim3(32, CTA_Q / WARP_Q), smem, stream>>>(params);
        return true;
    }

    template <int D, bool ROTATE, bool REORDER = false>
    static sageattention::Int8AttnParams prepare_int8(cudaStream_t stream, const Problem& p, char* data, const Workspace& work) {
        const int padded = pad_to(p.lk, 64);
        const Buffers b(data, work);
        run_stats<D>(stream, p, data, work, b, ValueQuant::Int8, 0.0f);
        run_quantize<D, ROTATE, ValueQuant::Int8, REORDER>(stream, p, b);

        sageattention::Int8AttnParams params = {};
        params.Q                             = b.q;
        params.K                             = b.k;
        params.V                             = b.v;
        params.O                             = p.out;
        params.Q_scale                       = b.q_scale;
        params.K_scale                       = b.k_scale;
        params.V_scale                       = b.v_scale;
        params.V_mean                        = b.v_mean;
        params.qo_len                        = uint32_t(p.lq);
        params.kv_len                        = uint32_t(p.lk);
        params.num_kv_groups                 = uint32_t(p.hq / p.hk);
        params.q_scale_stride                = uint32_t(pad_to(p.lq, 128) / 32 * 8);
        params.k_scale_stride                = uint32_t(padded / 64 * 4);
        params.padded_kv                     = uint32_t(padded);
        params.out_dim                       = uint32_t(p.head_dim);
        params.sm_scale                      = p.scale;
        params.output_order                  = p.q.order;
        return params;
    }

    template <int D, bool ROTATE>
    static bool run_int8(cudaStream_t stream, const Problem& p, char* data, const Workspace& work) {
        constexpr int CTA_Q = D == 256 ? 64 : 128;
        const int lq = p.lq, lk = p.lk, hq = p.hq, batch = p.batch;
        auto params = prepare_int8<D, ROTATE>(stream, p, data, work);
        if (!p.mask)
            return launch_int8_kernel<D, CTA_Q, sageattention::Int8MaskMode::kNone>(stream, params, lq, hq, batch);

        const bool key_mask  = p.mask_rows == 1;
        params.mask          = p.mask;
        params.mask_rows     = uint32_t(p.mask_rows);
        params.mask_planes   = uint32_t(p.mask_planes);
        params.mask_q_blocks = uint32_t(Workspace::mask_q_blocks(p));
        params.num_k_tiles   = uint32_t(Workspace::mask_k_tiles(p));
        if (p.mask_class) {
            params.block_class = p.mask_class;
        } else {
            auto* classes      = reinterpret_cast<uint8_t*>(data + work.mask_class);
            params.block_class = classes;
            classify_mask(stream, p.mask, classes, lk, p.mask_rows, p.mask_planes, CTA_Q);
        }
        if (key_mask)
            return launch_int8_kernel<D, CTA_Q, sageattention::Int8MaskMode::kKey>(stream, params, lq, hq, batch);
        return launch_int8_kernel<D, CTA_Q, sageattention::Int8MaskMode::kFull>(stream, params, lq, hq, batch);
    }

}  // namespace sd_cuda::sage

#if __CUDACC_VER_MAJOR__ * 1000 + __CUDACC_VER_MINOR__ * 10 >= 12080
#include "sage_fp4.cuh"
#endif

namespace sd_cuda::sage {

    template <int D>
    static bool run(cudaStream_t stream, const Problem& p, Kernel kernel, bool rotate, char* data) {
        const Workspace work(p, kernel);
        bool launched = true;
        switch (kernel) {
            case Kernel::Fp4:
#if __CUDACC_VER_MAJOR__ * 1000 + __CUDACC_VER_MINOR__ * 10 >= 12080
                if constexpr (D <= 128)
                    return run_fp4<D>(stream, p, data, work);
#endif
                return false;
            case Kernel::Int8:
                launched = rotate ? run_int8<D, true>(stream, p, data, work) : run_int8<D, false>(stream, p, data, work);
                break;
            case Kernel::Fp8:
            case Kernel::Fp8PlusPlus:
                if constexpr (D <= 128) {
                    const bool plus_plus = kernel == Kernel::Fp8PlusPlus;
#ifdef SD_SAGE_FP8_ROTATION
                    // Operator tests compare rotated FP8 inputs; production SageAttention never rotates.
                    if (rotate) {
                        plus_plus ? run_fp8<D, true, true>(stream, p, data, work) : run_fp8<D, false, true>(stream, p, data, work);
                        break;
                    }
#endif
                    plus_plus ? run_fp8<D, true, false>(stream, p, data, work) : run_fp8<D, false, false>(stream, p, data, work);
                } else {
                    launched = false;
                }
                break;
            case Kernel::Fp16Pv:
                if constexpr (D <= 128)
                    run_fp16_pv<D>(stream, p, data, work);
                else
                    launched = false;
                break;
        }
        if (!launched)
            return false;
        if (work.output == SIZE_MAX)
            return true;
        const int count   = p.head_dim * p.lq * p.hq * p.batch;
        const float scale = 1.0f / (kernel == Kernel::Fp16Pv ? p.v_scale : fp8_output_scale(p));
        sage_output<<<(count + 255) / 256, 256, 0, stream>>>(reinterpret_cast<const half*>(data + work.output), p.out, p.head_dim, D, count, scale);
        return true;
    }

    // Runs one attention problem. rotate applies the Hadamard rotation to Q/K before the
    // per-thread INT8 quantization of the INT8 kernel (and of the FP8 kernels in operator
    // tests built with SD_SAGE_FP8_ROTATION); the FP16 PV kernel ignores it.
    inline bool launch(cudaStream_t stream, const Problem& p, Kernel kernel, bool rotate, char* workspace) {
        if (p.mask && kernel != Kernel::Int8)
            return false;
        if (p.head_dim <= 0 || p.head_dim > 256)
            return false;
        switch (padded_head_dim(p.head_dim)) {
            case 64:
                return run<64>(stream, p, kernel, rotate, workspace);
            case 128:
                return run<128>(stream, p, kernel, rotate, workspace);
            default:
                return run<256>(stream, p, kernel, rotate, workspace);
        }
    }

}  // namespace sd_cuda::sage

#endif
