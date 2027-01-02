#ifndef __SD_CORE_CUDA_HIP_SAGE_KERNELS_CUH__
#define __SD_CORE_CUDA_HIP_SAGE_KERNELS_CUH__

#include "sageattention/hip/attn_fp16.cuh"
#include "sageattention/hip/attn_fp8.cuh"

#include <algorithm>
#include <type_traits>

namespace sd_hip::sage {
    constexpr int tile                = wave32::tile;
    constexpr int tile_elements       = tile * tile;
    constexpr int key_group           = 4 * tile;
    constexpr int query_waves         = 4;
    constexpr int query_block         = query_waves * tile;
    constexpr int attention_threads   = query_waves * wave32::lanes;
    constexpr int quant_threads       = 256;
    constexpr int stats_waves         = 8;
    constexpr int stats_threads       = stats_waves * wave32::lanes;
    constexpr int stats_per_channel   = 4;
    constexpr int transpose_threads   = tile / wave32::outputs * wave32::lanes;
    constexpr int workspace_alignment = 256;
    constexpr int small_dim           = 64;
    constexpr int large_dim           = 128;
    constexpr int wave64_qk_words     = sizeof(int4) / sizeof(int);

    constexpr int head_width(int64_t dim) {
        return dim <= small_dim ? small_dim : large_dim;
    }

    constexpr int64_t padded_queries(int64_t n) {
        return (n + tile - 1) / tile * tile;
    }

    constexpr int64_t padded_keys(int64_t n) {
        return (n + key_group - 1) / key_group * key_group;
    }

    template <int D>
    constexpr int quant_rows = quant_threads / (D / wave32::outputs);

    template <int D, int Width>
    static __device__ __forceinline__ int quant_offset(int index, int row, int channel) {
        static_assert(D % Width == 0);
        // The plane is tile-aligned. Use the local row for the intra-tile offset.
        return index / tile * (tile * D) + channel / Width * (tile * Width) + row % tile * Width + channel % Width;
    }

    template <int D>
    static __device__ __forceinline__ int quant_offset(int index, int row, int channel, bool wave64) {
        if (D == large_dim && wave64)
            return quant_offset<D, tile * wave64_qk_words>(index, row, channel);
        return quant_offset<D, tile>(index, row, channel);
    }

    struct Input {
        const void* data;
        size_t token, head, batch;
        bool f16;

        __device__ size_t offset(int plane, int heads, int row, int channel) const {
            return (plane / heads) * batch + (plane % heads) * head + row * token + channel;
        }

        __device__ float load(int plane, int heads, int row, int channel) const {
            const size_t index = offset(plane, heads, row, channel);
            return f16 ? float(static_cast<const _Float16*>(data)[index]) : static_cast<const float*>(data)[index];
        }
    };

    // Both halves of a single-batch token join have the same token stride.
    // Their head strides can differ when tokens are the inner dimension.
    struct Prefix {
        const float* data;
        size_t head;
        int tokens;

        __device__ const float* address(const Input& tail, int plane, int row, int c) const {
            if (row < tokens)
                return data + plane * head + row * tail.token + c;
            return static_cast<const float*>(tail.data) + plane * tail.head + (row - tokens) * tail.token + c;
        }
    };

    struct Problem {
        Input q, k, v;
        float* out;
        int dim, lq, lk, hq, hk, batch;
        float scale, v_scale;
    };

    struct Workspace {
        int8_t *q, *k;
        void* v;
        float *q_scale, *k_scale, *k_mean, *v_scale, *v_mean;
        size_t size = 0;
        bool wave64 = false;

        Workspace(const Problem& p, Kernel kernel, char* base = nullptr) {
            const size_t d  = head_width(p.dim);
            const size_t nq = size_t(padded_queries(p.lq)) * p.hq * p.batch;
            const size_t nk = size_t(padded_keys(p.lk)) * p.hk * p.batch;
            const size_t nc = d * p.hk * p.batch;
            auto reserve    = [&](size_t bytes) {
                char* ptr = base ? base + size : nullptr;
                size += (bytes + workspace_alignment - 1) & ~size_t(workspace_alignment - 1);
                return ptr;
            };
            q       = reinterpret_cast<int8_t*>(reserve(nq * d));
            k       = reinterpret_cast<int8_t*>(reserve(nk * d));
            v       = reserve(nk * d * (kernel == Kernel::FP16 ? 2 : 1));
            q_scale = reinterpret_cast<float*>(reserve(nq * sizeof(float)));
            k_scale = reinterpret_cast<float*>(reserve(nk * sizeof(float)));
            k_mean  = reinterpret_cast<float*>(reserve(nc * sizeof(float)));
            v_scale = kernel == Kernel::FP16 ? nullptr : reinterpret_cast<float*>(reserve(nc * sizeof(float)));
            v_mean  = kernel == Kernel::INT8 ? reinterpret_cast<float*>(reserve(nc * sizeof(float))) : nullptr;
        }
    };

    static constexpr int chunk_size = 512;

    template <Kernel Mode>
    static __device__ void store_stats(Workspace w, int dst, int length, bool key, float sum, float lo, float hi) {
        const float mean = sum / length;
        if (key) {
            w.k_mean[dst] = mean;
        } else if constexpr (Mode == Kernel::INT8) {
            w.v_mean[dst]  = mean;
            w.v_scale[dst] = fmaxf(1e-12f, fmaxf(hi - mean, mean - lo)) / 127.f;
        } else {
            w.v_scale[dst] = fmaxf(1e-12f, fmaxf(hi, -lo)) / 448.f;
        }
    }

    template <int D, Kernel Mode, bool ValuesOnly = false, bool Split = false>
    static __global__ void channel_stats(Problem p, Workspace w, int first = 0, Prefix prefix = {}) {
        const int plane = blockIdx.y;
        const int chunk = blockIdx.x / (D / wave32::lanes);
        const int c     = blockIdx.x % (D / wave32::lanes) * wave32::lanes + threadIdx.x % wave32::lanes;
        const int dst   = plane * D + c;
        const bool key  = !ValuesOnly && blockIdx.z == 0;
        float sum = 0.f, lo = INFINITY, hi = -INFINITY;
        if (c < p.dim) {
            const Input input = key ? p.k : p.v;
            const int end     = min(p.lk, (chunk + 1) * chunk_size);
#pragma unroll 4
            for (int i = chunk * chunk_size + threadIdx.x / wave32::lanes; i < end; i += stats_waves) {
                const float x = Split ? *prefix.address(input, first + plane, i, c) : input.load(first + plane, p.hk, i, c);
                sum += x;
                lo = fminf(lo, x);
                hi = fmaxf(hi, x);
            }
        } else {
            lo = hi = 0.f;
        }
        __shared__ float partial[3][stats_threads];
        const int tid   = threadIdx.x;
        partial[0][tid] = sum;
        partial[1][tid] = lo;
        partial[2][tid] = hi;
#pragma unroll
        for (int step = stats_threads / 2; step >= wave32::lanes; step /= 2) {
            __syncthreads();
            if (tid < step) {
                partial[0][tid] += partial[0][tid + step];
                partial[1][tid] = fminf(partial[1][tid], partial[1][tid + step]);
                partial[2][tid] = fmaxf(partial[2][tid], partial[2][tid + step]);
            }
        }
        if (tid < wave32::lanes) {
            if (!ValuesOnly && p.lk <= chunk_size) {
                store_stats<Mode>(w, dst, p.lk, key, partial[0][tid], partial[1][tid], partial[2][tid]);
            } else {
                // Before packing K, its buffer has room for four FP32 statistics
                // per channel per chunk, including a partial final chunk.
                const int index = (plane * (gridDim.x / (D / wave32::lanes)) + chunk) * stats_per_channel * D + c;
                auto* scratch   = reinterpret_cast<float*>(w.k) + index;
                if (key) {
                    scratch[0] = partial[0][tid];
                } else {
                    scratch[D]     = partial[0][tid];
                    scratch[2 * D] = partial[1][tid];
                    scratch[3 * D] = partial[2][tid];
                }
            }
        }
    }

    template <int D, Kernel Mode>
    static __global__ void reduce_stats(Problem p, Workspace w, int chunks) {
        const int dst = blockIdx.x * D + threadIdx.x;
        float k_sum = 0.f, v_sum = 0.f, lo = INFINITY, hi = -INFINITY;
        for (int i = 0; i < chunks; ++i) {
            const auto* scratch = reinterpret_cast<const float*>(w.k) + (blockIdx.x * chunks + i) * stats_per_channel * D + threadIdx.x;
            k_sum += scratch[0];
            if constexpr (Mode != Kernel::FP16) {
                v_sum += scratch[D];
                lo = fminf(lo, scratch[2 * D]);
                hi = fmaxf(hi, scratch[3 * D]);
            }
        }
        store_stats<Mode>(w, dst, p.lk, true, k_sum, 0.f, 0.f);
        if constexpr (Mode != Kernel::FP16)
            store_stats<Mode>(w, dst, p.lk, false, v_sum, lo, hi);
    }

    template <bool Key>
    static __device__ __forceinline__ void store_scale(const Workspace& w, int index, float scale) {
        if constexpr (Key && replicate)
            index = wave32::half_wave_index(index);
        (Key ? w.k_scale : w.q_scale)[index] = scale;
    }

    template <int D, bool Key, bool Split = false>
    static __global__ void quantize_rows(Problem p, Workspace w, int padded, int first = 0, Prefix prefix = {}) {
        constexpr int width = D / wave32::outputs;
        const int plane     = blockIdx.y;
        const int lane      = threadIdx.x % width;
        const int row       = blockIdx.x * quant_rows<D> + threadIdx.x / width;
        if (row >= padded)
            return;
        const int c       = lane * wave32::outputs;
        const auto& input = Key ? p.k : p.q;
        const int heads   = Key ? p.hk : p.hq;
        Float8 x          = {};
        if (row < (Key ? p.lk : p.lq)) {
            const size_t offset = input.offset(first + plane, heads, row, c);
            if (c + wave32::outputs <= p.dim) {
                if constexpr (Split) {
                    __builtin_memcpy(&x, prefix.address(input, first + plane, row, c), sizeof(x));
                } else if (input.f16) {
                    using Half8 = _Float16 __attribute__((ext_vector_type(wave32::outputs)));
                    Half8 h;
                    __builtin_memcpy(&h, static_cast<const _Float16*>(input.data) + offset, sizeof(h));
                    x = __builtin_convertvector(h, Float8);
                } else {
                    __builtin_memcpy(&x, static_cast<const float*>(input.data) + offset, sizeof(x));
                }
                if constexpr (Key)
                    x -= *reinterpret_cast<const Float8*>(w.k_mean + plane * D + c);
            } else {
#pragma unroll
                for (int i = 0; i < wave32::outputs; ++i)
                    if (c + i < p.dim)
                        x[i] = input.load(first + plane, heads, row, c + i) - (Key ? w.k_mean[plane * D + c + i] : 0.f);
            }
        }
        float peak = 1e-12f;
#pragma unroll
        for (int i = 0; i < wave32::outputs; ++i)
            peak = fmaxf(peak, fabsf(x[i]));
#pragma unroll
        for (int step = width / 2; step > 0; step /= 2)
            peak = fmaxf(peak, __shfl_xor(peak, step, width));
        const int index = plane * padded + row;
        if (lane == 0)
            store_scale<Key>(w, index, peak / 127.f);

        using Packed = int8_t __attribute__((ext_vector_type(wave32::outputs)));
        Packed bytes;
#pragma unroll
        for (int i = 0; i < wave32::outputs; ++i)
            bytes[i] = int8_t(rintf(x[i] * (127.f / peak)));
        const int offset = quant_offset<D>(index, row, c, w.wave64);

        *reinterpret_cast<Packed*>((Key ? w.k : w.q) + offset) = bytes;
    }

    template <int D, Kernel Mode>
    static __global__ void transpose_values(Problem p, Workspace w, int padded) {
        const int plane   = blockIdx.y;
        const int row     = blockIdx.x / (D / wave32::lanes) * tile;
        const int c       = blockIdx.x % (D / wave32::lanes) * wave32::lanes + threadIdx.x % wave32::lanes;
        const int y       = threadIdx.x / wave32::lanes;
        const int channel = plane * D + c;
        // Interleave V rows so gfx11's even/odd PV accumulators hold contiguous output channels.
        const int dst    = replicate ? c / tile * tile + (c % wave32::outputs) * 2 + c % tile / wave32::outputs : c;
        const int offset = (plane * padded + row) * D + dst * tile + y * wave32::outputs;
        Float8 x;
#pragma unroll
        for (int i = 0; i < wave32::outputs; ++i) {
            const int token = row + y * wave32::outputs + i;
            float value     = token < p.lk && c < p.dim ? p.v.load(plane, p.hk, token, c) : 0.f;
            if constexpr (Mode == Kernel::FP16)
                value *= p.v_scale;
            else if constexpr (Mode == Kernel::INT8)
                value = token < p.lk ? rintf((value - w.v_mean[channel]) / w.v_scale[channel]) : 0.f;
            else
                value /= w.v_scale[channel];
            x[i] = value;
        }
        if constexpr (Mode == Kernel::FP8) {
            *reinterpret_cast<Bytes*>(static_cast<int8_t*>(w.v) + offset) = pack_fp8(x);
        } else {
            using Value = std::conditional_t<Mode == Kernel::FP16, _Float16, int8_t>;
            using Pack  = Value __attribute__((ext_vector_type(wave32::outputs)));

            *reinterpret_cast<Pack*>(static_cast<Value*>(w.v) + offset) = __builtin_convertvector(x, Pack);
        }
    }

    constexpr float log2e = 1.44269504089f;
    // 2^8 is the largest power of two representable in E4M3 (maximum 448).
    constexpr float fp8_shift = 8.f;

    static __device__ __forceinline__ float fast_exp2(float x) {
#if __has_builtin(__builtin_amdgcn_exp2f)
        return __builtin_amdgcn_exp2f(x);
#else
        return exp2f(x);
#endif
    }

    template <int D, Kernel Mode>
    static __global__ __launch_bounds__(attention_threads) void attention(Problem p, Workspace w, int nq, int nk) {
        // FP16 V fragments take twice as many registers as packed FP8/INT8.
        constexpr int tiles     = Mode == Kernel::FP16 && D == large_dim ? 2 : 4;
        constexpr bool wide_fp8 = Mode == Kernel::FP8 && D == large_dim;
        constexpr bool wide_i8  = Mode == Kernel::INT8 && D == large_dim;
        const int plane         = blockIdx.y;
        const int kv            = plane / (p.hq / p.hk);
        const int lane          = threadIdx.x % tile;
        const int first         = threadIdx.x / tile % 2 * wave32::outputs;
        const int offset        = lane * tile + (replicate ? 0 : first);
        const int row           = (blockIdx.x * query_waves + threadIdx.x / wave32::lanes) * tile + lane;
        // All lanes participate in WMMA for a partially filled query tile.
        if (row / tile >= nq / tile)
            return;
        const int query     = plane * nq + row;
        const float q_scale = w.q_scale[query] * (p.scale * log2e);
        Bytes q[D / tile];
        Float8 out[D / tile] = {};
#pragma unroll
        for (int d = 0; d < D / tile; ++d)
            q[d] = *reinterpret_cast<const Bytes*>(w.q + (query / tile) * (tile * D) + d * tile_elements + offset);

        float maximum = -INFINITY;
        float sum     = 0.f;
        for (int base = 0; base < p.lk; base += tiles * tile) {
            // Widen once so each unrolled tile uses a constant byte offset.
            const std::conditional_t<wide_fp8 || (wide_i8 && !replicate), size_t, int> key = kv * nk + base;
            Float8 scores[tiles];
            float peak = -INFINITY;
#pragma unroll
            for (int t = 0; t < tiles; ++t) {
                // Hoisting the last K tile alongside vector scales can spill Q on gfx11.
                if constexpr (replicate && wide_i8) {
                    if (t == tiles - 1)
                        __builtin_amdgcn_sched_barrier(0);
                }
                const auto scales = *reinterpret_cast<const Float8*>(w.k_scale + key + tile * t + first);
                Int8 dot          = {};
#pragma unroll
                for (int d = 0; d < D / tile; ++d) {
                    const auto k = *reinterpret_cast<const Bytes*>(w.k + size_t(key + tile * t) * D + d * tile_elements + offset);
                    dot          = mul_i8<true>(k, q[d], dot);
                }
#pragma unroll
                for (int i = 0; i < wave32::outputs; ++i) {
                    scores[t][i] = float(dot[i]) * scales[i];
                }
            }
            if (base + tiles * tile > p.lk) {
#pragma unroll
                for (int t = 0; t < tiles; ++t)
#pragma unroll
                    for (int i = 0; i < wave32::outputs; ++i)
                        if (base + t * tile + acc_index(i) >= p.lk)
                            scores[t][i] = -INFINITY;
            }
#pragma unroll
            for (int t = 0; t < tiles; ++t)
#pragma unroll
                for (int i = 0; i < wave32::outputs; ++i)
                    peak = fmaxf(peak, scores[t][i]);
            // A positive query scale preserves the maximum. Fold it into the
            // exponent's FMA, shifting the FP8 probabilities into range.
            constexpr float shift = Mode == Kernel::FP8 ? fp8_shift : 0.f;
            peak                  = fmaf(peak, q_scale, -shift);
            peak                  = fmaxf(peak, __shfl_xor(peak, wave32::lanes / 2, wave32::lanes));
            const float next_max  = fmaxf(maximum, peak);
            const float rescale   = fast_exp2(maximum - next_max);
            maximum               = next_max;
            // INT8 uses a local maximum so a large earlier logit cannot round
            // the entire current tile to zero.
            const float origin = Mode == Kernel::INT8 ? peak : maximum;
            const float weight = Mode == Kernel::INT8 ? fast_exp2(peak - maximum) : 1.f;
            float tile_sum     = 0.f;
            using Fragment     = std::conditional_t<Mode == Kernel::FP16, Halves, Bytes>;
            Fragment prob[tiles];
#pragma unroll
            for (int t = 0; t < tiles; ++t) {
                Float8 values;
#pragma unroll
                for (int i = 0; i < wave32::outputs; ++i) {
                    float x = fast_exp2(fmaf(scores[t][i], q_scale, -origin));
                    if constexpr (Mode == Kernel::INT8)
                        x = fminf(255.f, rintf(x * 255.f));
                    tile_sum += x;
                    values[i] = x;
                }
                if constexpr (Mode == Kernel::FP16) {
                    prob[t] = wave32::pack_probabilities<_Float16, Halves>(values);
                } else if constexpr (Mode == Kernel::FP8) {
                    prob[t] = pack_fp8(values);
                } else {
                    prob[t] = wave32::pack_probabilities<uint8_t, Bytes>(values);
                }
            }
            sum = sum * rescale + tile_sum * weight;
            if constexpr (wide_fp8) {
                // On long sequences most tiles leave the running maximum unchanged.
                if (rescale != 1.f) {
#pragma unroll
                    for (int d = 0; d < D / tile; ++d)
                        out[d] *= rescale;
                }
            }
#pragma unroll
            for (int d = 0; d < D / tile; ++d) {
                // Replicated V fragments can evict the persistent Q registers if all loads move ahead of PV.
                if constexpr (replicate && tiles == 4 && (Mode == Kernel::FP16 || D == large_dim)) {
                    if (d % 2 == 0)
                        __builtin_amdgcn_sched_barrier(0);
                }
                if constexpr (!wide_fp8)
                    out[d] *= rescale;
                Int8 dot = {};
#pragma unroll
                for (int t = 0; t < tiles; ++t) {
                    const auto v = static_cast<const Fragment*>(w.v)[size_t(key + t * tile) * (D / elements) + d * (tile_elements / elements) + offset / elements];
                    if constexpr (Mode == Kernel::FP16)
                        out[d] = mul_fp16(v, prob[t], out[d]);
                    else if constexpr (Mode == Kernel::FP8)
                        out[d] = mul_fp8(v, prob[t], out[d]);
                    else
                        dot = mul_i8<false>(v, prob[t], dot);
                }
                if constexpr (Mode == Kernel::INT8)
                    out[d] += __builtin_convertvector(dot, Float8) * weight;
            }
        }
        // Both half-waves use the same running maximum, so merge their sums only once.
        sum += __shfl_xor(sum, wave32::lanes / 2, wave32::lanes);
        if (row < p.lq) {
            const int dst   = ((plane / p.hq * p.lq + row) * p.hq + plane % p.hq) * p.dim;
            const float inv = 1.f / (Mode == Kernel::FP16 ? sum * p.v_scale : sum);
            if (Mode != Kernel::INT8 && p.dim == D) {
#pragma unroll
                for (int d = 0; d < D / tile; ++d) {
                    const int c = d * tile + first;
                    Float8 x    = out[d] * inv;
                    if constexpr (Mode == Kernel::FP8)
                        x *= *reinterpret_cast<const Float8*>(w.v_scale + kv * D + c);
                    __builtin_memcpy(p.out + dst + c, &x, sizeof(x));
                }
                return;
            }
#pragma unroll
            for (int d = 0; d < D / tile; ++d) {
                const int c = d * tile + first;
                if (c >= p.dim)
                    continue;
                // Workspace statistics are padded to D, but output rows only have p.dim channels.
                Float8 x = out[d] * inv;
                if constexpr (Mode != Kernel::FP16)
                    x *= *reinterpret_cast<const Float8*>(w.v_scale + kv * D + c);
                if constexpr (Mode == Kernel::INT8)
                    x += *reinterpret_cast<const Float8*>(w.v_mean + kv * D + c);
                if (c + wave32::outputs <= p.dim) {
                    __builtin_memcpy(p.out + dst + c, &x, sizeof(x));
                } else {
#pragma unroll
                    for (int i = 0; i < wave32::outputs; ++i)
                        if (c + i < p.dim)
                            p.out[dst + c + i] = x[i];
                }
            }
        }
    }

    // Retain a full column of V across the block until its FP8 scale is known.
    // A lane holds groups of eight tokens in the order consumed by WMMA.
    template <int Channels, int Threads, int Packs, bool Split>
    static __global__ __launch_bounds__(Threads) void quantize_fp8_values(Problem p, Workspace w, int padded, Prefix prefix) {
        const int plane      = blockIdx.y;
        const int tid        = threadIdx.x;
        const int c          = blockIdx.x * Channels + tid % Channels;
        const int row        = tid / Channels * 8;
        constexpr int stride = Threads / Channels * 8;
        const auto* in       = static_cast<const float*>(p.v.data) + p.v.offset(plane, p.hk, 0, c);
        Float8 values[Packs];
        float peak = 1e-12f;
#pragma unroll
        for (int j = 0; j < Packs; ++j) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int token = row + j * stride + i;
                const float x   = token < p.lk ? (Split ? *prefix.address(p.v, plane, token, c) : in[token * p.v.token]) : 0.f;
                values[j][i]    = x;
                peak            = fmaxf(peak, fabsf(x));
            }
        }
        __shared__ float partial[Threads];
        partial[tid] = peak;
#pragma unroll
        for (int s = Threads / 2; s >= Channels; s /= 2) {
            __syncthreads();
            if (tid < s)
                partial[tid] = fmaxf(partial[tid], partial[tid + s]);
        }
        __syncthreads();
        const float scale = partial[tid % Channels] / 448.f;
        if (tid < Channels)
            w.v_scale[plane * p.dim + c] = scale;
#pragma unroll
        for (int j = 0; j < Packs; ++j) {
            const int token = row + j * stride;
            if (token < padded) {
                const int offset                                              = (plane * padded + token / 16 * 16) * p.dim + c * 16 + token % 16;
                *reinterpret_cast<Bytes*>(static_cast<int8_t*>(w.v) + offset) = pack_fp8(values[j] / scale);
            }
        }
    }

    template <int D, bool Split = false>
    static void pack_fp8_values(hipStream_t stream, Problem p, Workspace w, int nk, Prefix prefix = {}) {
        const int kv = p.hk * p.batch;
        // Each block covers Threads / Channels * 8 * Packs tokens.
        if (nk <= 2048)
            quantize_fp8_values<16, 256, 16, Split><<<dim3(D / 16, kv), 256, 0, stream>>>(p, w, nk, prefix);
        else if (nk <= 4352)
            quantize_fp8_values<16, 512, 17, Split><<<dim3(D / 16, kv), 512, 0, stream>>>(p, w, nk, prefix);
        else if (nk <= 8192)
            quantize_fp8_values<16, 1024, 16, Split><<<dim3(D / 16, kv), 1024, 0, stream>>>(p, w, nk, prefix);
        else if (nk <= 16384)
            quantize_fp8_values<8, 1024, 16, Split><<<dim3(D / 8, kv), 1024, 0, stream>>>(p, w, nk, prefix);
        else
            quantize_fp8_values<4, 1024, 16, Split><<<dim3(D / 4, kv), 1024, 0, stream>>>(p, w, nk, prefix);
    }

    template <int D, bool Split = false>
    static void quantize_fp8(hipStream_t stream, Problem p, Workspace w, int nq, int nk, Prefix key = {}, Prefix value = {}) {
        constexpr int rows = 256 / (D / 8);
        const int kv       = p.hk * p.batch;
        const int chunks   = (p.lk + chunk_size - 1) / chunk_size;
        quantize_rows<D, false><<<dim3((nq + rows - 1) / rows, p.hq * p.batch), 256, 0, stream>>>(p, w, nq);

        // Keep the two reads of K close together. Rebase scratch and packed
        // outputs together so the next group cannot overwrite completed rows.
        const size_t bytes = size_t(nk) * D * (p.k.f16 ? 2 : 4);
        // Tuned on gfx1200. Leave cache space for packed rows and statistics.
        constexpr size_t split_threshold = 28u << 20;
        constexpr size_t group_bytes     = 17u << 20;
        const int group                  = kv * bytes <= split_threshold ? kv : std::max(2, int(group_bytes / bytes));
        Workspace part                   = w;
        for (int first = 0; first < kv; first += group) {
            const int count = std::min(group, kv - first);
            // The FP16 path computes only K statistics. V is reduced during packing.
            channel_stats<D, Kernel::FP16, false, Split><<<dim3(chunks * (D / 32), count), 256, 0, stream>>>(p, part, first, key);
            if (chunks > 1)
                reduce_stats<D, Kernel::FP16><<<count, D, 0, stream>>>(p, part, chunks);
            quantize_rows<D, true, Split><<<dim3(nk / rows, count), 256, 0, stream>>>(p, part, nk, first, key);
            part.k += count * nk * D;
            part.k_scale += count * nk;
            part.k_mean += count * D;
        }

        pack_fp8_values<D, Split>(stream, p, w, nk, value);
    }

    template <int D>
    static bool use_fp8_packing(const Problem& p, int nk) {
        // At 8K-16K, wide strided inputs need enough channel blocks to hide memory latency.
        const int channels = p.hk * p.batch * D;
        return p.dim == D && !p.v.f16 && channels >= 512 && nk >= 1024 &&
               (nk <= 8192 || (nk <= 16384 && channels >= 2048) || (nk <= 32768 && p.v.token == D));
    }

    template <int D, Kernel Mode>
    static void quantize(hipStream_t stream, Problem p, Workspace w, int nq, int nk) {
        const int kv     = p.hk * p.batch;
        const int chunks = (p.lk + chunk_size - 1) / chunk_size;
        if constexpr (Mode == Kernel::FP8) {
            if (use_fp8_packing<D>(p, nk))
                return quantize_fp8<D>(stream, p, w, nq, nk);
        }
        channel_stats<D, Mode><<<dim3(chunks * (D / wave32::lanes), kv, Mode == Kernel::FP16 ? 1 : 2), stats_threads, 0, stream>>>(p, w);
        if (chunks > 1)
            reduce_stats<D, Mode><<<kv, D, 0, stream>>>(p, w, chunks);
        constexpr int rows = quant_rows<D>;
        quantize_rows<D, false><<<dim3((nq + rows - 1) / rows, p.hq * p.batch), quant_threads, 0, stream>>>(p, w, nq);
        quantize_rows<D, true><<<dim3(nk / rows, kv), quant_threads, 0, stream>>>(p, w, nk);
        transpose_values<D, Mode><<<dim3(nk / tile * (D / wave32::lanes), kv), transpose_threads, 0, stream>>>(p, w, nk);
    }

    bool fp8_wave64_supported();
    void launch_fp8_wave64(hipStream_t stream, Problem p, Workspace w, int nq, int nk);

    template <int D, Kernel Mode>
    static bool use_wave64(const Problem& p, bool wave64) {
        if constexpr (Mode == Kernel::FP8 && D == large_dim) {
            // On gfx1200, longer queries alone did not offset Wave64's register cost
            // without K/V sharing between heads. Cap their contribution for MHA.
            constexpr int min_keys  = 12 * 1024;
            const bool grouped      = p.hq != p.hk;
            const int queries       = grouped ? p.lq : std::min(p.lq, p.lk);
            const int64_t min_pairs = int64_t{grouped ? 8 : 10} << 30;
            const int64_t pairs     = int64_t(queries) * p.hq * p.batch * p.lk;
            return wave64 && p.dim == D && p.lk >= min_keys && pairs >= min_pairs;
        }
        return false;
    }

    template <int D, Kernel Mode>
    static void launch_attention(hipStream_t stream, Problem p, Workspace w, int nq, int nk) {
        if constexpr (Mode == Kernel::FP8 && D == large_dim) {
            if (w.wave64)
                return launch_fp8_wave64(stream, p, w, nq, nk);
        }
        attention<D, Mode><<<dim3((nq + query_block - 1) / query_block, p.hq * p.batch), attention_threads, 0, stream>>>(p, w, nq, nk);
    }

    template <int D, Kernel Mode, bool Split = false>
    static void launch(hipStream_t stream, Problem p, Workspace w, bool wave64, Prefix key = {}, Prefix value = {}) {
        const int nq = padded_queries(p.lq);
        const int nk = padded_keys(p.lk);
        w.wave64     = use_wave64<D, Mode>(p, wave64);
        if constexpr (Split) {
            static_assert(Mode == Kernel::FP8);
            quantize_fp8<D, true>(stream, p, w, nq, nk, key, value);
        } else {
            quantize<D, Mode>(stream, p, w, nq, nk);
        }
        launch_attention<D, Mode>(stream, p, w, nq, nk);
    }

    template <int D>
    static void launch(hipStream_t stream, Problem p, Workspace w, Kernel kernel, bool wave64) {
        switch (kernel) {
            case Kernel::FP16:
                return launch<D, Kernel::FP16>(stream, p, w, false);
            case Kernel::FP8:
                return launch<D, Kernel::FP8>(stream, p, w, wave64);
            case Kernel::INT8:
                return launch<D, Kernel::INT8>(stream, p, w, false);
        }
    }
}

#endif
