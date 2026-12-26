#define SD_CUDA_VENDOR_HIP 1
#include "hip_attention.cuh"

namespace sd_hip::wave64 {
    constexpr int parts     = lanes / tile;
    constexpr int outputs   = tile / parts;
    constexpr int half_tile = tile / 2;
    static_assert(parts == 4 && outputs == parts);

    static __device__ __forceinline__ float swap32(float x) {
#if __has_builtin(__builtin_amdgcn_permlane64)
        return __int_as_float(__builtin_amdgcn_permlane64(__float_as_int(x)));
#else
        return __shfl_xor(x, lanes / 2, lanes);
#endif
    }

    static __device__ __forceinline__ float swap16(float x) {
#if __has_builtin(__builtin_amdgcn_permlanex16)
        // Identity lane selectors in the opposite 16-lane group.
        return __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(x), 0x76543210, 0xfedcba98, false, false));
#else
        return __shfl_xor(x, tile, lanes);
#endif
    }

    using Half4  = _Float16 __attribute__((ext_vector_type(outputs)));
    using Float4 = float __attribute__((ext_vector_type(outputs)));

    constexpr int waves   = 2;
    constexpr int threads = waves * lanes;

    static __host__ __device__ constexpr int tiles_per_wave(Wave64Mode mode) {
        // gfx12's smaller packed fragments leave room for a third query tile without spilling.
        return mode == Wave64Mode::PackedKV ? 3 : 2;
    }

#if __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w64_gfx12)
#define SD_HIP_ATTN_W64
    constexpr bool replicate = false;
    using Fragment           = Half4;

    static __device__ __forceinline__ void store_probability(Fragment& dst, float p, int, int i) {
        dst[i] = p;
    }

    static __device__ __forceinline__ int score_index(int part, int i) {
        return part % 2 * half_tile + part / 2 * outputs + i;
    }

    static __device__ __forceinline__ Float4 multiply(Fragment a, Fragment b, Float4 acc) {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w64_gfx12(a, b, acc);
    }
#elif __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w64)
#define SD_HIP_ATTN_W64
#define SD_HIP_ATTN_W64_REPLICATE
    constexpr bool replicate = true;
    using Fragment           = _Float16 __attribute__((ext_vector_type(tile)));

    static __device__ __forceinline__ Float4 multiply(Fragment a, Fragment b, Float4 acc) {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w64(a, b, acc);
    }

    // gfx11 accumulates row 4*i + lane/16. Permute K so that the two
    // half-waves still sum even and odd keys in the original wave32 order.
    static __device__ __forceinline__ int key_index(int row) {
        return row % 2 + row % parts / 2 * half_tile + row / parts * 2;
    }

    static __device__ __forceinline__ int score_index(int part, int i) {
        return key_index(parts * i + part);
    }

    // The V operand is in token order. Replicate all 16 probabilities per lane.
    static __device__ __forceinline__ void store_probability(Fragment& dst, float p, int part, int i) {
        const float peer           = swap16(p);
        const float even           = part % 2 ? peer : p;
        const float odd            = part % 2 ? p : peer;
        const float other_even     = swap32(even);
        const float other_odd      = swap32(odd);
        dst[2 * i]                 = part < 2 ? even : other_even;
        dst[2 * i + 1]             = part < 2 ? odd : other_odd;
        dst[2 * i + half_tile]     = part < 2 ? other_even : even;
        dst[2 * i + half_tile + 1] = part < 2 ? other_odd : odd;
    }

    static __device__ __forceinline__ Fragment load_row(const _Float16* data) {
        // Tensor rows are only guaranteed to be 16-byte aligned.
        using Half8   = _Float16 __attribute__((ext_vector_type(8)));
        const auto* x = reinterpret_cast<const Half8*>(data);
        return __builtin_shufflevector(x[0], x[1], 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    }
#endif

#if defined(__HIP_DEVICE_COMPILE__) && !defined(SD_HIP_ATTN_W64)
    constexpr int max_threads = 1;
#else
    constexpr int max_threads = threads;
#endif

    static __global__ __launch_bounds__(max_threads) void wmma_attention(AttentionInput query, AttentionInput key, const _Float16* value, float* dst, int queries, int keys, int kv_heads, int ratio, float scale, float output_scale) {
#ifdef SD_HIP_ATTN_W64
        constexpr int query_tiles = tiles_per_wave(replicate ? Wave64Mode::DirectK : Wave64Mode::PackedKV);
        const int lane = threadIdx.x % lanes, head = blockIdx.y, batch = blockIdx.z;
        const int part    = lane / tile;
        const int offset  = part % 2 * half_tile + part / 2 * outputs;
        const int row0    = (blockIdx.x * waves + threadIdx.x / lanes) * query_tiles * tile + lane % tile;
        const float* q    = query.head<float>(head, batch);
        const int kv      = head / ratio;
        const size_t step = replicate ? (size_t(keys) + keys_per_tile - 1) / keys_per_tile * keys_per_tile * channels : key.head_stride / sizeof(_Float16);
        const auto* k     = key.head<_Float16>(kv, batch);
        const auto* v     = value + (size_t(batch) * kv_heads + kv) * step;
#ifdef SD_HIP_ATTN_W64_REPLICATE
        // Stage Q once per wave instead of holding four identical copies in registers.
        __shared__ __align__(16) Half4 staged[fragments][query_tiles][waves][tile][parts];
        const int wave    = threadIdx.x / lanes;
        const int key_row = key_index(lane % tile);
        // Transpose the 4x4 channel indices to make the final stores contiguous.
        const int value_row = lane % parts * outputs + lane % tile / parts;
#else
        const int index                              = lane % (lanes / 2) * 2 + lane / (lanes / 2);
        Fragment q_fragments[query_tiles][fragments] = {};
#endif
        Float4 output[query_tiles][fragments] = {};
        float maximum[query_tiles], sum[query_tiles];
#pragma unroll
        for (int r = 0; r < query_tiles; ++r) {
            maximum[r]    = -INFINITY;
            sum[r]        = 0;
            const int row = row0 + r * tile;
#pragma unroll
            for (int d = 0; d < fragments; ++d) {
                Half4 values = {};
                if (row < queries) {
#pragma unroll
                    for (int i = 0; i < outputs; ++i)
                        values[i] = q[row * (query.token_stride / sizeof(float)) + d * tile + offset + i] * scale;
                }
#ifdef SD_HIP_ATTN_W64_REPLICATE
                staged[d][r][wave][lane % tile][offset / outputs] = values;
#else
                q_fragments[r][d] = values;
#endif
            }
        }
#ifdef SD_HIP_ATTN_W64_REPLICATE
        __syncthreads();
#endif

        for (int base = 0; base < keys; base += keys_per_tile) {
            // gfx11 needs four times as many registers per operand fragment.
            Float4 scores[query_tiles][key_tiles] = {};
#pragma unroll
            for (int d = 0; d < fragments; ++d) {
                if (replicate || d % 4 == 0)
                    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (int t = 0; t < key_tiles; ++t) {
#ifdef SD_HIP_ATTN_W64_REPLICATE
                    const int token  = base + t * tile + key_row;
                    const Fragment a = token < keys ? load_row(k + token * (key.token_stride / sizeof(_Float16)) + d * tile) : Fragment{};
#else
                    const Fragment a = reinterpret_cast<const Fragment*>(k)[(key_tiles * d + t) * lanes + index];
#endif
#pragma unroll
                    for (int r = 0; r < query_tiles; ++r) {
#ifdef SD_HIP_ATTN_W64_REPLICATE
                        const Fragment b = load_row(reinterpret_cast<const _Float16*>(staged[d][r][wave][lane % tile]));
#else
                        const Fragment b = q_fragments[r][d];
#endif
                        scores[r][t] = multiply(a, b, scores[r][t]);
                    }
                }
            }

            Fragment probabilities[query_tiles][key_tiles];
            float rescale[query_tiles];
#pragma unroll
            for (int r = 0; r < query_tiles; ++r) {
                if (keys - base < keys_per_tile) {
#pragma unroll
                    for (int t = 0; t < key_tiles; ++t) {
#pragma unroll
                        for (int i = 0; i < outputs; ++i)
                            if (base + t * tile + score_index(part, i) >= keys)
                                scores[r][t][i] = -INFINITY;
                    }
                }
                float high = maximum[r];
#pragma unroll
                for (int t = 0; t < key_tiles; ++t) {
#pragma unroll
                    for (int i = 0; i < outputs; ++i)
                        high = fmaxf(high, scores[r][t][i]);
                }
                high       = fmaxf(high, swap16(high));
                high       = fmaxf(high, swap32(high));
                rescale[r] = __expf(maximum[r] - high);
                maximum[r] = high;
            }
#pragma unroll
            for (int r = 0; r < query_tiles; ++r) {
                // Relay the subtotal across the half-waves to add each group of eight in wave32 order.
                float sub = 0.f;
#pragma unroll
                for (int t = 0; t < key_tiles; ++t) {
                    sub = swap32(sub);
                    float prob[outputs];
#pragma unroll
                    for (int i = 0; i < outputs; ++i) {
                        prob[i] = __expf(scores[r][t][i] - maximum[r]);
                        store_probability(probabilities[r][t], prob[i], part, i);
                        sub += prob[i];
                    }
                    sub = swap32(sub);
#pragma unroll
                    for (int i = 0; i < outputs; ++i)
                        sub += prob[i];
                }
                sum[r] = fmaf(sum[r], rescale[r], sub + swap16(sub));
            }
#pragma unroll
            for (int r = 0; r < query_tiles; ++r) {
                if (__any(rescale[r] != 1.f)) {
#pragma unroll
                    for (int d = 0; d < fragments; ++d)
                        output[r][d] *= rescale[r];
                }
            }
#pragma unroll
            for (int d = 0; d < fragments; ++d) {
                if (replicate || d % 4 == 0)
                    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (int t = 0; t < key_tiles; ++t) {
#ifdef SD_HIP_ATTN_W64_REPLICATE
                    const Fragment a = load_row(v + (d * tile + value_row) * keys_per_tile + t * tile);
#else
                    const Fragment a = reinterpret_cast<const Fragment*>(v)[(key_tiles * d + t) * lanes + index];
#endif
#pragma unroll
                    for (int r = 0; r < query_tiles; ++r)
                        output[r][d] = multiply(a, probabilities[r][t], output[r][d]);
                }
            }
            if constexpr (!replicate)
                k += keys_per_tile * channels;
            v += keys_per_tile * channels;
        }
#pragma unroll
        for (int r = 0; r < query_tiles; ++r) {
            // Only the upper half has the complete ordered sum. Shuffle before masking tail queries.
#ifdef SD_HIP_ATTN_W64_REPLICATE
            const float peer_sum = swap32(sum[r]);
            const float inv      = 1.f / (part < 2 ? peer_sum : sum[r]);
#else
            const float inv = 1.f / __shfl(sum[r], lane | (lanes / 2), lanes);
#endif
            const int row = row0 + r * tile;
            if (row < queries) {
                auto out = dst + ((size_t(batch) * queries + row) * gridDim.y + head) * channels;
#pragma unroll
                for (int d = 0; d < fragments; ++d)
                    *reinterpret_cast<Float4*>(out + d * tile + (replicate ? part * outputs : offset)) = output[r][d] * inv * output_scale;
            }
        }
#elif defined(__HIP_DEVICE_COMPILE__)
        __builtin_trap();
#endif
    }

    bool supported() {
        // The stub compiled without the wave64 WMMA builtin only admits one thread.
        hipFuncAttributes attr{};
        return hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(wmma_attention)) == hipSuccess && attr.maxThreadsPerBlock >= threads;
    }

    ggml_status launch(CUDAStream stream, Wave64Mode mode, AttentionInput query, AttentionInput key, const _Float16* value, float* dst, int queries, int keys, int heads, int kv_heads, int batches, float scale, float output_scale) {
        const int query_tile = tiles_per_wave(mode) * waves * tile;
        dim3 grid((queries + query_tile - 1) / query_tile, heads, batches);
        wmma_attention<<<grid, threads, 0, stream>>>(query, key, value, dst, queries, keys, kv_heads, heads / kv_heads, scale, output_scale);
        return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }
}
