#define SD_CUDA_VENDOR_HIP 1
#include <algorithm>
#include "core/ggml_compat.h"
#include "hip_attention.cuh"
#include "hip_wmma_layout.cuh"
#include "hip_wmma_wave32.cuh"

#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_set>

namespace sd_hip {
    static constexpr int WAVE_SIZE           = wave32::lanes;
    static constexpr int WMMA_TILE           = wave32::tile;
    static constexpr int vector_width        = wave32::outputs;
    static constexpr int pack_side           = WAVE_SIZE;
    static constexpr int pack_waves          = 2 * (pack_side / WMMA_TILE) * (pack_side / WMMA_TILE);
    static constexpr int pack_threads        = pack_waves * WAVE_SIZE;
    static constexpr int max_packed_channels = 128;
    static_assert(pack_side == 2 * WMMA_TILE && pack_side % pack_waves == 0);

    static constexpr bool packable(int64_t channels) {
        return channels <= max_packed_channels && channels % pack_side == 0;
    }

    template <int HeadDim>
    struct AttentionTile {
        static constexpr int channels    = (HeadDim + WMMA_TILE - 1) / WMMA_TILE * WMMA_TILE;
        static constexpr bool wide_head  = HeadDim > 128;
        static constexpr int keys        = wide_head ? 32 : 64;
        static constexpr int query_waves = wide_head ? 4 : 8;
        static constexpr int queries     = query_waves * WMMA_TILE;
    };

#if __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12)
#define SD_HIP_ATTN_WMMA_128B
#elif __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32)
#define SD_HIP_ATTN_WMMA_256B
#endif

#if defined(SD_HIP_ATTN_WMMA_128B) || defined(SD_HIP_ATTN_WMMA_256B)
    using Half8       = _Float16 __attribute__((ext_vector_type(vector_width)));
    using Accumulator = float __attribute__((ext_vector_type(vector_width)));
#ifdef SD_HIP_ATTN_WMMA_256B
    using HalfFragment                     = _Float16 __attribute__((ext_vector_type(WMMA_TILE)));
    static constexpr bool replicate_inputs = true;
#else
    using HalfFragment                     = Half8;
    static constexpr bool replicate_inputs = false;
#endif

    static __device__ __forceinline__ HalfFragment load_fragment(const _Float16* ptr, [[maybe_unused]] int stride = vector_width) {
        const auto low = *reinterpret_cast<const Half8*>(ptr);
#ifdef SD_HIP_ATTN_WMMA_256B
        // LDS rows are only 16-byte aligned, including when the fragment spans 32 bytes.
        const auto high = *reinterpret_cast<const Half8*>(ptr + stride);
        return __builtin_shufflevector(low, high, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
#else
        return low;
#endif
    }

    static __device__ __forceinline__ Accumulator attention_wmma(HalfFragment a, HalfFragment b, Accumulator acc) {
#ifdef SD_HIP_ATTN_WMMA_256B
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
#else
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc);
#endif
    }
#endif

    template <int HeadDim, typename Value = _Float16>
    static __global__ void pack_attention_values(AttentionInput value, _Float16* packed, int keys, [[maybe_unused]] bool direct_k, float scale = 1.f) {
        constexpr int channels      = AttentionTile<HeadDim>::channels;
        constexpr int key_tile      = AttentionTile<HeadDim>::keys;
        constexpr int channel_tiles = (HeadDim + pack_side - 1) / pack_side;
        // Each block transposes a 32x32 tile. The extra column avoids LDS bank conflicts.
        __shared__ _Float16 tile[pack_side][pack_side + 1];
        const int head         = blockIdx.y;
        const int batch        = blockIdx.z;
        const int token        = (blockIdx.x / channel_tiles) * pack_side;
        const int channel      = (blockIdx.x % channel_tiles) * pack_side;
        const int x            = threadIdx.x;
        const int y            = threadIdx.y;
        const auto* input      = value.head<Value>(head, batch);
        const size_t stride    = value.token_stride / sizeof(Value);
        const size_t head_size = ((size_t(keys) + key_tile - 1) / key_tile) * key_tile * channels;
        auto* output           = packed + (size_t(batch) * gridDim.y + head) * head_size +
                                 size_t(token / key_tile) * key_tile * channels + channel * key_tile + token % key_tile;
#pragma unroll
        for (int row = y; row < pack_side; row += pack_waves) {
            Value val = token + row < keys && channel + x < HeadDim ? input[(token + row) * stride + channel + x] : Value(0);
            if constexpr (sizeof(Value) == sizeof(float))
                val = __fmul_rn(val, scale);
            tile[row][x] = _Float16(val);
        }
        __syncthreads();
#pragma unroll
        for (int row = y; row < pack_side; row += pack_waves) {
            int src = row;
#ifdef SD_HIP_ATTN_WMMA_256B
            // Wave64 DirectK selects its own V rows from the natural layout.
            if (!direct_k)
                src = wave32::half_wave_index(row);
#endif
            if (channel + row < channels)
                output[row * key_tile + x] = tile[x][src];
        }
    }

    // Store each 16x16 tile once. gfx12 splits it across half-waves, gfx11 reads both halves.
    template <int HeadDim, typename Value = _Float16>
    static __global__ void pack_attention_kv(AttentionInput key, AttentionInput value, _Float16* packed, int keys, float scale) {
        using Vector       = _Float16 __attribute__((ext_vector_type(vector_width)));
        constexpr int tile = AttentionTile<HeadDim>::keys;
        __shared__ _Float16 transposed[pack_side][pack_side + 1];
        const int group = blockIdx.y * (gridDim.x / (HeadDim / pack_side)) + blockIdx.x / (HeadDim / pack_side);
        const int head  = sizeof(Value) == sizeof(float) ? group % gridDim.y : blockIdx.y;
        const int batch = blockIdx.z;
        const int row0  = (sizeof(Value) == sizeof(float) ? group / gridDim.y : blockIdx.x / (HeadDim / pack_side)) * pack_side;
        const int col0  = blockIdx.x % (HeadDim / pack_side) * pack_side;
        const int lane = threadIdx.x % WAVE_SIZE, wave = threadIdx.x / WAVE_SIZE;
        const size_t head_size = ((size_t(keys) + tile - 1) / tile) * tile * HeadDim / vector_width;
        const size_t offset    = (size_t(batch) * gridDim.y + head) * head_size + size_t(row0 / tile) * tile * HeadDim / vector_width;
        auto* out_k            = reinterpret_cast<Vector*>(packed) + offset;
        auto* out_v            = out_k + head_size * gridDim.y * gridDim.z;
        const auto* k          = key.head<_Float16>(head, batch);
        const auto* v          = value.head<Value>(head, batch);
        const int row          = wave / 2 % 2 * WMMA_TILE + lane % WMMA_TILE;
        const int col          = wave % 2 * WMMA_TILE + lane / WMMA_TILE * vector_width;
        const int row_index    = row0 + row;
        const int col_index    = col0 + col;
        const int t            = (row0 % tile + row) / WMMA_TILE;
        const int d            = col_index / WMMA_TILE;
        const int index        = (d * (tile / WMMA_TILE) + t) * WAVE_SIZE + lane;
        if (wave < pack_waves / 2) {
            out_k[index] = row_index < keys ? *reinterpret_cast<const Vector*>(k + row_index * (key.token_stride / sizeof(_Float16)) + col_index) : Vector{};
        }
#pragma unroll
        for (int i = wave; i < pack_side; i += pack_waves) {
            Value val = row0 + i < keys ? v[(row0 + i) * (value.token_stride / sizeof(Value)) + col0 + lane] : Value(0);
            if constexpr (sizeof(Value) == sizeof(float))
                val = __fmul_rn(val, scale);
            transposed[i][lane] = _Float16(val);
        }
        __syncthreads();
        if (wave >= pack_waves / 2) {
            Vector fragment;
            int channel = lane % WMMA_TILE;
#ifdef SD_HIP_ATTN_WMMA_256B
            // The even/odd accumulator rows then map to contiguous output channels.
            channel = wave32::half_wave_index(channel);
#endif
#pragma unroll
            for (int i = 0; i < vector_width; ++i)
                fragment[i] = transposed[(t % 2) * WMMA_TILE + lane / WMMA_TILE * vector_width + i][(d % 2) * WMMA_TILE + channel];
            out_v[index] = fragment;
        }
    }

    template <int HeadDim, bool Packed = false>
    static __global__ __launch_bounds__((Packed ? 1 : AttentionTile<HeadDim>::query_waves) * WAVE_SIZE) void wmma_attention(
        AttentionInput query,
        AttentionInput key,
        const _Float16* packed_value,
        float* dst,
        int queries,
        int keys,
        int kv_heads,
        int queries_per_kv,
        float scale,
        float output_scale,
        wmma::Block* projected = nullptr,
        bool fp16              = false) {
#if defined(SD_HIP_ATTN_WMMA_128B) || defined(SD_HIP_ATTN_WMMA_256B)
        constexpr int channels   = AttentionTile<HeadDim>::channels;
        constexpr int key_tile   = AttentionTile<HeadDim>::keys;
        constexpr int query_tile = Packed ? WMMA_TILE : AttentionTile<HeadDim>::queries;
        const int lane           = threadIdx.x % WMMA_TILE;
        const int half           = (threadIdx.x % WAVE_SIZE) / WMMA_TILE;
        // The 256-bit operand layout duplicates both fragments across the two half-waves
        // and distributes accumulator rows as even and odd indices.
        const int input_offset       = replicate_inputs ? 0 : half * vector_width;
        const int acc_offset         = replicate_inputs ? half : half * vector_width;
        constexpr int acc_stride     = replicate_inputs ? 2 : 1;
        const int wave               = threadIdx.x / WAVE_SIZE;
        const int head               = blockIdx.y;
        const int kv_head            = queries_per_kv == 1 ? head : head / queries_per_kv;
        const int batch              = blockIdx.z;
        const int q_index            = blockIdx.x * query_tile + wave * WMMA_TILE + lane;
        const float* q               = query.head<float>(head, batch);
        const _Float16* k            = key.head<_Float16>(kv_head, batch);
        const size_t q_stride        = query.token_stride / sizeof(float);
        const size_t k_stride        = key.token_stride / sizeof(_Float16);
        const size_t value_head_size = ((size_t(keys) + key_tile - 1) / key_tile) * key_tile * channels;
        const _Float16* v            = packed_value + (size_t(batch) * kv_heads + kv_head) * value_head_size;

        __shared__ __align__(16) _Float16 k_tile[key_tile][channels + vector_width];
        // Leave 64 VGPRs for scores, operands and addressing. With replicated
        // operands, staging Q once also avoids keeping two copies per wave.
        constexpr int fragments       = channels / WMMA_TILE;
        constexpr int live            = fragments * (sizeof(HalfFragment) + sizeof(Accumulator)) / sizeof(float);
        constexpr int register_budget = 256 - 64;
        constexpr int keep            = live <= register_budget ? fragments : (replicate_inputs ? 0 : fragments / 2);
        constexpr int staged          = (fragments - keep) * WMMA_TILE;
        constexpr bool wide           = fragments * sizeof(Accumulator) >= 128 * sizeof(float);
        static_assert(!Packed || staged == 0);
        __shared__ __align__(16) _Float16 q_tile[staged ? query_tile : 1][staged + vector_width];
        HalfFragment q_fragments[keep ? keep : 1] = {};
        Accumulator output[fragments]             = {};
        if constexpr (staged) {
            // The first K barrier also publishes the staged part of Q.
            for (int index = threadIdx.x; index < query_tile * staged / vector_width; index += blockDim.x) {
                const int token   = index / (staged / vector_width);
                const int channel = index % (staged / vector_width) * vector_width;
                const int row     = blockIdx.x * query_tile + token;
                Half8 fragment    = {};
                if (row < queries) {
#pragma unroll
                    for (int i = 0; i < vector_width; ++i) {
                        const int c = keep * WMMA_TILE + channel + i;
                        if (c < HeadDim)
                            fragment[i] = q[row * q_stride + c] * scale;
                    }
                }
                *reinterpret_cast<Half8*>(&q_tile[token][channel]) = fragment;
            }
        }
        if (q_index < queries) {
#pragma unroll
            for (int d = 0; d < keep; ++d) {
#pragma unroll
                for (int i = 0; i < (replicate_inputs ? WMMA_TILE : vector_width); ++i) {
                    const int channel = d * WMMA_TILE + input_offset + i;
                    if (channel < HeadDim)
                        q_fragments[d][i] = q[q_index * q_stride + channel] * scale;
                }
            }
        }

        const int operand_lane = replicate_inputs ? lane : threadIdx.x;
        const auto* packed_k   = Packed ? reinterpret_cast<const Half8*>(k) + operand_lane : nullptr;
        const auto* packed_v   = Packed ? reinterpret_cast<const Half8*>(v) + operand_lane : nullptr;
        constexpr int ahead    = 2 * (key_tile / WMMA_TILE);
        Half8 pending[ahead];
        if constexpr (Packed && !replicate_inputs) {
#pragma unroll
            for (int i = 0; i < ahead; ++i)
                pending[i] = packed_k[i * WAVE_SIZE];
        }
        float maximum = -INFINITY;
        float sum     = 0.f;
        for (int base = 0; base < keys; base += key_tile) {
            const int tile_keys = min(keys - base, key_tile);
            if constexpr (!Packed) {
                for (int index = threadIdx.x; index < key_tile * channels / vector_width; index += blockDim.x) {
                    const int token   = index / (channels / vector_width);
                    const int channel = (index % (channels / vector_width)) * vector_width;
                    Half8 k_fragment  = {};
                    if (token < tile_keys && channel < HeadDim) {
                        const auto* row = k + (base + token) * k_stride;
                        if constexpr (HeadDim % vector_width == 0) {
                            k_fragment = *reinterpret_cast<const Half8*>(row + channel);
                        } else {
#pragma unroll
                            for (int i = 0; i < vector_width; ++i)
                                if (channel + i < HeadDim)
                                    k_fragment[i] = row[channel + i];
                        }
                    }
                    *reinterpret_cast<Half8*>(&k_tile[token][channel]) = k_fragment;
                }
                __syncthreads();
            }

            // K * Q^T leaves each query in a pair of lanes.
            Accumulator scores[key_tile / WMMA_TILE] = {};
#pragma unroll
            for (int d = 0; d < channels / WMMA_TILE; ++d) {
                if constexpr (wide) {
                    if (d % 2 == 0)
                        __builtin_amdgcn_sched_barrier(0);
                }
                const auto q_fragment = d < keep ? q_fragments[d] : load_fragment(&q_tile[wave * WMMA_TILE + lane][(d - keep) * WMMA_TILE + input_offset]);
#pragma unroll
                for (int t = 0; t < key_tile / WMMA_TILE; ++t) {
                    HalfFragment k_fragment;
                    if constexpr (Packed) {
#ifdef SD_HIP_ATTN_WMMA_128B
                        // Limit live fragments so prefetching leaves room for the accumulators.
                        if (t == 0 && d % 2 == 0)
                            __builtin_amdgcn_sched_barrier(0);
                        const int i        = d * (key_tile / WMMA_TILE) + t;
                        k_fragment         = pending[i % ahead];
                        pending[i % ahead] = d + 2 < channels / WMMA_TILE ? packed_k[(i + ahead) * WAVE_SIZE]
                                                                          : packed_v[(i % ahead) * WAVE_SIZE];
#else
                        const auto* p = packed_k + (d * (key_tile / WMMA_TILE) + t) * WAVE_SIZE;
                        k_fragment    = load_fragment(reinterpret_cast<const _Float16*>(p), WMMA_TILE * vector_width);
#endif
                    } else {
                        k_fragment = load_fragment(&k_tile[t * WMMA_TILE + lane][d * WMMA_TILE + input_offset]);
                    }
                    scores[t] = attention_wmma(k_fragment, q_fragment, scores[t]);
                }
            }

            if (Packed && tile_keys < key_tile) {
#pragma unroll
                for (int t = 0; t < key_tile / WMMA_TILE; ++t) {
#pragma unroll
                    for (int i = 0; i < vector_width; ++i)
                        if (t * WMMA_TILE + acc_offset + acc_stride * i >= tile_keys)
                            scores[t][i] = -INFINITY;
                }
            }
            float tile_max = maximum;
#pragma unroll
            for (int t = 0; t < key_tile / WMMA_TILE; ++t) {
#pragma unroll
                for (int i = 0; i < vector_width; ++i) {
                    if constexpr (!Packed)
                        scores[t][i] = t * WMMA_TILE + acc_offset + acc_stride * i < tile_keys ? scores[t][i] : -INFINITY;
                    tile_max = fmaxf(tile_max, scores[t][i]);
                }
            }
            const float next_max = fmaxf(tile_max, cuda_shuffle_xor(tile_max, WAVE_SIZE / 2));
            const float rescale  = __expf(maximum - next_max);
            maximum              = next_max;
#ifdef SD_HIP_ATTN_WMMA_128B
            if constexpr (Packed)
                __builtin_amdgcn_sched_barrier(0);
#endif
            float tile_sum = 0.f;
            HalfFragment probabilities[key_tile / WMMA_TILE];
#pragma unroll
            for (int t = 0; t < key_tile / WMMA_TILE; ++t) {
                Accumulator values;
#pragma unroll
                for (int i = 0; i < vector_width; ++i) {
                    const float p = __expf(scores[t][i] - maximum);
                    values[i]     = p;
                    tile_sum += p;
                }
                probabilities[t] = wave32::pack_probabilities<_Float16, HalfFragment>(values);
            }
            sum = fmaf(sum, rescale, tile_sum + cuda_shuffle_xor(tile_sum, WAVE_SIZE / 2));
            if constexpr (Packed) {
                if (__any(rescale != 1.f)) {
#pragma unroll
                    for (int d = 0; d < channels / WMMA_TILE; ++d)
                        output[d] *= rescale;
                }
            }
#pragma unroll
            for (int d = 0; d < channels / WMMA_TILE; ++d) {
                if constexpr (wide) {
                    if (d % 2 == 0)
                        __builtin_amdgcn_sched_barrier(0);
                }
                if constexpr (!Packed)
                    output[d] *= rescale;
#pragma unroll
                for (int t = 0; t < key_tile / WMMA_TILE; ++t) {
                    const size_t offset = size_t(base) * channels + (d * WMMA_TILE + lane) * key_tile + t * WMMA_TILE + input_offset;
                    HalfFragment v_fragment;
                    if constexpr (Packed) {
#ifdef SD_HIP_ATTN_WMMA_128B
                        if (t == 0 && d % 2 == 0)
                            __builtin_amdgcn_sched_barrier(0);
                        const int i        = d * (key_tile / WMMA_TILE) + t;
                        v_fragment         = pending[i % ahead];
                        const auto* next_k = packed_k + (base + key_tile < keys ? key_tile * channels / vector_width : 0);
                        pending[i % ahead] = d + 2 < channels / WMMA_TILE ? packed_v[(i + ahead) * WAVE_SIZE]
                                                                          : next_k[(i % ahead) * WAVE_SIZE];
#else
                        const auto* p = packed_v + (d * (key_tile / WMMA_TILE) + t) * WAVE_SIZE;
                        v_fragment    = load_fragment(reinterpret_cast<const _Float16*>(p), WMMA_TILE * vector_width);
#endif
                    } else {
                        v_fragment = load_fragment(v + offset);
                    }
                    output[d] = attention_wmma(v_fragment, probabilities[t], output[d]);
                }
            }
            if constexpr (Packed) {
                packed_k += key_tile * channels / vector_width;
                packed_v += key_tile * channels / vector_width;
            } else {
                __syncthreads();
            }
        }

        if (q_index < queries) {
            const float inverse = 1.f / sum;
            float* out          = projected ? nullptr : dst + ((size_t(batch) * queries + q_index) * gridDim.y + head) * HeadDim;
#pragma unroll
            for (int d = 0; d < channels / WMMA_TILE; ++d) {
                output[d] *= inverse;
                if constexpr (Packed) {
                    output[d] *= output_scale;
                    if (projected) {
                        wmma::Block b;
#pragma unroll
                        for (int i = 0; i < vector_width; ++i)
                            b[i] = fp16 ? wmma::encode<true>(output[d][i]) : wmma::encode<false>(output[d][i]);
                        projected[wmma::panel(q_index, head * HeadDim + d * WMMA_TILE + half * vector_width, gridDim.y * HeadDim)] = b;
                        continue;
                    }
                }
                if constexpr (HeadDim % vector_width != 0) {
#pragma unroll
                    for (int i = 0; i < vector_width; ++i) {
                        const int channel = d * WMMA_TILE + half * vector_width + i;
                        if (channel < HeadDim)
                            out[channel] = output[d][i];
                    }
                } else {
                    const int channel = d * WMMA_TILE + half * vector_width;
                    if (channel < HeadDim)
                        *reinterpret_cast<Accumulator*>(out + channel) = output[d];
                }
            }
        }
#elif defined(__HIP_DEVICE_COMPILE__)
        __builtin_trap();
#endif
    }

    static bool attention_aligned(const ggml_tensor* tensor, size_t alignment) {
        size_t offset = 0;
        while (tensor->view_src) {
            offset += tensor->view_offs;
            tensor = tensor->view_src;
        }
        return (reinterpret_cast<uintptr_t>(tensor->data) + offset) % alignment == 0;
    }

    static bool attention_layout(const ggml_tensor* tensor, ggml_type type, size_t alignment) {
        return tensor->type == type && tensor->nb[0] == ggml_type_size(type) &&
               tensor->nb[1] % alignment == 0 && tensor->nb[2] % alignment == 0 && tensor->nb[3] % alignment == 0 &&
               attention_aligned(tensor, alignment);
    }

    // A packed operand occupies one 32-lane wave per 16x16 tile.
    // Use it only when long sequences amortize the extra K buffer.
    static bool packed_shape(const ggml_tensor* q, const ggml_tensor* k) {
        // Packing crossover measured on gfx12. See ggml_extensions.md.
        constexpr int min_pack_tokens = 1536;
        return packable(q->ne[0]) && q->ne[1] >= min_pack_tokens && k->ne[1] >= min_pack_tokens;
    }

    static constexpr int value_prefix = 3;

    struct AttentionNodes {
        enum { Attention,
               Scale,
               View,
               Reshape,
               Projection,
               Add,
               Count };
        static constexpr int scaled = Scale + 1;

        static bool projected(int count) {
            return count == Count;
        }
    };

    struct AttentionConfig {
        bool projections;
        Wave64Mode wave64_mode;

        Wave64Mode wave64_path(const ggml_tensor* q, const ggml_tensor* k, int count) const {
            // Sequence-length crossover measured on gfx12.
            constexpr int min_wave64_tokens = 8192;
            if (AttentionNodes::projected(count) || q->ne[0] != wave64::channels || q->ne[1] < min_wave64_tokens || k->ne[1] < min_wave64_tokens)
                return Wave64Mode::Disabled;
            return wave64_mode;
        }

        bool pack_kv(const ggml_tensor* q, const ggml_tensor* k, int count) const {
            return packed_shape(q, k) && wave64_path(q, k, count) != Wave64Mode::DirectK;
        }
    };

    template <int HeadDim>
    static ggml_status launch_attention(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, CUDAStream stream, const AttentionConfig& config, int count) {
        using Tile         = AttentionTile<HeadDim>;
        const auto* values = nodes[0]->op == GGML_OP_CONT ? nodes[0]->src[0] : nullptr;
        float value_scale  = 1.f;
        if (values) {
            std::memcpy(&value_scale, nodes[1]->op_params, sizeof(value_scale));
            nodes += value_prefix;
            count -= value_prefix;
        }
        auto* dst  = nodes[0];
        auto* q    = dst->src[0];
        auto* k    = dst->src[1];
        auto* v    = dst->src[2];
        auto input = [](const ggml_tensor* t) { return AttentionInput{t->data, t->nb[1], t->nb[2], t->nb[3]}; };
        float scale;
        std::memcpy(&scale, dst->op_params, sizeof(scale));
        auto* packed = static_cast<_Float16*>(ggml_backend_buffer_get_base(execution->workspace));
        static_assert(HeadDim != wave64::channels || Tile::keys == wave64::keys_per_tile);
        const auto mode    = config.wave64_path(q, k, count);
        float output_scale = 1.f;
        if (count >= AttentionNodes::scaled)
            std::memcpy(&output_scale, nodes[AttentionNodes::Scale]->op_params, sizeof(output_scale));
        AttentionInput source = input(values ? values : v);
        if (values)
            std::swap(source.token_stride, source.head_stride);
        auto* output = static_cast<float*>(nodes[count - 1]->data);
        if constexpr (packable(HeadDim)) {
            if (config.pack_kv(q, k, count)) {
                const size_t head_size = ((size_t(k->ne[1]) + Tile::keys - 1) / Tile::keys) * Tile::keys * HeadDim;
                const size_t total     = head_size * k->ne[2] * k->ne[3];
                // Pad the entire final tile. Even masked probabilities can propagate NaNs from V.
                const dim3 pack_grid(head_size / (pack_side * pack_side), k->ne[2], k->ne[3]);
                if (v->type == GGML_TYPE_F32) {
                    pack_attention_kv<HeadDim, float><<<pack_grid, pack_threads, 0, stream>>>(input(k), source, packed, k->ne[1], value_scale);
                } else {
                    pack_attention_kv<HeadDim><<<pack_grid, pack_threads, 0, stream>>>(input(k), input(v), packed, k->ne[1], 1.f);
                }
                if (cuda_last_error() != cuda_success)
                    return GGML_STATUS_FAILED;
                const AttentionInput packed_key = {packed, 0, head_size * sizeof(*packed), head_size * k->ne[2] * sizeof(*packed)};
                if (mode == Wave64Mode::PackedKV)
                    return wave64::launch(stream, mode, input(q), packed_key, packed + total, output,
                                          q->ne[1], k->ne[1], q->ne[2], k->ne[2], q->ne[3], scale, output_scale);
                const dim3 grid((q->ne[1] + WMMA_TILE - 1) / WMMA_TILE, q->ne[2], q->ne[3]);
                // The projected input stays live while the weights reuse the K/V buffer.
                const size_t offset = AttentionNodes::projected(count) ? std::max(2 * total, ggml_nbytes(nodes[AttentionNodes::Projection]->src[0]) / sizeof(*packed)) : 0;
                auto* projected     = AttentionNodes::projected(count) ? reinterpret_cast<wmma::Block*>(packed + offset) : nullptr;
                wmma_attention<HeadDim, true><<<grid, WAVE_SIZE, 0, stream>>>(
                    input(q), packed_key, packed + total, output,
                    q->ne[1], k->ne[1], k->ne[2], q->ne[2] / k->ne[2], scale, output_scale, projected,
                    projected && nodes[AttentionNodes::Projection]->src[0]->type == GGML_TYPE_F16);
                if (cuda_last_error() != cuda_success)
                    return GGML_STATUS_FAILED;
                return projected ? wmma::attention_projection(stream, nodes[AttentionNodes::Projection], nodes[AttentionNodes::Add], packed, projected)
                                 : GGML_STATUS_SUCCESS;
            }
        }
        const size_t value_tiles = ((v->ne[1] + Tile::keys - 1) / Tile::keys) * (Tile::keys / pack_side) * ((HeadDim + pack_side - 1) / pack_side);
        const dim3 pack_grid(value_tiles, v->ne[2], v->ne[3]);
        const bool direct_k = mode == Wave64Mode::DirectK;
        if (HeadDim == wave64::channels && v->type == GGML_TYPE_F32)
            pack_attention_values<HeadDim, float><<<pack_grid, dim3(pack_side, pack_waves), 0, stream>>>(source, packed, v->ne[1], direct_k, value_scale);
        else
            pack_attention_values<HeadDim><<<pack_grid, dim3(pack_side, pack_waves), 0, stream>>>(source, packed, v->ne[1], direct_k);
        if (cuda_last_error() != cuda_success)
            return GGML_STATUS_FAILED;

        // gfx11 reads complete K rows directly and reuses the transposed V tiles.
        if (direct_k)
            return wave64::launch(stream, mode, input(q), input(k), packed, output,
                                  q->ne[1], k->ne[1], q->ne[2], k->ne[2], q->ne[3], scale, output_scale);

        const dim3 grid((q->ne[1] + Tile::queries - 1) / Tile::queries, q->ne[2], q->ne[3]);
        wmma_attention<HeadDim><<<grid, Tile::query_waves * WAVE_SIZE, 0, stream>>>(
            input(q), input(k), packed, output, q->ne[1], k->ne[1], k->ne[2], q->ne[2] / k->ne[2], scale, 1.f);
        return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    struct AttentionKernel {
        int head_dim;
        int channels;
        int key_tile;
        int query_tile;
        ggml_status (*launch)(const ggml_ext_execution_context*, ggml_tensor* const*, CUDAStream, const AttentionConfig&, int);
    };

    template <int HeadDim>
    static constexpr AttentionKernel attention_kernel() {
        using Tile = AttentionTile<HeadDim>;
        return {HeadDim, Tile::channels, Tile::keys, Tile::queries, launch_attention<HeadDim>};
    }

    static const AttentionKernel* select_attention_kernel(int64_t head_dim) {
        static constexpr AttentionKernel kernels[] = {
            attention_kernel<40>(),
            attention_kernel<52>(),
            attention_kernel<64>(),
            attention_kernel<72>(),
            attention_kernel<80>(),
            attention_kernel<120>(),
            attention_kernel<128>(),
            attention_kernel<160>(),
            attention_kernel<256>(),
            attention_kernel<320>(),
        };
        for (const auto& kernel : kernels)
            if (head_dim == kernel.head_dim)
                return &kernel;
        return nullptr;
    }

    static bool supports_attention(const ggml_tensor* dst) {
        constexpr int min_tokens = 512;
        const auto* q            = dst->src[0];
        const auto* k            = dst->src[1];
        const auto* v            = dst->src[2];
        const auto* kernel       = select_attention_kernel(q->ne[0]);
        float params[3];
        std::memcpy(params, dst->op_params, sizeof(params));
        return kernel && !dst->src[3] && !dst->src[4] && std::isfinite(params[0]) && params[1] == 0.f && params[2] == 0.f &&
               q->ne[0] == k->ne[0] && ggml_are_same_shape(k, v) &&
               k->ne[2] > 0 && q->ne[2] % k->ne[2] == 0 && q->ne[3] == k->ne[3] && q->ne[2] <= max_grid_yz && q->ne[3] <= max_grid_yz &&
               q->ne[1] >= min_tokens && k->ne[1] >= min_tokens && q->ne[1] <= INT_MAX - kernel->query_tile &&
               k->ne[1] <= INT_MAX - kernel->key_tile &&
               attention_layout(q, GGML_TYPE_F32, sizeof(float)) &&
               attention_layout(k, GGML_TYPE_F16, q->ne[0] % vector_width == 0 ? vector_width * sizeof(_Float16) : sizeof(_Float16)) &&
               (attention_layout(v, GGML_TYPE_F16, sizeof(_Float16)) ||
                (packed_shape(q, k) && v->op == GGML_OP_PERMUTE && attention_layout(v, GGML_TYPE_F32, sizeof(float)))) &&
               dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) && !dst->view_src && attention_aligned(dst, sizeof(wave32::Float8));
    }

    static bool wmma_attention_supports(ggml_backend_dev_t, const ggml_tensor* dst, void*) {
        return supports_attention(dst);
    }

    static std::mutex devices_mutex;
    static std::unordered_set<ggml_backend_dev_t> packed_devices;

    bool attention_v_cast_supported(ggml_backend_dev_t device, const ggml_tensor* attention, ggml_tensor* values) {
        std::lock_guard<std::mutex> lock(devices_mutex);
        if (!packed_devices.count(device) || !ggml_are_same_shape(attention->src[2], values))
            return false;
        auto candidate   = *attention;
        candidate.src[2] = values;
        return supports_attention(&candidate);
    }

    static int wmma_attention_match(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void* data) {
        auto* g          = const_cast<ggml_cgraph*>(graph);
        const auto* attn = ggml_graph_node(g, first);
        if (!data || first + AttentionNodes::Scale >= ggml_graph_n_nodes(g) || !wmma_attention_supports(device, attn, data) ||
            !packed_shape(attn->src[0], attn->src[1]) || (attn->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_graph_use_count(g, attn) != 1)
            return 0;
        const auto* next = ggml_graph_node(g, first + AttentionNodes::Scale);
        if (next->op != GGML_OP_SCALE || next->src[0] != attn || !ggml_is_contiguous(next) ||
            !ggml_are_same_shape(next, attn) || !attention_aligned(next, sizeof(wave32::Float8)))
            return 0;
        float params[2];
        std::memcpy(params, next->op_params, sizeof(params));
        if (!std::isfinite(params[0]) || params[1] != 0.f)
            return 0;
        if (!static_cast<const AttentionConfig*>(data)->projections || first + AttentionNodes::Add >= ggml_graph_n_nodes(g) || next->ne[3] != 1 || !ggml_is_contiguous(attn))
            return AttentionNodes::scaled;
        auto* view    = ggml_graph_node(g, first + AttentionNodes::View);
        auto* reshape = ggml_graph_node(g, first + AttentionNodes::Reshape);
        auto* mat     = ggml_graph_node(g, first + AttentionNodes::Projection);
        auto* add     = ggml_graph_node(g, first + AttentionNodes::Add);
        if (view->op != GGML_OP_VIEW || view->src[0] != next || view->view_offs || !ggml_are_same_shape(next, view) || !ggml_is_contiguous(view) ||
            reshape->op != GGML_OP_RESHAPE || reshape->src[0] != view || reshape->view_offs || reshape->ne[0] != next->ne[0] * next->ne[1] ||
            reshape->ne[1] != next->ne[2] || mat->src[1] != reshape || !wmma::attention_projection_match(mat, add))
            return AttentionNodes::scaled;
        for (int i = AttentionNodes::Scale; i < AttentionNodes::Add; ++i) {
            auto* node = ggml_graph_node(g, first + i);
            if (ggml_graph_use_count(g, node) != 1 || (node->flags & GGML_TENSOR_FLAG_OUTPUT))
                return AttentionNodes::scaled;
        }
        return AttentionNodes::Count;
    }

    static int match_scaled_values(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void* data) {
        auto* g = const_cast<ggml_cgraph*>(graph);
        if (first + value_prefix >= ggml_graph_n_nodes(g))
            return 0;
        const auto* cont    = ggml_graph_node(g, first);
        const auto* scale   = ggml_graph_node(g, first + 1);
        const auto* permute = ggml_graph_node(g, first + 2);
        const auto* attn    = ggml_graph_node(g, first + value_prefix);
        if (attn->op != GGML_OP_FLASH_ATTN_EXT || attn->src[2] != permute ||
            permute->op != GGML_OP_PERMUTE || permute->src[0] != scale ||
            permute->op_params[0] != 0 || permute->op_params[1] != 2 || permute->op_params[2] != 1 || permute->op_params[3] != 3 ||
            scale->op != GGML_OP_SCALE || scale->src[0] != cont || scale->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(cont, cont->src[0]) || !attention_layout(cont->src[0], GGML_TYPE_F32, sizeof(float)))
            return 0;
        float params[2];
        std::memcpy(params, scale->op_params, sizeof(params));
        if (!std::isfinite(params[0]) || params[1] != 0.f)
            return 0;
        const int count = wmma_attention_match(device, graph, first + value_prefix, data);
        return count ? value_prefix + count : 0;
    }

    static ggml_status wmma_attention_prepare(ggml_backend_t, ggml_tensor* const* nodes, int count, void**, size_t* workspace, void* data) {
        if (nodes[0]->op == GGML_OP_CONT) {
            nodes += value_prefix;
            count -= value_prefix;
        }
        const auto* v      = nodes[0]->src[2];
        const auto* kernel = select_attention_kernel(v->ne[0]);
        if (!kernel)
            return GGML_STATUS_FAILED;
        const size_t tile  = kernel->key_tile;
        *workspace         = ((size_t(v->ne[1]) + tile - 1) / tile) * tile * kernel->channels *
                             v->ne[2] * v->ne[3] * sizeof(_Float16);
        const auto& config = *static_cast<const AttentionConfig*>(data);
        const auto* q      = nodes[0]->src[0];
        const auto* k      = nodes[0]->src[1];
        if (config.pack_kv(q, k, count))
            *workspace *= 2;
        if (AttentionNodes::projected(count)) {
            const auto* mat = nodes[AttentionNodes::Projection];
            *workspace      = std::max(*workspace, ggml_nbytes(mat->src[0])) + wmma::panel_size(mat->ne[1], mat->src[0]->ne[0]) * sizeof(wmma::Block);
        }
        return GGML_STATUS_SUCCESS;
    }

    static void wmma_attention_destroy(void*, void*) {}

    static ggml_status wmma_attention_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int count, void*, void* data) {
        ggml_ext_gpu_context context;
        if (!execution->workspace || !cuda_context(execution->backend, &context)) {
            return GGML_STATUS_FAILED;
        }
        size_t required;
        if (wmma_attention_prepare(execution->backend, nodes, count, nullptr, &required, data) != GGML_STATUS_SUCCESS ||
            ggml_backend_buffer_get_size(execution->workspace) < required)
            return GGML_STATUS_FAILED;
        const auto* attention = nodes[nodes[0]->op == GGML_OP_CONT ? value_prefix : 0];
        const auto* kernel    = select_attention_kernel(attention->src[0]->ne[0]);
        return kernel ? kernel->launch(execution, nodes, static_cast<CUDAStream>(context.stream), *static_cast<const AttentionConfig*>(data), count) : GGML_STATUS_FAILED;
    }

    static ggml_ext_op_t gather_cast_op() {
        static const ggml_ext_op_desc desc = {
            GGML_EXT_ABI_VERSION, "sd.gather_cast.hip.v1", 0,
            [](ggml_tensor* const* src, int count, const void*, ggml_ext_tensor_desc* out) {
                if (count != 2 && count != 4)
                    return false;
                int64_t tokens = 0;
                for (int i = 0; i < count; i += 2) {
                    const auto* rows = src[i];
                    const auto* ids  = src[i + 1];
                    if (!ggml_is_matrix(rows) || !ggml_is_matrix(ids) || rows->ne[0] != src[0]->ne[0] || ids->ne[1] != src[1]->ne[1] ||
                        rows->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(rows) || !ggml_is_contiguous(ids))
                        return false;
                    tokens += ids->ne[0];
                }
                *out = {GGML_TYPE_F16, {src[0]->ne[0], tokens, src[1]->ne[1], 1}};
                return true;
            }};
        static auto op = ggml_ext_register_op(&desc);
        return op;
    }

    ggml_tensor* cast_attention_rows(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* rows) {
        const bool concat = rows->op == GGML_OP_CONCAT && rows->op_params[0] == 1;
        ggml_tensor* inputs[4];
        for (int i = 0; i < (concat ? 2 : 1); ++i) {
            auto* part = concat ? rows->src[i] : rows;
            auto* get  = part->op == GGML_OP_RESHAPE ? part->src[0] : part;
            if (get->op != GGML_OP_GET_ROWS || get->ne[0] != part->ne[0] || part->ne[3] != 1 ||
                ((rows->flags | part->flags | get->flags) & GGML_TENSOR_FLAG_OUTPUT) ||
                !ggml_is_matrix(get->src[0]) || !ggml_is_vector(get->src[1]) || !ggml_is_contiguous(get->src[1]))
                return nullptr;
            inputs[2 * i]     = get->src[0];
            inputs[2 * i + 1] = ggml_reshape_2d(ctx, get->src[1], part->ne[1], part->ne[2]);
        }
        auto* result = ggml_ext_op_create(ctx, gather_cast_op(), inputs, concat ? 4 : 2, nullptr);
        return result && ggml_backend_supports_op(backend, result) ? result : nullptr;
    }

    static bool gather_cast_supports(ggml_backend_dev_t, const ggml_tensor* dst, void*) {
        for (int i = 0; i < (dst->src[2] ? 4 : 2); i += 2)
            if (!attention_layout(dst->src[i], GGML_TYPE_F32, sizeof(float4)) || !attention_aligned(dst->src[i + 1], sizeof(int32_t)))
                return false;
        return dst->ne[0] % 4 == 0 && ggml_nelements(dst) <= INT_MAX && attention_aligned(dst, sizeof(half2));
    }

    static __global__ void gather_cast(const float4* a, const int32_t* ia, const float4* b, const int32_t* ib,
                                       half2* dst, int columns, int tokens, int prefix) {
        const int row   = blockIdx.x;
        const int batch = row / tokens;
        const int token = row % tokens;
        const bool left = token < prefix;
        const int index = left ? ia[batch * prefix + token] : ib[batch * (tokens - prefix) + token - prefix];
        const auto* src = (left ? a : b) + int64_t(index) * columns;
        for (int col = threadIdx.x; col < columns; col += blockDim.x) {
            const float4 v = src[col];
            const int i    = 2 * (row * columns + col);
            dst[i]         = __floats2half2_rn(v.x, v.y);
            dst[i + 1]     = __floats2half2_rn(v.z, v.w);
        }
    }

    static ggml_status gather_cast_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void*) {
        ggml_ext_gpu_context context;
        if (!cuda_context(execution->backend, &context))
            return GGML_STATUS_FAILED;
        const auto* dst = nodes[0];
        auto rows       = [&](int i) { return dst->src[i] ? static_cast<const float4*>(dst->src[i]->data) : nullptr; };
        auto ids        = [&](int i) { return dst->src[i] ? static_cast<const int32_t*>(dst->src[i]->data) : nullptr; };
        gather_cast<<<unsigned(ggml_nrows(dst)), pack_threads, 0, static_cast<CUDAStream>(context.stream)>>>(
            rows(0), ids(1), rows(2), ids(3), static_cast<half2*>(dst->data), dst->ne[0] / 4, dst->ne[1], dst->src[1]->ne[0]);
        return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    void register_wmma_attention(ggml_backend_dev_t device, bool projections) {
        static const bool disabled = std::getenv("SD_HIP_DISABLE_WMMA_ATTN") != nullptr;
        const auto info            = cuda_device_info(device);
        int previous;
        if (disabled || info.device < 0 || hipGetDevice(&previous) != hipSuccess || hipSetDevice(info.device) != hipSuccess) {
            return;
        }
        hipFuncAttributes attributes{};
        const auto status = hipFuncGetAttributes(&attributes, reinterpret_cast<const void*>(wmma_attention<128>));
        hipDeviceProp_t props{};
        const bool wave32     = hipGetDeviceProperties(&props, info.device) == hipSuccess && props.warpSize == WAVE_SIZE;
        const bool direct_k   = std::strncmp(props.gcnArchName, "gfx11", sizeof("gfx11") - 1) == 0;
        const bool use_wave64 = wave32 && wave64::supported();
        const auto restored   = hipSetDevice(previous);
        // The device image uses a trap stub with no LDS when it lacks compatible wave32 WMMA.
        if (!wave32 || status != hipSuccess || restored != hipSuccess || attributes.sharedSizeBytes == 0) {
            return;
        }
        ggml_ext_kernel_desc desc            = {};
        desc.abi_version                     = GGML_EXT_ABI_VERSION;
        static AttentionConfig wave32_only[] = {{false, Wave64Mode::Disabled}, {true, Wave64Mode::Disabled}};
        static AttentionConfig direct[]      = {{false, Wave64Mode::DirectK}, {true, Wave64Mode::DirectK}};
        static AttentionConfig packed[]      = {{false, Wave64Mode::PackedKV}, {true, Wave64Mode::PackedKV}};
        auto* configs                        = !use_wave64 ? wave32_only : (direct_k ? direct : packed);
        desc.user_data                       = &configs[projections];
        const char* disable_fusion           = std::getenv("GGML_CUDA_DISABLE_FUSION");
        if (!disable_fusion || !std::atoi(disable_fusion))
            desc.match = wmma_attention_match;
        desc.name      = "sd.wmma_attention.hip.v1";
        desc.op        = GGML_OP_FLASH_ATTN_EXT;
        desc.priority  = 200;
        desc.supports  = wmma_attention_supports;
        desc.preferred = wmma_attention_supports;
        desc.prepare   = wmma_attention_prepare;
        desc.execute   = wmma_attention_execute;
        desc.destroy   = wmma_attention_destroy;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        if (desc.match) {
            desc.name      = "sd.wmma_attention_scaled_values.hip.v1";
            desc.op        = GGML_OP_CONT;
            desc.priority  = 300;
            desc.match     = match_scaled_values;
            desc.supports  = nullptr;
            desc.preferred = nullptr;
            GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
            desc.name      = "sd.gather_cast.hip.v1";
            desc.op        = GGML_OP_CUSTOM;
            desc.custom_op = gather_cast_op();
            desc.match     = nullptr;
            desc.supports  = gather_cast_supports;
            desc.prepare   = [](ggml_backend_t, ggml_tensor* const*, int, void**, size_t* bytes, void*) {
                *bytes = 0;
                return GGML_STATUS_SUCCESS;
            };
            desc.execute   = gather_cast_execute;
            GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
            std::lock_guard<std::mutex> lock(devices_mutex);
            packed_devices.insert(device);
        }
    }
}
