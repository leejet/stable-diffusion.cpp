#define SD_CUDA_VENDOR_HIP 1
#include <algorithm>
#include "core/ggml_compat.h"
#include "hip_wmma_layout.cuh"

#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_set>

namespace sd_hip {
    static constexpr int WAVE_SIZE = 32;
    static constexpr int WMMA_TILE = 16;

    template <int HeadDim>
    struct AttentionTile {
        static constexpr int channels    = (HeadDim + WMMA_TILE - 1) / WMMA_TILE * WMMA_TILE;
        static constexpr int keys        = HeadDim > 128 ? 32 : 64;
        static constexpr int query_waves = HeadDim > 128 ? 4 : 8;
        static constexpr int queries     = query_waves * WMMA_TILE;
    };

#if __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12)
#define SD_HIP_ATTN_WMMA_128B
#elif __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32)
#define SD_HIP_ATTN_WMMA_256B
#endif

#if defined(SD_HIP_ATTN_WMMA_128B) || defined(SD_HIP_ATTN_WMMA_256B)
    using Half8       = _Float16 __attribute__((ext_vector_type(8)));
    using Accumulator = float __attribute__((ext_vector_type(8)));
#ifdef SD_HIP_ATTN_WMMA_256B
    using HalfFragment                     = _Float16 __attribute__((ext_vector_type(16)));
    static constexpr bool replicate_inputs = true;
#else
    using HalfFragment                     = Half8;
    static constexpr bool replicate_inputs = false;
#endif

    static __device__ __forceinline__ HalfFragment load_fragment(const _Float16* ptr) {
        const auto low = *reinterpret_cast<const Half8*>(ptr);
#ifdef SD_HIP_ATTN_WMMA_256B
        // LDS rows are only 16-byte aligned, including when the fragment spans 32 bytes.
        const auto high = *reinterpret_cast<const Half8*>(ptr + 8);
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

    struct AttentionInput {
        const void* data;
        size_t token_stride;
        size_t head_stride;
        size_t batch_stride;

        template <typename T>
        __device__ const T* head(int index, int batch) const {
            return reinterpret_cast<const T*>(static_cast<const char*>(data) + index * head_stride + batch * batch_stride);
        }
    };

    template <int HeadDim>
    static __global__ void pack_attention_values(AttentionInput value, _Float16* packed, int keys) {
        constexpr int channels      = AttentionTile<HeadDim>::channels;
        constexpr int key_tile      = AttentionTile<HeadDim>::keys;
        constexpr int channel_tiles = (HeadDim + 31) / 32;
        // Each block transposes a 32x32 tile. The extra column avoids LDS bank conflicts.
        __shared__ _Float16 tile[32][33];
        const int head         = blockIdx.y;
        const int batch        = blockIdx.z;
        const int token        = (blockIdx.x / channel_tiles) * 32;
        const int channel      = (blockIdx.x % channel_tiles) * 32;
        const int x            = threadIdx.x;
        const int y            = threadIdx.y;
        const auto* input      = value.head<_Float16>(head, batch);
        const size_t stride    = value.token_stride / sizeof(_Float16);
        const size_t head_size = ((size_t(keys) + key_tile - 1) / key_tile) * key_tile * channels;
        auto* output           = packed + (size_t(batch) * gridDim.y + head) * head_size +
                                 size_t(token / key_tile) * key_tile * channels + channel * key_tile + token % key_tile;
#pragma unroll
        for (int row = y; row < 32; row += 8) {
            tile[row][x] = token + row < keys && channel + x < HeadDim ? input[(token + row) * stride + channel + x] : _Float16(0);
        }
        __syncthreads();
#pragma unroll
        for (int row = y; row < 32; row += 8) {
            if (channel + row < channels)
                output[row * key_tile + x] = tile[x][row];
        }
    }

    // Pack each WMMA operand in lane order. The two half waves read
    // different halves of the same 16 rows on RDNA4.
    template <int HeadDim, typename Value = _Float16>
    static __global__ void pack_attention_kv(AttentionInput key, AttentionInput value, _Float16* packed, int keys, float scale) {
        using Vector       = _Float16 __attribute__((ext_vector_type(8)));
        constexpr int tile = AttentionTile<HeadDim>::keys;
        __shared__ _Float16 transposed[32][33];
        const int group = blockIdx.y * (gridDim.x / (HeadDim / 32)) + blockIdx.x / (HeadDim / 32);
        const int head  = sizeof(Value) == 4 ? group % gridDim.y : blockIdx.y;
        const int batch = blockIdx.z;
        const int row0  = (sizeof(Value) == 4 ? group / gridDim.y : blockIdx.x / (HeadDim / 32)) * 32;
        const int col0  = blockIdx.x % (HeadDim / 32) * 32;
        const int lane = threadIdx.x % WAVE_SIZE, wave = threadIdx.x / WAVE_SIZE;
        const size_t head_size = ((size_t(keys) + tile - 1) / tile) * tile * HeadDim / 8;
        const size_t offset    = (size_t(batch) * gridDim.y + head) * head_size + size_t(row0 / tile) * tile * HeadDim / 8;
        auto* out_k            = reinterpret_cast<Vector*>(packed) + offset;
        auto* out_v            = out_k + head_size * gridDim.y * gridDim.z;
        const auto* k          = key.head<_Float16>(head, batch);
        const auto* v          = value.head<Value>(head, batch);
        const int row          = wave / 2 % 2 * 16 + lane % 16;
        const int col          = wave % 2 * 16 + lane / 16 * 8;
        const int row_index    = row0 + row;
        const int col_index    = col0 + col;
        const int t            = (row0 % tile + row) / 16;
        const int d            = col_index / 16;
        const int index        = (d * (tile / 16) + t) * WAVE_SIZE + lane;
        if (wave < 4) {
            out_k[index] = row_index < keys ? *reinterpret_cast<const Vector*>(k + row_index * (key.token_stride / 2) + col_index) : Vector{};
        }
#pragma unroll
        for (int i = wave; i < 32; i += 8) {
            Value val = row0 + i < keys ? v[(row0 + i) * (value.token_stride / sizeof(Value)) + col0 + lane] : Value(0);
            if constexpr (sizeof(Value) == 4)
                val = __fmul_rn(val, scale);
            transposed[i][lane] = _Float16(val);
        }
        __syncthreads();
        if (wave >= 4) {
            Vector fragment;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                fragment[i] = transposed[(t % 2) * 16 + lane / 16 * 8 + i][(d % 2) * 16 + lane % 16];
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
        const int input_offset       = replicate_inputs ? 0 : half * 8;
        const int acc_offset         = replicate_inputs ? half : half * 8;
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

        __shared__ __align__(16) _Float16 k_tile[key_tile][channels + 8];
        HalfFragment q_fragments[channels / WMMA_TILE] = {};
        Accumulator output[channels / WMMA_TILE]       = {};
        if (q_index < queries) {
#pragma unroll
            for (int d = 0; d < channels / WMMA_TILE; ++d) {
#pragma unroll
                for (int i = 0; i < (replicate_inputs ? 16 : 8); ++i) {
                    const int channel = d * WMMA_TILE + input_offset + i;
                    if (channel < HeadDim)
                        q_fragments[d][i] = q[q_index * q_stride + channel] * scale;
                }
            }
        }

        const auto* packed_k = Packed ? reinterpret_cast<const Half8*>(k) + threadIdx.x : nullptr;
        const auto* packed_v = Packed ? reinterpret_cast<const Half8*>(v) + threadIdx.x : nullptr;
        constexpr int ahead  = 2 * (key_tile / WMMA_TILE);
        Half8 pending[ahead];
        if constexpr (Packed) {
#pragma unroll
            for (int i = 0; i < ahead; ++i)
                pending[i] = packed_k[i * WAVE_SIZE];
        }
        float maximum = -INFINITY;
        float sum     = 0.f;
        for (int base = 0; base < keys; base += key_tile) {
            const int tile_keys = min(keys - base, key_tile);
            if constexpr (!Packed) {
                for (int index = threadIdx.x; index < key_tile * channels / 8; index += blockDim.x) {
                    const int token   = index / (channels / 8);
                    const int channel = (index % (channels / 8)) * 8;
                    Half8 k_fragment  = {};
                    if (token < tile_keys && channel < HeadDim) {
                        const auto* row = k + (base + token) * k_stride;
                        if constexpr (HeadDim % 8 == 0) {
                            k_fragment = *reinterpret_cast<const Half8*>(row + channel);
                        } else {
#pragma unroll
                            for (int i = 0; i < 8; ++i)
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
#pragma unroll
                for (int t = 0; t < key_tile / WMMA_TILE; ++t) {
                    HalfFragment k_fragment;
#ifdef SD_HIP_ATTN_WMMA_128B
                    if constexpr (Packed) {
                        // Limit live fragments so prefetching leaves room for the accumulators.
                        if (t == 0 && d % 2 == 0)
                            __builtin_amdgcn_sched_barrier(0);
                        const int i        = d * (key_tile / WMMA_TILE) + t;
                        k_fragment         = pending[i % ahead];
                        pending[i % ahead] = d + 2 < channels / WMMA_TILE ? packed_k[(i + ahead) * WAVE_SIZE]
                                                                          : packed_v[(i % ahead) * WAVE_SIZE];
                    } else
#endif
                    {
                        k_fragment = load_fragment(&k_tile[t * WMMA_TILE + lane][d * WMMA_TILE + input_offset]);
                    }
                    scores[t] = attention_wmma(k_fragment, q_fragments[d], scores[t]);
                }
            }

            if (Packed && tile_keys < key_tile) {
#pragma unroll
                for (int t = 0; t < key_tile / WMMA_TILE; ++t) {
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        if (t * WMMA_TILE + acc_offset + acc_stride * i >= tile_keys)
                            scores[t][i] = -INFINITY;
                }
            }
            float tile_max = maximum;
#pragma unroll
            for (int t = 0; t < key_tile / WMMA_TILE; ++t) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if constexpr (!Packed)
                        scores[t][i] = t * WMMA_TILE + acc_offset + acc_stride * i < tile_keys ? scores[t][i] : -INFINITY;
                    tile_max = fmaxf(tile_max, scores[t][i]);
                }
            }
            const float next_max = fmaxf(tile_max, cuda_shuffle_xor(tile_max, 16));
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
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float p = __expf(scores[t][i] - maximum);
                    if constexpr (replicate_inputs) {
                        // Reassemble the 16 probabilities in key order for both
                        // half-waves before using them as the B operand of V^T * P.
                        const float peer            = cuda_shuffle_xor(p, WMMA_TILE);
                        probabilities[t][2 * i]     = half == 0 ? p : peer;
                        probabilities[t][2 * i + 1] = half == 0 ? peer : p;
                    } else {
                        probabilities[t][i] = p;
                    }
                    tile_sum += p;
                }
            }
            sum = fmaf(sum, rescale, tile_sum + cuda_shuffle_xor(tile_sum, 16));
            if constexpr (Packed) {
                if (__any(rescale != 1.f)) {
#pragma unroll
                    for (int d = 0; d < channels / WMMA_TILE; ++d)
                        output[d] *= rescale;
                }
            }
#pragma unroll
            for (int d = 0; d < channels / WMMA_TILE; ++d) {
                if constexpr (!Packed)
                    output[d] *= rescale;
#pragma unroll
                for (int t = 0; t < key_tile / WMMA_TILE; ++t) {
                    const size_t offset = size_t(base) * channels + (d * WMMA_TILE + lane) * key_tile + t * WMMA_TILE + input_offset;
                    HalfFragment v_fragment;
#ifdef SD_HIP_ATTN_WMMA_128B
                    if constexpr (Packed) {
                        if (t == 0 && d % 2 == 0)
                            __builtin_amdgcn_sched_barrier(0);
                        const int i        = d * (key_tile / WMMA_TILE) + t;
                        v_fragment         = pending[i % ahead];
                        const auto* next_k = packed_k + (base + key_tile < keys ? key_tile * channels / 8 : 0);
                        pending[i % ahead] = d + 2 < channels / WMMA_TILE ? packed_v[(i + ahead) * WAVE_SIZE]
                                                                          : next_k[(i % ahead) * WAVE_SIZE];
                    } else
#endif
                    {
                        v_fragment = load_fragment(v + offset);
                    }
                    output[d] = attention_wmma(v_fragment, probabilities[t], output[d]);
                }
            }
            if constexpr (Packed) {
                packed_k += key_tile * channels / 8;
                packed_v += key_tile * channels / 8;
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
                if constexpr (Packed)
                    output[d] *= output_scale;
#ifdef SD_HIP_ATTN_WMMA_128B
                if constexpr (Packed) {
                    if (projected) {
                        wmma::Block b;
#pragma unroll
                        for (int i = 0; i < 8; ++i)
                            b[i] = fp16 ? wmma::encode<true>(output[d][i]) : wmma::encode<false>(output[d][i]);
                        projected[wmma::panel(q_index, head * HeadDim + d * WMMA_TILE + acc_offset, gridDim.y * HeadDim)] = b;
                        continue;
                    }
                }
#endif
                if constexpr (replicate_inputs || HeadDim % 8 != 0) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int channel = d * WMMA_TILE + acc_offset + acc_stride * i;
                        if (channel < HeadDim)
                            out[channel] = output[d][i];
                    }
                } else {
                    const int channel = d * WMMA_TILE + acc_offset;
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
    static bool use_packed_kv(const ggml_tensor* q, const ggml_tensor* k, bool rdna4) {
        return rdna4 && q->ne[0] <= 128 && q->ne[0] % 32 == 0 && q->ne[1] >= 1536 && k->ne[1] >= 1536;
    }

    static constexpr int value_prefix = 3;

    template <int HeadDim>
    static ggml_status launch_attention(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, CUDAStream stream, bool rdna4, int count) {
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
        if constexpr (HeadDim % 32 == 0 && HeadDim <= 128) {
            if (use_packed_kv(q, k, rdna4)) {
                float output_scale = 1.f;
                if (count >= 2)
                    std::memcpy(&output_scale, nodes[1]->op_params, sizeof(output_scale));
                const size_t head_size = ((size_t(k->ne[1]) + Tile::keys - 1) / Tile::keys) * Tile::keys * HeadDim;
                const size_t total     = head_size * k->ne[2] * k->ne[3];
                // Pad the entire final tile. Even masked probabilities can propagate NaNs from V.
                const dim3 pack_grid(head_size / (32 * 32), k->ne[2], k->ne[3]);
                if (v->type == GGML_TYPE_F32) {
                    AttentionInput source = input(values ? values : v);
                    if (values)
                        std::swap(source.token_stride, source.head_stride);
                    pack_attention_kv<HeadDim, float><<<pack_grid, 256, 0, stream>>>(input(k), source, packed, k->ne[1], value_scale);
                } else {
                    pack_attention_kv<HeadDim><<<pack_grid, 256, 0, stream>>>(input(k), input(v), packed, k->ne[1], 1.f);
                }
                if (cuda_last_error() != cuda_success)
                    return GGML_STATUS_FAILED;
                const AttentionInput packed_key = {packed, 0, head_size * 2, head_size * k->ne[2] * 2};
                const dim3 grid((q->ne[1] + 15) / 16, q->ne[2], q->ne[3]);
                // The projected input stays live while the weights reuse the K/V buffer.
                const size_t offset = count == 6 ? std::max(2 * total, ggml_nbytes(nodes[4]->src[0]) / sizeof(*packed)) : 0;
                auto* projected     = count == 6 ? reinterpret_cast<wmma::Block*>(packed + offset) : nullptr;
                wmma_attention<HeadDim, true><<<grid, WAVE_SIZE, 0, stream>>>(
                    input(q), packed_key, packed + total, static_cast<float*>(nodes[count - 1]->data),
                    q->ne[1], k->ne[1], k->ne[2], q->ne[2] / k->ne[2], scale, output_scale, projected,
                    projected && nodes[4]->src[0]->type == GGML_TYPE_F16);
                if (cuda_last_error() != cuda_success)
                    return GGML_STATUS_FAILED;
                return projected ? wmma::attention_projection(stream, nodes[4], nodes[5], packed, projected)
                                 : GGML_STATUS_SUCCESS;
            }
        }
        const size_t value_tiles = ((v->ne[1] + Tile::keys - 1) / Tile::keys) * (Tile::keys / 32) * ((HeadDim + 31) / 32);
        const dim3 pack_grid(value_tiles, v->ne[2], v->ne[3]);
        pack_attention_values<HeadDim><<<pack_grid, dim3(32, 8), 0, stream>>>(input(v), packed, v->ne[1]);
        if (cuda_last_error() != cuda_success)
            return GGML_STATUS_FAILED;

        const dim3 grid((q->ne[1] + Tile::queries - 1) / Tile::queries, q->ne[2], q->ne[3]);
        wmma_attention<HeadDim><<<grid, Tile::query_waves * WAVE_SIZE, 0, stream>>>(
            input(q), input(k), packed, static_cast<float*>(dst->data), q->ne[1], k->ne[1], k->ne[2], q->ne[2] / k->ne[2], scale, 1.f);
        return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    struct AttentionKernel {
        int head_dim;
        int channels;
        int key_tile;
        int query_tile;
        ggml_status (*launch)(const ggml_ext_execution_context*, ggml_tensor* const*, CUDAStream, bool, int);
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

    static bool supports_attention(const ggml_tensor* dst, bool rdna4) {
        const auto* q      = dst->src[0];
        const auto* k      = dst->src[1];
        const auto* v      = dst->src[2];
        const auto* kernel = select_attention_kernel(q->ne[0]);
        float params[3];
        std::memcpy(params, dst->op_params, sizeof(params));
        return kernel && !dst->src[3] && !dst->src[4] && std::isfinite(params[0]) && params[1] == 0.f && params[2] == 0.f &&
               q->ne[0] == k->ne[0] && ggml_are_same_shape(k, v) &&
               k->ne[2] > 0 && q->ne[2] % k->ne[2] == 0 && q->ne[3] == k->ne[3] && q->ne[2] <= 65535 && q->ne[3] <= 65535 &&
               q->ne[1] >= 512 && k->ne[1] >= 512 && q->ne[1] <= INT_MAX - kernel->query_tile &&
               k->ne[1] <= INT_MAX - kernel->key_tile &&
               attention_layout(q, GGML_TYPE_F32, sizeof(float)) &&
               attention_layout(k, GGML_TYPE_F16, q->ne[0] % 8 == 0 ? 16 : sizeof(_Float16)) &&
               (attention_layout(v, GGML_TYPE_F16, sizeof(_Float16)) ||
                (use_packed_kv(q, k, rdna4) && v->op == GGML_OP_PERMUTE && attention_layout(v, GGML_TYPE_F32, sizeof(float)))) &&
               dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) && !dst->view_src && attention_aligned(dst, 32);
    }

    static bool wmma_attention_supports(ggml_backend_dev_t, const ggml_tensor* dst, void* data) {
        return supports_attention(dst, data != nullptr);
    }

    static std::mutex devices_mutex;
    static std::unordered_set<ggml_backend_dev_t> packed_devices;

    bool attention_v_cast_supported(ggml_backend_dev_t device, const ggml_tensor* attention, ggml_tensor* values) {
        std::lock_guard<std::mutex> lock(devices_mutex);
        if (!packed_devices.count(device) || !ggml_are_same_shape(attention->src[2], values))
            return false;
        auto candidate   = *attention;
        candidate.src[2] = values;
        return supports_attention(&candidate, true);
    }

    static int wmma_attention_match(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void* data) {
        auto* g          = const_cast<ggml_cgraph*>(graph);
        const auto* attn = ggml_graph_node(g, first);
        if (!data || first + 1 >= ggml_graph_n_nodes(g) || !wmma_attention_supports(device, attn, data) ||
            !use_packed_kv(attn->src[0], attn->src[1], true) || (attn->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_graph_use_count(g, attn) != 1)
            return 0;
        const auto* next = ggml_graph_node(g, first + 1);
        if (next->op != GGML_OP_SCALE || next->src[0] != attn || !ggml_is_contiguous(next) ||
            !ggml_are_same_shape(next, attn) || !attention_aligned(next, 32))
            return 0;
        float params[2];
        std::memcpy(params, next->op_params, sizeof(params));
        if (!std::isfinite(params[0]) || params[1] != 0.f)
            return 0;
        if (!*static_cast<bool*>(data) || first + 5 >= ggml_graph_n_nodes(g) || next->ne[3] != 1 || !ggml_is_contiguous(attn))
            return 2;
        auto* view    = ggml_graph_node(g, first + 2);
        auto* reshape = ggml_graph_node(g, first + 3);
        auto* mat     = ggml_graph_node(g, first + 4);
        auto* add     = ggml_graph_node(g, first + 5);
        if (view->op != GGML_OP_VIEW || view->src[0] != next || view->view_offs || !ggml_are_same_shape(next, view) || !ggml_is_contiguous(view) ||
            reshape->op != GGML_OP_RESHAPE || reshape->src[0] != view || reshape->view_offs || reshape->ne[0] != next->ne[0] * next->ne[1] ||
            reshape->ne[1] != next->ne[2] || mat->src[1] != reshape || !wmma::attention_projection_match(mat, add))
            return 2;
        for (int i = 1; i < 5; ++i) {
            auto* node = ggml_graph_node(g, first + i);
            if (ggml_graph_use_count(g, node) != 1 || (node->flags & GGML_TENSOR_FLAG_OUTPUT))
                return 2;
        }
        return 6;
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
        const size_t tile = kernel->key_tile;
        *workspace        = ((size_t(v->ne[1]) + tile - 1) / tile) * tile * kernel->channels *
                            v->ne[2] * v->ne[3] * sizeof(_Float16);
        if (use_packed_kv(nodes[0]->src[0], nodes[0]->src[1], data != nullptr))
            *workspace *= 2;
        if (count == 6) {
            const auto* mat = nodes[4];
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
        return kernel ? kernel->launch(execution, nodes, static_cast<CUDAStream>(context.stream), data != nullptr, count) : GGML_STATUS_FAILED;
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
        const bool rdna4    = hipGetDeviceProperties(&props, info.device) == hipSuccess &&
                              props.warpSize == WAVE_SIZE && std::strncmp(props.gcnArchName, "gfx12", 5) == 0;
        const auto restored = hipSetDevice(previous);
        // The device image uses a trap stub with no LDS when it lacks compatible wave32 WMMA.
        if (status != hipSuccess || restored != hipSuccess || attributes.sharedSizeBytes == 0) {
            return;
        }
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        static bool packed[]      = {false, true};
        if (rdna4) {
            desc.user_data             = &packed[projections];
            const char* disable_fusion = std::getenv("GGML_CUDA_DISABLE_FUSION");
            if (!disable_fusion || !std::atoi(disable_fusion))
                desc.match = wmma_attention_match;
        }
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
            std::lock_guard<std::mutex> lock(devices_mutex);
            packed_devices.insert(device);
        }
    }
}
