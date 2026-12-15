/*
 * Copyright (c) 2024 by SageAttention team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef SD_CORE_CUDA_SAGEATTENTION_ATTN_INT8_CUH
#define SD_CORE_CUDA_SAGEATTENTION_ATTN_INT8_CUH

#include "attn_utils.cuh"
#include "math.cuh"

namespace sageattention {

    enum class Int8MaskMode {
        kNone,
        kKey,
        kFull,
    };

    enum Int8BlockClass : uint8_t {
        kInt8BlockPlain = 0,
        kInt8BlockMixed = 1,
        kInt8BlockSkip  = 2,
    };

    __host__ __device__ constexpr bool int8_attn_double_buffer(uint32_t head_dim) {
        return head_dim <= 128;
    }

    struct Int8AttnParams {
        const int8_t* Q;
        const int8_t* K;
        const int8_t* V;
        float* O;
        const float* Q_scale;
        const float* K_scale;
        const float* V_scale;
        const float* V_mean;
        const half* mask;
        const uint8_t* block_class;
        uint32_t qo_len;
        uint32_t kv_len;
        uint32_t num_kv_groups;
        uint32_t q_scale_stride;
        uint32_t k_scale_stride;
        uint32_t padded_kv;
        uint32_t out_dim;
        uint32_t mask_rows;
        uint32_t mask_planes;
        uint32_t mask_q_blocks;
        uint32_t num_k_tiles;
        float sm_scale;
        const uint32_t* routed_tiles;
        const float* proxy_log_norm;
        const int* output_order;
    };

    // Adapted from qk_int_sv_f8_attn_kernel: Q/K use per-thread INT8 groups as in
    // SageAttention2, while P is quantized to u8 with a fixed 1/255 scale and V to s8 per
    // channel after mean removal, so both products run on INT8 tensor cores.
    // Layouts: Q/K [plane][len][head_dim], V [plane][head_dim][padded_kv] with the FP8
    // token permutation, O [batch][qo_len][heads][out_dim] keeping the first out_dim of the
    // zero-padded head_dim channels, mask [plane][rows][kv_len].
    template <uint32_t CTA_Q, uint32_t WARP_Q, uint32_t head_dim, Int8MaskMode mask_mode, bool ROUTED = false>
    __global__ void __launch_bounds__(CTA_Q / WARP_Q * 32) qk_int8_sv_int8_attn_kernel(const Int8AttnParams p) {
        // Keep unsupported device passes from parsing architecture-specific intrinsics.
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
        static_assert(head_dim == 64 || head_dim == 128 || head_dim == 256, "head_dim must be 64, 128 or 256");
        static_assert(WARP_Q % 16 == 0 && CTA_Q % WARP_Q == 0, "invalid query tiling");
        static_assert(!ROUTED || mask_mode == Int8MaskMode::kNone);

        constexpr uint32_t CTA_K              = 64;
        constexpr uint32_t num_warps          = CTA_Q / WARP_Q;
        constexpr uint32_t num_tiles_q        = WARP_Q / 16;
        constexpr uint32_t num_tiles_k        = CTA_K / 16;
        constexpr uint32_t num_tiles_qk_inner = head_dim / 32;
        constexpr uint32_t num_tiles_v        = head_dim / 16;

        constexpr uint32_t QK_SMEM_STRIDE = head_dim;
        constexpr uint32_t V_SMEM_STRIDE  = CTA_K;

        // Double-buffered K/V need one barrier per tile instead of four. Head dimension 256
        // keeps a single buffer so two CTAs still fit in shared memory.
        constexpr bool double_buffer = int8_attn_double_buffer(head_dim);
        constexpr uint32_t stages    = double_buffer ? 2 : 1;
        constexpr uint32_t K_stage   = CTA_K * QK_SMEM_STRIDE / 16;
        constexpr uint32_t V_stage   = head_dim * V_SMEM_STRIDE / 16;

        constexpr SwizzleMode swizzle_mode_QK = QK_SMEM_STRIDE == 64 ? SwizzleMode::k64B : SwizzleMode::k128B;
        constexpr SwizzleMode swizzle_mode_V  = SwizzleMode::k64B;

        constexpr uint32_t lanes_QK = QK_SMEM_STRIDE == 64 ? 4 : 8;
        constexpr uint32_t lines_QK = WARP_SIZE / lanes_QK;
        constexpr uint32_t lanes_V  = 4;
        constexpr uint32_t lines_V  = 8;

        constexpr uint32_t QK_smem_iters_row = QK_SMEM_STRIDE / (lanes_QK * 16);
        constexpr uint32_t Q_smem_iters_col  = CTA_Q / (num_warps * lines_QK);
        constexpr uint32_t K_smem_iters_col  = CTA_K / (num_warps * lines_QK);
        constexpr uint32_t V_smem_iters_row  = V_SMEM_STRIDE / (lanes_V * 16);
        constexpr uint32_t V_smem_iters_col  = head_dim / (num_warps * lines_V);
        static_assert(Q_smem_iters_col > 0 && K_smem_iters_col > 0 && V_smem_iters_col > 0);

        extern __shared__ uint4 int8_attn_smem[];
        int8_t* smem = reinterpret_cast<int8_t*>(int8_attn_smem);

        const uint32_t lane_id  = get_lane_id();
        const uint32_t warp_id  = get_warp_id();
        const uint32_t bx       = blockIdx.x;
        const uint32_t head_id  = blockIdx.y;
        const uint32_t batch_id = blockIdx.z;
        const uint32_t heads    = gridDim.y;
        const uint32_t kv_heads = heads / p.num_kv_groups;
        const uint32_t q_plane  = batch_id * heads + head_id;
        const uint32_t kv_plane = batch_id * kv_heads + head_id / p.num_kv_groups;
        const uint32_t warp_row = warp_id * WARP_Q;

        smem_t<swizzle_mode_QK, QK_SMEM_STRIDE / 16> smem_Q(smem);
        smem_t<swizzle_mode_QK, QK_SMEM_STRIDE / 16> smem_K(smem + CTA_Q * QK_SMEM_STRIDE);
        smem_t<swizzle_mode_V, V_SMEM_STRIDE / 16> smem_V(smem + (CTA_Q + stages * CTA_K) * QK_SMEM_STRIDE);

        int8_t* Q_lane_base_ptr = const_cast<int8_t*>(p.Q) + size_t(q_plane) * p.qo_len * head_dim + (bx * CTA_Q + CTA_Q / num_warps * warp_id + lane_id / lanes_QK) * head_dim + (lane_id % lanes_QK) * 16;
        int8_t* K_lane_base_ptr = const_cast<int8_t*>(p.K) + size_t(kv_plane) * p.kv_len * head_dim + (CTA_K / num_warps * warp_id + lane_id / lanes_QK) * head_dim + (lane_id % lanes_QK) * 16;
        int8_t* V_lane_base_ptr = const_cast<int8_t*>(p.V) + size_t(kv_plane) * head_dim * p.padded_kv + (head_dim / num_warps * warp_id + lane_id / lanes_V) * p.padded_kv + (lane_id % lanes_V) * 16;

        uint32_t Q_smem_offset_load = smem_Q.get_permuted_offset(warp_id * lines_QK * Q_smem_iters_col + lane_id / lanes_QK, lane_id % lanes_QK);
        uint32_t K_smem_offset_load = smem_K.get_permuted_offset(warp_id * lines_QK * K_smem_iters_col + lane_id / lanes_QK, lane_id % lanes_QK);
        uint32_t V_smem_offset_load = smem_V.get_permuted_offset(warp_id * lines_V * V_smem_iters_col + lane_id / lanes_V, lane_id % lanes_V);
        uint32_t Q_smem_offset_mma  = smem_Q.get_permuted_offset(warp_row + lane_id % 16, lane_id / 16);
        uint32_t K_smem_offset_mma  = smem_K.get_permuted_offset(lane_id % 8 + (lane_id / 16) * 8, (lane_id / 8) % 2);

        const uint32_t Q_load_idx_lane_base           = bx * CTA_Q + CTA_Q / num_warps * warp_id + lane_id / lanes_QK;
        const uint32_t K_load_idx_lane_base           = CTA_K / num_warps * warp_id + lane_id / lanes_QK;
        [[maybe_unused]] const uint32_t row_lane_base = bx * CTA_Q + warp_row + lane_id / 4;

        const float q_scale  = p.Q_scale[size_t(q_plane) * p.q_scale_stride + (bx * CTA_Q + warp_row) / 32 * 8 + lane_id / 4];
        const float* K_scale = p.K_scale + size_t(kv_plane) * p.k_scale_stride + lane_id % 4;
        const float sm_scale = p.sm_scale * math::log2e;

        [[maybe_unused]] const half* mask_base      = nullptr;
        [[maybe_unused]] const uint8_t* block_class = nullptr;
        if constexpr (mask_mode != Int8MaskMode::kNone) {
            const uint32_t plane = q_plane % p.mask_planes;
            mask_base            = p.mask + size_t(plane) * p.mask_rows * p.kv_len;
            block_class          = p.block_class + (size_t(plane) * p.mask_q_blocks + (mask_mode == Int8MaskMode::kKey ? 0 : bx)) * p.num_k_tiles;
        }
        uint32_t num_tiles                     = SAGE_DIV_CEIL(p.kv_len, CTA_K);
        [[maybe_unused]] const uint32_t* route = nullptr;
        if constexpr (ROUTED) {
            route = p.routed_tiles + (size_t(q_plane) * gridDim.x + bx) * SAGE_DIV_CEIL(num_tiles, 32u);
        }
        if constexpr (mask_mode != Int8MaskMode::kNone) {
            // Padding masks usually end in fully masked keys; stop before them.
            while (num_tiles > 0 && block_class[num_tiles - 1] == kInt8BlockSkip)
                --num_tiles;
        }
        auto next_tile = [&](uint32_t tile) {
            if constexpr (ROUTED) {
                while (tile < num_tiles) {
                    const uint32_t bits = route[tile / 32] & (0xffffffffu << (tile % 32));
                    if (bits != 0)
                        return (tile / 32) * 32 + __ffs(bits) - 1;
                    tile = (tile / 32 + 1) * 32;
                }
                return num_tiles;
            }
            if constexpr (mask_mode != Int8MaskMode::kNone) {
                while (tile < num_tiles && block_class[tile] == kInt8BlockSkip)
                    ++tile;
            }
            return tile;
        };
        auto load_K = [&](uint32_t tile, uint32_t stage) {
            int8_t* ptr     = K_lane_base_ptr + size_t(tile) * CTA_K * head_dim;
            uint32_t offset = K_smem_offset_load + stage * K_stage;
            load_global_to_share<lanes_QK, lines_QK, QK_smem_iters_row, K_smem_iters_col, swizzle_mode_QK, QK_SMEM_STRIDE / 16, CTA_K>(
                &ptr, offset, head_dim, smem_K, tile * CTA_K + K_load_idx_lane_base, p.kv_len);
        };
        auto load_V = [&](uint32_t tile, uint32_t stage) {
            int8_t* ptr     = V_lane_base_ptr + tile * CTA_K;
            uint32_t offset = V_smem_offset_load + stage * V_stage;
            load_fp8_V_global_to_share<lanes_V, lines_V, V_smem_iters_row, V_smem_iters_col, swizzle_mode_V, V_SMEM_STRIDE / 16, CTA_K>(
                &ptr, offset, p.padded_kv, smem_V);
        };

        int32_t RO[num_tiles_q][num_tiles_v][8];
        float m[num_tiles_q][2];
        float d[num_tiles_q][2];
        float cap[num_tiles_q][2];
#pragma unroll
        for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
#pragma unroll
            for (uint32_t fv = 0; fv < num_tiles_v; fv++) {
#pragma unroll
                for (uint32_t k = 0; k < 8; k++) {
                    RO[fq][fv][k] = 0;
                }
            }
#pragma unroll
            for (uint32_t k = 0; k < 2; k++) {
                m[fq][k]   = -5000000.0f;
                d[fq][k]   = 0.0f;
                cap[fq][k] = 0.0f;
            }
        }

        uint32_t tile = next_tile(0);
        {
            int8_t* ptr = Q_lane_base_ptr;
            load_global_to_share<lanes_QK, lines_QK, QK_smem_iters_row, Q_smem_iters_col, swizzle_mode_QK, QK_SMEM_STRIDE / 16, CTA_Q>(
                &ptr, Q_smem_offset_load, head_dim, smem_Q, Q_load_idx_lane_base, p.qo_len);
        }
        cp_async::commit_group();
        if (tile < num_tiles)
            load_K(tile, 0);
        cp_async::commit_group();
        if (tile < num_tiles)
            load_V(tile, 0);
        cp_async::commit_group();

        uint32_t stage = 0;
        while (tile < num_tiles) {
            const uint32_t next = next_tile(tile + 1);

            if constexpr (double_buffer) {
                // The barrier also ends every warp's use of the other stage.
                cp_async::wait_group<0>();
                __syncthreads();
                if (next < num_tiles) {
                    load_K(next, stage ^ 1);
                    load_V(next, stage ^ 1);
                }
                cp_async::commit_group();
            } else {
                cp_async::wait_group<1>();
                __syncthreads();
            }

            int32_t RS[num_tiles_q][num_tiles_k][8];
            uint32_t K_offset = K_smem_offset_mma + stage * K_stage;
            compute_int8_qk_x8<num_tiles_q, num_tiles_k, num_tiles_qk_inner, swizzle_mode_QK, QK_SMEM_STRIDE / 16>(
                smem_Q, smem_K, RS, Q_smem_offset_mma, K_offset);

            // Unmasked tiles keep raw QK sums; update_mdo_int8 applies the dequantization scale.
            float dequant = q_scale * K_scale[tile * 4] * sm_scale;
            float RS_f32[num_tiles_q][num_tiles_k][8];
#pragma unroll
            for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
#pragma unroll
                for (uint32_t fk = 0; fk < num_tiles_k; fk++) {
#pragma unroll
                    for (uint32_t k = 0; k < 8; k++) {
                        RS_f32[fq][fk][k] = __int2float_rn(RS[fq][fk][k]);
                    }
                }
            }

            const uint32_t col_base = tile * CTA_K + 2 * (lane_id % 4);
            bool masked             = (tile + 1) * CTA_K > p.kv_len;
            if constexpr (mask_mode != Int8MaskMode::kNone) {
                masked = masked || block_class[tile] == kInt8BlockMixed;
            }
            if (masked) {
#pragma unroll
                for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
#pragma unroll
                    for (uint32_t fk = 0; fk < num_tiles_k; fk++) {
#pragma unroll
                        for (uint32_t k = 0; k < 8; k++) {
                            RS_f32[fq][fk][k] *= dequant;
                        }
                    }
                }
                dequant = 1.0f;
                if constexpr (mask_mode != Int8MaskMode::kNone) {
                    if (block_class[tile] == kInt8BlockMixed) {
                        apply_additive_mask<num_tiles_q, num_tiles_k, mask_mode == Int8MaskMode::kKey>(
                            RS_f32, mask_base, row_lane_base, p.mask_rows, col_base, p.kv_len);
                    }
                }
#pragma unroll
                for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
#pragma unroll
                    for (uint32_t fk = 0; fk < num_tiles_k; fk++) {
#pragma unroll
                        for (uint32_t k = 0; k < 8; k++) {
                            if (col_base + fk * 16 + 8 * (k / 4) + k % 2 >= p.kv_len)
                                RS_f32[fq][fk][k] = -INFINITY;
                        }
                    }
                }
            }

            update_mdo_int8<num_tiles_q, num_tiles_k, num_tiles_v>(RS_f32, RO, m, d, cap, dequant);

            uint32_t RS_u8[num_tiles_q][num_tiles_k / 2][4];
            RS_32_to_u8<num_tiles_q, num_tiles_k>(RS_f32, RS_u8, d);

            if constexpr (!double_buffer) {
                __syncthreads();
                if (next < num_tiles)
                    load_K(next, 0);
                cp_async::commit_group();

                cp_async::wait_group<1>();
                __syncthreads();
            }

            compute_u8_sv<num_tiles_q, num_tiles_k, num_tiles_v, swizzle_mode_V, V_SMEM_STRIDE / 16>(smem_V, RS_u8, RO, stage * V_stage);

            if constexpr (!double_buffer) {
                __syncthreads();
                if (next < num_tiles)
                    load_V(next, 0);
                cp_async::commit_group();
            } else {
                stage ^= 1;
            }

            tile = next;
        }
        cp_async::wait_group<0>();
        __syncthreads();

        // Rows without any unmasked key keep d == 0 and are written as zeros.
        float d_rcp[num_tiles_q][2];
        float mean_weight[num_tiles_q][2];
        [[maybe_unused]] float exact_weight[num_tiles_q][2];
#pragma unroll
        for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
#pragma unroll
            for (uint32_t k = 0; k < 2; k++) {
                float sum = d[fq][k];
                sum += __shfl_xor_sync(0xffffffff, sum, 0x1);
                sum += __shfl_xor_sync(0xffffffff, sum, 0x2);
                d_rcp[fq][k]       = sum > 0.0f ? math::ptx_rcp(sum) : 0.0f;
                mean_weight[fq][k] = sum > 0.0f ? 1.0f : 0.0f;
                if constexpr (ROUTED) {
                    const uint32_t row  = row_lane_base + fq * 16 + k * 8;
                    exact_weight[fq][k] = 0.0f;
                    if (row < p.qo_len && sum > 0.0f) {
                        // d measures probability mass in units of 1/255. The proxy log
                        // normalizer already uses the same K-centering offset as m.
                        const float proxy   = p.proxy_log_norm[size_t(q_plane) * p.qo_len + row];
                        const float delta   = m[fq][k] + log2f(sum * (1.0f / 255.0f)) - proxy;
                        const float ratio   = math::ptx_exp2(-fabsf(delta));
                        exact_weight[fq][k] = (delta >= 0.0f ? 1.0f : ratio) / (1.0f + ratio);
                    }
                }
            }
        }

        float RO_f32[num_tiles_q][num_tiles_v][8];
        const float* V_scale_base_ptr = p.V_scale + size_t(kv_plane) * head_dim + (lane_id % 4) * 2;
        const float* V_mean_base_ptr  = p.V_mean + size_t(kv_plane) * head_dim + (lane_id % 4) * 2;
#pragma unroll
        for (uint32_t fv = 0; fv < num_tiles_v; fv++) {
            float v_scale[4], v_mean[4];
            ((float2*)v_scale)[0] = *((const float2*)(V_scale_base_ptr + fv * 16));
            ((float2*)v_scale)[1] = *((const float2*)(V_scale_base_ptr + fv * 16 + 8));
            ((float2*)v_mean)[0]  = *((const float2*)(V_mean_base_ptr + fv * 16));
            ((float2*)v_mean)[1]  = *((const float2*)(V_mean_base_ptr + fv * 16 + 8));
#pragma unroll
            for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
#pragma unroll
                for (uint32_t k = 0; k < 8; k++) {
                    const uint32_t channel = (k / 4) * 2 + k % 2;
                    const uint32_t row     = (k % 4) / 2;
                    RO_f32[fq][fv][k]      = __int2float_rn(RO[fq][fv][k]) * d_rcp[fq][row] * v_scale[channel] + v_mean[channel] * mean_weight[fq][row];
                }
            }
        }

        // Each quad writes 32 contiguous bytes per row and column block, so FP32 output is
        // stored straight from registers without a separate conversion pass.
        const uint32_t out_dim      = p.out_dim;
        const uint32_t stride_seq_o = heads * out_dim;
        float* O_base               = p.O + size_t(batch_id) * p.qo_len * stride_seq_o + head_id * out_dim + (lane_id % 4) * 2;
#pragma unroll
        for (uint32_t fq = 0; fq < num_tiles_q; fq++) {
#pragma unroll
            for (uint32_t h = 0; h < 2; h++) {
                const uint32_t row = bx * CTA_Q + warp_row + fq * 16 + h * 8 + lane_id / 4;
                if (row < p.qo_len) {
                    float* O_row = O_base + size_t(row) * stride_seq_o;
                    if constexpr (ROUTED) {
                        if (p.output_order) {
                            const auto original_row = p.output_order[size_t(q_plane) * p.qo_len + row];
                            O_row                   = O_base + size_t(original_row) * stride_seq_o;
                        }
                        const float w = exact_weight[fq][h];
#pragma unroll
                        for (uint32_t fv = 0; fv < num_tiles_v; fv++) {
#pragma unroll
                            for (uint32_t k = 0; k < 4; k++) {
                                const uint32_t c = fv * 16 + k / 2 * 8 + k % 2;
                                O_row[c]         = (1.0f - w) * O_row[c] + w * RO_f32[fq][fv][k / 2 * 4 + h * 2 + k % 2];
                            }
                        }
                    } else if (out_dim == head_dim) {
#pragma unroll
                        for (uint32_t fv = 0; fv < num_tiles_v; fv++) {
                            *reinterpret_cast<float2*>(O_row + fv * 16)     = ((float2*)RO_f32[fq][fv])[h];
                            *reinterpret_cast<float2*>(O_row + fv * 16 + 8) = ((float2*)RO_f32[fq][fv])[h + 2];
                        }
                    } else {
                        // Rows of an odd or padded head dimension are not 8-byte aligned.
                        const uint32_t column = (lane_id % 4) * 2;
#pragma unroll
                        for (uint32_t fv = 0; fv < num_tiles_v; fv++) {
#pragma unroll
                            for (uint32_t k = 0; k < 4; k++) {
                                const uint32_t c = fv * 16 + k / 2 * 8 + k % 2;
                                if (column + c < out_dim)
                                    O_row[c] = RO_f32[fq][fv][k / 2 * 4 + h * 2 + k % 2];
                            }
                        }
                    }
                }
            }
        }
#else
        RUNTIME_ASSERT("INT8 attention requires SM75 or newer");
#endif
    }

    template <uint32_t CTA_Q, uint32_t head_dim>
    constexpr size_t int8_attn_smem_bytes() {
        constexpr size_t stages = int8_attn_double_buffer(head_dim) ? 2 : 1;
        return (CTA_Q + stages * 64) * head_dim + stages * head_dim * 64;
    }

}  // namespace sageattention

#endif
