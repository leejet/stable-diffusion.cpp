#pragma once
#include <climits>
#include "hip_wmma_layout.cuh"

namespace sd_hip {
    namespace wmma {
        constexpr int pack_rows     = 2 * fragment;
        constexpr int pack_depth    = 64;
        constexpr int pack_blocks   = pack_depth / block_elements;
        constexpr int pack_threads  = pack_rows * pack_blocks;
        constexpr int depth_steps   = pack_depth / fragment;
        constexpr int stagger_depth = 128;
        constexpr int stagger_steps = stagger_depth / fragment;
        static_assert(pack_depth % fragment == 0 && panel_rows % pack_rows == 0);
        static_assert(stagger_depth % pack_depth == 0 && fragments % 2 == 0);

#if __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12) && __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12)
#define SD_HIP_WMMA_16
        constexpr int operand_lanes = wave32::lanes;
#elif __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32) && __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32)
#define SD_HIP_WMMA_16
#define SD_HIP_WMMA_16_REPLICATE
        constexpr int operand_lanes = fragment;
#endif

        template <bool convert, bool fp16 = false>
        static __global__ void pack(const void* src, Block* dst, int m, int k) {
#ifdef SD_HIP_WMMA_16
            __shared__ Block tile[pack_rows][pack_blocks + 1];
            const int t   = threadIdx.x;
            const int r   = blockIdx.y * pack_rows;
            const int col = blockIdx.x * pack_depth;
            const int row = r + t / pack_blocks;
            Block value   = {};
            if (row < m) {
                const auto at = row * (k / block_elements) + col / block_elements + t % pack_blocks;
                if constexpr (convert) {
                    Acc input = static_cast<const Acc*>(src)[at];
#pragma unroll
                    for (int i = 0; i < block_elements; ++i)
                        value[i] = encode<fp16>(input[i]);
                } else {
                    value = static_cast<const Block*>(src)[at];
                }
            }
            tile[t / pack_blocks][t % pack_blocks] = value;
            __syncthreads();
            const int rr = t % fragment + t / blocks_per_fragment % (pack_rows / fragment) * fragment;
            const int cc = t / (pack_rows * blocks_per_row) * blocks_per_row + t / fragment % blocks_per_row;
            // Interleave weight rows so gfx11's even/odd accumulators each hold eight consecutive columns.
            const int src_row                                = !convert && operand_lanes == fragment ? wave32::half_wave_index(rr) : rr;
            dst[panel(r + rr, col + cc * block_elements, k)] = tile[src_row][cc];
#elif defined(__HIP_DEVICE_COMPILE__)
            __builtin_trap();
#endif
        }

#ifdef SD_HIP_WMMA_16_REPLICATE
        using Operand = short __attribute__((ext_vector_type(fragment)));

        static __device__ __forceinline__ Operand load_operand(const Block* p) {
            return __builtin_shufflevector(p[0], p[fragment], 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        }
#elif defined(SD_HIP_WMMA_16)
        using Operand = Block;

        static __device__ __forceinline__ Operand load_operand(const Block* p) {
            return *p;
        }
#endif

        template <bool fp16>
        static __device__ __forceinline__ Acc projection_result(Acc value) {
#ifdef SD_HIP_WMMA_16_REPLICATE
            // ggml's gfx11 GEMM widens the low-precision output before applying the epilogue.
#pragma unroll
            for (int i = 0; i < block_elements; ++i) {
                if constexpr (fp16)
                    value[i] = static_cast<_Float16>(value[i]);
                else
                    value[i] = __bfloat162float(__float2bfloat16(value[i]));
            }
#endif
            return value;
        }

        // Paired projections consume two fragments from each half of the weight matrix.
        template <bool fp16, bool barrier, bool glu = false>
        static __device__ __forceinline__ void product(const Block* a, const Block* b, int k, int pos, Acc (&sums)[fragments][fragments], int pitch = 0) {
#ifdef SD_HIP_WMMA_16
            using Half = _Float16 __attribute__((ext_vector_type(sizeof(Operand) / sizeof(short))));
            // Double buffering the full gfx11 fragments would spill the accumulator tile.
            constexpr bool prefetch = operand_lanes == wave32::lanes;
            const auto load_panel   = [&](int p, Operand(&u)[fragments], Operand(&v)[fragments]) {
#pragma unroll
                for (int i = 0; i < fragments; ++i) {
                    u[i] = load_operand(a + p * blocks_per_panel + i * blocks_per_fragment);
                    v[i] = load_operand(b + p * blocks_per_panel + (glu && i >= fragments / 2 ? pitch + (i - fragments / 2) * blocks_per_fragment : i * blocks_per_fragment));
                }
            };
            Operand next_a[fragments], next_b[fragments];
            if constexpr (prefetch)
                load_panel(pos, next_a, next_b);
#pragma nounroll
            for (int it = 0; it < k / fragment; it += depth_steps) {
                const int next = pos + depth_steps < k / fragment ? pos + depth_steps : 0;
#pragma unroll
                for (int q = 0; q < depth_steps; ++q) {
                    __builtin_amdgcn_sched_barrier(0);
                    Operand u[fragments], v[fragments];
                    if constexpr (prefetch) {
#pragma unroll
                        for (int i = 0; i < fragments; ++i) {
                            u[i] = next_a[i];
                            v[i] = next_b[i];
                        }
                        load_panel(q + 1 == depth_steps ? next : pos + q + 1, next_a, next_b);
                    } else {
                        load_panel(pos + q, u, v);
                    }
                    // Issue the next panel's loads before consuming the current fragments.
                    if constexpr (barrier && prefetch)
                        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                    for (int i = 0; i < fragments; ++i) {
#pragma unroll
                        for (int j = 0; j < fragments; ++j) {
#ifdef SD_HIP_WMMA_16_REPLICATE
                            if constexpr (fp16)
                                sums[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(Half, v[j]), __builtin_bit_cast(Half, u[i]), sums[i][j]);
                            else
                                sums[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(v[j], u[i], sums[i][j]);
#else
                            if constexpr (fp16)
                                sums[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(Half, v[j]), __builtin_bit_cast(Half, u[i]), sums[i][j]);
                            else
                                sums[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(v[j], u[i], sums[i][j]);
#endif
                        }
                    }
                }
                pos = next;
            }
#endif
        }

        static bool aligned(const ggml_tensor* t, size_t alignment) {
            size_t offset = 0;
            while (!t->data && t->view_src) {
                offset += t->view_offs;
                t = t->view_src;
            }
            return (reinterpret_cast<uintptr_t>(t->data) + offset) % alignment == 0;
        }

        static bool dense(const ggml_tensor* t, ggml_type type, size_t alignment, bool batched = false) {
            return t && t->type == type && (batched || ggml_is_matrix(t)) && ggml_is_contiguous(t) &&
                   ggml_nelements(t) <= INT_MAX && aligned(t, alignment);
        }

        static bool weight_type(ggml_type type) {
            return type == GGML_TYPE_F16 || type == GGML_TYPE_BF16;
        }

        static bool projection(const ggml_tensor* mat, bool batched = false, bool allow_f32 = false) {
            return mat->op == GGML_OP_MUL_MAT && !mat->view_src && !mat->src[2] &&
                   (ggml_prec_get_acc(mat) == GGML_PREC_UNDEFINED || (allow_f32 && ggml_prec_get_acc(mat) == GGML_PREC_F32)) &&
                   ggml_prec_get_src(mat, 1) == GGML_PREC_UNDEFINED &&
                   weight_type(mat->src[0]->type) && dense(mat->src[0], mat->src[0]->type, sizeof(Block)) &&
                   dense(mat->src[1], GGML_TYPE_F32, sizeof(Acc), batched) && dense(mat, GGML_TYPE_F32, sizeof(Acc), batched);
        }

        static bool swiglu(const ggml_tensor* gate, const ggml_tensor* input) {
            return gate->op == GGML_OP_GLU && gate->src[0] == input && !gate->view_src && !gate->src[1] &&
                   !gate->op_params[1] && ggml_get_glu_op(gate) == GGML_GLU_OP_SWIGLU && gate->ne[0] * 2 == input->ne[0];
        }

        static bool pack_weights(CUDAStream stream, const ggml_tensor* mat, Block* dst) {
            const dim3 grid(mat->src[0]->ne[0] / pack_depth, mat->ne[0] / pack_rows);
            pack<false><<<grid, pack_threads, 0, stream>>>(mat->src[0]->data, dst, mat->ne[0], mat->src[0]->ne[0]);
            return cuda_last_error() == cuda_success;
        }

        template <bool fp16>
        static void pack_input(CUDAStream stream, const ggml_tensor* input, Block* dst) {
            const int m = int(ggml_nrows(input)), k = input->ne[0];
            pack<true, fp16><<<dim3(k / pack_depth, (m + panel_rows - 1) / panel_rows * (panel_rows / pack_rows)), pack_threads, 0, stream>>>(input->data, dst, m, k);
        }

        template <bool fp16, bool bias = false>
        static __device__ __forceinline__ short gated(float gate, float up) {
            // Match the fast SiLU in the existing biased FP16 kernel.
            if constexpr (bias && fp16)
                return encode<fp16>(__fmul_rn(gate, up) * __builtin_amdgcn_rcpf(1.f + __expf(-gate)));
            // Round the product to FP32 before the final narrowing conversion.
            float value = (gate / (1.f + expf(-gate))) * up;
            asm("" : "+v"(value));
            return encode<fp16>(value);
        }

        static __device__ __forceinline__ Acc add_residual(Acc value, Acc scale, Acc skip) {
#pragma unroll
            for (int t = 0; t < block_elements; ++t)
                value[t] = __fadd_rn(__fmul_rn(value[t], scale[t]), skip[t]);
            return value;
        }
    }
}
