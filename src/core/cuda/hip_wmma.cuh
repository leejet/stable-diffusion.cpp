#pragma once
#include <climits>
#include "hip_wmma_layout.cuh"

namespace sd_hip {
    namespace wmma {
        template <bool convert, bool fp16 = false>
        static __global__ void pack(const void* src, Block* dst, int m, int k) {
#if __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12)
            __shared__ Block tile[32][9];
            const int t   = threadIdx.x;
            const int r   = blockIdx.y * 32;
            const int col = blockIdx.x * 64;
            const int row = r + t / 8;
            Block value   = {};
            if (row < m) {
                const auto at = row * (k / 8) + col / 8 + t % 8;
                if constexpr (convert) {
                    Acc input = static_cast<const Acc*>(src)[at];
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        value[i] = encode<fp16>(input[i]);
                } else {
                    value = static_cast<const Block*>(src)[at];
                }
            }
            tile[t / 8][t % 8] = value;
            __syncthreads();
            const int rr                        = t % 16 + t / 32 % 2 * 16;
            const int cc                        = t / 64 * 2 + t / 16 % 2;
            dst[panel(r + rr, col + cc * 8, k)] = tile[rr][cc];
#elif defined(__HIP_DEVICE_COMPILE__)
            __builtin_trap();
#endif
        }

        // Paired projections consume two fragments from each half of the weight matrix.
        template <bool fp16, bool barrier, bool glu = false>
        static __device__ __forceinline__ void product(const Block* a, const Block* b, int k, int pos, Acc (&sums)[4][4], int pitch = 0) {
#if __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12)
            using Half = _Float16 __attribute__((ext_vector_type(8)));
            Block next_a[4], next_b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                next_a[i] = a[pos * 128 + i * 32];
                next_b[i] = b[pos * 128 + (glu && i >= 2 ? pitch + (i - 2) * 32 : i * 32)];
            }
#pragma nounroll
            for (int it = 0; it < k / 16; it += 4) {
                const int next = pos + 4 < k / 16 ? pos + 4 : 0;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    __builtin_amdgcn_sched_barrier(0);
                    Block u[4], v[4];
                    const int p = q == 3 ? next : pos + q + 1;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        u[i]      = next_a[i];
                        v[i]      = next_b[i];
                        next_a[i] = a[p * 128 + i * 32];
                        next_b[i] = b[p * 128 + (glu && i >= 2 ? pitch + (i - 2) * 32 : i * 32)];
                    }
                    // Issue the next panel's loads before consuming the current fragments.
                    if constexpr (barrier)
                        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if constexpr (fp16)
                                sums[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(Half, v[j]), __builtin_bit_cast(Half, u[i]), sums[i][j]);
                            else
                                sums[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(v[j], u[i], sums[i][j]);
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

        static bool dense(const ggml_tensor* t, ggml_type type, size_t alignment) {
            return t && t->type == type && ggml_is_matrix(t) && ggml_is_contiguous(t) &&
                   ggml_nelements(t) <= INT_MAX && aligned(t, alignment);
        }

        static bool weight_type(ggml_type type) {
            return type == GGML_TYPE_F16 || type == GGML_TYPE_BF16;
        }

        static bool projection(const ggml_tensor* mat) {
            return mat->op == GGML_OP_MUL_MAT && !mat->view_src && !mat->src[2] &&
                   ggml_prec_get_acc(mat) == GGML_PREC_UNDEFINED && ggml_prec_get_src(mat, 1) == GGML_PREC_UNDEFINED &&
                   weight_type(mat->src[0]->type) && dense(mat->src[0], mat->src[0]->type, 16) &&
                   dense(mat->src[1], GGML_TYPE_F32, 32) && dense(mat, GGML_TYPE_F32, 32);
        }

        static bool swiglu(const ggml_tensor* gate, const ggml_tensor* input) {
            return gate->op == GGML_OP_GLU && gate->src[0] == input && !gate->view_src && !gate->src[1] &&
                   !gate->op_params[1] && ggml_get_glu_op(gate) == GGML_GLU_OP_SWIGLU && gate->ne[0] * 2 == input->ne[0];
        }

        static bool pack_weights(CUDAStream stream, const ggml_tensor* mat, Block* dst) {
            const dim3 grid(mat->src[0]->ne[0] / 64, mat->ne[0] / 32);
            pack<false><<<grid, 256, 0, stream>>>(mat->src[0]->data, dst, mat->ne[0], mat->src[0]->ne[0]);
            return cuda_last_error() == cuda_success;
        }

        template <bool fp16>
        static void pack_input(CUDAStream stream, const ggml_tensor* input, Block* dst) {
            const int m = input->ne[1], k = input->ne[0];
            pack<true, fp16><<<dim3(k / 64, (m + 63) / 64 * 2), 256, 0, stream>>>(input->data, dst, m, k);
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
            for (int t = 0; t < 8; ++t)
                value[t] = __fadd_rn(__fmul_rn(value[t], scale[t]), skip[t]);
            return value;
        }
    }
}
