#ifndef __SD_CORE_CUDA_SAGEATTENTION_HIP_WMMA_CUH__
#define __SD_CORE_CUDA_SAGEATTENTION_HIP_WMMA_CUH__

#include <hip/hip_runtime.h>

#if (defined(__gfx1200__) || defined(__gfx1201__)) && __has_builtin(__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12) && __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12)
#define SD_HIP_SAGE_RDNA4
#if __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12) && __has_builtin(__builtin_amdgcn_cvt_pk_fp8_f32)
#define SD_HIP_SAGE_FP8
#endif
#elif __has_builtin(__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32) && __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32)
#define SD_HIP_SAGE_RDNA3
#endif

namespace sd_hip::sage {
    enum class Kernel {
        FP16,
        FP8,
        INT8,
    };

    using Float8 = float __attribute__((ext_vector_type(8)));
    using Int8   = int __attribute__((ext_vector_type(8)));

    // RDNA3 repeats the entire input in both half-waves and distributes even/odd
    // accumulator rows. RDNA4 splits both operands and results into contiguous halves.
#ifdef SD_HIP_SAGE_RDNA3
    static constexpr bool replicate = true;
#else
    static constexpr bool replicate = false;
#endif
    static constexpr int elements = replicate ? 16 : 8;
    using Bytes                   = int __attribute__((ext_vector_type(elements / 4)));
    using Halves                  = _Float16 __attribute__((ext_vector_type(elements)));

    template <bool Signed>
    static __device__ __forceinline__ Int8 mul_i8(Bytes a, Bytes b, Int8 acc) {
#if defined(SD_HIP_SAGE_RDNA4)
        return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, Signed, b, acc, false);
#elif defined(SD_HIP_SAGE_RDNA3)
        return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, Signed, b, acc, false);
#else
        __builtin_trap();
#endif
    }

    static __device__ __forceinline__ int acc_index(int i) {
        const int group = (threadIdx.x / 16) % 2;
        return replicate ? 2 * i + group : 8 * group + i;
    }

    template <typename T>
    static __device__ __forceinline__ T pack_probabilities(Float8 p) {
        T result;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if constexpr (replicate) {
                const float peer  = __shfl_xor(p[i], 16, 32);
                result[2 * i]     = threadIdx.x & 16 ? peer : p[i];
                result[2 * i + 1] = threadIdx.x & 16 ? p[i] : peer;
            } else {
                result[i] = p[i];
            }
        }
        return result;
    }
}

#endif
