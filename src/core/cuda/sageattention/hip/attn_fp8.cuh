#ifndef __SD_CORE_CUDA_SAGEATTENTION_HIP_ATTN_FP8_CUH__
#define __SD_CORE_CUDA_SAGEATTENTION_HIP_ATTN_FP8_CUH__

#include "wmma.cuh"

namespace sd_hip::sage {
    static __device__ __forceinline__ Bytes pack_fp8(Float8 x) {
#ifdef SD_HIP_SAGE_FP8
        Bytes result;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int lo = __builtin_amdgcn_cvt_pk_fp8_f32(x[4 * i], x[4 * i + 1], 0, false);
            result[i]    = __builtin_amdgcn_cvt_pk_fp8_f32(x[4 * i + 2], x[4 * i + 3], lo, true);
        }
        return result;
#else
        __builtin_trap();
#endif
    }

    static __device__ __forceinline__ Float8 mul_fp8(Bytes v, Bytes p, Float8 acc) {
#ifdef SD_HIP_SAGE_FP8
        return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(v, p, acc);
#else
        __builtin_trap();
#endif
    }
}

#endif
