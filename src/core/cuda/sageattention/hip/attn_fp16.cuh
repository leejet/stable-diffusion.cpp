#ifndef __SD_CORE_CUDA_SAGEATTENTION_HIP_ATTN_FP16_CUH__
#define __SD_CORE_CUDA_SAGEATTENTION_HIP_ATTN_FP16_CUH__

#include "wmma.cuh"

namespace sd_hip::sage {
    static __device__ __forceinline__ Float8 mul_fp16(Halves v, Halves p, Float8 acc) {
#if defined(SD_HIP_SAGE_RDNA4)
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v, p, acc);
#elif defined(SD_HIP_SAGE_RDNA3)
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(v, p, acc);
#else
        __builtin_trap();
#endif
    }
}

#endif
