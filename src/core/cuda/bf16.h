#ifndef __SD_CORE_CUDA_BF16_H__
#define __SD_CORE_CUDA_BF16_H__

#include <cstdlib>
#include <cstring>
#include <type_traits>
#include "runtime.h"
#if defined(SD_CUDA_VENDOR_HIP)
#include <hip/hip_bf16.h>
#elif defined(SD_CUDA_VENDOR_MUSA)
#include <musa_bf16.h>
#else
#include <cuda_bf16.h>
#endif

namespace SD_CUDA_NAMESPACE {
    constexpr size_t projection_alignment = 256;
    constexpr int projection_vector       = sizeof(float4) / sizeof(float);

#if defined(SD_CUDA_VENDOR_HIP)
    struct HipProjectionCaps {
        bool fp16        = false;
        bool bf16        = false;
        bool rdna_wmma   = false;
        bool fp32_output = false;

        explicit HipProjectionCaps(int device) {
            hipDeviceProp_t props;
            constexpr char prefix[] = "gfx";
            constexpr size_t length = sizeof(prefix) - 1;
            if (hipGetDeviceProperties(&props, device) != hipSuccess || std::strncmp(props.gcnArchName, prefix, length))
                return;
            char* suffix;
            const auto arch = std::strtoul(props.gcnArchName + length, &suffix, 16);
            // gfx909 and gfx90c are GCN APUs, outside the CDNA GEMM policy.
            const bool cdna = arch >= 0x908 && arch < 0x1010 && arch != 0x909 && arch != 0x90c;
            fp16            = arch >= 0x803 && (!*suffix || *suffix == ':');
            rdna_wmma       = arch >= 0x1100;
            bf16            = rdna_wmma || cdna;
            fp32_output     = arch >= 0x1200 || cdna;
        }
    };

    using CUDABFloat16  = __hip_bfloat16;
    using CUDABFloat162 = __hip_bfloat162;
#elif defined(SD_CUDA_VENDOR_MUSA)
    using CUDABFloat16  = __mt_bfloat16;
    using CUDABFloat162 = __mt_bfloat162;
#else
    using CUDABFloat16  = nv_bfloat16;
    using CUDABFloat162 = nv_bfloat162;
#endif

    // Keep overflowing GEGLU activations in FP16 by scaling by an exact power of two.
    static __device__ __forceinline__ unsigned geglu_shift(float peak) {
        constexpr float half_max = 65504.f;
        return peak > half_max && isfinite(peak) ? ilogbf(peak) - ilogbf(half_max) + 1 : 0;
    }

    namespace sd_bf16 {
        ggml_status blas_gemm(void* handle, const ggml_tensor* w, const void* input, int rows, void* output,
                              bool narrow, ggml_prec acc = GGML_PREC_UNDEFINED, int batches = 1);
    }

    static inline bool projection_overlaps_weight(const ggml_tensor* dst) {
        const auto* w = dst->src[0];
        const auto x = reinterpret_cast<uintptr_t>(dst->data), y = reinterpret_cast<uintptr_t>(w->data);
        return x <= y ? y - x < ggml_nbytes(dst) : x - y < ggml_nbytes(w);
    }

    template <typename Pair>
    static __device__ __forceinline__ Pair pack_activation_pair(float x, float y) {
        if constexpr (std::is_same_v<Pair, CUDABFloat162>)
            return __float22bfloat162_rn(make_float2(x, y));
        else
            return __floats2half2_rn(x, y);
    }
}

#endif
