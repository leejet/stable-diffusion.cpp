#pragma once
#include <hip/hip_runtime.h>

namespace sd_hip::wave32 {
    constexpr int lanes   = 32;
    constexpr int tile    = 16;
    constexpr int outputs = tile * tile / lanes;
    static_assert(lanes == 2 * tile);

    using Float8 = float __attribute__((ext_vector_type(outputs)));

    // Map even and odd accumulator rows to contiguous half-wave storage.
    static __device__ __forceinline__ int half_wave_index(int row) {
        return row / tile * tile + row % 2 * outputs + row % tile / 2;
    }

    template <typename T, typename Fragment>
    static __device__ __forceinline__ Fragment pack_probabilities(Float8 p) {
        using Packed        = T __attribute__((ext_vector_type(outputs)));
        constexpr int words = sizeof(Packed) / sizeof(int);
        using Words         = int __attribute__((ext_vector_type(words)));
        const auto packed   = __builtin_bit_cast(Words, __builtin_convertvector(p, Packed));
        if constexpr (sizeof(Fragment) == sizeof(Packed)) {
            return __builtin_bit_cast(Fragment, packed);
        } else {
            static_assert(sizeof(Fragment) == 2 * sizeof(Packed));
            // Exchange packed words before interleaving even and odd key probabilities.
            using Both = int __attribute__((ext_vector_type(2 * words)));
            // Byte selectors 0..3 read even, 4..7 read odd. Interleave one scalar at a time.
            static_assert(sizeof(T) == 1 || sizeof(T) == 2);
            constexpr int low  = sizeof(T) == 1 ? 0x05010400 : 0x05040100;
            constexpr int high = sizeof(T) == 1 ? 0x07030602 : 0x07060302;
            Both result;
#pragma unroll
            for (int i = 0; i < words; ++i) {
                const int peer    = __shfl_xor(packed[i], lanes / 2, lanes);
                const int even    = threadIdx.x & (lanes / 2) ? peer : packed[i];
                const int odd     = threadIdx.x & (lanes / 2) ? packed[i] : peer;
                result[2 * i]     = __builtin_amdgcn_perm(odd, even, low);
                result[2 * i + 1] = __builtin_amdgcn_perm(odd, even, high);
            }
            return __builtin_bit_cast(Fragment, result);
        }
    }
}
