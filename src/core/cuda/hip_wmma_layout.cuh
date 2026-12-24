#pragma once
#include "bf16.h"

namespace sd_hip {
    namespace wmma {
        using Block = short __attribute__((ext_vector_type(8)));
        using Acc   = float __attribute__((ext_vector_type(8)));

        // Each wave reads a 16x16 fragment in lane order, with four
        // consecutive fragments covering 64 rows at the same K position.
        static __device__ int panel(int row, int col, int k) {
            return row / 64 * (8 * k) + col / 16 * 128 + row % 64 / 16 * 32 + col / 8 % 2 * 16 + row % 16;
        }

        inline size_t panel_size(int m, int k) {
            return size_t((m + 63) / 64) * 64 * (k / 8);
        }

        template <bool fp16>
        static __device__ __forceinline__ short encode(float x) {
            if constexpr (fp16)
                return __builtin_bit_cast(short, static_cast<_Float16>(x));
            else
                return __bfloat16_as_short(__float2bfloat16(x));
        }

        bool attention_projection_match(const ggml_tensor* mat, const ggml_tensor* add);
        ggml_status attention_projection(CUDAStream stream, const ggml_tensor* mat, const ggml_tensor* add, void* weights, const Block* input);
        void register_bias(ggml_backend_dev_t device);
    }
}
