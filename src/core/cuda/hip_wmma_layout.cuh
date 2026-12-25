#pragma once
#include "bf16.h"
#include "hip_wmma_wave32.cuh"

namespace sd_hip {
    namespace wmma {
        constexpr int fragment            = wave32::tile;
        constexpr int block_elements      = wave32::outputs;
        constexpr int fragments           = 4;
        constexpr int panel_rows          = fragments * fragment;
        constexpr int blocks_per_fragment = fragment * fragment / block_elements;
        constexpr int blocks_per_panel    = fragments * blocks_per_fragment;
        constexpr int blocks_per_row      = fragment / block_elements;
        static_assert(blocks_per_row == 2 && blocks_per_fragment == wave32::lanes);

        using Block = short __attribute__((ext_vector_type(block_elements)));
        using Acc   = float __attribute__((ext_vector_type(block_elements)));

        // Each wave reads a 16x16 fragment in lane order, with four
        // consecutive fragments covering 64 rows at the same K position.
        static __device__ int panel(int row, int col, int k) {
            return row / panel_rows * ((panel_rows / block_elements) * k) + col / fragment * blocks_per_panel +
                   row % panel_rows / fragment * blocks_per_fragment + col / block_elements % blocks_per_row * fragment + row % fragment;
        }

        inline size_t panel_size(int m, int k) {
            return size_t((m + panel_rows - 1) / panel_rows) * panel_rows * (k / block_elements);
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
