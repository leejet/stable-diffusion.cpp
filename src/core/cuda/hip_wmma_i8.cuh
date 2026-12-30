#pragma once

#include "hip_wmma_wave32.cuh"
#include "runtime.h"

namespace sd_hip::wmma_i8 {
    using Vec = int __attribute__((ext_vector_type(4)));

    constexpr int fragment     = wave32::tile;
    constexpr int vector_bytes = sizeof(Vec);
    constexpr int fragments    = 4;
    constexpr int tile         = fragments * fragment;
    constexpr int pack_depth   = 64;
    constexpr int block_rows   = 2 * tile;
    constexpr int block_cols   = 2 * tile;
    static_assert(block_rows % tile == 0 && block_cols % tile == 0);

    static inline dim3 project_grid(int m, int n) {
        return dim3(n / block_cols, (m + block_rows - 1) / block_rows);
    }

    template <int group = 8>
    static __device__ __forceinline__ int2 block_origin() {
        // Visit a group of row tiles per column to reuse packed weights.
        const int first     = blockIdx.y / group * group;
        const int height    = min(group, int(gridDim.y) - first);
        const int index     = (blockIdx.y - first) * gridDim.x + blockIdx.x;
        return make_int2(index / height * block_cols, (first + index % height) * block_rows);
    }

    enum class Pass { Dense,
                      Swiglu,
                      DenseBias,
                      SwigluBias,
                      BiasResidual,
                      Residual,
                      ScaledResidual };

    template <Pass pass>
    constexpr bool is_swiglu = pass == Pass::Swiglu || pass == Pass::SwigluBias;

    struct Epilogue {
        const void* bias;
        const void* table;
        const void* skip;
        const int32_t* ids;
        size_t stride_bytes;
        float output_scale;
    };

    template <Pass pass, typename F32, typename Acc, int Columns>
    static __device__ __forceinline__ void store(const Acc (&sums)[Columns], const F32* ws, F32* dst, int row, int col0, int n, float scale, Epilogue epilogue) {
        constexpr bool glu    = is_swiglu<pass>;
        constexpr int outputs = sizeof(F32) / sizeof(float);
        auto dequantize = [&](Acc sum, int col) {
            if constexpr (pass == Pass::ScaledResidual) {
                // Keep the graph's scale after both dequantization products under fast math.
#pragma clang fp reassociate(off)
                return __builtin_convertvector(sum, F32) * scale * ws[col] * epilogue.output_scale;
            }
            if constexpr (pass == Pass::DenseBias || pass == Pass::BiasResidual || pass == Pass::SwigluBias) {
                // Match the separate rounding of the HIP INT32 dequantization kernel.
#pragma clang fp contract(off) reassociate(off)
                return __builtin_convertvector(sum, F32) * scale * ws[col] + static_cast<const F32*>(epilogue.bias)[col];
            }
            return __builtin_convertvector(sum, F32) * scale * ws[col];
        };
#pragma unroll
        for (int j = 0; j < (glu ? Columns / 2 : Columns); ++j) {
            const int col = col0 + j * (fragment / outputs);
            const int at  = row * (n / (glu ? 2 * outputs : outputs)) + col;
            F32 value     = dequantize(sums[j], col);
            if constexpr (glu) {
                // Match the original Wave32 fast-math rounding. Reassociation can
                // otherwise move a weight scale across the gate/up product.
#pragma clang fp reassociate(off)
                F32 up = dequantize(sums[j + Columns / 2], col + n / (2 * outputs));
#pragma unroll
                for (int t = 0; t < outputs; ++t)
                    value[t] = (value[t] * up[t]) / (1.f + expf(-value[t]));
            } else if constexpr (pass == Pass::Residual || pass == Pass::BiasResidual || pass == Pass::ScaledResidual) {
                const auto* table = static_cast<const F32*>(epilogue.table);
                const size_t base = epilogue.ids ? epilogue.ids[row] * (epilogue.stride_bytes / sizeof(F32)) : 0;
                F32 gate          = table[base + col];
                F32 skip          = static_cast<const F32*>(epilogue.skip)[at];
#pragma unroll
                for (int t = 0; t < outputs; ++t)
                    value[t] = __fadd_rn(skip[t], __fmul_rn(value[t], gate[t]));
            }
            dst[at] = value;
        }
    }

    namespace wave64 {
        constexpr int lanes   = 64;
        constexpr int parts   = lanes / fragment;
        constexpr int outputs = fragment / parts;
        constexpr int panels  = block_cols / tile;
        constexpr int waves_y = block_rows / tile;
        constexpr int threads = waves_y * lanes;
        static_assert(parts == 4 && outputs == parts);
        static_assert(panels == 2, "SwiGLU pairs one gate panel with one up panel");

        // Wave64 distributes the four quarters of a fragment in order 0, 2, 1, 3.
        static __device__ __forceinline__ int quarter(int lane) {
            return lane / fragment % 2 * 2 + lane / (lanes / 2);
        }

        bool supported();
        ggml_status launch(CUDAStream stream, Pass pass, const Vec* x, const Vec* w, const float* xs, const void* ws, void* dst, int m, int n, int k, Epilogue epilogue);
    }
}
