#ifndef __SD_CORE_CPU_INT8_GEMM_H__
#define __SD_CORE_CPU_INT8_GEMM_H__

#include <cstdint>

namespace sd_cpu {

    struct I8GemmArgs {
        const int8_t* input;        // [rows, k], values in [-127, 127]
        const float* input_scale;   // [rows]
        const void* weight;         // [n, k] int8, or [n, k / 2] signed nibbles (low first) when packed_w4
        const float* weight_scale;  // [n] or null
        const float* bias;          // [n] or null
        bool packed_w4;
        int64_t rows;
        int64_t n;
        int64_t k;
        float* output;  // [rows, n]
    };

    // output = (input . weight^T) * input_scale * weight_scale + bias. The integer sums are exact on every code path.
    void i8_gemm(const I8GemmArgs& args, int ith, int nth);

    // Applies the ConvRot rotation (group 0: none) and quantizes the row to [-127, 127] with its own scale.
    void i8_quantize_row(const float* src, int64_t k, int group, int8_t* dst, float* scale);

}

#endif
