#pragma once
#include "runtime.h"

namespace SD_CUDA_NAMESPACE {
    namespace sd_convrot {
        constexpr int rotation_group  = 256;
        constexpr int logical_warp    = 32;
        constexpr int reduction_bytes = logical_warp * sizeof(float);

        constexpr int scratch_bytes(bool normalize, bool rms) {
            return reduction_bytes * (normalize ? 3 : rms ? 2
                                                          : 1);
        }

        // The FP32 row scales follow the padded INT8 matrix.
        constexpr int64_t padded_rows(int64_t rows) {
            constexpr int alignment = 4;
            return (rows + alignment - 1) / alignment * alignment;
        }
    }
}
