#pragma once
#include "runtime.h"

namespace SD_CUDA_NAMESPACE {
    namespace sd_convrot {
        constexpr int rotation_group    = 256;
        constexpr int logical_warp      = 32;
        constexpr int reduction_bytes   = logical_warp * sizeof(float);
        constexpr int reduction_threads = logical_warp * logical_warp;

        // Each logical warp rotates one group per iteration. Aim for two
        // iterations before increasing the block size, up to 16 warps.
        constexpr int gelu_threads(int64_t width) {
            constexpr int groups_per_warp = 2;
            constexpr int max_warps       = 16;
            int warps                     = 4;
            while (warps < max_warps && warps * groups_per_warp * rotation_group < width)
                warps *= 2;
            return warps * logical_warp;
        }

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
