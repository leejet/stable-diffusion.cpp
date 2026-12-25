#include "wmma_layout.h"

const float SAGE_I8_PEAK = float(SAGE_P_ZERO - 1);

// At a quantization midpoint a one-ulp reciprocal error can move a
// component by a full INT8 or FP8 step.
float quant_ratio(float x, float y) {
    precise float q      = x / y;
    precise float result = q + fma(-q, y, x) / y;
    return result;
}

// Group the even and odd keys separately for interleaved Wave32 accumulators.
uint sage_scale_index(uint row, bool interleaved) {
    return interleaved ? row / WMMA_EDGE * WMMA_EDGE + row % PARTS32 * FRAGMENT32 + row % WMMA_EDGE / PARTS32 : row;
}

uint sage_key_index(uint row, uint lane, uint block, uint blocks, uint depth) {
    if (depth == 0)
        return (row * blocks + block) * 32 + lane;
    const uint fragment = row / 16 * blocks + block;
    if (depth == 16) {
        // A lane holds eight bytes from each of two adjacent WMMA fragments.
        const uint owner = row % 16 + lane % 16 / 8 * 16;
        return (fragment * 32 + owner) * 16 + lane / 16 * 8 + lane % 8;
    }
    // Permute pairs of keys so QK results already have the FP8 probability order.
    const uint r        = (row & 1) | ((row & 12) >> 1) | ((row & 2) << 2);
    const uint owner    = r % 8 * 4 + lane % 16 / 4;
    return (fragment * 32 + owner) * 16 + r / 8 * 8 + lane / 16 * 4 + lane % 4;
}
