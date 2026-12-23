// At a quantization midpoint a one-ulp reciprocal error can move a
// component by a full INT8 or FP8 step.
float quant_ratio(float x, float y) {
    precise float q      = x / y;
    precise float result = q + fma(-q, y, x) / y;
    return result;
}

uint sage_key_index(uint row, uint lane, uint block, uint blocks) {
    // Permute pairs of keys so QK results already have the FP8 probability order.
    const uint r        = (row & 1) | ((row & 12) >> 1) | ((row & 2) << 2);
    const uint fragment = row / 16 * blocks + block;
    const uint owner    = r % 8 * 4 + lane % 16 / 4;
    return (fragment * 32 + owner) * 16 + r / 8 * 8 + lane / 16 * 4 + lane % 4;
}
