uint bf16_rne(uint bits) {
    // Keep the sign and high payload bits of NaNs and force the quiet bit.
    const uint rounded = bits + 0x7fffu + ((bits >> 16) & 1u);
    return mix(rounded, bits | 0x00400000u, (bits & 0x7fffffffu) > 0x7f800000u) >> 16;
}

uvec2 pack_bf16(uvec4 bits) {
    return uvec2(bf16_rne(bits.x) | (bf16_rne(bits.y) << 16), bf16_rne(bits.z) | (bf16_rne(bits.w) << 16));
}
