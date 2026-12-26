// On RADV a cast following a product can truncate instead of rounding
// like a separate FP32 store and conversion to FP16.
uint f16_rne(float v) {
    const uint bits = floatBitsToUint(v);
    const uint a    = bits & 0x7fffffffu;
    uint h          = (a - 0x38000000u + 0xfffu + ((a >> 13) & 1u)) >> 13;
    // At 0.5 the FP32 spacing equals the FP16 subnormal spacing (2^-24).
    h = mix(h, floatBitsToUint(abs(v) + 0.5) - 0x3f000000u, a < 0x38800000u);
    h = mix(h, 0x7c00u, a >= 0x47800000u);
    h = mix(h, 0x7e00u, a > 0x7f800000u);
    return h | ((bits >> 16) & 0x8000u);
}

uvec2 pack_f16_rne(vec4 v) {
    return uvec2(f16_rne(v.x) | (f16_rne(v.y) << 16), f16_rne(v.z) | (f16_rne(v.w) << 16));
}
