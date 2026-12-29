#include "bf16_rne.glsl"
#include "f16_rne.glsl"

layout(binding = 3, std430) writeonly buffer VectorOutput {
    vec4 output4[];
};
layout(binding = 3, std430) writeonly buffer ProjectionInput {
    uvec2 packed_input[];
};

void store_output(uint index, vec4 value) {
    if (OUTPUT_TYPE == ATTN_OUTPUT_FLOAT)
        output4[index] = value;
    else if (OUTPUT_TYPE == ATTN_OUTPUT_HALF)
        packed_input[index] = pack_f16_rne(value);
    else
        packed_input[index] = pack_bf16(floatBitsToUint(value));
}
