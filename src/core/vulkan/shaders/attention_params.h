#ifndef SD_ATTENTION_PARAMS_H
#define SD_ATTENTION_PARAMS_H

#ifdef __cplusplus
#include <cstdint>
namespace sd_vulkan_attention {
using uint = uint32_t;
#endif

// Strides count source elements, before vector loads or K/V packing.
struct Strides {
    uint token, head, batch;
};
struct PackParameters {
    uint keys;
    float scale;
    Strides v, k;
};
struct Parameters {
    uint queries, keys, queries_per_kv;
    float scale;
    uint mask_stride, mask_heads;
    float output_scale;
    uint mask_batches;
    Strides q, k;
};

const uint TILE_THREADS = 128;
const uint TILE_KEYS    = 64;
struct TileParameters {
    uint queries, keys, queries_per_kv;
    float scale;
    uint mask_rows, mask_heads, mask_batches;
    Strides q, k, v;
};

#ifdef __cplusplus
}
#else
uint input_row(Strides strides, uint head, uint token) {
    return gl_WorkGroupID.z * strides.batch + head * strides.head + token * strides.token;
}
uint packed_plane(uint head, uint heads) {
    return gl_WorkGroupID.z * heads + head;
}
#endif
#endif
