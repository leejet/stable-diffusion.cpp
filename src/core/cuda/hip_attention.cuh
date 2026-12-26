#pragma once
#include "runtime.h"

namespace sd_hip {
    struct AttentionInput {
        const void* data;
        size_t token_stride;
        size_t head_stride;
        size_t batch_stride;

        template <typename T>
        __device__ const T* head(int index, int batch) const {
            return reinterpret_cast<const T*>(static_cast<const char*>(data) + index * head_stride + batch * batch_stride);
        }
    };

    enum class Wave64Mode { Disabled,
                            DirectK,
                            PackedKV };

    namespace wave64 {
        constexpr int lanes         = 64;
        constexpr int tile          = 16;
        constexpr int fragments     = 8;
        constexpr int key_tiles     = 4;
        constexpr int channels      = fragments * tile;
        constexpr int keys_per_tile = key_tiles * tile;
        bool supported();
        ggml_status launch(CUDAStream stream, Wave64Mode mode, AttentionInput query, AttentionInput key, const _Float16* value, float* dst, int queries, int keys, int heads, int kv_heads, int batches, float scale, float output_scale);
    }
}
