#pragma once

#include "ggml-ext-vulkan.h"

namespace sd_vulkan_attention {
    bool supports_half_output(ggml_backend_dev_t device, const ggml_tensor* attention);
    bool supports_direct_rows(ggml_backend_dev_t device, int64_t dim, int64_t queries, int64_t keys);
}

namespace sd_vulkan_bf16 {
    inline bool half_cast(const ggml_tensor* cast, const ggml_tensor* input) {
        return cast->op == GGML_OP_CPY && cast->src[0] == input && cast->src[1] == cast && cast->type == GGML_TYPE_F16 &&
               !cast->view_src && !cast->data && !cast->buffer && ggml_is_contiguous(cast) && ggml_are_same_shape(cast, input);
    }

    bool half_projection(ggml_backend_dev_t device, const ggml_tensor* mat);
    void share_projection_input(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* mat, ggml_tensor*& cached);
    bool attention_projection(ggml_backend_dev_t device, ggml_cgraph* graph, int first);
    ggml_status project_attention(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, ggml_ext_vulkan_binding packed);
}

namespace sd_vulkan_rms_affine {
    int projection_prefix(ggml_backend_dev_t device, const ggml_cgraph* graph, int first);
    ggml_status pack(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, ggml_ext_vulkan_binding packed, bool fp16);
}
