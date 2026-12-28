#pragma once

#include "ggml-ext-vulkan.h"

namespace sd_vulkan_attention {
    bool supports_direct_rows(ggml_backend_dev_t device);
}

namespace sd_vulkan_bf16 {
    bool attention_projection(ggml_backend_dev_t device, ggml_cgraph* graph, int first);
    ggml_status project_attention(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, ggml_ext_vulkan_binding packed);
}

namespace sd_vulkan_rms_affine {
    int projection_prefix(ggml_backend_dev_t device, const ggml_cgraph* graph, int first);
    ggml_status pack(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, ggml_ext_vulkan_binding packed, bool fp16);
}
