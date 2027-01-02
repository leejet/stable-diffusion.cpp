#pragma once

#include "ggml-ext-vulkan.h"

namespace sd_vulkan_rope {
    bool is_projection_pair(const ggml_tensor* join, const ggml_ext_vulkan_device_info& info);
    bool fused_supports(ggml_backend_dev_t device, const ggml_tensor* norm, const ggml_tensor* mul, const ggml_tensor* rope);
    ggml_status pack_query(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, ggml_ext_vulkan_binding query, ggml_ext_vulkan_binding scales, bool split, ggml_ext_vulkan_binding projection = {});
    ggml_status pack_key(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, ggml_ext_vulkan_binding key, ggml_ext_vulkan_binding scales, ggml_ext_vulkan_binding mean, ggml_ext_vulkan_binding partial, bool split, uint32_t depth, bool interleaved, ggml_ext_vulkan_binding projection = {});
}
