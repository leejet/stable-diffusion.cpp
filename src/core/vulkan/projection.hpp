#pragma once

#include "ggml-ext-vulkan.h"

namespace sd_vulkan {
    inline bool has_workgroup_f16_coopmat(ggml_backend_dev_t device, ggml_type acc = GGML_TYPE_F32,
                                          uint32_t threads = 0, uint32_t m = 0, uint32_t n = 0, uint32_t k = 0) {
        const auto reg      = ggml_backend_dev_backend_reg(device);
        const auto query    = reinterpret_cast<ggml_ext_vulkan_compute_api_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_vulkan_compute_v1"));
        const auto* service = query ? query() : nullptr;
        ggml_ext_vulkan_matrix_properties prop;
        for (uint32_t i = 0; service && service->matrix_properties(device, i, &prop); ++i) {
            if (prop.flexible && prop.workgroup_scope && !prop.saturating && prop.a == GGML_TYPE_F16 && prop.b == GGML_TYPE_F16 &&
                prop.accumulator == acc && prop.result == acc &&
                (!threads || (prop.invocations == threads && m % prop.m == 0 && n % prop.n == 0 && k % prop.k == 0)))
                return true;
        }
        return false;
    }
}

namespace sd_vulkan_i8 {
    bool register_projection(ggml_backend_t backend);
    constexpr uint32_t projection_rows = 128;
    bool qkv_supported(ggml_backend_dev_t device, const ggml_tensor* mat);
    ggml_status project_qkv(const ggml_ext_execution_context* e, ggml_tensor* mat, ggml_ext_vulkan_binding dst);
    bool value_supported(ggml_backend_dev_t device, const ggml_tensor* mat, const ggml_tensor* view);
    ggml_status project_value(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, ggml_ext_vulkan_binding values);
    bool query_supported(ggml_backend_dev_t device, const ggml_tensor* mat, const ggml_tensor* view, const ggml_tensor* const* rope);
    ggml_status project_query(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, ggml_ext_vulkan_binding query, ggml_ext_vulkan_binding scales);
}

namespace sd_vulkan_attention {
    uint32_t probe(ggml_backend_t backend, const ggml_ext_vulkan_pipeline& pipeline);
    bool supports_half_output(ggml_backend_dev_t device, const ggml_tensor* attention);
    bool supports_direct_rows(ggml_backend_dev_t device, int64_t dim, int64_t queries, int64_t keys);
}

namespace sd_vulkan_bf16 {
    uint32_t* active_compute_units(ggml_backend_dev_t dev);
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
