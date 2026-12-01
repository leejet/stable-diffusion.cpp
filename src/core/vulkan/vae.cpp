#include "core/ggml_extensions.h"
#include "ggml-ext-vulkan.h"
#include "swiglu_bias.h"
#include "vae_frame_norm.h"
#include "vae_pad_3d.h"

namespace sd_vulkan_vae {

    struct PadParameters {
        uint32_t width, height, frames;
        uint32_t out_width, out_height, out_frames;
        uint32_t left, top, front;
        uint32_t input_offset, output_offset;
    };
    struct SwiGLUParameters {
        uint32_t columns;
        uint32_t projection_offset, bias_offset, output_offset;
    };
    struct FrameNormParameters {
        uint32_t spatial, frames, groups, group_channels;
        float eps;
        uint32_t input_offset, weight_offset, bias_offset, output_offset;
    };
    static_assert(sizeof(PadParameters) == 44 && sizeof(SwiGLUParameters) == 16, "VAE push constant layouts");
    static_assert(sizeof(FrameNormParameters) == 36, "VAE frame norm push constant layout");

    static const ggml_ext_vulkan_api* api(ggml_backend_dev_t device) {
        const auto reg = ggml_backend_dev_backend_reg(device);
        auto query     = reinterpret_cast<ggml_ext_vulkan_api_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_vulkan_v1"));
        return query ? query() : nullptr;
    }

    static bool bounded(const ggml_tensor* node, const ggml_ext_vulkan_device_info& info) {
        return node && node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) && ggml_nelements(node) > 0 &&
               ggml_nbytes(node) <= UINT32_MAX && ggml_nbytes(node) <= info.max_buffer_range - (info.buffer_alignment - 1);
    }

    static bool pad_supports(ggml_backend_dev_t device, const ggml_tensor* dst, void*) {
        const auto* service = api(device);
        ggml_ext_vulkan_device_info info;
        SDVAEPad3DParams pad;
        return service && service->device_info(device, &info) && sd_ggml_vae_pad_3d_describe(dst, &pad) &&
               bounded(dst, info) && bounded(dst->src[0], info) && info.max_group_size[0] >= 32 && info.max_group_size[1] >= 8 &&
               info.max_group_invocations >= 256 && info.max_push_constants >= sizeof(PadParameters) &&
               (dst->ne[0] + 31) / 32 <= info.max_group_count[0] && (dst->ne[1] + 7) / 8 <= info.max_group_count[1] &&
               dst->ne[2] * dst->ne[3] <= info.max_group_count[2];
    }

    static ggml_status pad_execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
        const auto* service                      = api(ggml_backend_get_device(e->backend));
        const auto* dst                          = nodes[0];
        const auto* src                          = dst->src[0];
        const ggml_ext_vulkan_binding bindings[] = {{src}, {dst}};
        ggml_ext_vulkan_buffer_info input, output;
        SDVAEPad3DParams pad;
        if (!service || !sd_ggml_vae_pad_3d_describe(dst, &pad) ||
            !service->buffer_info(e->backend, &bindings[0], &input) || !service->buffer_info(e->backend, &bindings[1], &output))
            return GGML_STATUS_FAILED;
        const PadParameters p{uint32_t(src->ne[0]), uint32_t(src->ne[1]), uint32_t(src->ne[2]),
                              uint32_t(dst->ne[0]), uint32_t(dst->ne[1]), uint32_t(dst->ne[2]),
                              uint32_t(pad.left), uint32_t(pad.top), uint32_t(pad.front),
                              input.shader_offset / 4, output.shader_offset / 4};
        const uint32_t groups[] = {(p.out_width + 31) / 32, (p.out_height + 7) / 8, uint32_t(dst->ne[2] * dst->ne[3])};
        const ggml_ext_vulkan_pipeline pipeline{"sd.vae_pad_3d.vulkan", sd_vulkan_shaders::vae_pad_3d,
                                                sizeof(sd_vulkan_shaders::vae_pad_3d), 2, sizeof(p)};
        return service->dispatch(e->backend, &pipeline, bindings, &p, groups);
    }

    static bool has_workgroup_f16_coopmat(ggml_backend_dev_t device) {
        const auto reg      = ggml_backend_dev_backend_reg(device);
        const auto query    = reinterpret_cast<ggml_ext_vulkan_compute_api_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_vulkan_compute_v1"));
        const auto* service = query ? query() : nullptr;
        ggml_ext_vulkan_matrix_properties prop;
        for (uint32_t i = 0; service && service->matrix_properties(device, i, &prop); ++i) {
            if (prop.flexible && prop.workgroup_scope && !prop.saturating && prop.a == GGML_TYPE_F16 && prop.b == GGML_TYPE_F16 &&
                prop.accumulator == GGML_TYPE_F32 && prop.result == GGML_TYPE_F32)
                return true;
        }
        return false;
    }

    static bool frame_norm_supports(ggml_backend_dev_t device, const ggml_tensor* dst, void*) {
        const auto* service = api(device);
        ggml_ext_vulkan_device_info info;
        SDVAEFrameNormParams norm;
        // Workgroup limits alone do not prevent device loss in full encoder graphs on older drivers.
        return service && service->device_info(device, &info) && !info.fusion_disabled && sd_ggml_vae_frame_norm_describe(dst, &norm) &&
               bounded(dst, info) && bounded(dst->src[0], info) && bounded(dst->src[1], info) && bounded(dst->src[2], info) &&
               info.max_group_size[0] >= 512 && info.max_group_invocations >= 512 && info.max_push_constants >= sizeof(FrameNormParameters) &&
               dst->ne[0] * dst->ne[1] % 512 == 0 && dst->ne[3] / dst->src[1]->ne[0] * norm.groups <= info.max_group_count[0] &&
               dst->ne[2] <= info.max_group_count[1] && has_workgroup_f16_coopmat(device);
    }

    static ggml_status frame_norm_execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
        const auto* service                      = api(ggml_backend_get_device(e->backend));
        const auto* dst                          = nodes[0];
        const ggml_ext_vulkan_binding bindings[] = {{dst->src[0]}, {dst->src[1]}, {dst->src[2]}, {dst}};
        ggml_ext_vulkan_buffer_info buffers[4];
        SDVAEFrameNormParams norm;
        if (!service || !sd_ggml_vae_frame_norm_describe(dst, &norm))
            return GGML_STATUS_FAILED;
        for (int i = 0; i < 4; ++i)
            if (!service->buffer_info(e->backend, &bindings[i], &buffers[i]))
                return GGML_STATUS_FAILED;
        const auto channels = dst->src[1]->ne[0];
        const FrameNormParameters p{uint32_t(dst->ne[0] * dst->ne[1]), uint32_t(dst->ne[2]), uint32_t(norm.groups),
                                    uint32_t(channels / norm.groups), norm.eps, buffers[0].shader_offset / 4,
                                    buffers[1].shader_offset / 4, buffers[2].shader_offset / 4, buffers[3].shader_offset / 4};
        const uint32_t groups[] = {uint32_t(dst->ne[3] / channels * norm.groups), p.frames, 1};
        const ggml_ext_vulkan_pipeline pipeline{"sd.vae_frame_norm.vulkan", sd_vulkan_shaders::vae_frame_norm,
                                                sizeof(sd_vulkan_shaders::vae_frame_norm), 4, sizeof(p)};
        return service->dispatch(e->backend, &pipeline, bindings, &p, groups);
    }

    static bool swiglu_supports(ggml_backend_dev_t device, const ggml_tensor* dst, void*) {
        const auto* service = api(device);
        ggml_ext_vulkan_device_info info;
        return service && service->device_info(device, &info) && !info.fusion_disabled &&
               info.max_group_size[0] >= 256 && info.max_group_invocations >= 256 && info.max_push_constants >= sizeof(SwiGLUParameters) &&
               sd_ggml_swiglu_bias_describe(dst) && bounded(dst, info) && bounded(dst->src[0], info) && bounded(dst->src[1], info) &&
               (dst->ne[0] + 255) / 256 <= info.max_group_count[0] && ggml_nrows(dst) <= info.max_group_count[1];
    }

    static ggml_status swiglu_execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
        const auto* service                      = api(ggml_backend_get_device(e->backend));
        const auto* dst                          = nodes[0];
        const ggml_ext_vulkan_binding bindings[] = {{dst->src[0]}, {dst->src[1]}, {dst}};
        ggml_ext_vulkan_buffer_info buffers[3];
        if (!service)
            return GGML_STATUS_FAILED;
        for (int i = 0; i < 3; ++i)
            if (!service->buffer_info(e->backend, &bindings[i], &buffers[i]))
                return GGML_STATUS_FAILED;
        const SwiGLUParameters p{uint32_t(dst->ne[0]), buffers[0].shader_offset / 4,
                                 buffers[1].shader_offset / 4, buffers[2].shader_offset / 4};
        const uint32_t groups[] = {(p.columns + 255) / 256, uint32_t(ggml_nrows(dst)), 1};
        const ggml_ext_vulkan_pipeline pipeline{"sd.swiglu_bias.vulkan", sd_vulkan_shaders::swiglu_bias,
                                                sizeof(sd_vulkan_shaders::swiglu_bias), 3, sizeof(p)};
        return service->dispatch(e->backend, &pipeline, bindings, &p, groups);
    }

}

void sd_ggml_register_vulkan_vae(ggml_backend_dev_t device) {
    if (!sd_vulkan_vae::api(device))
        return;
    ggml_ext_kernel_desc desc = {};
    desc.abi_version          = GGML_EXT_ABI_VERSION;
    desc.name                 = "sd.vae_pad_3d.vulkan.v1";
    desc.op                   = GGML_OP_CUSTOM;
    desc.custom_op            = sd_ggml_vae_pad_3d_op();
    desc.priority             = 100;
    desc.supports             = sd_vulkan_vae::pad_supports;
    desc.execute              = sd_vulkan_vae::pad_execute;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    desc.name      = "sd.swiglu_bias.vulkan.v1";
    desc.custom_op = sd_ggml_swiglu_bias_op();
    desc.supports  = sd_vulkan_vae::swiglu_supports;
    desc.execute   = sd_vulkan_vae::swiglu_execute;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    desc.name      = "sd.vae_frame_norm.vulkan.v1";
    desc.custom_op = sd_ggml_vae_frame_norm_op();
    desc.supports  = sd_vulkan_vae::frame_norm_supports;
    desc.execute   = sd_vulkan_vae::frame_norm_execute;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
}
