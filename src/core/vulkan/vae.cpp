#include "audio_activation1d_f16.h"
#include "audio_activation1d_f32.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_extensions.h"
#include "core/vae_tile.h"
#include "ggml-ext-vulkan.h"
#include "swiglu_bias.h"
#include "vae_finish.h"
#include "vae_frame_norm.h"
#include "vae_merge.h"
#include "vae_pad_3d.h"
#include "vae_split.h"

#include <iterator>

namespace sd_vulkan_vae {

    struct PadParameters {
        uint32_t width, height, frames;
        uint32_t out_width, out_height, out_frames;
        uint32_t left, top, front;
        uint32_t input_offset, output_offset;
    };
    struct GLUParameters {
        uint32_t columns;
        uint32_t projection_offset, bias_offset, output_offset;
    };
    struct FrameNormParameters {
        uint32_t spatial, frames, groups, group_channels;
        float eps;
        uint32_t input_offset, weight_offset, bias_offset, output_offset;
    };
    static_assert(sizeof(PadParameters) == 44 && sizeof(GLUParameters) == 16, "VAE push constant layouts");
    static_assert(sizeof(FrameNormParameters) == 36, "VAE frame norm push constant layout");

    static const ggml_ext_vulkan_api* api(ggml_backend_dev_t device) {
        const auto reg = ggml_backend_dev_backend_reg(device);
        auto query     = reinterpret_cast<ggml_ext_vulkan_api_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_vulkan_v1"));
        return query ? query() : nullptr;
    }

    template <typename Parameters, size_t N>
    static bool dispatch_tile(ggml_backend_t backend, const ggml_ext_vulkan_pipeline& pipeline, const ggml_ext_vulkan_binding (&bindings)[N], Parameters& p, uint32_t items, uint32_t planes) {
        const auto device   = ggml_backend_get_device(backend);
        const auto* service = api(device);
        ggml_ext_vulkan_device_info info;
        if (!service || !service->device_info(device, &info) || info.max_group_invocations < 128 || info.max_group_size[0] < 128)
            return false;
        for (size_t i = 0; i < N; ++i) {
            ggml_ext_vulkan_buffer_info buffer;
            if (!service->buffer_info(backend, &bindings[i], &buffer) || buffer.shader_offset % 4 ||
                buffer.size + buffer.shader_offset > info.max_buffer_range || buffer.size > UINT32_MAX)
                return false;
            p.offsets[i] = buffer.shader_offset / 4;
        }
        const uint32_t groups[] = {(items + 127) / 128, planes, 1};
        return service->dispatch(backend, &pipeline, bindings, &p, groups) == GGML_STATUS_SUCCESS;
    }

    static bool split(ggml_backend_t backend, const sd::VAETileLayout& l, int x, int y, int start) {
        struct {
            int width, height, frames, tile_w, tile_h, tile_frames;
            int left, top, start;
            uint32_t offsets[2];
        } p{l.width, l.height, l.frames, l.tile_w, l.tile_h, l.tile_frames, x, y, start};
        const ggml_ext_vulkan_binding bindings[] = {{l.latent}, {l.tile}};
        const ggml_ext_vulkan_pipeline pipeline{"sd.vae_split.vulkan", sd_vulkan_shaders::vae_split,
                                                sizeof(sd_vulkan_shaders::vae_split), 2, sizeof(p)};
        return dispatch_tile(backend, pipeline, bindings, p, l.tile_w * l.tile_h, l.tile_frames * l.channels);
    }

    static bool merge(ggml_backend_t backend, const sd::VAETileLayout& l, TileSpan x, TileSpan y, const ggml_tensor* output) {
        const int s = l.scale;
        struct {
            int width, height, tile_w, tile_h;
            int decoded_frames, padding, stride, overlap;
            int merge_frames, frame_offset, weight_offset, blend;
            int left, top, before_x, after_x, before_y, after_y;
            uint32_t offsets[3];
        } p{l.width * s, l.height * s, l.tile_w * s, l.tile_h * s, l.decoded_frames, l.padding, l.stride, l.overlap,
            l.merge_frames, l.frame_offset, l.weight_offset, l.weights != nullptr,
            x.offset * s, y.offset * s, x.overlap_before * s, x.overlap_after * s, y.overlap_before * s, y.overlap_after * s};
        const ggml_ext_vulkan_binding bindings[] = {{output}, {l.canvas}, {l.weights ? l.weights : output}};
        const ggml_ext_vulkan_pipeline pipeline{"sd.vae_merge.vulkan", sd_vulkan_shaders::vae_merge,
                                                sizeof(sd_vulkan_shaders::vae_merge), 3, sizeof(p)};
        return dispatch_tile(backend, pipeline, bindings, p, p.tile_w * p.tile_h, l.colors * l.merge_frames);
    }

    static bool finish(ggml_backend_t backend, const sd::VAETileLayout& l, int frames, bool first, bool last) {
        struct {
            int area, stride, overlap, first, last, pack_rgb, colors, normalize;
            uint32_t offsets[3];
        } p{l.width * l.height * l.scale * l.scale, l.stride, l.overlap, first, last, l.packed != nullptr, l.colors, l.normalize};
        const ggml_ext_vulkan_binding bindings[] = {{l.canvas}, {l.tail ? l.tail : l.canvas}, {l.packed ? l.packed : l.canvas}};
        const ggml_ext_vulkan_pipeline pipeline{"sd.vae_finish.vulkan", sd_vulkan_shaders::vae_finish,
                                                sizeof(sd_vulkan_shaders::vae_finish), 3, sizeof(p)};
        return dispatch_tile(backend, pipeline, bindings, p, p.area / 4, frames);
    }

    const sd::VAETileOps vae_tile_ops{split, merge, finish};

    static bool fits_buffer(const ggml_tensor* node, const ggml_ext_vulkan_device_info& info) {
        return ggml_nbytes(node) <= UINT32_MAX && ggml_nbytes(node) <= info.max_buffer_range - (info.buffer_alignment - 1);
    }

    static bool bounded(const ggml_tensor* node, const ggml_ext_vulkan_device_info& info) {
        return node && node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) && ggml_nelements(node) > 0 && fits_buffer(node, info);
    }

    struct AudioParameters {
        int32_t samples;
        float eps;
        uint32_t offsets[6];
    };
    static constexpr uint32_t audio_tile        = 128;
    static constexpr uint32_t audio_constants[] = {audio_tile, SDAudioActivation1D::taps, SDAudioActivation1D::ratio};
    static_assert(SDAudioActivation1D::ratio == 2 && SDAudioActivation1D::taps % SDAudioActivation1D::ratio == 0 &&
                  SDAudioActivation1D::taps <= audio_tile);

    static bool audio_supports(ggml_backend_dev_t device, const ggml_tensor* dst, void*) {
        const auto* service = api(device);
        ggml_ext_vulkan_device_info info;
        return service && service->device_info(device, &info) && !info.fusion_disabled && sd_ggml_audio_activation1d_describe(dst) &&
               fits_buffer(dst, info) && fits_buffer(dst->src[0], info) && fits_buffer(dst->src[1], info) &&
               fits_buffer(dst->src[2], info) && fits_buffer(dst->src[3], info) && fits_buffer(dst->src[4], info) &&
               info.max_group_size[0] >= audio_tile && info.max_group_invocations >= audio_tile &&
               info.max_push_constants >= sizeof(AudioParameters) &&
               (dst->ne[0] + audio_tile - 1) / audio_tile <= info.max_group_count[0] && dst->ne[1] <= info.max_group_count[1];
    }

    static ggml_status audio_execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
        const auto* service = api(ggml_backend_get_device(e->backend));
        const auto* dst     = nodes[0];
        if (!service)
            return GGML_STATUS_FAILED;
        const ggml_ext_vulkan_binding bindings[] = {{dst->src[0]}, {dst->src[1]}, {dst->src[2]}, {dst->src[3]}, {dst->src[4]}, {dst}};
        AudioParameters p{int32_t(dst->ne[0]), SDAudioActivation1D::eps};
        for (size_t i = 0; i < std::size(bindings); ++i) {
            ggml_ext_vulkan_buffer_info buffer;
            if (!service->buffer_info(e->backend, &bindings[i], &buffer))
                return GGML_STATUS_FAILED;
            p.offsets[i] = uint32_t(buffer.shader_offset / ggml_element_size(bindings[i].tensor));
        }
        const bool half         = dst->src[2]->type == GGML_TYPE_F16;
        const uint32_t groups[] = {(uint32_t(p.samples) + audio_tile - 1) / audio_tile, uint32_t(dst->ne[1]), 1};
        const ggml_ext_vulkan_pipeline pipeline{
            "sd.audio_activation1d.vulkan",
            half ? sd_vulkan_shaders::audio_activation1d_f16 : sd_vulkan_shaders::audio_activation1d_f32,
            half ? sizeof(sd_vulkan_shaders::audio_activation1d_f16) : sizeof(sd_vulkan_shaders::audio_activation1d_f32),
            uint32_t(std::size(bindings)), sizeof(p), audio_constants, uint32_t(std::size(audio_constants))};
        return service->dispatch(e->backend, &pipeline, bindings, &p, groups);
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
               dst->ne[2] <= info.max_group_count[1] && (has_workgroup_f16_coopmat(device) || (dst->ne[2] == 1 && sd_backend_is_amd_vulkan(device)));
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

    static bool glu_supported(ggml_backend_dev_t device, const ggml_tensor* dst, const ggml_tensor* input, const ggml_tensor* bias) {
        const auto* service = api(device);
        ggml_ext_vulkan_device_info info;
        return service && service->device_info(device, &info) && !info.fusion_disabled &&
               info.max_group_size[0] >= 256 && info.max_group_invocations >= 256 && info.max_push_constants >= sizeof(GLUParameters) &&
               bounded(dst, info) && bounded(input, info) && bounded(bias, info) &&
               (dst->ne[0] + 255) / 256 <= info.max_group_count[0] && ggml_nrows(dst) <= info.max_group_count[1];
    }

    static bool swiglu_supports(ggml_backend_dev_t device, const ggml_tensor* dst, void*) {
        return sd_ggml_swiglu_bias_describe(dst) && glu_supported(device, dst, dst->src[0], dst->src[1]);
    }

    static int match_geglu(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void*) {
        auto* g = const_cast<ggml_cgraph*>(graph);
        if (first + 1 >= ggml_graph_n_nodes(g))
            return 0;
        const auto* add = ggml_graph_node(g, first);
        const auto* glu = ggml_graph_node(g, first + 1);
        if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_GEGLU || glu->op_params[1] != 1 ||
            glu->src[0] != add || glu->src[1] || glu->view_src || glu->data || glu->buffer ||
            add->view_src || add->type != GGML_TYPE_F32)
            return 0;
        const auto* input = add->src[0];
        const auto* bias  = add->src[1];
        return input->ne[0] == 2 * glu->ne[0] && bias->ne[0] == input->ne[0] && ggml_is_vector(bias) &&
                       ggml_are_same_shape(add, input) && glu_supported(device, glu, input, bias)
                   ? 2 : 0;
    }

    static ggml_status glu_execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, void*, void*) {
        const auto* service                      = api(ggml_backend_get_device(e->backend));
        const auto* dst                          = nodes[count - 1];
        const ggml_ext_vulkan_binding bindings[] = {{nodes[0]->src[0]}, {nodes[0]->src[1]}, {dst}};
        ggml_ext_vulkan_buffer_info buffers[3];
        if (!service)
            return GGML_STATUS_FAILED;
        for (int i = 0; i < 3; ++i)
            if (!service->buffer_info(e->backend, &bindings[i], &buffers[i]))
                return GGML_STATUS_FAILED;
        const GLUParameters p{uint32_t(dst->ne[0]), buffers[0].shader_offset / 4,
                              buffers[1].shader_offset / 4, buffers[2].shader_offset / 4};
        const uint32_t groups[] = {(p.columns + 255) / 256, uint32_t(ggml_nrows(dst)), 1};
        const uint32_t geglu    = dst->op == GGML_OP_GLU;
        const ggml_ext_vulkan_pipeline pipeline{geglu ? "sd.geglu_bias.vulkan" : "sd.swiglu_bias.vulkan",
                                                sd_vulkan_shaders::swiglu_bias, sizeof(sd_vulkan_shaders::swiglu_bias),
                                                3, sizeof(p), &geglu, 1};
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
    desc.execute   = sd_vulkan_vae::glu_execute;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    desc.name      = "sd.vae_frame_norm.vulkan.v1";
    desc.custom_op = sd_ggml_vae_frame_norm_op();
    desc.supports  = sd_vulkan_vae::frame_norm_supports;
    desc.execute   = sd_vulkan_vae::frame_norm_execute;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    desc.name      = "sd.audio_activation1d.vulkan.v1";
    desc.custom_op = sd_ggml_audio_activation1d_op();
    desc.supports  = sd_vulkan_vae::audio_supports;
    desc.execute   = sd_vulkan_vae::audio_execute;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    desc.name      = "sd.geglu_bias.vulkan.v1";
    desc.op        = GGML_OP_ADD;
    desc.custom_op = nullptr;
    desc.supports  = nullptr;
    desc.match     = sd_vulkan_vae::match_geglu;
    desc.execute   = sd_vulkan_vae::glu_execute;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
}
