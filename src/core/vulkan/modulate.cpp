#include "modulate.h"
#include <algorithm>
#include <climits>
#include "core/ggml_extensions.h"
#include "core/indexed_modulation.h"
#include "gated_residual.h"
#include "ggml-ext-vulkan.h"

namespace sd_vulkan_modulate {
    struct Parameters {
        uint32_t ne[4], scale_ne[4], shift_ne[4];
        uint32_t x_stride[4], scale_stride[4], shift_stride[4];
        uint32_t offsets[4];
        uint32_t count, has_shift;
    };
    static_assert(sizeof(Parameters) == 120, "Modulate push constant layout mismatch");

    static const ggml_ext_vulkan_api* api(ggml_backend_dev_t device) {
        auto query = reinterpret_cast<ggml_ext_vulkan_api_fn>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(device), "ggml_ext_vulkan_v1"));
        return query ? query() : nullptr;
    }

    static bool supports(ggml_backend_dev_t device, const ggml_tensor* node, void*) {
        const auto* service = api(device);
        ggml_ext_vulkan_device_info info;
        if (!service || !service->device_info(device, &info) || !sd_ggml_modulate_describe(node) ||
            info.max_group_size[0] < 256 || info.max_group_invocations < 256 || info.max_push_constants < sizeof(Parameters) || ggml_nelements(node) > UINT32_MAX - 255) {
            return false;
        }
        const ggml_tensor* tensors[] = {node, node->src[0], node->src[1], node->src[2]};
        for (const auto* t : tensors) {
            if (!t) {
                continue;
            }
            size_t offset     = 0;
            const auto* owner = t;
            while (!owner->data && owner->view_src) {
                offset += owner->view_offs;
                owner = owner->view_src;
            }
            if ((reinterpret_cast<uintptr_t>(owner->data) + offset) % 4 ||
                ggml_nbytes(t) > info.max_buffer_range - (info.buffer_alignment - 1)) {
                return false;
            }
            for (int d = 0; d < 4; ++d) {
                if (t->nb[d] / 4 > UINT32_MAX || t->ne[d] > UINT32_MAX) {
                    return false;
                }
            }
        }
        return (uint64_t(ggml_nelements(node)) + 255) / 256 <= uint64_t(info.max_group_count[0]) * info.max_group_count[1];
    }

    static bool supports_rows(ggml_backend_dev_t device, const ggml_tensor* dst, const ggml_tensor* x, const ggml_tensor* table, const ggml_tensor* other, const ggml_tensor* ids) {
        ggml_ext_vulkan_device_info info;
        if (!api(device)->device_info(device, &info) || (!ids && info.fusion_disabled) ||
            info.max_group_size[0] < 256 || info.max_group_invocations < 256 ||
            dst->ne[0] % 4 || table->nb[1] % 16 || table->nb[1] / 16 > UINT32_MAX ||
            (dst->ne[0] / 4 + 255) / 256 > info.max_group_count[0] || dst->ne[1] > info.max_group_count[1])
            return false;
        const ggml_tensor* tensors[] = {dst, x, table, other, ids};
        for (const auto* t : tensors) {
            if (!t)
                continue;
            if (ggml_nbytes(t) > info.max_buffer_range)
                return false;
            size_t offset = 0;
            while (!t->data && t->view_src) {
                offset += t->view_offs;
                t = t->view_src;
            }
            if ((reinterpret_cast<uintptr_t>(t->data) + offset) % info.buffer_alignment)
                return false;
        }
        return true;
    }

    static bool supports_indexed(ggml_backend_dev_t device, const ggml_tensor* node, void*) {
        return supports_rows(device, node, node->src[0], node->src[1], node->src[2], node->src[3]);
    }

    static int match_residual(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void*) {
        auto* g = const_cast<ggml_cgraph*>(graph);
        if (first + 1 >= ggml_graph_n_nodes(g))
            return 0;
        const auto* mul = ggml_graph_node(g, first);
        const auto* add = ggml_graph_node(g, first + 1);
        if (add->op != GGML_OP_ADD || add->src[1] != mul || mul->view_src || add->view_src ||
            !ggml_is_matrix(add) || add->ne[1] < 256 ||
            !ggml_are_same_shape(add, mul) || !ggml_are_same_shape(add, add->src[0]) ||
            !ggml_are_same_shape(add, mul->src[0]) || mul->src[1]->ne[0] != add->ne[0] ||
            ggml_nelements(mul->src[1]) != add->ne[0])
            return 0;
        const ggml_tensor* tensors[] = {mul->src[0], mul->src[1], mul, add->src[0], add};
        for (const auto* t : tensors)
            if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t))
                return 0;
        return supports_rows(device, add, mul->src[0], mul->src[1], add->src[0], nullptr) ? 2 : 0;
    }

    static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int count, void**, size_t* bytes, void*) {
        *bytes = count == 2 ? ggml_nbytes(nodes[1]) : sd_ggml_modulate_workspace_size(nodes[0]);
        return GGML_STATUS_SUCCESS;
    }

    static void destroy(void*, void*) {}

    static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int n_nodes, void*, void*) {
        auto device         = ggml_backend_get_device(e->backend);
        const auto* service = api(device);
        ggml_ext_vulkan_device_info info;
        if (!service || !service->device_info(device, &info)) {
            return GGML_STATUS_FAILED;
        }
        const auto* dst                    = nodes[n_nodes - 1];
        const auto* ids                    = nodes[0]->src[3];
        const bool residual                = n_nodes == 2 || ggml_ext_op_get(dst) == sd_ggml_indexed_modulation_op(true);
        const auto* x                      = nodes[0]->src[0];
        const auto* scale                  = nodes[0]->src[1];
        const auto* shift                  = n_nodes == 2 ? dst->src[0] : dst->src[2];
        ggml_ext_vulkan_binding bindings[] = {{x}, {scale}, {shift ? shift : scale}, {dst}, {ids ? ids : scale}};
        ggml_ext_vulkan_buffer_info buffers[5];
        const int n = ids ? 5 : 4;
        for (int i = 0; i < n; ++i) {
            if (!service->buffer_info(e->backend, &bindings[i], &buffers[i])) {
                return GGML_STATUS_FAILED;
            }
        }
        bool alias = false;
        for (int i = 0; i < n; ++i) {
            // Values and residuals can be updated in place. Tables and indices are shared.
            const bool elementwise = (i == 0 && (residual || ids)) || (i == 2 && residual);
            if (i == 3 || (elementwise && buffers[i].offset == buffers[3].offset))
                continue;
            alias |= buffers[i].storage == buffers[3].storage && buffers[i].offset < buffers[3].offset + buffers[3].size &&
                     buffers[3].offset < buffers[i].offset + buffers[i].size;
        }
        const auto destination = bindings[3];
        if (alias) {
            bindings[3] = {nullptr, e->workspace, 0, ggml_nbytes(dst)};
            if (!service->buffer_info(e->backend, &bindings[3], &buffers[3])) {
                return GGML_STATUS_FAILED;
            }
        }
        if (residual || ids) {
            using namespace sd_vulkan_shaders;
            const uint32_t stride                   = uint32_t(dst->ne[0] / 4);
            const uint32_t grid[]                   = {(stride + 255) / 256, uint32_t(dst->ne[1]), 1};
            const uint32_t pc[]                     = {stride, uint32_t(scale->nb[1] / 16), uint32_t(scale->ne[1])};
            const uint32_t constants[]              = {ids != nullptr, residual};
            const ggml_ext_vulkan_pipeline pipeline = {"sd.gated_residual.vulkan", gated_residual, sizeof(gated_residual),
                                                       5, sizeof(pc), constants, 2, 0, false};
            auto status                             = service->dispatch(e->backend, &pipeline, bindings, pc, grid);
            if (status == GGML_STATUS_SUCCESS && alias)
                status = service->copy(e->backend, &bindings[3], &destination);
            return status;
        }
        Parameters p = {};
        p.count      = uint32_t(ggml_nelements(dst));
        p.has_shift  = shift != nullptr;
        for (int d = 0; d < 4; ++d) {
            p.ne[d]           = uint32_t(x->ne[d]);
            p.scale_ne[d]     = uint32_t(scale->ne[d]);
            p.shift_ne[d]     = shift ? uint32_t(shift->ne[d]) : 1;
            p.x_stride[d]     = uint32_t(x->nb[d] / 4);
            p.scale_stride[d] = uint32_t(scale->nb[d] / 4);
            p.shift_stride[d] = shift ? uint32_t(shift->nb[d] / 4) : 0;
            p.offsets[d]      = buffers[d].shader_offset / 4;
        }
        const uint32_t count              = (p.count + 255) / 256;
        const uint32_t width              = std::min(count, info.max_group_count[0]);
        const uint32_t groups[]           = {width, (count + width - 1) / width, 1};
        ggml_ext_vulkan_pipeline pipeline = {};
        pipeline.name                     = "sd.modulate.vulkan";
        pipeline.spirv                    = sd_vulkan_shaders::modulate;
        pipeline.spirv_size               = sizeof(sd_vulkan_shaders::modulate);
        pipeline.binding_count            = 4;
        pipeline.push_constant_size       = sizeof(Parameters);
        auto status                       = service->dispatch(e->backend, &pipeline, bindings, &p, groups);
        if (status == GGML_STATUS_SUCCESS && alias) {
            status = service->copy(e->backend, &bindings[3], &destination);
        }
        return status;
    }
}

void sd_ggml_register_vulkan_modulate(ggml_backend_dev_t device) {
    if (!sd_vulkan_modulate::api(device)) {
        return;
    }
    ggml_ext_kernel_desc desc = {};
    desc.abi_version          = GGML_EXT_ABI_VERSION;
    desc.name                 = "sd.modulate.vulkan.v1";
    desc.op                   = GGML_OP_CUSTOM;
    desc.custom_op            = sd_ggml_modulate_op();
    desc.priority             = 100;
    desc.supports             = sd_vulkan_modulate::supports;
    desc.prepare              = sd_vulkan_modulate::prepare;
    desc.destroy              = sd_vulkan_modulate::destroy;
    desc.execute              = sd_vulkan_modulate::execute;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    desc.supports = sd_vulkan_modulate::supports_indexed;
    for (bool residual : {false, true}) {
        desc.name      = residual ? "sd.indexed_residual.vulkan.v1" : "sd.indexed_modulate.vulkan.v1";
        desc.custom_op = sd_ggml_indexed_modulation_op(residual);
        GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    }
    desc.name      = "sd.gated_residual.vulkan.v1";
    desc.op        = GGML_OP_MUL;
    desc.custom_op = nullptr;
    desc.supports  = nullptr;
    desc.match     = sd_vulkan_modulate::match_residual;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
}
