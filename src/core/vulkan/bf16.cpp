#include "core/ggml_compat.h"
#include "core/ggml_extend_backend.h"
#include "core/indexed_modulation.h"
#include "ggml-ext-vulkan.h"
#include "mul_mat_bf16_cm1_amd.h"
#include "pack_bf16.h"

#include <cstdint>
#include <initializer_list>

namespace sd_vulkan_bf16 {
    struct Parameters {
        uint32_t cols, rows, k;
    };

    static const ggml_ext_vulkan_api* api(ggml_backend_dev_t dev) {
        auto query = reinterpret_cast<ggml_ext_vulkan_api_fn>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(dev), "ggml_ext_vulkan_v1"));
        return query ? query() : nullptr;
    }

    static bool available(ggml_backend_dev_t dev, bool* large_tile = nullptr) {
        if (sizeof(sd_vulkan_shaders::mul_mat_bf16_cm1_amd) <= 4 || !sd_backend_is_amd_vulkan(dev))
            return false;
        const auto* service = api(dev);
        ggml_ext_vulkan_device_info info;
        if (!service || !service->device_info(dev, &info) || !info.full_subgroups || !info.subgroup_size_control ||
            info.subgroup_min_size > 64 || info.subgroup_max_size < 64 ||
            info.max_group_size[0] < 256 || info.max_group_invocations < 256)
            return false;
        auto query          = reinterpret_cast<ggml_ext_vulkan_compute_api_fn>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(dev), "ggml_ext_vulkan_compute_v1"));
        const auto* compute = query ? query() : nullptr;
        ggml_ext_vulkan_compute_info properties;
        // Two padded 128x64 BF16 tiles and four 16x16 FP32 tail tiles.
        if (!compute || !compute->properties(dev, &properties) || properties.shared_memory < 40 * 1024)
            return false;
        if (large_tile) {
            // Two padded 256x32 BF16 tiles and eight 16x16 FP32 tail tiles.
            *large_tile = info.max_group_size[0] >= 512 && info.max_group_invocations >= 512 &&
                          properties.shared_memory >= 48 * 1024;
        }
        ggml_ext_vulkan_matrix_properties prop;
        for (uint32_t i = 0; compute->matrix_properties(dev, i, &prop); ++i) {
            if (!prop.flexible && !prop.workgroup_scope && !prop.saturating &&
                prop.a == GGML_TYPE_BF16 && prop.b == GGML_TYPE_BF16 &&
                prop.accumulator == GGML_TYPE_F32 && prop.result == GGML_TYPE_F32 &&
                prop.m == 16 && prop.n == 16 && prop.k == 16)
                return true;
        }
        return false;
    }

    static bool supports(ggml_backend_dev_t dev, const ggml_tensor* dst, void*) {
        const auto* w = dst->src[0];
        const auto* x = dst->src[1];
        if (!w || !x || dst->src[2] || w->type != GGML_TYPE_BF16 || x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            w->ne[0] != x->ne[0] || w->ne[1] != dst->ne[0] || x->ne[1] != dst->ne[1] ||
            w->ne[0] < 1024 || w->ne[0] % 32 || w->ne[1] < 1024 || w->ne[1] % 128 || x->ne[1] < 256)
            return false;
        const auto prec = ggml_prec_get_src(dst, 1);
        if (prec != GGML_PREC_UNDEFINED && prec != GGML_PREC_BF16)
            return false;
        ggml_ext_vulkan_device_info info;
        if (!api(dev)->device_info(dev, &info) || w->ne[1] / 128 > info.max_group_count[0] ||
            (w->ne[0] / 4 + 255) / 256 > info.max_group_count[0] || x->ne[1] > info.max_group_count[1])
            return false;
        for (const auto* t : {w, x, dst}) {
            if (!ggml_is_matrix(t) || !ggml_is_contiguous(t) || ggml_nbytes(t) > info.max_buffer_range)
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

    static bool can_gate(ggml_backend_dev_t dev, const ggml_tensor* mat, const ggml_tensor* dst) {
        if (ggml_ext_op_get(dst) != sd_ggml_indexed_modulation_op(true) || dst->src[0] != mat ||
            dst->view_src || sd_ggml_modulate_workspace_size(dst) || dst->src[1]->ne[1] <= 0 ||
            dst->src[1]->nb[1] % 16 || dst->src[1]->ne[1] > UINT32_MAX || dst->src[1]->nb[1] / 4 > UINT32_MAX)
            return false;
        ggml_ext_vulkan_device_info info;
        if (!api(dev)->device_info(dev, &info) || info.fusion_disabled ||
            reinterpret_cast<uintptr_t>(dst->data) % info.buffer_alignment)
            return false;
        if (dst->data) {
            const auto* weight = mat->src[0];
            while (weight->view_src)
                weight = weight->view_src;
            if (weight->data && (!weight->buffer || weight->buffer == dst->buffer))
                return false;
        }
        for (const auto* t : {dst->src[1], dst->src[2], dst->src[3]}) {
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

    static int match(ggml_backend_dev_t dev, const ggml_cgraph* graph, int first, void*) {
        auto* g = const_cast<ggml_cgraph*>(graph);
        if (first + 1 >= ggml_graph_n_nodes(g))
            return 0;
        const auto* mat = ggml_graph_node(g, first);
        const auto* glu = ggml_graph_node(g, first + 1);
        if (can_gate(dev, mat, glu) && supports(dev, mat, nullptr))
            return 2;
        if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU ||
            glu->src[0] != mat || glu->src[1] || glu->op_params[1] || glu->view_src ||
            glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) || !ggml_is_matrix(glu) ||
            glu->ne[0] != mat->ne[0] / 2 || glu->ne[1] != mat->ne[1] || !supports(dev, mat, nullptr))
            return 0;
        ggml_ext_vulkan_device_info info;
        if (!api(dev)->device_info(dev, &info) || info.fusion_disabled ||
            reinterpret_cast<uintptr_t>(glu->data) % info.buffer_alignment)
            return 0;
        // ggml rejects an illegal match without retrying its shorter prefixes.
        const auto can_extend = [&](const ggml_tensor* intermediate, int next) {
            return next < ggml_graph_n_nodes(g) && (ggml_graph_node(g, next)->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                   !(intermediate->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_graph_use_count(graph, intermediate) == 1;
        };
        if (can_extend(glu, first + 2)) {
            const auto* down = ggml_graph_node(g, first + 2);
            if (down->op == GGML_OP_MUL_MAT && down->src[1] == glu && !down->data && !down->buffer && !down->view_src &&
                supports(dev, down, nullptr) && (ggml_nbytes(mat->src[1]) / 2) % info.buffer_alignment == 0 &&
                (ggml_nbytes(mat->src[1]) + ggml_nbytes(glu)) / 2 <= info.max_buffer_range)
                return can_extend(down, first + 3) && can_gate(dev, down, ggml_graph_node(g, first + 3)) ? 4 : 3;
        }
        return 2;
    }

    static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int count, void**, size_t* bytes, void*) {
        *bytes = ggml_nbytes(nodes[0]->src[1]) / 2;
        if (count >= 3)
            *bytes += ggml_nbytes(nodes[1]) / 2;
        return GGML_STATUS_SUCCESS;
    }

    static void destroy(void*, void*) {}

    template <bool LargeTile>
    static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, void*, void*) {
        using namespace sd_vulkan_shaders;
        const auto* service                         = api(ggml_backend_get_device(e->backend));
        const auto* dst                             = nodes[count == 1 ? 0 : 1];
        const auto* residual                        = ggml_ext_op_get(nodes[count - 1]) == sd_ggml_indexed_modulation_op(true) ? nodes[count - 1] : nullptr;
        const auto* w                               = nodes[0]->src[0];
        const auto* x                               = nodes[0]->src[1];
        const Parameters pc                         = {uint32_t(dst->ne[0]), uint32_t(x->ne[1]), uint32_t(w->ne[0])};
        const uint32_t stride                       = pc.k / 4;
        const ggml_ext_vulkan_binding packed        = {nullptr, e->workspace, 0, ggml_nbytes(x) / 2};
        const ggml_ext_vulkan_binding pack_inputs[] = {{x}, packed};
        const ggml_ext_vulkan_pipeline pack         = {"sd.pack_bf16.vulkan", pack_bf16, sizeof(pack_bf16),
                                                       2, sizeof(stride), nullptr, 0, 0, false};
        const uint32_t grid[]                       = {(stride + 255) / 256, pc.rows, 1};
        auto status                                 = service->dispatch(e->backend, &pack, pack_inputs, &stride, grid);
        if (status != GGML_STATUS_SUCCESS)
            return status;

        auto multiply = [&](const ggml_tensor* weight, ggml_ext_vulkan_binding input, ggml_ext_vulkan_binding output,
                            const Parameters& params, bool swiglu, bool pack_output) {
            const auto* gate                         = pack_output ? nullptr : residual;
            const bool large                         = LargeTile && params.rows >= 2048 && weight->ne[1] % 256 == 0 && params.k % 2048 != 0;
            const uint32_t tile                      = large ? 256 : 128;
            const uint32_t constants[]               = {params.k % 2048 == 0 ? 8u : 4u, uint32_t(swiglu), uint32_t(pack_output),
                                                        gate ? uint32_t(gate->src[1]->nb[1] / 4) : 0, gate ? uint32_t(gate->src[1]->ne[1]) : 0, 2 * tile};
            const ggml_ext_vulkan_binding bindings[] = {{weight}, input, output, {gate ? gate->src[1] : weight},
                                                        {gate ? gate->src[2] : weight}, {gate ? gate->src[3] : weight}};
            const ggml_ext_vulkan_pipeline pipeline  = {"sd.matmul_bf16_cm1_amd.vulkan", mul_mat_bf16_cm1_amd, sizeof(mul_mat_bf16_cm1_amd),
                                                        6, sizeof(params), constants, 6, 64, true};
            const uint32_t groups[]                  = {uint32_t(weight->ne[1] / tile), (params.rows + tile - 1) / tile, 1};
            return service->dispatch(e->backend, &pipeline, bindings, &params, groups);
        };
        if (count < 3)
            return multiply(w, packed, {dst}, pc, count == 2 && !residual, false);

        const ggml_ext_vulkan_binding hidden = {nullptr, e->workspace, ggml_nbytes(x) / 2, ggml_nbytes(dst) / 2};
        status                               = multiply(w, packed, hidden, pc, true, true);
        if (status != GGML_STATUS_SUCCESS)
            return status;
        const auto* down = nodes[2];
        return multiply(down->src[0], hidden, {nodes[count - 1]}, {uint32_t(down->ne[0]), pc.rows, pc.cols}, false, false);
    }
}

bool sd_ggml_vulkan_bf16_swiglu_supported(ggml_backend_dev_t device, const ggml_tensor* projected) {
    using namespace sd_vulkan_bf16;
    ggml_ext_vulkan_device_info info;
    return projected->op == GGML_OP_MUL_MAT && available(device) && api(device)->device_info(device, &info) &&
           !info.fusion_disabled && supports(device, projected, nullptr);
}

void sd_ggml_register_vulkan_bf16(ggml_backend_dev_t device) {
    using namespace sd_vulkan_bf16;
    bool large_tile = false;
    if (!available(device, &large_tile))
        return;
    ggml_ext_kernel_desc desc = {};
    desc.abi_version          = GGML_EXT_ABI_VERSION;
    desc.name                 = "sd.matmul_bf16_cm1_amd.vulkan.v1";
    desc.op                   = GGML_OP_MUL_MAT;
    desc.priority             = 200;
    desc.supports             = supports;
    desc.preferred            = supports;
    desc.match                = match;
    desc.prepare              = prepare;
    desc.execute              = large_tile ? execute<true> : execute<false>;
    desc.destroy              = destroy;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
}
