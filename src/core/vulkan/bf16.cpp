#include "core/ggml_extend_backend.h"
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

    static bool available(ggml_backend_dev_t dev) {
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

    static int match_swiglu(ggml_backend_dev_t dev, const ggml_cgraph* graph, int first, void*) {
        auto* g = const_cast<ggml_cgraph*>(graph);
        if (first + 1 >= ggml_graph_n_nodes(g))
            return 0;
        const auto* mat = ggml_graph_node(g, first);
        const auto* glu = ggml_graph_node(g, first + 1);
        if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU ||
            glu->src[0] != mat || glu->src[1] || glu->op_params[1] || glu->view_src ||
            glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) || !ggml_is_matrix(glu) ||
            glu->ne[0] != mat->ne[0] / 2 || glu->ne[1] != mat->ne[1] || !supports(dev, mat, nullptr))
            return 0;
        ggml_ext_vulkan_device_info info;
        if (!api(dev)->device_info(dev, &info) || info.fusion_disabled ||
            reinterpret_cast<uintptr_t>(glu->data) % info.buffer_alignment)
            return 0;
        return 2;
    }

    static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* bytes, void*) {
        *bytes = ggml_nbytes(nodes[0]->src[1]) / 2;
        return GGML_STATUS_SUCCESS;
    }

    static void destroy(void*, void*) {}

    static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, void*, void*) {
        using namespace sd_vulkan_shaders;
        const auto* service                         = api(ggml_backend_get_device(e->backend));
        const auto* dst                             = nodes[count - 1];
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

        const uint32_t constants[]               = {pc.k % 2048 == 0 ? 8u : 4u, count == 2 ? 1u : 0u};
        const ggml_ext_vulkan_binding bindings[] = {{w}, packed, {dst}};
        const ggml_ext_vulkan_pipeline pipeline  = {"sd.matmul_bf16_cm1_amd.vulkan", mul_mat_bf16_cm1_amd, sizeof(mul_mat_bf16_cm1_amd),
                                                    3, sizeof(pc), constants, 2, 64, true};
        const uint32_t groups[]                  = {uint32_t(w->ne[1] / 128), (pc.rows + 127) / 128, 1};
        return service->dispatch(e->backend, &pipeline, bindings, &pc, groups);
    }
}

void sd_ggml_register_vulkan_bf16(ggml_backend_dev_t device) {
    using namespace sd_vulkan_bf16;
    if (!available(device))
        return;
    ggml_ext_kernel_desc desc = {};
    desc.abi_version          = GGML_EXT_ABI_VERSION;
    desc.name                 = "sd.matmul_bf16_cm1_amd.vulkan.v1";
    desc.op                   = GGML_OP_MUL_MAT;
    desc.priority             = 200;
    desc.supports             = supports;
    desc.preferred            = supports;
    desc.match                = match_swiglu;
    desc.prepare              = prepare;
    desc.execute              = execute;
    desc.destroy              = destroy;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
}
