#include <algorithm>
#include <climits>
#include <cstring>
#include <iterator>
#include "core/ggml_compat.h"
#include "core/ggml_extensions.h"
#include "core/indexed_modulation.h"
#include "ggml-ext-vulkan.h"
#include "layer_norm.h"
#include "projection.hpp"
#include "rms_affine_pack_bf16.h"
#include "rms_affine_pack_f16.h"
#include "rms_modulate.h"
#include "rms_modulate_subgroup.h"
#include "shaders/rms_limits.h"

namespace sd_vulkan_rms_affine {
    struct Parameters {
        uint32_t ne[4], stride[4], offsets[6];
        float eps;
        uint32_t ne10, table_stride, table_rows;
    };
    static_assert(sizeof(Parameters) == 72, "RMS affine push constant layout");

    static const ggml_ext_vulkan_api* api(ggml_backend_dev_t device) {
        auto query = reinterpret_cast<ggml_ext_vulkan_api_fn>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(device), "ggml_ext_vulkan_v1"));
        return query ? query() : nullptr;
    }
    static bool use_subgroups(ggml_backend_dev_t device, const ggml_ext_vulkan_device_info& info) {
        if (!info.full_subgroups || (info.subgroup_size != 32 && info.subgroup_size != 64))
            return false;
        auto query          = reinterpret_cast<ggml_ext_vulkan_compute_api_fn>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(device), "ggml_ext_vulkan_compute_v1"));
        const auto* compute = query ? query() : nullptr;
        ggml_ext_vulkan_compute_info properties;
        return compute && compute->properties(device, &properties) && properties.subgroup_arithmetic;
    }
    static bool supported_width(const ggml_ext_vulkan_device_info& info, int64_t width) {
        // Native RMSNorm uses smaller reductions for rows of at most 256 elements.
        return width > SD_RMS_THREADS / 2 && width <= UINT32_MAX - (SD_RMS_THREADS - 1) &&
               info.max_group_size[0] >= SD_RMS_THREADS && info.max_group_invocations >= SD_RMS_THREADS;
    }
    static bool bounded(const ggml_tensor* t, const ggml_ext_vulkan_device_info& info) {
        if (!t || t->type != GGML_TYPE_F32 || t->nb[0] != 4 || ggml_nbytes(t) > info.max_buffer_range - (info.buffer_alignment - 1))
            return false;
        size_t offset     = 0;
        const auto* owner = t;
        while (!owner->data && owner->view_src) {
            offset += owner->view_offs;
            owner = owner->view_src;
        }
        if ((reinterpret_cast<uintptr_t>(owner->data) + offset) % 4)
            return false;
        for (int d = 0; d < 4; ++d)
            if (t->ne[d] > UINT32_MAX || t->nb[d] % 4 || t->nb[d] / 4 > UINT32_MAX)
                return false;
        return true;
    }
    struct LayerNormParameters {
        uint32_t columns, stride[3], offsets[4];
        float eps;
    };
    static_assert(sizeof(LayerNormParameters) == 36, "LayerNorm push constant layout");

    static int match_layer_norm(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void*) {
        auto* g = const_cast<ggml_cgraph*>(graph);
        if (first + 2 >= ggml_graph_n_nodes(g))
            return 0;
        const auto* norm = ggml_graph_node(g, first);
        const auto* mul  = ggml_graph_node(g, first + 1);
        const auto* add  = ggml_graph_node(g, first + 2);
        if (mul->op != GGML_OP_MUL || add->op != GGML_OP_ADD || mul->src[0] != norm || add->src[0] != mul ||
            norm->view_src || mul->view_src || add->view_src || add->data || add->buffer)
            return 0;
        const auto* service = api(device);
        ggml_ext_vulkan_device_info info;
        if (!service || !service->device_info(device, &info) || info.fusion_disabled ||
            info.max_group_size[0] < SD_RMS_THREADS || info.max_group_invocations < SD_RMS_THREADS ||
            info.max_push_constants < sizeof(LayerNormParameters))
            return 0;
        const auto* x = norm->src[0];
        if (!bounded(x, info) || ggml_is_empty(x) || !bounded(add, info) || !ggml_is_contiguous(add) || !ggml_are_same_shape(x, add) ||
            norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32)
            return 0;
        for (int i = 0; i < 3; ++i)
            if (x->ne[i + 1] > info.max_group_count[i])
                return 0;
        for (const auto* t : {mul->src[1], add->src[1]})
            if (t == norm || t == mul || !bounded(t, info) || !ggml_is_vector(t) || t->ne[0] != x->ne[0])
                return 0;
        if (first + 3 < ggml_graph_n_nodes(g) && x->ne[0] % 2 == 0 && ggml_graph_use_count(g, add) == 1 &&
            !(add->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            const auto* cast = ggml_graph_node(g, first + 3);
            if (sd_vulkan_bf16::half_cast(cast, add))
                return 4;
        }
        return 3;
    }

    static ggml_status execute_layer_norm(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, void*, void*) {
        const auto* service                      = api(ggml_backend_get_device(e->backend));
        const auto* x                            = nodes[0]->src[0];
        const ggml_ext_vulkan_binding bindings[] = {{x}, {nodes[1]->src[1]}, {nodes[2]->src[1]}, {nodes[count - 1]}};
        LayerNormParameters p                    = {};
        p.columns                                = uint32_t(x->ne[0]);
        std::memcpy(&p.eps, nodes[0]->op_params, sizeof(p.eps));
        uint32_t groups[3];
        for (int i = 0; i < 3; ++i) {
            groups[i]   = uint32_t(x->ne[i + 1]);
            p.stride[i] = uint32_t(x->nb[i + 1] / sizeof(float));
        }
        for (size_t i = 0; i < std::size(bindings); ++i) {
            ggml_ext_vulkan_buffer_info buffer;
            if (!service || !service->buffer_info(e->backend, bindings + i, &buffer))
                return GGML_STATUS_FAILED;
            p.offsets[i] = buffer.shader_offset / sizeof(float);
        }
        const uint32_t packed = count == 4;
        const ggml_ext_vulkan_pipeline pipeline{"sd.layer_norm.vulkan", sd_vulkan_shaders::layer_norm,
                                                sizeof(sd_vulkan_shaders::layer_norm), 4, sizeof(p), &packed, 1};
        return service->dispatch(e->backend, &pipeline, bindings, &p, groups);
    }

    static const ggml_tensor* other(const ggml_tensor* node, const ggml_tensor* input) {
        return node->src[0] == input ? node->src[1] : node->src[1] == input ? node->src[0]
                                                                            : nullptr;
    }
    struct Operation {
        const ggml_tensor* x;
        const ggml_tensor* weight;
        const ggml_tensor* scale;
        const ggml_tensor* shift;
        const ggml_tensor* output;
    };
    constexpr int modulation_count = 3;                     // RMS, weight, modulation
    constexpr int affine_count     = modulation_count + 1;  // Separate multiplication and addition
    constexpr int residual_count   = affine_count + 1;      // Extra residual addition

    static Operation describe(ggml_tensor* const* nodes, int count) {
        Operation op = {nodes[0]->src[0], other(nodes[1], nodes[0]), nullptr, nullptr, nodes[count - 1]};
        if (count == modulation_count) {
            op.scale = nodes[2]->src[1];
            op.shift = nodes[2]->src[2];
        } else if (count == affine_count) {
            op.scale = nodes[2]->src[1];
            op.shift = other(nodes[3], nodes[2]);
        } else if (count == residual_count) {
            op.scale = other(nodes[2], nodes[1]);
            op.shift = other(nodes[4], nodes[3]);
        }
        return op;
    }
    static int match_prefix(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, bool projection) {
        const auto* service = api(device);
        ggml_ext_vulkan_device_info info;
        auto* g = const_cast<ggml_cgraph*>(graph);
        if (!service || !service->device_info(device, &info) || info.fusion_disabled || first + 1 >= ggml_graph_n_nodes(g))
            return 0;
        ggml_tensor* nodes[residual_count] = {};
        const int available                = std::min(residual_count, ggml_graph_n_nodes(g) - first);
        for (int i = 0; i < available; ++i)
            nodes[i] = ggml_graph_node(g, first + i);
        if (nodes[0]->op != GGML_OP_RMS_NORM || nodes[1]->op != GGML_OP_MUL)
            return 0;
        const auto* x = nodes[0]->src[0];
        if (!bounded(x, info) || !supported_width(info, x->ne[0]) || available < modulation_count || !ggml_is_contiguous(x) ||
            x->ne[1] <= 1 || x->ne[1] > info.max_group_count[0] || x->ne[2] != 1 || x->ne[3] != 1)
            return 0;
        int count;
        const bool indexed = ggml_ext_op_get(nodes[2]) == sd_ggml_indexed_modulation_op(false);
        if ((indexed || sd_ggml_modulate_describe(nodes[2])) && nodes[2]->src[0] == nodes[1]) {
            count = modulation_count;
        } else if (available == residual_count && nodes[2]->op == GGML_OP_MUL && nodes[3]->op == GGML_OP_ADD &&
                   other(nodes[3], nodes[1]) == nodes[2] && nodes[4]->op == GGML_OP_ADD) {
            count = residual_count;
        } else if (projection && available >= affine_count && nodes[2]->op == GGML_OP_MUL && nodes[2]->src[0] == nodes[1] && nodes[3]->op == GGML_OP_ADD) {
            count = affine_count;
        } else {
            return 0;
        }
        const auto op = describe(nodes, count);
        if (!op.weight || !op.scale || (count >= affine_count && !op.shift) ||
            (count == affine_count && (op.scale == op.shift || op.weight == op.shift)))
            return 0;
        for (const auto* parameter : {op.weight, op.scale, op.shift}) {
            if (!parameter)
                continue;
            if (!bounded(parameter, info) || parameter->ne[0] != x->ne[0])
                return 0;
            const bool residual = count == affine_count && parameter == op.shift;
            if (residual && (!ggml_is_contiguous(parameter) || !ggml_are_same_shape(parameter, x)))
                return 0;
            if (!residual && (!indexed || parameter == op.weight) && (!ggml_is_contiguous(parameter) || ggml_nelements(parameter) != x->ne[0]))
                return 0;
            for (int i = 0; i < count; ++i)
                if (parameter == nodes[i] && !(residual && i == 1))
                    return 0;
        }
        for (int i = 0; i < count; ++i)
            if (!bounded(nodes[i], info) || !ggml_are_same_shape(nodes[i], x) || !ggml_is_contiguous(nodes[i]))
                return 0;
        return count;
    }
    static int match(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void*) {
        return match_prefix(device, graph, first, false);
    }
    int projection_prefix(ggml_backend_dev_t device, const ggml_cgraph* graph, int first) {
        return match_prefix(device, graph, first, true);
    }
    static void optimize(ggml_backend_dev_t device, ggml_cgraph* graph, void*) {
        const auto* service = api(device);
        ggml_ext_vulkan_device_info info;
        if (!service || !service->device_info(device, &info) || info.fusion_disabled)
            return;
        for (int i = 2; i < ggml_graph_n_nodes(graph); ++i) {
            const auto* node = ggml_graph_node(graph, i);
            if (!sd_ggml_modulate_describe(node) && node->op != GGML_OP_MUL)
                continue;
            const auto* weighted = node->src[0];
            if (!weighted || weighted->op != GGML_OP_MUL || !weighted->src[0] ||
                weighted->src[0]->op != GGML_OP_RMS_NORM || !supported_width(info, weighted->ne[0]))
                continue;
            for (int j = i - 2; j >= std::max(0, i - 32); --j) {
                if (ggml_graph_node(graph, j) == weighted->src[0] && ggml_graph_node(graph, j + 1) == weighted) {
                    if (j + 2 < i)
                        ggml_ext_graph_delay(graph, j, 2, i);
                    break;
                }
            }
        }
    }
    static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int count, void**, size_t* bytes, void*) {
        *bytes = ggml_nbytes(nodes[count - 1]);
        return GGML_STATUS_SUCCESS;
    }
    static void destroy(void*, void*) {}
    static ggml_status run(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, const ggml_ext_vulkan_binding* packed, bool fp16) {
        auto device         = ggml_backend_get_device(e->backend);
        const auto* service = api(device);
        ggml_ext_vulkan_device_info info;
        if (!service || !service->device_info(device, &info))
            return GGML_STATUS_FAILED;
        const auto op                      = describe(nodes, count);
        const auto* ids                    = count == modulation_count ? op.output->src[3] : nullptr;
        ggml_ext_vulkan_binding bindings[] = {{op.x}, {op.weight}, {op.output}, {op.scale}, {op.shift ? op.shift : op.scale}, {ids ? ids : op.scale}};
        const bool self_residual           = count == affine_count && op.shift == nodes[1];
        if (self_residual)
            bindings[4] = {op.scale};
        if (packed)
            bindings[2] = *packed;
        ggml_ext_vulkan_buffer_info buffers[6];
        const int n = 6;
        for (int i = 0; i < n; ++i)
            if (!service->buffer_info(e->backend, bindings + i, buffers + i))
                return GGML_STATUS_FAILED;
        bool alias = false;
        for (int i = 0; i < n; ++i)
            if (i != 2)
                alias |= buffers[i].storage == buffers[2].storage && buffers[i].offset < buffers[2].offset + buffers[2].size &&
                         buffers[2].offset < buffers[i].offset + buffers[i].size;
        const auto destination = bindings[2];
        if (packed && alias)
            return GGML_STATUS_FAILED;
        if (alias) {
            bindings[2] = {nullptr, e->workspace, 0, ggml_nbytes(op.output)};
            if (!service->buffer_info(e->backend, bindings + 2, buffers + 2))
                return GGML_STATUS_FAILED;
        }
        Parameters p = {};
        p.ne10       = uint32_t(op.weight->ne[0]);
        if (ids) {
            p.table_stride = uint32_t(op.scale->nb[1] / sizeof(float));
            p.table_rows   = uint32_t(op.scale->ne[1]);
        }
        for (int i = 0; i < 4; ++i) {
            p.ne[i]     = uint32_t(op.x->ne[i]);
            p.stride[i] = uint32_t(op.x->nb[i] / sizeof(float));
        }
        for (int i = 0; i < n; ++i)
            p.offsets[i] = buffers[i].shader_offset / sizeof(float);
        std::memcpy(&p.eps, nodes[0]->op_params, sizeof(p.eps));
        const uint32_t constants[]        = {uint32_t(op.shift != nullptr && !self_residual), 1u, uint32_t(count == affine_count && !self_residual)};
        ggml_ext_vulkan_pipeline pipeline = {};
        pipeline.name                     = "sd.rms_modulate.vulkan";
        pipeline.spirv                    = sd_vulkan_shaders::rms_modulate;
        pipeline.spirv_size               = sizeof(sd_vulkan_shaders::rms_modulate);
        if (packed) {
            using namespace sd_vulkan_shaders;
            pipeline.name           = fp16 ? "sd.rms_affine_pack_f16.vulkan" : "sd.rms_affine_pack_bf16.vulkan";
            pipeline.spirv          = fp16 ? rms_affine_pack_f16 : rms_affine_pack_bf16;
            pipeline.spirv_size     = fp16 ? sizeof(rms_affine_pack_f16) : sizeof(rms_affine_pack_bf16);
            pipeline.full_subgroups = true;
        } else if (use_subgroups(device, info)) {
            pipeline.name           = "sd.rms_modulate_subgroup.vulkan";
            pipeline.spirv          = sd_vulkan_shaders::rms_modulate_subgroup;
            pipeline.spirv_size     = sizeof(sd_vulkan_shaders::rms_modulate_subgroup);
            pipeline.full_subgroups = true;
        }
        pipeline.binding_count      = n;
        pipeline.push_constant_size = sizeof(p);
        pipeline.constants          = constants;
        pipeline.constant_count     = packed ? uint32_t(std::size(constants)) : 1;
        uint32_t groups[]           = {p.ne[1], std::min(p.ne[2], info.max_group_count[1]), std::min(p.ne[3], info.max_group_count[2])};
        auto status                 = service->dispatch(e->backend, &pipeline, bindings, &p, groups);
        if (status == GGML_STATUS_SUCCESS && alias)
            status = service->copy(e->backend, bindings + 2, &destination);
        return status;
    }
    static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, void*, void*) {
        return run(e, nodes, count, nullptr, false);
    }
    ggml_status pack(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, ggml_ext_vulkan_binding packed, bool fp16) {
        return run(e, nodes, count, &packed, fp16);
    }
}
void sd_ggml_register_vulkan_rms_affine(ggml_backend_dev_t device) {
    if (!sd_vulkan_rms_affine::api(device))
        return;
    ggml_ext_kernel_desc desc = {};
    desc.abi_version          = GGML_EXT_ABI_VERSION;
    desc.priority             = 150;
    desc.name                 = "sd.layer_norm.vulkan.v1";
    desc.op                   = GGML_OP_NORM;
    desc.match                = sd_vulkan_rms_affine::match_layer_norm;
    desc.execute              = sd_vulkan_rms_affine::execute_layer_norm;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    desc.name                 = "sd.rms_affine.vulkan.v1";
    desc.op                   = GGML_OP_RMS_NORM;
    desc.match                = sd_vulkan_rms_affine::match;
    desc.optimize             = sd_vulkan_rms_affine::optimize;
    desc.prepare              = sd_vulkan_rms_affine::prepare;
    desc.execute              = sd_vulkan_rms_affine::execute;
    desc.destroy              = sd_vulkan_rms_affine::destroy;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
}
