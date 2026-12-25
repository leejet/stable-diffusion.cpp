#include "core/ggml_compat.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_extensions.h"
#include "core/indexed_modulation.h"
#include "ggml-ext-vulkan.h"
#include "mul_mat_bf16_cm1_amd.h"
#include "mul_mat_f16_cm1_amd.h"
#include "pack_bf16.h"
#include "pack_f16.h"
#include "rms_pack_bf16.h"
#include "rms_pack_f16.h"
#include "shaders/rms_limits.h"

#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <numeric>

namespace sd_vulkan_bf16 {
    constexpr uint32_t tile_size = 128;

    struct Parameters {
        uint32_t cols, rows, k;
    };

    static const ggml_ext_vulkan_api* api(ggml_backend_dev_t dev) {
        auto query = reinterpret_cast<ggml_ext_vulkan_api_fn>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(dev), "ggml_ext_vulkan_v1"));
        return query ? query() : nullptr;
    }

    static bool available(ggml_backend_dev_t dev, ggml_type type, bool* large_tile = nullptr, bool* rms_pack = nullptr) {
        const bool fp16 = type == GGML_TYPE_F16;
        const auto size = fp16 ? sizeof(sd_vulkan_shaders::mul_mat_f16_cm1_amd) : sizeof(sd_vulkan_shaders::mul_mat_bf16_cm1_amd);
        if (size <= 4 || !sd_backend_is_amd_vulkan(dev))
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
        // Two padded 128x64 panels plus one FP32 or two FP16 tiles per wave.
        if (!compute || !compute->properties(dev, &properties) || properties.shared_memory < 40 * 1024 ||
            (fp16 && !info.float16))
            return false;
        if (rms_pack) {
            const auto rms_size = fp16 ? sizeof(sd_vulkan_shaders::rms_pack_f16) : sizeof(sd_vulkan_shaders::rms_pack_bf16);
            *rms_pack           = rms_size > 4 && properties.subgroup_arithmetic &&
                                  info.subgroup_min_size >= 32 && info.subgroup_max_size <= 64 &&
                                  info.max_group_size[0] >= SD_RMS_THREADS && info.max_group_invocations >= SD_RMS_THREADS;
        }
        if (large_tile) {
            // 128x64 activation and 256x64 weight panels with row padding, plus 8 KiB of scratch.
            *large_tile = info.max_group_size[0] >= 512 && info.max_group_invocations >= 512 &&
                          properties.shared_memory >= 62 * 1024;
        }
        ggml_ext_vulkan_matrix_properties prop;
        const auto acc = fp16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
        for (uint32_t i = 0; compute->matrix_properties(dev, i, &prop); ++i) {
            if (!prop.flexible && !prop.workgroup_scope && !prop.saturating &&
                prop.a == type && prop.b == type && prop.accumulator == acc && prop.result == acc &&
                prop.m == 16 && prop.n == 16 && prop.k == 16)
                return true;
        }
        return false;
    }

    static bool supports_mat(ggml_backend_dev_t dev, const ggml_tensor* dst, ggml_type type) {
        const auto* w = dst->src[0];
        const auto* x = dst->src[1];
        if (!w || !x || dst->src[2] || w->type != type || x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            w->ne[0] != x->ne[0] || w->ne[1] != dst->ne[0] || x->ne[1] != dst->ne[1] ||
            w->ne[0] % 32 || w->ne[1] % tile_size)
            return false;
        const auto prec = ggml_prec_get_src(dst, 1);
        const auto acc  = ggml_prec_get_acc(dst);
        if (prec != GGML_PREC_UNDEFINED && prec != (type == GGML_TYPE_F16 ? GGML_PREC_F16 : GGML_PREC_BF16))
            return false;
        if (type == GGML_TYPE_F16) {
            // Leave underfilled grids to native split-K to preserve the FP16 reduction order.
            constexpr int64_t min_full_tiles = 128;
            if ((acc != GGML_PREC_UNDEFINED && acc != GGML_PREC_F16) ||
                (dst->ne[0] / tile_size) * (dst->ne[1] / tile_size) < min_full_tiles)
                return false;
        } else if (w->ne[0] < 1024 || dst->ne[0] < 1024 || dst->ne[1] < 256) {
            return false;
        }
        ggml_ext_vulkan_device_info info;
        if (!api(dev)->device_info(dev, &info) || w->ne[1] / tile_size > info.max_group_count[0] ||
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

    static bool can_gate(const ggml_tensor* mat, const ggml_tensor* dst, const ggml_ext_vulkan_device_info& info) {
        if (ggml_ext_op_get(dst) != sd_ggml_indexed_modulation_op(true) || dst->src[0] != mat ||
            dst->view_src || sd_ggml_modulate_workspace_size(dst) || dst->src[1]->ne[1] <= 0 ||
            dst->src[1]->nb[1] % 16 || dst->src[1]->ne[1] > UINT32_MAX || dst->src[1]->nb[1] / 4 > UINT32_MAX)
            return false;
        if (reinterpret_cast<uintptr_t>(dst->data) % info.buffer_alignment)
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

    static bool can_extend(ggml_cgraph* g, int index) {
        const auto* node = ggml_graph_node(g, index);
        return index + 1 < ggml_graph_n_nodes(g) && (ggml_graph_node(g, index + 1)->flags & GGML_TENSOR_FLAG_COMPUTE) &&
               !(node->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_graph_use_count(g, node) == 1;
    }

    static bool plain_swiglu(const ggml_tensor* glu, const ggml_tensor* input, const ggml_ext_vulkan_device_info& info) {
        return glu->op == GGML_OP_GLU && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
               glu->src[0] == input && !glu->src[1] && !glu->op_params[1] && !glu->view_src &&
               glu->type == GGML_TYPE_F32 && ggml_is_contiguous(glu) && ggml_is_matrix(glu) &&
               glu->ne[0] == input->ne[0] / 2 && glu->ne[1] == input->ne[1] &&
               reinterpret_cast<uintptr_t>(glu->data) % info.buffer_alignment == 0;
    }

    static bool is_swiglu(const ggml_tensor* node) {
        return node->op == GGML_OP_GLU || ggml_ext_op_get(node) == sd_ggml_swiglu_bias_op();
    }

    // A projection can end at the matmul itself, a gate, a bias, a SwiGLU, or a scaled residual.
    static int projection_length(ggml_cgraph* g, int first, const ggml_ext_vulkan_device_info& info, bool allow_glu) {
        const auto* mat = ggml_graph_node(g, first);
        if (first + 1 >= ggml_graph_n_nodes(g) || ggml_graph_use_count(g, mat) != 1)
            return 1;
        const auto* out = ggml_graph_node(g, first + 1);
        if (out->src[0] != mat || !(out->flags & GGML_TENSOR_FLAG_COMPUTE))
            return 1;
        // An in-place final add propagates its output flag to the matmul.
        if ((mat->flags & GGML_TENSOR_FLAG_OUTPUT) && out->view_src != mat)
            return 1;
        if (can_gate(mat, out, info) || (allow_glu && plain_swiglu(out, mat, info)))
            return 2;
        const auto* bias = out->src[1];
        if (!bias || bias->view_src || reinterpret_cast<uintptr_t>(bias->data) % info.buffer_alignment ||
            reinterpret_cast<uintptr_t>(out->data) % info.buffer_alignment)
            return 1;
        if (allow_glu && !out->view_src && sd_ggml_swiglu_bias_describe(out))
            return 2;
        if (out->op != GGML_OP_ADD || (out->view_src && out->view_src != mat) || bias->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(bias) || bias->ne[0] != mat->ne[0] || ggml_nelements(bias) != mat->ne[0])
            return 1;
        if ((mat->flags & GGML_TENSOR_FLAG_OUTPUT) || !can_extend(g, first + 1))
            return 2;
        const auto* mul = ggml_graph_node(g, first + 2);
        if (allow_glu && plain_swiglu(mul, out, info))
            return 3;
        if (mul->op != GGML_OP_MUL || mul->src[0] != out || mul->view_src || !can_extend(g, first + 2))
            return 2;
        const auto* add = ggml_graph_node(g, first + 3);
        if (add->op != GGML_OP_ADD || add->src[1] != mul || add->view_src || !ggml_are_same_shape(mul->src[1], bias) ||
            !ggml_are_same_shape(add->src[0], mat) || !ggml_are_same_shape(add, mat))
            return 2;
        const ggml_tensor* tensors[] = {mul->src[1], add->src[0], add};
        for (const auto* t : tensors) {
            if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->view_src ||
                reinterpret_cast<uintptr_t>(t->data) % info.buffer_alignment)
                return 2;
        }
        return 4;
    }

    template <ggml_type Type>
    static bool supports(ggml_backend_dev_t dev, const ggml_tensor* dst, void*) {
        return supports_mat(dev, dst, Type);
    }

    template <ggml_type Type>
    static int match(ggml_backend_dev_t dev, const ggml_cgraph* graph, int first, void*) {
        auto* g         = const_cast<ggml_cgraph*>(graph);
        const auto* mat = ggml_graph_node(g, first);
        ggml_ext_vulkan_device_info info;
        if (!supports_mat(dev, mat, Type) || !api(dev)->device_info(dev, &info) || info.fusion_disabled)
            return 0;
        const int count = projection_length(g, first, info, true);
        const int last  = first + count - 1;
        const auto* glu = ggml_graph_node(g, last);
        if (!is_swiglu(glu) || !can_extend(g, last))
            return count;
        const auto* down = ggml_graph_node(g, last + 1);
        if (down->op != GGML_OP_MUL_MAT || down->src[1] != glu || !supports_mat(dev, down, Type))
            return count;
        const size_t packed = ggml_nbytes(mat->src[1]) / 2;
        if (packed % info.buffer_alignment || packed + ggml_nbytes(glu) / 2 > info.max_buffer_range)
            return count;
        const int tail = projection_length(g, last + 1, info, false);
        if (tail > 1 && (down->data || down->buffer || down->view_src) && ggml_graph_node(g, last + tail)->view_src != down)
            return count + 1;
        return count + tail;
    }

    template <ggml_type Type>
    static int match_rms(ggml_backend_dev_t dev, const ggml_cgraph* graph, int first, void*) {
        auto* g = const_cast<ggml_cgraph*>(graph);
        if (first + 2 >= ggml_graph_n_nodes(g))
            return 0;
        const auto* norm = ggml_graph_node(g, first);
        const auto* mul  = ggml_graph_node(g, first + 1);
        const auto* mat  = ggml_graph_node(g, first + 2);
        if (mul->op != GGML_OP_MUL || mul->src[0] != norm || mat->op != GGML_OP_MUL_MAT || mat->src[1] != mul ||
            norm->view_src || mul->view_src || !ggml_are_same_shape(norm, mul) ||
            ggml_graph_use_count(g, norm) != 1 || ggml_graph_use_count(g, mul) != 1 ||
            ((norm->flags | mul->flags) & GGML_TENSOR_FLAG_OUTPUT))
            return 0;
        // Smaller native reductions use a different summation order.
        const auto* x      = norm->src[0];
        const auto* weight = mul->src[1];
        ggml_ext_vulkan_device_info info;
        if (x->ne[0] <= SD_RMS_THREADS / 2 || x->ne[0] > SD_RMS_THREADS * SD_RMS_ITERATIONS ||
            ggml_nelements(weight) != x->ne[0] || weight->ne[0] != x->ne[0] ||
            !api(dev)->device_info(dev, &info) || x->ne[1] > info.max_group_count[0])
            return 0;
        for (const auto* t : {x, weight}) {
            if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->view_src ||
                reinterpret_cast<uintptr_t>(t->data) % info.buffer_alignment)
                return 0;
        }
        const int count = match<Type>(dev, graph, first + 2, nullptr);
        return count ? 2 + count : 0;
    }

    // Both the custom bias + SwiGLU and the separate add + GLU can feed the down projection.
    static int down_index(ggml_tensor* const* nodes, int count) {
        for (int i = 2; i < count; ++i) {
            if (nodes[i]->op == GGML_OP_MUL_MAT)
                return i;
        }
        return 0;
    }

    static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int count, void**, size_t* bytes, void*) {
        if (nodes[0]->op == GGML_OP_RMS_NORM) {
            nodes += 2;
            count -= 2;
        }
        *bytes         = ggml_nbytes(nodes[0]->src[1]) / 2;
        const int down = down_index(nodes, count);
        if (down)
            *bytes += ggml_nbytes(nodes[down - 1]) / 2;
        return GGML_STATUS_SUCCESS;
    }

    static void destroy(void*, void*) {}

    static ggml_status pack_input(const ggml_ext_execution_context* e, const ggml_ext_vulkan_api* service, const ggml_tensor* x, ggml_ext_vulkan_binding packed, bool fp16, const ggml_tensor* norm) {
        using namespace sd_vulkan_shaders;
        const uint32_t cols = uint32_t(x->ne[0]);
        const uint32_t rows = uint32_t(x->ne[1]);
        if (norm) {
            struct {
                uint32_t cols;
                float eps;
            } pc = {cols, 0.f};
            std::memcpy(&pc.eps, norm->op_params, sizeof(pc.eps));
            const uint32_t iters                     = (cols + SD_RMS_THREADS - 1) / SD_RMS_THREADS;
            const ggml_ext_vulkan_binding bindings[] = {{norm->src[0]}, {x->src[1]}, packed};
            const ggml_ext_vulkan_pipeline pipeline  = {fp16 ? "sd.rms_pack_f16.vulkan" : "sd.rms_pack_bf16.vulkan",
                                                        fp16 ? rms_pack_f16 : rms_pack_bf16,
                                                        fp16 ? sizeof(rms_pack_f16) : sizeof(rms_pack_bf16),
                                                        3, sizeof(pc), &iters, 1, 0, true};
            const uint32_t groups[]                  = {rows, 1, 1};
            return service->dispatch(e->backend, &pipeline, bindings, &pc, groups);
        }
        const uint32_t stride                    = cols / 4;
        const ggml_ext_vulkan_binding bindings[] = {{x}, packed};
        const ggml_ext_vulkan_pipeline pipeline  = {fp16 ? "sd.pack_f16.vulkan" : "sd.pack_bf16.vulkan",
                                                    fp16 ? pack_f16 : pack_bf16, fp16 ? sizeof(pack_f16) : sizeof(pack_bf16),
                                                    2, sizeof(stride), nullptr, 0, 0, false};
        const uint32_t groups[]                  = {(stride + 255) / 256, rows, 1};
        return service->dispatch(e->backend, &pipeline, bindings, &stride, groups);
    }

    template <bool LargeTile>
    static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, void*, void*) {
        using namespace sd_vulkan_shaders;
        const auto* norm = nodes[0]->op == GGML_OP_RMS_NORM ? nodes[0] : nullptr;
        if (norm) {
            nodes += 2;
            count -= 2;
        }
        const auto* service                  = api(ggml_backend_get_device(e->backend));
        const auto* x                        = nodes[0]->src[1];
        const auto* dst                      = nodes[count - 1];
        const bool fp16                      = nodes[0]->src[0]->type == GGML_TYPE_F16;
        const int down                       = down_index(nodes, count);
        const uint32_t rows                  = uint32_t(x->ne[1]);
        const ggml_ext_vulkan_binding packed = {nullptr, e->workspace, 0, ggml_nbytes(x) / 2};
        auto status                          = pack_input(e, service, x, packed, fp16, norm);
        if (status != GGML_STATUS_SUCCESS)
            return status;

        const uint32_t row_groups = (rows + tile_size - 1) / tile_size;
        auto tile_columns         = [&](int i) {
            // Small grids need more independent workgroups to hide memory latency.
            constexpr uint32_t wide             = 2 * tile_size;
            constexpr uint32_t max_small_groups = 16;
            const auto cols                     = nodes[i]->ne[0];
            return LargeTile && cols % wide == 0 && cols / wide * row_groups > max_small_groups ? wide : tile_size;
        };
        auto panel_vectors = [&](int i) {
            // With FP32 accumulators, keep narrow tiles small enough for more resident groups.
            return nodes[i]->src[0]->ne[0] % 64 == 0 && (fp16 || tile_columns(i) > tile_size) ? 8u : 4u;
        };
        auto project = [&](int i, ggml_ext_vulkan_binding input, ggml_ext_vulkan_binding output) {
            const auto* weight      = nodes[i]->src[0];
            const bool pack_output  = i == 0 && down != 0;
            const int end           = pack_output ? down : count;
            const auto* last        = nodes[end - 1];
            const bool glu          = is_swiglu(last);
            const bool scaled       = end == i + 4;
            const auto* gate        = ggml_ext_op_get(last) == sd_ggml_indexed_modulation_op(true) ? last : nullptr;
            const auto* bias        = end > i + 1 && !gate && nodes[i + 1]->op != GGML_OP_GLU ? nodes[i + 1]->src[1] : nullptr;
            const Parameters params = {uint32_t(weight->ne[1]) / (glu ? 2u : 1u), rows, uint32_t(weight->ne[0])};
            const uint32_t cols     = tile_columns(i);

            // Unroll complete panels only, keeping the original K reduction order.
            const uint32_t max_unroll     = fp16 ? 16u : 4u;
            const uint32_t vectors        = panel_vectors(i);
            const uint32_t panels         = std::gcd(max_unroll, params.k / (8 * vectors));
            const uint32_t output_vectors = pack_output ? panel_vectors(down) : 0;

            const uint32_t constants[]         = {vectors, uint32_t(glu), output_vectors, uint32_t(bias != nullptr),
                                                  2 * cols, panels, uint32_t(i != 0), uint32_t(scaled),
                                                  gate ? uint32_t(gate->src[1]->nb[1] / 4) : 0,
                                                  gate ? uint32_t(gate->src[1]->ne[1]) : 0};
            ggml_ext_vulkan_binding bindings[] = {{weight}, input, output, {weight}, {weight}, {weight}};
            if (bias) {
                bindings[3] = {bias};
                if (scaled) {
                    bindings[4] = {nodes[i + 2]->src[1]};
                    bindings[5] = {nodes[i + 3]->src[0]};
                }
            } else if (gate) {
                bindings[3] = {gate->src[1]};
                bindings[4] = {gate->src[2]};
                bindings[5] = {gate->src[3]};
            }
            const ggml_ext_vulkan_pipeline pipeline = {fp16 ? "sd.matmul_f16_cm1_amd.vulkan" : "sd.matmul_bf16_cm1_amd.vulkan",
                                                       fp16 ? mul_mat_f16_cm1_amd : mul_mat_bf16_cm1_amd,
                                                       fp16 ? sizeof(mul_mat_f16_cm1_amd) : sizeof(mul_mat_bf16_cm1_amd),
                                                       6, sizeof(params), constants, 10, 64, true};
            const uint32_t groups[]                 = {uint32_t(weight->ne[1] / cols), row_groups, 1};
            return service->dispatch(e->backend, &pipeline, bindings, &params, groups);
        };
        if (!down)
            return project(0, packed, {dst});

        const ggml_ext_vulkan_binding hidden = {nullptr, e->workspace, packed.size, ggml_nbytes(nodes[down - 1]) / 2};
        status                               = project(0, packed, hidden);
        return status == GGML_STATUS_SUCCESS ? project(down, hidden, {dst}) : status;
    }

    template <ggml_type Type>
    static void register_kernels(ggml_backend_dev_t device) {
        bool large_tile = false, rms_pack = false;
        if (!available(device, Type, &large_tile, &rms_pack))
            return;
        constexpr bool fp16       = Type == GGML_TYPE_F16;
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = fp16 ? "sd.matmul_f16_cm1_amd.vulkan.v1" : "sd.matmul_bf16_cm1_amd.vulkan.v1";
        desc.op                   = GGML_OP_MUL_MAT;
        desc.priority             = 200;
        desc.supports             = supports<Type>;
        desc.preferred            = supports<Type>;
        desc.match                = match<Type>;
        desc.prepare              = prepare;
        desc.execute              = large_tile ? execute<true> : execute<false>;
        desc.destroy              = destroy;
        GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
        if (rms_pack) {
            desc.name      = fp16 ? "sd.rms_matmul_f16_cm1_amd.vulkan.v1" : "sd.rms_matmul_bf16_cm1_amd.vulkan.v1";
            desc.op        = GGML_OP_RMS_NORM;
            desc.supports  = nullptr;
            desc.preferred = nullptr;
            desc.match     = match_rms<Type>;
            GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
        }
    }
}

bool sd_ggml_vulkan_cm1_swiglu_supported(ggml_backend_dev_t device, const ggml_tensor* projected) {
    using namespace sd_vulkan_bf16;
    if (projected->op != GGML_OP_MUL_MAT)
        return false;
    const auto type = projected->src[0]->type;
    ggml_ext_vulkan_device_info info;
    return (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16) && available(device, type) &&
           api(device)->device_info(device, &info) && !info.fusion_disabled && supports_mat(device, projected, type);
}

void sd_ggml_register_vulkan_bf16(ggml_backend_dev_t device) {
    sd_vulkan_bf16::register_kernels<GGML_TYPE_F16>(device);
    sd_vulkan_bf16::register_kernels<GGML_TYPE_BF16>(device);
}
