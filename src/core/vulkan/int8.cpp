#include <algorithm>
#include <array>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "core/ggml_extend_backend.h"
#include "core/ggml_extensions.h"
#include "core/indexed_modulation.h"
#include "decode_w4a8.h"
#include "fused_quantize_i8.h"
#include "fused_quantize_i8_register.h"
#include "ggml-ext-vulkan.h"
#include "i8_lora_merge.h"
#include "indexed_rms_convrot.h"
#include "modulate_convrot.h"
#include "mul_mat_i8_kv_cm2.h"
#include "mul_mat_i8_pair_cm2.h"
#include "mul_mat_i8_probe_cm2.h"
#include "mul_mat_i8_residual_cm1_amd.h"
#include "mul_mat_i8_residual_cm2.h"
#include "mul_mat_i8_residual_pair_cm2.h"
#include "mul_mat_i8_rope_cm2.h"
#include "mul_mat_i8_sage_q_cm2.h"
#include "mul_mat_i8_sage_v_cm2.h"
#include "mul_mat_i8_swiglu_cm1_amd.h"
#include "mul_mat_i8_swiglu_split_cm1_amd.h"
#include "mul_mat_i8_swiglu_split_cm2.h"
#include "mul_mat_i8_tensorwise.h"
#include "mul_mat_i8_tensorwise_cm1.h"
#include "mul_mat_i8_tensorwise_cm1_amd.h"
#include "mul_mat_i8_tensorwise_cm2.h"
#include "mul_mat_w4a4_convrot.h"
#include "mul_mat_w4a4_convrot_cm1_amd.h"
#include "mul_mat_w4a4_convrot_cm2.h"
#include "mul_mat_w4a4_convrot_decode_cm2.h"
#include "projection.hpp"
#include "quantize_i8_convrot.h"
#include "quantize_i8_convrot_h64.h"
#include "quantize_i8_convrot_register.h"
#include "quantize_i8_convrot_subgroup.h"
#include "quantize_i8_rowwise.h"
#include "quantize_i8_rowwise_subgroup.h"
#include "requantize_q2_k.h"
#include "requantize_q2_k_subgroup.h"
#include "requantize_q3_k.h"
#include "requantize_q3_k_subgroup.h"
#include "requantize_q4_0.h"
#include "requantize_q4_1.h"
#include "requantize_q4_k.h"
#include "requantize_q4_k_subgroup.h"
#include "requantize_q5_0.h"
#include "requantize_q5_1.h"
#include "requantize_q5_k.h"
#include "requantize_q5_k_subgroup.h"
#include "requantize_q6_k.h"
#include "requantize_q6_k_subgroup.h"
#include "requantize_q8.h"
#include "requantize_q8_k.h"
#include "requantize_q8_register.h"
#include "requantize_q8_subgroup.h"
#include "rms_modulate_convrot.h"
#include "rope.hpp"
#include "shaders/rms_limits.h"

#include <iterator>
#include "shaders/convrot_layout.h"
#include "shaders/wmma_layout.h"

namespace sd_vulkan_i8 {
    using namespace sd_vulkan_layout;
    static constexpr uint32_t i8_cm1_amd_shared(uint32_t vectors, bool swiglu = false, uint32_t tile = GEMM_TILE) {
        const uint32_t waves  = tile / GEMM_WAVE_COLS * GEMM_WAVE_ROWS;
        const uint32_t panels = (tile + tile) * (vectors + LDS_PAD_VECTORS) * I8_VECTOR_ELEMENTS;
        return panels + (swiglu ? 2 : 1) * waves * WMMA_ELEMENTS * sizeof(int32_t);
    }
    static constexpr uint32_t w4a4_shared       = 2 * (64 + 64) * (64 / 4 + 4) * 4;
    static constexpr uint32_t w4a4_large_shared = 2 * (64 + 128) * (64 / 4 + 4) * 4;
    struct Device {
        const ggml_ext_vulkan_api* api;
        ggml_ext_vulkan_device_info info;
        ggml_ext_vulkan_compute_info compute;
        bool subgroup, cm1_amd, cm2, cm2_small, amd, radv;
        bool w4a4_cm2;
        uint32_t cm_m, cm_n, cm_k;
    };
    static bool query_device_info(ggml_backend_dev_t dev, Device& d) {
        auto reg     = ggml_backend_dev_backend_reg(dev);
        auto query   = reinterpret_cast<ggml_ext_vulkan_api_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_vulkan_v1"));
        auto compute = reinterpret_cast<ggml_ext_vulkan_compute_api_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_vulkan_compute_v1"));
        d            = {};
        if (!query || !compute)
            return false;
        d.api                   = query();
        d.amd                   = sd_backend_is_amd_vulkan(dev);
        const char* description = ggml_backend_dev_description(dev);
        d.radv                  = d.amd && description && std::strstr(description, "RADV");
        auto service            = compute();
        if (!d.api->device_info(dev, &d.info) || !service->properties(dev, &d.compute))
            return false;
        const bool wave32 = d.info.subgroup_size == 32 ||
                            (d.info.subgroup_size_control && d.info.subgroup_min_size <= 32 && d.info.subgroup_max_size >= 32);
        d.subgroup        = wave32 && d.info.full_subgroups && d.info.subgroup_shuffle && d.compute.subgroup_arithmetic && d.info.max_group_invocations >= ROT_THREADS;
        ggml_ext_vulkan_matrix_properties prop;
        for (uint32_t i = 0; service->matrix_properties(dev, i, &prop); ++i) {
            if (prop.a != GGML_TYPE_I8 || prop.b != GGML_TYPE_I8 || prop.accumulator != GGML_TYPE_I32 || prop.result != GGML_TYPE_I32 || prop.saturating || !prop.m || !prop.n || !prop.k)
                continue;
            if (!prop.flexible && !prop.workgroup_scope && !d.cm_m && sizeof(sd_vulkan_shaders::mul_mat_i8_tensorwise_cm1) > 4) {
                d.cm_m = prop.m;
                d.cm_n = prop.n;
                d.cm_k = prop.k;
            }
            if (!prop.flexible && !prop.workgroup_scope && prop.m == WMMA_EDGE && prop.n == WMMA_EDGE && prop.k == WMMA_EDGE)
                d.cm1_amd = true;
            if (prop.flexible && prop.workgroup_scope && prop.invocations == 128 && 128 % prop.m == 0 && 64 % prop.n == 0 && 64 % prop.k == 0 && sizeof(sd_vulkan_shaders::mul_mat_i8_tensorwise_cm2) > 4) {
                d.cm2 = true;
                d.cm2_small |= 64 % prop.m == 0 && 32 % prop.n == 0;
            }
            if (prop.flexible && prop.workgroup_scope && prop.invocations == 256 && d.info.max_group_size[0] >= 256 && 64 % prop.m == 0 && 64 % prop.n == 0) {
                d.w4a4_cm2 |= d.compute.shared_memory >= w4a4_shared && 64 % prop.k == 0 && sizeof(sd_vulkan_shaders::mul_mat_w4a4_convrot_cm2) > 4;
            }
        }
        d.cm1_amd = d.cm1_amd && sizeof(sd_vulkan_shaders::mul_mat_i8_tensorwise_cm1_amd) > 4 &&
                    d.info.subgroup_size_control && d.info.subgroup_min_size <= 64 && d.info.subgroup_max_size >= 64 &&
                    d.info.full_subgroups && d.info.max_group_invocations >= GEMM_THREADS &&
                    d.info.max_group_size[0] >= GEMM_THREADS && d.compute.shared_memory >= i8_cm1_amd_shared(I8_PANEL_VECTORS) &&
                    d.amd;
        return d.info.integer_dot_product && sizeof(sd_vulkan_shaders::mul_mat_i8_tensorwise) > 4;
    }
    static bool device_info(ggml_backend_dev_t dev, Device& d) {
        // Matrix capabilities and fusion flags are fixed at Vulkan device initialization.
        // Reuse the last successful probe without locking across scheduling threads.
        static thread_local ggml_backend_dev_t last = nullptr;
        static thread_local Device cached{};
        if (dev && last == dev) {
            d = cached;
            return true;
        }
        if (!dev || !query_device_info(dev, d))
            return false;
        cached = d;
        last   = dev;
        return true;
    }
    static bool small_cm1(const Device& d, int64_t rows, int64_t cols) {
        return (rows < GEMM_TILE || cols % GEMM_TILE) && d.info.subgroup_min_size <= WAVE32;
    }
    static bool use_cm1_amd(const Device& d, int64_t rows, int64_t cols) {
        return d.cm1_amd && (small_cm1(d, rows, cols) ? cols % I8_SMALL_TILE == 0 : rows >= GEMM_TILE && cols % GEMM_TILE == 0);
    }
    static const ggml_tensor* node(const ggml_cgraph* graph, int i) {
        return ggml_graph_node(const_cast<ggml_cgraph*>(graph), i);
    }
    static int count_nodes(const ggml_cgraph* graph) {
        return ggml_graph_n_nodes(const_cast<ggml_cgraph*>(graph));
    }
    static int param_i32(const ggml_tensor* node, int i) {
        return node->op_params[i];
    }
    static float param_f32(const ggml_tensor* node, int i) {
        float value;
        std::memcpy(&value, node->op_params + i, 4);
        return value;
    }
    static bool is_convrot(const ggml_tensor* node) {
        int group;
        return sd_ggml_convrot_describe(node, &group);
    }
    static bool is_mat(const ggml_tensor* node) {
        SDI8Operation op;
        return sd_ggml_i8_describe(node, &op);
    }
    static bool aligned(const ggml_tensor* t, size_t alignment) {
        size_t offset = 0;
        while (!t->data && t->view_src) {
            offset += t->view_offs;
            t = t->view_src;
        }
        return (reinterpret_cast<uintptr_t>(t->data) + offset) % alignment == 0;
    }
    static bool bounded(const Device& d, const ggml_tensor* t, bool descriptor_aligned = true) {
        return t && ggml_nbytes(t) <= d.info.max_buffer_range - (d.info.buffer_alignment - 1) &&
               aligned(t, descriptor_aligned ? d.info.buffer_alignment : 4);
    }
    static bool can_modulate(const Device& d, int64_t k) {
        // One row and one vec2 reduction slot per thread live in shared memory.
        return k > 0 && k % ROT_GROUP == 0 && k <= UINT32_MAX &&
               d.info.max_group_invocations >= SD_RMS_THREADS && d.info.max_group_size[0] >= SD_RMS_THREADS &&
               d.compute.shared_memory >= (uint64_t(k) + SD_RMS_REDUCTION_FLOATS * SD_RMS_THREADS) * sizeof(float);
    }
    static bool can_quantize(const Device& d, const ggml_tensor* dst, bool allow_unrotated = false) {
        int group;
        if (!sd_ggml_convrot_describe(dst, &group) || (group != ROT_GROUP && !(allow_unrotated && group == 1)) ||
            !bounded(d, dst) || !bounded(d, dst->src[0]))
            return false;
        const auto* x = dst->src[0];
        if (group == 1 && (x->ne[0] % ROT_GROUP || (uint64_t(x->ne[0]) * GGML_PAD(ggml_nrows(x), 4)) % d.info.buffer_alignment))
            return false;
        return x->ne[0] <= UINT32_MAX && ggml_nrows(x) <= UINT32_MAX && d.info.max_group_invocations >= ROT_THREADS && d.info.max_group_size[0] >= ROT_THREADS;
    }
    static uint64_t w4a8_chunk_cols(const Device& d, const SDI8Operation& op) {
        const auto max_bytes = std::min<uint64_t>(UINT32_MAX, d.info.max_buffer_range);
        if (op.decoded_weight_bytes() <= max_bytes)
            return op.weight->ne[1];
        // Complete GEMM tiles also keep the packed weights, group scales, and channel vectors aligned.
        const auto alignment = std::max<uint64_t>(128, d.info.buffer_alignment / sizeof(float));
        return max_bytes / op.k() / alignment * alignment;
    }
    static bool is_unchunked_matmul(const Device& d, const ggml_tensor* mat, bool allow_bias) {
        SDI8Operation op;
        // SwiGLU and residual epilogues index full-width projections.
        return sd_ggml_i8_describe(mat, &op) && (allow_bias || (!op.bias && !op.codebook)) &&
               (!op.codebook || w4a8_chunk_cols(d, op) == uint64_t(op.weight->ne[1]));
    }
    // Bound the worst signed byte product, including two -128 operands.
    constexpr int max_dot_k = INT32_MAX / (INT8_MIN * INT8_MIN);
    static bool can_matmul(const Device& d, const ggml_tensor* dst) {
        SDI8Operation op;
        if (!sd_ggml_i8_describe(dst, &op) || !op.weight_scale || !bounded(d, dst))
            return false;
        // Separate INT8 rows have no padding. The AMD kernel clamps panel reads to the last row.
        if (op.k() > max_dot_k ||
            (!op.packed && (!op.input_scale || op.codebook || d.cm2 || !use_cm1_amd(d, ggml_nrows(dst), dst->ne[0]))))
            return false;
        for (auto* t : {op.weight, op.input, op.input_scale, op.weight_scale, op.bias})
            if (t && !bounded(d, t))
                return false;
        if (op.codebook && (!bounded(d, op.codebook) || !bounded(d, op.relative_scale) || !w4a8_chunk_cols(d, op)))
            return false;
        const uint64_t k = op.k(), cols = op.weight->ne[1], rows = ggml_nrows(dst);
        return k % 64 == 0 && k <= UINT32_MAX && ggml_nelements(dst) <= UINT32_MAX &&
               (!op.packed || (k * ((rows + 3) / 4 * 4)) % d.info.buffer_alignment == 0) &&
               (cols + 63) / 64 <= d.info.max_group_count[0] && (rows + 31) / 32 <= d.info.max_group_count[1] &&
               d.info.max_group_invocations >= 256 && d.info.max_group_size[0] >= 16 && d.info.max_group_size[1] >= 16;
    }
    static bool w4_supports(ggml_backend_dev_t dev, const ggml_tensor* dst, void*) {
        Device d;
        SDW4Operation op;
        if (!device_info(dev, d) || !sd_ggml_w4_describe(dst, &op) || !bounded(d, dst) ||
            sizeof(sd_vulkan_shaders::mul_mat_w4a4_convrot) <= 4 ||
            d.compute.shared_memory < 13312 || d.info.max_push_constants < 16)
            return false;
        for (auto* t : dst->src)
            if (t && (!bounded(d, t) || ggml_nbytes(t) > UINT32_MAX))
                return false;
        const uint64_t k = op.input->ne[0], n = dst->ne[0], rows = ggml_nrows(dst);
        return k % 64 == 0 && k <= UINT32_MAX && n <= UINT32_MAX && rows <= UINT32_MAX &&
               ggml_nelements(dst) <= UINT32_MAX &&
               (k * ((rows + 3) / 4 * 4)) % d.info.buffer_alignment == 0 &&
               (n + 63) / 64 <= d.info.max_group_count[0] && (rows + 31) / 32 <= d.info.max_group_count[1] &&
               d.info.max_group_invocations >= 256 && d.info.max_group_size[0] >= 16 && d.info.max_group_size[1] >= 16;
    }
    static bool retain_convrot_row(int64_t k) {
        // Limit live floats per lane in the register variant. Wider rows use two passes.
        constexpr uint32_t max_lane_values = 64;
        return k > 0 && k % ROT_GROUP == 0 && k / ROT_GROUP <= (max_lane_values / ROT_LANE_VALUES) * ROT_WAVES;
    }
    enum class Activation : uint32_t {
        swiglu  = ROT_SWIGLU,
        sigmoid = ROT_SIGMOID,
        situ    = ROT_SITU,
        gelu    = ROT_GELU,
        scale   = ROT_SCALE
    };

    static Activation activation(const ggml_tensor* first) {
        if (first->op == GGML_OP_SCALE)
            return Activation::scale;
        if (first->op == GGML_OP_GLU)
            return ggml_get_glu_op(first) == GGML_GLU_OP_SITU ? Activation::situ : Activation::swiglu;
        const auto op = ggml_get_unary_op(first);
        return op == GGML_UNARY_OP_GELU ? Activation::gelu : op == GGML_UNARY_OP_SIGMOID ? Activation::sigmoid
                                                                                         : Activation::swiglu;
    }

    static const ggml_tensor* multiplier(const ggml_tensor* unary, const ggml_tensor* mul) {
        return mul->src[0] == unary ? mul->src[1] : mul->src[1] == unary ? mul->src[0]
                                                                         : nullptr;
    }

    static int match_activation(const Device& d, const ggml_cgraph* graph, int i) {
        if (i + 1 >= count_nodes(graph) || !d.subgroup)
            return 0;
        const auto* first     = node(graph, i);
        const auto* x         = first->src[0];
        const ggml_tensor* up = nullptr;
        int count             = 2;
        if (first->op == GGML_OP_UNARY) {
            const auto op = ggml_get_unary_op(first);
            if (op == GGML_UNARY_OP_SILU || op == GGML_UNARY_OP_SIGMOID) {
                const auto* mul = node(graph, i + 1);
                if (i + 2 >= count_nodes(graph) || mul->op != GGML_OP_MUL)
                    return 0;
                up = multiplier(first, mul);
                if (!up || up == first || !ggml_are_same_shape(x, up))
                    return 0;
                count = 3;
            } else if (op != GGML_UNARY_OP_GELU)
                return 0;
        } else if (first->op == GGML_OP_GLU) {
            const auto op = ggml_get_glu_op(first);
            if (op != GGML_GLU_OP_SWIGLU && op != GGML_GLU_OP_SITU)
                return 0;
            up = first->src[1];
            if (up ? (!ggml_are_same_shape(up, x) || first->op_params[1]) : (x->ne[0] != 2 * first->ne[0]))
                return 0;
        } else if (first->op != GGML_OP_SCALE)
            return 0;
        const auto* quant = node(graph, i + count - 1);
        if (!is_convrot(quant) || quant->src[0] != node(graph, i + count - 2) || !can_quantize(d, quant, true))
            return 0;
        for (const auto* t : {x, up})
            if (t && (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !bounded(d, t)))
                return 0;
        return count;
    }

    static int match_modulate_convrot(const Device& device, const ggml_cgraph* graph, int quant_idx, int* indices, bool mul_only = false) {
        if (quant_idx < 1 || quant_idx >= count_nodes(graph)) {
            return 0;
        }
        const ggml_tensor* quant = node(graph, quant_idx);
        if (!is_convrot(quant) || !can_quantize(device, quant, true)) {
            return 0;
        }
        const ggml_tensor* nodes[4]{};

        const ggml_tensor* mod  = nullptr;
        const bool affine       = sd_ggml_modulate_describe(quant->src[0]);
        const bool include_norm = !affine && !mul_only && (!device.amd || device.radv);
        const int count         = include_norm ? 3 : 2;
        if (affine) {
            nodes[0]                  = quant->src[0];
            nodes[1]                  = quant;
            mod                       = nodes[0]->src[1];
            const ggml_tensor* vector = nodes[0]->src[2];
            if (vector && (vector->type != GGML_TYPE_F32 || !ggml_is_contiguous(vector) ||
                           vector->ne[0] != nodes[0]->ne[0] || ggml_nelements(vector) != nodes[0]->ne[0])) {
                return 0;
            }
        } else {
            const ggml_tensor* mul = quant->src[0];
            if (mul->op != GGML_OP_MUL || mul->src[0]->op != GGML_OP_NORM) {
                return 0;
            }
            if (include_norm)
                nodes[0] = mul->src[0];
            nodes[count - 2] = mul;
            nodes[count - 1] = quant;
            mod              = mul->src[1];
        }
        const ggml_tensor* x = nodes[0]->src[0];
        // NORM's variance can round differently from the standalone shader on
        // partial or odd passes. Restrict it to tested pairs of full passes.
        if (include_norm && x->ne[0] % (2 * SD_RMS_THREADS))
            return 0;
        if (!can_modulate(device, x->ne[0]) || !bounded(device, x, false) || !bounded(device, mod, false) ||
            (affine && nodes[0]->src[2] && !bounded(device, nodes[0]->src[2], false)) ||
            x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || mod->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(mod) || mod->ne[0] != x->ne[0] || ggml_nelements(mod) != x->ne[0]) {
            return 0;
        }
        for (int j = 0; j < count; ++j) {
            if (j < count - 1 && (nodes[j]->type != GGML_TYPE_F32 || !ggml_is_contiguous(nodes[j]) || !ggml_are_same_shape(x, nodes[j]))) {
                return 0;
            }
        }
        int next = count - 1;
        for (int j = quant_idx; j >= std::max(0, quant_idx - 64) && next >= 0; --j) {
            if (node(graph, j) == nodes[next]) {
                indices[next--] = j;
            }
        }
        return next < 0 ? count : 0;
    }

    static int match_norm_modulate_convrot(const Device& device, const ggml_cgraph* graph, int q, int* indices) {
        if (q < 2 || q >= count_nodes(graph))
            return 0;
        const auto* quant  = node(graph, q);
        const auto* affine = quant->src[0];
        if (affine && ggml_ext_op_get(affine) == sd_ggml_indexed_modulation_op(false)) {
            if (!can_modulate(device, affine->ne[0]) || !can_quantize(device, quant) || node(graph, q - 1) != affine ||
                !bounded(device, affine->src[1]) || !bounded(device, affine->src[2]) || !bounded(device, affine->src[3]) ||
                affine->src[1]->nb[1] / 4 > UINT32_MAX || affine->src[1]->ne[1] < 1 || affine->src[1]->ne[1] > UINT32_MAX)
                return 0;
            indices[2] = q - 1;
            indices[3] = q;
        } else if (!sd_ggml_modulate_describe(affine) || match_modulate_convrot(device, graph, q, indices + 2) != 2) {
            return 0;
        }
        const auto* weighted = affine->src[0];
        const auto* norm     = weighted->op == GGML_OP_MUL ? weighted->src[0] : weighted;
        if (norm->op == GGML_OP_RMS_NORM) {
            if (!device.compute.subgroup_arithmetic || !device.info.full_subgroups ||
                (device.info.subgroup_size != WAVE32 && device.info.subgroup_size != WAVE64) || norm->ne[0] <= SD_RMS_THREADS / 2)
                return 0;
        } else if (device.amd || norm->op != GGML_OP_NORM || norm != weighted || norm->ne[0] % (2 * SD_RMS_THREADS) ||
                   !sd_ggml_modulate_describe(affine))
            return 0;
        const auto* x = norm->src[0];
        if (!bounded(device, x, false) || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !ggml_are_same_shape(x, weighted))
            return 0;
        if (weighted == norm) {
            if (indices[2] < 1 || node(graph, indices[2] - 1) != norm)
                return 0;
            indices[0] = indices[2] - 1;
            indices[1] = indices[2];
            indices[2] = q;
            return 3;
        }
        const auto* weight = weighted->src[1];
        if (!bounded(device, weight, false) || weight->type != GGML_TYPE_F32 || !ggml_is_contiguous(weight) ||
            ggml_nelements(weight) != x->ne[0] || weight->ne[0] != x->ne[0])
            return 0;
        int next = 1;
        for (int j = indices[2] - 1; j >= std::max(0, indices[2] - 64) && next >= 0; --j) {
            if (node(graph, j) == (next == 1 ? weighted : norm)) {
                indices[next--] = j;
            }
        }

        return next < 0 ? 4 : 0;
    }

    static int can_fuse_modulate_convrot(const Device& device, const ggml_cgraph* graph, int i) {
        const ggml_op op = node(graph, i)->op;
        if (op == GGML_OP_RMS_NORM || op == GGML_OP_NORM) {
            int indices[4];
            for (int count : {3, 4}) {
                if (match_norm_modulate_convrot(device, graph, i + count - 1, indices) != count)
                    continue;
                for (int j = 0; j < count; ++j)
                    if (indices[j] != i + j)
                        return 0;
                return count;
            }
        }
        const bool mul_only = device.amd && op == GGML_OP_MUL;
        if (!mul_only && op != GGML_OP_NORM && !sd_ggml_modulate_describe(node(graph, i))) {
            return 0;
        }
        const int count = op == GGML_OP_NORM ? 3 : 2;
        int indices[4];
        if (match_modulate_convrot(device, graph, i + count - 1, indices, mul_only) != count) {
            return 0;
        }
        for (int j = 0; j < count; ++j) {
            if (indices[j] != i + j) {
                return 0;
            }
        }
        return count;
    }

    static bool use_cm1_swiglu(const Device& d, const ggml_tensor* mat) {
        return !d.cm2 && use_cm1_amd(d, ggml_nrows(mat), mat->ne[0]) &&
               d.compute.shared_memory >= i8_cm1_amd_shared(I8_PANEL_VECTORS, true);
    }

    static bool match_i8_swiglu_split(const Device& device, const ggml_cgraph* graph, int i, int* indices) {
        if (i < 2 || i >= count_nodes(graph) || (!device.cm2_small && !device.cm1_amd)) {
            return false;
        }
        const ggml_tensor* glu = node(graph, i);
        if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU ||
            param_i32(glu, 1) != 0 || glu->src[1] == nullptr || glu->ne[0] % (device.cm2_small ? GEMM_TILE : I8_SMALL_TILE) != 0 ||
            glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) ||
            glu->view_offs % device.info.buffer_alignment != 0) {
            return false;
        }
        const ggml_tensor* gate = glu->src[0];
        const ggml_tensor* up   = glu->src[1];
        if (!device.cm2 && small_cm1(device, ggml_nrows(glu), glu->ne[0]) && glu->ne[0] / (I8_SMALL_TILE / 2) > device.info.max_group_count[0])
            return false;
        SDI8Operation gate_op, up_op;
        if (gate == up || (!device.cm2_small && !use_cm1_swiglu(device, gate)) ||
            !sd_ggml_i8_describe(gate, &gate_op) || !sd_ggml_i8_describe(up, &up_op) ||
            gate_op.codebook || up_op.codebook || gate_op.bias || up_op.bias ||
            gate_op.input != up_op.input || gate_op.input_scale != up_op.input_scale || !ggml_are_same_shape(gate, up)) {
            return false;
        }
        for (auto mat : {gate, up}) {
            if (mat->view_src != nullptr || !can_matmul(device, mat)) {
                return false;
            }
        }
        int found = 0;
        for (int j = std::max(0, i - 32); j < i; ++j) {
            if (node(graph, j) == gate || node(graph, j) == up) {
                indices[found++] = j;
            }
        }
        if (found != 2) {
            return false;
        }
        indices[2] = i;

        return true;
    }

    static bool can_fuse_i8_swiglu_split(const Device& device, const ggml_cgraph* graph, int i) {
        int indices[3];
        return match_i8_swiglu_split(device, graph, i + 2, indices) && indices[0] == i && indices[1] == i + 1;
    }

    static bool swiglu_projection(const Device& device, const ggml_tensor* mat) {
        if (!device.cm2_small && !use_cm1_swiglu(device, mat))
            return false;
        return is_unchunked_matmul(device, mat, !device.cm2_small) && can_matmul(device, mat) &&
               mat->view_src == nullptr && mat->ne[0] % (device.cm2_small ? 2 * GEMM_TILE : I8_SMALL_TILE) == 0;
    }
    static bool can_fuse_i8_swiglu(const Device& device, const ggml_cgraph* graph, int i) {
        if (i + 1 >= count_nodes(graph))
            return false;
        const ggml_tensor* mat = node(graph, i);
        const ggml_tensor* glu = node(graph, i + 1);
        return swiglu_projection(device, mat) &&
               glu->op == GGML_OP_GLU && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
               param_i32(glu, 1) == 0 && glu->src[0] == mat && glu->src[1] == nullptr &&
               glu->type == GGML_TYPE_F32 && ggml_is_contiguous(glu) &&
               glu->view_offs % device.info.buffer_alignment == 0;
    }

    static int match_i8_residual(const Device& device, const ggml_cgraph* graph, int add_idx, int* indices) {
        if (add_idx < 2 || add_idx >= count_nodes(graph) || (!device.cm2 && !device.cm1_amd)) {
            return 0;
        }
        const ggml_tensor* dst = node(graph, add_idx);
        if (dst->op != GGML_OP_ADD) {
            return 0;
        }
        const ggml_tensor* mul = dst->src[0]->op == GGML_OP_MUL ? dst->src[0] : dst->src[1];
        if (mul->op != GGML_OP_MUL) {
            return 0;
        }
        const ggml_tensor* scaled_mat = mul->src[0];
        const bool scaled             = scaled_mat->op == GGML_OP_SCALE;
        const ggml_tensor* mat        = scaled ? scaled_mat->src[0] : scaled_mat;
        if (!is_unchunked_matmul(device, mat, false) || !can_matmul(device, mat) ||
            (!device.cm2 && !use_cm1_amd(device, ggml_nrows(mat), mat->ne[0])) ||
            (scaled && param_f32(scaled_mat, 1) != 0.0f)) {
            return 0;
        }
        const int count             = scaled ? 4 : 3;
        const ggml_tensor* nodes[4] = {mat, scaled ? scaled_mat : mul, scaled ? mul : dst, dst};

        const ggml_tensor* gate     = mul->src[1];
        const ggml_tensor* residual = dst->src[0] == mul ? dst->src[1] : dst->src[0];
        if (!ggml_are_same_shape(mat, dst) || !ggml_are_same_shape(residual, dst) ||
            gate->ne[0] != mat->ne[0] || ggml_nelements(gate) != mat->ne[0]) {
            return 0;
        }
        for (const ggml_tensor* tensor : {mat, scaled_mat, mul, gate, residual, dst}) {
            if (tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor) ||
                tensor->view_offs % device.info.buffer_alignment != 0) {
                return 0;
            }
        }
        int next = count - 1;
        for (int j = add_idx; j >= std::max(0, add_idx - 32) && next >= 0; --j) {
            if (node(graph, j) == nodes[next]) {
                indices[next--] = j;
            }
        }
        return next < 0 ? count : 0;
    }

    static int can_fuse_i8_residual(const Device& device, const ggml_cgraph* graph, int i) {
        if (i + 1 >= count_nodes(graph) || !is_mat(node(graph, i))) {
            return 0;
        }
        const auto* mat = node(graph, i);
        const auto* dst = node(graph, i + 1);
        if ((device.cm2 || use_cm1_amd(device, ggml_nrows(mat), mat->ne[0])) &&
            ggml_ext_op_get(dst) == sd_ggml_indexed_modulation_op(true) && dst->src[0] == mat) {
            const auto* gate = dst->src[1];
            SDI8Operation op;
            if (!sd_ggml_i8_describe(mat, &op) || op.bias || op.codebook || !can_matmul(device, mat) ||
                !bounded(device, dst) || !bounded(device, gate) || !bounded(device, dst->src[2]) ||
                !bounded(device, dst->src[3]) || gate->nb[1] / sizeof(float) > UINT32_MAX ||
                gate->ne[1] <= 0 || gate->ne[1] > UINT32_MAX || gate == dst->src[2])
                return 0;
            for (int j = 1; j <= 3; ++j)
                if (dst->src[j] == mat || dst->src[j]->view_src == mat)
                    return 0;
            return 2;
        }
        if (i + 2 >= count_nodes(graph))
            return 0;
        const int count = node(graph, i + 1)->op == GGML_OP_SCALE ? 4 : 3;
        int indices[4];
        if (match_i8_residual(device, graph, i + count - 1, indices) != count) {
            return 0;
        }
        for (int j = 0; j < count; ++j) {
            if (indices[j] != i + j) {
                return 0;
            }
        }
        return count;
    }

    static int match_i8_row_concat(const Device& device, const ggml_cgraph* graph, int end, int* indices) {
        const ggml_tensor* concat = node(graph, end);
        if (concat->op != GGML_OP_CONCAT || param_i32(concat, 0) != 1 ||
            concat->type != GGML_TYPE_F32 || concat->ne[2] != 1 || concat->ne[3] != 1 ||
            !ggml_is_contiguous(concat) || !ggml_is_contiguous(concat->src[0]) ||
            concat->view_offs % device.info.buffer_alignment != 0 ||
            ggml_nbytes(concat->src[0]) % device.info.buffer_alignment != 0) {
            return 0;
        }
        const ggml_tensor* tail = concat->src[1];
        int count               = 0;
        for (int j = end - 1; j >= std::max(0, end - 32); --j) {
            if (node(graph, j) != tail) {
                continue;
            }
            if (is_mat(tail) && can_matmul(device, tail)) {
                indices[0] = j;
                count      = 1;
            } else {
                count = match_i8_residual(device, graph, j, indices);
            }
            break;
        }
        if (!count) {
            return 0;
        }
        indices[count++] = end;

        return count;
    }

    static int can_fuse_i8_row_concat(const Device& device, const ggml_cgraph* graph, int i) {
        if (!is_mat(node(graph, i))) {
            return 0;
        }
        for (int end = i + 1; end < std::min(i + 5, count_nodes(graph)); ++end) {
            int indices[5];
            const int count = match_i8_row_concat(device, graph, end, indices);
            if (count != end - i + 1) {
                continue;
            }
            bool consecutive = true;
            for (int j = 0; j < count; ++j) {
                consecutive &= indices[j] == i + j;
            }
            if (consecutive) {
                return count;
            }
        }
        return 0;
    }

    struct QuantParameters {
        uint32_t k, rows;
    };
    struct ActivationParameters {
        uint32_t k, rows;
        float scale, bias;
    };
    struct PackParameters {
        uint32_t words_per_row, rows, scale_offset;
    };
    struct ModulateParameters {
        uint32_t rows, x_offset, m_offset, h_offset;
        float eps;
        uint32_t k, w_offset, table_stride, table_rows;
    };
    struct MatParameters {
        uint32_t n, rows, k, has_bias, row_offset;
        float output_scale;
        uint32_t group_cols, output_stride, output_col;
    };
    static_assert(sizeof(QuantParameters) == 8 && sizeof(PackParameters) == 12 &&
                      sizeof(ModulateParameters) == 36 && sizeof(MatParameters) == 36,
                  "INT8 push constant layout mismatch");
    template <size_t N>
    static ggml_ext_vulkan_pipeline shader(const char* name, const uint32_t (&spirv)[N], uint32_t bindings, uint32_t constants) {
        return {name, spirv, sizeof(spirv), bindings, constants, nullptr, 0, 0, false};
    }
#define SD_VK_PIPELINE(NAME, BINDINGS, PARAMS) shader("sd." #NAME ".vulkan", sd_vulkan_shaders::NAME, BINDINGS, sizeof(PARAMS))
    static ggml_ext_vulkan_binding range(ggml_ext_vulkan_binding binding, size_t offset, size_t size) {
        binding.offset += offset;
        binding.size = size;
        return binding;
    }
    static bool overlap(const ggml_ext_vulkan_buffer_info& a, const ggml_ext_vulkan_buffer_info& b) {
        return a.storage == b.storage && a.offset < b.offset + b.size && b.offset < a.offset + a.size;
    }
    static bool output_binding(const ggml_ext_execution_context* e, const Device& d, const ggml_tensor* output, const std::vector<ggml_ext_vulkan_binding>& inputs, ggml_ext_vulkan_binding& binding, bool& alias, const ggml_tensor* residual = nullptr) {
        binding = {output};
        alias   = false;
        ggml_ext_vulkan_buffer_info dst, src;
        if (!d.api->buffer_info(e->backend, &binding, &dst))
            return false;
        for (const auto& input : inputs) {
            if (!d.api->buffer_info(e->backend, &input, &src))
                return false;
            // The residual epilogue reads each element before writing that same element.
            if (residual && input.tensor == residual && dst.storage == src.storage && dst.offset == src.offset && dst.size == src.size)
                continue;
            alias |= overlap(dst, src);
        }
        if (alias)
            binding = {nullptr, e->workspace, 0, ggml_nbytes(output)};
        return true;
    }
    static ggml_status finish(const ggml_ext_execution_context* e, const Device& d, const ggml_tensor* output, const ggml_ext_vulkan_binding& binding, bool alias, ggml_status status) {
        if (status == GGML_STATUS_SUCCESS && alias) {
            ggml_ext_vulkan_binding dst = {output};
            return d.api->copy(e->backend, &binding, &dst);
        }
        return status;
    }
    static ggml_status pack_rows(const ggml_ext_execution_context* e, const Device& d, const ggml_tensor* output) {
        const auto* input       = output->src[0];
        const bool requantize   = ggml_is_quantized(input->type);
        const bool q8           = input->type == GGML_TYPE_Q8_0;
        const uint32_t words    = uint32_t(input->ne[0] / 4);
        const uint32_t rows     = uint32_t(ggml_nrows(input));
        const PackParameters pc = {words, rows, words * (requantize ? rows : GGML_PAD(rows, 4))};
        ggml_ext_vulkan_binding dst;
        bool alias;
        if (!output_binding(e, d, output, {{input}}, dst, alias))
            return GGML_STATUS_FAILED;
        const ggml_ext_vulkan_binding bindings[] = {{input}, dst};
        const uint32_t groups[]                  = {std::min(rows, d.info.max_group_count[0]), 1, 1};
        constexpr uint32_t words_per_round       = 8 * 64;
        constexpr uint32_t max_cached_groups     = 8;
        const bool subgroup_rotation             = d.subgroup && d.info.max_group_size[0] >= 256;
        const bool q8_subgroup                   = q8 && d.info.float16;
        const bool k_subgroup                    = subgroup_rotation && words >= words_per_round && input->type != GGML_TYPE_Q8_K &&
                                                   sd_ggml_requantize_i8_block(input->type).size == 256;
        const uint32_t cached_groups             = words <= 2 * words_per_round ? 2 : words <= 4 * words_per_round ? 4
                                                                                                                   : max_cached_groups;
        const bool retain                        = subgroup_rotation && q8_subgroup && words <= max_cached_groups * words_per_round;
        auto pipeline                            = SD_VK_PIPELINE(quantize_i8_rowwise, 2, PackParameters);
        switch (input->type) {
            case GGML_TYPE_Q4_0:
                pipeline = SD_VK_PIPELINE(requantize_q4_0, 2, PackParameters);
                break;
            case GGML_TYPE_Q4_1:
                pipeline = SD_VK_PIPELINE(requantize_q4_1, 2, PackParameters);
                break;
            case GGML_TYPE_Q5_0:
                pipeline = SD_VK_PIPELINE(requantize_q5_0, 2, PackParameters);
                break;
            case GGML_TYPE_Q5_1:
                pipeline = SD_VK_PIPELINE(requantize_q5_1, 2, PackParameters);
                break;
            case GGML_TYPE_Q8_0:
                pipeline = retain ? SD_VK_PIPELINE(requantize_q8_register, 2, PackParameters) : SD_VK_PIPELINE(requantize_q8, 2, PackParameters);
                break;
            case GGML_TYPE_Q2_K:
                pipeline = k_subgroup ? SD_VK_PIPELINE(requantize_q2_k_subgroup, 2, PackParameters) : SD_VK_PIPELINE(requantize_q2_k, 2, PackParameters);
                break;
            case GGML_TYPE_Q3_K:
                pipeline = k_subgroup ? SD_VK_PIPELINE(requantize_q3_k_subgroup, 2, PackParameters) : SD_VK_PIPELINE(requantize_q3_k, 2, PackParameters);
                break;
            case GGML_TYPE_Q4_K:
                pipeline = k_subgroup ? SD_VK_PIPELINE(requantize_q4_k_subgroup, 2, PackParameters) : SD_VK_PIPELINE(requantize_q4_k, 2, PackParameters);
                break;
            case GGML_TYPE_Q5_K:
                pipeline = k_subgroup ? SD_VK_PIPELINE(requantize_q5_k_subgroup, 2, PackParameters) : SD_VK_PIPELINE(requantize_q5_k, 2, PackParameters);
                break;
            case GGML_TYPE_Q6_K:
                pipeline = k_subgroup ? SD_VK_PIPELINE(requantize_q6_k_subgroup, 2, PackParameters) : SD_VK_PIPELINE(requantize_q6_k, 2, PackParameters);
                break;
            case GGML_TYPE_Q8_K:
                pipeline = SD_VK_PIPELINE(requantize_q8_k, 2, PackParameters);
                break;
            case GGML_TYPE_F32:
                break;
            default:
                return GGML_STATUS_FAILED;
        }
        if (d.subgroup && (k_subgroup || !requantize || q8_subgroup)) {
            if (retain) {
                pipeline.constants      = &cached_groups;
                pipeline.constant_count = 1;
            } else if (!k_subgroup) {
                pipeline = q8 ? SD_VK_PIPELINE(requantize_q8_subgroup, 2, PackParameters) : SD_VK_PIPELINE(quantize_i8_rowwise_subgroup, 2, PackParameters);
            }
            pipeline.full_subgroups         = d.info.full_subgroups;
            pipeline.required_subgroup_size = d.info.subgroup_size_control ? ROT_LANES : 0;
        }
        return finish(e, d, output, dst, alias, d.api->dispatch(e->backend, &pipeline, bindings, &pc, groups));
    }
    static ggml_status quantize(const ggml_ext_execution_context* e, const Device& d, ggml_tensor* const* nodes, int count, int group) {
        const auto* output                          = nodes[count - 1];
        const auto* first                           = nodes[0];
        const bool modulate                         = count > 1 && (first->op == GGML_OP_NORM || first->op == GGML_OP_MUL || sd_ggml_modulate_describe(first) || first->op == GGML_OP_RMS_NORM);
        const bool rms                              = modulate && first->op == GGML_OP_RMS_NORM;
        const bool affine                           = modulate && (rms || sd_ggml_modulate_describe(nodes[count - 2]));
        const bool norm                             = modulate && first->op == GGML_OP_NORM;
        const bool weighted                         = rms && count == 4;
        const bool fused                            = count > 1 && !modulate;
        const auto* x                               = count == 1 ? output->src[0] : first->src[0];
        const auto* up                              = !fused ? nullptr : count == 3 ? multiplier(first, nodes[1])
                                                                                    : first->src[1];
        const auto* modulation                      = modulate ? nodes[count - 2] : nullptr;
        const auto* mod                             = modulation ? modulation->src[1] : nullptr;
        const auto* shift                           = affine ? modulation->src[2] : nullptr;
        const auto* ids                             = rms ? modulation->src[3] : nullptr;
        const auto* weight                          = weighted ? nodes[1]->src[1] : x;
        std::vector<ggml_ext_vulkan_binding> inputs = {{x}};
        if (up)
            inputs.push_back({up});
        if (modulate) {
            inputs.push_back({mod});
            if (shift)
                inputs.push_back({shift});
            if (rms)
                inputs.push_back({weight});
            if (ids)
                inputs.push_back({ids});
        }
        ggml_ext_vulkan_binding dst;
        bool alias;
        if (!output_binding(e, d, output, inputs, dst, alias))
            return GGML_STATUS_FAILED;
        const uint32_t k = uint32_t(output->src[0]->ne[0]), rows = uint32_t(ggml_nrows(x));
        const size_t scale_offset = size_t(k) * ((uint64_t(rows) + 3) / 4 * 4);
        auto packed = range(dst, 0, scale_offset), scales = range(dst, scale_offset, size_t(rows) * 4);
        const uint32_t groups[] = {std::min(rows, d.info.max_group_count[0]), 1, 1};
        ggml_status status;
        if (fused) {
            const bool pair                          = first->op == GGML_OP_GLU && !up;
            const uint32_t layout                    = pair ? (first->op_params[1] ? ROT_UP_FIRST : ROT_GATE_FIRST) : ROT_SEPARATE;
            const uint32_t constants[]               = {k, uint32_t(activation(first)), layout, uint32_t(group == ROT_GROUP)};
            auto pipeline                            = retain_convrot_row(k) ? SD_VK_PIPELINE(fused_quantize_i8_register, 4, ActivationParameters)
                                                                             : SD_VK_PIPELINE(fused_quantize_i8, 4, ActivationParameters);
            pipeline.constants                       = constants;
            pipeline.constant_count                  = 4;
            pipeline.full_subgroups                  = true;
            pipeline.required_subgroup_size          = d.info.subgroup_size_control ? ROT_LANES : 0;
            const ggml_ext_vulkan_binding bindings[] = {{x}, packed, scales, {up ? up : x}};
            ActivationParameters pc                  = {k, rows, 1.f, 0.f};
            if (first->op == GGML_OP_SCALE) {
                pc.scale = param_f32(first, 0);
                pc.bias  = param_f32(first, 1);
            }
            status = d.api->dispatch(e->backend, &pipeline, bindings, &pc, groups);
        } else if (modulate) {
            std::vector<ggml_ext_vulkan_binding> bindings = {{x}, {mod}, {shift ? shift : mod}, packed, scales};
            if (rms)
                bindings.push_back({weight});
            ModulateParameters pc = {rows, 0, 0, 0, rms || norm ? param_f32(first, 0) : 0.f, k, 0, 0, 0};
            uint32_t* offsets[]   = {&pc.x_offset, &pc.m_offset, &pc.h_offset, nullptr, nullptr, &pc.w_offset};
            for (size_t i = 0; i < bindings.size(); ++i)
                if (offsets[i]) {
                    ggml_ext_vulkan_buffer_info info;
                    if (!d.api->buffer_info(e->backend, &bindings[i], &info))
                        return GGML_STATUS_FAILED;
                    *offsets[i] = info.shader_offset / 4;
                }
            auto pipeline = rms ? SD_VK_PIPELINE(rms_modulate_convrot, 6, ModulateParameters) : SD_VK_PIPELINE(modulate_convrot, 5, ModulateParameters);
            if (ids) {
                pc.table_stride = uint32_t(mod->nb[1] / 4);
                pc.table_rows   = uint32_t(mod->ne[1]);
                bindings.push_back({ids});
                pipeline = SD_VK_PIPELINE(indexed_rms_convrot, 7, ModulateParameters);
            }
            pipeline.full_subgroups    = rms;
            const uint32_t constants[] = {k, uint32_t(affine), uint32_t(shift != nullptr), uint32_t(group == ROT_GROUP), uint32_t(rms ? weighted : norm),
                                          uint32_t(d.radv && norm)};
            pipeline.constants         = constants;
            pipeline.constant_count    = rms ? 5 : 6;
            status                     = d.api->dispatch(e->backend, &pipeline, bindings.data(), &pc, groups);
        } else {
            ggml_ext_vulkan_binding bindings[] = {{x}, packed, scales};
            auto pipeline                      = group == 64 ? SD_VK_PIPELINE(quantize_i8_convrot_h64, 3, QuantParameters) : SD_VK_PIPELINE(quantize_i8_convrot, 3, QuantParameters);
            bool subgroup                      = group == ROT_GROUP && d.subgroup && k >= 1024;
            uint32_t width                     = k;
            const bool retain                  = retain_convrot_row(k);
            if (subgroup) {
                pipeline = retain ? SD_VK_PIPELINE(quantize_i8_convrot_register, 3, QuantParameters)
                                  : SD_VK_PIPELINE(quantize_i8_convrot_subgroup, 3, QuantParameters);
                if (retain) {
                    pipeline.constants      = &width;
                    pipeline.constant_count = 1;
                }
                pipeline.full_subgroups         = d.info.full_subgroups;
                pipeline.required_subgroup_size = d.info.subgroup_size_control ? ROT_LANES : 0;
            }
            QuantParameters pc = {k, rows};
            status             = d.api->dispatch(e->backend, &pipeline, bindings, &pc, groups);
        }
        return finish(e, d, output, dst, alias, status);
    }
    static uint32_t group_columns(uint32_t cols, uint32_t k, uint32_t tile_cols, bool swiglu, bool residual, uint32_t cm2_rows = 0) {
        if (!cols || !k || !tile_cols)
            return 1;
        const uint64_t col_tiles         = (uint64_t(cols) + tile_cols - 1) / tile_cols;
        const uint64_t weight_tile_bytes = uint64_t(tile_cols) * k * (swiglu ? 2 : 1);
        // Once the activation matrix streams through L2, balance the column
        // groups to avoid a short last pass. Ada favors roughly 32 MiB of weights.
        constexpr uint64_t panel_bytes = 32ull * 1024 * 1024;
        if (uint64_t(cm2_rows) * k >= panel_bytes) {
            const uint64_t groups = (col_tiles * weight_tile_bytes + panel_bytes - 1) / panel_bytes;
            return uint32_t((col_tiles + groups - 1) / groups);
        }
        const uint64_t max_group = std::min(col_tiles, uint64_t(32));
        // A full CM2 residual tile also streams a row of FP32 skip values.
        // Visit adjacent columns together to reuse the activation tile.
        if (residual)
            return uint32_t(max_group);
        const uint64_t growth = std::clamp(uint64_t(k) / cols, uint64_t(1), uint64_t(2));
        return uint32_t(std::clamp(uint64_t(8) * 1024 * 1024 * growth / weight_tile_bytes, uint64_t(1), max_group));
    }
    static ggml_status multiply(const ggml_ext_execution_context* e, const Device& d, ggml_tensor* const* nodes, int count, ggml_ext_vulkan_binding projection = {}) {
        const auto* output      = nodes[count - 1];
        const auto* concat      = output->op == GGML_OP_CONCAT ? output : nullptr;
        const auto* tail        = concat ? concat->src[1] : output;
        const auto* glu         = tail->op == GGML_OP_GLU ? tail : nullptr;
        const auto* mat         = glu ? glu->src[0] : tail;
        const ggml_tensor *gate = nullptr, *residual = nullptr;
        float output_scale = 1.f;
        const auto* ids    = ggml_ext_op_get(tail) == sd_ggml_indexed_modulation_op(true) ? tail->src[3] : nullptr;
        if (ids) {
            mat      = tail->src[0];
            gate     = tail->src[1];
            residual = tail->src[2];
        } else if (tail->op == GGML_OP_ADD) {
            const auto* mul = tail->src[0]->op == GGML_OP_MUL ? tail->src[0] : tail->src[1];
            gate            = mul->src[1];
            residual        = tail->src[0] == mul ? tail->src[1] : tail->src[0];
            mat             = mul->src[0];
            if (mat->op == GGML_OP_SCALE) {
                output_scale = param_f32(mat, 0);
                mat          = mat->src[0];
            }
        }
        const auto* up_mat = glu ? glu->src[1] : nullptr;
        SDI8Operation op, up;
        if (!sd_ggml_i8_describe(mat, &op) || (up_mat && !sd_ggml_i8_describe(up_mat, &up)))
            return GGML_STATUS_FAILED;
        const uint32_t k = uint32_t(op.k()), n = uint32_t(op.weight->ne[1]), rows = uint32_t(ggml_nrows(mat));
        const size_t scale_offset                   = size_t(k) * ((uint64_t(rows) + 3) / 4 * 4);
        std::vector<ggml_ext_vulkan_binding> inputs = {{op.weight}, {op.input}, {op.weight_scale}, {op.bias ? op.bias : op.weight_scale}};
        if (op.input_scale)
            inputs.push_back({op.input_scale});
        if (op.codebook) {
            inputs.push_back({op.codebook});
            inputs.push_back({op.relative_scale});
        }
        if (gate) {
            inputs.push_back({gate});
            inputs.push_back({residual});
            if (ids)
                inputs.push_back({ids});
        }
        if (up_mat) {
            inputs.push_back({up.weight});
            inputs.push_back({up.weight_scale});
        }
        if (concat && ggml_nbytes(concat->src[0]))
            inputs.push_back({concat->src[0]});
        auto dst   = projection;
        bool alias = false;
        if (!projection.size && !output_binding(e, d, output, inputs, dst, alias, concat ? nullptr : residual))
            return GGML_STATUS_FAILED;
        const uint32_t chunk_cols = op.codebook ? uint32_t(w4a8_chunk_cols(d, op)) : n;
        if (!chunk_cols)
            return GGML_STATUS_FAILED;
        if (op.codebook && alias)
            dst.offset = GGML_PAD(size_t(chunk_cols) * k, d.info.buffer_alignment);

        const auto destination             = concat ? range(dst, ggml_nbytes(concat->src[0]), ggml_nbytes(tail)) : dst;
        const uint32_t output_stride       = uint32_t(tail->ne[0]);
        const auto activations             = op.packed ? range({op.input}, 0, scale_offset) : ggml_ext_vulkan_binding{op.input};
        const auto scales                  = op.packed ? range({op.input}, scale_offset, size_t(rows) * sizeof(float)) : ggml_ext_vulkan_binding{op.input_scale};
        ggml_ext_vulkan_binding bindings[] = {{op.weight}, activations, {op.weight_scale}, scales, {op.bias ? op.bias : op.weight_scale}, destination, {up_mat ? up.weight : gate}, {up_mat ? up.weight_scale : residual}};
        if (ids)
            bindings[4] = {ids};
        auto multiply_chunk = [&](uint32_t first, uint32_t cols) {
            const uint32_t output_cols = glu ? uint32_t(glu->ne[0]) : cols;
            auto dispatch              = [&](ggml_ext_vulkan_pipeline pipeline, uint32_t tile_cols, uint32_t tile_rows,
                                             std::initializer_list<uint32_t> constants, uint32_t row_offset, uint32_t dispatch_rows) {
                if (!dispatch_rows)
                    return GGML_STATUS_SUCCESS;
                const bool full_cm2     = d.cm2 && tile_rows == GEMM_TILE;
                const uint32_t group    = group_columns(output_cols, k, tile_cols, glu != nullptr, full_cm2 && residual, full_cm2 ? dispatch_rows : 0);
                MatParameters pc        = {cols * (up_mat ? 2u : 1u), rows, k, op.bias ? 1u : 0u, row_offset, output_scale, group, output_stride, first};
                pipeline.constants      = constants.begin();
                pipeline.constant_count = uint32_t(constants.size());
                const uint32_t groups[] = {(output_cols + tile_cols - 1) / tile_cols, (dispatch_rows + tile_rows - 1) / tile_rows, 1};
                return d.api->dispatch(e->backend, &pipeline, bindings, &pc, groups);
            };
            ggml_status status         = GGML_STATUS_SUCCESS;
            const uint32_t gate_stride = ids ? uint32_t(gate->nb[1] / sizeof(float)) : 0u;
            const uint32_t gate_rows   = ids ? uint32_t(gate->ne[1]) : 0u;
            if (d.cm2) {
                // The aligned store uses a row stride rounded down to 128 columns.
                const bool aligned_output = cols % 128 == 0 && output_stride % 128 == 0;
                const uint32_t full_rows  = (glu || aligned_output) ? rows / 128 * 128 : 0;
                auto pipeline             = residual ? SD_VK_PIPELINE(mul_mat_i8_residual_cm2, 8, MatParameters) : up_mat ? SD_VK_PIPELINE(mul_mat_i8_swiglu_split_cm2, 8, MatParameters)
                                                                                                                          : SD_VK_PIPELINE(mul_mat_i8_tensorwise_cm2, 6, MatParameters);
                const uint32_t tile_cols  = glu ? 64 : 128;
                const uint32_t full_k     = k % 128 == 0 ? 128u : 64u;
                if (!up_mat && k % (2 * full_k) == 0) {
                    auto paired = residual ? SD_VK_PIPELINE(mul_mat_i8_residual_pair_cm2, 8, MatParameters)
                                           : SD_VK_PIPELINE(mul_mat_i8_pair_cm2, 6, MatParameters);
                    if (projection.size) {
                        paired                        = SD_VK_PIPELINE(mul_mat_i8_sage_v_cm2, 6, MatParameters);
                        paired.required_subgroup_size = WAVE32;
                        paired.full_subgroups         = true;
                    }
                    // Square tiles can swap the MMA operands to stream both the residual and output
                    // in row order. On Ada this pays off around 32 MiB of FP32 residual data.
                    constexpr uint64_t row_major_bytes = 32ull * 1024 * 1024;
                    const bool row_major               = residual && tile_cols == 128 &&
                                                         uint64_t(full_rows) * output_cols * sizeof(float) >= row_major_bytes;
                    status                             = dispatch(paired, tile_cols, 128, {128, 1, glu ? 1u : 0u, tile_cols, full_k, gate_stride, gate_rows, k, uint32_t(row_major)}, 0, full_rows);
                } else {
                    status = dispatch(pipeline, tile_cols, 128, {128, 1, glu ? 1u : 0u, tile_cols, full_k, gate_stride, gate_rows}, 0, full_rows);
                }
                if (status == GGML_STATUS_SUCCESS) {
                    const bool small         = d.cm2_small && (glu || aligned_output);
                    const uint32_t tail_cols = small || glu ? 64 : 128, tail_rows = small ? 32 : glu ? 128
                                                                                                     : 64;
                    const uint32_t tail_k = small && k % 256 == 0 ? 256u : 64u;
                    status                = dispatch(pipeline, tail_cols, tail_rows, {tail_rows, small ? 2u : 0u, glu ? 1u : 0u, tail_cols, tail_k, gate_stride, gate_rows}, full_rows, rows - full_rows);
                }
            } else if (use_cm1_amd(d, rows, cols)) {
                constexpr uint32_t deep_vectors = 2 * I8_PANEL_VECTORS;
                constexpr uint32_t min_deep_k   = 16384;
                const bool deep_k               = k >= min_deep_k && k % (deep_vectors * I8_VECTOR_ELEMENTS) == 0 &&
                                                  d.compute.shared_memory >= i8_cm1_amd_shared(deep_vectors, glu != nullptr);
                auto pipeline                   = residual ? SD_VK_PIPELINE(mul_mat_i8_residual_cm1_amd, 8, MatParameters)
                                                           : SD_VK_PIPELINE(mul_mat_i8_tensorwise_cm1_amd, 6, MatParameters);
                if (glu) {
                    pipeline = up_mat ? SD_VK_PIPELINE(mul_mat_i8_swiglu_split_cm1_amd, 8, MatParameters)
                                      : SD_VK_PIPELINE(mul_mat_i8_swiglu_cm1_amd, 6, MatParameters);
                }
                pipeline.full_subgroups = true;
                if (small_cm1(d, rows, cols)) {
                    pipeline.required_subgroup_size = WAVE32;
                    return dispatch(pipeline, glu ? I8_SMALL_TILE / 2 : I8_SMALL_TILE, I8_SMALL_TILE,
                                    {I8_PANEL_VECTORS, I8_ROW_TILES, 1, gate_stride, gate_rows, I8_SMALL_THREADS, WAVE32}, 0, rows);
                }
                constexpr uint32_t large_tile = 2 * GEMM_TILE;
                constexpr uint32_t row_group  = 2 * I8_ROW_TILES;
                // On gfx1200 a full row group benefits from interleaving long,
                // aligned panels. Short residuals need more rows to amortize it.
                constexpr uint32_t panel_alignment = 2048;
                const bool full_group              = rows >= row_group * large_tile;
                const bool interleaved             = k % panel_alignment == 0;
                // Long residuals also gain from unrolling and interleaving the deep panels.
                // Below min_deep_k gfx1200 is up to 20% faster with the shallow ones.
                constexpr uint32_t deep_unroll = 4;
                const bool deep_residual       = d.radv && residual && deep_k && k % (deep_unroll * deep_vectors * I8_VECTOR_ELEMENTS) == 0;
                if (deep_residual) {
                    pipeline.required_subgroup_size = WAVE64;
                    return dispatch(pipeline, GEMM_TILE, GEMM_TILE,
                                    {deep_vectors, k > output_cols ? row_group : I8_ROW_TILES, WAVE64 / deep_vectors, gate_stride, gate_rows, GEMM_THREADS, WAVE64, deep_unroll}, 0, rows);
                }
                const bool wide = !deep_k && (full_group || interleaved);
                // Unroll complete panel groups only. Larger groups increase shader size on RADV.
                constexpr uint32_t unroll = 8;
                const uint32_t steps      = d.radv && wide && k % (unroll * I8_PANEL_ELEMENTS) == 0 ? unroll : 1;
                // On gfx1200 plain projections run faster with pairs of
                // large row tiles. Both direct stores require complete, bias-free tiles.
                const bool paired_tiles  = rows % (2 * large_tile) == 0;
                const bool direct_wave32 = steps > 1 && d.info.subgroup_min_size <= WAVE32 &&
                                           (glu ? rows % large_tile == 0 : !residual && paired_tiles);
                // On gfx1200 large residual tiles pay off with full row groups and at least a 2:1 contraction.
                const bool contraction          = residual && k >= 2ull * output_cols && interleaved && rows % (I8_ROW_TILES * large_tile) == 0;
                const bool plain                = !residual && ((full_group && output_cols > k) || (direct_wave32 && output_cols >= k));
                const bool expansion            = glu ? (full_group || rows % large_tile == 0) : plain;
                const bool large                = wide && (expansion || contraction) && !op.bias &&
                                                  output_cols % (glu ? large_tile / 2 : large_tile) == 0 &&
                                                  d.info.max_group_size[0] >= 2 * GEMM_THREADS && d.info.max_group_invocations >= 2 * GEMM_THREADS &&
                                                  d.compute.shared_memory >= i8_cm1_amd_shared(I8_PANEL_VECTORS, glu != nullptr, large_tile);
                const uint32_t tile             = large ? large_tile : GEMM_TILE;
                const uint32_t row_tiles        = wide && !large && rows >= row_group * GEMM_TILE && (glu || (residual && k > output_cols)) ? row_group : I8_ROW_TILES;
                constexpr uint32_t wave_rows    = WAVE64 / I8_PANEL_VECTORS;
                const uint32_t interleave       = !wide ? 1u : (large || interleaved ? wave_rows : 2u);
                const uint32_t panel_rows       = large && (glu || residual) ? 2 * interleave : interleave;
                const uint32_t threads          = large ? 2 * GEMM_THREADS : GEMM_THREADS;
                const uint32_t wave             = large && direct_wave32 ? WAVE32 : WAVE64;
                pipeline.required_subgroup_size = wave;
                status                          = dispatch(pipeline, glu ? tile / 2 : tile, tile,
                                                           {deep_k ? deep_vectors : I8_PANEL_VECTORS, row_tiles, panel_rows, gate_stride, gate_rows, threads, wave, steps}, 0, rows);
            } else {
                uint32_t coop_rows = 0;
                if (d.cm_m && k % d.cm_k == 0 && cols % (4 * d.cm_n) == 0 &&
                    cols / (4 * d.cm_n) <= d.info.max_group_count[0] && rows / (4 * d.cm_m) <= d.info.max_group_count[1]) {
                    const uint32_t tile_rows        = 4 * d.cm_m;
                    coop_rows                       = rows / tile_rows * tile_rows;
                    auto pipeline                   = SD_VK_PIPELINE(mul_mat_i8_tensorwise_cm1, 6, MatParameters);
                    pipeline.full_subgroups         = d.info.full_subgroups;
                    pipeline.required_subgroup_size = d.info.subgroup_size_control ? d.info.subgroup_size : 0;
                    status                          = dispatch(pipeline, 4 * d.cm_n, tile_rows, {d.info.subgroup_size, d.cm_m, d.cm_n, d.cm_k}, 0, coop_rows);
                }
                if (status == GGML_STATUS_SUCCESS)
                    status = dispatch(SD_VK_PIPELINE(mul_mat_i8_tensorwise, 6, MatParameters), 64, 32, {}, coop_rows, rows - coop_rows);
            }
            return status;
        };

        for (uint32_t first = 0; first < n;) {
            const uint32_t cols = std::min(chunk_cols, n - first);
            if (op.codebook) {
                const size_t packed_row = op.weight->nb[1], scale_row = op.relative_scale->nb[1];
                bindings[0]                                   = {nullptr, e->workspace, 0, size_t(cols) * k};
                bindings[2]                                   = range({op.weight_scale}, size_t(first) * sizeof(float), size_t(cols) * sizeof(float));
                bindings[4]                                   = op.bias ? range({op.bias}, size_t(first) * sizeof(float), size_t(cols) * sizeof(float)) : bindings[2];
                const ggml_ext_vulkan_binding decode_inputs[] = {
                    range({op.weight}, first * packed_row, cols * packed_row),
                    {op.codebook},
                    range({op.relative_scale}, first * scale_row, cols * scale_row),
                    bindings[0],
                };
                const uint32_t groups_count = cols * (k / 16);
                const uint32_t groups[]     = {std::min((groups_count + 127) / 128, d.info.max_group_count[0]), 1, 1};
                const auto pipeline         = SD_VK_PIPELINE(decode_w4a8, 4, uint32_t);
                const auto status           = d.api->dispatch(e->backend, &pipeline, decode_inputs, &groups_count, groups);
                if (status != GGML_STATUS_SUCCESS)
                    return status;
            }
            const auto status = multiply_chunk(first, cols);
            if (status != GGML_STATUS_SUCCESS)
                return status;
            first += cols;
        }
        ggml_status status = GGML_STATUS_SUCCESS;
        if (concat && ggml_nbytes(concat->src[0])) {
            ggml_ext_vulkan_binding src = {concat->src[0]}, prefix = range(dst, 0, ggml_nbytes(concat->src[0]));
            status = d.api->copy(e->backend, &src, &prefix);
        }
        return finish(e, d, output, dst, alias, status);
    }
    static ggml_status multiply_w4(const ggml_ext_execution_context* e, const Device& d, ggml_tensor* output) {
        SDW4Operation op;
        if (!sd_ggml_w4_describe(output, &op))
            return GGML_STATUS_FAILED;
        const uint32_t k = uint32_t(op.input->ne[0]), n = uint32_t(output->ne[0]), rows = uint32_t(ggml_nrows(output));
        const size_t scale_offset                     = size_t(k) * ((uint64_t(rows) + 3) / 4 * 4);
        const ggml_ext_vulkan_binding xs              = {op.input, nullptr, scale_offset, size_t(rows) * 4};
        std::vector<ggml_ext_vulkan_binding> bindings = {{op.weight}, {op.input, nullptr, 0, scale_offset}, {op.weight_scale}};
        bindings.push_back(xs);
        bindings.push_back({op.bias ? op.bias : op.weight_scale});
        ggml_ext_vulkan_binding dst;
        bool alias;
        if (!output_binding(e, d, output, bindings, dst, alias))
            return GGML_STATUS_FAILED;
        bindings.push_back(dst);
        struct Parameters {
            uint32_t n, rows, k, bias;
        };
        const Parameters pc = {n, rows, k, op.bias ? 1u : 0u};
        auto pipeline       = SD_VK_PIPELINE(mul_mat_w4a4_convrot, 6, Parameters);
        uint32_t tile_cols = 64, tile_rows = 32;
        const bool large_w4a4      = rows >= 512 && d.compute.shared_memory >= w4a4_large_shared;
        const bool decode_w4a4     = d.w4a4_cm2 && k % 256 == 0 && n % 64 == 0 && rows >= 128 &&
                                     aligned(op.weight, 16) && sizeof(sd_vulkan_shaders::mul_mat_w4a4_convrot_decode_cm2) > 4;
        const uint32_t constants[] = {64, large_w4a4 ? 128u : 64u, 64};
        const char* force_dp4a     = std::getenv("GGML_VK_W4_FORCE_DP4A");
        const bool use_matrix      = !(force_dp4a && std::atoi(force_dp4a)) && aligned(op.input, 16);
        if (use_matrix && d.w4a4_cm2) {
            pipeline = SD_VK_PIPELINE(mul_mat_w4a4_convrot_cm2, 6, Parameters);
            if (decode_w4a4) {
                struct DecodeParameters {
                    uint32_t n, rows, k, bias, row_offset;
                };
                DecodeParameters decoded    = {n, rows, k, pc.bias, 0};
                uint32_t decode_constants[] = {64, 128, 128, 1};
                pipeline                    = SD_VK_PIPELINE(mul_mat_w4a4_convrot_decode_cm2, 6, DecodeParameters);
                pipeline.constants          = decode_constants;
                pipeline.constant_count     = 4;
                uint32_t groups[]           = {n / 64, rows / 128, 1};
                auto status                 = d.api->dispatch(e->backend, &pipeline, bindings.data(), &decoded, groups);
                if (status == GGML_STATUS_SUCCESS && rows % 128) {
                    // Specialize the tail separately so bounds checks do not inhibit full-tile loads.
                    decoded.row_offset  = rows / 128 * 128;
                    decode_constants[1] = rows % 128 <= 64 ? 64 : 128;
                    decode_constants[3] = 0;
                    groups[1]           = 1;
                    status              = d.api->dispatch(e->backend, &pipeline, bindings.data(), &decoded, groups);
                }
                return finish(e, d, output, dst, alias, status);
            }
            pipeline.constants      = constants;
            pipeline.constant_count = 3;
            tile_cols               = constants[0];
            tile_rows               = constants[1];
        } else if (use_matrix && d.cm1_amd && rows >= GEMM_TILE && n % GEMM_TILE == 0 && aligned(op.weight, 8)) {
            pipeline                        = SD_VK_PIPELINE(mul_mat_w4a4_convrot_cm1_amd, 6, Parameters);
            pipeline.full_subgroups         = true;
            pipeline.required_subgroup_size = WAVE64;
            tile_cols                       = 128;
            tile_rows                       = 128;
        }
        const uint32_t groups[] = {(n + tile_cols - 1) / tile_cols, (rows + tile_rows - 1) / tile_rows, 1};
        auto status             = d.api->dispatch(e->backend, &pipeline, bindings.data(), &pc, groups);
        return finish(e, d, output, dst, alias, status);
    }
    static bool can_pack_rows(const Device& d, const ggml_tensor* n) {
        constexpr uint32_t threads = 128;
        const auto* input          = n->src[0];
        const size_t alignment     = ggml_is_quantized(input->type) ? sizeof(uint32_t) : 4 * sizeof(float);
        return bounded(d, n) && bounded(d, input) &&
               aligned(n, sizeof(uint32_t)) && aligned(input, alignment) &&
               ggml_nbytes(n) <= UINT32_MAX && ggml_nbytes(input) <= UINT32_MAX &&
               d.info.max_group_invocations >= threads && d.info.max_group_size[0] >= threads &&
               d.info.max_push_constants >= sizeof(PackParameters) && d.compute.shared_memory >= threads * sizeof(float);
    }
    static bool requantize_supports(ggml_backend_dev_t dev, const ggml_tensor* n, void*) {
        Device d;
        const auto k                       = n->src[0]->ne[0];
        constexpr uint32_t rotation_bytes  = 2 * 128 * 4 * sizeof(float);
        constexpr uint32_t reduction_bytes = 128 * sizeof(float);
        return k % ROT_GROUP == 0 && k <= max_dot_k &&
               device_info(dev, d) && d.compute.shared_memory >= rotation_bytes + reduction_bytes && can_pack_rows(d, n);
    }
    static bool quant1_supports(ggml_backend_dev_t dev, const ggml_tensor* n, void*) {
        Device d;
        int group;
        return sd_ggml_convrot_describe(n, &group) && group == 1 && n->ne[0] % 4 == 0 &&
               device_info(dev, d) && can_pack_rows(d, n);
    }
    static bool quant64_supports(ggml_backend_dev_t dev, const ggml_tensor* n, void*) {
        Device d;
        int group;
        return device_info(dev, d) && sd_ggml_convrot_describe(n, &group) && group == 64 &&
               bounded(d, n) && bounded(d, n->src[0]) && n->ne[0] <= UINT32_MAX &&
               ggml_nrows(n->src[0]) <= UINT32_MAX && d.info.max_group_invocations >= 16 && d.info.max_group_size[0] >= 16 &&
               (uint64_t(n->ne[0]) * ((ggml_nrows(n->src[0]) + 3) / 4 * 4)) % d.info.buffer_alignment == 0;
    }
    static bool quant_supports(ggml_backend_dev_t dev, const ggml_tensor* n, void*) {
        Device d;
        return device_info(dev, d) && can_quantize(d, n);
    }
    static bool mat_supports(ggml_backend_dev_t dev, const ggml_tensor* n, void*) {
        Device d;
        return device_info(dev, d) && can_matmul(d, n);
    }
    static int match(ggml_backend_dev_t dev, const ggml_cgraph* graph, int first, void*) {
        Device d;
        if (!device_info(dev, d) || d.info.fusion_disabled)
            return 0;
        if (int count = can_fuse_modulate_convrot(d, graph, first))
            return count;
        if (int count = can_fuse_i8_row_concat(d, graph, first))
            return count;
        if (int count = can_fuse_i8_residual(d, graph, first))
            return count;
        if (can_fuse_i8_swiglu_split(d, graph, first))
            return 3;
        if (can_fuse_i8_swiglu(d, graph, first))
            return 2;
        return match_activation(d, graph, first);
    }
    static void optimize(ggml_backend_dev_t dev, ggml_cgraph* graph, void*) {
        Device d;
        if (!device_info(dev, d) || d.info.fusion_disabled || d.compute.graph_optimization_disabled)
            return;
        for (int last = 1; last < count_nodes(graph); ++last) {
            int indices[6];
            int count = match_norm_modulate_convrot(d, graph, last, indices);
            if (!count)
                count = match_modulate_convrot(d, graph, last, indices);
            if (!count)
                count = match_i8_row_concat(d, graph, last, indices);
            if (!count)
                count = match_i8_residual(d, graph, last, indices);
            if (!count && match_i8_swiglu_split(d, graph, last, indices))
                count = 3;
            if (!count)
                continue;
            int first = indices[0];
            for (int j = 1; j < count; ++j) {
                if (!ggml_ext_graph_delay(graph, first, j, indices[j]))
                    break;
                first = indices[j] - j;
            }
        }
    }
    static bool may_alias(const ggml_tensor* output, const ggml_tensor* input) {
        size_t offset     = 0;
        const size_t size = ggml_nbytes(input);
        while (!input->data && input->view_src) {
            offset += input->view_offs;
            input = input->view_src;
        }
        // Unallocated inputs get allocator storage, separate from a preallocated output.
        if (!input->data)
            return false;
        if (!input->buffer)
            return true;
        if (output->buffer != input->buffer)
            return false;
        const auto dst = reinterpret_cast<uintptr_t>(output->data);
        const auto src = reinterpret_cast<uintptr_t>(input->data) + offset;
        return dst < src + size && src < dst + ggml_nbytes(output);
    }
    static ggml_status prepare(ggml_backend_t backend, ggml_tensor* const* nodes, int count, void**, size_t* bytes, void*) {
        const auto* output = nodes[count - 1];
        // Fresh outputs cannot alias external inputs except the residual's elementwise reuse.
        const bool fresh = !output->data && !output->view_src &&
                           (output->op == GGML_OP_CUSTOM || output->op == GGML_OP_GLU || output->op == GGML_OP_CONCAT ||
                            (output->op == GGML_OP_ADD && count > 1));
        *bytes           = fresh ? 0 : ggml_nbytes(output);
        if (output->data && output->buffer && !output->view_src) {
            bool alias = false;
            for (int i = 0; i < count; ++i)
                for (const auto* src : nodes[i]->src)
                    if (src && std::find(nodes, nodes + count, src) == nodes + count)
                        alias |= may_alias(output, src);
            if (!alias)
                *bytes = 0;
        }
        SDI8Operation op;
        if (sd_ggml_i8_describe(nodes[0], &op) && op.codebook) {
            Device d;
            if (!device_info(ggml_backend_get_device(backend), d))
                return GGML_STATUS_FAILED;
            *bytes += GGML_PAD(w4a8_chunk_cols(d, op) * op.k(), d.info.buffer_alignment);
        }
        return GGML_STATUS_SUCCESS;
    }
    static void destroy(void*, void*) {}
    static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, void*, void*) {
        Device d;
        if (!device_info(ggml_backend_get_device(e->backend), d))
            return GGML_STATUS_FAILED;
        if (ggml_ext_op_get(nodes[0]) == sd_ggml_w4_op())
            return multiply_w4(e, d, nodes[0]);
        if (ggml_ext_op_get(nodes[0]) == sd_ggml_requantize_i8_op())
            return pack_rows(e, d, nodes[0]);
        int group;
        if (sd_ggml_convrot_describe(nodes[count - 1], &group))
            return group == 1 && count == 1 ? pack_rows(e, d, nodes[0]) : quantize(e, d, nodes, count, group);
        return multiply(e, d, nodes, count);
    }

    struct ProjectionParameters {
        MatParameters mat;
        float eps;
        uint32_t prefix;
    };
    static_assert(sizeof(ProjectionParameters) == 44, "INT8 projection push constant layout mismatch");
    static bool projection_shape(const Device& d, const ggml_tensor* mat, const ggml_tensor* view) {
        SDI8Operation op;
        return view->op == GGML_OP_RESHAPE && view->src[0] == mat && !view->view_offs && ggml_is_contiguous(view) &&
               view->ne[0] == 128 && view->ne[3] == 1 && view->ne[0] * view->ne[1] == mat->ne[0] &&
               view->type == GGML_TYPE_F32 && view->ne[2] == ggml_nrows(mat) && view->ne[2] > 0 && view->ne[2] % projection_rows == 0 &&
               sd_ggml_i8_describe(mat, &op) && !op.codebook && op.packed && op.k() % (2 * 128) == 0 && can_matmul(d, mat);
    }
    static bool projection_supported(ggml_backend_dev_t dev, const Device& d, const ggml_tensor* mat, const ggml_tensor* view, const ggml_tensor* norm, const ggml_tensor* mul, const ggml_tensor* rope) {
        if (!projection_shape(d, mat, view) || norm->src[0] != view || !sd_vulkan_rope::fused_supports(dev, norm, mul, rope))
            return false;
        auto* pe = rope->src[1];
        int32_t interleaved;
        std::memcpy(&interleaved, ggml_ext_op_attributes(rope), sizeof(interleaved));
        for (const auto* input : {mul->src[1], pe}) {
            if (!bounded(d, input) || !aligned(input, 16))
                return false;
            for (auto* src = input; src; src = src->view_src)
                if (src == mat || src == view || src == norm || src == mul)
                    return false;
        }
        return interleaved && pe->ne[2] == 64 && ggml_is_contiguous(pe) && bounded(d, rope) && aligned(rope, 16);
    }
    static int match_projection(ggml_backend_dev_t dev, const ggml_cgraph* graph, int first, void*) {
        Device d;
        if (first + 4 >= count_nodes(graph) || !device_info(dev, d))
            return 0;
        auto** nodes = ggml_graph_nodes(const_cast<ggml_cgraph*>(graph)) + first;
        // K appends the rotated rows along axis 1. V appends before the
        // token/head permutation. Both casts produce contiguous FP16 heads.
        const bool value = nodes[2]->op == GGML_OP_CONCAT;
        if (value ? !projection_shape(d, nodes[0], nodes[1])
                  : !projection_supported(dev, d, nodes[0], nodes[1], nodes[2], nodes[3], nodes[4]))
            return 0;
        const int fallback = value ? 0 : 5;
        const int count    = value ? 5 : 7;
        SDI8Operation op;
        if (!d.info.float16 || sizeof(sd_vulkan_shaders::mul_mat_i8_kv_cm2) <= 4 || first + count > count_nodes(graph) ||
            !sd_ggml_i8_describe(nodes[0], &op) || op.bias)
            return fallback;
        const int axis   = value ? 2 : 1;
        const auto* join = nodes[value ? 2 : 5];
        const auto* copy = nodes[count - 1];
        if (join->op != GGML_OP_CONCAT || join->op_params[0] != axis || join->src[1] != nodes[value ? 1 : 4] ||
            !ggml_is_contiguous(join) || !sd_vulkan_bf16::half_cast(copy, nodes[count - 2]) ||
            !bounded(d, copy) || !aligned(copy, 8))
            return fallback;
        if (value) {
            const auto* permute = nodes[3];
            if (permute->op != GGML_OP_PERMUTE || permute->src[0] != join || permute->view_offs ||
                permute->op_params[0] != 0 || permute->op_params[1] != 2 || permute->op_params[2] != 1 || permute->op_params[3] != 3)
                return fallback;
        }
        const auto* prefix = join->src[0];
        for (auto* src = prefix; src; src = src->view_src)
            if (std::find(nodes, nodes + count, src) != nodes + count)
                return fallback;
        return prefix->type == GGML_TYPE_F32 && prefix->ne[axis] > 0 && ggml_is_contiguous(prefix) &&
                       bounded(d, prefix) && aligned(prefix, 16)
                   ? count
                   : fallback;
    }
    bool qkv_supported(ggml_backend_dev_t dev, const ggml_tensor* mat) {
        Device d;
        SDI8Operation op;
        return sizeof(sd_vulkan_shaders::mul_mat_i8_sage_v_cm2) > 4 && sd_ggml_i8_describe(mat, &op) &&
               !op.codebook && !op.w4a4 && op.packed && op.k() % (2 * GEMM_TILE) == 0 && mat->ne[0] % GEMM_TILE == 0 &&
               device_info(dev, d) && d.cm2 && can_matmul(d, mat);
    }
    ggml_status project_qkv(const ggml_ext_execution_context* e, ggml_tensor* mat, ggml_ext_vulkan_binding dst) {
        Device d;
        if (!device_info(ggml_backend_get_device(e->backend), d))
            return GGML_STATUS_FAILED;
        return multiply(e, d, &mat, 1, dst);
    }
    bool value_supported(ggml_backend_dev_t dev, const ggml_tensor* mat, const ggml_tensor* view) {
        Device d;
        SDI8Operation op;
        return sizeof(sd_vulkan_shaders::mul_mat_i8_sage_v_cm2) > 4 && sd_ggml_i8_describe(mat, &op) && !op.bias &&
               device_info(dev, d) && projection_shape(d, mat, view);
    }
    bool query_supported(ggml_backend_dev_t dev, const ggml_tensor* mat, const ggml_tensor* view, const ggml_tensor* const* rope) {
        Device d;
        SDI8Operation op;
        return sd_ggml_i8_describe(mat, &op) && !op.bias && device_info(dev, d) && d.compute.subgroup_arithmetic &&
               projection_supported(dev, d, mat, view, rope[0], rope[1], rope[2]);
    }
    static ggml_status dispatch_projection(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, ggml_ext_vulkan_binding dst, ggml_ext_vulkan_binding scales) {
        Device d;
        SDI8Operation op;
        if (!device_info(ggml_backend_get_device(e->backend), d) || !sd_ggml_i8_describe(nodes[0], &op))
            return GGML_STATUS_FAILED;
        const uint32_t k = uint32_t(op.k()), n = uint32_t(nodes[0]->ne[0]), rows = uint32_t(ggml_nrows(nodes[0]));
        const size_t size  = size_t(k) * rows;
        auto* output       = nodes[count - 1];
        const bool cast    = output->op == GGML_OP_CPY;
        const bool value   = count == 2 || nodes[2]->op == GGML_OP_CONCAT;
        const auto* prefix = cast ? nodes[value ? 2 : 5]->src[0] : nullptr;
        const auto* aux    = prefix ? prefix : op.bias ? op.bias
                                                       : op.weight_scale;
        // The bias slot also serves as the prefix input or Sage scale output.
        // Both of those fusions require a bias-free projection.
        std::vector<ggml_ext_vulkan_binding> bindings = {
            {op.weight},
            range({op.input}, 0, size),
            {op.weight_scale},
            range({op.input}, size, size_t(rows) * sizeof(float)),
            {aux},
            {value ? op.weight_scale : nodes[3]->src[1]},
            {value ? op.weight_scale : nodes[4]->src[1]},
        };
        const bool pack = dst.buffer != nullptr;
        bool alias      = false;
        if (pack && !value)
            bindings[4] = scales;
        if (!pack && !output_binding(e, d, output, bindings, dst, alias))
            return GGML_STATUS_FAILED;
        bindings.insert(bindings.begin() + 5, dst);
        const ProjectionParameters pc = {
            {n, rows, k, op.bias ? 1u : 0u, 0, 1.f, group_columns(n, k, 128, false, false), n, 0},
            value ? 0.f : param_f32(nodes[2], 0),
            prefix ? uint32_t(prefix->ne[value ? 2 : 1]) : 0u,
        };
        const uint32_t groups[]    = {n / 128, rows / projection_rows, 1};
        const uint32_t constants[] = {projection_rows, 1, 0, 128, 128, uint32_t(value), 0, k};
        auto pipeline              = pack ? SD_VK_PIPELINE(mul_mat_i8_sage_q_cm2, 8, ProjectionParameters)
                                          : SD_VK_PIPELINE(mul_mat_i8_rope_cm2, 8, ProjectionParameters);
        if (pack && value)
            pipeline = SD_VK_PIPELINE(mul_mat_i8_sage_v_cm2, 8, ProjectionParameters);
        if (cast)
            pipeline = SD_VK_PIPELINE(mul_mat_i8_kv_cm2, 8, ProjectionParameters);
        pipeline.constants              = constants;
        pipeline.constant_count         = uint32_t(sizeof(constants) / sizeof(constants[0]));
        pipeline.required_subgroup_size = 32;
        pipeline.full_subgroups         = true;
        const auto status               = d.api->dispatch(e->backend, &pipeline, bindings.data(), &pc, groups);
        return finish(e, d, output, dst, alias, status);
    }
    ggml_status project_value(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, ggml_ext_vulkan_binding values) {
        return dispatch_projection(e, nodes, 2, values, {});
    }
    ggml_status project_query(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, ggml_ext_vulkan_binding query, ggml_ext_vulkan_binding scales) {
        return dispatch_projection(e, nodes, 5, query, scales);
    }
    static ggml_status project(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, void*, void*) {
        return dispatch_projection(e, nodes, count, {}, {});
    }
    bool register_projection(ggml_backend_t backend) {
        auto dev = ggml_backend_get_device(backend);
        Device d;
        using namespace sd_vulkan_shaders;
        if (!device_info(dev, d) || d.info.fusion_disabled || !d.cm2 || !d.info.subgroup_size_control ||
            d.info.subgroup_min_size > 32 || d.info.subgroup_max_size < 32 || !d.info.full_subgroups || !d.info.subgroup_shuffle ||
            d.info.max_group_size[0] < 128 || d.info.max_group_invocations < 128 || d.compute.shared_memory < 16 * 128 * sizeof(float) ||
            d.info.max_push_constants < sizeof(ProjectionParameters) || sizeof(mul_mat_i8_rope_cm2) <= 4 || sizeof(mul_mat_i8_probe_cm2) <= 4 ||
            !sd_vulkan_attention::probe(backend, {"sd.i8_probe_cm2.vulkan", mul_mat_i8_probe_cm2, sizeof(mul_mat_i8_probe_cm2), 1, 0, nullptr, 0, 32, true}))
            return false;
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.i8_rope_cm2.vulkan.v1";
        desc.op                   = GGML_OP_CUSTOM;
        desc.custom_op            = sd_ggml_i8_op();
        desc.priority             = 300;
        desc.match                = match_projection;
        desc.prepare              = prepare;
        desc.destroy              = destroy;
        desc.execute              = project;
        GGML_ASSERT(ggml_ext_register_kernel(dev, &desc));
        return sizeof(mul_mat_i8_sage_q_cm2) > 4;
    }

    struct LoRAMergeParams {
        uint32_t k, rows, count, group, scalar, rounding_seed;
    };
    static bool lora_supports(ggml_backend_dev_t dev, const ggml_tensor* dst, void*) {
        Device d;
        SDI8LoRAMerge op;
        return sd_ggml_i8_lora_merge_describe(dst, &op) && device_info(dev, d) &&
               ggml_nelements(op.weight) % 4 == 0 && op.workspace_size() <= std::min<size_t>(d.info.max_buffer_range, UINT32_MAX / 2) &&
               d.info.max_group_invocations >= 256 && d.info.max_group_size[0] >= 256 && d.compute.shared_memory >= 2048 &&
               bounded(d, dst) && bounded(d, op.weight) && bounded(d, op.scale) && bounded(d, op.diff);
    }
    static ggml_status lora_prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* bytes, void*) {
        SDI8LoRAMerge op;
        if (!sd_ggml_i8_lora_merge_describe(nodes[0], &op))
            return GGML_STATUS_FAILED;
        *bytes = op.workspace_size();
        return GGML_STATUS_SUCCESS;
    }
    static ggml_status lora_execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
        Device device;
        SDI8LoRAMerge op;
        if (!sd_ggml_i8_lora_merge_describe(nodes[0], &op) || !device_info(ggml_backend_get_device(e->backend), device))
            return GGML_STATUS_FAILED;
        const LoRAMergeParams pc                 = {uint32_t(op.weight->ne[0]), uint32_t(op.weight->ne[1]), uint32_t(ggml_nelements(op.weight)),
                                                    uint32_t(op.attributes.group), op.scalar_scale(), op.attributes.rounding_seed};
        const ggml_ext_vulkan_binding bindings[] = {{op.weight}, {op.scale}, {op.diff}, {nodes[0]}, {nullptr, e->workspace, 0, op.workspace_size()}};
        auto pipeline                            = SD_VK_PIPELINE(i8_lora_merge, 5, LoRAMergeParams);
        const uint32_t workgroups[]              = {(pc.count + 255) / 256, pc.rows, 1, (pc.count / 4 + 255) / 256};
        for (uint32_t stage = 0; stage < 4; ++stage) {
            pipeline.constants      = &stage;
            pipeline.constant_count = 1;
            const uint32_t groups[] = {std::min(workgroups[stage], device.info.max_group_count[0]), 1, 1};
            const auto status       = device.api->dispatch(e->backend, &pipeline, bindings, &pc, groups);
            if (status != GGML_STATUS_SUCCESS)
                return status;
        }
        return GGML_STATUS_SUCCESS;
    }
#undef SD_VK_PIPELINE
}

bool sd_ggml_vulkan_i8_swiglu_supported(ggml_backend_dev_t device, const ggml_tensor* projected) {
    using namespace sd_vulkan_i8;
    Device d;
    return is_mat(projected) && device_info(device, d) && !d.info.fusion_disabled && swiglu_projection(d, projected);
}

void sd_ggml_register_vulkan_i8(ggml_backend_dev_t device) {
    using namespace sd_vulkan_i8;
    Device info;
    if (!device_info(device, info))
        return;
    ggml_ext_kernel_desc d = {};
    d.abi_version          = GGML_EXT_ABI_VERSION;
    d.priority             = 100;
    d.op                   = GGML_OP_CUSTOM;
    d.name                 = "sd.i8_lora_merge.vulkan.v2";
    d.custom_op            = sd_ggml_i8_lora_merge_op();
    d.supports             = lora_supports;
    d.prepare              = lora_prepare;
    d.destroy              = destroy;
    d.execute              = lora_execute;
    GGML_ASSERT(ggml_ext_register_kernel(device, &d));
    d.prepare   = prepare;
    d.destroy   = destroy;
    d.execute   = execute;
    d.name      = "sd.requantize_i8.vulkan.v1";
    d.custom_op = sd_ggml_requantize_i8_op();
    d.supports  = requantize_supports;
    GGML_ASSERT(ggml_ext_register_kernel(device, &d));
    d.name      = "sd.quantize_i8_convrot.vulkan.v1";
    d.op        = GGML_OP_CUSTOM;
    d.custom_op = sd_ggml_convrot_op();
    d.supports  = quant_supports;
    GGML_ASSERT(ggml_ext_register_kernel(device, &d));
    d.name     = "sd.quantize_i8_convrot.h64.vulkan.v1";
    d.supports = quant64_supports;
    GGML_ASSERT(ggml_ext_register_kernel(device, &d));
    d.name     = "sd.quantize_i8_rowwise.vulkan.v1";
    d.supports = quant1_supports;
    GGML_ASSERT(ggml_ext_register_kernel(device, &d));
    d.name      = "sd.linear_w4_convrot.vulkan.v1";
    d.custom_op = sd_ggml_w4_op();
    d.supports  = w4_supports;
    GGML_ASSERT(ggml_ext_register_kernel(device, &d));
    d.name      = "sd.linear_i8.vulkan.v1";
    d.op        = GGML_OP_CUSTOM;
    d.custom_op = sd_ggml_i8_op();
    d.supports  = mat_supports;
    GGML_ASSERT(ggml_ext_register_kernel(device, &d));
    d.priority  = 200;
    d.supports  = nullptr;
    d.match     = match;
    d.optimize  = optimize;
    d.name      = "sd.linear_i8.fused.vulkan.v1";
    d.op        = GGML_OP_CUSTOM;
    d.custom_op = sd_ggml_i8_op();
    GGML_ASSERT(ggml_ext_register_kernel(device, &d));
    d.optimize  = nullptr;
    d.name      = "sd.modulate_convrot.vulkan.v1";
    d.custom_op = sd_ggml_modulate_op();
    GGML_ASSERT(ggml_ext_register_kernel(device, &d));
    d.custom_op = nullptr;
    const struct {
        ggml_op op;
        const char* name;
    } fusions[] = {
        {GGML_OP_MUL, "sd.mul_convrot.vulkan.v1"},
        {GGML_OP_NORM, "sd.norm_convrot.vulkan.v1"},
        {GGML_OP_RMS_NORM, "sd.rms_modulate_convrot.vulkan.v1"},
        {GGML_OP_GLU, "sd.swiglu_convrot.vulkan.v1"},
        {GGML_OP_UNARY, "sd.unary_convrot.vulkan.v1"},
        {GGML_OP_SCALE, "sd.scale_convrot.vulkan.v1"}};
    for (const auto& fusion : fusions) {
        if ((fusion.op == GGML_OP_MUL && !info.amd) || (fusion.op == GGML_OP_NORM && info.amd && !info.radv))
            continue;
        d.op   = fusion.op;
        d.name = fusion.name;
        GGML_ASSERT(ggml_ext_register_kernel(device, &d));
    }
}
