#include "attention_cm1_amd.h"
#include "attention_cm1_probe.h"
#include "attention_cm1_wave64.h"
#include "attention_cm1_wave64_direct.h"
#include "attention_pack_v.h"
#include "attention_tile.h"
#include "core/console_output.h"
#include "core/ggml_compat.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_extensions.h"
#include "ggml-cpp.h"
#include "ggml-ext-vulkan.h"
#include "projection.hpp"
#include "rope.hpp"
#include "sage_cm1_k16.h"
#include "sage_cm1_k16_fp8.h"
#include "sage_cm1_k16_fp8_half.h"
#include "sage_cm1_k16_int8.h"
#include "sage_cm1_k32.h"
#include "sage_cm1_k32_fp8.h"
#include "sage_cm1_k32_fp8_direct.h"
#include "sage_cm1_k32_fp8_half.h"
#include "sage_cm1_k32_fp8_half_direct.h"
#include "sage_cm1_k32_int8.h"
#include "sage_cm1_probe.h"
#include "sage_fp8_probe_k16.h"
#include "sage_fp8_probe_k32.h"
#include "sage_p_probe.h"
#include "sage_pack_qk.h"
#include "sage_pack_v.h"
#include "sage_pack_v_fp8.h"
#include "sage_pack_v_fp8_split.h"
#include "sage_stats.h"
#include "sage_stats_split.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <mutex>

#include <iterator>
#include "shaders/attention_params.h"
#include "shaders/wmma_layout.h"

namespace sd_vulkan_attention {
    using namespace sd_vulkan_layout;
    static bool strided_input(const ggml_tensor* t, size_t vector_elements) {
        const size_t element = ggml_type_size(t->type);
        if (t->nb[0] != element)
            return false;
        for (int axis = 1; axis < GGML_MAX_DIMS; ++axis)
            if (t->ne[axis] > 1 && (t->nb[axis] % (vector_elements * element) || t->nb[axis] / element > UINT32_MAX))
                return false;
        return true;
    }

    static Strides strides(const ggml_tensor* t, bool swap_heads = false) {
        auto elements = [t](int axis) {
            return t->ne[axis] > 1 ? uint32_t(t->nb[axis] / ggml_type_size(t->type)) : 0u;
        };
        return {elements(swap_heads ? 2 : 1), elements(swap_heads ? 1 : 2), elements(3)};
    }

    static uint32_t key_tile(int64_t dim) {
        return dim > 128 ? 32 : 64;
    }

    static bool supported_dim(int64_t dim) {
        return dim == 40 || dim == 52 || dim == 64 || dim == 72 || dim == 80 || dim == 96 ||
               dim == 120 || dim == 128 || dim == 160 || dim == 256 || dim == 320;
    }

    static const ggml_ext_vulkan_api* api(ggml_backend_dev_t dev) {
        auto query = reinterpret_cast<ggml_ext_vulkan_api_fn>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(dev), "ggml_ext_vulkan_v1"));
        return query ? query() : nullptr;
    }

    static constexpr uint32_t lds_row_bytes(uint32_t tiles) {
        return (VECTORS_PER_ROW * tiles + LDS_PAD_VECTORS) * HALF_PER_VECTOR * sizeof(ggml_fp16_t);
    }

    static bool available(ggml_backend_dev_t dev, uint32_t& shared_memory) {
        const auto* service = api(dev);
        if (!service || sizeof(sd_vulkan_shaders::attention_cm1_amd) <= 4 || !sd_backend_is_amd_vulkan(dev))
            return false;
        ggml_ext_vulkan_device_info info;
        if (!service->device_info(dev, &info) || !info.float16 || !info.full_subgroups || !info.subgroup_shuffle ||
            !info.subgroup_size_control || info.subgroup_min_size > WAVE32 || info.subgroup_max_size < WAVE32 ||
            info.max_group_size[0] < ATTN_THREADS || info.max_group_size[1] < ATTN_PACK_THREADS_Y || info.max_group_invocations < ATTN_THREADS)
            return false;
        auto query          = reinterpret_cast<ggml_ext_vulkan_compute_api_fn>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(dev), "ggml_ext_vulkan_compute_v1"));
        const auto* compute = query ? query() : nullptr;
        ggml_ext_vulkan_compute_info properties;
        if (!compute || !compute->properties(dev, &properties) || !properties.subgroup_arithmetic)
            return false;
        shared_memory = properties.shared_memory;
        ggml_ext_vulkan_matrix_properties prop;
        for (uint32_t i = 0; compute->matrix_properties(dev, i, &prop); ++i) {
            if (!prop.flexible && !prop.workgroup_scope && !prop.saturating &&
                prop.a == GGML_TYPE_F16 && prop.b == GGML_TYPE_F16 &&
                prop.accumulator == GGML_TYPE_F32 && prop.result == GGML_TYPE_F32 &&
                prop.m == WMMA_EDGE && prop.n == WMMA_EDGE && prop.k == WMMA_EDGE)
                return true;
        }
        return false;
    }

    struct Layout {
        uint32_t input, accumulator;
        bool direct_fragments    = false;
        uint32_t wave64_channels = 0;
        uint32_t shared_memory   = 0;

        bool direct_k() const { return direct_fragments && input == REPLICATED_B; }
    };

    static std::mutex layouts_mutex;
    static std::map<ggml_backend_dev_t, Layout> registered_layouts;

    static uint32_t probe(ggml_backend_t backend, const ggml_ext_vulkan_pipeline& pipeline) {
        const uint32_t wave = pipeline.required_subgroup_size;
        if (wave != WAVE32 && wave != WAVE64)
            return 0;
        const auto* service = api(ggml_backend_get_device(backend));
        ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead(), nullptr, true}));
        if (!ctx)
            return 0;
        auto* result = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, wave);
        ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        if (!buffer)
            return 0;

        const ggml_ext_vulkan_binding binding = {result};
        const uint32_t groups[]               = {1, 1, 1};
        if (service->dispatch(backend, &pipeline, &binding, nullptr, groups) != GGML_STATUS_SUCCESS)
            return 0;
        ggml_backend_synchronize(backend);
        uint32_t lanes[WAVE64];
        ggml_backend_tensor_get(result, lanes, 0, wave * sizeof(uint32_t));
        for (uint32_t i = 1; i < wave; ++i)
            if (lanes[i] != lanes[0])
                return 0;
        return lanes[0];
    }

    static uint32_t probe_wave(ggml_backend_t backend, uint32_t wave) {
        using namespace sd_vulkan_shaders;
        return probe(backend, {"sd.attention_cm1_probe.vulkan", attention_cm1_probe,
                               sizeof(attention_cm1_probe), 1, 0, &wave, 1, wave, true});
    }

    static Layout probe_layout(ggml_backend_t backend, uint32_t shared_memory) {
        using namespace sd_vulkan_shaders;
        const auto bits       = probe_wave(backend, WAVE32);
        const bool replicated = bits == (REPLICATED_A | REPLICATED_B | INTERLEAVED_C);
        if (replicated || bits == (PACKED_A | PACKED_B | PACKED_C)) {
            Layout layout  = replicated ? Layout{REPLICATED_B, INTERLEAVED_C, true} : Layout{PACKED_B, PACKED_C, true};
            const auto dev = ggml_backend_get_device(backend);
            ggml_ext_vulkan_device_info info;
            const auto size = replicated ? sizeof(attention_cm1_wave64_direct) : sizeof(attention_cm1_wave64);
            if (size > 4 && api(dev)->device_info(dev, &info) && info.subgroup_max_size >= WAVE64 &&
                probe_wave(backend, WAVE64) == (replicated ? REPLICATED_WAVE64 : PACKED_WAVE64)) {
                // Replicated Wave64 stages 128 FP16 query rows per workgroup.
                layout.wave64_channels = replicated ? shared_memory / (ATTN_ROWS * sizeof(ggml_fp16_t)) : UINT32_MAX;
            }
            return layout;
        }
        // Eight logical inputs with interleaved accumulators use cooperative loads for A.
        const uint32_t input = bits & (PACKED_B | INTERLEAVED_B | REPLICATED_B);
        const uint32_t acc   = bits & (PACKED_C | INTERLEAVED_C);
        if ((input != PACKED_B && input != INTERLEAVED_B && input != REPLICATED_B) ||
            (acc != PACKED_C && acc != INTERLEAVED_C))
            return {};
        return {input, acc, acc == INTERLEAVED_C && input != REPLICATED_B};
    }

    static size_t packed_bytes(const ggml_tensor* v) {
        const size_t tile = key_tile(v->ne[0]);
        return GGML_PAD(size_t(v->ne[1]), tile) * GGML_PAD(size_t(v->ne[0]), WMMA_EDGE) * v->ne[2] * v->ne[3] * sizeof(ggml_fp16_t);
    }

    static size_t pack_groups(const ggml_tensor* v) {
        const size_t tile = key_tile(v->ne[0]);
        return GGML_PAD(size_t(v->ne[1]), tile) / ATTN_PACK_EDGE * ((v->ne[0] + ATTN_PACK_EDGE - 1) / ATTN_PACK_EDGE);
    }

    static bool direct_fragments(ggml_backend_dev_t dev, const ggml_tensor* dst, const Layout& layout) {
        const auto dim = dst->src[0]->ne[0];
        // The packer writes full 32-channel tiles. Above 256 channels the direct
        // fragment path was slower than shared staging on Wave32.
        constexpr int64_t max_direct_channels = 256;
        if (!layout.direct_fragments || dst->src[3] || dim % ATTN_PACK_EDGE || dim > max_direct_channels)
            return false;
        const auto bytes = packed_bytes(dst->src[2]);
        const auto limit = ggml_backend_buft_get_max_size(ggml_backend_dev_buffer_type(dev));
        if (layout.direct_k())
            return bytes <= limit;
        ggml_ext_vulkan_device_info info;
        return api(dev)->device_info(dev, &info) && bytes % info.buffer_alignment == 0 &&
               bytes <= info.max_buffer_range / 2 && bytes <= limit / 2;
    }

    struct QueryTile {
        uint32_t rows   = ATTN_ROWS;
        uint32_t staged = 0;
    };

    static QueryTile query_tile(const Layout& layout, uint32_t dim, bool direct) {
        // Budget the FP32 score/output and FP16 probability/query fragments against
        // 256 VGPRs per lane. Replicated inputs occupy twice as many registers.
        const uint32_t tiles              = (dim + WMMA_EDGE - 1) / WMMA_EDGE;
        const uint32_t keys               = key_tile(dim);
        const bool replicated             = layout.input == REPLICATED_B;
        constexpr uint32_t vgprs_per_lane = 256;
        const uint32_t input_words        = (replicated ? WMMA_EDGE : FRAGMENT32) / HALF_PER_WORD;
        const uint32_t registers          = (tiles + keys / WMMA_EDGE) * (FRAGMENT32 + input_words);
        if (registers <= vgprs_per_lane || dim % WMMA_EDGE || (direct && dim <= layout.wave64_channels))
            return {};

        const uint32_t staged    = replicated ? tiles : tiles / 2;
        const uint32_t key_bytes = direct ? 0 : keys * lds_row_bytes(tiles);
        const uint32_t row_bytes = lds_row_bytes(staged);
        for (uint32_t rows = ATTN_ROWS; rows >= WMMA_EDGE; rows /= 2)
            if (key_bytes + rows * row_bytes <= layout.shared_memory)
                return {rows, staged};
        return {};
    }

    static bool aligned(const ggml_tensor* t, size_t alignment) {
        size_t offset = 0;
        while (!t->data && t->view_src) {
            offset += t->view_offs;
            t = t->view_src;
        }
        return (reinterpret_cast<uintptr_t>(t->data) + offset) % alignment == 0;
    }

    static bool supports(ggml_backend_dev_t dev, const ggml_tensor* dst, void* user_data) {
        const auto* q    = dst->src[0];
        const auto* k    = dst->src[1];
        const auto* v    = dst->src[2];
        const auto* mask = dst->src[3];
        if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[0] != k->ne[1] || mask->ne[1] < q->ne[1] ||
                     mask->ne[2] <= 0 || q->ne[2] % mask->ne[2] != 0 || mask->ne[3] <= 0 || q->ne[3] % mask->ne[3] != 0))
            return false;
        const bool cast_v = v->type == GGML_TYPE_F32;
        float params[3];
        std::memcpy(params, dst->op_params, sizeof(params));
        if (dst->src[4] || dst->src[5] || !std::isfinite(params[0]) || params[1] != 0.f || params[2] != 0.f ||
            q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || (!cast_v && v->type != GGML_TYPE_F16) ||
            dst->type != GGML_TYPE_F32 || dst->view_src || !supported_dim(q->ne[0]) || k->ne[0] != q->ne[0] ||
            q->ne[1] < 512 || k->ne[1] < 512 || q->ne[3] <= 0 || q->ne[3] != k->ne[3] ||
            !ggml_are_same_shape(k, v) || k->ne[2] <= 0 || q->ne[2] <= 0 || q->ne[2] % k->ne[2] != 0)
            return false;
        ggml_ext_vulkan_device_info info;
        const auto& layout       = *static_cast<const Layout*>(user_data);
        const uint32_t dim       = uint32_t(q->ne[0]);
        const bool direct        = direct_fragments(dev, dst, layout);
        const bool tiled         = direct && !layout.direct_k();
        const uint32_t key_width = dim % HALF_PER_VECTOR ? VECTOR_COMPONENTS : HALF_PER_VECTOR;
        if (!strided_input(q, VECTOR_COMPONENTS) || !strided_input(k, tiled ? 1 : key_width) || !strided_input(v, 1) ||
            (cast_v && (v->op != GGML_OP_PERMUTE || !direct)))
            return false;
        const uint32_t pack_bytes = ATTN_PACK_EDGE * (ATTN_PACK_EDGE + 1) * sizeof(ggml_fp16_t);
        const uint32_t key_bytes  = direct ? 0 : key_tile(dim) * lds_row_bytes((dim + WMMA_EDGE - 1) / WMMA_EDGE);
        const auto tile           = query_tile(layout, dim, direct);
        if (std::max(pack_bytes, key_bytes) > layout.shared_memory || !api(dev)->device_info(dev, &info) ||
            (q->ne[1] + tile.rows - 1) / tile.rows > info.max_group_count[0] ||
            pack_groups(v) > info.max_group_count[0] || q->ne[2] > info.max_group_count[1] || q->ne[3] > info.max_group_count[2] ||
            packed_bytes(v) > info.max_buffer_range || packed_bytes(v) > ggml_backend_buft_get_max_size(ggml_backend_dev_buffer_type(dev)) || (cast_v && info.fusion_disabled))
            return false;
        for (const auto* t : {q, k, v, dst, mask}) {
            if (!t)
                continue;
            if ((t == dst || t == mask) && !ggml_is_contiguous(t))
                return false;
            if (ggml_nbytes(t) > info.max_buffer_range || !aligned(t, info.buffer_alignment))
                return false;
        }
        return true;
    }

    enum ProjectionNode { attention_node,
                          scale_node,
                          view_node,
                          reshape_node,
                          mat_node,
                          bias_node,
                          projection_count };
    constexpr int scaled_count             = scale_node + 1;
    constexpr int value_scale_permute      = 2;
    constexpr int value_cont_scale_permute = value_scale_permute + 1;

    static size_t projection_bytes(const ggml_tensor* input) {
        return ggml_nelements(input) * sizeof(ggml_fp16_t);
    }

    static int match_scale(ggml_backend_dev_t dev, const ggml_cgraph* graph, int first, void* user_data) {
        auto* g = const_cast<ggml_cgraph*>(graph);
        if (first + 1 >= ggml_graph_n_nodes(g))
            return 0;
        const auto* attn  = ggml_graph_node(g, first);
        const auto* scale = ggml_graph_node(g, first + 1);
        if (scale->op != GGML_OP_SCALE || scale->src[0] != attn || scale->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(scale, attn) || !ggml_is_contiguous(scale) || scale->view_src || scale->data || scale->buffer ||
            !supports(dev, attn, user_data) || !direct_fragments(dev, attn, *static_cast<const Layout*>(user_data)))
            return 0;
        ggml_ext_vulkan_device_info info;
        float params[2];
        std::memcpy(params, scale->op_params, sizeof(params));
        if (!api(dev)->device_info(dev, &info) || info.fusion_disabled ||
            !std::isfinite(params[0]) || params[1] != 0.f)
            return 0;
        if (attn->ne[3] != 1 || first + bias_node >= ggml_graph_n_nodes(g))
            return scaled_count;
        const auto* view    = ggml_graph_node(g, first + view_node);
        const auto* reshape = ggml_graph_node(g, first + reshape_node);
        const auto* mat     = ggml_graph_node(g, first + mat_node);
        if (view->op != GGML_OP_VIEW || view->src[0] != scale || view->view_offs || !ggml_are_same_shape(view, scale) ||
            !ggml_is_contiguous(view) || reshape->op != GGML_OP_RESHAPE || reshape->src[0] != view || reshape->view_offs ||
            reshape->ne[0] != scale->ne[0] * scale->ne[1] || reshape->ne[1] != scale->ne[2] || mat->src[1] != reshape ||
            !sd_vulkan_bf16::attention_projection(dev, g, first + mat_node))
            return scaled_count;
        for (int i = 1; i < mat_node; ++i) {
            const auto* node = ggml_graph_node(g, first + i);
            if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_graph_use_count(g, node) != 1)
                return scaled_count;
        }
        const auto& layout   = *static_cast<const Layout*>(user_data);
        const size_t scratch = packed_bytes(attn->src[2]) * (layout.direct_k() ? 1 : 2);
        const size_t limit   = std::min<size_t>(info.max_buffer_range, ggml_backend_buft_get_max_size(ggml_backend_dev_buffer_type(dev)));
        return scratch % info.buffer_alignment == 0 && scratch <= limit && projection_bytes(reshape) <= limit - scratch ? projection_count : scaled_count;
    }

    static int value_prefix(const ggml_tensor* first) {
        return first->op == GGML_OP_CONT ? value_cont_scale_permute : first->op == GGML_OP_SCALE ? value_scale_permute
                                                                                                 : 0;
    }

    static int match_values(ggml_backend_dev_t dev, const ggml_cgraph* graph, int first, void* data) {
        auto* g           = const_cast<ggml_cgraph*>(graph);
        const auto* start = ggml_graph_node(g, first);
        const int prefix  = value_prefix(start);
        const int index   = first + prefix;
        if (index >= ggml_graph_n_nodes(g))
            return 0;
        const auto* attn    = ggml_graph_node(g, index);
        const auto* permute = ggml_graph_node(g, index - 1);
        const auto* scale   = ggml_graph_node(g, index - value_scale_permute);
        if (attn->op != GGML_OP_FLASH_ATTN_EXT || attn->src[2] != permute ||
            permute->op != GGML_OP_PERMUTE || permute->src[0] != scale ||
            permute->op_params[0] != 0 || permute->op_params[1] != 2 || permute->op_params[2] != 1 || permute->op_params[3] != 3 ||
            scale->op != GGML_OP_SCALE || scale->type != GGML_TYPE_F32 || (prefix == value_cont_scale_permute && scale->src[0] != start))
            return 0;
        const auto* src = start->src[0];
        float params[2];
        std::memcpy(params, scale->op_params, sizeof(params));
        ggml_ext_vulkan_device_info info;
        if (!std::isfinite(params[0]) || params[1] != 0.f || src->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(src, scale) || !strided_input(src, 1) ||
            !api(dev)->device_info(dev, &info) || info.fusion_disabled || ggml_nbytes(src) > info.max_buffer_range ||
            !aligned(src, info.buffer_alignment) || !supports(dev, attn, data))
            return 0;
        const int tail = match_scale(dev, graph, index, data);
        return prefix + (tail ? tail : 1);
    }

    static ggml_status prepare(ggml_backend_t backend, ggml_tensor* const* nodes, int count, void**, size_t* bytes, void* user_data) {
        const int prefix = value_prefix(nodes[0]);
        nodes += prefix;
        count -= prefix;
        const auto& layout = *static_cast<const Layout*>(user_data);
        const bool tiled   = !layout.direct_k() && direct_fragments(ggml_backend_get_device(backend), nodes[0], layout);
        *bytes             = packed_bytes(nodes[0]->src[2]) * (tiled ? 2 : 1);
        if (count == projection_count)
            *bytes += projection_bytes(nodes[reshape_node]);
        return GGML_STATUS_SUCCESS;
    }

    static void destroy(void*, void*) {}

    static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, void*, void* user_data) {
        using namespace sd_vulkan_shaders;
        const auto* service = api(ggml_backend_get_device(e->backend));
        const int prefix    = value_prefix(nodes[0]);
        const auto* source  = prefix ? nodes[0]->src[0] : nodes[0]->src[2];
        float value_scale   = 1.f;
        if (prefix)
            std::memcpy(&value_scale, nodes[prefix - value_scale_permute]->op_params, sizeof(float));
        nodes += prefix;
        count -= prefix;
        const auto* dst  = nodes[0];
        const auto* q    = dst->src[0];
        const auto* k    = dst->src[1];
        const auto* v    = dst->src[2];
        const auto* mask = dst->src[3];
        Parameters pc    = {uint32_t(q->ne[1]), uint32_t(k->ne[1]), uint32_t(q->ne[2] / k->ne[2]), 0.f,
                            mask ? uint32_t(mask->ne[1]) : 0u, mask ? uint32_t(mask->ne[2]) : 1u, 1.f,
                            mask ? uint32_t(mask->ne[3]) : 1u, strides(q), strides(k)};
        if (count >= scaled_count)
            std::memcpy(&pc.output_scale, nodes[1]->op_params, sizeof(float));
        std::memcpy(&pc.scale, dst->op_params, sizeof(pc.scale));
        const auto& layout                            = *static_cast<const Layout*>(user_data);
        const bool direct                             = direct_fragments(ggml_backend_get_device(e->backend), dst, layout);
        const bool tiled                              = direct && !layout.direct_k();
        const bool paired                             = direct && q->ne[0] <= layout.wave64_channels;
        const auto tile                               = query_tile(layout, uint32_t(q->ne[0]), direct);
        const bool interleave_v                       = !paired && layout.accumulator == INTERLEAVED_C;
        const uint32_t output                         = count == projection_count ? (nodes[mat_node]->src[0]->type == GGML_TYPE_F16 ? ATTN_OUTPUT_HALF : ATTN_OUTPUT_BF16) : ATTN_OUTPUT_FLOAT;
        const uint32_t constants[]                    = {uint32_t(q->ne[0]), key_tile(q->ne[0]), layout.input, layout.accumulator, mask ? 1u : 0u, uint32_t(direct), output, PARTS32 * tile.rows, tile.staged};
        const uint32_t wave64[]                       = {constants[0], constants[1], output};
        const uint32_t pack_constants[]               = {constants[0], constants[1], uint32_t(tiled), uint32_t(v->type == GGML_TYPE_F32), uint32_t(interleave_v), uint32_t(prefix != 0)};
        const PackParameters pack_params              = {pc.keys, value_scale, strides(source, prefix != 0), pc.k};
        const ggml_ext_vulkan_binding keys            = tiled ? ggml_ext_vulkan_binding{nullptr, e->workspace, packed_bytes(v), packed_bytes(v)}
                                                              : ggml_ext_vulkan_binding{k};
        const ggml_ext_vulkan_binding packed          = {nullptr, e->workspace, 0, packed_bytes(v)};
        const ggml_ext_vulkan_binding pack_bindings[] = {{source}, packed, {k}, tiled ? keys : packed};
        const ggml_ext_vulkan_pipeline pack           = {"sd.attention_pack_v.vulkan", attention_pack_v, sizeof(attention_pack_v),
                                                         4, sizeof(pack_params), pack_constants, std::size(pack_constants), 0, false};
        const uint32_t grid[]                         = {uint32_t(pack_groups(v)), uint32_t(v->ne[2]), uint32_t(v->ne[3])};
        auto status                                   = service->dispatch(e->backend, &pack, pack_bindings, &pack_params, grid);
        if (status != GGML_STATUS_SUCCESS)
            return status;

        ggml_ext_vulkan_binding destination = {nodes[count - 1]};
        if (output)
            destination = {nullptr, e->workspace, packed.size * (tiled ? 2 : 1), projection_bytes(nodes[reshape_node])};
        const ggml_ext_vulkan_binding bindings[] = {{q}, keys, packed, destination, {mask ? mask : k}};
        const ggml_ext_vulkan_pipeline pipeline  = paired && layout.direct_k()
                                                       ? ggml_ext_vulkan_pipeline{"sd.attention_cm1_wave64_direct.vulkan", attention_cm1_wave64_direct, sizeof(attention_cm1_wave64_direct),
                                                                                  4, sizeof(pc), wave64, std::size(wave64), WAVE64, true}
                                                   : paired
                                                       ? ggml_ext_vulkan_pipeline{"sd.attention_cm1_wave64.vulkan", attention_cm1_wave64, sizeof(attention_cm1_wave64),
                                                                                  4, sizeof(pc), wave64, std::size(wave64), WAVE64, true}
                                                       : ggml_ext_vulkan_pipeline{"sd.attention_cm1_amd.vulkan", attention_cm1_amd, sizeof(attention_cm1_amd),
                                                                                  5, sizeof(pc), constants, std::size(constants), WAVE32, true};
        const uint32_t groups[]                  = {(pc.queries + tile.rows - 1) / tile.rows, uint32_t(q->ne[2]), uint32_t(q->ne[3])};
        status                                   = service->dispatch(e->backend, &pipeline, bindings, &pc, groups);
        if (status != GGML_STATUS_SUCCESS || !output)
            return status;
        return sd_vulkan_bf16::project_attention(e, nodes + mat_node, destination);
    }

    namespace tile {
        static uint32_t rows(int64_t dim) {
            // Shared memory holds the queries of all rows, wider heads need fewer of them.
            return dim > 128 ? TILE_KEYS / 2 : TILE_KEYS;
        }

        static uint32_t shared_bytes(int64_t dim) {
            const uint32_t queries = rows(dim) * uint32_t(dim), weights = rows(dim) * TILE_KEYS, keys = TILE_KEYS * TILE_KEYS;
            return (queries + weights + keys) * sizeof(ggml_fp16_t);
        }

        static bool supports(ggml_backend_dev_t dev, const ggml_tensor* dst, void*) {
            const auto* q     = dst->src[0];
            const auto* k     = dst->src[1];
            const auto* v     = dst->src[2];
            const auto* mask  = dst->src[3];
            const int64_t dim = q->ne[0];
            // The native shader is faster when most rows of a workgroup stay empty.
            if (q->ne[1] < rows(dim) * 3 / 4)
                return false;
            float params[3];
            std::memcpy(params, dst->op_params, sizeof(params));
            if (mask && (mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(mask) || mask->ne[0] != k->ne[1] || mask->ne[1] < q->ne[1] ||
                         mask->ne[2] <= 0 || q->ne[2] % mask->ne[2] != 0 || mask->ne[3] <= 0 || q->ne[3] % mask->ne[3] != 0))
                return false;
            if (dst->src[4] || dst->src[5] || !std::isfinite(params[0]) || params[1] != 0.f || params[2] != 0.f ||
                q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 ||
                dst->type != GGML_TYPE_F32 || dst->view_src || !ggml_is_contiguous(dst) ||
                (dim != 64 && dim != 128 && dim != 256) || k->ne[0] != dim || !ggml_are_same_shape(k, v) ||
                ggml_is_empty(dst) || k->ne[1] <= 0 || k->ne[2] <= 0 || q->ne[2] % k->ne[2] != 0 || q->ne[3] != k->ne[3] ||
                !strided_input(q, VECTOR_COMPONENTS) || !strided_input(k, HALF_PER_VECTOR) || !strided_input(v, HALF_PER_VECTOR))
                return false;
            ggml_ext_vulkan_device_info info;
            if (!api(dev)->device_info(dev, &info) || (q->ne[1] + rows(dim) - 1) / rows(dim) > info.max_group_count[0] ||
                q->ne[2] > info.max_group_count[1] || q->ne[3] > info.max_group_count[2])
                return false;
            for (const auto* t : {q, k, v, dst, mask})
                if (t && (ggml_nbytes(t) > info.max_buffer_range || !aligned(t, info.buffer_alignment)))
                    return false;
            return true;
        }

        static ggml_status prepare(ggml_backend_t, ggml_tensor* const*, int, void**, size_t* bytes, void*) {
            *bytes = 0;
            return GGML_STATUS_SUCCESS;
        }

        static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
            using namespace sd_vulkan_shaders;
            const auto* dst       = nodes[0];
            const auto* q         = dst->src[0];
            const auto* k         = dst->src[1];
            const auto* v         = dst->src[2];
            const auto* mask      = dst->src[3];
            const uint32_t height = rows(q->ne[0]);
            TileParameters pc     = {uint32_t(q->ne[1]), uint32_t(k->ne[1]), uint32_t(q->ne[2] / k->ne[2]), 0.f,
                                 mask ? uint32_t(mask->ne[1]) : 0u, mask ? uint32_t(mask->ne[2]) : 1u, mask ? uint32_t(mask->ne[3]) : 1u,
                                     strides(q), strides(k), strides(v)};
            std::memcpy(&pc.scale, dst->op_params, sizeof(pc.scale));
            const uint32_t constants[]               = {uint32_t(q->ne[0]), height, pc.keys % TILE_KEYS != 0, mask != nullptr};
            const ggml_ext_vulkan_binding bindings[] = {{q}, {k}, {v}, {dst}, {mask ? mask : k}};
            const ggml_ext_vulkan_pipeline pipeline  = {"sd.attention_tile.vulkan", attention_tile, sizeof(attention_tile),
                                                        uint32_t(std::size(bindings)), sizeof(pc), constants, uint32_t(std::size(constants)), WAVE32, true};
            const uint32_t groups[]                  = {(pc.queries + height - 1) / height, uint32_t(q->ne[2]), uint32_t(q->ne[3])};
            return api(ggml_backend_get_device(e->backend))->dispatch(e->backend, &pipeline, bindings, &pc, groups);
        }

        static void register_kernel(ggml_backend_t backend) {
            auto dev            = ggml_backend_get_device(backend);
            const auto* service = api(dev);
            auto query          = reinterpret_cast<ggml_ext_vulkan_compute_api_fn>(ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(dev), "ggml_ext_vulkan_compute_v1"));
            const auto* compute = query ? query() : nullptr;
            ggml_ext_vulkan_device_info info;
            ggml_ext_vulkan_compute_info properties;
            ggml_ext_vulkan_matrix_properties matrix;
            if (!service || !compute || !sd_backend_is_amd_vulkan(dev) || !service->device_info(dev, &info) ||
                !compute->properties(dev, &properties) || compute->matrix_properties(dev, 0, &matrix) ||
                !info.float16 || !info.full_subgroups || !info.subgroup_shuffle || !info.subgroup_size_control ||
                info.subgroup_min_size > WAVE32 || info.subgroup_max_size < WAVE32 ||
                info.max_group_size[0] < TILE_THREADS || info.max_group_invocations < TILE_THREADS ||
                std::max({shared_bytes(64), shared_bytes(128), shared_bytes(256)}) > properties.shared_memory ||
                std::getenv("SD_VULKAN_DISABLE_TILE_ATTN"))
                return;
            LOG_VERBOSE("%s: tiled attention without cooperative matrices", ggml_backend_name(backend));
            ggml_ext_kernel_desc desc = {};
            desc.abi_version          = GGML_EXT_ABI_VERSION;
            desc.name                 = "sd.attention_tile.vulkan.v1";
            desc.op                   = GGML_OP_FLASH_ATTN_EXT;
            desc.priority             = 100;
            desc.supports             = supports;
            desc.preferred            = supports;
            desc.prepare              = prepare;
            desc.execute              = execute;
            desc.destroy              = destroy;
            GGML_ASSERT(ggml_ext_register_kernel(dev, &desc));
        }
    }

    namespace sage {
        static uint32_t padded_dim(int64_t dim) {
            // A subgroup packs 32 channels and each workgroup copies 128 vectors per pass.
            return uint32_t(GGML_PAD(dim, 32));
        }

        struct Kernel {
            uint32_t depth;
            bool interleaved, fp8, fp8_half, register_p, register_kv;
            // Two bits per operand from sage_p_probe: shared, direct or reordered.
            uint32_t int8_p, half_p;

            uint32_t probability_layout(ggml_sage_attn_mode mode) const {
                if (mode == GGML_SAGE_ATTN_INT8)
                    return int8_p;
                if (mode == GGML_SAGE_ATTN_1)
                    return half_p;
                return register_p;
            }

            ggml_sage_attn_mode select(ggml_sage_attn_mode mode) const {
                if (mode != GGML_SAGE_ATTN_AUTO)
                    return mode;
                return fp8_half ? GGML_SAGE_ATTN_2_PLUS_PLUS : fp8 ? GGML_SAGE_ATTN_2
                                                                   : GGML_SAGE_ATTN_1;
            }

            bool supports(ggml_sage_attn_mode mode) const {
                switch (mode) {
                    case GGML_SAGE_ATTN_AUTO:
                    case GGML_SAGE_ATTN_1:
                    case GGML_SAGE_ATTN_INT8:
                        return true;
                    case GGML_SAGE_ATTN_2:
                        return fp8;
                    case GGML_SAGE_ATTN_2_PLUS_PLUS:
                        return fp8_half;
                    default:
                        return false;
                }
            }
        };

        struct Workspace {
            ggml_ext_vulkan_binding q, k, v, qs, ks, km, vs, correction;
            size_t bytes = 0;

            Workspace(const ggml_tensor* dst, const Kernel& kernel, ggml_sage_attn_mode mode, ggml_backend_buffer_t buffer = nullptr) {
                mode               = kernel.select(mode);
                const bool int8    = mode == GGML_SAGE_ATTN_INT8;
                const bool quant_v = int8 || mode == GGML_SAGE_ATTN_2 || mode == GGML_SAGE_ATTN_2_PLUS_PLUS;
                const auto* query  = dst->src[0];
                const auto* key    = dst->src[1];
                const size_t dim   = padded_dim(query->ne[0]);
                const size_t nq    = GGML_PAD(query->ne[1], 16) * query->ne[2] * query->ne[3];
                const size_t nk    = GGML_PAD(key->ne[1], 64) * key->ne[2] * key->ne[3];
                const size_t nc    = dim * key->ne[2] * key->ne[3];
                auto reserve       = [&](size_t size) {
                    ggml_ext_vulkan_binding binding = {nullptr, buffer, bytes, size};
                    bytes += GGML_PAD(size, 256);
                    return binding;
                };
                q          = reserve(nq * dim);
                k          = reserve(nk * dim);
                v          = reserve(nk * dim * (quant_v ? 1 : 2));
                qs         = reserve(nq * sizeof(float));
                ks         = reserve(nk * sizeof(float));
                km         = reserve(nc * sizeof(float));
                vs         = quant_v ? reserve(2 * nc * sizeof(float)) : km;
                correction = int8 ? reserve(nk / 64 * dim * sizeof(int32_t)) : km;
            }
        };

        static bool supports(ggml_backend_dev_t dev, const ggml_tensor* dst, void* data) {
            const auto& kernel = *static_cast<const Kernel*>(data);
            SDSageAttentionParams params;
            if (!sd_ggml_sage_attn_describe(dst, &params) || dst->src[3] || dst->view_src || dst->ne[0] > 128 ||
                !kernel.supports(params.mode))
                return false;
            ggml_ext_vulkan_device_info info;
            if (!api(dev)->device_info(dev, &info) || ggml_nbytes(dst) > info.max_buffer_range)
                return false;
            for (int i = 0; i < 3; ++i) {
                const auto* t = dst->src[i];
                if (t->view_offs % t->nb[0] || ggml_nbytes(t) > info.max_buffer_range - (info.buffer_alignment - 1) ||
                    t->ne[2] * t->ne[3] > info.max_group_count[1])
                    return false;
            }
            const auto* q = dst->src[0];
            const auto* k = dst->src[1];
            // Packing handles eight tokens per group, or 64 tokens and 16 channels for V.
            if (GGML_PAD(q->ne[1], 16) / 8 > info.max_group_count[0] ||
                GGML_PAD(k->ne[1], 64) / 8 > info.max_group_count[0])
                return false;
            return Workspace(dst, kernel, params.mode).bytes <= info.max_buffer_range;
        }

        enum RopeNode { norm_node,
                        weight_node,
                        rotate_node,
                        rope_view,
                        rope_count };
        constexpr int single_rope_count = rope_count + 1;
        constexpr int both_rope_count   = 2 * rope_count + 1;

        static bool rope_chain(ggml_backend_dev_t dev, const ggml_tensor* const* nodes, const ggml_tensor* input) {
            const auto* rope = nodes[2];
            return nodes[3] == input && input->op == GGML_OP_VIEW && input->src[0] == rope && input->type == rope->type &&
                   !input->view_offs && ggml_is_contiguous(input) && input->ne[0] == rope->ne[0] && input->ne[1] == rope->ne[1] &&
                   ggml_nelements(input) == ggml_nelements(rope) && sd_vulkan_rope::fused_supports(dev, nodes[0], nodes[1], rope);
        }

        static bool use_direct_kv(const Kernel& kernel, const ggml_tensor* dst, ggml_sage_attn_mode mode) {
            // Packing B fragments for direct loads only pays off on long attention sequences.
            return kernel.depth == 32 && kernel.register_kv && (mode == GGML_SAGE_ATTN_2 || mode == GGML_SAGE_ATTN_2_PLUS_PLUS) &&
                   dst->src[0]->ne[1] >= 8192 && dst->src[1]->ne[1] >= 8192;
        }

        static bool use_paired_kv(const Kernel& kernel, ggml_sage_attn_mode mode) {
            return kernel.depth == WMMA_EDGE && kernel.register_kv && mode == GGML_SAGE_ATTN_2;
        }

        static bool pack_keys(const ggml_tensor* dst, void* data, bool key_only = false) {
            const auto& kernel = *static_cast<const Kernel*>(data);
            SDSageAttentionParams params;
            if (!sd_ggml_sage_attn_describe(dst, &params))
                return false;
            const auto mode = kernel.select(params.mode);
            if (mode == GGML_SAGE_ATTN_INT8 || mode == GGML_SAGE_ATTN_1)
                return kernel.probability_layout(mode) != 0;
            if (key_only || !use_direct_kv(kernel, dst, mode))
                return false;
            // The mean pass has only eight workgroups per KV plane. With too few
            // planes the extra rotation is slower than rereading the FP32 keys.
            const auto* key = dst->src[1];
            return key->ne[2] * key->ne[3] >= 24;
        }

        // Three pairs of CONT nodes and their token joins, the V view, then K and Q
        // normalization, weighting, rotation and views. Only the attention output survives.
        struct SplitInputs {
            static constexpr int prefix = 3 * 3 + 1;
            static constexpr int count  = prefix + both_rope_count;
            std::array<const ggml_tensor*, count - 1> nodes;

            bool collect(ggml_backend_dev_t dev, const ggml_tensor* dst, const Kernel& kernel) {
                SDSageAttentionParams params;
                if (!sd_ggml_sage_attn_describe(dst, &params) || !use_paired_kv(kernel, kernel.select(params.mode)))
                    return false;
                const auto* v = dst->src[2];
                if (v->op != GGML_OP_VIEW || v->view_offs || v->ne[3] != 1 || v->type != GGML_TYPE_F32)
                    return false;
                ggml_ext_vulkan_device_info info;
                if (!api(dev)->device_info(dev, &info))
                    return false;
                for (int i = 0; i < 3; ++i) {
                    const auto* view = dst->src[i];
                    const auto* join = view->src[0];
                    if (i < 2) {
                        auto** chain = nodes.data() + prefix + (1 - i) * rope_count;
                        for (int j = 3; j >= 0; --j) {
                            if (!view)
                                return false;
                            chain[j] = view;
                            view     = view->src[0];
                        }
                        if (!rope_chain(dev, chain, dst->src[i]))
                            return false;
                        join = view;
                    }
                    if (!sd_vulkan_rope::is_projection_pair(join, info))
                        return false;
                    nodes[3 * i]     = join->src[0];
                    nodes[3 * i + 1] = join->src[1];
                    nodes[3 * i + 2] = join;
                }
                const auto* values = v->src[0];
                if (v->ne[1] != values->ne[2] || v->ne[2] != values->ne[1] ||
                    v->nb[0] != values->nb[0] || v->nb[1] != values->nb[2] || v->nb[2] != values->nb[1])
                    return false;
                nodes[prefix - 1] = v;
                return true;
            }

            bool group(ggml_cgraph* graph, int before) const {
                for (const auto* node : nodes)
                    if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_graph_use_count(graph, node) != 1)
                        return false;
                auto** all = ggml_graph_nodes(graph);
                for (auto it = nodes.rbegin(); it != nodes.rend(); ++it) {
                    int i = before - 1;
                    while (i >= 0 && all[i] != *it)
                        --i;
                    if (i < 0 || (i + 1 != before && !ggml_ext_graph_delay(graph, i, 1, before)))
                        return false;
                    --before;
                }
                return true;
            }
        };

        static int match_split(ggml_backend_dev_t dev, const ggml_cgraph* graph, int first, void* data) {
            auto* g = const_cast<ggml_cgraph*>(graph);
            if (first + SplitInputs::count > ggml_graph_n_nodes(g))
                return 0;
            auto** nodes    = ggml_graph_nodes(g) + first;
            const auto* dst = nodes[SplitInputs::count - 1];
            SplitInputs split;
            if (dst->op != GGML_OP_CUSTOM || !supports(dev, dst, data) ||
                !split.collect(dev, dst, *static_cast<const Kernel*>(data)) ||
                !std::equal(split.nodes.begin(), split.nodes.end(), nodes))
                return 0;
            // Projection views, normalization weights and rotation matrices are read directly.
            for (const auto* node : split.nodes) {
                if (node->op != GGML_OP_CONT && node->op != GGML_OP_MUL && node->op != GGML_OP_CUSTOM)
                    continue;
                for (const auto* x = node->src[node->op == GGML_OP_CONT ? 0 : 1]; x; x = x->view_src)
                    if (std::find(split.nodes.begin(), split.nodes.end(), x) != split.nodes.end())
                        return 0;
            }
            return SplitInputs::count;
        }

        static void optimize_rope(ggml_backend_dev_t dev, ggml_cgraph* graph, void* data) {
            auto** nodes = ggml_graph_nodes(graph);
            for (int i = 4; i < ggml_graph_n_nodes(graph); ++i) {
                const auto* dst = nodes[i];
                if (ggml_ext_op_get(dst) != sd_ggml_sage_attn_op() || !supports(dev, dst, data))
                    continue;
                SplitInputs split;
                if (i >= SplitInputs::count - 1 && split.collect(dev, dst, *static_cast<const Kernel*>(data)) && split.group(graph, i))
                    continue;
                int before       = i;
                const int inputs = pack_keys(dst, data) ? 2 : 1;
                for (int input = 0; input < inputs; ++input) {
                    if (input == 1 && before == i && !pack_keys(dst, data, true))
                        break;
                    const auto* view = dst->src[input];
                    if (view->op != GGML_OP_VIEW)
                        continue;
                    int j = before - 1;
                    while (j >= 3 && nodes[j] != view)
                        --j;
                    if (j < rope_view || !rope_chain(dev, nodes + j - rope_view, view))
                        continue;
                    bool single_use = true;
                    for (int n = j - rope_view; n <= j; ++n)
                        single_use &= ggml_graph_use_count(graph, nodes[n]) == 1 && !(nodes[n]->flags & GGML_TENSOR_FLAG_OUTPUT);
                    if (!single_use || (j + 1 != before && !ggml_ext_graph_delay(graph, j - rope_view, rope_count, before)))
                        continue;
                    before -= rope_count;
                }
            }
        }

        static int match_rope(ggml_backend_dev_t dev, const ggml_cgraph* graph, int first, void* data) {
            auto* g = const_cast<ggml_cgraph*>(graph);
            if (first + rope_count >= ggml_graph_n_nodes(g))
                return 0;
            auto** nodes = ggml_graph_nodes(g) + first;
            // Neither chain materializes its FP32 output. Aliases used by the other inputs must survive.
            auto independent = [nodes](const ggml_tensor* input, int count) {
                for (auto* src = input; src; src = src->view_src)
                    if (std::find(nodes, nodes + count, src) != nodes + count)
                        return false;
                return true;
            };
            if (first + 2 * rope_count < ggml_graph_n_nodes(g)) {
                const auto* dst = nodes[2 * rope_count];
                if (dst->op == GGML_OP_CUSTOM && pack_keys(dst, data) && supports(dev, dst, data) &&
                    rope_chain(dev, nodes, dst->src[1]) && rope_chain(dev, nodes + rope_count, dst->src[0]) &&
                    independent(dst->src[2], 2 * rope_count) && independent(nodes[rope_count + norm_node]->src[0], rope_count) &&
                    independent(nodes[rope_count + weight_node]->src[1], rope_count) && independent(nodes[rope_count + rotate_node]->src[1], rope_count))
                    return both_rope_count;
            }
            const auto* dst = nodes[rope_count];
            if (dst->op != GGML_OP_CUSTOM || !supports(dev, dst, data) || !independent(dst->src[2], rope_count))
                return 0;
            if (rope_chain(dev, nodes, dst->src[0]) && independent(dst->src[1], rope_count))
                return single_rope_count;
            return pack_keys(dst, data, true) && rope_chain(dev, nodes, dst->src[1]) && independent(dst->src[0], rope_count) ? single_rope_count : 0;
        }

        static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int count, void**, size_t* bytes, void* data) {
            SDSageAttentionParams params;
            if (!sd_ggml_sage_attn_describe(nodes[count - 1], &params))
                return GGML_STATUS_FAILED;
            *bytes = Workspace(nodes[count - 1], *static_cast<const Kernel*>(data), params.mode).bytes;
            return GGML_STATUS_SUCCESS;
        }

        static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, void*, void* data) {
            using namespace sd_vulkan_shaders;
            const auto* service = api(ggml_backend_get_device(e->backend));
            const auto* dst     = nodes[count - 1];
            SDSageAttentionParams params;
            if (!e->workspace || !sd_ggml_sage_attn_describe(dst, &params))
                return GGML_STATUS_FAILED;
            const auto* q         = dst->src[0];
            const auto* k         = dst->src[1];
            const auto& kernel    = *static_cast<const Kernel*>(data);
            const auto mode       = kernel.select(params.mode);
            const bool native_fp8 = mode == GGML_SAGE_ATTN_2 || mode == GGML_SAGE_ATTN_2_PLUS_PLUS;
            const bool direct_kv  = use_direct_kv(kernel, dst, mode);
            const bool paired_kv  = use_paired_kv(kernel, mode);
            const float fp8_max   = mode == GGML_SAGE_ATTN_2 ? 448.f : mode == GGML_SAGE_ATTN_2_PLUS_PLUS ? 2.25f
                                                                                                          : 0.f;
            const bool quant_v    = fp8_max > 0.f || mode == GGML_SAGE_ATTN_INT8;
            const Workspace w(dst, kernel, mode, e->workspace);
            const uint32_t dim                     = uint32_t(dst->ne[0]);
            const uint32_t padded                  = padded_dim(dim);
            const ggml_ext_vulkan_binding packed[] = {w.q, w.k, w.v};
            const ggml_ext_vulkan_binding aux[]    = {w.qs, w.ks, w.correction};
            const bool split                       = count == SplitInputs::count;
            const bool packed_q                    = count >= both_rope_count || (count == single_rope_count && nodes[rope_view] == q);
            const bool packed_k                    = count >= both_rope_count || (count == single_rope_count && nodes[rope_view] == k);
            if (packed_q) {
                auto status = sd_vulkan_rope::pack_query(e, nodes + count - single_rope_count, w.q, w.qs, split);
                if (status != GGML_STATUS_SUCCESS)
                    return status;
            }
            if (packed_k) {
                // V is packed last. Its padded storage holds eight FP32 sums per key channel.
                auto status = sd_vulkan_rope::pack_key(e, nodes + (split ? SplitInputs::prefix : 0), w.k, w.ks, w.km, w.v, split,
                                                       native_fp8 ? kernel.depth : 0, kernel.interleaved);
                if (status != GGML_STATUS_SUCCESS)
                    return status;
            }
            for (int i = 0; i < 3; ++i) {
                if ((i == 0 && packed_q) || (i == 1 && packed_k))
                    continue;
                const auto* t                       = dst->src[i];
                const auto* first                   = split ? t->src[0]->src[0]->src[0] : t;
                const ggml_ext_vulkan_binding input = {first};
                ggml_ext_vulkan_buffer_info info;
                if (!service->buffer_info(e->backend, &input, &info))
                    return GGML_STATUS_FAILED;
                struct PackParams {
                    uint32_t dim, tokens, heads, offset;
                    uint32_t token_stride, head_stride, batch_stride;
                    float v_scale, fp8_max;
                    uint32_t split, second_offset;
                };
                PackParams pc                        = {dim, uint32_t(t->ne[1]), uint32_t(t->ne[2]), uint32_t(info.shader_offset / t->nb[0]),
                                                        uint32_t(t->nb[1] / t->nb[0]), uint32_t(t->nb[2] / t->nb[0]), uint32_t(t->nb[3] / t->nb[0]),
                                                        params.v_scale, fp8_max, 0, 0};
                const ggml_ext_vulkan_binding second = {split ? t->src[0]->src[1]->src[0] : nullptr};
                if (split) {
                    ggml_ext_vulkan_buffer_info other;
                    if (!service->buffer_info(e->backend, &second, &other))
                        return GGML_STATUS_FAILED;
                    pc.token_stride  = uint32_t(first->nb[2] / sizeof(float));
                    pc.split         = uint32_t(first->ne[2]);
                    pc.second_offset = other.shader_offset / 4;
                }
                const bool key             = i == 1;
                const bool value           = i == 2;
                const uint32_t kv_depth    = (paired_kv || direct_kv) && i != 0 ? kernel.depth : 0;
                const uint32_t constants[] = {t->type == GGML_TYPE_F16, key || (value && quant_v), padded, kv_depth, key && !native_fp8 && kernel.interleaved};
                const uint32_t planes      = uint32_t(t->ne[2] * t->ne[3]);
                const auto stats           = value ? w.vs : w.km;
                if (key || (value && quant_v)) {
                    const uint32_t stats_constants[]         = {constants[0], value, padded};
                    const ggml_ext_vulkan_pipeline pipeline  = {split ? "sd.sage_stats_split.vulkan" : "sd.sage_stats.vulkan", split ? sage_stats_split : sage_stats, split ? sizeof(sage_stats_split) : sizeof(sage_stats), split ? 3u : 2u, sizeof(pc), stats_constants, 3, 0, false};
                    const ggml_ext_vulkan_binding bindings[] = {input, stats, second};
                    const uint32_t groups[]                  = {(dim + 31) / 32, planes, 1};
                    auto status                              = service->dispatch(e->backend, &pipeline, bindings, &pc, groups);
                    if (status != GGML_STATUS_SUCCESS)
                        return status;
                }

                const ggml_ext_vulkan_binding bindings[] = {input, stats, packed[i], aux[i], second};
                ggml_ext_vulkan_pipeline pipeline        = {"sd.sage_pack_qk.vulkan", sage_pack_qk, sizeof(sage_pack_qk), 4, sizeof(pc), constants, value ? 4u : 5u, WAVE32, true};
                if (split) {
                    pipeline = {"sd.sage_pack_v_fp8_split.vulkan", sage_pack_v_fp8_split, sizeof(sage_pack_v_fp8_split), 5, sizeof(pc), constants, 4, 32, true};
                } else if (value) {
                    pipeline.name       = native_fp8 ? "sd.sage_pack_v_fp8.vulkan" : "sd.sage_pack_v.vulkan";
                    pipeline.spirv      = native_fp8 ? sage_pack_v_fp8 : sage_pack_v;
                    pipeline.spirv_size = native_fp8 ? sizeof(sage_pack_v_fp8) : sizeof(sage_pack_v);
                }
                const uint32_t tokens   = GGML_PAD(pc.tokens, i == 0 ? 16 : 64);
                const uint32_t groups[] = {value ? tokens / 64 * (padded / 16) : tokens / 8, planes, 1};
                auto status             = service->dispatch(e->backend, &pipeline, bindings, &pc, groups);
                if (status != GGML_STATUS_SUCCESS)
                    return status;
            }

            struct AttentionParams {
                uint32_t dim, queries, keys, heads, queries_per_kv;
                float scale, v_scale;
            };
            const AttentionParams pc                 = {dim, uint32_t(q->ne[1]), uint32_t(k->ne[1]), uint32_t(q->ne[2]), uint32_t(q->ne[2] / k->ne[2]),
                                                        params.scale, params.v_scale};
            const uint32_t constants[]               = {padded, kernel.interleaved, kernel.probability_layout(mode), paired_kv};
            const uint32_t constant_count            = 2u + uint32_t(native_fp8) + uint32_t(kernel.depth == WMMA_EDGE);
            const ggml_ext_vulkan_binding bindings[] = {w.q, w.k, w.v, w.qs, w.ks, w.vs, w.correction, {dst}};
            const uint32_t rows                      = direct_kv ? 128 : 64;
            const uint32_t groups[]                  = {(pc.queries + rows - 1) / rows, uint32_t(q->ne[2] * q->ne[3]), 1};
            auto dispatch                            = [&](const char* name, const auto& k16, const auto& k32) {
                const ggml_ext_vulkan_pipeline pipeline = {name, kernel.depth == 32 ? k32 : k16, kernel.depth == 32 ? sizeof(k32) : sizeof(k16),
                                                           8, sizeof(pc), constants, constant_count, WAVE32, true};
                return service->dispatch(e->backend, &pipeline, bindings, &pc, groups);
            };
            switch (mode) {
                case GGML_SAGE_ATTN_INT8:
                    return dispatch("sd.sage_int8.vulkan", sage_cm1_k16_int8, sage_cm1_k32_int8);
                case GGML_SAGE_ATTN_1:
                    return dispatch("sd.sage1.vulkan", sage_cm1_k16, sage_cm1_k32);
                case GGML_SAGE_ATTN_2:
                    if (direct_kv)
                        return dispatch("sd.sage2_direct.vulkan", sage_cm1_k16_fp8, sage_cm1_k32_fp8_direct);
                    return dispatch("sd.sage2.vulkan", sage_cm1_k16_fp8, sage_cm1_k32_fp8);
                case GGML_SAGE_ATTN_2_PLUS_PLUS:
                    if (direct_kv)
                        return dispatch("sd.sage2pp_direct.vulkan", sage_cm1_k16_fp8_half, sage_cm1_k32_fp8_half_direct);
                    return dispatch("sd.sage2pp.vulkan", sage_cm1_k16_fp8_half, sage_cm1_k32_fp8_half);
                default:
                    return GGML_STATUS_FAILED;
            }
        }

        static void register_kernel(ggml_backend_t backend) {
            using namespace sd_vulkan_shaders;
            auto dev            = ggml_backend_get_device(backend);
            const auto* service = api(dev);
            ggml_ext_vulkan_device_info info;
            if (!service || sizeof(sage_cm1_probe) <= 4 || !service->device_info(dev, &info) ||
                !info.float16 || !info.full_subgroups || !info.subgroup_shuffle || !info.subgroup_size_control ||
                info.subgroup_min_size > WAVE32 || info.subgroup_max_size < WAVE32 || info.max_group_invocations < 256 ||
                info.max_group_size[0] < 256 || info.buffer_alignment > 256)
                return;
            auto query          = reinterpret_cast<ggml_ext_vulkan_compute_api_fn>(ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(dev), "ggml_ext_vulkan_compute_v1"));
            const auto* compute = query ? query() : nullptr;
            ggml_ext_vulkan_compute_info properties;
            constexpr uint32_t shared_bytes = 128 * (8 + 1) * 16 + 4 * 16 * 72 * sizeof(ggml_fp16_t);
            if (!compute || !compute->properties(dev, &properties) || !properties.subgroup_arithmetic || properties.shared_memory < shared_bytes)
                return;

            bool k16 = false, k32 = false, fp16 = false;
            uint32_t fp8 = 0, fp8_half = 0;
            ggml_ext_vulkan_matrix_properties prop;
            for (uint32_t i = 0; compute->matrix_properties(dev, i, &prop); ++i) {
                if (prop.flexible || prop.workgroup_scope || prop.saturating || prop.m != 16 || prop.n != 16 ||
                    prop.a != prop.b || prop.accumulator != prop.result)
                    continue;
                if (prop.a == GGML_TYPE_I8 && prop.result == GGML_TYPE_I32) {
                    k16 |= prop.k == 16;
                    k32 |= prop.k == 32;
                }
                fp16 |= prop.a == GGML_TYPE_F16 && prop.result == GGML_TYPE_F32 && prop.k == 16;
                if (prop.a == GGML_TYPE_F8_E4M3 && sizeof(sage_pack_v_fp8) > 4 && (prop.k == 16 || prop.k == 32)) {
                    if (prop.result == GGML_TYPE_F32)
                        fp8 |= prop.k;
                    if (prop.result == GGML_TYPE_F16)
                        fp8_half |= prop.k;
                }
            }
            if ((!k16 && !k32) || !fp16)
                return;
            const auto bits = probe(backend, {"sd.sage_cm1_probe.vulkan", sage_cm1_probe, sizeof(sage_cm1_probe), 1, 0, nullptr, 0, 32, true});
            if (!(k32 && bits == 1) && !(k16 && (bits == 2 || bits == 4))) {
                LOG_VERBOSE("%s: unsupported cooperative matrix layout for SageAttention", ggml_backend_name(backend));
                return;
            }
            const uint32_t depth           = bits == 1 ? 32 : 16;
            const uint32_t interleaved     = bits == 4;
            constexpr uint32_t layout_mask = (1u << SAGE_LAYOUT_BITS) - 1;
            uint32_t probabilities         = 0;
            if (depth == WMMA_EDGE && sd_backend_is_amd_vulkan(dev) && sizeof(sage_p_probe) > 4)
                probabilities = probe(backend, {"sd.sage_p_probe.vulkan", sage_p_probe, sizeof(sage_p_probe), 1, 0, &interleaved, 1, WAVE32, true});
            uint32_t fragments = 0;
            if (((fp8 | fp8_half) & depth) && bits != 4) {
                const ggml_ext_vulkan_pipeline pipeline = {"sd.sage_fp8_probe.vulkan", depth == 32 ? sage_fp8_probe_k32 : sage_fp8_probe_k16,
                                                           depth == 32 ? sizeof(sage_fp8_probe_k32) : sizeof(sage_fp8_probe_k16),
                                                           1, 0, nullptr, 0, 32, true};
                fragments                               = probe(backend, pipeline);
            }
            static std::map<ggml_backend_dev_t, Kernel> kernels;
            auto* kernel = &kernels.emplace(dev, Kernel{depth, bits == 4, (fp8 & depth) != 0, (fp8_half & depth) != 0,
                                                        (fragments & 1) != 0, fragments == 3,
                                                        probabilities & layout_mask, (probabilities >> SAGE_LAYOUT_BITS) & layout_mask})
                                .first->second;
            if (kernel->register_p)
                LOG_VERBOSE("%s: SageAttention FP8 register layout matched", ggml_backend_name(backend));
            if (depth == WMMA_EDGE)
                LOG_VERBOSE("%s: WMMA probability layout INT8=%u SageAttention1=%u, interleaved=%d",
                            ggml_backend_name(backend), kernel->int8_p, kernel->half_p, kernel->interleaved);
            LOG_VERBOSE("%s: SageAttention and INT8, cooperative matrix 16x16x%u, sage selects %s, native FP8 accumulation FP32=%d FP16=%d",
                        ggml_backend_name(backend), depth, kernel->fp8_half ? "sage2++" : kernel->fp8 ? "sage2"
                                                                                                      : "sage1",
                        kernel->fp8, kernel->fp8_half);
            ggml_ext_kernel_desc desc = {};
            desc.abi_version          = GGML_EXT_ABI_VERSION;
            desc.name                 = "sd.sage_attn.vulkan.v3";
            desc.op                   = GGML_OP_CUSTOM;
            desc.custom_op            = sd_ggml_sage_attn_op();
            desc.priority             = 100;
            desc.user_data            = kernel;
            desc.supports             = supports;
            desc.prepare              = prepare;
            desc.execute              = execute;
            desc.destroy              = destroy;
            if (!info.fusion_disabled && !properties.graph_optimization_disabled)
                desc.optimize = optimize_rope;
            GGML_ASSERT(ggml_ext_register_kernel(dev, &desc));
            if (desc.optimize) {
                desc.name      = "sd.rms_rope_sage_attn.vulkan.v1";
                desc.op        = GGML_OP_RMS_NORM;
                desc.custom_op = nullptr;
                desc.priority  = 300;
                desc.supports  = nullptr;
                desc.optimize  = nullptr;
                desc.match     = match_rope;
                GGML_ASSERT(ggml_ext_register_kernel(dev, &desc));
                desc.name  = "sd.split_sage_attn.vulkan.v1";
                desc.op    = GGML_OP_CONT;
                desc.match = match_split;
                GGML_ASSERT(ggml_ext_register_kernel(dev, &desc));
            }
        }
    }
}

bool sd_ggml_vulkan_attention_v_cast_supported(ggml_backend_dev_t device, const ggml_tensor* attention, ggml_tensor* values) {
    using namespace sd_vulkan_attention;
    std::lock_guard<std::mutex> lock(layouts_mutex);
    auto it = registered_layouts.find(device);
    if (it == registered_layouts.end() || !it->second.direct_fragments || !ggml_are_same_shape(attention->src[2], values))
        return false;
    auto candidate   = *attention;
    candidate.src[2] = values;
    return supports(device, &candidate, &it->second);
}

void sd_ggml_register_vulkan_attention(ggml_backend_t backend) {
    using namespace sd_vulkan_attention;
    sage::register_kernel(backend);
    tile::register_kernel(backend);
    auto device            = ggml_backend_get_device(backend);
    uint32_t shared_memory = 0;
    if (!available(device, shared_memory) || std::getenv("SD_VULKAN_DISABLE_CM1_ATTN"))
        return;
    auto probed          = probe_layout(backend, shared_memory);
    probed.shared_memory = shared_memory;
    if (!probed.input) {
        LOG_VERBOSE("%s: unsupported CM1 fragment layout, using native attention", ggml_backend_name(backend));
        return;
    }
    // Descriptors retain user_data for the lifetime of the registered device.
    Layout* layout;
    {
        std::lock_guard<std::mutex> lock(layouts_mutex);
        layout = &registered_layouts.emplace(device, probed).first->second;
    }
    LOG_VERBOSE("%s: CM1 attention Wave32, input=%s, accumulator=%s, paired Wave64=%s", ggml_backend_name(backend),
                layout->input == PACKED_B ? "packed" : layout->input == INTERLEAVED_B ? "interleaved"
                                                                                      : "replicated",
                layout->accumulator == PACKED_C ? "packed" : "interleaved", layout->wave64_channels ? "yes" : "no");
    ggml_ext_kernel_desc desc = {};
    desc.user_data            = layout;
    desc.abi_version          = GGML_EXT_ABI_VERSION;
    desc.name                 = "sd.attention_cm1_amd.vulkan.v1";
    desc.op                   = GGML_OP_FLASH_ATTN_EXT;
    desc.priority             = 200;
    desc.supports             = supports;
    desc.preferred            = supports;
    desc.match                = match_scale;
    desc.prepare              = prepare;
    desc.execute              = execute;
    desc.destroy              = destroy;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    desc.supports  = nullptr;
    desc.preferred = nullptr;
    desc.match     = match_values;
    desc.op        = GGML_OP_CONT;
    desc.name      = "sd.attention_cont_scale_v.vulkan.v1";
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    desc.op   = GGML_OP_SCALE;
    desc.name = "sd.attention_scale_v.vulkan.v1";
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
}
