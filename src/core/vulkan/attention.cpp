#include "attention_cm1_amd.h"
#include "attention_cm1_probe.h"
#include "attention_cm1_wave64.h"
#include "attention_pack_v.h"
#include "core/console_output.h"
#include "core/ggml_compat.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_extensions.h"
#include "ggml-cpp.h"
#include "ggml-ext-vulkan.h"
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

namespace sd_vulkan_attention {
    struct Parameters {
        uint32_t queries, keys, queries_per_kv;
        float scale;
        uint32_t mask_stride, mask_heads;
        float output_scale;
    };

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

    static bool available(ggml_backend_dev_t dev, int64_t dim = 128) {
        const auto* service = api(dev);
        if (!service || sizeof(sd_vulkan_shaders::attention_cm1_amd) <= 4 || !sd_backend_is_amd_vulkan(dev))
            return false;
        ggml_ext_vulkan_device_info info;
        if (!service->device_info(dev, &info) || !info.float16 || !info.full_subgroups || !info.subgroup_shuffle ||
            !info.subgroup_size_control || info.subgroup_min_size > 32 || info.subgroup_max_size < 32 ||
            info.max_group_size[0] < 256 || info.max_group_size[1] < 8 || info.max_group_invocations < 256)
            return false;
        auto query          = reinterpret_cast<ggml_ext_vulkan_compute_api_fn>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(dev), "ggml_ext_vulkan_compute_v1"));
        const auto* compute = query ? query() : nullptr;
        ggml_ext_vulkan_compute_info properties;
        if (!compute || !compute->properties(dev, &properties) || !properties.subgroup_arithmetic ||
            properties.shared_memory < key_tile(dim) * (GGML_PAD(dim, 16) / 8 + 1) * 16)
            return false;
        ggml_ext_vulkan_matrix_properties prop;
        for (uint32_t i = 0; compute->matrix_properties(dev, i, &prop); ++i) {
            if (!prop.flexible && !prop.workgroup_scope && !prop.saturating &&
                prop.a == GGML_TYPE_F16 && prop.b == GGML_TYPE_F16 &&
                prop.accumulator == GGML_TYPE_F32 && prop.result == GGML_TYPE_F32 &&
                prop.m == 16 && prop.n == 16 && prop.k == 16)
                return true;
        }
        return false;
    }

    // Bit assignments shared by the probe and the attention specialization constants.
    enum : uint32_t {
        packed_b      = 1,
        interleaved_b = 2,
        replicated_b  = 4,
        packed_c      = 8,
        interleaved_c = 16,
        packed_a      = 32,
        packed_wave64 = 64,
    };

    struct Layout {
        uint32_t input, accumulator;
        bool packed_keys = false;
        bool wave64      = false;
    };

    static std::mutex layouts_mutex;
    static std::map<ggml_backend_dev_t, Layout*> registered_layouts;

    static uint32_t probe(ggml_backend_t backend, const ggml_ext_vulkan_pipeline& pipeline) {
        const uint32_t wave = pipeline.required_subgroup_size;
        if (wave != 32 && wave != 64)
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
        uint32_t lanes[64];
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

    static Layout* probe_layout(ggml_backend_t backend) {
        const auto bits = probe_wave(backend, 32);
        // Static lifetime for the registered kernel's user_data. Fragment
        // ordering is driver-defined, even for the same physical GPU.
        if (bits == (packed_a | packed_b | packed_c)) {
            static Layout packed = {packed_b, packed_c, true};
            static Layout paired = {packed_b, packed_c, true, true};
            const auto dev       = ggml_backend_get_device(backend);
            ggml_ext_vulkan_device_info info;
            if (sizeof(sd_vulkan_shaders::attention_cm1_wave64) > 4 && api(dev)->device_info(dev, &info) &&
                info.subgroup_max_size >= 64 && probe_wave(backend, 64) == packed_wave64)
                return &paired;
            return &packed;
        }
        static Layout layouts[] = {
            {packed_b, packed_c}, {interleaved_b, packed_c}, {replicated_b, packed_c}, {packed_b, interleaved_c}, {interleaved_b, interleaved_c}, {replicated_b, interleaved_c}};
        for (auto& layout : layouts)
            if ((bits & ~packed_a) == (layout.input | layout.accumulator))
                return &layout;
        return nullptr;
    }

    static size_t packed_bytes(const ggml_tensor* v) {
        const size_t tile = key_tile(v->ne[0]);
        return GGML_PAD(size_t(v->ne[1]), tile) * GGML_PAD(size_t(v->ne[0]), 16) * v->ne[2] * sizeof(ggml_fp16_t);
    }

    static size_t pack_groups(const ggml_tensor* v) {
        const size_t tile = key_tile(v->ne[0]);
        return GGML_PAD(size_t(v->ne[1]), tile) / 32 * ((v->ne[0] + 31) / 32);
    }

    static bool pack_kv(ggml_backend_dev_t dev, const ggml_tensor* dst, const Layout& layout) {
        const auto dim = dst->src[0]->ne[0];
        // The packer writes full 32-channel tiles. Above 256 channels the direct
        // fragment path was slower than shared staging on Wave32.
        if (!layout.packed_keys || dst->src[3] || dim % 32 || dim > 256)
            return false;
        const auto bytes = packed_bytes(dst->src[2]);
        ggml_ext_vulkan_device_info info;
        return api(dev)->device_info(dev, &info) && bytes % info.buffer_alignment == 0 &&
               bytes <= info.max_buffer_range / 2 && bytes <= ggml_backend_buft_get_max_size(ggml_backend_dev_buffer_type(dev)) / 2;
    }

    static bool supports(ggml_backend_dev_t dev, const ggml_tensor* dst, void* user_data) {
        const auto* q    = dst->src[0];
        const auto* k    = dst->src[1];
        const auto* v    = dst->src[2];
        const auto* mask = dst->src[3];
        if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[0] != k->ne[1] || mask->ne[1] < q->ne[1] ||
                     mask->ne[2] <= 0 || q->ne[2] % mask->ne[2] != 0 || mask->ne[3] != 1))
            return false;
        const bool cast_v = v->type == GGML_TYPE_F32;
        if (cast_v && (v->op != GGML_OP_PERMUTE || v->nb[0] != sizeof(float) ||
                       v->nb[1] % sizeof(float) || v->nb[2] % sizeof(float) ||
                       !pack_kv(dev, dst, *static_cast<const Layout*>(user_data))))
            return false;
        float params[3];
        std::memcpy(params, dst->op_params, sizeof(params));
        if (dst->src[4] || dst->src[5] || !std::isfinite(params[0]) || params[1] != 0.f || params[2] != 0.f ||
            q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || (!cast_v && v->type != GGML_TYPE_F16) ||
            dst->type != GGML_TYPE_F32 || dst->view_src || !supported_dim(q->ne[0]) || k->ne[0] != q->ne[0] ||
            q->ne[1] < 512 || k->ne[1] < 512 || q->ne[3] != 1 || k->ne[3] != 1 ||
            !ggml_are_same_shape(k, v) || k->ne[2] <= 0 || q->ne[2] <= 0 || q->ne[2] % k->ne[2] != 0)
            return false;
        ggml_ext_vulkan_device_info info;
        if ((q->ne[0] == 320 && !available(dev, 320)) || !api(dev)->device_info(dev, &info) ||
            (q->ne[1] + 127) / 128 > info.max_group_count[0] ||
            pack_groups(v) > info.max_group_count[0] || q->ne[2] > info.max_group_count[1] ||
            packed_bytes(v) > info.max_buffer_range || (cast_v && info.fusion_disabled))
            return false;
        for (const auto* t : {q, k, v, dst, mask}) {
            if (!t)
                continue;
            if ((!cast_v || t != v) && !ggml_is_contiguous(t))
                return false;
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

    static int match_scale(ggml_backend_dev_t dev, const ggml_cgraph* graph, int first, void* user_data) {
        auto* g = const_cast<ggml_cgraph*>(graph);
        if (first + 1 >= ggml_graph_n_nodes(g))
            return 0;
        const auto* attn  = ggml_graph_node(g, first);
        const auto* scale = ggml_graph_node(g, first + 1);
        if (scale->op != GGML_OP_SCALE || scale->src[0] != attn || scale->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(scale, attn) || !ggml_is_contiguous(scale) || scale->view_src || scale->data || scale->buffer ||
            !supports(dev, attn, user_data) || !pack_kv(dev, attn, *static_cast<const Layout*>(user_data)))
            return 0;
        ggml_ext_vulkan_device_info info;
        float params[2];
        std::memcpy(params, scale->op_params, sizeof(params));
        if (!api(dev)->device_info(dev, &info) || info.fusion_disabled ||
            !std::isfinite(params[0]) || params[1] != 0.f)
            return 0;
        return 2;
    }

    static ggml_status prepare(ggml_backend_t backend, ggml_tensor* const* nodes, int, void**, size_t* bytes, void* user_data) {
        const auto& layout = *static_cast<const Layout*>(user_data);
        *bytes             = packed_bytes(nodes[0]->src[2]) * (pack_kv(ggml_backend_get_device(backend), nodes[0], layout) ? 2 : 1);
        return GGML_STATUS_SUCCESS;
    }

    static void destroy(void*, void*) {}

    static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, void*, void* user_data) {
        using namespace sd_vulkan_shaders;
        const auto* service = api(ggml_backend_get_device(e->backend));
        const auto* dst     = nodes[0];
        const auto* q       = dst->src[0];
        const auto* k       = dst->src[1];
        const auto* v       = dst->src[2];
        const auto* mask    = dst->src[3];
        Parameters pc       = {uint32_t(q->ne[1]), uint32_t(k->ne[1]), uint32_t(q->ne[2] / k->ne[2]), 0.f,
                               mask ? uint32_t(mask->ne[1]) : 0u, mask ? uint32_t(mask->ne[2]) : 1u, 1.f};
        if (count == 2)
            std::memcpy(&pc.output_scale, nodes[1]->op_params, sizeof(float));
        std::memcpy(&pc.scale, dst->op_params, sizeof(pc.scale));
        const auto& layout                            = *static_cast<const Layout*>(user_data);
        const bool tiled                              = pack_kv(ggml_backend_get_device(e->backend), dst, layout);
        const uint32_t constants[]                    = {uint32_t(q->ne[0]), key_tile(q->ne[0]), layout.input, layout.accumulator, mask ? 1u : 0u, tiled ? 1u : 0u};
        const uint32_t pack_constants[]               = {constants[0], constants[1], uint32_t(tiled), uint32_t(v->type == GGML_TYPE_F32)};
        const uint32_t pack_params[]                  = {pc.keys, uint32_t(v->nb[1] / sizeof(float)), uint32_t(v->nb[2] / sizeof(float))};
        const ggml_ext_vulkan_binding keys            = tiled ? ggml_ext_vulkan_binding{nullptr, e->workspace, packed_bytes(v), packed_bytes(v)}
                                                              : ggml_ext_vulkan_binding{k};
        const ggml_ext_vulkan_binding packed          = {nullptr, e->workspace, 0, packed_bytes(v)};
        const ggml_ext_vulkan_binding pack_bindings[] = {{v}, packed, {k}, tiled ? keys : packed};
        const ggml_ext_vulkan_pipeline pack           = {"sd.attention_pack_v.vulkan", attention_pack_v, sizeof(attention_pack_v),
                                                         4, sizeof(pack_params), pack_constants, 4, 0, false};
        const uint32_t grid[]                         = {uint32_t(pack_groups(v)), uint32_t(v->ne[2]), 1};
        auto status                                   = service->dispatch(e->backend, &pack, pack_bindings, pack_params, grid);
        if (status != GGML_STATUS_SUCCESS)
            return status;

        const ggml_ext_vulkan_binding bindings[] = {{q}, keys, packed, {nodes[count - 1]}, {mask ? mask : k}};
        const ggml_ext_vulkan_pipeline pipeline  = tiled && layout.wave64
                                                       ? ggml_ext_vulkan_pipeline{"sd.attention_cm1_wave64.vulkan", attention_cm1_wave64, sizeof(attention_cm1_wave64),
                                                                                  4, sizeof(pc), constants, 2, 64, true}
                                                       : ggml_ext_vulkan_pipeline{"sd.attention_cm1_amd.vulkan", attention_cm1_amd, sizeof(attention_cm1_amd),
                                                                                  5, sizeof(pc), constants, 6, 32, true};
        const uint32_t groups[]                  = {(pc.queries + 127) / 128, uint32_t(q->ne[2]), 1};
        return service->dispatch(e->backend, &pipeline, bindings, &pc, groups);
    }

    namespace sage {
        static uint32_t padded_dim(int64_t dim) {
            // A subgroup packs 32 channels and each workgroup copies 128 vectors per pass.
            return uint32_t(GGML_PAD(dim, 32));
        }

        struct Kernel {
            uint32_t depth;
            bool interleaved, fp8, fp8_half, register_p, register_kv;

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
            return kernel.depth == 16 && kernel.register_kv && mode == GGML_SAGE_ATTN_2;
        }

        static bool pack_keys(const ggml_tensor* dst, void* data) {
            const auto& kernel = *static_cast<const Kernel*>(data);
            SDSageAttentionParams params;
            if (!sd_ggml_sage_attn_describe(dst, &params) || !use_direct_kv(kernel, dst, kernel.select(params.mode)))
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
            static constexpr int count  = prefix + 2 * 4 + 1;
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
                        auto** chain = nodes.data() + prefix + (1 - i) * 4;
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
                    const auto* view = dst->src[input];
                    if (view->op != GGML_OP_VIEW)
                        break;
                    int j = before - 1;
                    while (j >= 3 && nodes[j] != view)
                        --j;
                    if (j < 3 || !rope_chain(dev, nodes + j - 3, view) ||
                        (j + 1 != before && !ggml_ext_graph_delay(graph, j - 3, 4, before)))
                        break;
                    before -= 4;
                }
            }
        }

        static int match_rope(ggml_backend_dev_t dev, const ggml_cgraph* graph, int first, void* data) {
            auto* g = const_cast<ggml_cgraph*>(graph);
            if (first + 4 >= ggml_graph_n_nodes(g))
                return 0;
            auto** nodes = ggml_graph_nodes(g) + first;
            // Neither chain materializes its FP32 output. Aliases used by the other inputs must survive.
            auto independent = [nodes](const ggml_tensor* input, int count) {
                for (auto* src = input; src; src = src->view_src)
                    if (std::find(nodes, nodes + count, src) != nodes + count)
                        return false;
                return true;
            };
            if (first + 8 < ggml_graph_n_nodes(g)) {
                const auto* dst = nodes[8];
                if (dst->op == GGML_OP_CUSTOM && pack_keys(dst, data) && supports(dev, dst, data) &&
                    rope_chain(dev, nodes, dst->src[1]) && rope_chain(dev, nodes + 4, dst->src[0]) &&
                    independent(dst->src[2], 8) && independent(nodes[4]->src[0], 4) &&
                    independent(nodes[5]->src[1], 4) && independent(nodes[6]->src[1], 4))
                    return 9;
            }
            const auto* dst = nodes[4];
            if (dst->op != GGML_OP_CUSTOM || !supports(dev, dst, data) || !rope_chain(dev, nodes, dst->src[0]))
                return 0;
            return independent(dst->src[1], 4) && independent(dst->src[2], 4) ? 5 : 0;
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
            if (count > 1) {
                auto status = sd_vulkan_rope::pack_query(e, nodes + count - 5, w.q, w.qs, split);
                if (status != GGML_STATUS_SUCCESS)
                    return status;
            }
            if (count >= 9) {
                // V is packed last. Its padded storage holds eight FP32 sums per key channel.
                auto status = sd_vulkan_rope::pack_key(e, nodes + count - 9, w.k, w.ks, w.km, w.v, split);
                if (status != GGML_STATUS_SUCCESS)
                    return status;
            }
            const int packed_inputs = count >= 9 ? 2 : (count - 1) / 4;
            for (int i = packed_inputs; i < 3; ++i) {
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
                const uint32_t constants[] = {t->type == GGML_TYPE_F16, key || (value && quant_v), padded, kv_depth};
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
                ggml_ext_vulkan_pipeline pipeline        = {"sd.sage_pack_qk.vulkan", sage_pack_qk, sizeof(sage_pack_qk), 4, sizeof(pc), constants, 4, 32, true};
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
            const uint32_t constants[]               = {padded, kernel.interleaved, kernel.register_p, paired_kv};
            const uint32_t constant_count            = native_fp8 ? (kernel.depth == 16 ? 4u : 3u) : 2u;
            const ggml_ext_vulkan_binding bindings[] = {w.q, w.k, w.v, w.qs, w.ks, w.vs, w.correction, {dst}};
            const uint32_t rows                      = direct_kv ? 128 : 64;
            const uint32_t groups[]                  = {(pc.queries + rows - 1) / rows, uint32_t(q->ne[2] * q->ne[3]), 1};
            auto dispatch                            = [&](const char* name, const auto& k16, const auto& k32) {
                const ggml_ext_vulkan_pipeline pipeline = {name, kernel.depth == 32 ? k32 : k16, kernel.depth == 32 ? sizeof(k32) : sizeof(k16),
                                                           8, sizeof(pc), constants, constant_count, 32, true};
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
                info.subgroup_min_size > 32 || info.subgroup_max_size < 32 || info.max_group_invocations < 256 ||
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
            const uint32_t depth = bits == 1 ? 32 : 16;
            uint32_t fragments   = 0;
            if (((fp8 | fp8_half) & depth) && bits != 4) {
                const ggml_ext_vulkan_pipeline pipeline = {"sd.sage_fp8_probe.vulkan", depth == 32 ? sage_fp8_probe_k32 : sage_fp8_probe_k16,
                                                           depth == 32 ? sizeof(sage_fp8_probe_k32) : sizeof(sage_fp8_probe_k16),
                                                           1, 0, nullptr, 0, 32, true};
                fragments                               = probe(backend, pipeline);
            }
            static std::map<ggml_backend_dev_t, Kernel> kernels;
            auto* kernel = &kernels.emplace(dev, Kernel{depth, bits == 4, (fp8 & depth) != 0, (fp8_half & depth) != 0,
                                                        (fragments & 1) != 0, fragments == 3})
                                .first->second;
            if (kernel->register_p)
                LOG_VERBOSE("%s: SageAttention FP8 register layout matched", ggml_backend_name(backend));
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
    if (it == registered_layouts.end() || !ggml_are_same_shape(attention->src[2], values))
        return false;
    auto candidate   = *attention;
    candidate.src[2] = values;
    return supports(device, &candidate, it->second);
}

void sd_ggml_register_vulkan_attention(ggml_backend_t backend) {
    using namespace sd_vulkan_attention;
    sage::register_kernel(backend);
    auto device = ggml_backend_get_device(backend);
    if (!available(device) || std::getenv("SD_VULKAN_DISABLE_CM1_ATTN"))
        return;
    auto* layout = probe_layout(backend);
    if (!layout) {
        LOG_VERBOSE("%s: unsupported CM1 fragment layout, using native attention", ggml_backend_name(backend));
        return;
    }
    LOG_VERBOSE("%s: CM1 attention Wave32, input=%s, accumulator=%s, paired Wave64=%s", ggml_backend_name(backend),
                layout->input == packed_b ? "packed" : layout->input == interleaved_b ? "interleaved"
                                                                                      : "replicated",
                layout->accumulator == packed_c ? "packed" : "interleaved", layout->wave64 ? "yes" : "no");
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
    if (layout->packed_keys) {
        std::lock_guard<std::mutex> lock(layouts_mutex);
        registered_layouts[device] = layout;
    }
}
