#include "attention_cm1_amd.h"
#include "attention_cm1_probe.h"
#include "attention_pack_v.h"
#include "core/console_output.h"
#include "core/ggml_extend_backend.h"
#include "ggml-cpp.h"
#include "ggml-ext-vulkan.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

namespace sd_vulkan_attention {
    struct Parameters {
        uint32_t queries, keys, queries_per_kv;
        float scale;
        uint32_t mask_stride, mask_heads;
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
        if (!compute || !compute->properties(dev, &properties) || properties.shared_memory < key_tile(dim) * (GGML_PAD(dim, 16) / 8 + 1) * 16)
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
    };

    struct Layout {
        uint32_t input, accumulator;
    };

    static Layout* probe_layout(ggml_backend_t backend) {
        using namespace sd_vulkan_shaders;
        const auto* service = api(ggml_backend_get_device(backend));
        ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead(), nullptr, true}));
        if (!ctx)
            return nullptr;
        auto* result = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 32);
        ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        if (!buffer)
            return nullptr;

        const ggml_ext_vulkan_binding binding   = {result};
        const ggml_ext_vulkan_pipeline pipeline = {"sd.attention_cm1_probe.vulkan", attention_cm1_probe,
                                                   sizeof(attention_cm1_probe), 1, 0, nullptr, 0, 32, true};
        const uint32_t groups[]                 = {1, 1, 1};
        if (service->dispatch(backend, &pipeline, &binding, nullptr, groups) != GGML_STATUS_SUCCESS)
            return nullptr;
        ggml_backend_synchronize(backend);
        uint32_t lanes[32];
        ggml_backend_tensor_get(result, lanes, 0, sizeof(lanes));
        for (auto bits : lanes)
            if (bits != lanes[0])
                return nullptr;

        // Static lifetime for the registered kernel's user_data. Fragment
        // ordering is driver-defined, even for the same physical GPU.
        static Layout layouts[] = {
            {packed_b, packed_c}, {interleaved_b, packed_c}, {replicated_b, packed_c}, {packed_b, interleaved_c}, {interleaved_b, interleaved_c}, {replicated_b, interleaved_c}};
        for (auto& layout : layouts)
            if (lanes[0] == (layout.input | layout.accumulator))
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

    static bool supports(ggml_backend_dev_t dev, const ggml_tensor* dst, void*) {
        const auto* q    = dst->src[0];
        const auto* k    = dst->src[1];
        const auto* v    = dst->src[2];
        const auto* mask = dst->src[3];
        if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[0] != k->ne[1] || mask->ne[1] < q->ne[1] ||
                     mask->ne[2] <= 0 || q->ne[2] % mask->ne[2] != 0 || mask->ne[3] != 1))
            return false;
        float params[3];
        std::memcpy(params, dst->op_params, sizeof(params));
        if (dst->src[4] || dst->src[5] || !std::isfinite(params[0]) || params[1] != 0.f || params[2] != 0.f ||
            q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 ||
            dst->type != GGML_TYPE_F32 || dst->view_src || !supported_dim(q->ne[0]) || k->ne[0] != q->ne[0] ||
            q->ne[1] < 512 || k->ne[1] < 512 || q->ne[3] != 1 || k->ne[3] != 1 ||
            !ggml_are_same_shape(k, v) || k->ne[2] <= 0 || q->ne[2] <= 0 || q->ne[2] % k->ne[2] != 0)
            return false;
        ggml_ext_vulkan_device_info info;
        if ((q->ne[0] == 320 && !available(dev, 320)) || !api(dev)->device_info(dev, &info) ||
            (q->ne[1] + 127) / 128 > info.max_group_count[0] ||
            pack_groups(v) > info.max_group_count[0] || q->ne[2] > info.max_group_count[1] ||
            packed_bytes(v) > info.max_buffer_range)
            return false;
        for (const auto* t : {q, k, v, dst, mask}) {
            if (!t)
                continue;
            if (!ggml_is_contiguous(t) || ggml_nbytes(t) > info.max_buffer_range)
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

    static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* bytes, void*) {
        *bytes = packed_bytes(nodes[0]->src[2]);
        return GGML_STATUS_SUCCESS;
    }

    static void destroy(void*, void*) {}

    static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void* user_data) {
        using namespace sd_vulkan_shaders;
        const auto* service = api(ggml_backend_get_device(e->backend));
        const auto* dst     = nodes[0];
        const auto* q       = dst->src[0];
        const auto* k       = dst->src[1];
        const auto* v       = dst->src[2];
        const auto* mask    = dst->src[3];
        Parameters pc       = {uint32_t(q->ne[1]), uint32_t(k->ne[1]), uint32_t(q->ne[2] / k->ne[2]), 0.f,
                               mask ? uint32_t(mask->ne[1]) : 0u, mask ? uint32_t(mask->ne[2]) : 1u};
        std::memcpy(&pc.scale, dst->op_params, sizeof(pc.scale));
        const auto& layout                            = *static_cast<const Layout*>(user_data);
        const uint32_t constants[]                    = {uint32_t(q->ne[0]), key_tile(q->ne[0]), layout.input, layout.accumulator, mask ? 1u : 0u};
        const ggml_ext_vulkan_binding packed          = {nullptr, e->workspace, 0, packed_bytes(v)};
        const ggml_ext_vulkan_binding pack_bindings[] = {{v}, packed};
        const ggml_ext_vulkan_pipeline pack           = {"sd.attention_pack_v.vulkan", attention_pack_v, sizeof(attention_pack_v),
                                                         2, sizeof(pc.keys), constants, 2, 0, false};
        const uint32_t grid[]                         = {uint32_t(pack_groups(v)), uint32_t(v->ne[2]), 1};
        auto status                                   = service->dispatch(e->backend, &pack, pack_bindings, &pc.keys, grid);
        if (status != GGML_STATUS_SUCCESS)
            return status;

        const ggml_ext_vulkan_binding bindings[] = {{q}, {k}, packed, {dst}, {mask ? mask : k}};
        const ggml_ext_vulkan_pipeline pipeline  = {"sd.attention_cm1_amd.vulkan", attention_cm1_amd, sizeof(attention_cm1_amd),
                                                    5, sizeof(pc), constants, 5, 32, true};
        const uint32_t groups[]                  = {(pc.queries + 127) / 128, uint32_t(q->ne[2]), 1};
        return service->dispatch(e->backend, &pipeline, bindings, &pc, groups);
    }
}

void sd_ggml_register_vulkan_attention(ggml_backend_t backend) {
    using namespace sd_vulkan_attention;
    auto device = ggml_backend_get_device(backend);
    if (!available(device) || std::getenv("SD_VULKAN_DISABLE_CM1_ATTN"))
        return;
    auto* layout = probe_layout(backend);
    if (!layout) {
        LOG_VERBOSE("%s: unsupported CM1 fragment layout, using native attention", ggml_backend_name(backend));
        return;
    }
    LOG_VERBOSE("%s: CM1 attention Wave32, input=%s, accumulator=%s", ggml_backend_name(backend),
                layout->input == packed_b ? "packed" : layout->input == interleaved_b ? "interleaved"
                                                                                      : "replicated",
                layout->accumulator == packed_c ? "packed" : "interleaved");
    ggml_ext_kernel_desc desc = {};
    desc.user_data            = layout;
    desc.abi_version          = GGML_EXT_ABI_VERSION;
    desc.name                 = "sd.attention_cm1_amd.vulkan.v1";
    desc.op                   = GGML_OP_FLASH_ATTN_EXT;
    desc.priority             = 200;
    desc.supports             = supports;
    desc.preferred            = supports;
    desc.prepare              = prepare;
    desc.execute              = execute;
    desc.destroy              = destroy;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
}
