#include "core/ggml_compat.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_extensions.h"
#include "core/indexed_modulation.h"
#include "ggml-ext-vulkan.h"
#include "mul_mat_bf16_cm1_amd.h"
#include "mul_mat_f16_cm1_amd.h"
#include "mul_mat_f16_f32_cm1_amd.h"
#include "pack_bf16.h"
#include "pack_f16.h"
#include "pack_swiglu_bf16.h"
#include "pack_swiglu_f16.h"
#include "projection.hpp"
#include "rms_pack_bf16.h"
#include "rms_pack_f16.h"
#include "shaders/rms_limits.h"

#include <vulkan/vulkan_core.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <map>
#include <numeric>
#include <string>
#include <vector>

#include <iterator>
#include "shaders/wmma_layout.h"

namespace sd_vulkan_bf16 {
    using namespace sd_vulkan_layout;
    constexpr uint32_t tile_size = GEMM_TILE;
    constexpr uint32_t shared_bytes(uint32_t cols) {
        const uint32_t waves = cols / GEMM_WAVE_COLS * GEMM_WAVE_ROWS;
        const uint32_t pitch = (HALF_WIDE_VECTORS + LDS_PAD_VECTORS) * HALF_PER_VECTOR;
        return (tile_size + cols) * pitch * sizeof(ggml_fp16_t) + waves * WMMA_ELEMENTS * sizeof(float);
    }

    struct Parameters {
        uint32_t cols, rows, k;
        float output_scale;
    };

    static const ggml_ext_vulkan_api* api(ggml_backend_dev_t dev) {
        auto query = reinterpret_cast<ggml_ext_vulkan_api_fn>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(dev), "ggml_ext_vulkan_v1"));
        return query ? query() : nullptr;
    }

    static bool available(ggml_backend_dev_t dev, ggml_type type, bool fp32_acc, bool* large_tile = nullptr, bool* rms_pack = nullptr) {
        const bool fp16 = type == GGML_TYPE_F16;
        const auto size = !fp16      ? sizeof(sd_vulkan_shaders::mul_mat_bf16_cm1_amd)
                          : fp32_acc ? sizeof(sd_vulkan_shaders::mul_mat_f16_f32_cm1_amd)
                                     : sizeof(sd_vulkan_shaders::mul_mat_f16_cm1_amd);
        if (size <= 4 || !sd_backend_is_amd_vulkan(dev))
            return false;
        const auto* service = api(dev);
        ggml_ext_vulkan_device_info info;
        if (!service || !service->device_info(dev, &info) || !info.full_subgroups || !info.subgroup_size_control ||
            info.subgroup_min_size > 64 || info.subgroup_max_size < 64 ||
            info.max_group_size[0] < GEMM_THREADS || info.max_group_invocations < GEMM_THREADS)
            return false;
        auto query          = reinterpret_cast<ggml_ext_vulkan_compute_api_fn>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(dev), "ggml_ext_vulkan_compute_v1"));
        const auto* compute = query ? query() : nullptr;
        ggml_ext_vulkan_compute_info properties;
        // Two padded 128x64 panels plus one FP32 or two FP16 tiles per wave.
        if (!compute || !compute->properties(dev, &properties) || properties.shared_memory < shared_bytes(tile_size) ||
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
            *large_tile = info.max_group_size[0] >= 2 * GEMM_THREADS && info.max_group_invocations >= 2 * GEMM_THREADS &&
                          properties.shared_memory >= shared_bytes(2 * tile_size);
        }
        ggml_ext_vulkan_matrix_properties prop;
        const auto acc = fp32_acc ? GGML_TYPE_F32 : GGML_TYPE_F16;
        for (uint32_t i = 0; compute->matrix_properties(dev, i, &prop); ++i) {
            if (!prop.flexible && !prop.workgroup_scope && !prop.saturating &&
                prop.a == type && prop.b == type && prop.accumulator == acc && prop.result == acc &&
                prop.m == WMMA_EDGE && prop.n == WMMA_EDGE && prop.k == WMMA_EDGE)
                return true;
        }
        return false;
    }

    // ggml's Vulkan metadata API does not expose the active CU count used by
    // ggml_vk_guess_split_k. Query it once, matching devices by PCI ID rather
    // than enumeration order (ggml can filter or reorder Vulkan devices).
    static uint32_t* active_compute_units(ggml_backend_dev_t dev) {
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(dev, &props);
        if (!props.device_id)
            return nullptr;
        static auto counts = [] {
            std::map<std::string, uint32_t> result;
            VkApplicationInfo app{};
            app.sType      = VK_STRUCTURE_TYPE_APPLICATION_INFO;
            app.apiVersion = VK_API_VERSION_1_1;
            VkInstanceCreateInfo create{};
            create.sType            = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
            create.pApplicationInfo = &app;
            VkInstance instance;
            if (vkCreateInstance(&create, nullptr, &instance) != VK_SUCCESS)
                return result;
            uint32_t count = 0;
            if (vkEnumeratePhysicalDevices(instance, &count, nullptr) == VK_SUCCESS && count) {
                std::vector<VkPhysicalDevice> devices(count);
                if (vkEnumeratePhysicalDevices(instance, &count, devices.data()) == VK_SUCCESS) {
                    for (uint32_t i = 0; i < count; ++i) {
                        VkPhysicalDeviceShaderCoreProperties2AMD cores{};
                        cores.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_2_AMD;
                        VkPhysicalDevicePCIBusInfoPropertiesEXT pci{};
                        pci.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT;
                        pci.pNext = &cores;
                        VkPhysicalDeviceProperties2 info{};
                        info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
                        info.pNext = &pci;
                        vkGetPhysicalDeviceProperties2(devices[i], &info);
                        if (!cores.activeComputeUnitCount)
                            continue;
                        char id[16];
                        std::snprintf(id, sizeof(id), "%04x:%02x:%02x.%x", pci.pciDomain, pci.pciBus, pci.pciDevice, pci.pciFunction);
                        result.emplace(id, cores.activeComputeUnitCount);
                    }
                }
            }
            vkDestroyInstance(instance, nullptr);
            return result;
        }();
        auto it = counts.find(props.device_id);
        return it == counts.end() ? nullptr : &it->second;
    }

    static uint32_t base_tile(int64_t cols, int64_t rows) {
        return cols % tile_size || rows < tile_size ? HALF_SMALL_TILE : tile_size;
    }

    static bool eligible_grid(int64_t rows, int64_t cols, int64_t k, ggml_type type, bool fused, uint32_t compute_units) {
        constexpr int64_t native_split_k_min = 2048;
        // Preserve both existing fast paths. Only standalone GEMMs can use
        // the other weight type's grid policy.
        constexpr int64_t min_full_tiles = 128;
        constexpr int64_t min_rows = 256, min_cols = 1024, min_k = 1024;
        const bool full_grid = (cols / tile_size) * (rows / tile_size) >= min_full_tiles;
        const bool standard  = k >= min_k && cols >= min_cols && rows >= min_rows;
        if (type == GGML_TYPE_F16 ? full_grid : standard)
            return true;
        if (fused)
            return k < native_split_k_min && rows >= WMMA_EDGE;
        if (!full_grid && !standard)
            return false;
        if (k < native_split_k_min)
            return true;

        // Preserve ggml_vk_guess_split_k's reduction order for new shapes.
        // Large RDNA CM1 grids use 128x128 tiles. Native split-K is possible
        // up to 2/3 occupancy or when the second round is at most 1/3 full.
        if (!compute_units)
            return false;
        const int64_t groups = ((cols + tile_size - 1) / tile_size) * ((rows + tile_size - 1) / tile_size);
        return groups > compute_units * 2 / 3 && (groups <= compute_units || groups > compute_units * 4 / 3);
    }

    static bool supports_mat(ggml_backend_dev_t dev, const ggml_tensor* dst, ggml_type type, bool fp32_acc, bool fused = false, uint32_t compute_units = 0) {
        const auto* w = dst->src[0];
        const auto* x = dst->src[1];
        if (!w || !x || dst->src[2] || w->type != type || x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            w->ne[0] != x->ne[0] || w->ne[1] != dst->ne[0] || x->ne[1] != dst->ne[1] ||
            w->ne[0] % HALF_PANEL_ELEMENTS || w->ne[1] % HALF_SMALL_TILE)
            return false;
        const auto prec = ggml_prec_get_src(dst, 1);
        const auto acc  = ggml_prec_get_acc(dst);
        if (prec != GGML_PREC_UNDEFINED && prec != (type == GGML_TYPE_F16 ? GGML_PREC_F16 : GGML_PREC_BF16))
            return false;
        if (type == GGML_TYPE_F16) {
            const bool matching_acc = fp32_acc ? acc == GGML_PREC_F32 : (acc == GGML_PREC_UNDEFINED || acc == GGML_PREC_F16);
            if (!matching_acc)
                return false;
        }
        if (!eligible_grid(dst->ne[1], dst->ne[0], w->ne[0], type, fused, compute_units))
            return false;
        ggml_ext_vulkan_device_info info;
        if (!api(dev)->device_info(dev, &info) || w->ne[1] / base_tile(w->ne[1], x->ne[1]) > info.max_group_count[0] ||
            (w->ne[0] / VECTOR_COMPONENTS + GEMM_PACK_THREADS - 1) / GEMM_PACK_THREADS > info.max_group_count[0] || x->ne[1] > info.max_group_count[1])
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
            dst->src[1]->nb[1] % (VECTOR_COMPONENTS * sizeof(float)) || dst->src[1]->ne[1] > UINT32_MAX || dst->src[1]->nb[1] / sizeof(float) > UINT32_MAX)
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

    template <ggml_type Type, bool FP32Acc>
    static bool supports(ggml_backend_dev_t dev, const ggml_tensor* dst, void* data) {
        return supports_mat(dev, dst, Type, FP32Acc, false, data ? *static_cast<const uint32_t*>(data) : 0);
    }

    static bool split_swiglu(ggml_backend_dev_t dev, ggml_cgraph* g, int first, ggml_type type, bool fp32_acc, const ggml_ext_vulkan_device_info& info) {
        if (first + 2 >= ggml_graph_n_nodes(g))
            return false;
        const auto* a   = ggml_graph_node(g, first);
        const auto* b   = ggml_graph_node(g, first + 1);
        const auto* glu = ggml_graph_node(g, first + 2);
        if (b->op != GGML_OP_MUL_MAT || b->src[1] != a->src[1] || !ggml_are_same_shape(a, b) ||
            glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->op_params[1] ||
            !((glu->src[0] == a && glu->src[1] == b) || (glu->src[0] == b && glu->src[1] == a)) ||
            glu->view_src || glu->type != GGML_TYPE_F32 || !ggml_are_same_shape(glu, a) || !ggml_is_contiguous(glu) ||
            reinterpret_cast<uintptr_t>(glu->data) % info.buffer_alignment || 2 * a->ne[0] / base_tile(a->ne[0], a->ne[1]) > info.max_group_count[0])
            return false;
        return !a->view_src && !b->view_src && can_extend(g, first) && can_extend(g, first + 1) &&
               supports_mat(dev, b, type, fp32_acc, true);
    }

    template <ggml_type Type, bool FP32Acc>
    static int down_length(ggml_backend_dev_t dev, ggml_cgraph* g, int last, const ggml_ext_vulkan_device_info& info, size_t packed) {
        const auto* glu = ggml_graph_node(g, last);
        if (!is_swiglu(glu) || !can_extend(g, last))
            return 0;
        int next          = last + 1;
        const auto* input = glu;
        const auto* scale = ggml_graph_node(g, next);
        if (scale->op == GGML_OP_SCALE && scale->src[0] == glu && !scale->op_params[1] && can_extend(g, next)) {
            input = scale;
            ++next;
        }
        const auto* down = ggml_graph_node(g, next);
        if (down->op != GGML_OP_MUL_MAT || down->src[1] != input || !supports_mat(dev, down, Type, FP32Acc, true))
            return 0;
        if (packed % info.buffer_alignment || packed + ggml_nbytes(glu) / 2 > info.max_buffer_range)
            return 0;
        const int tail = projection_length(g, next, info, false);
        if (tail > 1 && (down->data || down->buffer || down->view_src) && ggml_graph_node(g, next + tail - 1)->view_src != down)
            return next - last;
        return next - last - 1 + tail;
    }

    template <ggml_type Type, bool FP32Acc>
    static int match_glu(ggml_backend_dev_t dev, const ggml_cgraph* graph, int first, void*) {
        auto* g         = const_cast<ggml_cgraph*>(graph);
        const auto* glu = ggml_graph_node(g, first);
        ggml_ext_vulkan_device_info info;
        if (!glu->src[1] || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->op_params[1] ||
            !api(dev)->device_info(dev, &info) || info.fusion_disabled)
            return 0;
        for (const auto* input : {glu->src[0], glu->src[1]}) {
            if (input->type != GGML_TYPE_F32 || !ggml_are_same_shape(input, glu) ||
                !ggml_is_contiguous(input) || input->view_src ||
                reinterpret_cast<uintptr_t>(input->data) % info.buffer_alignment)
                return 0;
        }
        const int tail = down_length<Type, FP32Acc>(dev, g, first, info, 0);
        return tail ? 1 + tail : 0;
    }

    template <ggml_type Type, bool FP32Acc>
    static int match_projection(ggml_backend_dev_t dev, const ggml_cgraph* graph, int first) {
        auto* g         = const_cast<ggml_cgraph*>(graph);
        const auto* mat = ggml_graph_node(g, first);
        ggml_ext_vulkan_device_info info;
        if (!supports_mat(dev, mat, Type, FP32Acc, true) || !api(dev)->device_info(dev, &info) || info.fusion_disabled)
            return 0;
        const int count = split_swiglu(dev, g, first, Type, FP32Acc, info) ? 3 : projection_length(g, first, info, true);
        const int last  = first + count - 1;
        const int tail  = down_length<Type, FP32Acc>(dev, g, last, info, ggml_nbytes(mat->src[1]) / 2);
        return count + tail;
    }

    template <ggml_type Type, bool FP32Acc>
    static int match(ggml_backend_dev_t dev, const ggml_cgraph* graph, int first, void*) {
        const int count = match_projection<Type, FP32Acc>(dev, graph, first);
        return count > 1 ? count : 0;
    }

    template <ggml_type Type, bool FP32Acc>
    static int match_rms(ggml_backend_dev_t dev, const ggml_cgraph* graph, int first, void*) {
        auto* g = const_cast<ggml_cgraph*>(graph);
        if (first + 2 >= ggml_graph_n_nodes(g))
            return 0;
        const int prefix = sd_vulkan_rms_affine::projection_prefix(dev, graph, first);
        if (prefix) {
            const int next = first + prefix;
            if (next >= ggml_graph_n_nodes(g))
                return 0;
            const auto* projection = ggml_graph_node(g, next);
            if (projection->op != GGML_OP_MUL_MAT || projection->src[1] != ggml_graph_node(g, next - 1))
                return 0;
            const int count = match_projection<Type, FP32Acc>(dev, graph, next);
            return count ? prefix + count : 0;
        }
        const auto* norm = ggml_graph_node(g, first);
        const auto* mul  = ggml_graph_node(g, first + 1);
        const auto* mat  = ggml_graph_node(g, first + 2);
        if (mul->op != GGML_OP_MUL || mul->src[0] != norm || mat->op != GGML_OP_MUL_MAT || mat->src[1] != mul ||
            norm->view_src || mul->view_src || !ggml_are_same_shape(norm, mul) ||
            ggml_graph_use_count(g, norm) != 1 ||
            ((norm->flags | mul->flags) & GGML_TENSOR_FLAG_OUTPUT))
            return 0;
        // Smaller native reductions use a different summation order.
        const auto* x      = norm->src[0];
        const auto* weight = mul->src[1];
        ggml_ext_vulkan_device_info info;
        if (x->ne[0] <= SD_RMS_THREADS / 2 || x->ne[0] > SD_RMS_THREADS * SD_RMS_MAX_UNROLLED_ITERATIONS ||
            ggml_nelements(weight) != x->ne[0] || weight->ne[0] != x->ne[0] ||
            !api(dev)->device_info(dev, &info) || x->ne[1] > info.max_group_count[0])
            return 0;
        for (const auto* t : {x, weight}) {
            if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->view_src ||
                reinterpret_cast<uintptr_t>(t->data) % info.buffer_alignment)
                return 0;
        }
        const int count   = match_projection<Type, FP32Acc>(dev, graph, first + 2);
        const bool shared = count >= 3 && ggml_graph_node(g, first + 3)->op == GGML_OP_MUL_MAT;
        return count && ggml_graph_use_count(g, mul) == (shared ? 2 : 1) ? 2 + count : 0;
    }

    static int projection_start(ggml_tensor* const* nodes, int count) {
        int i = 0;
        while (i < count && nodes[i]->op != GGML_OP_MUL_MAT)
            ++i;
        return i;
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
        const int prefix = projection_start(nodes, count);
        nodes += prefix;
        count -= prefix;
        *bytes         = ggml_nbytes(nodes[0]->src[1]) / 2;
        const int down = down_index(nodes, count);
        if (down)
            *bytes += ggml_nbytes(nodes[down - 1]) / 2;
        return GGML_STATUS_SUCCESS;
    }

    static void destroy(void*, void*) {}

    static ggml_status pack_input(const ggml_ext_execution_context* e, const ggml_ext_vulkan_api* service, const ggml_tensor* x, ggml_ext_vulkan_binding packed, bool fp16, ggml_tensor* const* nodes, int prefix) {
        using namespace sd_vulkan_shaders;
        const uint32_t cols   = uint32_t(x->ne[0]);
        const uint32_t rows   = uint32_t(x->ne[1]);
        const uint32_t stride = cols / VECTOR_COMPONENTS;
        const uint32_t grid[] = {(stride + GEMM_PACK_THREADS - 1) / GEMM_PACK_THREADS, rows, 1};
        if (prefix && nodes[0]->op == GGML_OP_GLU) {
            struct {
                uint32_t stride;
                float scale;
            } pc = {stride, 1.f};
            if (prefix == 2)
                std::memcpy(&pc.scale, nodes[1]->op_params, sizeof(float));
            const ggml_ext_vulkan_binding bindings[] = {{nodes[0]->src[0]}, packed, {nodes[0]->src[1]}};
            const ggml_ext_vulkan_pipeline pipeline  = {fp16 ? "sd.pack_swiglu_f16.vulkan" : "sd.pack_swiglu_bf16.vulkan",
                                                        fp16 ? pack_swiglu_f16 : pack_swiglu_bf16, fp16 ? sizeof(pack_swiglu_f16) : sizeof(pack_swiglu_bf16),
                                                        3, sizeof(pc), nullptr, 0, 0, false};
            return service->dispatch(e->backend, &pipeline, bindings, &pc, grid);
        }
        if (prefix) {
            const auto* norm = nodes[0];
            struct {
                uint32_t cols;
                float eps;
            } pc = {cols, 0.f};
            std::memcpy(&pc.eps, norm->op_params, sizeof(pc.eps));
            const uint32_t iters                     = (cols + SD_RMS_THREADS - 1) / SD_RMS_THREADS;
            const uint32_t unrolled                  = iters <= SD_RMS_ITERATIONS ? iters : iters <= SD_RMS_WIDE_ITERATIONS ? SD_RMS_WIDE_ITERATIONS
                                                                                                                            : SD_RMS_MAX_UNROLLED_ITERATIONS;
            const ggml_ext_vulkan_binding bindings[] = {{norm->src[0]}, {x->src[1]}, packed};
            const ggml_ext_vulkan_pipeline pipeline  = {fp16 ? "sd.rms_pack_f16.vulkan" : "sd.rms_pack_bf16.vulkan",
                                                        fp16 ? rms_pack_f16 : rms_pack_bf16,
                                                        fp16 ? sizeof(rms_pack_f16) : sizeof(rms_pack_bf16),
                                                        3, sizeof(pc), &unrolled, 1, 0, true};
            const uint32_t groups[]                  = {rows, 1, 1};
            return service->dispatch(e->backend, &pipeline, bindings, &pc, groups);
        }
        const ggml_ext_vulkan_binding bindings[] = {{x}, packed};
        const ggml_ext_vulkan_pipeline pipeline  = {fp16 ? "sd.pack_f16.vulkan" : "sd.pack_bf16.vulkan",
                                                    fp16 ? pack_f16 : pack_bf16, fp16 ? sizeof(pack_f16) : sizeof(pack_bf16),
                                                    2, sizeof(stride), nullptr, 0, 0, false};
        return service->dispatch(e->backend, &pipeline, bindings, &stride, grid);
    }

    static ggml_status run(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, bool large_tile, bool fp32_acc, ggml_ext_vulkan_binding packed = {}) {
        const int prefix = projection_start(nodes, count);
        using namespace sd_vulkan_shaders;
        auto* const* start = nodes;
        nodes += prefix;
        count -= prefix;
        const auto* service = api(ggml_backend_get_device(e->backend));
        const auto* x       = nodes[0]->src[1];
        const auto* dst     = nodes[count - 1];
        const bool fp16     = nodes[0]->src[0]->type == GGML_TYPE_F16;
        const int down      = down_index(nodes, count);
        const uint32_t rows = uint32_t(x->ne[1]);
        if (!packed.buffer) {
            packed            = {nullptr, e->workspace, 0, ggml_nbytes(x) / 2};
            const auto status = prefix > 2 ? sd_vulkan_rms_affine::pack(e, start, prefix, packed, fp16)
                                           : pack_input(e, service, x, packed, fp16, start, prefix);
            if (status != GGML_STATUS_SUCCESS)
                return status;
        }

        const uint32_t row_groups = (rows + tile_size - 1) / tile_size;
        auto tile_columns         = [&](int i) {
            // Small grids need more independent workgroups to hide memory latency.
            constexpr uint32_t wide             = 2 * tile_size;
            constexpr uint32_t max_small_groups = 16;
            const auto cols                     = nodes[i]->ne[0];
            const auto tile                     = base_tile(cols, rows);
            return tile == tile_size && large_tile && cols % wide == 0 && cols / wide * row_groups > max_small_groups ? wide : tile;
        };
        auto panel_vectors = [&](int i) {
            // With FP32 accumulators, keep narrow tiles small enough for more resident groups.
            return nodes[i]->src[0]->ne[0] % (HALF_WIDE_VECTORS * HALF_PER_VECTOR) == 0 && (!fp32_acc || tile_columns(i) > tile_size) ? HALF_WIDE_VECTORS : HALF_PANEL_VECTORS;
        };
        auto project = [&](int i, ggml_ext_vulkan_binding input, ggml_ext_vulkan_binding output) {
            const bool pack_output = i == 0 && down != 0;
            const int end          = pack_output ? down : count;
            const auto* scale      = pack_output && nodes[end - 1]->op == GGML_OP_SCALE ? nodes[end - 1] : nullptr;
            const auto* last       = scale ? scale->src[0] : nodes[end - 1];
            const bool glu         = is_swiglu(last);
            const bool split       = glu && last->op == GGML_OP_GLU && last->src[1] != nullptr;
            const auto* weight     = split ? last->src[0]->src[0] : nodes[i]->src[0];
            const bool scaled      = !glu && end == i + 4;
            const auto* gate       = ggml_ext_op_get(last) == sd_ggml_indexed_modulation_op(true) ? last : nullptr;
            const auto* bias       = end > i + 1 && !gate && !split && nodes[i + 1]->op != GGML_OP_GLU ? nodes[i + 1]->src[1] : nullptr;
            Parameters params      = {uint32_t(weight->ne[1]) / (glu && !split ? 2u : 1u), rows, uint32_t(weight->ne[0]), 1.f};
            if (scale)
                std::memcpy(&params.output_scale, scale->op_params, sizeof(float));
            const uint32_t cols = tile_columns(i);

            // Unroll complete panels only, keeping the original K reduction order.
            const uint32_t max_unroll     = fp32_acc ? 4u : 16u;
            const uint32_t vectors        = panel_vectors(i);
            const uint32_t panels         = std::gcd(max_unroll, params.k / (HALF_PER_VECTOR * vectors));
            const uint32_t output_vectors = pack_output ? panel_vectors(down) : 0;

            const uint32_t constants[]         = {vectors, uint32_t(glu), output_vectors, uint32_t(bias != nullptr),
                                                  cols / GEMM_WAVE_COLS * GEMM_WAVE_ROWS * WAVE64, panels, uint32_t(i != 0), uint32_t(scaled),
                                                  gate ? uint32_t(gate->src[1]->nb[1] / sizeof(float)) : 0,
                                                  gate ? uint32_t(gate->src[1]->ne[1]) : 0, uint32_t(split)};
            ggml_ext_vulkan_binding bindings[] = {{weight}, input, output, {weight}, {weight}, {weight}};
            if (split) {
                bindings[3] = {last->src[1]->src[0]};
            } else if (bias) {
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
            auto matrix_pipeline = [&](const char* name, const auto& shader) {
                return ggml_ext_vulkan_pipeline{name, shader, sizeof(shader), uint32_t(std::size(bindings)), sizeof(params), constants, uint32_t(std::size(constants)), WAVE64, true};
            };
            const auto pipeline      = !fp16      ? matrix_pipeline("sd.matmul_bf16_cm1_amd.vulkan", mul_mat_bf16_cm1_amd)
                                       : fp32_acc ? matrix_pipeline("sd.matmul_f16_f32_cm1_amd.vulkan", mul_mat_f16_f32_cm1_amd)
                                                  : matrix_pipeline("sd.matmul_f16_cm1_amd.vulkan", mul_mat_f16_cm1_amd);
            const uint32_t tile_rows = std::min(cols, tile_size);
            const uint32_t groups[]  = {uint32_t(weight->ne[1] / cols) * (split ? 2u : 1u), (rows + tile_rows - 1) / tile_rows, 1};
            return service->dispatch(e->backend, &pipeline, bindings, &params, groups);
        };
        if (!down)
            return project(0, packed, {dst});

        const ggml_ext_vulkan_binding hidden = {nullptr, e->workspace, packed.size, ggml_nbytes(nodes[down - 1]) / 2};
        const auto status                    = project(0, packed, hidden);
        return status == GGML_STATUS_SUCCESS ? project(down, hidden, {dst}) : status;
    }

    template <bool LargeTile, bool FP32Acc>
    static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, void*, void*) {
        return run(e, nodes, count, LargeTile, FP32Acc);
    }

    static bool projection_supported(ggml_backend_dev_t device, const ggml_tensor* projected) {
        if (projected->op != GGML_OP_MUL_MAT)
            return false;
        const auto type = projected->src[0]->type;
        ggml_ext_vulkan_device_info info;
        const bool fp32_acc = type == GGML_TYPE_BF16 || ggml_prec_get_acc(projected) == GGML_PREC_F32;
        return (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16) && available(device, type, fp32_acc) &&
               api(device)->device_info(device, &info) && !info.fusion_disabled && supports_mat(device, projected, type, fp32_acc, true);
    }

    bool attention_projection(ggml_backend_dev_t device, ggml_cgraph* g, int first) {
        const auto* mat = ggml_graph_node(g, first);
        ggml_ext_vulkan_device_info info;
        return mat->op == GGML_OP_MUL_MAT && !mat->view_src && !mat->data && !mat->buffer &&
               ggml_graph_node(g, first + 1)->op == GGML_OP_ADD && projection_supported(device, mat) &&
               api(device)->device_info(device, &info) && projection_length(g, first, info, false) >= 2;
    }

    ggml_status project_attention(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, ggml_ext_vulkan_binding packed) {
        const auto type = nodes[0]->src[0]->type;
        const bool fp32 = type == GGML_TYPE_BF16 || ggml_prec_get_acc(nodes[0]) == GGML_PREC_F32;
        bool large      = false;
        if (!available(ggml_backend_get_device(e->backend), type, fp32, &large))
            return GGML_STATUS_FAILED;
        return run(e, nodes, 2, large, fp32, packed);
    }

    template <ggml_type Type, bool FP32Acc>
    static void register_kernels(ggml_backend_dev_t device) {
        bool large_tile = false, rms_pack = false;
        if (!available(device, Type, FP32Acc, &large_tile, &rms_pack))
            return;
        constexpr bool fp16       = Type == GGML_TYPE_F16;
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = fp16 && FP32Acc ? "sd.matmul_f16_f32_cm1_amd.vulkan.v1" : fp16 ? "sd.matmul_f16_cm1_amd.vulkan.v1"
                                                                                                   : "sd.matmul_bf16_cm1_amd.vulkan.v1";
        desc.op                   = GGML_OP_MUL_MAT;
        desc.priority             = 200;
        desc.user_data            = active_compute_units(device);
        desc.supports             = supports<Type, FP32Acc>;
        desc.preferred            = supports<Type, FP32Acc>;
        desc.match                = match<Type, FP32Acc>;
        desc.prepare              = prepare;
        desc.execute              = large_tile ? execute<true, FP32Acc> : execute<false, FP32Acc>;
        desc.destroy              = destroy;
        GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
        desc.name      = fp16 && FP32Acc ? "sd.swiglu_matmul_f16_f32_cm1_amd.vulkan.v1" : fp16 ? "sd.swiglu_matmul_f16_cm1_amd.vulkan.v1"
                                                                                               : "sd.swiglu_matmul_bf16_cm1_amd.vulkan.v1";
        desc.op        = GGML_OP_GLU;
        desc.supports  = nullptr;
        desc.preferred = nullptr;
        desc.match     = match_glu<Type, FP32Acc>;
        GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
        if (rms_pack) {
            desc.name  = fp16 && FP32Acc ? "sd.rms_matmul_f16_f32_cm1_amd.vulkan.v1" : fp16 ? "sd.rms_matmul_f16_cm1_amd.vulkan.v1"
                                                                                            : "sd.rms_matmul_bf16_cm1_amd.vulkan.v1";
            desc.op    = GGML_OP_RMS_NORM;
            desc.match = match_rms<Type, FP32Acc>;
            GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
        }
    }
}

bool sd_ggml_vulkan_cm1_swiglu_supported(ggml_backend_dev_t device, const ggml_tensor* projected) {
    return sd_vulkan_bf16::projection_supported(device, projected);
}

void sd_ggml_register_vulkan_bf16(ggml_backend_dev_t device) {
    sd_vulkan_bf16::register_kernels<GGML_TYPE_F16, false>(device);
    sd_vulkan_bf16::register_kernels<GGML_TYPE_F16, true>(device);
    sd_vulkan_bf16::register_kernels<GGML_TYPE_BF16, true>(device);
}
