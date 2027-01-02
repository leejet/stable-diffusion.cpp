#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <string>
#include "convrot_kernel.h"
#include "core/ggml_extensions.h"
#include "core/indexed_modulation.h"
#include "runtime.h"

namespace SD_CUDA_NAMESPACE {
    namespace sd_convrot {

        static bool fusion_disabled() {
            static const bool disabled = [] { const char* v = std::getenv("GGML_CUDA_DISABLE_FUSION"); return v && std::atoi(v) != 0; }();
            return disabled;
        }
        static float param_f32(const ggml_tensor* tensor, int index) {
            float value;
            std::memcpy(&value, tensor->op_params + index, sizeof(value));
            return value;
        }
        static bool f32(const ggml_tensor* tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor);
        }
        static bool vector(const ggml_tensor* tensor, int64_t k) {
            return f32(tensor) && tensor->ne[0] == k && ggml_nelements(tensor) == k;
        }
        enum Kind { SCALE,
                    NORM,
                    NORM_MOD,
                    MOD,
                    RMS_MOD,
                    RMS_MOD_VEC,
                    SWIGLU,
                    SITU,
                    GELU,
                    HEAD_GATE,
                    SILU,
                    SIGMOID };
        struct Operation {
            Kind kind;
            const ggml_tensor* input      = nullptr;
            const ggml_tensor* up         = nullptr;
            const ggml_tensor* modulation = nullptr;
            const ggml_tensor* indices    = nullptr;
            const ggml_tensor* weight     = nullptr;
            const ggml_tensor* shift      = nullptr;
            int64_t k, rows, stride, up_stride, gate_offset = 0, up_offset = 0;
            float eps = 0.f, scale = 1.f, bias = 0.f;
            int group;
        };
        static bool fused_group(int group) {
            return group == rotation_group || group == 1;
        }

        static bool vector_rms_input(const ggml_tensor* input, int64_t width) {
            // Match ggml's single-float4-per-thread RMSNorm reduction, including zero lanes.
            constexpr int vector_width = sizeof(float4) / sizeof(float);
            if (width <= 0 || width % (logical_warp * vector_width) || width > reduction_threads * vector_width) {
                return false;
            }
            size_t offset = 0;
            while (!input->data && input->view_src) {
                offset += input->view_offs;
                input = input->view_src;
            }
            return (reinterpret_cast<uintptr_t>(input->data) + offset) % alignof(float4) == 0;
        }

        static bool describe(ggml_tensor* const* nodes, int count, Operation& op) {
            const auto* first = nodes[0];
            const auto* quant = nodes[count - 1];
            if (!sd_ggml_convrot_describe(quant, &op.group) || !fused_group(op.group))
                return false;
            const auto* value = quant->src[0];
            op.k              = value->ne[0];
            op.rows           = ggml_nrows(value);
            op.input          = first->src[0];
            if (!f32(op.input) || !f32(first) || op.k > INT_MAX || op.k % rotation_group || op.rows > INT_MAX)
                return false;
            op.stride    = op.input->ne[0];
            op.up_stride = op.k;
            if (count == 3 && first->op == GGML_OP_MUL && value == nodes[1] &&
                value->op == GGML_OP_RESHAPE && value->src[0] == first && !value->view_offs) {
                const auto* gates = first->src[1];
                if (!f32(gates) || !ggml_are_same_shape(first, op.input) || gates->ne[0] != 1 ||
                    gates->ne[1] != first->ne[1] || gates->ne[2] != first->ne[2] || gates->ne[3] != first->ne[3] ||
                    op.k != first->ne[0] * first->ne[1] || op.rows != first->ne[2] * first->ne[3])
                    return false;
                op.kind      = HEAD_GATE;
                op.up        = gates;
                op.stride    = op.k;
                op.up_stride = gates->ne[1];
            } else if (count == 2 && first->op == GGML_OP_SCALE && value == first) {
                op.kind  = SCALE;
                op.scale = param_f32(first, 0);
                op.bias  = param_f32(first, 1);
            } else if (count == 3 && first->op == GGML_OP_NORM && nodes[1]->op == GGML_OP_MUL && nodes[1]->src[0] == first && value == nodes[1]) {
                op.kind       = NORM;
                op.modulation = nodes[1]->src[1];
                op.eps        = param_f32(first, 0);
                if (op.k < 1024 || !vector(op.modulation, op.k))
                    return false;
            } else if (count == 3 && first->op == GGML_OP_NORM && value == nodes[1] &&
                       sd_ggml_modulate_describe(value) && value->src[0] == first) {
                op.kind       = NORM_MOD;
                op.modulation = value->src[1];
                op.shift      = value->src[2];
                op.eps        = param_f32(first, 0);
                if (op.k < 1024 || !vector(op.modulation, op.k) || (op.shift && !vector(op.shift, op.k)))
                    return false;
            } else if (count == 2 && sd_ggml_modulate_describe(first) && value == first) {
                op.kind       = MOD;
                op.modulation = first->src[1];
                op.shift      = first->src[2];
                if (!vector(op.modulation, op.k) || (op.shift && !vector(op.shift, op.k)))
                    return false;
            } else if (first->op == GGML_OP_RMS_NORM && value == nodes[count - 2] &&
                       (sd_ggml_modulate_describe(value) || ggml_ext_op_get(value) == sd_ggml_indexed_modulation_op(false))) {
                if (count == 3 && value->src[0] == first && vector_rms_input(op.input, op.k)) {
                    op.kind = RMS_MOD_VEC;
                } else if (count == 4 && nodes[1]->op == GGML_OP_MUL && nodes[1]->src[0] == first &&
                           value->src[0] == nodes[1] && op.k >= 1024 && vector(nodes[1]->src[1], op.k)) {
                    op.kind   = RMS_MOD;
                    op.weight = nodes[1]->src[1];
                } else {
                    return false;
                }
                op.modulation = value->src[1];
                op.shift      = value->src[2];
                op.eps        = param_f32(first, 0);
                if (ggml_ext_op_get(value) == sd_ggml_indexed_modulation_op(false)) {
                    op.indices = value->src[3];
                } else if (!vector(op.modulation, op.k) || (op.shift && !vector(op.shift, op.k)))
                    return false;
            } else if (count == 2 && first->op == GGML_OP_GLU && value == first) {
                const auto glu = ggml_get_glu_op(first);
                if (glu != GGML_GLU_OP_SWIGLU && glu != GGML_GLU_OP_SITU)
                    return false;
                op.kind = glu == GGML_GLU_OP_SITU ? SITU : SWIGLU;
                op.up   = first->src[1] ? first->src[1] : op.input;
                if (!f32(op.up))
                    return false;
                op.up_stride = op.up->ne[0];
                if (!first->src[1]) {
                    if (first->op_params[1])
                        op.gate_offset = op.k;
                    else
                        op.up_offset = op.k;
                }
            } else if (count == 2 && first->op == GGML_OP_UNARY && ggml_get_unary_op(first) == GGML_UNARY_OP_GELU && value == first) {
                op.kind = GELU;
            } else if (count == 3 && first->op == GGML_OP_UNARY && nodes[1]->op == GGML_OP_MUL && value == nodes[1] &&
                       (nodes[1]->src[0] == first || nodes[1]->src[1] == first)) {
                auto unary = ggml_get_unary_op(first);
                if (unary != GGML_UNARY_OP_SILU && unary != GGML_UNARY_OP_SIGMOID)
                    return false;
                op.kind = unary == GGML_UNARY_OP_SILU ? SILU : SIGMOID;
                op.up   = nodes[1]->src[0] == first ? nodes[1]->src[1] : nodes[1]->src[0];
                if (!f32(op.up) || !ggml_are_same_shape(op.input, op.up))
                    return false;
            } else
                return false;
            if (op.group == 1 && (op.kind == SCALE || op.kind == NORM || op.kind == NORM_MOD))
                return false;
            for (int i = 0; i < count - 1; ++i) {
                if (!f32(nodes[i]) || (op.kind != HEAD_GATE && !ggml_are_same_shape(nodes[i], value)))
                    return false;
                for (const auto* input : {op.input, op.up, op.modulation, op.weight, op.shift, op.indices})
                    if (input == nodes[i])
                        return false;
            }
            return true;
        }
        static bool supported(const Operation& op, const ggml_ext_gpu_device_info& device) {
            const size_t extra = scratch_bytes(op.kind == NORM || op.kind == NORM_MOD, op.kind == RMS_MOD || op.kind == RMS_MOD_VEC);
            return device.device >= 0 && size_t(op.k) * sizeof(float) + extra <= device.shared_memory;
        }
        static int match(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void*) {
            if (fusion_disabled())
                return 0;
            auto* g               = const_cast<ggml_cgraph*>(graph);
            const int available   = ggml_graph_n_nodes(g) - first;
            const auto* node      = ggml_graph_node(g, first);
            const bool unary_mul  = node->op == GGML_OP_UNARY && ggml_get_unary_op(node) != GGML_UNARY_OP_GELU;
            const bool affine_rms = node->op == GGML_OP_RMS_NORM && available >= 2 &&
                                    ggml_graph_node(g, first + 1)->op == GGML_OP_MUL;
            const bool three      = node->op == GGML_OP_RMS_NORM || node->op == GGML_OP_NORM || node->op == GGML_OP_MUL || unary_mul;
            const int count       = affine_rms ? 4 : three ? 3
                                                           : 2;
            if (available < count)
                return 0;
            ggml_tensor* nodes[4];
            for (int j = 0; j < count; ++j)
                nodes[j] = ggml_graph_node(g, first + j);
            Operation op;
            return describe(nodes, count, op) && supported(op, cuda_device_info(device)) ? count : 0;
        }
        static void optimize(ggml_backend_dev_t device, ggml_cgraph* graph, void*) {
            if (fusion_disabled())
                return;
            for (int i = 1; i < ggml_graph_n_nodes(graph); ++i) {
                auto* quant = ggml_graph_node(graph, i);
                int group;
                if (!sd_ggml_convrot_describe(quant, &group) || !fused_group(group))
                    continue;
                ggml_tensor* chain[4] = {};
                int count             = 0;
                auto* value           = quant->src[0];
                if (sd_ggml_modulate_describe(value) || ggml_ext_op_get(value) == sd_ggml_indexed_modulation_op(false)) {
                    auto* weight = value->src[0];
                    if (weight->op == GGML_OP_MUL && weight->src[0]->op == GGML_OP_RMS_NORM) {
                        chain[0] = weight->src[0];
                        chain[1] = weight;
                        chain[2] = value;
                        chain[3] = quant;
                        count    = 4;
                    } else if (weight->op == GGML_OP_NORM ||
                               (weight->op == GGML_OP_RMS_NORM && vector_rms_input(weight->src[0], value->ne[0]))) {
                        chain[0] = weight;
                        chain[1] = value;
                        chain[2] = quant;
                        count    = 3;
                    } else {
                        chain[0] = value;
                        chain[1] = quant;
                        count    = 2;
                    }
                } else if (value->op == GGML_OP_MUL) {
                    for (int src = 0; src < 2; ++src)
                        if (value->src[src]->op == GGML_OP_UNARY) {
                            chain[0] = value->src[src];
                            chain[1] = value;
                            chain[2] = quant;
                            count    = 3;
                            break;
                        }
                }
                Operation op;
                if (!count || !describe(chain, count, op) || !supported(op, cuda_device_info(device)))
                    continue;
                int begin = -1;
                for (int j = std::max(0, i - 64); j < i; ++j)
                    if (ggml_graph_node(graph, j) == chain[0]) {
                        begin = j;
                        break;
                    }
                if (begin < 0)
                    continue;
                // Move the owning producer with its in-place consumers so alias checks retain their storage relationship.
                for (int part = 1; part < count; ++part) {
                    int next = -1;
                    for (int j = begin + part; j <= i; ++j)
                        if (ggml_graph_node(graph, j) == chain[part]) {
                            next = j;
                            break;
                        }
                    if (next < 0 || (next > begin + part && !ggml_ext_graph_delay(graph, begin, part, next)))
                        break;
                    begin = next - part;
                }
            }
        }
        struct Plan {
            ggml_ext_gpu_device_info device;
            Operation op;
            bool configured = false;
        };
        static ggml_status prepare(ggml_backend_t backend, ggml_tensor* const* nodes, int count, void** state, size_t* workspace, void*) {
            auto* plan   = new Plan{};
            *state       = plan;
            plan->device = cuda_device_info(ggml_backend_get_device(backend));
            if (!describe(nodes, count, plan->op) || !supported(plan->op, plan->device))
                return GGML_STATUS_FAILED;
            const auto* dst = nodes[count - 1];
            *workspace      = !dst->data && !dst->buffer && !dst->view_src ? 0 : ggml_nbytes(dst);
            return GGML_STATUS_SUCCESS;
        }
        static void destroy(void* state, void*) {
            delete static_cast<Plan*>(state);
        }
        static bool overlaps(const ggml_tensor* a, const ggml_tensor* b) {
            if (!b)
                return false;
            const auto x = reinterpret_cast<uintptr_t>(a->data), y = reinterpret_cast<uintptr_t>(b->data);
            return x <= y ? y - x < ggml_nbytes(a) : x - y < ggml_nbytes(b);
        }
        template <Kind kind, bool rotate>
        static CUDAError launch_quantize(Plan& p, const Operation& op, int8_t* output, CUDAStream stream) {
            constexpr bool normalize = kind == NORM || kind == NORM_MOD;
            constexpr bool modulate  = kind == MOD || kind == NORM_MOD;
            constexpr bool rms       = kind == RMS_MOD || kind == RMS_MOD_VEC;
            constexpr bool glu       = kind == SWIGLU || kind == SITU || kind == SILU || kind == SIGMOID;
#if defined(SD_CUDA_VENDOR_CUDA)
            constexpr bool warp_norm = normalize;
#else
            constexpr bool warp_norm = false;
#endif
            constexpr bool warp = warp_norm || kind == SCALE || rms || kind == MOD || kind == GELU || kind == HEAD_GATE;
            constexpr int extra = scratch_bytes(normalize, rms);
            auto kernel         = quantize<glu, false, normalize, kind == SCALE, warp, float, kind == SIGMOID, rms,
                                           modulate, kind == SITU, kind == GELU, kind == RMS_MOD_VEC, rotate, kind == HEAD_GATE>;
            if (!p.configured) {
                auto status = cuda_set_shared_memory(kernel, int(p.device.shared_memory - extra));
                if (status != cuda_success)
                    return status;
                p.configured = true;
            }
            constexpr int medium_threads = 256;
            constexpr int large_threads  = 512;
            constexpr int max_threads    = reduction_threads;
            int threads                  = medium_threads;
            if constexpr (normalize && !warp_norm) {
                threads = max_threads;
            } else if constexpr (rms) {
                if (op.k <= 1024)
                    threads = 128;
                else if (op.k > 6144)
                    threads = op.k <= 8192 ? large_threads : max_threads;
#if defined(SD_CUDA_VENDOR_HIP)
                // Keep at most two H256 groups per wave before moving to the next block size.
                if constexpr (rotate && kind != RMS_MOD_VEC) {
                    constexpr int groups_per_wave = 2;
                    constexpr int capacity        = groups_per_wave * (medium_threads / logical_warp) * rotation_group;
                    if (p.device.warp_size == logical_warp && threads == medium_threads && op.k > capacity)
                        threads = large_threads;
                }
#endif
            } else if constexpr (kind == GELU) {
                threads = gelu_threads(op.k);
            } else if (kind == SITU ? op.k >= 8192 : glu && kind != SIGMOID && op.k >= 16384) {
                threads = large_threads;
            }
            const int64_t padded = padded_rows(op.rows);
            auto data            = [](const ggml_tensor* t) { return t ? static_cast<const float*>(t->data) : nullptr; };
            kernel<<<unsigned(op.rows), threads, size_t(op.k) * sizeof(float), stream>>>(
                data(op.input) + op.gate_offset, output, reinterpret_cast<float*>(output + op.k * padded), op.k, op.rows, op.k,
                op.up ? data(op.up) + op.up_offset : nullptr, op.stride, op.up_stride, nullptr, nullptr, data(op.modulation), op.eps, op.scale, op.bias, data(op.weight), data(op.shift),
                op.indices ? static_cast<const int32_t*>(op.indices->data) : nullptr, op.indices ? op.modulation->nb[1] / sizeof(float) : 0);
            return cuda_last_error();
        }
        template <Kind kind>
        static CUDAError launch(Plan& p, const Operation& op, int8_t* output, CUDAStream stream) {
            if constexpr (kind != SCALE && kind != NORM && kind != NORM_MOD) {
                if (op.group == 1)
                    return launch_quantize<kind, false>(p, op, output, stream);
            }
            return launch_quantize<kind, true>(p, op, output, stream);
        }
        static ggml_status execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int count, void* state, void*) {
            auto& plan     = *static_cast<Plan*>(state);
            const auto& op = plan.op;
            auto* dst      = nodes[count - 1];
            ggml_ext_gpu_context context;
            if (!cuda_context(execution->backend, &context) || context.device != plan.device.device)
                return GGML_STATUS_FAILED;
            auto stream = static_cast<CUDAStream>(context.stream);
            bool alias  = false;
            for (const auto* input : {op.input, op.up, op.modulation, op.weight, op.shift, op.indices})
                alias |= overlaps(dst, input);
            auto* output         = static_cast<int8_t*>(alias ? ggml_backend_buffer_get_base(execution->workspace) : dst->data);
            const int64_t padded = padded_rows(op.rows);
            if (padded > op.rows && cuda_memset_async(output + op.k * op.rows, 0, size_t(op.k) * (padded - op.rows), stream) != cuda_success)
                return GGML_STATUS_FAILED;
            CUDAError error;
            switch (op.kind) {
                case SCALE:
                    error = launch<SCALE>(plan, op, output, stream);
                    break;
                case NORM:
                    error = launch<NORM>(plan, op, output, stream);
                    break;
                case NORM_MOD:
                    error = launch<NORM_MOD>(plan, op, output, stream);
                    break;
                case RMS_MOD:
                    error = launch<RMS_MOD>(plan, op, output, stream);
                    break;
                case RMS_MOD_VEC:
                    error = launch<RMS_MOD_VEC>(plan, op, output, stream);
                    break;
                case MOD:
                    error = launch<MOD>(plan, op, output, stream);
                    break;
                case SWIGLU:
                    error = launch<SWIGLU>(plan, op, output, stream);
                    break;
                case SILU:
                    error = launch<SILU>(plan, op, output, stream);
                    break;
                case SITU:
                    error = launch<SITU>(plan, op, output, stream);
                    break;
                case GELU:
                    error = launch<GELU>(plan, op, output, stream);
                    break;
                case HEAD_GATE:
                    error = launch<HEAD_GATE>(plan, op, output, stream);
                    break;
                case SIGMOID:
                    error = launch<SIGMOID>(plan, op, output, stream);
                    break;
                default:
                    return GGML_STATUS_FAILED;
            }
            if (error != cuda_success || (alias && cuda_copy_async(dst->data, output, size_t(op.k) * padded + op.rows * sizeof(float), stream) != cuda_success))
                return GGML_STATUS_FAILED;
            return GGML_STATUS_SUCCESS;
        }
    }

    void register_convrot(ggml_backend_dev_t device) {
        for (auto op : {GGML_OP_SCALE, GGML_OP_NORM, GGML_OP_RMS_NORM, GGML_OP_GLU, GGML_OP_UNARY, GGML_OP_CUSTOM, GGML_OP_MUL}) {
            ggml_ext_kernel_desc desc = {};
            desc.abi_version          = GGML_EXT_ABI_VERSION;
            const std::string name    = std::string("sd.convrot_fusion.") + ggml_op_name(op) + "." SD_CUDA_NAME ".v1";
            desc.name                 = name.c_str();
            desc.op                   = op;
            desc.custom_op            = op == GGML_OP_CUSTOM ? sd_ggml_modulate_op() : nullptr;
            desc.priority             = 225;
            desc.optimize             = op == GGML_OP_SCALE ? sd_convrot::optimize : nullptr;
            desc.match                = sd_convrot::match;
            desc.prepare              = sd_convrot::prepare;
            desc.execute              = sd_convrot::execute;
            desc.destroy              = sd_convrot::destroy;
            GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        }
    }

}
