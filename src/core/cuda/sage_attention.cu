#include "core/ggml_extensions.h"
#include "runtime.h"

#if __CUDACC_VER_MAJOR__ >= 12

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include "rope.h"
#include "sage_kernels.cuh"

static constexpr int sage_cuda_version = __CUDACC_VER_MAJOR__ * 1000 + __CUDACC_VER_MINOR__ * 10;

namespace sd_cuda {

    struct SageDevice {
        int cc;
        int compiled_cc;
        bool fp4;
        int l2_bytes;
        int sm_count;
    };

    static ggml_sage_attn_mode sage_mode(const SageDevice& device, ggml_sage_attn_mode requested) {
        if (requested != GGML_SAGE_ATTN_AUTO)
            return requested;
        if (device.fp4)
            return GGML_SAGE_ATTN_3;
        if (sage_cuda_version >= 12040 && device.cc >= 89 && device.compiled_cc >= 89) {
            if (sage_cuda_version >= 12080 && device.cc != 90)
                return GGML_SAGE_ATTN_2_PLUS_PLUS;
            return GGML_SAGE_ATTN_2;
        }
        return GGML_SAGE_ATTN_1;
    }

    static sage::Kernel sage_kernel(ggml_sage_attn_mode mode) {
        switch (mode) {
            case GGML_SAGE_ATTN_3:
                return sage::Kernel::Fp4;
            case GGML_SAGE_ATTN_2:
                return sage::Kernel::Fp8;
            case GGML_SAGE_ATTN_2_PLUS_PLUS:
                return sage::Kernel::Fp8PlusPlus;
            case GGML_SAGE_ATTN_INT8:
                return sage::Kernel::Int8;
            default:
                return sage::Kernel::Fp16Pv;
        }
    }

    static sage::Input sage_input(const ggml_tensor* t) {
        sage::Input input;
        input.data  = t->data;
        input.f16   = t->type == GGML_TYPE_F16;
        input.token = int64_t(t->nb[1] / t->nb[0]);
        input.head  = int64_t(t->nb[2] / t->nb[0]);
        input.batch = int64_t(t->nb[3] / t->nb[0]);
        return input;
    }

    static sage::Problem sage_problem(const ggml_tensor* dst, const SDSageAttentionParams& params) {
        const ggml_tensor* q    = dst->src[0];
        const ggml_tensor* k    = dst->src[1];
        const ggml_tensor* mask = dst->src[3];
        sage::Problem problem;
        problem.q        = sage_input(q);
        problem.k        = sage_input(k);
        problem.v        = sage_input(dst->src[2]);
        problem.out      = static_cast<float*>(dst->data);
        problem.head_dim = int(q->ne[0]);
        problem.lq       = int(q->ne[1]);
        problem.lk       = int(k->ne[1]);
        problem.hq       = int(q->ne[2]);
        problem.hk       = int(k->ne[2]);
        problem.batch    = int(q->ne[3]);
        problem.scale    = params.scale;
        problem.v_scale  = params.v_scale;
        if (mask) {
            problem.mask        = static_cast<const half*>(mask->data);
            problem.mask_class  = static_cast<const uint8_t*>(dst->src[4]->data);
            problem.mask_rows   = int(mask->ne[1]);
            problem.mask_planes = int(mask->ne[2]);
        }
        return problem;
    }

    static bool sage_supports(ggml_backend_dev_t, const ggml_tensor* op, void* user_data) {
        const auto& device = *static_cast<const SageDevice*>(user_data);
        SDSageAttentionParams params;
        if (!sd_ggml_sage_attn_describe(op, &params))
            return false;
        const auto mode = sage_mode(device, params.mode);
        const auto* q   = op->src[0];
        const auto* k   = op->src[1];
        const auto* v   = op->src[2];
        if (mode == GGML_SAGE_ATTN_INT8) {
            // The SM75 path splits each m16n8k32 INT8 MMA into four m8n8k16 instructions.
            // The kernel takes row maxima on raw QK sums, which needs a positive softmax scale.
            if (device.cc < 75 || device.compiled_cc < 75 || q->ne[0] > 256 || !(params.scale > 0.0f))
                return false;
        } else {
            if (device.cc < 80 || device.compiled_cc < 80 || op->src[3] || q->ne[0] > 128)
                return false;
            if (mode == GGML_SAGE_ATTN_3 && !device.fp4)
                return false;
            if (mode != GGML_SAGE_ATTN_1 && (sage_cuda_version < 12040 || device.cc < 89 || device.compiled_cc < 89))
                return false;
            if (mode == GGML_SAGE_ATTN_2_PLUS_PLUS && (sage_cuda_version < 12080 || device.cc == 90))
                return false;
        }
        for (const ggml_tensor* t : std::initializer_list<const ggml_tensor*>{q, k, v, op, op->src[3]}) {
            if (t && ggml_nelements(t) > INT_MAX)
                return false;
        }
        if ((reinterpret_cast<uintptr_t>(op->data) & 15) || q->ne[2] * q->ne[3] > 65535 || k->ne[2] * k->ne[3] > 65535)
            return false;
        const int64_t padded = sage::padded_head_dim(int(q->ne[0]));
        const int64_t tile   = mode == GGML_SAGE_ATTN_3 ? 128 : 64;
        return padded * GGML_PAD(k->ne[1], tile) * k->ne[2] * k->ne[3] <= INT_MAX && padded * GGML_PAD(q->ne[1], 128) * q->ne[2] * q->ne[3] <= INT_MAX;
    }

    static bool sage_fp8_supported(ggml_backend_dev_t device, const ggml_tensor* attn, void* user_data) {
        SDSageAttentionParams params;
        if (attn->ne[3] != 1 || !sd_ggml_sage_attn_describe(attn, &params))
            return false;
        const auto kernel = sage_kernel(sage_mode(*static_cast<const SageDevice*>(user_data), params.mode));
        return (kernel == sage::Kernel::Fp8 || kernel == sage::Kernel::Fp8PlusPlus) && sage_supports(device, attn, user_data);
    }

    static bool sage_query_supported(ggml_backend_dev_t device, const ggml_tensor* attn, void* user_data) {
        return attn->ne[0] == 128 && sage_fp8_supported(device, attn, user_data);
    }

    static bool token_concat_view(const ggml_tensor* view) {
        const auto* join = view->src[0];
        if (view->op != GGML_OP_VIEW || !join || join->op != GGML_OP_CONCAT || view->view_src != join ||
            view->view_offs || view->type != GGML_TYPE_F32 || view->ne[3] != 1 || !ggml_is_contiguous(join))
            return false;
        const int axis = join->op_params[0];
        if (axis != 1 && axis != 2)
            return false;
        for (const auto* part : {join->src[0], join->src[1]}) {
            if (!part || part->type != GGML_TYPE_F32 || !ggml_is_contiguous(part) || part->ne[axis] <= 0)
                return false;
        }
        return view->ne[0] == join->ne[0] && view->ne[1] == join->ne[axis] && view->ne[2] == join->ne[3 - axis] &&
               join->ne[3] == 1 && view->nb[1] == join->nb[axis] && view->nb[2] == join->nb[3 - axis];
    }

    static sage::Input split_input(const ggml_tensor* join) {
        const int axis     = join->op_params[0];
        const auto* prefix = join->src[0];
        const auto* tail   = join->src[1];
        sage::Input input;
        input.data          = tail->data;
        input.prefix        = static_cast<const float*>(prefix->data);
        input.prefix_tokens = int(prefix->ne[axis]);
        input.token         = axis == 1 ? tail->ne[0] : tail->ne[0] * tail->ne[1];
        input.head          = axis == 1 ? tail->ne[0] * tail->ne[1] : tail->ne[0];
        input.prefix_head   = int(axis == 1 ? prefix->ne[0] * prefix->ne[1] : prefix->ne[0]);
        return input;
    }

    // Bring both concat/view pairs next to attention without moving their projections.
    static void delay_key_concat(ggml_cgraph* graph, int index, const ggml_tensor* attn) {
        auto** nodes = ggml_graph_nodes(graph);
        if (nodes[index - 1] != attn->src[2] || nodes[index - 2] != attn->src[2]->src[0])
            return;
        for (int i = index - 3; i > 0; --i) {
            if (nodes[i] == attn->src[1]) {
                if (nodes[i - 1] == nodes[i]->src[0] && i < index - 3)
                    ggml_ext_graph_delay(graph, i - 1, 2, index - 2);
                return;
            }
        }
    }

    static int concat_match(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void* user_data) {
        auto* g = const_cast<ggml_cgraph*>(graph);
        if (first + 4 >= ggml_graph_n_nodes(g))
            return 0;
        auto** nodes     = ggml_graph_nodes(g) + first;
        const auto* attn = nodes[4];
        if (attn->op != GGML_OP_CUSTOM || !sage_fp8_supported(device, attn, user_data) ||
            attn->src[1] != nodes[1] || attn->src[2] != nodes[3] || !token_concat_view(nodes[1]) || !token_concat_view(nodes[3]) ||
            nodes[1]->src[0] != nodes[0] || nodes[3]->src[0] != nodes[2])
            return 0;
        for (const auto* src : {attn->src[0], nodes[2]->src[0], nodes[2]->src[1]})
            if (std::find(nodes, nodes + 4, src) != nodes + 4)
                return 0;
        return 5;
    }

    // RMSNorm, affine multiply, reshape, RoPE, then one or more views into the attention layout.
    constexpr int hidden_rope_ops = 4;
    constexpr int hidden_pair_min = 2 * (hidden_rope_ops + 1) + 1;

    static int hidden_chain_size(ggml_tensor* const* nodes, int available) {
        int count = hidden_rope_ops;
        while (count < available && hidden_rope_view_of(nodes[count], nodes[count - 1]))
            ++count;
        return count;
    }

    static bool hidden_pair_candidate(const ggml_tensor* attn) {
        const auto* q = attn->src[0];
        const auto* k = attn->src[1];
        // K temporarily occupies the fresh FP32 output until Sage finishes quantizing it.
        return !attn->view_src && !attn->data && !attn->buffer && ggml_are_same_shape(q, k) &&
               q->view_src && k->view_src && ggml_ext_op_get(q->view_src) == sd_ggml_rope_op() &&
               ggml_ext_op_get(k->view_src) == sd_ggml_rope_op() && q->view_src->src[1] == k->view_src->src[1] &&
               q->view_src->src[0]->op == GGML_OP_RESHAPE && k->view_src->src[0]->op == GGML_OP_RESHAPE;
    }

    static void delay_hidden_pair(ggml_cgraph* graph, int before, const ggml_tensor* attn) {
        auto** nodes = ggml_graph_nodes(graph);
        for (int input = 1; input >= 0; --input) {
            const auto* view = attn->src[input];
            int end          = before;
            while (end > hidden_rope_ops && nodes[end - 1] != view)
                --end;
            if (end <= hidden_rope_ops)
                return;
            int rope = end - 1;
            while (rope >= hidden_rope_ops && hidden_rope_view_of(nodes[rope], nodes[rope - 1]))
                --rope;
            const int start = rope - (hidden_rope_ops - 1);
            if (nodes[rope] != view->view_src ||
                !sage_hidden_rope_supports(nodes[start], nodes[start + 1], nodes[start + 2], nodes[rope], view) ||
                !ggml_ext_graph_delay(graph, start, end - start, before))
                return;
            before -= end - start;
        }
    }

    static int hidden_pair_match(ggml_backend_dev_t device, ggml_tensor* const* nodes, int available, void* user_data) {
        if (available < hidden_pair_min || nodes[2]->op != GGML_OP_RESHAPE)
            return 0;
        const int nq = hidden_chain_size(nodes, available);
        if (available - nq < hidden_rope_ops + 2 || nodes[nq]->op != GGML_OP_RMS_NORM)
            return 0;
        auto* key    = nodes + nq;
        const int nk = hidden_chain_size(key, available - nq);
        if (nq + nk >= available)
            return 0;
        const auto* attn = key[nk];
        if (attn->op != GGML_OP_CUSTOM || attn->src[0] != nodes[nq - 1] || attn->src[1] != key[nk - 1] ||
            !sage_fp8_supported(device, attn, user_data) || !hidden_pair_candidate(attn) ||
            !sage_hidden_rope_supports(nodes[0], nodes[1], nodes[2], nodes[3], attn->src[0]) ||
            !sage_hidden_rope_supports(key[0], key[1], key[2], key[3], attn->src[1]))
            return 0;
        // Both projections, weights, positions and V must survive elimination of the intermediate nodes.
        for (auto* src : {nodes[0]->src[0], nodes[1]->src[1], nodes[3]->src[1], key[0]->src[0], key[1]->src[1], attn->src[2]})
            if (std::find(nodes, nodes + nq + nk, src) != nodes + nq + nk)
                return 0;
        return nq + nk + 1;
    }

    static bool sage_query_chain(ggml_cgraph* graph, int first, const ggml_tensor* query) {
        const auto* rope = ggml_graph_node(graph, first + 2);
        return ggml_graph_node(graph, first + 3) == query && query->op == GGML_OP_VIEW && query->src[0] == rope && query->type == GGML_TYPE_F32 &&
               !query->view_offs && ggml_is_contiguous(query) && ggml_are_same_shape(query, rope) &&
               rope_fusion_supports(ggml_graph_node(graph, first), ggml_graph_node(graph, first + 1), rope) &&
               !rope_interleaved(rope) && ggml_graph_node(graph, first)->src[0]->ne[3] == 1;
    }

    static void sage_optimize(ggml_backend_dev_t device, ggml_cgraph* graph, void* user_data) {
        for (int i = 4; i < ggml_graph_n_nodes(graph); ++i) {
            const auto* attn = ggml_graph_node(graph, i);
            if (attn->op != GGML_OP_CUSTOM || !sage_fp8_supported(device, attn, user_data))
                continue;
            if (token_concat_view(attn->src[1]) && token_concat_view(attn->src[2])) {
                delay_key_concat(graph, i, attn);
                continue;
            }
            if (hidden_pair_candidate(attn)) {
                delay_hidden_pair(graph, i, attn);
                continue;
            }
            if (attn->ne[0] != 128)
                continue;
            int before        = i;
            bool vector_query = false;
            for (int input = 0; input < 2; ++input) {
                for (int j = before - 1; j >= 3 && j >= i - 48; --j) {
                    if (ggml_graph_node(graph, j) != attn->src[input])
                        continue;
                    // The shared position reshape may occur on its first use between
                    // the affine RMSNorm and RoPE. Keep the two data ops adjacent.
                    if (input == 0 && j >= 4 && ggml_graph_node(graph, j - 2)->op == GGML_OP_RESHAPE &&
                        ggml_graph_node(graph, j - 2)->ne[2] == 48 &&
                        ggml_graph_node(graph, j - 1)->src[1] == ggml_graph_node(graph, j - 2) &&
                        rope_fusion_supports(ggml_graph_node(graph, j - 4), ggml_graph_node(graph, j - 3), ggml_graph_node(graph, j - 1)) &&
                        !rope_interleaved(ggml_graph_node(graph, j - 1)))
                        vector_query = ggml_ext_graph_delay(graph, j - 4, 2, j - 1);
                    if (sage_query_chain(graph, j - 3, attn->src[input]) &&
                        (input == 0 || ggml_graph_node(graph, j - 1)->src[1]->ne[2] == 48)) {
                        if (j + 1 == before || ggml_ext_graph_delay(graph, j - 3, 4, before))
                            before -= 4;
                    }
                    break;
                }
                if (before == i)
                    break;
            }
            // Q first identifies the native vector reduction used before moving the reshape.
            if (vector_query && before == i - 8)
                ggml_ext_graph_delay(graph, before, 4, i);
        }
    }

    static int sage_query_match(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void* user_data) {
        auto* g = const_cast<ggml_cgraph*>(graph);
        if (first + 4 >= ggml_graph_n_nodes(g))
            return 0;
        // Fusion only materializes quantized Q (and optionally K). Inputs still
        // read in their original format cannot come from the eliminated chains.
        auto* nodes = ggml_graph_nodes(g) + first;
        if (const int count = hidden_pair_match(device, nodes, ggml_graph_n_nodes(g) - first, user_data))
            return count;
        auto eliminated = [nodes](const ggml_tensor* input, int count) {
            return std::find(nodes, nodes + count, input) != nodes + count;
        };
        if (first + 8 < ggml_graph_n_nodes(g)) {
            const auto* both = nodes[8];
            if (both->op == GGML_OP_CUSTOM && sage_query_supported(device, both, user_data)) {
                const int query = nodes[3] == both->src[0] ? first : first + 4;
                const int key   = query == first ? first + 4 : first;
                if (sage_query_chain(g, key, both->src[1]) && ggml_graph_node(g, key + 2)->src[1]->ne[2] == 48 &&
                    sage_query_chain(g, query, both->src[0]) && !eliminated(both->src[2], 8) &&
                    !eliminated(nodes[4]->src[0], 4) && !eliminated(nodes[5]->src[1], 4) && !eliminated(nodes[6]->src[1], 4))
                    return 9;
            }
        }
        const auto* attn = nodes[4];
        if (!sage_query_supported(device, attn, user_data) || !sage_query_chain(g, first, attn->src[0]))
            return 0;
        return eliminated(attn->src[1], 4) || eliminated(attn->src[2], 4) ? 0 : 5;
    }

    static ggml_status sage_prepare(ggml_backend_t, ggml_tensor* const* nodes, int count, void**, size_t* workspace, void* user_data) {
        SDSageAttentionParams params;
        if (!sd_ggml_sage_attn_describe(nodes[count - 1], &params))
            return GGML_STATUS_FAILED;
        const auto kernel = sage_kernel(sage_mode(*static_cast<const SageDevice*>(user_data), params.mode));
        *workspace        = sage::Workspace(sage_problem(nodes[count - 1], params), kernel).size;
        return GGML_STATUS_SUCCESS;
    }

    static void sage_destroy(void*, void*) {}

    static ggml_status sage_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int count, void*, void* user_data) {
        ggml_ext_gpu_context context;
        if (!cuda_context(execution->backend, &context))
            return GGML_STATUS_FAILED;
        SDSageAttentionParams params;
        if (!sd_ggml_sage_attn_describe(nodes[count - 1], &params))
            return GGML_STATUS_FAILED;
        const auto& device = *static_cast<const SageDevice*>(user_data);
        const auto mode    = sage_mode(device, params.mode);
        const auto kernel  = sage_kernel(mode);
        auto* data         = static_cast<char*>(ggml_backend_buffer_get_base(execution->workspace));
        auto stream        = static_cast<cudaStream_t>(context.stream);
        const bool rotate  = kernel == sage::Kernel::Int8 && sage::int8_attention_rotation;
        auto problem       = sage_problem(nodes[count - 1], params);
        if (nodes[0]->op == GGML_OP_CONCAT) {
            problem.k         = split_input(nodes[0]);
            problem.v         = split_input(nodes[2]);
            problem.kv_groups = sage::fp8_kv_groups(problem, device.l2_bytes, device.sm_count);
        } else if (count >= hidden_pair_min) {
            const sage::Workspace work(problem, kernel);
            const sage::Buffers buffers(data, work);
            if (sage_hidden_qk_launch(stream, nodes, nodes + hidden_chain_size(nodes, count), buffers.q, buffers.q_scale, problem.out) != cudaSuccess)
                return GGML_STATUS_FAILED;
            problem.query_quantized = true;
            problem.k.data          = problem.out;
        } else if (count == 5 || count == 9) {
            const sage::Workspace work(problem, kernel);
            const sage::Buffers buffers(data, work);
            const bool vector_query = count == 9 && nodes[3] == nodes[8]->src[0];
            if (sage_query_rope_launch(stream, nodes + (vector_query ? 0 : count - 5), buffers.q, buffers.q_scale, vector_query) != cudaSuccess)
                return GGML_STATUS_FAILED;
            problem.query_quantized = true;
            if (count == 9) {
                if (sage_key_rope_launch(stream, nodes + (vector_query ? 4 : 0), buffers.k, buffers.k_scale, buffers.k_mean,
                                         reinterpret_cast<float*>(data + work.stats), sage::Workspace::stat_chunks(problem)) != cudaSuccess)
                    return GGML_STATUS_FAILED;
                problem.key_quantized = true;
                problem.kv_groups     = sage::fp8_kv_groups(problem, device.l2_bytes, device.sm_count);
            }
        }
        if (!sage::launch(stream, problem, kernel, rotate, data))
            return GGML_STATUS_FAILED;
        return cudaGetLastError() == cudaSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    static bool mask_class_supports(ggml_backend_dev_t, const ggml_tensor* op, void*) {
        SDSageMaskClassParams params;
        return sd_ggml_sage_mask_class_describe(op, &params) && ggml_nelements(op->src[0]) <= INT_MAX &&
               op->ne[0] <= INT_MAX && op->ne[1] <= 65535 && op->ne[2] <= 65535;
    }

    static ggml_status mask_class_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void*) {
        ggml_ext_gpu_context context;
        if (!cuda_context(execution->backend, &context))
            return GGML_STATUS_FAILED;
        SDSageMaskClassParams params;
        const ggml_tensor* node = nodes[0];
        if (!sd_ggml_sage_mask_class_describe(node, &params))
            return GGML_STATUS_FAILED;
        const ggml_tensor* mask = node->src[0];
        sage::classify_mask(static_cast<cudaStream_t>(context.stream), static_cast<const half*>(mask->data), static_cast<uint8_t*>(node->data),
                            int(mask->ne[0]), int(mask->ne[1]), int(mask->ne[2]), params.block_rows);
        return cudaGetLastError() == cudaSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    void register_sage_attention(ggml_backend_dev_t device) {
        const auto info = cuda_device_info(device);
        if (info.device < 0)
            return;
        int previous;
        cudaDeviceProp properties;
        cudaFuncAttributes attributes;
        if (cudaGetDeviceProperties(&properties, info.device) != cudaSuccess || cudaGetDevice(&previous) != cudaSuccess ||
            cudaSetDevice(info.device) != cudaSuccess)
            return;
        const auto error = cudaFuncGetAttributes(&attributes, sage::sage_output);
        bool fp4         = false;
#if __CUDACC_VER_MAJOR__ * 1000 + __CUDACC_VER_MINOR__ * 10 >= 12080
        // A generic SM120 image has the same binaryVersion as SM120a but lacks NVFP4 MMA.
        if (error == cudaSuccess && properties.major == 12) {
            if (cudaMemcpyFromSymbol(&fp4, sage::fp4_compiled, sizeof(fp4)) != cudaSuccess)
                fp4 = false;
        }
#endif
        if (cudaSetDevice(previous) != cudaSuccess || error != cudaSuccess)
            return;
        // PTX compiled for an older target retains that target's instruction guards after JIT.
        static std::map<int, SageDevice> devices;
        auto& data                = devices[info.device];
        data                      = {properties.major * 10 + properties.minor, std::min(attributes.binaryVersion, attributes.ptxVersion), fp4, properties.l2CacheSize, properties.multiProcessorCount};
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.sage_attn.cuda.v3";
        desc.op                   = GGML_OP_CUSTOM;
        desc.custom_op            = sd_ggml_sage_attn_op();
        desc.priority             = 100;
        desc.supports             = sage_supports;
        desc.prepare              = sage_prepare;
        desc.destroy              = sage_destroy;
        desc.execute              = sage_execute;
        desc.user_data            = &data;
        const char* disabled      = std::getenv("GGML_CUDA_DISABLE_FUSION");
        if (!disabled || !std::atoi(disabled))
            desc.optimize = sage_optimize;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        if (desc.optimize) {
            desc.name      = "sd.rms_rope_sage_attn.cuda.v1";
            desc.op        = GGML_OP_RMS_NORM;
            desc.custom_op = nullptr;
            desc.priority  = 300;
            desc.supports  = nullptr;
            desc.optimize  = nullptr;
            desc.match     = sage_query_match;
            GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
            desc.name  = "sd.concat_sage_attn.cuda.v1";
            desc.op    = GGML_OP_CONCAT;
            desc.match = concat_match;
            GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        }

        ggml_ext_kernel_desc classes = {};
        classes.abi_version          = GGML_EXT_ABI_VERSION;
        classes.name                 = "sd.sage_mask_class.cuda.v1";
        classes.op                   = GGML_OP_CUSTOM;
        classes.custom_op            = sd_ggml_sage_mask_class_op();
        classes.priority             = 100;
        classes.supports             = mask_class_supports;
        classes.execute              = mask_class_execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &classes, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }

}
#else
namespace sd_cuda {
    void register_sage_attention(ggml_backend_dev_t) {}
}
#endif
