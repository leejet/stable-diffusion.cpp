#define SD_CUDA_VENDOR_HIP 1
#include "core/ggml_extensions.h"
#include "rope.h"
#include "runtime.h"
#include "sage_concat.h"
#include "sageattention/hip/rotary.cuh"

#include <climits>
#include <cstdlib>
#include <cstring>

namespace sd_hip {
    // Query the selected device image once, outside graph capture. Architecture
    // alone does not tell us which WMMA builtins the compiler provided.
    static __device__ __constant__ int sage_version =
#if defined(SD_HIP_SAGE_FP8)
        2;
#elif defined(SD_HIP_SAGE_RDNA3) || defined(SD_HIP_SAGE_RDNA4)
        1;
#else
        0;
#endif

    struct SageConfig {
        bool fp8;
        bool wave64;
    };

    static sage::Kernel sage_kernel(ggml_sage_attn_mode mode, void* data) {
        if (mode == GGML_SAGE_ATTN_INT8)
            return sage::Kernel::INT8;
        if (mode == GGML_SAGE_ATTN_2 || (mode == GGML_SAGE_ATTN_AUTO && static_cast<const SageConfig*>(data)->fp8))
            return sage::Kernel::FP8;
        return sage::Kernel::FP16;
    }

    static sage::Problem sage_problem(const ggml_tensor* dst, const SDSageAttentionParams& params) {
        const auto* q = dst->src[0];
        const auto* k = dst->src[1];
        auto input    = [](const ggml_tensor* t) {
            return sage::Input{t->data, t->nb[1] / t->nb[0], t->nb[2] / t->nb[0], t->nb[3] / t->nb[0], t->type == GGML_TYPE_F16};
        };
        return {input(q), input(k), input(dst->src[2]), static_cast<float*>(dst->data),
                int(q->ne[0]), int(q->ne[1]), int(k->ne[1]), int(q->ne[2]), int(k->ne[2]), int(q->ne[3]),
                params.scale, params.v_scale};
    }

    static bool sage_supports(ggml_backend_dev_t, const ggml_tensor* op, void* data) {
        SDSageAttentionParams params;
        if (!sd_ggml_sage_attn_describe(op, &params) || op->src[3])
            return false;
        switch (params.mode) {
            case GGML_SAGE_ATTN_2:
                if (!static_cast<const SageConfig*>(data)->fp8)
                    return false;
                break;
            case GGML_SAGE_ATTN_AUTO:
            case GGML_SAGE_ATTN_1:
            case GGML_SAGE_ATTN_INT8:
                break;
            default:
                return false;
        }
        const auto* q   = op->src[0];
        const auto* k   = op->src[1];
        const int64_t d = sage::head_width(q->ne[0]);
        return q->ne[0] <= sage::large_dim && q->ne[2] * q->ne[3] <= max_grid_yz &&
               q->ne[1] <= INT_MAX && k->ne[1] <= INT_MAX &&
               sage::padded_queries(q->ne[1]) * d * q->ne[2] * q->ne[3] <= INT_MAX &&
               sage::padded_keys(k->ne[1]) * d * k->ne[2] * k->ne[3] <= INT_MAX;
    }

    static bool rotary_candidate(const ggml_tensor* dst, void* data, bool key_only = false) {
        SDSageAttentionParams params;
        if (dst->op != GGML_OP_CUSTOM || !sd_ggml_sage_attn_describe(dst, &params) || !sage_supports(nullptr, dst, data))
            return false;
        const auto mode = sage_kernel(params.mode, data);
        const auto p    = sage_problem(dst, params);
        if (mode == sage::Kernel::FP8) {
            if (key_only || p.lq < 512 || p.lq > 16384 || p.lk > 16384 || !sage::use_fp8_packing<128>(p, (p.lk + 63) / 64 * 64))
                return false;
        } else if (p.dim != sage::rotary_dim || sage::padded_queries(p.lq) / sage::rotary_rows > max_grid_yz || sage::padded_keys(p.lk) / sage::rotary_rows > max_grid_yz) {
            return false;
        }
        for (int i = 0; i < 2; ++i) {
            const auto* view = dst->src[i];
            const auto* rope = view->src[0];
            if (view->op != GGML_OP_VIEW || !rope || view->view_src != rope || view->view_offs || !ggml_is_contiguous(view) ||
                ggml_ext_op_get(rope) != sd_ggml_rope_op() || !sd_ggml_rope_describe(rope))
                return false;
            const auto* mul = rope->src[0];
            int32_t interleaved;
            std::memcpy(&interleaved, ggml_ext_op_attributes(rope), sizeof(interleaved));
            if (interleaved || mul->op != GGML_OP_MUL || !mul->src[0] || !rope_fusion_supports(mul->src[0], mul, rope) ||
                mul->ne[0] != sage::rotary_dim || mul->ne[1] != view->ne[2] || mul->ne[2] != view->ne[1] || mul->ne[3] != view->ne[3])
                return false;
        }
        return true;
    }

    static bool concat_candidate(const ggml_tensor* dst, void* data) {
        SDSageAttentionParams params;
        if (dst->op != GGML_OP_CUSTOM || !sd_ggml_sage_attn_describe(dst, &params) ||
            sage_kernel(params.mode, data) != sage::Kernel::FP8 || !sage_supports(nullptr, dst, data))
            return false;
        const auto p = sage_problem(dst, params);
        const int nk = sage::padded_keys(p.lk);
        return sage::use_fp8_packing<sage::large_dim>(p, nk) || sage::use_fp8_packing<sage::small_dim>(p, nk);
    }

    static int concat_match(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void* data) {
        auto* g = const_cast<ggml_cgraph*>(graph);
        if (first + 4 >= ggml_graph_n_nodes(g))
            return 0;
        auto** nodes = ggml_graph_nodes(g) + first;
        return concat_candidate(nodes[4], data) && concat_inputs_match(nodes) ? 5 : 0;
    }

    static sage::Prefix split_input(sage::Input& input, const ggml_tensor* join) {
        const int axis     = join->op_params[0];
        const auto* prefix = join->src[0];
        const auto* tail   = join->src[1];
        const size_t token = axis == 1 ? tail->ne[0] : tail->ne[0] * tail->ne[1];
        input              = {tail->data, token, tail->nb[3 - axis] / sizeof(float), tail->nb[3] / sizeof(float), false};
        return {static_cast<const float*>(prefix->data), prefix->nb[3 - axis] / sizeof(float), int(prefix->ne[axis])};
    }

    // Move the Q and K chains past independent input views. GGML still checks
    // aliases and external consumers before omitting intermediate allocations.
    static void sage_optimize(ggml_backend_dev_t, ggml_cgraph* graph, void* data) {
        for (int i = 4; i < ggml_graph_n_nodes(graph); ++i) {
            auto* dst = ggml_graph_node(graph, i);
            if (concat_candidate(dst, data) && token_concat_view(dst->src[1]) && token_concat_view(dst->src[2])) {
                delay_key_concat(graph, i, dst);
                continue;
            }
            if (i < 8 || !rotary_candidate(dst, data))
                continue;
            int before = i;
            for (int side = 1; side >= 0; --side) {
                auto* view = dst->src[side];
                auto* rope = view->src[0];
                int j      = before - 1;
                while (j >= 3 && j >= before - 16 && ggml_graph_node(graph, j) != view)
                    --j;
                if (j < 3 || ggml_graph_node(graph, j) != view || ggml_graph_node(graph, j - 1) != rope)
                    break;
                auto* mul = rope->src[0];
                // Only fuse complete RMSNorm/Mul/RoPE chains. An intervening PE
                // reshape can leave RMSNorm on a different reduction path.
                if (ggml_graph_node(graph, j - 2) != mul || ggml_graph_node(graph, j - 3) != mul->src[0] ||
                    (j + 1 < before && !ggml_ext_graph_delay(graph, j - 3, 4, before)))
                    break;
                before -= 4;
            }
        }
    }

    static int rotary_match(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void* data) {
        auto* g    = const_cast<ggml_cgraph*>(graph);
        auto chain = [&](int start, const ggml_tensor* node) {
            for (int j = 3; j >= 0; --j) {
                if (ggml_graph_node(g, start + j) != node)
                    return false;
                node = node->src[0];
            }
            return true;
        };
        if (first + 8 < ggml_graph_n_nodes(g)) {
            const auto* dst = ggml_graph_node(g, first + 8);
            if (rotary_candidate(dst, data) && chain(first, dst->src[0]) && chain(first + 4, dst->src[1]))
                return 9;
        }
        // A position reshape can interrupt Q while K still has a complete chain.
        if (first + 4 < ggml_graph_n_nodes(g)) {
            const auto* dst = ggml_graph_node(g, first + 4);
            if (rotary_candidate(dst, data, true) && chain(first, dst->src[1]))
                return 5;
        }
        return 0;
    }

    static sage::RotaryInput rotary_input(ggml_tensor* const* nodes) {
        const auto* x  = nodes[0]->src[0];
        const auto* pe = nodes[2]->src[1];
        float eps;
        std::memcpy(&eps, nodes[0]->op_params, sizeof(eps));
        return {{x->data, x->nb[2] / 4, x->nb[1] / 4, x->nb[3] / 4, false}, static_cast<const float*>(nodes[1]->src[1]->data), static_cast<const float*>(pe->data), eps, int(pe->ne[2])};
    }

    static ggml_status sage_prepare(ggml_backend_t, ggml_tensor* const* nodes, int count, void**, size_t* workspace, void* data) {
        SDSageAttentionParams params;
        if (!sd_ggml_sage_attn_describe(nodes[count - 1], &params))
            return GGML_STATUS_FAILED;
        *workspace = sage::Workspace(sage_problem(nodes[count - 1], params), sage_kernel(params.mode, data)).size;
        return GGML_STATUS_SUCCESS;
    }

    static void sage_destroy(void*, void*) {}

    static ggml_status sage_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int count, void*, void* data) {
        ggml_ext_gpu_context context;
        SDSageAttentionParams params;
        if (!execution->workspace || !cuda_context(execution->backend, &context) || !sd_ggml_sage_attn_describe(nodes[count - 1], &params))
            return GGML_STATUS_FAILED;
        const auto kernel = sage_kernel(params.mode, data);
        const bool wave64 = static_cast<const SageConfig*>(data)->wave64;
        auto p            = sage_problem(nodes[count - 1], params);
        const auto stream = static_cast<hipStream_t>(context.stream);
        sage::Workspace w(p, kernel, static_cast<char*>(ggml_backend_buffer_get_base(execution->workspace)));
        if (nodes[0]->op == GGML_OP_CONCAT) {
            const auto key   = split_input(p.k, nodes[0]);
            const auto value = split_input(p.v, nodes[2]);
            if (p.dim == sage::small_dim)
                sage::launch<sage::small_dim, sage::Kernel::FP8, true>(stream, p, w, false, key, value);
            else
                sage::launch<sage::large_dim, sage::Kernel::FP8, true>(stream, p, w, wave64, key, value);
        } else if (count == 9 || count == 5) {
            const auto q = count == 9 ? rotary_input(nodes) : sage::RotaryInput{};
            const auto k = rotary_input(nodes + count - 5);
            if (kernel == sage::Kernel::INT8)
                sage::launch_rotary<sage::Kernel::INT8>(stream, p, w, q, k);
            else if (kernel == sage::Kernel::FP16)
                sage::launch_rotary<sage::Kernel::FP16>(stream, p, w, q, k);
            else
                sage::launch_rotary<sage::Kernel::FP8>(stream, p, w, q, k, wave64);
        } else if (p.dim <= sage::small_dim)
            sage::launch<sage::small_dim>(stream, p, w, kernel, false);
        else
            sage::launch<sage::large_dim>(stream, p, w, kernel, wave64);
        return hipGetLastError() == hipSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    void register_sage_attention(ggml_backend_dev_t device) {
        const auto info = cuda_device_info(device);
        int previous;
        hipDeviceProp_t properties{};
        if (info.device < 0 || hipGetDeviceProperties(&properties, info.device) != hipSuccess || properties.warpSize != wave32::lanes ||
            hipGetDevice(&previous) != hipSuccess || hipSetDevice(info.device) != hipSuccess)
            return;
        int version       = 0;
        const auto status = hipMemcpyFromSymbol(&version, HIP_SYMBOL(sage_version), sizeof(version));
        const bool wave64 = status == hipSuccess && version == 2 && sage::fp8_wave64_supported();
        if (hipSetDevice(previous) != hipSuccess || status != hipSuccess || version < 1 || version > 2)
            return;
        static SageConfig basic{false, false}, fp8{true, false}, fp8_wave64{true, true};
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.sage_attn.hip.v3";
        desc.op                   = GGML_OP_CUSTOM;
        desc.custom_op            = sd_ggml_sage_attn_op();
        desc.priority             = 100;
        desc.supports             = sage_supports;
        desc.prepare              = sage_prepare;
        desc.execute              = sage_execute;
        desc.destroy              = sage_destroy;
        desc.user_data            = version == 1 ? &basic : wave64 ? &fp8_wave64
                                                                   : &fp8;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        const char* disabled = std::getenv("GGML_CUDA_DISABLE_FUSION");
        if (!disabled || std::atoi(disabled) == 0) {
            desc.name      = "sd.rms_rope_sage.hip.v2";
            desc.op        = GGML_OP_RMS_NORM;
            desc.custom_op = nullptr;
            desc.priority  = 300;
            desc.supports  = nullptr;
            desc.optimize  = sage_optimize;
            desc.match     = rotary_match;
            GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));

            desc.name     = "sd.concat_sage_attn.hip.v1";
            desc.op       = GGML_OP_CONCAT;
            desc.optimize = nullptr;
            desc.match    = concat_match;
            GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        }
    }
}
