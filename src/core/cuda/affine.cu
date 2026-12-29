#include <climits>
#include <cstdlib>
#include <cstring>
#include "ggml-ext.h"
#include "runtime.h"
#include "core/ggml_extensions.h"

namespace SD_CUDA_NAMESPACE {
    namespace sd_affine_cuda {
        static bool disabled() {
            static const bool value = [] { const char* v = std::getenv("GGML_CUDA_DISABLE_FUSION"); return v && std::atoi(v) != 0; }();
            return value;
        }
        static bool aligned(const ggml_tensor* tensor, size_t alignment) {
            size_t offset = 0;
            while (!tensor->data && tensor->view_src) {
                offset += tensor->view_offs;
                tensor = tensor->view_src;
            }
            return (reinterpret_cast<uintptr_t>(tensor->data) + offset) % alignment == 0;
        }
        static float param(const ggml_tensor* tensor, int index) {
            float value;
            std::memcpy(&value, tensor->op_params + index, sizeof(value));
            return value;
        }
        static bool contiguous_f32(const ggml_tensor* tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && aligned(tensor, 16);
        }
        static bool bounded(const ggml_tensor* tensor) {
            return ggml_nelements(tensor) > 0 && ggml_nelements(tensor) <= int64_t(INT_MAX) * 1024;
        }
        static bool cast_supports(ggml_backend_dev_t, const ggml_tensor* node, void*) {
            const auto* src = node->src[0];
            return node->src[1] == node && !node->view_src && node->type == GGML_TYPE_F16 && ggml_is_contiguous(node) &&
                   src && src->type == GGML_TYPE_F32 && ggml_are_same_shape(src, node) && !ggml_is_contiguous(src) && src->ne[0] % 4 == 0 && src->nb[0] == sizeof(float) &&
                   (src->nb[1] | src->nb[2] | src->nb[3]) % 16 == 0 && aligned(src, 16) && aligned(node, 4) && bounded(node);
        }
        static int match(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void*) {
            auto* g = const_cast<ggml_cgraph*>(graph);
            if (disabled() || first + 1 >= ggml_graph_n_nodes(g))
                return 0;
            const auto* node = ggml_graph_node(g, first);
            const auto* next = ggml_graph_node(g, first + 1);
            if (node->op == GGML_OP_MUL || node->op == GGML_OP_ADD) {
                if (next->op != GGML_OP_ADD || (next->src[0] != node && next->src[1] != node))
                    return 0;
                const auto* x        = node->src[0];
                const auto* gate     = node->src[1];
                const auto* residual = next->src[0] == node ? next->src[1] : next->src[0];
                return residual != node && contiguous_f32(x) && contiguous_f32(gate) && contiguous_f32(residual) && contiguous_f32(next) &&
                               node->type == GGML_TYPE_F32 && ggml_are_same_shape(node, next) && ggml_are_same_shape(x, next) &&
                               ggml_are_same_shape(residual, next) && gate->ne[0] == x->ne[0] && ggml_nelements(gate) == x->ne[0] &&
                               x->ne[0] % 4 == 0 && bounded(next)
                           ? 2
                           : 0;
            }
            if (node->op == GGML_OP_CONCAT) {
                const bool permuted = next->op == GGML_OP_PERMUTE;
                const int count     = permuted ? 3 : 2;
                if (first + count > ggml_graph_n_nodes(g) || node->type != GGML_TYPE_F32 || node->ne[0] % 4 ||
                    node->op_params[0] != (permuted ? 2 : 1) || !ggml_is_contiguous(node) ||
                    !contiguous_f32(node->src[0]) || !contiguous_f32(node->src[1]))
                    return 0;
                if (permuted && (next->src[0] != node || next->ne[0] != node->ne[0] || next->ne[1] != node->ne[2] ||
                                 next->ne[2] != node->ne[1] || next->ne[3] != node->ne[3] || next->nb[0] != node->nb[0] ||
                                 next->nb[1] != node->nb[2] || next->nb[2] != node->nb[1] || next->nb[3] != node->nb[3]))
                    return 0;
                const auto* dst = ggml_graph_node(g, first + count - 1);
                return dst->op == GGML_OP_CPY && dst->src[0] == (permuted ? next : node) && dst->type == GGML_TYPE_F16 &&
                               ggml_is_contiguous(dst) && ggml_are_same_shape(dst, dst->src[0]) && aligned(dst, 4) && bounded(dst)
                           ? count
                           : 0;
            }
            if (node->op == GGML_OP_CONT && first + 3 < ggml_graph_n_nodes(g)) {
                const auto* src     = node->src[0];
                const auto* permute = ggml_graph_node(g, first + 2);
                const auto* dst     = ggml_graph_node(g, first + 3);
                return ggml_are_same_shape(src, node) && src->type == GGML_TYPE_F32 && src->nb[0] == 4 && src->ne[0] % 4 == 0 &&
                               aligned(src, 16) && (src->nb[1] | src->nb[2] | src->nb[3]) % 16 == 0 &&
                               next->op == GGML_OP_SCALE && next->src[0] == node && next->type == GGML_TYPE_F32 && param(next, 1) == 0.f &&
                               permute->op == GGML_OP_PERMUTE && permute->src[0] == next && permute->op_params[0] == 0 &&
                               permute->op_params[1] == 2 && permute->op_params[2] == 1 && permute->op_params[3] == 3 &&
                               dst->op == GGML_OP_CPY && dst->src[0] == permute && dst->type == GGML_TYPE_F16 &&
                               ggml_are_same_shape(dst, permute) && ggml_is_contiguous(dst) && aligned(dst, 4) && bounded(dst)
                           ? 4
                           : 0;
            }
            return 0;
        }
        template <ggml_op Op>
        static __global__ void affine_residual(const float4* x, const float4* gate, const float4* residual, float4* dst, int64_t n4, int64_t count4) {
            const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count4)
                return;
            const float4 a = x[i], g = gate[i % n4], r = residual[i];
            // Preserve the two FP32 rounding points even with fast math enabled.
            const auto apply = [](float v, float p, float skip) {
                return __fadd_rn(Op == GGML_OP_MUL ? __fmul_rn(v, p) : __fadd_rn(v, p), skip);
            };
            dst[i] = make_float4(apply(a.x, g.x, r.x), apply(a.y, g.y, r.y), apply(a.z, g.z, r.z), apply(a.w, g.w, r.w));
        }
        template <bool Permuted>
        static __global__ void concat_cast(const float4* prefix, const float4* current, half2* dst, int64_t columns4, int64_t prefix_tokens, int64_t tokens, int64_t heads, int64_t count4) {
            const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count4)
                return;
            const int64_t col = i % columns4, row = i / columns4;
            int64_t token = row % tokens, head = row / tokens % heads;
            const int64_t batch = row / (tokens * heads);
            int64_t out         = i;
#if defined(SD_CUDA_VENDOR_HIP)
            // Keep adjacent waves on consecutive input heads when transposing V.
            if constexpr (Permuted) {
                token = row / heads % tokens;
                head  = row % heads;
                out   = ((batch * heads + head) * tokens + token) * columns4 + col;
            }
#endif
            const bool from_prefix   = token < prefix_tokens;
            const int64_t src_tokens = from_prefix ? prefix_tokens : tokens - prefix_tokens;
            const int64_t src_token  = from_prefix ? token : token - prefix_tokens;
            const int64_t src_row    = Permuted ? (batch * src_tokens + src_token) * heads + head
                                                : (batch * heads + head) * src_tokens + src_token;
            const float4 value       = (from_prefix ? prefix : current)[src_row * columns4 + col];
            dst[2 * out]             = __floats2half2_rn(value.x, value.y);
            dst[2 * out + 1]         = __floats2half2_rn(value.z, value.w);
        }
        template <bool Scaled>
        static __global__ void cast_strided(const float* src, half2* dst, int64_t dim, int64_t ne1, int64_t ne2, int64_t count, int64_t stride1, int64_t stride2, int64_t stride3, float scale) {
            const int64_t index = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
            if (index >= count)
                return;
            const int64_t col = index % dim, row = index / dim;
            int64_t i1 = row % ne1, i2 = row / ne1 % ne2, i3 = row / (ne1 * ne2);
            int64_t output = index;
#if defined(SD_CUDA_VENDOR_HIP)
            // Traverse the input in head order to keep consecutive waves on nearby pages.
            if constexpr (Scaled) {
                i1     = row / ne2 % ne1;
                i2     = row % ne2;
                output = ((i3 * ne2 + i2) * ne1 + i1) * dim + col;
            }
#endif
            float4 value = *reinterpret_cast<const float4*>(src + col + i1 * stride1 + i2 * stride2 + i3 * stride3);
            if constexpr (Scaled) {
                value = make_float4(__fmul_rn(value.x, scale), __fmul_rn(value.y, scale), __fmul_rn(value.z, scale), __fmul_rn(value.w, scale));
            }
            dst[output / 2]     = __floats2half2_rn(value.x, value.y);
            dst[output / 2 + 1] = __floats2half2_rn(value.z, value.w);
        }
        static bool gather_cast_supports(ggml_backend_dev_t, const ggml_tensor* dst, void*) {
            for (int i = 0; i < (dst->src[2] ? 4 : 2); i += 2)
                if (!contiguous_f32(dst->src[i]) || !aligned(dst->src[i + 1], sizeof(int32_t)))
                    return false;
            return dst->ne[0] % 4 == 0 && ggml_nelements(dst) <= INT_MAX && aligned(dst, sizeof(half2));
        }

        static __global__ void gather_cast(const float4* a, const int32_t* ia, const float4* b, const int32_t* ib,
                                           half2* dst, int columns, int tokens, int prefix) {
            const int row   = blockIdx.x;
            const int batch = row / tokens;
            const int token = row % tokens;
            const bool left = token < prefix;
            const int index = left ? ia[batch * prefix + token] : ib[batch * (tokens - prefix) + token - prefix];
            const auto* src = (left ? a : b) + int64_t(index) * columns;
            for (int col = threadIdx.x; col < columns; col += blockDim.x) {
                const float4 v = src[col];
                const int i    = 2 * (row * columns + col);
                dst[i]         = __floats2half2_rn(v.x, v.y);
                dst[i + 1]     = __floats2half2_rn(v.z, v.w);
            }
        }

        static ggml_status gather_cast_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void*) {
            ggml_ext_gpu_context context;
            if (!cuda_context(execution->backend, &context))
                return GGML_STATUS_FAILED;
            const auto* dst = nodes[0];
            auto rows       = [&](int i) { return dst->src[i] ? static_cast<const float4*>(dst->src[i]->data) : nullptr; };
            auto ids        = [&](int i) { return dst->src[i] ? static_cast<const int32_t*>(dst->src[i]->data) : nullptr; };
            constexpr int pack_threads = 256;
            gather_cast<<<unsigned(ggml_nrows(dst)), pack_threads, 0, static_cast<CUDAStream>(context.stream)>>>(
                rows(0), ids(1), rows(2), ids(3), static_cast<half2*>(dst->data), int(dst->ne[0] / 4), int(dst->ne[1]), int(dst->src[1]->ne[0]));
            return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        static bool overlaps(const ggml_tensor* a, const ggml_tensor* b) {
            const auto x = reinterpret_cast<uintptr_t>(a->data), y = reinterpret_cast<uintptr_t>(b->data);
            return x <= y ? y - x < ggml_nbytes(a) : x - y < ggml_nbytes(b);
        }
        static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int count, void**, size_t* workspace, void*) {
            *workspace = ggml_nbytes(nodes[count - 1]);
            return GGML_STATUS_SUCCESS;
        }
        static void destroy(void*, void*) {}
        static ggml_status execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int count, void*, void*) {
            ggml_ext_gpu_context context;
            if (!cuda_context(execution->backend, &context))
                return GGML_STATUS_FAILED;
            auto stream          = static_cast<CUDAStream>(context.stream);
            const auto* node     = nodes[0];
            const auto* a        = node->src[0];
            const auto* b        = node->op == GGML_OP_CONT || node->op == GGML_OP_CPY ? nullptr : node->src[1];
            auto* dst            = nodes[count - 1];
            const auto* residual = node->op == GGML_OP_MUL || node->op == GGML_OP_ADD ? (dst->src[0] == node ? dst->src[1] : dst->src[0]) : nullptr;
            const bool gate      = residual != nullptr;
            const bool alias     = (overlaps(dst, a) && !(gate && dst->data == a->data)) || (b && overlaps(dst, b)) ||
                                   (residual && overlaps(dst, residual) && dst->data != residual->data);
            if (alias && !execution->workspace && !execution->scratch)
                return GGML_STATUS_FAILED;
            void* output = dst->data;
            if (alias)
                output = execution->scratch ? execution->scratch->data : ggml_backend_buffer_get_base(execution->workspace);
            const int64_t count4  = ggml_nelements(dst) / 4;
            const unsigned blocks = unsigned((count4 + 255) / 256);
            if (gate) {
                auto kernel = node->op == GGML_OP_MUL ? affine_residual<GGML_OP_MUL> : affine_residual<GGML_OP_ADD>;
                kernel<<<blocks, 256, 0, stream>>>(static_cast<const float4*>(a->data), static_cast<const float4*>(b->data),
                                                   static_cast<const float4*>(residual->data), static_cast<float4*>(output), a->ne[0] / 4, count4);
            } else if (node->op == GGML_OP_CONCAT) {
                const bool permuted = count == 3;
                auto kernel         = permuted ? concat_cast<true> : concat_cast<false>;
                kernel<<<blocks, 256, 0, stream>>>(static_cast<const float4*>(a->data), static_cast<const float4*>(b->data),
                                                   static_cast<half2*>(output), node->ne[0] / 4, a->ne[permuted ? 2 : 1], node->ne[permuted ? 2 : 1],
                                                   node->ne[permuted ? 1 : 2], count4);
            } else if (node->op == GGML_OP_CONT) {
                cast_strided<true><<<blocks, 256, 0, stream>>>(static_cast<const float*>(a->data), static_cast<half2*>(output),
                                                               a->ne[0], a->ne[2], a->ne[1], ggml_nelements(dst), a->nb[2] / 4, a->nb[1] / 4, a->nb[3] / 4, param(nodes[1], 0));
            } else {
                cast_strided<false><<<blocks, 256, 0, stream>>>(static_cast<const float*>(a->data), static_cast<half2*>(output),
                                                                a->ne[0], a->ne[1], a->ne[2], ggml_nelements(dst), a->nb[1] / 4, a->nb[2] / 4, a->nb[3] / 4, 1.f);
            }
            auto error = cuda_last_error();
            if (error == cuda_success && alias)
                error = cuda_copy_async(dst->data, output, ggml_nbytes(dst), stream);
            return error == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
    }

    void register_affine(ggml_backend_dev_t device) {
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.priority             = 200;
        desc.match                = sd_affine_cuda::match;
        desc.prepare              = sd_affine_cuda::prepare;
        desc.destroy              = sd_affine_cuda::destroy;
        desc.execute              = sd_affine_cuda::execute;
        desc.name                 = "sd.gated_residual." SD_CUDA_NAME ".v1";
        desc.op                   = GGML_OP_MUL;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
#if !defined(SD_CUDA_VENDOR_MUSA)
        desc.name = "sd.bias_residual." SD_CUDA_NAME ".v1";
        desc.op   = GGML_OP_ADD;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE | GGML_EXT_KERNEL_GRAPH_SCRATCH));
#endif
        desc.name = "sd.concat_cast." SD_CUDA_NAME ".v1";
        desc.op   = GGML_OP_CONCAT;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        desc.name = "sd.cont_scale_permute_cast." SD_CUDA_NAME ".v1";
        desc.op   = GGML_OP_CONT;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        desc.name      = "sd.cast_strided_f32_f16." SD_CUDA_NAME ".v1";
        desc.op        = GGML_OP_CPY;
        desc.match     = nullptr;
        desc.supports  = sd_affine_cuda::cast_supports;
        desc.preferred = sd_affine_cuda::cast_supports;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));

#if !defined(SD_CUDA_VENDOR_MUSA)
        if (sd_affine_cuda::disabled())
            return;
#if defined(SD_CUDA_VENDOR_HIP)
        if (std::getenv("SD_HIP_DISABLE_WMMA_ATTN"))
            return;
#endif
        ggml_ext_kernel_desc gather = {};
        gather.abi_version          = GGML_EXT_ABI_VERSION;
        gather.name                 = "sd.gather_cast." SD_CUDA_NAME ".v1";
        gather.op                   = GGML_OP_CUSTOM;
        gather.custom_op            = sd_ggml_gather_cast_op();
        gather.supports             = sd_affine_cuda::gather_cast_supports;
        gather.execute              = sd_affine_cuda::gather_cast_execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &gather, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
#endif
    }

}
