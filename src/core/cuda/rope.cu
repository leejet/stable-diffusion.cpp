#include "core/cuda/rope.h"
#include "core/ggml_extensions.h"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace SD_CUDA_NAMESPACE {
    template <int Width = 32>
    static __device__ __forceinline__ float sd_warp_sum(float v) {
        for (int mask = Width / 2; mask > 0; mask >>= 1)
            v = __fadd_rn(v, cuda_shuffle_xor(v, mask, Width));
        return v;
    }

    static __device__ __forceinline__ float sum_squares(float4 v) {
        return v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }

    static __device__ __forceinline__ float2 rotate_pair(float a, float b, float c, float s) {
        return make_float2(__fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s)),
                           __fadd_rn(__fmul_rn(a, s), __fmul_rn(b, c)));
    }

    // With a 96-channel rotary span the partner is 48 columns away, in the
    // opposite half of the warp. The final 32 channels pass through unchanged.
    static __device__ __forceinline__ void rotate_96(float* v, const float* pe, int lane) {
        const bool low        = lane < 16;
        const float partner[] = {cuda_shuffle_xor(low ? v[2] : v[1], 16),
                                 cuda_shuffle_xor(low ? v[0] : v[2], 16),
                                 cuda_shuffle_xor(low ? v[1] : v[0], 16)};
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int col  = j * 32 + lane;
            const float* m = pe + 4 * (col < 48 ? col : col - 48);
            const float c  = __fmul_rn(v[j], m[0]);
            const float s  = __fmul_rn(partner[j], m[2]);
            v[j]           = col < 48 ? __fsub_rn(c, s) : __fadd_rn(s, c);
        }
    }

    // Native vector RMSNorm reduces a float4 per thread, then at most one warp of partial sums.
    constexpr int norm_warp        = 32;
    constexpr int norm_vector      = sizeof(float4) / sizeof(float);
    constexpr int norm_warp_width  = norm_warp * norm_vector;
    constexpr int norm_threads     = norm_warp * norm_warp;
    constexpr int norm_block_width = norm_threads * norm_vector;

    template <int D, bool interleaved, typename T, bool affine = true, bool hidden = false, bool vector_norm = false>
    static __global__ __launch_bounds__(hidden ? norm_threads : 128) void rms_norm_mul_rope_apply_fused(const float* x,
                                                                                                        const float* weight,
                                                                                                        const float* pe,
                                                                                                        T* dst,
                                                                                                        int64_t heads,
                                                                                                        int64_t tokens,
                                                                                                        int64_t rows,
                                                                                                        int64_t nb1,
                                                                                                        int64_t nb2,
                                                                                                        int64_t nb3,
                                                                                                        int rot_half,
                                                                                                        float eps,
                                                                                                        float output_scale,
                                                                                                        float* query_scales   = nullptr,
                                                                                                        bool shared_positions = false) {
        constexpr bool quantize_query = std::is_same<T, int8_t>::value;
        const int lane                = threadIdx.x;
        int64_t first                 = int64_t(blockIdx.x) * blockDim.y + threadIdx.y;
        int64_t end                   = first + 1;
        float scale                   = 1.0f;
        if constexpr (quantize_query) {
            // Sage's per-thread Q scale covers tokens g, g+8, g+16, g+24 in each tile.
            const int token = blockIdx.x / 8 * 32 + blockIdx.x % 8 + threadIdx.y * 8;
            first           = int64_t(token) * heads + blockIdx.y;
            end             = first + (token < tokens);
        } else if constexpr (hidden) {
            __shared__ float warp_sums[norm_warp];
            const int width = int(heads) * D;
            const int warps = width > norm_block_width ? norm_warp : width / norm_warp_width;
            const auto* row = reinterpret_cast<const float4*>(x + int64_t(blockIdx.x) * width);
            // Keep the native reduction tree when one physical warp handles several partial sums.
            for (int warp = threadIdx.y; warp < warps; warp += blockDim.y) {
                const int tid = warp * norm_warp + lane;
                float sum     = sum_squares(row[tid]);
                if (tid + norm_threads < width / norm_vector)
                    sum += sum_squares(row[tid + norm_threads]);
                sum = sd_warp_sum(sum);
                if (lane == 0)
                    warp_sums[warp] = sum;
            }
            __syncthreads();
            scale = rsqrtf(sd_warp_sum(lane < warps ? warp_sums[lane] : 0.f) / float(width) + eps);
            first = threadIdx.y;
            end   = heads;
        } else if (first >= rows) {
            return;
        }
        [[maybe_unused]] float query[D / 32] = {};
        for (int64_t row = first; row < end; row += hidden ? blockDim.y : 1) {
            const int64_t head      = hidden ? row : row % heads;
            const int64_t token     = hidden ? int64_t(blockIdx.x) : (row / heads) % tokens;
            const int64_t batch     = hidden ? 0 : row / (heads * tokens);
            const float* x_row      = x + head * nb1 + token * nb2 + batch * nb3;
            const float* weight_row = hidden ? weight + head * D : weight;
            const int64_t position  = hidden && !shared_positions ? token * heads + head : token;
            const int64_t out_row   = hidden && !shared_positions && std::is_same<T, float>::value
                                          ? position
                                          : (batch * heads + head) * tokens + token;
            [[maybe_unused]] T* out = dst + out_row * D;
            float v[D / 32];
            [[maybe_unused]] float sums[8] = {};
            if constexpr (vector_norm) {
                // Keep the same four-channel partial sums and warp reduction as native RMSNorm.
                float sum = 0.f;
                if (lane < D / 4) {
                    const auto values = reinterpret_cast<const float4*>(x_row)[lane];
                    sum               = sum_squares(values);
                }
                scale = rsqrtf(sd_warp_sum(sum) / float(D) + eps);
            }
#pragma unroll
            for (int j = 0; j < D / 32; ++j) {
                v[j] = x_row[j * 32 + lane];
                if constexpr (!hidden && !vector_norm) {
                    sums[j] = sd_warp_sum(__fmul_rn(v[j], v[j]));
                }
            }
            if constexpr (!hidden && !vector_norm) {
                // Preserve the 256-thread RMSNorm kernel's reduction tree, including inactive warps.
                const float sum = __fadd_rn(
                    __fadd_rn(__fadd_rn(sums[0], sums[4]), __fadd_rn(sums[2], sums[6])),
                    __fadd_rn(__fadd_rn(sums[1], sums[5]), __fadd_rn(sums[3], sums[7])));
                scale = rsqrtf(sum / float(D) + eps);
            }
            if constexpr (quantize_query && D == 128 && !interleaved) {
                if (rot_half == 48) {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        query[j] = __fmul_rn(__fmul_rn(scale, v[j]), weight_row[j * 32 + lane]);
                    rotate_96(query, pe + position * 192, lane);
                    continue;
                }
            }
#pragma unroll
            for (int j = 0; j < D / 32; ++j) {
                const int col     = j * 32 + lane;
                const float value = affine ? __fmul_rn(__fmul_rn(scale, v[j]), weight_row[col]) : __fmul_rn(scale, v[j]);
                float rotated     = value;
                if constexpr (interleaved) {
                    const float other = cuda_shuffle_xor(value, 1, 32);
                    if (col < 2 * rot_half) {
                        const float* m      = pe + 4 * (position * rot_half + col / 2);
                        const float4 matrix = make_float4(m[0], m[1], m[2], m[3]);
                        rotated             = lane % 2 == 0
                                                  ? __fadd_rn(__fmul_rn(value, matrix.x), __fmul_rn(other, matrix.y))
                                                  : __fadd_rn(__fmul_rn(other, matrix.z), __fmul_rn(value, matrix.w));
                    }
                } else if (col < 2 * rot_half) {
                    const int partner   = col < rot_half ? col + rot_half : col - rot_half;
                    const float other   = affine ? __fmul_rn(__fmul_rn(scale, x_row[partner]), weight_row[partner]) : __fmul_rn(scale, x_row[partner]);
                    const float* m      = pe + 4 * (position * rot_half + col % rot_half);
                    const float4 matrix = make_float4(m[0], m[1], m[2], m[3]);
                    rotated             = col < rot_half
                                              ? __fsub_rn(__fmul_rn(value, matrix.x), __fmul_rn(other, matrix.z))
                                              : __fadd_rn(__fmul_rn(other, matrix.z), __fmul_rn(value, matrix.x));
                }
                if constexpr (quantize_query) {
                    query[j] = rotated;
                } else if constexpr (std::is_same<T, half>::value) {
                    out[col] = __float2half_rn(__fmul_rn(rotated, output_scale));
                } else {
                    out[col] = rotated;
                }
            }
        }
        if constexpr (quantize_query) {
            // Inactive tail warps contribute zero and must reach the barrier.
            __shared__ float maxima[4];
            float peak = 0.f;
#pragma unroll
            for (int j = 0; j < D / 32; ++j)
                peak = fmaxf(peak, fabsf(query[j]));
#pragma unroll
            for (int mask = 16; mask; mask >>= 1)
                peak = fmaxf(peak, cuda_shuffle_xor(peak, mask));
            if (lane == 0)
                maxima[threadIdx.y] = peak;
            __syncthreads();
            const float amax  = fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3]));
            const float scale = amax / 127.f + 1e-7f;
            if (threadIdx.y == 0 && lane == 0)
                query_scales[blockIdx.y * gridDim.x + blockIdx.x] = scale;
            if (first < end) {
                const int64_t offset = (blockIdx.y * tokens + first / heads) * D;
#pragma unroll
                for (int j = 0; j < D / 32; ++j) {
                    const float value           = query[j] / scale;
                    dst[offset + j * 32 + lane] = int8_t(__float2int_rz(value + copysignf(0.5f, value)));
                }
            }
        }
    }

    struct RopeApplyStrides {
        int64_t x[4];
        int64_t pe[4];
    };

    template <bool interleaved>
    static __global__ void rope_apply_f32(
        const float* x,
        const float* pe,
        float* dst,
        int64_t half_dim,
        int64_t rot_half,
        int64_t heads,
        int64_t tokens,
        int64_t pairs,
        RopeApplyStrides strides) {
        const int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= pairs) {
            return;
        }
        const int64_t j     = index % half_dim;
        const int64_t row   = index / half_dim;
        const int64_t token = row % tokens;
        const int64_t head  = (row / tokens) % heads;
        const int64_t batch = row / (tokens * heads);
        const int64_t i0    = interleaved || j >= rot_half ? 2 * j : j;
        const int64_t i1    = interleaved || j >= rot_half ? 2 * j + 1 : j + rot_half;
        const float* x_row  = x + head * strides.x[1] + token * strides.x[2] + batch * strides.x[3];
        const float a       = x_row[i0 * strides.x[0]];
        const float b       = x_row[i1 * strides.x[0]];
        float* out          = dst + row * half_dim * 2;
        if (j >= rot_half) {
            out[i0] = a;
            out[i1] = b;
            return;
        }
        const float* matrix = pe + j * strides.pe[2] + token * strides.pe[3];
        const float c       = matrix[0];
        const float s       = matrix[strides.pe[1]];
        // Match the separate mul/add rounding of the unfused graph.
        if (interleaved) {
            out[i0] = __fadd_rn(__fmul_rn(a, c), __fmul_rn(b, matrix[strides.pe[0]]));
            out[i1] = __fadd_rn(__fmul_rn(a, s), __fmul_rn(b, matrix[strides.pe[0] + strides.pe[1]]));
        } else {
            const float2 pair = rotate_pair(a, b, c, s);
            out[i0]           = pair.x;
            out[i1]           = pair.y;
        }
    }

    bool rope_interleaved(const ggml_tensor* rope) {
        int32_t value;
        std::memcpy(&value, ggml_ext_op_attributes(rope), sizeof(value));
        return value != 0;
    }

    static float param_f32(const ggml_tensor* node, int index) {
        float value;
        std::memcpy(&value, node->op_params + index, sizeof(value));
        return value;
    }

    static bool rope_is_node(const ggml_tensor* node) {
        return node && ggml_ext_op_get(node) == sd_ggml_rope_op();
    }

    static bool rope_supports(ggml_backend_dev_t, const ggml_tensor* rope, void*) {
        const auto* x  = rope->src[0];
        const auto* pe = rope->src[1];
        if (!x || !pe || x->type != GGML_TYPE_F32 || pe->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32 ||
            x->ne[0] % 2 || pe->ne[0] != 2 || pe->ne[1] != 2 || pe->ne[2] <= 0 || pe->ne[2] > x->ne[0] / 2 ||
            pe->ne[3] != x->ne[2] || !ggml_is_contiguous(rope) || rope->ne[0] != x->ne[0] ||
            rope->ne[1] != x->ne[2] || rope->ne[2] != x->ne[1] * x->ne[3] || rope->ne[3] != 1 ||
            (ggml_nelements(x) / 2 + 255) / 256 > INT_MAX) {
            return false;
        }
        for (int i = 0; i < 4; ++i) {
            if (x->nb[i] % sizeof(float) || pe->nb[i] % sizeof(float))
                return false;
        }
        return true;
    }

    bool rope_fusion_supports(const ggml_tensor* norm, const ggml_tensor* mul, const ggml_tensor* rope) {
        if (norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || !rope_is_node(rope) ||
            mul->src[0] != norm || rope->src[0] != mul || !rope_supports(nullptr, rope, nullptr) || rope->src[1]->ne[1] != 2)
            return false;
        const auto* x      = norm->src[0];
        const auto* weight = mul->src[1];
        return x && weight && weight != norm && x->ne[0] >= 32 && x->ne[0] <= 256 && x->ne[0] % 32 == 0 &&
               x->type == GGML_TYPE_F32 && weight->type == GGML_TYPE_F32 && norm->type == GGML_TYPE_F32 &&
               ggml_are_same_shape(norm, mul) && ggml_are_same_shape(x, norm) &&
               weight->ne[0] == x->ne[0] && ggml_nelements(weight) == x->ne[0] &&
               x->nb[0] == sizeof(float) && x->nb[1] % sizeof(float) == 0 && x->nb[2] % sizeof(float) == 0 &&
               x->nb[3] % sizeof(float) == 0 && ggml_is_contiguous(weight) && ggml_is_contiguous(rope->src[1]) &&
               (ggml_nrows(x) + 3) / 4 <= INT_MAX;
    }

    static bool rope_non_affine_fusion_supports(const ggml_tensor* norm, const ggml_tensor* rope) {
        if (!norm || norm->op != GGML_OP_RMS_NORM || !rope_is_node(rope) || rope->src[0] != norm ||
            !rope_supports(nullptr, rope, nullptr) || rope_interleaved(rope))
            return false;
        const auto* x  = norm->src[0];
        const auto* pe = rope->src[1];
        // The kernel reads contiguous channels and position matrices, with row strides in floats.
        return x && x->type == GGML_TYPE_F32 && x->ne[0] == 64 &&
               x->nb[0] == sizeof(float) && x->nb[1] % sizeof(float) == 0 &&
               x->nb[2] % sizeof(float) == 0 && x->nb[3] % sizeof(float) == 0 &&
               ggml_are_same_shape(x, norm) && ggml_is_contiguous(pe) && pe->ne[1] == 2 &&
               ggml_nrows(x) > 0 && (ggml_nrows(x) + 3) / 4 <= INT_MAX;
    }

    static bool hidden_rope_aligned(const ggml_tensor* tensor) {
        size_t offset = 0;
        while (!tensor->data && tensor->view_src) {
            offset += tensor->view_offs;
            tensor = tensor->view_src;
        }
        return (reinterpret_cast<uintptr_t>(tensor->data) + offset) % 16 == 0;
    }

    bool hidden_rope_fusion_supports(const ggml_tensor* norm, const ggml_tensor* mul, const ggml_tensor* reshape, const ggml_tensor* rope) {
        if (!norm || !mul || !reshape || !rope_is_node(rope) || norm->op != GGML_OP_RMS_NORM ||
            mul->op != GGML_OP_MUL || mul->src[0] != norm || reshape->op != GGML_OP_RESHAPE ||
            reshape->src[0] != mul || rope->src[0] != reshape || !rope_supports(nullptr, rope, nullptr)) {
            return false;
        }
        const auto* x               = norm->src[0];
        const auto* weight          = mul->src[1];
        const auto* pe              = rope->src[1];
        const bool shared_positions = x && reshape->ne[1] > 1 && reshape->ne[2] == ggml_nrows(x) &&
                                      reshape->ne[0] * reshape->ne[1] == x->ne[0];
        return x && weight && weight != norm && x->type == GGML_TYPE_F32 && norm->type == GGML_TYPE_F32 &&
               weight->type == GGML_TYPE_F32 && ggml_nelements(weight) == x->ne[0] && weight->ne[0] == x->ne[0] &&
               x->ne[0] > 0 && x->ne[0] % norm_warp_width == 0 && x->ne[0] <= 2 * norm_block_width &&
               ggml_nrows(x) <= INT_MAX &&
               ggml_are_same_shape(x, norm) && ggml_are_same_shape(x, mul) &&
               (reshape->ne[1] == 1 || shared_positions) && reshape->ne[3] == 1 &&
               (reshape->ne[0] == 64 || reshape->ne[0] == 128) &&
               pe->ne[2] == reshape->ne[0] / 2 && ggml_is_contiguous(pe) &&
               ggml_is_contiguous(reshape) && ggml_is_contiguous(x) && ggml_is_contiguous(weight) &&
               hidden_rope_aligned(x) && hidden_rope_aligned(weight) &&
               hidden_rope_aligned(pe);
    }

    template <int HeadDim, typename T>
    static void hidden_rope_launch(CUDAStream stream, ggml_tensor* const* nodes, T* output, float scale) {
        const auto* x                   = nodes[0]->src[0];
        const auto* weight              = nodes[1]->src[1];
        const auto* pe                  = nodes[3]->src[1];
        const auto tokens               = ggml_nrows(x);
        const auto heads                = x->ne[0] / HeadDim;
        auto kernel                     = rope_interleaved(nodes[3]) ? rms_norm_mul_rope_apply_fused<HeadDim, true, T, true, true>
                                                                     : rms_norm_mul_rope_apply_fused<HeadDim, false, T, true, true>;
        const bool shared_positions     = nodes[2]->ne[1] > 1;
        constexpr int shared_half_warps = 8;
        const int max_warps             = shared_positions && std::is_same<T, half>::value ? shared_half_warps : norm_warp;
        const int warps                 = std::min(max_warps, int(x->ne[0]) / norm_warp_width);
        kernel<<<static_cast<unsigned>(tokens), dim3(norm_warp, warps), 0, stream>>>(
            static_cast<const float*>(x->data), static_cast<const float*>(weight->data), static_cast<const float*>(pe->data), output,
            heads, tokens, tokens * heads, HeadDim, x->ne[0], 0, HeadDim / 2, param_f32(nodes[0], 0), scale, nullptr, shared_positions);
    }

    template <typename T>
    static CUDAError hidden_rope_launch(CUDAStream stream, ggml_tensor* const* nodes, T* output, float scale) {
        if (nodes[3]->ne[0] == 128)
            hidden_rope_launch<128>(stream, nodes, output, scale);
        else
            hidden_rope_launch<64>(stream, nodes, output, scale);
        return cuda_last_error();
    }

    CUDAError hidden_rope_launch(CUDAStream stream, ggml_tensor* const* nodes, void* output, bool fp16, float scale) {
        return fp16 ? hidden_rope_launch(stream, nodes, static_cast<half*>(output), scale)
                    : hidden_rope_launch(stream, nodes, static_cast<float*>(output), scale);
    }

    bool hidden_rope_view_of(const ggml_tensor* view, const ggml_tensor* source) {
        return view && source && view->src[0] == source && view->view_offs == 0 &&
               ggml_nelements(view) == ggml_nelements(source) &&
               (view->op == GGML_OP_RESHAPE || view->op == GGML_OP_VIEW || view->op == GGML_OP_PERMUTE);
    }

    bool hidden_rope_head_major(const ggml_tensor* view, const ggml_tensor* norm, const ggml_tensor* rope) {
        const auto head_dim = rope->ne[0];
        const auto width    = norm->ne[0];
        if (view->ne[0] != head_dim || view->ne[1] != ggml_nrows(norm) ||
            view->ne[2] != width / head_dim || view->ne[3] != 1) {
            return false;
        }
        return rope->src[0]->ne[1] > 1 ? ggml_is_contiguous(view)
                                       : view->nb[0] == sizeof(float) && view->nb[1] == width * sizeof(float) &&
                                             view->nb[2] == head_dim * sizeof(float);
    }

    static int hidden_rope_cast_count(ggml_cgraph* graph, int first) {
        const auto* norm = ggml_graph_node(graph, first);
        const auto* rope = ggml_graph_node(graph, first + 3);
        const auto* prev = rope;
        for (int i = first + 4; i < ggml_graph_n_nodes(graph) && i < first + 12; ++i) {
            const auto* node = ggml_graph_node(graph, i);
            if (node->src[0] != prev)
                break;
            if (node->op == GGML_OP_CPY && node->type == GGML_TYPE_F16 && ggml_is_contiguous(node) &&
                ggml_are_same_shape(node, prev)) {
                if (hidden_rope_head_major(prev, norm, rope))
                    return i - first + 1;
                break;
            }
            if (!hidden_rope_view_of(node, prev))
                break;
            prev = node;
        }
        return 4;
    }

    template <typename T, bool Interleaved>
    static CUDAError rms_rope_launch(CUDAStream stream, ggml_tensor* const* nodes, T* output, float scale) {
        const auto* x      = nodes[0]->src[0];
        const auto* pe     = nodes[2]->src[1];
        const int64_t rows = ggml_nrows(x);
#define SD_ROPE(D)                                                                                                               \
    case D:                                                                                                                      \
        rms_norm_mul_rope_apply_fused<D, Interleaved, T><<<static_cast<unsigned int>((rows + 3) / 4), dim3(32, 4), 0, stream>>>( \
            static_cast<const float*>(x->data), static_cast<const float*>(nodes[1]->src[1]->data),                               \
            static_cast<const float*>(pe->data), output, x->ne[1], x->ne[2], rows,                                               \
            x->nb[1] / 4, x->nb[2] / 4, x->nb[3] / 4, int(pe->ne[2]), param_f32(nodes[0], 0), scale);                            \
        break
        switch (x->ne[0]) {
            SD_ROPE(32);
            SD_ROPE(64);
            SD_ROPE(96);
            SD_ROPE(128);
            SD_ROPE(160);
            SD_ROPE(192);
            SD_ROPE(224);
            SD_ROPE(256);
            default:
                return cuda_invalid_value;
        }
#undef SD_ROPE
        return cuda_last_error();
    }

    CUDAError rms_rope_launch(CUDAStream stream, ggml_tensor* const* nodes, void* output, bool fp16, float scale) {
        if (fp16) {
            return rope_interleaved(nodes[2]) ? rms_rope_launch<half, true>(stream, nodes, static_cast<half*>(output), scale)
                                              : rms_rope_launch<half, false>(stream, nodes, static_cast<half*>(output), scale);
        }
        return rope_interleaved(nodes[2]) ? rms_rope_launch<float, true>(stream, nodes, static_cast<float*>(output), scale)
                                          : rms_rope_launch<float, false>(stream, nodes, static_cast<float*>(output), scale);
    }

#if defined(SD_CUDA_VENDOR_CUDA)
    struct HiddenQK {
        const float* q;
        const float* k;
        const float* qw;
        const float* kw;
        const float4* pe;
        float q_eps;
        float k_eps;
        int width;
        int tokens;
    };

    constexpr int pair_width        = 2 * norm_vector;
    constexpr int pair_threads      = norm_block_width / pair_width;
    constexpr int sage_query_groups = 8;
    constexpr int sage_group_tokens = 4;

    template <int D>
    static __device__ __forceinline__ float hidden_pair_sum(float4 x, float4 y) {
        constexpr int lanes = D / pair_width;
        static_assert(D == norm_warp_width || D * 2 == norm_warp_width);
        float a = sum_squares(x);
        float b = sum_squares(y);
        // Native RMSNorm first pairs channels half a warp apart, across two heads for D=64.
        if constexpr (D * 2 == norm_warp_width) {
            a = __fadd_rn(a, cuda_shuffle_xor(a, lanes));
            b = __fadd_rn(b, cuda_shuffle_xor(b, lanes));
        }
        return sd_warp_sum<lanes>(__fadd_rn(a, b));
    }

    static __device__ __forceinline__ float4 hidden_affine(float4 x, float4 w, float scale) {
        return make_float4(scale * x.x * w.x, scale * x.y * w.y, scale * x.z * w.z, scale * x.w * w.w);
    }

    template <int D>
    static __global__ __launch_bounds__(pair_threads) void sage_hidden_qk(HiddenQK p, int8_t* q, float* scales, float* k) {
        constexpr int lanes         = D / pair_width;
        constexpr int partial_lanes = norm_warp_width / pair_width;
        const int tid               = threadIdx.x;
        const int head              = tid / lanes;
        const int lane              = tid % lanes;
        const int col               = head * D + lane * norm_vector;
        const int first             = blockIdx.x / sage_query_groups * (sage_query_groups * sage_group_tokens) + blockIdx.x % sage_query_groups;
        const int count             = p.width / norm_warp_width;
        const auto qw               = *reinterpret_cast<const float4*>(p.qw + col);
        const auto qw2              = *reinterpret_cast<const float4*>(p.qw + col + D / 2);
        const auto kw               = *reinterpret_cast<const float4*>(p.kw + col);
        const auto kw2              = *reinterpret_cast<const float4*>(p.kw + col + D / 2);
        float4 qa[sage_group_tokens], qb[sage_group_tokens], ka[sage_group_tokens], kb[sage_group_tokens];
        __shared__ float qs[sage_group_tokens][norm_warp], ks[sage_group_tokens][norm_warp];
#pragma unroll
        for (int j = 0; j < sage_group_tokens; j++) {
            const int token = first + j * sage_query_groups;
            const int off   = token * p.width + col;
            qa[j]           = token < p.tokens ? *reinterpret_cast<const float4*>(p.q + off) : float4{};
            qb[j]           = token < p.tokens ? *reinterpret_cast<const float4*>(p.q + off + D / 2) : float4{};
            ka[j]           = token < p.tokens ? *reinterpret_cast<const float4*>(p.k + off) : float4{};
            kb[j]           = token < p.tokens ? *reinterpret_cast<const float4*>(p.k + off + D / 2) : float4{};
            const float a   = hidden_pair_sum<D>(qa[j], qb[j]);
            const float b   = hidden_pair_sum<D>(ka[j], kb[j]);
            if (tid % partial_lanes == 0) {
                qs[j][tid / partial_lanes] = a;
                ks[j][tid / partial_lanes] = b;
            }
        }
        __syncthreads();
        float query[sage_group_tokens][2][norm_vector];
        float peak = 0.f;
#pragma unroll
        for (int j = 0; j < sage_group_tokens; j++) {
            const int token = first + j * sage_query_groups;
            if (token >= p.tokens)
                continue;
            const int off  = token * p.width + col;
            const int l    = tid % norm_warp;
            const float s  = rsqrtf(sd_warp_sum(l < count ? qs[j][l] : 0.f) / float(p.width) + p.q_eps);
            const float t  = rsqrtf(sd_warp_sum(l < count ? ks[j][l] : 0.f) / float(p.width) + p.k_eps);
            const float4 a = hidden_affine(qa[j], qw, s), b = hidden_affine(qb[j], qw2, s);
            const float4 c = hidden_affine(ka[j], kw, t), d = hidden_affine(kb[j], kw2, t);
            const float low[][norm_vector]  = {{a.x, a.y, a.z, a.w}, {c.x, c.y, c.z, c.w}};
            const float high[][norm_vector] = {{b.x, b.y, b.z, b.w}, {d.x, d.y, d.z, d.w}};
            float u[norm_vector], v[norm_vector];
            const int pos = (token * p.width + head * D) / 2 + lane * norm_vector;
#pragma unroll
            for (int i = 0; i < norm_vector; i++) {
                const auto m   = p.pe[pos + i];
                const auto qr  = rotate_pair(low[0][i], high[0][i], m.x, m.z);
                const auto kr  = rotate_pair(low[1][i], high[1][i], m.x, m.z);
                query[j][0][i] = qr.x;
                query[j][1][i] = qr.y;
                u[i]           = kr.x;
                v[i]           = kr.y;
                peak           = fmaxf(peak, fmaxf(fabsf(qr.x), fabsf(qr.y)));
            }
            *reinterpret_cast<float4*>(k + off)         = make_float4(u[0], u[1], u[2], u[3]);
            *reinterpret_cast<float4*>(k + off + D / 2) = make_float4(v[0], v[1], v[2], v[3]);
        }
#pragma unroll
        for (int step = lanes / 2; step; step /= 2)
            peak = fmaxf(peak, cuda_shuffle_xor(peak, step, lanes));
        const float scale = peak / 127.f + 1.e-7f;
        if (lane == 0)
            scales[head * gridDim.x + blockIdx.x] = scale;
#pragma unroll
        for (int g = 0; g < sage_group_tokens; g++) {
            const int token = first + g * sage_query_groups;
            if (token >= p.tokens)
                continue;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                uint32_t bits = 0;
#pragma unroll
                for (int i = 0; i < norm_vector; i++) {
                    const float a = query[g][j][i] / scale;
                    bits |= uint32_t(uint8_t(__float2int_rz(a + copysignf(.5f, a)))) << (8 * i);
                }
                *reinterpret_cast<uint32_t*>(q + (head * p.tokens + token) * D + lane * norm_vector + j * D / 2) = bits;
            }
        }
    }

    bool sage_hidden_rope_supports(const ggml_tensor* norm, const ggml_tensor* mul, const ggml_tensor* reshape, const ggml_tensor* rope, const ggml_tensor* view) {
        const auto width = norm->ne[0];
        return hidden_rope_fusion_supports(norm, mul, reshape, rope) && !rope_interleaved(rope) && reshape->ne[1] == 1 &&
               width <= norm_block_width && width % (pair_width * norm_warp) == 0 &&
               view->type == GGML_TYPE_F32 && hidden_rope_head_major(view, norm, rope);
    }

    CUDAError sage_hidden_qk_launch(CUDAStream stream, ggml_tensor* const* query, ggml_tensor* const* key, int8_t* q, float* scales, float* k) {
        const auto* x      = query[0]->src[0];
        const HiddenQK p   = {static_cast<const float*>(x->data), static_cast<const float*>(key[0]->src[0]->data),
                              static_cast<const float*>(query[1]->src[1]->data), static_cast<const float*>(key[1]->src[1]->data),
                              static_cast<const float4*>(query[3]->src[1]->data), param_f32(query[0], 0), param_f32(key[0], 0),
                              int(x->ne[0]), int(ggml_nrows(x))};
        constexpr int tile = 128;  // Sage FP8 pads its query scales to the attention CTA's token count.
        const int blocks   = (p.tokens + tile - 1) / tile * (tile / sage_group_tokens);
        auto kernel        = query[3]->ne[0] == 128 ? sage_hidden_qk<128> : sage_hidden_qk<64>;
        kernel<<<blocks, p.width / pair_width, 0, stream>>>(p, q, scales, k);
        return cuda_last_error();
    }

    struct SageKeyInput {
        const float* x;
        const float* weight;
        const float* pe;
        int64_t head_stride;
        int64_t token_stride;
        int tokens;
        float eps;
    };

    static __device__ __forceinline__ void sage_load_key(const SageKeyInput& a, int token, float* v) {
        const int lane   = threadIdx.x;
        const float* row = a.x + blockIdx.y * a.head_stride + token * a.token_stride;
        float sums[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j]    = row[j * 32 + lane];
            sums[j] = sd_warp_sum(__fmul_rn(v[j], v[j]));
        }
        const float sum   = __fadd_rn(__fadd_rn(sums[0], sums[2]), __fadd_rn(sums[1], sums[3]));
        const float scale = rsqrtf(sum / 128.f + a.eps);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            v[j] = __fmul_rn(__fmul_rn(scale, v[j]), a.weight[j * 32 + lane]);
        rotate_96(v, a.pe + size_t(token) * 192, lane);
    }

    // Preserve the two alternating token sums and the chunk order of sage_kv_stats<128>.
    static __global__ void sage_key_sums(SageKeyInput a, float* partial) {
        const int per   = (a.tokens + gridDim.x - 1) / gridDim.x;
        const int begin = blockIdx.x * per;
        const int end   = min(a.tokens, begin + per);
        float sums[4]   = {};
#pragma unroll 4
        for (int token = begin + threadIdx.y; token < end; token += 2) {
            float v[4];
            sage_load_key(a, token, v);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                sums[j] += v[j];
        }
        const int offset = ((blockIdx.y * gridDim.x + blockIdx.x) * 2 + threadIdx.y) * 128;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            partial[offset + j * 32 + threadIdx.x] = sums[j];
    }

    static __global__ void sage_key_mean(const float* partial, float* mean, int chunks, int tokens) {
        float sum = 0.f;
        partial += blockIdx.x * chunks * 256 + threadIdx.x;
        for (int i = 0; i < chunks; ++i, partial += 256)
            sum += __fadd_rn(partial[0], partial[128]);
        mean[blockIdx.x * 128 + threadIdx.x] = sum / tokens;
    }

    // Recompute the rotation in registers to avoid a global FP32 K intermediate.
    static __global__ void sage_key_quantize(SageKeyInput a, const float* mean, int8_t* out, float* scales) {
        const int lane   = threadIdx.x;
        const int warp   = threadIdx.y;
        const int first  = blockIdx.x / 4 * 64 + blockIdx.x % 4 * 2 + warp / 2 * 8 + warp % 2;
        float keys[2][4] = {};
        float peak       = 0.f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int token = first + i * 32;
            if (token < a.tokens) {
                sage_load_key(a, token, keys[i]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    keys[i][j] -= mean[blockIdx.y * 128 + j * 32 + lane];
                    peak = fmaxf(peak, fabsf(keys[i][j]));
                }
            }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1)
            peak = fmaxf(peak, cuda_shuffle_xor(peak, mask));
        __shared__ float maxima[8];
        if (!lane)
            maxima[warp] = peak;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i)
            peak = fmaxf(peak, maxima[i]);
        const float scale = peak / 127.f + 1e-7f;
        if (!warp && !lane)
            scales[blockIdx.y * gridDim.x + blockIdx.x] = scale;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int token = first + i * 32;
            if (token < a.tokens) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float value                                          = keys[i][j] / scale;
                    out[(blockIdx.y * a.tokens + token) * 128 + j * 32 + lane] = int8_t(__float2int_rz(value + copysignf(0.5f, value)));
                }
            }
        }
    }

    CUDAError sage_key_rope_launch(CUDAStream stream, ggml_tensor* const* nodes, int8_t* output, float* scales, float* mean, float* partial, int chunks) {
        const auto* x = nodes[0]->src[0];
        const SageKeyInput a{static_cast<const float*>(x->data), static_cast<const float*>(nodes[1]->src[1]->data),
                             static_cast<const float*>(nodes[2]->src[1]->data), int64_t(x->nb[1] / 4), int64_t(x->nb[2] / 4),
                             int(x->ne[2]), param_f32(nodes[0], 0)};
        const int heads = int(x->ne[1]);
        sage_key_sums<<<dim3(chunks, heads), dim3(32, 2), 0, stream>>>(a, partial);
        sage_key_mean<<<heads, 128, 0, stream>>>(partial, mean, chunks, a.tokens);
        sage_key_quantize<<<dim3((a.tokens + 63) / 64 * 4, heads), dim3(32, 8), 0, stream>>>(a, mean, output, scales);
        return cuda_last_error();
    }

    CUDAError sage_query_rope_launch(CUDAStream stream, ggml_tensor* const* nodes, int8_t* output, float* scales, bool vector_norm) {
        const auto* x  = nodes[0]->src[0];
        const auto* pe = nodes[2]->src[1];
        const dim3 grid(unsigned((x->ne[2] + 127) / 128 * 32), unsigned(x->ne[1]));
        const bool aligned = hidden_rope_aligned(x) && hidden_rope_aligned(nodes[1]->src[1]) &&
                             x->nb[1] % 16 == 0 && x->nb[2] % 16 == 0;
        auto kernel        = vector_norm && aligned ? rms_norm_mul_rope_apply_fused<128, false, int8_t, true, false, true>
                                                    : rms_norm_mul_rope_apply_fused<128, false, int8_t>;
        kernel<<<grid, dim3(32, 4), 0, stream>>>(
            static_cast<const float*>(x->data), static_cast<const float*>(nodes[1]->src[1]->data),
            static_cast<const float*>(pe->data), output, x->ne[1], x->ne[2], ggml_nrows(x),
            x->nb[1] / 4, x->nb[2] / 4, x->nb[3] / 4, int(pe->ne[2]), param_f32(nodes[0], 0), 1.f, scales, false);
        return cuda_last_error();
    }
#endif

    static bool rope_fusion_disabled() {
        static const bool disabled = [] {
            const char* value = std::getenv("GGML_CUDA_DISABLE_FUSION");
            return value && std::atoi(value) != 0;
        }();
        return disabled;
    }

    static int rope_match(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void*) {
        if (rope_fusion_disabled())
            return 0;
        auto* g = const_cast<ggml_cgraph*>(graph);
        if (first + 3 < ggml_graph_n_nodes(g) &&
            hidden_rope_fusion_supports(ggml_graph_node(g, first), ggml_graph_node(g, first + 1),
                                        ggml_graph_node(g, first + 2), ggml_graph_node(g, first + 3))) {
            return hidden_rope_cast_count(g, first);
        }
        if (first + 1 < ggml_graph_n_nodes(g) &&
            rope_non_affine_fusion_supports(ggml_graph_node(g, first), ggml_graph_node(g, first + 1))) {
            if (first + 2 < ggml_graph_n_nodes(g)) {
                const auto* rope = ggml_graph_node(g, first + 1);
                const auto* cast = ggml_graph_node(g, first + 2);
                if (cast->op == GGML_OP_CPY && cast->src[0] == rope && cast->src[1] == cast && !cast->view_src &&
                    cast->type == GGML_TYPE_F16 && ggml_is_contiguous(cast) && ggml_are_same_shape(rope, cast))
                    return 3;
            }
            return 2;
        }
        if (first + 2 >= ggml_graph_n_nodes(g) || !rope_fusion_supports(
                                                      ggml_graph_node(g, first), ggml_graph_node(g, first + 1), ggml_graph_node(g, first + 2)))
            return 0;
        if (first + 4 < ggml_graph_n_nodes(g)) {
            const auto* rope  = ggml_graph_node(g, first + 2);
            const auto* scale = ggml_graph_node(g, first + 3);
            const auto* copy  = ggml_graph_node(g, first + 4);
            if (scale->op == GGML_OP_SCALE && copy->op == GGML_OP_CPY && scale->src[0] == rope && copy->src[0] == scale &&
                scale->type == GGML_TYPE_F32 && copy->type == GGML_TYPE_F16 && param_f32(scale, 1) == 0.f &&
                ggml_are_same_shape(rope, scale) && ggml_are_same_shape(rope, copy) && ggml_is_contiguous(copy))
                return 5;
        }
        if (first + 3 < ggml_graph_n_nodes(g)) {
            const auto* rope = ggml_graph_node(g, first + 2);
            const auto* copy = ggml_graph_node(g, first + 3);
            if (copy->op == GGML_OP_CPY && copy->src[0] == rope && copy->type == GGML_TYPE_F16 &&
                ggml_are_same_shape(rope, copy) && ggml_is_contiguous(copy))
                return 4;
        }
        return 3;
    }

    static void rope_optimize(ggml_backend_dev_t, ggml_cgraph* graph, void*) {
        if (rope_fusion_disabled())
            return;
        const int total = ggml_graph_n_nodes(graph);
        for (int i = 2; i + 1 < total; ++i) {
            const auto* mul  = ggml_graph_node(graph, i);
            const auto* rope = ggml_graph_node(graph, i + 1);
            if (mul->op == GGML_OP_RESHAPE && mul->src[0] &&
                hidden_rope_fusion_supports(mul->src[0]->src[0], mul->src[0], mul, rope)) {
                const auto* affine = mul->src[0];
                for (int j = i - 1; j > 0 && j >= i - 64; --j) {
                    if (ggml_graph_node(graph, j) == affine && ggml_graph_node(graph, j - 1) == affine->src[0]) {
                        if (j + 1 < i) {
                            ggml_ext_graph_delay(graph, j - 1, 2, i);
                        }
                        break;
                    }
                }
                continue;
            }
            if (rope_non_affine_fusion_supports(rope->src[0], rope)) {
                for (int j = i; j >= 0 && j >= i - 64; --j) {
                    if (ggml_graph_node(graph, j) == rope->src[0]) {
                        if (j < i)
                            ggml_ext_graph_delay(graph, j, 1, i + 1);
                        break;
                    }
                }
                continue;
            }
            if (mul->op != GGML_OP_MUL || !rope_is_node(rope) || rope->src[0] != mul ||
                !mul->src[0] || mul->src[0]->op != GGML_OP_RMS_NORM)
                continue;
            const auto* norm = mul->src[0];
            for (int j = i - 1; j >= 0 && j >= i - 64; --j) {
                if (ggml_graph_node(graph, j) != norm)
                    continue;
                if (j + 1 < i) {
                    if (j >= 2) {
                        const auto* mat  = ggml_graph_node(graph, j - 2);
                        const auto* view = ggml_graph_node(graph, j - 1);
                        if (ggml_ext_op_get(mat) == sd_ggml_i8_op() &&
                            view->op == GGML_OP_RESHAPE && view->src[0] == mat && norm->src[0] == view &&
                            ggml_ext_graph_delay(graph, j - 2, 3, i))
                            break;
                    }
                    ggml_ext_graph_delay(graph, j, 1, i);
                }
                break;
            }
        }
    }

    static ggml_status rope_prepare(ggml_backend_t, ggml_tensor* const* nodes, int count, void**, size_t* workspace, void*) {
        const auto* dst = nodes[count - 1];
        // The allocator can reuse input storage for a terminal copy, including an owning cast.
        *workspace = dst->op == GGML_OP_CPY || dst->data || dst->buffer || dst->view_src ? ggml_nbytes(dst) : 0;
        return GGML_STATUS_SUCCESS;
    }

    static void rope_destroy(void*, void*) {}

    static bool overlaps(const ggml_tensor* a, const ggml_tensor* b) {
        const auto x = reinterpret_cast<uintptr_t>(a->data), y = reinterpret_cast<uintptr_t>(b->data);
        return x <= y ? y - x < ggml_nbytes(a) : x - y < ggml_nbytes(b);
    }

    template <typename T>
    static CUDAError non_affine_rope_launch(CUDAStream stream, const ggml_tensor* norm, const ggml_tensor* rope, T* output) {
        const auto* x      = norm->src[0];
        const auto* pe     = rope->src[1];
        const int64_t rows = ggml_nrows(x);
        const bool aligned = (reinterpret_cast<uintptr_t>(x->data) | x->nb[1] | x->nb[2] | x->nb[3]) % 16 == 0;
        auto kernel        = aligned ? rms_norm_mul_rope_apply_fused<64, false, T, false, false, true>
                                     : rms_norm_mul_rope_apply_fused<64, false, T, false>;
        kernel<<<static_cast<unsigned int>((rows + 3) / 4), dim3(32, 4), 0, stream>>>(
            static_cast<const float*>(x->data), nullptr, static_cast<const float*>(pe->data), output,
            x->ne[1], x->ne[2], rows, x->nb[1] / 4, x->nb[2] / 4, x->nb[3] / 4, int(pe->ne[2]), param_f32(norm, 0), 1.f, nullptr, false);
        return cuda_last_error();
    }

    static ggml_status rope_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int count, void*, void*) {
        ggml_ext_gpu_context context;
        if (!cuda_context(execution->backend, &context))
            return GGML_STATUS_FAILED;
        auto stream           = static_cast<CUDAStream>(context.stream);
        const bool hidden     = count >= 4 && rope_is_node(nodes[3]);
        const bool non_affine = count >= 2 && rope_is_node(nodes[1]);
        const auto* rope      = nodes[hidden ? 3 : non_affine ? 1
                                               : count > 1    ? 2
                                                              : 0];
        const auto* x         = count == 1 ? rope->src[0] : nodes[0]->src[0];
        auto* dst             = nodes[count - 1];
        const bool alias      = overlaps(dst, x) || overlaps(dst, rope->src[1]) || (count > 2 && !non_affine && overlaps(dst, nodes[1]->src[1]));
        void* output          = alias ? ggml_backend_buffer_get_base(execution->workspace) : dst->data;
        CUDAError error;
        if (hidden) {
            error = hidden_rope_launch(stream, nodes, output, dst->type == GGML_TYPE_F16, 1.f);
        } else if (non_affine) {
            error = dst->type == GGML_TYPE_F16 ? non_affine_rope_launch(stream, nodes[0], rope, static_cast<half*>(output))
                                               : non_affine_rope_launch(stream, nodes[0], rope, static_cast<float*>(output));
        } else if (count > 2) {
            error = rms_rope_launch(stream, nodes, output, count > 3, count == 5 ? param_f32(nodes[3], 0) : 1.f);
        } else {
            RopeApplyStrides strides;
            const auto* pe = rope->src[1];
            for (int i = 0; i < 4; ++i) {
                strides.x[i]  = x->nb[i] / 4;
                strides.pe[i] = pe->nb[i] / 4;
            }
            const int64_t pairs = ggml_nelements(x) / 2;
            auto kernel         = rope_interleaved(rope) ? rope_apply_f32<true> : rope_apply_f32<false>;
            kernel<<<static_cast<unsigned int>((pairs + 255) / 256), 256, 0, stream>>>(static_cast<const float*>(x->data), static_cast<const float*>(pe->data),
                                                                                       static_cast<float*>(output), x->ne[0] / 2, pe->ne[2], x->ne[1], x->ne[2], pairs, strides);
            error = cuda_last_error();
        }
        if (error == cuda_success && alias)
            error = cuda_copy_async(dst->data, output, ggml_nbytes(dst), stream);
        return error == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

#if defined(SD_CUDA_VENDOR_CUDA) || defined(SD_CUDA_VENDOR_HIP)
    // Each half warp loads one head of Q or K, with the same float4 grouping as native RMSNorm.
    static constexpr int qkv_lanes    = 32;
    static constexpr int qkv_warps    = 4;
    static constexpr int qkv_head_dim = (qkv_lanes / 2) * (sizeof(float4) / sizeof(float));

    static __device__ __forceinline__ float qkv_sum_squares(float4 qk) {
#if defined(SD_CUDA_VENDOR_HIP)
        // In the separate graph the position gather splits Q's native HIP RMSNorm
        // from RoPE. K uses the fused RoPE kernel's reverse reduction order.
        if (threadIdx.x < qkv_lanes / 2) {
            float sum = __fmaf_rn(qk.x, qk.x, __fmul_rn(qk.y, qk.y));
            sum       = __fmaf_rn(qk.z, qk.z, sum);
            sum       = __fmaf_rn(qk.w, qk.w, sum);
            for (int mask = 1; mask < qkv_lanes / 2; mask *= 2)
                sum = __fadd_rn(sum, cuda_shuffle_xor(sum, mask, qkv_lanes / 2));
            return sum;
        }
#endif
        return sd_warp_sum<qkv_lanes / 2>(sum_squares(qk));
    }

    static __global__ void qkv_rms_rope(const float* x, const float* pe, float* dst, int64_t heads, int64_t rows, int rot_half, float eps) {
        const int lane    = threadIdx.x;
        const int64_t row = int64_t(blockIdx.x) * qkv_warps + threadIdx.y;
        if (row >= rows)
            return;
        const float* src   = x + row * (3 * qkv_head_dim);
        const float4 qk    = reinterpret_cast<const float4*>(src)[lane];
        const float2 value = reinterpret_cast<const float2*>(src + 2 * qkv_head_dim)[lane];
        const float scale  = rsqrtf(qkv_sum_squares(qk) / qkv_head_dim + eps);
        __shared__ float4 normalized[qkv_warps][qkv_lanes];
        normalized[threadIdx.y][lane] = make_float4(scale * qk.x, scale * qk.y, scale * qk.z, scale * qk.w);
        __syncwarp();

        const auto* q                                    = reinterpret_cast<const float*>(normalized[threadIdx.y]);
        const auto* k                                    = q + qkv_head_dim;
        const int64_t plane                              = rows * qkv_head_dim;
        float* out                                       = dst + row * qkv_head_dim;
        reinterpret_cast<float2*>(out + 2 * plane)[lane] = value;
        if (lane < rot_half) {
            const float* m = pe + 4 * ((row / heads) * rot_half + lane);
            auto rotate    = [&](const float* values) {
                const float a = values[lane], b = values[lane + rot_half];
#if defined(SD_CUDA_VENDOR_HIP)
                // Pin the contracted operand to match the standalone HIP rotation.
                return make_float2(__fmaf_rn(a, m[0], -b * m[2]), __fmaf_rn(a, m[2], b * m[0]));
#else
                return rotate_pair(a, b, m[0], m[2]);
#endif
            };
            const float2 qr              = rotate(q);
            const float2 kr              = rotate(k);
            out[lane]                    = qr.x;
            out[lane + rot_half]         = qr.y;
            out[plane + lane]            = kr.x;
            out[plane + lane + rot_half] = kr.y;
        } else {
            reinterpret_cast<float2*>(out)[lane]         = reinterpret_cast<const float2*>(q)[lane];
            reinterpret_cast<float2*>(out + plane)[lane] = reinterpret_cast<const float2*>(k)[lane];
        }
    }

    static bool qkv_rms_rope_supports(ggml_backend_dev_t, const ggml_tensor* dst, void*) {
        if (rope_fusion_disabled() || !sd_ggml_qkv_rms_rope_describe(dst))
            return false;
        const auto* x    = dst->src[0];
        const auto* base = x->view_src ? x->view_src : x;
        return x->ne[0] == 3 * qkv_head_dim && ggml_nrows(x) <= int64_t(INT_MAX) * qkv_warps &&
               (reinterpret_cast<uintptr_t>(base->data) + x->view_offs) % alignof(float4) == 0 &&
               reinterpret_cast<uintptr_t>(dst->data) % alignof(float2) == 0;
    }

    static ggml_status qkv_rms_rope_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void*) {
        ggml_ext_gpu_context context;
        if (!cuda_context(execution->backend, &context))
            return GGML_STATUS_FAILED;
        auto* dst       = nodes[0];
        const auto* x   = dst->src[0];
        const auto* pe  = dst->src[1];
        const auto rows = ggml_nrows(x);
        float eps;
        std::memcpy(&eps, ggml_ext_op_attributes(dst), sizeof(eps));
        qkv_rms_rope<<<unsigned((rows + qkv_warps - 1) / qkv_warps), dim3(qkv_lanes, qkv_warps), 0, static_cast<CUDAStream>(context.stream)>>>(
            static_cast<const float*>(x->data), static_cast<const float*>(pe->data), static_cast<float*>(dst->data),
            x->ne[1], rows, int(pe->ne[2]), eps);
        return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }
#endif

    void register_rope(ggml_backend_dev_t device) {
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.rope_apply." SD_CUDA_NAME ".v1";
        desc.op                   = GGML_OP_CUSTOM;
        desc.custom_op            = sd_ggml_rope_op();
        desc.priority             = 100;
        desc.supports             = rope_supports;
        desc.prepare              = rope_prepare;
        desc.destroy              = rope_destroy;
        desc.execute              = rope_execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
#if defined(SD_CUDA_VENDOR_CUDA) || defined(SD_CUDA_VENDOR_HIP)
        ggml_ext_kernel_desc packed = {};
        packed.abi_version          = GGML_EXT_ABI_VERSION;
        packed.name                 = "sd.qkv_rms_rope." SD_CUDA_NAME ".v1";
        packed.op                   = GGML_OP_CUSTOM;
        packed.custom_op            = sd_ggml_qkv_rms_rope_op();
        packed.priority             = 100;
        packed.supports             = qkv_rms_rope_supports;
        packed.execute              = qkv_rms_rope_execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &packed, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
#endif
        desc.name      = "sd.rms_norm_mul_rope." SD_CUDA_NAME ".v1";
        desc.op        = GGML_OP_RMS_NORM;
        desc.custom_op = nullptr;
        desc.priority  = 250;
        desc.supports  = nullptr;
        desc.match     = rope_match;
        desc.optimize  = rope_optimize;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }

}
