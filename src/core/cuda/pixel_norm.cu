#include "core/ggml_extensions.h"
#include "core/vae_fusion.h"
#include "runtime.h"

#include <cstdlib>
#include <cstring>

namespace SD_CUDA_NAMESPACE {
    namespace pixel_norm {
#if defined(SD_CUDA_VENDOR_HIP)
        constexpr int pixels = 32;  // A wave reads consecutive pixels from one channel.
#else
        constexpr int pixels = 8;
#endif
        constexpr int channels_per_warp = 32 * 4;
        constexpr int max_groups        = 8;

        template <bool silu>
        static __device__ __forceinline__ float activate(float x) {
            return silu ? x / (1.f + expf(-x)) : x;
        }

        // Load adjacent pixels together, then transpose only the partial sums. Match the
        // float4 grouping and the reduction order of each backend (HIP combines neighbours first).
        template <int groups, bool silu, bool pack>
        static __global__ void normalize(const float* src, void* dst, int spatial, int channels, float eps,
                                         int length, int width, int height) {
            __shared__ float partial[groups][pixels][33];
            __shared__ float scales[pixels];
            const int tid        = threadIdx.x;
            const int pixel      = tid % pixels;
            const int pos        = blockIdx.x * pixels + pixel;
            const int group_lane = tid / pixels;
            float4 values[groups];
#pragma unroll
            for (int i = 0; i < groups; ++i) {
                const int c = i * channels_per_warp + group_lane * 4;
                float4 v    = {};
                if (pos < length && c < channels) {
                    const float* p = src + c * spatial + pos;
                    v              = make_float4(p[0], p[spatial], p[2 * spatial], p[3 * spatial]);
                }
                values[i] = v;
                // The vectorized RMSNorm rounds y*y first. Scalar loads can reverse the FMA operands.
                const float xy                = fmaf(v.x, v.x, v.y * v.y);
                partial[i][pixel][group_lane] = fmaf(v.w, v.w, fmaf(v.z, v.z, xy));
            }
            __syncthreads();
            const int warp = tid / 32, lane = tid % 32;
            float sums[groups];
#pragma unroll
            for (int i = 0; i < groups; ++i) {
                float sum = partial[i][warp][lane];
#pragma unroll
#if defined(SD_CUDA_VENDOR_HIP)
                for (int mask = 1; mask < 32; mask *= 2)
#else
                for (int mask = 16; mask; mask /= 2)
#endif
                    sum += cuda_shuffle_xor(sum, mask);
                sums[i] = sum;
            }
#pragma unroll
            for (int remaining = groups / 2; remaining; remaining /= 2) {
#pragma unroll
                for (int i = 0; i < remaining; ++i) {
#if defined(SD_CUDA_VENDOR_HIP)
                    sums[i] = sums[2 * i] + sums[2 * i + 1];
#else
                    sums[i] += sums[i + remaining];
#endif
                }
            }
            if (lane == 0)
                scales[warp] = rsqrtf(sums[0] / channels + eps);
            __syncthreads();
            const float scale = scales[pixel];
            int stride = length, offset = pos;
            if constexpr (pack) {
                const int row = pos / width;
                offset = ((row / height + 1) * (height + 2) + row % height + 1) * (width + 2) + pos % width + 1;
                stride = (spatial / (width * height) + 2) * (height + 2) * (width + 2);
            }
#pragma unroll
            for (int i = 0; i < groups; ++i) {
                const int c = i * channels_per_warp + group_lane * 4;
                if (pos < length && c < channels) {
                    const float v[] = {values[i].x, values[i].y, values[i].z, values[i].w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float y = activate<silu>(scale * v[j]);
                        if constexpr (pack)
                            static_cast<half*>(dst)[(c + j) * stride + offset] = __float2half(y);
                        else
                            static_cast<float*>(dst)[(c + j) * stride + offset] = y;
                    }
                }
            }
        }

        static int match(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void*) {
            const int count = sd_pixel_norm_match(graph, first);
            if (!count)
                return 0;
            auto* g             = const_cast<ggml_cgraph*>(graph);
            const auto channels = ggml_graph_node(g, first)->src[0]->ne[0];
            if (channels % 4 || channels > max_groups * channels_per_warp)
                return 0;
            if (first + count + 2 <= ggml_graph_n_nodes(g)) {
                const auto* view = ggml_graph_node(g, first + count);
                const auto* act  = ggml_graph_node(g, first + count + 1);
                if (view->op == GGML_OP_RESHAPE && view->src[0] == ggml_graph_node(g, first + count - 1) &&
                    !act->view_src && act->op == GGML_OP_UNARY && act->src[0] == view && ggml_get_unary_op(act) == GGML_UNARY_OP_SILU)
                    return count + 2;
            }
            return count;
        }

        // When the convolution consumes the packed branch, only the temporal
        // cache needs these FP32 activations. Other consumers prevent fusion.
        static int match_slice(ggml_backend_dev_t dev, const ggml_cgraph* graph, int first, void* data) {
            const int count = match(dev, graph, first, data);
            return count == sd_pixel_norm_count + 2 && sd_pixel_norm_slice(graph, first, count) ? count + 2 : 0;
        }

        template <bool silu, bool pack = false>
        static auto select_kernel(int groups) {
            return groups == 1 ? normalize<1, silu, pack> : groups == 2 ? normalize<2, silu, pack>
                                                        : groups <= 4   ? normalize<4, silu, pack>
                                                                        : normalize<max_groups, silu, pack>;
        }

        // The normalized input already occupies the interior. Each temporal
        // border reads only that interior, so no blocks depend on other writes.
        static __global__ void fill_border(half* data, int w, int h, int d, const float* previous) {
            const int pw = w + 2, ph = h + 2, plane = pw * ph;
            const int block = blockIdx.x % (d + 2 * h);
            const int c = blockIdx.x / (d + 2 * h);
            auto* base = data + c * (d + 2) * plane;
            if (block < d) {
                auto* frame = base + (block + 1) * plane;
                for (int i = threadIdx.x; i < pw; i += blockDim.x)
                    frame[i] = frame[plane - pw + i] = __float2half(0.f);
                for (int i = threadIdx.x; i < h; i += blockDim.x)
                    frame[(i + 1) * pw] = frame[(i + 2) * pw - 1] = __float2half(0.f);
                return;
            }
            const bool front = block - d < h;
            const int y = (block - d) % h;
            auto* dst = base + (front ? 0 : d + 1) * plane + (y + 1) * pw;
            for (int i = threadIdx.x; i < pw; i += blockDim.x) {
                half v = __float2half(0.f);
                if (i && i <= w)
                    v = front && previous ? __float2half(previous[(c * h + y) * w + i - 1]) : dst[i + (front ? plane : -plane)];
                dst[i] = v;
                if (y == 0)
                    dst[i - pw] = dst[i + h * pw] = __float2half(0.f);
            }
        }

        static bool can_pack(ggml_backend_dev_t, const ggml_tensor* dst, void*) {
            return dst->ne[3] % 4 == 0 && dst->ne[3] <= max_groups * channels_per_warp;
        }

        static ggml_status pack_input(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void*) {
            ggml_ext_gpu_context context;
            if (!cuda_context(execution->backend, &context))
                return GGML_STATUS_FAILED;
            const auto stream = static_cast<CUDAStream>(context.stream);
            const auto* x     = nodes[0]->src[0];
            const auto* prev  = nodes[0]->src[1];
            auto* dst         = static_cast<half*>(nodes[0]->data);
            float eps;
            std::memcpy(&eps, ggml_ext_op_attributes(nodes[0]), sizeof(eps));
            const int channels = int(x->ne[3]), spatial = int(ggml_nelements(x) / channels);
            auto kernel = select_kernel<true, true>((channels + channels_per_warp - 1) / channels_per_warp);
            kernel<<<(spatial + pixels - 1) / pixels, pixels * 32, 0, stream>>>(
                static_cast<const float*>(x->data), dst, spatial, channels, eps, spatial, int(x->ne[0]), int(x->ne[1]));
            if (cuda_last_error() != cuda_success)
                return GGML_STATUS_FAILED;
            const int w = int(x->ne[0]), h = int(x->ne[1]), d = int(x->ne[2]);
            fill_border<<<(d + 2 * h) * channels, 256, 0, stream>>>(dst, w, h, d, prev ? static_cast<const float*>(prev->data) : nullptr);
            return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        static ggml_status execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int count, void*, void*) {
            ggml_ext_gpu_context context;
            if (!cuda_context(execution->backend, &context))
                return GGML_STATUS_FAILED;
            const auto* src    = nodes[0]->src[0];
            const int channels = int(src->ne[0]), spatial = int(src->ne[1]);
            const int groups   = (channels + channels_per_warp - 1) / channels_per_warp;
            const bool slice   = count == sd_pixel_norm_count + 4;
            const int length   = slice ? int(ggml_nelements(nodes[count - 1]) / channels) : spatial;
            const size_t start = slice ? nodes[count - 2]->view_offs / sizeof(float) : 0;
            auto kernel        = count > sd_pixel_norm_count ? select_kernel<true>(groups) : select_kernel<false>(groups);
            float eps;
            std::memcpy(&eps, nodes[2]->op_params, sizeof(eps));
            kernel<<<(length + pixels - 1) / pixels, pixels * 32, 0, static_cast<CUDAStream>(context.stream)>>>(
                static_cast<const float*>(src->data) + start, nodes[count - 1]->data, spatial, channels, eps, length, 0, 0);
            return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
    }

    void register_pixel_norm(ggml_backend_dev_t device) {
        const auto info = cuda_device_info(device);
        if (info.warp_size != 32)
            return;
        const char* disabled = std::getenv("GGML_CUDA_DISABLE_FUSION");
        if (disabled && std::atoi(disabled))
            return;
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.norm_pack3d." SD_CUDA_NAME ".v1";
        desc.op                   = GGML_OP_CUSTOM;
        desc.custom_op            = sd_ggml_norm_pack3d_op();
        desc.supports             = pixel_norm::can_pack;
        desc.execute              = pixel_norm::pack_input;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        desc.custom_op            = nullptr;
        desc.supports             = nullptr;
        desc.op                   = GGML_OP_CONT;
        desc.execute              = pixel_norm::execute;
        desc.name                 = "sd.pixel_norm_slice." SD_CUDA_NAME ".v1";
        desc.match                = pixel_norm::match_slice;
        desc.priority             = 1;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        desc.priority             = 0;
        desc.name                 = "sd.pixel_norm." SD_CUDA_NAME ".v1";
        desc.match                = pixel_norm::match;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }
}
