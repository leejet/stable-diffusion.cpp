#include "core/depth_to_space.h"
#include "runtime.h"

#include <cstdlib>

namespace SD_CUDA_NAMESPACE {
    namespace depth_to_space {
        // The middle reshape determines whether the horizontal or vertical
        // subpixel is the fastest varying component of the input channel.
        template <int r>
        static __global__ void shuffle(const float* src, float* dst, int w, int h, int frames,
                                       int ft, int q, bool horizontal_first) {
            const int row = blockIdx.x;
            const int y   = row / q % h;
            const int z   = row / (h * q);
            const int t   = z / ft % frames;
            const int c   = (z / (ft * frames) * ft + z % ft) * (q * r) + row % q * (horizontal_first ? r : 1);
            const int offset = ((c * frames + t) * h + y) * w;
            const int pitch  = (horizontal_first ? 1 : q) * frames * h * w;
            for (int x = threadIdx.x; x < w; x += blockDim.x) {
                const auto* p = src + offset + x;
                auto* out     = dst + (row * w + x) * r;
#pragma unroll
                for (int i = 0; i < r; ++i)
                    out[i] = p[i * pitch];
            }
        }

        static ggml_status execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void*) {
            ggml_ext_gpu_context context;
            if (!cuda_context(execution->backend, &context))
                return GGML_STATUS_FAILED;
            const auto* src = nodes[0]->src[0];
            auto* dst       = nodes[6];
            const int r = int(nodes[2]->ne[0]), w = int(nodes[2]->ne[1]), q = int(dst->ne[1]), h = int(dst->ne[2]);
            const int threads = w >= 256 ? 256 : (w + 31) / 32 * 32;
            auto kernel = r == 2 ? shuffle<2> : shuffle<4>;
            kernel<<<unsigned(ggml_nelements(dst) / dst->ne[0]), threads, 0, static_cast<CUDAStream>(context.stream)>>>(
                static_cast<const float*>(src->data), static_cast<float*>(dst->data), w, h, int(src->ne[2]),
                int(src->ne[1] / (q * r)), q, nodes[2]->ne[2] == h);
            return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
    }

    void register_depth_to_space(ggml_backend_dev_t device) {
        const char* disabled = std::getenv("GGML_CUDA_DISABLE_FUSION");
        if (disabled && std::atoi(disabled))
            return;
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.depth_to_space." SD_CUDA_NAME ".v1";
        desc.op                   = GGML_OP_CONT;
        desc.match                = [](ggml_backend_dev_t, const ggml_cgraph* graph, int first, void*) {
            return sd_depth_to_space_match(graph, first);
        };
        desc.execute              = depth_to_space::execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }
}
