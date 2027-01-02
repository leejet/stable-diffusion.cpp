#define SD_CUDA_VENDOR_HIP 1
#include "hip_wmma.cuh"

namespace sd_hip {
    namespace conv2d {
        using namespace wmma;
        using Vec = _Float16 __attribute__((ext_vector_type(block_elements)));

        constexpr int side = 3;
        constexpr int taps = side * side;

        static bool supports(ggml_backend_dev_t, const ggml_tensor* dst, void*) {
            const auto* w = dst->src[0];
            const auto* x = dst->src[1];
            const auto* p = dst->op_params;
            return w->type == GGML_TYPE_F16 && x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(w) && ggml_is_contiguous(x) && ggml_is_contiguous(dst) && !dst->view_src &&
                   aligned(w, alignof(Vec)) && aligned(dst, alignof(Acc)) && !ggml_is_empty(x) && !ggml_is_empty(dst) &&
                   w->ne[0] == side && w->ne[1] == side && w->ne[2] == x->ne[2] &&
                   p[0] == 1 && p[1] == 1 && p[2] == side / 2 && p[3] == side / 2 && p[4] == 1 && p[5] == 1 && !p[6] &&
                   x->ne[0] % fragment == 0 && x->ne[0] * x->ne[1] % panel_rows == 0 &&
                   w->ne[2] % fragment == 0 && w->ne[3] % panel_rows == 0 &&
                   w->ne[2] / fragment <= max_grid_yz && w->ne[3] / fragment <= max_grid_yz && x->ne[1] + side - 1 <= max_grid_yz &&
                   ggml_nelements(w) <= INT_MAX && ggml_nelements(x) <= INT_MAX && ggml_nelements(dst) <= INT_MAX &&
                   (x->ne[0] + side - 1) * (x->ne[1] + side - 1) * x->ne[2] <= INT_MAX;
        }

        static __global__ void image_pack(const float* src, Vec* packed, int width, int height) {
            const int pitch = width + side - 1;
            const int x     = blockIdx.x * wave32::lanes + threadIdx.x % wave32::lanes;
            const int y     = blockIdx.y;
            if (x >= pitch)
                return;
            const int part = threadIdx.x / wave32::lanes;
            const int c    = blockIdx.z * fragment + part * block_elements;
            Vec v          = {};
            if (x > 0 && x <= width && y > 0 && y <= height) {
#pragma unroll
                for (int j = 0; j < block_elements; j++)
                    v[j] = src[((c + j) * height + y - 1) * width + x - 1];
            }
            packed[((blockIdx.z * (height + side - 1) + y) * pitch + x) * blocks_per_row + part] = v;
        }

        constexpr int filter_threads = fragment * pack_blocks;

        static __global__ void filter_pack(const Vec* src, Block* packed, int ic) {
#ifdef SD_HIP_WMMA_16
            // Coalesce reads across input channels and writes across output channels.
            __shared__ Vec tile[fragment][pack_blocks + 1][taps];
            const int row   = threadIdx.x / pack_blocks;
            const int col   = threadIdx.x % pack_blocks;
            const int out   = blockIdx.y * fragment;
            const int chan  = blockIdx.x * pack_blocks;
            const int depth = ic / block_elements;
#pragma unroll
            for (int t = 0; t < taps; ++t) {
                const int i = t * pack_blocks + col;
                if (i < (depth - chan) * taps)
                    tile[row][i / taps][i % taps] = src[((out + row) * depth + chan) * taps + i];
            }
            __syncthreads();
            const int r = threadIdx.x % fragment;
            const int c = threadIdx.x / fragment;
            if (chan + c >= depth)
                return;
#pragma unroll
            for (int t = 0; t < taps; ++t) {
                Vec v;
#pragma unroll
                for (int j = 0; j < block_elements; ++j)
                    v[j] = tile[r][c][(j * taps + t) / block_elements][(j * taps + t) % block_elements];
                packed[panel(out + r, ((chan + c) / blocks_per_row * taps + t) * fragment + c % blocks_per_row * block_elements, ic * taps)] = __builtin_bit_cast(Block, v);
            }
#elif defined(__HIP_DEVICE_COMPILE__)
            __builtin_trap();
#endif
        }

        static bool wmma_available(const ggml_ext_gpu_device_info& info) {
            int previous;
            if (info.warp_size != wave32::lanes || hipGetDevice(&previous) != hipSuccess || hipSetDevice(info.device) != hipSuccess)
                return false;
            // The stub compiled without the native wave32 instruction has no shared tile.
            hipFuncAttributes attr{};
            const auto status = hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(filter_pack));
            return hipSetDevice(previous) == hipSuccess && status == hipSuccess && attr.sharedSizeBytes &&
                   attr.sharedSizeBytes <= info.shared_memory && attr.maxThreadsPerBlock >= filter_threads;
        }

        static __global__ __launch_bounds__(wave32::lanes) void convolve(const Vec* __restrict__ src, const Block* __restrict__ weights, Acc* dst, int width, int height, int ic) {
#ifdef SD_HIP_WMMA_16
            const int lane          = threadIdx.x;
            const int pos           = blockIdx.x * panel_rows;
            const int oc            = blockIdx.y * panel_rows;
            const int pitch         = width + side - 1;
            const int spatial       = pitch * (height + side - 1);
            const int pixels        = width * height;
            using Half              = _Float16 __attribute__((ext_vector_type(sizeof(Operand) / sizeof(short))));
            constexpr bool prefetch = operand_lanes == wave32::lanes;
            constexpr int parts     = operand_lanes / fragment;
            weights += oc * (ic / block_elements) * taps + lane % operand_lanes;
            const auto* image = reinterpret_cast<const Half*>(src) + lane % operand_lanes / fragment;
            // gfx11 accumulators hold even/odd positions. Permute the input positions
            // within each scanline so both half-waves can store consecutive outputs.
            const int offset = operand_lanes == fragment ? wave32::half_wave_index(lane % fragment) : lane % fragment;
            const Half* ptrs[fragments];
#pragma unroll
            for (int i = 0; i < fragments; ++i) {
                const int p = pos + i * fragment + offset;
                ptrs[i]     = image + ((p / width) * pitch + p % width) * parts;
            }
            Acc sums[fragments][fragments] = {};
            Half a[fragments], b[fragments];
            const auto load = [&](int c, int t) {
#pragma unroll
                for (int j = 0; j < fragments; ++j) {
                    const auto* w = weights + (c * taps + t) * blocks_per_panel + j * blocks_per_fragment;
                    a[j]          = __builtin_bit_cast(Half, load_operand(w));
                    b[j]          = ptrs[j][(c * spatial + (t / side) * pitch + t % side) * parts];
                }
            };
            if constexpr (prefetch)
                load(0, 0);
#pragma nounroll
            for (int c = 0; c < ic / fragment; ++c) {
#pragma unroll
                for (int t = 0; t < taps; ++t) {
                    __builtin_amdgcn_sched_barrier(0);
                    if constexpr (!prefetch)
                        load(c, t);
                    Half u[fragments], v[fragments];
#pragma unroll
                    for (int i = 0; i < fragments; ++i) {
                        u[i] = a[i];
                        v[i] = b[i];
                    }
                    if constexpr (prefetch) {
                        if (t + 1 < taps)
                            load(c, t + 1);
                        else
                            load(c + 1 < ic / fragment ? c + 1 : 0, 0);
                        __builtin_amdgcn_sched_barrier(0);
                    }
#pragma unroll
                    for (int i = 0; i < fragments; ++i)
#pragma unroll
                        for (int j = 0; j < fragments; ++j)
#ifdef SD_HIP_WMMA_16_REPLICATE
                            sums[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(v[j], u[i], sums[i][j]);
#else
                            sums[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v[j], u[i], sums[i][j]);
#endif
                }
            }
#pragma unroll
            for (int i = 0; i < fragments; ++i)
#pragma unroll
                for (int j = 0; j < fragments; ++j)
                    dst[((oc + i * fragment + lane % fragment) * pixels + pos + j * fragment) / block_elements + lane / fragment] = sums[i][j];
#elif defined(__HIP_DEVICE_COMPILE__)
            __builtin_trap();
#endif
        }

        static ggml_status execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void*) {
            ggml_ext_gpu_context context;
            if ((!execution->workspace && !execution->scratch) || !cuda_context(execution->backend, &context))
                return GGML_STATUS_FAILED;
            const auto stream = static_cast<CUDAStream>(context.stream);
            auto* weights     = static_cast<Block*>(execution->scratch ? execution->scratch->data : ggml_backend_buffer_get_base(execution->workspace));
            auto* dst         = nodes[0];
            const auto* w     = static_cast<const Vec*>(dst->src[0]->data);
            const auto* x     = static_cast<const float*>(dst->src[1]->data);
            auto* y           = static_cast<Acc*>(dst->data);
            const int width = int(dst->ne[0]), height = int(dst->ne[1]), positions = width * height;
            const int ic = int(dst->src[1]->ne[2]), oc = int(dst->ne[2]);
            auto* data = reinterpret_cast<Vec*>(weights + ic * oc * taps / block_elements);
            const dim3 filters((ic + pack_depth - 1) / pack_depth, oc / fragment);
            const dim3 image((width + side - 1 + wave32::lanes - 1) / wave32::lanes, height + side - 1, ic / fragment);
            const dim3 output(positions / panel_rows, oc / panel_rows);
            filter_pack<<<filters, filter_threads, 0, stream>>>(w, weights, ic);
            if (cuda_last_error() != cuda_success)
                return GGML_STATUS_FAILED;
            for (int b = 0; b < dst->ne[3]; ++b) {
                image_pack<<<image, wave32::lanes * blocks_per_row, 0, stream>>>(x + b * ic * positions, data, width, height);
                if (cuda_last_error() != cuda_success)
                    return GGML_STATUS_FAILED;
                convolve<<<output, wave32::lanes, 0, stream>>>(data, weights, y + b * oc * positions / block_elements, width, height, ic);
                if (cuda_last_error() != cuda_success)
                    return GGML_STATUS_FAILED;
            }
            return GGML_STATUS_SUCCESS;
        }
    }

    void register_conv2d(ggml_backend_dev_t device) {
        const auto info      = cuda_device_info(device);
        const char* disabled = std::getenv("GGML_CUDA_DISABLE_FUSION");
        if ((disabled && std::atoi(disabled)) || !conv2d::wmma_available(info))
            return;
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.conv2d_f16.hip.v1";
        desc.op                   = GGML_OP_CONV_2D;
        desc.supports             = conv2d::supports;
        desc.prepare              = [](ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* workspace, void*) {
            const auto* x = nodes[0]->src[1];
            *workspace    = ggml_nbytes(nodes[0]->src[0]) + (x->ne[0] + conv2d::side - 1) * (x->ne[1] + conv2d::side - 1) * x->ne[2] * sizeof(half);
            return GGML_STATUS_SUCCESS;
        };
        desc.destroy = [](void*, void*) {};
        desc.execute = conv2d::execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE | GGML_EXT_KERNEL_GRAPH_SCRATCH));
    }
}
