#define SD_CUDA_VENDOR_HIP 1
#include "hip_wmma_i8.cuh"

namespace sd_hip::wmma_i8::wave64 {
    using Acc = int __attribute__((ext_vector_type(outputs)));
    using F32 = float __attribute__((ext_vector_type(outputs)));

#if defined(__HIP_DEVICE_COMPILE__) && !__has_builtin(__builtin_amdgcn_wmma_i32_16x16x16_iu8_w64_gfx12)
    // Let supported() distinguish the stub from a usable device image.
    constexpr int max_threads = 1;
#else
    constexpr int max_threads = threads;
#endif

    template <Pass pass>
    static __global__ __launch_bounds__(max_threads) void project(const Vec* x, const Vec* w, const float* xs, const F32* ws, F32* dst, int m, int n, unsigned k, Epilogue epilogue) {
#if __has_builtin(__builtin_amdgcn_wmma_i32_16x16x16_iu8_w64_gfx12)
        constexpr int row_tiles = tile / fragment;
        constexpr int col_tiles = block_cols / fragment;
        constexpr int depth     = pack_depth / fragment;
        static_assert(pack_depth % fragment == 0 && depth == sizeof(Vec) / sizeof(int));
        static_assert(fragment * pack_depth == lanes * vector_bytes);
        const int lane    = threadIdx.x % lanes;
        const int wave    = __builtin_amdgcn_readfirstlane(threadIdx.x / lanes);
        // Traverse adjacent columns together when the skip tensor also streams through the epilogue.
        const int2 origin = pass == Pass::BiasResidual ? make_int2(blockIdx.x * block_cols, blockIdx.y * block_rows) : block_origin();
        const int row0    = origin.y + wave * tile;
        const int col0    = origin.x;
        if (row0 >= m)
            return;
        // Keep both panel bases wave-uniform so loads share a scalar address.
        x += row0 * (k / vector_bytes);
        w += col0 * (k / vector_bytes);
        Acc sums[row_tiles][col_tiles] = {};
        Vec a[row_tiles], b[col_tiles];
#pragma unroll
        for (int i = 0; i < row_tiles; ++i)
            a[i] = x[lane + i * lanes];
#pragma unroll
        for (int j = 0; j < col_tiles; ++j)
            b[j] = w[lane + j * lanes];
#pragma unroll 2
        for (unsigned it = 0; it < k / pack_depth; ++it) {
            const int step = it + 1 < k / pack_depth ? lanes : 0;
            x += step * row_tiles;
            w += step * col_tiles;
            __builtin_amdgcn_sched_barrier(0);
            Vec u[row_tiles], v[col_tiles];
#pragma unroll
            for (int i = 0; i < row_tiles; ++i) {
                u[i] = a[i];
                a[i] = x[lane + i * lanes];
            }
#pragma unroll
            for (int j = 0; j < col_tiles; ++j) {
                v[j] = b[j];
                b[j] = w[lane + j * lanes];
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int t = 0; t < depth; ++t) {
#pragma unroll
                for (int i = 0; i < row_tiles; ++i) {
#pragma unroll
                    for (int j = 0; j < col_tiles; ++j)
                        sums[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w64_gfx12(true, v[j][t], true, u[i][t], sums[i][j], false);
                }
            }
        }

        const int col = col0 / (is_swiglu<pass> ? 2 * outputs : outputs) + quarter(lane);
#pragma unroll
        for (int i = 0; i < row_tiles; ++i) {
            const int row = row0 + i * fragment + lane % fragment;
            if (row < m)
                store<pass>(sums[i], ws, dst, row, col, n, xs[row], epilogue);
        }
#elif defined(__HIP_DEVICE_COMPILE__)
        __builtin_trap();
#endif
    }

    bool supported() {
        hipFuncAttributes attr{};
        return hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(project<Pass::Dense>)) == hipSuccess && attr.maxThreadsPerBlock >= threads;
    }

    ggml_status launch(CUDAStream stream, Pass pass, const Vec* x, const Vec* w, const float* xs, const void* ws, void* dst, int m, int n, int k, Epilogue epilogue) {
        auto kernel = pass == Pass::BiasResidual ? project<Pass::BiasResidual> :
                      pass == Pass::SwigluBias   ? project<Pass::SwigluBias> :
                      pass == Pass::DenseBias    ? project<Pass::DenseBias> :
                      pass == Pass::Swiglu       ? project<Pass::Swiglu> :
                      pass == Pass::Residual     ? project<Pass::Residual> : project<Pass::Dense>;
        kernel<<<project_grid(m, n), threads, 0, stream>>>(x, w, xs, static_cast<const F32*>(ws), static_cast<F32*>(dst), m, n, k, epilogue);
        return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }
}
