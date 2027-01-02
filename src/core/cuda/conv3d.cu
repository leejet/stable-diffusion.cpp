#include "core/ggml_extensions.h"
#include "runtime.h"

#include <climits>
#include <cstdlib>
#include <cstring>
#include <map>

#if defined(SD_CUDA_VENDOR_HIP)
#if __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12)
#define SD_CONV3D_WMMA
#elif __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32)
#define SD_CONV3D_WMMA
#define SD_CONV3D_REPLICATE
#endif
#endif

namespace SD_CUDA_NAMESPACE {
    namespace conv3d {
        constexpr int side   = 3;
        constexpr int taps   = side * side * side;
        constexpr int tile   = 64;
        constexpr int warps  = 4;
        constexpr int mma_k  = 16;
        constexpr int tile_k = side * mma_k;
        constexpr int vector = sizeof(int4) / sizeof(half);
        static_assert(tile % mma_k == 0 && mma_k % vector == 0);

        struct Config {
            int split_target;
            bool wide;
        };

        static bool supports(ggml_backend_dev_t, const ggml_tensor* dst, void* user_data) {
            const auto* w    = dst->src[0];
            const auto* x    = dst->src[1];
            const bool fused = dst->op == GGML_OP_CUSTOM;
            const auto* p    = dst->op_params;
            if (!fused && (p[0] != 1 || p[1] != 1 || p[2] != 1 || p[6] != 1 || p[7] != 1 || p[8] != 1 ||
                           p[3] < 0 || p[4] < 0 || p[5] < 0))
                return false;
            const bool packed = fused && x->type == GGML_TYPE_F16;
            if (w->type != GGML_TYPE_F16 || (!packed && x->type != GGML_TYPE_F32) || dst->type != GGML_TYPE_F32 ||
                w->ne[0] != side || w->ne[1] != side || w->ne[2] != side ||
                !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(dst) ||
                (w->data ? uintptr_t(w->data) : w->view_offs) % alignof(int4) ||
                ggml_is_empty(x) || ggml_is_empty(dst) || dst->ne[0] % 2 ||
                ggml_nelements(w) > INT_MAX || ggml_nelements(dst) > INT_MAX)
                return false;

            const int64_t oc    = fused ? dst->src[2]->ne[0] : p[11];
            const int64_t ic    = fused ? w->ne[3] / oc : p[9];
            const int64_t batch = fused ? x->ne[3] / ic : p[10];
            if (ic <= 0 || oc <= 0 || batch <= 0 || batch > max_grid_yz || oc > tile * max_grid_yz ||
                ic % mma_k || w->ne[3] != ic * oc || x->ne[3] != ic * batch || dst->ne[3] != oc * batch)
                return false;
            int64_t padded = x->ne[3];
            for (int i = 0; i < 3; ++i) {
                const auto size = x->ne[i] + 2LL * (packed ? 0 : fused ? side / 2
                                                                       : p[3 + i]);
                if (size != dst->ne[i] + side - 1 || size > INT_MAX / padded)
                    return false;
                padded *= size;
            }
            // Leave split-K launches to native Conv3D to preserve its reduction order.
            const auto positions          = ggml_nelements(dst) / dst->ne[3];
            const auto blocks             = ((positions + tile - 1) / tile) * ((oc + tile - 1) / tile) * batch;
            const int native_split_target = static_cast<const Config*>(user_data)->split_target;
            return blocks >= native_split_target;
        }

        static size_t padded_size(const ggml_tensor* dst) {
            if (dst->src[1]->type == GGML_TYPE_F16)
                return 0;
            return (dst->ne[0] + side - 1) * (dst->ne[1] + side - 1) * (dst->ne[2] + side - 1) * dst->src[1]->ne[3];
        }

#if defined(SD_CUDA_VENDOR_HIP)
        static size_t weight_vectors(const ggml_tensor* dst) {
            const int64_t oc = dst->op == GGML_OP_CUSTOM ? dst->src[2]->ne[0] : dst->op_params[11];
            return (oc + tile - 1) / tile * tile * (ggml_nelements(dst->src[0]) / oc / vector);
        }

        // Interleave channels within each panel. A wave can then load its WMMA
        // weight fragments directly without staging them through shared memory.
        static __global__ void pack_weights(const int4* src, int4* dst, int columns, int oc) {
            constexpr int edge = mma_k;
            __shared__ int4 values[edge][edge + 1];
            const int x = threadIdx.x, y = threadIdx.y;
            const int col = blockIdx.x / (tile / edge) * edge;
            const int row = blockIdx.y * tile + blockIdx.x % (tile / edge) * edge;
            values[y][x]  = row + y < oc && col + x < columns ? src[(row + y) * columns + col + x] : make_int4(0, 0, 0, 0);
            __syncthreads();
            if (col + y < columns)
                dst[(size_t(row / tile) * columns + col + y) * tile + row % tile + x] = values[x][y];
        }
#endif

        template <bool repeat>
        static __global__ void pack(const float* src, half* out, int w, int h, int d, int px, int py, int pz, int count, const float* previous) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            const int pw = w + 2 * px, ph = h + 2 * py, pd = d + 2 * pz;
            const int x = i % pw - px, y = i / pw % ph - py, t = i / (pw * ph) % pd - pz;
            const int z = repeat ? min(max(t, 0), d - 1) : t;
            const int c = i / (pw * ph * pd);
            float value = 0.f;
            if (unsigned(x) < w && unsigned(y) < h && unsigned(z) < d)
                value = repeat && t < 0 && previous ? previous[(c * h + y) * w + x] : src[((c * d + z) * h + y) * w + x];
            out[i] = __float2half(value);
        }

        template <int channels, bool add = false>
        static __global__ void convolve(const half* __restrict__ x, const int4* __restrict__ w, const float* bias, float* __restrict__ y, int width, int height, int depth, int ic, int oc, const float* residual) {
#if __CUDA_ARCH__ >= 800 || defined(SD_CONV3D_WMMA)
            // Each pair of warps covers half the output channels. Pad shared
            // rows to rotate the bank layout while retaining vector alignment.
            constexpr int groups = channels / (2 * mma_k);
#ifdef SD_CONV3D_WMMA
            using Quad    = _Float16 __attribute__((ext_vector_type(4)));
            using Samples = _Float16 __attribute__((ext_vector_type(4), aligned(4)));
            __shared__ Quad b[tile_k / 4][tile + 4];
#else
            __shared__ int4 a[channels][tile_k / vector + 1];
            __shared__ __align__(16) half2 b[tile_k][(tile + vector) / 2];
#endif
            const int lane = threadIdx.x, warp = threadIdx.y;
            const int m = blockIdx.y * channels, n = blockIdx.x * tile;
            const int wm = warp / 2 * (channels / 2), wn = warp % 2 * 32;
            const int pw = width + side - 1, ph = height + side - 1, pd = depth + side - 1;
            const int positions = width * height * depth;
            const int pos       = min(n + 2 * lane, positions - 2);
            const int base      = (pos / (width * height) * ph + pos / width % height) * pw + pos % width;
            const int k_end     = ic * taps;
#ifdef SD_CONV3D_WMMA
            constexpr int fragments = 2, outputs = 8;
            using Acc      = float __attribute__((ext_vector_type(outputs)));
            using HalfFrag = _Float16 __attribute__((ext_vector_type(8)));
#ifdef SD_CONV3D_REPLICATE
            using Frag = _Float16 __attribute__((ext_vector_type(16)));
#else
            using Frag = HalfFrag;
#endif
            Acc acc[2][fragments] = {};
#else
            constexpr int fragments = 4, outputs = 4;
            float acc[groups][fragments][outputs] = {};
#endif
            for (int k = 0; k < k_end; k += tile_k) {
#ifndef SD_CONV3D_WMMA
#pragma unroll
                for (int i = warp * 32 + lane; i < channels * tile_k / vector; i += warps * 32) {
                    const int row = i / (tile_k / vector), col = i % (tile_k / vector);
                    a[row][col] = m + row < oc ? w[((m + row) * k_end + k) / vector + col] : make_int4(0, 0, 0, 0);
                }
#endif
                // Each warp shares filter offsets. Two adjacent outputs reuse the middle
                // pair of samples across the three horizontal taps.
                constexpr int rows = tile_k / (warps * side);
#ifdef SD_CONV3D_WMMA
                const int r      = k / side + warp * rows + lane % rows;
                const int offset = (((blockIdx.z * ic + r / (side * side)) * pd + r / side % side) * ph + r % side) * pw;
                // Four adjacent tap rows give twelve values per pixel. Store them as
                // three contiguous quads so each WMMA operand needs only vector reads.
                static_assert(rows == 4);
                Quad samples[rows];
#pragma unroll
                for (int i = 0; i < rows; ++i) {
                    samples[i] = *reinterpret_cast<const Samples*>(x + base + cuda_shuffle(offset, i));
                }
#pragma unroll
                for (int p = 0; p < 2; ++p) {
#pragma unroll
                    for (int i = 0; i < side; ++i) {
                        Quad values;
#pragma unroll
                        for (int l = 0; l < 4; ++l)
                            values[l] = samples[(4 * i + l) / side][(4 * i + l) % side + p];
                        b[warp * side + i][2 * lane + p] = values;
                    }
                }
#else
                const int r      = k / side + lane % rows * warps + warp;
                const int offset = (((blockIdx.z * ic + r / (side * side)) * pd + r / side % side) * ph + r % side) * pw;
#pragma unroll
                for (int i = 0; i < rows; ++i) {
                    const int t      = (i * warps + warp) * side;
                    const auto* pair = reinterpret_cast<const half2*>(x + base + cuda_shuffle(offset, i));
                    const half2 ab = pair[0], cd = pair[1];
                    b[t][lane]     = ab;
                    b[t + 1][lane] = __halves2half2(__high2half(ab), __low2half(cd));
                    b[t + 2][lane] = cd;
                }
#endif
                __syncthreads();
#pragma unroll
                for (int t = 0; t < tile_k; t += mma_k) {
#ifdef SD_CONV3D_WMMA
                    Frag u[2], v[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int channel   = wm + i * 16 + lane % 16;
                        const auto* weights = w + size_t(m) * (k_end / vector) + size_t((k + t) / vector) * tile + channel;
#ifdef SD_CONV3D_REPLICATE
                        // gfx11 needs identical K fragments in both half waves.
                        const auto lo   = __builtin_bit_cast(HalfFrag, weights[0]);
                        const auto hi   = __builtin_bit_cast(HalfFrag, weights[tile]);
                        u[i]            = __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
                        const int start = t, length = mma_k;
#else
                        u[i]            = __builtin_bit_cast(Frag, weights[lane / 16 * tile]);
                        const int start = t + lane / 16 * vector, length = vector;
#endif
                        const int pixel = wn + i * 16 + lane % 16;
#pragma unroll
                        for (int l = 0; l < length; ++l)
                            v[i][l] = b[(start + l) / 4][pixel][l % 4];
                    }
#pragma unroll
                    for (int i = 0; i < 2; ++i)
#pragma unroll
                        for (int j = 0; j < 2; ++j)
#ifdef SD_CONV3D_REPLICATE
                            acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(v[j], u[i], acc[i][j]);
#else
                            acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v[j], u[i], acc[i][j]);
#endif
#else
                    unsigned u[groups][4], v[2][4];
#pragma unroll
                    for (int i = 0; i < groups; ++i) {
                        const auto* pa = &a[wm + 16 * i + lane % 16][t / vector + lane / 16];
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                     : "=r"(u[i][0]), "=r"(u[i][1]), "=r"(u[i][2]), "=r"(u[i][3])
                                     : "r"(unsigned(__cvta_generic_to_shared(pa))));
                    }
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const auto* pb = &b[t + lane % 16][(wn + 16 * i + vector * (lane / 16)) / 2];
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                                     : "=r"(v[i][0]), "=r"(v[i][1]), "=r"(v[i][2]), "=r"(v[i][3])
                                     : "r"(unsigned(__cvta_generic_to_shared(pb))));
                    }
#pragma unroll
                    for (int i = 0; i < groups; ++i) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            auto& c = acc[i][j];
                            asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                                : "r"(u[i][0]), "r"(u[i][1]), "r"(u[i][2]), "r"(u[i][3]),
                                  "r"(v[j / 2][2 * (j % 2)]), "r"(v[j / 2][2 * (j % 2) + 1]));
                        }
                    }
#endif
                }
                __syncthreads();
            }
#pragma unroll
            for (int i = 0; i < groups; ++i) {
#pragma unroll
                for (int j = 0; j < fragments; ++j) {
#pragma unroll
#ifdef SD_CONV3D_WMMA
                    for (int l = 0; l < outputs; ++l) {
                        const int channel = m + wm + i * 16 + lane % 16;
#ifdef SD_CONV3D_REPLICATE
                        const int pixel = n + wn + j * 16 + l * 2 + lane / 16;
#else
                        const int pixel = n + wn + j * 16 + lane / 16 * 8 + l;
#endif
                        if (channel < oc && pixel < positions) {
                            const int index = (blockIdx.z * oc + channel) * positions + pixel;
                            const float sum = bias ? acc[i][j][l] + bias[channel] : acc[i][j][l];
                            y[index]        = add ? sum + residual[index] : sum;
                        }
                    }
#else
                    for (int l = 0; l < outputs; l += 2) {
                        const int channel = m + wm + 16 * i + lane / 4 + 8 * (l / 2);
                        const int pixel   = n + wn + 8 * j + 2 * (lane % 4);
                        if (channel < oc && pixel < positions) {
                            const int index = (blockIdx.z * oc + channel) * positions + pixel;
                            float2 sum      = make_float2(acc[i][j][l], acc[i][j][l + 1]);
                            if (bias) {
                                sum.x += bias[channel];
                                sum.y += bias[channel];
                            }
                            if (add) {
                                sum.x += residual[index];
                                sum.y += residual[index + 1];
                            }
                            if (uintptr_t(y) % alignof(float2) == 0)
                                *reinterpret_cast<float2*>(y + index) = sum;
                            else
                                memcpy(y + index, &sum, sizeof(sum));
                        }
                    }
#endif
                }
            }
#endif
        }

        constexpr int wave_width = 32;
        constexpr int pack_width = sizeof(float4) / sizeof(float);

        // One block shares the row and frame offsets. The left pad shifts
        // stores by a half, so the packed destination need not be vector-aligned.
        static __global__ void pack_rows(const float* src, half* out, int w, int h, int d, const float* previous) {
            const int row = blockIdx.x;
            const int pw = w + 2, ph = h + 2, pd = d + 2;
            const int y = row % ph - 1, t = row / ph % pd - 1, c = row / ph / pd;
            const int z        = min(max(t, 0), d - 1);
            const float* frame = previous && t < 0 ? previous + c * h * w : src + (c * d + z) * h * w;
            half* dst          = out + row * pw;
            for (int x = threadIdx.x * pack_width; x < w; x += blockDim.x * pack_width) {
                float values[pack_width] = {};
                if (unsigned(y) < h)
                    memcpy(values, frame + y * w + x, sizeof(values));
                half packed[pack_width];
#pragma unroll
                for (int i = 0; i < pack_width; ++i)
                    packed[i] = __float2half(values[i]);
                memcpy(dst + x + 1, packed, sizeof(packed));
            }
            if (threadIdx.x == 0) {
                dst[0]      = __float2half(0.f);
                dst[pw - 1] = __float2half(0.f);
            }
        }

#if defined(SD_CUDA_VENDOR_HIP)
        constexpr int wave_edge    = 2 * wave_width;  // Two horizontal pixels per lane.
        constexpr int waves_across = 2;
        constexpr int wide_tile    = waves_across * wave_edge;
        static_assert(warps == waves_across * waves_across);

        template <int channels, bool add = false>
        static __global__ void convolve_wide(const half* __restrict__ x, const int4* __restrict__ w, const float* bias, float* y, int width, int height, int depth, int ic, int oc, const float* residual) {
#if defined(SD_CONV3D_WMMA) && !defined(SD_CONV3D_REPLICATE)
            constexpr int wave_channels = channels / waves_across;
            constexpr int groups        = wave_channels / mma_k;
            constexpr int fragments     = wave_edge / mma_k;
            constexpr int rows          = tile_k / side / waves_across;
            constexpr int offsets       = side * side;
            constexpr int step          = tile_k / side;
            // Leave room for the larger accumulator when a wave owns a full panel.
            constexpr int prefetch = tile_k / mma_k - (wave_channels == tile);
            constexpr int pair     = 2;
            constexpr int samples  = side + pair - 1;
            static_assert(step + offsets - 1 <= wave_width && wave_edge == pair * wave_width);
            static_assert(rows * side % vector == 0 && mma_k == 2 * vector && samples == 4);
            static_assert((channels == tile || channels == tile * waves_across) && wave_channels % mma_k == 0);

            using Samples = unsigned __attribute__((ext_vector_type(2), aligned(4)));
            using Bits    = unsigned __attribute__((ext_vector_type(4)));
            using Frag    = _Float16 __attribute__((ext_vector_type(vector)));
            using Acc     = float __attribute__((ext_vector_type(vector)));
            __shared__ Frag b[tile_k / vector][wide_tile];
            Acc acc[groups][fragments] = {};

            const int lane = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(threadIdx.y);
            const int wm = wave / waves_across, wn = wave % waves_across;
            const int m = blockIdx.y * channels + wm * wave_channels, n = blockIdx.x * wide_tile + wn * wave_edge;
            const int positions = width * height * depth;
            const int pos       = min(int(blockIdx.x) * wide_tile + wm * wave_edge + pair * lane, positions - pair);
            const unsigned pw = width + side - 1, ph = height + side - 1, pd = depth + side - 1;
            const unsigned base   = ((pos / (width * height) * ph + pos / width % height) * pw + pos % width) * sizeof(half);
            const unsigned stride = pd * ph * pw * sizeof(half);
            // A step visits 16 consecutive filter rows, starting anywhere among the
            // nine rows of a channel. Keep their byte offsets in the wave's lanes.
            const unsigned lut  = ((lane / offsets * pd + lane / side % side) * ph + lane % side) * pw * sizeof(half);
            const int first     = wn * rows;
            unsigned plane      = blockIdx.z * ic * stride;
            int row             = 0;
            const int k_end     = ic * taps;
            const auto* weights = w + size_t(m / tile * tile) * (k_end / vector) + m % tile + lane / mma_k * tile + lane % mma_k;
            for (int k = 0; k < k_end; k += tile_k) {
                Frag early[prefetch][groups];
#pragma unroll
                for (int t = 0; t < prefetch; ++t)
#pragma unroll
                    for (int i = 0; i < groups; ++i)
                        early[t][i] = __builtin_bit_cast(Frag, weights[(size_t(k) + t * mma_k) / vector * tile + i * mma_k]);
                Samples input[rows];
#pragma unroll
                for (int i = 0; i < rows; ++i) {
                    const unsigned byte = base + __builtin_amdgcn_readlane(plane + lut, row + first + i);
                    input[i]            = *reinterpret_cast<const Samples*>(reinterpret_cast<const char*>(x) + byte);
                }
                constexpr int wrap = offsets - step % offsets;
                plane += stride * (step / offsets + (row >= wrap));
                row = row >= wrap ? row - wrap : row + step % offsets;

                // Preserve the native tap order. Each pair of pixels shares four
                // samples per row. Join nonadjacent halfwords with a byte permute.
#pragma unroll
                for (int p = 0; p < pair; ++p) {
#pragma unroll
                    for (int i = 0; i < rows * side / vector; ++i) {
                        Bits bits;
#pragma unroll
                        for (int j = 0; j < vector / 2; ++j) {
                            const int tap    = i * vector + j * 2;
                            const int lo     = tap / side * samples + tap % side + p;
                            const int hi     = (tap + 1) / side * samples + (tap + 1) % side + p;
                            const auto lower = input[lo / samples][lo % samples / 2];
                            const auto upper = input[hi / samples][hi % samples / 2];
                            // Select bytes 0,1 from lower and 4,5 from upper, shifted by a half if needed.
                            const unsigned select = 0x05040100u + (lo % 2) * 0x0202u + (hi % 2) * 0x02020000u;
                            bits[j]               = lo % 2 == 0 && hi == lo + 1 ? lower : __builtin_amdgcn_perm(upper, lower, select);
                        }
                        b[wn * (rows * side / vector) + i][wm * wave_edge + pair * lane + p] = __builtin_bit_cast(Frag, bits);
                    }
                }
                // Both barriers need an LDS fence. Global inputs are read-only.
                __barrier(__CLK_LOCAL_MEM_FENCE);
#pragma unroll
                for (int t = 0; t < tile_k / mma_k; ++t) {
                    Frag u[groups], v[fragments];
#pragma unroll
                    for (int i = 0; i < groups; ++i)
                        u[i] = t < prefetch ? early[t][i] : __builtin_bit_cast(Frag, weights[(size_t(k) + t * mma_k) / vector * tile + i * mma_k]);
#pragma unroll
                    for (int j = 0; j < fragments; ++j)
                        v[j] = b[t * (mma_k / vector) + lane / mma_k][wn * wave_edge + j * mma_k + lane % mma_k];
#pragma unroll
                    for (int i = 0; i < groups; ++i)
#pragma unroll
                        for (int j = 0; j < fragments; ++j)
                            acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v[j], u[i], acc[i][j]);
                }
                __barrier(__CLK_LOCAL_MEM_FENCE);
            }
#pragma unroll
            for (int i = 0; i < groups; ++i) {
                const int channel = m + i * mma_k + lane % mma_k;
                if (channels == tile && channel >= oc)
                    continue;
#pragma unroll
                for (int j = 0; j < fragments; ++j) {
                    const int pixel = n + j * mma_k + lane / mma_k * vector;
                    if (pixel < positions) {
                        const int index = (blockIdx.z * oc + channel) * positions + pixel;
                        Acc sum         = bias ? acc[i][j] + bias[channel] : acc[i][j];
                        if (add) {
                            Acc skip;
                            __builtin_memcpy(&skip, residual + index, sizeof(skip));
                            sum += skip;
                        }
                        __builtin_memcpy(y + index, &sum, sizeof(sum));
                    }
                }
            }
#endif
        }
#endif

        static ggml_status execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int n_nodes, void*, void* user_data) {
            ggml_ext_gpu_context context;
            if (!cuda_context(execution->backend, &context))
                return GGML_STATUS_FAILED;
            const auto stream    = static_cast<CUDAStream>(context.stream);
            void* scratch        = execution->scratch ? execution->scratch->data : execution->workspace ? ggml_backend_buffer_get_base(execution->workspace)
                                                                                                        : nullptr;
            auto* dst            = nodes[0];
            const auto* x        = dst->src[1];
            const auto* w        = dst->src[0];
            const bool fused     = dst->op == GGML_OP_CUSTOM;
            const auto* p        = dst->op_params;
            const int oc         = fused ? int(dst->src[2]->ne[0]) : p[11];
            const int ic         = int(w->ne[3] / oc);
            const int batch      = int(x->ne[3] / ic);
            const int count      = int(padded_size(dst));
            const auto* previous = fused && dst->src[3] ? static_cast<const float*>(dst->src[3]->data) : nullptr;
            const auto* src      = static_cast<const float*>(x->data);
            const int width = int(x->ne[0]), height = int(x->ne[1]), depth = int(x->ne[2]);
            constexpr int threads = 256;
            // A prepacked input lives in the graph. Only HIP still needs scratch for weights.
            auto* tmp = count ? static_cast<half*>(scratch) : static_cast<half*>(x->data);
            if (!tmp)
                return GGML_STATUS_FAILED;
#if defined(SD_CUDA_VENDOR_HIP)
            if (!scratch)
                return GGML_STATUS_FAILED;
#endif
            if (count) {
                if (fused && width % pack_width == 0) {
                    const int lanes = (width / pack_width + wave_width - 1) / wave_width * wave_width;
                    const int block = lanes < threads ? lanes : threads;
                    pack_rows<<<count / (width + 2), block, 0, stream>>>(src, tmp, width, height, depth, previous);
                } else {
                    const auto padding = fused ? pack<true> : pack<false>;
                    padding<<<(unsigned(count) + threads - 1) / threads, threads, 0, stream>>>(
                        src, tmp, width, height, depth, fused ? 1 : p[3], fused ? 1 : p[4], fused ? 1 : p[5], count, previous);
                }
                if (cuda_last_error() != cuda_success)
                    return GGML_STATUS_FAILED;
            }

            const auto* weights = static_cast<const int4*>(w->data);
#if defined(SD_CUDA_VENDOR_HIP)
            auto* packed      = reinterpret_cast<int4*>(static_cast<half*>(scratch) + count);
            const int columns = ic * taps / vector;
            const dim3 panels(((columns + mma_k - 1) / mma_k) * (tile / mma_k), (oc + tile - 1) / tile);
            pack_weights<<<panels, dim3(mma_k, mma_k), 0, stream>>>(weights, packed, columns, oc);
            if (cuda_last_error() != cuda_success)
                return GGML_STATUS_FAILED;
            weights = packed;
#endif
            const auto positions = ggml_nelements(dst) / dst->ne[3];
            const auto* residual = n_nodes == 2 ? static_cast<const float*>(nodes[1]->src[1]->data) : nullptr;
#if defined(SD_CUDA_VENDOR_HIP)
            if (static_cast<const Config*>(user_data)->wide && positions % vector == 0) {
                constexpr int full = tile * waves_across;
                const int channels = oc % full == 0 ? full : tile;
                const dim3 grid(unsigned((positions + wide_tile - 1) / wide_tile), (oc + channels - 1) / channels, batch);
                const auto kernel = residual ? (channels == full ? convolve_wide<full, true> : convolve_wide<tile, true>)
                                             : (channels == full ? convolve_wide<full> : convolve_wide<tile>);
                kernel<<<grid, dim3(wave_width, warps), 0, stream>>>(
                    tmp, weights, fused ? static_cast<const float*>(dst->src[2]->data) : nullptr,
                    static_cast<float*>(nodes[n_nodes - 1]->data), int(dst->ne[0]), int(dst->ne[1]), int(dst->ne[2]), ic, oc, residual);
                return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
            }
            const int channels = tile;
            const auto kernel  = residual ? convolve<tile, true> : convolve<tile>;
#else
            (void)user_data;
            constexpr int full = 2 * tile;
            const int channels = oc % full == 0 ? full : tile;
            const auto kernel  = residual ? (channels == full ? convolve<full, true> : convolve<tile, true>)
                                          : (channels == full ? convolve<full> : convolve<tile>);
#endif
            const dim3 grid(unsigned((positions + tile - 1) / tile), (oc + channels - 1) / channels, batch);
            kernel<<<grid, dim3(32, warps), 0, stream>>>(
                tmp, weights, fused ? static_cast<const float*>(dst->src[2]->data) : nullptr,
                static_cast<float*>(nodes[n_nodes - 1]->data), int(dst->ne[0]), int(dst->ne[1]), int(dst->ne[2]), ic, oc, residual);
            return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
    }

    void register_conv3d(ggml_backend_dev_t device) {
        const auto info = cuda_device_info(device);
#if defined(SD_CUDA_VENDOR_HIP)
        hipDeviceProp_t props;
        hipFuncAttributes attributes{};
        int previous;
        if (info.warp_size != 32 || hipGetDeviceProperties(&props, info.device) != hipSuccess ||
            hipGetDevice(&previous) != hipSuccess || hipSetDevice(info.device) != hipSuccess)
            return;
        const auto error      = hipFuncGetAttributes(&attributes, reinterpret_cast<const void*>(conv3d::convolve<conv3d::tile>));
        const auto can_launch = [&](const void* kernel) {
            hipFuncAttributes attr{};
            return hipFuncGetAttributes(&attr, kernel) == hipSuccess && attr.sharedSizeBytes &&
                   attr.sharedSizeBytes <= info.shared_memory && attr.maxThreadsPerBlock >= conv3d::wave_width * conv3d::warps;
        };
        const bool wide = can_launch(reinterpret_cast<const void*>(conv3d::convolve_wide<conv3d::tile>)) &&
                          can_launch(reinterpret_cast<const void*>(conv3d::convolve_wide<conv3d::tile * conv3d::waves_across>));
        const bool add  = can_launch(reinterpret_cast<const void*>(conv3d::convolve<conv3d::tile, true>)) &&
                          (!wide || (can_launch(reinterpret_cast<const void*>(conv3d::convolve_wide<conv3d::tile, true>)) &&
                                     can_launch(reinterpret_cast<const void*>(conv3d::convolve_wide<conv3d::tile * conv3d::waves_across, true>))));
        // The stub built without wave32 WMMA has no shared storage.
        if (hipSetDevice(previous) != hipSuccess || error != hipSuccess || !attributes.sharedSizeBytes ||
            attributes.sharedSizeBytes > info.shared_memory || attributes.maxThreadsPerBlock < 32 * conv3d::warps)
            return;
#else
        constexpr bool wide = false;
        constexpr bool add  = true;
        cudaDeviceProp props;
        cudaFuncAttributes attributes;
        int previous;
        if (info.device < 0 || cudaGetDeviceProperties(&props, info.device) != cudaSuccess || props.major < 8 ||
            cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(info.device) != cudaSuccess)
            return;
        const auto error = cudaFuncGetAttributes(&attributes, conv3d::convolve<conv3d::tile>);
        if (cudaSetDevice(previous) != cudaSuccess || error != cudaSuccess ||
            attributes.binaryVersion < 80 || attributes.ptxVersion < 80)
            return;
#endif

        // Match ggml_cuda_op_conv3d's split-K policy (eight blocks per SM).
        static std::map<int, conv3d::Config> configs;
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.conv3d." SD_CUDA_NAME ".v1";
        desc.op                   = GGML_OP_CONV_3D;
        desc.supports             = conv3d::supports;
        desc.user_data            = &configs.emplace(info.device, conv3d::Config{8 * props.multiProcessorCount, wide}).first->second;
        desc.prepare              = [](ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* workspace, void*) {
            *workspace = conv3d::padded_size(nodes[0]) * sizeof(half);
#if defined(SD_CUDA_VENDOR_HIP)
            *workspace += conv3d::weight_vectors(nodes[0]) * sizeof(int4);
#endif
            return GGML_STATUS_SUCCESS;
        };
        desc.destroy         = [](void*, void*) {};
        desc.execute         = conv3d::execute;
        constexpr auto flags = GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE | GGML_EXT_KERNEL_GRAPH_SCRATCH;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, flags));
        const char* disabled = std::getenv("GGML_CUDA_DISABLE_FUSION");
        if (!disabled || !std::atoi(disabled)) {
            desc.name      = "sd.conv3d_replicate." SD_CUDA_NAME ".v1";
            desc.op        = GGML_OP_CUSTOM;
            desc.custom_op = sd_ggml_conv3d_replicate_op();
            if (add) {
                desc.match = [](ggml_backend_dev_t dev, const ggml_cgraph* graph, int first, void* data) {
                    auto* g = const_cast<ggml_cgraph*>(graph);
                    if (first + 1 >= ggml_graph_n_nodes(g))
                        return 0;
                    const auto* conv = ggml_graph_node(g, first);
                    const auto* sum  = ggml_graph_node(g, first + 1);
                    if (sum->op != GGML_OP_ADD || sum->src[0] != conv || sum->src[1] == conv || sum->view_src ||
                        sum->type != GGML_TYPE_F32 || sum->src[1]->type != GGML_TYPE_F32 ||
                        !ggml_are_same_shape(conv, sum->src[1]) || !ggml_is_contiguous(sum->src[1]) ||
                        !ggml_is_contiguous(sum) || !conv3d::supports(dev, conv, data))
                        return 0;
                    return 2;
                };
            }
            GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, flags));
        }
    }
}
