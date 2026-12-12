// Sol-Attn diagonal-threshold algorithm:
// https://github.com/NVlabs/Sana/tree/sol-engine/techniques/sparse_backends/sol_attn
#include "core/ggml_extensions.h"
#include "runtime.h"

#if __CUDACC_VER_MAJOR__ >= 12

#include <cuda_bf16.h>
#include <algorithm>
#include <climits>
#include <cub/block/block_radix_sort.cuh>
#include <cub/device/device_segmented_radix_sort.cuh>
#include "sage_kernels.cuh"

namespace sd_cuda {

    static __device__ __forceinline__ float warp_reduce_sum(float x) {
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            x += __shfl_xor_sync(0xffffffff, x, offset);
        return x;
    }

    static constexpr int SOL_DIM   = 128;
    static constexpr int SOL_BLOCK = 64;

    static sage::Problem sol_problem(const ggml_tensor* dst) {
        auto input = [](const ggml_tensor* t) -> sage::Input {
            return {t->data, false, int64_t(t->nb[1] / sizeof(float)), int64_t(t->nb[2] / sizeof(float)), int64_t(t->nb[3] / sizeof(float))};
        };
        const auto* q = dst->src[0];
        sage::Problem p;
        p.q        = input(q);
        p.k        = input(dst->src[1]);
        p.v        = input(dst->src[2]);
        p.out      = static_cast<float*>(dst->data);
        p.head_dim = SOL_DIM;
        p.lq = p.lk = int(q->ne[1]);
        p.hq = p.hk = int(q->ne[2]);
        p.batch     = int(q->ne[3]);
        return p;
    }

    struct SolWorkspace {
        sage::Workspace int8;
        size_t q, kc, vc, qm, stats, threshold, routes, proxy_log_norm, size;
        int tokens, blocks, padded_blocks, route_words;

        explicit SolWorkspace(const sage::Problem& p) : int8(p, sage::Kernel::Int8) {
            const size_t heads = size_t(p.hq) * p.batch;
            tokens             = GGML_PAD(p.lq, SOL_BLOCK);
            blocks             = tokens / SOL_BLOCK;
            padded_blocks      = GGML_PAD(blocks, SOL_BLOCK);
            route_words        = (blocks + 31) / 32;
            size               = int8.size;
            q                  = reserve(heads * tokens * SOL_DIM * sizeof(nv_bfloat16));
            kc                 = reserve(heads * padded_blocks * SOL_DIM * sizeof(nv_bfloat16));
            vc                 = reserve(heads * padded_blocks * SOL_DIM * sizeof(nv_bfloat16));
            qm                 = reserve(heads * blocks * SOL_DIM * sizeof(float));
            stats              = reserve(heads * 2 * SOL_DIM * sizeof(float));
            threshold          = reserve(heads * blocks * sizeof(float));
            routes             = reserve(heads * blocks * route_words * sizeof(uint32_t));
            proxy_log_norm     = reserve(heads * p.lq * sizeof(float));
        }

        size_t reserve(size_t bytes) {
            const size_t offset = size;
            size += GGML_PAD(bytes, 256);
            return offset;
        }
    };

    static __device__ __forceinline__ float sol_load_input(const sage::Input& input, size_t plane, int token, int channel) {
        return static_cast<const float*>(input.data)[plane + size_t(token) * input.token + channel];
    }

    template <bool REORDER = false>
    static __global__ void sol_pack_query(sage::Input q, nv_bfloat16* packed, const float* k_mean, float* proxy_log_norm, int length, int padded, int heads, float scale) {
        const int token    = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
        const int lane     = threadIdx.x % 32;
        const size_t plane = sage::plane_offset(q, heads, blockIdx.y);
        const size_t dst   = (size_t(blockIdx.y) * padded + token) * SOL_DIM;
        const float* mean  = k_mean + size_t(blockIdx.y) * SOL_DIM;
        float shift        = 0.f;
#pragma unroll
        for (int channel = lane; channel < SOL_DIM; channel += 32) {
            const float value     = token < length ? sol_load_input(q, plane, sage::input_token<REORDER>(q, blockIdx.y, length, token), channel) : 0.f;
            packed[dst + channel] = __float2bfloat16(value);
            shift                 = fmaf(value, mean[channel], shift);
        }
        shift = warp_reduce_sum(shift);
        if (lane == 0 && token < length)
            proxy_log_norm[size_t(blockIdx.y) * length + token] = -shift * scale;
    }

    static __global__ void sol_summaries(const nv_bfloat16* q, sage::Input k, sage::Input v, nv_bfloat16* kc, nv_bfloat16* vc, float* qm, int length, int padded, int padded_blocks, int heads) {
        const int channel = threadIdx.x;
        const int block   = blockIdx.x;
        const int count   = min(SOL_BLOCK, max(0, length - block * SOL_BLOCK));
        const size_t kp   = sage::plane_offset(k, heads, blockIdx.y);
        const size_t vp   = sage::plane_offset(v, heads, blockIdx.y);
        float sum_q = 0.f, sum_k = 0.f, sum_v = 0.f;
        for (int i = 0; i < count; ++i) {
            const int token    = block * SOL_BLOCK + i;
            const size_t index = (size_t(blockIdx.y) * padded + token) * SOL_DIM + channel;
            sum_q += __bfloat162float(q[index]);
            sum_k += __bfloat162float(__float2bfloat16(sol_load_input(k, kp, token, channel)));
            sum_v += __bfloat162float(__float2bfloat16(sol_load_input(v, vp, token, channel)));
        }
        kc[(size_t(blockIdx.y) * padded_blocks + block) * SOL_DIM + channel] =
            __float2bfloat16(count ? sum_k / count : 0.f);
        vc[(size_t(blockIdx.y) * SOL_DIM + channel) * padded_blocks + block] = __float2bfloat16(sum_v);
        if (count) {
            qm[(size_t(blockIdx.y) * (padded / SOL_BLOCK) + block) * SOL_DIM + channel] = sum_q / count;
        }
    }

    static __global__ void sol_statistics(const nv_bfloat16* kc, float* stats, int blocks, int padded_blocks) {
        const int channel = threadIdx.x;
        float sum = 0.f, sum_sq = 0.f;
        for (int i = 0; i < blocks; ++i) {
            const float value = __bfloat162float(kc[(size_t(blockIdx.x) * padded_blocks + i) * SOL_DIM + channel]);
            sum += value;
            sum_sq += value * value;
        }
        const float mean                                            = sum / blocks;
        stats[size_t(blockIdx.x) * 2 * SOL_DIM + channel]           = mean;
        stats[size_t(blockIdx.x) * 2 * SOL_DIM + SOL_DIM + channel] = fmaxf(sum_sq / blocks - mean * mean, 0.f);
    }

    static __global__ void sol_thresholds(const float* qm, const float* stats, float* threshold, int blocks, float scale, float tau) {
        const int channel = threadIdx.x;
        const float q     = qm[(size_t(blockIdx.y) * blocks + blockIdx.x) * SOL_DIM + channel];
        float mean        = q * stats[size_t(blockIdx.y) * 2 * SOL_DIM + channel];
        float var         = q * q * stats[size_t(blockIdx.y) * 2 * SOL_DIM + SOL_DIM + channel];
        mean              = warp_reduce_sum(mean);
        var               = warp_reduce_sum(var);
        __shared__ float means[4], vars[4];
        if (channel % 32 == 0) {
            means[channel / 32] = mean;
            vars[channel / 32]  = var;
        }
        __syncthreads();
        if (channel == 0) {
            mean = means[0] + means[1] + means[2] + means[3];
            var  = vars[0] + vars[1] + vars[2] + vars[3];
            threshold[size_t(blockIdx.y) * blocks + blockIdx.x] =
                mean * scale + tau * sqrtf(fmaxf(var * scale * scale, 0.f) + 1.e-6f);
        }
    }

    struct SolQTile {
        uint32_t x[4];
    };
    struct SolKTile {
        uint32_t x[2];
    };
    struct SolTile {
        float x[4] = {};
        static __device__ __forceinline__ int get_i(int i) {
            return (i / 2) * 8 + threadIdx.x / 4;
        }
        static __device__ __forceinline__ int get_j(int i) {
            return (threadIdx.x % 4) * 2 + i % 2;
        }
    };

    static __device__ __forceinline__ void sol_load(SolQTile& tile, const nv_bfloat162* input, int stride) {
        const auto* data = reinterpret_cast<const uint32_t*>(input);
#pragma unroll
        for (int i = 0; i < 4; ++i)
            tile.x[i] = data[((i % 2) * 8 + threadIdx.x / 4) * stride + (i / 2) * 4 + threadIdx.x % 4];
    }
    static __device__ __forceinline__ void sol_load(SolKTile& tile, const nv_bfloat162* input, int stride) {
        const auto* data = reinterpret_cast<const uint32_t*>(input);
#pragma unroll
        for (int i = 0; i < 2; ++i)
            tile.x[i] = data[(threadIdx.x / 4) * stride + i * 4 + threadIdx.x % 4];
    }
    static __device__ __forceinline__ void sol_mma(SolTile& output, const SolQTile& q, const SolKTile& k) {
#if __CUDA_ARCH__ >= 800
        auto* dst = reinterpret_cast<uint32_t*>(output.x);
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+r"(dst[0]), "+r"(dst[1]), "+r"(dst[2]), "+r"(dst[3])
            : "r"(q.x[0]), "r"(q.x[1]), "r"(q.x[2]), "r"(q.x[3]), "r"(k.x[0]), "r"(k.x[1]));
#else
        asm("trap;");
#endif
    }

    static __device__ __forceinline__ void sol_scores(const SolQTile (&q)[8], const nv_bfloat16* k, SolTile (&scores)[8], float scale) {
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            scores[n] = SolTile{};
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                SolKTile kt;
                sol_load(kt, reinterpret_cast<const nv_bfloat162*>(k + n * 8 * SOL_DIM + d * 16), SOL_DIM / 2);
                sol_mma(scores[n], q[d], kt);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                scores[n].x[i] *= scale;
            }
        }
    }

    template <bool WEIGHTED>
    static __device__ __forceinline__ void sol_update_proxy(SolTile (&scores)[8], SolTile (&output)[16], float (&row_max)[2], float (&row_sum)[2], nv_bfloat16* probabilities, const nv_bfloat16* values, int stride, int start, int length, const int* exact, const float* bias) {
        float maximum[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int column = n * 8 + SolTile::get_j(i);
                const bool valid = (start + column) * SOL_BLOCK < length && !exact[column];
                if constexpr (WEIGHTED)
                    scores[n].x[i] += bias[column];
                scores[n].x[i] = valid ? scores[n].x[i] : -INFINITY;
                maximum[i / 2] = fmaxf(maximum[i / 2], scores[n].x[i]);
            }
        }
        float alpha[2], sums[2] = {0.f, 0.f};
#pragma unroll
        for (int row = 0; row < 2; ++row) {
            maximum[row]     = fmaxf(maximum[row], __shfl_xor_sync(0xffffffff, maximum[row], 1));
            maximum[row]     = fmaxf(maximum[row], __shfl_xor_sync(0xffffffff, maximum[row], 2));
            const float next = fmaxf(row_max[row], maximum[row]);
            alpha[row]       = row_max[row] == next ? 1.f : exp2f(row_max[row] - next);
            row_max[row]     = next;
        }
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int column = n * 8 + SolTile::get_j(i);
                const float p    = scores[n].x[i] == -INFINITY ? 0.f : exp2f(scores[n].x[i] - row_max[i / 2]);
                if constexpr (WEIGHTED) {
                    sums[i / 2] += p;
                } else {
                    const int count = min(SOL_BLOCK, max(0, length - (start + column) * SOL_BLOCK));
                    sums[i / 2] += p * count;
                }
                probabilities[SolTile::get_i(i) * SOL_BLOCK + column] = __float2bfloat16(p);
            }
        }
#pragma unroll
        for (int row = 0; row < 2; ++row) {
            sums[row] += __shfl_xor_sync(0xffffffff, sums[row], 1);
            sums[row] += __shfl_xor_sync(0xffffffff, sums[row], 2);
            row_sum[row] = row_sum[row] * alpha[row] + sums[row];
        }
        __syncwarp();
#pragma unroll
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                output[n].x[i] *= alpha[i / 2];
            }
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                SolQTile pt;
                SolKTile vt;
                sol_load(pt, reinterpret_cast<const nv_bfloat162*>(probabilities + d * 16), SOL_BLOCK / 2);
                sol_load(vt, reinterpret_cast<const nv_bfloat162*>(values + n * 8 * stride + d * 16), stride / 2);
                sol_mma(output[n], pt, vt);
            }
        }
        __syncwarp();
    }

    template <bool WEIGHTED = false>
    static __global__ __launch_bounds__(128) void sol_route(
        const nv_bfloat16* q,
        const nv_bfloat16* kc,
        const nv_bfloat16* vc,
        const float* thresholds,
        float* dst,
        uint32_t* routes_out,
        float* proxy_log_norm,
        int length,
        int padded,
        int padded_blocks,
        int heads,
        int exact_prefix_blocks,
        float scale,
        const float* bias,
        const int* order) {
#if __CUDA_ARCH__ >= 800
        const int warp        = threadIdx.y;
        const int lane        = threadIdx.x;
        const int tid         = warp * 32 + lane;
        const int blocks      = padded / SOL_BLOCK;
        const int q_start     = blockIdx.x * SOL_BLOCK;
        const int q_len       = min(SOL_BLOCK, length - q_start);
        const size_t base     = size_t(blockIdx.y) * padded * SOL_DIM;
        const int route_words = (blocks + 31) / 32;
        auto* route           = routes_out + (size_t(blockIdx.y) * blocks + blockIdx.x) * route_words;
        SolQTile qt[8];
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            sol_load(qt[d], reinterpret_cast<const nv_bfloat162*>(q + base + (q_start + warp * 16) * SOL_DIM + d * 16), SOL_DIM / 2);
        }
        SolTile output[16];
        float row_max[2] = {-INFINITY, -INFINITY};
        float row_sum[2] = {0.f, 0.f};
        __shared__ nv_bfloat16 probabilities[SOL_BLOCK * SOL_BLOCK];
        __shared__ float score_sums[4][SOL_BLOCK];
        __shared__ int exact[SOL_BLOCK];
        const float threshold = WEIGHTED ? 0.f : thresholds[size_t(blockIdx.y) * blocks + blockIdx.x];
        for (int group = 0; group < blocks; group += SOL_BLOCK) {
            if constexpr (WEIGHTED) {
                const int remaining = min(SOL_BLOCK, blocks - group);
                const uint32_t lo   = route[group / 32];
                const uint32_t hi   = remaining > 32 ? route[group / 32 + 1] : 0;
                const uint64_t bits = uint64_t(lo) | (uint64_t(hi) << 32);
                if (bits == (UINT64_MAX >> (SOL_BLOCK - remaining)))
                    continue;
                if (tid < SOL_BLOCK)
                    exact[tid] = (bits >> tid) & 1;
                __syncthreads();
            }
            SolTile scores[8];
            sol_scores(qt, kc + (size_t(blockIdx.y) * padded_blocks + group) * SOL_DIM, scores, scale);
            if constexpr (!WEIGHTED) {
#pragma unroll
                for (int n = 0; n < 8; ++n) {
#pragma unroll
                    for (int column = 0; column < 2; ++column) {
                        float sum = scores[n].x[column] + scores[n].x[column + 2];
                        sum += __shfl_xor_sync(0xffffffff, sum, 4);
                        sum += __shfl_xor_sync(0xffffffff, sum, 8);
                        sum += __shfl_xor_sync(0xffffffff, sum, 16);
                        if (lane < 4) {
                            score_sums[warp][n * 8 + 2 * lane + column] = sum;
                        }
                    }
                }
                __syncthreads();
                if (tid < SOL_BLOCK) {
                    const int block     = group + tid;
                    const float score   = (score_sums[0][tid] + score_sums[1][tid] + score_sums[2][tid] + score_sums[3][tid]) / q_len;
                    const bool selected = block < blocks && (block < exact_prefix_blocks || score > threshold || abs(int(blockIdx.x) - block) <= 1);
                    exact[tid]          = selected;
                    const auto bits     = __ballot_sync(0xffffffff, selected);
                    if (lane == 0 && block < blocks)
                        route[block / 32] = bits;
                }
                __syncthreads();
            }
            const float* group_bias = WEIGHTED ? bias + size_t(blockIdx.y) * padded_blocks + group : nullptr;
            sol_update_proxy<WEIGHTED>(scores, output, row_max, row_sum, probabilities + warp * 16 * SOL_BLOCK,
                                       vc + size_t(blockIdx.y) * padded_blocks * SOL_DIM + group,
                                       padded_blocks, group, length, exact, group_bias);
            __syncthreads();
        }
        const int head  = blockIdx.y % heads;
        const int batch = blockIdx.y / heads;
        float inv_sum[2];
#pragma unroll
        for (int row = 0; row < 2; ++row) {
            inv_sum[row]    = row_sum[row] > 0.f ? 1.f / row_sum[row] : 0.f;
            const int token = q_start + warp * 16 + SolTile::get_i(2 * row);
            if (lane % 4 == 0 && token < length) {
                const auto index = size_t(blockIdx.y) * length + token;
                // The INT8 branch computes scores with K centered around its per-head mean.
                proxy_log_norm[index] += row_max[row] + log2f(row_sum[row]);
            }
        }
#pragma unroll
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int token = q_start + warp * 16 + SolTile::get_i(i);
                if (token < length) {
                    const int channel = n * 8 + SolTile::get_j(i);
                    const int row     = WEIGHTED ? order[size_t(blockIdx.y) * length + token] : token;
                    dst[((size_t(batch) * length + row) * heads + head) * SOL_DIM + channel] =
                        output[n].x[i] * inv_sum[i / 2];
                }
            }
        }
#else
        asm("trap;");
#endif
    }

    static bool sparse_attention_supports(const ggml_tensor* op) {
        const auto* q              = op->src[0];
        const int64_t planes       = q->ne[2] * q->ne[3];
        const int64_t tokens       = GGML_PAD(q->ne[1], SOL_BLOCK);
        const int64_t quant_blocks = GGML_PAD(q->ne[1], 128) / 32 + tokens / 64 + tokens / 32;
        if (planes > 65535 || tokens > INT_MAX / SOL_DIM || quant_blocks > INT_MAX / planes)
            return false;
        for (const auto* tensor : {op->src[0], op->src[1], op->src[2]})
            if (reinterpret_cast<uintptr_t>(tensor->data) & 3)
                return false;
        return !(reinterpret_cast<uintptr_t>(op->data) & 3);
    }

    static bool sol_supports(ggml_backend_dev_t, const ggml_tensor* op, void*) {
        SDSolAttentionParams params;
        return sd_ggml_sol_attn_describe(op, &params) && sparse_attention_supports(op);
    }

    static ggml_status sol_prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* workspace, void*) {
        *workspace = SolWorkspace(sol_problem(nodes[0])).size;
        return GGML_STATUS_SUCCESS;
    }
    static void sol_destroy(void*, void*) {}

    static ggml_status sol_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void*) {
        ggml_ext_gpu_context context;
        if (!cuda_context(execution->backend, &context))
            return GGML_STATUS_FAILED;
        auto* dst = nodes[0];
        SDSolAttentionParams params;
        if (!sd_ggml_sol_attn_describe(dst, &params))
            return GGML_STATUS_FAILED;
        auto p  = sol_problem(dst);
        p.scale = params.scale;
        const SolWorkspace work(p);
        char* data                    = static_cast<char*>(ggml_backend_buffer_get_base(execution->workspace));
        auto* qb                      = reinterpret_cast<nv_bfloat16*>(data + work.q);
        auto* kc                      = reinterpret_cast<nv_bfloat16*>(data + work.kc);
        auto* vc                      = reinterpret_cast<nv_bfloat16*>(data + work.vc);
        auto* qm                      = reinterpret_cast<float*>(data + work.qm);
        auto* stats                   = reinterpret_cast<float*>(data + work.stats);
        auto* threshold               = reinterpret_cast<float*>(data + work.threshold);
        auto* routes                  = reinterpret_cast<uint32_t*>(data + work.routes);
        auto* proxy_log_norm          = reinterpret_cast<float*>(data + work.proxy_log_norm);
        const int batch_heads         = p.hq * p.batch;
        const int exact_prefix_blocks = (params.exact_prefix + SOL_BLOCK - 1) / SOL_BLOCK;
        const float scale             = params.scale * sageattention::math::log2e;
        const auto stream             = static_cast<cudaStream_t>(context.stream);
        auto int8                     = sage::prepare_int8<SOL_DIM, sage::int8_attention_rotation>(stream, p, data, work.int8);
        int8.routed_tiles             = routes;
        int8.proxy_log_norm           = proxy_log_norm;
        const auto* k_mean            = reinterpret_cast<const float*>(data + work.int8.k_mean);
        sol_pack_query<><<<dim3(work.tokens / 8, batch_heads), 256, 0, stream>>>(p.q, qb, k_mean, proxy_log_norm, p.lq, work.tokens, p.hq, scale);
        sol_summaries<<<dim3(work.padded_blocks, batch_heads), SOL_DIM, 0, stream>>>(qb, p.k, p.v, kc, vc, qm, p.lq, work.tokens, work.padded_blocks, p.hq);
        sol_statistics<<<batch_heads, SOL_DIM, 0, stream>>>(kc, stats, work.blocks, work.padded_blocks);
        sol_thresholds<<<dim3(work.blocks, batch_heads), SOL_DIM, 0, stream>>>(qm, stats, threshold, work.blocks, scale, params.tau);
        sol_route<><<<dim3(work.blocks, batch_heads), dim3(32, 4), 0, stream>>>(qb, kc, vc, threshold, p.out, routes, proxy_log_norm,
                                                                                p.lq, work.tokens, work.padded_blocks, p.hq, exact_prefix_blocks, scale, nullptr, nullptr);
        if (!sage::launch_int8_kernel<SOL_DIM, SOL_BLOCK, sageattention::Int8MaskMode::kNone, true>(stream, int8, p.lq, p.hq, p.batch))
            return GGML_STATUS_FAILED;
        return cudaGetLastError() == cudaSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

#include "spark_attention.cuh"

    void register_sol_attention(ggml_backend_dev_t device) {
        const auto info = cuda_device_info(device);
        if (info.device < 0)
            return;
        int previous;
        cudaDeviceProp properties;
        cudaFuncAttributes attributes;
        if (cudaGetDeviceProperties(&properties, info.device) != cudaSuccess || properties.major < 8 ||
            cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(info.device) != cudaSuccess)
            return;
        const auto error = cudaFuncGetAttributes(&attributes, sol_route<false>);
        if (cudaSetDevice(previous) != cudaSuccess || error != cudaSuccess ||
            std::min(attributes.binaryVersion, attributes.ptxVersion) < 80)
            return;
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.sol_attn.cuda.v1";
        desc.op                   = GGML_OP_CUSTOM;
        desc.custom_op            = sd_ggml_sol_attn_op();
        desc.priority             = 100;
        desc.supports             = sol_supports;
        desc.prepare              = sol_prepare;
        desc.execute              = sol_execute;
        desc.destroy              = sol_destroy;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));

        desc.name      = "sd.spark_attn.cuda.v1";
        desc.custom_op = sd_ggml_spark_attn_op();
        desc.supports  = spark_supports;
        desc.prepare   = spark_prepare;
        desc.execute   = spark_execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }

}
#else
namespace sd_cuda {
    void register_sol_attention(ggml_backend_dev_t) {}
}
#endif
