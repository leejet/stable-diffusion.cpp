#ifndef __SD_CORE_CUDA_SPARK_ATTENTION_CUH__
#define __SD_CORE_CUDA_SPARK_ATTENTION_CUH__

// Included by sol_attention.cu to share its CUDA attention tiles and online softmax.
static constexpr int SPARK_LANDMARKS     = 32;
static constexpr int SPARK_ROUTE_THREADS = 256;
static constexpr int SPARK_ROUTE_ITEMS   = 8;
static constexpr int SPARK_MAX_BLOCKS    = SPARK_ROUTE_THREADS * SPARK_ROUTE_ITEMS;

struct SparkWorkspace {
    SolWorkspace attention;
    size_t landmarks, features, order[2], scores[2], starts, ends, directions, sort;
    size_t key_means, bias, anchor;
    int prefix, video_blocks;

    SparkWorkspace(const sage::Problem& p, int exact_prefix, size_t sort_bytes)
        : attention(p) {
        const size_t planes = size_t(p.hq) * p.batch;
        const size_t rows   = planes * p.lq;
        prefix              = std::min(p.lq, GGML_PAD(exact_prefix, SOL_BLOCK));
        video_blocks        = attention.blocks - GGML_PAD(prefix, SOL_BLOCK) / SOL_BLOCK;

        landmarks = attention.reserve(planes * SPARK_LANDMARKS * SOL_DIM * sizeof(nv_bfloat16));
        features  = attention.reserve(planes * (attention.tokens - prefix) * SPARK_LANDMARKS * sizeof(float));
        for (int i = 0; i < 2; ++i) {
            order[i]  = attention.reserve(rows * sizeof(int));
            scores[i] = attention.reserve(rows * sizeof(float));
        }
        starts     = attention.reserve(planes * video_blocks * sizeof(int));
        ends       = attention.reserve(planes * video_blocks * sizeof(int));
        directions = attention.reserve(planes * video_blocks * SPARK_LANDMARKS * sizeof(float));
        key_means  = attention.reserve(planes * attention.blocks * SOL_DIM * sizeof(float));
        bias       = attention.reserve(planes * attention.padded_blocks * sizeof(float));
        anchor     = attention.reserve(planes * SOL_DIM * sizeof(float));
        sort       = attention.reserve(sort_bytes);
    }
};

static __global__ void spark_sample_queries(sage::Input q, nv_bfloat16* landmarks, int heads, int length) {
    const int plane   = blockIdx.y;
    const int i       = blockIdx.x;
    const int channel = threadIdx.x;
    const int token   = int((int64_t(i) * 2 + 1) * length / (2 * SPARK_LANDMARKS));
    landmarks[(size_t(plane) * SPARK_LANDMARKS + i) * SOL_DIM + channel] =
        __float2bfloat16(sol_load_input(q, sage::plane_offset(q, heads, plane), token, channel));
}

// The sampled Q projections give an embedding for the non-centered query second moment.
static __global__ void spark_embed_keys(sage::Input k, const nv_bfloat16* landmarks, float* features, int heads, int length, int prefix) {
#if __CUDA_ARCH__ >= 800
    const int plane        = blockIdx.y;
    const int first        = blockIdx.x * 16;
    const int lane         = threadIdx.x;
    const int warp         = threadIdx.y;
    const int tid          = warp * 32 + lane;
    const int video_length = length - prefix;
    const auto base        = sage::plane_offset(k, heads, plane);
    __shared__ nv_bfloat16 keys[16][SOL_DIM];
    __shared__ float projected[16][SPARK_LANDMARKS];
    for (int i = tid; i < 16 * SOL_DIM; i += 128) {
        const int token = first + i / SOL_DIM;
        keys[i / SOL_DIM][i % SOL_DIM] =
            __float2bfloat16(token < video_length ? sol_load_input(k, base, prefix + token, i % SOL_DIM) : 0.f);
    }
    __syncthreads();
    SolTile dot;
    const auto* sample = landmarks + (size_t(plane) * SPARK_LANDMARKS + warp * 8) * SOL_DIM;
#pragma unroll
    for (int d = 0; d < SOL_DIM; d += 16) {
        SolQTile key;
        SolKTile query;
        sol_load(key, reinterpret_cast<const nv_bfloat162*>(&keys[0][d]), SOL_DIM / 2);
        sol_load(query, reinterpret_cast<const nv_bfloat162*>(sample + d), SOL_DIM / 2);
        sol_mma(dot, key, query);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
        projected[SolTile::get_i(i)][warp * 8 + SolTile::get_j(i)] = dot.x[i];
    __syncthreads();
    for (int row = warp; row < 16 && first + row < video_length; row += 4) {
        const float x            = projected[row][lane];
        const float squared_norm = warp_reduce_sum(x * x);
        features[(size_t(plane) * video_length + first + row) * SPARK_LANDMARKS + lane] =
            squared_norm > 0.f ? x * rsqrtf(squared_norm) : 0.f;
    }
#endif
}

static __device__ int spark_boundary(int group, int groups, int video_blocks, int prefix, int length) {
    return min(length, prefix + group * video_blocks / groups * SOL_BLOCK);
}

static __global__ void spark_init_order(int* order, int length) {
    const int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token < length)
        order[size_t(blockIdx.y) * length + token] = token;
}

static __global__ void spark_split_directions(const int* order, const float* features, float* directions, int* starts, int* ends, int length, int prefix, int video_blocks) {
    const int plane  = blockIdx.y;
    const int groups = gridDim.x;
    const int group  = blockIdx.x;
    const int lane   = threadIdx.x;
    const int begin  = spark_boundary(group, groups, video_blocks, prefix, length);
    const int end    = spark_boundary(group + 1, groups, video_blocks, prefix, length);
    const int index  = plane * groups + group;
    if (lane == 0) {
        starts[index] = plane * length + begin;
        ends[index]   = plane * length + end;
    }
    if (end - begin <= SOL_BLOCK) {
        directions[size_t(index) * SPARK_LANDMARKS + lane] = 0.f;
        return;
    }

    const auto* rows     = order + size_t(plane) * length;
    const auto* embedded = features + size_t(plane) * (length - prefix) * SPARK_LANDMARKS;
    auto feature         = [&](int sample) {
        const int token = rows[begin + (2 * sample + 1) * (end - begin) / (2 * SPARK_LANDMARKS)];
        return embedded[size_t(token - prefix) * SPARK_LANDMARKS + lane];
    };
    float left     = feature(0);
    float right    = left;
    float smallest = INFINITY;
    for (int i = 0; i < SPARK_LANDMARKS; ++i) {
        const float value      = feature(i);
        const float similarity = warp_reduce_sum(value * left);
        if (similarity < smallest) {
            smallest = similarity;
            right    = value;
        }
    }
    for (int pass = 0; pass < 2; ++pass) {
        float left_sum  = 0.f;
        float right_sum = 0.f;
        for (int i = 0; i < SPARK_LANDMARKS; ++i) {
            const float value = feature(i);
            if (warp_reduce_sum(value * (right - left)) > 0.f)
                right_sum += value;
            else
                left_sum += value;
        }
        const float left_norm  = warp_reduce_sum(left_sum * left_sum);
        const float right_norm = warp_reduce_sum(right_sum * right_sum);
        if (left_norm > 0.f)
            left = left_sum * rsqrtf(left_norm);
        if (right_norm > 0.f)
            right = right_sum * rsqrtf(right_norm);
    }
    directions[size_t(index) * SPARK_LANDMARKS + lane] = right - left;
}

static __global__ void spark_score_split(const int* order, const float* features, const float* directions, float* scores, int length, int prefix, int video_blocks, int groups) {
    const int plane = blockIdx.y;
    const int lane  = threadIdx.x;
    const int token = prefix + blockIdx.x * blockDim.y + threadIdx.y;
    if (token >= length)
        return;
    const int block       = (token - prefix) / SOL_BLOCK;
    const int group       = ((block + 1) * groups - 1) / video_blocks;
    const size_t index    = size_t(plane) * length + token;
    const int original    = order[index] - prefix;
    const float value     = features[(size_t(plane) * (length - prefix) + original) * SPARK_LANDMARKS + lane];
    const float direction = directions[(size_t(plane) * groups + group) * SPARK_LANDMARKS + lane];
    const float score     = warp_reduce_sum(value * direction);
    if (lane == 0)
        scores[index] = score;
}

static __global__ void spark_block_means(sage::Input q, sage::Input k, float* q_means, float* k_means, int heads, int length, int blocks) {
    const int plane     = blockIdx.y;
    const int channel   = threadIdx.x;
    const int first     = blockIdx.x * SOL_BLOCK;
    const int count     = min(SOL_BLOCK, length - first);
    const size_t q_base = sage::plane_offset(q, heads, plane);
    const size_t k_base = sage::plane_offset(k, heads, plane);
    float sq            = 0.f;
    float sk            = 0.f;
    for (int i = 0; i < count; ++i) {
        const int token = sage::input_token<true>(q, plane, length, first + i);
        sq += sol_load_input(q, q_base, token, channel);
        sk += sol_load_input(k, k_base, token, channel);
    }
    const size_t index = (size_t(plane) * blocks + blockIdx.x) * SOL_DIM + channel;
    q_means[index]     = sq / count;
    k_means[index]     = sk / count;
}

static __global__ void spark_query_anchor(const float* q_means, float* anchor, int length, int blocks) {
    const int channel  = threadIdx.x;
    const float* means = q_means + size_t(blockIdx.x) * blocks * SOL_DIM + channel;
    float sum          = 0.f;
    for (int block = 0; block < blocks; ++block)
        sum += means[block * SOL_DIM] * min(SOL_BLOCK, length - block * SOL_BLOCK);
    anchor[size_t(blockIdx.x) * SOL_DIM + channel] = sum / length;
}

static __global__ void spark_reweight(sage::Input k, sage::Input v, const float* anchor, nv_bfloat16* keys, nv_bfloat16* values, float* bias, int heads, int length, int padded_blocks, float scale) {
    const int plane   = blockIdx.y;
    const int block   = blockIdx.x;
    const int channel = threadIdx.x;
    const int warp    = channel / 32;
    const int lane    = channel % 32;
    const int first   = block * SOL_BLOCK;
    const int count   = min(SOL_BLOCK, max(0, length - first));
    auto* key         = keys + (size_t(plane) * padded_blocks + block) * SOL_DIM;
    auto* value       = values + (size_t(plane) * SOL_DIM + channel) * padded_blocks + block;
    auto* block_bias  = bias + size_t(plane) * padded_blocks + block;
    if (!count) {
        key[channel] = __float2bfloat16(0.f);
        *value       = __float2bfloat16(0.f);
        if (channel == 0)
            *block_bias = 0.f;
        return;
    }
    const size_t kp  = sage::plane_offset(k, heads, plane);
    const size_t vp  = sage::plane_offset(v, heads, plane);
    const float* q   = anchor + size_t(plane) * SOL_DIM;
    const int* order = k.order + size_t(plane) * length + first;
    __shared__ float weights[SOL_BLOCK];
    __shared__ float mass;
    __shared__ float dots[4];
    for (int i = warp; i < SOL_BLOCK; i += 4) {
        float dot = 0.f;
        if (i < count) {
            for (int d = lane; d < SOL_DIM; d += 32)
                dot = fmaf(q[d], sol_load_input(k, kp, order[i], d), dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0)
            weights[i] = i < count ? dot * scale : -INFINITY;
    }
    __syncthreads();
    if (warp == 0) {
        const float a   = weights[lane];
        const float b   = weights[lane + 32];
        float max_logit = fmaxf(a, b);
        for (int stride = 16; stride; stride /= 2)
            max_logit = fmaxf(max_logit, __shfl_xor_sync(0xffffffff, max_logit, stride));
        const float wa     = exp2f(a - max_logit);
        const float wb     = exp2f(b - max_logit);
        const float sum    = warp_reduce_sum(wa + wb);
        weights[lane]      = wa / sum;
        weights[lane + 32] = wb / sum;
        if (lane == 0)
            mass = max_logit + log2f(sum);
    }
    __syncthreads();
    float sk = 0.f;
    float sv = 0.f;
    for (int i = 0; i < count; ++i) {
        sk = fmaf(weights[i], sol_load_input(k, kp, order[i], channel), sk);
        sv = fmaf(weights[i], sol_load_input(v, vp, order[i], channel), sv);
    }
    key[channel]    = __float2bfloat16(sk);
    *value          = __float2bfloat16(sv);
    const float dot = warp_reduce_sum(q[channel] * __bfloat162float(key[channel]));
    if (lane == 0)
        dots[warp] = dot;
    __syncthreads();
    if (channel == 0)
        *block_bias = mass - scale * (dots[0] + dots[1] + dots[2] + dots[3]);
}

template <int ITEMS>
static __global__ void spark_topk(const float* q_means, const float* k_means, uint32_t* routes, int blocks, int exact_prefix, int keep_video) {
    using Sort                = cub::BlockRadixSort<float, SPARK_ROUTE_THREADS, ITEMS, int>;
    const int tid             = threadIdx.x;
    const int lane            = tid % 32;
    const int words           = (blocks + 31) / 32;
    const size_t plane_offset = size_t(blockIdx.y) * blocks;
    auto* route               = routes + (plane_offset + blockIdx.x) * words;

    __shared__ float scores[SPARK_ROUTE_THREADS * ITEMS];
    __shared__ uint32_t selected[(SPARK_ROUTE_THREADS * ITEMS) / 32];
    __shared__ typename Sort::TempStorage sort;
    if (tid < words)
        selected[tid] = 0;
    const auto* query = q_means + (plane_offset + blockIdx.x) * SOL_DIM;
    const auto* key   = k_means + plane_offset * SOL_DIM;
    for (int block = tid / 32; block < blocks; block += SPARK_ROUTE_THREADS / 32) {
        float dot = 0.f;
        for (int d = lane; d < SOL_DIM; d += 32)
            dot = fmaf(query[d], key[size_t(block) * SOL_DIM + d], dot);
        dot = warp_reduce_sum(dot);
        if (lane == 0)
            scores[block] = block < exact_prefix ? INFINITY : dot;
    }
    __syncthreads();
    float keys[ITEMS];
    int indices[ITEMS];
    for (int i = 0; i < ITEMS; ++i) {
        const int block = tid * ITEMS + i;
        keys[i]         = block < blocks ? scores[block] : -INFINITY;
        indices[i]      = block;
    }
    Sort(sort).SortDescending(keys, indices);
    const int keep = exact_prefix + keep_video;
    for (int i = 0; i < ITEMS; ++i) {
        if (tid * ITEMS + i < keep) {
            const int block = indices[i];
            if (block < blocks)
                atomicOr(&selected[block / 32], 1u << (block % 32));
        }
    }
    __syncthreads();
    if (tid < words)
        route[tid] = selected[tid];
}

static cudaError_t spark_sort(void* scratch, size_t& bytes, int rows, int segments, const float* scores, float* sorted_scores, const int* order, int* sorted, const int* starts, const int* ends, cudaStream_t stream) {
    return cub::DeviceSegmentedRadixSort::SortPairs(scratch, bytes, scores, sorted_scores, order, sorted,
                                                    rows, segments, starts, ends, 0, 32, stream);
}

static bool spark_supports(ggml_backend_dev_t, const ggml_tensor* op, void*) {
    SDSparkAttentionParams params;
    if (!sd_ggml_spark_attn_describe(op, &params) || !sparse_attention_supports(op))
        return false;
    const auto* q        = op->src[0];
    const int64_t length = q->ne[1];
    const int64_t prefix = GGML_PAD(params.exact_prefix, SOL_BLOCK);
    return length <= SPARK_MAX_BLOCKS * SOL_BLOCK && length - prefix >= 4 * SOL_BLOCK &&
           q->ne[2] * q->ne[3] * length <= INT_MAX;
}

static ggml_status spark_prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* workspace, void*) {
    SDSparkAttentionParams params;
    if (!sd_ggml_spark_attn_describe(nodes[0], &params))
        return GGML_STATUS_FAILED;
    const auto p      = sol_problem(nodes[0]);
    const int planes  = p.hq * p.batch;
    const int prefix  = GGML_PAD(int(params.exact_prefix), SOL_BLOCK);
    const int blocks  = (GGML_PAD(p.lq, SOL_BLOCK) - prefix) / SOL_BLOCK;
    size_t sort_bytes = 0;
    for (int groups = 1; groups < blocks; groups *= 2) {
        size_t bytes = 0;
        if (spark_sort(nullptr, bytes, p.lq * planes, groups * planes, nullptr, nullptr,
                       nullptr, nullptr, nullptr, nullptr, nullptr) != cudaSuccess)
            return GGML_STATUS_FAILED;
        sort_bytes = std::max(sort_bytes, bytes);
    }
    *workspace = SparkWorkspace(p, int(params.exact_prefix), sort_bytes).attention.size;
    return GGML_STATUS_SUCCESS;
}

static ggml_status spark_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void*) {
    ggml_ext_gpu_context context;
    SDSparkAttentionParams params;
    if (!cuda_context(execution->backend, &context) || !sd_ggml_spark_attn_describe(nodes[0], &params))
        return GGML_STATUS_FAILED;

    auto p  = sol_problem(nodes[0]);
    p.scale = params.scale;
    const SparkWorkspace work(p, int(params.exact_prefix), 0);
    const auto& attention   = work.attention;
    auto* data              = static_cast<char*>(ggml_backend_buffer_get_base(execution->workspace));
    auto* landmarks         = reinterpret_cast<nv_bfloat16*>(data + work.landmarks);
    auto* features          = reinterpret_cast<float*>(data + work.features);
    auto* order             = reinterpret_cast<int*>(data + work.order[0]);
    auto* sorted            = reinterpret_cast<int*>(data + work.order[1]);
    auto* scores            = reinterpret_cast<float*>(data + work.scores[0]);
    auto* sorted_scores     = reinterpret_cast<float*>(data + work.scores[1]);
    auto* directions        = reinterpret_cast<float*>(data + work.directions);
    auto* starts            = reinterpret_cast<int*>(data + work.starts);
    auto* ends              = reinterpret_cast<int*>(data + work.ends);
    auto* q_mean            = reinterpret_cast<float*>(data + attention.qm);
    auto* k_mean            = reinterpret_cast<float*>(data + work.key_means);
    auto* anchor            = reinterpret_cast<float*>(data + work.anchor);
    auto* qb                = reinterpret_cast<nv_bfloat16*>(data + attention.q);
    auto* kc                = reinterpret_cast<nv_bfloat16*>(data + attention.kc);
    auto* vc                = reinterpret_cast<nv_bfloat16*>(data + attention.vc);
    auto* bias              = reinterpret_cast<float*>(data + work.bias);
    auto* routes            = reinterpret_cast<uint32_t*>(data + attention.routes);
    auto* proxy_log_norm    = reinterpret_cast<float*>(data + attention.proxy_log_norm);
    const int planes        = p.hq * p.batch;
    const int video_len     = p.lq - work.prefix;
    const int prefix_blocks = work.prefix / SOL_BLOCK;
    const int keep_video    = int(ceilf(params.density * work.video_blocks));
    const auto stream       = static_cast<cudaStream_t>(context.stream);

    spark_init_order<<<dim3((p.lq + 255) / 256, planes), 256, 0, stream>>>(order, p.lq);
    spark_init_order<<<dim3((p.lq + 255) / 256, planes), 256, 0, stream>>>(sorted, p.lq);
    spark_sample_queries<<<dim3(SPARK_LANDMARKS, planes), SOL_DIM, 0, stream>>>(p.q, landmarks, p.hq, p.lq);
    spark_embed_keys<<<dim3((video_len + 15) / 16, planes), dim3(32, 4), 0, stream>>>(
        p.k, landmarks, features, p.hq, p.lq, work.prefix);
    for (int groups = 1; groups < work.video_blocks; groups *= 2) {
        spark_split_directions<<<dim3(groups, planes), 32, 0, stream>>>(
            order, features, directions, starts, ends, p.lq, work.prefix, work.video_blocks);
        spark_score_split<<<dim3((video_len + 7) / 8, planes), dim3(32, 8), 0, stream>>>(
            order, features, directions, scores, p.lq, work.prefix, work.video_blocks, groups);
        size_t bytes = ggml_backend_buffer_get_size(execution->workspace) - work.sort;
        if (spark_sort(data + work.sort, bytes, p.lq * planes, groups * planes, scores, sorted_scores, order, sorted,
                       starts, ends, stream) != cudaSuccess)
            return GGML_STATUS_FAILED;
        std::swap(order, sorted);
    }

    p.q.order = p.k.order = p.v.order = order;
    const float scale                 = params.scale * sageattention::math::log2e;
    auto int8                         = sage::prepare_int8<SOL_DIM, sage::int8_attention_rotation, true>(stream, p, data, attention.int8);
    int8.routed_tiles                 = routes;
    int8.proxy_log_norm               = proxy_log_norm;
    const auto* exact_k_mean          = reinterpret_cast<const float*>(data + attention.int8.k_mean);
    sol_pack_query<true><<<dim3(attention.tokens / 8, planes), 256, 0, stream>>>(
        p.q, qb, exact_k_mean, proxy_log_norm, p.lq, attention.tokens, p.hq, scale);
    spark_block_means<<<dim3(attention.blocks, planes), SOL_DIM, 0, stream>>>(
        p.q, p.k, q_mean, k_mean, p.hq, p.lq, attention.blocks);
    spark_query_anchor<<<planes, SOL_DIM, 0, stream>>>(q_mean, anchor, p.lq, attention.blocks);
    spark_reweight<<<dim3(attention.padded_blocks, planes), SOL_DIM, 0, stream>>>(
        p.k, p.v, anchor, kc, vc, bias, p.hq, p.lq, attention.padded_blocks, scale);
    const dim3 grid(attention.blocks, planes);
    if (attention.blocks <= 256)
        spark_topk<1><<<grid, SPARK_ROUTE_THREADS, 0, stream>>>(q_mean, k_mean, routes, attention.blocks, prefix_blocks, keep_video);
    else if (attention.blocks <= 1024)
        spark_topk<4><<<grid, SPARK_ROUTE_THREADS, 0, stream>>>(q_mean, k_mean, routes, attention.blocks, prefix_blocks, keep_video);
    else
        spark_topk<SPARK_ROUTE_ITEMS><<<grid, SPARK_ROUTE_THREADS, 0, stream>>>(q_mean, k_mean, routes, attention.blocks, prefix_blocks, keep_video);
    sol_route<true><<<grid, dim3(32, 4), 0, stream>>>(qb, kc, vc, nullptr, p.out, routes, proxy_log_norm,
                                                      p.lq, attention.tokens, attention.padded_blocks, p.hq, prefix_blocks,
                                                      scale, bias, order);
    if (!sage::launch_int8_kernel<SOL_DIM, SOL_BLOCK, sageattention::Int8MaskMode::kNone, true>(stream, int8, p.lq, p.hq, p.batch))
        return GGML_STATUS_FAILED;
    return cudaGetLastError() == cudaSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

#endif
