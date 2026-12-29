#include "core/cuda/runtime.h"
#include "core/vae_tile.h"

namespace SD_CUDA_NAMESPACE {
    struct DeviceTiles : sd::VAETileShape {
        float* tile;
        const float* latent;
        float* canvas;
        float* tail;
        uint8_t* packed;
        const float* weights;
    };

    static DeviceTiles device_tiles(const sd::VAETileLayout& l) {
        return {l, static_cast<float*>(l.tile->data), static_cast<const float*>(l.latent->data),
                l.canvas ? static_cast<float*>(l.canvas->data) : nullptr, l.tail ? static_cast<float*>(l.tail->data) : nullptr,
                l.packed ? static_cast<uint8_t*>(l.packed->data) : nullptr,
                l.weights ? static_cast<const float*>(l.weights->data) : nullptr};
    }

    static __global__ void split_tile(DeviceTiles l, int left, int top, int start) {
        const int i    = blockIdx.x * blockDim.x + threadIdx.x;
        const int t    = blockIdx.y % l.tile_frames;
        const int c    = blockIdx.y / l.tile_frames;
        const int area = l.tile_w * l.tile_h;
        if (i >= area)
            return;
        const int x                           = (left + i % l.tile_w) % l.width;
        const int y                           = (top + i / l.tile_w) % l.height;
        l.tile[size_t(blockIdx.y) * area + i] = l.latent[((size_t(c) * l.frames + start + t) * l.height + y) * l.width + x];
    }

    static bool vae_split(ggml_backend_t backend, const sd::VAETileLayout& l, int x, int y, int start) {
        ggml_ext_gpu_context ctx;
        if (!cuda_context(backend, &ctx))
            return false;
        const dim3 grid((l.tile_w * l.tile_h + 255) / 256, l.tile_frames * l.channels);
        split_tile<<<grid, 256, 0, static_cast<CUDAStream>(ctx.stream)>>>(device_tiles(l), x, y, start);
        return cuda_last_error() == cuda_success;
    }

    static __global__ void merge_tile(DeviceTiles l, TileSpan x, TileSpan y, const float* src) {
        const int w = l.tile_w * l.scale;
        const int h = l.tile_h * l.scale;
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= w * h)
            return;
        const int count    = l.stride + l.overlap;
        const int t        = blockIdx.y % l.merge_frames;
        const int c        = blockIdx.y / l.merge_frames;
        const int src_t    = t + l.padding + (t >= l.stride ? l.padding : 0);
        const float value  = src[(size_t(c) * l.decoded_frames + src_t) * h * w + i];
        const size_t plane = size_t(c) * count + l.frame_offset + t;
        if (l.weights) {
            const auto* weights = l.weights + 2 * (l.weight_offset + t);
            float& dst          = l.canvas[plane * h * w + i];
            dst                 = (dst + value * weights[0]) / weights[1];
            return;
        }
        const int width  = l.width * l.scale;
        const int height = l.height * l.scale;
        const int u = i % w, v = i / w;
        const float wx = sd_tile_weight(u, w, x.overlap_before * l.scale, x.overlap_after * l.scale);
        const float wy = sd_tile_weight(v, h, y.overlap_before * l.scale, y.overlap_after * l.scale);
        const int dx   = (x.offset * l.scale + u) % width;
        const int dy   = (y.offset * l.scale + v) % height;
        // Each tile runs on the same stream, so overlapping tiles never update a pixel concurrently.
        l.canvas[(plane * height + dy) * width + dx] += wx * wy * value;
    }

    static bool vae_merge(ggml_backend_t backend, const sd::VAETileLayout& l, TileSpan x, TileSpan y, const ggml_tensor* output) {
        ggml_ext_gpu_context ctx;
        if (!cuda_context(backend, &ctx))
            return false;
        const dim3 grid((l.tile_w * l.tile_h * l.scale * l.scale + 255) / 256, l.colors * l.merge_frames);
        merge_tile<<<grid, 256, 0, static_cast<CUDAStream>(ctx.stream)>>>(device_tiles(l), x, y, static_cast<const float*>(output->data));
        return cuda_last_error() == cuda_success;
    }

    static __global__ void finish_window(DeviceTiles l, int area, bool first, bool last) {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= area)
            return;
        const int t        = blockIdx.y;
        const int c        = blockIdx.z;
        const size_t index = (size_t(c) * (l.stride + l.overlap) + t) * area + i;
        float value        = l.canvas[index];
        if (t < l.overlap) {
            const size_t tail_index = (size_t(c) * l.overlap + t) * area + i;
            if (!first) {
                const float b = float(t) / l.overlap;
                value         = l.tail[tail_index] * (1.f - b) + value * b;
            }
            if (!last)
                l.tail[tail_index] = l.canvas[index + size_t(l.stride) * area];
        }
        if (l.normalize)
            value = fmaxf(0.f, fminf(1.f, (value + 1.f) * 0.5f));
        if (l.packed)
            l.packed[(size_t(t) * area + i) * l.colors + c] = uint8_t(fminf(1.f, fmaxf(0.f, value)) * 255.f + 0.5f);
        else
            l.canvas[index] = value;
    }

    static bool vae_finish(ggml_backend_t backend, const sd::VAETileLayout& l, int frames, bool first, bool last) {
        ggml_ext_gpu_context ctx;
        if (!cuda_context(backend, &ctx))
            return false;
        const int area = l.width * l.height * l.scale * l.scale;
        const dim3 grid((area + 255) / 256, frames, l.colors);
        finish_window<<<grid, 256, 0, static_cast<CUDAStream>(ctx.stream)>>>(device_tiles(l), area, first, last);
        return cuda_last_error() == cuda_success;
    }

#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__MUSA_ARCH__)
    // HIP and MUSA can emit namespace-scope constants into the device image, but these launchers are host-only.
#if defined(SD_CUDA_VENDOR_HIP)
    std::unique_ptr<sd::VAETileCache> tile_cache(ggml_backend_t, ggml_context*);
    const sd::VAETileOps vae_tile_ops{vae_split, vae_merge, vae_finish, tile_cache};
#else
    const sd::VAETileOps vae_tile_ops{vae_split, vae_merge, vae_finish};
#endif
#endif
}
