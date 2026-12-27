#pragma once

#include <cuda_runtime.h>
#include <cutlass/gemm/gemm.h>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

#include "ggml-ext.h"

namespace sd_i8_tiles {
    template <int M, int N, int WM, int Stages = 4, int Band = 1>
    struct TileConfig {
        using Tile                   = cutlass::gemm::GemmShape<M, N, 64>;
        using Warp                   = cutlass::gemm::GemmShape<WM, 64, 64>;
        static constexpr int kStages = Stages;
        static constexpr int kBand   = Band;
    };

    constexpr int stream_k_rows = 8192;
    using Wide                  = TileConfig<128, 256, 64, 4, 4>;
    using Square                = TileConfig<128, 128, 64, 3, 4>;
    using Small                 = TileConfig<64, 128, 32>;
    using Narrow                = TileConfig<16, 128, 16>;

    template <class Config>
    static int64_t tile_count(int64_t rows, int64_t n) {
        return ((rows + Config::Tile::kM - 1) / Config::Tile::kM) * ((n + Config::Tile::kN - 1) / Config::Tile::kN);
    }

    enum Tile {
        TILE_128_256,
        TILE_128_128,
        TILE_64_128,
        TILE_16_128,
    };

    static bool small_rows_enabled(int64_t rows, int64_t n, int64_t k) {
        static const char* setting = std::getenv("GGML_CUDA_I8_SMALL_ROWS");
        return setting ? std::atoi(setting) != 0 : rows < 32 && n >= 4096 && k >= 4096;
    }

    static Tile select_tile(int64_t rows, int64_t n, int nsm) {
        if (rows < 32) {
            return TILE_16_128;
        }
        if (tile_count<Narrow>(rows, n) <= nsm) {
            return TILE_16_128;
        }
        if (tile_count<Small>(rows, n) <= nsm) {
            return TILE_64_128;
        }
        const int64_t wide_tiles   = tile_count<Wide>(rows, n);
        const int64_t square_tiles = tile_count<Square>(rows, n);
        // A narrower tile costs more per output element, but can waste less of the last wave.
        const double wide_cost   = double((wide_tiles + nsm - 1) / nsm) / wide_tiles;
        const double square_cost = 1.08 * double((square_tiles + nsm - 1) / nsm) / square_tiles;
        return wide_cost <= square_cost ? TILE_128_256 : TILE_128_128;
    }

    struct DeviceInfo {
        int ordinal          = -1;
        int major            = 0;
        int minor            = 0;
        int sms              = 0;
        int threads_per_sm   = 0;
        size_t shared        = 0;
        size_t shared_per_sm = 0;
    };
    inline DeviceInfo device_info(ggml_backend_dev_t device) {
        static std::mutex mutex;
        static std::unordered_map<ggml_backend_dev_t, DeviceInfo> cache;
        std::lock_guard<std::mutex> lock(mutex);
        auto found = cache.find(device);
        if (found != cache.end())
            return found->second;
        DeviceInfo info;
        auto reg             = ggml_backend_dev_backend_reg(device);
        auto query           = reinterpret_cast<ggml_ext_cuda_device_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_cuda_device_v1"));
        int ordinal          = query ? query(device) : -1;
        cudaDeviceProp props = {};
        if (ordinal >= 0 && cudaGetDeviceProperties(&props, ordinal) == cudaSuccess)
            info = {ordinal, props.major, props.minor, props.multiProcessorCount, props.maxThreadsPerMultiProcessor,
                    size_t(props.sharedMemPerBlockOptin), size_t(props.sharedMemPerMultiprocessor)};
        cache.emplace(device, info);
        return info;
    }

    static bool full_waves(int64_t tiles, int64_t wave) {
        // Bound the cost of the last partial wave to 1/32 of the scheduled work.
        return wave > 0 && tiles * 32 >= ((tiles + wave - 1) / wave) * wave * 31;
    }

    static bool prefer_wide(const DeviceInfo& device, int64_t rows, int64_t n, int64_t k) {
        // On Ada one four-stage wide CTA fits per SM. Full waves avoid Stream-K reductions.
        // Changing the reduction order is only safe when the accumulator cannot saturate.
        constexpr int max_product = INT8_MIN * INT8_MIN;
        return device.major == 8 && device.minor == 9 && rows >= stream_k_rows &&
               k <= INT_MAX / max_product && n % Wide::Tile::kN == 0 && full_waves(tile_count<Wide>(rows, n), device.sms);
    }

    static bool prefer_square(const DeviceInfo& device, int64_t rows, int64_t n) {
        // The three-stage kernel fits two CTAs per SM on Ada. Keep the default tile
        // when the whole grid already fits in one wave.
        constexpr int blocks_per_sm = 2;
        return device.major == 8 && device.minor == 9 && rows < stream_k_rows &&
               tile_count<Square>(rows, n) > blocks_per_sm * device.sms;
    }
}
