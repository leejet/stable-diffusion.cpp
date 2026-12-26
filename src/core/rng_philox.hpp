#ifndef __SD_CORE_RNG_PHILOX_HPP__
#define __SD_CORE_RNG_PHILOX_HPP__

#include <cmath>
#include <cstdint>
#include <vector>

#include "core/rng.hpp"

// RNG imitiating torch cuda randn on CPU.
// Port from: https://github.com/AUTOMATIC1111/stable-diffusion-webui/blob/5ef669de080814067961f28357256e8fe27544f4/modules/rng_philox.py
class PhiloxRNG : public RNG {
private:
    uint64_t seed;
    uint32_t offset;

    static constexpr float two_pow32_inv     = 2.3283064e-10f;
    static constexpr float two_pow32_inv_2pi = 2.3283064e-10f * 6.2831855f;

    float box_muller(float x, float y) {
        float u = x * two_pow32_inv + two_pow32_inv / 2;
        float v = y * two_pow32_inv_2pi + two_pow32_inv_2pi / 2;

        float s = sqrt(-2.0f * log(u));

        float r1 = s * sin(v);
        return r1;
    }

public:
    PhiloxRNG(uint64_t seed = 0) {
        this->seed   = seed;
        this->offset = 0;
    }

    void manual_seed(uint64_t seed) override {
        this->seed   = seed;
        this->offset = 0;
    }

    std::vector<float> randn(uint32_t n) override {
        std::vector<float> result(n);
        // Keep the CUDA counter layout: one subsequence per sample, one offset per draw.
        const uint32_t draw = offset++;
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t x0 = draw, x1 = 0, x2 = i, x3 = 0;
            uint32_t k0 = static_cast<uint32_t>(seed), k1 = static_cast<uint32_t>(seed >> 32);
            for (int round = 0; round < 10; ++round) {
                const uint64_t p0 = 0xD2511F53ULL * x0;
                const uint64_t p1 = 0xCD9E8D57ULL * x2;
                x0 = static_cast<uint32_t>(p1 >> 32) ^ x1 ^ k0;
                x1 = static_cast<uint32_t>(p1);
                x2 = static_cast<uint32_t>(p0 >> 32) ^ x3 ^ k1;
                x3 = static_cast<uint32_t>(p0);
                k0 += 0x9E3779B9u;
                k1 += 0xBB67AE85u;
            }
            result[i] = box_muller(static_cast<float>(x0), static_cast<float>(x1));
        }
        return result;
    }
};

#endif  // __SD_CORE_RNG_PHILOX_HPP__
