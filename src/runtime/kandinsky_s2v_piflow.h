#ifndef __SD_RUNTIME_KANDINSKY_S2V_PIFLOW_H__
#define __SD_RUNTIME_KANDINSKY_S2V_PIFLOW_H__

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace KandinskyS2V {
    // One student evaluation per segment. Layout is [frame, grid, pixel, channel],
    // with contiguous channels. The same schedule applies to all frames.
    class PiFlow {
        static constexpr float eps   = 1e-6f;
        static constexpr float shift = 10.0f;
        int steps;
        int index = 0;
        float raw = 1.0f;

        static float warp(float t) {
            return shift * t / (1.0f + (shift - 1.0f) * t);
        }

    public:
        explicit PiFlow(int count = 16)
            : steps(count) {
            if (count < 1)
                throw std::invalid_argument("invalid pi-Flow step count");
        }

        bool done() const { return index == steps; }
        float sigma() const { return warp(raw); }

        void advance(float* latent, const float* grid, size_t frames, size_t frame_size, int points = 5) {
            if (done() || !latent || !grid || frames == 0 || frame_size == 0 || points < 2)
                throw std::invalid_argument("invalid pi-Flow segment");

            const float length    = (index + 1 == steps ? 0.5f : 1.0f) / (steps - 0.5f);
            const float dst       = std::max(eps, raw - length);
            const float src_sigma = sigma();
            const float start     = src_sigma / (shift + (1.0f - shift) * src_sigma);
            // The trained policy clamps its endpoint to zero, the outer sampler to eps.
            const float end  = std::max(0.0f, start - length);
            const float span = std::max(eps, start - end);
            const int count  = std::max(1, int(std::nearbyint((raw - dst) * 128.0f)));
            const float dt   = (raw - dst) / count;
            // Keep the segment's original latent for all x0 predictions.
            std::vector<float> original(frame_size);
            for (size_t f = 0; f < frames; ++f) {
                float* x = latent + f * frame_size;
                std::copy_n(x, frame_size, original.begin());
                float t = raw;
                for (int j = 0; j < count; ++j) {
                    const float s     = warp(t);
                    const float u     = s / (shift + (1.0f - shift) * s);
                    const float pos   = std::clamp((u - end) / span, 0.0f, 1.0f) * (points - 1);
                    const int k       = std::min(int(pos), points - 2);
                    const float* a    = grid + (f * points + k) * frame_size;
                    const float* b    = a + frame_size;
                    t                 = std::max(0.0f, t - dt);
                    const float delta = warp(t) - s;
                    for (size_t i = 0; i < frame_size; ++i) {
                        const float lo = original[i] - src_sigma * a[i];
                        const float hi = original[i] - src_sigma * b[i];
                        const float x0 = (k + 1 - pos) * lo + (pos - k) * hi;
                        x[i] += ((x[i] - x0) / std::max(s, eps)) * delta;
                    }
                }
            }
            raw = dst;
            ++index;
        }
    };
}  // namespace KandinskyS2V
#endif
