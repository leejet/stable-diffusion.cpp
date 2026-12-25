#include "core/image_warp.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace sd {
    // Inverts the 2x2 part and moves the translation to the other side.
    AffineMatrix invert_affine(const AffineMatrix& m) {
        // Guards the division below; usable face matrices are far above this.
        constexpr double min_determinant = 1e-12;
        const double det                 = m[0] * m[4] - m[1] * m[3];
        if (!std::isfinite(det) || std::abs(det) < min_determinant)
            throw std::runtime_error("affine matrix is not invertible");
        const double a = m[4] / det, b = -m[1] / det, c = -m[3] / det, d = m[0] / det;
        return {a, b, -(a * m[2] + b * m[5]), c, d, -(c * m[2] + d * m[5])};
    }

    ImageSampler::ImageSampler(const Image& image, bool cubic, bool clamp_edges, std::array<float, 3> border)
        : image_(image), cubic_(cubic), clamp_edges_(clamp_edges), border_(border) {}

    // Reads one channel. Grayscale images return the same value for all channels.
    float ImageSampler::fetch(int x, int y, int channel) const {
        const int width = int(image_.width), height = int(image_.height);
        if (!clamp_edges_ && (x < 0 || y < 0 || x >= width || y >= height))
            return border_[channel];
        x = std::clamp(x, 0, width - 1);
        y = std::clamp(y, 0, height - 1);
        return image_.data[(size_t(y) * width + x) * image_.channel + (image_.channel < 3 ? 0 : channel)];
    }

    std::array<float, 3> ImageSampler::sample(double x, double y) const {
        // Positions this far outside only read edge or border pixels. The limit
        // also keeps the conversion to int defined for arbitrary matrices.
        constexpr double margin = 4.0;
        if (!std::isfinite(x) || !std::isfinite(y))
            return border_;
        x                    = std::clamp(x, -margin, image_.width + margin);
        y                    = std::clamp(y, -margin, image_.height + margin);
        const double floor_x = std::floor(x), floor_y = std::floor(y);
        const float tx = float(x - floor_x), ty = float(y - floor_y);
        const int first = cubic_ ? -1 : 0, count = cubic_ ? 4 : 2;
        auto weights = [&](float t) -> std::array<float, 4> {
            // Linear interpolation, or Catmull-Rom for cubic.
            if (!cubic_)
                return {1.f - t, t};
            return {((-0.5f * t + 1.f) * t - 0.5f) * t,
                    (1.5f * t - 2.5f) * t * t + 1.f,
                    ((-1.5f * t + 2.f) * t + 0.5f) * t,
                    (0.5f * t - 0.5f) * t * t};
        };
        const auto wx = weights(tx), wy = weights(ty);
        std::array<float, 3> result{};
        for (int j = 0; j < count; j++) {
            for (int i = 0; i < count; i++) {
                const float weight = wx[i] * wy[j];
                for (int c = 0; c < 3; c++)
                    result[c] += weight * fetch(int(floor_x) + first + i, int(floor_y) + first + j, c);
            }
        }
        return result;
    }

    std::array<float, 3> ImageSampler::operator()(double x, double y, const AffineMatrix& m) const {
        // Distance in the source between neighboring output pixels.
        const double step = std::max(std::hypot(m[0], m[3]), std::hypot(m[1], m[4]));
        // Slightly tolerant so that a nearly unscaled image is not blurred.
        constexpr double step_tolerance = 0.05;
        constexpr double max_samples    = 32.0;  // per axis
        const int samples               = std::isfinite(step) ? int(std::clamp(std::ceil(step - step_tolerance), 1.0, max_samples)) : 1;
        std::array<float, 3> result{};
        for (int j = 0; j < samples; j++) {
            for (int i = 0; i < samples; i++) {
                // Spread the samples evenly over the area of the output pixel.
                const double px = x + (i + 0.5) / samples - 0.5, py = y + (j + 0.5) / samples - 0.5;
                const auto color = sample(m[0] * px + m[1] * py + m[2], m[3] * px + m[4] * py + m[5]);
                for (int c = 0; c < 3; c++)
                    result[c] += color[c] / float(samples * samples);
            }
        }
        return result;
    }
}
