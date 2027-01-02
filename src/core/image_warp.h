#ifndef __SD_CORE_IMAGE_WARP_H__
#define __SD_CORE_IMAGE_WARP_H__

#include <array>

#include "core/media.h"

namespace sd {
    // Row-major 2x3 matrix between pixel-center coordinates.
    using AffineMatrix = std::array<double, 6>;

    // Throws if the matrix cannot be inverted.
    AffineMatrix invert_affine(const AffineMatrix& matrix);

    // Averages several samples per output pixel when the matrix shrinks the image,
    // because a single bilinear or cubic sample would alias.
    class ImageSampler {
        const Image& image_;
        bool cubic_;
        bool clamp_edges_;
        std::array<float, 3> border_;

        float fetch(int x, int y, int channel) const;
        std::array<float, 3> sample(double x, double y) const;

    public:
        // `border` is the color outside the image unless the edges are clamped.
        ImageSampler(const Image& image, bool cubic, bool clamp_edges, std::array<float, 3> border = {});
        // `to_source` maps the output pixel (x, y) to a position in the image.
        std::array<float, 3> operator()(double x, double y, const AffineMatrix& to_source) const;
    };
}

#endif
