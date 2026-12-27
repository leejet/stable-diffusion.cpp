#include "dgl/ops/face.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "dgl/ops/image.h"

namespace sd::dgl::ops {
    // Five-point FFHQ template for a 512x512 crop.
    static constexpr double template_size = 512.0;
    static constexpr std::array<double, 10> face_template{192.98138, 239.94708, 318.90277, 240.1936, 256.63416, 314.01935, 201.26117, 371.41043, 313.08905, 371.15118};
    // Gray used by facexlib outside the image.
    static constexpr std::array<float, 3> outside_color{132.f, 133.f, 135.f};

    // Smallest summed squared distance of the landmarks from their center, in
    // pixels. Below it the points coincide and define no rotation or scale.
    static constexpr double min_landmark_spread = 1e-6;

    static uint8_t to_byte(float value) {
        return uint8_t(std::clamp(std::lround(value), 0L, 255L));
    }

    // Least-squares similarity transform (rotation, uniform scale, translation)
    // from the landmarks to the template, in closed form.
    sd::AffineMatrix face_alignment(const std::array<float, 10>& landmarks, int size) {
        const auto& reference = face_template;
        double sx = 0, sy = 0, dx = 0, dy = 0;
        for (int i = 0; i < 5; i++) {
            sx += landmarks[2 * i] / 5.0;
            sy += landmarks[2 * i + 1] / 5.0;
            dx += reference[2 * i] / 5.0;
            dy += reference[2 * i + 1] / 5.0;
        }
        // With both point sets centered, the best rotation and scale follow from
        // the summed dot and cross products.
        double dot = 0, cross = 0, energy = 0;
        for (int i = 0; i < 5; i++) {
            const double px = landmarks[2 * i] - sx, py = landmarks[2 * i + 1] - sy;
            const double qx = reference[2 * i] - dx, qy = reference[2 * i + 1] - dy;
            dot += px * qx + py * qy;
            cross += px * qy - py * qx;
            energy += px * px + py * py;
        }
        if (!std::isfinite(energy) || energy < min_landmark_spread)
            throw std::runtime_error("face landmarks are degenerate");
        const double scale = size / template_size;
        const double a = scale * dot / energy, b = scale * cross / energy;
        return {a, -b, scale * dx - a * sx + b * sy, b, a, scale * dy - b * sx - a * sy};
    }

    std::array<float, 10> centered_landmarks(int width, int height) {
        const double side = std::min(width, height);
        const double left = (width - side) / 2, top = (height - side) / 2;
        std::array<float, 10> landmarks;
        for (int i = 0; i < 5; i++) {
            landmarks[2 * i]     = float(left + face_template[2 * i] / template_size * side);
            landmarks[2 * i + 1] = float(top + face_template[2 * i + 1] / template_size * side);
        }
        return landmarks;
    }

    std::shared_ptr<sd_tensor_t> align_face(const sd::Image& image, const sd::AffineMatrix& matrix, int size) {
        auto result        = allocate_image(size, size, 3);
        auto output        = image_view(*result);
        const auto inverse = sd::invert_affine(matrix);
        const sd::ImageSampler sampler(image, false, false, outside_color);
        for (int y = 0; y < size; y++) {
            for (int x = 0; x < size; x++) {
                const auto color = sampler(x, y, inverse);
                for (int c = 0; c < 3; c++)
                    output.data[(size_t(y) * size + x) * 3 + c] = to_byte(color[c]);
            }
        }
        return result;
    }

    // The restored face is RGB, so a grayscale canvas needs three channels.
    static std::shared_ptr<sd_tensor_t> grayscale_to_rgb(const sd::Image& image) {
        auto result         = allocate_image(int(image.width), int(image.height), 3);
        auto output         = image_view(*result);
        const size_t pixels = size_t(image.width) * image.height;
        for (size_t i = 0; i < pixels; i++)
            std::fill_n(output.data + i * 3, 3, image.data[i]);
        return result;
    }

    std::shared_ptr<sd_tensor_t> paste_face(const sd::Image& canvas, const sd::Image& face, const sd::AffineMatrix& matrix, float opacity, float feather) {
        auto result        = canvas.channel == 1 ? grayscale_to_rgb(canvas) : copy_image(canvas);
        auto output        = image_view(*result);
        const auto inverse = sd::invert_affine(matrix);
        const double right = face.width - 1.0, bottom = face.height - 1.0;
        // Limit the work to the bounding box of the pasted square.
        double x1 = canvas.width, y1 = canvas.height, x2 = -1, y2 = -1;
        for (const auto& [u, v] : {std::pair{0.0, 0.0}, std::pair{right, 0.0}, std::pair{0.0, bottom}, std::pair{right, bottom}}) {
            const double x = inverse[0] * u + inverse[1] * v + inverse[2], y = inverse[3] * u + inverse[4] * v + inverse[5];
            x1 = std::min(x1, x);
            y1 = std::min(y1, y);
            x2 = std::max(x2, x);
            y2 = std::max(y2, y);
        }
        const int left    = int(std::clamp(std::floor(x1), 0.0, double(canvas.width)));
        const int top     = int(std::clamp(std::floor(y1), 0.0, double(canvas.height)));
        const int end_x   = int(std::clamp(std::ceil(x2), -1.0, canvas.width - 1.0));
        const int end_y   = int(std::clamp(std::ceil(y2), -1.0, canvas.height - 1.0));
        const double band = std::max(1.0, double(feather) * face.width);
        // Smoothstep from the border to full weight, so no edge remains visible.
        auto ramp = [&](double position, double last) {
            const double t = std::clamp(std::min(position, last - position) / band, 0.0, 1.0);
            return t * t * (3.0 - 2.0 * t);
        };
        const sd::ImageSampler sampler(face, true, true);
        for (int y = top; y <= end_y; y++) {
            for (int x = left; x <= end_x; x++) {
                // Position of this image pixel inside the restored face.
                const double u     = matrix[0] * x + matrix[1] * y + matrix[2];
                const double v     = matrix[3] * x + matrix[4] * y + matrix[5];
                const float weight = float(ramp(u, right) * ramp(v, bottom)) * opacity;
                if (weight <= 0.f)
                    continue;
                const auto color = sampler(x, y, matrix);
                uint8_t* pixel   = output.data + (size_t(y) * canvas.width + x) * output.channel;
                for (int c = 0; c < 3; c++)
                    pixel[c] = to_byte(pixel[c] + (std::clamp(color[c], 0.f, 255.f) - pixel[c]) * weight);
            }
        }
        return result;
    }
}
