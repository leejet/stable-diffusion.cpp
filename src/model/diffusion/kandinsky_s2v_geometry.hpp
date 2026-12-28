#ifndef __SD_MODEL_DIFFUSION_KANDINSKY_S2V_GEOMETRY_HPP__
#define __SD_MODEL_DIFFUSION_KANDINSKY_S2V_GEOMETRY_HPP__

#include <cmath>
#include <stdexcept>
#include <vector>

namespace KandinskyS2V {
    struct Geometry {
        int frames, height, width;
        Geometry(int f, int h, int w)
            : frames(f), height(h), width(w) {
            if (f < 2 || h <= 0 || w <= 0 || h % 8 || w % 8)
                throw std::invalid_argument("invalid latent geometry");
        }
        int spatial() const { return height * width / 4; }
        int noisy() const { return frames * spatial(); }

        // The student head emits [patch,grid,channel,dy,dx], the sampler uses
        // [frame,grid,y,x,channel]. Patch order differs from the input projection.
        std::vector<float> unpack(const float* head, int points = 5) const {
            std::vector<float> grid(frames * points * height * width * 16);
            for (int t = 0; t < frames; ++t)
                for (int p = 0; p < points; ++p)
                    for (int y = 0; y < height; ++y)
                        for (int x = 0; x < width; ++x) {
                            int patch = (t * height / 2 + y / 2) * (width / 2) + x / 2;
                            int src   = (patch * points + p) * 64 + (y % 2) * 2 + x % 2;
                            int dst   = (((t * points + p) * height + y) * width + x) * 16;
                            for (int ch = 0; ch < 16; ++ch)
                                grid[dst + ch] = head[src + 4 * ch];
                        }
            return grid;
        }

        static std::vector<float> timesteps(float sigma, int dim) {
            std::vector<float> time(2 * dim);
            for (int row = 0; row < 2; ++row) {
                for (int i = 0; i < dim / 2; ++i) {
                    const float theta             = row * sigma * 1000.f * std::exp(-std::log(10000.f) * i / (dim / 2));
                    time[row * dim + i]           = std::cos(theta);
                    time[row * dim + i + dim / 2] = std::sin(theta);
                }
            }
            return time;
        }

        // First frame is causal and receives one token.
        int audio_frame(int i, int tokens) const {
            return i == 0 ? 0 : (i * (frames - 1) + tokens - 2) / (tokens - 1);
        }
        std::vector<float> patches(const float* x, int duration, int stride) const {
            if (height % (2 * stride) || width % (2 * stride) || duration % stride)
                throw std::invalid_argument("invalid FramePack geometry");
            std::vector<float> data;
            data.reserve(duration * height * width * 16);
            for (int t = 0; t < duration; t += stride)
                for (int y = 0; y < height; y += 2 * stride)
                    for (int x0 = 0; x0 < width; x0 += 2 * stride)
                        for (int dt = 0; dt < stride; dt++)
                            for (int dy = 0; dy < 2 * stride; dy++) {
                                auto p = x + (((t + dt) * height + y + dy) * width + x0) * 16;
                                data.insert(data.end(), p, p + 32 * stride);
                            }
            return data;
        }

        // Coefficients multiply x and its adjacent-pair swap respectively.
        static void axis(std::vector<float>& data, float pos, int dim, bool sine) {
            for (int i = 0; i < dim; i += 2) {
                float a = pos * std::exp(-std::log(10000.f) * i / dim);
                data.push_back(sine ? -std::sin(a) : std::cos(a));
                data.push_back(sine ? std::sin(a) : std::cos(a));
            }
        }
        std::vector<float> visual_rope(bool sine, int head) const {
            std::vector<float> v;
            auto append = [&](int start, int count, int stride) {
                for (int t = start; t < start + count; t += stride)
                    for (int y = 0; y < height / 2; y += stride)
                        for (int x = 0; x < width / 2; x += stride) {
                            axis(v, t, head / 4, sine);
                            axis(v, y / 2.f, 3 * head / 8, sine);
                            axis(v, x / 2.f, 3 * head / 8, sine);
                        }
            };
            append(-30, 24, 4);
            append(-6, 4, 2);
            append(-2, 2, 1);
            append(40, 1, 1);
            append(0, frames, 1);
            return v;
        }
        std::vector<float> mask(int tokens) const {
            if (tokens < frames)
                throw std::invalid_argument("insufficient audio tokens");
            std::vector<float> a(tokens * noisy(), -INFINITY);
            for (int i = 0; i < tokens; i++) {
                int base = audio_frame(i, tokens) * spatial();
                for (int j = 0; j < spatial(); j++)
                    a[(base + j) * tokens + i] = 0;
            }
            return a;
        }
    };
}  // namespace KandinskyS2V
#endif
