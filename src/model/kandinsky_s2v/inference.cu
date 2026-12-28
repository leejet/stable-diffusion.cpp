#include <curand_kernel.h>
#include "omni.cuh"
#include "runtime/kandinsky_s2v.h"
#include "vae.cuh"

namespace KandinskyS2V {
    using namespace gpu;
    using namespace std;

    // Use independent Philox subsequences per thread, four Gaussian samples per call.
    static __global__ void normal_kernel(float* data, int n, uint64_t seed, uint64_t offset) {
        int i      = blockIdx.x * blockDim.x + threadIdx.x;
        int stride = gridDim.x * blockDim.x;
        curandStatePhilox4_32_10_t state;
        curand_init(seed, i, offset, &state);
        for (; i < n; i += 4 * stride) {
            float4 a = curand_normal4(&state);
            data[i]  = a.x;
            if (i + stride < n)
                data[i + stride] = a.y;
            if (i + 2 * stride < n)
                data[i + 2 * stride] = a.z;
            if (i + 3 * stride < n)
                data[i + 3 * stride] = a.w;
        }
    }

    vector<float> noise(uint64_t seed, int count, int chunk) {
        cudaDeviceProp prop{};
        ck(cudaGetDeviceProperties(&prop, 0));
        int grid = min(blocks(count), prop.multiProcessorCount * (prop.maxThreadsPerMultiProcessor / 256));
        int span = grid * 256 * 4;
        Buf<float> buf(count);
        normal_kernel<<<grid, 256>>>(buf.ptr(), count, seed, 4ULL * chunk * ((count + span - 1) / span));
        return buf.cpu();
    }

    void condition(const Models& models, const vector<int>& ids, size_t prefix, const vector<int>& clip_ids, const vector<float>& features, Conditioning& result, CheckCancelled check_cancelled) {
        check_cancelled();
        ck(cudaSetDevice(0));
        {
            omni::Thinker thinker(models.thinker);
            Buf<float> mel(features.size());
            mel.upload(features.data());
            auto a       = thinker.audio(convert<bf>(mel), int(features.size() / 128), check_cancelled);
            result.audio = convert<float>(a).cpu();
            auto text    = convert<float>(thinker.text(ids, check_cancelled)).cpu();
            result.text.assign(text.begin() + prefix * 3584, text.end());
        }
        check_cancelled();
        omni::Clip clip(models.clip);
        auto pooled = clip.forward(clip_ids, check_cancelled).cpu();
        size_t eos  = max_element(clip_ids.begin(), clip_ids.end()) - clip_ids.begin();
        for (size_t j = 0; j < 768; ++j)
            result.pooled.push_back(float(bf(pooled[eos * 768 + j])));
    }

    vector<float> encode(const string& path, const vector<float>& rgb, int h, int w, uint64_t seed) {
        video::Model<fp> model(path, true);
        vector<fp> pixels(rgb.size());
        for (size_t i = 0; i < rgb.size(); ++i)
            pixels[i] = fp(float(fp(rgb[i])) * 2 - 1);
        Buf<fp> input(rgb.size());
        input.upload(pixels.data());
        auto stats = convert<float>(model.encode({1, h * 8, w * 8, 3, input}).data).cpu();
        check(stats.size() == size_t(h * w * 32), "unexpected VAE encoder shape");
        auto eps = noise(seed, h * w * 16);
        vector<float> z(eps.size());
        for (size_t i = 0; i < z.size(); i++) {
            size_t j = i / 16 * 32 + i % 16;
            float sd = float(fp(expf(.5f * clamp(stats[j + 16], -30.f, 20.f))));
            float e  = float(fp(eps[(i % 16) * h * w + i / 16]));
            z[i]     = float(fp(float(fp(stats[j] + float(fp(e * sd)))) * .476986f));
        }
        return z;
    }

    // Decode overlapping windows of five latent frames, blending the shared four RGB frames.
    void decode(const string& path, vector<float> z, int h, int w, int remaining, uint8_t* output, CheckCancelled check_cancelled) {
        video::Model<bf> model(path, false);
        constexpr int frames = 32;
        int area             = h * w;
        for (auto& a : z)
            a /= .476986f;
        vector<float> prev;
        int pixels           = area * 64 * 3;
        constexpr int stride = 3;
        for (int t = 0; t < frames; t += stride) {
            check_cancelled();
            int count = min(5, frames - t);
            Buf<float> raw(count * area * 16);
            raw.upload(z.data() + t * area * 16);
            auto y = model.decode({count, h, w, 16, convert<bf>(raw)});
            check(y.data.size == size_t((count - 1) * 4 + 1) * pixels, "unexpected VAE decoder shape");
            auto v = convert<float>(y.data).cpu();
            if (t) {
                v.erase(v.begin(), v.begin() + pixels);
                int blend = min(4, int(v.size() / pixels));
                for (int i = 0; i < blend * pixels; ++i) {
                    float alpha = float(i / pixels) / blend;
                    v[i]        = float(bf(float(bf(prev[prev.size() - blend * pixels + i] * (1 - alpha))) + float(bf(v[i] * alpha))));
                }
            }
            int emit = min(int(v.size() / pixels), 4 * stride + int(!t));
            emit     = min(emit, remaining);
            for (int i = 0; i < emit * pixels; ++i) {
                if (!std::isfinite(v[i]))
                    throw runtime_error("non-finite VAE output");
                float value = clamp(v[i], -1.f, 1.f);
                output[i]   = uint8_t(float(bf(float(bf(value + 1.f)) * 127.5f)));
            }
            output += emit * pixels;
            remaining -= emit;
            if (!remaining)
                return;
            prev = move(v);
        }
        throw runtime_error("incomplete VAE decode");
    }
}
