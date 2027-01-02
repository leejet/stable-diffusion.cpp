#include <limits>
#include "dgl/bindings/kandinsky_s2v.h"
#include "dgl/bindings/arguments.h"
#include "dgl/run_events.h"
#include "runtime/audio_processing.h"
#include "runtime/kandinsky_s2v.h"

namespace sd::dgl {
#ifdef SD_KANDINSKY_CUDA
    // Separable bilinear resize with a widened kernel when downsampling.
    // Compute only the center crop, rounding to 8 bits after each pass.
    template <class Read>
    static float filter(int x, int length, int scaled, int target, Read read) {
        double scale  = double(length) / scaled;
        double radius = std::max(1., scale);
        double center = (x + std::nearbyint((scaled - target) * .5) + .5) * scale - .5;
        double sum = 0, total = 0;
        for (int j = std::max(0, int(std::ceil(center - radius))); j < length && j < center + radius; ++j) {
            double weight = 1 - std::abs(center - j) / radius;
            sum += weight * read(j);
            total += weight;
        }
        return float(std::round(sum / total));
    }

    static std::vector<float> reference(const sd::Image& image, int width, int height) {
        const int w = image.width, h = image.height, c = image.channel;
        if (w <= 0 || h <= 0 || c <= 0)
            throw std::runtime_error("Invalid Kandinsky reference image");
        const double scale = std::max(double(width) / w, double(height) / h);
        if (std::max(w, h) * scale > std::numeric_limits<int>::max())
            throw std::runtime_error("Kandinsky reference aspect ratio is too large");
        int sw = int(std::nearbyint(w * scale)), sh = int(std::nearbyint(h * scale));
        std::vector<float> tmp(size_t(h) * width), result(width * height * 3);
        for (int k = 0; k < 3; ++k) {
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < width; ++x)
                    tmp[size_t(y) * width + x] = filter(x, w, sw, width, [&](int j) {
                        return image.data[(size_t(y) * w + j) * c + (c >= 3 ? k : 0)];
                    });
            for (int y = 0; y < height; ++y)
                for (int x = 0; x < width; ++x)
                    result[(y * width + x) * 3 + k] = filter(y, h, sh, height, [&](int j) {
                                                          return tmp[size_t(j) * width + x];
                                                      }) /
                                                      255.f;
        }
        return result;
    }
#endif

    Value execute_kandinsky_s2v(Values& args, RunState& state, bool pro) {
#ifndef SD_KANDINSKY_CUDA
        throw std::runtime_error("Kandinsky S2V Distill requires SD_CUDA with bundled ggml");
#else
        if (state.dry_run)
            throw std::runtime_error("Kandinsky S2V does not support memory estimation; use --check for syntax");
        const auto w = get_int(args, "width"), h = get_int(args, "height");
        if (!((w == 512 && (h == 512 || h == 768)) || (w == 768 && h == 512)))
            throw std::runtime_error("S2V Distill supports 512x512, 768x512 or 512x768");
        const auto image = image_view(args.at("image"));
        const auto audio = audio_view(*object<sd_tensor_t>(args, "samples"), get_int(args, "sample_rate"));
        if (!audio.sample_count || audio.sample_count > 300ULL * audio.sample_rate)
            throw std::runtime_error("S2V Distill expects nonempty audio up to 300 seconds");
        int frames = std::max(1, int(25ULL * audio.sample_count / audio.sample_rate));
        const KandinskyS2V::Models models{get_string(args, "dit"), get_string(args, "vae"), get_string(args, "omni"),
                                          get_string(args, "tokenizer"), get_string(args, "clip"), pro};
        for (const auto* path : {&models.dit, &models.vae, &models.thinker, &models.tokenizer, &models.clip}) {
            require_file_access(*path, SD_DGL_FILE_READ_MODEL);
            if (!std::filesystem::is_regular_file(std::filesystem::u8path(*path)))
                throw std::runtime_error("missing Kandinsky S2V model file: " + *path);
        }
        check_run_cancelled();
        auto mono = sd::audio::downmix_to_mono(audio.data, audio.sample_count, audio.channels);
        auto pcm  = sd::audio::resample_audio(mono.data(), mono.size(), audio.sample_rate, 16000);
        if (pcm.empty())
            throw std::runtime_error("could not resample speech");
        auto output = make_tensor(SD_TENSOR_U8, std::vector<int64_t>{3, w, h, frames});
        KandinskyS2V::generate(models, get_string(args, "prompt"), get_int(args, "seed"), reference(image, w, h),
                               std::move(pcm), w, h, frames, static_cast<uint8_t*>(output->mutable_data()), check_run_cancelled);
        return Value::object(std::move(output));
#endif
    }
}
