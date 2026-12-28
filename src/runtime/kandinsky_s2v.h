#ifndef __SD_RUNTIME_KANDINSKY_S2V_H__
#define __SD_RUNTIME_KANDINSKY_S2V_H__
#include <cstdint>
#include <string>
#include <vector>

namespace KandinskyS2V {
    using CheckCancelled = void (*)();

    struct Models {
        std::string dit, vae, thinker, tokenizer, clip;
        bool pro = false;
    };

    struct Conditioning {
        std::vector<float> text, audio, pooled, reference;
    };

    // RGB and decoded frames are interleaved. PCM is mono, 16 kHz.
    void generate(const Models& models, const std::string& prompt, uint64_t seed, const std::vector<float>& rgb, std::vector<float> pcm, int width, int height, int frames, uint8_t* output, CheckCancelled check_cancelled);

    void condition(const Models& models, const std::vector<int>& tokens, size_t prefix, const std::vector<int>& clip_ids, const std::vector<float>& mel, Conditioning& result, CheckCancelled check_cancelled);
    std::vector<float> noise(uint64_t seed, int count, int chunk = 0);
    std::vector<float> encode(const std::string& path, const std::vector<float>& rgb, int h, int w, uint64_t seed);
    void decode(const std::string& path, std::vector<float> z, int h, int w, int frames, uint8_t* output, CheckCancelled check_cancelled);
}
#endif  // __SD_RUNTIME_KANDINSKY_S2V_H__
