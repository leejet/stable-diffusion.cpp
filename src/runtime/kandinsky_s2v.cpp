#include <cstring>
#include "runtime/kandinsky_s2v.h"
#ifdef SD_KANDINSKY_CUDA
#include <filesystem>
#include <fstream>
#include <memory>
#include <tuple>
#include "core/util.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "model/diffusion/kandinsky_s2v.hpp"
#include "model_io/safetensors_io.h"
#include "runtime/kandinsky_s2v_piflow.h"
#include "tokenizers/clip_tokenizer.h"
#include "tokenizers/hf_tokenizer.h"

namespace KandinskyS2V {
    using namespace std;

    // Whisper log-Mel features for mono 16 kHz PCM. Centered 400-point periodic Hann,
    // hop 160, 128 area-normalized Slaney filters. Audio is padded to the chunk boundary.
    static vector<float> mel(const vector<float>& pcm, CheckCancelled check_cancelled) {
        int frames = pcm.size() / 160;
        vector<float> out(frames * 128);
        vector<double> c(201 * 400), s(201 * 400);
        double pi = acos(-1.);
        for (int f = 0; f <= 200; f++)
            for (int j = 0; j < 400; j++) {
                double phase = 2 * pi * j / 400, win = (1 - cos(phase)) * .5;
                c[f * 400 + j] = cos(phase * f) * win;
                s[f * 400 + j] = sin(phase * f) * win;
            }
        double hz[130], top = 15 + log(8.) * 27 / log(6.4);
        for (int j = 0; j < 130; j++) {
            double m = top * j / 129;
            hz[j]    = m < 15 ? m * 200 / 3 : 1000 * exp((m - 15) * log(6.4) / 27);
        }
        for (int t = 0; t < frames; t++) {
            if (t % 100 == 0)
                check_cancelled();
            double a[400], power[201];
            for (int j = 0; j < 400; j++) {
                int i = abs(t * 160 + j - 200);
                if (i >= int(pcm.size()))
                    i = pcm.size() == 4800000 ? 2 * int(pcm.size()) - 2 - i : -1;
                a[j] = i < 0 ? 0 : pcm[i];
            }
            for (int f = 0; f <= 200; f++) {
                double x = 0, y = 0;
                for (int j = 0; j < 400; j++) {
                    x += a[j] * c[f * 400 + j];
                    y += a[j] * s[f * 400 + j];
                }
                power[f] = x * x + y * y;
            }
            for (int j = 0; j < 128; j++) {
                double sum = 0;
                for (int f = int(ceil(hz[j] / 40)); f <= 200 && f * 40 <= hz[j + 2]; f++) {
                    double l = (f * 40 - hz[j]) / (hz[j + 1] - hz[j]);
                    double r = (hz[j + 2] - f * 40) / (hz[j + 2] - hz[j + 1]);
                    sum += min(l, r) * power[f];
                }
                out[t * 128 + j] = log10(max(1.e-10, 2 * sum / (hz[j + 2] - hz[j])));
            }
        }
        float floor = *max_element(out.begin(), out.end()) - 8;
        for (auto& x : out)
            x = (max(floor, x) + 4) * .25f;
        return out;
    }

    static Conditioning prepare(const Models& models, const string& prompt, const vector<float>& pcm, CheckCancelled check_cancelled) {
        HFTokenizer q(models.tokenizer);
        CLIPTokenizer clip;
        string prefix = "<|im_start|>system\nYou are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech.<|im_end|>\n<|im_start|>user\n";
        string error;
        vector<int> ids, start, other;
        if (!q.encode(prefix, start, nullptr, &error) || !q.encode(prefix + prompt, ids, nullptr, &error) || !clip.encode(prompt, other, nullptr, &error))
            throw runtime_error(error);
        if (other.empty() || other.front() != 49406)
            other.insert(other.begin(), 49406);
        other.resize(77, 49407);
        other.back() = 49407;
        if (ids.size() <= start.size() || ids.size() > 1024)
            throw runtime_error("expected a nonempty prompt, up to 1024 tokens including the system message");
        Conditioning result;
        condition(models, ids, start.size(), other, mel(pcm, check_cancelled), result, check_cancelled);
        return result;
    }

    static vector<vector<float>> sample(const Models& models, const string& prompt, uint64_t seed, const vector<float>& rgb, vector<float> pcm, int pixel_width, int pixel_height, int frames, CheckCancelled check_cancelled) {
        check_cancelled();
        const int h = pixel_height / 8, width = pixel_width / 8;
        const int chunks = (frames + 124) / 125;
        pcm.resize(size_t(chunks) * 80000);
        struct Architecture {
            int dim, head, depth, encoder_depth, time_dim, tensors;
        };
        const auto cfg   = models.pro ? Architecture{4096, 128, 60, 4, 1024, 1805}
                                      : Architecture{1792, 64, 32, 2, 512, 1013};
        const auto& path = models.dit;
        string error;
        vector<TensorStorage> storage;
        if (!read_safetensors_file(path, storage, &error))
            throw runtime_error(error);
        if (storage.size() != size_t(cfg.tensors))
            throw runtime_error(models.pro ? "expected Pro Distill weights" : "expected Lite Distill weights");
        LOG_INFO("Kandinsky S2V %s Distill: %dx%d, %d frames, chunks: %d", models.pro ? "Pro" : "Lite", pixel_width, pixel_height, frames, chunks);
        if (prompt.empty())
            throw runtime_error("S2V Distill requires a prompt");
        auto cond = prepare(models, prompt, pcm, check_cancelled);
        check_cancelled();
        cond.reference = encode(models.vae, rgb, h, width, seed);
        check_cancelled();
        const int nt = int(cond.text.size() / 3584), na = 125;
        if (cond.audio.size() != size_t(chunks) * na * 3584)
            throw runtime_error("unexpected Omni audio length");
        Geometry g{32, h, width};
        auto c = ggml_init({128u << 20, nullptr, true});
        if (!c)
            throw runtime_error("cannot initialize ggml");
        unique_ptr<ggml_context, decltype(&ggml_free)> ctx(c, ggml_free);
        auto backend = ggml_backend_cuda_init(0);
        if (!backend)
            throw runtime_error("cannot initialize CUDA");
        unique_ptr<ggml_backend, decltype(&ggml_backend_free)> gpu_owner(backend, ggml_backend_free);
        sd_ggml_register_extensions(backend);
        Tensors w;
        ifstream file(filesystem::u8path(path), ios::binary);
        map<size_t, pair<string, ggml_type>> offsets;
        for (const auto& tensor : storage) {
            const auto& key = tensor.name;
            if (tensor.n_dims < 1 || tensor.n_dims > 2 || tensor.ne[0] <= 0 || tensor.ne[1] <= 0 ||
                tensor.ne[0] > INT32_MAX || tensor.ne[1] > INT32_MAX || (tensor.type != GGML_TYPE_F32 && tensor.type != GGML_TYPE_BF16) || tensor.nbytes_to_read() != tensor.nbytes())
                throw runtime_error("unsupported type: " + key);
            auto type              = tensor.type;
            offsets[tensor.offset] = {key, type};
            w[key]                 = ggml_new_tensor_2d(c, tensor.ne[1] > 3 ? type : GGML_TYPE_F32, tensor.ne[0], tensor.ne[1]);
        }
        if (offsets.size() != storage.size() || w.size() != storage.size() || w.at("visual_embeddings.in_layer.weight")->ne[1] != cfg.dim || w.at("time_embeddings.in_layer.weight")->ne[1] != cfg.time_dim || w.at("visual_transformer_blocks.0.self_attention.key_norm.weight")->ne[0] != cfg.head || w.at("out_layer.out_layer.weight")->ne[1] != 320)
            throw runtime_error("incompatible S2V Distill weights");
        map<string, vector<float>> values;
        auto put = [&](string key, const vector<float>& a, int d, bool rope = false) {
            w[key]      = rope ? ggml_new_tensor_3d(c, GGML_TYPE_F32, d, 1, a.size() / d) : ggml_new_tensor_2d(c, GGML_TYPE_F32, d, a.size() / d);
            values[key] = a;
        };
        for (auto [name, stride, t] : vector<tuple<string, int, int>>{{"m1", 1, 2}, {"m2", 2, 4}, {"m4", 4, 24}, {"x", 1, 32}, {"ref", 1, 1}})
            w[name] = ggml_new_tensor_2d(c, GGML_TYPE_F32, 64 * stride * stride * stride, t * g.spatial() / (stride * stride * stride));
        w["text"]   = ggml_new_tensor_2d(c, GGML_TYPE_F32, 3584, nt);
        w["audio"]  = ggml_new_tensor_2d(c, GGML_TYPE_F32, 3584, na);
        w["pooled"] = ggml_new_tensor_2d(c, GGML_TYPE_F32, 768, 1);
        put("time", g.timesteps(1.f, cfg.dim), cfg.dim);
        for (bool sine : {true, false}) {
            string suffix = sine ? ".sin" : ".cos";
            put("vis" + suffix, g.visual_rope(sine, cfg.head), cfg.head, true);
            vector<float> a, b;
            for (int i = 0; i < nt; i++)
                g.axis(a, i, cfg.head, sine);
            for (int i = 0; i < na; i++)
                g.axis(b, g.audio_frame(i, na), cfg.head, sine);
            put("txt" + suffix, a, cfg.head, true);
            put("aud" + suffix, b, cfg.head, true);
        }
        put("mask", g.mask(na), na);
        for (string k : {"vis", "aud", "txt"}) {
            const auto& cos = values.at(k + ".cos");
            const auto& sin = values.at(k + ".sin");
            auto& matrix    = values[k + ".matrix"];
            matrix.reserve(2 * cos.size());
            for (size_t j = 0; j < cos.size(); j += 2)
                matrix.insert(matrix.end(), {cos[j], sin[j], sin[j + 1], cos[j + 1]});
            w[k + ".matrix"] = ggml_new_tensor_4d(c, GGML_TYPE_F32, 2, 2, cfg.head / 2, cos.size() / cfg.head);
        }
        int tokens = w.at("vis.cos")->ne[2];
        vector<int32_t> ids(tokens);
        fill(ids.end() - g.noisy(), ids.end(), 1);
        w["time_ids"] = ggml_new_tensor_1d(c, GGML_TYPE_I32, tokens);
        auto buf      = ggml_backend_alloc_ctx_tensors(c, backend);
        if (!buf)
            throw runtime_error("cannot allocate DiT weights");
        unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(buf, ggml_backend_buffer_free);
        for (auto& [pos, info] : offsets) {
            check_cancelled();
            auto v       = w.at(info.first);
            size_t count = ggml_nelements(v);
            size_t bytes = count * (info.second == GGML_TYPE_BF16 ? 2 : 4);
            vector<unsigned char> data(bytes);
            if (!file.seekg(pos).read((char*)data.data(), bytes))
                throw runtime_error(info.first);
            if (ggml_nbytes(v) == bytes)
                ggml_backend_tensor_set(v, data.data(), 0, bytes);
            else {
                vector<float> fp(count);
                ggml_bf16_to_fp32_row((ggml_bf16_t*)data.data(), fp.data(), count);
                ggml_backend_tensor_set(v, fp.data(), 0, count * 4);
            }
        }
        auto upload = [&](string k, const vector<float>& data) {
            if (data.size() * 4 != ggml_nbytes(w.at(k)))
                throw runtime_error(k);
            ggml_backend_tensor_set(w.at(k), data.data(), 0, data.size() * 4);
        };
        for (auto& [k, v] : values)
            upload(k, v);
        upload("text", cond.text);
        upload("pooled", cond.pooled);
        upload("ref", g.patches(cond.reference.data(), 1, 1));
        ggml_backend_tensor_set(w.at("time_ids"), ids.data(), 0, ids.size() * sizeof(int32_t));
        DiT model{c, w, g, cfg.dim, true, cfg.depth, cfg.head, cfg.encoder_depth, backend};
        auto out   = model.forward();
        auto graph = ggml_new_graph_custom(c, 32768, false);
        ggml_build_forward_expand(graph, out);
        ggml_set_output(out);
        // Build the extension plan before allocation so attention and normalization can fuse.
        auto cpu = ggml_backend_cpu_init();
        if (!cpu)
            throw runtime_error("cannot initialize CPU");
        unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu_owner(cpu, ggml_backend_free);
        sd_ggml_register_extensions(cpu);
        ggml_backend_t backends[] = {backend, cpu};
        auto alloc                = ggml_backend_sched_new(backends, nullptr, 2, 32768, false, false);
        unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> scheduler(alloc, ggml_backend_sched_free);
        if (!alloc || !ggml_backend_sched_alloc_graph(alloc, graph))
            throw runtime_error("DiT graph allocation failed");

        // Reuse the DiT graph and weights. Supply the previous 30 latent frames at three scales.
        const int plane = h * width * 16;
        const vector<float> initial(32 * plane, 0.f);
        vector<vector<float>> latents;
        latents.reserve(chunks);
        for (int chunk = 0; chunk < chunks; ++chunk) {
            check_cancelled();
            const auto& previous   = latents.empty() ? initial : latents.back();
            const auto audio_bytes = ggml_nbytes(w.at("audio"));
            ggml_backend_tensor_set(w.at("audio"), cond.audio.data() + chunk * na * 3584, 0, audio_bytes);
            upload("m1", g.patches(previous.data() + 30 * plane, 2, 1));
            upload("m2", g.patches(previous.data() + 26 * plane, 4, 2));
            upload("m4", g.patches(previous.data() + 2 * plane, 24, 4));
            auto z = noise(seed, 32 * plane, chunk);
            PiFlow sampler;
            for (int i = 0; i < 16; ++i) {
                check_cancelled();
                upload("x", g.patches(z.data(), 32, 1));
                upload("time", g.timesteps(sampler.sigma(), cfg.dim));
                if (ggml_backend_sched_graph_compute(alloc, graph) != GGML_STATUS_SUCCESS)
                    throw runtime_error("S2V Distill inference failed");
                check_cancelled();
                vector<float> raw(ggml_nelements(out));
                ggml_backend_tensor_get(out, raw.data(), 0, raw.size() * sizeof(float));
                auto grid = g.unpack(raw.data());
                sampler.advance(z.data(), grid.data(), 32, z.size() / 32);
                LOG_DEBUG("S2V Distill chunk %d/%d, step %d/16", chunk + 1, chunks, i + 1);
            }
            if (!all_of(z.begin(), z.end(), [](float v) { return isfinite(v); }))
                throw runtime_error("non-finite S2V Distill latents");
            latents.push_back(move(z));
        }
        return latents;
    }

    void generate(const Models& models, const string& prompt, uint64_t seed, const vector<float>& rgb, vector<float> pcm, int pixel_width, int pixel_height, int frames, uint8_t* output, CheckCancelled check_cancelled) {
        // Keep only host latents between stages so DiT allocations are gone before the first VAE decode.
        auto latents     = sample(models, prompt, seed, rgb, move(pcm), pixel_width, pixel_height, frames, check_cancelled);
        const int chunks = int(latents.size());
        for (int chunk = 0; chunk < chunks; ++chunk) {
            check_cancelled();
            LOG_INFO("Decoding Kandinsky S2V chunk %d/%d", chunk + 1, chunks);
            decode(models.vae, move(latents[chunk]), pixel_height / 8, pixel_width / 8, min(125, frames - chunk * 125),
                   output + size_t(chunk) * 125 * pixel_width * pixel_height * 3, check_cancelled);
        }
    }
}  // namespace KandinskyS2V
#endif
