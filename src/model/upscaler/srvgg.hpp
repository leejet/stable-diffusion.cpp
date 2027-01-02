#ifndef __SD_MODEL_UPSCALER_SRVGG_HPP__
#define __SD_MODEL_UPSCALER_SRVGG_HPP__

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/ggml_extend.h"
#include "core/ggml_runner.h"
#include "model/common/ggml_block.hpp"

// SRVGGNetCompact (Real-ESRGAN): VGG convolutions in LR space,
// learned channel-wise PReLU, PixelShuffle, and nearest RGB residual.
// Reference: https://github.com/xinntao/Real-ESRGAN/blob/master/realesrgan/archs/srvgg_arch.py
struct SRVGGConfig {
    int scale    = 0;
    int features = 0;
    int last     = 0;
    std::vector<int> prelu_sizes;

    bool is_valid() const { return scale > 0; }

    static SRVGGConfig detect_from_weights(const String2TensorStorage& tensors) {
        SRVGGConfig cfg;
        auto tensor = [&](int index, const char* suffix) -> const TensorStorage* {
            auto it = tensors.find("body." + std::to_string(index) + "." + suffix);
            return it == tensors.end() ? nullptr : &it->second;
        };

        // Unlike RRDB's nested "body.N.rdb..." weights, the complete SRVGG
        // body consists of numeric Conv/PReLU pairs and one final convolution.
        // Reject malformed, missing, or extra body tensors rather than guessing
        // from a filename or a coincidental subset of headers.
        size_t body_count = 0;
        for (const auto& [name, storage] : tensors) {
            if (name.compare(0, 5, "body.") != 0)
                continue;
            ++body_count;
            const size_t end = name.find('.', 5);
            if (end == std::string::npos || end == 5 || end - 5 > 3)
                return {};
            const std::string index = name.substr(5, end - 5);
            int n                   = 0;
            for (char c : index) {
                if (c < '0' || c > '9')
                    return {};
                n = n * 10 + c - '0';
            }
            if (n > 256 || std::to_string(n) != index)
                return {};
            const std::string suffix = name.substr(end + 1);
            if (suffix != "weight" && (suffix != "bias" || n % 2 != 0))
                return {};
            cfg.last = std::max(cfg.last, n);
        }
        if (cfg.last < 2 || cfg.last % 2 || body_count != 3 * size_t(cfg.last / 2) + 2)
            return {};

        auto vector_shape = [](const TensorStorage* t, int64_t size) {
            return t && t->n_dims == 1 && t->ne[0] == size;
        };
        const auto* first = tensor(0, "weight");
        const auto* final = tensor(cfg.last, "weight");
        if (!first || !final || first->n_dims != 4 || final->n_dims != 4 ||
            first->ne[3] < 1 || first->ne[3] > 1024)
            return {};
        cfg.features = int(first->ne[3]);
        for (int scale = 1; scale <= 4; ++scale) {
            if (final->ne[3] == 3 * scale * scale)
                cfg.scale = scale;
        }
        if (!cfg.scale)
            return {};

        for (int n = 0; n <= cfg.last; ++n) {
            const auto* w = tensor(n, "weight");
            if (n % 2) {
                if (!vector_shape(w, 1) && !vector_shape(w, cfg.features))
                    return {};
                cfg.prelu_sizes.push_back(int(w->ne[0]));
            } else {
                const int in  = n == 0 ? 3 : cfg.features;
                const int out = n == cfg.last ? 3 * cfg.scale * cfg.scale : cfg.features;
                if (!w || w->n_dims != 4 || w->ne[0] != 3 || w->ne[1] != 3 ||
                    w->ne[2] != in || w->ne[3] != out || !vector_shape(tensor(n, "bias"), out))
                    return {};
            }
        }
        return cfg;
    }
};

class SRVGGPReLU : public UnaryBlock {
    int channels_;

protected:
    void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string) override {
        params["weight"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, channels_);
    }

public:
    explicit SRVGGPReLU(int channels) : channels_(channels) {}

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
        auto gg = ctx->ggml_ctx;
        // PReLU(x) = max(x, 0) + weight * min(x, 0). Broadcasting
        // across [W,H,C,N] supports a shared slope or one per feature.
        auto positive = ggml_relu(gg, x);
        auto negative = ggml_sub(gg, x, positive);
        auto slope    = ggml_reshape_4d(gg, params["weight"], 1, 1, channels_, 1);
        return ggml_add_inplace(gg, positive, ggml_mul_inplace(gg, negative, slope));
    }
};

class SRVGGNet : public GGMLBlock {
    SRVGGConfig config_;

    static std::string key(int n) { return "body." + std::to_string(n); }

    static ggml_tensor* pixel_shuffle(ggml_context* ctx, ggml_tensor* x, int r) {
        // Torch index order is channel * r*r + sub_y * r + sub_x.
        const int64_t w = x->ne[0], h = x->ne[1], c = x->ne[2] / (r * r), n = x->ne[3];
        x = ggml_reshape_4d(ctx, x, w, h, r, r * c * n);
        x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));
        x = ggml_reshape_4d(ctx, x, r * w, h, r, c * n);
        x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
        return ggml_reshape_4d(ctx, x, r * w, r * h, c, n);
    }

public:
    explicit SRVGGNet(SRVGGConfig config) : config_(std::move(config)) {
        for (int n = 0; n <= config_.last; ++n) {
            if (n % 2) {
                blocks[key(n)] = std::make_shared<SRVGGPReLU>(config_.prelu_sizes[n / 2]);
            } else {
                const int in   = n == 0 ? 3 : config_.features;
                const int out  = n == config_.last ? 3 * config_.scale * config_.scale : config_.features;
                blocks[key(n)] = std::make_shared<Conv2d>(in, out,
                                                          std::make_pair(3, 3),
                                                          std::make_pair(1, 1),
                                                          std::make_pair(1, 1));
            }
        }
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
        auto feat = x;
        for (int n = 0; n <= config_.last; ++n) {
            feat = std::static_pointer_cast<UnaryBlock>(blocks.at(key(n)))->forward(ctx, feat);
            if (n % 2)
                sd::ggml_graph_cut::mark_graph_cut(feat, "srvgg.body." + std::to_string(n), "feat");
        }
        auto out  = pixel_shuffle(ctx->ggml_ctx, feat, config_.scale);
        auto base = ggml_upscale(ctx->ggml_ctx, x, config_.scale, GGML_SCALE_MODE_NEAREST);
        out       = ggml_add(ctx->ggml_ctx, out, base);
        sd::ggml_graph_cut::mark_graph_cut(out, "srvgg.final", "out");
        return out;
    }
};

struct SRVGG : public GGMLRunner {
    SRVGGConfig config;
    std::unique_ptr<SRVGGNet> net;

    SRVGG(ggml_backend_t backend, const String2TensorStorage& tensors, std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
        : GGMLRunner(backend, weight_manager), config(SRVGGConfig::detect_from_weights(tensors)) {
        if (!config.is_valid())
            return;
        net = std::make_unique<SRVGGNet>(config);
        net->init(params_ctx, tensors, "");
    }

    std::string get_desc() override { return "srvgg"; }

    void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors) {
        if (net)
            net->get_param_tensors(tensors);
    }

    sd::Tensor<float> compute(int n_threads, const sd::Tensor<float>& x) {
        auto build_graph = [&]() -> ggml_cgraph* {
            if (!net)
                return nullptr;
            auto graph      = new_graph_custom(1 << 16);
            auto runner_ctx = get_context();
            ggml_build_forward_expand(graph, net->forward(&runner_ctx, make_input(x)));
            return graph;
        };
        return restore_trailing_singleton_dims(GGMLRunner::compute(build_graph, n_threads, false), x.dim());
    }
};

#endif  // __SD_MODEL_UPSCALER_SRVGG_HPP__
