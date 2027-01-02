#ifndef __SD_MODEL_UPSCALER_GFPGAN_HPP__
#define __SD_MODEL_UPSCALER_GFPGAN_HPP__

#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/ggml_extend.h"
#include "core/ggml_runner.h"
#include "core/util.h"
#include "model/common/ggml_block.hpp"

/*
    ===================================    GFPGAN  ===================================
    References:
    https://github.com/TencentARC/GFPGAN
    https://github.com/chaiNNer-org/spandrel/blob/main/libs/spandrel/spandrel/architectures/GFPGAN/__arch/gfpganv1_clean_arch.py

    Only the "clean" architecture (v1.2, v1.3, v1.4) is supported. The noise stored in the
    checkpoint replaces the random noise of the reference, so results are reproducible.
*/

// Layout of a checkpoint. All sizes are derived from the weights, so narrower
// variants of the clean architecture load without extra options.
struct GFPGANConfig {
    static constexpr int base_size         = 4;
    static constexpr int max_levels        = 8;  // 1024x1024, the largest published size
    static constexpr float leaky_slope     = 0.2f;
    static constexpr float activation_gain = 1.41421356237f;  // sqrt(2), StyleGAN2 leaky ReLU gain
    static constexpr float demodulate_eps  = 1e-8f;

    int levels         = 0;  // resolutions above 4x4
    int num_style_feat = 512;
    std::string prefix;
    std::vector<int64_t> unet_channels;   // [4, 8, ..., size]
    std::vector<int64_t> style_channels;  // [4, 8, ..., size]

    int size() const { return base_size << levels; }
    bool is_valid() const { return levels > 0; }

    // Published files store the weights below "params_ema"; converted files may not.
    static std::string find_prefix(const String2TensorStorage& tensors) {
        for (const std::string prefix : {"params_ema", "params"}) {
            if (tensors.count(prefix + ".stylegan_decoder.constant_input.weight") != 0)
                return prefix;
        }
        return "";
    }

    static bool matches(const String2TensorStorage& tensors) {
        const auto prefix = find_prefix(tensors);
        return !prefix.empty() || tensors.count("stylegan_decoder.constant_input.weight") != 0;
    }

    static GFPGANConfig detect_from_weights(const String2TensorStorage& tensors) {
        GFPGANConfig config;
        config.prefix = find_prefix(tensors);
        auto dim      = [&](const std::string& name, int axis) -> int64_t {
            auto iter = tensors.find(config.prefix.empty() ? name : config.prefix + "." + name);
            return iter == tensors.end() ? 0 : iter->second.ne[axis];
        };

        int levels = 0;
        // Every level doubles the resolution, starting at base_size.
        while (levels <= max_levels && dim("conv_body_up." + std::to_string(levels) + ".conv2.weight", 3) > 0)
            levels++;
        if (levels > max_levels || dim("conv_body_first.weight", 2) != 3)
            return config;
        config.num_style_feat = (int)dim("stylegan_decoder.style_conv1.modulated_conv.modulation.weight", 0);
        config.unet_channels.push_back(dim("final_conv.weight", 3));
        config.style_channels.push_back(dim("stylegan_decoder.constant_input.weight", 2));
        for (int i = 0; i < levels; i++) {
            config.unet_channels.push_back(dim("conv_body_up." + std::to_string(i) + ".conv2.weight", 3));
            config.style_channels.push_back(dim("stylegan_decoder.style_convs." + std::to_string(2 * i) + ".modulated_conv.weight", 3));
            // Only half of the decoder channels are modulated ("sft_half"). Other
            // variants would need a different forward pass, so reject them here.
            const auto sft = dim("condition_scale." + std::to_string(i) + ".2.weight", 3);
            if (sft == 0 || sft * 2 != config.style_channels.back())
                return config;
        }
        for (const auto& channels : {config.unet_channels, config.style_channels}) {
            for (const auto count : channels) {
                if (count <= 0)
                    return config;
            }
        }
        // The encoder predicts one style vector per latent ("different_w").
        if (config.num_style_feat <= 0 || dim("final_linear.weight", 1) != int64_t(2 * levels + 2) * config.num_style_feat)
            return config;
        config.levels = levels;
        return config;
    }
};

static inline ggml_tensor* gfpgan_lrelu(ggml_context* ctx, ggml_tensor* x) {
    return ggml_leaky_relu(ctx, x, GFPGANConfig::leaky_slope, true);
}

static inline ggml_tensor* gfpgan_resize(ggml_context* ctx, ggml_tensor* x, int64_t width, int64_t height) {
    return ggml_interpolate(ctx, x, width, height, x->ne[2], x->ne[3], GGML_SCALE_MODE_BILINEAR);
}

// Residual block of the encoder and its mirrored decoder half.
class GFPGANResBlock : public GGMLBlock {
    bool up;

public:
    GFPGANResBlock(int64_t in_channels, int64_t out_channels, bool up)
        : up(up) {
        blocks["conv1"] = std::make_shared<Conv2d>(in_channels, in_channels, std::pair{3, 3}, std::pair{1, 1}, std::pair{1, 1});
        blocks["conv2"] = std::make_shared<Conv2d>(in_channels, out_channels, std::pair{3, 3}, std::pair{1, 1}, std::pair{1, 1});
        blocks["skip"]  = std::make_shared<Conv2d>(in_channels, out_channels, std::pair{1, 1}, std::pair{1, 1}, std::pair{0, 0}, std::pair{1, 1}, false);
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
        auto run = [&](const char* name, ggml_tensor* input) {
            return std::dynamic_pointer_cast<Conv2d>(blocks[name])->forward(ctx, input);
        };
        const int64_t width  = up ? x->ne[0] * 2 : x->ne[0] / 2;
        const int64_t height = up ? x->ne[1] * 2 : x->ne[1] / 2;
        auto out             = gfpgan_lrelu(ctx->ggml_ctx, run("conv1", x));
        out                  = gfpgan_resize(ctx->ggml_ctx, out, width, height);
        out                  = gfpgan_lrelu(ctx->ggml_ctx, run("conv2", out));
        return ggml_add(ctx->ggml_ctx, out, run("skip", gfpgan_resize(ctx->ggml_ctx, x, width, height)));
    }
};

// StyleGAN2 convolution whose input channels are scaled by the style vector.
class GFPGANModulatedConv2d : public GGMLBlock {
    int64_t in_channels;
    int64_t out_channels;
    int kernel_size;
    bool demodulate;

    void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map = {}, const std::string prefix = "") override {
        params["weight"] = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kernel_size, kernel_size, in_channels, out_channels);
    }

public:
    GFPGANModulatedConv2d(int64_t in_channels, int64_t out_channels, int kernel_size, int num_style_feat, bool demodulate)
        : in_channels(in_channels), out_channels(out_channels), kernel_size(kernel_size), demodulate(demodulate) {
        blocks["modulation"] = std::make_shared<Linear>(num_style_feat, in_channels);
    }

    // Scaling the input and output channels is equivalent to scaling the kernel
    // for a single image and keeps the convolution weights constant.
    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* style) {
        auto g            = ctx->ggml_ctx;
        auto weight       = params["weight"];
        auto s            = std::dynamic_pointer_cast<Linear>(blocks["modulation"])->forward(ctx, style);
        ggml_tensor* norm = nullptr;
        if (demodulate) {
            // Demodulation divides by the norm of the scaled kernel:
            // sqrt(sum_in(style^2 * sum_k(weight^2)) + eps) per output channel.
            auto energy = ggml_sqr(g, ggml_cast(g, weight, GGML_TYPE_F32));
            energy      = ggml_sum_rows(g, ggml_reshape_3d(g, energy, kernel_size * kernel_size, in_channels, out_channels));
            energy      = ggml_reshape_2d(g, energy, in_channels, out_channels);
            norm        = ggml_mul_mat(g, energy, ggml_reshape_2d(g, ggml_sqr(g, s), in_channels, 1));
            norm        = ggml_sqrt(g, ggml_scale_bias(g, norm, 1.f, GFPGANConfig::demodulate_eps));
            norm        = ggml_reshape_4d(g, norm, 1, 1, out_channels, 1);
        }
        x = ggml_mul(g, x, ggml_reshape_4d(g, s, 1, 1, in_channels, 1));
        x = ggml_ext_conv_2d(ctx, x, weight, nullptr, 1, 1, kernel_size / 2, kernel_size / 2, 1, 1, ctx->conv2d_direct_enabled);
        return norm != nullptr ? ggml_div(g, x, norm) : x;
    }
};

// Modulated convolution followed by noise, bias and activation.
class GFPGANStyleConv : public GGMLBlock {
    int64_t out_channels;
    bool up;

    void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map = {}, const std::string prefix = "") override {
        params["weight"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        params["bias"]   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, out_channels, 1);
    }

public:
    GFPGANStyleConv(int64_t in_channels, int64_t out_channels, int num_style_feat, bool up)
        : out_channels(out_channels), up(up) {
        blocks["modulated_conv"] = std::make_shared<GFPGANModulatedConv2d>(in_channels, out_channels, 3, num_style_feat, true);
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* style, ggml_tensor* noise) {
        auto g = ctx->ggml_ctx;
        if (up)
            x = gfpgan_resize(g, x, x->ne[0] * 2, x->ne[1] * 2);
        x = std::dynamic_pointer_cast<GFPGANModulatedConv2d>(blocks["modulated_conv"])->forward(ctx, x, style);
        x = ggml_scale(g, x, GFPGANConfig::activation_gain);
        x = ggml_add(g, x, ggml_mul(g, noise, params["weight"]));
        return gfpgan_lrelu(g, ggml_add(g, x, params["bias"]));
    }
};

// Projects features to RGB and adds the upsampled image of the previous level.
class GFPGANToRGB : public GGMLBlock {
    void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map = {}, const std::string prefix = "") override {
        params["bias"] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, 3, 1);
    }

public:
    GFPGANToRGB(int64_t in_channels, int num_style_feat) {
        blocks["modulated_conv"] = std::make_shared<GFPGANModulatedConv2d>(in_channels, 3, 1, num_style_feat, false);
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* style, ggml_tensor* skip = nullptr) {
        auto g   = ctx->ggml_ctx;
        auto out = std::dynamic_pointer_cast<GFPGANModulatedConv2d>(blocks["modulated_conv"])->forward(ctx, x, style);
        out      = ggml_add(g, out, params["bias"]);
        return skip == nullptr ? out : ggml_add(g, out, gfpgan_resize(g, skip, out->ne[0], out->ne[1]));
    }
};

// StyleGAN2 generator. The encoder features steer it through scale and shift maps.
class GFPGANStyleDecoder : public GGMLBlock {
    GFPGANConfig config;

    void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map = {}, const std::string prefix = "") override {
        params["constant_input.weight"] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, GFPGANConfig::base_size, GFPGANConfig::base_size, config.style_channels[0], 1);
        // One noise map for the first convolution, then two per resolution.
        for (int i = 0; i < 2 * config.levels + 1; i++) {
            const int size                             = GFPGANConfig::base_size << ((i + 1) / 2);
            params["noises.noise" + std::to_string(i)] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, size, size, 1, 1);
        }
    }

public:
    explicit GFPGANStyleDecoder(const GFPGANConfig& config)
        : config(config) {
        const auto& channels  = config.style_channels;
        const int style       = config.num_style_feat;
        blocks["style_conv1"] = std::make_shared<GFPGANStyleConv>(channels[0], channels[0], style, false);
        blocks["to_rgb1"]     = std::make_shared<GFPGANToRGB>(channels[0], style);
        for (int i = 0; i < config.levels; i++) {
            blocks["style_convs." + std::to_string(2 * i)]     = std::make_shared<GFPGANStyleConv>(channels[i], channels[i + 1], style, true);
            blocks["style_convs." + std::to_string(2 * i + 1)] = std::make_shared<GFPGANStyleConv>(channels[i + 1], channels[i + 1], style, false);
            blocks["to_rgbs." + std::to_string(i)]             = std::make_shared<GFPGANToRGB>(channels[i + 1], style);
        }
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx,
                         ggml_tensor* latents,
                         const std::vector<std::pair<ggml_tensor*, ggml_tensor*>>& conditions) {
        auto g = ctx->ggml_ctx;
        // Consecutive levels share a latent: to_rgb of one level and the first
        // convolution of the next use the same index, as in StyleGAN2.
        auto style = [&](int index) {
            return ggml_view_2d(g, latents, latents->ne[0], 1, latents->nb[1], index * latents->nb[1]);
        };
        auto conv = [&](const std::string& name, ggml_tensor* x, int latent, int noise) {
            return std::dynamic_pointer_cast<GFPGANStyleConv>(blocks[name])->forward(ctx, x, style(latent), params["noises.noise" + std::to_string(noise)]);
        };
        auto x    = conv("style_conv1", params["constant_input.weight"], 0, 0);
        auto skip = std::dynamic_pointer_cast<GFPGANToRGB>(blocks["to_rgb1"])->forward(ctx, x, style(1));
        for (int i = 0; i < config.levels; i++) {
            x = conv("style_convs." + std::to_string(2 * i), x, 2 * i + 1, 2 * i + 1);

            // Spatial feature transform: the first half of the channels passes
            // through, the second half is scaled and shifted by the encoder.
            const int64_t half = x->ne[2] / 2;
            auto same          = ggml_view_4d(g, x, x->ne[0], x->ne[1], half, 1, x->nb[1], x->nb[2], x->nb[3], 0);
            auto sft           = ggml_cont(g, ggml_view_4d(g, x, x->ne[0], x->ne[1], half, 1, x->nb[1], x->nb[2], x->nb[3], half * x->nb[2]));
            sft                = ggml_add(g, ggml_mul(g, sft, conditions[i].first), conditions[i].second);
            x                  = ggml_concat(g, ggml_cont(g, same), sft, 2);

            x    = conv("style_convs." + std::to_string(2 * i + 1), x, 2 * i + 2, 2 * i + 2);
            skip = std::dynamic_pointer_cast<GFPGANToRGB>(blocks["to_rgbs." + std::to_string(i)])->forward(ctx, x, style(2 * i + 3), skip);
        }
        return skip;
    }
};

// U-Net encoder that removes the degradation and predicts the styles, plus decoder.
class GFPGANNet : public GGMLBlock {
    GFPGANConfig config;

    std::shared_ptr<Conv2d> conv(int64_t in_channels, int64_t out_channels, int kernel) {
        return std::make_shared<Conv2d>(in_channels, out_channels, std::pair{kernel, kernel}, std::pair{1, 1}, std::pair{kernel / 2, kernel / 2});
    }

public:
    explicit GFPGANNet(const GFPGANConfig& config)
        : config(config) {
        const auto& channels      = config.unet_channels;
        const int levels          = config.levels;
        blocks["conv_body_first"] = conv(3, channels[levels], 1);
        for (int i = 0; i < levels; i++) {
            const auto id = std::to_string(i);

            blocks["conv_body_down." + id]         = std::make_shared<GFPGANResBlock>(channels[levels - i], channels[levels - i - 1], false);
            blocks["conv_body_up." + id]           = std::make_shared<GFPGANResBlock>(channels[i], channels[i + 1], true);
            const auto width                       = channels[i + 1];
            const auto sft                         = config.style_channels[i + 1] / 2;
            blocks["condition_scale." + id + ".0"] = conv(width, width, 3);
            blocks["condition_scale." + id + ".2"] = conv(width, sft, 3);
            blocks["condition_shift." + id + ".0"] = conv(width, width, 3);
            blocks["condition_shift." + id + ".2"] = conv(width, sft, 3);
        }
        blocks["final_conv"]       = conv(channels[0], channels[0], 3);
        blocks["final_linear"]     = std::make_shared<Linear>(channels[0] * GFPGANConfig::base_size * GFPGANConfig::base_size, int64_t(2 * levels + 2) * config.num_style_feat);
        blocks["stylegan_decoder"] = std::make_shared<GFPGANStyleDecoder>(config);
    }

    // x: [1, 3, size, size] in [-1, 1]
    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
        auto g        = ctx->ggml_ctx;
        auto run_conv = [&](const std::string& name, ggml_tensor* input) {
            return std::dynamic_pointer_cast<Conv2d>(blocks[name])->forward(ctx, input);
        };
        auto run_res = [&](const std::string& name, ggml_tensor* input) {
            return std::dynamic_pointer_cast<GFPGANResBlock>(blocks[name])->forward(ctx, input);
        };
        auto condition = [&](const std::string& name, ggml_tensor* input) {
            return run_conv(name + ".2", gfpgan_lrelu(g, run_conv(name + ".0", input)));
        };

        auto feat = gfpgan_lrelu(g, run_conv("conv_body_first", x));
        // Encoder: keep every level for the skip connections of the upward path.
        std::vector<ggml_tensor*> skips;
        for (int i = 0; i < config.levels; i++) {
            feat = run_res("conv_body_down." + std::to_string(i), feat);
            skips.push_back(feat);
        }
        feat = gfpgan_lrelu(g, run_conv("final_conv", feat));

        // The smallest feature map is flattened into all style vectors at once.
        auto latents = std::dynamic_pointer_cast<Linear>(blocks["final_linear"])->forward(ctx, ggml_reshape_2d(g, feat, ggml_nelements(feat), 1));
        latents      = ggml_reshape_2d(g, latents, config.num_style_feat, 2 * config.levels + 2);

        // Upward path: each level yields the scale and shift maps for the decoder.
        std::vector<std::pair<ggml_tensor*, ggml_tensor*>> conditions;
        for (int i = 0; i < config.levels; i++) {
            const auto id = std::to_string(i);
            feat          = run_res("conv_body_up." + id, ggml_add(g, feat, skips[config.levels - 1 - i]));
            conditions.emplace_back(condition("condition_scale." + id, feat), condition("condition_shift." + id, feat));
        }
        return std::dynamic_pointer_cast<GFPGANStyleDecoder>(blocks["stylegan_decoder"])->forward(ctx, latents, conditions);
    }
};

// Restores one aligned face of config.size() x config.size() pixels.
struct GFPGAN : public GGMLRunner {
    GFPGANConfig config;
    std::unique_ptr<GFPGANNet> net;

    GFPGAN(ggml_backend_t backend,
           const String2TensorStorage& tensor_storage_map      = {},
           std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
        : GGMLRunner(backend, weight_manager),
          config(GFPGANConfig::detect_from_weights(tensor_storage_map)) {
        if (!config.is_valid())
            return;
        net = std::make_unique<GFPGANNet>(config);
        net->init(params_ctx, tensor_storage_map, config.prefix);
    }

    std::string get_desc() override {
        return "gfpgan";
    }

    void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors) {
        if (net)
            net->get_param_tensors(tensors, config.prefix);
    }

    // Input and output use the [0, 1] range of the other upscalers.
    sd::Tensor<float> compute(int n_threads, const sd::Tensor<float>& input) {
        auto get_graph = [&]() -> ggml_cgraph* {
            auto graph      = new_graph_custom(1 << 14);
            auto x          = ggml_scale_bias(compute_ctx, make_input(input), 2.f, -1.f);
            auto runner_ctx = get_context();
            auto out        = net->forward(&runner_ctx, x);
            ggml_build_forward_expand(graph, ggml_scale_bias(compute_ctx, out, 0.5f, 0.5f));
            return graph;
        };
        return restore_trailing_singleton_dims(GGMLRunner::compute(get_graph, n_threads, false), input.dim());
    }
};

#endif  // __SD_MODEL_UPSCALER_GFPGAN_HPP__
