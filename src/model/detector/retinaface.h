#ifndef __SD_MODEL_DETECTOR_RETINAFACE_H__
#define __SD_MODEL_DETECTOR_RETINAFACE_H__

#include <array>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/ggml_runner.h"
#include "model/common/ggml_block.hpp"

/*
    ===================================    RetinaFace  ===================================
    References:
    https://github.com/biubug6/Pytorch_Retinaface
    https://github.com/xinntao/facexlib/blob/master/facexlib/detection/retinaface.py

    Only the ResNet-50 backbone is supported.
*/

// The anchor layout is fixed by the published training configuration and is not
// stored in the weights.
struct RetinaFaceConfig {
    static constexpr int anchors_per_cell = 2;
    static constexpr int output_channels  = 16;  // box (4), class logits (2), landmarks (10)
    static constexpr int size_multiple    = 32;  // largest stride
    static constexpr float norm_eps       = 1e-5f;
    // Scales of the encoded offsets and sizes relative to the anchor.
    static constexpr double center_variance = 0.1;
    static constexpr double size_variance   = 0.2;
    static constexpr std::array<float, 3> bgr_means{104.f, 117.f, 123.f};
    static constexpr std::array<int, 3> strides{8, 16, 32};
    static constexpr std::array<std::array<int, 2>, 3> anchor_sizes{{{16, 32}, {64, 128}, {256, 512}}};

    std::string prefix;
    bool valid = false;

    // Checkpoints saved from DataParallel prefix every name with "module".
    static RetinaFaceConfig detect_from_weights(const String2TensorStorage& tensors) {
        RetinaFaceConfig config;
        for (const std::string prefix : {"", "module"}) {
            const std::string root = prefix.empty() ? "" : prefix + ".";
            if (tensors.count(root + "body.layer4.2.conv3.weight") != 0 && tensors.count(root + "LandmarkHead.2.conv1x1.weight") != 0) {
                config.prefix = prefix;
                config.valid  = true;
                break;
            }
        }
        return config;
    }
};

// Batch normalization in inference mode, using the stored running statistics.
class RetinaFaceBatchNorm : public UnaryBlock {
    int64_t channels;

    void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map = {}, const std::string prefix = "") override {
        for (const char* name : {"weight", "bias", "running_mean", "running_var"})
            params[name] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, channels);
    }

public:
    explicit RetinaFaceBatchNorm(int64_t channels)
        : channels(channels) {}

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
        auto g     = ctx->ggml_ctx;
        auto param = [&](const char* name) { return ggml_reshape_4d(g, params[name], 1, 1, channels, 1); };
        auto scale = ggml_div(g, param("weight"), ggml_sqrt(g, ggml_scale_bias(g, param("running_var"), 1.f, RetinaFaceConfig::norm_eps)));
        return ggml_add(g, ggml_mul(g, ggml_sub(g, x, param("running_mean")), scale), param("bias"));
    }
};

// ResNet-50 backbone, feature pyramid over its last three stages, one context
// module per level and three prediction heads per level.
class RetinaFaceModel : public GGMLBlock {
    static constexpr std::array<int, 4> depths{3, 4, 6, 3};
    static constexpr int fpn_channels = 256;

    void add_conv(const std::string& conv, const std::string& norm, int64_t in_channels, int64_t out_channels, int kernel, int stride = 1) {
        blocks[conv] = std::make_shared<Conv2d>(in_channels, out_channels, std::pair{kernel, kernel}, std::pair{stride, stride},
                                                std::pair{kernel / 2, kernel / 2}, std::pair{1, 1}, false);
        blocks[norm] = std::make_shared<RetinaFaceBatchNorm>(out_channels);
    }

    ggml_tensor* run(GGMLRunnerContext* ctx, const std::string& name, ggml_tensor* x) {
        return std::dynamic_pointer_cast<UnaryBlock>(blocks[name])->forward(ctx, x);
    }

    ggml_tensor* run_conv(GGMLRunnerContext* ctx, const std::string& conv, const std::string& norm, ggml_tensor* x, bool relu = true) {
        x = run(ctx, norm, run(ctx, conv, x));
        return relu ? ggml_relu(ctx->ggml_ctx, x) : x;
    }

    // torchvision layout: the stride is in the 3x3 convolution.
    ggml_tensor* bottleneck(GGMLRunnerContext* ctx, const std::string& name, ggml_tensor* x, bool downsample) {
        auto out = run_conv(ctx, name + ".conv1", name + ".bn1", x);
        out      = run_conv(ctx, name + ".conv2", name + ".bn2", out);
        out      = run_conv(ctx, name + ".conv3", name + ".bn3", out, false);
        if (downsample)
            x = run_conv(ctx, name + ".downsample.0", name + ".downsample.1", x, false);
        return ggml_relu(ctx->ggml_ctx, ggml_add(ctx->ggml_ctx, out, x));
    }

    // SSH module: parallel branches emulate 3x3, 5x5 and 7x7 receptive fields.
    ggml_tensor* context_module(GGMLRunnerContext* ctx, const std::string& name, ggml_tensor* x) {
        auto conv = [&](const char* part, ggml_tensor* input, bool relu) {
            const auto base = name + "." + part;
            return run_conv(ctx, base + ".0", base + ".1", input, relu);
        };
        auto g      = ctx->ggml_ctx;
        auto shared = conv("conv5X5_1", x, true);
        auto out    = ggml_concat(g, conv("conv3X3", x, false), conv("conv5X5_2", shared, false), 2);
        out         = ggml_concat(g, out, conv("conv7x7_3", conv("conv7X7_2", shared, true), false), 2);
        return ggml_relu(g, out);
    }

    // Moves the channels first so that each row holds the values of one anchor.
    ggml_tensor* head(GGMLRunnerContext* ctx, const std::string& name, ggml_tensor* x, int values) {
        auto g = ctx->ggml_ctx;
        x      = ggml_cont(g, ggml_permute(g, run(ctx, name + ".conv1x1", x), 1, 2, 0, 3));
        return ggml_reshape_2d(g, x, values, ggml_nelements(x) / values);
    }

public:
    RetinaFaceModel() {
        add_conv("body.conv1", "body.bn1", 3, 64, 7, 2);
        int64_t channels = 64;
        for (int layer = 0; layer < 4; layer++) {
            const int64_t width = int64_t(64) << layer;
            for (int i = 0; i < depths[layer]; i++) {
                const auto name  = "body.layer" + std::to_string(layer + 1) + "." + std::to_string(i);
                const int stride = layer > 0 && i == 0 ? 2 : 1;
                add_conv(name + ".conv1", name + ".bn1", channels, width, 1);
                add_conv(name + ".conv2", name + ".bn2", width, width, 3, stride);
                add_conv(name + ".conv3", name + ".bn3", width, width * 4, 1);
                if (i == 0)
                    add_conv(name + ".downsample.0", name + ".downsample.1", channels, width * 4, 1, stride);
                channels = width * 4;
            }
        }
        const int c = fpn_channels;
        for (int i = 1; i <= 3; i++) {
            const auto output = "fpn.output" + std::to_string(i);
            add_conv(output + ".0", output + ".1", int64_t(256) << i, c, 1);
            const auto ssh = "ssh" + std::to_string(i);
            add_conv(ssh + ".conv3X3.0", ssh + ".conv3X3.1", c, c / 2, 3);
            add_conv(ssh + ".conv5X5_1.0", ssh + ".conv5X5_1.1", c, c / 4, 3);
            for (const char* name : {".conv5X5_2", ".conv7X7_2", ".conv7x7_3"})
                add_conv(ssh + name + ".0", ssh + name + ".1", c / 4, c / 4, 3);
            const auto level = "." + std::to_string(i - 1) + ".conv1x1";

            blocks["BboxHead" + level]     = std::make_shared<Conv2d>(c, RetinaFaceConfig::anchors_per_cell * 4, std::pair{1, 1});
            blocks["ClassHead" + level]    = std::make_shared<Conv2d>(c, RetinaFaceConfig::anchors_per_cell * 2, std::pair{1, 1});
            blocks["LandmarkHead" + level] = std::make_shared<Conv2d>(c, RetinaFaceConfig::anchors_per_cell * 10, std::pair{1, 1});
        }
        add_conv("fpn.merge1.0", "fpn.merge1.1", c, c, 3);
        add_conv("fpn.merge2.0", "fpn.merge2.1", c, c, 3);
    }

    // x: [1, 3, h, w], BGR in [0, 255] minus the channel means; h and w are multiples of 32.
    // return: [anchors, 16]
    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
        auto g = ctx->ggml_ctx;
        x      = run_conv(ctx, "body.conv1", "body.bn1", x);
        x      = ggml_pool_2d(g, x, GGML_OP_POOL_MAX, 3, 3, 2, 2, 1, 1);
        std::array<ggml_tensor*, 3> features{};
        for (int layer = 0; layer < 4; layer++) {
            for (int i = 0; i < depths[layer]; i++)
                x = bottleneck(ctx, "body.layer" + std::to_string(layer + 1) + "." + std::to_string(i), x, i == 0);
            if (layer > 0) {
                const auto output   = "fpn.output" + std::to_string(layer);
                features[layer - 1] = run_conv(ctx, output + ".0", output + ".1", x);
            }
        }
        // Top-down path: add each coarser level to the next finer one.
        for (int i = 1; i >= 0; i--) {
            const auto merge = "fpn.merge" + std::to_string(i + 1);
            auto up          = ggml_upscale(g, features[i + 1], 2, GGML_SCALE_MODE_NEAREST);
            features[i]      = run_conv(ctx, merge + ".0", merge + ".1", ggml_add(g, features[i], up));
        }
        // Join all levels into one table; the decoder walks it in the same order.
        ggml_tensor* result = nullptr;
        for (int i = 0; i < 3; i++) {
            const auto level = "." + std::to_string(i);
            auto feature     = context_module(ctx, "ssh" + std::to_string(i + 1), features[i]);
            auto out         = ggml_concat(g, head(ctx, "BboxHead" + level, feature, 4), head(ctx, "ClassHead" + level, feature, 2), 0);
            out              = ggml_concat(g, out, head(ctx, "LandmarkHead" + level, feature, 10), 0);
            result           = result == nullptr ? out : ggml_concat(g, result, out, 1);
        }
        return result;
    }
};

struct RetinaFaceRunner : public GGMLRunner {
    RetinaFaceConfig config;
    std::unique_ptr<RetinaFaceModel> model;

    RetinaFaceRunner(ggml_backend_t backend,
                     const String2TensorStorage& tensor_storage_map,
                     std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
        : GGMLRunner(backend, weight_manager),
          config(RetinaFaceConfig::detect_from_weights(tensor_storage_map)) {
        if (config.valid) {
            model = std::make_unique<RetinaFaceModel>();
            model->init(params_ctx, tensor_storage_map, config.prefix);
        }
    }

    std::string get_desc() override {
        return "retinaface";
    }

    void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors) {
        if (model)
            model->get_param_tensors(tensors, config.prefix);
    }

    sd::Tensor<float> compute(int n_threads, const sd::Tensor<float>& input) {
        auto get_graph = [&]() -> ggml_cgraph* {
            auto graph      = new_graph_custom(1 << 14);
            auto x          = make_input(input);
            auto runner_ctx = get_context();
            ggml_build_forward_expand(graph, model->forward(&runner_ctx, x));
            return graph;
        };
        return take_or_empty(GGMLRunner::compute(get_graph, n_threads, false));
    }
};

#endif  // __SD_MODEL_DETECTOR_RETINAFACE_H__
