#ifndef __SD_MODEL_DIFFUSION_MING_IMAGE_HPP__
#define __SD_MODEL_DIFFUSION_MING_IMAGE_HPP__

#include "core/pe_cache.h"
#include "z_image.hpp"

namespace MingImage {
    struct MingImageConfig : ZImage::ZImageConfig {
        bool split_qkv = true;
        // Design-Layer checkpoints train with learned alignment padding (x_pad_token/cap_pad_token);
        // the generation checkpoint uses zero-masked padding and ships without those parameters.
        bool learned_padding = false;

        static MingImageConfig detect_from_weights(const String2TensorStorage& tensors, const std::string& prefix) {
            MingImageConfig config;
            static_cast<ZImage::ZImageConfig&>(config) = ZImage::ZImageConfig::detect_from_weights(tensors, prefix);
            config.split_qkv                           = tensors.count(prefix + ".layers.0.attention.qkv.weight") == 0;
            config.learned_padding                     = tensors.count(prefix + ".x_pad_token") > 0;
            return config;
        }
    };

    class MingImageModel : public GGMLBlock {
        MingImageConfig config;

    public:
        explicit MingImageModel(const MingImageConfig& config)
            : config(config) {
            blocks["x_embedder"]     = std::make_shared<Linear>(config.patch_size * config.patch_size * config.in_channels, config.hidden_size);
            blocks["t_embedder"]     = std::make_shared<TimestepEmbedder>(1024, 256, std::min<int64_t>(config.hidden_size, 256));
            blocks["cap_embedder.0"] = std::make_shared<RMSNorm>(config.cap_feat_dim, config.norm_eps);
            blocks["cap_embedder.1"] = std::make_shared<Linear>(config.cap_feat_dim, config.hidden_size);
            auto add_blocks          = [&](const std::string& prefix, int64_t count, bool modulation) {
                for (int64_t i = 0; i < count; ++i) {
                    blocks[prefix + std::to_string(i)] = std::make_shared<ZImage::JointTransformerBlock>(
                        static_cast<int>(i), config.hidden_size, config.head_dim, config.num_heads,
                        config.num_kv_heads, config.multiple_of, config.ffn_dim_multiplier,
                        config.norm_eps, config.qk_norm, modulation, true, config.split_qkv, 1e-5f);
                }
            };
            add_blocks("noise_refiner.", config.num_refiner_layers, true);
            add_blocks("context_refiner.", config.num_refiner_layers, false);
            add_blocks("layers.", config.num_layers, true);
            blocks["final_layer"] = std::make_shared<ZImage::FinalLayer>(config.hidden_size, config.patch_size, config.out_channels);
        }

        void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map = {}, const std::string prefix = "") override {
            if (config.learned_padding) {
                params["x_pad_token"]   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, config.hidden_size);
                params["cap_pad_token"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, config.hidden_size);
            }
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             ggml_tensor* timestep,
                             ggml_tensor* context,
                             ggml_tensor* direct,
                             ggml_tensor* pe,
                             std::vector<ggml_tensor*> ref_latents = {}) {
            auto gctx           = ctx->ggml_ctx;
            const int64_t width = x->ne[0], height = x->ne[1];
            // A 5D latent [W,H,F,C] (batch 1) reaches ggml as ne[3] = C != 1; the frame axis is ne[2].
            const bool has_time_axis = x->ne[3] != 1;
            const int64_t frames     = has_time_axis ? x->ne[2] : 1;

            auto patchify_input = [&](ggml_tensor* input) -> ggml_tensor* {
                input = DiT::pad_to_patch_size(ctx, input, config.patch_size, config.patch_size);
                if (!has_time_axis) {
                    return DiT::patchify(ctx, input, config.patch_size, config.patch_size, false);
                }
                if (input->ne[3] == 1) {
                    input = ggml_reshape_4d(gctx, input, input->ne[0], input->ne[1], 1, input->ne[2]);
                }
                auto out = DiT::patchify_3d(ctx, input, 1, config.patch_size, config.patch_size, 1, false);
                return ggml_reshape_3d(gctx, out, out->ne[0], out->ne[1], out->ne[2]);
            };

            auto img              = patchify_input(x);
            const int64_t n_noisy = img->ne[1];
            for (ggml_tensor* ref : ref_latents) {
                auto ref_img = patchify_input(ref);
                img          = ggml_concat(gctx, img, ref_img, 1);
            }
            const int64_t n_img = img->ne[1];

            img = std::dynamic_pointer_cast<Linear>(blocks["x_embedder"])->forward(ctx, img);
            auto txt = std::dynamic_pointer_cast<RMSNorm>(blocks["cap_embedder.0"])->forward(ctx, context);
            txt      = std::dynamic_pointer_cast<Linear>(blocks["cap_embedder.1"])->forward(ctx, txt);
            txt      = ggml_concat(gctx, txt, direct, 1);
            auto t   = std::dynamic_pointer_cast<TimestepEmbedder>(blocks["t_embedder"])->forward(ctx, timestep);

            if (config.learned_padding) {
                // Pad slots carry learned embeddings and stay visible to attention (reference LEARNED_PADDING).
                const int64_t txt_pad = Rope::bound_mod(static_cast<int>(txt->ne[1]), ZImage::SEQ_MULTI_OF);
                if (txt_pad > 0) {
                    auto pad_token = params["cap_pad_token"];
                    txt            = ggml_concat(gctx, txt, ggml_repeat_4d(gctx, pad_token, pad_token->ne[0], txt_pad, 1, 1), 1);
                }
                const int64_t img_pad = Rope::bound_mod(static_cast<int>(n_img), ZImage::SEQ_MULTI_OF);
                if (img_pad > 0) {
                    auto pad_token = params["x_pad_token"];
                    img            = ggml_concat(gctx, img, ggml_repeat_4d(gctx, pad_token, pad_token->ne[0], img_pad, 1, 1), 1);
                }
            }

            const int64_t n_txt = txt->ne[1];
            GGML_ASSERT(n_txt + img->ne[1] == pe->ne[3]);
            auto txt_pe = ggml_ext_slice(ctx, pe, 3, 0, n_txt);
            auto img_pe = ggml_ext_slice(ctx, pe, 3, n_txt, n_txt + img->ne[1]);

            for (int64_t i = 0; i < config.num_refiner_layers; ++i) {
                txt = std::dynamic_pointer_cast<ZImage::JointTransformerBlock>(blocks["context_refiner." + std::to_string(i)])->forward(ctx, txt, txt_pe);
                sd::ggml_graph_cut::mark_graph_cut(txt, "ming_image.context_refiner." + std::to_string(i), "txt");
            }
            for (int64_t i = 0; i < config.num_refiner_layers; ++i) {
                img = std::dynamic_pointer_cast<ZImage::JointTransformerBlock>(blocks["noise_refiner." + std::to_string(i)])->forward(ctx, img, img_pe, nullptr, t);
                sd::ggml_graph_cut::mark_graph_cut(img, "ming_image.noise_refiner." + std::to_string(i), "img");
            }
            auto combined = ggml_concat(gctx, txt, img, 1);
            for (int64_t i = 0; i < config.num_layers; ++i) {
                combined = std::dynamic_pointer_cast<ZImage::JointTransformerBlock>(blocks["layers." + std::to_string(i)])->forward(ctx, combined, pe, nullptr, t);
                sd::ggml_graph_cut::mark_graph_cut(combined, "ming_image.layers." + std::to_string(i), "combined");
            }
            combined = std::dynamic_pointer_cast<ZImage::FinalLayer>(blocks["final_layer"])->forward(ctx, combined, t);

            // Reference frames and alignment padding are dropped; only the noisy frames are predicted.
            img = ggml_ext_slice(ctx, combined, 1, n_txt, n_txt + n_noisy);

            if (has_time_axis) {
                const int64_t h_len = (height + config.patch_size - 1) / config.patch_size;
                const int64_t w_len = (width + config.patch_size - 1) / config.patch_size;
                img                 = DiT::unpatchify_3d(ctx, img, frames, h_len, w_len, 1, config.patch_size, config.patch_size, false);
                img                 = ggml_ext_slice(ctx, img, 1, 0, height);
                img                 = ggml_ext_slice(ctx, img, 0, 0, width);
            } else {
                img = DiT::unpatchify_and_crop(ctx, img, height, width, config.patch_size, config.patch_size, false);
            }
            return ggml_scale(gctx, img, -1.f);
        }
    };

    struct MingImageRunner : DiffusionModelRunner {
        sd::PECache pe_cache_;
        MingImageConfig config;
        MingImageModel model;

        MingImageRunner(ggml_backend_t backend, const String2TensorStorage& tensors, const std::string& prefix, std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
            : DiffusionModelRunner(backend, prefix, weight_manager),
              config(MingImageConfig::detect_from_weights(tensors, prefix)),
              model(config) {
            model.init(params_ctx, tensors, prefix);
        }

        std::string get_desc() override { return "ming_image"; }

        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors, const std::string& prefix) override {
            model.get_param_tensors(tensors, prefix);
        }

        sd::Tensor<float> compute(int n_threads, const DiffusionParams& inputs) override {
            const auto* extra = diffusion_extra_as<MingImageDiffusionExtra>(inputs);
            if (inputs.context == nullptr || extra->direct_context == nullptr) {
                LOG_ERROR("Ming-Image requires both query and direct text conditions");
                return {};
            }
            auto graph = [&]() {
                auto gf      = new_graph_custom(ZImage::Z_IMAGE_GRAPH_SIZE);
                auto x       = make_input(*inputs.x);
                auto t       = make_input(*inputs.timesteps);
                auto context = make_input(*inputs.context);
                auto direct  = make_input(*extra->direct_context);

                const bool has_time_axis = x->ne[3] != 1;
                const int64_t height     = x->ne[1], width = x->ne[0];
                const int64_t frames_noisy = has_time_axis ? x->ne[2] : 1;

                std::vector<ggml_tensor*> ref_latents;
                int64_t ref_frames = 0;
                if (inputs.ref_latents != nullptr) {
                    ref_latents.reserve(inputs.ref_latents->size());
                    for (const auto& ref : *inputs.ref_latents) {
                        ref_latents.push_back(make_input(ref));
                        ref_frames += 1;
                    }
                }
                const int64_t frames_total = frames_noisy + ref_frames;

                const int64_t n_txt = context->ne[1] + direct->ne[1];
                const int64_t h_len = (height + config.patch_size - 1) / config.patch_size;
                const int64_t w_len = (width + config.patch_size - 1) / config.patch_size;

                sd::PECacheKey pe_key("ming_image.pe");
                pe_key.add_shape(x).add(n_txt).add(config.patch_size).add(config.theta).add(config.axes_dim);
                pe_key.add(config.axes_dim_sum).add(circular_x_enabled).add(circular_y_enabled);
                pe_key.add(frames_total);
                auto pe = make_input(pe_cache_.get_or_create(pe_key, [&]() {
                    auto padded = finish_rope_pe(Rope::gen_ming_image_pe(
                        static_cast<int>(frames_total), static_cast<int>(height), static_cast<int>(width), config.patch_size, 1,
                        static_cast<int>(n_txt), ZImage::SEQ_MULTI_OF, config.theta, config.axes_dim));
                    if (config.learned_padding) {
                        const int64_t positions = static_cast<int64_t>(padded.size()) / (config.axes_dim_sum * 2);
                        return sd::Tensor<float>({2, 2, config.axes_dim_sum / 2, positions}, std::move(padded));
                    }
                    // Zero-masked alignment tokens cannot affect valid queries. Omit them while
                    // retaining the padded caption length used to position image tokens.
                    const size_t stride      = config.axes_dim_sum * 2;
                    const int64_t padded_txt = n_txt + Rope::bound_mod(static_cast<int>(n_txt), ZImage::SEQ_MULTI_OF);
                    const int64_t n_img      = frames_total * h_len * w_len;
                    std::vector<float> pe_values(padded.begin(), padded.begin() + n_txt * stride);
                    pe_values.insert(pe_values.end(), padded.begin() + padded_txt * stride,
                                     padded.begin() + (padded_txt + n_img) * stride);
                    return sd::Tensor<float>({2, 2, config.axes_dim_sum / 2, n_txt + n_img}, std::move(pe_values));
                }));
                auto ctx = get_context();
                auto out = model.forward(&ctx, x, t, context, direct, pe, ref_latents);
                ggml_build_forward_expand(gf, out);
                return gf;
            };
            return restore_trailing_singleton_dims(GGMLRunner::compute(graph, n_threads, false), inputs.x->dim());
        }
    };
}

#endif  // __SD_MODEL_DIFFUSION_MING_IMAGE_HPP__