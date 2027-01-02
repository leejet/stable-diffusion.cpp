#ifndef __SD_MODEL_TE_MING_IMAGE_TE_HPP__
#define __SD_MODEL_TE_MING_IMAGE_TE_HPP__

#include "llm.hpp"

namespace MingImageTE {
    struct MingImageTEConfig {
        LLM::LLMConfig backbone;
        LLM::LLMConfig connector;
        LLM::LLMVisionConfig vision;
        int64_t num_queries   = 256;
        int64_t caption_dim   = 2560;
        int64_t diffusion_dim = 3840;
        bool have_vision      = false;

        static MingImageTEConfig detect_from_weights(const String2TensorStorage& tensors, const std::string& prefix) {
            MingImageTEConfig config;
            for (const auto& entry : tensors) {
                if (starts_with(entry.first, prefix + ".llm.backbone.") &&
                    contains(entry.first, ".mlp.experts.") && entry.second.type == GGML_TYPE_I8) {
                    throw std::runtime_error("Ming-Image INT8/W4A8 text encoder experts are not supported; use the BF16 text encoder");
                }
            }
            bool vision           = false;
            config.backbone       = LLM::LLMConfig::detect_from_weights(tensors, prefix + ".llm.backbone.", LLM::LLMArch::BAILING_MOE, vision);
            config.connector      = LLM::LLMConfig::detect_from_weights(tensors, prefix + ".connector.", LLM::LLMArch::QWEN2, vision);
            bool llm_vision       = true;
            auto llm_config       = LLM::LLMConfig::detect_from_weights(tensors, prefix + ".llm.", LLM::LLMArch::BAILING_MOE, llm_vision);
            config.vision         = llm_config.vision;
            config.have_vision    = llm_vision && llm_config.have_vision_weight;
            const auto query      = tensors.find(prefix + ".connector.query_tokens_dict.16x16");
            const auto projection = tensors.find(prefix + ".connector.proj_out.weight");
            const auto direct     = tensors.find(prefix + ".connector.proj_directvlm.1.weight");
            if (query == tensors.end() || projection == tensors.end() || direct == tensors.end()) {
                throw std::runtime_error("Ming-Image requires the learned queries, connector and both condition projections");
            }
            config.num_queries   = query->second.ne[1];
            config.caption_dim   = projection->second.ne[1];
            config.diffusion_dim = direct->second.ne[1];
            if (config.num_queries != 256 || config.caption_dim != 2560 || config.diffusion_dim != 3840 ||
                config.backbone.num_layers != 20 || config.backbone.hidden_size != 2048 ||
                config.connector.num_layers != 28 || config.connector.hidden_size != 1536) {
                throw std::runtime_error("unsupported Ming-Image text encoder configuration");
            }
            if (config.have_vision) {
                const auto& v = config.vision;
                if (v.arch != LLM::LLMVisionArch::QWEN2_5_VL || v.num_layers != 32 || v.hidden_size != 1280 ||
                    v.intermediate_size != 3456 || v.out_hidden_size != 8192 || v.patch_size != 14 ||
                    v.in_channels != 3 || v.spatial_merge_size != 2 || v.temporal_patch_size != 2) {
                    throw std::runtime_error("unsupported Ming-Image vision configuration");
                }
            }
            LOG_VERBOSE("ming_image_te: queries = %" PRId64 ", caption_dim = %" PRId64 ", diffusion_dim = %" PRId64 ", vision = %s",
                        config.num_queries, config.caption_dim, config.diffusion_dim, config.have_vision ? "yes" : "no");
            return config;
        }
    };

    struct ConnectorModel : LLM::TextModel {
        explicit ConnectorModel(const LLM::LLMConfig& config)
            : LLM::TextModel(config, "ming_image.connector") {
            blocks.erase("embed_tokens");
        }
    };

    class MingImageTextModel : public GGMLBlock {
        MingImageTEConfig config;

        void init_params(ggml_context* ctx, const String2TensorStorage& tensors = {}, const std::string prefix = "") override {
            params["connector.query_tokens_dict.16x16"] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, config.backbone.hidden_size, config.num_queries);
        }

    public:
        explicit MingImageTextModel(const MingImageTEConfig& config)
            : config(config) {
            blocks["llm.backbone"]  = std::make_shared<LLM::TextModel>(config.backbone, "ming_image.backbone");
            blocks["connector"]     = std::make_shared<ConnectorModel>(config.connector);
            blocks["connector.proj_in"]          = std::make_shared<Linear>(config.backbone.hidden_size, config.connector.hidden_size);
            blocks["connector.proj_out"]         = std::make_shared<Linear>(config.connector.hidden_size, config.caption_dim);
            blocks["connector.proj_directvlm.0"] = std::make_shared<RMSNorm>(config.backbone.hidden_size * 3, 1e-5f);
            blocks["connector.proj_directvlm.1"] = std::make_shared<Linear>(config.backbone.hidden_size * 3, config.diffusion_dim);
            if (config.have_vision) {
                blocks["llm.vision"]          = std::make_shared<LLM::VisionModel>(false, config.vision);
                blocks["llm.linear_proj.0"]   = std::make_shared<Linear>(config.vision.out_hidden_size, config.backbone.hidden_size);
                blocks["llm.linear_proj.2"]   = std::make_shared<Linear>(config.backbone.hidden_size, config.backbone.hidden_size);
            }
        }

        std::shared_ptr<LLM::VisionModel> vision_model() {
            auto it = blocks.find("llm.vision");
            if (it == blocks.end()) {
                return nullptr;
            }
            return std::dynamic_pointer_cast<LLM::VisionModel>(it->second);
        }

        ggml_tensor* project_vision(GGMLRunnerContext* ctx, ggml_tensor* x) {
            x = std::dynamic_pointer_cast<Linear>(blocks["llm.linear_proj.0"])->forward(ctx, x);
            x = ggml_gelu_erf(ctx->ggml_ctx, x);
            x = std::dynamic_pointer_cast<Linear>(blocks["llm.linear_proj.2"])->forward(ctx, x);
            return ggml_l2_norm(ctx->ggml_ctx, x, 1e-12f);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* ids,
                             int64_t prompt_length,
                             ggml_tensor* mask,
                             ggml_tensor* image_mask,
                             ggml_tensor* cos,
                             ggml_tensor* sin,
                             ggml_tensor* connector_positions,
                             ggml_tensor* ref_embeds = nullptr,
                             int64_t ref_ed         = 0,
                             int64_t ref_count      = 0) {
            auto gctx                 = ctx->ggml_ctx;
            auto backbone             = std::dynamic_pointer_cast<LLM::TextModel>(blocks["llm.backbone"]);
            auto connector            = std::dynamic_pointer_cast<ConnectorModel>(blocks["connector"]);
            auto x                    = backbone->embed(ctx, ids);
            const int64_t total       = x->ne[1];
            const int64_t query_start = prompt_length + 1;
            auto query_tokens         = params["connector.query_tokens_dict.16x16"];
            if (ref_embeds != nullptr) {
                auto before  = ggml_ext_slice(ctx, x, 1, 0, ref_ed);
                auto images  = ggml_reshape_2d(gctx, ggml_cont(gctx, ref_embeds), config.backbone.hidden_size, ref_count);
                auto between = ggml_ext_slice(ctx, x, 1, ref_ed + ref_count, query_start);
                auto after   = ggml_ext_slice(ctx, x, 1, query_start + config.num_queries, total);
                x = ggml_concat(gctx,
                                ggml_concat(gctx,
                                            ggml_concat(gctx, ggml_concat(gctx, before, images, 1), between, 1),
                                            query_tokens,
                                            1),
                                after,
                                1);
            } else {
                auto before = ggml_ext_slice(ctx, x, 1, 0, query_start);
                auto after  = ggml_ext_slice(ctx, x, 1, query_start + config.num_queries, total);
                x           = ggml_concat(gctx, ggml_concat(gctx, before, query_tokens, 1), after, 1);
            }
            // HF hidden_states[20] includes final RMSNorm; sd.cpp selects it as num_layers + 1.
            x            = backbone->forward_embeds(ctx, x, nullptr, mask, {5, 12, 21}, {}, nullptr, false, image_mask, cos, sin);
            auto direct  = ggml_ext_slice(ctx, x, 1, 0, prompt_length);
            direct       = std::dynamic_pointer_cast<RMSNorm>(blocks["connector.proj_directvlm.0"])->forward(ctx, direct);
            direct       = std::dynamic_pointer_cast<Linear>(blocks["connector.proj_directvlm.1"])->forward(ctx, direct);
            auto queries = ggml_ext_slice(ctx, x, 0, config.backbone.hidden_size * 2, config.backbone.hidden_size * 3);
            queries      = ggml_ext_slice(ctx, queries, 1, query_start, query_start + config.num_queries);
            queries      = std::dynamic_pointer_cast<Linear>(blocks["connector.proj_in"])->forward(ctx, queries);
            queries      = connector->forward_embeds(ctx, queries, connector_positions, nullptr, {});
            queries      = std::dynamic_pointer_cast<Linear>(blocks["connector.proj_out"])->forward(ctx, queries);
            queries      = ggml_pad(gctx, queries, static_cast<int>(config.diffusion_dim - config.caption_dim), 0, 0, 0);
            return ggml_concat(gctx, queries, direct, 1);
        }
    };

    struct MingImageTextRunner : GGMLRunner {
        MingImageTEConfig config;
        MingImageTextModel model;

        std::vector<int> window_index_vec;
        std::vector<int> window_inverse_index_vec;
        std::vector<float> window_mask_vec;
        std::vector<float> pe_vec;
        std::array<std::vector<int32_t>, 4> pos_embed_idx_data_;
        std::array<std::vector<float>, 4> pos_embed_weight_data_;

        MingImageTextRunner(ggml_backend_t backend, const String2TensorStorage& tensors, const std::string& prefix, std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
            : GGMLRunner(backend, weight_manager), config(MingImageTEConfig::detect_from_weights(tensors, prefix)), model(config) {
            model.init(params_ctx, tensors, prefix);
        }

        std::string get_desc() override { return "ming_image_text"; }

        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors, const std::string& prefix) {
            model.get_param_tensors(tensors, prefix);
        }

        void get_param_tensor_ops(std::map<ggml_tensor*, enum ggml_op>& ops) {
            model.get_param_tensor_ops(ops);
        }

        sd::Tensor<float> compute_vision(int n_threads, const sd::Tensor<float>& image) {
            auto graph = [&]() {
                auto gf  = new_graph_custom(LLM::LLM_GRAPH_SIZE);
                auto ctx = get_context();
                auto image_input = make_input(image);
                auto out = LLM::LLMRunner::encode_image_common(this,
                                                               &ctx,
                                                               image_input,
                                                               config.vision,
                                                               model.vision_model(),
                                                               window_index_vec,
                                                               window_inverse_index_vec,
                                                               window_mask_vec,
                                                               pe_vec,
                                                               pos_embed_idx_data_,
                                                               pos_embed_weight_data_);
                out = model.project_vision(&ctx, out);
                ggml_build_forward_expand(gf, out);
                return gf;
            };
            return take_or_empty(GGMLRunner::compute(graph, n_threads));
        }

        sd::Tensor<float> compute(int n_threads, const std::vector<int>& tokens, const sd::Tensor<float>* image = nullptr) {
            const int64_t prompt_length = static_cast<int64_t>(tokens.size());
            const int64_t query_start   = prompt_length + 1;
            const int64_t total         = prompt_length + config.num_queries + 2;

            int64_t ref_ed    = -1;
            int64_t ref_count = 0;
            for (int64_t i = 0; i < prompt_length; ++i) {
                if (tokens[i] == 157157) {
                    ref_ed = i;
                    break;
                }
            }
            if (ref_ed >= 0) {
                while (ref_ed + ref_count < prompt_length && tokens[ref_ed + ref_count] == 157157) {
                    ++ref_count;
                }
                if (ref_ed == 0 || tokens[ref_ed - 1] != 157158 || ref_ed + ref_count >= prompt_length ||
                    tokens[ref_ed + ref_count] != 157159) {
                    LOG_ERROR("Ming-Image reference image tokens are malformed");
                    return {};
                }
            }
            const bool has_ref = ref_ed >= 0;
            if (has_ref != (image != nullptr)) {
                LOG_ERROR("Ming-Image reference conditioning requires matching image input and reference tokens");
                return {};
            }

            sd::Tensor<float> ref_embeds;
            int64_t ref_lh = 0;
            int64_t ref_lw = 0;
            if (has_ref) {
                if (!config.have_vision) {
                    LOG_ERROR("Ming-Image reference conditioning requires vision weights in the text encoder");
                    return {};
                }
                const int64_t patch = config.vision.patch_size;
                const int64_t merge = config.vision.spatial_merge_size;
                if (image->dim() != 4 || image->shape()[3] != 1 || image->shape()[2] != config.vision.in_channels ||
                    image->shape()[0] % (patch * merge) != 0 || image->shape()[1] % (patch * merge) != 0) {
                    LOG_ERROR("Ming-Image reference image must be a 3-channel image aligned to %lld pixels",
                              static_cast<long long>(patch * merge));
                    return {};
                }
                const int64_t grid_h = image->shape()[1] / patch;
                const int64_t grid_w = image->shape()[0] / patch;
                ref_lh               = grid_h / merge;
                ref_lw               = grid_w / merge;
                if (ref_lh * ref_lw != ref_count) {
                    LOG_ERROR("Ming-Image reference grid %lldx%lld does not match %lld reference tokens",
                              static_cast<long long>(ref_lh), static_cast<long long>(ref_lw), static_cast<long long>(ref_count));
                    return {};
                }
                ref_embeds = compute_vision(n_threads, *image);
                if (ref_embeds.empty()) {
                    return {};
                }
                if (ref_embeds.dim() != 2 || ref_embeds.shape()[0] != config.backbone.hidden_size || ref_embeds.shape()[1] != ref_count) {
                    LOG_ERROR("Ming-Image vision projection returned an unexpected shape");
                    return {};
                }
            }

            std::vector<int32_t> ids(tokens.begin(), tokens.end());
            ids.push_back(157158);
            ids.insert(ids.end(), config.num_queries, 157157);
            ids.push_back(157159);
            auto input = sd::Tensor<int32_t>({total}, std::move(ids));

            sd::Tensor<float> attention_mask({total, total});
            sd::Tensor<float> image_mask({1, total});
            sd::Tensor<float> cos({32, 1, total}), sin({32, 1, total});
            std::vector<int32_t> positions(config.num_queries);
            std::iota(positions.begin(), positions.end(), 0);
            auto connector_positions = sd::Tensor<int32_t>({config.num_queries}, std::move(positions));
            for (int64_t token = 0; token < total; ++token) {
                const bool gen_patch = token >= query_start && token < query_start + config.num_queries;
                const bool ref_patch = has_ref && token >= ref_ed && token < ref_ed + ref_count;
                image_mask[token]    = (gen_patch || ref_patch) ? 1.f : 0.f;
                for (int64_t key = 0; key < total; ++key) {
                    attention_mask[key + token * total] = key > token ? -INFINITY : 0.f;
                }
                int64_t temporal, height_pos, width_pos;
                if (!has_ref) {
                    if (gen_patch) {
                        temporal   = query_start;
                        height_pos = temporal;
                        width_pos  = temporal + (token - query_start) - 127;
                    } else if (token == total - 1) {
                        temporal = height_pos = width_pos = query_start + 1;
                    } else {
                        temporal = height_pos = width_pos = token;
                    }
                } else {
                    const int64_t ref_st = ref_ed + ref_count;
                    if (token < ref_ed) {
                        temporal = height_pos = width_pos = token;
                    } else if (token < ref_st) {
                        const int64_t index = token - ref_ed;
                        temporal            = ref_ed;
                        height_pos          = temporal + index / ref_lw - (ref_lh - 1) / 2;
                        width_pos           = temporal + index % ref_lw - (ref_lw - 1) / 2;
                    } else if (gen_patch) {
                        temporal   = prompt_length + 2 - ref_count;
                        height_pos = temporal;
                        width_pos  = temporal + (token - query_start) - 127;
                    } else if (token == total - 1) {
                        temporal = height_pos = width_pos = prompt_length + 3 - ref_count;
                    } else {
                        temporal = height_pos = width_pos = 1 + token - ref_count;
                    }
                }
                for (int j = 0; j < 32; ++j) {
                    int64_t position = j < 24 ? (j % 2 == 0 ? height_pos : width_pos) : temporal;
                    float frequency  = 1.f / std::pow(600000.f, static_cast<float>(2 * j) / 64.f);
                    float angle      = static_cast<float>(position) * frequency;
                    cos[token * 32 + j] = std::cos(angle);
                    sin[token * 32 + j] = std::sin(angle);
                }
            }
            auto graph = [&]() {
                auto gf  = new_graph_custom(LLM::LLM_GRAPH_SIZE);
                auto ctx = get_context();
                ggml_tensor* ref_input = ref_embeds.empty() ? nullptr : make_input(ref_embeds);
                auto out = model.forward(&ctx, make_input(input), prompt_length, make_input(attention_mask),
                                         make_input(image_mask), make_input(cos), make_input(sin), make_input(connector_positions),
                                         ref_input, ref_ed, ref_count);
                ggml_build_forward_expand(gf, out);
                return gf;
            };
            return take_or_empty(GGMLRunner::compute(graph, n_threads));
        }
    };
}

#endif  // __SD_MODEL_TE_MING_IMAGE_TE_HPP__
