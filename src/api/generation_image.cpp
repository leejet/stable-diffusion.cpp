#include "api/generation_program.h"

#include <algorithm>
#include <cmath>
#include <sstream>

#include "core/file_access.h"
#include "core/image_geometry.h"
#include "core/util.h"
#include "model_loader.h"
#include "runtime/guidance.h"

namespace sd::api {
    static bool supports_reference_image_guidance(SDVersion version) {
        return version == VERSION_FLUX || version == VERSION_CHROMA || sd_version_is_flux2(version) ||
               (sd_version_is_qwen_image(version) && version != VERSION_QWEN_IMAGE_2_1) ||
               sd_version_is_mage_flow(version) || sd_version_is_longcat(version) ||
               sd_version_is_z_image(version) || sd_version_is_boogu_image(version);
    }

    static std::string reference_pixels(GenerationTemplate& request, const sd_tensor_t* tensor, size_t index, bool encode) {
        const auto version = request.definition.version;
        const auto name    = "reference_" + std::to_string(index);
        bind_tensor(request.program, name, tensor);
        int width = int(sd_tensor_dim(tensor, 1)), height = int(sd_tensor_dim(tensor, 2));
        const int target_width = request.values.at("width"), target_height = request.values.at("height");
        const int factor    = sd_version_is_qwen_image(version) ? 32 : 16;
        const bool h3_image = sd_version_is_minimax_h3_image(version);
        int vision_width = 0, vision_height = 0;
        if (h3_image) {
            const auto scaled_size = [width, height](double scale) {
                return std::make_pair(std::max(32, int(std::nearbyint(width * scale / 32)) * 32),
                                      std::max(32, int(std::nearbyint(height * scale / 32)) * 32));
            };
            if (version == VERSION_P_H3_IMAGE) {
                const double area                     = double(width) * height;
                std::tie(vision_width, vision_height) = scaled_size(std::min(1.0, std::sqrt(1000000.0 / area)));
                std::tie(width, height)               = scaled_size(std::min(1.0, std::sqrt(double(target_width) * target_height / area)));
            } else {
                const int short_edge                  = std::min(width, height);
                std::tie(vision_width, vision_height) = scaled_size(1024.0 / short_edge);
                std::tie(width, height)               = scaled_size(double(std::clamp(short_edge, 1024, 2048)) / short_edge);
            }
        } else if (version == VERSION_IDEOGRAM4_6) {
            const double scale = std::min(1.0, std::sqrt(double(4096 * 4096) / (double(width) * height)));
            width              = std::max(32, int(width * scale) / 32 * 32);
            height             = std::max(32, int(height * scale) / 32 * 32);
        } else if (version == VERSION_MOSS_IMAGE) {
            const double scale = std::min(1.0, 1024.0 / std::max(width, height));
            width              = std::max(factor, int(std::round(width * scale / factor)) * factor);
            height             = std::max(factor, int(std::round(height * scale / factor)) * factor);
        } else if (version != VERSION_ANIMA && !sd_version_is_pid(version)) {
            if (sd_version_is_llada_image(version) || sd_version_is_mage_flow(version) || (version == VERSION_FIBO2 && request.image.ref_images_count == 1)) {
                width  = target_width;
                height = target_height;
            } else {
                const int pixels = version == VERSION_QWEN_IMAGE_2_1 ? target_width * target_height : 1024 * 1024;
                if (version == VERSION_FIBO2) {
                    std::tie(width, height) = sd::select_image_size_bucket(width, height, pixels, factor, target_width, target_height);
                } else {
                    const double w = std::sqrt(double(std::min(pixels, target_width * target_height)) * width / height);
                    height         = std::max(factor, int(std::round(w * height / width / factor)) * factor);
                    width          = std::max(factor, int(std::round(w / factor)) * factor);
                }
            }
        }
        const auto pixels            = name + "_pixels";
        const auto scale             = std::max(double(width) / sd_tensor_dim(tensor, 1), double(height) / sd_tensor_dim(tensor, 2));
        const auto resize_width      = int(std::ceil(sd_tensor_dim(tensor, 1) * scale));
        const auto resize_height     = int(std::ceil(sd_tensor_dim(tensor, 2) * scale));
        const auto mode              = version == VERSION_IDEOGRAM4_6 ? "bicubic" : h3_image ? "lanczos"
                                                                                             : "bilinear";
        const bool resize_vision     = h3_image && (vision_width != width || vision_height != height);
        const nlohmann::json options = {
            {"name", name},
            {"channels", request.definition.geometry.image_channels},
            {"width", width},
            {"height", height},
            {"center_crop", version == VERSION_FIBO2},
            {"resize_width", resize_width},
            {"resize_height", resize_height},
            {"crop_x", (resize_width - width) / 2},
            {"crop_y", (resize_height - height) / 2},
            {"mode", literal(mode)},
            {"resize_vision", resize_vision},
            {"vision_width", vision_width},
            {"vision_height", vision_height},
            {"encode", encode},
            {"augment", version == VERSION_MINIMAX_H3_IMAGE},
            {"latent", "reference_latent_" + std::to_string(index)},
        };
        request.fields["references"] += request.render("image_reference", options);
        if (resize_vision)
            return name + "_vision";
        if (h3_image || version == VERSION_QWEN_IMAGE_2_1 || version == VERSION_FIBO2 || sd_version_is_llada_image(version))
            return pixels;
        return name + "_original";
    }

    static bool prompt_has_vision(const GenerationTemplate& request) {
        const auto* vision_path = request.context.model.config.context.llm_vision_path;
        if (vision_path && *vision_path)
            return true;
        const auto path = request.values.at("text_path").get<std::string>();
        require_file_access(path, SD_DGL_FILE_READ_MODEL);
        ModelLoader metadata;
        if (!metadata.init_from_file(path))
            throw dgl::Error(SD_STATUS_LOAD_FAILED, "cannot inspect text encoder metadata: " + path);
        const auto names = metadata.get_tensor_names();
        return std::any_of(names.begin(), names.end(), [](const auto& name) {
            return name.find("visual.") != std::string::npos;
        });
    }

    static void image_references(GenerationTemplate& request) {
        const auto version = request.definition.version;
        const auto refs    = bound_tensors(request.options, "ref_images");
        if (refs.empty() && !sd_version_is_unet_edit(version))
            return;
        const bool moss_edit  = version == VERSION_MOSS_IMAGE;
        const bool qwen_edit  = sd_version_is_qwen_image(version) && version != VERSION_QWEN_IMAGE_LAYERED;
        const bool has_vision = (moss_edit || qwen_edit) && prompt_has_vision(request);
        if (moss_edit && !has_vision)
            LOG_INFO("MOSS-Image HQ edit is using text-only prompt conditioning; set llm_vision_path (--llm_vision) to add reference images to Qwen3.5");
        std::string pixels, latents;
        const bool encode = version != VERSION_HIDREAM_O1;
        for (size_t i = 0; i < refs.size(); ++i) {
            const auto prompt_image = reference_pixels(request, refs[i], i, encode);
            const auto latent       = "reference_latent_" + std::to_string(i);
            if (encode)
                latents += (latents.empty() ? "" : ", ") + latent;
            pixels += (pixels.empty() ? "" : ", ") + prompt_image;
        }
        if (sd_version_is_minimax_h3_image(version)) {
            auto blocks = nlohmann::json::array();
            for (size_t i = 0; i < refs.size(); ++i)
                blocks.push_back({{"kind", "image"}, {"video", i}});
            request.fields["predictor_options"] += ", reference_blocks = " + literal(blocks);
            request.fields["negative_predictor_options"] += ", reference_blocks = " + literal(blocks);
            request.fields["reference_predictor_options"] += ", reference_blocks = " + literal(blocks);
        }
        if (has_vision || sd_version_is_minimax_h3_image(version) ||
            version == VERSION_FIBO2 || sd_version_is_llada_image(version) || sd_version_is_krea2(version) ||
            sd_version_is_mage_flow(version) || sd_version_is_longcat(version) || sd_version_is_boogu_image(version)) {
            request.fields["prompt_options"] += ", media = [" + pixels + "]";
            if (!sd_version_is_llada_image(version) && version != VERSION_FIBO2)
                request.fields["negative_prompt_options"] += ", media = [" + pixels + "]";
        }
        if (encode && !sd_version_is_unet_edit(version)) {
            const bool increase = sd_version_is_flux2(version) || sd_version_is_flux3(version) ||
                                  sd_version_is_qwen_image(version) || sd_version_is_minimax_h3_image(version) ||
                                  version == VERSION_FIBO2 || sd_version_is_krea2(version) ||
                                  version == VERSION_ANIMA || sd_version_is_mage_flow(version) || moss_edit;
            std::string options = ", ref_latents = [" + latents + "], ref_index_mode = " +
                                  literal(version == VERSION_QWEN_IMAGE_LAYERED ? "decrease" : increase ? "increase"
                                                                                                        : "fixed") +
                                  ", force_ref_timestep_zero = " + literal(sd_version_is_llada_image(version) || sd_version_is_krea2(version) || moss_edit);
            if (moss_edit)
                options += ", ref_rope_anchor = \"image_start\"";
            request.fields["predictor_options"] += options;
            request.fields["negative_predictor_options"] += options;
            request.fields["reference_predictor_options"] += options;
        }
        if (sd_version_is_unet_edit(version)) {
            request.fields["predictor_options"] += ", concat = edit_latent";
            request.fields["negative_predictor_options"] += ", concat = edit_latent";
        }
    }

    static void image_inpaint(GenerationTemplate& request) {
        const bool inpaint = sd_version_is_inpaint(request.definition.version);
        const auto* mask   = bound_tensor(request.options, "mask_image");
        if (!mask && !inpaint)
            return;
        if (mask) {
            if (!request.image.init_image.data)
                throw dgl::Error(SD_STATUS_INVALID_ARGUMENT, "mask_image requires init_image");
            bind_tensor(request.program, "input_mask", mask);
        }
        if (inpaint) {
            request.fields["predictor_options"] += ", concat = inpaint_condition";
            request.fields["negative_predictor_options"] += ", concat = inpaint_condition";
        }
        request.fields["sample_options"] += inpaint ? ", base = base, denoise_mask = denoise_mask" : ", base = base, denoise_mask = mask_latent";
    }

    static void image_control(GenerationTemplate& request) {
        const auto version = request.definition.version;
        if (!request.image.control_image.data) {
            if (version == VERSION_FLUX_CONTROLS) {
                request.fields["predictor_options"] += ", concat = tensor::zeros_like(base)";
                request.fields["negative_predictor_options"] += ", concat = tensor::zeros_like(base)";
            }
            return;
        }
        bind_tensor(request.program, "input_control", bound_tensor(request.options, "control_image"));
        if (version == VERSION_FLUX_CONTROLS || version == VERSION_FLEX_2) {
            if (version == VERSION_FLUX_CONTROLS) {
                request.fields["predictor_options"] += ", concat = control_latent";
                request.fields["negative_predictor_options"] += ", concat = control_latent";
            }
            return;
        }
        const auto& settings = request.context.model.config.context;
        if (!settings.control_net_path || !*settings.control_net_path)
            throw dgl::Error(SD_STATUS_INVALID_ARGUMENT, "control_image requires control_net_path");
        request.values["control_path"]       = settings.control_net_path;
        request.values["control_strength"]   = request.image.control_strength;
        request.fields["control_options"]    = arguments(loader_options(settings, SDBackendModule::CONTROL_NET, request.definition));
        request.fields["control_hint"]       = sd_version_is_z_image(version) ? "control_hint" : "control_pixels";
        request.fields["control_type"]       = literal(sd_control_type_name(request.image.control_type));
        request.fields["positive_condition"] = "controlled_positive";
        request.fields["negative_condition"] = "controlled_negative";
    }

    static void image_strength(GenerationTemplate& request, prediction_t prediction) {
        request.flags["strength_as_noise_level"] = false;
        request.flags["force_first_sigma"]       = false;
        if (!request.image.init_image.data)
            return;
        bool as_noise_level = false;
        bool force_first    = false;
        for (const auto& [key, value] : parse_key_value_args(request.image.sample_params.extra_sample_args, "img2img arg")) {
            if (key != "strength_as_noise_level" && key != "force_first_sigma")
                continue;
            if (!parse_strict_bool(value, key == "force_first_sigma" ? force_first : as_noise_level))
                LOG_WARN("ignoring invalid img2img sample arg '%s=%s'", key.c_str(), value.c_str());
        }
        if (!as_noise_level)
            return;
        // The strength is not read here because a DGL var can still change after rendering. slice_sigmas_by_strength
        // checks its range when it runs, and these expressions turn its noise level `level` into the target sigma.
        // x_noised = K * lerp(x, noise, noise_level) with K = 1 and sigma = noise_level for flow models,
        // K = 1 + sigma and noise_level = sigma / (1 + sigma) for diffusion models.
        switch (prediction) {
            case EPS_PRED:
            case V_PRED:
            case EDM_V_PRED:
                request.fields["strength_sigma"] = "tensor::div(level, tensor::affine(level, scale = -1, offset = 1))";
                break;
            case MINIT2I_FLOW_PRED:
            case SENSENOVA_U1_FLOW_PRED:
                // As in noise_level_to_sigma() of their denoisers, which start from pure noise.
                request.fields["strength_sigma"] = "tensor::vector([1], dtype = \"f32\")";
                break;
            default:
                request.fields["strength_sigma"] = "level";
        }
        request.flags["strength_as_noise_level"] = true;
        request.flags["force_first_sigma"]       = force_first;
    }

    // The grammar shared with the rd_flow::sample palette classifier and
    // RDFlow::parse_hex: optional surrounding spaces, CR and LF (tabs are
    // rejected everywhere), an optional leading '#', and 3, 6 or 8 hex digits.
    // The predicate must stay no looser than the binding's is_hex_colour: a
    // token it rejects would be read as a palette file downstream.
    static bool inline_hex_colour(const std::string& token) {
        std::string h = token;
        while (!h.empty() && (h.front() == ' ' || h.front() == '\r' || h.front() == '\n'))
            h.erase(h.begin());
        while (!h.empty() && (h.back() == ' ' || h.back() == '\r' || h.back() == '\n'))
            h.pop_back();
        if (!h.empty() && h.front() == '#')
            h.erase(h.begin());
        if (h.size() != 3 && h.size() != 6 && h.size() != 8)
            return false;
        return std::all_of(h.begin(), h.end(), [](char c) {
            return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        });
    }

    // RD Flow 64 draws a fixed 64 x 64 sprite from noise; unsupported inputs are
    // refused and the sampler knobs are passed through to rd_flow::sample.
    static void rd_flow_program(GenerationTemplate& request) {
        const auto& image = request.image;
        if (image.init_image.data)
            throw dgl::Error(SD_STATUS_UNSUPPORTED, "RD Flow 64 draws from noise; init_image is not supported");
        if (bound_tensor(request.options, "mask_image"))
            throw dgl::Error(SD_STATUS_UNSUPPORTED, "RD Flow 64 does not support mask_image");
        if (image.control_image.data)
            throw dgl::Error(SD_STATUS_UNSUPPORTED, "RD Flow 64 does not support control_image");
        // rd_flow::sample only conditions on the prompt, so a reference image would be
        // bound and encoded but silently ignored; refuse it up front.
        if (image.ref_images_count > 0)
            throw dgl::Error(SD_STATUS_UNSUPPORTED, "RD Flow 64 draws from noise; reference images are not supported");
        // The prompt reader takes plain caption tokens, so an inline prompt image has
        // nothing to bind to. Escape rule matches prepare_prompt_images: a marker with
        // an odd run of backslashes in front of it is literal text, not an image.
        const auto inline_prompt_image = [](const std::string& prompt) {
            for (size_t at = 0; (at = prompt.find("<image:", at)) != std::string::npos; at += 7) {
                size_t slashes = 0;
                while (at > slashes && prompt[at - slashes - 1] == '\\')
                    ++slashes;
                if (slashes % 2 == 0)
                    return true;
            }
            return false;
        };
        if (inline_prompt_image(request.values.at("prompt").get<std::string>()) ||
            inline_prompt_image(request.values.at("negative_prompt").get<std::string>()))
            throw dgl::Error(SD_STATUS_UNSUPPORTED, "RD Flow 64 conditions on plain caption tokens; inline prompt images are not supported");
        // rd_flow::sample owns its shifted schedule, so a custom sigma list has
        // nothing to attach to and would be computed and then dropped.
        if (image.sample_params.custom_sigmas_count > 0)
            throw dgl::Error(SD_STATUS_UNSUPPORTED, "RD Flow 64 owns its shifted schedule; custom sigmas are not supported");
        // rd_flow::sample drives guidance itself from the scalar scale and only
        // takes a plain predictor, so a per-step guidance schedule or APG would
        // configure the discarded guided branch instead of the drawing; refuse
        // them rather than silently dropping the request. Ordinary scalar
        // guidance (sample.guidance.txt_cfg) is unaffected.
        const auto apg = sd::guidance::parse_adaptive_projected_guidance_args(image.sample_params.extra_sample_args);
        if (sd::guidance::is_adaptive_projected_guidance_enabled(apg))
            throw dgl::Error(SD_STATUS_UNSUPPORTED, "RD Flow 64 applies scalar guidance; APG extra sample args are not supported");
        if (!sd::guidance::parse_guidance_schedule(image.sample_params.extra_sample_args).empty())
            throw dgl::Error(SD_STATUS_UNSUPPORTED, "RD Flow 64 owns its guidance; guidance schedules are not supported");
        if (image.hires.enabled && text(image.hires.upscaler) != "none")
            throw dgl::Error(SD_STATUS_UNSUPPORTED, "RD Flow 64 does not support hires fix; draw at 64 x 64 and scale separately");
        const auto background = text(image.rd_flow_background);
        if (background != "transparent" && background != "opaque")
            throw dgl::Error(SD_STATUS_INVALID_ARGUMENT, "rd_flow_background must be \"transparent\" or \"opaque\"");
        // The image interface takes the palette as inline colour data only. The
        // DGL builtin would otherwise read a palette file from the host for a
        // lone non-colour token, which image callers are not authorized to do;
        // file palettes stay available to DGL scripts.
        const auto palette = text(image.rd_flow_palette);
        if (!palette.empty()) {
            std::stringstream stream(palette);
            std::string colour;
            while (std::getline(stream, colour, ',')) {
                if (!colour.empty() && !inline_hex_colour(colour))
                    throw dgl::Error(SD_STATUS_INVALID_ARGUMENT,
                                     "rd_flow_palette accepts inline hex colours only; palette files are not supported by the image interface");
            }
        }
        request.values["rd_flow_palette"]     = palette;
        request.values["rd_flow_background"]  = background;
        request.values["rd_flow_shift"]       = image.rd_flow_shift;
        request.values["rd_flow_merge"]       = image.rd_flow_merge;
        request.values["rd_flow_palette_at"]  = image.rd_flow_palette_at;
        request.values["rd_flow_max_colours"] = image.rd_flow_max_colours;
    }

    void prepare_image_program(GenerationTemplate& request) {
        const auto version            = request.definition.version;
        const auto& settings          = request.context.model.config.context;
        const auto prediction         = settings.prediction == PREDICTION_COUNT ? request.context.model.default_prediction : settings.prediction;
        const bool inpaint            = sd_version_is_inpaint(version);
        const bool mask               = bound_tensor(request.options, "mask_image");
        const bool refs               = request.image.ref_images_count > 0;
        const bool control            = request.image.control_image.data;
        const bool native_control     = version == VERSION_FLUX_CONTROLS || version == VERSION_FLEX_2;
        const auto image_scale        = request.image.sample_params.guidance.img_cfg;
        const bool reference_guidance = refs && supports_reference_image_guidance(version);
        if (std::isfinite(image_scale) && image_scale != 1.f &&
            !sd_version_is_inpaint_or_unet_edit(version) && !reference_guidance)
            throw dgl::Error(SD_STATUS_UNSUPPORTED, "sample.guidance.img_cfg is not supported by this model with these inputs");
        if (version != VERSION_QWEN_IMAGE_LAYERED && request.options && scalar_values(request.options).contains("qwen_image_layers"))
            throw dgl::Error(SD_STATUS_UNSUPPORTED, "qwen_image_layers requires Qwen Image Layered");
        if (!sd_version_is_rd_flow(version) && request.options) {
            const auto provided = scalar_values(request.options);
            for (const char* key : {"rd_flow_palette", "rd_flow_background", "rd_flow_shift", "rd_flow_merge", "rd_flow_palette_at", "rd_flow_max_colours"}) {
                if (provided.contains(key))
                    throw dgl::Error(SD_STATUS_UNSUPPORTED, "RD Flow sampler options require RD Flow 64");
            }
        }
        const bool image_guidance  = (inpaint || sd_version_is_control(version) || (sd_version_is_unet_edit(version) && refs) || reference_guidance) && std::isfinite(image_scale) && image_scale != 1.f;
        const bool ideogram_uncond = version == VERSION_IDEOGRAM4;
        request.flags              = {
            {"has_init", bool(request.image.init_image.data)}, {"has_mask", mask}, {"mask_stage", mask || inpaint}, {"references", refs}, {"unet_edit", sd_version_is_unet_edit(version)}, {"inpaint_model", inpaint}, {"flux_fill", version == VERSION_FLUX_FILL}, {"flex", version == VERSION_FLEX_2}, {"control_image", control}, {"native_control", native_control}, {"controlnet", control && !native_control}, {"z_control", control && sd_version_is_z_image(version)}, {"image_guidance", image_guidance}, {"minit2i", sd_version_is_minit2i(version)}, {"rd_flow", sd_version_is_rd_flow(version)}, {"ming", version == VERSION_MING_IMAGE}, {"ideogram_uncond", ideogram_uncond}, {"separate_negative_model", false}, {"sdxl_zero", sd_version_is_sdxl(version) && text(request.image.negative_prompt).empty() && prediction != EDM_V_PRED}, {"layered", version == VERSION_QWEN_IMAGE_LAYERED}, {"ph3", version == VERSION_P_H3_IMAGE}, {"h3_reference_noise", version == VERSION_MINIMAX_H3_IMAGE && refs}, {"custom_sigmas", request.image.sample_params.custom_sigmas_count > 0}};
        request.fields["predictor_core"]  = request.fields["predictor_options"];
        const bool ideogram4_6_edit       = version == VERSION_IDEOGRAM4_6 && refs;
        request.flags["ideogram4_6_edit"] = ideogram4_6_edit;
        if (ideogram4_6_edit) {
            request.values["edit_prompt"]          = "<|im_start|>user\n" + text(request.image.prompt) + "<|im_end|>\n";
            request.values["negative_edit_prompt"] = "<|im_start|>user\n" + text(request.image.negative_prompt) + "<|im_end|>\n";
        }
        request.flags["raw_reference"]            = version == VERSION_SD1_PIX2PIX;
        request.flags["reference_image_guidance"] = reference_guidance && image_guidance;
        request.flags["hidream_o1"]               = version == VERSION_HIDREAM_O1;
        request.flags["control_image_guidance"]   = image_guidance && version == VERSION_FLUX_CONTROLS;
        image_strength(request, prediction);
        if (version == VERSION_MOSS_IMAGE)
            request.fields["negative_predictor_options"] += ", skip_layers = [22]";
        if (sd_version_is_sensenova_u1(version)) {
            request.fields["negative_prompt_input"] = "negative_prompt_raw";
            request.fields["negative_prompt_options"] += ", raw = true";
        }
        request.fields["entry"] = mask || inpaint ? "image_inpaint" : refs || sd_version_is_unet_edit(version) ? "image_edit"
                                                                                                               : "image";
        if (version == VERSION_QWEN_IMAGE_LAYERED) {
            if (request.image.init_image.data)
                throw dgl::Error(SD_STATUS_UNSUPPORTED, "Qwen layered uses ref_images rather than init_image");
            request.fields["entry"]  = "image_layered";
            request.values["layers"] = request.image.qwen_image_layers + 1;
        }
        if (sd_version_is_minimax_h3_image(version)) {
            request.fields["entry"] = "image_h3";
            const auto options      = version == VERSION_P_H3_IMAGE ? ", video_sigma_shift = 1, audio_length = 2, audio_sigma_shift = 1" : ", video_sigma_shift = 1";
            request.fields["predictor_options"] += options;
            request.fields["negative_predictor_options"] += options;
        }
        if (ideogram_uncond && !text(settings.uncond_diffusion_model_path).empty()) {
            request.flags["separate_negative_model"] = true;
            request.values["negative_model_path"]    = settings.uncond_diffusion_model_path;
            request.fields["negative_model"]         = "negative_model";
            request.fields["schedule_predictor"]     = "pos";
        }
        if (sd_version_is_pid(version) || sd_version_is_minit2i(version) || version == VERSION_IRIS ||
            sd_version_is_rd_flow(version)) {
            request.fields["entry"] = "image_pixel";
            if (sd_version_is_pid(version) && !refs)
                throw dgl::Error(SD_STATUS_INVALID_ARGUMENT, "PiD requires a reference image");
            if (sd_version_is_rd_flow(version))
                rd_flow_program(request);
        }
        request.fields["unconditional_prompt_options"] = request.fields["negative_prompt_options"];
        image_references(request);
        image_control(request);
        image_inpaint(request);
        if (image_guidance) {
            request.values["image_cfg_scale"] = image_scale;
            request.fields["guidance_options"] += ", image_only = image_only, image_scale = image_cfg_scale";
            request.fields["image_only_condition"]       = request.fields["negative_condition"];
            request.fields["image_only_options"]         = request.fields["negative_predictor_options"];
            request.fields["negative_predictor_options"] = request.fields["predictor_core"];
            if (reference_guidance)
                request.fields["negative_condition"] = request.flags.at("controlnet").get<bool>() ? "controlled_unconditional" : "unconditional_text";
            else
                request.fields["negative_predictor_options"] += ", concat = image_unconditional_concat";
        }
        if (sd_version_is_sefi_image(version)) {
            request.fields["entry"] = "image_sefi";
            auto options            = nlohmann::json::object();
            for (const auto& [key, value] : parse_key_value_args(request.image.sample_params.extra_sample_args, "SeFi scheduler arg")) {
                if (key != "sefi_alpha" && key != "sefi_delta_t")
                    continue;
                float number;
                if (parse_strict_float(value, number))
                    options[key == "sefi_alpha" ? "alpha" : "delta"] = number;
                else
                    LOG_WARN("ignoring invalid SeFi scheduler arg '%s=%s'", key.c_str(), value.c_str());
            }
            request.fields["sefi_schedule_options"] = arguments(options);
        }
    }
}
