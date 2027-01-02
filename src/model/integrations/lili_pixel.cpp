#include "model/diffusion/lili_pixel.hpp"
#include "conditioning/llm_conditioner.h"
#include "model_build_context.h"
#include "model_definition.h"

static bool build_lili_pixel(const sd::model_builders::Context& ctx, const TokenizerConfig& tokenizers, sd::model_builders::CoreRunners& result) {
    const auto& tensor_storage_map = ctx.tensor_storage_map;
    const auto version             = ctx.version;
    const auto& weight_manager     = ctx.weight_manager;
    if (ctx.build_conditioner) {
        result.conditioner = sd::make_llm_conditioner(ctx.backends.runtime_backend(SDBackendModule::TE),
                                                      tensor_storage_map, version, false, weight_manager, tokenizers);
    }
    if (ctx.build_diffusion) {
        std::string prefix;
        if (tensor_storage_map.count("model.diffusion_model.inner.blocks.0.qkv.weight") > 0) {
            prefix = "model.diffusion_model.inner";
        } else if (tensor_storage_map.count("model.diffusion_model.blocks.0.qkv.weight") > 0) {
            prefix = "model.diffusion_model";
        }
        result.diffusion = std::make_shared<LiliPixel::LiliPixelRunner>(ctx.backends.runtime_backend(SDBackendModule::DIFFUSION),
                                                                        tensor_storage_map, prefix, weight_manager);
    }
    return true;
}

const std::vector<ModelDefinition>& lilipixel_definitions() {
    static const std::vector<ModelDefinition> definitions = [] {
        std::vector<ModelDefinition> result;
        {
            ModelDefinition definition;
            definition.version = VERSION_LILI_PIXEL;
            definition.geometry                       = {1, 4, 4};
            definition.name                           = "LiliPixel V1";
            definition.id                             = "lilipixel";
            definition.traits.is_dit                  = true;
            definition.traits.fake_vae                = true;
            definition.sampling                       = {LILI_PIXEL_FLOW_PRED, INFINITY};
            definition.sampling.default_sample_method = EULER_SAMPLE_METHOD;
            definition.sampling.default_scheduler     = DISCRETE_SCHEDULER;
            definition.sampling.default_sample_steps = 30;
            definition.sampling.default_txt_cfg      = 3.f;
            definition.build                         = build_lili_pixel;
            result.push_back(std::move(definition));
        }
        return result;
    }();
    return definitions;
}