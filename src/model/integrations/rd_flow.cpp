#include "model/diffusion/rd_flow.hpp"
#include "conditioning/conditioner.hpp"
#include "model_build_context.h"
#include "model_definition.h"

static bool build_rd_flow(const sd::model_builders::Context& ctx, const TokenizerConfig& tokenizers, sd::model_builders::CoreRunners& result) {
    const auto& tensor_storage_map = ctx.tensor_storage_map;
    const auto version             = ctx.version;
    const auto& weight_manager     = ctx.weight_manager;
    if (ctx.build_conditioner) {
        // Qwen3-VL-4B prompt reader (first 27 layers); raw caption tokens.
        result.conditioner = std::make_shared<LLMEmbedder>(ctx.backends.runtime_backend(SDBackendModule::TE),
                                                           tensor_storage_map, version, "", false, weight_manager, tokenizers);
    }
    if (ctx.build_diffusion) {
        // The checkpoint ships unprefixed names; GGUF/converted files may carry
        // the stable-diffusion.cpp diffusion prefix.
        const bool prefixed = tensor_storage_map.count("model.diffusion_model.pal_tok.weight") > 0;
        result.diffusion    = std::make_shared<RDFlow::RDFlowRunner>(ctx.backends.runtime_backend(SDBackendModule::DIFFUSION),
                                                                     tensor_storage_map,
                                                                  prefixed ? "model.diffusion_model" : "",
                                                                     weight_manager);
    }
    return true;
}

const std::vector<ModelDefinition>& rd_flow_definitions() {
    static const std::vector<ModelDefinition> definitions = [] {
        std::vector<ModelDefinition> result;
        {
            ModelDefinition definition;
            definition.version = VERSION_RD_FLOW_64;
            // down_factor 1 (pixel space), 4 "latent"/image channels = RGBA.
            definition.geometry                       = {1, 4, 4};
            definition.name                           = "RD Flow 64";
            definition.id                             = "rd_flow_64";
            definition.traits.is_dit                  = true;
            definition.traits.fake_vae                = true;
            definition.sampling                       = {FLOW_PRED, INFINITY};
            definition.sampling.default_sample_method = EULER_SAMPLE_METHOD;
            definition.sampling.default_scheduler     = DISCRETE_SCHEDULER;
            definition.build                          = build_rd_flow;
            result.push_back(std::move(definition));
        }
        return result;
    }();
    return definitions;
}
