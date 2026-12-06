#include "model/diffusion/fastwan.hpp"
#include "conditioning/conditioner.hpp"
#include "model_build_context.h"
#include "model_definition.h"

static bool build_fastwan(const sd::model_builders::Context& ctx,
                          const TokenizerConfig&,
                          sd::model_builders::CoreRunners& result) {
    const auto& tensor_storage_map = ctx.tensor_storage_map;
    const auto& weight_manager     = ctx.weight_manager;
    if (ctx.build_conditioner) {
        result.conditioner = std::make_shared<T5CLIPEmbedder>(ctx.backends.runtime_backend(SDBackendModule::TE),
                                                              tensor_storage_map,
                                                              true,
                                                              0,
                                                              true,
                                                              weight_manager);
    }
    if (ctx.build_diffusion) {
        result.diffusion = std::make_shared<FASTWAN::FastWanRunner>(ctx.backends.runtime_backend(SDBackendModule::DIFFUSION),
                                                                    tensor_storage_map,
                                                                    "model.diffusion_model",
                                                                    ctx.version,
                                                                    weight_manager);
    }
    return true;
}

const std::vector<ModelDefinition>& fastwan_definitions() {
    static const std::vector<ModelDefinition> definitions = [] {
        ModelDefinition definition;
        definition.version                          = VERSION_FASTWAN2_2_TI2V;
        definition.name                             = "FastWan 2.2 TI2V";
        definition.id                               = "fastwan2_2_ti2v";
        definition.traits.is_dit                    = true;
        definition.traits.supports_video_generation = true;
        definition.traits.vae_kind                  = ModelVAEKind::WAN;
        definition.traits.video_tae                 = true;
        definition.sampling                         = {FLOW_PRED, 5.f, DMD_SAMPLE_METHOD};
        definition.geometry                         = {2, 48, 3};
        definition.build                            = build_fastwan;
        return std::vector<ModelDefinition>{std::move(definition)};
    }();
    return definitions;
}
