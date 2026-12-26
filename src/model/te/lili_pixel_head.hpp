#ifndef __SD_MODEL_TE_LILI_PIXEL_HEAD_HPP__
#define __SD_MODEL_TE_LILI_PIXEL_HEAD_HPP__

// The voyage-4-nano prompt reader ends with a bias-free Linear(hidden -> 2048)
// ("linear.weight" in the checkpoint) that maps Qwen3 features to the embedding
// width LiliPixel consumes. Applied after the final-norm tap, like the other
// text connectors.

#include "core/ggml_runner.h"
#include "model/common/ggml_block.hpp"

struct LiliPixelTextHead : public UnaryBlock {
    static constexpr int64_t input_dim  = 1024;
    static constexpr int64_t output_dim = 2048;

    LiliPixelTextHead() {
        // The checkpoint stores the head as "text_encoders.llm.linear.weight"; the
        // loader renames it to this block's parameter name (see convert_tensor_name).
        blocks["proj"] = std::make_shared<Linear>(input_dim, output_dim, false, true, true);
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
        return std::dynamic_pointer_cast<Linear>(blocks["proj"])->forward(ctx, x);
    }
};

struct LiliPixelTextHeadRunner : public GGMLRunner {
    LiliPixelTextHead model;
    static constexpr const char* prefix = "text_encoders.llm.linear";

    LiliPixelTextHeadRunner(ggml_backend_t backend,
                            const String2TensorStorage& tensor_storage_map,
                            std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
        : GGMLRunner(backend, weight_manager) {
        model.init(params_ctx, tensor_storage_map, prefix);
    }

    std::string get_desc() override {
        return "lilipixel_text_head";
    }

    void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors) {
        model.get_param_tensors(tensors, prefix);
    }

    void get_param_tensor_ops(std::map<ggml_tensor*, enum ggml_op>& tensor_ops) {
        model.get_param_tensor_ops(tensor_ops);
    }

    void for_each_runner(const std::function<void(GGMLRunner&)>& visit) {
        visit(*this);
    }

    sd::Tensor<float> compute(int n_threads, const sd::Tensor<float>& hidden_states) {
        auto get_graph = [&]() {
            auto gf         = ggml_new_graph(compute_ctx);
            auto x          = make_input(hidden_states);
            auto runner_ctx = get_context();
            ggml_build_forward_expand(gf, model.forward(&runner_ctx, x));
            return gf;
        };
        // A one-token caption yields a rank-1 [2048] ggml result (trailing singletons
        // are dropped); restore the token axis so the consumer sees [2048, L] as it
        // does for the LLM path.
        return restore_trailing_singleton_dims(GGMLRunner::compute(get_graph, n_threads, false), 2);
    }
};

#endif  // __SD_MODEL_TE_LILI_PIXEL_HEAD_HPP__