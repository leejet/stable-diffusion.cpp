#ifndef __SD_MODEL_DIFFUSION_LITECA_HPP__
#define __SD_MODEL_DIFFUSION_LITECA_HPP__

#include "core/ggml_runner.h"
#include "runtime/liteca.h"

class Linear;
class LayerNorm;
class RMSNorm;

namespace sd {
    class LiteCaGraph {
        GGMLRunnerContext* ctx_;
        ggml_context* c_;
        LiteCaState* state_;
        size_t offset_      = 0;
        ggml_tensor* input_ = nullptr;
        std::vector<ggml_tensor*> gates_;
        std::vector<ggml_tensor*> banks_;
        std::vector<ggml_tensor*> prediction_;
        ggml_tensor* statistics_ = nullptr;

        void predict();
        std::string key(int slot, int index) const;
        void calibrate(ggml_tensor* hidden, ggml_tensor* scale, Linear& projection, float eps, ggml_tensor* rms_weight, int64_t first);

    public:
        LiteCaGraph(GGMLRunnerContext* ctx, LiteCaState* state)
            : ctx_(ctx), c_(ctx->ggml_ctx), state_(state) {}
        LiteCaGraph* active() { return state_ ? this : nullptr; }
        bool probing() const { return state_ && state_->rank && state_->basis.empty(); }
        void gate(ggml_tensor* tensor);
        ggml_tensor* table();
        bool begin(ggml_tensor*& hidden);
        void add(ggml_tensor* feature, int64_t first = 0);
        void cut(const std::string& group);
        void finish(ggml_tensor* hidden);
        void readout(ggml_tensor* hidden, ggml_tensor* scale, LayerNorm& norm, Linear& projection);
        void readout(ggml_tensor* hidden, ggml_tensor* scale, RMSNorm& norm, Linear& projection, int64_t first);
    };
}

#endif  // __SD_MODEL_DIFFUSION_LITECA_HPP__
