#ifndef __SD_DGL_MODELS_AUDIO_VAE_H__
#define __SD_DGL_MODELS_AUDIO_VAE_H__

#include <future>
#include <vector>

#include "core/tensor.hpp"
#include "dgl/models/fwd.h"
#include "dgl/models/model_runtime.h"

struct ggml_tensor;

namespace sd::dgl::models {
    class AudioVAE final : public Model {
        ModelRuntime runtime_;
        std::future<Tensor<float>> pending_decode_;
        Tensor<float> pending_latent_;
        std::vector<ggml_tensor*> pending_leased_tensors_;
        bool has_pending_decode_ = false;

        void drain_pending_decode();

        void invalidate_cached_state() override { drain_pending_decode(); }
        bool refresh_weights() override { return runtime_.refresh_weights(); }
        bool attach_loras() override { return runtime_.attach_loras(); }
        bool build_variant(const Model& source, ModelLoader loader) override {
            return runtime_.build_variant(static_cast<const AudioVAE&>(source).runtime_, std::move(loader));
        }

        bool build_runners();

    public:
        SDVersion version() const { return runtime_.version; }
        bool init(ModelLoadParams params);
        std::shared_ptr<AudioVAERunner> audio_vae_model;

        AudioVAE(std::shared_ptr<ModelManager> manager, std::shared_ptr<SDBackendPool> backends);
        ~AudioVAE() override;
        std::vector<int64_t> latent_shape(int frames, int fps) const;
        bool prefetch_ltx_audio_latent(const Tensor<float>& latent);
        Tensor<float> decode_ltx_audio_latent(const Tensor<float>& latent);
    };
}

#endif  // __SD_DGL_MODELS_AUDIO_VAE_H__
