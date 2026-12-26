#include "dgl/models/audio_vae.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>

#include "dgl/models/component_builders.h"
#include "dgl/models/component_sources.h"
#include "dgl/models/vae.h"
#include "dgl/run_events.h"
#include "model/vae/audio_geometry.hpp"
#include "model/vae/audio_vae.hpp"
#include "model_manager.h"

namespace sd::dgl::models {
    namespace {
        bool tensors_equal(const sd::Tensor<float>& a, const sd::Tensor<float>& b) {
            if (a.shape() != b.shape() || a.numel() != b.numel()) {
                return false;
            }
            if (a.numel() == 0) {
                return true;
            }
            return std::memcmp(a.data(), b.data(), static_cast<size_t>(a.numel()) * sizeof(float)) == 0;
        }
    }  // namespace

    AudioVAE::AudioVAE(std::shared_ptr<ModelManager> manager, std::shared_ptr<SDBackendPool> backends)
        : Model(std::move(manager)),
          runtime_(*this, std::move(backends), ModelComponent::AudioVAE, SDBackendModule::VAE, [this] { return build_runners(); }) {}

    AudioVAE::~AudioVAE() {
        drain_pending_decode();
    }

    void AudioVAE::drain_pending_decode() {
        if (pending_decode_.valid()) {
            try {
                pending_decode_.wait();
            } catch (...) {}
            pending_decode_ = {};
        }
        if (!pending_leased_tensors_.empty()) {
            if (model_manager) {
                model_manager->residency().release(pending_leased_tensors_);
            }
            pending_leased_tensors_.clear();
        }
        pending_latent_     = {};
        has_pending_decode_ = false;
    }

    bool AudioVAE::init(ModelLoadParams params) {
        return runtime_.init(std::move(params), load_component_catalog<ModelComponent::AudioVAE>);
    }

    bool AudioVAE::build_runners() {
        drain_pending_decode();
        audio_vae_model = component_builders::build_audio_vae_runner(runtime_.model_build_context());
        if (!audio_vae_model) {
            return false;
        }
        runtime_.configure_runner(*audio_vae_model, true);
        return runtime_.register_runner_params(runtime_.component, audio_vae_model);
    }

    std::vector<int64_t> AudioVAE::latent_shape(int frames, int fps) const {
        return sd::vae::audio_latent_shape(version(), frames, fps);
    }

    bool AudioVAE::prefetch_ltx_audio_latent(const sd::Tensor<float>& audio_latent) {
        // Always drain any previous in-flight future (even if an earlier cancellation threw)
        // before touching the runner's shared async allocator or residency leases.
        drain_pending_decode();
        if (audio_vae_model == nullptr || audio_latent.empty()) {
            return false;
        }

        std::vector<ggml_tensor*> leased_tensors;
        if (model_manager) {
            std::map<std::string, ggml_tensor*> pmap;
            audio_vae_model->get_param_tensors(pmap);
            if (pmap.empty()) {
                return false;
            }
            leased_tensors.reserve(pmap.size());
            for (const auto& kv : pmap) {
                if (kv.second != nullptr) {
                    leased_tensors.push_back(kv.second);
                }
            }
            // Only prefetch when weights are already resident on compute device (avoid triggering
            // eager loads when CPU offload / dynamic eviction is active).
            if (!model_manager->residency().weights_ready(leased_tensors)) {
                return false;
            }
            if (model_manager->residency().prepare(leased_tensors) != sd::AllocStatus::Success) {
                return false;
            }
        }

        struct LeaseGuard {
            std::shared_ptr<ModelManager> manager;
            std::vector<ggml_tensor*>& tensors;
            bool committed = false;
            ~LeaseGuard() {
                if (!committed && manager && !tensors.empty()) {
                    manager->residency().release(tensors);
                    tensors.clear();
                }
            }
        } lease_guard{model_manager, leased_tensors};

        const bool started = audio_vae_model->start_async_decode(n_threads, audio_latent, pending_decode_);
        if (!started) {
            return false;
        }
        lease_guard.committed   = true;
        pending_leased_tensors_ = std::move(leased_tensors);
        pending_latent_         = audio_latent;
        has_pending_decode_     = true;
        return true;
    }

    sd::Tensor<float> AudioVAE::decode_ltx_audio_latent(const sd::Tensor<float>& audio_latent) {
        if (audio_vae_model == nullptr || audio_latent.empty()) {
            return {};
        }
        // Keep pending_decode_ & residency leases intact if cancellation throws here;
        // ~AudioVAE() or the next prefetch will cleanly wait and release them.
        report_run_progress("audio_decode");
        if (has_pending_decode_ && pending_decode_.valid()) {
            const bool latent_matches = tensors_equal(pending_latent_, audio_latent);
            sd::Tensor<float> waveform;
            try {
                waveform = pending_decode_.get();
            } catch (...) {
                waveform = {};
            }
            drain_pending_decode();
            if (latent_matches && !waveform.empty()) {
                return waveform;
            }
        }
        auto waveform = audio_vae_model->decode(n_threads, audio_latent);
        return waveform;
    }
}
