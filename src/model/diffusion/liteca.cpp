#include "model/diffusion/liteca.hpp"

#include "core/dry_run.h"
#include "core/ggml_graph_cut.h"
#include "model/common/ggml_block.hpp"
#include "model/diffusion/model.hpp"

namespace sd {
    void LiteCaGraph::gate(ggml_tensor* tensor) {
        const auto n = static_cast<int64_t>(state_->times.size());
        GGML_ASSERT(ggml_nelements(tensor) == tensor->ne[0] * n);
        gates_.push_back(ggml_cont_2d(c_, tensor, tensor->ne[0], n));
    }

    ggml_tensor* LiteCaGraph::table() {
        GGML_ASSERT(!gates_.empty());
        auto table    = ggml_ext_vec_concat(ctx_, gates_, 0);
        auto mean     = ggml_mean(c_, ggml_cont(c_, ggml_transpose(c_, table)));
        auto centered = ggml_sub(c_, table, ggml_reshape_1d(c_, mean, table->ne[0]));
        auto gram     = ggml_mul_mat(c_, centered, centered);
        ggml_prec_set_acc(gram, GGML_PREC_F32);
        return ggml_concat(c_, centered, gram, 0);
    }

    std::string LiteCaGraph::key(int slot, int index) const {
        return state_->prefix + std::to_string(slot) + "." + std::to_string(index);
    }

    void LiteCaGraph::predict() {
        const auto weights = state_->forecast();
        prediction_.resize(state_->rank + 1);
        for (size_t i = 0; i < weights.size(); ++i) {
            const auto& anchor = state_->history[i];
            for (int k = 0; k <= state_->rank; ++k) {
                float factor = weights[i];
                if (k) {
                    const auto& alpha = state_->alpha[k - 1];
                    factor *= alpha[state_->step] - alpha[anchor.step];
                }
                auto tensor = ctx_->load_cache_tensor(key(anchor.slot, k));
                if (!tensor || !ggml_are_same_shape(input_, tensor))
                    throw std::runtime_error("incompatible LiteCa anchor");
                if (tensor->type != GGML_TYPE_F32)
                    tensor = ggml_cast(c_, tensor, GGML_TYPE_F32);
                auto value = ggml_scale(c_, tensor, factor);
                auto& sum  = prediction_[k];
                sum        = sum ? ggml_add(c_, sum, value) : value;
            }
        }
    }

    bool LiteCaGraph::begin(ggml_tensor*& hidden) {
        if (probing())
            return false;
        input_ = hidden;
        if (state_->full()) {
            banks_.resize(state_->rank);
            return false;
        }
        predict();
        hidden = ggml_add(c_, hidden, prediction_[0]);
        for (int k = 0; k < state_->rank; ++k)
            hidden = ggml_add(c_, hidden, ggml_scale(c_, prediction_[k + 1], state_->coefficients[k]));
        return true;
    }

    void LiteCaGraph::add(ggml_tensor* feature, int64_t first) {
        if (banks_.empty())
            return;
        const int64_t width  = input_->ne[0];
        const int64_t tokens = input_->ne[1];
        GGML_ASSERT(feature->ne[0] == width);
        if (feature->ne[1] > tokens) {
            // Single-stream blocks prepend text tokens.
            feature = ggml_ext_slice(ctx_, feature, 1, feature->ne[1] - tokens, feature->ne[1], false);
        }
        GGML_ASSERT(first >= 0 && first + feature->ne[1] <= tokens);
        for (int k = 0; k < state_->rank; ++k) {
            const auto& basis = state_->basis[k];
            GGML_ASSERT(offset_ + width <= basis.size());
            auto weight = ggml_new_tensor_1d(c_, GGML_TYPE_F32, width);
            ctx_->bind_backend_tensor_data(weight, basis.data() + offset_);
            auto weighted = ggml_mul(c_, feature, weight);
            auto& bank    = banks_[k];
            if (feature->ne[1] == tokens) {
                bank = bank ? ggml_add(c_, bank, weighted) : weighted;
            } else {
                if (!bank)
                    bank = ggml_ext_zeros_like(ctx_, input_);
                bank = ggml_acc(c_, bank, weighted, bank->nb[1], bank->nb[2], bank->nb[3], first * bank->nb[1]);
            }
            // Consume each projection before the next block can reuse its workspace.
            ctx_->expand_graph(bank);
        }
        offset_ += width;
    }

    void LiteCaGraph::cut(const std::string& group) {
        for (size_t k = 0; k < banks_.size(); ++k)
            ggml_graph_cut::mark_graph_cut(banks_[k], group, "liteca." + std::to_string(k));
    }

    void LiteCaGraph::finish(ggml_tensor* hidden) {
        if (!state_->full())
            return;
        GGML_ASSERT(!state_->rank || offset_ == state_->basis.front().size());
        auto save = [&](int index, ggml_tensor* value) {
            if (state_->fp16)
                value = ggml_cast(c_, value, GGML_TYPE_F16);
            ctx_->persist_cache_tensor(key(state_->next_slot(), index), value);
        };
        save(0, ggml_sub(c_, hidden, input_));
        for (int k = 0; k < state_->rank; ++k)
            save(k + 1, banks_[k]);
        if (state_->ttc && state_->rank && !state_->history.empty())
            predict();
    }

    void LiteCaGraph::readout(ggml_tensor* hidden, ggml_tensor* scale, LayerNorm& norm, Linear& projection) {
        if (!prediction_.empty() && state_->full())
            calibrate(hidden, scale, projection, norm.epsilon(), nullptr, 0);
    }

    void LiteCaGraph::readout(ggml_tensor* hidden, ggml_tensor* scale, RMSNorm& norm, Linear& projection, int64_t first) {
        if (!prediction_.empty() && state_->full())
            calibrate(hidden, scale, projection, norm.epsilon(), norm.affine_weight(ctx_), first);
    }

    void LiteCaGraph::calibrate(ggml_tensor* hidden, ggml_tensor* scale, Linear& projection, float eps, ggml_tensor* rms_weight, int64_t first) {
        auto span = [&](ggml_tensor* value) {
            if (value->ne[1] == hidden->ne[1])
                return value;
            return ggml_ext_slice(ctx_, value, 1, first, first + hidden->ne[1], false);
        };
        auto center = [&](ggml_tensor* x) {
            return rms_weight ? x : ggml_sub(c_, x, ggml_mean(c_, x));
        };
        auto centered   = center(hidden);
        auto stddev     = ggml_sqrt(c_, ggml_scale_bias(c_, ggml_mean(c_, ggml_sqr(c_, centered)), 1.f, eps));
        auto normalized = ggml_div(c_, centered, stddev);
        auto gain       = ggml_scale_bias(c_, ggml_cont(c_, scale), 1.f, 1.f);
        if (rms_weight)
            gain = ggml_mul(c_, gain, rms_weight);

        // Apply the readout Jacobian at the true anchor. Bias and shift have zero derivative.
        std::vector<ggml_tensor*> columns;
        for (int i = 1; i <= state_->rank + 1; ++i) {
            auto direction = i <= state_->rank ? span(prediction_[i]) : ggml_sub(c_, hidden, ggml_add(c_, span(input_), span(prediction_[0])));
            auto dot       = ggml_mean(c_, ggml_mul(c_, normalized, direction));
            auto tangent   = ggml_sub(c_, center(direction), ggml_mul(c_, normalized, dot));
            tangent        = ggml_mul(c_, ggml_div(c_, tangent, stddev), gain);
            auto column    = projection.forward_direction(ctx_, tangent);
            columns.push_back(ggml_reshape_2d(c_, column, ggml_nelements(column), 1));
            ctx_->expand_graph(columns.back());
        }
        auto matrix = ggml_ext_vec_concat(ctx_, columns, 1);
        auto gram   = ggml_mul_mat(c_, matrix, matrix);
        ggml_prec_set_acc(gram, GGML_PREC_F32);
        statistics_ = statistics_ ? ggml_add(c_, statistics_, gram) : gram;
        ctx_->persist_cache_tensor(state_->prefix + "fit", statistics_);
    }
}  // namespace sd

sd::Tensor<float> DiffusionModelRunner::compute_liteca(int n_threads, const DiffusionParams& params, sd::LiteCaState& state) {
    if (!supports_liteca() || params.timesteps->numel() != 1) {
        LOG_WARN("LiteCa does not support this %s configuration, using full inference", get_desc().c_str());
        state.disabled = true;
        return compute(n_threads, params);
    }
    struct Reset {
        sd::LiteCaState*& current;
        ~Reset() { current = nullptr; }
    } reset{liteca_state};
    const bool dry = sd::DryRun::active() != nullptr;
    std::optional<sd::DryRun::Fallback> fallback;
    fallback.emplace();
    auto retry = [&]() {
        // A failed run may have released the anchors for other CFG branches too.
        liteca_state   = nullptr;
        state.disabled = true;
        fallback.reset();
        free_cache_ctx_and_buffer();
        LOG_WARN("LiteCa cache unavailable, retrying with full inference");
        return compute(n_threads, params);
    };
    if (!state.history.empty() && !get_cache_tensor_by_name(state.prefix + std::to_string(state.history.back().slot) + ".0"))
        return retry();
    liteca_state = &state;
    if (state.rank && state.basis.empty()) {
        auto times      = sd::Tensor<float>::from_vector(state.times);
        auto probe      = params;
        probe.timesteps = &times;
        auto table      = compute(n_threads, probe);
        if (table.empty())
            return last_compute_status() == GGML_STATUS_ALLOC_FAILED ? retry() : table;
        state.decompose(table.data(), table.numel(), dry);
    }
    auto result = compute(n_threads, params);
    if (result.empty())
        return last_compute_status() == GGML_STATUS_ALLOC_FAILED ? retry() : result;
    if (!dry && state.full() && state.rank && state.ttc && !state.history.empty()) {
        auto gram = get_cache_tensor_by_name(state.prefix + "fit");
        if (!gram || ggml_nelements(gram) != (state.rank + 1) * (state.rank + 1))
            return retry();
        state.statistics.resize(ggml_nelements(gram));
        ggml_backend_tensor_get(gram, state.statistics.data(), 0, ggml_nbytes(gram));
    }
    state.commit();
    return result;
}
