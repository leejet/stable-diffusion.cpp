#ifndef __SD_MODEL_DIFFUSION_KANDINSKY_S2V_HPP__
#define __SD_MODEL_DIFFUSION_KANDINSKY_S2V_HPP__

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include "ggml.h"
#if defined(GGML_USE_CUDA) && !defined(SD_USE_UPSTREAM_GGML)
#include "core/indexed_modulation.h"
#endif
#include "model/diffusion/kandinsky_s2v_geometry.hpp"

namespace KandinskyS2V {
    using T       = ggml_tensor*;
    using Tensors = std::map<std::string, T>;
    using std::string;

    // Inputs and weights are supplied by the owning runner. All sequences use [channels,tokens].
    struct DiT {
        ggml_context* c;
        const Tensors& w;
        Geometry geo;
        int dim;
        bool flash;
        int depth, head, encoder_depth;
#if defined(GGML_USE_CUDA) && !defined(SD_USE_UPSTREAM_GGML)
        ggml_backend_t backend = nullptr;
#endif
        T at(const string& name) const { return w.at(name); }
        T weight(const string& name, int64_t channels, int64_t columns = 1) const {
            auto it = w.find(name);
            if (it == w.end() || it->second->ne[0] != channels || it->second->ne[1] != columns)
                throw std::runtime_error("missing or incompatible S2V tensor: " + name);
            return it->second;
        }
        T add(T x, T y) { return ggml_add(c, x, y); }
        T mul(T x, T y) { return ggml_mul(c, x, y); }
        T cat(T x, T y) { return ggml_concat(c, x, y, 1); }
        T rows(T x, int start, int count) {
            return ggml_view_2d(c, x, x->ne[0], count, x->nb[1], start * x->nb[1]);
        }
        T linear(T x, const string& name, bool bias = true, int64_t channels = 0) {
            auto matrix = weight(name + ".weight", x->ne[0], channels ? channels : dim);
            auto y      = ggml_mul_mat(c, matrix, x);
            return bias ? add(y, weight(name + ".bias", y->ne[0])) : y;
        }
        T norm(T x, const string& name) {
            return add(mul(ggml_norm(c, x, 1e-5f), weight(name + ".weight", x->ne[0])), weight(name + ".bias", x->ne[0]));
        }
        T embed(T x, const string& name, int64_t channels = 0) {
            return norm(linear(x, name + ".in_layer", true, channels), name + ".norm");
        }
        T ff(T x, const string& b) {
            return linear(ggml_gelu_erf(c, linear(x, b + ".in_layer", false, 4 * dim)), b + ".out_layer", false);
        }
        T attention(T x, T cond, const string& name, const string& rope = "", T mask = nullptr) {
            auto project = [&](T in, const string& key, const string& rms) -> T {
                auto y = linear(in, name + ".to_" + key);
                int n  = y->ne[1];
                y      = ggml_reshape_3d(c, y, head, dim / head, n);
                if (!rms.empty()) {
                    y = mul(ggml_rms_norm(c, y, 1.1920929e-7f), weight(name + "." + rms + "_norm.weight", head));
                    if (!rope.empty()) {
#if defined(GGML_USE_CUDA) && !defined(SD_USE_UPSTREAM_GGML)
                        if (backend && w.count(rope + ".matrix")) {
                            T args[]            = {y, at(rope + ".matrix")};
                            int32_t interleaved = 1;
                            T rotated           = ggml_ext_op_create(c, sd_ggml_rope_op(), args, 2, &interleaved);
                            if (rotated && ggml_backend_supports_op(backend, rotated))
                                return rotated;
                        }
#endif
                        auto pairs = ggml_reshape_2d(c, y, 2, dim * n / 2);
                        auto swap  = ggml_reshape_3d(c, ggml_roll(c, pairs, 1, 0, 0, 0), head, dim / head, n);
                        y          = add(mul(y, at(rope + ".cos")), mul(swap, at(rope + ".sin")));
                    }
                }
                return ggml_permute(c, y, 0, 2, 1, 3);
            };
            T q = project(x, "query", "query"), k = project(cond, "key", "key"), v = project(cond, "value", "");
            T result;
            if (flash) {
                auto half = [&](T a) { return ggml_cast(c, ggml_is_contiguous(a) ? a : ggml_cont(c, a), GGML_TYPE_F16); };
                // CuTe can pack long unmasked K/V directly from the projected tensors.
                bool direct = false;
#if defined(GGML_USE_CUDA) && !defined(SD_USE_UPSTREAM_GGML)
                direct = backend && !mask && k->ne[1] >= 4096;
#endif
                result = ggml_flash_attn_ext(c, q, direct ? k : half(k), direct ? v : half(v), mask ? half(mask) : nullptr, 1.f / std::sqrt(float(head)), 0, 0);

            } else {
                auto logits = ggml_scale(c, ggml_mul_mat(c, k, q), 1.f / std::sqrt(float(head)));
                auto probs  = ggml_soft_max(c, mask ? add(logits, mask) : logits);
                auto a      = ggml_mul_mat(c, ggml_cont(c, ggml_transpose(c, v)), probs);
                result      = ggml_cont(c, ggml_permute(c, a, 0, 2, 1, 3));
            }
            return linear(ggml_reshape_2d(c, result, dim, x->ne[1]), name + ".out_layer");
        }
        T param(T mod, int idx) {
            return ggml_view_2d(c, mod, dim, 1, mod->nb[1], idx * mod->nb[0] * dim);
        }
        T adaptive(T x, T mod, int i) {
            return add(mul(ggml_norm(c, x, 1e-5f), ggml_scale_bias(c, param(mod, i + 1), 1, 1)), param(mod, i));
        }
        template <typename Op>
        T residual(T x, T mod, int i, int clean, Op op) {
#if defined(GGML_USE_CUDA) && !defined(SD_USE_UPSTREAM_GGML)
            // Memory and reference tokens select the clean row, noisy tokens the active row.
            // Avoid slicing and concatenating the sequence twice per residual.
            if (clean && backend && w.count("time_ids")) {
                auto table = [&](int j) {
                    return ggml_view_2d(c, mod, dim, 2, mod->nb[1], j * dim * mod->nb[0]);
                };
                T ids      = at("time_ids");
                T params[] = {ggml_norm(c, x, 1e-5f), table(i + 1), table(i), ids};
                auto input = ggml_ext_op_create(c, sd_ggml_indexed_modulation_op(false), params, 4, nullptr);
                if (input && ggml_backend_supports_op(backend, input)) {
                    T y         = op(input);
                    T args[]    = {y, table(i + 2), x, ids};
                    auto output = ggml_ext_op_create(c, sd_ggml_indexed_modulation_op(true), args, 4, nullptr);
                    if (output && ggml_backend_supports_op(backend, output))
                        return output;
                    auto noisy = rows(mod, 1, 1);
                    return add(x, cat(mul(rows(y, 0, clean), param(mod, i + 2)),
                                      mul(rows(y, clean, x->ne[1] - clean), param(noisy, i + 2))));
                }
            }
#endif
            int n      = x->ne[1] - clean;
            auto noisy = clean ? rows(mod, 1, 1) : mod;
            auto input = adaptive(rows(x, clean, n), noisy, i);
            if (clean)
                input = cat(adaptive(rows(x, 0, clean), mod, i), input);
            auto y   = op(input);
            auto out = mul(rows(y, clean, n), param(noisy, i + 2));
            if (clean)
                out = cat(mul(rows(y, 0, clean), param(mod, i + 2)), out);
            return add(x, out);
        }
        T forward() {
            const auto time_dim = at("time_embeddings.in_layer.weight")->ne[1];
            auto hidden = linear(at("time"), "time_embeddings.in_layer", true, time_dim);
            auto t      = linear(ggml_silu(c, hidden), "time_embeddings.out_layer", true, time_dim);
            t           = add(t, embed(at("pooled"), "pooled_text_embeddings", time_dim));
            auto time   = ggml_silu(c, t);
            auto active = rows(time, 1, 1);
            auto text   = embed(at("text"), "text_embeddings");
            auto audio  = embed(at("audio"), "audio_embeddings");
            for (int i = 0; i < encoder_depth; ++i) {
                string b = "text_transformer_blocks." + std::to_string(i) + ".";
                auto m   = linear(active, b + "text_modulation.out_layer", true, 6 * dim);
                text     = residual(text, m, 0, 0, [&](T h) { return attention(h, h, b + "self_attention", "txt"); });
                text     = residual(text, m, 3, 0, [&](T h) { return ff(h, b + "feed_forward"); });
                b        = "audio_transformer_blocks." + std::to_string(i) + ".";
                auto a   = norm(audio, b + "self_attention_norm");
                audio    = add(audio, attention(a, a, b + "self_attention", "aud"));
                audio    = add(audio, ff(norm(audio, b + "feed_forward_norm"), b + "feed_forward"));
            }
            auto visual = [&](string key, string suffix, int id) {
                return add(linear(at(key), "visual_embeddings" + suffix + ".in_layer"), rows(weight("mask_embeddings.weight", dim, 3), id, 1));
            };
            auto x    = cat(visual("m4", "_proj4x", 2), visual("m2", "_proj2x", 2));
            x         = cat(x, visual("m1", "_proj1x", 2));
            x         = cat(x, visual("ref", "", 1));
            int clean = x->ne[1];
            x         = cat(x, visual("x", "", 0));
            for (int i = 0; i < depth; ++i) {
                string b = "visual_transformer_blocks." + std::to_string(i) + ".";
                auto m   = linear(time, b + "visual_modulation.out_layer", true, 9 * dim);
                x        = residual(x, m, 0, clean, [&](T h) { return attention(h, h, b + "self_attention", "vis"); });
                x        = residual(x, m, 3, clean, [&](T h) { return attention(h, text, b + "cross_attention"); });
                if (w.count(b + "cross_attention_norm_v2a.weight")) {
                    auto v = rows(x, clean, geo.noisy());
                    auto a = attention(norm(v, b + "cross_attention_norm_v2a"), audio, b + "cross_attention_v2a", "", at("mask"));
                    x      = cat(rows(x, 0, clean), add(v, a));
                }
                x = residual(x, m, 6, clean, [&](T h) { return ff(h, b + "feed_forward"); });
            }
            auto m = linear(active, "out_layer.modulation.out_layer", true, 2 * dim);
            return linear(adaptive(rows(x, clean, geo.noisy()), m, 0), "out_layer.out_layer", true, 320);
        }
    };
}  // namespace KandinskyS2V
#endif
