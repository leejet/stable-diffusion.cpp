#ifndef __SD_MODEL_DIFFUSION_RD_FLOW_HPP__
#define __SD_MODEL_DIFFUSION_RD_FLOW_HPP__

// RD Flow 64 drawing model: an hourglass flow transformer over the 64x64 pixel
// grid with a palette-pointer head.
//
// Precision: the model runs in bf16 or fp32 only (fp16 activations overflow).
// Keep this graph in f32; weights load as bf16/f32.
//
// Tensor layout: ggml tensors are [ne0 = feature, ne1 = token, ne2 = batch];
// indices below are in ggml order unless marked "(torch)".

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/ggml_extend.h"
#include "core/ggml_runner.h"
#include "core/pe_cache.h"
#include "core/util.h"
#include "dgl/diagnostic.h"
#include "model/common/ggml_block.hpp"
#include "model/diffusion/model.hpp"
#include "model_loader.h"

namespace RDFlow {
    constexpr int RD_FLOW_GRAPH_SIZE = 32768;

    constexpr int CHANNELS   = 4;  // OKLab L, a, b + alpha
    constexpr int N_RAMPS    = 16;
    constexpr float AB_SCALE = 3.0f;
    // Optional attribute conditions (colour count, outline, dither, transparency).
    constexpr int ATTR_VOCAB[4] = {8, 5, 5, 4};

    struct RDFlowConfig {
        int64_t size          = 64;
        int64_t d0            = 128;
        int64_t d1            = 256;
        int64_t d2            = 512;  // unused at core_level 2, kept for parity
        int64_t dc            = 1024;
        int64_t head_dim      = 64;
        int64_t depth0        = 2;
        int64_t depth1        = 2;
        int64_t depth_core    = 16;
        int64_t window        = 8;
        float mlp_ratio       = 3.0f;
        int64_t text_dim      = 2560;
        int64_t n_registers   = 4;
        int64_t n_styles      = 512;
        int64_t n_sources     = 16;
        int64_t dk            = 128;
        int64_t colour_freqs  = 8;
        int64_t colour_hidden = 256;
        float rope_theta      = 100.0f;
        int64_t text_adapter  = 2;
        bool palette_tokens   = true;
        bool attrs            = true;
        bool self_cond        = true;
        bool bg_mode          = true;

        static RDFlowConfig detect_from_weights(const String2TensorStorage& tensor_storage_map,
                                                const std::string& prefix) {
            RDFlowConfig config;
            // The public checkpoint stores bare names; converted files may carry a
            // component prefix.
            auto qualified = [&](const std::string& suffix) {
                return prefix.empty() ? suffix : prefix + "." + suffix;
            };
            auto find = [&](const std::string& suffix) -> const TensorStorage* {
                auto it = tensor_storage_map.find(qualified(suffix));
                return it == tensor_storage_map.end() ? nullptr : &it->second;
            };
            if (const auto* inp = find("inp.weight")) {
                // inp: Linear(CHANNELS * (2 if self_cond else 1) -> d0)
                config.d0        = inp->ne[1];
                config.self_cond = inp->logical_ne0() == CHANNELS * 2;
            }
            if (const auto* merge0 = find("merge0.weight")) {
                config.d1 = merge0->ne[1];
            }
            if (const auto* core_ada = find("core_ada.weight")) {
                config.dc = core_ada->logical_ne0();
            }
            if (const auto* tp = find("text_proj.weight")) {
                config.text_dim = tp->logical_ne0();
            }
            if (const auto* reg = find("registers")) {
                config.n_registers = reg->ne[1];
            }
            if (const auto* dk = find("q.weight")) {
                config.dk = dk->ne[1];
            }
            if (const auto* ch = find("colour.mlp.0.weight")) {
                config.colour_hidden = ch->ne[1];
                // in = 3 + 6 * colour_freqs
                config.colour_freqs = (ch->logical_ne0() - 3) / 6;
            }
            // Count core blocks and adapter blocks.
            int64_t core = 0, adapter = 0;
            for (const auto& [name, ts] : tensor_storage_map) {
                if (!starts_with(name, qualified("")))
                    continue;
                const auto rest = name.substr(qualified("").size());
                if (starts_with(rest, "core.")) {
                    auto items = split_string(rest, '.');
                    if (items.size() > 1)
                        core = std::max<int64_t>(core, atoi(items[1].c_str()) + 1);
                } else if (starts_with(rest, "adapter.")) {
                    auto items = split_string(rest, '.');
                    if (items.size() > 1)
                        adapter = std::max<int64_t>(adapter, atoi(items[1].c_str()) + 1);
                }
            }
            if (core > 0)
                config.depth_core = core;
            config.text_adapter   = adapter;
            config.palette_tokens = find("pal_tok.weight") != nullptr;
            config.attrs          = find("attr_emb.0.weight") != nullptr;
            config.bg_mode        = find("bg_emb.weight") != nullptr;
            LOG_VERBOSE("rd-flow-64: d0=%" PRId64 " d1=%" PRId64 " dc=%" PRId64 " core=%" PRId64 " adapter=%" PRId64
                        " dk=%" PRId64 " self_cond=%d palette=%d",
                        config.d0, config.d1, config.dc, config.depth_core, config.text_adapter,
                        config.dk, (int)config.self_cond, (int)config.palette_tokens);
            return config;
        }

        int64_t n0() const { return size; }
        int64_t n1() const { return size / 2; }
        int64_t nc() const { return size / 4; }
    };

    // RMSNorm with the "w" weight name.
    struct RDRMSNorm : public GGMLBlock {
        int64_t dim;
        float eps;
        RDRMSNorm(int64_t dim, float eps = 1e-6f)
            : dim(dim), eps(eps) {}
        void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string = "") override {
            params["w"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, dim);
        }
        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            x = ggml_rms_norm(ctx->ggml_ctx, x, eps);
            return ggml_mul(ctx->ggml_ctx, x, params["w"]);
        }
    };

    // ---- host helpers (positions, rope tables, window/merge permutations) ----

    inline std::vector<float> rope_freqs(int head_dim, float theta) {
        int quarter = head_dim / 4;
        std::vector<float> f(quarter);
        for (int i = 0; i < quarter; ++i)
            f[i] = std::pow(theta, -float(i) / float(quarter));
        return f;
    }

    // angle for frequency index j (0..head_dim/2-1) given a 2-D position.
    inline float rope_angle(int j, int head_dim, const std::vector<float>& freqs, float x, float y) {
        int quarter = head_dim / 4;
        return j < quarter ? x * freqs[j] : y * freqs[j - quarter];
    }

    // Rotate-half rope cos/sin for a flat token list: [head_dim/2, 1, tokens, 1],
    // broadcast over heads and batch. Positions with use_pos == 0 get angle 0
    // (identity), which is how registers / text / palette tokens are handled.
    inline std::pair<sd::Tensor<float>, sd::Tensor<float>>
    make_rope_cos_sin(int head_dim, float theta, const std::vector<std::pair<float, float>>& positions, const std::vector<char>& use_pos) {
        const int half = head_dim / 2;
        auto freqs     = rope_freqs(head_dim, theta);
        sd::Tensor<float> cos({(int64_t)half, 1, (int64_t)positions.size(), 1});
        sd::Tensor<float> sin({(int64_t)half, 1, (int64_t)positions.size(), 1});
        for (size_t t = 0; t < positions.size(); ++t) {
            for (int j = 0; j < half; ++j) {
                float ang                    = use_pos[t] ? rope_angle(j, head_dim, freqs, positions[t].first, positions[t].second) : 0.f;
                cos[((int64_t)t * half) + j] = std::cos(ang);
                sin[((int64_t)t * half) + j] = std::sin(ang);
            }
        }
        return {std::move(cos), std::move(sin)};
    }

    // Core rope: S leading tokens with no position (registers, text, palette),
    // then the nc x nc image grid in row-major (y * nc + x) order.
    inline std::pair<sd::Tensor<float>, sd::Tensor<float>> make_core_rope(int head_dim, float theta, int64_t n_leading, int64_t nc) {
        std::vector<std::pair<float, float>> positions;
        std::vector<char> use_pos;
        positions.reserve((size_t)n_leading + (size_t)nc * nc);
        use_pos.reserve((size_t)n_leading + (size_t)nc * nc);
        for (int64_t i = 0; i < n_leading; ++i) {
            positions.emplace_back(0.f, 0.f);
            use_pos.push_back(0);
        }
        for (int64_t y = 0; y < nc; ++y)
            for (int64_t x = 0; x < nc; ++x) {
                positions.emplace_back((float)x, (float)y);
                use_pos.push_back(1);
            }
        return make_rope_cos_sin(head_dim, theta, positions, use_pos);
    }

    // Shifted-window gather order: output slot = win*(w*w) + tok, win = yo*nw+xo,
    // tok = yi*w+xi; source token = ((Y+shift)%n)*n + ((X+shift)%n).
    inline std::vector<int32_t> window_perm(int n, int w, int shift) {
        const int nw = n / w;
        std::vector<int32_t> perm((size_t)n * n);
        for (int yo = 0; yo < nw; ++yo)
            for (int xo = 0; xo < nw; ++xo)
                for (int yi = 0; yi < w; ++yi)
                    for (int xi = 0; xi < w; ++xi) {
                        int Y = yo * w + yi, X = xo * w + xi;
                        int sy             = ((Y + shift) % n + n) % n;
                        int sx             = ((X + shift) % n + n) % n;
                        int slot           = (yo * nw + xo) * (w * w) + (yi * w + xi);
                        perm[(size_t)slot] = sy * n + sx;
                    }
        return perm;
    }

    inline std::vector<int32_t> invert_perm(const std::vector<int32_t>& perm) {
        std::vector<int32_t> inv(perm.size());
        for (size_t i = 0; i < perm.size(); ++i)
            inv[(size_t)perm[i]] = (int32_t)i;
        return inv;
    }

    // window cos/sin for manual rope: [head_dim/2, 1, w*w, nwin], position per
    // (tok,win). The ne3 dim broadcasts over batch while ne2 (= window) stays
    // aligned with the graph's window-fastest group index.
    inline std::pair<sd::Tensor<float>, sd::Tensor<float>> make_window_rope(int n, int w, int shift, int head_dim, float theta) {
        const int nw   = n / w;
        const int half = head_dim / 2;
        const int nwin = nw * nw;
        auto freqs     = rope_freqs(head_dim, theta);
        sd::Tensor<float> cos_out({(int64_t)half, 1, (int64_t)(w * w), (int64_t)nwin});
        sd::Tensor<float> sin_out({(int64_t)half, 1, (int64_t)(w * w), (int64_t)nwin});
        for (int yo = 0; yo < nw; ++yo)
            for (int xo = 0; xo < nw; ++xo) {
                int win = yo * nw + xo;
                for (int yi = 0; yi < w; ++yi)
                    for (int xi = 0; xi < w; ++xi) {
                        int tok  = yi * w + xi;
                        float sx = float(((xo * w + xi + shift) % n + n) % n);
                        float sy = float(((yo * w + yi + shift) % n + n) % n);
                        for (int j = 0; j < half; ++j) {
                            float ang    = rope_angle(j, head_dim, freqs, sx, sy);
                            size_t idx   = ((size_t)win * (w * w) + tok) * half + j;
                            cos_out[idx] = std::cos(ang);
                            sin_out[idx] = std::sin(ang);
                        }
                    }
            }
        return {std::move(cos_out), std::move(sin_out)};
    }

    // Gather indices for ggml_get_rows: [tokens, batch], same permutation per
    // batch (ggml indexes the source batch dim with the index tensor's ne1).
    inline sd::Tensor<int32_t> make_index_tensor(const std::vector<int32_t>& perm, int64_t batch) {
        sd::Tensor<int32_t> out({(int64_t)perm.size(), batch});
        for (int64_t b = 0; b < batch; ++b)
            std::copy(perm.begin(), perm.end(), out.data() + b * (int64_t)perm.size());
        return out;
    }

    // cat([sin(a), cos(a)]) with a = t * 1000 * exp(-log(10000) * j / half),
    // timestep embedding -> [dim, 1, batch]
    inline sd::Tensor<float> make_timestep_embedding(const std::vector<float>& t, int64_t dim) {
        const int64_t half  = dim / 2;
        const int64_t batch = (int64_t)t.size();
        sd::Tensor<float> out({dim, 1, batch});
        for (int64_t b = 0; b < batch; ++b) {
            for (int64_t j = 0; j < half; ++j) {
                const float a             = t[(size_t)b] * 1000.f * std::exp(-std::log(10000.0f) * (float)j / (float)half);
                out[(b * dim) + j]        = std::sin(a);
                out[(b * dim) + half + j] = std::cos(a);
            }
        }
        return out;
    }

    // Additive key-padding mask for ggml_ext_attention_ext's manual path: the
    // mask is added to [L_k, L_q, n_head * batch], so it is [L_k, 1, n_head * batch, 1].
    inline sd::Tensor<float> make_key_mask(const std::vector<float>& valid, int64_t n_head, int64_t batch) {
        const int64_t L_k = (int64_t)valid.size();
        sd::Tensor<float> mask({L_k, 1, n_head * batch, 1});
        for (int64_t g = 0; g < n_head * batch; ++g) {
            const int64_t b  = g % batch;
            const float* row = valid.data();
            for (int64_t k = 0; k < L_k; ++k)
                mask[(g * L_k) + k] = row[b * L_k + k] > 0.f ? 0.f : -INFINITY;
        }
        return mask;
    }

    // 2x2 merge gather: out token = block*4 + (yi*2+xi), block = yo*(n/2)+xo,
    // source token = (2*yo+yi)*n + (2*xo+xi).
    inline std::vector<int32_t> merge_perm(int n) {
        const int h = n / 2;
        std::vector<int32_t> perm((size_t)n * n);
        for (int yo = 0; yo < h; ++yo)
            for (int xo = 0; xo < h; ++xo)
                for (int yi = 0; yi < 2; ++yi)
                    for (int xi = 0; xi < 2; ++xi) {
                        int slot           = ((yo * h + xo) * 4) + (yi * 2 + xi);
                        perm[(size_t)slot] = (2 * yo + yi) * n + (2 * xo + xi);
                    }
        return perm;
    }

    // ---- building blocks ----

    // Rotate-half rope on q/k [head_dim, n_head, L, groups] with cos/sin
    // [head_dim/2, 1, L, 1] (broadcast over heads and groups).
    inline ggml_tensor* rope_half(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* cos, ggml_tensor* sin) {
        auto g           = ctx->ggml_ctx;
        const int64_t hd = x->ne[0], H = x->ne[1], L = x->ne[2], NB = x->ne[3];
        auto x0 = ggml_view_4d(g, x, hd / 2, H, L, NB, x->nb[1], x->nb[2], x->nb[3], 0);
        auto x1 = ggml_view_4d(g, x, hd / 2, H, L, NB, x->nb[1], x->nb[2], x->nb[3], (size_t)(hd / 2) * x->nb[0]);
        x0      = ggml_cont(g, x0);
        x1      = ggml_cont(g, x1);
        auto o0 = ggml_sub(g, ggml_mul(g, x0, cos), ggml_mul(g, x1, sin));
        auto o1 = ggml_add(g, ggml_mul(g, x0, sin), ggml_mul(g, x1, cos));
        return ggml_concat(g, o0, o1, 0);  // [head_dim, n_head, L, groups]
    }

    // Window permutations and rope tables for one level, bound as graph inputs.
    struct RDWindowCache {
        ggml_tensor* perm_even = nullptr;
        ggml_tensor* inv_even  = nullptr;
        ggml_tensor* cos_even  = nullptr;
        ggml_tensor* sin_even  = nullptr;
        ggml_tensor* perm_odd  = nullptr;
        ggml_tensor* inv_odd   = nullptr;
        ggml_tensor* cos_odd   = nullptr;
        ggml_tensor* sin_odd   = nullptr;
    };

    struct RDAttention : public GGMLBlock {
        int64_t d, head_dim, n_head;
        RDAttention(int64_t d, int64_t head_dim)
            : d(d), head_dim(head_dim), n_head(d / head_dim) {
            blocks["qkv"] = std::make_shared<Linear>(d, 3 * d, false);
            blocks["out"] = std::make_shared<Linear>(d, d, false);
            blocks["qn"]  = std::make_shared<RDRMSNorm>(head_dim);
            blocks["kn"]  = std::make_shared<RDRMSNorm>(head_dim);
        }

        // Returns q,k,v each [head_dim, n_head, L, B] with qn/kn applied to q,k.
        std::array<ggml_tensor*, 3> qkv_heads(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto qkv_p = std::dynamic_pointer_cast<Linear>(blocks["qkv"]);
            auto qn    = std::dynamic_pointer_cast<RDRMSNorm>(blocks["qn"]);
            auto kn    = std::dynamic_pointer_cast<RDRMSNorm>(blocks["kn"]);
            auto g     = ctx->ggml_ctx;
            auto qkv   = qkv_p->forward(ctx, x);  // [3d, L, B]
            int64_t L = qkv->ne[1], B = qkv->ne[2];
            auto slice = [&](int i) {
                auto t = ggml_view_3d(g, qkv, d, L, B, qkv->nb[1], qkv->nb[2], (size_t)i * d * qkv->nb[0]);
                t      = ggml_cont(g, t);
                return ggml_reshape_4d(g, t, head_dim, n_head, L, B);
            };
            auto q = qn->forward(ctx, slice(0));
            auto k = kn->forward(ctx, slice(1));
            auto v = slice(2);
            return {q, k, v};
        }

        ggml_tensor* project(GGMLRunnerContext* ctx, ggml_tensor* o) {
            return std::dynamic_pointer_cast<Linear>(blocks["out"])->forward(ctx, o);
        }
    };

    struct RDSwiGLU : public GGMLBlock {
        int64_t d, h;
        bool conv;
        RDSwiGLU(int64_t d, float ratio, bool conv)
            : d(d), h((int64_t)(d * ratio)), conv(conv) {
            blocks["w1"] = std::make_shared<Linear>(d, 2 * h, false);
            blocks["w2"] = std::make_shared<Linear>(h, d, false);
            if (conv)
                blocks["conv"] = std::make_shared<Conv2d_grouped>(h, h, (int)h, std::pair<int, int>{3, 3},
                                                                  std::pair<int, int>{1, 1}, std::pair<int, int>{1, 1});
        }
        // x: [d, n*n, B]; hw = n (square grid) when conv is used.
        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, int n) {
            auto g    = ctx->ggml_ctx;
            auto w1   = std::dynamic_pointer_cast<Linear>(blocks["w1"]);
            auto w2   = std::dynamic_pointer_cast<Linear>(blocks["w2"]);
            auto ag   = w1->forward(ctx, x);  // [2h, N, B]
            int64_t N = ag->ne[1], B = ag->ne[2];
            auto a    = ggml_cont(g, ggml_view_3d(g, ag, h, N, B, ag->nb[1], ag->nb[2], 0));
            auto gate = ggml_cont(g, ggml_view_3d(g, ag, h, N, B, ag->nb[1], ag->nb[2], (size_t)h * ag->nb[0]));
            if (conv) {
                auto conv_b = std::dynamic_pointer_cast<Conv2d_grouped>(blocks["conv"]);
                // a: [h, n*n, B] -> grid [n(x), n(y), h, B]
                auto grid = ggml_reshape_4d(g, a, h, n, n, B);                // [h, x, y, B]
                grid      = ggml_cont(g, ggml_permute(g, grid, 2, 0, 1, 3));  // [x, y, h, B]
                grid      = conv_b->forward(ctx, grid);                       // [x, y, h, B]
                grid      = ggml_cont(g, ggml_permute(g, grid, 1, 2, 0, 3));  // [h, x, y, B]
                a         = ggml_reshape_3d(g, grid, h, N, B);
            }
            auto act = ggml_mul(g, ggml_silu(g, gate), a);
            return w2->forward(ctx, act);
        }
    };

    // Pre-norm adaLN-single block. mod: [d, 6, B]; table param [d, 6].
    struct RDBlock : public GGMLBlock {
        int64_t d;
        bool conv;
        RDBlock(int64_t d, const RDFlowConfig& cfg, bool conv)
            : d(d), conv(conv) {
            blocks["n1"]   = std::make_shared<RDRMSNorm>(d);
            blocks["n2"]   = std::make_shared<RDRMSNorm>(d);
            blocks["attn"] = std::make_shared<RDAttention>(d, cfg.head_dim);
            blocks["mlp"]  = std::make_shared<RDSwiGLU>(d, cfg.mlp_ratio, conv);
        }
        void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string = "") override {
            params["table"] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, 6);
        }

        std::shared_ptr<RDAttention> attention() {
            return std::dynamic_pointer_cast<RDAttention>(blocks["attn"]);
        }

        // slice modulation component i from [d,6,B] + table -> [d,1,B]
        ggml_tensor* comp(GGMLRunnerContext* ctx, ggml_tensor* mod, int i) {
            auto g     = ctx->ggml_ctx;
            auto table = ggml_reshape_3d(g, params["table"], d, 6, 1);
            auto full  = ggml_add(g, mod, table);  // broadcast over B
            return ggml_view_3d(g, full, d, 1, full->ne[2], full->nb[1], full->nb[2], (size_t)i * full->nb[1]);
        }

        template <typename AttnFn>
        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* mod, AttnFn attn_fn, int n = 0) {
            auto g   = ctx->ggml_ctx;
            auto n1  = std::dynamic_pointer_cast<RDRMSNorm>(blocks["n1"]);
            auto n2  = std::dynamic_pointer_cast<RDRMSNorm>(blocks["n2"]);
            auto mlp = std::dynamic_pointer_cast<RDSwiGLU>(blocks["mlp"]);
            auto sh1 = comp(ctx, mod, 0), sc1 = comp(ctx, mod, 1), g1 = comp(ctx, mod, 2);
            auto sh2 = comp(ctx, mod, 3), sc2 = comp(ctx, mod, 4), g2 = comp(ctx, mod, 5);
            auto h1 = ggml_ext_modulate(ctx, n1->forward(ctx, x), sh1, sc1);
            auto ao = attn_fn(h1);
            x       = ggml_add(g, x, ggml_mul(g, ao, g1));
            auto h2 = ggml_ext_modulate(ctx, n2->forward(ctx, x), sh2, sc2);
            auto mo = mlp->forward(ctx, h2, n);
            x       = ggml_add(g, x, ggml_mul(g, mo, g2));
            return x;
        }
    };

    // A stack of window-attention blocks on an n x n grid (shifted on odd blocks).
    struct RDWindowLevel : public GGMLBlock {
        int64_t d, n, w, head_dim, n_head;
        float theta;
        int depth;
        RDWindowLevel(int64_t d, int64_t n, int depth, const RDFlowConfig& cfg)
            : d(d), n(n), w(cfg.window), head_dim(cfg.head_dim), n_head(d / cfg.head_dim), theta(cfg.rope_theta), depth(depth) {
            for (int i = 0; i < depth; ++i)
                blocks["blocks." + std::to_string(i)] = std::make_shared<RDBlock>(d, cfg, true);
            blocks["ada"] = std::make_shared<Linear>(cfg.dc, 6 * d);
        }

        // Manual rotate-half rope on q [head_dim, n_head, w*w, nwin*B] with
        // cos/sin [head_dim/2, 1, w*w, nwin].
        ggml_tensor* rope(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* cos, ggml_tensor* sin) {
            return rope_half(ctx, x, cos, sin);
        }

        // x: [d, n*n, B]; c: [dc, 1, B]; window tables precomputed by the runner.
        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* c, const RDWindowCache& cache) {
            auto g    = ctx->ggml_ctx;
            auto ada  = std::dynamic_pointer_cast<Linear>(blocks["ada"]);
            int64_t B = x->ne[2];
            auto mod  = ggml_reshape_3d(g, ada->forward(ctx, ggml_silu(g, c)), d, 6, B);
            int nw    = (int)(n / w);
            int nwin  = nw * nw;
            for (int i = 0; i < depth; ++i) {
                auto blk     = std::dynamic_pointer_cast<RDBlock>(blocks["blocks." + std::to_string(i)]);
                bool odd     = (i % 2) != 0;
                auto perm    = odd ? cache.perm_odd : cache.perm_even;
                auto inv     = odd ? cache.inv_odd : cache.inv_even;
                auto cos     = odd ? cache.cos_odd : cache.cos_even;
                auto sin     = odd ? cache.sin_odd : cache.sin_even;
                auto attn_fn = [&](ggml_tensor* h) {
                    auto attn = blk->attention();
                    // window partition: gather tokens (ne1) by perm -> [d, nwin*w*w, B]
                    auto win = ggml_get_rows(g, h, perm);
                    win      = ggml_reshape_4d(g, win, d, w * w, nwin, B);
                    win      = ggml_reshape_3d(g, win, d, w * w, nwin * B);  // window fast in ne2
                    auto qkv = attn->qkv_heads(ctx, win);                    // each [head_dim, n_head, w*w, nwin*B]
                    auto q   = rope(ctx, qkv[0], cos, sin);
                    auto k   = rope(ctx, qkv[1], cos, sin);
                    auto v   = qkv[2];
                    // attention_ext splits the head axis itself: feed [d, w*w, nwin*B]
                    // in the (head_dim, head, seq, batch) memory order.
                    auto flat = [&](ggml_tensor* t) {
                        if (!ggml_is_contiguous(t)) {
                            t = ggml_cont(g, t);
                        }
                        return ggml_reshape_3d(g, t, d, w * w, nwin * B);
                    };
                    auto o = ggml_ext_attention_ext(ctx, flat(q), flat(k), flat(v), n_head, nullptr, false, SDAttentionType::DEFAULT);
                    o      = attn->project(ctx, o);  // [d, w*w, nwin*B]
                    o      = ggml_reshape_4d(g, o, d, w * w, nwin, B);
                    o      = ggml_reshape_3d(g, o, d, (int64_t)w * w * nwin, B);
                    return ggml_get_rows(g, o, inv);  // scatter back -> [d, n*n, B]
                };
                x = blk->forward(ctx, x, mod, attn_fn, (int)n);
            }
            return x;
        }
    };

    struct RDColourEmbed : public GGMLBlock {
        int64_t freqs_n, hidden;
        RDColourEmbed(const RDFlowConfig& cfg)
            : freqs_n(cfg.colour_freqs), hidden(cfg.colour_hidden) {
            blocks["mlp.0"] = std::make_shared<Linear>(3 + 6 * cfg.colour_freqs, cfg.colour_hidden, true);
            blocks["mlp.2"] = std::make_shared<Linear>(cfg.colour_hidden, cfg.colour_hidden, true);
        }
        // Colour features are cheap and position-free; compute OKLab + Fourier on
        // the host and feed the [3 + 6F, P, B] tensor as `feat`.
        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* feat) {
            auto m0 = std::dynamic_pointer_cast<Linear>(blocks["mlp.0"]);
            auto m2 = std::dynamic_pointer_cast<Linear>(blocks["mlp.2"]);
            return m2->forward(ctx, ggml_silu(ctx->ggml_ctx, m0->forward(ctx, feat)));
        }
    };

    // sRGB [0,255] -> OKLab.
    inline std::array<float, 3> srgb_to_oklab(float r, float g, float b) {
        auto lin = [](float c) {
            c /= 255.0f;
            return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
        };
        float rl = lin(r), gl = lin(g), bl = lin(b);
        float l = std::cbrt(0.4122214708f * rl + 0.5363325363f * gl + 0.0514459929f * bl);
        float m = std::cbrt(0.2119034982f * rl + 0.6806995451f * gl + 0.1073969566f * bl);
        float s = std::cbrt(0.0883024619f * rl + 0.2817188376f * gl + 0.6299787005f * bl);
        return {0.2104542553f * l + 0.7936177850f * m - 0.0040720468f * s,
                1.9779984951f * l - 2.4285922050f * m + 0.4505937099f * s,
                0.0259040371f * l + 0.7827717662f * m - 0.8086757660f * s};
    }

    // Host-side colour feature: cat([lab, sin(lab*freqs), cos(lab*freqs)]) with
    // freqs = 2^arange(F) * pi. pal_rgb is [P, 3, B] (slot, channel, image).
    // -> [3+6F, P, B].
    inline sd::Tensor<float> colour_features(const sd::Tensor<float>& pal_rgb, int freqs_n, int64_t batch) {
        const int64_t P   = pal_rgb.shape()[0];
        const int64_t dim = 3 + 6 * freqs_n;
        std::vector<float> freqs(freqs_n);
        constexpr float kPi = 3.14159265358979323846f;
        for (int i = 0; i < freqs_n; ++i)
            freqs[i] = std::pow(2.0f, (float)i) * kPi;
        sd::Tensor<float> out({dim, P, batch});
        for (int64_t b = 0; b < batch; ++b)
            for (int64_t p = 0; p < P; ++p) {
                float r  = pal_rgb[p + P * (0 + 3 * b)];
                float gg = pal_rgb[p + P * (1 + 3 * b)];
                float bb = pal_rgb[p + P * (2 + 3 * b)];
                auto lab = srgb_to_oklab(r, gg, bb);
                float* o = &out[(b * P + p) * dim];
                o[0]     = lab[0];
                o[1]     = lab[1];
                o[2]     = lab[2];
                for (int c = 0; c < 3; ++c)
                    for (int j = 0; j < freqs_n; ++j) {
                        float a                              = lab[c] * freqs[j];
                        o[3 + c * freqs_n + j]               = std::sin(a);
                        o[3 + 3 * freqs_n + c * freqs_n + j] = std::cos(a);
                    }
            }
        return out;
    }

    // Graph inputs for one drawing-model forward.
    struct RDFlowModelInputs {
        ggml_tensor* x_img         = nullptr;  // [size, size, 4, B] noisy pixels
        ggml_tensor* sc_img        = nullptr;  // [size, size, 4, B] self-conditioning guess
        ggml_tensor* temb          = nullptr;  // [256, 1, B] timestep embedding (host)
        ggml_tensor* style_ids     = nullptr;  // [B, 1] i32
        ggml_tensor* source_ids    = nullptr;  // [B, 1] i32
        ggml_tensor* bg_ids        = nullptr;  // [B, 1] i32
        ggml_tensor* attr_ids[4]   = {};
        ggml_tensor* text          = nullptr;  // [text_dim, L, B] raw prompt features
        ggml_tensor* text_mask     = nullptr;  // [1 + L, B] row 0 is the null-text row
        ggml_tensor* text_count    = nullptr;  // [1, 1, B] number of valid text rows
        ggml_tensor* pal_feat      = nullptr;  // [3 + 6*colour_freqs, P, B] host OKLab + Fourier
        ggml_tensor* pal_ramp      = nullptr;  // [P, B] i32
        ggml_tensor* pal_level     = nullptr;  // [P, B]
        ggml_tensor* pal_valid     = nullptr;  // [P, B] 0/1 (pointer head: -inf on invalid slots)
        ggml_tensor* txt_key_mask  = nullptr;  // [1 + L, 1, n_head * B, 1] additive
        ggml_tensor* text_kept     = nullptr;  // [1, 1, B] 0 when the whole text row is dropped
        ggml_tensor* core_key_mask = nullptr;  // [S + nc*nc, 1, n_head * B, 1] additive
        ggml_tensor* core_cos      = nullptr;  // [head_dim/2, 1, S + nc*nc, 1]
        ggml_tensor* core_sin      = nullptr;
        ggml_tensor* merge64       = nullptr;  // [size*size, B] i32 gather order
        ggml_tensor* merge32       = nullptr;
        ggml_tensor* split64       = nullptr;  // inverse of merge64
        ggml_tensor* split32       = nullptr;
        int64_t B                  = 1;
        int64_t n_text             = 0;  // L, excluding the null-text row
        int64_t n_pal              = 0;  // P (0 = no palette tokens in the core)
    };

    struct RDFlowModelOutputs {
        ggml_tensor* x_hat = nullptr;  // [size, size, 4, B] predicted clean image
        ggml_tensor* feats = nullptr;  // [d0, size*size, B] pointer-head pixel features
    };

    // The full hourglass network.
    struct PixelFlowModel : public GGMLBlock {
        RDFlowConfig cfg;
        PixelFlowModel(const RDFlowConfig& cfg)
            : cfg(cfg) {
            blocks["inp"]       = std::make_shared<Linear>(CHANNELS * (cfg.self_cond ? 2 : 1), cfg.d0);
            blocks["t_mlp.0"]   = std::make_shared<Linear>(256, cfg.dc);
            blocks["t_mlp.2"]   = std::make_shared<Linear>(cfg.dc, cfg.dc);
            blocks["style"]     = std::make_shared<Embedding>(cfg.n_styles, cfg.dc);
            blocks["source"]    = std::make_shared<Embedding>(cfg.n_sources, cfg.dc);
            blocks["text_pool"] = std::make_shared<Linear>(cfg.text_dim, cfg.dc);
            blocks["text_proj"] = std::make_shared<Linear>(cfg.text_dim, cfg.dc);
            if (cfg.attrs)
                for (int j = 0; j < 4; ++j)
                    blocks["attr_emb." + std::to_string(j)] = std::make_shared<Embedding>(ATTR_VOCAB[j], cfg.dc);
            if (cfg.bg_mode)
                blocks["bg_emb"] = std::make_shared<Embedding>(3, cfg.dc);
            for (int i = 0; i < cfg.text_adapter; ++i)
                blocks["adapter." + std::to_string(i)] = std::make_shared<RDBlock>(cfg.dc, cfg, false);
            blocks["down0"]  = std::make_shared<RDWindowLevel>(cfg.d0, cfg.n0(), (int)cfg.depth0, cfg);
            blocks["merge0"] = std::make_shared<Linear>(4 * cfg.d0, cfg.d1);
            blocks["down1"]  = std::make_shared<RDWindowLevel>(cfg.d1, cfg.n1(), (int)cfg.depth1, cfg);
            blocks["merge1"] = std::make_shared<Linear>(4 * cfg.d1, cfg.dc);
            for (int i = 0; i < cfg.depth_core; ++i)
                blocks["core." + std::to_string(i)] = std::make_shared<RDBlock>(cfg.dc, cfg, false);
            blocks["core_ada"] = std::make_shared<Linear>(cfg.dc, 6 * cfg.dc);
            blocks["split1"]   = std::make_shared<Linear>(cfg.dc, 4 * cfg.d1);
            blocks["skip1"]    = std::make_shared<Linear>(2 * cfg.d1, cfg.d1);
            blocks["up1"]      = std::make_shared<RDWindowLevel>(cfg.d1, cfg.n1(), (int)cfg.depth1, cfg);
            blocks["split0"]   = std::make_shared<Linear>(cfg.d1, 4 * cfg.d0);
            blocks["skip0"]    = std::make_shared<Linear>(2 * cfg.d0, cfg.d0);
            blocks["up0"]      = std::make_shared<RDWindowLevel>(cfg.d0, cfg.n0(), (int)cfg.depth0, cfg);
            blocks["out_norm"] = std::make_shared<RDRMSNorm>(cfg.d0);
            blocks["x_head"]   = std::make_shared<Linear>(cfg.d0, CHANNELS);
            blocks["colour"]   = std::make_shared<RDColourEmbed>(cfg);
            if (cfg.palette_tokens) {
                blocks["ramp_emb"]   = std::make_shared<Embedding>(N_RAMPS, cfg.colour_hidden);
                blocks["level_proj"] = std::make_shared<Linear>(1, cfg.colour_hidden);
                blocks["pal_tok"]    = std::make_shared<Linear>(cfg.colour_hidden, cfg.dc);
            }
            blocks["q"]           = std::make_shared<Linear>(cfg.d0, cfg.dk);
            blocks["k.0"]         = std::make_shared<Linear>(cfg.colour_hidden, cfg.dk);
            blocks["k.2"]         = std::make_shared<Linear>(cfg.dk, cfg.dk);
            blocks["transparent"] = std::make_shared<Linear>(cfg.d0, 1);
        }

        void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string = "") override {
            params["null_text"] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.text_dim, 1);
            params["registers"] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.dc, cfg.n_registers);
            params["modality"]  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.dc, cfg.palette_tokens ? 4 : 3);
        }

        Linear* lin(const std::string& name) { return std::dynamic_pointer_cast<Linear>(blocks[name]).get(); }

        // modality[i]: [dc] view.
        ggml_tensor* modality(GGMLRunnerContext* ctx, int i) {
            auto g = ctx->ggml_ctx;
            return ggml_view_1d(g, params["modality"], cfg.dc, (size_t)i * params["modality"]->nb[1]);
        }

        // [D, n*n, B] -> [4D, (n/2)^2, B]; patch pair (yi,xi) is the channel
        // block order (yi * 2 + xi).
        ggml_tensor* merge_tokens(GGMLRunnerContext* ctx, ggml_tensor* h, int64_t n, int64_t d, ggml_tensor* perm) {
            auto g        = ctx->ggml_ctx;
            auto gathered = ggml_get_rows(g, h, perm);  // [d, n*n, B] in slot order
            return ggml_reshape_3d(g, gathered, 4 * d, (n / 2) * (n / 2), h->ne[2]);
        }

        // Inverse of merge_tokens: [4D, (n/2)^2, B] -> [D, n*n, B].
        ggml_tensor* split_tokens(GGMLRunnerContext* ctx, ggml_tensor* x, int64_t n, int64_t d, ggml_tensor* inv) {
            auto g          = ctx->ggml_ctx;
            const int64_t B = x->ne[2];
            // The merged channel axis is (pair * d + channel) and the token axis is
            // (block * 4 + pair), so a plain reshape already gives token = block*4+pair.
            auto t = ggml_reshape_3d(g, x, d, 4 * ((n / 2) * (n / 2)), B);  // token = block*4 + pair
            return ggml_get_rows(g, t, inv);                                // [d, n*n, B]
        }

        ggml_tensor* image_from_tokens(GGMLRunnerContext* ctx, ggml_tensor* tok) {
            auto g          = ctx->ggml_ctx;
            const int64_t B = tok->ne[2];
            auto grid       = ggml_reshape_4d(g, tok, CHANNELS, cfg.size, cfg.size, B);  // [4, x, y, B]
            return ggml_cont(g, ggml_permute(g, grid, 2, 0, 1, 3));                      // [x, y, 4, B]
        }

        // Joint (unwindowed) attention over [dc, L, B] tokens, with 2-D rope when
        // cos/sin are given and an additive key-padding mask.
        ggml_tensor* attn_joint(GGMLRunnerContext* ctx, RDBlock* blk, ggml_tensor* h, ggml_tensor* cos, ggml_tensor* sin, ggml_tensor* key_mask) {
            auto g           = ctx->ggml_ctx;
            auto attn        = blk->attention();
            const int64_t B  = h->ne[2];
            const int64_t L  = h->ne[1];
            const int64_t nh = cfg.dc / cfg.head_dim;
            auto qkv         = attn->qkv_heads(ctx, h);  // [head_dim, nh, L, B]
            auto q           = cos ? rope_half(ctx, qkv[0], cos, sin) : qkv[0];
            auto k           = cos ? rope_half(ctx, qkv[1], cos, sin) : qkv[1];
            // attention_ext wants [d_model, seq, batch]; the (head_dim, head, seq,
            // batch) order qkv_heads returns is already what it reshapes to.
            auto flat = [&](ggml_tensor* t) {
                if (!ggml_is_contiguous(t)) {
                    t = ggml_cont(g, t);
                }
                return ggml_reshape_3d(g, t, cfg.dc, L, B);
            };
            auto o = ggml_ext_attention_ext(ctx, flat(q), flat(k), flat(qkv[2]), nh, key_mask, false, SDAttentionType::DEFAULT);
            return attn->project(ctx, o);  // [dc, L, B]
        }

        RDFlowModelOutputs forward(GGMLRunnerContext* ctx,
                                   const RDFlowModelInputs& in,
                                   const RDWindowCache& cache64,
                                   const RDWindowCache& cache32,
                                   bool want_features) {
            auto g           = ctx->ggml_ctx;
            const int64_t B  = in.B;
            const int64_t N  = cfg.size * cfg.size;
            const int64_t nc = cfg.nc();
            RDFlowModelOutputs out;

            // 1. conditioning vector c = t_mlp(temb) + style + source + text_pool
            //    + attrs + bg                                    [dc, 1, B]
            auto c             = lin("t_mlp.2")->forward(ctx, ggml_silu(g, lin("t_mlp.0")->forward(ctx, in.temb)));
            auto add_embedding = [&](ggml_tensor* ids, const std::string& name) {
                auto emb = std::dynamic_pointer_cast<Embedding>(blocks[name])->forward(ctx, ids);  // [dc, B, 1]
                c        = ggml_add(g, c, ggml_reshape_3d(g, emb, cfg.dc, 1, B));
            };
            add_embedding(in.style_ids, "style");
            add_embedding(in.source_ids, "source");

            auto null_row = ggml_reshape_3d(g, params["null_text"], cfg.text_dim, 1, 1);
            null_row      = ggml_repeat(g, null_row, ggml_new_tensor_3d(g, GGML_TYPE_F32, cfg.text_dim, 1, B));
            // A sample whose text is entirely dropped feeds all-zero text features
            // (only the null-text row survives), which also zeroes text_proj.
            auto text_raw = in.text;
            if (in.text_kept != nullptr) {
                text_raw = ggml_mul(g, in.text, ggml_repeat(g, in.text_kept, in.text));
            }
            auto text_all = ggml_concat(g, null_row, text_raw, 1);  // [text_dim, 1 + L, B]
            {
                auto mask     = ggml_reshape_3d(g, in.text_mask, 1, 1 + in.n_text, B);
                auto weighted = ggml_mul(g, text_all, mask);
                auto summed   = ggml_sum_rows(g, ggml_cont(g, ggml_permute(g, weighted, 1, 0, 2, 3)));          // [1, text_dim, B]
                auto pooled   = ggml_cont(g, ggml_permute(g, ggml_div(g, summed, in.text_count), 1, 0, 2, 3));  // [text_dim, 1, B]
                c             = ggml_add(g, c, lin("text_pool")->forward(ctx, pooled));
            }
            for (int j = 0; j < 4; ++j)
                if (in.attr_ids[j] != nullptr)
                    add_embedding(in.attr_ids[j], "attr_emb." + std::to_string(j));
            if (in.bg_ids != nullptr)
                add_embedding(in.bg_ids, "bg_emb");

            // 2. input tokens: cat([x_t, self_cond]) -> [8, N, B]
            auto to_tokens = [&](ggml_tensor* img) {
                // ggml_permute here maps source axis k to destination axis p[k].
                auto t = ggml_cont(g, ggml_permute(g, img, 1, 2, 0, 3));  // [4, x, y, B]
                return ggml_reshape_3d(g, t, CHANNELS, N, B);
            };
            auto xin = to_tokens(in.x_img);
            if (cfg.self_cond) {
                ggml_tensor* sc = nullptr;
                if (in.sc_img != nullptr) {
                    sc = to_tokens(in.sc_img);
                } else {
                    sc = ggml_ext_zeros(ctx, CHANNELS, N, B, 1);
                }
                xin = ggml_concat(g, xin, sc, 0);
            }

            // 3. down levels
            auto in0 = lin("inp")->forward(ctx, xin);
            auto h0  = std::dynamic_pointer_cast<RDWindowLevel>(blocks["down0"])->forward(ctx, in0, c, cache64);  // [d0, N, B]
            auto m0  = lin("merge0")->forward(ctx, merge_tokens(ctx, h0, cfg.size, cfg.d0, in.merge64));
            auto h1  = std::dynamic_pointer_cast<RDWindowLevel>(blocks["down1"])->forward(ctx, m0, c, cache32);  // [d1, nc*4, B]

            // 4. text adapter: ctx includes the null-text row; zero modulation, per-block table only
            auto ctx_tok = lin("text_proj")->forward(ctx, text_all);  // [dc, 1 + L, B]
            for (int i = 0; i < cfg.text_adapter; ++i) {
                auto blk  = std::dynamic_pointer_cast<RDBlock>(blocks["adapter." + std::to_string(i)]);
                auto zmod = ggml_ext_zeros(ctx, cfg.dc, 6, B, 1);
                ctx_tok   = blk->forward(ctx, ctx_tok, zmod, [&](ggml_tensor* h) { return attn_joint(ctx, blk.get(), h, nullptr, nullptr, in.txt_key_mask); }, 0);
            }

            // 5. core: [registers; text; palette; image] with rope on the image only
            auto mc  = lin("merge1")->forward(ctx, merge_tokens(ctx, h1, cfg.n1(), cfg.d1, in.merge32));  // [dc, nc*nc, B]
            auto tok = ggml_add(g, ggml_repeat(g, ggml_reshape_3d(g, params["registers"], cfg.dc, cfg.n_registers, 1), ggml_new_tensor_3d(g, GGML_TYPE_F32, cfg.dc, cfg.n_registers, B)),
                                modality(ctx, 0));
            tok      = ggml_concat(g, tok, ggml_add(g, ctx_tok, modality(ctx, 1)), 1);
            if (in.n_pal > 0) {
                auto e  = std::dynamic_pointer_cast<RDColourEmbed>(blocks["colour"])->forward(ctx, in.pal_feat);  // [hidden, P, B]
                e       = ggml_add(g, e, std::dynamic_pointer_cast<Embedding>(blocks["ramp_emb"])->forward(ctx, in.pal_ramp));
                e       = ggml_add(g, e, lin("level_proj")->forward(ctx, ggml_reshape_3d(g, in.pal_level, 1, in.n_pal, B)));
                auto pt = lin("pal_tok")->forward(ctx, e);
                tok     = ggml_concat(g, tok, ggml_add(g, pt, modality(ctx, 3)), 1);
            }
            tok = ggml_concat(g, tok, ggml_add(g, mc, modality(ctx, 2)), 1);
            // core_ada is shared by every core block and c does not change inside the
            // loop, so project the conditioning once; each block still adds its own
            // modulation table on top of the shared result.
            auto core_mod = ggml_reshape_3d(g, lin("core_ada")->forward(ctx, ggml_silu(g, c)), cfg.dc, 6, B);
            for (int i = 0; i < cfg.depth_core; ++i) {
                auto blk = std::dynamic_pointer_cast<RDBlock>(blocks["core." + std::to_string(i)]);
                tok      = blk->forward(ctx, tok, core_mod, [&](ggml_tensor* h) { return attn_joint(ctx, blk.get(), h, in.core_cos, in.core_sin, in.core_key_mask); }, 0);
            }
            const int64_t S = cfg.n_registers + 1 + in.n_text + in.n_pal;
            GGML_ASSERT(tok->ne[1] == S + nc * nc);
            auto hc = ggml_ext_slice(ctx, tok, 1, S, S + nc * nc);

            // 6. up levels with skips
            auto sp1 = lin("split1")->forward(ctx, hc);
            auto s1  = split_tokens(ctx, sp1, cfg.n1(), cfg.d1, in.split32);
            auto sk1 = lin("skip1")->forward(ctx, ggml_concat(g, s1, h1, 0));
            auto u1  = std::dynamic_pointer_cast<RDWindowLevel>(blocks["up1"])->forward(ctx, sk1, c, cache32);
            auto sp0 = lin("split0")->forward(ctx, u1);
            auto s0  = split_tokens(ctx, sp0, cfg.size, cfg.d0, in.split64);
            auto sk0 = lin("skip0")->forward(ctx, ggml_concat(g, s0, h0, 0));
            auto up0 = std::dynamic_pointer_cast<RDWindowLevel>(blocks["up0"])->forward(ctx, sk0, c, cache64);
            auto u0  = std::dynamic_pointer_cast<RDRMSNorm>(blocks["out_norm"])->forward(ctx, up0);

            // 7. heads
            auto xh   = lin("x_head")->forward(ctx, u0);
            out.x_hat = image_from_tokens(ctx, xh);
            if (want_features)
                out.feats = u0;
            return out;
        }

        // Pointer logits [1 + P, size*size, B]; channel 0 is transparent,
        // 1 + s is palette slot s (invalid slots are -inf).
        ggml_tensor* pointer_logits(GGMLRunnerContext* ctx,
                                    ggml_tensor* feats,
                                    const RDFlowModelInputs& in) {
            auto g      = ctx->ggml_ctx;
            auto e      = std::dynamic_pointer_cast<RDColourEmbed>(blocks["colour"])->forward(ctx, in.pal_feat);
            e           = ggml_add(g, e, std::dynamic_pointer_cast<Embedding>(blocks["ramp_emb"])->forward(ctx, in.pal_ramp));
            e           = ggml_add(g, e, lin("level_proj")->forward(ctx, ggml_reshape_3d(g, in.pal_level, 1, in.n_pal, in.B)));
            auto keys   = lin("k.2")->forward(ctx, ggml_silu(g, lin("k.0")->forward(ctx, e)));  // [dk, P, B]
            auto q      = lin("q")->forward(ctx, feats);                                        // [dk, N, B]
            auto logits = ggml_mul_mat(g, keys, q);                                             // [P, N, B]
            logits      = ggml_scale_inplace(g, logits, 1.0f / std::sqrt((float)cfg.dk));
            // per-slot bias: logits is [P, N, B], so the -inf mask broadcasts as [P, 1, B]
            logits           = ggml_add(g, logits, ggml_reshape_3d(g, in.pal_valid, in.n_pal, 1, in.B));
            auto transparent = lin("transparent")->forward(ctx, feats);  // [1, N, B]
            return ggml_concat(g, transparent, logits, 0);
        }
    };

    struct RDFlowRunner : public DiffusionModelRunner {
        // One drawing-model request. Tensor shapes are sd::Tensor (host) shapes.
        struct Palette {
            const sd::Tensor<float>* rgb    = nullptr;  // [P, 3, B] sRGB 0..255
            const sd::Tensor<int32_t>* ramp = nullptr;  // [P, B]
            const sd::Tensor<float>* level  = nullptr;  // [P, B]
            const sd::Tensor<float>* valid  = nullptr;  // [P, B] 0/1
            int64_t P                       = 0;
        };

        struct Request {
            const sd::Tensor<float>* x = nullptr;          // [size, size, 4, B]
            std::vector<float> t;                          // per image, 0 = noise, 1 = data
            const sd::Tensor<float>* text      = nullptr;  // [text_dim, L]
            const sd::Tensor<float>* text_mask = nullptr;  // [L, B] 0/1 (an all-zero row = no text)
            const sd::Tensor<float>* self_cond = nullptr;  // [size, size, 4, B] or null
            Palette pal;
            int bg_mode        = 2;  // 1 opaque, 2 transparent
            int style          = 0;
            int source         = 6;
            int attrs[4]       = {0, 0, 0, 0};
            bool want_features = false;
        };

        struct Prediction {
            sd::Tensor<float> x_hat;  // [size, size, 4, B]
            sd::Tensor<float> feats;  // [d0, size*size, B]
        };

        sd::PECache pe_cache_;
        RDFlowConfig config;
        PixelFlowModel model;

    private:
        std::map<std::string, sd::Tensor<int32_t>> index_cache_;

        const sd::Tensor<int32_t>& cached_index(const std::string& key,
                                                const std::vector<int32_t>& perm,
                                                int64_t batch) {
            auto it = index_cache_.find(key);
            if (it == index_cache_.end()) {
                it = index_cache_.emplace(key, make_index_tensor(perm, batch)).first;
            }
            return it->second;
        }

        const sd::Tensor<float>& cached_table(const std::string& name,
                                              const std::function<sd::Tensor<float>()>& build,
                                              int64_t a = 0,
                                              int64_t b = 0) {
            sd::PECacheKey key(name);
            key.add(a).add(b);
            return pe_cache_.get_or_create(key, build);
        }

        // Window partitions and rope tables for one level (n = grid side).
        RDWindowCache window_tables(int64_t n, int64_t batch) {
            const int w     = (int)config.window;
            const int shift = w / 2;
            RDWindowCache cache;
            cache.perm_even = make_input(cached_index("perm." + std::to_string(n) + ".0." + std::to_string(batch),
                                                      window_perm((int)n, w, 0), batch));
            cache.inv_even  = make_input(cached_index("inv." + std::to_string(n) + ".0." + std::to_string(batch),
                                                      invert_perm(window_perm((int)n, w, 0)), batch));
            cache.perm_odd  = make_input(cached_index("perm." + std::to_string(n) + "." + std::to_string(shift) + "." +
                                                          std::to_string(batch),
                                                      window_perm((int)n, w, shift), batch));
            cache.inv_odd   = make_input(cached_index("inv." + std::to_string(n) + "." + std::to_string(shift) + "." +
                                                          std::to_string(batch),
                                                      invert_perm(window_perm((int)n, w, shift)), batch));
            cache.cos_even  = make_input(cached_table("win_cos." + std::to_string(n) + ".0", [&]() { return make_window_rope((int)n, w, 0, (int)config.head_dim, config.rope_theta).first; }, n, config.head_dim));
            cache.sin_even  = make_input(cached_table("win_sin." + std::to_string(n) + ".0", [&]() { return make_window_rope((int)n, w, 0, (int)config.head_dim, config.rope_theta).second; }, n, config.head_dim));
            cache.cos_odd   = make_input(cached_table("win_cos." + std::to_string(n) + "." + std::to_string(shift), [&]() { return make_window_rope((int)n, w, shift, (int)config.head_dim, config.rope_theta).first; }, n, config.head_dim));
            cache.sin_odd   = make_input(cached_table("win_sin." + std::to_string(n) + "." + std::to_string(shift), [&]() { return make_window_rope((int)n, w, shift, (int)config.head_dim, config.rope_theta).second; }, n, config.head_dim));
            return cache;
        }

        std::pair<const sd::Tensor<float>*, const sd::Tensor<float>*> core_rope(int64_t leading) {
            const auto& cos = cached_table("core_cos", [this, leading]() { return make_core_rope((int)config.head_dim, config.rope_theta, leading, config.nc()).first; }, leading, config.head_dim);
            const auto& sin = cached_table("core_sin", [this, leading]() { return make_core_rope((int)config.head_dim, config.rope_theta, leading, config.nc()).second; }, leading, config.head_dim);
            return {&cos, &sin};
        }

        // Host-side gather/scatter orders for the 2x2 merge and split.
        struct HourglassTables {
            ggml_tensor* merge64 = nullptr;
            ggml_tensor* merge32 = nullptr;
            ggml_tensor* split64 = nullptr;
            ggml_tensor* split32 = nullptr;
        };

        HourglassTables hourglass_tables(int64_t batch) {
            HourglassTables tables;
            tables.merge64 = make_input(cached_index("merge." + std::to_string(config.size) + "." + std::to_string(batch),
                                                     merge_perm((int)config.size), batch));
            tables.merge32 = make_input(cached_index("merge." + std::to_string(config.n1()) + "." + std::to_string(batch),
                                                     merge_perm((int)config.n1()), batch));
            tables.split64 = make_input(cached_index("split." + std::to_string(config.size) + "." + std::to_string(batch),
                                                     invert_perm(merge_perm((int)config.size)), batch));
            tables.split32 = make_input(cached_index("split." + std::to_string(config.n1()) + "." + std::to_string(batch),
                                                     invert_perm(merge_perm((int)config.n1())), batch));
            return tables;
        }

        // One int per image, as ggml_get_rows expects [n_token, 1].
        sd::Tensor<int32_t> id_tensor(int64_t batch, int32_t value) {
            sd::Tensor<int32_t> ids({batch, 1});
            std::fill(ids.data(), ids.data() + ids.numel(), value);
            return ids;
        }

        // [text_dim, L] -> [text_dim, L, B] (the same prompt for every image).
        // A per-image text tensor ([text_dim, L, B], what the conditioner emits
        // for a CFG batch) is passed through unchanged.
        sd::Tensor<float> repeat_text(const sd::Tensor<float>& text, int64_t batch) {
            if (batch == 1 || (text.dim() >= 3 && text.shape()[2] == batch))
                return text;
            const int64_t per = text.numel();
            sd::Tensor<float> out({text.shape()[0], text.shape()[1], batch});
            for (int64_t b = 0; b < batch; ++b)
                std::copy(text.data(), text.data() + per, out.data() + b * per);
            return out;
        }

        // Build [1 + L, B] (row 0 marks the null-text row, on only when the
        // image has no text at all) and the [1, 1, B] counts.
        void text_pooling_tables(const Request& req, int64_t batch, std::vector<float>& mask_all, std::vector<float>& counts) {
            const int64_t L    = req.text_mask->shape()[0];
            const int64_t rows = L + 1;
            mask_all.assign((size_t)rows * (size_t)batch, 0.f);
            counts.assign((size_t)batch, 0.f);
            for (int64_t b = 0; b < batch; ++b) {
                int64_t valid = 0;
                for (int64_t l = 0; l < L; ++l) {
                    const float on                                       = (*req.text_mask)[b * L + l] > 0.f ? 1.f : 0.f;
                    mask_all[(size_t)(l + 1) + (size_t)rows * (size_t)b] = on;
                    valid += on > 0.f ? 1 : 0;
                }
                mask_all[(size_t)b * rows] = valid == 0 ? 1.f : 0.f;
                counts[(size_t)b]          = std::max<int64_t>(valid, 1);
            }
        }

    public:
        sd::Tensor<float> palette_key_mask(const Palette& pal, int64_t batch) {
            sd::Tensor<float> mask({1, pal.P, batch});
            for (int64_t b = 0; b < batch; ++b)
                for (int64_t p = 0; p < pal.P; ++p)
                    mask[(b * pal.P) + p] = (*pal.valid)[b * pal.P + p] > 0.f ? 0.f : -INFINITY;
            return mask;
        }

    private:
        // Joint key-padding mask for the core: [leading, batch] valid flags over
        // registers, text, palette and image tokens, expanded over heads.
        sd::Tensor<float> core_key_mask(const Request& req,
                                        int64_t batch,
                                        int64_t leading,
                                        const std::vector<float>& mask_all) {
            const int64_t nc   = config.nc();
            const int64_t keys = leading + nc * nc;
            const int64_t rows = 1 + req.text_mask->shape()[0];
            std::vector<float> valid((size_t)keys * (size_t)batch, 1.f);
            for (int64_t b = 0; b < batch; ++b) {
                float* row = valid.data() + (size_t)b * (size_t)keys;
                // registers are always valid; the null_text token is only attended when
                // the whole row was dropped
                for (int64_t l = 0; l < rows; ++l)
                    row[config.n_registers + l] = mask_all[(size_t)b * (size_t)rows + (size_t)l] > 0.f ? 1.f : 0.f;
                for (int64_t p = 0; p < req.pal.P; ++p)
                    row[config.n_registers + rows + p] = (*req.pal.valid)[b * req.pal.P + p] > 0.f ? 1.f : 0.f;
            }
            return make_key_mask(valid, config.dc / config.head_dim, batch);
        }

    public:
        RDFlowRunner(ggml_backend_t backend,
                     const String2TensorStorage& tensor_storage_map      = {},
                     const std::string prefix                            = "",
                     std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
            : DiffusionModelRunner(backend, prefix, weight_manager),
              config(RDFlowConfig::detect_from_weights(tensor_storage_map, prefix)),
              model(config) {
            model.init(params_ctx, tensor_storage_map, prefix);
        }

        std::string get_desc() override { return "RD Flow 64"; }

        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors, const std::string& prefix) override {
            model.get_param_tensors(tensors, prefix);
        }

        int64_t batch_of(const sd::Tensor<float>& x) {
            return x.dim() >= 4 ? x.shape()[3] : 1;
        }

        // Forward pass. Returns the predicted clean image and (optionally) the
        // pointer-head pixel features.
        //
        // The joint key-padding mask varies per image (the unconditional half of a
        // CFG pair masks its text rows away), and ggml can only broadcast an
        // additive mask over the head/batch axis it shares, so a batched request
        // runs one image at a time.
        Prediction predict(const Request& request, int n_threads) {
            const int64_t batch = batch_of(*request.x);
            // Validate the text conditioning once, for both the dedicated sampler
            // and the shared prediction path, before either builds a graph.
            if (request.text == nullptr || request.text_mask == nullptr) {
                throw sd::dgl::Error(SD_STATUS_INVALID_ARGUMENT, "rd-flow-64 needs prompt text and its mask");
            }
            const auto& text = *request.text;
            if ((text.dim() != 2 && text.dim() != 3) || text.shape()[0] != config.text_dim ||
                (text.dim() == 3 && text.shape()[2] != batch)) {
                throw sd::dgl::Error(SD_STATUS_INVALID_ARGUMENT,
                                     "rd-flow-64 text must be [text_dim, tokens] or [text_dim, tokens, batch]");
            }
            const int64_t tokens = text.shape()[1];
            const auto& mask     = *request.text_mask;
            if (mask.dim() < 1 || mask.shape()[0] != tokens || mask.numel() != tokens * std::max<int64_t>(batch, 1)) {
                throw sd::dgl::Error(SD_STATUS_INVALID_ARGUMENT, "rd-flow-64 text mask must cover every prompt token");
            }
            if (batch <= 1) {
                return predict_one(request, n_threads);
            }
            Prediction out;
            for (int64_t b = 0; b < batch; ++b) {
                Sliced sliced;
                build_slice(request, b, sliced);
                auto part = predict_one(sliced.request, n_threads);
                if (b == 0) {
                    out.x_hat = sd::Tensor<float>(std::vector<int64_t>{sliced.x.shape()[0], sliced.x.shape()[1],
                                                                       sliced.x.shape()[2], batch});
                    if (!part.feats.empty()) {
                        out.feats = sd::Tensor<float>(std::vector<int64_t>{part.feats.shape()[0], part.feats.shape()[1], batch});
                    }
                }
                const int64_t per_x = out.x_hat.numel() / batch;
                std::copy(part.x_hat.data(), part.x_hat.data() + per_x, out.x_hat.data() + b * per_x);
                if (!out.feats.empty() && !part.feats.empty()) {
                    const int64_t per_f = out.feats.numel() / batch;
                    std::copy(part.feats.data(), part.feats.data() + per_f, out.feats.data() + b * per_f);
                }
            }
            return out;
        }

    private:
        // Holds the per-image copies a sub-request points at.
        struct Sliced {
            sd::Tensor<float> x, text, text_mask, self_cond, pal_rgb, pal_valid, pal_level;
            sd::Tensor<int32_t> pal_ramp;
            Request request;
        };

        template <typename T>
        static sd::Tensor<T> slice_batch(const sd::Tensor<T>& t, int64_t b) {
            std::vector<int64_t> shape = t.shape();
            int64_t per                = 1;
            for (size_t i = 0; i + 1 < shape.size(); ++i) {
                per *= shape[i];
            }
            shape.back() = 1;
            sd::Tensor<T> out(shape);
            std::copy(t.data() + b * per, t.data() + (b + 1) * per, out.data());
            return out;
        }

        void build_slice(const Request& src, int64_t b, Sliced& s) {
            s.x                 = slice_batch(*src.x, b);
            s.text              = src.text->dim() >= 3 ? slice_batch(*src.text, b) : *src.text;
            s.text_mask         = slice_batch(*src.text_mask, b);
            s.request.x         = &s.x;
            s.request.text      = &s.text;
            s.request.text_mask = &s.text_mask;
            s.request.t         = {src.t[(size_t)b]};
            s.request.style     = src.style;
            s.request.source    = src.source;
            s.request.bg_mode   = src.bg_mode;
            for (int j = 0; j < 4; ++j) {
                s.request.attrs[j] = src.attrs[j];
            }
            s.request.want_features = src.want_features;
            if (src.self_cond != nullptr) {
                s.self_cond         = slice_batch(*src.self_cond, b);
                s.request.self_cond = &s.self_cond;
            }
            if (src.pal.P > 0 && src.pal.rgb != nullptr) {
                s.pal_rgb           = slice_batch(*src.pal.rgb, b);
                s.pal_valid         = slice_batch(*src.pal.valid, b);
                s.pal_level         = slice_batch(*src.pal.level, b);
                s.pal_ramp          = slice_batch(*src.pal.ramp, b);
                s.request.pal.rgb   = &s.pal_rgb;
                s.request.pal.valid = &s.pal_valid;
                s.request.pal.level = &s.pal_level;
                s.request.pal.ramp  = &s.pal_ramp;
                s.request.pal.P     = src.pal.P;
            }
        }

    public:
        Prediction predict_one(const Request& request, int n_threads) {
            GGML_ASSERT(request.x != nullptr);
            GGML_ASSERT(request.text != nullptr);
            GGML_ASSERT(request.text_mask != nullptr);
            const int64_t batch = batch_of(*request.x);
            GGML_ASSERT((int64_t)request.t.size() == batch);
            if (batch != 1) {
                throw std::runtime_error("rd-flow-64 predict_one draws one image per call; batch must be 1");
            }

            auto temb = make_timestep_embedding(request.t, 256);
            auto text = repeat_text(*request.text, batch);
            std::vector<float> mask_all, counts;
            text_pooling_tables(request, batch, mask_all, counts);
            sd::Tensor<float> mask_all_t(std::vector<int64_t>{1 + request.text_mask->shape()[0], batch}, mask_all);
            std::vector<float> kept((size_t)batch);
            const int64_t rows = request.text_mask->shape()[0] + 1;
            for (int64_t b = 0; b < batch; ++b) {
                kept[(size_t)b] = mask_all[(size_t)b * rows] > 0.f ? 0.f : 1.f;  // dropped -> zero text
            }
            sd::Tensor<float> kept_t(std::vector<int64_t>{1, 1, batch}, kept);
            sd::Tensor<float> counts_t(std::vector<int64_t>{1, 1, batch}, counts);
            const bool has_pal = request.pal.P > 0 && request.pal.rgb != nullptr;
            sd::Tensor<float> pal_feat;
            if (has_pal)
                pal_feat = colour_features(*request.pal.rgb, (int)config.colour_freqs, batch);
            sd::Tensor<float> pal_valid;
            if (has_pal)
                pal_valid = *request.pal.valid;

            const int64_t leading = config.n_registers + 1 + request.text_mask->shape()[0] + (has_pal ? request.pal.P : 0);
            auto rope             = core_rope(leading);
            auto key_mask         = core_key_mask(request, batch, leading, mask_all);
            // make_input only records a host pointer; every input tensor has to stay
            // alive until the graph has been computed.
            std::vector<sd::Tensor<int32_t>> ids;
            ids.push_back(id_tensor(batch, request.style));
            ids.push_back(id_tensor(batch, request.source));
            if (config.bg_mode) {
                ids.push_back(id_tensor(batch, request.bg_mode));
            }
            if (config.attrs) {
                for (int j = 0; j < 4; ++j) {
                    ids.push_back(id_tensor(batch, request.attrs[j]));
                }
            }
            sd::Tensor<float> txt_key_mask = make_key_mask(mask_all, config.dc / config.head_dim, batch);

            Prediction prediction;
            ggml_tensor* graph_x_hat = nullptr;
            ggml_tensor* graph_feats = nullptr;
            auto get_graph           = [&]() -> ggml_cgraph* {
                ggml_cgraph* gf = new_graph_custom(RD_FLOW_GRAPH_SIZE);
                auto runner_ctx = get_context(gf);

                RDFlowModelInputs in;
                in.B          = batch;
                in.n_text     = request.text_mask->shape()[0];
                in.n_pal      = has_pal ? request.pal.P : 0;
                in.x_img      = make_input(*request.x);
                in.sc_img     = request.self_cond != nullptr ? make_input(*request.self_cond) : nullptr;
                in.temb       = make_input(temb);
                in.style_ids  = make_input(ids[0]);
                in.source_ids = make_input(ids[1]);
                in.bg_ids     = config.bg_mode ? make_input(ids[2]) : nullptr;
                if (config.attrs)
                    for (int j = 0; j < 4; ++j)
                        // ids are [style, source, (bg), attr 0..3]: attribute IDs start
                        // after the background ID when one was pushed.
                        in.attr_ids[j] = make_input(ids[config.bg_mode ? 3 + j : 2 + j]);
                in.text       = make_input(text);
                in.text_mask  = make_input(mask_all_t);
                in.text_kept  = make_input(kept_t);
                in.text_count = make_input(counts_t);
                if (has_pal) {
                    in.pal_feat  = make_input(pal_feat);
                    in.pal_ramp  = make_input(*request.pal.ramp);
                    in.pal_level = make_input(*request.pal.level);
                    in.pal_valid = make_input(pal_valid);
                }
                in.txt_key_mask  = make_input(txt_key_mask);
                in.core_key_mask = make_input(key_mask);
                in.core_cos      = make_input(*rope.first);
                in.core_sin      = make_input(*rope.second);
                auto tables      = hourglass_tables(batch);
                in.merge64       = tables.merge64;
                in.merge32       = tables.merge32;
                in.split64       = tables.split64;
                in.split32       = tables.split32;
                auto cache64     = window_tables(config.size, batch);
                auto cache32     = window_tables(config.n1(), batch);

                auto outputs = model.forward(&runner_ctx, in, cache64, cache32, request.want_features);
                graph_x_hat  = outputs.x_hat;
                graph_feats  = outputs.feats;
                ggml_set_output(graph_x_hat);
                ggml_build_forward_expand(gf, graph_x_hat);
                if (graph_feats != nullptr) {
                    ggml_set_output(graph_feats);
                    ggml_build_forward_expand(gf, graph_feats);
                }
                return gf;
            };
            auto read_outputs = [&]() {
                // make_sd_tensor_from_ggml drops trailing singleton axes, so the batch
                // axis of a single-image prediction has to be restored explicitly.
                prediction.x_hat = restore_trailing_singleton_dims(sd::make_sd_tensor_from_ggml<float>(graph_x_hat), 4);
                if (graph_feats != nullptr)
                    prediction.feats = sd::make_sd_tensor_from_ggml<float>(graph_feats);
                return !prediction.x_hat.empty() && (graph_feats == nullptr || !prediction.feats.empty());
            };
            if (!GGMLRunner::compute(get_graph, n_threads, true, true, read_outputs).has_value()) {
                if (!device_memory_error().empty()) {
                    throw sd::dgl::Error(SD_STATUS_OUT_OF_MEMORY, device_memory_error());
                }
                throw std::runtime_error("rd-flow-64 forward pass failed");
            }
            return prediction;
        }

        // Pointer logits over the features of a previous forward.
        sd::Tensor<float> pointer_logits(const sd::Tensor<float>& feats,
                                         const Palette& palette,
                                         int64_t batch,
                                         int n_threads) {
            GGML_ASSERT(palette.P > 0 && palette.rgb != nullptr);
            auto pal_feat = colour_features(*palette.rgb, (int)config.colour_freqs, batch);
            auto key_mask = palette_key_mask(palette, batch);
            sd::Tensor<float> logits;
            ggml_tensor* graph_out = nullptr;
            auto get_graph         = [&]() -> ggml_cgraph* {
                ggml_cgraph* gf = new_graph_custom(4096);
                auto runner_ctx = get_context(gf);
                RDFlowModelInputs in;
                in.B         = batch;
                in.n_pal     = palette.P;
                in.pal_feat  = make_input(pal_feat);
                in.pal_ramp  = make_input(*palette.ramp);
                in.pal_level = make_input(*palette.level);
                in.pal_valid = make_input(key_mask);
                auto out     = model.pointer_logits(&runner_ctx, make_input(feats), in);
                graph_out    = out;
                ggml_set_output(out);
                ggml_build_forward_expand(gf, out);
                return gf;
            };
            auto read_outputs = [&]() {
                logits = sd::make_sd_tensor_from_ggml<float>(graph_out);
                return !logits.empty();
            };
            if (!GGMLRunner::compute(get_graph, n_threads, true, true, read_outputs).has_value()) {
                if (!device_memory_error().empty()) {
                    throw sd::dgl::Error(SD_STATUS_OUT_OF_MEMORY, device_memory_error());
                }
                throw std::runtime_error("rd-flow-64 pointer head failed");
            }
            return logits;
        }

        // Standard sample path: t in model space is 1 - sigma, and the runtime
        // hands us timesteps as sigma * 1000 (runtime/denoiser.hpp TIMESTEPS).
        sd::Tensor<float> compute(int n_threads, const DiffusionParams& diffusion_params) override {
            GGML_ASSERT(diffusion_params.x != nullptr);
            GGML_ASSERT(diffusion_params.timesteps != nullptr);
            const auto* extra = diffusion_extra_as<RDFlowDiffusionExtra>(diffusion_params);

            Palette pal;
            if (extra->pal_rgb != nullptr && extra->pal_valid != nullptr && extra->pal_ramp != nullptr &&
                extra->pal_level != nullptr && !extra->pal_rgb->empty()) {
                pal.rgb   = extra->pal_rgb;
                pal.ramp  = extra->pal_ramp;
                pal.level = extra->pal_level;
                pal.valid = extra->pal_valid;
                pal.P     = extra->pal_rgb->shape()[0];
            }

            // The pointer head runs on the features of a previous forward, so it
            // takes those features as x and returns slot scores.
            if (extra->pointer_head) {
                GGML_ASSERT(pal.P > 0);
                // features are [d_model, size * size, batch], so the batch axis is
                // the last one rather than the fourth of an image tensor
                const int64_t batch = diffusion_params.x->dim() >= 3 ? diffusion_params.x->shape().back() : 1;
                return pointer_logits(*diffusion_params.x, pal, batch, n_threads);
            }

            GGML_ASSERT(diffusion_params.context != nullptr);
            Request request;
            request.x             = diffusion_params.x;
            request.text          = diffusion_params.context;
            request.text_mask     = extra->text_mask;
            request.self_cond     = extra->self_cond;
            request.bg_mode       = extra->bg_mode;
            request.style         = extra->style;
            request.source        = extra->source;
            request.pal           = pal;
            request.want_features = extra->out_features != nullptr;
            for (int64_t i = 0; i < diffusion_params.timesteps->numel(); ++i)
                request.t.push_back(1.f - (*diffusion_params.timesteps)[i] / 1000.f);
            GGML_ASSERT(request.text_mask != nullptr && !request.text_mask->empty());
            auto prediction = predict(request, n_threads);
            if (extra->out_features != nullptr) {
                *extra->out_features = std::move(prediction.feats);
            }
            return prediction.x_hat;
        }
    };
}  // namespace RDFlow

#endif  // __SD_MODEL_DIFFUSION_RD_FLOW_HPP__
