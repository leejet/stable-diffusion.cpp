#ifndef __SD_MODEL_DIFFUSION_LILI_PIXEL_HPP__
#define __SD_MODEL_DIFFUSION_LILI_PIXEL_HPP__

// LiliPixel-V1 (https://huggingface.co/Pinkstack/LiliPixel-V1-190M):
// a single-stream DiT that denoises RGBA pixels directly (no VAE), trained with
// rectified flow. 24 blocks, width 768, 16 heads (head_dim 48); caption tokens
// (96, from voyage-4-nano features) and image patch tokens share one sequence
// with full self-attention. Patch size 1 for 16/32, 2 for 64, with separate
// patch-in/out projections; the transformer body is shared.
//
// Reference: pipeline.py in the model repo (PixelArtDiT / generate).
// Keep this graph in f32; the checkpoint ships f32 weights.
//
// Notable details the graph must reproduce exactly:
// - timestep embedding is cat([cos, sin]) of t*1000*exp(-log(10000)*j/half)
//   (cos first, unlike the SD ordering); computed on the host.
// - 2-D rotate-half rope: text token i sits at (y, x) = (-(i+1), 0), image patch
//   token at the patch centre in pixel coordinates; the 24 angles are duplicated
//   into 48 dims and applied rotate-half style, so a [24, 1, seq, 1] table with
//   rope_half() is exact.
// - adaLN: mod = Linear(768, 6*768)(silu(time_mlp(temb) + pooled_text + res_emb)),
//   plus a per-block learned table; both norms use norm(x)*(1+sc)+sh and the
//   residuals are gated.
// - CFG: the unconditional branch replaces the whole text stream with the learned
//   null caption (null_txt); the runner detects it from an all-zero text mask, so
//   the template's zero_out(negative) recipe drives it without extra plumbing.
// - The sampler is plain flow Euler (uniform sigmas), handled by the standard
//   sampling path with LILI_PIXEL_FLOW_PRED.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/ggml_extend.h"
#include "core/ggml_runner.h"
#include "core/util.h"
#include "dgl/diagnostic.h"
#include "model/common/ggml_block.hpp"
#include "model/diffusion/model.hpp"
#include "model_loader.h"

namespace LiliPixel {

    struct LiliPixelConfig {
        int64_t dim         = 768;
        int64_t n_layers    = 24;
        int64_t n_heads     = 16;
        int64_t mlp_hidden  = 2304;  // dim * mlp_ratio (3.0)
        int64_t head_dim    = 48;    // dim / n_heads
        int64_t text_len    = 96;
        int64_t enc_dim     = 2048;
        int64_t channels    = 4;
        int64_t patch_small = 1;
        int64_t patch_large = 2;
        int64_t large_from  = 64;

        int patch_for(int64_t size) const {
            return size >= large_from ? (int)patch_large : (int)patch_small;
        }

        // res_emb index: 16 -> 0, 32 -> 1, 64 -> 2.
        int res_index(int64_t size) const {
            switch (size) {
                case 16:
                    return 0;
                case 32:
                    return 1;
                case 64:
                    return 2;
                default:
                    throw std::runtime_error("LiliPixel supports 16, 32 or 64 pixel canvases");
            }
        }

        static LiliPixelConfig detect_from_weights(const String2TensorStorage& tensor_storage_map, const std::string& prefix) {
            const std::string p = prefix.empty() ? "" : prefix + ".";
            for (const auto* key : {"blocks.0.qkv.weight", "null_txt", "x_projs.1.weight", "outs.2.bias"}) {
                if (tensor_storage_map.count(p + key) == 0) {
                    throw std::runtime_error("not a LiliPixel checkpoint (missing '" + p + key + "')");
                }
            }
            return {};
        }
    };

    // ---- host helpers ----

    // cat([cos(a), sin(a)]) with a = t1000 * exp(-log(10000) * j / half); [dim, 1, 1].
    inline sd::Tensor<float> make_timestep_embedding(float t1000, int64_t dim) {
        const int64_t half = dim / 2;
        sd::Tensor<float> out({dim, 1, 1});
        for (int64_t j = 0; j < half; ++j) {
            const float a           = t1000 * std::exp(-std::log(10000.0f) * (float)j / (float)half);
            out[(size_t)j]          = std::cos(a);
            out[(size_t)(half + j)] = std::sin(a);
        }
        return out;
    }

    // Rotate-half rope tables for one (size, patch) regime:
    // cos/sin [head_dim/4, 1, text_len + n, 1]; text token i uses (y, x) = (-(i+1), 0),
    // image token iy*nx+ix uses the patch centre (iy*p + (p-1)/2, ix*p + (p-1)/2).
    inline std::pair<sd::Tensor<float>, sd::Tensor<float>>
    make_rope_tables(const LiliPixelConfig& cfg, int64_t size) {
        const int p          = cfg.patch_for(size);
        const int64_t nx     = size / p;
        const int64_t n      = nx * nx;
        const int64_t n_freq = cfg.head_dim / 4;  // 12
        const int64_t half   = 2 * n_freq;        // 24
        const int64_t seq    = cfg.text_len + n;
        sd::Tensor<float> cos({half, 1, seq, 1});
        sd::Tensor<float> sin({half, 1, seq, 1});
        // Per token the row is [cos(y*inv), cos(x*inv)] (24 entries), matching the
        // reference's cat([y_ang, x_ang]) then duplicated halves; the tensor layout
        // [half, 1, seq, 1] is column-major, so token t starts at t * half.
        auto fill = [&](int64_t token, float y, float x) {
            for (int64_t j = 0; j < n_freq; ++j) {
                const float inv                  = std::pow(10000.0f, -(float)j / (float)n_freq);
                cos[(token * half) + j]          = std::cos(y * inv);
                sin[(token * half) + j]          = std::sin(y * inv);
                cos[(token * half) + n_freq + j] = std::cos(x * inv);
                sin[(token * half) + n_freq + j] = std::sin(x * inv);
            }
        };
        for (int64_t i = 0; i < cfg.text_len; ++i) {
            fill(i, -(float)(i + 1), 0.f);
        }
        for (int64_t tok = 0; tok < n; ++tok) {
            const float y = (float)((tok / nx) * p) + (float)(p - 1) / 2.0f;
            const float x = (float)((tok % nx) * p) + (float)(p - 1) / 2.0f;
            fill(cfg.text_len + tok, y, x);
        }
        return {std::move(cos), std::move(sin)};
    }

    // Patchify gather: source is the flat image [x + size*y + size*size*c]; output
    // token f_dim rows hold feature (c, py, px) in c-major order and the token axis
    // runs iy*nx+ix, matching pipeline.py patchify's (nh, nw, C, p, p) reshape.
    inline std::vector<int32_t> patchify_index(const LiliPixelConfig& cfg, int64_t size) {
        const int p         = cfg.patch_for(size);
        const int64_t nx    = size / p;
        const int64_t n     = nx * nx;
        const int64_t f_dim = cfg.channels * p * p;
        std::vector<int32_t> idx((size_t)f_dim * (size_t)n);
        for (int64_t tok = 0; tok < n; ++tok) {
            const int64_t iy = tok / nx;
            const int64_t ix = tok % nx;
            for (int64_t f = 0; f < f_dim; ++f) {
                const int64_t c  = f / (p * p);
                const int64_t py = (f / p) % p;
                const int64_t px = f % p;
                idx[(size_t)f + (size_t)f_dim * (size_t)tok] =
                    (int32_t)((ix * p + px) + size * (iy * p + py) + size * size * c);
            }
        }
        return idx;
    }

    // Inverse gather: [x + size*y + size*size*c] <- flat token features.
    inline std::vector<int32_t> unpatchify_index(const LiliPixelConfig& cfg, int64_t size) {
        const int p         = cfg.patch_for(size);
        const int64_t nx    = size / p;
        const int64_t n     = nx * nx;
        const int64_t f_dim = cfg.channels * p * p;
        std::vector<int32_t> idx((size_t)size * (size_t)size * (size_t)cfg.channels);
        for (int64_t y = 0; y < size; ++y) {
            for (int64_t x = 0; x < size; ++x) {
                for (int64_t c = 0; c < cfg.channels; ++c) {
                    const int64_t iy = y / p;
                    const int64_t py = y % p;
                    const int64_t ix = x / p;
                    const int64_t px = x % p;
                    const int64_t f  = c * p * p + py * p + px;
                    idx[(size_t)x + (size_t)size * ((size_t)y + (size_t)size * (size_t)c)] =
                        (int32_t)(f + f_dim * (iy * nx + ix));
                }
            }
        }
        return idx;
    }

    // ---- building blocks ----

    // One transformer block: pre-norm adaLN-single with a learned per-block table.
    struct LiliPixelBlock : public GGMLBlock {
        const LiliPixelConfig& cfg;
        LiliPixelBlock(const LiliPixelConfig& cfg)
            : cfg(cfg) {
            blocks["qkv"]      = std::make_shared<Linear>(cfg.dim, 3 * cfg.dim, false);
            blocks["proj_out"] = std::make_shared<Linear>(cfg.dim, cfg.dim, false);
            blocks["fc1"]      = std::make_shared<Linear>(cfg.dim, cfg.mlp_hidden, false);
            blocks["fc2"]      = std::make_shared<Linear>(cfg.mlp_hidden, cfg.dim, false);
            blocks["fc3"]      = std::make_shared<Linear>(cfg.dim, cfg.mlp_hidden, false);
            blocks["norm1"]    = std::make_shared<RMSNorm>(cfg.dim, 1e-6f);
            blocks["norm2"]    = std::make_shared<RMSNorm>(cfg.dim, 1e-6f);
        }

        void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string = "") override {
            params["table"] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.dim, 6);
        }

        ggml_tensor* table() const {
            return params.at("table");
        }

        // mod: [dim, 6, 1] already including this block's table.
        ggml_tensor* comp(GGMLRunnerContext* ctx, ggml_tensor* mod, int i) {
            auto g = ctx->ggml_ctx;
            return ggml_view_3d(g, mod, cfg.dim, 1, 1, mod->nb[1], mod->nb[2], (size_t)i * mod->nb[1]);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* mod, ggml_tensor* cos, ggml_tensor* sin) {
            auto g   = ctx->ggml_ctx;
            auto sh1 = comp(ctx, mod, 0), sc1 = comp(ctx, mod, 1), g1 = comp(ctx, mod, 2);
            auto sh2 = comp(ctx, mod, 3), sc2 = comp(ctx, mod, 4), g2 = comp(ctx, mod, 5);
            const int64_t n_head = cfg.n_heads;
            const int64_t S      = x->ne[1];

            auto norm = [&](const std::string& name, ggml_tensor* h) {
                auto block = std::dynamic_pointer_cast<RMSNorm>(blocks[name]);
                return block->forward(ctx, h);
            };

            auto h1    = ggml_ext_modulate(ctx, norm("norm1", x), sh1, sc1);
            auto qkv   = std::dynamic_pointer_cast<Linear>(blocks["qkv"])->forward(ctx, h1);  // [3d, S, 1]
            auto slice = [&](int i) {
                auto t = ggml_cont(g, ggml_view_3d(g, qkv, cfg.dim, S, 1, qkv->nb[1], qkv->nb[2], (size_t)i * cfg.dim * qkv->nb[0]));
                return ggml_reshape_4d(g, t, cfg.head_dim, n_head, S, 1);
            };
            auto q = slice(0);
            auto k = slice(1);
            auto v = slice(2);
            // Rotate-half rope with cos/sin [head_dim/2, 1, S, 1] broadcast over heads.
            auto rope = [&](ggml_tensor* t) {
                const int64_t hd = cfg.head_dim;
                auto x0          = ggml_cont(g, ggml_view_4d(g, t, hd / 2, n_head, S, 1, t->nb[1], t->nb[2], t->nb[3], 0));
                auto x1          = ggml_cont(g, ggml_view_4d(g, t, hd / 2, n_head, S, 1, t->nb[1], t->nb[2], t->nb[3], (size_t)(hd / 2) * t->nb[0]));
                auto o0          = ggml_sub(g, ggml_mul(g, x0, cos), ggml_mul(g, x1, sin));
                auto o1          = ggml_add(g, ggml_mul(g, x0, sin), ggml_mul(g, x1, cos));
                return ggml_concat(g, o0, o1, 0);
            };
            q = rope(q);
            k = rope(k);
            // attention_ext wants [d_model, seq, batch]; the head reshape above already
            // carries that memory order.
            auto flat = [&](ggml_tensor* t) { return ggml_reshape_3d(g, t, cfg.dim, S, 1); };
            auto o    = ggml_ext_attention_ext(ctx, flat(q), flat(k), flat(v), n_head, nullptr, false, SDAttentionType::DEFAULT);
            auto ao   = std::dynamic_pointer_cast<Linear>(blocks["proj_out"])->forward(ctx, o);
            x         = ggml_add(g, x, ggml_mul(g, ao, g1));

            auto h2  = ggml_ext_modulate(ctx, norm("norm2", x), sh2, sc2);
            auto f1  = std::dynamic_pointer_cast<Linear>(blocks["fc1"])->forward(ctx, h2);
            auto f3  = std::dynamic_pointer_cast<Linear>(blocks["fc3"])->forward(ctx, h2);
            auto act = ggml_mul(g, ggml_silu(g, f1), f3);
            auto mo  = std::dynamic_pointer_cast<Linear>(blocks["fc2"])->forward(ctx, act);
            return ggml_add(g, x, ggml_mul(g, mo, g2));
        }
    };

    struct LiliPixelModelInputs {
        ggml_tensor* x_img        = nullptr;  // [size, size, 4, 1] noisy pixels
        ggml_tensor* feats        = nullptr;  // [enc_dim, L, 1] prompt features (null when unconditional)
        ggml_tensor* mask3        = nullptr;  // [1, 96, 1] 1 = valid caption token
        ggml_tensor* mask3_inv    = nullptr;  // [1, 96, 1] complement of mask3
        ggml_tensor* count        = nullptr;  // [1, 1, 1] number of pooled tokens (>= 1)
        ggml_tensor* temb         = nullptr;  // [768, 1, 1] timestep embedding (host)
        ggml_tensor* res_id       = nullptr;  // [1, 1, 1] i32 resolution embedding index
        ggml_tensor* cos          = nullptr;  // [24, 1, seq, 1]
        ggml_tensor* sin          = nullptr;
        ggml_tensor* patch_gather = nullptr;  // [f_dim, n, 1] i32
        ggml_tensor* unp_gather   = nullptr;  // [size*size*4, 1, 1] i32
    };

    struct LiliPixelModel : public GGMLBlock {
        LiliPixelConfig cfg;
        bool unconditional = false;  // swap the caption for the learned null text

        LiliPixelModel(const LiliPixelConfig& cfg)
            : cfg(cfg) {
            blocks["x_projs.1"]  = std::make_shared<Linear>(cfg.channels * 1 * 1, cfg.dim, false);
            blocks["x_projs.2"]  = std::make_shared<Linear>(cfg.channels * 2 * 2, cfg.dim, false);
            blocks["outs.1"]     = std::make_shared<Linear>(cfg.dim, cfg.channels * 1 * 1, true);
            blocks["outs.2"]     = std::make_shared<Linear>(cfg.dim, cfg.channels * 2 * 2, true);
            blocks["txt_norm"]   = std::make_shared<RMSNorm>(cfg.enc_dim, 1e-6f);
            blocks["txt_proj"]   = std::make_shared<Linear>(cfg.enc_dim, cfg.dim, false);
            blocks["time_mlp.0"] = std::make_shared<Linear>(cfg.dim, cfg.dim, true);
            blocks["time_mlp.2"] = std::make_shared<Linear>(cfg.dim, cfg.dim, true);
            blocks["mod"]        = std::make_shared<Linear>(cfg.dim, 6 * cfg.dim, true);
            blocks["norm_out"]   = std::make_shared<RMSNorm>(cfg.dim, 1e-6f);
            for (int64_t i = 0; i < cfg.n_layers; ++i) {
                blocks["blocks." + std::to_string(i)] = std::make_shared<LiliPixelBlock>(cfg);
            }
        }

        void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string = "") override {
            params["pad_emb"]        = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cfg.dim);
            params["null_txt"]       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.dim, cfg.text_len);
            params["res_emb.weight"] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.dim, 3);
        }

        // The full network. x_img: [size, size, 4, 1]; returns the velocity v.
        ggml_tensor* forward(GGMLRunnerContext* ctx, const LiliPixelModelInputs& in, int64_t size) {
            auto g              = ctx->ggml_ctx;
            const int p         = cfg.patch_for(size);
            const int64_t nx    = size / p;
            const int64_t n     = nx * nx;
            const int64_t f_dim = cfg.channels * p * p;

            // ---- patchify: gather the pixel grid into patch tokens ----
            // get_rows selects along axis 1: [1, size*size*4, 1, 1] rows gathered by a
            // flat [f_dim*n, 1, 1] index list, then viewed as [f_dim, n, 1].
            auto x_flat  = ggml_reshape_4d(g, in.x_img, 1, size * size * cfg.channels, 1, 1);
            auto img_tok = ggml_reshape_3d(g, ggml_get_rows(g, x_flat, in.patch_gather), f_dim, n, 1);
            auto proj    = std::dynamic_pointer_cast<Linear>(blocks["x_projs." + std::to_string(p)]);
            auto img     = proj->forward(ctx, img_tok);  // [dim, n, 1]

            // ---- text stream ----
            ggml_tensor* txt;
            if (unconditional) {
                txt = ggml_reshape_3d(g, params["null_txt"], cfg.dim, cfg.text_len, 1);
            } else {
                auto normed       = std::dynamic_pointer_cast<RMSNorm>(blocks["txt_norm"])->forward(ctx, in.feats);
                auto projected    = std::dynamic_pointer_cast<Linear>(blocks["txt_proj"])->forward(ctx, normed);  // [dim, L, 1]
                const int64_t pad = cfg.text_len - projected->ne[1];
                auto pad_rows     = pad > 0
                                        ? ggml_reshape_3d(g, ggml_repeat(g, params["pad_emb"], ggml_new_tensor_4d(g, GGML_TYPE_F32, cfg.dim, pad, 1, 1)),
                                                          cfg.dim, pad, 1)
                                        : nullptr;
                txt               = pad_rows ? ggml_concat(g, projected, pad_rows, 1) : projected;
                // Replace masked positions with pad_emb exactly like the reference's
                // torch.where (production callers pass only valid tokens, but padded
                // feature rows must not leak through either).
                // Broadcast needs matching non-1 extents, so expand the pad column
                // to the full text length up front.
                auto pad_col = ggml_reshape_3d(g, ggml_repeat(g, params["pad_emb"], ggml_new_tensor_4d(g, GGML_TYPE_F32, cfg.dim, cfg.text_len, 1, 1)),
                                               cfg.dim, cfg.text_len, 1);
                txt          = ggml_add(g, ggml_mul(g, txt, in.mask3), ggml_mul(g, pad_col, in.mask3_inv));
            }

            // Masked mean over the valid caption tokens (all 96 rows when unconditional).
            // ggml_sum_rows reduces axis 0, so transpose the [dim, tokens, 1] stream
            // first and reshape the [1, dim, 1] result back.
            auto txt_masked = ggml_mul(g, txt, in.mask3);
            auto pooled     = ggml_reshape_3d(g, ggml_sum_rows(g, ggml_cont(g, ggml_transpose(g, txt_masked))), cfg.dim, 1, 1);
            pooled          = ggml_div(g, pooled, in.count);

            // ---- conditioning: time + pooled text + resolution ----
            auto t_lin = std::dynamic_pointer_cast<Linear>(blocks["time_mlp.0"])->forward(ctx, in.temb);
            t_lin      = ggml_silu(g, t_lin);
            t_lin      = std::dynamic_pointer_cast<Linear>(blocks["time_mlp.2"])->forward(ctx, t_lin);
            auto res   = ggml_reshape_3d(g, ggml_get_rows(g, ggml_reshape_4d(g, params["res_emb.weight"], cfg.dim, 3, 1, 1), in.res_id),
                                         cfg.dim, 1, 1);
            auto cond  = ggml_add(g, ggml_add(g, t_lin, pooled), res);

            auto mod = std::dynamic_pointer_cast<Linear>(blocks["mod"])->forward(ctx, ggml_silu(g, cond));  // [6*dim, 1, 1]
            mod      = ggml_reshape_3d(g, mod, cfg.dim, 6, 1);

            // ---- joint sequence ----
            auto seq = ggml_concat(g, txt, img, 1);  // [dim, 96 + n, 1]

            for (int64_t i = 0; i < cfg.n_layers; ++i) {
                auto block    = std::dynamic_pointer_cast<LiliPixelBlock>(blocks["blocks." + std::to_string(i)]);
                auto table    = ggml_reshape_3d(g, block->table(), cfg.dim, 6, 1);
                auto blockmod = ggml_add(g, mod, table);  // broadcast is identity here
                seq           = block->forward(ctx, seq, blockmod, in.cos, in.sin);
            }

            // ---- head: drop the caption rows, project, unpatchify ----
            seq              = std::dynamic_pointer_cast<RMSNorm>(blocks["norm_out"])->forward(ctx, seq);
            auto pixels_only = ggml_cont(g, ggml_view_3d(g, seq, cfg.dim, n, 1, seq->nb[1], seq->nb[2], (size_t)cfg.text_len * seq->nb[1]));
            auto out         = std::dynamic_pointer_cast<Linear>(blocks["outs." + std::to_string(p)])->forward(ctx, pixels_only);  // [f_dim, n, 1]
            auto out_flat    = ggml_reshape_4d(g, out, 1, f_dim * n, 1, 1);
            auto image       = ggml_get_rows(g, out_flat, in.unp_gather);  // [1, size*size*4, 1, 1]
            return ggml_reshape_4d(g, image, size, size, cfg.channels, 1);
        }
    };

    struct LiliPixelRunner : public DiffusionModelRunner {
        LiliPixelConfig config;
        LiliPixelModel model;

        LiliPixelRunner(ggml_backend_t backend,
                        const String2TensorStorage& tensor_storage_map      = {},
                        const std::string prefix                            = "",
                        std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
            : DiffusionModelRunner(backend, prefix, weight_manager),
              config(LiliPixelConfig::detect_from_weights(tensor_storage_map, prefix)),
              model(config) {
            model.init(params_ctx, tensor_storage_map, prefix);
        }

        std::string get_desc() override { return "LiliPixel V1"; }

        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors, const std::string& prefix) override {
            model.get_param_tensors(tensors, prefix);
        }

        sd::Tensor<float> compute(int n_threads, const DiffusionParams& diffusion_params) override {
            GGML_ASSERT(diffusion_params.x != nullptr);
            GGML_ASSERT(diffusion_params.timesteps != nullptr);
            const auto* extra = diffusion_extra_as<LiliPixelDiffusionExtra>(diffusion_params);

            const auto& x = *diffusion_params.x;
            if (x.dim() != 4 || x.shape()[3] != 1 || x.shape()[2] != config.channels ||
                (x.shape()[0] != 16 && x.shape()[0] != 32 && x.shape()[0] != 64) || x.shape()[0] != x.shape()[1]) {
                throw sd::dgl::Error(SD_STATUS_INVALID_ARGUMENT,
                                     "LiliPixel draws one square 16/32/64 RGBA sprite per call; the input must be shaped [size, size, 4, 1]");
            }
            const int64_t size = x.shape()[0];
            config.res_index(size);  // validates

            GGML_ASSERT(diffusion_params.context != nullptr);
            GGML_ASSERT(extra->text_mask != nullptr && !extra->text_mask->empty());
            const auto& feats = *diffusion_params.context;
            if ((feats.dim() != 2 && feats.dim() != 3) || feats.shape()[0] != config.enc_dim) {
                throw sd::dgl::Error(SD_STATUS_INVALID_ARGUMENT, "LiliPixel prompt embeddings must be [enc_dim, tokens]");
            }
            const int64_t tokens = feats.shape()[1];
            const auto& mask     = *extra->text_mask;
            if (mask.numel() != tokens) {
                throw sd::dgl::Error(SD_STATUS_INVALID_ARGUMENT, "LiliPixel text mask must hold one entry per prompt token");
            }
            if (tokens > config.text_len) {
                throw sd::dgl::Error(SD_STATUS_INVALID_ARGUMENT, "LiliPixel prompts are truncated to 96 tokens upstream");
            }

            // An all-zero mask marks the unconditional branch: the reference CFG swaps
            // in the learned null caption, so the prompt features are not read at all.
            bool unconditional = true;
            for (int64_t i = 0; i < tokens; ++i) {
                if (mask[i] > 0.f) {
                    unconditional = false;
                    break;
                }
            }

            const float t1000 = (*diffusion_params.timesteps)[0];
            auto temb         = make_timestep_embedding(t1000, config.dim);
            auto rope         = cached_rope(size);
            auto tables       = cached_gathers(size);

            sd::Tensor<float> mask3({1, config.text_len, 1});
            sd::Tensor<float> mask3_inv({1, config.text_len, 1});
            std::fill(mask3.data(), mask3.data() + config.text_len, 0.f);
            std::fill(mask3_inv.data(), mask3_inv.data() + config.text_len, 1.f);
            float count = 0.f;
            if (unconditional) {
                std::fill(mask3.data(), mask3.data() + config.text_len, 1.f);
                std::fill(mask3_inv.data(), mask3_inv.data() + config.text_len, 0.f);
                count = (float)config.text_len;
            } else {
                for (int64_t i = 0; i < tokens; ++i) {
                    mask3[(size_t)i]     = mask[i] > 0.f ? 1.f : 0.f;
                    mask3_inv[(size_t)i] = 1.f - mask3[(size_t)i];
                    count += mask3[(size_t)i];
                }
                if (count < 1.f) {
                    throw sd::dgl::Error(SD_STATUS_INVALID_ARGUMENT, "LiliPixel needs at least one valid prompt token");
                }
            }
            sd::Tensor<float> count_t({1, 1, 1});
            count_t[0] = count;
            sd::Tensor<int32_t> res_id({1, 1, 1});
            res_id[0] = (int32_t)config.res_index(size);

            model.unconditional = unconditional;
            // make_input only records a host pointer; any reshaped copy has to outlive
            // the graph computation.
            sd::Tensor<float> feats_3d;
            const sd::Tensor<float>* feats_in = &feats;
            if (feats.dim() == 2 && !unconditional) {
                feats_3d = reshape_rank2(feats);
                feats_in = &feats_3d;
            }
            sd::Tensor<float> v;
            ggml_tensor* graph_out = nullptr;
            auto get_graph         = [&]() -> ggml_cgraph* {
                ggml_cgraph* gf = new_graph_custom(16384);
                auto runner_ctx = get_context(gf);

                LiliPixelModelInputs in;
                in.x_img        = make_input(x);
                in.feats        = unconditional ? nullptr : make_input(*feats_in);
                in.mask3        = make_input(mask3);
                in.mask3_inv    = make_input(mask3_inv);
                in.count        = make_input(count_t);
                in.temb         = make_input(temb);
                in.res_id       = make_input(res_id);
                in.cos          = make_input(rope.first);
                in.sin          = make_input(rope.second);
                in.patch_gather = make_input(tables.first);
                in.unp_gather   = make_input(tables.second);

                graph_out = model.forward(&runner_ctx, in, size);
                ggml_set_output(graph_out);
                ggml_build_forward_expand(gf, graph_out);
                return gf;
            };
            auto read_outputs = [&]() {
                v = restore_trailing_singleton_dims(sd::make_sd_tensor_from_ggml<float>(graph_out), 4);
                return !v.empty();
            };
            if (!GGMLRunner::compute(get_graph, n_threads, true, true, read_outputs).has_value()) {
                if (!device_memory_error().empty()) {
                    throw sd::dgl::Error(SD_STATUS_OUT_OF_MEMORY, device_memory_error());
                }
                throw std::runtime_error("LiliPixel forward pass failed");
            }
            return v;
        }

    private:
        std::map<int64_t, std::pair<sd::Tensor<int32_t>, sd::Tensor<int32_t>>> gather_cache_;
        std::map<int64_t, std::pair<sd::Tensor<float>, sd::Tensor<float>>> rope_cache_;

        static sd::Tensor<float> reshape_rank2(const sd::Tensor<float>& t) {
            auto shape = t.shape();
            shape.push_back(1);
            return sd::Tensor<float>(shape, std::vector<float>(t.data(), t.data() + (size_t)t.numel()));
        }

        const std::pair<sd::Tensor<float>, sd::Tensor<float>>& cached_rope(int64_t size) {
            auto it = rope_cache_.find(size);
            if (it == rope_cache_.end()) {
                it = rope_cache_.emplace(size, make_rope_tables(config, size)).first;
            }
            return it->second;
        }

        const std::pair<sd::Tensor<int32_t>, sd::Tensor<int32_t>>& cached_gathers(int64_t size) {
            auto it = gather_cache_.find(size);
            if (it == gather_cache_.end()) {
                const auto pix      = patchify_index(config, size);
                const auto unp      = unpatchify_index(config, size);
                const int p         = config.patch_for(size);
                const int64_t n     = (size / p) * (size / p);
                const int64_t f_dim = config.channels * p * p;
                it                  = gather_cache_
                         .emplace(size, std::pair<sd::Tensor<int32_t>, sd::Tensor<int32_t>>{
                                            sd::Tensor<int32_t>({f_dim * n, 1, 1}, pix),
                                            sd::Tensor<int32_t>({size * size * config.channels, 1, 1}, unp)})
                         .first;
            }
            return it->second;
        }
    };

}  // namespace LiliPixel

#endif  // __SD_MODEL_DIFFUSION_LILI_PIXEL_HPP__