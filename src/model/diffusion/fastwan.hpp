#ifndef __SD_MODEL_DIFFUSION_FASTWAN_HPP__
#define __SD_MODEL_DIFFUSION_FASTWAN_HPP__

#include <cinttypes>
#include <map>
#include <memory>
#include <utility>

#include "model/common/block.hpp"
#include "model/common/rope.hpp"
#include "model/diffusion/model.hpp"
#include "model_loader.h"

// FastWan: C++ port of FastVideo's WanTransformer3DModel (HuggingFace Diffusers format).
// Weight naming follows HF Diffusers convention (blocks.{i}.attn1.to_q.weight)
// vs Wan2.2 (blocks.{i}.attn1.q.weight).
// All DistributedAttention / LocalAttention replaced with ggml_ext_attention_ext().

namespace FASTWAN {

    constexpr int FASTWAN_GRAPH_SIZE = 15360;

    // -------------------------------------------------------------------------
    // Config
    // -------------------------------------------------------------------------
    enum FastWanQKNorm {
        FW_QK_NORM_NONE,
        FW_QK_NORM_RMS,
        FW_QK_NORM_RMS_ACROSS_HEADS,
    };
    struct FastWanConfig {
        std::string model_type               = "ti2v";
        std::tuple<int, int, int> patch_size = {1, 2, 2};
        int64_t in_dim                       = 48;
        int64_t dim                          = 3072;  // 128 * 24
        int64_t ffn_dim                      = 14336;
        int freq_dim                         = 256;
        int64_t text_dim                     = 4096;
        int64_t out_dim                      = 48;
        int64_t num_heads                    = 24;
        int num_layers                       = 30;
        FastWanQKNorm qk_norm                = FW_QK_NORM_RMS_ACROSS_HEADS;
        float eps                            = 1e-6f;
        int theta                            = 10000;
        std::vector<int> axes_dim            = {44, 42, 42};
        int64_t axes_dim_sum                 = 128;

        static FastWanConfig detect_from_weights(const String2TensorStorage& tensor_storage_map,
                                                 const std::string& prefix) {
            FastWanConfig config;
            config.num_layers = 0;
            for (const auto& [name, _] : tensor_storage_map) {
                if (!prefix.empty() && !starts_with(name, prefix)) {
                    continue;
                }
                size_t pos = name.find("blocks.");
                if (pos != std::string::npos) {
                    auto items = split_string(name.substr(pos), '.');
                    if (items.size() > 1) {
                        int idx = atoi(items[1].c_str());
                        if (idx + 1 > config.num_layers) {
                            config.num_layers = idx + 1;
                        }
                    }
                    continue;
                }
            }
            LOG_VERBOSE("fastwan: model_type = %s, num_layers = %d, dim = %" PRId64 ", ffn_dim = %" PRId64 ", num_heads = %" PRId64,
                        config.model_type.c_str(),
                        config.num_layers,
                        config.dim,
                        config.ffn_dim,
                        config.num_heads);
            return config;
        }
    };

    // -------------------------------------------------------------------------
    // Helpers (mirrors WAN::modulate_add / WAN::modulate_mul)
    // -------------------------------------------------------------------------
    static ggml_tensor* modulate_add(ggml_context* ctx, ggml_tensor* x, ggml_tensor* e) {
        // x: [N, n_token, dim]  e: [N, 1, dim]
        return ggml_add(ctx, x, e);
    }

    static ggml_tensor* modulate_mul(ggml_context* ctx, ggml_tensor* x, ggml_tensor* e) {
        // x: [N, n_token, dim]  e: [N, 1, dim]
        return ggml_mul(ctx, x, e);
    }

    // -------------------------------------------------------------------------
    // FastWanSelfAttention
    //   HF weight names: to_q, to_k, to_v, to_out.0, norm_q, norm_k
    //   Per-head RMSNorm(head_dim) applied after 4D reshape.
    // -------------------------------------------------------------------------
    class FastWanSelfAttention : public GGMLBlock {
    public:
        int64_t num_heads;
        int64_t head_dim;

        FastWanSelfAttention(int64_t dim,
                             int64_t num_heads,
                             FastWanQKNorm qk_norm,
                             float eps = 1e-6f)
            : num_heads(num_heads) {
            head_dim           = dim / num_heads;
            blocks["to_q"]     = std::shared_ptr<GGMLBlock>(new Linear(dim, dim, true));
            blocks["to_k"]     = std::shared_ptr<GGMLBlock>(new Linear(dim, dim, true));
            blocks["to_v"]     = std::shared_ptr<GGMLBlock>(new Linear(dim, dim, true));
            blocks["to_out.0"] = std::shared_ptr<GGMLBlock>(new Linear(dim, dim));
            switch (qk_norm) {
                case FW_QK_NORM_NONE:
                    blocks["norm_q"] = std::shared_ptr<GGMLBlock>(new Identity());
                    blocks["norm_k"] = std::shared_ptr<GGMLBlock>(new Identity());
                    break;
                case FW_QK_NORM_RMS:
                    blocks["norm_q"] = std::shared_ptr<GGMLBlock>(new RMSNorm(head_dim, eps));
                    blocks["norm_k"] = std::shared_ptr<GGMLBlock>(new RMSNorm(head_dim, eps));
                    break;
                case FW_QK_NORM_RMS_ACROSS_HEADS:
                    blocks["norm_q"] = std::shared_ptr<GGMLBlock>(new RMSNorm(dim, eps));
                    blocks["norm_k"] = std::shared_ptr<GGMLBlock>(new RMSNorm(dim, eps));
                    break;
            }
        }

        virtual ggml_tensor* forward(GGMLRunnerContext* ctx,
                                     ggml_tensor* x,
                                     ggml_tensor* pe,
                                     ggml_tensor* mask = nullptr) {
            // x:  [dim, n_token, N]  pe: [2, 2, axes_dim_sum/2, n_token]
            int64_t N       = x->ne[2];
            int64_t n_token = x->ne[1];

            auto q_proj = std::dynamic_pointer_cast<Linear>(blocks["to_q"]);
            auto k_proj = std::dynamic_pointer_cast<Linear>(blocks["to_k"]);
            auto v_proj = std::dynamic_pointer_cast<Linear>(blocks["to_v"]);
            auto o_proj = std::dynamic_pointer_cast<Linear>(blocks["to_out.0"]);
            auto norm_q = std::dynamic_pointer_cast<UnaryBlock>(blocks["norm_q"]);
            auto norm_k = std::dynamic_pointer_cast<UnaryBlock>(blocks["norm_k"]);

            auto q = q_proj->forward(ctx, x);  // [dim, n_token, N]
            q      = norm_q->forward(ctx, q);
            auto k = k_proj->forward(ctx, x);
            k      = norm_k->forward(ctx, k);
            auto v = v_proj->forward(ctx, x);

            q = ggml_reshape_4d(ctx->ggml_ctx, q, head_dim, num_heads, n_token, N);  // [head_dim, n_head, n_token, N]
            k = ggml_reshape_4d(ctx->ggml_ctx, k, head_dim, num_heads, n_token, N);
            v = ggml_reshape_4d(ctx->ggml_ctx, v, head_dim, num_heads, n_token, N);

            x = Rope::attention(ctx, q, k, v, pe, mask);  // [dim, n_token, N]

            x = o_proj->forward(ctx, x);
            return x;
        }
    };

    // -------------------------------------------------------------------------
    // FastWanT2VCrossAttention
    // -------------------------------------------------------------------------
    class FastWanT2VCrossAttention : public FastWanSelfAttention {
    public:
        FastWanT2VCrossAttention(int64_t dim,
                                 int64_t num_heads,
                                 FastWanQKNorm qk_norm,
                                 float eps = 1e-6f)
            : FastWanSelfAttention(dim, num_heads, qk_norm, eps) {}

        virtual ggml_tensor* forward(GGMLRunnerContext* ctx,
                                     ggml_tensor* x,
                                     ggml_tensor* context) {
            // x: [dim, n_token, N]  context: [dim, n_context, N]
            int64_t N       = x->ne[2];
            int64_t n_token = x->ne[1];

            auto q_proj = std::dynamic_pointer_cast<Linear>(blocks["to_q"]);
            auto k_proj = std::dynamic_pointer_cast<Linear>(blocks["to_k"]);
            auto v_proj = std::dynamic_pointer_cast<Linear>(blocks["to_v"]);
            auto o_proj = std::dynamic_pointer_cast<Linear>(blocks["to_out.0"]);
            auto norm_q = std::dynamic_pointer_cast<UnaryBlock>(blocks["norm_q"]);
            auto norm_k = std::dynamic_pointer_cast<UnaryBlock>(blocks["norm_k"]);

            auto q = q_proj->forward(ctx, x);
            q      = norm_q->forward(ctx, q);
            auto k = k_proj->forward(ctx, context);
            k      = norm_k->forward(ctx, k);
            auto v = v_proj->forward(ctx, context);

            x = ggml_ext_attention_ext(ctx, q, k, v, num_heads, nullptr, false, ctx->flash_attn_enabled);
            x = o_proj->forward(ctx, x);
            return x;
        }
    };

    // -------------------------------------------------------------------------
    // FastWanTimeTextImageEmbedding result
    // -------------------------------------------------------------------------
    struct FastWanEmbedResult {
        ggml_tensor* e;        // [dim, 1, N]  — per-sample timestep embed
        ggml_tensor* e_proj;   // [dim, 6, N]  — modulation projections
        ggml_tensor* context;  // [dim, L_ctx, N]
    };

    // -------------------------------------------------------------------------
    // FastWanTimeTextImageEmbedding
    //   Combines timestep and text embeddings.
    //   keys: time_embedder.{linear_1,linear_2}, time_proj,
    //         text_embedder.{linear_1,linear_2}
    // -------------------------------------------------------------------------
    class FastWanTimeTextImageEmbedding : public GGMLBlock {
        int freq_dim_;

    public:
        FastWanTimeTextImageEmbedding(int freq_dim,
                                      int64_t dim,
                                      int64_t text_dim)
            : freq_dim_(freq_dim) {
            blocks["time_embedder.linear_1"] = std::shared_ptr<GGMLBlock>(new Linear(freq_dim, dim));
            blocks["time_embedder.linear_2"] = std::shared_ptr<GGMLBlock>(new Linear(dim, dim));
            blocks["time_proj"]              = std::shared_ptr<GGMLBlock>(new Linear(dim, 6 * dim));
            blocks["text_embedder.linear_1"] = std::shared_ptr<GGMLBlock>(new Linear(text_dim, dim));
            blocks["text_embedder.linear_2"] = std::shared_ptr<GGMLBlock>(new Linear(dim, dim));
        }

        FastWanEmbedResult forward(GGMLRunnerContext* ctx,
                                   ggml_tensor* timestep,
                                   ggml_tensor* text_embeds) {
            auto te_l1  = std::dynamic_pointer_cast<Linear>(blocks["time_embedder.linear_1"]);
            auto te_l2  = std::dynamic_pointer_cast<Linear>(blocks["time_embedder.linear_2"]);
            auto tp     = std::dynamic_pointer_cast<Linear>(blocks["time_proj"]);
            auto txt_l1 = std::dynamic_pointer_cast<Linear>(blocks["text_embedder.linear_1"]);
            auto txt_l2 = std::dynamic_pointer_cast<Linear>(blocks["text_embedder.linear_2"]);

            // Timestep embedding: sinusoidal -> linear_1 -> silu -> linear_2
            auto e = ggml_ext_timestep_embedding(ctx, timestep, freq_dim_);  // [freq_dim, N]
            e      = te_l1->forward(ctx, e);
            e      = ggml_silu(ctx->ggml_ctx, e);
            e      = te_l2->forward(ctx, e);  // [dim, 1, N]

            // Modulation projection: silu(e) -> time_proj -> [6*dim, 1, N]
            auto e_proj = ggml_silu(ctx->ggml_ctx, e);
            e_proj      = tp->forward(ctx, e_proj);
            // Reshape to [dim, 6, N]
            int64_t dim = e->ne[0];
            int64_t N   = e->ne[2] > 0 ? e->ne[2] : 1;
            e_proj      = ggml_reshape_3d(ctx->ggml_ctx, e_proj, dim, 6, N);

            // Text embedding: linear_1 -> gelu -> linear_2
            auto context = txt_l1->forward(ctx, text_embeds);
            context      = ggml_ext_gelu(ctx, context, false);
            context      = txt_l2->forward(ctx, context);  // [dim, L_txt, N]

            return FastWanEmbedResult{e, e_proj, context};
        }
    };

    // -------------------------------------------------------------------------
    // FastWanTransformerBlock
    //   keys: norm1.norm, scale_shift_table (param), attn1, norm2.norm,
    //         attn2, ffn.net.0.proj, ffn.net.2
    // -------------------------------------------------------------------------
    class FastWanTransformerBlock : public GGMLBlock {
    protected:
        int64_t dim;

        void init_params(ggml_context* ctx,
                         const String2TensorStorage& tensor_storage_map = {},
                         const std::string prefix                       = "") override {
            // scale_shift_table is added directly to condition_embedder's F32 output
            // (ggml_add below in forward()), which has no implicit-upcast path on the
            // OpenCL backend -- must stay F32 in the graph like LayerNorm/RMSNorm weights.
            params["scale_shift_table"] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, 6, 1);
        }

    public:
        FastWanTransformerBlock(int64_t dim,
                                int64_t ffn_dim,
                                int64_t num_heads,
                                FastWanQKNorm qk_norm,
                                float eps = 1e-6f)
            : dim(dim) {
            blocks["norm1.norm"]               = std::shared_ptr<GGMLBlock>(new LayerNorm(dim, eps, false));
            blocks["attn1"]                    = std::shared_ptr<GGMLBlock>(new FastWanSelfAttention(dim, num_heads, qk_norm, eps));
            blocks["norm2"]                    = std::shared_ptr<GGMLBlock>(new LayerNorm(dim, eps, true, true));
            blocks["cross_attn_residual_norm"] = std::shared_ptr<GGMLBlock>(new LayerNorm(dim, eps, false));
            blocks["attn2"]                    = std::shared_ptr<GGMLBlock>(new FastWanT2VCrossAttention(dim, num_heads, qk_norm, eps));
            blocks["ffn.net.0.proj"]           = std::shared_ptr<GGMLBlock>(new Linear(dim, ffn_dim));
            blocks["ffn.net.2"]                = std::shared_ptr<GGMLBlock>(new Linear(ffn_dim, dim));
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             ggml_tensor* e_proj,
                             ggml_tensor* pe,
                             ggml_tensor* context) {
            // x:      [dim, n_token, N]
            // e_proj: [dim, 6, N]   — global modulation from condition_embedder
            // pe:     [2, 2, axes_dim_sum/2, n_token]

            auto scale_shift = params["scale_shift_table"];  // [dim, 6, 1]

            // Per-block modulation: e_proj + scale_shift_table (broadcast)
            auto e_block = ggml_add(ctx->ggml_ctx, e_proj, scale_shift);  // [dim, 6, N]
            auto es      = ggml_ext_chunk(ctx, e_block, 6, 1);            // 6x [dim, 1, N]

            auto norm1_block         = std::dynamic_pointer_cast<LayerNorm>(blocks["norm1.norm"]);
            auto attn1_block         = std::dynamic_pointer_cast<FastWanSelfAttention>(blocks["attn1"]);
            auto norm2_block         = std::dynamic_pointer_cast<LayerNorm>(blocks["norm2"]);
            auto cross_residual_norm = std::dynamic_pointer_cast<LayerNorm>(blocks["cross_attn_residual_norm"]);
            auto ffn0_block          = std::dynamic_pointer_cast<Linear>(blocks["ffn.net.0.proj"]);
            auto ffn2_block          = std::dynamic_pointer_cast<Linear>(blocks["ffn.net.2"]);

            // Self-attention
            auto residual = x;
            auto h        = norm1_block->forward(ctx, x);
            h             = ggml_add(ctx->ggml_ctx, h, modulate_mul(ctx->ggml_ctx, h, es[1]));
            h             = modulate_add(ctx->ggml_ctx, h, es[0]);
            h             = attn1_block->forward(ctx, h, pe);
            x             = ggml_add(ctx->ggml_ctx, residual, modulate_mul(ctx->ggml_ctx, h, es[2]));

            // Cross-attention (no modulation; pre-norm from norm2.norm)
            if (context != nullptr) {
                auto cross_input = norm2_block->forward(ctx, x);
                auto attn2       = std::dynamic_pointer_cast<FastWanT2VCrossAttention>(blocks["attn2"]);
                x                = ggml_add(ctx->ggml_ctx, x, attn2->forward(ctx, cross_input, context));
            }

            residual = x;
            h        = cross_residual_norm->forward(ctx, x);
            h        = ggml_add(ctx->ggml_ctx, h, modulate_mul(ctx->ggml_ctx, h, es[4]));
            h        = modulate_add(ctx->ggml_ctx, h, es[3]);

            h = ffn0_block->forward(ctx, h);  // [ffn_dim, n_token, N]
            h = ggml_ext_gelu(ctx, h, true);
            h = ffn2_block->forward(ctx, h);

            x = ggml_add(ctx->ggml_ctx, residual, modulate_mul(ctx->ggml_ctx, h, es[5]));

            return x;
        }
    };

    // -------------------------------------------------------------------------
    // FastWan  (main GGMLBlock)
    //   keys: patch_embedding, condition_embedder, blocks.{i},
    //         norm_out.norm, norm_out.linear, proj_out
    // -------------------------------------------------------------------------
    class FastWan : public GGMLBlock {
    public:
        FastWanConfig config;

    protected:
        void init_params(ggml_context* ctx,
                         const String2TensorStorage& tensor_storage_map = {},
                         const std::string prefix                       = "") override {
            // Same F32 constraint as FastWanTransformerBlock's scale_shift_table -- added
            // directly to emb.e (F32) below, no implicit upcast on the OpenCL backend.
            params["scale_shift_table"] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, config.dim, 2, 1);
        }

    public:
        FastWan() = default;
        explicit FastWan(const FastWanConfig& config)
            : config(config) {
            blocks["patch_embedding"] = std::shared_ptr<GGMLBlock>(
                new Conv3d(config.in_dim, config.dim,
                           {std::get<0>(config.patch_size),
                            std::get<1>(config.patch_size),
                            std::get<2>(config.patch_size)},
                           {std::get<0>(config.patch_size),
                            std::get<1>(config.patch_size),
                            std::get<2>(config.patch_size)}));

            blocks["condition_embedder"] = std::shared_ptr<GGMLBlock>(
                new FastWanTimeTextImageEmbedding(config.freq_dim, config.dim, config.text_dim));

            for (int i = 0; i < config.num_layers; i++) {
                blocks["blocks." + std::to_string(i)] = std::shared_ptr<GGMLBlock>(
                    new FastWanTransformerBlock(config.dim, config.ffn_dim,
                                                config.num_heads, config.qk_norm, config.eps));
            }

            blocks["norm_out.norm"] = std::shared_ptr<GGMLBlock>(new LayerNorm(config.dim, config.eps, false));

            blocks["proj_out"] = std::shared_ptr<GGMLBlock>(
                new Linear(config.dim,
                           config.out_dim *
                               std::get<0>(config.patch_size) *
                               std::get<1>(config.patch_size) *
                               std::get<2>(config.patch_size)));
        }

        // Patchify spatial dims to multiple of patch_size (zero-pad if needed)
        ggml_tensor* pad_to_patch_size(ggml_context* ctx, ggml_tensor* x) {
            int ph    = std::get<1>(config.patch_size);
            int pw    = std::get<2>(config.patch_size);
            int H     = (int)x->ne[1];
            int W     = (int)x->ne[0];
            int pad_h = (ph - H % ph) % ph;
            int pad_w = (pw - W % pw) % pw;
            if (pad_h > 0) {
                x = ggml_pad(ctx, x, 0, pad_h, 0, 0);
            }
            if (pad_w > 0) {
                x = ggml_pad(ctx, x, pad_w, 0, 0, 0);
            }
            return x;
        }

        // Unpatchify: [N, t*h*w, out_dim*pt*ph*pw] -> [N*out_dim, T, H, W]
        ggml_tensor* unpatchify(GGMLRunnerContext* runner_ctx, ggml_tensor* x, int t_len, int h_len, int w_len) {
            auto ctx = runner_ctx->ggml_ctx;
            // x: [N, t_len*h_len*w_len, pt*ph*pw*C]
            // return: [N*C, t_len*pt, h_len*ph, w_len*pw]
            int64_t N  = x->ne[3];
            int64_t pt = std::get<0>(config.patch_size);
            int64_t ph = std::get<1>(config.patch_size);
            int64_t pw = std::get<2>(config.patch_size);
            int64_t C  = x->ne[0] / pt / ph / pw;

            GGML_ASSERT(C * pt * ph * pw == x->ne[0]);

            x = ggml_reshape_4d(ctx, x, C, pw * ph * pt, w_len * h_len * t_len, N);            // [N, t_len*h_len*w_len, pt*ph*pw, C]
            x = ggml_ext_cont(runner_ctx, ggml_ext_torch_permute(runner_ctx, x, 1, 2, 0, 3));  // [N, C, t_len*h_len*w_len, pt*ph*pw]
            x = ggml_reshape_4d(ctx, x, pw, ph * pt, w_len, h_len * t_len * C * N);            // [N*C*t_len*h_len, w_len, pt*ph, pw]
            x = ggml_ext_cont(runner_ctx, ggml_ext_torch_permute(runner_ctx, x, 0, 2, 1, 3));  // [N*C*t_len*h_len, pt*ph, w_len, pw]
            x = ggml_reshape_4d(ctx, x, pw * w_len, ph, pt, h_len * t_len * C * N);            // [N*C*t_len*h_len, pt, ph, w_len*pw]
            x = ggml_ext_cont(runner_ctx, ggml_ext_torch_permute(runner_ctx, x, 0, 2, 1, 3));  // [N*C*t_len*h_len, ph, pt, w_len*pw]
            x = ggml_reshape_4d(ctx, x, pw * w_len, pt, ph * h_len, t_len * C * N);            // [N*C*t_len, h_len*ph, pt, w_len*pw]
            x = ggml_ext_cont(runner_ctx, ggml_ext_torch_permute(runner_ctx, x, 0, 2, 1, 3));  // [N*C*t_len, pt, h_len*ph, w_len*pw]
            x = ggml_reshape_4d(ctx, x, pw * w_len, ph * h_len, pt * t_len, C * N);            // [N*C, t_len*pt, h_len*ph, w_len*pw]
            return x;
        }

        ggml_tensor* forward_orig(GGMLRunnerContext* ctx,
                                  ggml_tensor* x,
                                  ggml_tensor* timestep,
                                  ggml_tensor* context,
                                  ggml_tensor* pe,
                                  int64_t N = 1) {
            int pt = std::get<0>(config.patch_size);
            int ph = std::get<1>(config.patch_size);
            int pw = std::get<2>(config.patch_size);

            // x: [W, H, T, C, N] (ggml) — video latent
            int W = (int)x->ne[0];
            int H = (int)x->ne[1];
            int T = (int)x->ne[2];
            int C = (int)x->ne[3];

            x        = pad_to_patch_size(ctx->ggml_ctx, x);
            int padW = (int)x->ne[0];
            int padH = (int)x->ne[1];

            // Patch embed via Conv3d
            auto patch_embedding = std::dynamic_pointer_cast<Conv3d>(blocks["patch_embedding"]);
            x                    = patch_embedding->forward(ctx, x);  // ggml: [w_len, h_len, t_len, dim*N]

            int t_len = T / pt;
            int h_len = padH / ph;
            int w_len = padW / pw;

            // Flatten spatial+temporal: dim must land in ne[0] for the transformer,
            // so reshape to [w*h*t, dim, N] then permute to [dim, w*h*t, N].
            x = ggml_reshape_3d(ctx->ggml_ctx, x, x->ne[0] * x->ne[1] * x->ne[2], x->ne[3] / N, N);
            x = ggml_ext_cont(ctx, ggml_ext_torch_permute(ctx, x, 1, 0, 2, 3));

            // Time + text + image embed
            auto tte = std::dynamic_pointer_cast<FastWanTimeTextImageEmbedding>(blocks["condition_embedder"]);
            auto emb = tte->forward(ctx, timestep, context);
            sd::ggml_graph_cut::mark_graph_cut(x, "fastwan.prelude", "x");

            // Transformer blocks
            for (int i = 0; i < config.num_layers; i++) {
                auto block = std::dynamic_pointer_cast<FastWanTransformerBlock>(
                    blocks["blocks." + std::to_string(i)]);
                x = block->forward(ctx, x, emb.e_proj, pe, emb.context);
                sd::ggml_graph_cut::mark_graph_cut(x, "fastwan.blocks." + std::to_string(i), "x");
            }

            // Output head: 2-component adaLN modulation
            auto norm_out = std::dynamic_pointer_cast<LayerNorm>(blocks["norm_out.norm"]);
            auto proj_out = std::dynamic_pointer_cast<Linear>(blocks["proj_out"]);

            auto modulation = params["scale_shift_table"];
            emb.e           = ggml_reshape_4d(ctx->ggml_ctx, emb.e, emb.e->ne[0], 1, emb.e->ne[1], emb.e->ne[2]);  // [N, 1, dim] or [N, T, 1, dim]
            emb.e           = ggml_repeat_4d(ctx->ggml_ctx, emb.e, emb.e->ne[0], 2, emb.e->ne[2], emb.e->ne[3]);   // [N, 2, dim] or [N, T, 2, dim]

            emb.e   = ggml_add(ctx->ggml_ctx, emb.e, modulation);  // [N, 2, dim] or [N, T, 2, dim]
            auto es = ggml_ext_chunk(ctx, emb.e, 2, 1);            // ([N, 1, dim], ...) or ([N, T, 1, dim], ...)

            x = norm_out->forward(ctx, x);
            x = ggml_add(ctx->ggml_ctx, x, modulate_mul(ctx->ggml_ctx, x, es[1]));
            x = modulate_add(ctx->ggml_ctx, x, es[0]);
            x = proj_out->forward(ctx, x);  // [out_dim*pt*ph*pw, n_tok, N]

            x = unpatchify(ctx, x, t_len, h_len, w_len);
            x = ggml_ext_slice(ctx, x, 2, 0, T);
            x = ggml_ext_slice(ctx, x, 1, 0, H);
            x = ggml_ext_slice(ctx, x, 0, 0, W);

            return x;
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             ggml_tensor* timestep,
                             ggml_tensor* context,
                             ggml_tensor* pe,
                             int64_t N = 1) {
            return forward_orig(ctx, x, timestep, context, pe, N);
        }
    };

    // -------------------------------------------------------------------------
    // FastWanRunner
    // -------------------------------------------------------------------------
    struct FastWanRunner : public DiffusionModelRunner {
    public:
        std::string desc = "fastwan";
        FastWanConfig config;
        FastWan fastwan;
        std::vector<float> pe_vec;

        FastWanRunner(ggml_backend_t backend,
                      const String2TensorStorage& tensor_storage_map      = {},
                      const std::string prefix                            = "",
                      SDVersion version                                   = VERSION_FASTWAN2_2_TI2V,
                      std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
            : DiffusionModelRunner(backend, prefix, weight_manager),
              config(FastWanConfig::detect_from_weights(tensor_storage_map, prefix)) {
            (void)version;

            if (config.num_layers == 30) {
                desc = "FastWan-TI2V-5B";
            } else {
                GGML_ABORT("invalid num_layers(%d) for fastwan", config.num_layers);
            }

            LOG_INFO("%s", desc.c_str());

            fastwan = FastWan(config);
            fastwan.init(params_ctx, tensor_storage_map, prefix);
        }

        std::string get_desc() override {
            return desc;
        }

        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors,
                               const std::string& prefix) override {
            fastwan.get_param_tensors(tensors, prefix);
        }

        ggml_cgraph* build_graph(const sd::Tensor<float>& x_tensor,
                                 const sd::Tensor<float>& timesteps_tensor,
                                 const sd::Tensor<float>& context_tensor = {}) {
            ggml_cgraph* gf = new_graph_custom(FASTWAN_GRAPH_SIZE);

            ggml_tensor* x         = make_input(x_tensor);
            ggml_tensor* timesteps = make_input(timesteps_tensor);
            ggml_tensor* context   = make_optional_input(context_tensor);

            pe_vec      = Rope::gen_wan_pe(static_cast<int>(x->ne[2]),
                                           static_cast<int>(x->ne[1]),
                                           static_cast<int>(x->ne[0]),
                                           std::get<0>(config.patch_size),
                                           std::get<1>(config.patch_size),
                                           std::get<2>(config.patch_size),
                                           1,
                                           config.theta,
                                           config.axes_dim);
            int pos_len = static_cast<int>(pe_vec.size() / config.axes_dim_sum / 2);
            auto pe     = ggml_new_tensor_4d(compute_ctx, GGML_TYPE_F32, 2, 2, config.axes_dim_sum / 2, pos_len);
            set_backend_tensor_data(pe, pe_vec.data());

            auto runner_ctx  = get_context();
            ggml_tensor* out = fastwan.forward(&runner_ctx, x, timesteps, context, pe);

            ggml_build_forward_expand(gf, out);
            return gf;
        }

        sd::Tensor<float> compute(int n_threads,
                                  const sd::Tensor<float>& x,
                                  const sd::Tensor<float>& timesteps,
                                  const sd::Tensor<float>& context = {}) {
            auto get_graph = [&]() -> ggml_cgraph* {
                return build_graph(x, timesteps, context);
            };
            return restore_trailing_singleton_dims(GGMLRunner::compute(get_graph, n_threads, false), x.dim());
        }

        sd::Tensor<float> compute(int n_threads,
                                  const DiffusionParams& diffusion_params) override {
            GGML_ASSERT(diffusion_params.x != nullptr);
            GGML_ASSERT(diffusion_params.timesteps != nullptr);
            return compute(n_threads,
                           *diffusion_params.x,
                           *diffusion_params.timesteps,
                           tensor_or_empty(diffusion_params.context));
        }
    };

}  // namespace FASTWAN

#endif  // __SD_MODEL_DIFFUSION_FASTWAN_HPP__
