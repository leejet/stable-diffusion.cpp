#ifndef __SD_MODEL_VAE_TURBO_VAED_HPP__
#define __SD_MODEL_VAE_TURBO_VAED_HPP__

#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "model/vae/ltx_vae.hpp"
#include "model/vae/vae.hpp"
#include "model/vae/wan_vae.hpp"
#include "model_loader.h"

// AMD HummingbirdXT TurboVAED decoder (AutoencoderKLTurboVAED / TurboVAEDDecoder3d).
// Decode-only, non-causal, whole-clip: decodes Wan2.2 TI2V latents (z=48, 16x spatial /
// 4x temporal) with depthwise-separable convs + pixel-shuffle upsampling. Ported from
// U:/hummingbird_vae.py; architecture verified against the wan22_v1_tiling_16_12 weights.
namespace TURBOVAED {

    // RMSNorm over the channel dim (torch dim=1 / ggml ne3), no affine, eps=1e-8.
    // Reuses the same permute/rms/permute pattern as LTXVAE::PixelNorm3D.
    static inline ggml_tensor* rms_norm_channel(ggml_context* ctx, ggml_tensor* x, float eps = 1e-8f) {
        auto h = ggml_ext_cont(ctx, ggml_permute(ctx, x, 1, 2, 3, 0));  // [C, W, H, T]
        h      = ggml_rms_norm(ctx, h, eps);
        h      = ggml_ext_cont(ctx, ggml_permute(ctx, h, 3, 0, 1, 2));  // [W, H, T, C]
        return h;
    }

    // Replicate-pad `pad` frames on both temporal ends. x: [W, H, T, C].
    static inline ggml_tensor* temporal_replicate_pad(ggml_context* ctx, ggml_tensor* x, int pad) {
        if (pad <= 0) {
            return x;
        }
        auto first = ggml_ext_slice(ctx, x, 2, 0, 1);
        auto left  = first;
        for (int i = 1; i < pad; i++) {
            left = ggml_concat(ctx, left, first, 2);
        }
        x          = ggml_concat(ctx, left, x, 2);
        auto last  = ggml_ext_slice(ctx, x, 2, x->ne[2] - 1, x->ne[2]);
        auto right = last;
        for (int i = 1; i < pad; i++) {
            right = ggml_concat(ctx, right, last, 2);
        }
        x = ggml_concat(ctx, x, right, 2);
        return x;
    }

    // TurboVAED pixel-shuffle upsampler (depth-to-space).
    // Input x: [W, H, T, Cc] with Cc = C_in * s0 * r * r and the diffusers channel
    // ordering c = co*(s0*r*r) + hf*(s0*r) + wf*s0 + tf  (co slowest, tf fastest).
    // Output: [W*r, H*r, T*s0 - (drop_first ? s0-1 : 0), C_in].
    // NOTE: this ordering differs from LTXVAE::depth_to_space_3d (co, tf, hf, wf), so
    // that helper cannot be reused. Derived by hand; validated by CPU parity test.
    static inline ggml_tensor* depth_to_space_turbo(ggml_context* ctx,
                                                    ggml_tensor* x,
                                                    int64_t C_in,
                                                    int s0,
                                                    int r,
                                                    bool drop_first) {
        const int64_t W  = x->ne[0];
        const int64_t H  = x->ne[1];
        const int64_t T  = x->ne[2];
        const int64_t Cc = x->ne[3];

        // ---- temporal upsample (factor s0) ----
        ggml_tensor* xt;
        int64_t Tp;
        int64_t C1;
        if (s0 > 1) {
            C1 = Cc / s0;
            // [W,H,T,Cc] -> [W*H, T, s0(tf), C1]
            x = ggml_reshape_4d(ctx, x, W * H, T, s0, C1);
            // -> [W*H, s0, T, C1]
            x = ggml_ext_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
            // merge (s0, T) -> Tp = t*s0 + tf ; split (W*H) -> [W, H, Tp, C1]
            xt = ggml_reshape_4d(ctx, x, W, H, s0 * T, C1);
            Tp = s0 * T;
        } else {
            xt = x;
            Tp = T;
            C1 = Cc;
        }

        // ---- spatial pixel shuffle (factor r), C1 = co*r*r + hf*r + wf ----
        // WIDTH expand
        auto s = ggml_reshape_4d(ctx, xt, W, H * Tp, r, r * C_in);      // [W, H*Tp, wf, hf*co]
        s      = ggml_ext_cont(ctx, ggml_permute(ctx, s, 1, 2, 0, 3));  // [wf, W, H*Tp, hf*co]
        s      = ggml_reshape_4d(ctx, s, W * r, H * Tp, r * C_in, 1);   // [W*r, H*Tp, hf*co]

        // HEIGHT expand
        s = ggml_reshape_4d(ctx, s, W * r * H, Tp, r, C_in);       // [W*r*H, Tp, hf, co]
        s = ggml_ext_cont(ctx, ggml_permute(ctx, s, 0, 1, 3, 2));  // [W*r*H, Tp, co, hf]
        s = ggml_reshape_4d(ctx, s, W * r * H, Tp * C_in, r, 1);   // [W*r*H, Tp*co, hf]
        s = ggml_reshape_4d(ctx, s, W * r, H, Tp * C_in, r);       // [W*r, H, Tp*co, hf]
        s = ggml_ext_cont(ctx, ggml_permute(ctx, s, 0, 2, 3, 1));  // [W*r, hf, H, Tp*co]
        s = ggml_reshape_4d(ctx, s, W * r, H * r, Tp * C_in, 1);   // [W*r, H*r, Tp*co]
        s = ggml_reshape_4d(ctx, s, W * r, H * r, Tp, C_in);       // [W*r, H*r, Tp, co]

        if (drop_first && s0 > 1) {
            s = ggml_ext_slice(ctx, s, 2, s0 - 1, Tp);
        }
        return s;
    }

    // Depthwise 3D conv (groups=C). Weight stored collapsed as [kw, kh, kd, C] (5D->4D
    // safetensors collapse of torch [C,1,kd,kh,kw]). Decomposed as a sum over kd temporal
    // taps of ggml_conv_2d_dw_direct on temporally-replicate-padded, spatially-padded input.
    class DepthwiseConv3d : public GGMLBlock {
    protected:
        int64_t channels;
        int kernel;

        void init_params(ggml_context* ctx,
                         const String2TensorStorage& tensor_storage_map = {},
                         const std::string prefix                       = "") override {
            params["weight"] = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kernel, kernel, kernel, channels);
            params["bias"]   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, channels);
        }

    public:
        DepthwiseConv3d(int64_t channels, int kernel)
            : channels(channels), kernel(kernel) {}

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto c           = ctx->ggml_ctx;
            const int pad_t  = (kernel - 1) / 2;
            const int pad_s  = kernel / 2;
            ggml_tensor* w   = params["weight"];  // [kw, kh, kd, C]
            ggml_tensor* b   = params["bias"];    // [C]
            const int64_t T  = x->ne[2];
            auto xp          = temporal_replicate_pad(c, x, pad_t);  // [W, H, T+2*pad_t, C]
            ggml_tensor* acc = nullptr;
            for (int tau = 0; tau < kernel; tau++) {
                auto xt = ggml_ext_slice(c, xp, 2, tau, tau + T);               // [W, H, T, C]
                xt      = ggml_cont(c, ggml_permute(c, xt, 0, 1, 3, 2));        // [W, H, C, T]
                auto wt = ggml_cont(c, ggml_ext_slice(c, w, 2, tau, tau + 1));  // [kw, kh, 1, C]
                ggml_tensor* y;
                if (ctx->conv2d_direct_enabled) {
                    y = ggml_conv_2d_dw_direct(c, wt, xt, 1, 1, pad_s, pad_s, 1, 1);
                } else {
                    y = ggml_conv_2d_dw(c, wt, xt, 1, 1, pad_s, pad_s, 1, 1);
                }
                acc = acc ? ggml_add(c, acc, y) : y;
            }
            acc = ggml_cont(c, ggml_permute(c, acc, 0, 1, 3, 2));  // [W, H, T, C]
            acc = ggml_add(c, acc, ggml_reshape_4d(c, b, 1, 1, 1, channels));
            return acc;
        }
    };

    // Depthwise-separable Conv3d: depthwise (kxkxk) then pointwise (1x1x1). in == out.
    class DWSepConv3d : public GGMLBlock {
    public:
        DWSepConv3d(int64_t channels, int kernel) {
            blocks["depthwise_conv"] = std::make_shared<DepthwiseConv3d>(channels, kernel);
            blocks["pointwise_conv"] = std::make_shared<Conv3d>(channels, channels,
                                                                std::tuple<int, int, int>{1, 1, 1});
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto dw = std::dynamic_pointer_cast<DepthwiseConv3d>(blocks["depthwise_conv"]);
            auto pw = std::dynamic_pointer_cast<Conv3d>(blocks["pointwise_conv"]);
            x       = dw->forward(ctx, x);
            x       = pw->forward(ctx, x);
            return x;
        }
    };

    // 1x1x1 pointwise Conv3d wrapper. Kept as a separate block so its weight lives at
    // `conv_shortcut.conv.{weight,bias}` in the safetensors file (matching diffusers'
    // TurboVAEDCausalConv3d layout), and to avoid LTXVAE::CausalConv3d's k=1 bug where
    // the non-causal path unconditionally concats 1 replicated frame per temporal side.
    class PointwiseConv3d : public GGMLBlock {
    public:
        PointwiseConv3d(int64_t in_ch, int64_t out_ch) {
            blocks["conv"] = std::make_shared<Conv3d>(in_ch, out_ch,
                                                      std::tuple<int, int, int>{1, 1, 1});
        }
        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            return std::dynamic_pointer_cast<Conv3d>(blocks["conv"])->forward(ctx, x);
        }
    };

    // Resnet block. norm1 -> (ReLU if upsampler-modified else SiLU) -> conv1 ->
    // norm2 -> SiLU -> conv2 -> + shortcut. norms are RMSNorm over channel (eps=1e-8).
    // When in != out: shortcut = LayerNorm(affine, eps=1e-6) over channel + 1x1 conv.
    // conv is DWSep (dw blocks) or CausalConv3d k=3 (plain blocks).
    class TurboResnet3d : public GGMLBlock {
    protected:
        int64_t in_ch;
        int64_t out_ch;
        bool is_dw;
        bool upsampler_modified;
        int dw_kernel;

    public:
        TurboResnet3d(int64_t in_ch, int64_t out_ch, bool is_dw, bool upsampler_modified, int dw_kernel)
            : in_ch(in_ch), out_ch(out_ch), is_dw(is_dw), upsampler_modified(upsampler_modified), dw_kernel(dw_kernel) {
            if (is_dw) {
                blocks["conv1"] = std::make_shared<DWSepConv3d>(in_ch, dw_kernel);
                blocks["conv2"] = std::make_shared<DWSepConv3d>(out_ch, dw_kernel);
            } else {
                blocks["conv1"] = std::make_shared<LTXVAE::CausalConv3d>(in_ch, out_ch, 3);
                blocks["conv2"] = std::make_shared<LTXVAE::CausalConv3d>(out_ch, out_ch, 3);
            }
            if (in_ch != out_ch) {
                blocks["norm3"]         = std::make_shared<LayerNorm>(in_ch, 1e-6f, true, true);
                blocks["conv_shortcut"] = std::make_shared<PointwiseConv3d>(in_ch, out_ch);
            }
        }

        ggml_tensor* conv_forward(GGMLRunnerContext* ctx, const std::string& name, ggml_tensor* x) {
            if (is_dw) {
                return std::dynamic_pointer_cast<DWSepConv3d>(blocks[name])->forward(ctx, x);
            }
            return std::dynamic_pointer_cast<LTXVAE::CausalConv3d>(blocks[name])->forward(ctx, x, false);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto c = ctx->ggml_ctx;

            auto h = rms_norm_channel(c, x);
            h      = upsampler_modified ? ggml_relu(c, h) : ggml_silu(c, h);
            h      = conv_forward(ctx, "conv1", h);
            h      = rms_norm_channel(c, h);
            h      = ggml_silu(c, h);
            h      = conv_forward(ctx, "conv2", h);

            ggml_tensor* res = x;
            if (in_ch != out_ch) {
                auto norm3    = std::dynamic_pointer_cast<LayerNorm>(blocks["norm3"]);
                auto shortcut = std::dynamic_pointer_cast<PointwiseConv3d>(blocks["conv_shortcut"]);
                auto r        = ggml_ext_cont(c, ggml_permute(c, x, 1, 2, 3, 0));  // [C, W, H, T]
                r             = norm3->forward(ctx, r);
                r             = ggml_ext_cont(c, ggml_permute(c, r, 3, 0, 1, 2));  // [W, H, T, C]
                res           = shortcut->forward(ctx, r);
            }
            return ggml_add(c, h, res);
        }
    };

    // 3D upsampler: CausalConv3d(in -> in*s0*r*r) then TurboVAED pixel-shuffle.
    class TurboUpsampler3d : public GGMLBlock {
    protected:
        int64_t in_ch;
        int s0;
        int r;

    public:
        TurboUpsampler3d(int64_t in_ch, int s0, int r)
            : in_ch(in_ch), s0(s0), r(r) {
            blocks["conv"] = std::make_shared<LTXVAE::CausalConv3d>(in_ch, in_ch * s0 * r * r, 3);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto conv = std::dynamic_pointer_cast<LTXVAE::CausalConv3d>(blocks["conv"]);
            x         = conv->forward(ctx, x, false);
            x         = depth_to_space_turbo(ctx->ggml_ctx, x, in_ch, s0, r, /*drop_first*/ true);
            return x;
        }
    };

    // Per-frame 2D upsampler: Conv2d(C->C, k=3) then pixel-shuffle x2 (C/4). patch_size=2.
    class TurboConv2dSplitUpsampler : public GGMLBlock {
    protected:
        int64_t in_ch;

    public:
        TurboConv2dSplitUpsampler(int64_t in_ch)
            : in_ch(in_ch) {
            blocks["conv"] = std::make_shared<Conv2d>(in_ch, in_ch,
                                                      std::pair<int, int>{3, 3},
                                                      std::pair<int, int>{1, 1},
                                                      std::pair<int, int>{1, 1});
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto c    = ctx->ggml_ctx;
            auto conv = std::dynamic_pointer_cast<Conv2d>(blocks["conv"]);
            x         = ggml_cont(c, ggml_permute(c, x, 0, 1, 3, 2));  // [W, H, C, T] (T as batch)
            x         = conv->forward(ctx, x);
            x         = ggml_cont(c, ggml_permute(c, x, 0, 1, 3, 2));  // [W, H, T, C]
            x         = depth_to_space_turbo(c, x, in_ch / 4, /*s0*/ 1, /*r*/ 2, /*drop_first*/ false);
            return x;
        }
    };

    // A decoder block: optional conv_in resnet (when in != out) -> optional upsampler ->
    // main resnets. Also used for the mid_block (no conv_in, no upsampler, no modification).
    class TurboUpBlock3d : public GGMLBlock {
    protected:
        bool has_conv_in;
        bool has_upsampler;
        bool is_dw;
        int64_t in_ch;
        int64_t out_ch;
        int num_resnets;
        int s0;
        int r;
        int dw_kernel;

    public:
        TurboUpBlock3d(bool has_conv_in,
                       bool has_upsampler,
                       bool is_dw,
                       int64_t in_ch,
                       int64_t out_ch,
                       int num_resnets,
                       int s0,
                       int r,
                       int dw_kernel)
            : has_conv_in(has_conv_in), has_upsampler(has_upsampler), is_dw(is_dw), in_ch(in_ch), out_ch(out_ch), num_resnets(num_resnets), s0(s0), r(r), dw_kernel(dw_kernel) {
            if (has_conv_in) {
                // Reference TurboVAEDUpBlock3d.__init__ never passes is_upsampler_modified to
                // conv_in's resnet (only to the per-layer `resnets` list below) — it always
                // defaults to False (SiLU-first), regardless of has_upsampler.
                // Name conversion maps this transition block from `conv_in` to `conv1`.
                blocks["conv1"] = std::make_shared<TurboResnet3d>(in_ch, out_ch, is_dw, false, dw_kernel);
            }
            if (has_upsampler) {
                blocks["upsamplers.0"] = std::make_shared<TurboUpsampler3d>(out_ch, s0, r);
            }
            for (int i = 0; i < num_resnets; i++) {
                blocks["resnets." + std::to_string(i)] =
                    std::make_shared<TurboResnet3d>(out_ch, out_ch, is_dw, has_upsampler, dw_kernel);
            }
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            if (has_conv_in) {
                x = std::dynamic_pointer_cast<TurboResnet3d>(blocks["conv1"])->forward(ctx, x);
            }
            if (has_upsampler) {
                x = std::dynamic_pointer_cast<TurboUpsampler3d>(blocks["upsamplers.0"])->forward(ctx, x);
            }
            for (int i = 0; i < num_resnets; i++) {
                x = std::dynamic_pointer_cast<TurboResnet3d>(blocks["resnets." + std::to_string(i)])->forward(ctx, x);
            }
            return x;
        }
    };

    struct TurboBlockConfig {
        bool is_dw         = false;
        bool has_conv_in   = false;
        bool has_upsampler = false;
        int64_t in_ch      = 0;
        int64_t out_ch     = 0;
        int num_resnets    = 0;
        int s0             = 1;
        int r              = 1;
        int dw_kernel      = 3;
    };

    struct TurboVAEDConfig {
        int64_t latent_ch = 48;
        int64_t mid_ch    = 512;
        bool mid_is_dw    = true;
        int mid_resnets   = 4;
        int dw_kernel     = 5;
        std::vector<TurboBlockConfig> up_blocks;
        bool has_upsampler2d   = true;
        int64_t upsampler2d_ch = 32;
        int64_t conv_out_in    = 8;

        static TurboVAEDConfig detect_from_weights(const String2TensorStorage& tsm) {
            auto ne_of = [&](const std::string& suffix, int idx) -> int64_t {
                for (const auto& kv : tsm) {
                    if (ends_with(kv.first, suffix)) {
                        return kv.second.ne[idx];
                    }
                }
                return -1;
            };
            auto exists = [&](const std::string& suffix) -> bool {
                for (const auto& kv : tsm) {
                    if (ends_with(kv.first, suffix)) {
                        return true;
                    }
                }
                return false;
            };

            TurboVAEDConfig cfg;
            cfg.mid_ch    = ne_of("conv_in.conv.bias", 0);
            cfg.latent_ch = ne_of("conv_in.conv.weight", 3) / cfg.mid_ch;
            cfg.mid_is_dw = exists("mid_block.resnets.0.conv1.depthwise_conv.weight");
            cfg.dw_kernel = cfg.mid_is_dw ? (int)ne_of("mid_block.resnets.0.conv1.depthwise_conv.weight", 0) : 5;

            cfg.mid_resnets = 0;
            while (exists("mid_block.resnets." + std::to_string(cfg.mid_resnets) + ".conv1.pointwise_conv.weight") ||
                   exists("mid_block.resnets." + std::to_string(cfg.mid_resnets) + ".conv1.conv.weight")) {
                cfg.mid_resnets++;
            }

            for (int i = 0;; i++) {
                const std::string ub = "up_blocks." + std::to_string(i) + ".";
                bool dw              = exists(ub + "resnets.0.conv1.depthwise_conv.weight");
                bool plain           = exists(ub + "resnets.0.conv1.conv.weight");
                if (!dw && !plain) {
                    break;
                }
                TurboBlockConfig bc;
                bc.is_dw       = dw;
                bc.dw_kernel   = dw ? cfg.dw_kernel : 3;
                bc.has_conv_in = exists(ub + "conv1.conv1.conv.weight") ||
                                 exists(ub + "conv1.conv1.pointwise_conv.weight");

                bc.num_resnets = 0;
                while (exists(ub + "resnets." + std::to_string(bc.num_resnets) + ".conv1.pointwise_conv.weight") ||
                       exists(ub + "resnets." + std::to_string(bc.num_resnets) + ".conv1.conv.weight")) {
                    bc.num_resnets++;
                }

                // out channels from a main resnet's conv2 bias
                bc.out_ch = dw ? ne_of(ub + "resnets.0.conv2.pointwise_conv.bias", 0)
                               : ne_of(ub + "resnets.0.conv2.conv.bias", 0);

                if (bc.has_conv_in) {
                    int64_t sc_ne3 = ne_of(ub + "conv1.conv_shortcut.conv.weight", 3);
                    bc.in_ch       = sc_ne3 / bc.out_ch;
                } else {
                    bc.in_ch = bc.out_ch;
                }

                bc.has_upsampler = exists(ub + "upsamplers.0.conv.conv.weight");
                if (bc.has_upsampler) {
                    int64_t up_out = ne_of(ub + "upsamplers.0.conv.conv.bias", 0);
                    int64_t ratio  = up_out / bc.out_ch;
                    if (ratio == 8) {
                        bc.s0 = 2;
                        bc.r  = 2;
                    } else if (ratio == 4) {
                        bc.s0 = 1;
                        bc.r  = 2;
                    } else {
                        GGML_ABORT("TurboVAED: unexpected upsampler channel ratio %lld", (long long)ratio);
                    }
                }
                cfg.up_blocks.push_back(bc);
            }

            cfg.has_upsampler2d = exists("upsampler2d_1.conv.weight");
            if (cfg.has_upsampler2d) {
                cfg.upsampler2d_ch = ne_of("upsampler2d_1.conv.bias", 0);
            }
            cfg.conv_out_in = ne_of("conv_out.conv.weight", 3) / ne_of("conv_out.conv.bias", 0);
            return cfg;
        }
    };

    class TurboVAEDDecoder : public GGMLBlock {
    protected:
        TurboVAEDConfig cfg;

    public:
        TurboVAEDDecoder() = default;

        explicit TurboVAEDDecoder(const TurboVAEDConfig& cfg)
            : cfg(cfg) {
            blocks["conv_in"]   = std::make_shared<LTXVAE::CausalConv3d>(cfg.latent_ch, cfg.mid_ch, 3);
            blocks["mid_block"] = std::make_shared<TurboUpBlock3d>(
                false, false, cfg.mid_is_dw, cfg.mid_ch, cfg.mid_ch, cfg.mid_resnets, 1, 1, cfg.dw_kernel);
            for (size_t i = 0; i < cfg.up_blocks.size(); i++) {
                const auto& bc                           = cfg.up_blocks[i];
                blocks["up_blocks." + std::to_string(i)] = std::make_shared<TurboUpBlock3d>(
                    bc.has_conv_in, bc.has_upsampler, bc.is_dw, bc.in_ch, bc.out_ch,
                    bc.num_resnets, bc.s0, bc.r, bc.dw_kernel);
            }
            if (cfg.has_upsampler2d) {
                blocks["upsampler2d_1"] = std::make_shared<TurboConv2dSplitUpsampler>(cfg.upsampler2d_ch);
            }
            blocks["conv_out"] = std::make_shared<LTXVAE::CausalConv3d>(cfg.conv_out_in, 3, 3);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* z) {
            auto c        = ctx->ggml_ctx;
            auto conv_in  = std::dynamic_pointer_cast<LTXVAE::CausalConv3d>(blocks["conv_in"]);
            auto mid      = std::dynamic_pointer_cast<TurboUpBlock3d>(blocks["mid_block"]);
            auto conv_out = std::dynamic_pointer_cast<LTXVAE::CausalConv3d>(blocks["conv_out"]);

            auto x = conv_in->forward(ctx, z, false);
            x      = mid->forward(ctx, x);
            for (size_t i = 0; i < cfg.up_blocks.size(); i++) {
                x = std::dynamic_pointer_cast<TurboUpBlock3d>(blocks["up_blocks." + std::to_string(i)])->forward(ctx, x);
            }

            if (cfg.has_upsampler2d) {
                x       = rms_norm_channel(c, x);
                x       = ggml_silu(c, x);
                auto up = std::dynamic_pointer_cast<TurboConv2dSplitUpsampler>(blocks["upsampler2d_1"]);
                x       = up->forward(ctx, x);
            }

            x = rms_norm_channel(c, x);
            x = ggml_silu(c, x);
            x = conv_out->forward(ctx, x, false);
            // Decoder pipeline uses ggml layout [W, H, T, C] internally. The base VAE
            // caller (tensor_to_sd_image / preprocessing_tensor_frame_to_sd_image) expects
            // a 4D output as [W, H, C, T] (channel on axis 2, frames on axis 3), matching
            // the WanVAE decoder convention. Swap T<->C once at the graph tail.
            x = ggml_cont(c, ggml_permute(c, x, 0, 1, 3, 2));
            return x;
        }
    };

    struct TurboVAEDRunner : public VAE {
        float scale_factor = 1.0f;
        TurboVAEDConfig cfg;
        TurboVAEDDecoder decoder;

        // Temporal tiling: decode-only, non-causal replicate-pad — chunks the latent along
        // the T axis, decodes each independently, and blends outputs linearly in the
        // per-chunk overlap region. Defaults match AMD's HummingbirdXT `_tiling_16_12`
        // recipe: block=16 latent frames, overlap=4 latent frames (stride=12). Trade-off:
        // smaller block → smaller compute buffer, but more seam blending (a chunk's
        // boundary frames drift from the un-chunked reference by a few output frames
        // because the drop_first slice in the temporal upsamplers behaves differently at
        // chunk boundaries vs interior). Overlap blend absorbs that drift.
        int t_block_size = 16;
        int t_overlap    = 4;

        TurboVAEDRunner(ggml_backend_t backend,
                        const String2TensorStorage& tensor_storage_map      = {},
                        const std::string prefix                            = "",
                        SDVersion version                                   = VERSION_WAN2_2_TI2V,
                        std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
            : VAE(version, backend, prefix, weight_manager) {
            cfg     = TurboVAEDConfig::detect_from_weights(tensor_storage_map);
            decoder = TurboVAEDDecoder(cfg);
            decoder.init(params_ctx, tensor_storage_map, prefix);
        }

        std::string get_desc() override {
            return "turbo_vaed";
        }

        bool supports_temporal_tiling(VAETemporalDirection direction) const override {
            return direction == VAETemporalDirection::DECODE;
        }

        int get_default_temporal_tile_frames(VAETemporalDirection direction) const override {
            return direction == VAETemporalDirection::DECODE ? t_block_size : 1;
        }

        int get_default_temporal_tile_overlap(VAETemporalDirection direction) const override {
            return direction == VAETemporalDirection::DECODE ? t_overlap : 0;
        }

        int get_temporal_tile_output_scale(VAETemporalDirection direction) const override {
            return direction == VAETemporalDirection::DECODE ? temporal_scale() : 1;
        }

        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors) override {
            decoder.get_param_tensors(tensors, weight_prefix);
        }

        sd::Tensor<float> vae_output_to_latents(const sd::Tensor<float>& vae_output, std::shared_ptr<RNG> rng) override {
            SD_UNUSED(rng);
            return vae_output;
        }

        // Wan2.2 48-channel de-norm (identical constants to WanVAERunner::get_latents_mean_std).
        // The file's bundled latents_mean/latents_std are identity and intentionally not used.
        sd::Tensor<float> diffusion_to_vae_latents(const sd::Tensor<float>& latents) override {
            // Locate the channel axis positionally: video latents are [W, H, T, C] (dim 4)
            // or [W, H, T, C, B] (dim 5), so the channel axis is 3 either way. Searching for
            // "the dim of size 48" instead aliases a spatial extent of 48 latent units
            // (= 768 px), which applies the per-channel stats along H or W and stripes the
            // decode along the other axis -- the 1024x768 / 768x1024 corruption.
            GGML_ASSERT(latents.dim() >= 4);
            const int channel_dim = 3;
            GGML_ASSERT(latents.shape()[static_cast<size_t>(channel_dim)] == 48);
            std::vector<int64_t> stats_shape(static_cast<size_t>(latents.dim()), 1);
            stats_shape[static_cast<size_t>(channel_dim)] = 48;

            auto mean_tensor = sd::Tensor<float>::from_vector({-0.2289f, -0.0052f, -0.1323f, -0.2339f, -0.2799f, 0.0174f, 0.1838f, 0.1557f,
                                                               -0.1382f, 0.0542f, 0.2813f, 0.0891f, 0.1570f, -0.0098f, 0.0375f, -0.1825f,
                                                               -0.2246f, -0.1207f, -0.0698f, 0.5109f, 0.2665f, -0.2108f, -0.2158f, 0.2502f,
                                                               -0.2055f, -0.0322f, 0.1109f, 0.1567f, -0.0729f, 0.0899f, -0.2799f, -0.1230f,
                                                               -0.0313f, -0.1649f, 0.0117f, 0.0723f, -0.2839f, -0.2083f, -0.0520f, 0.3748f,
                                                               0.0152f, 0.1957f, 0.1433f, -0.2944f, 0.3573f, -0.0548f, -0.1681f, -0.0667f});
            mean_tensor.reshape_(stats_shape);
            auto std_tensor = sd::Tensor<float>::from_vector({0.4765f, 1.0364f, 0.4514f, 1.1677f, 0.5313f, 0.4990f, 0.4818f, 0.5013f,
                                                              0.8158f, 1.0344f, 0.5894f, 1.0901f, 0.6885f, 0.6165f, 0.8454f, 0.4978f,
                                                              0.5759f, 0.3523f, 0.7135f, 0.6804f, 0.5833f, 1.4146f, 0.8986f, 0.5659f,
                                                              0.7069f, 0.5338f, 0.4889f, 0.4917f, 0.4069f, 0.4999f, 0.6866f, 0.4093f,
                                                              0.5709f, 0.6065f, 0.6415f, 0.4944f, 0.5726f, 1.2042f, 0.5458f, 1.6887f,
                                                              0.3971f, 1.0600f, 0.3943f, 0.5537f, 0.5444f, 0.4089f, 0.7468f, 0.7744f});
            std_tensor.reshape_(stats_shape);
            return (latents * std_tensor) / scale_factor + mean_tensor;
        }

        sd::Tensor<float> vae_to_diffusion_latents(const sd::Tensor<float>& latents) override {
            SD_UNUSED(latents);
            GGML_ABORT("TurboVAED is decode-only; vae_to_diffusion_latents unsupported");
        }

        bool can_encode() const override { return false; }

        int get_encoder_output_channels(int input_channels) {
            SD_UNUSED(input_channels);
            GGML_ABORT("TurboVAED is decode-only; encode unsupported");
        }

        ggml_cgraph* build_graph(const sd::Tensor<float>& z_tensor, bool decode_graph) {
            GGML_ASSERT(decode_graph);
            ggml_cgraph* gf = new_graph_custom(10240 * z_tensor.shape()[2]);
            ggml_tensor* z  = make_input(z_tensor);

            auto runner_ctx  = get_context();
            ggml_tensor* out = decoder.forward(&runner_ctx, z);

            ggml_build_forward_expand(gf, out);
            return gf;
        }

        sd::Tensor<float> _compute(const int n_threads,
                                   const sd::Tensor<float>& z,
                                   bool decode_graph) override {
            GGML_ASSERT(decode_graph);
            // Strip trailing batch dim if present: some pipelines pass [W,H,T,C,N=1].
            const sd::Tensor<float> z4 = (z.dim() == 5 && z.shape()[4] == 1) ? z.squeeze(4) : z;
            GGML_ASSERT(z4.dim() == 4);
            // TurboVAED decoder ops assume ggml shape [W, H, T, C] (ne0..ne3). No batch
            // unsqueeze — a WanVAE-style unsqueeze(2) would collapse T and C into ne3
            // via make_ggml_tensor's dim==5 merge rule and destroy the channel axis.
            sd::Tensor<float> result = compute_single(n_threads, z4);
            if (result.empty()) {
                return result;
            }
            // The decoder's graph-tail permute returns [W, H, C, T]. Video consumers
            // (decode_video_outputs / tensor_to_sd_image) expect the WanVAE/LTX video
            // convention: 5D [W, H, T, C, N=1] (frame axis at ne2, batch dim restored).
            return result.permute({0, 1, 3, 2}).unsqueeze(4);
        }

        sd::Tensor<float> compute_single(const int n_threads, const sd::Tensor<float>& z, bool auto_runner_end = true) {
            auto get_graph = [&]() -> ggml_cgraph* {
                return build_graph(z, true);
            };
            auto result = GGMLRunner::compute(get_graph, n_threads, auto_runner_end);
            if (!result.has_value()) {
                return {};
            }
            return std::move(*result);
        }

        // Total temporal upscale factor: product of s0 over up_blocks that have an
        // upsampler. For TurboVAED v1 (s0 = 2, 2, 1) this is 4 — matching Wan2.2 TI2V's
        // 4x temporal expansion. The absolute output position of a chunk starting at
        // latent frame k is temporal_scale * k, which — combined with the last chunk's
        // 4*T_lat - 3 output size — yields the correct total 4*T_lat_full - 3 with each
        // pair of adjacent chunks overlapping by (temporal_upscale(chunk_size) -
        // temporal_scale*stride) output frames.
        int temporal_scale() const {
            int s = 1;
            for (const auto& bc : cfg.up_blocks) {
                if (bc.has_upsampler) {
                    s *= bc.s0;
                }
            }
            return s;
        }

        // Number of output frames a single-chunk decode produces given T_lat input frames.
        // Sequentially applies each upsampler's temporal effect: T := s0*T - (s0-1).
        int temporal_upscale(int T_lat) const {
            int T = T_lat;
            for (const auto& bc : cfg.up_blocks) {
                if (bc.has_upsampler && bc.s0 > 1) {
                    T = bc.s0 * T - (bc.s0 - 1);
                }
            }
            return T;
        }

        sd::Tensor<float> compute_temporal_tiled(int n_threads,
                                                 const sd::Tensor<float>& z,
                                                 const VAETemporalTilingConfig& config) {
            const int64_t T_lat = z.shape()[2];
            const int block     = std::min<int>(config.tile_frames, static_cast<int>(T_lat));
            const int overlap   = std::min<int>(config.overlap, block - 1);
            const int stride    = std::max(1, block - overlap);
            const int64_t num_chunks =
                std::max<int64_t>(1, (T_lat - overlap + stride - 1) / stride);
            const int tscale          = temporal_scale();
            const int64_t T_out_total = temporal_upscale(static_cast<int>(T_lat));

            LOG_INFO("TurboVAED temporal tiling: T_lat=%lld, block=%d, overlap=%d, stride=%d, %lld chunks, T_out=%lld",
                     (long long)T_lat, block, overlap, stride, (long long)num_chunks, (long long)T_out_total);

            sd::Tensor<float> out;
            int64_t prev_abs_start = 0;
            int64_t prev_out_T     = 0;

            for (int64_t i = 0; i < num_chunks; ++i) {
                const int64_t start = i * stride;
                const int64_t end   = std::min<int64_t>(T_lat, start + block);
                if (start >= end) {
                    break;
                }
                auto z_chunk = sd::ops::slice(z, 2, start, end);
                if (z_chunk.dim() == 5 && z_chunk.shape()[4] == 1) {
                    z_chunk = z_chunk.squeeze(4);
                }

                int64_t t_chunk_start = ggml_time_ms();
                auto chunk_out        = compute_single(n_threads, z_chunk, /*release_weights=*/false);
                int64_t t_chunk_end   = ggml_time_ms();
                if (chunk_out.empty()) {
                    LOG_ERROR("TurboVAED temporal tile %lld/%lld decode failed", (long long)(i + 1), (long long)num_chunks);
                    return {};
                }
                LOG_DEBUG("TurboVAED temporal tile %lld/%lld: latent [%lld, %lld) -> %lld output frames in %ldms",
                          (long long)(i + 1), (long long)num_chunks,
                          (long long)start, (long long)end,
                          (long long)chunk_out.shape()[3],
                          (long)(t_chunk_end - t_chunk_start));

                // Drop graph-cache state between chunks while retaining staged weights.
                free_cache_ctx_and_buffer();

                const int64_t abs_start = tscale * start;
                const int64_t chunk_T   = chunk_out.shape()[3];

                if (i == 0) {
                    std::vector<int64_t> full_shape = chunk_out.shape();
                    full_shape[3]                   = T_out_total;
                    out                             = sd::zeros<float>(full_shape);
                    sd::ops::slice_assign(&out, 3, 0, chunk_T, chunk_out);
                } else {
                    // Blend region in output space: [abs_start, prev_abs_start + prev_out_T).
                    const int64_t blend_end = std::min<int64_t>(prev_abs_start + prev_out_T, abs_start + chunk_T);
                    const int64_t blend_len = std::max<int64_t>(0, blend_end - abs_start);
                    for (int64_t j = 0; j < blend_len; ++j) {
                        const float alpha = static_cast<float>(j + 1) / static_cast<float>(blend_len + 1);
                        auto prev_frame   = sd::ops::slice(out, 3, abs_start + j, abs_start + j + 1);
                        auto new_frame    = sd::ops::slice(chunk_out, 3, j, j + 1);
                        auto blended      = prev_frame * (1.0f - alpha) + new_frame * alpha;
                        sd::ops::slice_assign(&out, 3, abs_start + j, abs_start + j + 1, blended);
                    }
                    if (chunk_T > blend_len) {
                        auto tail = sd::ops::slice(chunk_out, 3, blend_len, chunk_T);
                        sd::ops::slice_assign(&out, 3, abs_start + blend_len, abs_start + chunk_T, tail);
                    }
                }
                prev_abs_start = abs_start;
                prev_out_T     = chunk_T;
            }
            return out;
        }

        sd::Tensor<float> _compute_temporal_tiled(const int n_threads,
                                                  const sd::Tensor<float>& input,
                                                  VAETemporalDirection direction,
                                                  const VAETemporalTilingConfig& config) override {
            GGML_ASSERT(direction == VAETemporalDirection::DECODE);
            auto result = compute_temporal_tiled(n_threads, input, config);
            if (result.empty()) {
                return result;
            }
            return result.permute({0, 1, 3, 2}).unsqueeze(4);
        }

        // Decode-only parity harness (CPU): reads a diffusion-space latent [W,H,T,48] from
        // z_path, runs the full turbo decode (denorm -> decoder net -> (x/2+0.5) clamp),
        // and writes the RGB video to out_path in the load_tensor_from_file header format.
        void test(const std::string& z_path, const std::string& out_path) {
            auto z = sd::load_tensor_from_file_as_tensor<float>(z_path);
            print_sd_tensor(z, true, "turbo_z");

            auto denormed             = diffusion_to_vae_latents(z);
            sd_tiling_params_t tiling = {false, false, 0, 0, 0.5f, 0, 0, nullptr};
            // Env-driven temporal tiling for parity vs numpy on longer T_lat:
            //   SD_TURBO_PARITY_T_BLOCK=<int>, SD_TURBO_PARITY_T_OVERLAP=<int>
            // Both must be set (>0) to enable. Values are latent-frame counts.
            std::string extra;
            if (const char* pb = std::getenv("SD_TURBO_PARITY_T_BLOCK")) {
                int b = 0;
                if (parse_strict_int(pb, b) && b > 0) {
                    tiling.temporal_tiling = true;
                    extra += "temporal_tile_frames=" + std::to_string(b);
                }
            }
            if (const char* po = std::getenv("SD_TURBO_PARITY_T_OVERLAP")) {
                int o = 0;
                if (parse_strict_int(po, o) && o >= 0) {
                    tiling.temporal_tiling = true;
                    if (!extra.empty())
                        extra += ",";
                    extra += "temporal_tile_overlap=" + std::to_string(o);
                }
            }
            if (!extra.empty()) {
                tiling.extra_tiling_args = extra.c_str();
                LOG_INFO("turbo_vaed parity: enabling temporal tiling (%s)", extra.c_str());
            }

            int64_t t0 = ggml_time_ms();
            auto out   = decode(1, denormed, tiling, true);
            int64_t t1 = ggml_time_ms();
            GGML_ASSERT(!out.empty());
            print_sd_tensor(out, true, "turbo_out");
            LOG_INFO("turbo_vaed decode test done in %ldms", (long)(t1 - t0));

            std::ofstream f(out_path, std::ios::binary);
            GGML_ASSERT(f.is_open());
            int32_t n_dims = (int32_t)out.dim();
            int32_t length = 0;
            int32_t ttype  = (int32_t)GGML_TYPE_F32;
            f.write(reinterpret_cast<const char*>(&n_dims), sizeof(n_dims));
            f.write(reinterpret_cast<const char*>(&length), sizeof(length));
            f.write(reinterpret_cast<const char*>(&ttype), sizeof(ttype));
            for (int i = 0; i < n_dims; ++i) {
                int32_t d = (int32_t)out.shape()[static_cast<size_t>(i)];
                f.write(reinterpret_cast<const char*>(&d), sizeof(d));
            }
            f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.numel() * sizeof(float)));
            LOG_INFO("turbo_vaed parity output written to '%s'", out_path.c_str());
        }

        static void load_from_file_and_test(const std::string& model_path,
                                            const std::string& z_path,
                                            const std::string& out_path) {
            ggml_backend_t backend = sd_backend_cpu_init();
            auto model_mgr         = std::make_shared<ModelManager>();
            ModelLoader loader;
            if (!loader.init_from_file_and_convert_name(model_path, "vae.")) {
                LOG_ERROR("init model loader from file failed: '%s'", model_path.c_str());
                return;
            }
            auto vae = std::make_shared<TurboVAEDRunner>(backend,
                                                         loader.get_tensor_storage_map(),
                                                         "first_stage_model",
                                                         VERSION_WAN2_2_TI2V,
                                                         model_mgr);
            if (!model_mgr->set_loader(std::move(loader)) ||
                !model_mgr->register_runner_params(ModelComponent::VAE,
                                                   *vae,
                                                   ModelManager::ResidencyMode::ParamBackend,
                                                   backend,
                                                   backend) ||
                !model_mgr->validate_registered_tensors()) {
                LOG_ERROR("register turbo vae tensors with model manager failed");
                return;
            }
            LOG_INFO("turbo_vaed model loaded, running parity decode");
            vae->test(z_path, out_path);
        }
    };

}  // namespace TURBOVAED

#endif  // __SD_MODEL_VAE_TURBO_VAED_HPP__
