# How to Use

HummingbirdXT 5B TI2V is AMD's DMD-distilled
[Wan2.2-TI2V-5B](https://github.com/AMD-AGI/HummingbirdXT). It is
**not** a separate architecture: the checkpoint uses native Wan tensor names
(`blocks.{i}.self_attn.q.weight`, `blocks.{i}.modulation`, ...) with the same
shapes and the same config as vanilla Wan2.2-TI2V-5B, so it runs on the existing
Wan implementation, the Wan VAE, and the UMT5-XXL text encoder. Distillation
changes tensor *values* only.

Its own reference pipeline decodes exclusively through TurboVAED
(`vae_model=wan22_v1_tiling_16_12`, framewise, `t_block_size=16`/`t_stride=12`)
— the full Wan2.2 VAE never decodes in upstream's own scripts, and is loaded
only to encode I2V's init-latent. TurboVAED comes from the same AMD project
and decodes the same 48-channel latents, so this is the canonical VAE for both
T2V and I2V here, not an alternative.

## `--dit-format hummingbird` is required

Because the checkpoint is byte-compatible with vanilla Wan2.2-TI2V-5B — identical
key set, identical shapes, no extra or renamed tensors — there is **no signature
to detect**. Loading it without a declaration silently gives you vanilla Wan2.2
sampling behavior (euler, 50 steps, CFG), which is structurally valid and
numerically wrong. You must declare the identity:

```
--dit-format hummingbird
```

This mirrors `--vae-format`, which exists for the same reason. The flag is
validated: it is rejected with an error if the weights were *not* detected as
Wan2.2-TI2V-5B, so declaring it on an unrelated model fails loudly rather than
mis-sampling.

## Sampling behavior is forced

HummingbirdXT is a DMD (Distribution Matching Distillation) model. It runs a
fixed 3-step schedule with a re-noising update and does not use classifier-free
guidance. Once `--dit-format hummingbird` is given:

- `--sampling-method` is forced to `dmd`
- `--cfg-scale` is forced to 1.0 (the uncond pass is skipped)
- `--steps` is forced to 3 (any other value is overridden with a warning)

The schedule is hardcoded to the step labels `[1000, 750, 500]` with flow shift
10.0, following upstream's `infer/run_t2v.sh` and `infer/run_i2v.sh` (both pass
`--shift 10.0`, and both use the same three labels), giving sigmas
`[1.0, 0.967742, 0.909091]`.

`--flow-shift` has no effect on the schedule. HummingbirdXT's shift is
load-bearing, so it is pinned at 10.0 rather than left adjustable.

> One upstream quirk is deliberately not reproduced: upstream re-creates its RNG
> with `seed + 2` on every re-noise call, so its per-step noise tensor is
> bit-identical across all three steps. sd.cpp draws fresh independent noise each
> step. Output is therefore perceptually but not bit-wise comparable to upstream.

## Download weights

- Diffusion model: https://huggingface.co/amd/HummingbirdXT (`hm_2.2_5B/`)
- vae (decode, T2V and I2V) — TurboVAED, the canonical decoder for this model
    - safetensors: `wan22_v1_tiling_16_12/diffusion_pytorch_model.safetensors` from
      https://huggingface.co/AMD/HummingbirdXT (`vae/wan22_v1_tiling_16_12/`)
- vae-encoder (I2V init-latent encode only) — the full Wan2.2 VAE; TurboVAED has
  no encoder, so I2V needs this second VAE alongside TurboVAED (see the I2V
  example below)
    - safetensors: https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/blob/main/split_files/vae/wan2.2_vae.safetensors,
      or the `Wan2.2_VAE.pth` shipped in `hm_2.2_5B/`
- umt5_xxl
    - safetensors: https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/blob/main/split_files/text_encoders/umt5_xxl_fp16.safetensors
    - gguf: https://huggingface.co/city96/umt5-xxl-encoder-gguf/tree/main

Only the `hm_2.2_5B` TI2V model is supported. The XTX autoregressive long-video
model and the `sr_v3.pth` super-resolution module are not implemented.

## Hardware

The commands below reproduce the reference resolution and frame count and are
intended for a high-VRAM GPU. On an NVIDIA A100-SXM4-80GB, measured with
`--diffusion-fa --offload-to-cpu`, the canonical T2V run peaked at 63,933 MiB
(62.4 GiB) of GPU memory. The canonical I2V run peaked at 63,937 MiB
(62.4 GiB). These are observed peaks, not a minimum-card requirement; leave
headroom for the driver and other workloads. CPU/RAM usage was approximately
20.0 GiB for T2V and 21.3 GiB for I2V. The minimum-card requirement has not been
established.

## Examples

Parameters below (resolution, frame count, fps, seed) match upstream's own
`infer/run_t2v.sh` and `infer/run_i2v.sh` exactly — both scripts use the same
704x1280, 121 frames, 24 fps, seed 123.

### T2V

```
./bin/sd-cli -M vid_gen \
  --t5xxl ../models/text_encoders/umt5_xxl_fp16.safetensors \
  --diffusion-model ../models/HummingbirdXT/hm_2.2_5B/diffusion_pytorch_model.safetensors \
  --vae ../models/HummingbirdXT/vae/wan22_v1_tiling_16_12/diffusion_pytorch_model.safetensors \
  --dit-format hummingbird \
  -p "A stylish woman walks down a Tokyo street filled with warm glowing neon and animated city signage. She wears a black leather jacket, a long red dress, and black boots, and carries a black purse. She wears sunglasses and red lipstick. She walks confidently and casually. The street is damp and reflective, creating a mirror effect of the colorful lights. Many pedestrians walk about." \
  -v -W 1280 -H 704 --diffusion-fa --offload-to-cpu --video-frames 121 --fps 24 -s 123 \
  -o output.avi
```

[▶ HummingbirdXT 5B T2V (video)](../assets/hummingbird/HummingbirdXT_5B_t2v.mp4)

### I2V

TurboVAED is decode-only — it has no encoder, in either this port or the reference
`AutoencoderKLTurboVAED` (a `TurboVAEDDecoder3d` and `decode()`, nothing else).
I2V needs to *encode* the input image into an init-latent, so pairing
`--vae TurboVAED-checkpoint` with I2V needs a second, encode-capable VAE for
that step, matching upstream's own pipeline (a base full-VAE for encode, plus
`compressed_vae`/TurboVAED for all decoding):

```
./bin/sd-cli -M vid_gen \
  --t5xxl ../models/text_encoders/umt5_xxl_fp16.safetensors \
  --diffusion-model ../models/HummingbirdXT/hm_2.2_5B/diffusion_pytorch_model.safetensors \
  --vae ../models/HummingbirdXT/vae/wan22_v1_tiling_16_12/diffusion_pytorch_model.safetensors \
  --vae-encoder ../models/HummingbirdXT/hm_2.2_5B/Wan2.2_VAE.pth \
  --dit-format hummingbird \
  -p "a lovely cat" \
  -i ../assets/hummingbird/cat_with_sd_cpp_42.png \
  -v -W 1280 -H 704 --diffusion-fa --offload-to-cpu --video-frames 121 --fps 24 -s 123 \
  -o output.avi
```

`--vae` decodes through TurboVAED, matching the reference pipeline;
`--vae-encoder` (any full
Wan2.2 VAE, e.g. the downloaded `Wan2.2_VAE.pth` from `hm_2.2_5B/` or the
shared `wan2.2_vae.safetensors`) is used only for the I2V init-latent encode.
Omitting `--vae-encoder` while `--vae` is TurboVAED fails cleanly with a
`LOG_ERROR` ("the configured VAE (--vae) cannot encode...") instead of
crashing. I2V uses the same three step labels and the same shift as T2V, so no
extra sampling flags are needed beyond `-i`/`--vae-encoder`.

`cat_with_sd_cpp_42.png` is upstream's own canonical I2V reference input
(sha256 `98bfff21…`), the same file its `i2v_cat_704x1280_f121_s3_seed123`
reference dump conditions on.

[▶ HummingbirdXT 5B I2V — TurboVAED decode + `--vae-encoder` (video)](../assets/hummingbird/HummingbirdXT_5B_i2v.mp4)

### Converting to mp4

```
ffmpeg -i output.avi -c:v libx264 -pix_fmt yuv420p -crf 18 output.mp4
```
