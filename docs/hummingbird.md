# How to Use

HummingbirdXT 5B TI2V is AMD's DMD-distilled
[Wan2.2-TI2V-5B](https://github.com/AMD-AGI/HummingbirdXT). Unlike FastWan, it is
**not** a separate architecture port: the checkpoint uses native Wan tensor names
(`blocks.{i}.self_attn.q.weight`, `blocks.{i}.modulation`, ...) with the same
shapes and the same config as vanilla Wan2.2-TI2V-5B, so it runs on the existing
Wan implementation, the Wan VAE, and the UMT5-XXL text encoder. Distillation
changes tensor *values* only.

It pairs naturally with [TurboVAED](fastwan.md#adreno--snapdragon--turbovaed-higher-quality-on-device-decode),
which comes from the same project and decodes the same 48-channel latents.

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

`--flow-shift` has no effect on the schedule. Unlike FastWan — whose scheduler
cancels the shift out, making it shift-independent — HummingbirdXT's shift is
load-bearing, so it is pinned at 10.0 rather than left adjustable. The DMD
denoiser is shared between both models and pins its schedule in either case.

> One upstream quirk is deliberately not reproduced: upstream re-creates its RNG
> with `seed + 2` on every re-noise call, so its per-step noise tensor is
> bit-identical across all three steps. sd.cpp draws fresh independent noise each
> step. Output is therefore perceptually but not bit-wise comparable to upstream.

## Download weights

- Diffusion model: https://huggingface.co/amd/HummingbirdXT (`hm_2.2_5B/`)
- vae — wan_2.2_vae (for Wan2.2 TI2V 5B only)
    - safetensors: https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/blob/main/split_files/vae/wan2.2_vae.safetensors

  > The Wan VAE needs a lot of VRAM. If you do not have enough, use TurboVAED
  > (see above) or [taesd](taesd.md) instead, at some cost to quality.

- umt5_xxl
    - safetensors: https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/blob/main/split_files/text_encoders/umt5_xxl_fp16.safetensors
    - gguf: https://huggingface.co/city96/umt5-xxl-encoder-gguf/tree/main

Only the `hm_2.2_5B` TI2V model is supported. The XTX autoregressive long-video
model and the `sr_v3.pth` super-resolution module are not implemented.

## Low VRAM

The checkpoint is ~9.4 GB in bf16, which does not fit a 10 GB card alongside the
text encoder and VAE. Quantize it to a GGUF first — detection and the
`--dit-format` declaration are unaffected by the file's precision:

```
./bin/sd-cli -M convert \
  --diffusion-model ../models/HummingbirdXT/hm_2.2_5B/diffusion_pytorch_model.safetensors \
  --type q8_0 -o hummingbird_ti2v_5b_q8_0.gguf
```

Pair it with a quantized UMT5-XXL (the fp16 encoder is 11 GB, larger than the
whole card) and, if the Wan VAE still does not fit, `--vae-tiling` with a small
`--vae-tile-size` — the decode compute buffer is sized per spatial tile across
the full temporal depth, so the tile size is the lever that matters.

## Examples

### T2V

```
./bin/sd-cli -M vid_gen \
  --t5xxl ../models/text_encoders/umt5_xxl_fp16.safetensors \
  --diffusion-model ../models/HummingbirdXT/hm_2.2_5B/diffusion_pytorch_model.safetensors \
  --vae ../models/vae/wan2.2_vae.safetensors \
  --dit-format hummingbird \
  -p "A curious raccoon peers through a vibrant field of yellow sunflowers, its eyes wide with interest." \
  -v -W 832 -H 480 --diffusion-fa --offload-to-cpu --video-frames 81 --fps 16 -s 1024 \
  -o output.avi
```

Upstream's own T2V recipe is 704x1280, 121 frames at 24 fps; scale `-W`/`-H`/
`--video-frames`/`--fps` up to that if you have the VRAM for it.

[▶ HummingbirdXT 5B T2V (video)](../assets/hummingbird/HummingbirdXT_5B_t2v.mp4)

### I2V

```
./bin/sd-cli -M vid_gen \
  --t5xxl ../models/text_encoders/umt5_xxl_fp16.safetensors \
  --diffusion-model ../models/HummingbirdXT/hm_2.2_5B/diffusion_pytorch_model.safetensors \
  --vae ../models/vae/wan2.2_vae.safetensors \
  --dit-format hummingbird \
  -p "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard." \
  -i ../assets/fastwan/wan_i2v_input.JPG \
  -v -W 544 -H 704 --diffusion-fa --offload-to-cpu --video-frames 81 --fps 24 -s 1024 \
  -o output.avi
```

I2V uses the same three step labels and the same shift as T2V, so no extra flags
are needed beyond `-i`.

### I2V with TurboVAED

TurboVAED is decode-only — it has no encoder, in both this port and upstream's
own `AutoencoderKLTurboVAED` (a `TurboVAEDDecoder3d` and `decode()`, nothing
else). I2V needs to *encode* the input image into an init-latent, so pairing
`--vae TurboVAED-checkpoint` with I2V needs a second, encode-capable VAE for
that step:

```
--vae ../models/HummingbirdXT/vae/wan22_v1_tiling_16_12/diffusion_pytorch_model.safetensors \
--vae-encoder ../models/HummingbirdXT/hm_2.2_5B/Wan2.2_VAE.pth \
```

`--vae` keeps decoding through TurboVAED as usual; `--vae-encoder` (any full
Wan2.2 VAE, e.g. the downloaded `Wan2.2_VAE.pth` from `hm_2.2_5B/` or the
shared `wan2.2_vae.safetensors`) is used only for the I2V init-latent encode.
Omitting `--vae-encoder` while `--vae` is TurboVAED now fails cleanly with a
`LOG_ERROR` ("the configured VAE (--vae) cannot encode...") instead of
crashing.

[▶ HummingbirdXT 5B I2V — TurboVAED decode + `--vae-encoder` (video)](../assets/hummingbird/HummingbirdXT_5B_i2v.mp4)

### Converting to mp4

```
ffmpeg -i output.avi -c:v libx264 -pix_fmt yuv420p -crf 18 output.mp4
```
