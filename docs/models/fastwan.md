# FastWan 2.2

FastWan2.2 TI2V 5B supports text-to-video and image-to-video generation in three
steps using the official [FastVideo](https://github.com/hao-ai-lab/FastVideo)
FullAttn Diffusers checkpoint, Wan 2.2 VAE, and UMT5-XXL text encoder.
Select FastWan explicitly with `--model-args fastwan=true` in the CLI or
`family = "fastwan2_2_ti2v"` in DGL. Automatic detection identifies these weights
as ordinary Wan 2.2 TI2V because both checkpoints share tensor names and shapes.

## Model files

| Component | Weights and downloads | CLI option | Requirement |
| --- | --- | --- | --- |
| FastWan2.2 TI2V 5B FullAttn | [Diffusers safetensors](https://huggingface.co/FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers) | `--diffusion-model` | Required; use the transformer checkpoint, or convert it locally to GGUF |
| Wan 2.2 VAE | [safetensors](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/blob/main/split_files/vae/wan2.2_vae.safetensors) | `--vae` | Required unless using a compatible tiny autoencoder |
| UMT5-XXL | [fp16 safetensors](https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/blob/main/split_files/text_encoders/umt5_xxl_fp16.safetensors), [GGUF](https://huggingface.co/city96/umt5-xxl-encoder-gguf/tree/main) | `--t5xxl` | Required; use Q8_0 on low-VRAM devices |

No external tokenizer is required. For a lower-memory decoder, see
[tiny autoencoders](taesd.md); use a Wan 2.2-compatible TAE, with potentially
lower output quality.

## Usage

### DGL

| Example | Description |
| --- | --- |
| [Text to video](../dgl/fastwan/fastwan2-2-ti2v-5b-txt2video.dgl) | Generate 832x480 video with pre-baked Q8_0 weights and a tiled VAE decode. |
| [Image to video](../dgl/fastwan/fastwan2-2-ti2v-5b-img2video.dgl) | Generate 480x832 video while preserving the initial frame's latent. |

Edit the model paths, inputs, prompt, and output path in the script's `var`
block, then run from the build directory. Keep the explicit FastWan family.
These examples use CPU weight offloading and enable diffusion flash attention.
Keep the `lcm` sampler and three-step schedule when editing a script; manually
authored DGL does not apply
the CLI/C API sampling overrides. Only the positive prompt is encoded because
FastWan does not use CFG.

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  -M dgl --script ..\docs\dgl\fastwan\fastwan2-2-ti2v-5b-txt2video.dgl `
  --max-vram 7
```

**Linux/macOS**

```sh
./bin/sd-cli \
  -M dgl --script ../docs/dgl/fastwan/fastwan2-2-ti2v-5b-txt2video.dgl \
  --max-vram 7
```

Choose the image-to-video script to condition an initial frame. Add `--check`
to validate syntax and types without loading weights. Model and input paths
inside the script resolve from the working directory. See the
[shared DGL run instructions](../dgl/README.md#run-an-example) for context options
and server file-access rules.

### Legacy CLI

Run from the build directory using the
[shared path and shell conventions](README.md#example-conventions).
The examples below enable diffusion flash attention and CPU weight offloading.

#### Text to video

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  -M vid_gen `
  --diffusion-model ..\models\FastWan2.2-TI2V-5B-FullAttn-Diffusers\transformer\diffusion_pytorch_model.safetensors `
  --vae ..\models\vae\wan2.2_vae.safetensors `
  --t5xxl ..\models\text_encoders\umt5_xxl_fp16.safetensors `
  -p "A curious raccoon peers through a vibrant field of yellow sunflowers, its eyes wide with interest." `
  --cfg-scale 1.0 --sampling-method lcm --steps 3 `
  -W 832 -H 480 --video-frames 81 --fps 16 `
  --model-args fastwan=true `
  --flash-attn off,diffusion=on --offload-to-cpu `
  -o fastwan-t2v.avi -s 1024
```

**Linux/macOS**

```sh
./bin/sd-cli \
  -M vid_gen \
  --diffusion-model ../models/FastWan2.2-TI2V-5B-FullAttn-Diffusers/transformer/diffusion_pytorch_model.safetensors \
  --vae ../models/vae/wan2.2_vae.safetensors \
  --t5xxl ../models/text_encoders/umt5_xxl_fp16.safetensors \
  -p "A curious raccoon peers through a vibrant field of yellow sunflowers, its eyes wide with interest." \
  --cfg-scale 1.0 --sampling-method lcm --steps 3 \
  -W 832 -H 480 --video-frames 81 --fps 16 \
  --model-args fastwan=true \
  --flash-attn off,diffusion=on --offload-to-cpu \
  -o fastwan-t2v.avi -s 1024
```

[▶ FastWan2.2 5B T2V](../../assets/fastwan/FastWan2.2_5B_t2v.mp4)

#### Low-VRAM text to video (CUDA)

Convert the official transformer checkpoint to Q8_0, then pair the resulting
GGUF with a pre-baked Q8_0 UMT5 encoder and a tiled VAE decode. See the
[quantization guide](../guides/quantization_and_gguf.md) for conversion options.
Keep the original tensor names; do not add `--convert-name` to this conversion.

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  -M convert `
  --diffusion-model ..\models\FastWan2.2-TI2V-5B-FullAttn-Diffusers\transformer\diffusion_pytorch_model.safetensors `
  --type q8_0 -o ..\models\diffusion_models\fastwan_ti2v_5b_q8_0.gguf

.\bin\Release\sd-cli.exe `
  -M vid_gen `
  --diffusion-model ..\models\diffusion_models\fastwan_ti2v_5b_q8_0.gguf `
  --vae ..\models\vae\wan2.2_vae.safetensors `
  --t5xxl ..\models\text_encoders\umt5-xxl-encoder-Q8_0.gguf `
  -p "A curious raccoon peers through a vibrant field of yellow sunflowers, its eyes wide with interest." `
  --cfg-scale 1.0 --sampling-method lcm --steps 3 `
  -W 832 -H 480 --video-frames 81 --fps 16 `
  --model-args fastwan=true `
  --vae-tiling --vae-tile-size 256x256 `
  --flash-attn off,diffusion=on --offload-to-cpu --max-vram 7 `
  -o fastwan-t2v-q8.avi -s 1024
```

**Linux/macOS (CUDA requires an NVIDIA GPU)**

```sh
./bin/sd-cli \
  -M convert \
  --diffusion-model ../models/FastWan2.2-TI2V-5B-FullAttn-Diffusers/transformer/diffusion_pytorch_model.safetensors \
  --type q8_0 -o ../models/diffusion_models/fastwan_ti2v_5b_q8_0.gguf

./bin/sd-cli \
  -M vid_gen \
  --diffusion-model ../models/diffusion_models/fastwan_ti2v_5b_q8_0.gguf \
  --vae ../models/vae/wan2.2_vae.safetensors \
  --t5xxl ../models/text_encoders/umt5-xxl-encoder-Q8_0.gguf \
  -p "A curious raccoon peers through a vibrant field of yellow sunflowers, its eyes wide with interest." \
  --cfg-scale 1.0 --sampling-method lcm --steps 3 \
  -W 832 -H 480 --video-frames 81 --fps 16 \
  --model-args fastwan=true \
  --vae-tiling --vae-tile-size 256x256 \
  --flash-attn off,diffusion=on --offload-to-cpu --max-vram 7 \
  -o fastwan-t2v-q8.avi -s 1024
```

[▶ FastWan2.2 5B 8 GB T2V](../../assets/fastwan/FastWan2.2_5B_t2v_8GB.mp4)

The Q8_0 example completed at 832x480 with a sampled peak of
7178 MiB on a 10 GB A100 vGPU. Memory requirements vary with backend, checkpoint
precision, and resolution; `--max-vram` is the managed per-device budget.
VAE tile sizes are image pixels, so `256x256` corresponds to 16x16 latent tiles.

#### Image to video

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  -M vid_gen `
  --diffusion-model ..\models\FastWan2.2-TI2V-5B-FullAttn-Diffusers\transformer\diffusion_pytorch_model.safetensors `
  --vae ..\models\vae\wan2.2_vae.safetensors `
  --t5xxl ..\models\text_encoders\umt5_xxl_fp16.safetensors `
  -i ..\assets\fastwan\wan_i2v_input.JPG `
  -p "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard. The fluffy-furred feline gazes directly at the camera with a relaxed expression. Blurred beach scenery forms the background featuring crystal-clear waters, distant green hills, and a blue sky dotted with white clouds. The cat assumes a naturally relaxed posture, as if savoring the sea breeze and warm sunlight. A close-up shot highlights the feline's intricate details and the refreshing atmosphere of the seaside." `
  --cfg-scale 1.0 --sampling-method lcm --steps 3 `
  -W 480 -H 832 --video-frames 81 --fps 16 `
  --model-args fastwan=true `
  --flash-attn off,diffusion=on --offload-to-cpu `
  -o fastwan-i2v.avi -s 1024
```

**Linux/macOS**

```sh
./bin/sd-cli \
  -M vid_gen \
  --diffusion-model ../models/FastWan2.2-TI2V-5B-FullAttn-Diffusers/transformer/diffusion_pytorch_model.safetensors \
  --vae ../models/vae/wan2.2_vae.safetensors \
  --t5xxl ../models/text_encoders/umt5_xxl_fp16.safetensors \
  -i ../assets/fastwan/wan_i2v_input.JPG \
  -p "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard. The fluffy-furred feline gazes directly at the camera with a relaxed expression. Blurred beach scenery forms the background featuring crystal-clear waters, distant green hills, and a blue sky dotted with white clouds. The cat assumes a naturally relaxed posture, as if savoring the sea breeze and warm sunlight. A close-up shot highlights the feline's intricate details and the refreshing atmosphere of the seaside." \
  --cfg-scale 1.0 --sampling-method lcm --steps 3 \
  -W 480 -H 832 --video-frames 81 --fps 16 \
  --model-args fastwan=true \
  --flash-attn off,diffusion=on --offload-to-cpu \
  -o fastwan-i2v.avi -s 1024
```

Set dimensions explicitly to match the reference output; the CLI does not infer
the output resolution from the input image's aspect ratio.

[▶ FastWan2.2 5B I2V](../../assets/fastwan/FastWan2.2_5B_i2v.mp4)

### C API

Set the context option `model_args` to `fastwan=true` before creating a
generation context. This selects FastWan sampling for Wan 2.2 TI2V 5B weights,
including locally converted GGUF files.

## Options

FastWan is DMD-distilled and uses flow-aware `lcm` sampling, three steps, and
CFG scale 1.0. Flow-LCM implements the required clean-prediction/re-noising updates.
CLI and C API requests override other sampler, step-count, and CFG settings
with warnings. `--flow-shift` has no effect on its fixed schedule.
Custom sigmas (`--sigmas` or the C API `sample.sigmas` option) are ignored;
the full schedule is always `[1.0, 0.757, 0.522, 0.0]`.
Sampler-specific extra sampling arguments are also ignored by the CLI and C API.

## Notes and limitations

- Image-to-video uses Wan's frozen-frame conditioning: the initial image latent
  is preserved, and its model timestep is zero. This is a three-step I2V
  extension; the examined FastVideo DMD pipeline does not consume the TI2V
  input image and cannot establish reference parity for this task.
- FastWan video hires refinement is not supported by the generation API.
- Full-precision UMT5 and diffusion weights need substantially more memory than
  the Q8_0 configuration. On a small GPU, use the pre-baked Q8_0 files.
- The Wan VAE may require spatial tiling or automatic temporal fallback under
  a constrained memory budget.
- The bundled videos were generated with this implementation using CUDA, seed
  1024, CPU weight offloading, `--max-vram 7`, and `256x256` VAE tiling. Standard
  T2V and I2V examples use full-precision DiT and UMT5 weights; the 8 GB example
  uses pre-baked Q8_0 weights for both.
