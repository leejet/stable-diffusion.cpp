# Kandinsky S2V Lite and Pro Distill

Generate a speaking portrait with one reference image and a speech recording.
The CLI embeds the [Lite](../../dgl-templates/kandinsky_s2v/lite-distill.dgl) and [Pro](../../dgl-templates/kandinsky_s2v/pro-distill.dgl) DGL programs.
Both entry points run tokenization, log-Mel analysis, Qwen2.5-Omni and CLIP,
the reference VAE, the DiT with PiFlow, and video decoding in one process.
There is no Python runtime, intermediate tensor exchange or required FFmpeg
process for PNG, PCM WAV and AVI.

## Supported variants

Lite Distill and Pro Distill use different DiT checkpoints and share the same
VAE, Omni, tokenizer and CLIP. Only standard-definition Distill checkpoints
are supported. Pro requires more GPU memory than Lite.

## Model files

Use the [CUDA build](../build.md) with the bundled ggml and a CUDA toolkit
supporting C++17, asynchronous allocations, BF16 and cuBLAS. The implementation
uses the first visible CUDA device. Select a GPU with `CUDA_VISIBLE_DEVICES`.
Inference requires CUDA. The unquantized Omni text encoder loads one layer
at a time. The DiT and its graph must fit on one GPU. Pro requires roughly
40 GiB for its original DiT alone. Lite and Pro base checkpoints, quantized
weights and multi-GPU inference are unsupported.

Download the original DiT from [Lite Distill](https://huggingface.co/kandinskylab/Kandinsky-S2V-1.0-Lite-distill/tree/main/model)
or [Pro Distill](https://huggingface.co/kandinskylab/Kandinsky-S2V-1.0-Pro-distill/tree/main/model).
The published filenames are `kandinsky_s2v_lite_distill.safetensors` and
`kandinsky_s2v_pro_distill.safetensors`. Rename the selected file as shown
below or pass its path via `--diffusion-model` or the DGL variable `dit`.
The Diffusers transformer uses a different tensor layout.

The [shared components](https://huggingface.co/kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers/tree/main)
are `vae/diffusion_pytorch_model.safetensors`, `text_encoder/model.safetensors`
(Omni), `tokenizer/tokenizer.json` and `text_encoder_2/model.safetensors`
(CLIP). Copy them to the paths in the table or override each path.
The CLIP loader accepts both bare text encoder keys and keys prefixed by
`text_model.`. Check the model licenses before use.

| Component | CLI argument | DGL variable | Default file | Requirement |
|---|---|---|---|---|
| Lite DiT | `--diffusion-model` | `dit` | `models/diffusion_models/kandinsky6lite_s2v_distill_piflow.safetensors` | Original Lite Distill PiFlow, BF16/F32, 32 blocks |
| Pro DiT | `--diffusion-model` (Pro) | `dit` | `models/diffusion_models/kandinsky6pro_s2v_distill_piflow.safetensors` | Original Pro Distill PiFlow, BF16/F32, 60 blocks |
| Video VAE | `--vae` | `vae` | `models/vae/diffusion_pytorch_model.safetensors` | Diffusers video VAE, F32 |
| Omni | `--llm` | `omni` | `models/text_encoders/qwen_omni/model.safetensors` | Single-file Omni Thinker, BF16, with `model.*` and `audio_tower.*` |
| Tokenizer | `--tokenizer` | `tokenizer` | `models/text_encoders/qwen_omni/tokenizer.json` | Matching Omni tokenizer |
| CLIP | `--clip_l` | `clip` | `models/text_encoders/clip-vit-large-patch14/model.safetensors` | CLIP ViT-L/14 text encoder, F32 |

## Usage

### DGL

| Task | Template |
|---|---|
| Animate a portrait with Lite Distill | [Lite speech to video](../../dgl-templates/kandinsky_s2v/lite-distill.dgl) |
| Animate a portrait with Pro Distill | [Pro speech to video](../../dgl-templates/kandinsky_s2v/pro-distill.dgl) |

Run from the repository root. Replace `lite-distill.dgl` with `pro-distill.dgl`
to use Pro. The templates read `input/portrait.png` and `input/speech.wav`
by default. Use `--dgl-arg` to change any variable.

Linux

```sh
./build/bin/sd-cli -M dgl --script dgl-templates/kandinsky_s2v/lite-distill.dgl --check
./build/bin/sd-cli -M dgl --script dgl-templates/kandinsky_s2v/lite-distill.dgl \
    --dgl-arg image_path=input/portrait.png \
    --dgl-arg audio_path=input/speech.wav \
    --dgl-arg output_path=lite-dgl.avi \
    --dgl-arg seed=42
```

Windows PowerShell

```powershell
.\build\bin\Release\sd-cli.exe -M dgl --script dgl-templates\kandinsky_s2v\lite-distill.dgl --check
.\build\bin\Release\sd-cli.exe -M dgl --script dgl-templates\kandinsky_s2v\lite-distill.dgl `
    --dgl-arg image_path=input/portrait.png `
    --dgl-arg audio_path=input/speech.wav `
    --dgl-arg output_path=lite-dgl.avi `
    --dgl-arg seed=42
```

### Legacy CLI

Run these aliases from the build directory. Put the default model layout
under `build/models/` and the input files under `build/input/`, or pass the
paths explicitly. The aliases use the embedded DGL templates.

Linux

```sh
./bin/sd-cli -M kandinsky-s2v \
    -i input/portrait.png --audio input/speech.wav \
    -W 512 -H 512 \
    -o lite.avi -s 42
```

Windows PowerShell (Release)

```powershell
.\bin\Release\sd-cli.exe -M kandinsky-s2v `
    -i input\portrait.png --audio input\speech.wav `
    -W 512 -H 512 `
    -o lite.avi -s 42
```

Use `-p "A person speaking to camera."` to change the prompt.

Select `-M kandinsky-s2v-pro` for Pro Distill.

```sh
./bin/sd-cli -M kandinsky-s2v-pro \
    -i input/portrait.png --audio input/speech.wav \
    -o pro.avi -s 42
```

```powershell
.\bin\Release\sd-cli.exe -M kandinsky-s2v-pro `
    -i input\portrait.png --audio input\speech.wav `
    -o pro.avi -s 42
```

## Options

Use `-p` to replace the prompt, `-W` and `-H` for the output size and
`-s` for the seed. The equivalent DGL variables are `prompt`, `width`,
`height` and `seed`. Use a separate output path for each request.

## Notes and limitations

- The image is resized to cover and center cropped. Use 512x512 (default),
  768x512 or 512x768. Each five-second chunk uses 16 steps. Longer recordings reuse
  context from previous chunks.
- Output is 25 fps, with at least one frame. The final partial chunk is
  padded with silence for conditioning and trimmed to the whole frame count.
  The original audio stays at its source rate and channel count in AVI.
  For comparisons with another implementation, feed the same 16 kHz mono
  waveform to both. Different resampling filters can change the motion.
- Audio is limited to 300 seconds by the feature window. All output frames
  reside in host memory. Use short clips first. The text limit is 1024 Omni
  tokens including the system message to bound attention memory.
- `--check` validates syntax and types only. Memory estimates with
  `--dry-run` and DGL backend placement options are unavailable for this
  CUDA operation. Each active stage and its workspace must fit on the selected GPU.
