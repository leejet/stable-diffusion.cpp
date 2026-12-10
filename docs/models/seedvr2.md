# SeedVR2

SeedVR2 upscales images and videos through DGL. It supports INT8 ConvRot
safetensors and GGUF diffusion models with a separate SeedVR2 VAE. Support is
experimental.

## Model files

| Component | Weights and downloads | DGL usage | Requirement |
| --- | --- | --- | --- |
| 3B DiT | [`seedvr2_3b_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/SeedVR2/blob/main/diffusion_models/seedvr2_3b_int8_convrot.safetensors) or [`seedvr2_ema_3b-Q4_K_M.gguf`](https://huggingface.co/AInVFX/SeedVR2_comfyUI/blob/main/seedvr2_ema_3b-Q4_K_M.gguf) | `load_dit` | Choose one DiT |
| 7B DiT | [`seedvr2_ema_7b-Q4_K_M.gguf`](https://huggingface.co/AInVFX/SeedVR2_comfyUI/blob/main/seedvr2_ema_7b-Q4_K_M.gguf) | `load_dit` | Standard 7B, not 7B Sharp |
| 7B Sharp DiT | [`seedvr2_7b_sharp_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/SeedVR2/blob/main/diffusion_models/seedvr2_7b_sharp_int8_convrot.safetensors) or [`seedvr2_ema_7b_sharp-Q4_K_M.gguf`](https://huggingface.co/AInVFX/SeedVR2_comfyUI/blob/main/seedvr2_ema_7b_sharp-Q4_K_M.gguf) | `load_dit` | A separate 7B checkpoint |
| SeedVR2 VAE | [`seedvr2_ema_vae_fp16.safetensors`](https://huggingface.co/Comfy-Org/SeedVR2/blob/main/vae/seedvr2_ema_vae_fp16.safetensors) | `load_vae` | Required for all variants |
| Positive embedding | [`pos_emb.pt`](https://huggingface.co/ByteDance-Seed/SeedVR2-3B/blob/37255ff8cccfb01071b87f635a5948ca8d53117c/pos_emb.pt) from ByteDance Seed | `tensor::load` after conversion to NumPy | Required separately if the DiT does not contain `positive_conditioning` |

The ConvRot files above include the positive embedding. The listed GGUF files
contain only the DiT weights. They use the same positive embedding and VAE
as the ConvRot files; no text encoder or GGUF conversion is needed.

## Usage

### DGL

| Example | Description |
| --- | --- |
| [Upscale an image](../../dgl-templates/seedvr2/seedvr2-3b-image-upscale.dgl) | Upscale a single image and save a PNG. |
| [Upscale a video](../../dgl-templates/seedvr2/seedvr2-3b-video-upscale.dgl) | Process frame windows and retain the source audio. |

#### Use a GGUF model

In the repository root, save the official `pos_emb.pt` to `models/pos_emb.pt`.
Convert it once with Python, PyTorch, and NumPy:

**Windows (PowerShell)**

```powershell
python -c @"
import numpy as np
import torch

x = torch.load(r'.\models\pos_emb.pt', map_location='cpu', weights_only=True)
np.save(r'.\models\seedvr2_pos_emb.npy', x.float().numpy())
"@
```

**Linux/macOS**

```sh
python -c '
import numpy as np
import torch

x = torch.load("./models/pos_emb.pt", map_location="cpu", weights_only=True)
np.save("./models/seedvr2_pos_emb.npy", x.float().numpy())
'
```

In either script, set `dit_path` to the GGUF file, set
`use_external_embedding = true`, and check that `embedding_path` points to
the NumPy file. Keep `vae_path` set to the SeedVR2 VAE. Leave
`use_external_embedding = false` for a checkpoint with embedded conditioning.

#### Run a script

Edit paths and settings in the script's `var` block, then run from
the repository root. Paths inside the script resolve from the working directory.

**Windows (PowerShell)**

```powershell
.\build\bin\Release\sd-cli.exe -M dgl --script .\dgl-templates\seedvr2\seedvr2-3b-image-upscale.dgl
```

**Linux/macOS**

```sh
./build/bin/sd-cli -M dgl --script dgl-templates/seedvr2/seedvr2-3b-image-upscale.dgl
```

Choose another script from the table to run a different task. Add `--check`
to validate syntax and types without loading weights. See the
[shared run instructions](../dgl/README.md#run-an-example) for build paths
and the server's file-access rules.

The [SeedVR2 script](../../dgl-templates/seedvr2/seedvr2-3b-video-upscale.dgl) loads the DiT and
causal VAE independently. The script controls output resolution with
bicubic resizing and pads each window to dimensions divisible by 16 and
a frame count of `4n+1`. It uses the VAE posterior mode, the positive
embedding, and a one-step Euler sampler. The condition contains
the scaled VAE latent and a one-channel task mask. Each decoded window is
cropped to its original frame count and target dimensions before stitching.
The intermediate float tensors must fit the DGL tensor size limit of 256 MiB
per tensor. For large output resolutions, use shorter pixel windows.

#### Upscale an image

The image script reads `input_path` and writes a PNG with `image::save`.

#### Upscale a video

Set `input_path` to numbered frames or a video supported by `video::load`.

Set `fps` to the desired frame rate; the example uses 24. Frame directories
are read in filename order. The script writes AVI by default and passes the
source audio to `video::save`. To write an H.264/AAC MP4 for playback in
browsers, set `output_path` to a `.mp4` file and make
[FFmpeg available to DGL](../dgl.md#ffmpeg-fallback).

## Notes and limitations

- `factor` is a positive integer scale applied to pixel dimensions before
  VAE encoding. The 7B models require more memory than 3B.
- `window_size` controls processing granularity. The video example uses 1 to
  process each frame independently and reduce memory; 5, 9, 13, … include
  temporal context at higher memory cost. Each window is padded to `4n+1`
  frames and cropped after decoding. Chunk boundaries may be visible.
- Sampling uses the positive embedding and an explicit one-step
  Euler flow; no text encoder is needed.
- Input/output order and frame count are preserved. Input, output and
  intermediate tensors must fit the 256 MiB per-tensor limit. For larger
  output frames, reduce window size; long clips need incremental I/O.
- The ConvRot DGL workflow was tested with 3B and 7B Sharp on Vulkan, and
  the GGUF workflow was tested with 3B, 7B, and 7B Sharp on CPU and CUDA.
  The documentation examples in this collection are also statically checked;
  this does not establish image quality or throughput on every backend.

Model reference: [ByteDance-Seed/SeedVR](https://github.com/ByteDance-Seed/SeedVR).
