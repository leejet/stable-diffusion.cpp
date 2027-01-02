# ESRGAN, MoSR and SRVGG

ESRGAN, compatible MoSR and Real-ESRGAN SRVGGNetCompact weights upscale images. **Chaining generation and
upscaling is currently supported only through DGL**, as shown below. Standalone
CLI upscaling remains available with `-M upscale --upscale-model FILE -i INPUT`.

## Supported variants

SRVGG is the lightweight VGG-style architecture used by Real-ESRGAN's
anime video and general-purpose ×4 models, distinct from its RRDB architecture.
Both use PReLU activations. The anime model is also suitable for individual
animation frames. The two general models are independent checkpoints; automatic
noise-strength blending (DNI) is not supported.

## Model files

| Component | Weights and downloads | CLI option | Requirement |
| --- | --- | --- | --- |
| Base model | [Stable Diffusion checkpoint](sd.md) | `-m` / `--model` | Required for generation below |
| ESRGAN upscaler | [RealESRGAN_x4plus_anime_6B.pth](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth) | `load_upscaler` (DGL) / `--upscale-model` (standalone CLI) | Choose a compatible upscaler |
| MoSR upscaler | [4xNomos2_hq_mosr.pth](https://github.com/Phhofm/models/releases/download/4xNomos2_hq_mosr/4xNomos2_hq_mosr.pth) | `load_upscaler` (DGL) / `--upscale-model` (standalone CLI) | Alternative; requires the PixelShuffle upsampler |
| SRVGG anime upscaler | [realesr-animevideov3.pth](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth) | `load_upscaler` (DGL) / `--upscale-model` (standalone CLI) | 4× |
| SRVGG general upscaler | [realesr-general-x4v3.pth](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth) | `load_upscaler` (DGL) / `--upscale-model` (standalone CLI) | 4× |
| SRVGG general (weak denoising) | [realesr-general-wdn-x4v3.pth](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth) | `load_upscaler` (DGL) / `--upscale-model` (standalone CLI) | 4× |

SRVGG supports the original tensor-only `.pth` files above and equivalent
`.safetensors` files retaining the original `body.N.weight` and `body.N.bias`
keys. PyTorch is not required. For PyTorch checkpoint dictionaries, the upscaler
prefers `params_ema`, then `params`, then `state_dict`.

## Usage

### DGL

| Example | Description |
| --- | --- |
| [Generate and upscale](../../dgl-templates/esrgan/sd1-5-txt2img-esrgan.dgl) | SD 1.5 generation followed by RealESRGAN. |
| [Upscale an image](../../dgl-templates/esrgan/realesrgan-x4plus-anime-6b-upscale.dgl) | Run RealESRGAN on an existing image. |

#### Run a script

Edit paths, prompts and settings in the script's `var` block, then run from
the repository root. Paths inside the script resolve from the working directory.

**Windows (PowerShell)**

```powershell
.\build\bin\Release\sd-cli.exe -M dgl --script .\dgl-templates\esrgan\sd1-5-txt2img-esrgan.dgl
```

**Linux/macOS**

```sh
./build/bin/sd-cli -M dgl --script dgl-templates/esrgan/sd1-5-txt2img-esrgan.dgl
```

Choose another script from the table to run a different task. Add `--check`
to validate syntax and types without loading weights. See the
[shared run instructions](../dgl/README.md#run-an-example) for build paths
and the server's file-access rules.

### Legacy CLI

Follow the [shared path and shell conventions](README.md#example-conventions).
Run these commands from the build directory, with the selected weights and input
image in that directory, or adjust their paths. SRVGG learns the scaling factor
from its weights. The three listed models upscale by 4×.

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe -M upscale `
    --upscale-model .\realesr-animevideov3.pth `
    -i .\input.png `
    -o .\upscaled.png
```

**Linux/macOS**

```sh
./bin/sd-cli -M upscale \
    --upscale-model ./realesr-animevideov3.pth \
    -i ./input.png \
    -o ./upscaled.png
```

For an equivalent safetensors checkpoint, replace the `.pth` model path above
with its `.safetensors` path. No conversion is required for the listed PTH files.
Adjust the executable path to your build output (e.g. `.\bin\sd-cli.exe`
for a single-config Windows build).

## Notes and limitations

RGBA output retains its alpha channel during model upscaling and hires fix.
The upscaler processes RGB; alpha is resized with bilinear interpolation and
recombined with the result. The model architecture is detected from the weights. SRVGG processes individual
images; it does not provide temporal video enhancement or interpolation.
