<p align="center">
  <img src="./assets/logo.png" width="360">
</p>

<h1 align="center">stable-diffusion.cpp</h1>

<p align="center">
  <b>Run diffusion models fast, on any GPU, even with 4 GB of VRAM or less.</b><br>
  Pure C/C++ · No Python · CUDA / Vulkan / Metal / SYCL / OpenCL / CPU
</p>

<p align="center">
  <a href="https://github.com/leejet/stable-diffusion.cpp/stargazers"><img src="https://img.shields.io/github/stars/leejet/stable-diffusion.cpp?style=flat" alt="Stars"></a>
  <a href="https://github.com/leejet/stable-diffusion.cpp/releases"><img src="https://img.shields.io/github/v/release/leejet/stable-diffusion.cpp" alt="Release"></a>
  <a href="https://github.com/leejet/stable-diffusion.cpp/releases"><img src="https://img.shields.io/github/downloads/leejet/stable-diffusion.cpp/total" alt="Downloads"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/github/license/leejet/stable-diffusion.cpp" alt="License"></a>
</p>

<p align="center">
  <a href="https://trendshift.io/repositories/9714" target="_blank"><img src="https://trendshift.io/api/badge/repositories/9714" alt="leejet%2Fstable-diffusion.cpp | Trendshift" width="250" height="55"/></a>
</p>

<p align="center">
  <img src="./assets/demo.webp" width="800" alt="Generating an image in the Web UI with Krea 2 Turbo, then turning it into a video from the command line with MiniMax-H3"><br>
  <sub>Both the Web UI and the CLI can generate images and videos. This demo shows one of each; video generation is sped up.</sub>
</p>

## Why stable-diffusion.cpp

- 💾 **Low VRAM**: run large models on 4 GB of VRAM or less, with no manual
  tuning.
- ⚡ **Fast inference**: deeply optimized operators on top of
  [ggml](https://github.com/ggml-org/ggml), including
  [SageAttention](./docs/guides/sage_attention.md), INT8 and sparse attention,
  and fused kernels, plus GEMM and Flash Attention kernels tuned for each GPU
  vendor.
- 📦 **Pure C/C++, zero Python**: one binary, download and run. No conda, no
  gigabytes of pip packages.
- 🖥️ **Cross-platform**: NVIDIA, AMD, Intel, and Apple GPUs, plus CPU, on Linux,
  macOS, Windows, and Android.
- 🚀 **Wide model support**: a broad range of [image, edit, video, and upscale models](#supported-models),
  with many new releases supported on day 0.
- 🌐 **Built-in Web UI**, CLI, and C API: generate from the browser or the command
  line, or embed it in your own app.

## 🔥 News

* **2026/12/10** Day-0 support for **[Ideogram 4.6 dev](./docs/models/ideogram4.md#ideogram-46-dev)**
* **2026/11/11** Day-0 support for **MiniMax-H3-Image**
* **2026/10/16** Day-0 support for **MOSS-Image-Base / MOSS-Image-SFT**
* **2026/10/16** Day-0 support for **FLUX.3 Image Klein / Klein Base**
* **2026/09/20** Day-0 support for **Qwen-Image-2.1**

<details>
<summary>Earlier news</summary>

* **2026/08/20** Support for **LTX-2.5**
* **2026/08/04** Day-1 support for **MiniMax-H3**
* **2026/06/25** Support for **Krea2**
* **2026/06/04** Support for **Ideogram4**
* **2026/05/31** Support for **PiD**
* **2026/05/27** Support for **Lens**
* **2026/05/17** Support for **LTX-2.3**
* **2026/04/11** A brand-new embedded web UI
* **2026/01/18** Support for **FLUX.2-klein**
* **2025/12/01** Support for **Z-Image**
* **2025/11/30** Support for **FLUX.2-dev**
* **2025/10/13** Support for **Qwen-Image-Edit / Qwen-Image-Edit 2509**
* **2025/10/12** Support for **Qwen-Image**
* **2025/09/14** Support for **Wan2.1 Vace**
* **2025/09/06** Support for **Wan2.1 / Wan2.2**

</details>

## Quick Start

**1. Get the executables.** Download a pre-built binary from the
[releases page](https://github.com/leejet/stable-diffusion.cpp/releases), or
[build from source](./docs/build.md).

**2. Download a model.** Pick one from the [model guides](./docs/models/README.md).
For a first test, save Stable Diffusion 1.5 under `models/checkpoints/`:

```sh
mkdir -p models/checkpoints
curl -L -o models/checkpoints/v1-5-pruned-emaonly.safetensors https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/v1-5-pruned-emaonly.safetensors
```

**3. Generate.**

Run these from the directory that contains the executables.

Web UI: start the server, then open <http://127.0.0.1:8368/>.

```sh
./sd-server --model-dir models
```

Choose **SD 1.x** in **Recipe**, select the checkpoint, click **Load models**,
enter a prompt, and click **Generate**. See the
[Web UI guide](./examples/server/README.md#web-ui) for the full workflow.

CLI: generate an image with one command.

```sh
./sd-cli -m models/checkpoints/v1-5-pruned-emaonly.safetensors -p "a lovely cat"
```

On Windows, use `.\sd-server.exe` / `.\sd-cli.exe` and `curl.exe`. Run `sd-cli --help`
for all options, or see the [CLI guide](./examples/cli/README.md). To speed up
generation or reduce memory usage, see the
[performance guide](./docs/guides/performance.md).

> [!NOTE]
> This project is under active development. The API and command-line options may
> change between releases.

## Supported Models

| Category | Models |
| --- | --- |
| **Image** | [SD1.x/SD2.x](./docs/models/sd.md) · [SDXL](./docs/models/sd.md) · [SD3/SD3.5](./docs/models/sd3.md) · [FLUX.1](./docs/models/flux.md) · [FLUX.2](./docs/models/flux2.md) · [FLUX.3 Klein](./docs/models/flux3.md) · [Qwen Image](./docs/models/qwen_image.md) · [Qwen Image 2.1](./docs/models/qwen_image_2.1.md) · [Z-Image](./docs/models/z_image.md) · [MiniMax-H3-Image](./docs/models/minimax_h3_image.md) · [Krea2](./docs/models/krea2.md) · [MOSS-Image](./docs/models/moss_image.md) · [Anima](./docs/models/anima.md) · [Ideogram 4 / 4.6](./docs/models/ideogram4.md) · [Chroma](./docs/models/chroma.md) · [HiDream-O1](./docs/models/hidream_o1_image.md) · [Z-Image L2P](./docs/models/z_image_l2p.md) · [Distilled SD](./docs/models/distilled_sd.md) · [Chroma1-Radiance](./docs/models/chroma_radiance.md) · [Fibo 2.0](./docs/models/fibo2.md) · [Lens](./docs/models/lens.md) · [PiD](./docs/models/pid.md) · [LongCat Image](./docs/models/longcat_image.md) · [MiniT2I](./docs/models/minit2i.md) · [P-H3-Image](./docs/models/p_h3_image.md) · [SenseNova U1.5](./docs/models/sensenova_u1.md) · [Ovis-Image](./docs/models/ovis_image.md) · [ERNIE-Image](./docs/models/ernie_image.md) · [Boogu Image](./docs/models/boogu_image.md) · [Mage-Flow](./docs/models/mage_flow.md) · [SeFi-Image](./docs/models/sefi_image.md) · [LLaDA-Image](./docs/models/llada_image.md) · [Ming-Image Design](./docs/models/ming_image.md) · [PixArt](./docs/models/pixart.md) · [Iris-3B](./docs/models/iris.md) · [Nucleus-Image](./docs/models/nucleus_image.md) |
| **[Image Edit](./docs/guides/edit.md)** | [FLUX.1-Kontext](./docs/models/kontext.md) · [Qwen Image Edit series](./docs/models/qwen_image_edit.md) · [LongCat Image Edit](./docs/models/longcat_image.md) · [Boogu Image Edit](./docs/models/boogu_image.md) · [Mage-Flow-Edit](./docs/models/mage_flow.md#image-editing) · [LLaDA-Image Edit](./docs/models/llada_image.md#image-editing) · [Fibo 2.0 Edit Turbo](./docs/models/fibo2.md#fibo-20-edit-turbo) · [MOSS-Image Edit](./docs/models/moss_image.md#moss-image-edit) |
| **Video** | [MiniMax-H3](./docs/models/minimax_h3.md) · [Wan2.1/Wan2.2](./docs/models/wan.md) (incl. FastWan2.2 TI2V, HummingbirdXT) · [LTX-2.3/LTX-2.5](./docs/models/ltx2.md) · [HunyuanVideo 1.5](./docs/models/hunyuan_video.md) · [LingBot-Video](./docs/models/lingbot_video.md) |
| **Upscale & Restore** | [RelayVSR](./docs/models/relay_vsr.md) · [SeedVR2](./docs/models/seedvr2.md) · [ESRGAN / MoSR](./docs/models/esrgan.md) · [Kandinsky ImageSR 2.0 / Flash](./docs/models/kandinsky_imagesr.md) |
| **Adapters & Tools** | LoRA · LCM/LCM-LoRA · ControlNet (SD 1.5, [Z-Image DGL ControlNet](./docs/models/z_image.md#controlnet)) · [IP-Adapter](./docs/models/ip_adapter.md) · [PhotoMaker](./docs/models/photo_maker.md) · [ADetailer](./docs/models/adetailer.md) · [Textual Inversion](./docs/embeddings.md) · [TAESD](./docs/models/taesd.md) · [TurboVAED](./docs/models/wan.md#hummingbirdxt-and-turbovaed) · [Comfy Tatami PBR maps](./docs/models/comfy_tatami.md) |

## More Features

- **Backends and platforms**: CPU (AVX/AVX2/AVX512), CUDA, Vulkan, Metal, OpenCL,
  and SYCL, on Linux, macOS, Windows, and Android (via Termux or
  [Local Diffusion](https://github.com/rmatif/Local-Diffusion)). See
  [backend selection](./docs/guides/backend.md).
- **Multi-GPU and remote devices**: split a model across GPUs with
  [layer or row split](./docs/guides/backend.md#multiple-devices-per-module-layer-split),
  or run components on other machines over [RPC](./docs/guides/rpc.md).
- **Weight formats**: PyTorch checkpoint (`.ckpt`/`.pth`/`.pt`), Safetensors, and
  GGUF, with quantization on load or
  [conversion to GGUF](./docs/guides/quantization_and_gguf.md), including
  [imatrix quantization](./docs/guides/imatrix.md). ComfyUI
  [INT8 convrot and INT4 checkpoints](./docs/guides/int8_convrot.md) load directly
  and run on native INT8/INT4 kernels.
- **Generation**: negative prompts, webui-style token weighting,
  [images in prompts](./docs/guides/prompt_images.md), hires fix, VAE tiling, and a wide
  range of [samplers and schedulers](./docs/guides/sampling.md).
- **Inference caching**: [UCache, EasyCache, DBCache, TaylorSeer, Cache-DiT, and
  Spectrum](./docs/guides/caching.md) skip redundant computation across steps.
- **Reproducible outputs**: every image and video embeds the exact program and
  seed that produced it, so results can be rerun. Images also carry
  WebUI-compatible parameters, and `--rng cuda` (default) / `--rng cpu` match the
  stable-diffusion-webui and ComfyUI RNGs. See
  [generation metadata](./docs/guides/generation_metadata.md).
- **Server APIs**: [OpenAI-compatible and stable-diffusion-webui-compatible
  APIs](./examples/server/api.md), plus a native API, so many existing clients
  can connect directly. A [Docker image](./docs/docker.md) is also available.
- **Scripting**: [DGL generation scripts](./docs/dgl.md) for custom pipelines.

## Documentation

Browse the [documentation index](./docs/README.md) or jump to a topic:

- [Getting started: build, Docker, CLI, and server](./docs/README.md#get-started)
- [Models and components](./docs/models/README.md)
- [Generation and inputs](./docs/README.md#generation-and-inputs)
- [Devices and performance](./docs/README.md#devices-and-performance)
- [Performance and memory tuning](./docs/guides/performance.md)
- [Weights and quantization](./docs/README.md#weights-and-quantization)
- [Troubleshooting](./docs/troubleshooting.md)
- [Development and contributing](./docs/README.md#development)

## Contributors

Thank you to all the people who have already contributed to stable-diffusion.cpp!

[![Contributors](https://contrib.rocks/image?repo=leejet/stable-diffusion.cpp)](https://github.com/leejet/stable-diffusion.cpp/graphs/contributors)

## Star History

If stable-diffusion.cpp is useful to you, a ⭐ helps others discover it.

[![Star History Chart](https://api.star-history.com/svg?repos=leejet/stable-diffusion.cpp&type=Date)](https://star-history.com/#leejet/stable-diffusion.cpp&Date)
