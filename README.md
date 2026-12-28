<p align="center">
  <img src="./assets/logo.png" width="360" alt="stable-diffusion.cpp">
</p>

# stable-diffusion.cpp for Qualcomm devices

This branch provides optimized stable-diffusion.cpp and GGML paths for Qualcomm Hexagon NPUs and Adreno GPUs. It is used by [Local Dream](https://github.com/xororz/local-dream) for on-device DiT inference.

Models use standard formats supported by stable-diffusion.cpp: GGUF on Adreno and Hexagon, with direct F8_E4M3 safetensor loading on Hexagon v79+.

Devices with less than 16 GB of memory have not been validated. If memory is insufficient, use `--params-backend te=disk`.

| Backend | Validated weights |
|---|---|
| Adreno GPU | Q4_0 GGUF |
| Hexagon NPU | Q4_0, MXFP4, Q8_0 (GGUF), F8_E4M3 (safetensors), ConvRot W4A4/W8A8 safetensors (W4A8/W8A8 HMX) |

## Weights

Shared VAE downloads for the DiT weight formats. [FLUX.2 VAE](https://huggingface.co/unsloth/FLUX.2-VAE/blob/main/split_files/vae/flux2-vae.safetensors) · [Wan 2.1 VAE](https://huggingface.co/Osrivers/wan_2.1_vae.safetensors/blob/main/wan_2.1_vae.safetensors) · [Qwen Image 2.1 BF16 VAE](https://huggingface.co/Comfy-Org/Qwen-Image-2.1/blob/main/vae/qwen_image_2.1_vae_bf16.safetensors)

### FP8 safetensors

- Z-Image Turbo F8_E4M3 DiT: https://huggingface.co/Kijai/Z-Image_comfy_fp8_scaled/blob/main/z-image-turbo_fp8_scaled_e4m3fn_KJ.safetensors
- FLUX.2 Klein 4B FP8 DiT: https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-fp8/blob/main/flux-2-klein-4b-fp8.safetensors
- Qwen Image 2.1 F8_E4M3 DiT: https://huggingface.co/unsloth/Qwen-Image-2.1-FP8/blob/main/Qwen-Image-2.1-FP8.safetensors

### ConvRot safetensors

- Z-Image Turbo · [W4A4](https://huggingface.co/JoaoZaokk/Z-Image-Turbo-W4A4-ConvRot/resolve/main/zimage_turbo_w4a4.safetensors) · [W8A8](https://huggingface.co/Comfy-Org/Z-Image-Turbo/resolve/main/split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors)
- FLUX.2 Klein 4B · [W4A4](https://huggingface.co/toxicdog/FLUX.2-klein-4B-INT4-ConvRot/resolve/main/flux-2-klein-4b-int4_convrot.safetensors) · [W8A8](https://huggingface.co/supermind/int8_convrot_models/resolve/main/diffusion_models/flux/flux-2-klein-4b_int8_convrot.safetensors)
- FLUX.2 Klein 9B · [W4A4](https://huggingface.co/ariaotp/INT4-ConvRot-W4A4-ComfyUI/resolve/main/Flux2-Klein-9B/flux-2-klein-9b-int4_convrot.safetensors) · [W8A8](https://huggingface.co/supermind/int8_convrot_models/resolve/main/diffusion_models/flux/flux-2-klein-9b_int8_convrot.safetensors)
- FLUX.3 Image Klein · [W4A4](https://huggingface.co/toxicdog/FLUX.3-Image-Klein-INT4-ConvRot-ComfyUI/resolve/main/diffusion_models/flux3_image_klein_sd_int4_convrot.safetensors) · [W8A8](https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy/resolve/main/diffusion_models/flux3-image-klein-int8-convrot.safetensors)
- Qwen Image 2.1 · [W4A4](https://huggingface.co/poor7/Models/resolve/main/qwen_image_2.1-int4_convrot.safetensors) · [W8A8](https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/diffusion_models/qwen_image_2.1_int8_convrot.safetensors)
- Qwen Image 2.1 Turbo · [W4A4](https://huggingface.co/toxicdog/Qwen-Image-2.1-Turbo-INT4-ConvRot/resolve/main/diffusion_models/qwen_image_2.1_turbo_int4_convrot.safetensors) · [W8A8](https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors)
- Krea 2 Turbo · [W4A4](https://huggingface.co/poor7/Models/resolve/main/krea2_turbo_int4.safetensors) · [W8A8](https://huggingface.co/Comfy-Org/Krea-2/resolve/main/diffusion_models/krea2_turbo_int8_convrot.safetensors)
- FastWan2.2 TI2V 5B · [W8A8 DiT](https://huggingface.co/NidAll/FastWan2.2-TI2V-5B-INT8-ConvRot/resolve/main/fastwan2.2_ti2v_5b_int8_convrot.safetensors) · [UMT5-XXL Q4_0](https://huggingface.co/chatpig/umt5xxl-encoder-gguf/resolve/main/umt5xxl-encoder-q4_0.gguf) · [Wan 2.2 VAE](https://huggingface.co/Comfy-Org/Wan-2.2/resolve/main/split_files/vae/wan2.2_vae.safetensors)
- FastH3 VSA DataFree · [W8A8 DiT](https://huggingface.co/Kijai/MiniMax-H3-experimental/resolve/main/minimax_h3_fastvideo_vsa_datafree_1300step_4step_int8_convrot.safetensors) · [Qwen3-VL-32B W8A8](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors) · [W8A8 video VAE](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_int8_convrot.safetensors) · [FP32 audio VAE](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors)

### GGUF

- Z-Image Turbo Q4_0 GGUF and Q4_0 text encoder: https://huggingface.co/zhiyuanasad/z_image_turbo_adreno
- Qwen3-4B Q4_0 text encoder: https://huggingface.co/zhiyuanasad/z_image_turbo_adreno/blob/main/llm.gguf
- FLUX.2 Klein 4B Q4_0 GGUF: https://huggingface.co/zhiyuanasad/flux2_klein_adreno
- FLUX.2 Klein 9B Q4_0 DiT: https://huggingface.co/leejet/FLUX.2-klein-9B-GGUF/blob/main/flux-2-klein-9b-Q4_0.gguf
- Qwen3-8B Q4_0 text encoder: https://huggingface.co/bartowski/Qwen_Qwen3-8B-GGUF/blob/main/Qwen_Qwen3-8B-Q4_0.gguf
- Krea 2 Turbo MXFP4 MoE DiT: https://huggingface.co/gguf-org/krea-2-gguf/blob/main/krea2_turbo-mxfp4_moe.gguf
- Qwen3-VL-4B Q4_0 text encoder: https://huggingface.co/bartowski/Qwen_Qwen3-VL-4B-Instruct-GGUF/blob/main/Qwen_Qwen3-VL-4B-Instruct-Q4_0.gguf
- Qwen Image 2.1 Q4_0 DiT: https://huggingface.co/leejet/Qwen-Image-2.1-GGUF/blob/main/qwen_image_2.1-Q4_0.gguf
- Qwen3-VL-8B Q4_0 text encoder: https://huggingface.co/bartowski/Qwen_Qwen3-VL-8B-Instruct-GGUF/blob/main/Qwen_Qwen3-VL-8B-Instruct-Q4_0.gguf
- Qwen3-VL-8B F16 vision projector: https://huggingface.co/bartowski/Qwen_Qwen3-VL-8B-Instruct-GGUF/blob/main/mmproj-Qwen_Qwen3-VL-8B-Instruct-f16.gguf

## Important News

| Date | Update |
|---|---|
| 2026-09-17 | Added support for Z-Image Turbo and FLUX.2 Klein 4B. |
| 2026-09-20 | Added Hexagon NPU support for FLUX.2 Klein 9B. |
| 2026-09-21 | Added Hexagon NPU support for Krea 2 Turbo and Qwen Image 2.1. |
| 2026-10-31 | Added Hexagon NPU support for FLUX.3 Image Klein. |
| 2026-11-24 | Added Hexagon NPU support for ConvRot W4A4 and W8A8 safetensors. |
| 2026-12-28 | Added Hexagon NPU support for FastWan2.2 TI2V 5B and FastH3 VSA DataFree. |

## Hexagon NPU

### Performance

Device: Snapdragon 8 Elite, SM8750, HTP v79. Text encoder, DiT, and VAE run on HTP. Prompt: `a lovely cat`. Sampler: Euler. CFG: 1. Seed: 42. E2E includes text encoding, all sampling steps, and VAE decoding.

| Model | Resolution | Steps | Upstream Q4_0 DiT | FP8 DiT | VAE | E2E |
|---|---:|---:|---:|---:|---:|---:|
| Z-Image Turbo | 1024x1024 | 8 | **91.03 s/it** | **8.24 s/it** | 2.54 s | 82.53 s |
| FLUX.2 Klein 4B | 1024x1024 | 4 | **79.42 s/it** | **6.62 s/it** | 2.10 s | 37.38 s |
| Z-Image Turbo | 1536x1536 | 8 | **OOM** | **29.63 s/it** | 9.08 s | 265.78 s |
| FLUX.2 Klein 4B | 1536x1536 | 4 | **OOM** | **18.62 s/it** | 5.64 s | 96.98 s |
| Z-Image Turbo | 2048x2048 | 4 | **OOM** | **60.20 s/it** | 13.61 s | 275.32 s |
| FLUX.2 Klein 4B | 2048x2048 | 4 | **OOM** | **42.49 s/it** | 19.70 s | 209.52 s |

The 1024 and 1536 runs use direct VAE decode. The 2048 runs use 64x64 VAE tiles. At 1K, FP8 is 11.05x faster for Z-Image and 12.00x faster for FLUX.2 Klein than the current upstream Hexagon Q4_0/Q8_0 path.

### Images

| Z-Image Turbo | FLUX.2 Klein 4B |
|---|---|
| **1024x1024, 8 steps**<br><img src="https://github.com/user-attachments/assets/439610a3-35f9-439e-9f26-7107f11fd9bc" width="480" alt="Z-Image 1024x1024, 8 steps"> | **1024x1024, 4 steps**<br><img src="https://github.com/user-attachments/assets/18178355-8da6-426e-a3e5-8275a712b3aa" width="480" alt="FLUX.2 Klein 1024x1024, 4 steps"> |
| **1536x1536, 8 steps**<br><img src="https://github.com/user-attachments/assets/26ac18e8-5c47-421f-9216-d24eec0d8cb1" width="480" alt="Z-Image 1536x1536, 8 steps"> | **1536x1536, 4 steps**<br><img src="https://github.com/user-attachments/assets/7275c232-3327-4518-a9d1-4865ff798a80" width="480" alt="FLUX.2 Klein 1536x1536, 4 steps"> |
| **2048x2048, 4 steps**<br><img src="https://github.com/happyyzy/stable-diffusion.cpp/releases/download/qualcomm-showcase-assets/zimage_2048_s4.png" width="480" alt="Z-Image 2048x2048, 4 steps"> | **2048x2048, 4 steps**<br><img src="https://github.com/happyyzy/stable-diffusion.cpp/releases/download/qualcomm-showcase-assets/klein_2048_s4.png" width="480" alt="FLUX.2 Klein 2048x2048, 4 steps"> |

### FLUX.2 Klein 9B

Text encoder parameters are released after conditioning with `te=disk`; DiT, text encoding, and VAE execution all run on HTP.

| Resolution | Steps | Warm DiT | VAE decode | E2E |
|---|---:|---:|---:|---:|
| 1024x1024 | 4 | **15.52 s/it** | 2.25 s | **77.76 s** |

<img src="https://github.com/happyyzy/stable-diffusion.cpp/releases/download/qualcomm-showcase-assets/klein9b_q40_segmented_1024_s4.png" width="640" alt="FLUX.2 Klein 9B Q4_0, 1024x1024, 4 steps">

```sh
./sd-cli \
  --diffusion-model flux-2-klein-9b-Q4_0.gguf \
  --llm Qwen3-8B-Q4_0.gguf \
  --vae flux2-vae.safetensors \
  --backend diffusion=HTP0,te=HTP0,vae=HTP0 \
  --params-backend te=disk \
  --fa --vae-conv-direct \
  -t 4 \
  -p 'A cinematic photograph of a red fox standing on a moss-covered stone bridge in an autumn forest, golden morning light, mist between the trees, highly detailed fur, natural colors' \
  --cfg-scale 1 --steps 4 --sampling-method euler \
  -W 1024 -H 1024 --seed 42 \
  -o klein9b_q40_segmented_1024_s4.png
```

### Krea 2 Turbo

Text encoding, DiT sampling, and direct VAE decoding run on HTP. The 1K run does not use tiled VAE decoding or parameter offload.

| Resolution | Steps | Warm DiT | VAE decode | E2E |
|---|---:|---:|---:|---:|
| 1024x1024 | 8 | **19.58 s/it** | 2.84 s | **165.35 s** |

<img src="https://github.com/happyyzy/stable-diffusion.cpp/releases/download/qualcomm-showcase-assets/krea2_turbo_mxfp4_1024_s8.png" width="640" alt="Krea 2 Turbo MXFP4, 1024x1024, 8 steps">

```sh
./sd-cli \
  --diffusion-model krea2_turbo-mxfp4_moe.gguf \
  --llm Qwen_Qwen3-VL-4B-Instruct-Q4_0.gguf \
  --vae wan_2.1_vae.safetensors \
  --backend diffusion=HTP0,te=HTP0,vae=HTP0 \
  --fa --vae-conv-direct \
  -t 4 \
  -p 'A cinematic photograph of a red fox standing on a moss-covered stone bridge in an autumn forest, golden morning light, mist between the trees, highly detailed fur, natural colors' \
  --cfg-scale 1 --steps 8 --sampling-method euler \
  -W 1024 -H 1024 --seed 42 \
  -o krea2_turbo_mxfp4_1024_s8.png
```

### Commands

Place `sd-cli`, `libggml-htp-v79.so`, the model files, and the VAE files in the current directory, then run:

```sh
export LD_LIBRARY_PATH="$PWD" ADSP_LIBRARY_PATH="$PWD"
```

#### Z-Image Turbo, 1024x1024, 8 steps

```sh
./sd-cli \
  --diffusion-model z-image-turbo_fp8_scaled_e4m3fn_KJ.safetensors \
  --llm llm.gguf \
  --vae ae.safetensors \
  --backend diffusion=HTP0,te=HTP0,vae=HTP0 \
  --fa --vae-conv-direct \
  -t 4 -p "a lovely cat" --cfg-scale 1 \
  --steps 8 --sampling-method euler \
  -W 1024 -H 1024 --seed 42 \
  -o zimage_1024_s8.png
```

#### FLUX.2 Klein 4B, 1024x1024, 4 steps

```sh
./sd-cli \
  --diffusion-model flux-2-klein-4b-fp8.safetensors \
  --llm llm.gguf \
  --vae flux2-vae.safetensors \
  --backend diffusion=HTP0,te=HTP0,vae=HTP0 \
  --fa --vae-conv-direct \
  -t 8 -p "a lovely cat" --cfg-scale 1 \
  --steps 4 --sampling-method euler \
  -W 1024 -H 1024 --seed 42 \
  -o klein_1024_s4.png
```

#### Z-Image Turbo, 1536x1536, 8 steps

```sh
./sd-cli \
  --diffusion-model z-image-turbo_fp8_scaled_e4m3fn_KJ.safetensors \
  --llm llm.gguf \
  --vae ae.safetensors \
  --backend diffusion=HTP0,te=HTP0,vae=HTP0 \
  --fa --vae-conv-direct \
  -t 8 -p "a lovely cat" --cfg-scale 1 \
  --steps 8 --sampling-method euler \
  -W 1536 -H 1536 --seed 42 \
  -o zimage_1536_s8.png
```

#### FLUX.2 Klein 4B, 1536x1536, 4 steps

```sh
./sd-cli \
  --diffusion-model flux-2-klein-4b-fp8.safetensors \
  --llm llm.gguf \
  --vae flux2-vae.safetensors \
  --backend diffusion=HTP0,te=HTP0,vae=HTP0 \
  --fa --vae-conv-direct \
  -t 8 -p "a lovely cat" --cfg-scale 1 \
  --steps 4 --sampling-method euler \
  -W 1536 -H 1536 --seed 42 \
  -o klein_1536_s4.png
```

#### Z-Image Turbo, 2048x2048, 4 steps

```sh
./sd-cli \
  --diffusion-model z-image-turbo_fp8_scaled_e4m3fn_KJ.safetensors \
  --llm llm.gguf \
  --vae ae.safetensors \
  --backend diffusion=HTP0,te=HTP0,vae=HTP0 \
  --params-backend te=disk \
  --fa --vae-conv-direct \
  --vae-tiling --vae-tile-size 64x64 --vae-tile-overlap 0.25 \
  -t 4 -p "a lovely cat" --cfg-scale 1 \
  --steps 4 --sampling-method euler \
  -W 2048 -H 2048 --seed 42 \
  -o zimage_2048_s4.png
```

#### FLUX.2 Klein 4B, 2048x2048, 4 steps

```sh
./sd-cli \
  --diffusion-model flux-2-klein-4b-fp8.safetensors \
  --llm llm.gguf \
  --vae flux2-vae.safetensors \
  --backend diffusion=HTP0,te=HTP0,vae=HTP0 \
  --fa --vae-conv-direct \
  --vae-tiling --vae-tile-size 64x64 --vae-tile-overlap 0.25 \
  -t 4 -p "a lovely cat" --cfg-scale 1 \
  --steps 4 --sampling-method euler \
  -W 2048 -H 2048 --seed 42 \
  -o klein_2048_s4.png
```

### FP8 versus upstream Q4_0/Q8_0

Resolution: 1024x1024. Sampling steps: 8.

> 雨夜的未来上海外滩，镜头前是一辆旧式有轨电车穿过积水街道，街边霓虹牌同时写着“欢迎光临”“火锅”“Open 24 Hours”，远处玻璃摩天楼与石库门老建筑并列，空中漂浮无人机广告屏，屏幕上有清晰汉字“春风得意”，画面里有穿风衣的人群、红色雨伞、湿漉漉的柏油路反射青蓝与橙红灯光，构图复杂、层次深、电影感、超细节

| Upstream Q4_0 + Q8_0 | F8_E4M3 |
|---|---|
| <img src="https://github.com/user-attachments/assets/4a4bace9-1745-4d62-a295-253df1e202a6" width="480" alt="Z-Image Q4_0 plus Q8_0"> | <img src="https://github.com/user-attachments/assets/bb2dc13b-e161-464b-8f35-2cb9a88486ba" width="480" alt="Z-Image F8_E4M3"> |

### Image editing

Z-Image Turbo generates the reference image, then FLUX.2 Klein removes the Einstein field equation while preserving the rest of the scene.

| Z-Image Turbo reference | FLUX.2 Klein edit |
|---|---|
| **1024x1024, 8 steps**<br><img src="https://github.com/happyyzy/stable-diffusion.cpp/releases/download/qualcomm-showcase-assets/zimage_einstein_1024_s8.png" width="480" alt="Einstein teaching in front of a blackboard"> | **1024x1024, 4 steps**<br><img src="https://github.com/happyyzy/stable-diffusion.cpp/releases/download/qualcomm-showcase-assets/klein_edit_remove_equation_1024_s4.png" width="480" alt="Einstein field equation removed from the blackboard"> |

Krea 2 Turbo's text editing is shit.

| Krea 2 Turbo, 1 step | Krea 2 Turbo, 8 steps |
|---|---|
| **1024x1024, 1 step**<br><img src="https://github.com/happyyzy/stable-diffusion.cpp/releases/download/qualcomm-showcase-assets/krea2_edit_remove_equation_1024_s1.png" width="480" alt="Krea 2 Turbo edit, 1 step"> | **1024x1024, 8 steps**<br><img src="https://github.com/happyyzy/stable-diffusion.cpp/releases/download/qualcomm-showcase-assets/krea2_edit_remove_equation_1024_s8.png" width="480" alt="Krea 2 Turbo edit, 8 steps"> |

| FLUX.2 Klein 9B Q4_0 | Qwen Image 2.1 Q4_0 |
|---|---|
| **1024x1024, 4 steps**<br><img src="https://github.com/happyyzy/stable-diffusion.cpp/releases/download/qualcomm-showcase-assets/klein9b_edit_remove_equation_1024_s4.png" width="480" alt="FLUX.2 Klein 9B edit"> | **1024x1024, 20 steps**<br><img src="https://github.com/happyyzy/stable-diffusion.cpp/releases/download/qualcomm-showcase-assets/qwen21_edit_remove_equation_1024_s20.png" width="480" alt="Qwen Image 2.1 edit"> |

With the F8_E4M3 DiT, Qwen Image 2.1 appears to produce a good edit with only one sampling step.

| Qwen Image 2.1 FP8, 1 step | Qwen Image 2.1 FP8, 20 steps |
|---|---|
| **1024x1024, 1 step**<br><img src="https://github.com/happyyzy/stable-diffusion.cpp/releases/download/qualcomm-showcase-assets/qwen21_fp8_edit_remove_equation_1024_s1.png" width="480" alt="Qwen Image 2.1 FP8 edit, 1 step"> | **1024x1024, 20 steps**<br><img src="https://github.com/happyyzy/stable-diffusion.cpp/releases/download/qualcomm-showcase-assets/qwen21_fp8_edit_remove_equation_1024_s20.png" width="480" alt="Qwen Image 2.1 FP8 edit, 20 steps"> |

#### Generate the reference with Z-Image Turbo

```sh
./sd-cli \
  --diffusion-model z-image-turbo_fp8_scaled_e4m3fn_KJ.safetensors \
  --llm llm.gguf \
  --vae ae.safetensors \
  --backend diffusion=HTP0,te=HTP0,vae=HTP0 \
  --fa --vae-conv-direct \
  -t 4 \
  -p "爱因斯坦站在黑板前教学，身前是有SJTU标志的讲台桌，手持粉笔。黑板上清晰写着爱因斯坦场方程：G_μν + Λg_μν = 8πG T_μν；以及麦克斯韦方程微分形式：dF = 0，d*F = *J。写实风格，大学课堂，学术氛围。" \
  --cfg-scale 1 --steps 8 --sampling-method euler \
  -W 1024 -H 1024 --seed 42 \
  -o zimage_einstein_1024_s8.png
```

#### Edit with Qwen Image 2.1 Q4_0

```sh
./sd-cli \
  --diffusion-model qwen_image_2.1-Q4_0.gguf \
  --llm Qwen_Qwen3-VL-8B-Instruct-Q4_0.gguf \
  --llm_vision mmproj-Qwen_Qwen3-VL-8B-Instruct-f16.gguf \
  --vae qwen_image_2.1_vae_bf16.safetensors \
  --backend diffusion=HTP0,te=HTP0,vae=HTP0 \
  --params-backend te=disk \
  --fa --vae-conv-direct \
  -t 4 \
  -p "删除黑板上的爱因斯坦场方程‘G_μν + Λg_μν = 8πG T_μν’，将该公式擦除干净并自然补全黑板背景。保留麦克斯韦方程‘dF = 0，d*F = *J’、爱因斯坦、带SJTU标志的讲台桌、粉笔、大学课堂和其他画面内容不变，保持写实风格。" \
  --ref-image zimage_einstein_1024_s8.png \
  --cfg-scale 1 --steps 20 --sampling-method euler \
  -W 1024 -H 1024 --seed 42 \
  -o qwen21_edit_remove_equation_1024_s20.png
```

## Adreno GPU

| Model | Size / steps | Before s/it | After s/it | Before sampling (s) | After sampling (s) |
|---|---|---:|---:|---:|---:|
| Klein 4B | 512 / 4 | 11.81 | 5.45 | 52.76 | 25.54 |
| Klein 4B | 1024 / 4 | 37.65 | 21.15 | 154.09 | 90.84 |
| Z-Image Turbo | 512 / 8 | 12.65 | 6.88 | 107.48 | 60.59 |
| Z-Image Turbo | 1024 / 8 | 65.03 | 36.27 | 505.22 | 292.91 |

### Images

| Case | Before | After |
|---|---|---|
| Klein 512, 4 steps | ![Klein 512 before](https://raw.githubusercontent.com/happyyzy/ggml/a12c1c4bef30676c421626b23b27e1ffafb98698/adreno-qkv-preprocess-20260905/klein-before-512.png) | ![Klein 512 after](https://raw.githubusercontent.com/happyyzy/ggml/a12c1c4bef30676c421626b23b27e1ffafb98698/adreno-qkv-preprocess-20260905/klein-after-512.png) |
| Klein 1024, 4 steps | ![Klein 1024 before](https://raw.githubusercontent.com/happyyzy/ggml/a12c1c4bef30676c421626b23b27e1ffafb98698/adreno-qkv-preprocess-20260905/klein-before-1024.png) | ![Klein 1024 after](https://raw.githubusercontent.com/happyyzy/ggml/a12c1c4bef30676c421626b23b27e1ffafb98698/adreno-qkv-preprocess-20260905/klein-after-1024.png) |
| Z-Image 512, 8 steps | ![Z-Image 512 before](https://raw.githubusercontent.com/happyyzy/ggml/a12c1c4bef30676c421626b23b27e1ffafb98698/adreno-qkv-preprocess-20260905/zimage-before-512.png) | ![Z-Image 512 after](https://raw.githubusercontent.com/happyyzy/ggml/a12c1c4bef30676c421626b23b27e1ffafb98698/adreno-qkv-preprocess-20260905/zimage-after-512.png) |
| Z-Image 1024, 8 steps | ![Z-Image 1024 before](https://raw.githubusercontent.com/happyyzy/ggml/a12c1c4bef30676c421626b23b27e1ffafb98698/adreno-qkv-preprocess-20260905/zimage-before-1024.png) | ![Z-Image 1024 after](https://raw.githubusercontent.com/happyyzy/ggml/a12c1c4bef30676c421626b23b27e1ffafb98698/adreno-qkv-preprocess-20260905/zimage-after-1024.png) |

### Commands

Build with `GGML_OPENCL_USE_ADRENO_KERNELS=ON`.

```sh
export GGML_OPENCL_Q4_0_DENSE_DP4A=1
export GGML_OPENCL_XMEM_SDPA=1
```

#### Klein 512

```sh
./sd-cli --diffusion-model models/flux-2-klein-4b-Q4_0.gguf --llm models/qwen_3_4b-Q4_0.gguf --vae models/flux2-vae.safetensors -p 'a lovely cat' --cfg-scale 1 --guidance 3.5 --steps 4 --seed 42 -W 512 -H 512 --diffusion-fa --vae-conv-direct -t 4 -v -o klein_512.png
```

#### Klein 1024

```sh
./sd-cli --diffusion-model models/flux-2-klein-4b-Q4_0.gguf --llm models/qwen_3_4b-Q4_0.gguf --vae models/flux2-vae.safetensors -p 'a lovely cat' --cfg-scale 1 --guidance 3.5 --steps 4 --seed 42 -W 1024 -H 1024 --diffusion-fa --vae-conv-direct -t 4 -v -o klein_1024.png
```

#### Z-Image 512

```sh
./sd-cli --diffusion-model models/z_image_turbo-Q4_0-nobf16.gguf --llm models/qwen_3_4b-Q4_0.gguf --vae models/ae_old.safetensors -p 'a lovely cat wearing black sunglasses, studio photo' --cfg-scale 1 --guidance 3.5 --steps 8 --seed 42 -W 512 -H 512 --diffusion-fa --vae-conv-direct -t 4 -v -o zimage_512.png
```

#### Z-Image 1024

```sh
./sd-cli --diffusion-model models/z_image_turbo-Q4_0-nobf16.gguf --llm models/qwen_3_4b-Q4_0.gguf --vae models/ae_old.safetensors -p 'a lovely cat wearing black sunglasses, studio photo' --cfg-scale 1 --guidance 3.5 --steps 8 --seed 42 -W 1024 -H 1024 --diffusion-fa --vae-conv-direct -t 4 -v -o zimage_1024.png
```
