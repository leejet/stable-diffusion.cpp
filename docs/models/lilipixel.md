# LiliPixel V1

LiliPixel V1 draws 16 x 16, 32 x 32 or 64 x 64 pixel-art sprites and scenes in one
pass: a 190M pixel-space rectified-flow DiT plus the voyage-4-nano prompt reader
(Qwen3-0.6B with bidirectional attention and an embedding head). It denoises RGBA
pixels directly in [-1, 1], so there is no VAE; sprites keep a transparent
background, and the 64 x 64 canvas also draws full-frame scenes.

## Model files

| Component | Weights and downloads | CLI option | Requirement |
| --- | --- | --- | --- |
| LiliPixel V1 drawing model | [Safetensors](https://huggingface.co/Pinkstack/LiliPixel-V1-190M/tree/main/transformer) (`diffusion_pytorch_model.safetensors`) | `--model` | Required |
| voyage-4-nano prompt reader | [Safetensors](https://huggingface.co/MongoDB/voyage-4-nano/tree/main) (`model.safetensors`) | `--llm` | Required |
| voyage-4-nano tokenizer | [tokenizer.json](https://huggingface.co/MongoDB/voyage-4-nano/tree/main) | `--tokenizer` | Required |

The drawing model ships at f32 (0.7 GiB) and the prompt reader at bf16 (0.7 GiB);
both load with any weight type, and the graph runs in f32 regardless. The
weights are permissively licensed: the drawing model under
[OpenMDW-1.1](https://www.openmdw.org/licenses/openmdw-1.1) and the prompt
reader under Apache-2.0; OpenMDW-1.1 places no restriction on commercial use or
on generated outputs (redistribution must retain the licence and notices).

Any weight load type works for the drawing model. A GGUF export at the stored
f32 is byte-identical to the safetensors run; `q8_0` (0.2 GiB) is visually
indistinguishable; `q4_K` (0.1 GiB) still draws correct sprites with slightly
softer detail; and loading the safetensors with `--type f16` shifts only a few
pixel values.

```powershell
.\bin\Release\sd-cli.exe -M convert `
  -m ..\models\lilipixel\diffusion_pytorch_model.safetensors `
  -o ..\models\lilipixel\lilipixel-q8_0.gguf `
  --type q8_0
```

```sh
./bin/sd-cli -M convert \
  -m ../models/lilipixel/diffusion_pytorch_model.safetensors \
  -o ../models/lilipixel/lilipixel-q8_0.gguf \
  --type q8_0
```

## Usage

### Web UI

Follow the [Web UI guide](../../examples/server/README.md#web-ui) to start the
server, then select the recipe below. Fill the component slots: selecting the
required components enables **Generate**, and the job loads them alongside
sampling. Use the files and compatibility requirements in
[Model files](#model-files).

| Recipe | Component slots |
| --- | --- |
| LiliPixel V1 (`lilipixel`) | `diffusion_model`, `llm`, `tokenizer` |

Slot IDs correspond to CLI component options: `diffusion_model` uses `--model`,
`llm` uses `--llm`, and `tokenizer` uses `--tokenizer`. The canvas must be 16, 32
or 64; img2img, masking and preview are disabled for this recipe.

### DGL

| Example | Description |
| --- | --- |
| [Text to image](../../dgl-templates/lilipixel/lilipixel-txt2img.dgl) | Draw a sprite or scene and save its image. |

#### Run a script

Edit paths, prompts and settings in the script's `var` block, then run from the
repository root. Paths inside the script resolve from the working directory.

**Windows (PowerShell)**

```powershell
.\build\bin\Release\sd-cli.exe -M dgl --script .\dgl-templates\lilipixel\lilipixel-txt2img.dgl
```

**Linux/macOS**

```sh
./build/bin/sd-cli -M dgl --script dgl-templates/lilipixel/lilipixel-txt2img.dgl
```

Add `--check` to validate syntax and types without loading weights. See the
[shared run instructions](../dgl/README.md#run-an-example) for build paths and
the server's file-access rules.

### Legacy CLI

CLI examples use the [shared path and shell conventions](README.md#example-conventions).
The canvas must be 16 x 16, 32 x 32 or 64 x 64. The defaults follow the model
card: 30 steps at guidance 3 (the model card suggests 50 steps for 64 x 64; 30
is close enough in practice). The prompt is a caption; short prompts work, and
explicit counts read literally.

#### A sprite at 16 x 16

The smallest canvas produces simple icon-style sprites. The prompt is a caption;
append `, transparent background` for sprites meant to sit on any backdrop.

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  --model ..\models\lilipixel\diffusion_pytorch_model.safetensors `
  --llm ..\models\lilipixel\voyage-4-nano-model.safetensors `
  --tokenizer ..\models\lilipixel\tokenizer.json `
  --prompt "a mushroom, transparent background" `
  --steps 30 --cfg-scale 3 --width 16 --height 16 --seed 7 -o mushroom.png
```

**Linux/macOS**

```sh
./bin/sd-cli \
  --model ../models/lilipixel/diffusion_pytorch_model.safetensors \
  --llm ../models/lilipixel/voyage-4-nano-model.safetensors \
  --tokenizer ../models/lilipixel/tokenizer.json \
  --prompt "a mushroom, transparent background" \
  --steps 30 --cfg-scale 3 --width 16 --height 16 --seed 7 -o mushroom.png
```

<img width="160" alt="LiliPixel V1 sprite: a mushroom" src="../../assets/lilipixel/mushroom.png" />

#### A sprite at 32 x 32

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  --model ..\models\lilipixel\diffusion_pytorch_model.safetensors `
  --llm ..\models\lilipixel\voyage-4-nano-model.safetensors `
  --tokenizer ..\models\lilipixel\tokenizer.json `
  --prompt "a lovely cat, transparent background" `
  --steps 30 --cfg-scale 3 --width 32 --height 32 --seed 96 -o cat.png
```

**Linux/macOS**

```sh
./bin/sd-cli \
  --model ../models/lilipixel/diffusion_pytorch_model.safetensors \
  --llm ../models/lilipixel/voyage-4-nano-model.safetensors \
  --tokenizer ../models/lilipixel/tokenizer.json \
  --prompt "a lovely cat, transparent background" \
  --steps 30 --cfg-scale 3 --width 32 --height 32 --seed 96 -o cat.png
```

<img width="192" alt="LiliPixel V1 sprite: an orange and white cat" src="../../assets/lilipixel/cat.png" />

#### The model card defaults

Same defaults as above without passing `--steps` / `--cfg-scale`: 30 steps at
guidance 3.

<img width="192" alt="LiliPixel V1 sprite: a red fox" src="../../assets/lilipixel/fox.png" />

#### A scene at 64 x 64

The 64 x 64 canvas uses patch size 2 (a separate projection and output head) and
draws full-frame scenes. Scene captions follow the training pattern -- subject,
action, `on <colour> background` -- and prefixing with `realistic photo, `
enables the model's realism mode.

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  --model ..\models\lilipixel\diffusion_pytorch_model.safetensors `
  --llm ..\models\lilipixel\voyage-4-nano-model.safetensors `
  --tokenizer ..\models\lilipixel\tokenizer.json `
  --prompt "realistic photo, a small wooden cabin on a green forest background" `
  --steps 50 --cfg-scale 3 --width 64 --height 64 --seed 11 -o cabin.png
```

**Linux/macOS**

```sh
./bin/sd-cli \
  --model ../models/lilipixel/diffusion_pytorch_model.safetensors \
  --llm ../models/lilipixel/voyage-4-nano-model.safetensors \
  --tokenizer ../models/lilipixel/tokenizer.json \
  --prompt "realistic photo, a small wooden cabin on a green forest background" \
  --steps 50 --cfg-scale 3 --width 64 --height 64 --seed 11 -o cabin.png
```

<img width="256" alt="LiliPixel V1 scene: a small wooden cabin in a forest" src="../../assets/lilipixel/cabin.png" />

#### Generate four and pick the best

The model card notes the 190M model is not the strongest pixel-art DiT and
recommends generating a few candidates per prompt. A batch of four takes seconds
on a GPU and about a minute on CPU.

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  --model ..\models\lilipixel\diffusion_pytorch_model.safetensors `
  --llm ..\models\lilipixel\voyage-4-nano-model.safetensors `
  --tokenizer ..\models\lilipixel\tokenizer.json `
  --prompt "a knight with a sword, transparent background" `
  --steps 30 --cfg-scale 3 --width 32 --height 32 --seed 2024 --batch-count 4 -o knight.png
```

**Linux/macOS**

```sh
./bin/sd-cli \
  --model ../models/lilipixel/diffusion_pytorch_model.safetensors \
  --llm ../models/lilipixel/voyage-4-nano-model.safetensors \
  --tokenizer ../models/lilipixel/tokenizer.json \
  --prompt "a knight with a sword, transparent background" \
  --steps 30 --cfg-scale 3 --width 32 --height 32 --seed 2024 --batch-count 4 -o knight.png
```

<img width="438" alt="LiliPixel V1 batch of four knight sprites" src="../../assets/lilipixel/knights.png" />

## Notes and limitations

- The canvas must be exactly 16, 32 or 64; other sizes are rejected. img2img,
  masking and preview are not supported.
- **16 x 16 and 32 x 32 always come back with a transparent background; 64 x
  64 is never transparent** -- the 64 x 64 canvas was trained without transparent
  pixels, so its alpha channel is effectively opaque and it is RGB-only in
  practice. Do not ask 64 x 64 for sprites on transparency; use 16 or 32.
- For the best sprite results append `, transparent background` to the caption
  (the exact phrase from the training captions). For 64 x 64 scenes use the
  training pattern -- subject, action, `on <colour> background` -- and prefix with
  `realistic photo, ` for realism mode.
- Keep prompts simple and descriptive. The model has not been trained to
  generate text, and niche objects read better described than named (prompt "a
  cute light blue shark plushy" rather than a brand name).
- Subject counts are limited: more than one subject is hard at 16 x 16, more
  than about three at 32 x 32, and complex 64 x 64 scenes can become incoherent.
  64 x 64 also hallucinates subjects most often -- the model card suggests
  8-16 candidates there.
- Specific prompts (shapes, arrows, exact colours) can benefit from raising the
  guidance above the default 3, e.g. `--cfg-scale 3.5`.
- `--negative-prompt` has no effect: the model's unconditional CFG branch swaps
  in a learned null caption, and that is the only negative condition it knows.
- Captions are capped at 96 tokens; longer captions are cut from the end. There
  is no chat template: the caption is read as plain tokens.
- The model is small (190M) and fast: about 40 s per 32 x 32 image at 8 steps on
  an 8-core CPU, and a few seconds on a recent GPU. The model card recommends
  generating several images per prompt and keeping the best.
- The weights are permissively licensed (drawing model: OpenMDW-1.1, prompt
  reader: Apache-2.0); redistribution must retain the licence and notices.