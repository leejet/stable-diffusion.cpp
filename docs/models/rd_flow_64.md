# RD Flow 64

RD Flow 64 draws 64 x 64 pixel-art sprites in one pass: a 271M pixel-space flow
model plus the first 27 layers of Qwen3-VL-4B as the prompt reader. It returns a
palette and one palette index per pixel, so the output is an exact-colour RGBA
sprite rather than a decoded latent; the background stays transparent by default.

## Model files

| Component | Weights and downloads | CLI option | Requirement |
| --- | --- | --- | --- |
| RD Flow 64 drawing model | [Safetensors](https://huggingface.co/Retro-Diffusion/rd-flow-64) (`rd-flow-64.safetensors`) | `--model` | Required |
| Qwen3-VL prompt reader (layers 0-26) | [Safetensors](https://huggingface.co/Retro-Diffusion/rd-flow-64) (`text_encoder_model.safetensors`) | `--llm` | Required |
| Qwen3-VL tokenizer | [tokenizer.json](https://huggingface.co/Retro-Diffusion/rd-flow-64/tree/main/text_encoder) | `--tokenizer` | Required |

The prompt reader ships trimmed: `text_encoder_model.safetensors` holds
`embed_tokens`, decoder layers 0-26 and the final norm, and the caption is
encoded as plain tokens with no chat template.

By default the prompt reader loads at f16 (5.9 GiB) and the drawing model at
f16 (0.5 GiB); `--type f32` raises them to 11.6 GiB and 1.0 GiB.

Any weight load type works, including the f16 default and quantized GGUF. The
port keeps activations in f32 regardless, so f16 weights do not overflow the way
`model.half()` does in the Python reference; only the stored weights lose
precision. **For the most accurate results, load the drawing model at bf16 or
f32** (`--type bf16` or `--type f32`). f16 and quantized weights still draw, but
the slightly different weights shift the extracted palette, so a handful of
pixels land on neighbouring colours (about 290 of the 4096 at f16, fewer at f32);
see the caveat under [Notes and limitations](#notes-and-limitations).

GGUF exports work too: an f32 GGUF is byte-identical to the safetensors run, and
`q8_0` (0.27 GiB) keeps the composition and counts while shifting the palette a
little in gradient skies. `q4_K` (0.14 GiB) still draws a lighthouse-like scene
but small subjects degrade (gulls turn into blobs), so prefer `q8_0` or better.

```sh
./bin/sd-cli -M convert \
  -m ../models/rd-flow-64/rd-flow-64.safetensors \
  -o ../models/rd-flow-64/rd-flow-64.q8_0.gguf \
  --type q8_0
```

## Usage

### Web UI

Follow the [Web UI guide](../../examples/server/README.md#web-ui) to start the
server, then select the recipe below. Fill the component slots and click
**Load models**. Use the files and compatibility requirements in
[Model files](#model-files).

| Recipe | Component slots |
| --- | --- |
| RD Flow 64 (`rd-flow-64`) | `diffusion_model`, `llm`, `tokenizer` |

Slot IDs correspond to CLI component options: `diffusion_model` uses `--model`,
`llm` uses `--llm`, and `tokenizer` uses `--tokenizer`. The canvas is fixed at
64 x 64, and img2img, masking and preview are disabled for this recipe. The
palette, background and other sampler settings in [Options](#options) are
available through the DGL editor.

### DGL

| Example | Description |
| --- | --- |
| [Text to image](../../dgl-templates/rd_flow_64/rd-flow-64-txt2img.dgl) | Draw a sprite and save its image, palette and per-pixel token map. |

#### Run a script

Edit paths, prompts and settings in the script's `var` block, then run from the
repository root. Paths inside the script resolve from the working directory.

**Windows (PowerShell)**

```powershell
.\build\bin\Release\sd-cli.exe -M dgl --script `.\dgl-templates\rd_flow_64\rd-flow-64-txt2img.dgl
```

**Linux/macOS**

```sh
./build/bin/sd-cli -M dgl --script dgl-templates/rd_flow_64/rd-flow-64-txt2img.dgl
```

Add `--check` to validate syntax and types without loading weights. See the
[shared run instructions](../dgl/README.md#run-an-example) for build paths and
the server's file-access rules.

Pixel-space generation runs through the `image_pixel` program, and the drawing
loop is the `rd_flow::sample` built-in (see [DGL
built-ins](../dgl-builtins.md)). It owns its shifted schedule, applies guidance
by dropping the prompt rows (the model has no negative prompt), extracts the
palette partway through the run, then commits pointer-head palette tokens per
pixel. It returns a dict: `image` (RGBA float pixels in 0..1), `palette` (the
colours it drew with, three values per slot) and `tokens` (0 for a transparent
pixel; otherwise a positive token `t` naming palette entry `t - 1`, so tokens are
not direct palette indices). The [worked program](../../dgl-templates/rd_flow_64/rd-flow-64-txt2img.dgl)
saves all three. Beyond `steps` and `guidance` it
takes the reference defaults: `interval_lo` / `interval_hi` (guidance window),
`shift`, `palette_at`, `pointer_from`, `commit_from`, `commit_thresh`,
`max_colours`, `merge`, `background` (`transparent` or `opaque`) and `source`.
`palette` locks every pixel to a comma-separated list of `#rrggbb` colours
instead of letting the model choose one. A script may also point `palette` at a
palette file (`.hex`, `.txt`, `.gpl`, `.pal`); that file access belongs to DGL
scripts under the server's file-access rules, and the CLI and the native image
interface deliberately take inline colours only.

Write the noise as `[4, width, height, 1]`:

```dgl
noise = tensor::randn_like(tensor::zeros([4, width, height, 1]), rng = sampler_rng)
```

Why that shape, and how a fixed seed maps to the reference's noise, is covered in
the [RD Flow 64 internals notes](../development/rd_flow_64_internals.md#noise-layout-and-seeded-parity).

### Legacy CLI

CLI examples use the [shared path and shell conventions](README.md#example-conventions).
The canvas is fixed at 64 x 64; `--width` / `--height` are ignored. `--steps`
and `--cfg-scale` map to the sampler's steps and guidance, and the model-specific
settings are in [Options](#options). The prompt is a caption, not a keyword list:
subjects, counts, layout, outline weight and palette intent all read through.

Every image below is the 64 x 64 result scaled x4 with nearest neighbour, from a
CPU build with `--rng cpu` and `--cfg-scale 4`; the seed and steps are in each
command.

#### A caption, not a keyword list

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  --model ..\models\rd-flow-64\rd-flow-64.safetensors `
  --llm ..\models\rd-flow-64\text_encoder_model.safetensors `
  --tokenizer ..\models\rd-flow-64\text_encoder\tokenizer.json `
  --prompt "A small glass flask of red health potion stands upright, centred in the frame. The flask has a rounded, bulbous body that tapers upward into a narrow neck, topped with a short cork stopper in warm tan-brown. The glass is rendered in pale translucent blue-white, with a bright white highlight running down the left side of the bulb. Inside, the red liquid fills the lower two-thirds of the flask, its surface forming a flat horizontal line just below the neck. The liquid is a deep crimson at the bottom, shifting to a lighter red near the top, with a few darker red swirls and a single small bubble rising near the centre. The cork is slightly wider than the neck and sits flush on top, its surface marked with faint darker brown lines. The flask rests on a flat base with no feet or stand. It faces forward, standing still and upright, its widest point at the middle of the body. The flask is centred and fills roughly the middle third of the frame, surrounded by empty space. The whole flask is visible with a clear margin on every side and nothing cut off. The background is transparent. A dark outline surrounds the flask, with soft shading and a light source from the upper left, giving a saturated palette of red, pale blue-white, tan and dark brown." `
  --seed 5 --steps 16 --cfg-scale 4 --rng cpu -o flask.png
```

**Linux/macOS**

```sh
./bin/sd-cli \
  --model ../models/rd-flow-64/rd-flow-64.safetensors \
  --llm ../models/rd-flow-64/text_encoder_model.safetensors \
  --tokenizer ../models/rd-flow-64/text_encoder/tokenizer.json \
  --prompt "A small glass flask of red health potion stands upright, centred in the frame. The flask has a rounded, bulbous body that tapers upward into a narrow neck, topped with a short cork stopper in warm tan-brown. The glass is rendered in pale translucent blue-white, with a bright white highlight running down the left side of the bulb. Inside, the red liquid fills the lower two-thirds of the flask, its surface forming a flat horizontal line just below the neck. The liquid is a deep crimson at the bottom, shifting to a lighter red near the top, with a few darker red swirls and a single small bubble rising near the centre. The cork is slightly wider than the neck and sits flush on top, its surface marked with faint darker brown lines. The flask rests on a flat base with no feet or stand. It faces forward, standing still and upright, its widest point at the middle of the body. The flask is centred and fills roughly the middle third of the frame, surrounded by empty space. The whole flask is visible with a clear margin on every side and nothing cut off. The background is transparent. A dark outline surrounds the flask, with soft shading and a light source from the upper left, giving a saturated palette of red, pale blue-white, tan and dark brown." \
  --seed 5 --steps 16 --cfg-scale 4 --rng cpu -o flask.png
```

<img width="256" alt="RD Flow 64 sprite: a red health potion flask with a cork stopper" src="../../assets/rd_flow_64/sprite.png" />

The caption is the worked example from the reference's `PROMPTING.md` (about 190
words): what the object is, its parts, the liquid level and
highlight, how much of the frame it fills, "The background is transparent", and
the palette intent last. Each of those reads through. Long captions with explicit
counts ("three gulls, one tall pine") are followed literally.

A drawing is a palette plus one palette slot per pixel, and both are recoverable.
[The DGL example](../../dgl-templates/rd_flow_64/rd-flow-64-txt2img.dgl) saves them as tensors
for the same prompt and seed, and its sprite is byte-identical to the one above:

| token map (grey = slot index) | the 37 colours it picked |
| --- | --- |
| <img width="128" alt="per-pixel palette slot map of the flask sprite" src="../../assets/rd_flow_64/dgl_tokens.png" /> | <img width="512" alt="the 37-colour palette the model extracted" src="../../assets/rd_flow_64/dgl_palette.png" /> |

#### Palette size

The model picks its own palette, and `--rd-flow-max-colours` caps it. Same seed
as above, 8 slots instead of 64 (append these to the command):

```sh
  --seed 5 --steps 16 --rng cpu --rd-flow-max-colours 8
```

<img width="256" alt="the same flask drawn with at most 8 colours" src="../../assets/rd_flow_64/max_colours_8.png" />

#### A palette you supply

`--rd-flow-palette` locks every pixel to a fixed set of colours given as an
inline list (the reference's `--palette`, which also reads `.hex`/`.txt`/`.gpl`/`.pal`
files; DGL scripts can still pass those paths to `rd_flow::sample`). Describe
colours that exist in the palette you pass:

```sh
  --seed 5 --steps 16 --rng cpu \
  --rd-flow-palette "#e8d8c3,#c0392b,#7e1d14,#f0f4f8,#3f6f9c,#b07a3b,#4a3421,#1a1a1a"
```

| result | the palette it was given |
| --- | --- |
| <img width="256" alt="flask sprite drawn from a locked eight-colour palette" src="../../assets/rd_flow_64/locked_palette.png" /> | <img width="256" alt="the eight locked colours" src="../../assets/rd_flow_64/locked_palette_strip.png" /> |

The green it was offered went unused: the caption asked for red, tan and
blue-white.

The CLI takes the lock as inline colours only. Palette files (`.hex`, `.txt`,
`.gpl`, `.pal`) are read by DGL scripts, not by this interface; a path is
rejected with an error rather than opened:

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  --model ..\models\rd-flow-64\rd-flow-64.safetensors `
  --llm ..\models\rd-flow-64\text_encoder_model.safetensors `
  --tokenizer ..\models\rd-flow-64\text_encoder\tokenizer.json `
  --prompt "a mossy stone bridge over a stream" `
  --rd-flow-palette "#e8d8c3,#c0392b,#7e1d14,#f0f4f8,#3f6f9c,#b07a3b" `
  --rd-flow-background opaque `
  --seed 1 --rng cpu -o bridge.png
```

**Linux/macOS**

```sh
./bin/sd-cli \
  --model ../models/rd-flow-64/rd-flow-64.safetensors \
  --llm ../models/rd-flow-64/text_encoder_model.safetensors \
  --tokenizer ../models/rd-flow-64/text_encoder/tokenizer.json \
  --prompt "a mossy stone bridge over a stream" \
  --rd-flow-palette "#e8d8c3,#c0392b,#7e1d14,#f0f4f8,#3f6f9c,#b07a3b" \
  --rd-flow-background opaque \
  --seed 1 --rng cpu -o bridge.png
```

#### A full-frame scene instead of a sprite

`--rd-flow-background opaque` is the reference's `--opaque`: the caption describes
a scene edge to edge rather than an object with a margin.

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  --model ..\models\rd-flow-64\rd-flow-64.safetensors `
  --llm ..\models\rd-flow-64\text_encoder_model.safetensors `
  --tokenizer ..\models\rd-flow-64\text_encoder\tokenizer.json `
  --prompt "A landscape scene centers on a winding dirt path running through an autumn forest. The path begins at the bottom center of the frame, a strip of packed brown earth scattered with small grey pebbles and fallen orange leaves, and curves upward and to the right before disappearing behind a stand of trees. Tall deciduous trees line both sides of the path, their trunks dark brown and grey, rising from the lower edge to the top of the frame. The canopy fills the upper half with dense clusters of orange, red, and golden yellow leaves, with a few bare branches showing through. On the left side of the path, a large maple tree leans slightly inward, its trunk thick and gnarled, its leaves the deepest red in the scene. On the right, thinner birch trees with pale white bark stand in a loose row, their yellow leaves catching the light. Fallen leaves carpet the ground on both sides of the path in overlapping patches of orange, brown, and dull red. In the distance, the path narrows between the trunks toward a soft, hazy gap of pale blue sky and distant grey-green hills. The view is a wide scene with the path centered and the trees framing both edges. The rendering uses black outlines, flat color fills with simple two-tone shading, and a warm autumn palette of orange, red, yellow, brown, and pale blue." `
  --seed 2 --steps 16 --cfg-scale 4 --rng cpu --rd-flow-background opaque -o path.png
```

**Linux/macOS**

```sh
./bin/sd-cli \
  --model ../models/rd-flow-64/rd-flow-64.safetensors \
  --llm ../models/rd-flow-64/text_encoder_model.safetensors \
  --tokenizer ../models/rd-flow-64/text_encoder/tokenizer.json \
  --prompt "A landscape scene centers on a winding dirt path running through an autumn forest. The path begins at the bottom center of the frame, a strip of packed brown earth scattered with small grey pebbles and fallen orange leaves, and curves upward and to the right before disappearing behind a stand of trees. Tall deciduous trees line both sides of the path, their trunks dark brown and grey, rising from the lower edge to the top of the frame. The canopy fills the upper half with dense clusters of orange, red, and golden yellow leaves, with a few bare branches showing through. On the left side of the path, a large maple tree leans slightly inward, its trunk thick and gnarled, its leaves the deepest red in the scene. On the right, thinner birch trees with pale white bark stand in a loose row, their yellow leaves catching the light. Fallen leaves carpet the ground on both sides of the path in overlapping patches of orange, brown, and dull red. In the distance, the path narrows between the trunks toward a soft, hazy gap of pale blue sky and distant grey-green hills. The view is a wide scene with the path centered and the trees framing both edges. The rendering uses black outlines, flat color fills with simple two-tone shading, and a warm autumn palette of orange, red, yellow, brown, and pale blue." \
  --seed 2 --steps 16 --cfg-scale 4 --rng cpu --rd-flow-background opaque -o path.png
```

<img width="256" alt="RD Flow 64 opaque output: an autumn forest path" src="../../assets/rd_flow_64/opaque.png" />

#### Counts in a short caption

A twelve-word caption is far below the 120-200 words the model likes, but
explicit counts still read: a lighthouse, a cliff, a gradient sky, one pine and
three gulls.

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  --model ..\models\rd-flow-64\rd-flow-64.safetensors `
  --llm ..\models\rd-flow-64\text_encoder_model.safetensors `
  --tokenizer ..\models\rd-flow-64\text_encoder\tokenizer.json `
  --prompt "a lighthouse on a cliff at dusk; three gulls, one tall pine, gradient sky" `
  --seed 7 --steps 16 --cfg-scale 4 --rng cpu -o lighthouse.png
```

**Linux/macOS**

```sh
./bin/sd-cli \
  --model ../models/rd-flow-64/rd-flow-64.safetensors \
  --llm ../models/rd-flow-64/text_encoder_model.safetensors \
  --tokenizer ../models/rd-flow-64/text_encoder/tokenizer.json \
  --prompt "a lighthouse on a cliff at dusk; three gulls, one tall pine, gradient sky" \
  --seed 7 --steps 16 --cfg-scale 4 --rng cpu -o lighthouse.png
```

<img width="256" alt="RD Flow 64 output from a short caption with explicit counts" src="../../assets/rd_flow_64/lighthouse.png" />

## Options

`--steps` and `--cfg-scale` are the reference's steps and guidance. The remaining
sampler knobs the reference draws with are model-specific CLI options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--rd-flow-palette` | empty | Lock every pixel to these colours: a comma-separated list of `#rrggbb`. Empty lets the model choose its own. Palette files are not read here (a path is an error); DGL scripts can pass a file to `rd_flow::sample` instead. |
| `--rd-flow-background` | `transparent` | `opaque` asks for a full-frame picture instead of a sprite. It is a conditioning token, not a guarantee: the model can still leave pixels on the transparent slot. |
| `--rd-flow-shift` | `3` | Schedule shift; higher spends more steps at the noisy end. |
| `--rd-flow-palette-at` | `0.6` | The `t` at which the drawing's palette is extracted. |
| `--rd-flow-max-colours` | `64` | Palette size. |
| `--rd-flow-merge` | `0.05` | OKLab distance under which two extracted colours become one slot. |

The pointer head windows (`interval_lo` / `interval_hi`, `pointer_from`,
`commit_from`, `commit_thresh`) and the `source` token keep their reference
values; set them in a [DGL](#dgl) program if you need them.

## Notes and limitations

- The canvas is fixed at 64 x 64; `--width` / `--height` are ignored. img2img,
  masking and preview are not supported.
- Any weight load type works. The graph runs in f32 whatever the weights are, so
  f16 (the default) and quantized GGUF draw without the fp16 activation overflow
  that breaks the Python reference's `model.half()`. bf16 and f32 are the most
  accurate; lower-precision weights shift the extracted palette, so some pixels
  land on a neighbouring colour (about 290 of 4096 at f16, fewer at f32). The
  tokens the model draws are unchanged; only the colours they point at move.
  Load bf16/f32 (`--type bf16` / `--type f32`) when exact colours matter, f16 or
  quantized when memory does.
- Sprites come back with a transparent background (`background = "transparent"`);
  parts of a scene such as skies still get filled with palette colours.
- Sampling is chaotic at this size: two different RNG streams give different
  drawings for the same prompt and seed, while the same stream reproduces
  exactly.
- Through the API, `--rng cpu` plus a `[4, width, height, 1]` noise tensor gives
  a seed the same noise the reference gives it, and the drawing then matches the
  reference sprite for sprite: the same pixels fill in the same places, and the
  palette differs only where rounding moved a colour across a merge threshold
  (weights at f16 shift about 290 of the 4096 pixels by a few RGB steps, f32 by
  fewer and by less).
- The prompt reader takes the caption as raw tokens, capped at 512 of them: a
  longer caption is cut from the end, with no chat template and no re-ordering.
- One seed reproduces exactly when the run keeps the same kernel choices: on CPU
  the attention and convolution paths follow fixed rules, so CPU reproduces by
  construction. On Vulkan a repeated run is pixel-identical only while it lands
  on the same kernels; a run that lands on a different one draws a different
  picture rather than a slightly altered one. Pin `--flash-attn` and
  `--conv-direct` when a run has to match a saved sample; how the automatic
  kernel choice works is covered in the [RD Flow 64 internals
  notes](../development/rd_flow_64_internals.md#kernel-selection-and-reproducibility).
  The samples above are all CPU runs, so the commands reproduce them.
- `--prompt-file` passes the file through as written, trailing newline included,
  and that one extra token changes the drawing (199 of 4096 pixels on the flask
  caption above). Identical text without the trailing newline is the same caption
  as the inline `--prompt`, while a file with a trailing newline is a different
  one.