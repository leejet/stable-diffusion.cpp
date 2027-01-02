# RD Flow 64 internals

Implementation details behind the [RD Flow 64](../models/rd_flow_64.md) usage
guide that go beyond user-facing behaviour.

## Noise layout and seeded parity

`rd_flow::sample` accepts noise shaped `[n, n, 4, batch]` (pixel tensor, colour
axis second to last) or `[4, n, n, 1]`, but only a batch size of 1: a larger
batch dimension is unsupported. Write the noise as `[4, width, height, 1]`:

```dgl
noise = tensor::randn_like(tensor::zeros([4, width, height, 1]), rng = sampler_rng)
```

ggml fills the fastest axis first, so a fixed seed in that order matches the
reference's `randn((64, 64, 4))` noise only together with the CPU RNG stream
(`--rng cpu` on the CLI, `make_rng("cpu", ...)` in DGL); the layout alone does
not guarantee matching noise. A `[width, height, 4, 1]` pixel tensor holds the
same draws with the channels apart, and `rd_flow::sample` accepts either; only
which pixel gets which draw changes.

## Kernel selection and reproducibility

Repeated runs at one seed give pixel-identical sprites only while every run picks
the same kernels; what can differ between two otherwise identical runs is which
kernels were chosen, not what they compute. On CPU the attention and convolution
paths follow fixed rules, so CPU reproduces by construction. On Vulkan,
`--flash-attn auto` and `--conv-direct auto` time both paths and take the faster
one by a 5% margin, and fall back to off when the probe cannot run at all (under
128 MiB free VRAM at model load). A run that lands on the other path draws a
different picture rather than a slightly altered one: on a GPU, `--flash-attn on`
against `off` moves every pixel at 16 steps, and a few hundred to a few thousand
at 1 to 8 steps. Pin `--flash-attn` and `--conv-direct` when a run has to match a
saved sample.