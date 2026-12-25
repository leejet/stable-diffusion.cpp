# SageAttention device code

## HIP

The sd.cpp HIP kernels in `hip/` and `../hip_sage_kernels.cuh` implement the
same unmasked attention pipeline using wave32 WMMA. Q and centered K use
per-token INT8 scales. V is transposed in 16-key tiles for FP16, E4M3 FP8
or signed INT8 products. The INT8 path centers V and uses a per-tile
probability scale. The FP8 path uses the RDNA4 conversion instructions and
FP32 accumulation. The device helpers account for the different fragment
layouts on RDNA3 and RDNA4.

## CUDA

Adapted from [thu-ml/SageAttention](https://github.com/thu-ml/SageAttention),
revision `d1a57a546c3d395b1ffcbeecc66d81db76f3b4b5`, under Apache-2.0 (see LICENSE).

`attn.cuh` contains the device kernel from
`csrc/qattn/qk_int_sv_f16_cuda_sm80.cu`; `attn_fp8.cuh` adapts
`csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh`. `attn_int8.cuh` is an sd.cpp kernel
derived from `attn_fp8.cuh`; see below. The remaining headers come from `csrc/`
and `csrc/qattn/attn_utils.cuh`. PyTorch includes and host wrappers were removed;
include paths and guards were adjusted, device helpers were placed in the
`sageattention` namespace, and `div_ceil` was renamed to avoid macro collisions.
Unused `<cuda/pipeline>` includes were removed so multi-architecture builds can
also compile targets below SM70; the backend rejects SageAttention below SM80.
Predicated loads now zero unused FP16 V lanes: masked probabilities cannot
suppress NaNs left in shared memory by previous kernels.

The sd.cpp adapter in `../sage_attention.cu` supplies FP32 K smoothing and native CUDA
per-thread INT8 quantization, matching the token grouping in upstream
`sageattention/triton/quant_per_thread.py`. V is quantized per channel and
transposed, padded with zeros, and permuted according to
`csrc/fused/fused.cu`. Its FP8 range is 448 for SageAttention2 and 2.25 for
SageAttention2++. Zero channels use a positive scale to avoid division by zero.
SageAttention2 uses an FP32 instruction buffer; 2++ uses an FP16 instruction
buffer added to FP32 accumulators. The SM80 compatibility path retains per-warp
INT8 Q/K and FP16 V with FP32 accumulation.

The adapter requests workspace and the current stream through public ggml extension APIs; it has no Python, PyTorch,
or Triton dependency. The public output is converted back to FP32.

## SageAttention3

`../sage_fp4.cuh` adapts the algorithm from
[`sageattention3_blackwell`](https://github.com/thu-ml/SageAttention/tree/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention3_blackwell)
under the same Apache-2.0 license. The CUDA implementation replaces the
Triton preprocessing, PyTorch matmul and CUTLASS main loop with native
kernels over sd.cpp views. It uses the upstream 128-query smoothing groups,
16-element E2M1 groups with E4M3 scales, key permutation and online softmax
with a probability range of 2688. Both products use Blackwell block-scaled
MMA. The query-mean correction is computed from the unquantized centered
keys in bounded batches. The means, corrections and output stay in FP32.

## sd.cpp modifications

The host-side quantization and launch code lives in `../sage_kernels.cuh`, which
has no ggml dependency so the kernels can be tested standalone; `../sage_attention.cu`
only adapts the ggml node.

`attn_int8.cuh` is not part of upstream SageAttention. It keeps the per-thread
INT8 Q/K pipeline and V token permutation of `attn_fp8.cuh`, and changes:

* P·V: probabilities are quantized to unsigned 8-bit (`round(p * 255)`) and
  multiplied with INT8 V. The output accumulates in INT32 across tiles and is
  only rescaled, with a rounded Q31 multiply, when a row maximum changes; a
  per-row bound raises the maximum before the accumulator could overflow. The
  softmax denominator sums the same quantized values, so the 255 factor cancels.
* SM8x converts between INT32 and FP32 at a quarter of the FP32 rate. Row maxima
  are taken on the raw INT32 Q·K sums, P is quantized through the bit pattern of
  `p * 255 + 1.5 * 2^23`, and row sums use `dp4a` on the packed bytes.
* K and V are double-buffered for head dimensions up to 128, with one barrier per
  tile instead of four.
* The FP32 output is stored directly from registers instead of through an FP16
  buffer and a separate conversion pass. Only the first `out_dim` channels are
  stored, so a zero-padded head dimension needs no separate crop.
* V is quantized per channel after subtracting its channel mean; the epilogue
  multiplies by the V scale and adds the mean back.
* Optional additive F16 masks, either per key or per query row. A preprocessing
  pass classifies every query-block/key-tile pair as plain, mixed, or fully
  masked; fully masked tiles are skipped and fully masked rows output zero.
  Trailing fully masked key tiles, as in padding masks, are not iterated.
* Head dimension 256 with a 64-query CTA and single-buffered K/V, so two CTAs
  still fit in shared memory.
* Q and K can be rotated with a fixed randomized Hadamard transform before
  quantization.

Additions to the upstream headers:

* `mma.cuh`: `mma_sync_m16n8k32_row_col_x8s8s32` and the `m16n16k32` wrapper
  multiply unsigned or signed 8-bit A with signed 8-bit B. On SM75 each `k32`
  instruction becomes four `m8n8k16` instructions.
* `attn_utils.cuh`: INT8 Q·K with the new MMA wrapper, online softmax for the
  INT32 accumulator, unsigned 8-bit P packing with row sums, INT8 P·V, and
  additive mask loading and application.

`../sage_kernels.cuh` reads Q/K/V in the caller's strided F32 or F16 layout and
zero-pads the head dimension while quantizing. One pass reduces the K channel
sum and the V channel sum and range, split across token chunks; the last block
of each head finalizes them in a fixed order, so results are deterministic. A
second launch quantizes Q, K, and V together.
