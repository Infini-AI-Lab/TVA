# Setup of `softmax_partials_f32`

From SGLang (commit `297e54fd10`), `python/sglang/kernels/ops/speculative/multi_layer_eagle.py:306`, the
function `_wide_row_softmax_partials_kernel`, and its host `wide_row_softmax_triton` (lines 378–425). The host is
a column-parallel softmax over very wide `float32` rows, `q = softmax(logits / T)`: `_wide_row_softmax_partials_kernel`
computes, per row and block of `4096` columns, the block's largest `logit / t` and its `sum e^(logit / t - max)`;
`_wide_row_softmax_finalize_kernel` combines a row's blocks into the row's maximum and normaliser;
`_wide_row_softmax_write_kernel` writes the probabilities. Its only caller is the multi-layer EAGLE draft-extend
runner's `_sample_draft_proposal` (`python/sglang/srt/speculative/multi_layer_eagle_draft_extend_*runner.py:386-407`),
which proposes a draft token from `q` for rejection sampling with `topk == 1`.

## The source

`source/multi_layer_eagle.py` holds SGLang's three `@triton.jit` kernels (source lines 305–375) and the host
`wide_row_softmax_triton` (source lines 378–425), verbatim and in the same order:
- `_wide_row_softmax_partials_kernel` (lines 22–45), the kernel of the claim, verbatim;
- `_wide_row_softmax_finalize_kernel` (lines 48–65) and `_wide_row_softmax_write_kernel` (lines 68–92);
- `wide_row_softmax_triton` (lines 95–142), the host.

Changes from SGLang's source: a new module docstring (provenance and this list); of the file's lines 1–27 (license
header, imports, the CPU/NPU switches) only `import torch`, `import triton` and `import triton.language as tl`
are kept; the file's other kernels and hosts (source lines 28–302 and 428–796) are left out. No other change.

## The config

No autotuning and no heuristics. The host launches `_wide_row_softmax_partials_kernel[(bs, nblocks)](logits,
temperatures if has_temps else dummy, partial_max, partial_sum, vocab, nblocks, HAS_TEMPS=has_temps,
BLOCK=4096)`: grid `(bs, nblocks)` with `nblocks = triton.cdiv(vocab, 4096)`, `vocab` and `nblocks` runtime
`int32`s, `HAS_TEMPS` and `BLOCK` constexprs, the launch options Triton's defaults. Without temperatures the host
passes `row_max` as a dummy pointer, which the kernel never reads (`HAS_TEMPS = False`); the spec passes nothing
there (`none`), the same compiled program.

## The launches

`wide_row_softmax_triton(logits, temperatures, out)`:
- `logits`: `float32` `[bs, vocab]`, contiguous (the kernel indexes row `r` at `r * vocab`). Its caller passes
  the step's next-token logits, a slice `[:bs]` of a contiguous `float32` `[*, vocab_size]` buffer or a row gather
  of it, `vocab` the model's vocabulary (`32000`, `128256`, `129280`, `151936`, `262144`, ...);
- `temperatures`: the caller always passes them (`HAS_TEMPS = True`): `float32` `[bs, 1]`, contiguous, row `r`'s
  temperature element `r`; SGLang's sampling parameters make each finite and positive (a temperature below
  `_SAMPLING_EPS` becomes `1`, a negative or non-finite one is rejected), and the buffer starts at `1`.
  `temperatures = None` (`HAS_TEMPS = False`) is the host's other mode, which no caller uses;
- `partial_max`, `partial_sum`: fresh `float32` `[bs, nblocks]`;
- `bs` from `1` to the runner's largest batch.

The claim covers these launches with `R`, `V`, `NB` and both modes as variables: `NB = cdiv(V, BLOCK)`, `BLOCK`
a power of two at most `4096` (the host's `4096` and smaller ones), the `int32` offsets `blk * BLOCK +
tl.arange(0, BLOCK)` and `row * nblocks + blk` within range (`NB * BLOCK <= 2^31`, `R * NB <= 2^31`: kernel
limits), and the CUDA grid limits the tool adds (`R < 2^31`, `NB < 2^16`, so `V <= 2^28` at `BLOCK = 4096`). It
makes no assumption on the inputs; per block it claims:
- without temperatures, when every logit is finite or `-inf`: the max, bit for bit;
- with temperatures, when the row's temperature is finite and positive, every logit of the block is `-inf` or
  finite with `|logit / t| <= 2^16`, and one is finite: the max within the division's error (`div.full.f32`,
  `2^-22 |y| + 2^-148`);
- in both modes, under the same conditions (without temperatures `|logit| <= 2^126` for the finite ones), the sum
  within `2^-21 sum_j e^(y_j - m) (|m - y_j| + w |y_j| + 3) + 2^-127` of `sum_j e^(y_j - m)`, `m` the stored max.

Blocks outside these conditions get no promise about that output: a NaN or `+inf` logit; a block whose logits are
all `-inf` (the kernel computes `e^(-inf - (-inf))`); with temperatures, `|logit / t| > 2^16` (a temperature below
`|logit| / 65536`, where the division's relative error `2^-22` already moves `e^(y - m)` by more than `1.5%`), and
without temperatures `|logit| > 2^126`.

The instances: the caller's mode at vocabularies `1 x 151936` (`NB = 38`), `8 x 128256` (`32`), `32 x 129280`
(`32`), `4 x 262144` (`64`), `64 x 32000` (`8`), `3 x 4096` (one full block, `nblocks = 1`, which Triton
specialises to a constant) and `2 x 1000` (one partial block); an empty grid `0 x 4096` (`R = 0`, covered by the
claim, not a launch the caller makes); the host's other mode
(`temperatures = None`) at `3 x 151936`, `5 x 8193` and `1 x 1`.

## Checked on the GPU

The GPU test, `tva-spec test spec.tvs`, launches the kernel directly on the spec's 11 instances, with logits from
`6 * N(0, 1)` and one percent `-inf`, and temperatures `1` (the buffer's initial value), `0.001` (large `|y|`) or
uniform in `[0.05, 2]`. It checks the three clauses on every block and the frame (sentinel guards around every
tensor, bit for bit); all 11 runs meet the spec, the tightest `sum_ok` bound used `0.133` of its tolerance (`0.102`
with temperatures). Each instance is also proved covered in Lean (`inst_<name>_ok`). Kernels with plausible bugs
fail it: `other=0.0` for the masked lanes, a product by the temperature instead of the quotient, `tl.exp2` for
`tl.exp`, a transposed output offset, and an off-by-one mask.
