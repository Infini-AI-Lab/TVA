# Setup of `softmax_write_f32`

From SGLang (commit `297e54fd10`), `python/sglang/kernels/ops/speculative/multi_layer_eagle.py:352`, the
function `_wide_row_softmax_write_kernel`, and its host `wide_row_softmax_triton` (lines 378–425). The host is a
column-parallel softmax over very wide `float32` rows, `q = softmax(logits / T)`: `_wide_row_softmax_partials_kernel`
computes, per row and block of `4096` columns, the block's largest `logit / t` and its `sum e^(logit / t - max)`;
`_wide_row_softmax_finalize_kernel` combines a row's blocks into the row's maximum `row_max` and normaliser
`row_sum`; `_wide_row_softmax_write_kernel` writes the probabilities `e^(logit / t - row_max) / row_sum` into
`out`. Its only caller is the multi-layer EAGLE draft-extend runner's `_sample_draft_proposal`
(`python/sglang/srt/speculative/multi_layer_eagle_draft_extend_*runner.py:386-407`), which proposes a
draft token from `q` for rejection sampling with `topk == 1` and keeps `q` for the acceptance test.

## The source

`source/multi_layer_eagle.py` holds SGLang's three `@triton.jit` kernels (source lines 305–375) and the host
`wide_row_softmax_triton` (source lines 378–425), verbatim and in the same order:
- `_wide_row_softmax_partials_kernel` (lines 22–45) and `_wide_row_softmax_finalize_kernel` (lines 48–65), which
  produce the kernel's inputs `row_max` and `row_sum`;
- `_wide_row_softmax_write_kernel` (lines 68–92), the kernel of the claim, verbatim;
- `wide_row_softmax_triton` (lines 95–142), the host.

Changes from SGLang's source: a new module docstring (provenance and this list); of the file's lines 1–27 (license
header, imports, the CPU/NPU switches) only `import torch`, `import triton` and `import triton.language as tl`
are kept; the file's other kernels and hosts (source lines 28–302 and 428–796) are left out. No other change.

## The config

No autotuning and no heuristics. The host launches `_wide_row_softmax_write_kernel[(bs, nblocks)](logits,
temperatures if has_temps else dummy, row_max, row_sum, out, vocab, out.stride(0), HAS_TEMPS=has_temps,
BLOCK=4096)`: grid `(bs, nblocks)` with `nblocks = triton.cdiv(vocab, 4096)`, `vocab` and `out_row_stride` runtime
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
- `row_max`, `row_sum`: fresh `float32` `[bs]`, written just before by `_wide_row_softmax_finalize_kernel`: the
  row's largest `y = logit / t` (up to the division's error `2^-22 |y| + 2^-148`; `-inf` for a row whose logits
  are all `-inf`) and the row's `sum e^(y - row_max)` (at least about `1 - 2^-20`: the column of the maximum
  contributes about `1`);
- `out`: the caller's `draft_probs[:bs, step]`, a view of a contiguous `float32` `[max_bs, num_steps, vocab]`
  buffer: `[bs, vocab]` with unit column stride and row stride `out.stride(0) = num_steps * vocab` (the runner's
  `speculative_num_steps`), so the elements between rows (the other steps' probabilities) are not written; it
  shares no byte with the inputs;
- `bs` from `1` to the runner's largest batch.

The claim covers these launches with `R`, `V`, `OS` and both modes as variables: `BLOCK` any power of two (the
host's `4096` and others), any row stride `OS` (an `int32`, with distinct output elements at distinct storage
elements, as the tool requires; the host's `num_steps * vocab` among them), and the CUDA grid limits the tool adds
(`R < 2^31`, `cdiv(V, BLOCK) < 2^16`, so `V <= 2^28` at `BLOCK = 4096`). The kernel's `int32` column offsets
`blk * BLOCK + tl.arange(0, BLOCK)` stay below `2^31` for every covered launch (`V < 2^31` and `BLOCK` a power of two
at most `2^20`); its row offsets are `int64`. It makes no assumption on the inputs; per element it claims, when the
row is in range (with temperatures, `t` finite and positive; `row_max[r]` finite with `|row_max[r]| <= 2^17` with
temperatures, `2^126` without; `row_sum[r]` finite and at least `2^-32`) and the lane is in range (the logit is
`-inf`, or finite with `|y| <= 2^16` with temperatures, `2^126` without, and `y <= row_max[r] + 64`): a finite
`out[r, j]` within `2^-21 q (|m - y| + w |y| + 2) + 2^-139 / s + 2^-147` of `q = e^(y - m) / s` (`q = 0` for a
`-inf` logit; `w = 2` with temperatures, `0` without). The host's inputs meet the row and lane conditions whenever
its logits do: `row_max` is within the division's error of the largest `y`, so `y <= row_max + 1` and
`|row_max| <= 2^17`, and `row_sum` is at least about `1`.

Elements outside these conditions get no promise: a NaN or `+inf` logit; a row whose logits are all `-inf`
(`row_max = -inf`, where the kernel computes `-inf - (-inf)`); a NaN, infinite or non-positive temperature; with
temperatures, `|logit / t| > 2^16` (a temperature below `|logit| / 65536`, where the division's relative error
`2^-22` already moves `e^(y - m)` by more than `1.5%`), and without temperatures `|logit| > 2^126`; a `row_max`
more than `64` below some `y` (`e^(y - m)` near `float32` overflow) or a `row_sum` below `2^-32`.

The instances: the caller's mode at vocabularies `1 x 151936` (`OS = 3 * 151936`), `8 x 128256` (`4 * 128256`),
`32 x 129280` (`5 * 129280`), `4 x 262144` (`2 * 262144`), `64 x 32000` (`7 * 32000`), `3 x 4096` (one full
block, `nblocks = 1`, and `OS = vocab`, one step) and `2 x 1000` (one partial block, `3 * 1000`); an empty grid
`0 x 4096` (`R = 0`, covered by the claim, not a launch the caller makes); the host's other mode (`temperatures =
None`) at `3 x 151936` (`OS = vocab`), `5 x 8193` (`2 * 8193`) and `1 x 1` (`vocab = out_row_stride = 1`, which
Triton specialises to constants).

## Checked on the GPU

The GPU test, `tva-spec test spec.tvs`, launches the kernel directly on the spec's 11 instances, with logits from
`6 * N(0, 1)` and one percent `-inf`, temperatures `1` (the buffer's initial value), `0.001` (large `|y|`) or
uniform in `[0.05, 2]`, row maxima the row's largest `y`, moved by up to `1`, or `60` below it (lanes with
`y` up to `row_max + 60`), and row sums the row's `sum e^(y - row_max)`, scaled by up to `2` either way, or
`2^-30`. It checks `out_ok` on every element and the frame (sentinel guards around every tensor and the gaps
between the rows of `out`, bit for bit); all 11 runs meet the spec, the tightest bound used `0.226` of its
tolerance (`0.225` with temperatures). Each instance is also proved covered in Lean (`inst_<name>_ok`). Kernels
with plausible bugs fail it: a product by the temperature instead of the quotient, `tl.exp2` for `tl.exp`, a
product by the row's sum instead of the quotient, the row offset `row * vocab` instead of `row * out_row_stride`,
an off-by-one store mask, and `row_sum + 1e-6` for the divisor.
