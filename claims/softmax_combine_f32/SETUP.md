# Setup of `softmax_combine_f32`

From SGLang (commit `297e54fd10`), `python/sglang/kernels/ops/sampling/temperature_softmax.py:45`, the
function `_combine_kernel`, and its host `temperature_softmax` (lines 99–170). The host is SGLang's split-row
temperature softmax: `_partial_max_sumexp_kernel` computes, per row and split of the vocabulary, the largest
`logit / t` and the split's `sum e^(logit / t - max)`; `_combine_kernel` combines a row's splits into the row's
maximum and normaliser; `_normalize_kernel` writes the probabilities. SGLang's sampling op `softmax(logits,
temperatures)` (`python/sglang/kernels/ops/sampling/__init__.py:39-55`) calls the host on ROCm builds
(`torch.version.hip is not None`), from the speculative-decoding samplers
(`python/sglang/srt/speculative/spec_utils.py:219, 251`, `python/sglang/srt/speculative/eagle_utils.py:724`).

## The source

`source/temperature_softmax.py` is SGLang's file with a longer module docstring: every line below the
docstring is verbatim, 11 lines below its place in SGLang's file. It holds:
- `_MIN_BLOCK`, `_TARGET_CTAS`, `ROW_LIMIT` (lines 19–21);
- `_partial_max_sumexp_kernel` (lines 24–52), which produces the kernel's inputs;
- `_combine_kernel` (lines 55–74), the kernel of the claim, verbatim (source lines 44–63);
- `_normalize_kernel` (lines 77–98);
- `_split_geometry` (lines 101–107) and the host `temperature_softmax` (lines 110–181).

Changes from SGLang's source: the module docstring's provenance paragraphs (the source's docstring is its first
line). No other change.

## The config

No autotuning and no heuristics. The host launches `_combine_kernel[(rows,)](partial_max, partial_sum, row_max,
row_sum, num_splits, BLOCK=triton.next_power_of_2(num_splits), num_warps=1)`: grid `(rows,)`, `num_splits` a
runtime `int32`, `BLOCK` a constexpr, `num_warps = 1`, the other launch options Triton's defaults.

## The launches

The host takes the split path only for a `float32`, two-dimensional, CUDA `logits` with `1 <= rows <= 32`
(`ROW_LIMIT`), unit column stride, `temperatures` of `rows` contiguous `float32` values, and `num_splits >= 2`
(otherwise it returns `torch.softmax`). Then:
- `_split_geometry`: `splits = min(cdiv(512, rows), max(1, cdiv(vocab, 2048)))`, `block = max(2048,
  next_power_of_2(cdiv(vocab, splits)))`, `num_splits = cdiv(vocab, block)`; so `2 <= num_splits <= 512` and
  `BLOCK = next_power_of_2(num_splits) <= 512`;
- `partial_max`, `partial_sum`: fresh `float32` `[rows, num_splits]`, contiguous, written by
  `_partial_max_sumexp_kernel`: `partial_max[r, j]` the largest `logit / t` of split `j` of row `r` (finite
  logits and temperatures give a finite value; `-inf` for a split whose logits are all `-inf`, as a grammar
  mask leaves them), `partial_sum[r, j]` the split's `sum e^(logit / t - max)` (at least about `1` for a
  finite maximum, at most `block`; `0` for an all `-inf` split);
- `row_max`, `row_sum`: fresh `float32` `[rows]`.

The claim covers these launches with `R`, `num_splits` and `BLOCK` as variables: `1 <= num_splits <= BLOCK <=
512`, `BLOCK` a power of two (the host's `next_power_of_2` and more), `R` any number of rows whose `int32`
offset `row * num_splits` fits (the host's `R <= 32` among them). It makes no assumption on the inputs; per row
it claims `row_max` when every partial maximum is finite or `-inf`, and `row_sum` when moreover one is finite,
the finite ones are at most `2^126` in magnitude and every partial sum is finite with magnitude at most `2^64`.
Rows outside these conditions (a NaN or `+inf` partial maximum, from NaN or infinite logits or temperatures; a
partial maximum beyond `2^126` in magnitude, `|logit / t| > 2^126`; for `row_sum`, a row whose logits are all
`-inf`, where the kernel computes `e^(-inf - (-inf))`) get no promise about that output.

The instances: SGLang's test (`test/registered/kernels/ops/sampling/test_temperature_softmax.py`) shapes that
take the split path, `1 x 32000` (`num_splits = 16`), `7 x 65537` (`33`, `BLOCK = 64`), `32 x 128257` (`16`)
and its fully masked splits test at `vocab = 65537` with rows `1`, `3` (`33`), `16` (`17`, `BLOCK = 32`), `32`
(`9`, `BLOCK = 16`); and vocabularies `2 x 2049` (`num_splits = 2`), `1 x 151936` (`75`, `BLOCK =
128`), `4 x 262144` (`128`), `1 x 1048576` (`512`, the largest `BLOCK`), `32 x 1048576` (`16`). `edge_n1`
(`num_splits = 1`, which Triton specialises to a constant) is covered by the claim but is not a launch the host
makes. The host's test shapes `0 x 1024`, `1 x 0`, `1 x 1024` (one split) and `33 x 4096` (`rows > 32`), and its
non-contiguous logits, fall back to `torch.softmax` and do not launch the kernel.

## Checked on the GPU

The GPU test, `tva-spec test spec.tvs`, launches `_combine_kernel` directly on the spec's 13 instances, with
partial maxima drawn from `8 * N(0, 1)`, some far below the others (down to `-10^4`), a quarter `-inf`, and one
row all `-inf` when there are three rows or more, and partial sums in `[0, 4096]` (`0` where the maximum is
`-inf`). It checks `max_ok` and `sum_ok` on every row and the frame (sentinel guards around every tensor, bit
for bit); all 13 runs meet the spec, the tightest `sum_ok` bound used `0.157` of its tolerance. Each instance is
also proved covered in Lean (`inst_<name>_ok`).
