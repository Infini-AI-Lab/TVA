# Setup of `relu2_fp8_quant_bf16`

From vLLM v0.33.0 (commit `4ba787ec99`), `vllm/model_executor/layers/fusion/relu2_fp8_quant.py:18`, the kernel
`_relu_squared_static_fp8_quant_kernel`, launched by `relu_squared_static_fp8_quant` (lines 43-73), the producer
that `maybe_fused_act_quant` (`vllm/model_executor/layers/fusion/fused_act_quant.py:196-213`) selects for a ReLU²
activation (`ReLUSquaredActivation`) feeding a linear with a static per-tensor fp8 input (`kFp8StaticTensorSym`) on
a CUDA device of capability 9.0 or newer (lines 179-185), when `_relu_squared_static_fp8_quant_supported` holds
(lines 154-171: a CUDA `bfloat16` contiguous input, a one-element `float32` scale on the same device).

## The source

`source/relu2_fp8_quant.py` holds:
- `_relu_squared_static_fp8_quant_kernel` (lines 51-73), the `@triton.jit` kernel, verbatim from the source's
  lines 18-40: one program per `BLOCK_SIZE` consecutive elements of the flattened input; it loads `x` (`bfloat16`,
  `0` past the end), widens it to `float32`, squares `max(x, 0)` in `float32`, rounds the square to `bfloat16` and
  back, multiplies it by `1.0 / scale` (the default `float32` division, once per program), clamps the product to
  `[FP8_MIN, FP8_MAX]`, puts the input back where it is NaN, and stores the result into the fp8 output (the store
  converts `float32` to `float8e4nv`), masking the tail;
- `relu_squared_static_fp8_quant` (lines 76-98), the host;
- a small test under `if __name__ == "__main__":` (random activations with the specials, compared with PyTorch).

The changes from vLLM's source, all on the host (the module docstring lists each with its line): the vLLM imports
are removed; the module-level `_FP8_MIN, _FP8_MAX = get_fp8_min_max()` is not kept and the host passes the literals
`-448.0` and `448.0` (what `get_fp8_min_max` returns on CUDA: `torch.finfo(torch.float8_e4m3fn)`); the host takes
the scale tensor instead of the linear whose `input_scale` the source reads; `current_platform.fp8_dtype()` is
`torch.float8_e4m3fn` (its value on an H200); the host returns the fp8 tensor instead of a `QuantizedActivation`
(which only pairs it with the same scale and the input's dtype and shape). The kernel is unchanged.

## The config

No autotuning and no heuristics: the host launches the kernel directly on the grid `(cdiv(x.numel(), BLOCK_SIZE),)`
with `num_elements = x.numel()`, `FP8_MIN = -448.0`, `FP8_MAX = 448.0`,
`BLOCK_SIZE = min(next_power_of_2(x.shape[-1]), 2048)` and `num_warps = min(max(BLOCK_SIZE // 256, 1), 4)` (Triton's
defaults otherwise: `num_stages = 3`, `enable_fp_fusion = True`, `debug = False`). It does not launch when
`x.numel() == 0`.

## The launches

The source makes one launch per MLP layer whose activation is ReLU² and whose `down_proj` is fp8 with a static
per-tensor input scale: Nemotron-H's `NemotronHMLP` (`vllm/model_executor/models/nemotron_h.py:128-132`, the dense
MLP layers and the MoE layers' shared experts, whose activation is `relu2`), on FP8 checkpoints with static
per-tensor activation scales, with shapes as variables (the other callers of `maybe_fused_act_quant`, Llama and
Pixtral, use `SiluAndMul`, which this kernel does not serve):
- `x`: the `up_proj` output, `bfloat16`, `[num_tokens, intermediate_size / TP]`, contiguous, any values (NaN and
  infinities included in the claim);
- `scale`: `down_proj.input_scale`, a one-element `float32` tensor (positive and finite in practice: the
  calibrated `amax / 448`; any value in the claim);
- `out`: `torch.empty_like(x, dtype=torch.float8_e4m3fn)`, fresh and contiguous, disjoint from `x` and `scale`;
- `num_elements = x.numel() = num_tokens * intermediate_size / TP`, from `1` (one token on a narrow rank) to
  `max_num_batched_tokens * intermediate_size / TP` (for Nemotron-H-56B at TP 1, `32768` columns, `8192` tokens:
  `2^28`);
- `BLOCK_SIZE`: `2048` for every Nemotron-H dense MLP (`intermediate_size` `21504`, `30720`, `32768`, `15680` at
  TP 1 to 8), smaller for rows of at most `1024` columns (a narrow shared expert at a high TP).

The claim covers every such launch with `x.numel() < 2^31` (the `int32` argument `n`), and any power of two as
`BLOCK_SIZE` (the generated `blocks`: at most `2^20`). A launch with `x.numel() >= 2^31` (Triton then passes
`num_elements` as an `int64`) is not covered: the kernel computes its offsets `program_id(0) * BLOCK_SIZE +
tl.arange(0, BLOCK_SIZE)` in `int32`, which wrap from program `2^31 / BLOCK_SIZE` on. With `BLOCK_SIZE = 2048` that is
`num_tokens * intermediate_size / TP >= 2^31`, e.g. at least `65536` tokens in one batch for Nemotron-H-56B at TP 1,
above vLLM's default `max_num_batched_tokens` (`8192` online, `16384` offline) by a factor of four or more.

The spec's instances (each proved covered, `inst_<name>_ok`, and run by the GPU test, except the two marked
`notest`): Nemotron-H-8B at TP 1 and 2 (`setup_8b_t1`, `setup_8b_t300_tp2`), Nemotron-H-47B at TP 4
(`setup_47b_t513_tp4`), Nemotron-H-56B at TP 8 (`setup_56b_t4096_tp8`), Nemotron-Nano-9B-v2 at TP 1 and 8
(`setup_9b_t1000`, `setup_9b_t7_tp8`), narrow rows (`setup_narrow_tp8`: `BLOCK_SIZE = 512`; `setup_rows_64`:
`BLOCK_SIZE = 64`), one element (`setup_one`, where Triton specialises `num_elements = 1`), the special scales
(`setup_scale_neg`, `setup_scale_max`, `setup_scale_zero`, `setup_scale_sub`, `setup_scale_inf`,
`setup_scale_ninf`, `setup_scale_nan`, `setup_scale_negmin`), the empty grid (`setup_empty`, which the host does not
launch), and the largest default batches (`setup_56b_t8192`: `2^28` elements; `setup_8b_t16384`; `notest`, too big
for the test's evaluator).

## Checked on the H200

The GPU test, `tva-spec test spec.tvs`, launches the kernel directly on each instance but the two `notest` ones,
with `bfloat16` inputs across the format's range (squares that round to `0`, subnormals, squares near and beyond
`float32`'s largest value, quotients beyond `448`, NaN, the infinities, the signed zeros) and one scale per instance
(calibration-like positive scales, the smallest normal scale and its negative, a negative scale, `3e38`, and the
scales outside the division's bound: `0`, a subnormal, `+inf`, `-inf`, NaN). It checks `nan` and `sat` everywhere,
`pos`, `big` and `nonpos` where the scale is in the division's bound (`pos` by the interval of reciprocals that give
the stored fp8 value), and the frame (sentinel guards around every tensor, every byte outside `out` unchanged).
