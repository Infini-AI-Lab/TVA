# `relu2_fp8_quant_bf16`: ReLU² with static per-tensor fp8 quantization, vLLM

Every covered launch ends normally; every element `out[i]` whose input `x[i]` is NaN is NaN; every other one is a finite fp8 value, and, when the scale is a finite `float32` of magnitude at least `2^-126`, it is the saturating fp8 rounding of the IEEE `float32` product of `relu(x[i])^2` (computed in `float32`, rounded to `bfloat16`) and a `float32` within the default division's bound of `1 / scale` (for `x[i] > 0`), or the zero of the scale's sign (for `x[i] <= 0`); every byte outside `out` is unchanged.

The kernel is `_relu_squared_static_fp8_quant_kernel` of `source/relu2_fp8_quant.py` (lines 51-73); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.Relu2Fp8Quant.claim` in `Claim.lean`.

`Claim.lean` is generated from the spec below by TVA's spec tool (`tva-spec lean`; `spec/README.md` of
TVA) and is its meaning: where the spec and `Claim.lean` seem to disagree, `Claim.lean` is the claim. How the
one maps to the other:

- the model is the kernel's machine translation (`## The translation` in `Claim.lean`), at the signature the
  `launch` gives;
- each `param` and `tensor` is a field of `Inst` (a tensor is its storage, a `Buf`); element `t[i, j]` of a
  tensor is element `tIdx d i j` of its storage (strides as declared, contiguous by default);
- `Inst.ok` holds the spec's `require` clauses and the conditions every launch needs, marked "(auto)": each
  `int32`/`int64` param's range, each storage holding its tensor (`_fits`), distinct output elements at distinct
  storage elements (`_inj`), outputs sharing no byte with other tensors (`_disj`), the grid within CUDA's
  limits, Triton's block shapes (`blocks`), the translation's own side conditions (`translated`);
- `Pre`: every storage valid, and the `assume` clauses (`Assumes`) on the initial values;
- `Post`: the tensors' values, as functions (`x : Nat → Nat → F32`): an input's initial values, an output's
  final ones (an `inout`'s initial ones are `t_init`); they satisfy the `ensure` clauses (`Ensures`); every
  byte outside the elements the launch writes is unchanged;
- a comparison that uses a float element as a number holds only where that element is finite (`isFinite`
  conjuncts, and `<def>_ok` for a `def` whose value uses elements); `==` between float elements is
  `FloatV.NaNEq`, `identical` is equality of the bits; `a - b` of naturals is an integer subtraction;
- each `instance` is a covered launch (`inst_<name>`, `inst_<name>_ok`); `claim_satisfiable` shows the
  conditions can hold together (at the `witness` instance when the spec has an `assume`).

## The spec

```
spec relu2_fp8_quant_bf16
  "Every covered launch ends normally; every element `out[i]` whose input `x[i]` is NaN is NaN; every other one is a
   finite fp8 value, and, when the scale is a finite `float32` of magnitude at least `2^-126`, it is the saturating
   fp8 rounding of the IEEE `float32` product of `relu(x[i])^2` (computed in `float32`, rounded to `bfloat16`) and a
   `float32` within the default division's bound of `1 / scale` (for `x[i] > 0`), or the zero of the scale's sign
   (for `x[i] <= 0`); every byte outside `out` is unchanged."
title "ReLU² with static per-tensor fp8 quantization, vLLM"
namespace Claims.Relu2Fp8Quant
source "source/relu2_fp8_quant.py" lines "51-73"

param n : int32
  "`num_elements`: `x.numel()`, passed as an `int32` (the kernel's offsets `program_id(0) * BLOCK_SIZE +
   tl.arange(0, BLOCK_SIZE)` are `int32`: a tensor of `2^31` elements or more is not covered)"
param BLOCK_SIZE : const
  "`BLOCK_SIZE`: the host passes `min(next_power_of_2(x.shape[-1]), 2048)`; any power of two up to `2^20` is covered"

tensor x : bf16[n] in  "`x_ptr`: the activation, contiguous, read as `x.numel()` consecutive elements"
tensor scale : f32[1] in  "`scale_ptr`: the linear's static input scale, one `float32`"
tensor out : f8e4nv[n] out  "`output_ptr`: a fresh contiguous `float8_e4m3fn` tensor of `x`'s shape"

launch _relu_squared_static_fp8_quant_kernel(x, scale, out, n, -448.0, 448.0, BLOCK_SIZE)
  grid (cdiv(n, BLOCK_SIZE)) blocks [[BLOCK_SIZE]]
  num_warps = min(max(BLOCK_SIZE // 256, 1), 4)

ensure nan : forall i < n: isnan(x[i]) -> isnan(out[i])
  "a NaN input gives a NaN (any payload: `float8e4nv`'s NaN is `0x7f` or `0xff`)"
ensure sat : forall i < n: not isnan(x[i]) -> finite(out[i])
  "any other input gives a finite fp8 value, whatever the scale (zero, subnormal, negative, infinite or NaN
   included): the clamp to `[-448, 448]` before the conversion sends a NaN product to `448`"
ensure pos : forall i < n: fgt(x[i], lit(bf16, 0)) and finite(cvt(bf16, fmul(cvt(f32, x[i]), cvt(f32, x[i])))) and
    finite(scale[0]) and 2^-126 <= |scale[0]| ->
    exists r in f32: |r - 1 / scale[0]| <= 2^-22 * |1 / scale[0]| + 2^-148 and
      out[i] == cvtsat(f8e4nv, fmul(cvt(f32, cvt(bf16, fmul(cvt(f32, x[i]), cvt(f32, x[i])))), r))
  "a positive input whose square stays finite: the saturating fp8 rounding (to nearest even; beyond `448` gives
   `448`) of the IEEE `float32` product of the square (rounded to `float32`, then to `bfloat16`) and a reciprocal
   `r` within the bound of `Device.DivFull` (`div.full.f32`, which holds for `|1 / scale| <= 2^126`). The clamp to
   `[-448, 448]` is the conversion's own saturation here, the product never being NaN"
ensure big : forall i < n: fgt(x[i], lit(bf16, 0)) and isinf(cvt(bf16, fmul(cvt(f32, x[i]), cvt(f32, x[i])))) and
    finite(scale[0]) and 2^-126 <= |scale[0]| ->
    bits(out[i]) == (if scale[0] > 0 then 126 else 254)
  "a positive input whose square is infinite in `bfloat16` (`+inf`, or `x >= 2^64` roughly): the product is an
   infinity of the scale's sign, clamped to `448` (bits `0x7e`) or `-448` (`0xfe`)"
ensure nonpos : forall i < n: fle(x[i], lit(bf16, 0)) and finite(scale[0]) and 2^-126 <= |scale[0]| ->
    bits(out[i]) == (if scale[0] > 0 then 0 else 128)
  "an input at most `0` (`-inf` and `-0` included): ReLU gives `0`, and the product of `+0` with the reciprocal is
   the zero of the scale's sign, `+0` (bits `0x00`) for a positive scale and `-0` (`0x80`) for a negative one"

gen x := "np.where(rng.random(shape) < 0.01, rng.choice(np.array([np.nan, np.inf, -np.inf, 0.0, -0.0, 3.0e38, -3.0e38, 1.9e19, 1.8e19, 1.0e-40, -1.0e-40, 9.2e-41]), shape), rng.standard_normal(shape) * 2.0 ** rng.integers(-70, 12, shape))"
  "values across `bfloat16`'s range: squares that round to `0` in `float32` or `bfloat16`, subnormals, squares near
   and beyond `float32`'s largest value, quotients beyond `448`, and the specials (NaN, infinities, signed zeros)"
gen scale := "np.array([{3225600: 2.0, 3939840: 1.0e-3, 16777216: 37.5, 13720: 0.5, 35728: 2.0 ** -126, 6464: 448.0 / 3.0e38, 1001: -0.05, 1002: 3.0e38, 1003: 0.0, 1004: 1.0e-40, 1005: np.inf, 1006: -np.inf, 1007: np.nan, 1008: -2.0 ** -126}.get(n, 0.0125)], dtype=np.float32)"
  "one scale per instance (by `n`): positive scales as calibration makes them (`amax / 448`), the smallest normal
   scale, a negative one, the largest, and the special scales outside the division's bound (zero, a subnormal, the
   infinities, NaN), which only `nan` and `sat` cover"

instance setup_8b_t1 { n = 21504, BLOCK_SIZE = 2048 }
  "Nemotron-H-8B (`intermediate_size = 21504`), one token, TP 1"
instance setup_8b_t300_tp2 { n = 3225600, BLOCK_SIZE = 2048 }
  "Nemotron-H-8B at TP 2 (`10752` columns), `300` tokens"
instance setup_47b_t513_tp4 { n = 3939840, BLOCK_SIZE = 2048 }
  "Nemotron-H-47B (`intermediate_size = 30720`) at TP 4 (`7680` columns), `513` tokens"
instance setup_56b_t4096_tp8 { n = 16777216, BLOCK_SIZE = 2048 }
  "Nemotron-H-56B (`intermediate_size = 32768`) at TP 8 (`4096` columns), `4096` tokens"
instance setup_9b_t1000 { n = 15680000, BLOCK_SIZE = 2048 }
  "Nemotron-Nano-9B-v2 (`intermediate_size = 15680`), TP 1, `1000` tokens"
instance setup_9b_t7_tp8 { n = 13720, BLOCK_SIZE = 2048 }
  "Nemotron-Nano-9B-v2 at TP 8 (`1960` columns), `7` tokens: a masked tail"
instance setup_narrow_tp8 { n = 35728, BLOCK_SIZE = 512 }
  "a narrow row, `464` columns (a `3712`-wide MLP at TP 8: `BLOCK_SIZE = 512`, two warps), `77` tokens"
instance setup_rows_64 { n = 6464, BLOCK_SIZE = 64 }
  "`64`-column rows (`BLOCK_SIZE = 64`, one warp), `101` tokens"
instance setup_one { n = 1, BLOCK_SIZE = 1 }
  "one element (`[1, 1]`: `BLOCK_SIZE = 1`; Triton specialises `num_elements = 1` to a constant)"
instance setup_scale_neg { n = 1001, BLOCK_SIZE = 1024 }  "a negative scale (`-0.05`), one masked program"
instance setup_scale_max { n = 1002, BLOCK_SIZE = 1024 }  "the scale `3e38`: tiny quotients, rounding to fp8 zeros and subnormals"
instance setup_scale_zero { n = 1003, BLOCK_SIZE = 1024 }  "a zero scale (outside the division's bound)"
instance setup_scale_sub { n = 1004, BLOCK_SIZE = 512 }  "a subnormal scale (outside the division's bound), two programs"
instance setup_scale_inf { n = 1005, BLOCK_SIZE = 1024 }  "the scale `+inf`"
instance setup_scale_ninf { n = 1006, BLOCK_SIZE = 1024 }  "the scale `-inf`"
instance setup_scale_nan { n = 1007, BLOCK_SIZE = 1024 }  "a NaN scale"
instance setup_scale_negmin { n = 1008, BLOCK_SIZE = 256 }  "the scale `-2^-126`, the negative end of the division's bound"
instance setup_empty { n = 0, BLOCK_SIZE = 2048 }  "no element: the empty grid (the host does not launch the kernel then)"
instance setup_56b_t8192 { n = 268435456, BLOCK_SIZE = 2048 } notest
  "Nemotron-H-56B at TP 1 (`32768` columns), `8192` tokens (vLLM's default `max_num_batched_tokens`): `2^28`
   elements, too big for the test's evaluator"
instance setup_8b_t16384 { n = 352321536, BLOCK_SIZE = 2048 } notest
  "Nemotron-H-8B at TP 1, `16384` tokens (the offline default `max_num_batched_tokens`)"
```
