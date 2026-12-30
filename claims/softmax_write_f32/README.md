# `softmax_write_f32`: softmax probabilities of wide rows from their maximum and sum, SGLang multi-layer EAGLE

Every covered launch ends normally; for each row `r < R` and column `j < V`, with `x` the logit, `t` the row's temperature, `y = x / t` (`y = x` without temperatures), `m = row_max[r]` and `s = row_sum[r]`: when the row is in range (with temperatures `t` finite and positive; `m` finite with `|m| <= 2^17` with temperatures, `2^126` without; `s` finite with `s >= 2^-32`) and the lane is in range (`x = -inf`, or `x` finite with `|y| <= 2^16` with temperatures, `2^126` without, and `y <= m + 64`), `out[r, j]` is finite and within `2^-21 * q (|m - y| + w |y| + 2) + 2^-139 / s + 2^-147` of `q = e^(y - m) / s` (`q = 0` for `x = -inf`; `w = 2` with temperatures, `0` without); every other byte is unchanged.

The kernel is `_wide_row_softmax_write_kernel` of `source/multi_layer_eagle.py` (lines 68-92); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.SoftmaxWrite.claim` in `Claim.lean`.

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
spec softmax_write_f32
  "Every covered launch ends normally; for each row `r < R` and column `j < V`, with `x` the logit, `t` the
   row's temperature, `y = x / t` (`y = x` without temperatures), `m = row_max[r]` and `s = row_sum[r]`:
   when the row is in range (with temperatures `t` finite and positive; `m` finite with `|m| <= 2^17` with
   temperatures, `2^126` without; `s` finite with `s >= 2^-32`) and the lane is in range (`x = -inf`, or `x`
   finite with `|y| <= 2^16` with temperatures, `2^126` without, and `y <= m + 64`), `out[r, j]` is finite and
   within `2^-21 * q (|m - y| + w |y| + 2) + 2^-139 / s + 2^-147` of `q = e^(y - m) / s` (`q = 0` for
   `x = -inf`; `w = 2` with temperatures, `0` without); every other byte is unchanged."
title "softmax probabilities of wide rows from their maximum and sum, SGLang multi-layer EAGLE"
namespace Claims.SoftmaxWrite
source "source/multi_layer_eagle.py" lines "68-92" kernel "_wide_row_softmax_write_kernel"

param R : nat             "`bs` (`logits.shape[0]`): the grid's first axis, one row per program row"
param V : int32           "`vocab` (`logits.shape[1]`), a runtime `int32`"
param OS : int32          "`out_row_stride`, the host's `out.stride(0)`: row `r` of `out` starts at element `r * OS`"
param hasTemps : bool     "`HAS_TEMPS = temperatures is not None` (a `tl.constexpr`)"
param BLOCK : const       "`BLOCK`: the host passes `4096` (a `tl.constexpr`)"

tensor logits : f32[R, V] in   "`logits`: `[bs, vocab]`, contiguous; `logits[r, j]` is element `r * vocab + j`"
tensor temps : f32[R] in when hasTemps
  "`temperatures`: `[bs, 1]`, contiguous; row `r`'s temperature is element `r` (passed only with temperatures)"
tensor row_max : f32[R] in  "`row_max`: `[bs]`, the row's maximum of `logit / t`"
tensor row_sum : f32[R] in  "`row_sum`: `[bs]`, the row's `sum e^(logit / t - row_max)`"
tensor out : f32[R, V] strides [OS, 1] out
  "`out`: `[bs, vocab]` with row stride `out_row_stride` and unit column stride; the elements between rows are not written"

launch _wide_row_softmax_write_kernel(logits, if hasTemps then some(temps) else none, row_max, row_sum, out,
    V, OS, hasTemps, BLOCK)
  grid (R, cdiv(V, BLOCK))
  blocks [[BLOCK]]

require blk_pow2 : pow2(BLOCK)   "`BLOCK` is a power of two (Triton requires it of `tl.arange`)"

def y(r : nat, j : nat) : real := if hasTemps then logits[r, j] / temps[r] else logits[r, j]
  "`y`: the logit divided by the row's temperature (with temperatures), the logit itself (without)"
let yMax : real := if hasTemps then 2^16 else 2^126
  "the bound on a finite `|y|` the accuracy needs: `2^16` with temperatures (the division's error `2^-22 |y|` must stay small next to `1`), `2^126` without"
let mMax : real := if hasTemps then 2^17 else 2^126
  "the bound on `|row_max[r]|`: `2^17` with temperatures (twice `yMax`: a maximum of `y`s within `yMax`, up to the division's error), `2^126` without"
def RowOk(r : nat) : prop :=
  (hasTemps -> finite(temps[r]) and temps[r] > 0) and finite(row_max[r]) and |row_max[r]| <= mMax and
  finite(row_sum[r]) and row_sum[r] >= 2^-32
  "row `r` is in range: the temperature is finite and positive (with temperatures), `row_max[r]` finite with magnitude at most `mMax`, `row_sum[r]` finite and at least `2^-32`"
def LaneOk(r : nat, j : nat) : prop :=
  logits[r, j] == -inf or (finite(logits[r, j]) and |y(r, j)| <= yMax and y(r, j) <= row_max[r] + 64)
  "column `j` of row `r` is `-inf`, or finite with `|y|` at most `yMax` and `y` at most `row_max[r] + 64` (so `e^(y - m)` stays far below `float32` overflow)"
def ref(r : nat, j : nat) : real :=
  if finite(logits[r, j]) then exp(y(r, j) - row_max[r]) / row_sum[r] else 0
  "the exact probability `e^(y - m) / s` (`0` for a `-inf` logit)"
let divW : real := if hasTemps then 2 else 0
  "the weight of `|y|` in the tolerance: with temperatures, the division `x / t` (`2^-22 |y|`) and the subtraction `z - m`, which the compiler may fuse with the division's last product (`3 * 2^-24 (|z| + |m|)`); none without"
def wt(r : nat, j : nat) : real :=
  if finite(logits[r, j]) then ref(r, j) * (|row_max[r] - y(r, j)| + divW * |y(r, j)| + 2) else 0
  "`q (|m - y| + w |y| + 2)`: the probability weighted by its gap below `m`, the error of `y` and `2` (`0` for a `-inf` logit)"

let tolW : real := 2^-21
  "the tolerance per unit of `wt` (`2^-21 = 8 * 2^-24`): `tl.exp` (`2^-22 + 2^-23 |d|` relative), the subtraction `d = z - m` (`2^-24 |d|`, or with temperatures `3 * 2^-24 (|z| + |m|)`), the division `x / t` (`2^-22 |y|`) and the division by `s` (`2^-22` relative): at most about `5.5 |m - y| + 11 |y| + 8.5` units of `2^-24`, with slack"
let tolS : real := 2^-139
  "the tolerance per unit of `1 / s`: `tl.exp`'s absolute error `2^-140`, divided by `s`, with slack"
let tol0 : real := 2^-147
  "the absolute floor: the division by `s`'s absolute error `2^-148`, with slack"

ensure out_ok : forall r < R, j < V:
    RowOk(r) and LaneOk(r, j) ->
      finite(out[r, j]) and |out[r, j] - ref(r, j)| <= tolW * wt(r, j) + tolS / row_sum[r] + tol0
  "a finite value within the tolerance of the exact probability `e^(y - m) / s`"

gen logits := "np.where(rng.random(shape) < 0.01, -np.inf, 6 * rng.standard_normal(shape)).astype(np.float32)"
  "logits from `6 * N(0, 1)`, one percent `-inf`"
gen temps := "np.where(rng.random(shape) < 0.3, 1.0, np.where(rng.random(shape) < 0.15, 0.001, rng.uniform(0.05, 2.0, shape))).astype(np.float32)"
  "temperatures: `1` (the buffer's initial value), `0.001` (large `|y|`) or in `[0.05, 2]`"
gen row_max := "(lambda mx, i: np.where(i % 4 == 3, mx - 60, np.where(i % 4 == 2, mx + rng.uniform(-1, 1, shape), mx)).astype(np.float32))(np.where(np.isfinite(logits), logits / (temps[:, None] if hasTemps else np.float32(1)), -np.inf).max(axis=1, initial=-np.inf), np.arange(shape[0]))"
  "row maxima: the row's largest `y` (rows `0`, `1` mod `4`), moved by up to `1` (rows `2` mod `4`), or `60` below it (rows `3` mod `4`: lanes with `y` up to `m + 60`)"
gen row_sum := "(lambda sm, i: np.where(i % 5 == 4, 2.0 ** -30, np.where(i % 3 == 1, sm * rng.uniform(0.5, 2, shape), sm)).astype(np.float32))(np.where(np.isfinite(logits), np.exp(np.where(np.isfinite(logits), logits / (temps[:, None] if hasTemps else np.float32(1)), 0).astype(np.float64) - row_max[:, None].astype(np.float64)), 0).sum(axis=1), np.arange(shape[0]))"
  "row sums: the row's `sum e^(y - m)`, scaled by up to `2` either way (rows `1` mod `3`), or `2^-30` (rows `4` mod `5`)"

instance eagle_1x151936 { R = 1, V = 151936, OS = 455808, hasTemps = true, BLOCK = 4096 }
instance eagle_8x128256 { R = 8, V = 128256, OS = 513024, hasTemps = true, BLOCK = 4096 }
instance eagle_32x129280 { R = 32, V = 129280, OS = 646400, hasTemps = true, BLOCK = 4096 }
instance eagle_4x262144 { R = 4, V = 262144, OS = 524288, hasTemps = true, BLOCK = 4096 }
instance eagle_64x32000 { R = 64, V = 32000, OS = 224000, hasTemps = true, BLOCK = 4096 }
instance eagle_3x4096 { R = 3, V = 4096, OS = 4096, hasTemps = true, BLOCK = 4096 }
instance eagle_2x1000 { R = 2, V = 1000, OS = 3000, hasTemps = true, BLOCK = 4096 }
instance notemp_3x151936 { R = 3, V = 151936, OS = 151936, hasTemps = false, BLOCK = 4096 }
instance notemp_5x8193 { R = 5, V = 8193, OS = 16386, hasTemps = false, BLOCK = 4096 }
instance notemp_1x1 { R = 1, V = 1, OS = 1, hasTemps = false, BLOCK = 4096 }
instance empty_0x4096 { R = 0, V = 4096, OS = 8192, hasTemps = true, BLOCK = 4096 }
```
