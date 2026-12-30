# `softmax_partials_f32`: per-block maxima and exp-sums of wide softmax rows, SGLang multi-layer EAGLE

Every covered launch ends normally; for each row `r < R` and block `b < NB` of `BLOCK` columns, with `x_j` the block's logits, `t` the row's temperature and `y_j = x_j / t` (`y_j = x_j` without temperatures): without temperatures, when every `x_j` is finite or `-inf`, `partial_max[r, b]` is bit for bit one of the `x_j` and no `x_j` is larger; with temperatures, when `t` is finite and positive, every `x_j` is finite with `|y_j| <= 2^16` or `-inf`, and one is finite, `partial_max[r, b]` is finite, within `2^-22 |y_j| + 2^-148` of some finite `y_j`, and no finite `y_j` exceeds it by more than that; in both modes, when moreover one `x_j` is finite and the finite ones satisfy the mode's bound, `partial_sum[r, b]` is finite and within `2^-21 * sum_j e^(y_j - m) (|m - y_j| + w |y_j| + 3) + 2^-127` of `sum_j e^(y_j - m)` (sums over the finite `x_j`, `m = partial_max[r, b]`, `w = 2` with temperatures and `0` without); every other byte is unchanged.

The kernel is `_wide_row_softmax_partials_kernel` of `source/multi_layer_eagle.py` (lines 22-45); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.SoftmaxPartials.claim` in `Claim.lean`.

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
spec softmax_partials_f32
  "Every covered launch ends normally; for each row `r < R` and block `b < NB` of `BLOCK` columns, with
   `x_j` the block's logits, `t` the row's temperature and `y_j = x_j / t` (`y_j = x_j` without
   temperatures): without temperatures, when every `x_j` is finite or `-inf`, `partial_max[r, b]` is bit
   for bit one of the `x_j` and no `x_j` is larger; with temperatures, when `t` is finite and positive,
   every `x_j` is finite with `|y_j| <= 2^16` or `-inf`, and one is finite, `partial_max[r, b]` is finite,
   within `2^-22 |y_j| + 2^-148` of some finite `y_j`, and no finite `y_j` exceeds it by more than that;
   in both modes, when moreover one `x_j` is finite and the finite ones satisfy the mode's bound,
   `partial_sum[r, b]` is finite and within `2^-21 * sum_j e^(y_j - m) (|m - y_j| + w |y_j| + 3) +
   2^-127` of `sum_j e^(y_j - m)` (sums over the finite `x_j`, `m = partial_max[r, b]`, `w = 2` with
   temperatures and `0` without); every other byte is unchanged."
title "per-block maxima and exp-sums of wide softmax rows, SGLang multi-layer EAGLE"
namespace Claims.SoftmaxPartials
source "source/multi_layer_eagle.py" lines "22-45" kernel "_wide_row_softmax_partials_kernel"

param R : nat             "`bs` (`logits.shape[0]`): the grid's first axis, one row per program row"
param V : int32           "`vocab` (`logits.shape[1]`), a runtime `int32`"
param NB : int32          "`nblocks`, the host's `triton.cdiv(vocab, BLOCK)`: the grid's second axis"
param hasTemps : bool     "`HAS_TEMPS = temperatures is not None` (a `tl.constexpr`)"
param BLOCK : const       "`BLOCK`: the host passes `4096` (a `tl.constexpr`)"

tensor logits : f32[R, V] in   "`logits`: `[bs, vocab]`, contiguous; `logits[r, j]` is element `r * vocab + j`"
tensor temps : f32[R] in when hasTemps
  "`temperatures`: `[bs, 1]`, contiguous; row `r`'s temperature is element `r` (passed only with temperatures)"
tensor partial_max : f32[R, NB] out  "`partial_max`: `[bs, nblocks]`, contiguous"
tensor partial_sum : f32[R, NB] out  "`partial_sum`: `[bs, nblocks]`, contiguous"

launch _wide_row_softmax_partials_kernel(logits, if hasTemps then some(temps) else none, partial_max,
    partial_sum, V, NB, hasTemps, BLOCK)
  grid (R, NB)
  blocks [[BLOCK]]

require nb_eq : NB == cdiv(V, BLOCK)  "the host's `nblocks = triton.cdiv(vocab, BLOCK)`"
require blk_pow2 : pow2(BLOCK)        "`BLOCK` is a power of two (Triton requires it of `tl.arange`)"
require blk_le : BLOCK <= 4096        "the host's `BLOCK = 4096` (the tolerances use it: a sum of at most `4096` terms)"
require offs_i32 : NB * BLOCK <= 2^31
  "the kernel's `int32` column offsets `blk * BLOCK + tl.arange(0, BLOCK)` do not wrap"
require out_i32 : R * NB <= 2^31
  "the kernel's `int32` output offsets `row * nblocks + blk` do not wrap"

def lo(b : nat) : nat := b * BLOCK               "the first column of block `b`"
def hi(b : nat) : nat := min(V, (b + 1) * BLOCK) "one past the last column of block `b`"
def y(r : nat, j : nat) : real := if hasTemps then logits[r, j] / temps[r] else logits[r, j]
  "`y_j`: the logit divided by the row's temperature (with temperatures), the logit itself (without)"
let yMax : real := if hasTemps then 2^16 else 2^126
  "the bound on a finite `|y_j|` the accuracy needs: `2^16` with temperatures (the division's error `2^-22 |y_j|` must stay small next to `1`), `2^126` without"
def TempOk(r : nat) : prop := hasTemps -> finite(temps[r]) and temps[r] > 0
  "with temperatures, row `r`'s temperature is finite and positive"
def LaneOk(r : nat, j : nat) : prop := logits[r, j] == -inf or (finite(logits[r, j]) and |y(r, j)| <= yMax)
  "column `j` of row `r` is `-inf`, or finite with `|y_j|` at most `yMax`"
def BlockOk(r : nat, b : nat) : prop :=
  TempOk(r) and (forall j in lo(b)..hi(b): LaneOk(r, j)) and (exists j in lo(b)..hi(b): finite(logits[r, j]))
  "block `b` of row `r` is in range: the temperature is finite and positive, every column is `-inf` or finite within `yMax`, and one is finite"
def ref(r : nat, b : nat) : real :=
  sum(j in lo(b)..hi(b) where finite(logits[r, j]): exp(y(r, j) - partial_max[r, b]))
  "the exact `sum_j e^(y_j - m)` over the block's finite columns, `m = partial_max[r, b]` (a `-inf` column contributes `0`)"
let divW : real := if hasTemps then 2 else 0
  "the weight of `|y_j|` in the tolerance: with temperatures, the division (`2^-22 |y_j|`) and the subtraction `z - m`, which the compiler may fuse with the division's last product (`3 * 2^-24 (|z| + |m|)`, about `6 * 2^-24 |y_j|`); none without"
def wt(r : nat, b : nat) : real :=
  sum(j in lo(b)..hi(b) where finite(logits[r, j]):
    exp(y(r, j) - partial_max[r, b]) * (|partial_max[r, b] - y(r, j)| + divW * |y(r, j)| + 3))
  "`sum_j e^(y_j - m) (|m - y_j| + w |y_j| + 3)`: each term weighted by its gap below `m`, the error of `y_j` and `3`"

let tolW : real := 2^-21
  "the tolerance per unit of `wt` (`2^-21 = 8 * 2^-24`): per term, `tl.exp` (`2^-22 + 2^-23 |d|` relative), the subtraction `d = z - m` (`2^-24 |d|`, or with temperatures `3 * 2^-24 (|z| + |m|)`) and the division (`2^-22 |y_j|`), and a sum along a tree of depth at most `12` (`log2(4096)`, `12 * 2^-24`): at most about `5.5 |m - y_j| + 11 |y_j| + 16.5` units of `2^-24`, with slack"
let tol0 : real := 2^-127
  "the absolute floor: `tl.exp`'s absolute error `2^-140` on each of at most `4096` lanes and the subnormal roundings of the sum, with slack"
def divTol(r : nat, j : nat) : real := 2^-22 * |y(r, j)| + 2^-148
  "the accuracy of the default `float32` division (`div.full.f32`) at `y_j`"

ensure max_exact : not hasTemps -> forall r < R, b < NB:
    (forall j in lo(b)..hi(b): finite(logits[r, j]) or logits[r, j] == -inf) ->
      (exists j in lo(b)..hi(b): partial_max[r, b] == logits[r, j]) and
      forall j in lo(b)..hi(b): fle(logits[r, j], partial_max[r, b])
  "without temperatures: `partial_max[r, b]` is one of the block's logits, bit for bit, and none is larger"
ensure max_temps : hasTemps -> forall r < R, b < NB:
    BlockOk(r, b) ->
      finite(partial_max[r, b]) and
      partial_max[r, b] <= max(j in lo(b)..hi(b) where finite(logits[r, j]): y(r, j) + divTol(r, j)) and
      forall j in lo(b)..hi(b): finite(logits[r, j]) -> y(r, j) <= partial_max[r, b] + divTol(r, j)
  "with temperatures: a finite `partial_max[r, b]`, at most some `y_j` plus the division's error there, and no `y_j` above it by more than that (so within the division's error of some `y_j`)"
ensure sum_ok : forall r < R, b < NB:
    BlockOk(r, b) -> finite(partial_sum[r, b]) and |partial_sum[r, b] - ref(r, b)| <= tolW * wt(r, b) + tol0
  "a finite value within the tolerance of the exact block sum"

gen logits := "np.where(rng.random(shape) < 0.01, -np.inf, 6 * rng.standard_normal(shape)).astype(np.float32)"
  "logits from `6 * N(0, 1)`, one percent `-inf`"
gen temps := "np.where(rng.random(shape) < 0.3, 1.0, np.where(rng.random(shape) < 0.15, 0.001, rng.uniform(0.05, 2.0, shape))).astype(np.float32)"
  "temperatures: `1` (the buffer's initial value), `0.001` (large `|y_j|`) or in `[0.05, 2]`"

instance eagle_1x151936 { R = 1, V = 151936, NB = 38, hasTemps = true, BLOCK = 4096 }
instance eagle_8x128256 { R = 8, V = 128256, NB = 32, hasTemps = true, BLOCK = 4096 }
instance eagle_32x129280 { R = 32, V = 129280, NB = 32, hasTemps = true, BLOCK = 4096 }
instance eagle_4x262144 { R = 4, V = 262144, NB = 64, hasTemps = true, BLOCK = 4096 }
instance eagle_64x32000 { R = 64, V = 32000, NB = 8, hasTemps = true, BLOCK = 4096 }
instance eagle_3x4096 { R = 3, V = 4096, NB = 1, hasTemps = true, BLOCK = 4096 }
instance eagle_2x1000 { R = 2, V = 1000, NB = 1, hasTemps = true, BLOCK = 4096 }
instance notemp_3x151936 { R = 3, V = 151936, NB = 38, hasTemps = false, BLOCK = 4096 }
instance notemp_5x8193 { R = 5, V = 8193, NB = 3, hasTemps = false, BLOCK = 4096 }
instance notemp_1x1 { R = 1, V = 1, NB = 1, hasTemps = false, BLOCK = 4096 }
instance empty_0x4096 { R = 0, V = 4096, NB = 1, hasTemps = true, BLOCK = 4096 }
```
