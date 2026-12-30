# `softmax_combine_f32`: combining split softmax maxima and sums, SGLang temperature softmax

Every covered launch ends normally; for each row `r < R`, with `m_j`, `s_j` the row's initial partial maxima and partial sums (`j < num_splits`): when every `m_j` is finite or `-inf`, `row_max[r]` is bit for bit one of the `m_j` and no `m_j` is larger; when moreover one `m_j` is finite, each finite `m_j` has magnitude at most `2^126` and each `s_j` is finite with `|s_j| <= 2^64`, `row_sum[r]` is finite and within `2^-22 * sum_j |s_j| e^(m_j - M) (M - m_j + 4) + 2^-139 * (sum_j |s_j| + 1)` of `sum_j s_j e^(m_j - M)` (sums over the finite `m_j`, `M` the largest); every other byte is unchanged.

The kernel is `_combine_kernel` of `source/temperature_softmax.py` (lines 55-74); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.SoftmaxCombine.claim` in `Claim.lean`.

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
spec softmax_combine_f32
  "Every covered launch ends normally; for each row `r < R`, with `m_j`, `s_j` the row's initial partial
   maxima and partial sums (`j < num_splits`): when every `m_j` is finite or `-inf`, `row_max[r]` is bit
   for bit one of the `m_j` and no `m_j` is larger; when moreover one `m_j` is finite, each finite `m_j`
   has magnitude at most `2^126` and each `s_j` is finite with `|s_j| <= 2^64`, `row_sum[r]` is finite
   and within `2^-22 * sum_j |s_j| e^(m_j - M) (M - m_j + 4) + 2^-139 * (sum_j |s_j| + 1)` of
   `sum_j s_j e^(m_j - M)` (sums over the finite `m_j`, `M` the largest); every other byte is
   unchanged."
title "combining split softmax maxima and sums, SGLang temperature softmax"
namespace Claims.SoftmaxCombine
source "source/temperature_softmax.py" lines "55-74" kernel "_combine_kernel"

param R : nat            "`rows` (`logits.shape[0]`): the grid, one program per row"
param num_splits : int32 "`num_splits`, the splits of a row (`partial_max.shape[1]`)"
param BLOCK : const      "the host's `triton.next_power_of_2(num_splits)` (a `tl.constexpr`)"

tensor partial_max : f32[R, num_splits] in  "`partial_max`: `[rows, num_splits]`, contiguous; the largest `logit / t` of each split, `-inf` for a split with no finite logit"
tensor partial_sum : f32[R, num_splits] in  "`partial_sum`: `[rows, num_splits]`, contiguous; each split's `sum e^(logit / t - m_split)`"
tensor row_max : f32[R] out  "`row_max`: `[rows]`"
tensor row_sum : f32[R] out  "`row_sum`: `[rows]`"

launch _combine_kernel(partial_max, partial_sum, row_max, row_sum, num_splits, BLOCK)
  grid (R)
  blocks [[BLOCK]]
  num_warps = 1

require n_pos : 1 <= num_splits    "a row has at least one split (the host launches only with `num_splits >= 2`)"
require block_pow2 : pow2(BLOCK)    "`BLOCK` is a power of two (Triton requires it of `tl.arange`)"
require block_ge : num_splits <= BLOCK  "the block holds every split of a row (the host's `next_power_of_2`)"
require block_le : BLOCK <= 512
  "at most `512` splits: the host's `_split_geometry` makes at most `cdiv(_TARGET_CTAS, rows) <= 512` of them"
require row_i32 : (R - 1) * num_splits < 2^31
  "the kernel's `int32` product `row * num_splits` does not wrap for any row"

def MaxOk(r : nat) : prop := forall j < num_splits: finite(partial_max[r, j]) or partial_max[r, j] == -inf
  "row `r`'s partial maxima are finite or `-inf` (no NaN, no `+inf`)"
def SumOk(r : nat) : prop :=
  MaxOk(r) and (exists j < num_splits: finite(partial_max[r, j])) and
  forall j < num_splits:
    (finite(partial_max[r, j]) -> |partial_max[r, j]| <= 2^126) and
    finite(partial_sum[r, j]) and |partial_sum[r, j]| <= 2^64
  "row `r`'s sum is defined: one partial maximum is finite, the finite ones are at most `2^126` in magnitude, and every partial sum is finite, at most `2^64` in magnitude"
def mx(r : nat) : real := max(j < num_splits where finite(partial_max[r, j]): partial_max[r, j])
  "`M`, the largest finite partial maximum of row `r`"
def ref(r : nat) : real :=
  sum(j < num_splits where finite(partial_max[r, j]): partial_sum[r, j] * exp(partial_max[r, j] - mx(r)))
  "the exact combined sum `sum_j s_j e^(m_j - M)` over the finite `m_j` (a split with `m_j = -inf` contributes `0`)"
def wt(r : nat) : real :=
  sum(j < num_splits where finite(partial_max[r, j]):
    |partial_sum[r, j]| * exp(partial_max[r, j] - mx(r)) * (mx(r) - partial_max[r, j] + 4))
  "`sum_j |s_j| e^(m_j - M) (M - m_j + 4)`: each term's magnitude, weighted by its gap below `M` plus `4`"
def sabs(r : nat) : real := sum(j < num_splits where finite(partial_max[r, j]): |partial_sum[r, j]|)
  "`sum_j |s_j|` over the finite `m_j`"

let tolW : real := 2^-22
  "the tolerance per unit of `wt`: `tl.exp` (`2^-22 + 2^-23 |x|` relative), the subtraction, the product and a sum along a tree of depth at most `9` (`log2(512)`), together below `2^-22 (g + 4)` for a term at gap `g`"
let tolS : real := 2^-139  "the tolerance per unit of `sabs`: the absolute error `2^-140` of `tl.exp`, with slack"
let tol0 : real := 2^-139  "the absolute floor: the subnormal roundings of the products and the sum, at most `1023 * 2^-150`, with slack"

ensure max_ok : forall r < R:
    MaxOk(r) ->
      (exists j < num_splits: row_max[r] == partial_max[r, j]) and
      forall j < num_splits: fle(partial_max[r, j], row_max[r])
  "`row_max[r]` is one of the row's partial maxima, bit for bit, and none is larger (`-inf` when all are `-inf`)"
ensure sum_ok : forall r < R:
    SumOk(r) -> finite(row_sum[r]) and |row_sum[r] - ref(r)| <= tolW * wt(r) + tolS * sabs(r) + tol0
  "a finite value within the tolerance of the exact combined sum"

gen partial_max := "(lambda u, a: np.where(u < 0.25, -np.inf, np.where(u < 0.3, -1e4 * rng.random(shape), a)).astype(np.float32) if shape[0] < 3 else np.vstack([np.where(u < 0.25, -np.inf, np.where(u < 0.3, -1e4 * rng.random(shape), a))[:1], np.full((1, shape[1]), -np.inf), np.where(u < 0.25, -np.inf, np.where(u < 0.3, -1e4 * rng.random(shape), a))[2:]]).astype(np.float32))(rng.random(shape), 8 * rng.standard_normal(shape))"
  "partial maxima: normal values, some far below the others, a few `-inf` (fully masked splits); with three rows or more, row `1` all `-inf`"
gen partial_sum := "np.where(partial_max == -np.inf, 0, rng.uniform(0, 4096, shape)).astype(np.float32)"
  "partial sums: `0` for a fully masked split, else in `[0, 4096]`"

instance test_1x32000 { R = 1, num_splits = 16, BLOCK = 16 }
instance test_7x65537 { R = 7, num_splits = 33, BLOCK = 64 }
instance test_32x128257 { R = 32, num_splits = 16, BLOCK = 16 }
instance mask_1x65537 { R = 1, num_splits = 33, BLOCK = 64 }
instance mask_3x65537 { R = 3, num_splits = 33, BLOCK = 64 }
instance mask_16x65537 { R = 16, num_splits = 17, BLOCK = 32 }
instance mask_32x65537 { R = 32, num_splits = 9, BLOCK = 16 }
instance vocab_2x2049 { R = 2, num_splits = 2, BLOCK = 2 }
instance vocab_1x151936 { R = 1, num_splits = 75, BLOCK = 128 }
instance vocab_4x262144 { R = 4, num_splits = 128, BLOCK = 128 }
instance vocab_1x1048576 { R = 1, num_splits = 512, BLOCK = 512 }
instance vocab_32x1048576 { R = 32, num_splits = 16, BLOCK = 16 }
instance edge_n1 { R = 3, num_splits = 1, BLOCK = 1 }
```
