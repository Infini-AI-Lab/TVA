# `layer_norm_fwd_f16`: Layer normalization forward, tutorial 05 (`_layer_norm_fwd_fused`, float16)

Every covered launch ends normally; for every row `t < M`, with the exact real LayerNorm of the row as reference (`meanRef = sum x/N`, `varRef = sum (x − meanRef)²/N`, `rstdRef = 1/sqrt(varRef + eps)` with the host's double `eps`, `zRef j = (x j − meanRef)·rstdRef`, `yRef j = zRef j·w j + b j`), `mean[t]` and `rstd[t]` are finite `float32` within `meanTol` and `rstdTol` of the reference, `y[t, j]` is a finite `float16` within `yTol j` of `yRef j`, and every other byte is unchanged.

The kernel is `_layer_norm_fwd_fused` of `source/05-layer-norm.py` (lines 48-95); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.LayerNormFwdF16.claim` in `Claim.lean`.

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
spec layer_norm_fwd_f16
  "Every covered launch ends normally; for every row `t < M`, with the exact real LayerNorm of the row as reference
   (`meanRef = Σ x/N`, `varRef = Σ (x − meanRef)²/N`, `rstdRef = 1/sqrt(varRef + eps)` with the host's double `eps`,
   `zRef j = (x j − meanRef)·rstdRef`, `yRef j = zRef j·w j + b j`), `mean[t]` and `rstd[t]` are finite `float32` within
   `meanTol` and `rstdTol` of the reference, `y[t, j]` is a finite `float16` within `yTol j` of `yRef j`, and every other
   byte is unchanged."
title "Layer normalization forward, tutorial 05 (`_layer_norm_fwd_fused`, float16)"
namespace Claims.LayerNormFwdF16
source "source/05-layer-norm.py" lines "48-95" kernel "_layer_norm_fwd_fused"

param M : nat           "`M`: the rows of `x.reshape(-1, x.shape[-1])`, the grid"
param N : int32         "`N` (`x.shape[-1]`): the row length, also `x_arg.stride(0)` (contiguous rows)"
param BLOCK : const     "`BLOCK_SIZE = min(65536 // 2, triton.next_power_of_2(N))`"
param eps : double      "`eps`, the Python `float` (the test and the benchmark pass `1e-5`)"

tensor x : f16[M, N] in     "`x`"
tensor w : f16[N] in        "`weight`"
tensor b : f16[N] in        "`bias`"
tensor y : f16[M, N] out    "`y` (`torch.empty_like(x)`)"
tensor mean : f32[M] out    "`mean`"
tensor rstd : f32[M] out    "`rstd`"

launch _layer_norm_fwd_fused(x, y, w, b, mean, rstd, N, N, eps, BLOCK)
  grid (M)
  blocks [[BLOCK]]
  num_warps = min(max(BLOCK // 256, 1), 8)

require n_ge : 2 <= N
  "`N ≥ 2`: the host passes `N` and `stride = N` as runtime `int32` scalars unless equal to `1`, which Triton makes a constant"
require n_le : N <= 32768  "the host raises for `N > BLOCK_SIZE`, which is `N > 32768` for `float16`"
require block_pow2 : pow2(BLOCK)  "`BLOCK_SIZE` is a power of two"
require n_le_block : N <= BLOCK   "`N ≤ BLOCK_SIZE`"
require block_lt : BLOCK < 2 * N  "with the above, `BLOCK_SIZE = next_power_of_2(N)`"
require m_pos : 1 <= M            "at least one row"
require rows_lt : (M - 1) * N < 2^31
  "`(M − 1)·N < 2^31`: line 63's `row * stride` is an `int32` product, which wraps beyond"
require n_dim : N % 128 == 0 and N <= 2^17  "`N` is a model dimension: a multiple of `128`, at most `2^17`"
require m_ctx : M <= 2^22  "`M` is a token count: at most `2^22`"
require eps_range : 2^-125 <= eps <= 2^126  "`eps` is a double in `[2^-125, 2^126]`"

def xR(t : nat, j : nat) : real := x[t, j]  "`x[t, j]` as a real"
def wv(j : nat) : real := w[j]  "`weight[j]` as a real"
def bv(j : nat) : real := b[j]  "`bias[j]` as a real"
def meanRef(t : nat) : real := sum(j < N: xR(t, j)) / N  "the row's exact mean"
def absMean(t : nat) : real := sum(j < N: |xR(t, j)|) / N  "the row's exact mean magnitude"
def varRef(t : nat) : real := sum(j < N: (xR(t, j) - meanRef(t))^2) / N  "the row's exact variance"
def rstdRef(t : nat) : real := 1 / sqrt(varRef(t) + eps)  "the exact `1 / sqrt(varRef + eps)`"
def zRef(t : nat, j : nat) : real := (xR(t, j) - meanRef(t)) * rstdRef(t)  "the exact standardised value"
def yRef(t : nat, j : nat) : real := zRef(t, j) * wv(j) + bv(j)  "the exact output"
let depth := clog2(BLOCK)
  "`D = ⌈log₂ BLOCK_SIZE⌉`: the largest depth of the trees of the two `tl.sum`s over their `BLOCK_SIZE` positions"
def meanTol(t : nat) : real := (depth + 4) * 2^-23 * absMean(t) + 2^-140  "the tolerance of the stored mean"
def cond(t : nat) : real := meanTol(t) * rstdRef(t)  "the row's condition number"
let gam : real := (depth + 8) * (2^-23 + 2^-145 / eps)
  "the relative error of `rstd` from the roundings of the variance, `eps`, `tl.sqrt` and `/`"
def mTerm(t : nat) : real := cond(t) / 8 + cond(t)^2 / 4
  "the relative error of `rstd` that the mean's error causes, on a row with `cond ≤ 1/2`"
def rstdTol(t : nat) : real :=
    if cond(t) <= 1 / 2 then (depth * 2^-21 + 2^-140 / eps + cond(t) / 4) * rstdRef(t) + 2^-140
    else 2 / sqrt(eps)
  "the tolerance of the stored `rstd`"
def zTol(t : nat, j : nat) : real :=
    if cond(t) <= 1 / 2 then
      (1 + 2 * gam) * (|zRef(t, j)| * (gam + mTerm(t)) + cond(t)) + 2^-140 * (1 + rstdRef(t))
    else
      |zRef(t, j)| + (1 + 2 * gam) * (|xR(t, j) - meanRef(t)| + meanTol(t)) / sqrt(eps)
        + 2^-140 * (1 + 1 / sqrt(eps))
  "the bound on the kernel's standardised value `x_hat` against `zRef`"
def yMag(t : nat, j : nat) : real := |wv(j)| * |zRef(t, j)| + |bv(j)|
  "the magnitude of output `(t, j)`'s terms"
def yTol(t : nat, j : nat) : real := 2^-9 * yMag(t, j) + 2 * |wv(j)| * zTol(t, j) + 2^-24
  "the tolerance of each output element"
def YRoom(t : nat) : prop :=
    forall j < N: |wv(j)| * (|zRef(t, j)| + zTol(t, j)) + |bv(j)| <= 2^15
  "row `t`'s output has room in `float16`: the bound on the kernel's `float32` `x_hat·w + b` stays below `65504`"

assume x_fin : forall t < M, j < N: finite(x[t, j])  "every `x` element the launch reads is finite"
assume wb_fin : forall j < N: finite(w[j]) and finite(b[j])  "every `weight` and `bias` element is finite"
assume y_room : forall t < M: YRoom(t)  "every row's output has room in `float16`"

ensure mean_ok : forall t < M: |mean[t] - meanRef(t)| <= meanTol(t)
  "`mean[t]` is a finite `float32` within `meanTol` of `meanRef`"
ensure rstd_ok : forall t < M: |rstd[t] - rstdRef(t)| <= rstdTol(t)
  "`rstd[t]` is a finite `float32` within `rstdTol` of `rstdRef`"
ensure y_ok : forall t < M, j < N: |y[t, j] - yRef(t, j)| <= yTol(t, j)
  "`y[t, j]` is a finite `float16` within `yTol` of `yRef`"

instance setup_test { M = 1151, N = 8192, BLOCK = 8192, eps = 1e-5 }  "the test: `test_layer_norm(1151, 8192, torch.float16)`"
instance setup_bench_2 { M = 4096, N = 1024, BLOCK = 1024, eps = 1e-5 }
instance setup_bench_3 { M = 4096, N = 1536, BLOCK = 2048, eps = 1e-5 }
instance setup_bench_5 { M = 4096, N = 2560, BLOCK = 4096, eps = 1e-5 }
instance setup_bench_9 { M = 4096, N = 4608, BLOCK = 8192, eps = 1e-5 }
instance setup_bench_16 { M = 4096, N = 8192, BLOCK = 8192, eps = 1e-5 }
instance setup_bench_17 { M = 4096, N = 8704, BLOCK = 16384, eps = 1e-5 }
instance setup_bench_31 { M = 4096, N = 15872, BLOCK = 16384, eps = 1e-5 }

witness setup_bench_2 unfold
```
