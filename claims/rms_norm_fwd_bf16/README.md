# `rms_norm_fwd_bf16`: RMSNorm forward, one row per program (vLLM, Inkling)

Every covered launch ends normally; for each row `t`, `rstd[t]` is a finite `float32` within a relative `2^-18` of `1 / sqrt(sum_j x[t, j]^2 / N + eps)` (the sum exact, `eps` the host's double) and each `y[t, j]` is a finite `bfloat16` within `(2^-8 + 2^-17) * |yRef| + 2^-148 * |w[j]| + 2^-133` of `yRef = x[t, j] * rstdRef * w[j]`; every other byte is unchanged.

The kernel is `_rmsnorm_fwd_kernel` of `source/norm.py` (lines 61-86); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.RmsNormFwd.claim` in `Claim.lean`.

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
spec rms_norm_fwd_bf16
  "Every covered launch ends normally; for each row `t`, `rstd[t]` is a finite `float32` within a relative `2^-18`
   of `1 / sqrt(sum_j x[t, j]^2 / N + eps)` (the sum exact, `eps` the host's double) and each `y[t, j]` is a finite
   `bfloat16` within `(2^-8 + 2^-17) * |yRef| + 2^-148 * |w[j]| + 2^-133` of `yRef = x[t, j] * rstdRef * w[j]`;
   every other byte is unchanged."
title "RMSNorm forward, one row per program (vLLM, Inkling)"
namespace Claims.RmsNormFwd
source "source/norm.py" lines "61-86" kernel "_rmsnorm_fwd_kernel"

param M : nat          "`n_rows` (`x.shape[0]`): the grid, one program per row"
param N : int32        "`n_cols` (`x.shape[1]`), the row length"
param BN : const       "`block_size_n`: the host passes `triton.next_power_of_2(n_cols)`"
param sx : int32       "`x.stride(0)` (the host's caller passes a contiguous `x`: `N`)"
param sy : int32       "`y.stride(0)` (`y = torch.empty_like(x)`)"
param eps : double     "`eps`, the Python `float` (`rms_norm_eps`, `1e-6` by default)"

tensor x : bf16[M, N] strides [sx, 1] in   "the input"
tensor w : bf16[N] in                      "`weight`"
tensor y : bf16[M, N] strides [sy, 1] out  "the output, `torch.empty_like(x)`"
tensor rstd : f32[M] out                   "`torch.empty((n_rows,), dtype=torch.float32)`"

launch _rmsnorm_fwd_kernel(x, w, y, rstd, eps, sx, sy, N, BN)
  grid (M)
  blocks [[BN]]
  num_warps = if BN >= 32768 then 32 else if BN >= 8192 then 16 else 8
translate style other_conv = "fold", int_conv = "cast"

require n_range : 2048 < N <= 32768
  "this kernel's path: the host launches it when `block_size_n >= 4096` (`n_cols > 2048`; shorter rows go to `_rmsnorm_fwd_kernel_block_m`) and raises when `block_size_n > 65536 // 2`"
require bn_pow2 : pow2(BN)          "`block_size_n` is a power of two"
require bn_range : N <= BN < 2 * N  "with the above, `block_size_n = next_power_of_2(n_cols)`"
require sx_range : N <= sx          "rows of `x` do not overlap (the caller's `x` is contiguous: `sx = N`)"
require sy_range : N <= sy          "rows of `y` do not overlap"
require eps_range : 2^-100 <= eps <= 2^100
  "`eps` is a double in `[2^-100, 2^100]` (real use: `1e-6`); its `float32` is normal, so `row_var + eps` is in `tl.math.rsqrt`'s domain, and the `float32` underflow of the squares is negligible against it"

def rowSum(t : nat) : real := sum(j < N: x[t, j]^2)  "the row's exact sum of squares"
def rstdRef(t : nat) : real := 1 / sqrt(rowSum(t) / N + eps)
  "the exact `1 / sqrt(mean(x^2) + eps)`, with the host's double `eps`"
def yRef(t : nat, j : nat) : real := x[t, j] * rstdRef(t) * w[j]  "the exact output"

assume x_ok : forall t < M, j < N: finite(x[t, j])  "every `x` element is a finite `bfloat16`"
assume w_ok : forall j < N: finite(w[j]) and |w[j]| <= 2^64
  "every `weight` element is finite, of magnitude at most `2^64`"
assume row_ok : forall t < M: rowSum(t) <= 2^126
  "every row's sum of squares is at most `2^126` (the `float32` sum stays finite)"

ensure rstd_ok : forall t < M: |rstd[t] - rstdRef(t)| <= 2^-18 * rstdRef(t)
  "`rstd[t]` is a finite `float32` within a relative `2^-18` of `rstdRef`: the device facts bound the tree sum of the squares (depth `log2 BN <= 15`, `3 * 2^-24` per level), `/` and `tl.math.rsqrt` (`2^-22` each), `+ eps` (`3 * 2^-24`) and the `float32` of `eps` (`2^-24`) by about `44 * 2^-24` in all"
ensure y_ok : forall t < M, j < N:
    |y[t, j] - yRef(t, j)| <= (2^-8 + 2^-17) * |yRef(t, j)| + 2^-148 * |w[j]| + 2^-133
  "`y[t, j]` is a finite `bfloat16` within the `bfloat16` rounding (`2^-8` relative) of `yRef`, plus the error of `rstd` and of the two `float32` products (`2^-17`), and a floor for the `float32` and `bfloat16` underflow"

instance setup_6144_t1 { M = 1, N = 6144, BN = 8192, sx = 6144, sy = 6144, eps = 1e-6 }
  "Inkling's hidden size 6144 on one token (vLLM's test, `t = 1`)"
instance setup_6144_t7 { M = 7, N = 6144, BN = 8192, sx = 6144, sy = 6144, eps = 1e-6 }  "`t = 7`"
instance setup_6144_t256 { M = 256, N = 6144, BN = 8192, sx = 6144, sy = 6144, eps = 1e-6 }  "`t = 256`"
instance setup_6144_t8192 { M = 8192, N = 6144, BN = 8192, sx = 6144, sy = 6144, eps = 1e-6 }
  "a prefill chunk of 8192 tokens"
instance setup_2049_t5 { M = 5, N = 2049, BN = 4096, sx = 2049, sy = 2049, eps = 1e-6 }
  "the shortest row of this path"
instance setup_32768_t3 { M = 3, N = 32768, BN = 32768, sx = 32768, sy = 32768, eps = 1e-6 }
  "the longest row of this path"
instance setup_strided { M = 33, N = 3000, BN = 4096, sx = 3072, sy = 3001, eps = 1e-5 }
  "rows of a wider `x` and a padded `y`"

witness setup_6144_t1 unfold
```
