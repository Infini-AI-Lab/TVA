# `layer_norm_fwd_bf16`: LayerNorm and GroupNorm forward, fla

Every covered launch ends normally; for every row `t < T`, with `s j` the `float32` sum `float32(x[t, j]) + float32(residual[t, j])` (`float32(x[t, j])` without a residual), `w j`, `b j` the weight and bias of row `t`'s group `t % G` and the exact real LayerNorm of `s` as the reference, `res_out[t, j]` is `bfloat16(s j)` bit for bit (with a residual), `mean[t]` and `rstd[t]` are finite `float32` within `meanTol` and `rstdTol` of the reference, `y[t, j]` is a finite `bfloat16` within `yTol j` of the reference, and every other byte is unchanged.

The kernel is `layer_norm_fwd_kernel` of `source/layernorm.py` (lines 50-114); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.LayerNormFwd.claim` in `Claim.lean`.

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
spec layer_norm_fwd_bf16
  "Every covered launch ends normally; for every row `t < T`, with `s j` the `float32` sum `float32(x[t, j]) +
   float32(residual[t, j])` (`float32(x[t, j])` without a residual), `w j`, `b j` the weight and bias of row `t`'s
   group `t % G` and the exact real LayerNorm of `s` as the reference, `res_out[t, j]` is `bfloat16(s j)` bit for bit
   (with a residual), `mean[t]` and `rstd[t]` are finite `float32` within `meanTol` and `rstdTol` of the reference,
   `y[t, j]` is a finite `bfloat16` within `yTol j` of the reference, and every other byte is unchanged."
title "LayerNorm and GroupNorm forward, fla"
namespace Claims.LayerNormFwd
source "source/layernorm.py" lines "50-114" kernel "layer_norm_fwd_kernel"

param T : int32         "`T` (`x.shape[0]`): the rows; with groups a row is one group of one token"
param D : const         "`D` (`x.shape[1]`): the row length"
param BD : const        "`BD`: the host passes `min(65536 // 2, triton.next_power_of_2(D))`"
param G : const         "`G` (`num_groups`): row `t` uses the weight and bias of group `t % G`"
param hasRes : bool     "`residual is not None`: the host's `HAS_RESIDUAL` and its `STORE_RESIDUAL_OUT`"
param eps : double      "`eps`, the Python `float` (the module's default is `1e-5`)"

tensor x : bf16[T, D] in                  "`x`"
tensor res : bf16[T, D] in when hasRes    "`residual` (the host passes `None` without a residual)"
tensor w : bf16[G * D] in                 "`weight`"
tensor b : bf16[G * D] in                 "`bias`"
tensor y : bf16[T, D] out                 "`y` (`torch.empty_like(x)`)"
tensor res_out : bf16[T, D] out when hasRes "`res_out` (allocated exactly when there is a residual)"
tensor mean : f32[T] out                  "`mean`"
tensor rstd : f32[T] out                  "`rstd`"

launch layer_norm_fwd_kernel(x, y, w, b, res, res_out, mean, rstd, eps, T, G, D, 32, BD, 1, 0, hasRes, hasRes, 1, 1)
  grid (cdiv(T, 32))
  blocks [[32], [BD], [32, 1], [1, BD], [32, BD]]
  python (x, y, w, b, if hasRes then res else None, if hasRes then res_out else None, mean, rstd, eps, T, G, D,
          32, BD, cdiv(T, 2048), False, hasRes, hasRes, True, True)
  num_warps = 4

require d_range : 1 <= D <= 512
  "`D ≤ 512`: this kernel's path (the host's assert; fla sends wider rows to `layer_norm_fwd_kernel_row`)"
require bd_pow2 : pow2(BD)  "`BD` is a power of two"
require d_le_bd : D <= BD   "`D ≤ BD`"
require bd_lt : BD < 2 * D  "with the above, `BD = next_power_of_2(D)`"
require t_pos : 1 <= T      "at least one row"
require g_range : 1 <= G <= 2^16  "at least one group; at most `2^16` (real use has one group per head)"
require eps_range : 2^-125 <= eps <= 2^126
  "`eps` is a double in `[2^-125, 2^126]` (below `2^-126` the kernel's `float32` `eps` is subnormal and `tl.sqrt` flushes `var + eps` of a constant row to `0`)"

def sv(t : nat, j : nat) : real :=
    if hasRes then fadd(cvt(f32, x[t, j]), cvt(f32, res[t, j])) else cvt(f32, x[t, j])
  "`s j`: with a residual, the `float32` sum of row `t`'s two input elements at column `j`; without, `x[t, j]` widened"
def wv(t : nat, j : nat) : real := w[(t % G) * D + j]  "row `t`'s group's weight at column `j`"
def bv(t : nat, j : nat) : real := b[(t % G) * D + j]  "row `t`'s group's bias at column `j`"
def meanRef(t : nat) : real := sum(j < D: sv(t, j)) / D  "the row's exact mean"
def absMean(t : nat) : real := sum(j < D: |sv(t, j)|) / D  "the row's exact mean magnitude"
def varRef(t : nat) : real := sum(j < D: (sv(t, j) - meanRef(t))^2) / D  "the row's exact variance"
def rstdRef(t : nat) : real := 1 / sqrt(varRef(t) + eps)  "the exact `1 / sqrt(varRef + eps)`"
def zRef(t : nat, j : nat) : real := (sv(t, j) - meanRef(t)) * rstdRef(t)  "the exact standardised value"
def yRef(t : nat, j : nat) : real := zRef(t, j) * wv(t, j) + bv(t, j)  "the exact output"
let depth := clog2(BD)
  "`L = ⌈log₂ BD⌉`: the largest depth of the trees of the two `tl.sum`s over their `BD` positions (`Device.SumDepth`)"
def meanTol(t : nat) : real := (depth + 4) * 2^-23 * absMean(t) + 2^-140  "the tolerance of the stored mean"
def rmsS(t : nat) : real := sqrt(sum(j < D: sv(t, j)^2) / D)  "the row's root mean square"
def eTol(t : nat, j : nat) : real := meanTol(t) + 2^-23 * (|sv(t, j)| + absMean(t))
  "the bound on the mean a lane's fusable subtraction sees, against `meanRef`"
def cond(t : nat) : real := (meanTol(t) + 2^-23 * (absMean(t) + rmsS(t))) * rstdRef(t)
  "the row's condition number"
let gam : real := (depth + 10) * 2^-23 + 2^-136 / eps
  "the relative error of `rstd` from the roundings of the variance, `eps`, `tl.sqrt` and `/`"
def rstdTol(t : nat) : real :=
    if 4 * cond(t) <= 1 then 2 * (cond(t) + gam) * rstdRef(t) else 2 / sqrt(eps)
  "the tolerance of the stored `rstd`: relative on a well-conditioned row, else `2 * eps^(-1/2)`"
def zTol(t : nat, j : nat) : real :=
    |sv(t, j) - meanRef(t)| * rstdTol(t) + eTol(t, j) * (rstdRef(t) + rstdTol(t))
  "the bound on the kernel's standardised value against `zRef`"
def yTol(t : nat, j : nat) : real :=
    2^-7 * |yRef(t, j)| + 4 * |wv(t, j)| * zTol(t, j) + 2^-21 * |bv(t, j)| + 2^-120
  "the tolerance of each output element"

assume x_ok : forall t < T, j < D: finite(x[t, j]) and |x[t, j]| <= 2^56
  "every `x` element is finite, of magnitude at most `2^56` (from `2^59` the `float32` sum of squares overflows)"
assume res_ok : hasRes -> forall t < T, j < D: finite(res[t, j]) and |res[t, j]| <= 2^56
  "with a residual, every `residual` element is finite, of magnitude at most `2^56`"
assume wb_ok : forall k < G * D: finite(w[k]) and |w[k]| <= 2^16 and finite(b[k]) and |b[k]| <= 2^16
  "every `weight` and `bias` element is finite, of magnitude at most `2^16`"

ensure res_out_ok : hasRes -> forall t < T, j < D:
    identical(res_out[t, j], cvt(bf16, fadd(cvt(f32, x[t, j]), cvt(f32, res[t, j]))))
  "with a residual, `res_out` is the `bfloat16` rounding of the `float32` sum, bit for bit"
ensure mean_ok : forall t < T: |mean[t] - meanRef(t)| <= meanTol(t)
  "`mean[t]` is a finite `float32` within `meanTol` of `meanRef`"
ensure rstd_ok : forall t < T: |rstd[t] - rstdRef(t)| <= rstdTol(t)
  "`rstd[t]` is a finite `float32` within `rstdTol` of `rstdRef`"
ensure y_ok : forall t < T, j < D: |y[t, j] - yRef(t, j)| <= yTol(t, j)
  "`y[t, j]` is a finite `bfloat16` within `yTol` of `yRef`"

instance setup_1x1 { T = 1, D = 1, BD = 1, G = 1, hasRes = true, eps = 1e-5 }
instance setup_1x64 { T = 1, D = 64, BD = 64, G = 1, hasRes = true, eps = 1e-5 }
instance setup_31x50 { T = 31, D = 50, BD = 64, G = 1, hasRes = true, eps = 1e-5 }
instance setup_2048x50 { T = 2048, D = 50, BD = 64, G = 1, hasRes = true, eps = 1e-5 }
instance setup_2048x64 { T = 2048, D = 64, BD = 64, G = 1, hasRes = true, eps = 1e-5 }
instance setup_2048x128 { T = 2048, D = 128, BD = 128, G = 1, hasRes = true, eps = 1e-5 }
instance setup_33x512 { T = 33, D = 512, BD = 512, G = 1, hasRes = true, eps = 1e-5 }
instance setup_1000x300 { T = 1000, D = 300, BD = 512, G = 1, hasRes = true, eps = 1e-5 }
instance setup_65536x256 { T = 65536, D = 256, BD = 256, G = 1, hasRes = true, eps = 1e-5 }
instance setup_rwkv7_gn_train { T = 524288, D = 64, BD = 64, G = 32, hasRes = false, eps = 0.00064 }
instance setup_rwkv7_gn_decode { T = 32, D = 64, BD = 64, G = 32, hasRes = false, eps = 0.00064 }
instance setup_rwkv6_gn_train { T = 65536, D = 512, BD = 512, G = 4, hasRes = false, eps = 1e-5 }
instance setup_gn_test_512_g4 { T = 4096, D = 128, BD = 128, G = 4, hasRes = false, eps = 1e-5 }
instance setup_gn_test_2048_g4 { T = 4096, D = 512, BD = 512, G = 4, hasRes = false, eps = 1e-5 }
instance setup_gn_test_64_g1 { T = 1024, D = 64, BD = 64, G = 1, hasRes = false, eps = 1e-5 }
instance setup_gn_test_128_g1 { T = 1024, D = 128, BD = 128, G = 1, hasRes = false, eps = 1e-5 }
instance setup_gn_test_512_g1 { T = 1024, D = 512, BD = 512, G = 1, hasRes = false, eps = 1e-5 }
instance setup_gn_test_64_g4 { T = 4096, D = 16, BD = 16, G = 4, hasRes = false, eps = 1e-5 }
instance setup_gn_test_128_g4 { T = 4096, D = 32, BD = 32, G = 4, hasRes = false, eps = 1e-5 }
instance setup_gn_test_1024_g4 { T = 4096, D = 256, BD = 256, G = 4, hasRes = false, eps = 1e-5 }
instance setup_ln_2048x50 { T = 2048, D = 50, BD = 64, G = 1, hasRes = false, eps = 1e-5 }
instance setup_ln_2048x64 { T = 2048, D = 64, BD = 64, G = 1, hasRes = false, eps = 1e-5 }
instance setup_ln_2048x128 { T = 2048, D = 128, BD = 128, G = 1, hasRes = false, eps = 1e-5 }

witness setup_1x1
```
