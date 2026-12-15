# `layer_norm_gated_fwd_bf16`: gated RMSNorm forward, flash-linear-attention

RMSNorm of each row of `x` times `weight`, gated by `g` through swish or sigmoid (flash-linear-attention): `rstd` within a relative `2^-12` of `1 / sqrt(sum_j x_j^2 / D + eps)`, and `y[t, j]` within the tolerance of `x_j * rstd * w_j * gate(g_j)`.

The kernel is `layer_norm_gated_fwd_kernel` of `source/fused_norm_gate.py` (lines 55-127); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.LayerNormGatedFwd.claim` in `Claim.lean`.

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
spec layer_norm_gated_fwd_bf16
  "RMSNorm of each row of `x` times `weight`, gated by `g` through swish or sigmoid (flash-linear-attention): `rstd` within a relative
   `2^-12` of `1 / sqrt(sum_j x_j^2 / D + eps)`, and `y[t, j]` within the tolerance of `x_j * rstd * w_j * gate(g_j)`."
title "gated RMSNorm forward, flash-linear-attention"
namespace Claims.LayerNormGatedFwd
source "source/fused_norm_gate.py" lines "55-127" kernel "layer_norm_gated_fwd_kernel"

param T : pyint     "`T`, the rows of `x` (`T, D = x.shape`; a Python `int`)"
param D : const     "`D`, the row length (`x.shape[-1]`)"
param BT : const    "the rows per program (the host passes `16`; fla's autotune list has `16`, `32`, `64`)"
param BD : const    "the host's `min(65536 // 2, triton.next_power_of_2(D))`"
param NB : const    "the host's `triton.cdiv(T, 2048 * 32)`, an autotune key the body never reads"
param eps : double  "the host's Python `float`; the kernel gets its `float32`"
param swish : bool  "`ACTIVATION`: `true` for `\"swish\"`, `false` for `\"sigmoid\"`"

tensor x : bf16[nat(T), D] in   "the input, contiguous"
tensor g : bf16[nat(T), D] in   "the gate, laid out as `x`"
tensor w : bf16[D] in           "`weight`"
tensor y : bf16[nat(T), D] out  "`torch.empty_like(x)`"
tensor rstd : f32[nat(T)] out   "`torch.empty((T,), dtype=torch.float)`"

launch layer_norm_gated_fwd_kernel(x, g, y, w, none, none, none, none, rstd, eps, T, D, BT, BD, NB,
    if swish then "swish" else "sigmoid", True, False, False, True, False)
  grid (cdiv(nat(T), BT))
  blocks [[BT], [BD], [BT, 1], [1, BD], [BT, BD]]
  python (x, g, y, w, None, None, None, None, rstd, eps, T, D, BT, BD, NB, if swish then "swish" else "sigmoid",
          True, False, False, True, False)
  num_warps = 4
translate style other_conv = "fold"

require t_nonneg : 0 <= T                "a row count"
require d_pos : 0 < D                    "`D >= 1`"
require d_le : D <= 512                  "this kernel's path (the host asserts it)"
require d_bd : D <= BD                   "the row fits in the block"
require bd_le : BD <= 512                "the host's `BD` for `D <= 512`"
require eps_lo : 2^-125 <= eps and eps <= 2^126
  "`eps >= 2^-125`: its `float32` is normal, so `var + eps` is in `tl.sqrt`'s domain; real use has `eps >= 1e-6`"

def rowsum(t : nat) : real := sum(j < D: x[t, j]^2)   "`sum_j x[t, j]^2`"
def rstdref(t : nat) : real := 1 / sqrt(rowsum(t) / D + eps)   "the exact factor, with the host's `eps`"
def zref(t : nat, j : nat) : real := x[t, j] * rstdref(t)       "the exact normalised value"
def sig(v : real) : real := 1 / (1 + exp(-v))                   "the logistic function"
def gateref(t : nat, j : nat) : real := if swish then g[t, j] * sig(g[t, j]) else sig(g[t, j])
  "the exact gate: `g * sigma(g)` for swish, `sigma(g)` for sigmoid"
def yref(t : nat, j : nat) : real := zref(t, j) * w[j] * gateref(t, j)
def gmag(t : nat, j : nat) : real := if swish then 1 + |g[t, j]| else 1
def ytol(t : nat, j : nat) : real :=
  2^-7 * |yref(t, j)| + 2^-126 * (1 + |zref(t, j)|) * (1 + |w[j]|) * gmag(t, j)
  "the tolerance of `y[t, j]`: twice the `bfloat16` rounding, and a floor for the `float32` underflow of the products and a gate that `tl.exp`'s overflow makes `0`"

assume x_in : forall t < nat(T), j < D: finite(x[t, j])  "every `x` is a finite `bfloat16`"
assume g_in : forall t < nat(T), j < D: finite(g[t, j]) and |g[t, j]| <= 2^56   "every `g` is finite, at most `2^56`"
assume w_in : forall j < D: finite(w[j]) and |w[j]| <= 2^56
assume range : forall t < nat(T): rowsum(t) + eps <= 2^125   "the sum of squares plus `eps` is in range"

ensure rstd_ok : forall t < nat(T): finite(rstd[t]) and |rstd[t] - rstdref(t)| <= 2^-12 * rstdref(t)
  "`rstd[t]` is finite and within `2^-12` of the factor, relative"
ensure y_ok : forall t < nat(T), j < D: finite(y[t, j]) and |y[t, j] - yref(t, j)| <= ytol(t, j)
  "each `y[t, j]` is a finite `bfloat16` within `ytol` of `yref`"

gen g := "rng.standard_normal(shape) * 3"

instance setup_4x64_silu { T = 4, D = 64, BT = 16, BD = 64, NB = 1, eps = 0.00001, swish = true }  "the host test's case 1 (`silu` is the swish branch)"
instance setup_2048x128_sigmoid { T = 2048, D = 128, BT = 16, BD = 128, NB = 1, eps = 0.00001, swish = false }
instance setup_200x50_sigmoid { T = 200, D = 50, BT = 16, BD = 64, NB = 1, eps = 0.00001, swish = false }
instance setup_98304x512_swish { T = 98304, D = 512, BT = 16, BD = 512, NB = 2, eps = 0.000001, swish = true }
instance setup_262144x128_sigmoid { T = 262144, D = 128, BT = 16, BD = 128, NB = 4, eps = 0.00001, swish = false }
instance setup_1x1_swish { T = 1, D = 1, BT = 16, BD = 1, NB = 1, eps = 0.00001, swish = true }
instance setup_33x300_swish { T = 33, D = 300, BT = 16, BD = 512, NB = 1, eps = 0.00001, swish = true }
instance setup_gdn_train { T = 98304, D = 512, BT = 16, BD = 512, NB = 2, eps = 0.000001, swish = true }  "GatedDeltaNet's output norm: 6 heads of 512, 4 x 4096 tokens"
instance setup_gdn_decode { T = 48, D = 512, BT = 16, BD = 512, NB = 1, eps = 0.000001, swish = true }
instance setup_gla_train { T = 65536, D = 512, BT = 16, BD = 512, NB = 1, eps = 0.000001, swish = true }  "GLA: 4 heads of 512"
instance setup_gla_decode { T = 32, D = 512, BT = 16, BD = 512, NB = 1, eps = 0.000001, swish = true }
instance setup_kda_train { T = 262144, D = 128, BT = 16, BD = 128, NB = 4, eps = 0.000001, swish = false }  "KDA: 16 heads of 128, sigmoid"
instance setup_kda_decode { T = 128, D = 128, BT = 16, BD = 128, NB = 1, eps = 0.000001, swish = false }

witness setup_1x1_swish unfold
```
