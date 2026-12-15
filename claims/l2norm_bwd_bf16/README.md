# `l2norm_bwd_bf16`: L2 normalisation of rows, backward (fla)

Every covered launch ends normally; for each row `t`, each `dx[t, j]` is within the stated tolerance of the exact `dy[t, j] * rstd[t] - S * y[t, j] * rstd[t]`, `S = sum_k dy[t, k] * y[t, k]`; every other byte is unchanged.

The kernel is `l2norm_bwd_kernel` of `source/l2norm.py` (lines 51-67); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.L2NormBwd.claim` in `Claim.lean`.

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
spec l2norm_bwd_bf16
  "Every covered launch ends normally; for each row `t`, each `dx[t, j]` is within the stated tolerance of
   the exact `dy[t, j] * rstd[t] - S * y[t, j] * rstd[t]`, `S = sum_k dy[t, k] * y[t, k]`; every other byte is
   unchanged."
title "L2 normalisation of rows, backward (fla)"
namespace Claims.L2NormBwd
source "source/l2norm.py" lines "51-67" kernel "l2norm_bwd_kernel"

param T : pyint        "the rows of `y.view(-1, D)`; Triton passes an int32 below 2^31, else an int64"
param D : const        "`dy.shape[-1]`, the row length"
param BD : const       "the host's `min(65536 // y.element_size(), next_power_of_2(D))`"
param NB : const       "the host's `cdiv(T, 2048 * 32)`, an autotune key the body never reads"
param BT : const       "rows per program (the host passes 16)"
param eps : double     "the host's Python float (the kernel never reads it)"
param y_t : dtype {bf16, f32}    "the forward's output dtype"
param dy_t : dtype {bf16, f32}   "the incoming gradient's dtype"
param dx_t : dtype {bf16, f32}   "the output's dtype (`empty_like(y)`)"

tensor y : y_t[nat(T), D] in     "the forward's output, contiguous"
tensor rstd : f32[nat(T)] in     "the forward's factors"
tensor dy : dy_t[nat(T), D] in   "the incoming gradient"
tensor dx : dx_t[nat(T), D] out  "a fresh output"

launch l2norm_bwd_kernel(y, rstd, dy, dx, eps, T, D, BD, NB, BT)
  grid (cdiv(nat(T), BT))
  blocks [[BT], [BD], [BT, 1], [1, BD], [BT, BD]]
  num_warps = 4

require rows : 0 <= T                   "a row count"
require d_range : 1 <= D <= 512         "this kernel's path (the host asserts it)"
require bd_range : D <= BD <= 512 and pow2(BD)  "the row fits in the block"
require eps_fin : finite(eps)           "the host's Python float is finite"

assume y_finite : forall t < nat(T), j < D: finite(y[t, j])  "every `y` element read is finite"
assume dy_finite : forall t < nat(T), j < D: finite(dy[t, j])  "every `dy` element read is finite"
assume rstd_finite : forall t < nat(T): finite(rstd[t])  "every `rstd` element read is finite"

def row_dot(t : nat) : real := sum(j < D: dy[t, j] * y[t, j])  "the row's exact `S`"
def row_abs(t : nat) : real := sum(j < D: |dy[t, j] * y[t, j]|)  "the row's `A`"

assume room : forall t < nat(T), j < D:
    (1 + |rstd[t]|) * (1 + |y[t, j]|) * (1 + |dy[t, j]| + row_abs(t)) <= 2^124
  "room below `float32`'s overflow"

ensure dx_ok : forall t < nat(T), j < D:
    |dx[t, j] - (dy[t, j] * rstd[t] - row_dot(t) * y[t, j] * rstd[t])| <=
      (if dx_t == bf16
        then 2^-8 * |dy[t, j] * rstd[t] - row_dot(t) * y[t, j] * rstd[t]|
             + 2^-17 * (|rstd[t]| * (|dy[t, j]| + row_abs(t) * |y[t, j]|))
             + 2^-133 * ((1 + |rstd[t]|) * (1 + |y[t, j]|))
        else 2^-18 * (|rstd[t]| * (|dy[t, j]| + row_abs(t) * |y[t, j]|))
             + 2^-138 * ((1 + |rstd[t]|) * (1 + |y[t, j]|)))
  "`dx` is finite and within the dtype's tolerance"

translate style other_conv = "fold"

instance setup_1_1_1_1 { T = 1, D = 1, BD = 1, NB = 1, BT = 16, eps = 0.000001, y_t = bf16, dy_t = bf16, dx_t = bf16 }  "`(1, 1, 1, 1)`: one row, `D = 1`"
instance setup_1_1_1_128 { T = 1, D = 128, BD = 128, NB = 1, BT = 16, eps = 0.000001, y_t = bf16, dy_t = bf16, dx_t = bf16 }  "`(1, 1, 1, 128)`"
instance setup_1_63_1_60 { T = 63, D = 60, BD = 64, NB = 1, BT = 16, eps = 0.000001, y_t = bf16, dy_t = bf16, dx_t = bf16 }  "`(1, 63, 1, 60)`: `BD = 64`"
instance setup_1_65_2_512 { T = 130, D = 512, BD = 512, NB = 1, BT = 16, eps = 0.000001, y_t = bf16, dy_t = bf16, dx_t = bf16 }  "`(1, 65, 2, 512)`: `D = 512`, the largest on this path"
instance setup_2_500_4_64 { T = 4000, D = 64, BD = 64, NB = 1, BT = 16, eps = 0.000001, y_t = bf16, dy_t = bf16, dx_t = bf16 }  "`(2, 500, 4, 64)`"
instance setup_2_1000_2_100 { T = 4000, D = 100, BD = 128, NB = 1, BT = 16, eps = 0.000001, y_t = bf16, dy_t = bf16, dx_t = bf16 }  "`(2, 1000, 2, 100)`: `BD = 128`"
instance setup_3_1024_4_128 { T = 12288, D = 128, BD = 128, NB = 1, BT = 16, eps = 0.000001, y_t = bf16, dy_t = bf16, dx_t = bf16 }  "`(3, 1024, 4, 128)`"
instance setup_2_333_3_256 { T = 1998, D = 256, BD = 256, NB = 1, BT = 16, eps = 0.000001, y_t = bf16, dy_t = bf16, dx_t = bf16 }  "`(2, 333, 3, 256)`"
instance setup_4_4096_16_128 { T = 262144, D = 128, BD = 128, NB = 4, BT = 16, eps = 0.000001, y_t = bf16, dy_t = bf16, dx_t = bf16 }  "DeltaNet's 16 heads of 128 on 4 x 4096 tokens"
instance setup_gdn_4_4096_6_256 { T = 98304, D = 256, BD = 256, NB = 2, BT = 16, eps = 0.000001, y_t = bf16, dy_t = bf16, dx_t = bf16 }  "GatedDeltaNet's 6 heads of 256 on 4 x 4096 tokens"
instance setup_path_4_4096_32_64_f32 { T = 524288, D = 64, BD = 64, NB = 8, BT = 16, eps = 0.000001, y_t = f32, dy_t = f32, dx_t = f32 }  "PaTH attention's `w = l2_norm(w, output_dtype=torch.float32)`: 32 heads of 64 on 4 x 4096 tokens, `y`, `dy` and `dx` of float32"
instance setup_4_4096_16_128_dyf32 { T = 262144, D = 128, BD = 128, NB = 4, BT = 16, eps = 0.000001, y_t = bf16, dy_t = f32, dx_t = bf16 }  "a float32 gradient into a bfloat16 `y`: 16 heads of 128 on 4 x 4096 tokens, `dx` of bfloat16"

witness setup_1_1_1_1 unfold
```
