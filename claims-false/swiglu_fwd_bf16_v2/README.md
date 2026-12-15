# `swiglu_fwd_bf16_v2`: SwiGLU forward, flash-linear-attention

Every covered launch ends normally; for each row `r < N` and column `c < D`, with `a = x[r, c]` and `b = y[r, c]` read from the initial memory, `z[r, c]` is a finite `bfloat16`, `0` when `a <= -89` (where `tl.exp(-a)` overflows), and otherwise within `(2^-8 + 2^-13) * |zRef| + 2^-133` of `zRef = a * b / (1 + e^-a)`; every other byte is unchanged.

The kernel is `swiglu_fwd_kernel` of `source/swiglu.py` (lines 92-102); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.SwigluFwdV2.claim` in `Claim.lean`.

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
spec swiglu_fwd_bf16_v2
  "Every covered launch ends normally; for each row `r < N` and column `c < D`, with `a = x[r, c]` and
   `b = y[r, c]` read from the initial memory, `z[r, c]` is a finite `bfloat16`, `0` when `a <= -89`
   (where `tl.exp(-a)` overflows), and otherwise within `(2^-8 + 2^-13) * |zRef| + 2^-133` of
   `zRef = a * b / (1 + e^-a)`; every other byte is unchanged."
title "SwiGLU forward, flash-linear-attention"
namespace Claims.SwigluFwdV2
source "source/swiglu.py" lines "92-102" kernel "swiglu_fwd_kernel"

param N : nat      "the rows, `x.numel() / D` (the product of the leading dimensions)"
param D : const    "`x.shape[-1]`, the row length; the constexpr `D` and the argument `stride_z_row`"
param B : const    "the elements per program (the host passes `4096`; fla's autotune list holds `512` to `8192`)"
param sx : nat     "the row stride of `x`, in elements (`prepare_input`)"
param sy : nat     "the row stride of `y`, in elements"
param sx_arg : pyint  "`stride_x_row` as the host passes it (an `int32` below `2^31`, else an `int64`)"
param sy_arg : pyint  "`stride_y_row` as the host passes it"
param T : pyint    "`T = x.numel()` (`do_not_specialize`: an `int32` below `2^31`, else an `int64`)"

tensor x : bf16[N, D] strides [sx, 1] in   "`x`: `x[r, c]` is element `r * sx + c`"
tensor y : bf16[N, D] strides [sy, 1] in   "`y`: `y[r, c]` is element `r * sy + c`"
tensor z : bf16[N, D] out                  "`z`, fresh and contiguous: `z[r, c]` is element `r * D + c`"

launch swiglu_fwd_kernel(x, y, z, sx_arg, sy_arg, int32(D), T, D, B)
  grid (cdiv(N * D, B))
  blocks [[B]]
  num_warps = 8

omit z_fits "mutation: `z` need not hold the `N * D` elements the launch writes (the out-of-bounds store)"

translate style other_conv = "fold"

require d_pos : 0 < D  "`D >= 1`: a tensor's last dimension (the kernel divides by it)"
require d_lt : D < 2^31
  "`D` and the argument `stride_z_row = D` are `int32`-sized (real row lengths are below `2^17`)"
require t_eq : T == N * D  "`T` is the number of elements"
require sx_eq : sx_arg == sx  "the argument is the stride (the row strides are non-negative: `prepare_input`)"
require sy_eq : sy_arg == sy

def zref(r : nat, c : nat) : real := x[r, c] * y[r, c] / (1 + exp(-x[r, c]))
  "the exact output `a * sigmoid(a) * b = a * b / (1 + e^-a)`"
def ztol(v : real) : real := (2^-8 + 2^-13) * |v| + 2^-133
  "the tolerance of an output whose exact value is `v`: the `bfloat16` rounding and the `float32` steps before it"

assume inputs : forall r < N, c < D:
    finite(x[r, c]) and finite(y[r, c]) and |zref(r, c)| <= 2^127
  "every element read is a finite `bfloat16`, and every exact result is at most `2^127` in magnitude"

ensure out : forall r < N, c < D:
    finite(z[r, c]) and (x[r, c] <= -89 -> |z[r, c]| <= 0) and
    (-89 < x[r, c] -> |z[r, c] - zref(r, c)| <= ztol(zref(r, c)))
  "a finite output, zero for `a <= -89`, within the tolerance of the exact value otherwise"

gen x := "np.where(rng.random(shape) < 0.05, -95.0, rng.standard_normal(shape) * 4)"
  "normal values, some below `-89` (where `tl.exp(-a)` overflows)"

instance setup_test_1_1 { N = 1, D = 1, B = 4096, sx = 1, sy = 1, sx_arg = 1, sy_arg = 1, T = 1 }
instance setup_test_7_33 { N = 7, D = 33, B = 4096, sx = 33, sy = 33, sx_arg = 33, sy_arg = 33, T = 231 }
instance setup_test_4_1024_512 { N = 4096, D = 512, B = 4096, sx = 512, sy = 512, sx_arg = 512, sy_arg = 512, T = 2097152 }
instance setup_test_2_2048_2752 { N = 4096, D = 2752, B = 4096, sx = 2752, sy = 2752, sx_arg = 2752, sy_arg = 2752, T = 11272192 }
instance setup_test_chunk_4_1024_688 { N = 4096, D = 688, B = 4096, sx = 1376, sy = 1376, sx_arg = 1376, sy_arg = 1376, T = 2818048 }
instance setup_mlp2048_train { N = 16384, D = 5632, B = 4096, sx = 5632, sy = 5632, sx_arg = 5632, sy_arg = 5632, T = 92274688 }
instance setup_mlp2048_decode { N = 1, D = 5632, B = 4096, sx = 5632, sy = 5632, sx_arg = 5632, sy_arg = 5632, T = 5632 }
instance setup_mlp4096_train { N = 16384, D = 11008, B = 4096, sx = 11008, sy = 11008, sx_arg = 11008, sy_arg = 11008, T = 180355072 }
instance setup_b512 { N = 4096, D = 2752, B = 512, sx = 2752, sy = 2752, sx_arg = 2752, sy_arg = 2752, T = 11272192 }
instance setup_b1024 { N = 4096, D = 2752, B = 1024, sx = 2752, sy = 2752, sx_arg = 2752, sy_arg = 2752, T = 11272192 }
instance setup_b2048 { N = 4096, D = 2752, B = 2048, sx = 2752, sy = 2752, sx_arg = 2752, sy_arg = 2752, T = 11272192 }
instance setup_b8192 { N = 4096, D = 2752, B = 8192, sx = 2752, sy = 2752, sx_arg = 2752, sy_arg = 2752, T = 11272192 }
instance setup_t64 { N = 524288, D = 8192, B = 4096, sx = 8192, sy = 8192, sx_arg = 8192, sy_arg = 8192, T = 4294967296 }

witness setup_test_1_1 unfold
```
