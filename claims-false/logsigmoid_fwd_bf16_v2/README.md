# `logsigmoid_fwd_bf16_v2`: log-sigmoid, forward (fla)

Every covered launch ends normally; element `[i, j]` of `y` is within `yTol` of `log_sigmoid(x[i, j]) / temperature`, with `x` possibly a strided view with row stride `sx`; every other byte is unchanged.

The kernel is `logsigmoid_fwd_kernel` of `source/logsigmoid.py` (lines 92-104); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.LogsigmoidFwdV2.claim` in `Claim.lean`.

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
spec logsigmoid_fwd_bf16_v2
  "Every covered launch ends normally; element `[i, j]` of `y` is within `yTol` of `log_sigmoid(x[i, j]) / temperature`,
   with `x` possibly a strided view with row stride `sx`; every other byte is unchanged."
title "log-sigmoid, forward (fla)"
namespace Claims.LogsigmoidFwdV2
source "source/logsigmoid.py" lines "92-104" kernel "logsigmoid_fwd_kernel"

param N : nat           "the rows of `x` flattened to `[N, D]`"
param D : const         "`x.shape[-1]`, the row length (a constexpr, and the runtime `stride_y_row`)"
param sx : pyint        "`stride_x_row`: the row stride of `x` in elements"
param sxn : nat         "the same stride as a natural number (the tensor `x`'s row stride)"
param B : const         "elements per program (the host passes 1024)"
param temperature : double  "the host's Python float"
param T : pyint         "`x.numel()`, the kernel's `T`"
param Dr : pyint        "`stride_y_row`, `D` (the host passes the same number)"

tensor x : bf16[N, D] strides [sxn, 1] in  "the input, row `i` at `i * sx`"
tensor y : bf16[N, D] out                      "a fresh contiguous output"

launch logsigmoid_fwd_kernel(x, y, sx, Dr, temperature, T, D, B)
  grid (cdiv(N * D, B))
  blocks [[B]]
  num_warps = 4

require t_def : T == N * D     "`T = x.numel()`"
require dr_def : Dr == D       "`stride_y_row = D`"
require sx_def : sx == sxn     "a row stride, non-negative"
require t_lo : 2^-126 <= |temperature|  "its `float32` is a normal number"
require t_hi : |temperature| <= 2^127   "its `float32` is finite"

assume x_range : forall i < N, j < D: finite(x[i, j]) and |x[i, j]| + 1 <= 2^125 * |temperature|
  "every input is finite and the quotient by the temperature stays below `2^126`"

def ls(v : real) : real := -log(1 + exp(-v))  "the exact log-sigmoid"

ensure y_ok : forall i < N, j < D:
    |y[i, j] - ls(x[i, j]) / temperature| <=
      (2^-8 + 2^-19) * |ls(x[i, j]) / temperature| + 2^-23 / |temperature| + 2^-133
  "`y` is finite and within the tolerance"

omit y_x_disj "the mutant: `y` may share bytes with the elements of `x` the launch reads"

translate style other_conv = "fold"

instance setup_1_1_64 { N = 1, D = 64, sx = 64, sxn = 64, B = 1024, temperature = 1.0, T = 64, Dr = 64 }  "`(1, 1, 64)`"
instance setup_2_500_128 { N = 1000, D = 128, sx = 128, sxn = 128, B = 1024, temperature = 0.5, T = 128000, Dr = 128 }  "`(2, 500, 128)`, temperature 0.5"
instance setup_2_512_128 { N = 1024, D = 128, sx = 128, sxn = 128, B = 1024, temperature = 0.5, T = 131072, Dr = 128 }  "`(2, 512, 128)`"
instance setup_3_2048_1200 { N = 6144, D = 1200, sx = 1200, sxn = 1200, B = 1024, temperature = 2.0, T = 7372800, Dr = 1200 }  "`(3, 2048, 1200)`, temperature 2"
instance setup_2_500_128_split { N = 1000, D = 128, sx = 256, sxn = 256, B = 1024, temperature = 0.5, T = 128000, Dr = 128 }  "a `chunk(2, dim=-1)[0]` view, row stride `2 D`"
instance setup_2_512_128_split { N = 1024, D = 128, sx = 256, sxn = 256, B = 1024, temperature = 1.0, T = 131072, Dr = 128 }  "the same at `(2, 512, 128)`"
instance setup_3_2048_1200_split { N = 6144, D = 1200, sx = 2400, sxn = 2400, B = 1024, temperature = 2.0, T = 7372800, Dr = 1200 }  "the same at `(3, 2048, 1200)`"
instance setup_63 { N = 1, D = 63, sx = 63, sxn = 63, B = 1024, temperature = 1.0, T = 63, Dr = 63 }  "`D = 63`, one row"
instance setup_gla_gk { N = 8192, D = 1024, sx = 1024, sxn = 1024, B = 1024, temperature = 16.0, T = 8388608, Dr = 1024 }  "GLA's `gate_logit_normalizer = 16`"
instance setup_gla_gate { N = 8192, D = 2048, sx = 2048, sxn = 2048, B = 1024, temperature = 1.0, T = 16777216, Dr = 2048 }  "a GLA gate"
instance setup_long { N = 65536, D = 4096, sx = 4096, sxn = 4096, B = 1024, temperature = 1.0, T = 268435456, Dr = 4096 }  "a long input, `2^28` elements"

witness setup_63
```
