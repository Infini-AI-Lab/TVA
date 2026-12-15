# `logsumexp_fwd_f32_v2`: block-wise log-sum-exp of rows, forward (fla)

Every covered launch ends normally; for each row `n < N` and block `i < ND`, with `xs j` the row's initial `float32` inputs, `sigma` the host's double `scale` (or `1` without a scale) and `y_j = xs j * sigma`, `z[n, i]` holds a `float32` value; when the block is `BlockOk` (every `xs j` finite, and `|y_j| <= 2^126` without a scale, `|y_j| <= 2^20` with one), `z[n, i]` is finite and, for every bound `M` of the block's `|y_j|`, within `2^-20 * M + 2^-16` of `log sum_j e^(y_j)`; every other byte is unchanged.

The kernel is `logsumexp_fwd_kernel` of `source/ops.py` (lines 67-91); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.LogsumexpFwdV2.claim` in `Claim.lean`.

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
spec logsumexp_fwd_f32_v2
  "Every covered launch ends normally; for each row `n < N` and block `i < ND`, with `xs j` the row's initial
   `float32` inputs, `sigma` the host's double `scale` (or `1` without a scale) and `y_j = xs j * sigma`,
   `z[n, i]` holds a `float32` value; when the block is `BlockOk` (every `xs j` finite, and `|y_j| <= 2^126`
   without a scale, `|y_j| <= 2^20` with one), `z[n, i]` is finite and, for every bound `M` of the block's
   `|y_j|`, within `2^-20 * M + 2^-16` of `log sum_j e^(y_j)`; every other byte is unchanged."
title "block-wise log-sum-exp of rows, forward (fla)"
namespace Claims.LogsumexpFwdV2
source "source/ops.py" lines "67-91" kernel "logsumexp_fwd_kernel"

param N : nat           "`N`: the rows of the view `x.view(-1, x.shape[-1])` (the grid's first axis)"
param D : const         "`D`: `x.shape[-1]`, the row length (a `tl.constexpr`)"
param BD : const        "the host's `min(triton.next_power_of_2(D), 64 * 1024)` (a `tl.constexpr`)"
param hasScale : bool   "`HAS_SCALE = scale is not None`"
param scale : double    "`scale` (the Python `float`; unused when `hasScale` is false)"

tensor x : f32[N, D] in    "`x`: the input, `float32`, contiguous; `x[n, j]` is element `n * D + j`"
tensor z : f32[N, cdiv(D, BD)] out  "`z`: the output, `float32`, `[N, ND]` with `ND = triton.cdiv(D, BD)`, the blocks of a row; `z[n, i]` is element `n * ND + i`"

launch logsumexp_fwd_kernel(x, z, scale, none, D, BD, hasScale, 0)
  grid (N, cdiv(D, BD))
  blocks [[BD]]
  python (x, z, if hasScale then scale else None, None, D, BD, hasScale, False)

translate style other_conv = "fold"

omit x_fits "the mutation: `x` need not hold the `N * D` elements the launch reads"

require d_pos : 0 < D     "`D >= 1`: a tensor's last dimension (the host's `cdiv(D, BD)` divides by `BD = 0` at `D = 0`)"
require d_lt : D < 2^31   "the constexpr `D` is an `int32`-range constant"
require bd_pow2 : pow2(BD)  "`BD` is a power of two (Triton requires it of `tl.arange`)"
require bd_le : BD <= 2^16  "the host's `min(..., 64 * 1024)`; the tolerances use it"
require scale_ok : hasScale -> |scale| <= 2^126
  "with a scale: a finite double of magnitude at most `2^126` (its `float32` is finite; real logit scales are near `1`)"

let sig : real := if hasScale then scale else 1
  "the factor applied to the inputs: the host's double `scale`, or `1` without a scale"
let yMax : real := if hasScale then 2^20 else 2^126
  "the bound on the block's `|y_j|` the accuracy needs: `2^126` without a scale, `2^20` with one"

def lo(i : nat) : nat := i * BD                  "the first column of block `i`"
def hi(i : nat) : nat := min(D, (i + 1) * BD)    "one past the last column of block `i`"
def BlockOk(n : nat, i : nat) : prop :=
  forall j in lo(i)..hi(i): finite(x[n, j]) and |x[n, j] * sig| <= yMax
  "block `i` of row `n`: its inputs are finite and each `|x * sigma|` is at most `yMax`"
def lse(n : nat, i : nat) : real := log(sum(j in lo(i)..hi(i): exp(x[n, j] * sig)))
  "the exact log-sum-exp of block `i` of row `n`: `log sum_j e^(x_j * sigma)`"

let tolM : real := 2^-20  "the tolerance per unit of the block's largest `|y_j|`"
let tol0 : real := 2^-16  "the absolute tolerance"

ensure lse_ok : forall n < N, i < cdiv(D, BD):
    BlockOk(n, i) ->
      finite(z[n, i]) and
      forall M in real: (forall j in lo(i)..hi(i): |x[n, j] * sig| <= M) ->
        |z[n, i] - lse(n, i)| <= tolM * M + tol0
  "a finite value within `tolM * M + tol0` of the exact log-sum-exp, for every bound `M` of the block's `|y_j|`"

instance setup_1x1_noscale { N = 1, D = 1, BD = 1, hasScale = false, scale = 0 }
instance setup_2x1025_noscale { N = 2, D = 1025, BD = 2048, hasScale = false, scale = 0 }
instance setup_2x1025_scale1 { N = 2, D = 1025, BD = 2048, hasScale = true, scale = 1 }
instance setup_2x1025_scale0 { N = 2, D = 1025, BD = 2048, hasScale = true, scale = 0 }
instance setup_63x50257_noscale { N = 63, D = 50257, BD = 65536, hasScale = false, scale = 0 }
instance setup_64x65536_scale0p5 { N = 64, D = 65536, BD = 65536, hasScale = true, scale = 0.5 }
instance setup_32x128256_noscale { N = 32, D = 128256, BD = 65536, hasScale = false, scale = 0 }
instance setup_16x151936_scale1 { N = 16, D = 151936, BD = 65536, hasScale = true, scale = 1 }
instance setup_8x262144_scale30 { N = 8, D = 262144, BD = 65536, hasScale = true, scale = 30 }
instance setup_2048x32000_scale1 { N = 2048, D = 32000, BD = 32768, hasScale = true, scale = 1 }
instance setup_1024x128256_noscale { N = 1024, D = 128256, BD = 65536, hasScale = false, scale = 0 }
instance setup_512x151936_scale1 { N = 512, D = 151936, BD = 65536, hasScale = true, scale = 1 }
instance setup_256x262144_noscale { N = 256, D = 262144, BD = 65536, hasScale = false, scale = 0 }
```
