# `swiglustep_and_mul_bf16`: clamped SwiGLU and multiply (swiglustep_and_mul), vLLM (Step-3.5)

Every covered launch ends normally; for every row `t < b` and column `j < d`, with `g = input[t, j]` and `u = input[t, d + j]` (finite `bfloat16`s) and `L` the host's `limit` (`7.0`, or `16`), `output[t, j]` is a finite `bfloat16`, a zero when `g <= -89` (where `tl.exp(-g)` overflows), and otherwise within `(2^-8 + 2^-12) * |yRef| + 2^-133` of `yRef = min(g / (1 + e^-g), L) * min(max(u, -L), L)`; every other byte is unchanged.

The kernel is `_swiglustep_and_mul_kernel` of `source/activation.py` (lines 49-75); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.SwiglustepAndMul.claim` in `Claim.lean`.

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
spec swiglustep_and_mul_bf16
  "Every covered launch ends normally; for every row `t < b` and column `j < d`, with `g = input[t, j]` and
   `u = input[t, d + j]` (finite `bfloat16`s) and `L` the host's `limit` (`7.0`, or `16`), `output[t, j]` is a
   finite `bfloat16`, a zero when `g <= -89` (where `tl.exp(-g)` overflows), and otherwise within
   `(2^-8 + 2^-12) * |yRef| + 2^-133` of `yRef = min(g / (1 + e^-g), L) * min(max(u, -L), L)`; every other byte
   is unchanged."
title "clamped SwiGLU and multiply (swiglustep_and_mul), vLLM (Step-3.5)"
namespace Claims.SwiglustepAndMul
source "source/activation.py" lines "49-75" kernel "_swiglustep_and_mul_kernel"

param b : nat        "`b = input.shape[0]`, the rows (tokens, or tokens times `top_k` in a MoE layer): the grid's x"
param d : const      "`d = input.shape[1] // 2`, a `tl.constexpr`: the row's `gate` (and `up`) length"
param so : int32     "`output.stride(0)`, the row stride of `output` in elements"
param sx : int32     "`input.stride(0)`, the row stride of `input` in elements"
param big : bool
  "the host's `limit` is the Python `int` `16` (a shared expert's `swiglu_limits_shared` entry); otherwise the
   Python `float` `7.0` (the default, and the routed experts' `swiglu_limits` entry)"

tensor x : bf16[b, 2 * d] strides [sx, 1] in
  "`input`: row `t`'s `gate` is elements `t*sx ... t*sx + d - 1`, its `up` the next `d`"
tensor o : bf16[b, d] strides [so, 1] out  "`output`: row `t` is elements `t*so ... t*so + d - 1`"

launch _swiglustep_and_mul_kernel(o, so, x, sx, if big then 16 else 7.0, d, 1024)
  grid (b, cdiv(d, 1024))
  blocks [[1024]]

require d_range : 1 <= d <= 2^17  "`1 <= d <= 2^17` (a model dimension; Step-3.5's `d` is at most `1280`)"

let L : real := if big then 16 else 7  "the clamp `limit` as a number"

def silu(v : real) : real := v / (1 + exp(-v))  "the exact SiLU `v * sigmoid(v)`"
def yRef(t : nat, j : nat) : real := min(silu(x[t, j]), L) * min(max(x[t, d + j], -L), L)
  "the exact output: the SiLU of the gate clamped above at `L`, times the up value clamped to `[-L, L]`"
def yTol(v : real) : real := (2^-8 + 2^-12) * |v| + 2^-133
  "the tolerance of an output whose exact value is `v`: the `bfloat16` rounding (`2^-8`), the `float32` steps
   before it (`tl.exp`, the division, two products: below `2^-12`), and half the smallest `bfloat16` subnormal"

assume inputs : forall t < b, k < 2 * d: finite(x[t, k])
  "every element of `input` the kernel reads is a finite `bfloat16`"

ensure out_ok : forall t < b, j < d:
    finite(o[t, j]) and (x[t, j] <= -89 -> |o[t, j]| <= 0) and
    (-89 < x[t, j] -> |o[t, j] - yRef(t, j)| <= yTol(yRef(t, j)))
  "a finite output, a zero where the gate is at most `-89`, within the tolerance of the exact value otherwise"

gen x := "np.where(rng.random(shape) < 0.03, -95.0, rng.standard_normal(shape) * 6)"
  "normal values of scale 6 (so that both clamps act), some gates below `-89`"

instance setup_moe_tp1 { b = 8192, d = 1280, so = 1280, sx = 2560, big = false }
  "Step-3.5-Flash routed experts, `tp = 1`: 1024 tokens times `top_k = 8`, `limit = 7.0`"
instance setup_moe_tp8 { b = 8192, d = 160, so = 160, sx = 320, big = false }
  "routed experts, `tp = 8` (`d = 1280 / 8`)"
instance setup_shared_tp1 { b = 2048, d = 1280, so = 1280, sx = 2560, big = true }
  "Step-3.5-Flash's shared expert of a layer with `swiglu_limits_shared = 16`, `tp = 1`"
instance setup_shared_tp2 { b = 1, d = 640, so = 640, sx = 1280, big = true }  "a decoding step, `tp = 2`"
instance setup_shared_tp4 { b = 83, d = 320, so = 320, sx = 640, big = true }  "`tp = 4`"
instance setup_shared_tp8 { b = 4096, d = 160, so = 160, sx = 320, big = true }  "`tp = 8`"
instance setup_test_7x512 { b = 7, d = 512, so = 512, sx = 1024, big = false }  "vLLM's test, 7 tokens, `d = 512`"
instance setup_test_83x13824 { b = 83, d = 13824, so = 13824, sx = 27648, big = false }  "vLLM's test, `d = 13824`"
instance setup_test_2048x13824 { b = 2048, d = 13824, so = 13824, sx = 27648, big = false }
  "vLLM's test, 2048 tokens, `d = 13824`"
instance setup_test_5x100 { b = 5, d = 100, so = 100, sx = 200, big = true }  "the source's test, `d = 100` (one masked block)"
instance setup_strided { b = 33, d = 1500, so = 1600, sx = 4000, big = false }  "padded row strides of both tensors"
instance setup_one { b = 1, d = 1, so = 1, sx = 2, big = false }  "`d = 1`, one row (`o_stride = 1`)"

witness setup_one
```
