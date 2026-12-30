# `sigmoid_gate_mul_bf16`: sigmoid-gated row scaling (sigmoid_gate_mul_broadcast), SGLang (Qwen MoE shared expert)

Every covered launch ends normally; for every row `i < N` and column `j < D`, with `g = gate[i]` and `v = x[i, j]` (finite `bfloat16`s), `out[i, j]` is a finite `bfloat16`, a zero when `g <= -89` (where `tl.exp(-g)` overflows), and otherwise within `(2^-8 + 2^-14) * |yRef| + 2^-133` of `yRef = v / (1 + e^-g)`; every other byte is unchanged.

The kernel is `_sigmoid_gate_mul_broadcast_kernel` of `source/elementwise.py` (lines 41-61); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.SigmoidGateMul.claim` in `Claim.lean`.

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
spec sigmoid_gate_mul_bf16
  "Every covered launch ends normally; for every row `i < N` and column `j < D`, with `g = gate[i]` and
   `v = x[i, j]` (finite `bfloat16`s), `out[i, j]` is a finite `bfloat16`, a zero when `g <= -89` (where
   `tl.exp(-g)` overflows), and otherwise within `(2^-8 + 2^-14) * |yRef| + 2^-133` of
   `yRef = v / (1 + e^-g)`; every other byte is unchanged."
title "sigmoid-gated row scaling (sigmoid_gate_mul_broadcast), SGLang (Qwen MoE shared expert)"
namespace Claims.SigmoidGateMul
source "source/elementwise.py" lines "41-61" kernel "_sigmoid_gate_mul_broadcast_kernel"

param N : nat     "`bs = x.shape[0]`, the rows (tokens): the grid"
param D : const   "`hidden_dim = x.shape[1]`, a `tl.constexpr`: the row length"
param B : const   "`BLOCK_SIZE`: the host passes `triton.next_power_of_2(hidden_dim)`"

tensor out : bf16[N, D] out  "`out = torch.empty_like(x)`: row `i` is elements `i*D ... i*D + D - 1`"
tensor gate : bf16[N] in     "`gate`, `[N, 1]` contiguous: row `i`'s gate is element `i`"
tensor x : bf16[N, D] in     "`x`, contiguous: row `i` is elements `i*D ... i*D + D - 1`"

launch _sigmoid_gate_mul_broadcast_kernel(out, gate, x, D, B)
  grid (N)
  blocks [[B]]
  num_warps = max(min(B // 256, 32), 4)

require d_range : 1 <= D <= 2^17  "`1 <= D <= 2^17` (a model dimension, the model's `hidden_size`)"
require b_pow2 : pow2(B)  "`BLOCK_SIZE` is a power of two"
require d_le_b : D <= B   "`D <= BLOCK_SIZE`"
require b_lt : B < 2 * D  "with the above, `BLOCK_SIZE = next_power_of_2(D)`"
require rows_lt : (N - 1) * D < 2^31
  "`(N - 1) * D < 2^31`, a limit of the kernel: lines 55 and 58 compute `row * hidden_dim` as an `int32` product
   (the program id times a constexpr that fits `int32`), which wraps beyond"

def sig(v : real) : real := 1 / (1 + exp(-v))  "the exact sigmoid"
def yRef(i : nat, j : nat) : real := x[i, j] * sig(gate[i])  "the exact output `x[i, j] * sigmoid(gate[i])`"
def yTol(v : real) : real := (2^-8 + 2^-14) * |v| + 2^-133
  "the tolerance of an output whose exact value is `v`: the `bfloat16` rounding (`2^-8`), the `float32` steps
   before it (`tl.exp`, the sum, the division, the product: below `2^-14`), and half the smallest `bfloat16`
   subnormal"

assume inputs : (forall i < N: finite(gate[i])) and (forall i < N, j < D: finite(x[i, j]))
  "every gate and every element of `x` is a finite `bfloat16`"

ensure out_ok : forall i < N, j < D:
    finite(out[i, j]) and
    (if gate[i] <= -89 then |out[i, j]| <= 0 else |out[i, j] - yRef(i, j)| <= yTol(yRef(i, j)))
  "a finite output, a zero where the gate is at most `-89`, within the tolerance of the exact value otherwise"

gen gate := "np.where(rng.random(shape) < 0.05, -89.0 - 64.0 * rng.random(shape), np.where(rng.random(shape) < 0.05, -88.5, rng.standard_normal(shape) * 8))"
  "gates of scale 8, some at `-88.5` (the lowest `bfloat16` above `-89`, a subnormal sigmoid) and some at or below `-89`"
gen x := "rng.standard_normal(shape) * np.exp2(rng.integers(-20, 21, shape))"
  "normal values scaled by powers of two from `2^-20` to `2^20`"

instance setup_qwen15_decode { N = 1, D = 2048, B = 2048 }  "Qwen1.5-MoE-A2.7B, one decoding token (`hidden_size = 2048`)"
instance setup_qwen15_prefill { N = 8192, D = 2048, B = 2048 }  "Qwen1.5-MoE-A2.7B / Qwen3-Next, a prefill chunk of 8192 tokens"
instance setup_qwen2_57b { N = 4096, D = 3584, B = 4096 }  "Qwen2-57B-A14B (`hidden_size = 3584`), 4096 tokens"
instance setup_qwen2_57b_decode { N = 83, D = 3584, B = 4096 }  "Qwen2-57B-A14B, a batch of 83 decoding tokens"
instance setup_test_1x4096 { N = 1, D = 4096, B = 4096 }  "SGLang's test, `(1, 4096)`"
instance setup_test_8x4096 { N = 8, D = 4096, B = 4096 }  "SGLang's test, `(8, 4096)`"
instance setup_test_32x8192 { N = 32, D = 8192, B = 8192 }  "SGLang's test, `(32, 8192)`"
instance setup_test_1x128 { N = 1, D = 128, B = 128 }  "SGLang's test, `(1, 128)`"
instance setup_test_16x16384 { N = 16, D = 16384, B = 16384 }  "SGLang's test, `(16, 16384)`"
instance setup_masked { N = 5, D = 100, B = 128 }  "`D = 100` (one masked block)"
instance setup_one { N = 1, D = 1, B = 1 }  "one row of one element"
instance setup_limit { N = 1048576, D = 2048, B = 2048 } notest
  "`2^20` tokens: the largest `N` the claim covers at `D = 2048` (`(N - 1) * D = 2^31 - 2048`)"

witness setup_one
```
