# `gelu_and_mul_sparse_bf16`: sparse GELU and multiply, vLLM (Gemma 3n)

Every covered launch ends normally; for every row `t < T` and column `j < d`, with `g j = gate[t, j]` and `u j = up[t, j]`, `M`, `A`, `Sd` the row's exact mean, mean magnitude and standard deviation of the gate, `m` the host's double and the exact cutoff `cRef = M + m*Sd`, `output[t, j]` is a finite `bfloat16` within `yTol j` of `geluRef(max(g j - cRef, 0)) * u j`, a zero where `g j <= cRef - cutTol`, and every other byte is unchanged.

The kernel is `_gelu_and_mul_sparse_kernel` of `source/activation.py` (lines 56-92); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.GeluAndMulSparse.claim` in `Claim.lean`.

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
spec gelu_and_mul_sparse_bf16
  "Every covered launch ends normally; for every row `t < T` and column `j < d`, with `g j = gate[t, j]` and
   `u j = up[t, j]`, `M`, `A`, `Sd` the row's exact mean, mean magnitude and standard deviation of the gate, `m` the
   host's double and the exact cutoff `cRef = M + m*Sd`, `output[t, j]` is a finite `bfloat16` within `yTol j` of
   `geluRef(max(g j - cRef, 0)) * u j`, a zero where `g j <= cRef - cutTol`, and every other byte is unchanged."
title "sparse GELU and multiply, vLLM (Gemma 3n)"
namespace Claims.GeluAndMulSparse
source "source/activation.py" lines "56-92" kernel "_gelu_and_mul_sparse_kernel"

param T : nat       "`n_rows` (`x.numel() // x.shape[-1]`): the grid"
param d : const     "`d` (`x.shape[-1] // 2`): the row's `gate` (and `up`) length"
param B : const     "`BLOCK_SIZE`: the host passes `triton.next_power_of_2(d)`"
param m : double    "`std_multiplier`: the Python `float`"

tensor x : bf16[T, 2 * d] in   "`x`: row `t`'s `gate` is elements `t*2d ... t*2d + d - 1`, its `up` the next `d`"
tensor out : bf16[T, d] out    "`output` (`torch.empty`), row `t` is elements `t*d ... t*d + d - 1`"

launch _gelu_and_mul_sparse_kernel(x, out, d, m, B)
  grid (T)
  blocks [[B]]
translate style other_conv = "fold"

require d_range : 1 <= d <= 32768  "`d ≤ 32768`: the host's `_MAX_INTERMEDIATE_SIZE`"
require b_pow2 : pow2(B)  "`BLOCK_SIZE` is a power of two"
require d_le_b : d <= B   "`d ≤ BLOCK_SIZE`"
require b_lt : B < 2 * d  "with the above, `BLOCK_SIZE = next_power_of_2(d)`"
require t_pos : 1 <= T    "at least one row (the host returns before the launch when `output` is empty)"
require m_le : |m| <= 64
  "`|m| ≤ 64` (`Normal(0, 1).icdf` of a `float32` sparsity in `(0, 1)` is within `±40`)"

def gv(t : nat, j : nat) : real := x[t, j]      "`gate[t, j]`"
def uv(t : nat, j : nat) : real := x[t, d + j]  "`up[t, j]`"
def meanRef(t : nat) : real := sum(j < d: gv(t, j)) / d  "the exact mean of row `t`'s gate"
def absMean(t : nat) : real := sum(j < d: |gv(t, j)|) / d  "the exact mean magnitude of row `t`'s gate"
def stdRef(t : nat) : real := sqrt(sum(j < d: (gv(t, j) - meanRef(t))^2) / d)
  "the exact (biased) standard deviation of row `t`'s gate (PyTorch's `std(unbiased=False)`)"
def RowOk(t : nat) : prop := 2^-18 * absMean(t) + 2^-62 <= stdRef(t)
  "row `t`'s gate is not nearly constant (on a nearly constant row the kernel's variance may be subnormal)"
def cutRef(t : nat) : real := meanRef(t) + m * stdRef(t)  "the exact cutoff `M + m*Sd`"
def cutTol(t : nat) : real :=
    2^-6 * (|meanRef(t)| + |m| * stdRef(t)) + 2^-17 * (1 + |m|) * absMean(t) + 2^-130
  "the tolerance of the kernel's cutoff (rounded to `bfloat16` at each step)"
def geluRef(v : real) : real := v / 2 * (1 + tanh(0.7978845608028654 * (v + 0.044715 * v^3)))
  "the tanh-approximate GELU with the source's constants"
def sRef(t : nat, j : nat) : real := max(gv(t, j) - cutRef(t), 0)  "the exact sparse gate"
def yRef(t : nat, j : nat) : real := geluRef(sRef(t, j)) * uv(t, j)  "the exact output"
def yTol(t : nat, j : nat) : real := 2^-5 * |yRef(t, j)| + 2 * |uv(t, j)| * cutTol(t) + 2^-132
  "the tolerance of each output element"

assume x_ok : forall t < T, k < 2 * d: finite(x[t, k]) and |x[t, k]| <= 2^32
  "every element of `x` is a finite `bfloat16` of magnitude at most `2^32`"
assume rows_ok : forall t < T: RowOk(t)  "every row's gate is not nearly constant"

ensure out_ok : forall t < T, j < d:
    |out[t, j] - yRef(t, j)| <= yTol(t, j) and (gv(t, j) <= cutRef(t) - cutTol(t) -> out[t, j] == 0)
  "`output[t, j]` is a finite `bfloat16` within `yTol` of `yRef`, and a zero where the gate is clearly below the cutoff"

instance setup_e4b_tp1_decode { T = 1, d = 16384, B = 16384, m = 1.6448535919189453 }
instance setup_e4b_tp1_prefill { T = 8192, d = 16384, B = 16384, m = 1.6448535919189453 }
instance setup_e4b_tp2_prefill { T = 8192, d = 8192, B = 8192, m = 1.6448535919189453 }
instance setup_e4b_tp4_prefill { T = 8192, d = 4096, B = 4096, m = 1.6448535919189453 }
instance setup_e4b_tp8_prefill { T = 8192, d = 2048, B = 2048, m = 1.6448535919189453 }
instance setup_e2b_tp1_decode { T = 1, d = 8192, B = 8192, m = 1.6448535919189453 }
instance setup_e2b_tp1_prefill { T = 8192, d = 8192, B = 8192, m = 1.6448535919189453 }
instance setup_e2b_tp8_prefill { T = 8192, d = 1024, B = 1024, m = 1.6448535919189453 }
instance setup_test_1x8192 { T = 1, d = 8192, B = 8192, m = 1.6448535919189453 }
instance setup_test_7x16384 { T = 7, d = 16384, B = 16384, m = 1.6448535919189453 }
instance setup_test_33x4096 { T = 33, d = 4096, B = 4096, m = 1.6448535919189453 }
instance setup_test_5x100 { T = 5, d = 100, B = 128, m = 1.6448535919189453 }
instance setup_gen_8192x16384 { T = 8192, d = 16384, B = 16384, m = 1.6448536269514722 }
instance setup_vtest_64x13824 { T = 64, d = 13824, B = 16384, m = 1.6448536269514722 }
instance setup_vtest_64x32768 { T = 64, d = 32768, B = 32768, m = 1.6448536269514722 }
instance setup_vtest_32x8192 { T = 32, d = 8192, B = 8192, m = 1.6448536269514722 }
instance setup_vtest_5x31 { T = 5, d = 31, B = 32, m = 1.6448536269514722 }
instance setup_vtest_5x128 { T = 5, d = 128, B = 128, m = 1.6448536269514722 }
instance setup_witness_1x2 { T = 1, d = 2, B = 2, m = 1.6448536269514722 }

witness setup_witness_1x2 unfold { x = [1, -1, 0, 0] }
```
