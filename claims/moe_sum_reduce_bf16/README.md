# `moe_sum_reduce_bf16`: MoE sum-reduce, the top-k combine (bfloat16), SGLang

Every covered launch ends normally; each output element whose inputs and scale are in range is a finite `bfloat16` within `tol` of `sigma` times the exact sum of its `topk_num` input rows; every other byte is unchanged.

The kernel is `_moe_sum_reduce_kernel` of `source/moe_sum_reduce.py` (lines 50-104); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.MoeSumReduce.claim` in `Claim.lean`.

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
spec moe_sum_reduce_bf16
  "Every covered launch ends normally; each output element whose inputs and scale are in range is a
   finite `bfloat16` within `tol` of `sigma` times the exact sum of its `topk_num` input rows; every
   other byte is unchanged."
title "MoE sum-reduce, the top-k combine (bfloat16), SGLang"
namespace Claims.MoeSumReduce
source "source/moe_sum_reduce.py" lines "50-104" kernel "_moe_sum_reduce_kernel"

param T, K, D : int32  "`token_num`, `topk_num`, `hidden_dim` (`input.shape`)"
param BLOCK_M, BLOCK_DIM : const  "the host passes `1` and `2048`"
param routed_scaling_factor : double  "the Python float the host passes (a compile-time value)"

tensor input : bf16[T, K, D] in
tensor output : bf16[T, D] out

launch moe_sum_reduce_kernel(input, int32(K * D), int32(D), int32(1), output, int32(D), int32(1), T, K, D,
    routed_scaling_factor,
    BLOCK_M, BLOCK_DIM, 1, 0)
  grid (cdiv(T, BLOCK_M), cdiv(D, BLOCK_DIM))
  blocks [[BLOCK_M], [BLOCK_DIM], [BLOCK_M, 1], [1, BLOCK_DIM], [BLOCK_M, BLOCK_DIM]]
  python (input, K * D, D, 1, output, D, 1, T, K, D, routed_scaling_factor, BLOCK_M, BLOCK_DIM, NUM_STAGE = 1,
    USE_GDC = False)
  num_stages = 3  num_warps = 16

require T_pos : 0 < T and 0 < K and 0 < D  "at least one token, expert row and column"
require K_le : K <= 2^20  "keeps `(1+2^-24)^K` below `2` (real use: at most 9)"
require D_dim : D <= 2^17  "`hidden_dim` is a model dimension"
require T_ctx : T <= 2^22  "`token_num` is a context length"
require stride_lt : K * D < 2^31  "`input.stride(0) = topk_num * hidden_dim` is passed as an `int32`"

def S(t : nat, j : nat) : real := sum(k < K: input[t, k, j])
  "the exact sum over the token's expert rows"
def A(t : nat, j : nat) : real := sum(k < K: |input[t, k, j]|)
  "the sum of their magnitudes"
def tol(t : nat, j : nat) : real :=
  2^-8 * |routed_scaling_factor * S(t, j)| +
    K * 2^-22 * ((|routed_scaling_factor| + 2^-126) * (A(t, j) + 2^-126)) + 2^-133
  "one `bfloat16` rounding of the result, plus `K 2^-22` of the magnitudes floored at `2^-126`"

ensure out : forall t < T, j < D:
    ((forall k < K: finite(input[t, k, j])) and A(t, j) <= 2^126 and
      |f32(routed_scaling_factor)| * A(t, j) <= 2^126) ->
      finite(output[t, j]) and |output[t, j] - routed_scaling_factor * S(t, j)| <= tol(t, j)
  "each in-range output: finite and within `tol` of `sigma * sum`"

instance setup_1_8_7168 { T = 1, K = 8, D = 7168, BLOCK_M = 1, BLOCK_DIM = 2048, routed_scaling_factor = 2.5 }
instance setup_7_9_4096 { T = 7, K = 9, D = 4096, BLOCK_M = 1, BLOCK_DIM = 2048, routed_scaling_factor = 0.3 }
instance setup_32_8_2048 { T = 32, K = 8, D = 2048, BLOCK_M = 1, BLOCK_DIM = 2048, routed_scaling_factor = 1.0 }
instance setup_33_6_5120 { T = 33, K = 6, D = 5120, BLOCK_M = 1, BLOCK_DIM = 2048, routed_scaling_factor = 1.0 }
instance setup_17_8_2880 { T = 17, K = 8, D = 2880, BLOCK_M = 1, BLOCK_DIM = 2048, routed_scaling_factor = 1.0 }
instance setup_1_1_1 { T = 1, K = 1, D = 1, BLOCK_M = 1, BLOCK_DIM = 2048, routed_scaling_factor = 1.0 }
instance setup_300_3_100 { T = 300, K = 3, D = 100, BLOCK_M = 1, BLOCK_DIM = 2048, routed_scaling_factor = 2.5 }
instance setup_1024_9_4096 { T = 1024, K = 9, D = 4096, BLOCK_M = 1, BLOCK_DIM = 2048, routed_scaling_factor = 0.3 }
instance setup_8192_8_7168 { T = 8192, K = 8, D = 7168, BLOCK_M = 1, BLOCK_DIM = 2048, routed_scaling_factor = 2.5 }
instance setup_65536_9_7168 { T = 65536, K = 9, D = 7168, BLOCK_M = 1, BLOCK_DIM = 2048, routed_scaling_factor = 2.5 }
```
