# `dequant_group_fp8_bf16`: per-token-group fp8 dequantization, SGLang DP gather

Every covered launch ends normally; every element `out[r, c]` whose `q[r, c]` is not NaN holds, up to NaN payload, the `bfloat16` rounding (to nearest even) of the IEEE `float32` product of `q[r, c]` (converted exactly to `float32`) and its group's scale `s[r, c // 128]`; every byte outside `out` is unchanged.

The kernel is `_dequant_per_token_group_fp8_kernel` of `source/dp_attention_fp8.py` (lines 54-73); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.DequantGroupFp8.claim` in `Claim.lean`.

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
spec dequant_group_fp8_bf16
  "Every covered launch ends normally; every element `out[r, c]` whose `q[r, c]` is not NaN holds, up to NaN
   payload, the `bfloat16` rounding (to nearest even) of the IEEE `float32` product of `q[r, c]` (converted exactly
   to `float32`) and its group's scale `s[r, c // 128]`; every byte outside `out` is unchanged."
title "per-token-group fp8 dequantization, SGLang DP gather"
namespace Claims.DequantGroupFp8
source "source/dp_attention_fp8.py" lines "54-73"

param rows : nat  "`rows`: the rows of the global buffer (`global_tokens.shape[0]`), the grid"
param HIDDEN : const {2048, 2560, 3072, 3584, 4096, 5120, 6144, 7168, 8192}
  "`HIDDEN`: the hidden size (`global_tokens.shape[-1]`): one of the listed sizes, those of the MoE models SGLang
   serves with DP attention (the translator unrolls `tl.static_range(0, HIDDEN, BLOCK)` only at a known `HIDDEN`)"
param NGROUPS : const  "`NGROUPS`: the host passes `hidden // 128`"

tensor q : f8e4nv[rows, HIDDEN] in  "`q_ptr`: the gathered fp8 payload (`float8_e4m3fn`), contiguous"
tensor s : f32[rows, NGROUPS] in  "`s_ptr`: the gathered scales, one per row and group of `128` columns, contiguous"
tensor out : bf16[rows, HIDDEN] out  "`out_ptr`: the global buffer `global_tokens`, contiguous"

launch _dequant_per_token_group_fp8_kernel(q, s, out, HIDDEN, NGROUPS, 128, 2048)
  grid (rows) blocks [[2048]]

translate ttir NGROUPS = 56

require groups : NGROUPS * 128 == HIDDEN
  "`NGROUPS = hidden // 128`; the host takes this path only when `128` divides `hidden`"
require rows_ctx : rows <= 2^22
  "`rows`, the tokens of a batch gathered over the DP ranks: at most `2^22`"

ensure deq : forall r < rows, c < HIDDEN: finite(q[r, c]) ->
    out[r, c] == cvt(bf16, fmul(cvt(f32, q[r, c]), s[r, c // 128]))
  "the `bfloat16` rounding of the IEEE `float32` product, up to NaN payload, whatever the scale (a NaN, an infinity,
   a product beyond `bfloat16`'s range or below its smallest subnormal included). `float8e4nv` has no infinity; its
   NaN converts to `float32` as the platform's lowering does, on which the model of `.to(tl.float32)` out of fp8
   states nothing, so the clause covers the elements whose `q` is not NaN"

gen q := "np.where(rng.random(shape) < 0.02, np.nan, rng.standard_normal(shape) * 2.0 ** rng.integers(-12, 9, shape))"
  "values across `float8e4nv`'s range (subnormals, values that round to `0`, the largest finite values; values
   beyond `448` convert to NaN) and NaN"
gen s := "np.where(rng.random(shape) < 0.9, 10.0 ** rng.uniform(-8, 3, shape), rng.choice(np.array([0.0, -0.0, -1.5, np.inf, -np.inf, np.nan, 3.0e38, 1.0e-30, 1.0e-40, 2.0 ** -149]), shape))"
  "positive scales as the quantizer makes them (`amax / 448`), and special values: zeros, a negative scale,
   infinities, NaN, a product beyond `bfloat16`'s range, below its subnormals, and `float32` subnormal scales"

instance setup_dsv3_r1 { rows = 1, HIDDEN = 7168, NGROUPS = 56 }
  "DeepSeek-V3 / R1, Kimi-K2 (`hidden = 7168`), one gathered token"
instance setup_dsv3_r300 { rows = 300, HIDDEN = 7168, NGROUPS = 56 }
  "`hidden = 7168` (four blocks of `2048`, the last one masked), `300` gathered tokens"
instance setup_dsv3_r4096 { rows = 4096, HIDDEN = 7168, NGROUPS = 56 }
  "`hidden = 7168`, a prefill batch of `4096` gathered tokens"
instance setup_empty { rows = 0, HIDDEN = 7168, NGROUPS = 56 }
  "no gathered token: the empty grid"
instance setup_h2048 { rows = 64, HIDDEN = 2048, NGROUPS = 16 }
  "Qwen3-30B-A3B, DeepSeek-V2-Lite (`hidden = 2048`): one block, no tail"
instance setup_h2560 { rows = 33, HIDDEN = 2560, NGROUPS = 20 }
  "`hidden = 2560` (ERNIE-4.5-21B-A3B): a masked tail of `512`"
instance setup_h3072 { rows = 100, HIDDEN = 3072, NGROUPS = 24 }
  "`hidden = 3072` (MiniMax-M2)"
instance setup_h3584 { rows = 17, HIDDEN = 3584, NGROUPS = 28 }
  "`hidden = 3584` (Qwen2-57B-A14B)"
instance setup_h4096 { rows = 512, HIDDEN = 4096, NGROUPS = 32 }
  "`hidden = 4096` (Qwen3-235B-A22B, GLM-4.5-Air, Mixtral-8x7B)"
instance setup_h5120 { rows = 129, HIDDEN = 5120, NGROUPS = 40 }
  "`hidden = 5120` (DeepSeek-V2, GLM-4.5, Llama-4)"
instance setup_h6144 { rows = 7, HIDDEN = 6144, NGROUPS = 48 }
  "`hidden = 6144` (Qwen3-Coder-480B, Mixtral-8x22B, Grok-1)"
instance setup_h8192 { rows = 1000, HIDDEN = 8192, NGROUPS = 64 }
  "`hidden = 8192` (ERNIE-4.5-300B, Grok-2)"
```
