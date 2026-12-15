# `merge_attn_states_bf16`: merging attention states, vLLM

Every covered launch ends normally; for each merged token `t < ptwc` and head `h`, with `p`, `s` the two initial lse values (`+inf` read as `-inf`, an empty side): if both are empty, the merged lse (when passed) is exactly `-inf` and every output element exactly `+0`; otherwise the merged lse is finite and within `2^-16 (1 + |refLse|)` of `refLse = log(e^p + e^s)`, and each output element is finite and within `2^-8 |refOut| + 2^-13 max(|pv|, |sv|) + 2^-133` of the exact merge; for a copied token, the suffix's lse (when passed) and output row bit for bit; every other byte is unchanged.

The kernel is `merge_attn_states_kernel` of `source/merge_attn_states.py` (lines 65-216); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.MergeAttnStates.claim` in `Claim.lean`.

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
spec merge_attn_states_bf16
  "Every covered launch ends normally; for each merged token `t < ptwc` and head `h`, with `p`, `s` the two initial
   lse values (`+inf` read as `-inf`, an empty side): if both are empty, the merged lse (when passed) is exactly
   `-inf` and every output element exactly `+0`; otherwise the merged lse is finite and within
   `2^-16 (1 + |refLse|)` of `refLse = log(e^p + e^s)`, and each output element is finite and within
   `2^-8 |refOut| + 2^-13 max(|pv|, |sv|) + 2^-133` of the exact merge; for a copied token, the suffix's lse (when
   passed) and output row bit for bit; every other byte is unchanged."
title "merging attention states, vLLM"
namespace Claims.MergeAttnStates
source "source/merge_attn_states.py" lines "65-216" kernel "merge_attn_states_kernel"

param outLse : bool    "`return_lse`: the host allocates `output_lse` and passes it (`OUTPUT_LSE = True`), or passes `None`"
param T : nat          "`num_tokens` (`output.shape[0]`): the grid's `x`"
param H : nat          "`num_query_heads` (`output.shape[1]`): the grid's `y`"
param head_size : const    "`head_size` (`output.shape[2]`), the constexpr `HEAD_SIZE`"
param padded : const       "`triton.next_power_of_2(head_size)`, the constexpr `PADDED_HEAD_SIZE`"
param ptwc : int32     "`prefill_tokens_with_context`, after the host's `None -> num_tokens`"
param phs : int32      "`prefix_output.stride(1)` (also `suffix_output`'s: the kernel takes one head stride)"
param ohs : int32      "`output.stride(1)`"
param plhs, plts : int32  "`prefix_lse.stride(0)` (head), `prefix_lse.stride(1)` (token)"
param slhs, slts : int32  "`suffix_lse.stride(0)`, `suffix_lse.stride(1)`"
param olhs, olts : int32  "`output_lse.stride(0)`, `output_lse.stride(1)` (the host passes `0`, `0` without `output_lse`)"

tensor output : bf16[T, H, head_size] strides [H * ohs, ohs, 1] out  "`output`: `[num_tokens, num_heads, head_size]`"
tensor output_lse : f32[H, T] strides [olhs, olts] out when outLse  "`output_lse`: `[num_heads, num_tokens]`"
tensor prefix_output : bf16[ptwc, H, head_size] strides [H * phs, phs, 1] in
  "`prefix_output`: only the merged tokens `t < ptwc` are read"
tensor prefix_lse : f32[H, ptwc] strides [plhs, plts] in  "`prefix_lse`: `[num_heads, num_tokens]`, the merged tokens' columns"
tensor suffix_output : bf16[T, H, head_size] strides [H * phs, phs, 1] in  "`suffix_output`"
tensor suffix_lse : f32[H, T] strides [slhs, slts] in  "`suffix_lse`"

launch merge_attn_states_kernel(output, if outLse then some(output_lse) else none, prefix_output, prefix_lse,
    suffix_output, suffix_lse, phs, ohs, plhs, plts, slhs, slts, olhs, olts, none, ptwc, head_size, padded, outLse)
  grid (T, H)
  blocks [[padded]]
  python (output, if outLse then output_lse else None, prefix_output, prefix_lse, suffix_output, suffix_lse, phs, ohs,
    plhs, plts, slhs, slts, olhs, olts, None, ptwc, head_size, padded, outLse, False, FP8_MIN = 0, FP8_MAX = 448)
  num_warps = 4  num_stages = 3

translate style other_conv = "fold"

require padded_pow2 : pow2(padded)   "`PADDED_HEAD_SIZE` is a power of two (Triton requires it of `tl.arange`)"
require padded_le : padded <= 2^20   "Triton's largest block"
require head_le : head_size <= padded  "the host's `next_power_of_2`"
require ptwc_le : ptwc <= T          "`prefill_tokens_with_context` in `[0, num_tokens]` (`None` is `num_tokens`)"
require T_ctx : T <= 2^22            "`num_tokens`, the tokens of the batch, is a context length"
require out_i32 : (T - 1) * H * ohs < 2^31 and (H - 1) * ohs < 2^31
  "the kernel's `int32` products `token_idx * num_heads * output_head_stride`, `head_idx * output_head_stride` do not wrap"
require in_i32 : (T - 1) * H * phs < 2^31 and (H - 1) * phs < 2^31
  "the `int32` products `token_idx * num_heads * prefix_head_stride`, `head_idx * prefix_head_stride` do not wrap"
require lse_i32 : (0 < ptwc -> (H - 1) * plhs < 2^31 and (ptwc - 1) * plts < 2^31) and
    (H - 1) * slhs < 2^31 and (T - 1) * slts < 2^31 and (H - 1) * olhs < 2^31 and (T - 1) * olts < 2^31
  "the `int32` products `head_idx * lse_head_stride`, `token_idx * lse_token_stride` do not wrap (the prefix's only for the merged tokens)"

def pEmpty(t : nat, h : nat) : prop := prefix_lse[h, t] == -inf or prefix_lse[h, t] == inf
  "the prefix side of `(t, h)` is empty (`+inf`, read as `-inf` by the kernel, or `-inf`)"
def sEmpty(t : nat, h : nat) : prop := suffix_lse[h, t] == -inf or suffix_lse[h, t] == inf
  "the suffix side of `(t, h)` is empty"
def bothEmpty(t : nat, h : nat) : prop := pEmpty(t, h) and sEmpty(t, h)  "both sides of `(t, h)` are empty"
def refMax(t : nat, h : nat) : real :=
  if pEmpty(t, h) then suffix_lse[h, t] else if sEmpty(t, h) then prefix_lse[h, t] else max(prefix_lse[h, t] + 0, suffix_lse[h, t] + 0)
  "the larger of the two lse values; an empty side does not count (only used when not both sides are empty)"
def pSide(t : nat, h : nat) : real := if pEmpty(t, h) then 0 else exp(prefix_lse[h, t] - refMax(t, h))
  "the prefix side's weight `e^(p - m)`, `0` for an empty side"
def sSide(t : nat, h : nat) : real := if sEmpty(t, h) then 0 else exp(suffix_lse[h, t] - refMax(t, h))
  "the suffix side's weight `e^(s - m)`, `0` for an empty side"
def refSum(t : nat, h : nat) : real := pSide(t, h) + sSide(t, h)  "the exact normaliser `e^(p - m) + e^(s - m)`"
def refLse(t : nat, h : nat) : real := log(refSum(t, h)) + refMax(t, h)  "the exact merged lse, `log(e^p + e^s)`"
def refOut(t : nat, h : nat, j : nat) : real :=
  (prefix_output[t, h, j] * pSide(t, h) + suffix_output[t, h, j] * sSide(t, h)) / refSum(t, h)
  "the exact merged output element `(pv e^(p - m) + sv e^(s - m)) / (e^(p - m) + e^(s - m))`"

let lseTol : real := 2^-16     "the lse tolerance, relative to `1 + |lse|`"
let bf16Round : real := 2^-8   "one rounding to `bfloat16`, relative to the output"
let outTol : real := 2^-13     "the output tolerance relative to the larger input magnitude"
let absTol : real := 2^-133    "the output's absolute floor, the smallest `bfloat16` subnormal"

assume lse_ok : forall t < ptwc, h < H:
    not isnan(prefix_lse[h, t]) and not isnan(suffix_lse[h, t]) and
    (not bothEmpty(t, h) -> forall j < head_size:
       finite(prefix_output[t, h, j]) and finite(suffix_output[t, h, j]))
  "for each merged `(t, h)` the two lse values are not NaN, and, unless both sides are empty, the two `bfloat16` output rows are finite"

ensure merge : forall t < ptwc, h < H:
    (outLse ->
       (bothEmpty(t, h) -> output_lse[h, t] == -inf) and
       (not bothEmpty(t, h) -> finite(output_lse[h, t]) and
          |output_lse[h, t] - refLse(t, h)| <= lseTol * (1 + |refLse(t, h)|))) and
    forall j < head_size:
      (bothEmpty(t, h) -> output[t, h, j] == lit(bf16, 0)) and
      (not bothEmpty(t, h) -> finite(output[t, h, j]) and
         |output[t, h, j] - refOut(t, h, j)| <=
           bf16Round * |refOut(t, h, j)| + outTol * max(|prefix_output[t, h, j]|, |suffix_output[t, h, j]|) + absTol)
  "a merged token: exactly `-inf` / `+0` when both sides are empty, else finite and within tolerance of the exact merge"
ensure copy : forall t in ptwc..T, h < H:
    (outLse -> identical(output_lse[h, t], suffix_lse[h, t])) and
    forall j < head_size: identical(output[t, h, j], suffix_output[t, h, j])
  "a copied token (`t >= ptwc`): the suffix's lse (when passed) and output row, bit for bit"

instance setup_t1 { outLse = true, T = 1, H = 8, head_size = 128, padded = 128, ptwc = 1,
    phs = 128, ohs = 128, plhs = 1, plts = 1, slhs = 1, slts = 1, olhs = 1, olts = 1 }
instance setup_t6 { outLse = true, T = 6, H = 8, head_size = 128, padded = 128, ptwc = 6,
    phs = 128, ohs = 128, plhs = 6, plts = 1, slhs = 6, slts = 1, olhs = 6, olts = 1 }
instance setup_t256 { outLse = true, T = 256, H = 4, head_size = 32, padded = 32, ptwc = 256,
    phs = 32, ohs = 32, plhs = 256, plts = 1, slhs = 256, slts = 1, olhs = 256, olts = 1 }
instance setup_t613 { outLse = true, T = 613, H = 16, head_size = 48, padded = 64, ptwc = 128,
    phs = 48, ohs = 48, plhs = 613, plts = 1, slhs = 613, slts = 1, olhs = 613, olts = 1 }
instance setup_t512 { outLse = true, T = 512, H = 32, head_size = 96, padded = 128, ptwc = 128,
    phs = 96, ohs = 96, plhs = 1, plts = 32, slhs = 1, slts = 32, olhs = 512, olts = 1 }
instance setup_t1024 { outLse = true, T = 1024, H = 48, head_size = 128, padded = 128, ptwc = 1024,
    phs = 192, ohs = 128, plhs = 1, plts = 48, slhs = 1, slts = 48, olhs = 1024, olts = 1 }
instance setup_t1536 { outLse = true, T = 1536, H = 64, head_size = 256, padded = 256, ptwc = 1,
    phs = 256, ohs = 256, plhs = 1536, plts = 1, slhs = 1536, slts = 1, olhs = 1536, olts = 1 }
instance setup_t4096 { outLse = true, T = 4096, H = 32, head_size = 128, padded = 128, ptwc = 128,
    phs = 128, ohs = 128, plhs = 4096, plts = 1, slhs = 4096, slts = 1, olhs = 4096, olts = 1 }
instance setup_t300 { outLse = true, T = 300, H = 8, head_size = 64, padded = 64, ptwc = 0,
    phs = 72, ohs = 64, plhs = 1, plts = 8, slhs = 1, slts = 8, olhs = 300, olts = 1 }
instance setup_largest { outLse = true, T = 4096, H = 64, head_size = 256, padded = 256, ptwc = 128,
    phs = 256, ohs = 256, plhs = 4096, plts = 1, slhs = 4096, slts = 1, olhs = 4096, olts = 1 }
instance setup_nolse_t613 { outLse = false, T = 613, H = 16, head_size = 48, padded = 64, ptwc = 128,
    phs = 48, ohs = 48, plhs = 613, plts = 1, slhs = 613, slts = 1, olhs = 0, olts = 0 }
instance setup_nolse_t1024 { outLse = false, T = 1024, H = 48, head_size = 128, padded = 128, ptwc = 1024,
    phs = 192, ohs = 128, plhs = 1, plts = 48, slhs = 1, slts = 48, olhs = 0, olts = 0 }
instance setup_nolse_t300 { outLse = false, T = 300, H = 8, head_size = 64, padded = 64, ptwc = 0,
    phs = 72, ohs = 64, plhs = 1, plts = 8, slhs = 1, slts = 8, olhs = 0, olts = 0 }
instance setup_nolse_largest { outLse = false, T = 4096, H = 64, head_size = 256, padded = 256, ptwc = 128,
    phs = 256, ohs = 256, plhs = 4096, plts = 1, slhs = 4096, slts = 1, olhs = 0, olts = 0 }

witness setup_nolse_t300
```
