# `moe_router_bf16`: MoE router with soft cap and top-2, SGLang (Grok)

Every covered launch ends normally, and for each token `t < bs`, with `mu t e = sum over h of x[t, h]·w[e, h]` and `absS t e = sum over h of |x[t, h]·w[e, h]|` (exact, from the initial memory), there are reals `C 0 … C 7` (the capped logits the run computes), each within `capEps (absS t e)` of `30·tanh(mu t e / 30)`, such that `topk_ids[t, 0]` is the first index of the largest `C` and `topk_ids[t, 1] != topk_ids[t, 0]` the first index of the largest `C` among the other experts, and `topk_weights[t, 0]`, `topk_weights[t, 1]` are finite and within `2^-14` (relative) plus `2^-130` of the softmax of `C` at those two experts; every other byte is unchanged.

The kernel is `fused_moe_router_cudacore_kernel` of `source/moe_router.py` (lines 51-152); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.MoeRouter.claim` in `Claim.lean`.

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
spec moe_router_bf16
  "Every covered launch ends normally, and for each token `t < bs`, with `mu t e = sum over h of x[t, h]·w[e, h]` and
   `absS t e = sum over h of |x[t, h]·w[e, h]|` (exact, from the initial memory), there are reals `C 0 … C 7` (the capped
   logits the run computes), each within `capEps (absS t e)` of `30·tanh(mu t e / 30)`, such that
   `topk_ids[t, 0]` is the first index of the largest `C` and `topk_ids[t, 1] ≠ topk_ids[t, 0]` the first index of
   the largest `C` among the other experts, and `topk_weights[t, 0]`, `topk_weights[t, 1]` are finite and within
   `2^-14` (relative) plus `2^-130` of the softmax of `C` at those two experts; every other byte is unchanged."
title "MoE router with soft cap and top-2, SGLang (Grok)"
namespace Claims.MoeRouter
source "source/moe_router.py" lines "51-152" kernel "fused_moe_router_cudacore_kernel"

param bs : nat        "`bs`, the grid `(bs,)`: one program per token"
param hidden : const  "`hidden_dim` (a `tl.constexpr`)"
param BLOCK : const   "`BLOCK_SIZE` (the host passes `triton.next_power_of_2(hidden_dim)`)"

tensor x : bf16[bs, hidden] in   "`x`: `bfloat16`, `[bs, hidden_dim]`, contiguous"
tensor w : f32[8, hidden] in     "`router_weight`: `float32`, `[8, hidden_dim]`, contiguous"
tensor outw : f32[bs, 2] out     "`topk_weights`: `float32`, `[bs, 2]`, allocated by the host"
tensor outi : i32[bs, 2] out     "`topk_ids`: `int32`, `[bs, 2]`, allocated by the host"

launch fused_moe_router_cudacore_kernel(x, w, outw, outi, none, False, 8, 2, 30.0, False, hidden, BLOCK)
  grid (bs)
  blocks [[8, BLOCK], [BLOCK], [8]]
  num_warps = max(min(BLOCK // 256, 32), 4)
translate style other_conv = "fold"

require hidden_pos : 0 < hidden      "a token has a hidden state"
require hidden_le : hidden <= BLOCK  "the block covers it"
require block_pow2 : pow2(BLOCK)     "`BLOCK_SIZE` is a power of two (`tl.arange`)"
require block_le : BLOCK <= 2^13
  "`BLOCK_SIZE` is at most `8192` (the host's `next_power_of_2(hidden_dim)` for Grok's 6144 and 8192)"
require hidden_mul : hidden % 128 == 0  "`hidden_dim` is a model dimension: a multiple of 128"
require hidden_le17 : hidden <= 2^17    "`hidden_dim` is at most `2^17`"
require bs_pos : 0 < bs                 "at least one token"
require x_off : (bs - 1) * hidden < 2^31
  "the `int32` product `pid * hidden_dim` (line 80 adds it to the pointer before `offsets`, so only the product is `int32`) does not wrap"
require out_off : 2 * bs <= 2^31        "the offset `pid * 2 + 1` does not wrap"
require bs_le : bs <= 2^22              "`bs` is a number of tokens, a context length: at most `2^22`"

def mu(t : nat, ex : nat) : real := sum(h < hidden: x[t, h] * w[ex, h])
  "the exact logit of token `t` and expert `e`: `sum over h of x[t, h] · router_weight[e, h]`"
def absS(t : nat, ex : nat) : real := sum(h < hidden: |x[t, h] * w[ex, h]|)
  "`sum over h of |x[t, h] · router_weight[e, h]|`, the magnitude the reduction's error scales with"
def capRef(l : real) : real := 30 * tanh(l / 30)  "the exact soft cap of a logit: `30 · tanh(l / 30)`"
def tolL(S : real) : real :=
    ((1 + 3 * 2^-24)^clog2(BLOCK) - 1) * ((1 + 2^-24) * S + hidden * 2^-150)
    + 4 * 2^-150 * nat(BLOCK - 1) * (1 + 3 * 2^-24)^clog2(BLOCK) + 2^-24 * S + hidden * 2^-150
  "the computed logit's error: the products' roundings (`u·S + h·η`, `u = 2^-24`, `η = 2^-150`) and the fused reduction over the `BLOCK` lanes along a tree of depth at most `⌈log₂ BLOCK⌉` (`Device.SumDepth`)"
def capTol(m : real, S : real) : real := (1 + 2^-21) * tolL(S) + 2^-21 * |m| + 2^-14
  "the fine bound of a computed capped logit's error against `capRef` of the exact logit (used by the range assumption): the logit's error and the scaling's carried through the soft cap, plus the cap formula's own error"
def capEps(S : real) : real := 2^-18 * S + 2^-14
  "the tolerance of a capped logit: `2^-18` relative to `absS`, plus `2^-14` (the cap formula's own error); at least `capTol` up to terms below `2^-130`"
def softRef(C : nat -> real, top1 : nat, j : nat) : real := exp(C(j) - C(top1)) / sum(k < 8: exp(C(k) - C(top1)))
  "the exact softmax over `C`, at expert `j`, normalised at `top1`"

assume x_fin : forall t < bs, h < hidden: finite(x[t, h])  "every input element is finite"
assume w_fin : forall ex < 8, h < hidden: finite(w[ex, h])   "every gate weight is finite"
assume range : forall t < bs, ex < 8:
    absS(t, ex) <= 2^120 and mu(t, ex) + capTol(mu(t, ex), absS(t, ex)) <= 1320
  "limits of the kernel's `float32` arithmetic: every expert's `sum over h of |x·w| ≤ 2^120` (the sum stays finite) and its logit, with its tolerance, is at most `1320 = 44·30` (above about `1331` the soft cap's `exp(2·l/30)` overflows and the kernel's `inf/inf` is a NaN)"

ensure token : forall t < bs: exists C : nat -> real:
    (forall ex < 8: |C(ex) - capRef(mu(t, ex))| <= capEps(absS(t, ex))) and
    exists top1 < 8: exists top2 < 8:
      (forall ex < 8: C(ex) <= C(top1)) and (forall ex < top1: C(ex) < C(top1)) and
      top2 != top1 and (forall ex < 8: ex != top1 -> C(ex) <= C(top2)) and
      (forall ex < top2: ex != top1 -> C(ex) < C(top2)) and
      outi[t, 0] == top1 and outi[t, 1] == top2 and
      finite(outw[t, 0]) and finite(outw[t, 1]) and
      |outw[t, 0] - softRef(C, top1, top1)| <= 2^-14 * softRef(C, top1, top1) + 2^-130 and
      |outw[t, 1] - softRef(C, top1, top2)| <= 2^-14 * softRef(C, top1, top2) + 2^-130
  "there are reals `C e`, one per expert (the capped logits the run computes), each within `capEps` of the exact capped logit, such that `topk_ids[t, 0] = top1` is the first index of the largest `C` (`tie_break_left`), `topk_ids[t, 1] = top2 ≠ top1` is the first index of the largest `C` among the other experts, and the two weights are finite and within `wRel` relative plus `wFloor` of the softmax of `C` at `top1` and `top2`"

instance setup_1_6144 { bs = 1, hidden = 6144, BLOCK = 8192 }
instance setup_1_8192 { bs = 1, hidden = 8192, BLOCK = 8192 }
instance setup_7_6144 { bs = 7, hidden = 6144, BLOCK = 8192 }
instance setup_7_8192 { bs = 7, hidden = 8192, BLOCK = 8192 }
instance setup_128_6144 { bs = 128, hidden = 6144, BLOCK = 8192 }
instance setup_128_8192 { bs = 128, hidden = 8192, BLOCK = 8192 }
instance setup_511_6144 { bs = 511, hidden = 6144, BLOCK = 8192 }
instance setup_511_8192 { bs = 511, hidden = 8192, BLOCK = 8192 }

witness setup_1_6144 unfold
```
