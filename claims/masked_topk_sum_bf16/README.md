# `masked_topk_sum_bf16`: masked MoE top-k sum (bfloat16), vLLM unfused OpenAI-Triton MoE

Every covered launch ends normally; each output element `out[t, c]` is, when the inputs of the token's valid slots (expert id not negative) are finite and their magnitudes sum to at most `2^126`, a finite `bfloat16` within `tol` of the exact sum of those inputs, whatever the skipped slots hold; a token with no valid slot gets `+0`; every other byte is unchanged.

The kernel is `_masked_topk_sum_kernel` of `source/masked_moe_sum.py` (lines 42-62); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.MaskedTopkSum.claim` in `Claim.lean`.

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
spec masked_topk_sum_bf16
  "Every covered launch ends normally; each output element `out[t, c]` is, when the inputs of the token's valid
   slots (expert id not negative) are finite and their magnitudes sum to at most `2^126`, a finite `bfloat16`
   within `tol` of the exact sum of those inputs, whatever the skipped slots hold; a token with no valid slot gets
   `+0`; every other byte is unchanged."
title "masked MoE top-k sum (bfloat16), vLLM unfused OpenAI-Triton MoE"
namespace Claims.MaskedTopkSum
source "source/masked_moe_sum.py" lines "42-62"

param M : nat  "`M`: the tokens (`intermediate.shape[0]`), the grid's first dimension"
param K : int32  "`K`: the hidden size (`intermediate.shape[2]`)"
param topk : const {1, 2, 3, 4, 6, 8, 10}
  "`topk`: the routing slots per token (`intermediate.shape[1]`, `topk_ids.size(1)`), the model's experts per
   token: one of the listed counts (the translator unrolls `tl.static_range(topk)` only at a known `topk`)"
param idx_t : dtype {i32, i64}
  "the dtype of `topk_ids`: `int32` from vLLM's routers, `int64` after `remap_topk_to_local` (expert parallelism)"

tensor ids : idx_t[M, topk] in  "`topk_ids`: each slot's expert id, negative (`-1`) for a slot to skip, contiguous"
tensor inp : bf16[M, topk, K] in
  "`intermediate`: the down GEMM's row per slot (`intermediate_cache3.view(-1, topk, K)`), contiguous; a skipped
   slot's row holds whatever the workspace held"
tensor out : bf16[M, K] out  "`output`: the layer's output, contiguous"

launch _masked_topk_sum_kernel(inp, ids, out, K, topk, 1024)
  grid (M, cdiv(K, 1024))
  blocks [[1024]]

require K_pos : 0 < K  "at least one hidden column"
require K_dim : K <= 2^17  "`K` is a model dimension"
require M_ctx : M <= 2^22  "`M`, the tokens of a batch: at most `2^22`"

def S(t : nat, c : nat) : real := sum(k < topk where ids[t, k] >= 0: inp[t, k, c])
  "the exact sum of the token's valid slots' inputs at column `c`"
def A(t : nat, c : nat) : real := sum(k < topk where ids[t, k] >= 0: |inp[t, k, c]|)
  "the sum of their magnitudes"
def tol(t : nat, c : nat) : real := 2^-8 * |S(t, c)| + topk * 2^-23 * (A(t, c) + 2^-126) + 2^-133
  "one `bfloat16` rounding of the result (`2^-8` relative, `2^-134` absolute), plus the `float32` accumulation of at
   most `topk` terms (each within `2^-24` of its partial sum, plus `2^-150`), with room"

ensure sum : forall t < M, c < K:
    ((forall k < topk: ids[t, k] >= 0 -> finite(inp[t, k, c])) and A(t, c) <= 2^126) ->
      finite(out[t, c]) and |out[t, c] - S(t, c)| <= tol(t, c)
  "each in-range output: finite and within `tol` of the sum of the valid slots (the skipped slots' values, NaN or
   infinite included, do not enter)"
ensure empty : forall t < M, c < K: (forall k < topk: ids[t, k] < 0) -> out[t, c] == lit(bf16, 0)
  "a token with no valid slot: `+0` (the `float32` zeros the accumulator starts from)"

gen ids := "np.where(rng.random((shape[0], 1)) < 0.1, -1, np.where(rng.random(shape) < 0.2, -1, np.where(rng.random(shape) < 0.05, rng.integers(-2**20, 0, shape), rng.integers(0, 128, shape))))"
  "expert ids in `[0, 128)`, with `-1` for a fifth of the slots, a few other negative ids, and a tenth of the tokens
   with every id `-1` (no valid slot)"
gen inp := "np.where(ids[:, :, None] < 0, rng.choice(np.array([np.nan, np.inf, -np.inf, 3.0e38, 1.0]), shape), rng.standard_normal(shape) * 2.0 ** rng.integers(-20, 21, shape))"
  "valid slots: normal values scaled by `2^-20` to `2^20` (sums with cancellation); skipped slots: NaN, infinities,
   huge or ordinary values"

instance gptoss_m1 { M = 1, K = 2880, topk = 4, idx_t = i32 }
  "gpt-oss-20b / 120b (`hidden = 2880`, top-4), one decode token: three blocks of `1024` columns, the last masked"
instance gptoss_m37_i64 { M = 37, K = 2880, topk = 4, idx_t = i64 }
  "gpt-oss with expert parallelism (`int64` ids after `remap_topk_to_local`), 37 tokens"
instance gptoss_m4096 { M = 4096, K = 2880, topk = 4, idx_t = i32 }
  "gpt-oss, a prefill batch of 4096 tokens"
instance empty { M = 0, K = 2880, topk = 4, idx_t = i32 }
  "no token: the empty grid"
instance top1 { M = 300, K = 5120, topk = 1, idx_t = i32 }
  "top-1 routing (Llama-4), `hidden = 5120`"
instance top2 { M = 129, K = 4096, topk = 2, idx_t = i64 }
  "top-2 routing (Mixtral), `hidden = 4096`"
instance top3 { M = 17, K = 1000, topk = 3, idx_t = i32 }
  "top-3 routing, a hidden size that is not a multiple of `1024`"
instance top6 { M = 64, K = 7168, topk = 6, idx_t = i64 }
  "top-6 routing (DeepSeek-V2-Lite's count), `hidden = 7168`"
instance top8 { M = 100, K = 7168, topk = 8, idx_t = i32 }
  "top-8 routing (DeepSeek-V3, Kimi-K2, Qwen3-MoE, Ling), `hidden = 7168`"
instance top10 { M = 33, K = 2048, topk = 10, idx_t = i64 }
  "top-10 routing (Qwen3-Next), `hidden = 2048`"
instance k1 { M = 5, K = 1, topk = 4, idx_t = i32 }
  "one hidden column (`K = 1`, which Triton specialises to the constant `1`)"
```
