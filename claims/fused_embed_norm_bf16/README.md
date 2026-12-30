# `fused_embed_norm_bf16`: embedding row gather fused with the next RMSNorm, bfloat16 (vLLM, DeepSeek V3.2)

Every covered launch ends normally; `out[t, j]` holds, bit for bit, `table[ids[t], j]` (the token's embedding row), and, where that row and `w` are finite (`|w[j]| <= 2^64`) and the row's sum of squares is at most `2^125`, `normed[t, j]` is a finite `bfloat16` within `(2^-8 + 2^-17) * |yRef| + 2^-148 * |w[j]| + 2^-133` of `yRef = x_j / sqrt(sum_k x_k^2 / H + eps) * w[j]`, `x` the row (the sum exact, `eps` the host's double); every other byte is unchanged. The ids are `int32`, each a row of the table.

The kernel is `_fused_embed_norm_kernel` of `source/fused_embed_norm.py` (lines 46-77); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.FusedEmbedNorm.claim` in `Claim.lean`.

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
spec fused_embed_norm_bf16
  "Every covered launch ends normally; `out[t, j]` holds, bit for bit, `table[ids[t], j]` (the token's embedding
   row), and, where that row and `w` are finite (`|w[j]| <= 2^64`) and the row's sum of squares is at most
   `2^125`, `normed[t, j]` is a finite `bfloat16` within `(2^-8 + 2^-17) * |yRef| + 2^-148 * |w[j]| + 2^-133` of
   `yRef = x_j / sqrt(sum_k x_k^2 / H + eps) * w[j]`, `x` the row (the sum exact, `eps` the host's double); every
   other byte is unchanged. The ids are `int32`, each a row of the table."
title "embedding row gather fused with the next RMSNorm, bfloat16 (vLLM, DeepSeek V3.2)"
namespace Claims.FusedEmbedNorm
source "source/fused_embed_norm.py" lines "46-77" kernel "_fused_embed_norm_kernel"

param T : nat          "the number of token ids (`input_ids.view(-1).shape[0]`): the grid, one program per token"
param V : nat          "the table's rows (`embed_table.shape[0]`, the vocabulary padded to a multiple of `64`)"
param H : const        "`h = embed_table.shape[1]`, the hidden size: a `tl.constexpr` of the kernel"
param BLOCK : const    "`block`: the host passes `triton.next_power_of_2(h)`"
param st : int32       "`embed_table.stride(0)` (the model's table is contiguous: `H`)"
param eps : double     "`eps`, the Python `float` (`config.rms_norm_eps`)"

tensor ids : i32[T] in                        "`input_ids.view(-1)`, the token ids (vLLM's `input_ids` buffer is `int32`)"
tensor table : bf16[V, H] strides [st, 1] in  "`embed_table`, the full embedding table"
tensor out : bf16[T, H] out                   "`out = torch.empty((t, h), dtype=embed_table.dtype)`: the gathered rows"
tensor normed : bf16[T, H] out                "`normed = torch.empty_like(out)`: their RMSNorm"
tensor w : bf16[H] in                         "`chain_weight`, the first decoder layer's `input_layernorm.weight`"

launch _fused_embed_norm_kernel(ids, table, st, out, normed, w, eps, H, BLOCK, True)
  grid (T)
  blocks [[BLOCK]]
  num_warps = if BLOCK >= 16384 then 32 else if BLOCK >= 2048 then BLOCK // 512 else 4
translate style other_conv = "fold", int_conv = "cast"

require h_range : 0 < H <= 2^17  "`H` is a model dimension (DeepSeek V3.2's hidden size is `7168`)"
require block_pow2 : pow2(BLOCK)  "`block` is a power of two"
require block_range : H <= BLOCK < 2 * H  "with the above, `block = next_power_of_2(h)`"
require eps_range : 2^-100 <= eps <= 2^100
  "`eps` is a double in `[2^-100, 2^100]` (real use: `1e-6`, `1e-5`); its `float32` is normal, so `mean_sq + eps` is in `tl.rsqrt`'s domain, and the `float32` underflow of the squares is negligible against it"

def x(t : nat, j : nat) : real := table[nat(ids[t]), j]  "element `j` of token `t`'s embedding row"
def rowSum(t : nat) : real := sum(j < H: x(t, j)^2)  "the row's exact sum of squares"
def rrmsRef(t : nat) : real := 1 / sqrt(rowSum(t) / H + eps)
  "the exact `1 / sqrt(mean(x^2) + eps)`, with the host's double `eps`"
def yRef(t : nat, j : nat) : real := x(t, j) * rrmsRef(t) * w[j]  "the exact normalised element"
def rowOk(t : nat) : prop :=
    (forall j < H: finite(table[nat(ids[t]), j]) and finite(w[j]) and |w[j]| <= 2^64) and rowSum(t) <= 2^125
  "token `t`'s row and the weight are finite, `|w[j]| <= 2^64`, and the row's sum of squares is at most `2^125` (the `float32` sum, its quotient by `H` and `+ eps` stay finite)"

assume ids_ok : forall t < T: 0 <= ids[t] < V  "every id names a row of the table"

ensure gather : forall t < T, j < H: identical(out[t, j], table[nat(ids[t]), j])
  "the table's element, bit for bit"
ensure normed_ok : forall t < T, j < H: rowOk(t) ->
    |normed[t, j] - yRef(t, j)| <= (2^-8 + 2^-17) * |yRef(t, j)| + 2^-148 * |w[j]| + 2^-133
  "`normed[t, j]` is a finite `bfloat16` within the `bfloat16` rounding (`2^-8` relative) of `yRef`, plus the error of `rrms` (the device facts bound the tree sum of the squares, depth `log2 BLOCK <= 17`, `3 * 2^-24` per level, `/` and `tl.rsqrt`, `2^-22` each, `+ eps`, `3 * 2^-24`, and the `float32` of `eps`, `2^-24`: below `2^-18` relative) and of the two `float32` products (`2^-17` in all), and a floor for the `float32` and `bfloat16` underflow"

gen ids := "rng.integers(0, V, shape)"
gen table := "rng.standard_normal(shape)"
gen w := "1.0 + 0.1 * rng.standard_normal(shape)"

instance dsv32_t1 { T = 1, V = 129280, H = 7168, BLOCK = 8192, st = 7168, eps = 1e-6 }
  "DeepSeek V3.2 (vocabulary 129280, hidden 7168) on one decoding token"
instance dsv32_t129 { T = 129, V = 129280, H = 7168, BLOCK = 8192, st = 7168, eps = 1e-6 }  "129 tokens"
instance dsv32_t8192 { T = 8192, V = 8192, H = 7168, BLOCK = 8192, st = 7168, eps = 1e-6 }
  "a prefill chunk of 8192 tokens (the table cut to 8192 rows to keep the test small)"
instance h6144_t77 { T = 77, V = 154880, H = 6144, BLOCK = 8192, st = 6144, eps = 1e-5 }
  "hidden 6144, vocabulary 154880, `eps = 1e-5`, 77 tokens"
instance vllm_test { T = 129, V = 8192, H = 4096, BLOCK = 4096, st = 4096, eps = 1e-6 }
  "vLLM's test shape (vocabulary 8192, hidden 4096, 129 tokens, `eps = 1e-6`)"
instance strided_small { T = 33, V = 1000, H = 3000, BLOCK = 4096, st = 3072, eps = 1e-6 }
  "a table whose rows are padded (row stride 3072, hidden 3000)"
instance h_max { T = 3, V = 64, H = 131072, BLOCK = 131072, st = 131072, eps = 1e-6 }
  "the largest model dimension covered, `2^17`"
instance h_min { T = 5, V = 64, H = 1, BLOCK = 1, st = 1, eps = 1e-6 }
  "the smallest, `H = 1`"

witness dsv32_t1 unfold
```
