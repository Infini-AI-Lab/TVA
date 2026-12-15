# `logprob_ranks_i64`: Token ranks, vLLM `_ranks_kernel` (int64 output)

Every covered launch ends normally, element `r < B` of `token_ranks` is the number of entries `j < V` of row `r` with `x_r <= logits[r, j]` (ordered: false when a NaN is involved), plus the padding lanes of the last block when `x_r <= -inf`, and every other byte is unchanged.

The kernel is `_ranks_kernel` of `source/logprob_ranks.py` (lines 47-67); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.LogprobRanks.claim` in `Claim.lean`.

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
spec logprob_ranks_i64
  "Every covered launch ends normally, element `r < B` of `token_ranks` is the number of entries `j < V` of row `r` with `x_r <= logits[r, j]` (ordered: false when a NaN is involved), plus the padding lanes of the last block when `x_r <= -inf`, and every other byte is unchanged."
title "Token ranks, vLLM `_ranks_kernel` (int64 output)"
namespace Claims.LogprobRanks
source "source/logprob_ranks.py" lines "47-67" kernel "_ranks_kernel"

param dt : dtype {f32, bf16, f16}  "the dtype of `logits`"
param B : nat              "`batch_size = logits.shape[0]`: the grid, one program per row"
param V : int32            "`vocab_size = logits.shape[1]` (the argument `vocab_size`)"
param stride : int32       "`logits.stride(0)` (the argument `logits_stride`), in elements"
param BLOCK : const        "`BLOCK_SIZE` (the host's is `8192`)"

tensor logits : dt[B, V] strides [stride, 1] in  "`logits`: element `(r, j)` at `r * stride + j`"
tensor tok : i64[B] in     "`sampled_token_ids`: `[batch_size]`, `int64`, contiguous"
tensor out : i64[B] out    "`token_ranks`, allocated fresh by the host: `[batch_size]`, `int64`"

launch _ranks_kernel(out, logits, stride, tok, V, BLOCK)
  grid (B)
  blocks [[BLOCK]]

require V_blk : V + BLOCK <= 2^31
  "`vocab_size + BLOCK_SIZE <= 2^31`: the `int32` loop's last increment `i + BLOCK_SIZE` does not overflow (a limit of the kernel)"

assume tokens : forall r < B: 0 <= tok[r] and tok[r] < V
  "every sampled token id is a vocabulary index"

ensure rank : forall r < B: out[r] == sum(j < V where fle(logits[r, nat(tok[r])], logits[r, j]): 1)
    + (if bits(logits[r, nat(tok[r])]) == (if dt == f32 then 4286578688 else if dt == bf16 then 65408 else 64512)
       then cdiv(V, BLOCK) * BLOCK - V else 0)
  "the number of entries at least the token's logit, plus the padding lanes (`-inf`) when the token's logit is `-inf` (its bit pattern: `0xFF800000`, `0xFF80`, `0xFC00`; `x <= -inf` holds exactly then)"

gen logits := "np.where(rng.random(shape) < 0.05, np.where(rng.random(shape) < 0.5, -np.inf, np.nan), rng.standard_normal(shape))"

instance setup_test_1x32000_f32 { dt = f32, B = 1, V = 32000, stride = 32000, BLOCK = 8192 } "host test: 1 row of Llama-2's vocabulary, `float32`"
instance setup_test_8x128256_f32 { dt = f32, B = 8, V = 128256, stride = 128256, BLOCK = 8192 } "host test: 8 rows of Llama-3's vocabulary, `float32`"
instance setup_test_64x151936_bf16 { dt = bf16, B = 64, V = 151936, stride = 151936, BLOCK = 8192 } "host test: 64 rows of Qwen3's vocabulary, `bfloat16`"
instance setup_test_256x32000_f16 { dt = f16, B = 256, V = 32000, stride = 32000, BLOCK = 8192 } "host test: 256 rows of Llama-2's vocabulary, `float16`"
instance setup_test_1024x8192_f32 { dt = f32, B = 1024, V = 8192, stride = 8192, BLOCK = 8192 } "host test: 1024 rows of one block (`vocab_size = BLOCK_SIZE`), `float32`"
instance setup_test_3x262144_bf16 { dt = bf16, B = 3, V = 262144, stride = 262144, BLOCK = 8192 } "host test: 3 rows of Gemma-3's vocabulary, `bfloat16`"
instance setup_vllm_int64_offset_16448x131072_f32 { dt = f32, B = 16448, V = 131072, stride = 131072, BLOCK = 8192 } "vLLM's regression test of the `int64` row offset: `16448` rows of `131072`, `float32`"
instance setup_sampler_1024x128256_f32 { dt = f32, B = 1024, V = 128256, stride = 128256, BLOCK = 8192 } "the sampler on a decode batch of 1024 requests, processed `float32` logits of Llama-3"
instance setup_sampler_256x151936_bf16 { dt = bf16, B = 256, V = 151936, stride = 151936, BLOCK = 8192 } "the sampler on raw `bfloat16` logits of Qwen3, 256 requests"
instance setup_sampler_256x32000_f16 { dt = f16, B = 256, V = 32000, stride = 32000, BLOCK = 8192 } "the sampler on raw `float16` logits of Llama-2, 256 requests"
instance setup_sampler_64x50257_s50304_f32 { dt = f32, B = 64, V = 50257, stride = 50304, BLOCK = 8192 } "the sampler on the slice of a padded vocabulary (GPT-2's `50257` padded to `50304`), 64 requests, `float32`"
instance setup_spec_2560x128256_f32 { dt = f32, B = 2560, V = 128256, stride = 128256, BLOCK = 8192 } "the rejection sampler on a speculative batch: `2560` rows, `float32`, Llama-3"
instance setup_prompt_1024x151936_bf16 { dt = bf16, B = 1024, V = 151936, stride = 151936, BLOCK = 8192 } "prompt logprobs: a chunk of 1024 prompt positions, raw `bfloat16` logits of Qwen3"
instance setup_prompt_37x262144_f32 { dt = f32, B = 37, V = 262144, stride = 262144, BLOCK = 8192 } "prompt logprobs: the last, shorter chunk (37 positions), `float32`, Gemma-3"
instance setup_empty_0x32000_f32 { dt = f32, B = 0, V = 32000, stride = 32000, BLOCK = 8192 } "an empty batch"

witness setup_test_1024x8192_f32
```
