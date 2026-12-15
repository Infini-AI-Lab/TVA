# `topk_log_softmax_f32`: log-softmax at selected token ids, vLLM, float32

Every covered launch ends normally; every output element `out[r, j]` holds a `float32` value; for every logits row that is `RowOk` (every logit a finite `float32` or `-inf`, one finite, the finite ones within `2^127` of each other) there is one shift `sh` for the whole row, `|sh| <= 2^-34 * vocab + 2^-16`, such that every output of the row is `-inf` exactly when its token's logit is `-inf`, and otherwise finite and within `2^-22 * |L| + 2^-37` of `L - sh`, where `L = x_id - log(sum_k e^(x_k))` is the exact log-softmax at the token's id; every other byte is unchanged.

The kernel is `_topk_log_softmax_kernel` of `source/logprob.py` (lines 30-72); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.TopkLogSoftmax.claim` in `Claim.lean`.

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
spec topk_log_softmax_f32
  "Every covered launch ends normally; every output element `out[r, j]` holds a `float32` value; for every
   logits row that is `RowOk` (every logit a finite `float32` or `-inf`, one finite, the finite ones within
   `2^127` of each other) there is one shift `sh` for the whole row, `|sh| <= 2^-34 * vocab + 2^-16`, such that
   every output of the row is `-inf` exactly when its token's logit is `-inf`, and otherwise finite and within
   `2^-22 * |L| + 2^-37` of `L - sh`, where `L = x_id - log(sum_k e^(x_k))` is the exact log-softmax at the
   token's id; every other byte is unchanged."
title "log-softmax at selected token ids, vLLM, float32"
namespace Claims.TopkLogSoftmax
source "source/logprob.py" lines "30-72" kernel "_topk_log_softmax_kernel"

param batch : nat            "`batch_size` (the host passes `logits.shape[0]`; the grid `(batch_size,)`)"
param vocab : int32          "`vocab_size` (the host passes `logits.shape[1]`)"
param topk : int32           "`topk` (the host passes `num_logprobs = token_ids.shape[1]`)"
param logits_stride : int32  "`logits_stride` (the host passes `logits.stride(0)`), in elements"
param ids_stride : int32     "`topk_ids_stride` (the host passes `token_ids.stride(0)`), in elements"
param TOPK_BLOCK_SIZE : const
  "the host passes `min(next_power_of_2(num_logprobs), 1024)`"

tensor logits : f32[batch, vocab] strides [logits_stride, 1] in
  "`logits_ptr`: the `float32` logits (unit column stride)"
tensor ids : i64[batch, topk] strides [ids_stride, 1] in
  "`topk_ids_ptr`: the `int64` token ids (unit column stride)"
tensor out : f32[batch, topk] out
  "`output_ptr`: the `float32` output, contiguous"

launch topk_log_softmax_kernel(out, logits, logits_stride, ids, ids_stride, topk, vocab, 1024, TOPK_BLOCK_SIZE)
  grid (batch)
  blocks [[1024], [TOPK_BLOCK_SIZE]]

require vocab_pos : 0 < vocab  "a row has at least one logit"
require vocab_le : vocab <= 2^19
  "the vocabularies of real models (the largest in use, Gemma 3's `262208` and Gemma 3n's `262400`, are above `2^18`); the tolerance grows with it"
require tb : pow2(TOPK_BLOCK_SIZE) and TOPK_BLOCK_SIZE <= 1024
  "`TOPK_BLOCK_SIZE` is a power of two of at most `1024` (the host's is)"
require topk_lt : topk + TOPK_BLOCK_SIZE <= 2^31
  "the `int32` lanes `j + l` and the `int32` loop `range(0, topk, TOPK_BLOCK_SIZE)` do not overflow (a limit of the kernel)"

assume ids_range : forall r < batch, j < topk: 0 <= ids[r, j] < vocab
  "every token id is a column of the row (the host's ids are sampled tokens, top-k indices or ids checked against the vocabulary)"

def rowok(r : nat) : prop :=
    (forall k < vocab: finite(logits[r, k]) or logits[r, k] == -inf)
    and (exists k < vocab: finite(logits[r, k]))
    and (forall k < vocab, k2 < vocab: finite(logits[r, k]) and finite(logits[r, k2])
          -> |logits[r, k] - logits[r, k2]| <= 2^127)
  "row `r`'s log-softmax is defined and does not overflow: every value a finite `float32` or `-inf`, one value finite, any two finite values within `2^127` of each other (so `x - max` stays in range)"
def lsum(r : nat) : real := sum(k < vocab: if logits[r, k] == -inf then 0 else exp(logits[r, k]))
  "`sum_k e^(x_k)` of row `r`, with `e^(-inf) = 0`"
def lsm(r : nat, j : nat) : real := logits[r, nat(ids[r, j])] - log(lsum(r))
  "the exact log-softmax of row `r` at its `j`-th token id: `x_id - log sum_k e^(x_k)`"

ensure logsoftmax : forall r < batch: rowok(r) ->
    exists sh in real: |sh| <= 2^-34 * vocab + 2^-16 and
      forall j < topk:
        (logits[r, nat(ids[r, j])] == -inf -> out[r, j] == -inf)
        and (not (logits[r, nat(ids[r, j])] == -inf) ->
              finite(out[r, j]) and |out[r, j] - (lsm(r, j) - sh)| <= 2^-22 * |lsm(r, j)| + 2^-37)
  "one shift `sh` for the row (the error of `lse`, within `lseTol`); each output is `-inf` exactly when its logit is, else finite and within `2^-22 * |L| + 2^-37` of `L - sh`"

gen ids := "rng.integers(0, vocab, shape)"

instance setup_sample_qwen_k1 { batch = 1024, vocab = 151936, topk = 1, logits_stride = 151936, ids_stride = 1, TOPK_BLOCK_SIZE = 1 }
  "sampling without logprobs (the sampled token only), Qwen's vocabulary, 1024 requests"
instance setup_sample_llama3_k21 { batch = 256, vocab = 128256, topk = 21, logits_stride = 128256, ids_stride = 21, TOPK_BLOCK_SIZE = 32 }
  "sampling with `logprobs=20`, Llama 3's vocabulary, 256 requests"
instance setup_sample_gemma3_k6 { batch = 128, vocab = 262208, topk = 6, logits_stride = 262208, ids_stride = 6, TOPK_BLOCK_SIZE = 8 }
  "sampling with `logprobs=5`, Gemma 3's vocabulary, 128 requests"
instance setup_custom_ids_k129 { batch = 64, vocab = 129280, topk = 129, logits_stride = 129280, ids_stride = 129, TOPK_BLOCK_SIZE = 256 }
  "custom `logprob_token_ids`: `1 + 128` columns, DeepSeek-V3's vocabulary, 64 requests"
instance setup_spec_gpt2_k2 { batch = 5120, vocab = 50257, topk = 2, logits_stride = 50257, ids_stride = 2, TOPK_BLOCK_SIZE = 2 }
  "speculative decoding (`1 + 4` rows per request, 1024 requests) with `logprobs=1`, GPT-2's vocabulary"
instance setup_prompt_full_vocab { batch = 1024, vocab = 32000, topk = 32001, logits_stride = 32000, ids_stride = 32001, TOPK_BLOCK_SIZE = 1024 }
  "prompt logprobs over the whole vocabulary (`1 + vocab_size` columns), a chunk of 1024 prompt positions, Llama 2's vocabulary"
instance setup_prompt_label_ids_k8 { batch = 1024, vocab = 151936, topk = 8, logits_stride = 151936, ids_stride = 8, TOPK_BLOCK_SIZE = 8 }
  "prompt-token scoring: 1024 positions with 8 label ids each, Qwen's vocabulary"
instance setup_slice_qwen_k21 { batch = 256, vocab = 151936, topk = 21, logits_stride = 152064, ids_stride = 21, TOPK_BLOCK_SIZE = 32 }
  "logits as a column slice of a wider matrix (row stride 152064), Qwen's vocabulary, `logprobs=20`, 256 requests"
instance setup_empty { batch = 0, vocab = 151936, topk = 21, logits_stride = 151936, ids_stride = 21, TOPK_BLOCK_SIZE = 32 }
  "an empty batch: the grid `(0,)`"

witness setup_spec_gpt2_k2
```
