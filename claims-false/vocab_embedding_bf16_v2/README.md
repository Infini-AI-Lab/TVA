# `vocab_embedding_bf16_v2`: vocabulary-parallel embedding lookup, bfloat16, SGLang

Every covered launch ends normally; element `(r, c)` of the output holds, bit for bit, the weight's element at column `c` of the shard's local row for token `r`'s id when the id is in the shard's original range (local row `id - org_vocab_start_index`) or added range (local row `id - added_offset`), and `+0` otherwise; every other byte is unchanged. The ids are `int64` or `int32`.

The kernel is `_vocab_parallel_embedding_kernel` of `source/vocab_parallel_embedding.py` (lines 54-99); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.VocabEmbeddingV2.claim` in `Claim.lean`.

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
spec vocab_embedding_bf16_v2
  "Every covered launch ends normally; element `(r, c)` of the output holds, bit for bit, the
   weight's element at column `c` of the shard's local row for token `r`'s id when the id is in the
   shard's original range (local row `id - org_vocab_start_index`) or added range (local row
   `id - added_offset`), and `+0` otherwise; every other byte is unchanged. The ids are `int64` or `int32`."
title "vocabulary-parallel embedding lookup, bfloat16, SGLang"
namespace Claims.VocabEmbeddingV2
source "source/vocab_parallel_embedding.py" lines "54-99" kernel "_vocab_parallel_embedding_kernel"
translate style same_dtype = "convert"

param idx_t : dtype {i64, i32}   "the token ids' dtype (SGLang's `input_ids` is `int64`; the host also accepts `int32`)"
param n_tokens : nat             "the number of token ids (`input_.numel()`, the grid's `x`)"
param hidden_dim : const         "the weight's second dimension"
param BLOCK_H : const            "the host's `min(1024, next_power_of_2(hidden_dim))`"
param weight_stride0 : const     "`weight.stride(0)`, in elements"
param weight_rows : nat          "`num_embeddings_per_partition`, the weight's rows"
param org_vocab_start_index, org_vocab_end_index, num_org_vocab_padding : int
  "the shard's original range and the padding rows after it"
param added_vocab_start_index, added_vocab_end_index : int  "the shard's added range"

tensor input_ : idx_t[n_tokens] in                                          "the token ids"
tensor weight : bf16[weight_rows, hidden_dim] strides [weight_stride0, 1] in "the shard's rows"
tensor output : bf16[n_tokens, hidden_dim] out                            "a fresh allocation"

launch vocab_parallel_embedding_kernel(input_, weight, output, hidden_dim, weight_stride0,
    org_vocab_start_index, org_vocab_end_index, num_org_vocab_padding,
    added_vocab_start_index, added_vocab_end_index, BLOCK_H)
  grid (n_tokens, cdiv(hidden_dim, BLOCK_H))
  blocks [[BLOCK_H]]
  num_warps = 8

let added_offset := added_vocab_start_index - (org_vocab_end_index - org_vocab_start_index)
                      - num_org_vocab_padding
  "`added_offset` (source line 85): the added range's first local row is `added_vocab_start_index - added_offset`"

require block_le : BLOCK_H <= 1024  "the host's block is at most `1024`"
require hidden_lt : hidden_dim + BLOCK_H <= 2^31
  "the `int32` columns `col_block * BLOCK_H + l` do not wrap; `hidden_dim` is an `int32` constant"
require hidden_dim_ok : 0 < hidden_dim and hidden_dim % 128 == 0 and hidden_dim <= 2^17
  "`hidden_dim` is a model dimension"
require tokens_le : n_tokens <= 2^22  "`n_tokens` is a context length"
require vocab_range : 0 <= org_vocab_start_index < 2^63 and 0 <= org_vocab_end_index < 2^63 and
    0 <= num_org_vocab_padding < 2^63 and 0 <= added_vocab_start_index < 2^63 and
    0 <= added_vocab_end_index < 2^63
  "the vocabulary values are a rank's indices and counts, each an `int64` constant"
require offset_range : -(2^63) <= added_offset < 2^63  "`added_offset` is an `int64` constant"
require stride_lt : weight_stride0 < 2^63  "the row stride is an `int64` constant"
require rows_lt : (weight_rows - 1) * weight_stride0 + hidden_dim < 2^63
  "the `int64` offsets `local_id * weight_stride0 + col` of the weight do not wrap"

def in_org(v : int) : prop := org_vocab_start_index <= v < org_vocab_end_index
  "`v` is in the shard's original range"
def in_added(v : int) : prop := added_vocab_start_index <= v < added_vocab_end_index
  "`v` is in the shard's added range"

assume ids : forall r < n_tokens:
    (in_org(input_[r]) -> input_[r] - org_vocab_start_index < weight_rows) and
    (in_added(input_[r]) -> input_[r] - added_offset < weight_rows)
  "an id in a range names a local row of the weight; other ids are any `int64`"

ensure lookup : forall r < n_tokens, c < hidden_dim:
    identical(output[r, c],
      if in_org(input_[r]) then weight[nat(input_[r] - org_vocab_start_index), c]
      else if in_added(input_[r]) then weight[nat(input_[r] - added_offset), c]
      else lit(bf16, 0))
  "the weight's element, bit for bit, or `+0` for an id outside the shard"

gen input_ := "rng.choice(np.concatenate([
                  rng.integers(org_vocab_start_index, max(org_vocab_end_index, org_vocab_start_index + 1), shape),
                  rng.integers(added_vocab_start_index, max(added_vocab_end_index, added_vocab_start_index + 1), shape),
                  rng.integers(-2, 40000, shape)]), shape)"
  "ids of the original range, of the added range, and a few others (an empty range contributes one value outside it)"
gen weight := "rng.standard_normal(shape)"

instance setup_v128256_tp8 { idx_t = i64, n_tokens = 8192, hidden_dim = 4096, BLOCK_H = 1024, weight_stride0 = 4096,
    weight_rows = 16032, org_vocab_start_index = 48096, org_vocab_end_index = 64128,
    num_org_vocab_padding = 0, added_vocab_start_index = 128256, added_vocab_end_index = 128256 }
  "Vocabulary 128256, TP 8 rank 3, hidden 4096, 8192 `int64` ids."
instance setup_v129280_tp8 { idx_t = i64, n_tokens = 1, hidden_dim = 7168, BLOCK_H = 1024, weight_stride0 = 7168,
    weight_rows = 16160, org_vocab_start_index = 113120, org_vocab_end_index = 129280,
    num_org_vocab_padding = 0, added_vocab_start_index = 129280, added_vocab_end_index = 129280 }
  "Vocabulary 129280, TP 8 rank 7, hidden 7168, 1 `int64` id."
instance setup_v151936_tp4 { idx_t = i64, n_tokens = 231, hidden_dim = 2048, BLOCK_H = 1024, weight_stride0 = 2048,
    weight_rows = 37984, org_vocab_start_index = 0, org_vocab_end_index = 37984,
    num_org_vocab_padding = 0, added_vocab_start_index = 151936, added_vocab_end_index = 151936 }
  "Vocabulary 151936, TP 4 rank 0, hidden 2048, ids of shape `(3, 77)`."
instance setup_v152064_tp2_i32 { idx_t = i32, n_tokens = 513, hidden_dim = 5120, BLOCK_H = 1024, weight_stride0 = 5120,
    weight_rows = 76032, org_vocab_start_index = 76032, org_vocab_end_index = 152064,
    num_org_vocab_padding = 0, added_vocab_start_index = 152064, added_vocab_end_index = 152064 }
  "Vocabulary 152064, TP 2 rank 1, hidden 5120, 513 `int32` ids."
instance setup_v50257_added_tp8 { idx_t = i64, n_tokens = 300, hidden_dim = 6144, BLOCK_H = 1024, weight_stride0 = 6144,
    weight_rows = 6296, org_vocab_start_index = 44016, org_vocab_end_index = 50257,
    num_org_vocab_padding = 47, added_vocab_start_index = 50260, added_vocab_end_index = 50260 }
  "Vocabulary 50257 plus 3 added, TP 8 rank 7 (47 padding rows), hidden 6144, 300 `int64` ids."
instance setup_column_slice { idx_t = i64, n_tokens = 64, hidden_dim = 128, BLOCK_H = 128, weight_stride0 = 256,
    weight_rows = 1000, org_vocab_start_index = 0, org_vocab_end_index = 1000,
    num_org_vocab_padding = 0, added_vocab_start_index = 1000, added_vocab_end_index = 1000 }
  "A weight that is a column slice of a wider buffer (stride 256, hidden 128)."
instance setup_serving_h8192 { idx_t = i64, n_tokens = 65536, hidden_dim = 8192, BLOCK_H = 1024, weight_stride0 = 8192,
    weight_rows = 75968, org_vocab_start_index = 0, org_vocab_end_index = 75968,
    num_org_vocab_padding = 0, added_vocab_start_index = 151936, added_vocab_end_index = 151936 }
  "Serving: hidden 8192, vocabulary 151936 over TP 2, 65536 `int64` ids."

witness setup_v129280_tp8 unfold
```
