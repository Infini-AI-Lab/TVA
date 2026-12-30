# `token_bitmask_f32_v2`: token bitmask applied to logits, SGLang

Every covered launch ends normally; for every processed row `r` (the `k`-th: `indices[k]`, or `k` without indices) and token `c < vocab_size` whose bit is `0` (bit `31 - c % 32`, most significant first, of the `int32` `bitmask[r, c / 32]`), the logit `logits[r, c]` holds the `float32` `-inf`; every other byte is unchanged.

The kernel is `apply_token_bitmask_inplace_kernel` of `source/bitmask_ops.py` (lines 56-124); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.TokenBitmaskV2.claim` in `Claim.lean`.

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
spec token_bitmask_f32_v2
  "Every covered launch ends normally; for every processed row `r` (the `k`-th: `indices[k]`, or `k` without
   indices) and token `c < vocab_size` whose bit is `0` (bit `31 - c % 32`, most significant first, of the `int32`
   `bitmask[r, c / 32]`), the logit `logits[r, c]` holds the `float32` `-inf`; every other byte is unchanged."
title "token bitmask applied to logits, SGLang"
namespace Claims.TokenBitmaskV2
source "source/bitmask_ops.py" lines "56-124" kernel "apply_token_bitmask_inplace_kernel"

param num_rows : int32         "`num_rows`: the rows processed (`len(indices)` with indices, else the logits' rows)"
param vocab_size : int32       "the tokens processed in each row (the host: `min(width, 32 * bitmask width)`)"
param logits_strides : int32   "the logits' row stride in elements (the host: `logits_shape[1]`)"
param bitmask_strides : int32  "the bitmask's row stride in elements (the host: `bitmask_shape[1]`)"
param logits_rows : nat        "the logits' rows (`logits_shape[0]`)"
param bitmask_rows : nat       "the bitmask's rows (`bitmask_shape[0]`)"
param hasIdx : bool            "`indices` is a tensor, not `None`"
param NUM_SMS : const          "the device's multiprocessor count (`132` on the H200), or the host's `next_power_of_2(items)` without"
param grid : nat               "the grid's `x` (`NUM_SMS` on a CUDA device)"

tensor logits : f32[logits_rows, logits_strides] inout  "`logits_ptr`, updated in place"
tensor bitmask : i32[bitmask_rows, bitmask_strides] in  "`bitmask_ptr`"
tensor indices : i32[num_rows] in when hasIdx           "`indices_ptr`, the rows processed (`int32`)"

launch apply_token_bitmask_inplace_kernel(logits, bitmask, if hasIdx then some(indices) else none,
    num_rows, vocab_size, logits_strides, bitmask_strides, NUM_SMS, 4096)
  grid (grid)
  blocks [[4096], [128], [32], [128, 32]]
  num_warps = 32  num_stages = 3

let items := num_rows * cdiv(vocab_size, 4096)  "the work items: a row and a block of `4096` tokens"

require sms_pos : 0 < NUM_SMS or items == 0
  "`NUM_SMS` is positive (the loop's step), or there is no work item (the host's no-multiprocessor branch launches an empty grid then)"
require sms_lt : NUM_SMS < 2^31  "`NUM_SMS` is an `int32` constant"
require grid_le : grid <= NUM_SMS
  "at most `NUM_SMS` programs (a program past `NUM_SMS` would repeat another's items)"
require grid_cover : min(NUM_SMS, items) <= grid
  "enough programs to reach every item: the host's `NUM_SMS` (a CUDA device), or one per item"
require vocab_lt : vocab_size + 4095 < 2^31  "the `int32` `cdiv` addition does not wrap (a limit of the kernel)"
require range_le : items + NUM_SMS <= 2^31
  "the `int32` product `num_rows * num_blocks` and the loop's last increment do not wrap (a limit of the kernel)"
require vocab_ls : vocab_size <= logits_strides  "a row's tokens lie in its logits row (the host's `min`)"
require vocab_bs : vocab_size <= 32 * bitmask_strides  "a row's tokens lie in its bitmask row (the host's `min`)"
require logits_fit : logits_rows * logits_strides <= 2^31
  "the `int32` row offset `batch_id * logits_strides` does not wrap (a limit of the kernel)"
require bitmask_fit : bitmask_rows * bitmask_strides <= 2^31
  "the `int32` row offset `batch_id * bitmask_strides` does not wrap (a limit of the kernel)"
require rows_le : not hasIdx -> num_rows <= logits_rows and num_rows <= bitmask_rows
  "without indices the rows processed are rows of both tensors (the host asserts equal row counts)"

def row(k : nat) : int := if hasIdx then indices[k] else k
  "the `k`-th processed row: `indices[k]` with indices, `k` without"
def cleared(k : nat, c : nat) : prop := (bitmask[nat(row(k)), c // 32] // 2^nat(31 - c % 32)) % 2 == 0
  "token `c`'s bit in the `k`-th processed row is `0`: bit `31 - c % 32` (token `32 j` is the most significant bit, bit `31`) of the `int32` element `bitmask[row, c / 32]`"

assume idx_range : hasIdx -> forall k < num_rows: 0 <= indices[k] < logits_rows and indices[k] < bitmask_rows
  "with indices, every index is a row of both tensors"
assume idx_distinct : hasIdx -> forall k < num_rows, k2 < num_rows: indices[k] == indices[k2] -> k == k2
  "the indices are distinct (the kernel's \"unique indices\")"

writes logits[nat(row(k)), c] for k < num_rows, c < vocab_size if cleared(k, c)
  "the logits of a processed row and token whose bit is `0`"

ensure masked : forall k < num_rows, c < vocab_size: cleared(k, c) -> logits[nat(row(k)), c] == -inf
  "a token whose bit is `0` is set to `-inf` (`0xff800000`)"

gen bitmask := "rng.integers(-2**31, 2**31, shape)"
gen indices := "rng.permutation(logits_rows)[:num_rows]"

instance setup_bs1_v32000 { num_rows = 1, vocab_size = 32000, logits_strides = 32000, bitmask_strides = 1000, logits_rows = 1, bitmask_rows = 1, hasIdx = false, NUM_SMS = 132, grid = 132 }
  "batch 1, vocabulary 32000 (Llama 2, Mistral)"
instance setup_bs64_v128256 { num_rows = 64, vocab_size = 128256, logits_strides = 128256, bitmask_strides = 4008, logits_rows = 64, bitmask_rows = 64, hasIdx = false, NUM_SMS = 132, grid = 132 }
  "batch 64, vocabulary 128256 (Llama 3)"
instance setup_bs256_v129280 { num_rows = 256, vocab_size = 129280, logits_strides = 129280, bitmask_strides = 4040, logits_rows = 256, bitmask_rows = 256, hasIdx = false, NUM_SMS = 132, grid = 132 }
  "batch 256, vocabulary 129280 (DeepSeek-V3)"
instance setup_bs1024_v151936 { num_rows = 1024, vocab_size = 151936, logits_strides = 151936, bitmask_strides = 4748, logits_rows = 1024, bitmask_rows = 1024, hasIdx = false, NUM_SMS = 132, grid = 132 }
  "batch 1024, vocabulary 151936 (Qwen 2 and 3)"
instance setup_bs37_v152064 { num_rows = 37, vocab_size = 152064, logits_strides = 152064, bitmask_strides = 4752, logits_rows = 37, bitmask_rows = 37, hasIdx = false, NUM_SMS = 132, grid = 132 }
  "batch 37, vocabulary 152064 (Qwen 2.5)"
instance setup_bs16_v202048 { num_rows = 16, vocab_size = 202048, logits_strides = 202048, bitmask_strides = 6314, logits_rows = 16, bitmask_rows = 16, hasIdx = false, NUM_SMS = 132, grid = 132 }
  "batch 16, vocabulary 202048 (Llama 4)"
instance setup_bs8_v262144 { num_rows = 8, vocab_size = 262144, logits_strides = 262144, bitmask_strides = 8192, logits_rows = 8, bitmask_rows = 8, hasIdx = false, NUM_SMS = 132, grid = 132 }
  "batch 8, vocabulary 262144 (Gemma 3)"
instance setup_spec_bs8192_v129280 { num_rows = 8192, vocab_size = 129280, logits_strides = 129280, bitmask_strides = 4040, logits_rows = 8192, bitmask_rows = 8192, hasIdx = false, NUM_SMS = 132, grid = 132 }
  "speculative decoding: 8192 rows at vocabulary 129280"
instance setup_bs8192_v262144 { num_rows = 8192, vocab_size = 262144, logits_strides = 262144, bitmask_strides = 8192, logits_rows = 8192, bitmask_rows = 8192, hasIdx = false, NUM_SMS = 132, grid = 132 }
  "8192 rows at vocabulary 262144 (`2^31` logits, the largest the kernel covers)"
instance setup_padded_v32000 { num_rows = 4, vocab_size = 32000, logits_strides = 32064, bitmask_strides = 1000, logits_rows = 4, bitmask_rows = 4, hasIdx = false, NUM_SMS = 132, grid = 132 }
  "a padded row: logits width 32064, vocabulary 32000"
instance setup_nosm_bs5_v16384 { num_rows = 5, vocab_size = 16384, logits_strides = 16384, bitmask_strides = 512, logits_rows = 5, bitmask_rows = 5, hasIdx = false, NUM_SMS = 32, grid = 20 }
  "the host's branch without multiprocessors: one program per item (`grid = 20`), `NUM_SMS = next_power_of_2(20)`"
instance setup_nosm_empty { num_rows = 0, vocab_size = 32000, logits_strides = 32000, bitmask_strides = 1000, logits_rows = 0, bitmask_rows = 0, hasIdx = false, NUM_SMS = 0, grid = 0 }
  "that branch with no work: an empty grid and `NUM_SMS = 0`"
instance setup_indices_v32000 { num_rows = 3, vocab_size = 32000, logits_strides = 32000, bitmask_strides = 1000, logits_rows = 8, bitmask_rows = 8, hasIdx = true, NUM_SMS = 132, grid = 132 }
  "the host with a list of 3 of 8 rows, vocabulary 32000 (the xgrammar interface's `indices`)"

witness setup_nosm_bs5_v16384
```
