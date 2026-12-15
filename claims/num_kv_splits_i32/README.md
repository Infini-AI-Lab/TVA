# `num_kv_splits_i32`: number of KV splits for split-K decode attention, SGLang

Every covered launch ends normally; there is one integer `E` (the kernel's `ext_device_core_count`), at least `C` and within `C * 2^-17` of `C * max(log2(L / 64), 1)` (`L` the largest length), such that element `j` of `num_kv_splits` is `max(cdiv(len, chunk1()), cdiv(len, chunk2(E)))` for the length `len` of request `j // G`, exactly; with `uneven_batch`, its element `0` is `1` when the smallest length (after the 80 % rule) is below the largest and `0` otherwise; every other byte is unchanged.

The kernel is `get_num_kv_splits_triton` of `source/metadata.py` (lines 56-108); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.NumKvSplits.claim` in `Claim.lean`.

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
spec num_kv_splits_i32
  "Every covered launch ends normally; there is one integer `E` (the kernel's `ext_device_core_count`),
   at least `C` and within `C * 2^-17` of `C * max(log2(L / 64), 1)` (`L` the largest length), such that
   element `j` of `num_kv_splits` is `max(cdiv(len, chunk1()), cdiv(len, chunk2(E)))` for the length `len`
   of request `j // G`, exactly; with `uneven_batch`, its element `0` is `1` when the smallest length
   (after the 80 % rule) is below the largest and `0` otherwise; every other byte is unchanged."
title "number of KV splits for split-K decode attention, SGLang"
namespace Claims.NumKvSplits
source "source/metadata.py" lines "56-108" kernel "get_num_kv_splits_triton"
translate style other_conv = "fold", int_conv = "cast"

param dL : dtype {i64, i32}  "the dtype of `seq_lens`: `int64` (the batch's lengths) or `int32` (differences of `int32` index pointers)"
param S : int32              "`num_seq = seq_lens.shape[0]`, the batch's requests"
param G : int32              "`num_group = num_kv_splits.shape[0] // num_seq`, the tokens per request"
param H : int32              "`num_head`, the attention heads (of this rank)"
param Hkv : int32            "`num_kv_head`, the KV heads (of this rank)"
param K : int32              "`max_kv_splits`, the largest number of splits"
param C : int32              "`device_core_count`, the device's streaming multiprocessors"
param MAX : const            "`MAX_NUM_SEQ`, the host's `SCHEDULE_SEQ` (`256`, or `next_power_of_2(num_seq)`)"
param hasUneven : bool       "`uneven_batch` is a tensor, not `None`"

tensor seq : dL[S] in                   "`seq_lens`: each request's KV length"
tensor out : i32[S * G] out             "`num_kv_splits`: token `s * G + g` is request `s`'s `g`-th token"
tensor uneven : i32[1] out when hasUneven  "`uneven_batch`: whether the batch is uneven"

launch get_num_kv_splits_triton(out, seq, S, G, H, Hkv, K, C, MAX, if hasUneven then some(uneven) else none)
  grid (1)
  blocks [[MAX]]
  num_warps = 4  num_stages = 3

require s_pos : 1 <= S  "a batch of at least one request"
require s_le : S <= 8192  "`num_seq` is a batch size"
require s_max : S <= MAX  "the block holds the batch"
require g_pos : 1 <= G  "at least one token per request"
require max_g : MAX * G <= 2^31
  "the `int32` `offs_seq * num_group` does not wrap, so the mask `offs_token < num_seq * num_group` holds exactly for the batch's lanes"
require hkv_pos : 1 <= Hkv  "at least one KV head"
require hkv_le : Hkv <= H  "no more KV heads than attention heads"
require grid_le : S * G * H <= 2^30
  "the `int32` `token_grid` and the addition in its `tl.cdiv` do not wrap"
require k_pos : 1 <= K  "`max_kv_splits` is positive"
require k_le : K <= 2^22  "`max_kv_splits` is a number of chunks of a context"
require c_pos : 1 <= C  "`device_core_count` is positive (the host does not launch otherwise)"
require c_le : C <= 2^16  "`device_core_count` is at most `2^16`"

def maxTo(n : nat) : int := if n == 0 then 0 else max(maxTo(n - 1), seq[nat(n - 1)])
  "the largest of the first `n` lengths (the lengths are positive, so the start `0` does not count)"
def maxLen() : int := maxTo(S)
  "the largest length, `max_seq_len`"
def minTo(n : nat) : int := if n == 0 then maxLen() else min(minTo(n - 1), seq[nat(n - 1)])
  "the smaller of the largest length and the first `n` lengths"
def minLen0() : int := minTo(S)
  "the smallest length"
def minLen() : int := if maxLen() * 8 < minLen0() * 10 then maxLen() else minLen0()
  "`min_seq_len` after the kernel's rule (source lines 77-78): the largest length when `8 * max < 10 * min`, else the smallest"
def chunk1() : int := cdiv(maxLen(), min(cdiv(maxLen(), minLen()), K))
  "`kv_chunk_size_1` (source lines 81-82)"
def tokenGrid() : int :=
  if H // Hkv == 1 then S * G * H else S * G * cdiv(H, min(16, H // Hkv))
  "`token_grid` (source lines 89-95)"
def chunk2(E : int) : int := cdiv(maxLen(), min(cdiv(E, tokenGrid()), K))
  "`kv_chunk_size_2` (source lines 96-99) for `ext_device_core_count = E`"
def numSplits(E : int, s : nat) : int := max(cdiv(seq[s], chunk1()), cdiv(seq[s], chunk2(E)))
  "`num_kv_splits` of request `s` (source lines 101-103) for `ext_device_core_count = E`"
def coreExact() : real := C * max(log2(maxLen() / 64), 1)
  "the exact value the `float32` lines 85-88 approximate before truncation"

assume lens : forall s < S: 1 <= seq[s] <= 2^22
  "every request's length is in `[1, 2^22]` (a decode request has at least one token)"

ensure splits : exists E in int:
    C <= E and E <= coreExact() + C * 2^-17 and coreExact() - C * 2^-17 < E + 1 and
    forall j < S * G: out[j] == numSplits(E, j // G)
  "one integer `E` (the truncation of a `float32` value at least `C` and within `C * 2^-17` of `coreExact`) gives every output exactly"
ensure uneven_flag : hasUneven -> uneven[0] == (if minLen() < maxLen() then 1 else 0)
  "with `uneven_batch`: `1` when the batch is uneven (after the 80 % rule), else `0`"

gen seq := "rng.integers(1, 6000, shape)"
  "lengths in `[1, 6000)`"

instance setup_decode_llama8b_bs1 { dL = i64, S = 1, G = 1, H = 32, Hkv = 8, K = 8, C = 132, MAX = 256, hasUneven = true }
instance setup_decode_llama8b_bs7 { dL = i64, S = 7, G = 1, H = 32, Hkv = 8, K = 8, C = 132, MAX = 256, hasUneven = true }
instance setup_decode_llama70b_tp8_bs256 { dL = i64, S = 256, G = 1, H = 8, Hkv = 1, K = 8, C = 132, MAX = 256, hasUneven = true }
instance setup_decode_dsv3_mla_tp8_bs300 { dL = i64, S = 300, G = 1, H = 16, Hkv = 1, K = 256, C = 132, MAX = 512, hasUneven = true }
instance setup_decode_qwen7b_bs8192 { dL = i64, S = 8192, G = 1, H = 28, Hkv = 4, K = 8, C = 132, MAX = 8192, hasUneven = true }
instance setup_decode_tile256_bs64 { dL = i64, S = 64, G = 1, H = 32, Hkv = 8, K = 512, C = 132, MAX = 256, hasUneven = true }
instance setup_window_llama8b_bs100 { dL = i64, S = 100, G = 1, H = 32, Hkv = 8, K = 8, C = 132, MAX = 256, hasUneven = false }
instance setup_draft_window_i32_bs33 { dL = i32, S = 33, G = 1, H = 32, Hkv = 8, K = 8, C = 132, MAX = 256, hasUneven = false }
instance setup_prealloc_decode_llama8b_bs160 { dL = i64, S = 160, G = 1, H = 32, Hkv = 8, K = 8, C = 132, MAX = 256, hasUneven = true }
instance setup_prealloc_window_llama8b_bs160 { dL = i64, S = 160, G = 1, H = 32, Hkv = 8, K = 8, C = 132, MAX = 256, hasUneven = false }
instance setup_multistep_topk4_bs64 { dL = i64, S = 64, G = 4, H = 32, Hkv = 8, K = 8, C = 132, MAX = 256, hasUneven = false }
instance setup_multistep_topk8_bs1024 { dL = i64, S = 1024, G = 8, H = 32, Hkv = 8, K = 8, C = 132, MAX = 1024, hasUneven = false }
instance setup_test_1 { dL = i64, S = 1, G = 1, H = 32, Hkv = 8, K = 8, C = 132, MAX = 256, hasUneven = true }
instance setup_test_2 { dL = i64, S = 8, G = 1, H = 32, Hkv = 32, K = 8, C = 132, MAX = 256, hasUneven = true }
instance setup_test_3 { dL = i64, S = 64, G = 1, H = 128, Hkv = 1, K = 8, C = 132, MAX = 256, hasUneven = true }
instance setup_test_4 { dL = i64, S = 300, G = 1, H = 64, Hkv = 8, K = 16, C = 132, MAX = 512, hasUneven = false }
instance setup_test_5 { dL = i32, S = 7, G = 4, H = 32, Hkv = 8, K = 8, C = 132, MAX = 256, hasUneven = false }

witness setup_test_1 { seq = 1 }
```
