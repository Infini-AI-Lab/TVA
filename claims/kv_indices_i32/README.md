# `kv_indices_i32`: FlashInfer KV-indices gather, SGLang

Every covered launch ends normally; for each request `b` and position `j < seq_lens[b]`, element `kv_indptr[b] + j` of `kv_indices` holds the initial `int32` value of element `req_pool_indices[b] * max_context_len + s[b] + j` of the (contiguous) table `req_to_token`, `s[b]` being `kv_start_idx[b]` (or `0` without it), and every other byte is unchanged.

The kernel is `create_flashinfer_kv_indices_triton` of `source/kv_indices.py` (lines 69-150); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.KvIndices.claim` in `Claim.lean`.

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
spec kv_indices_i32
  "Every covered launch ends normally; for each request `b` and position `j < seq_lens[b]`, element
   `kv_indptr[b] + j` of `kv_indices` holds the initial `int32` value of element
   `req_pool_indices[b] * max_context_len + s[b] + j` of the (contiguous) table `req_to_token`, `s[b]` being
   `kv_start_idx[b]` (or `0` without it), and every other byte is unchanged."
title "FlashInfer KV-indices gather, SGLang"
namespace Claims.KvIndices
source "source/kv_indices.py" lines "69-150"
translate style same_dtype = "convert"

param max_context_len : int32       "`req_to_token.shape[1]`: the row length, the launch's `req_to_token_ptr_stride`"
param bs : nat          "the batch size: the grid's `x`"
param dP : dtype {i64, i32}  "the dtype of `req_pool_indices`"
param dL : dtype {i64, i32}  "the dtype of `seq_lens` (the kernel's `page_kernel_lens`)"
param hasStart : bool  "`kv_start_idx` is a tensor, not `None`"
param dS : dtype {i64, i32}  "the dtype of `kv_start_idx` (unused without it)"
param table_len : nat   "the number of elements of the table `req_to_token` the launch may address"
param kv_total : nat    "the length of `kv_indices`"
param maxLen : nat      "an upper bound on the request lengths (not an argument)"

tensor req_to_token : i32[table_len] in        "the `[max_batch, max_context_len]` table, flat (row stride `mcl`)"
tensor req_pool_indices : dP[bs] in            "each request's row of the table"
tensor seq_lens : dL[bs] in                    "each request's length (`page_kernel_lens`)"
tensor kv_indptr : i32[bs + 1] in              "the exclusive running sums of the lengths"
tensor kv_start_idx : dS[bs] in when hasStart "each request's first position in its row"
tensor kv_indices : i32[kv_total] inout        "the output, a fresh allocation"

launch create_flashinfer_kv_indices_triton(req_to_token, req_pool_indices, seq_lens, kv_indptr,
    if hasStart then some(kv_start_idx) else none, kv_indices, max_context_len)
  grid (bs)
  blocks [[512]]
  python (req_to_token, req_pool_indices, seq_lens, kv_indptr, if hasStart then kv_start_idx else None,
    kv_indices, max_context_len, 1, False, None)
  num_warps = 4  num_stages = 3

require bs_le : bs <= 8192          "`bs`, the requests of the batch, is a batch size"
require mcl_le : max_context_len <= 2^22        "`max_context_len` is a context length"
require maxLen_le : maxLen <= 2^22  "a request's length is a context length"
require ds_none : not hasStart -> dS == i32
  "the dtype of an argument the kernel does not read in this mode is pinned to a translated signature"
require start_nz : hasStart -> base(kv_start_idx) != 0
  "the data pointer of a CUDA tensor of `bs >= 1` elements is never null (line 117 tests the pointer)"

def rpi(b : nat) : int := req_pool_indices[b]  "request `b`'s row of the table"
def slen(b : nat) : int := seq_lens[b]  "request `b`'s length"
def ind(b : nat) : int := kv_indptr[b]  "request `b`'s output offset"
def sidx(b : nat) : int := if hasStart then kv_start_idx[b] else 0  "request `b`'s first position"

assume req_ok : forall b < bs:
    0 <= slen(b) and slen(b) + 511 < 2^31 and 0 <= sidx(b) and sidx(b) < 2^31 and
    (forall j < nat(slen(b)): 0 <= rpi(b) * max_context_len + sidx(b) + j and rpi(b) * max_context_len + sidx(b) + j < table_len)
  "every request has a nonnegative length whose `int32` ceiling does not wrap and a start in `[0, 2^31)`, and its
   `len` entries from the start lie in the table"
assume ctx_ok : forall b < bs: slen(b) <= maxLen and sidx(b) <= 2^22
  "a request's length and start are context lengths"
assume indptr : forall b < bs: ind(b + 1) == ind(b) + slen(b)  "`kv_indptr` holds the exclusive running sums of the lengths"
assume ind_range : forall b < bs + 1: 0 <= ind(b) and ind(b) <= kv_total  "all within the output's length"

writes kv_indices[nat(ind(b) + p)] for b < bs, p < maxLen if p < slen(b)  "request `b`'s window of the output"

ensure gather : forall b < bs: forall j < nat(slen(b)):
    kv_indices[nat(ind(b) + j)] == req_to_token[nat(rpi(b) * max_context_len + sidx(b) + j)]
  "the table's entry, copied"

gen req_pool_indices := "rng.integers(0, max(table_len // max(max_context_len, 1), 1), shape)"
gen seq_lens := "rng.integers(0, min((max_context_len // 2 if hasStart else max_context_len), kv_total // max(bs, 1), maxLen) + 1, shape)"
gen kv_start_idx := "rng.integers(0, max_context_len // 2 + 1, shape)"
gen kv_indptr := "np.concatenate([[0], np.cumsum(seq_lens)])"
gen req_to_token := "rng.integers(-2**31, 2**31, shape)"
gen kv_indices := "np.full(shape, -7)"

instance setup_pool4096_bs1_i32 { max_context_len = 4096, bs = 1, dP = i32, dL = i32, hasStart = false, dS = i32,
    table_len = 16777216, kv_total = 4096, maxLen = 4096 }
instance setup_pool4096_bs37_i32 { max_context_len = 4096, bs = 37, dP = i32, dL = i32, hasStart = false, dS = i32,
    table_len = 16777216, kv_total = 151552, maxLen = 4096 }
instance setup_pool4096_bs1786_i64 { max_context_len = 4096, bs = 1786, dP = i64, dL = i64, hasStart = false, dS = i32,
    table_len = 16777216, kv_total = 7315456, maxLen = 4096 }
instance setup_pool513_lens { max_context_len = 8192, bs = 6, dP = i64, dL = i64, hasStart = false, dS = i32,
    table_len = 4202496, kv_total = 10754, maxLen = 8192 }
instance setup_pool9_long { max_context_len = 131072, bs = 8, dP = i64, dL = i64, hasStart = false, dS = i32,
    table_len = 1179648, kv_total = 305714, maxLen = 131072 }
instance setup_pool2049_bs256 { max_context_len = 32768, bs = 256, dP = i64, dL = i64, hasStart = false, dS = i32,
    table_len = 67141632, kv_total = 8388608, maxLen = 32768 }
instance setup_pool300_window { max_context_len = 4096, bs = 100, dP = i64, dL = i64, hasStart = true, dS = i64,
    table_len = 1228800, kv_total = 102300, maxLen = 4096 }
instance setup_mixed_dtypes { max_context_len = 1024, bs = 16, dP = i64, dL = i32, hasStart = false, dS = i32,
    table_len = 65536, kv_total = 16384, maxLen = 1024 }
instance setup_context_1m { max_context_len = 1048576, bs = 4, dP = i64, dL = i64, hasStart = false, dS = i32,
    table_len = 4194304, kv_total = 4194304, maxLen = 1048576 }
instance setup_swa_decode { max_context_len = 131072, bs = 64, dP = i64, dL = i64, hasStart = true, dS = i64,
    table_len = 8388608, kv_total = 262208, maxLen = 131072 }
instance setup_start_i32 { max_context_len = 8192, bs = 32, dP = i64, dL = i32, hasStart = true, dS = i32,
    table_len = 1048576, kv_total = 262144, maxLen = 8192 }

witness setup_mixed_dtypes
```
