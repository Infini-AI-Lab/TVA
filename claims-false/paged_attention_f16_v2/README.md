# `paged_attention_f16_v2`: paged attention, decode phase

Every covered launch ends normally; every element `(s, h, e)` of `out` holds a `float16` value; when the sequence's values are covered (`SeqVals`: at least one token, `q`'s row and the sequence's keys and values finite, every `|v| <= 2^15`, every `scale * sum_e |q*k| <= 2^10`), it is finite and, for every `X <= 2^10` bounding the sequence's scaled score magnitudes, within `tolA(T, X) * (attnAbs + |attnRef|) + 2^-11 |attnRef| + 2^-24` of the exact attention over the tokens `t < seq_lens[s]` (keys and values read through `block_tables`, weights `exp(scale * q.k)`); every other byte is unchanged.

The kernel is `paged_attention_kernel` of `source/paged_attention.py` (lines 30-72); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.PagedAttentionV2.claim` in `Claim.lean`.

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
spec paged_attention_f16_v2
  "Every covered launch ends normally; every element `(s, h, e)` of `out` holds a `float16` value; when the
   sequence's values are covered (`SeqVals`: at least one token, `q`'s row and the sequence's keys and values
   finite, every `|v| <= 2^15`, every `scale * sum_e |q*k| <= 2^10`), it is finite and, for every `X <= 2^10`
   bounding the sequence's scaled score magnitudes, within `tolA(T, X) * (attnAbs + |attnRef|) + 2^-11 |attnRef|
   + 2^-24` of the exact attention over the tokens `t < seq_lens[s]` (keys and values read through
   `block_tables`, weights `exp(scale * q.k)`); every other byte is unchanged."
title "paged attention, decode phase"
namespace Claims.PagedAttentionV2
source "source/paged_attention.py" lines "30-72" kernel "paged_attention_kernel"

param num_seqs : nat       "`num_seqs` (`q.shape[0]`): the grid's `x`"
param num_heads : nat      "`num_heads` (`q.shape[1]`): the grid's `y`"
param num_kv_heads : nat   "`num_kv_heads` (`k_cache.shape[2]`)"
param HEAD_DIM : const     "`HEAD_DIM` (`q.shape[2]`, equal to `k_cache.shape[3]`)"
param PAGE_SIZE : const    "`PAGE_SIZE` (`k_cache.shape[1]`)"
param QUERIES_PER_KV : const  "`QUERIES_PER_KV = num_heads // num_kv_heads`"
param num_pages : nat      "`num_pages` (`k_cache.shape[0]`)"
param max_pages : nat      "`max_pages` (`block_tables.shape[1]`)"
param scale : double       "the Python `float` (the host passes `head_dim ** -0.5`)"
param stride_qs, stride_qh : int32  "`q.stride(0)`, `q.stride(1)`"
param stride_kp, stride_kt, stride_kh : int32  "`k_cache.stride(0)`, `(1)`, `(2)` (also `v_cache`'s)"
param stride_bs : int32    "`block_tables.stride(0)`"
param stride_os, stride_oh : int32  "`out.stride(0)`, `out.stride(1)`"

tensor q : f16[num_seqs, num_heads, HEAD_DIM] strides [stride_qs, stride_qh, 1] in  "`q`"
tensor k_cache : f16[num_pages, PAGE_SIZE, num_kv_heads, HEAD_DIM] strides [stride_kp, stride_kt, stride_kh, 1] in
  "`k_cache`"
tensor v_cache : f16[num_pages, PAGE_SIZE, num_kv_heads, HEAD_DIM] strides [stride_kp, stride_kt, stride_kh, 1] in
  "`v_cache`: the strides of `k_cache`"
tensor block_tables : i32[num_seqs, max_pages] strides [stride_bs, 1] in  "`block_tables`"
tensor seq_lens : i32[num_seqs] in  "`seq_lens`, contiguous"
tensor out : f16[num_seqs, num_heads, HEAD_DIM] strides [stride_os, stride_oh, 1] out  "`out`"

launch paged_attention_kernel(out, q, k_cache, v_cache, block_tables, seq_lens, scale, stride_qs, stride_qh,
    stride_kp, stride_kt, stride_kh, stride_bs, stride_os, stride_oh, QUERIES_PER_KV, PAGE_SIZE, HEAD_DIM)
  grid (num_seqs, num_heads)
  blocks [[PAGE_SIZE], [HEAD_DIM], [PAGE_SIZE, 1], [1, HEAD_DIM], [PAGE_SIZE, HEAD_DIM]]
  num_warps = 4

omit grid_y "the mutation: the grid's axis 1 (`num_heads`) may reach CUDA's limit `2^16` and beyond"

require kv_pos : 0 < num_kv_heads                         "`num_kv_heads >= 1`"
require kv_dvd : QUERIES_PER_KV * num_kv_heads == num_heads
  "`QUERIES_PER_KV = num_heads // num_kv_heads` and `num_heads % num_kv_heads == 0` (the host asserts it)"
require seqs_le : num_seqs <= 8192  "`num_seqs`, the decode batch's sequences, is a batch size"
require head_dim : pow2(HEAD_DIM) and HEAD_DIM <= 256  "`HEAD_DIM` is a power of two, at most `256`"
require page_size : pow2(PAGE_SIZE) and PAGE_SIZE <= 256  "`PAGE_SIZE` is a power of two, at most `256`"
require max_pages_le : max_pages <= 2^16  "at most `2^16` pages per sequence: keeps the tolerance meaningful"
require prods_qs : (num_seqs - 1) * stride_qs < 2^31  "the `int32` product `seq * stride_qs` does not wrap"
require prods_qh : (num_heads - 1) * stride_qh < 2^31  "the `int32` product `head * stride_qh` does not wrap"
require prods_os : (num_seqs - 1) * stride_os < 2^31  "the `int32` product `seq * stride_os` does not wrap"
require prods_oh : (num_heads - 1) * stride_oh < 2^31  "the `int32` product `head * stride_oh` does not wrap"
require prods_bs : (num_seqs - 1) * stride_bs < 2^31  "the `int32` product `seq * stride_bs` does not wrap"
require prods_kt : (PAGE_SIZE - 1) * stride_kt < 2^31  "the `int32` product `offs_t * stride_kt` does not wrap"
require prods_kh : (num_kv_heads - 1) * stride_kh < 2^31  "the `int32` product `kv_head * stride_kh` does not wrap"
require scale_range : forall z < 1: 2^-64 <= scale and scale <= 2^64
  "`scale` is in `[2^-64, 2^64]` (the host passes `head_dim ** -0.5`); written under a vacuous `forall` so that the generated instance proofs close the double's finiteness by `decide`"

def seqLen(s : nat) : nat := nat(seq_lens[s])  "sequence `s`'s length, `seq_lens[s]`"
def nblocks(s : nat) : nat := cdiv(seqLen(s), PAGE_SIZE)
  "the number of pages the kernel visits for sequence `s`: `cdiv(seq_lens[s], PAGE_SIZE)`"
def pageOf(s : nat, t : nat) : nat := nat(block_tables[s, t // PAGE_SIZE])
  "the page that holds token `t` of sequence `s`: `block_tables[s, t // PAGE_SIZE]`"
def score(s : nat, h : nat, t : nat) : real :=
  sum(e < HEAD_DIM: q[s, h, e] * k_cache[pageOf(s, t), t % PAGE_SIZE, h // QUERIES_PER_KV, e])
  "the exact score `q[s, h] . k[token t]` of the input values"
def scoreAbs(s : nat, h : nat, t : nat) : real :=
  sum(e < HEAD_DIM: |q[s, h, e] * k_cache[pageOf(s, t), t % PAGE_SIZE, h // QUERIES_PER_KV, e]|)
  "the score's magnitude `sum_e |q * k|`, which the score's rounding errors are relative to"
def SeqVals(s : nat, h : nat) : prop :=
  1 <= seqLen(s) and
  (forall e < HEAD_DIM: finite(q[s, h, e])) and
  (forall t < seqLen(s), e < HEAD_DIM:
    finite(k_cache[pageOf(s, t), t % PAGE_SIZE, h // QUERIES_PER_KV, e]) and
    finite(v_cache[pageOf(s, t), t % PAGE_SIZE, h // QUERIES_PER_KV, e]) and
    |v_cache[pageOf(s, t), t % PAGE_SIZE, h // QUERIES_PER_KV, e]| <= 2^15) and
  (forall t < seqLen(s): scale * scoreAbs(s, h, t) <= 2^10)
  "the values of sequence `s` and head `h` are covered: a token, finite `q`, `k`, `v`, `|v| <= 2^15`, and every scaled score magnitude at most `2^10`"
def weight(s : nat, h : nat, t : nat) : real := exp(scale * score(s, h, t))
  "the exact softmax weight of token `t`, unnormalised: `exp(scale * score)`"
def attnRef(s : nat, h : nat, e : nat) : real :=
  sum(t < seqLen(s): weight(s, h, t) * v_cache[pageOf(s, t), t % PAGE_SIZE, h // QUERIES_PER_KV, e]) /
    sum(t < seqLen(s): weight(s, h, t))
  "the exact attention output: `sum_t w_t * v[token t, e] / sum_t w_t` over the sequence's tokens"
def attnAbs(s : nat, h : nat, e : nat) : real :=
  sum(t < seqLen(s): weight(s, h, t) * |v_cache[pageOf(s, t), t % PAGE_SIZE, h // QUERIES_PER_KV, e]|) /
    sum(t < seqLen(s): weight(s, h, t))
  "the same weighted mean of `|v|`: the scale of the output's tolerance"
def tolA(T : nat, X : real) : real := (9 * T / 8 + 8 * X + 8) / 2^21
  "the output's tolerance relative to `attnAbs + |attnRef|`: `(9 T / 8 + 8 X + 8) * 2^-21`"

assume seq_ok : forall s < num_seqs:
    0 <= seq_lens[s] and seq_lens[s] <= max_pages * PAGE_SIZE and seq_lens[s] <= 2^22 and
    forall j < max_pages: j * PAGE_SIZE < seq_lens[s] -> 0 <= block_tables[s, j] and block_tables[s, j] < num_pages
  "each sequence's length is in `[0, max_pages * PAGE_SIZE]` and at most `2^22` tokens, and each block-table entry the kernel reads is a page below `num_pages` (pages need not be distinct)"

ensure attn : forall s < num_seqs, h < num_heads, e < HEAD_DIM:
    SeqVals(s, h) ->
      finite(out[s, h, e]) and
      forall X in real: X <= 2^10 -> (forall t < seqLen(s): scale * scoreAbs(s, h, t) <= X) ->
        |out[s, h, e] - attnRef(s, h, e)| <=
          tolA(nblocks(s), X) * (attnAbs(s, h, e) + |attnRef(s, h, e)|) + 2^-11 * |attnRef(s, h, e)| + 2^-24
  "a finite value within the tolerance of the exact attention, for every bound `X` of the scaled score magnitudes"

instance setup_t1 { num_seqs = 7, num_heads = 32, num_kv_heads = 8, HEAD_DIM = 128, PAGE_SIZE = 16, QUERIES_PER_KV = 4,
    num_pages = 395, max_pages = 256, scale = 0.08838834764831845, stride_qs = 4096, stride_qh = 128, stride_kp = 16384,
    stride_kt = 1024, stride_kh = 128, stride_bs = 256, stride_os = 4096, stride_oh = 128 }
instance setup_t2 { num_seqs = 3, num_heads = 8, num_kv_heads = 8, HEAD_DIM = 64, PAGE_SIZE = 16, QUERIES_PER_KV = 1,
    num_pages = 184, max_pages = 129, scale = 0.125, stride_qs = 512, stride_qh = 64, stride_kp = 8192,
    stride_kt = 512, stride_kh = 64, stride_bs = 129, stride_os = 512, stride_oh = 64 }
instance setup_t3 { num_seqs = 4, num_heads = 16, num_kv_heads = 2, HEAD_DIM = 128, PAGE_SIZE = 32, QUERIES_PER_KV = 8,
    num_pages = 310, max_pages = 256, scale = 0.08838834764831845, stride_qs = 2048, stride_qh = 128, stride_kp = 8192,
    stride_kt = 256, stride_kh = 128, stride_bs = 256, stride_os = 2048, stride_oh = 128 }
instance setup_bigcache { num_seqs = 7, num_heads = 32, num_kv_heads = 8, HEAD_DIM = 128, PAGE_SIZE = 16, QUERIES_PER_KV = 4,
    num_pages = 131136, max_pages = 256, scale = 0.08838834764831845, stride_qs = 4096, stride_qh = 128, stride_kp = 16384,
    stride_kt = 1024, stride_kh = 128, stride_bs = 256, stride_os = 4096, stride_oh = 128 }
instance setup_page1 { num_seqs = 4, num_heads = 8, num_kv_heads = 2, HEAD_DIM = 128, PAGE_SIZE = 1, QUERIES_PER_KV = 4,
    num_pages = 5150, max_pages = 4097, scale = 0.08838834764831845, stride_qs = 1024, stride_qh = 128, stride_kp = 256,
    stride_kt = 256, stride_kh = 128, stride_bs = 4097, stride_os = 1024, stride_oh = 128 }

gen seq_lens := "rng.integers(1, max_pages * PAGE_SIZE + 1, shape)"
  "lengths from one token to a full table"
gen block_tables := "rng.integers(0, num_pages, shape)"  "any page"
```
