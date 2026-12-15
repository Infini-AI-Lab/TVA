# `chunk_cumsum_f32`: chunk-local cumulative sum, fla

Every covered launch ends normally; for every sequence `n` (a row of a fixed-length batch, or `[cu_seqlens[n], cu_seqlens[n+1])` of a variable-length one), position `p` in it and head `h`, `o[p, h]` is a `float32` value which, when the element is in range (the summed gates finite, `A = sum |s| <= 2^126`, and with a scale (a finite double) `|sigma32| * A <= 2^126`), is finite and within `tol` of `sigma * S`, `S` the exact sum of `s[q, h]` over the chunk's lanes up to `p` (forward) or from `p` (reverse); every other byte is unchanged.

The kernel is `chunk_local_cumsum_scalar_kernel` of `source/chunk_cumsum.py`; `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.ChunkCumsum.claim` in `Claim.lean`.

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
spec chunk_cumsum_f32
  "Every covered launch ends normally; for every sequence `n` (a row of a fixed-length batch, or `[cu_seqlens[n],
   cu_seqlens[n+1])` of a variable-length one), position `p` in it and head `h`, `o[p, h]` is a `float32` value
   which, when the element is in range (the summed gates finite, `A = sum |s| <= 2^126`, and with a scale (a finite double) `|sigma32| * A
   <= 2^126`), is finite and within `tol` of `sigma * S`, `S` the exact sum of `s[q, h]` over the chunk's lanes up to
   `p` (forward) or from `p` (reverse); every other byte is unchanged."
title "chunk-local cumulative sum, fla"
namespace Claims.ChunkCumsum
source "source/chunk_cumsum.py" kernel "chunk_local_cumsum_scalar_kernel"

param varlen : bool     "`IS_VARLEN = cu_seqlens is not None`"
param B : const         "`B = g.shape[0]` (`1` on a variable-length launch)"
param T : int32         "`T = g.shape[1]`"
param H : const         "`H = g.shape[2]`"
param BT : const        "`BT = chunk_size`"
param reverse : bool    "`REVERSE = reverse`"
param hasScale : bool   "`HAS_SCALE = scale is not None`"
param scale : double    "`scale` (the Python float; unused when `hasScale` is false)"
param idx_t : dtype {i32, i64}  "the tables' dtype (`cu_seqlens`'s; `chunk_indices` carries it)"
param N : nat           "variable length: the number of sequences (`cu_seqlens` has `N + 1` entries)"
param NT : nat          "variable length: the number of rows `NT = len(chunk_indices)`"

tensor s : f32[B * T, H] in                          "`s = g`, contiguous `[B, T, H]`: element `(b*T + t, h)`"
tensor o : f32[B * T, H] inout                       "`o`, contiguous `[B, T, H]`, written at the sequences' positions"
tensor cu_seqlens : idx_t[N + 1] in when varlen      "variable length: `cu_seqlens`"
tensor chunk_indices : idx_t[NT, 2] in when varlen   "variable length: `chunk_indices`, `[NT, 2]` contiguous"

let nt := if varlen then NT else cdiv(T, BT)
  "the number of chunks: `NT = len(chunk_indices)` (variable length) or `cdiv(T, BT)`"

launch chunk_local_cumsum_scalar_kernel(s, o, scale, if varlen then some(cu_seqlens) else none,
    if varlen then some(chunk_indices) else none, T, B, H, BT, reverse, hasScale, varlen, 0)
  grid (nt * B * H)
  blocks [[BT]]
  num_warps = 2
translate style same_dtype = "convert"

require B_pos : 0 < B                        "at least one batch row"
require H_pos : 0 < H                        "at least one head"
require BH_lt : B * H < 2^31                 "the compile-time divisor `B * H` is an `int32`-range constant"
require T_le : T <= 2^22                     "`T` is a context length"
require B_le : B <= 8192                     "`B`, the batch rows, is a batch size"
require varlen_B : varlen -> B == 1          "variable length: `B = 1` (the entry point asserts it)"
require N_le : varlen -> N <= 8192           "variable length: `N`, the sequences, is a batch size"

def cu(i : nat) : int := cu_seqlens[i]       "`cu_seqlens[i]`"
def seqat(r : nat) : int := chunk_indices[r, 0]   "`chunk_indices[r, 0]`: the sequence"
def chkat(r : nat) : int := chunk_indices[r, 1]   "`chunk_indices[r, 1]`: the chunk within it"
let nseq := if varlen then N else B          "the number of sequences: `N`, or the rows of a fixed-length batch"
def lo(n : nat) : nat := if varlen then nat(cu(n)) else n * T
  "sequence `n`'s first position of the flat time axis (`b*T + t` for row `b`)"
def hi(n : nat) : nat := if varlen then nat(cu(n + 1)) else n * T + T   "one past sequence `n`'s last position"
def cstart(n : nat, p : nat) : nat := lo(n) + (nat(p - lo(n)) // BT) * BT
  "the start of position `p`'s chunk, chunks of `BT` counted from the sequence's start"
def rlo(n : nat, p : nat) : nat := if reverse then p else cstart(n, p)   "the first position summed at `p`"
def rhi(n : nat, p : nat) : nat := if reverse then min(cstart(n, p) + BT, hi(n)) else p + 1
  "one past the last position summed at `p`: the chunk's end (reverse) or `p` (forward)"
def refsum(n : nat, p : nat, h : nat) : real := sum(q in rlo(n, p)..rhi(n, p): s[q, h])
  "the exact chunk-local cumulative sum at `(p, h)`"
def abssum(n : nat, p : nat, h : nat) : real := sum(q in rlo(n, p)..rhi(n, p): |s[q, h]|)
  "the sum of its terms' magnitudes"
def depth(n : nat, p : nat) : int := if reverse then cstart(n, p) + BT - 1 - p else p - cstart(n, p)
  "the additions the scan does along `p`'s leaves, less one: it combines `depth + 1` lanes at `p`"
let sig := if hasScale then scale else 1       "the host's scale, or `1`"
let sig32 := if hasScale then f32(scale) else 1  "its `float32` value, as the kernel receives it, or `1`"
def inrange(n : nat, p : nat, h : nat) : prop :=
    (forall q in rlo(n, p)..rhi(n, p): finite(s[q, h])) and abssum(n, p, h) <= 2^126 and
    (hasScale -> |sig| <= maxval(f64) and |sig32| * abssum(n, p, h) <= 2^126)
  "the element is in range: its terms are finite, `sum |s| <= 2^126`, and with a scale the double is finite (`|sigma| <= maxval(f64)`: the language has no `finite` of a double) and `|sigma32| * sum |s| <= 2^126`"
def tol(n : nat, p : nat, h : nat) : real :=
    ((depth(n, p) + 1) * 2^-23) * (|sig32| * abssum(n, p, h)) + |sig - sig32| * abssum(n, p, h)
      + 2^-128 * (1 + |sig32|)
  "the tolerance: `(depth + 1) * 2^-23` relative to `|sigma32| * A`, the scale's own conversion `|sigma - sigma32| * A`, and an absolute floor"

assume tables : varlen -> (0 <= cu(0) and (forall i < N: cu(i) <= cu(i + 1)) and cu(N) <= T and
    (forall r < NT: 0 <= seqat(r) and seqat(r) < N and 0 <= chkat(r) and
        chkat(r) * BT < cu(nat(seqat(r)) + 1) - cu(nat(seqat(r)))) and
    (forall r < NT, r2 < NT: r != r2 -> not (seqat(r) == seqat(r2) and chkat(r) == chkat(r2))) and
    (forall n < N, c < T: c * BT < cu(n + 1) - cu(n) ->
        exists r < NT: seqat(r) == n and chkat(r) == c))
  "the tables as `prepare_chunk_indices` builds them: `cu_seqlens` nonnegative, nondecreasing and at most `T`; each row of `chunk_indices` names a sequence and a chunk that starts inside it; rows are distinct; every such chunk has a row"

writes o[lo(n) + q, h] for n < nseq, q < T, h < H if q < hi(n) - lo(n)
  "every position of every sequence, every head"

ensure scan : forall n < nseq: forall p in lo(n)..hi(n): forall h < H:
    inrange(n, p, h) -> finite(o[p, h]) and |o[p, h] - sig * refsum(n, p, h)| <= tol(n, p, h)
  "in range, a finite value within `tol` of `sigma * S`"

gen cu_seqlens := "np.concatenate([[0], np.cumsum([(((NT // N) + (1 if i < NT % N else 0)) - 1) * BT + max(1, min(BT, (T - (NT - N) * BT) // N)) for i in range(N)])]) if varlen else np.zeros(shape, dtype=np.int64)"
gen chunk_indices := "np.array([[n, c] for n in range(N) for c in range(-(-(cu_seqlens[n + 1] - cu_seqlens[n]) // BT))] or [[0, 0]]).reshape(shape) if varlen else np.zeros(shape, dtype=np.int64)"

instance setup_fixed_1x63x1_bt16_fwd_noscale { varlen = false, B = 1, T = 63, H = 1, BT = 16, reverse = false, hasScale = false, scale = 0.0, idx_t = i32, N = 0, NT = 0 }
instance setup_fixed_1x63x1_bt16_fwd_scale { varlen = false, B = 1, T = 63, H = 1, BT = 16, reverse = false, hasScale = true, scale = 1.4426950216, idx_t = i32, N = 0, NT = 0 }
instance setup_fixed_1x63x1_bt16_rev_noscale { varlen = false, B = 1, T = 63, H = 1, BT = 16, reverse = true, hasScale = false, scale = 0.0, idx_t = i32, N = 0, NT = 0 }
instance setup_fixed_1x63x1_bt16_rev_scale { varlen = false, B = 1, T = 63, H = 1, BT = 16, reverse = true, hasScale = true, scale = 1.4426950216, idx_t = i32, N = 0, NT = 0 }
instance setup_fixed_2x500x4_bt32_fwd_noscale { varlen = false, B = 2, T = 500, H = 4, BT = 32, reverse = false, hasScale = false, scale = 0.0, idx_t = i32, N = 0, NT = 0 }
instance setup_fixed_2x500x4_bt32_fwd_scale { varlen = false, B = 2, T = 500, H = 4, BT = 32, reverse = false, hasScale = true, scale = 1.4426950216, idx_t = i32, N = 0, NT = 0 }
instance setup_fixed_2x500x4_bt32_rev_noscale { varlen = false, B = 2, T = 500, H = 4, BT = 32, reverse = true, hasScale = false, scale = 0.0, idx_t = i32, N = 0, NT = 0 }
instance setup_fixed_2x500x4_bt32_rev_scale { varlen = false, B = 2, T = 500, H = 4, BT = 32, reverse = true, hasScale = true, scale = 1.4426950216, idx_t = i32, N = 0, NT = 0 }
instance setup_fixed_2x1000x5_bt64_fwd_noscale { varlen = false, B = 2, T = 1000, H = 5, BT = 64, reverse = false, hasScale = false, scale = 0.0, idx_t = i32, N = 0, NT = 0 }
instance setup_fixed_2x1000x5_bt64_fwd_scale { varlen = false, B = 2, T = 1000, H = 5, BT = 64, reverse = false, hasScale = true, scale = 1.4426950216, idx_t = i32, N = 0, NT = 0 }
instance setup_fixed_2x1000x5_bt64_rev_noscale { varlen = false, B = 2, T = 1000, H = 5, BT = 64, reverse = true, hasScale = false, scale = 0.0, idx_t = i32, N = 0, NT = 0 }
instance setup_fixed_2x1000x5_bt64_rev_scale { varlen = false, B = 2, T = 1000, H = 5, BT = 64, reverse = true, hasScale = true, scale = 1.4426950216, idx_t = i32, N = 0, NT = 0 }
instance setup_fixed_3x1024x6_bt64_fwd_noscale { varlen = false, B = 3, T = 1024, H = 6, BT = 64, reverse = false, hasScale = false, scale = 0.0, idx_t = i32, N = 0, NT = 0 }
instance setup_fixed_3x1024x6_bt64_fwd_scale { varlen = false, B = 3, T = 1024, H = 6, BT = 64, reverse = false, hasScale = true, scale = 1.4426950216, idx_t = i32, N = 0, NT = 0 }
instance setup_fixed_3x1024x6_bt64_rev_noscale { varlen = false, B = 3, T = 1024, H = 6, BT = 64, reverse = true, hasScale = false, scale = 0.0, idx_t = i32, N = 0, NT = 0 }
instance setup_fixed_3x1024x6_bt64_rev_scale { varlen = false, B = 3, T = 1024, H = 6, BT = 64, reverse = true, hasScale = true, scale = 1.4426950216, idx_t = i32, N = 0, NT = 0 }
instance setup_fixed_4x2048x8_bt128_fwd_noscale { varlen = false, B = 4, T = 2048, H = 8, BT = 128, reverse = false, hasScale = false, scale = 0.0, idx_t = i32, N = 0, NT = 0 }
instance setup_fixed_4x2048x8_bt128_fwd_scale { varlen = false, B = 4, T = 2048, H = 8, BT = 128, reverse = false, hasScale = true, scale = 1.4426950216, idx_t = i32, N = 0, NT = 0 }
instance setup_fixed_4x2048x8_bt128_rev_noscale { varlen = false, B = 4, T = 2048, H = 8, BT = 128, reverse = true, hasScale = false, scale = 0.0, idx_t = i32, N = 0, NT = 0 }
instance setup_fixed_4x2048x8_bt128_rev_scale { varlen = false, B = 4, T = 2048, H = 8, BT = 128, reverse = true, hasScale = true, scale = 1.4426950216, idx_t = i32, N = 0, NT = 0 }
instance setup_varlen_15x2_bt16_n1_fwd_noscale_i32 { varlen = true, B = 1, T = 15, H = 2, BT = 16, reverse = false, hasScale = false, scale = 0.0, idx_t = i32, N = 1, NT = 1 }
instance setup_varlen_15x2_bt16_n1_fwd_noscale_i64 { varlen = true, B = 1, T = 15, H = 2, BT = 16, reverse = false, hasScale = false, scale = 0.0, idx_t = i64, N = 1, NT = 1 }
instance setup_varlen_15x2_bt16_n1_fwd_scale_i32 { varlen = true, B = 1, T = 15, H = 2, BT = 16, reverse = false, hasScale = true, scale = 1.4426950216, idx_t = i32, N = 1, NT = 1 }
instance setup_varlen_15x2_bt16_n1_fwd_scale_i64 { varlen = true, B = 1, T = 15, H = 2, BT = 16, reverse = false, hasScale = true, scale = 1.4426950216, idx_t = i64, N = 1, NT = 1 }
instance setup_varlen_15x2_bt16_n1_rev_noscale_i32 { varlen = true, B = 1, T = 15, H = 2, BT = 16, reverse = true, hasScale = false, scale = 0.0, idx_t = i32, N = 1, NT = 1 }
instance setup_varlen_15x2_bt16_n1_rev_noscale_i64 { varlen = true, B = 1, T = 15, H = 2, BT = 16, reverse = true, hasScale = false, scale = 0.0, idx_t = i64, N = 1, NT = 1 }
instance setup_varlen_15x2_bt16_n1_rev_scale_i32 { varlen = true, B = 1, T = 15, H = 2, BT = 16, reverse = true, hasScale = true, scale = 1.4426950216, idx_t = i32, N = 1, NT = 1 }
instance setup_varlen_15x2_bt16_n1_rev_scale_i64 { varlen = true, B = 1, T = 15, H = 2, BT = 16, reverse = true, hasScale = true, scale = 1.4426950216, idx_t = i64, N = 1, NT = 1 }
instance setup_varlen_15x2_bt32_n1_fwd_noscale_i32 { varlen = true, B = 1, T = 15, H = 2, BT = 32, reverse = false, hasScale = false, scale = 0.0, idx_t = i32, N = 1, NT = 1 }
instance setup_varlen_15x2_bt32_n1_fwd_noscale_i64 { varlen = true, B = 1, T = 15, H = 2, BT = 32, reverse = false, hasScale = false, scale = 0.0, idx_t = i64, N = 1, NT = 1 }
instance setup_varlen_15x2_bt32_n1_fwd_scale_i32 { varlen = true, B = 1, T = 15, H = 2, BT = 32, reverse = false, hasScale = true, scale = 1.4426950216, idx_t = i32, N = 1, NT = 1 }
instance setup_varlen_15x2_bt32_n1_fwd_scale_i64 { varlen = true, B = 1, T = 15, H = 2, BT = 32, reverse = false, hasScale = true, scale = 1.4426950216, idx_t = i64, N = 1, NT = 1 }
instance setup_varlen_15x2_bt32_n1_rev_noscale_i32 { varlen = true, B = 1, T = 15, H = 2, BT = 32, reverse = true, hasScale = false, scale = 0.0, idx_t = i32, N = 1, NT = 1 }
instance setup_varlen_15x2_bt32_n1_rev_noscale_i64 { varlen = true, B = 1, T = 15, H = 2, BT = 32, reverse = true, hasScale = false, scale = 0.0, idx_t = i64, N = 1, NT = 1 }
instance setup_varlen_15x2_bt32_n1_rev_scale_i32 { varlen = true, B = 1, T = 15, H = 2, BT = 32, reverse = true, hasScale = true, scale = 1.4426950216, idx_t = i32, N = 1, NT = 1 }
instance setup_varlen_15x2_bt32_n1_rev_scale_i64 { varlen = true, B = 1, T = 15, H = 2, BT = 32, reverse = true, hasScale = true, scale = 1.4426950216, idx_t = i64, N = 1, NT = 1 }
instance setup_varlen_1000x3_bt64_n3_fwd_noscale_i32 { varlen = true, B = 1, T = 1000, H = 3, BT = 64, reverse = false, hasScale = false, scale = 0.0, idx_t = i32, N = 3, NT = 16 }
instance setup_varlen_1000x3_bt64_n3_fwd_noscale_i64 { varlen = true, B = 1, T = 1000, H = 3, BT = 64, reverse = false, hasScale = false, scale = 0.0, idx_t = i64, N = 3, NT = 16 }
instance setup_varlen_1000x3_bt64_n3_fwd_scale_i32 { varlen = true, B = 1, T = 1000, H = 3, BT = 64, reverse = false, hasScale = true, scale = 1.4426950216, idx_t = i32, N = 3, NT = 16 }
instance setup_varlen_1000x3_bt64_n3_fwd_scale_i64 { varlen = true, B = 1, T = 1000, H = 3, BT = 64, reverse = false, hasScale = true, scale = 1.4426950216, idx_t = i64, N = 3, NT = 16 }
instance setup_varlen_1000x3_bt64_n3_rev_noscale_i32 { varlen = true, B = 1, T = 1000, H = 3, BT = 64, reverse = true, hasScale = false, scale = 0.0, idx_t = i32, N = 3, NT = 16 }
instance setup_varlen_1000x3_bt64_n3_rev_noscale_i64 { varlen = true, B = 1, T = 1000, H = 3, BT = 64, reverse = true, hasScale = false, scale = 0.0, idx_t = i64, N = 3, NT = 16 }
instance setup_varlen_1000x3_bt64_n3_rev_scale_i32 { varlen = true, B = 1, T = 1000, H = 3, BT = 64, reverse = true, hasScale = true, scale = 1.4426950216, idx_t = i32, N = 3, NT = 16 }
instance setup_varlen_1000x3_bt64_n3_rev_scale_i64 { varlen = true, B = 1, T = 1000, H = 3, BT = 64, reverse = true, hasScale = true, scale = 1.4426950216, idx_t = i64, N = 3, NT = 16 }
instance setup_varlen_2000x4_bt64_n5_fwd_noscale_i32 { varlen = true, B = 1, T = 2000, H = 4, BT = 64, reverse = false, hasScale = false, scale = 0.0, idx_t = i32, N = 5, NT = 35 }
instance setup_varlen_2000x4_bt64_n5_fwd_noscale_i64 { varlen = true, B = 1, T = 2000, H = 4, BT = 64, reverse = false, hasScale = false, scale = 0.0, idx_t = i64, N = 5, NT = 35 }
instance setup_varlen_2000x4_bt64_n5_fwd_scale_i32 { varlen = true, B = 1, T = 2000, H = 4, BT = 64, reverse = false, hasScale = true, scale = 1.4426950216, idx_t = i32, N = 5, NT = 35 }
instance setup_varlen_2000x4_bt64_n5_fwd_scale_i64 { varlen = true, B = 1, T = 2000, H = 4, BT = 64, reverse = false, hasScale = true, scale = 1.4426950216, idx_t = i64, N = 5, NT = 35 }
instance setup_varlen_2000x4_bt64_n5_rev_noscale_i32 { varlen = true, B = 1, T = 2000, H = 4, BT = 64, reverse = true, hasScale = false, scale = 0.0, idx_t = i32, N = 5, NT = 35 }
instance setup_varlen_2000x4_bt64_n5_rev_noscale_i64 { varlen = true, B = 1, T = 2000, H = 4, BT = 64, reverse = true, hasScale = false, scale = 0.0, idx_t = i64, N = 5, NT = 35 }
instance setup_varlen_2000x4_bt64_n5_rev_scale_i32 { varlen = true, B = 1, T = 2000, H = 4, BT = 64, reverse = true, hasScale = true, scale = 1.4426950216, idx_t = i32, N = 5, NT = 35 }
instance setup_varlen_2000x4_bt64_n5_rev_scale_i64 { varlen = true, B = 1, T = 2000, H = 4, BT = 64, reverse = true, hasScale = true, scale = 1.4426950216, idx_t = i64, N = 5, NT = 35 }
instance setup_varlen_2048x4_bt128_n5_fwd_noscale_i32 { varlen = true, B = 1, T = 2048, H = 4, BT = 128, reverse = false, hasScale = false, scale = 0.0, idx_t = i32, N = 5, NT = 19 }
instance setup_varlen_2048x4_bt128_n5_fwd_noscale_i64 { varlen = true, B = 1, T = 2048, H = 4, BT = 128, reverse = false, hasScale = false, scale = 0.0, idx_t = i64, N = 5, NT = 19 }
instance setup_varlen_2048x4_bt128_n5_fwd_scale_i32 { varlen = true, B = 1, T = 2048, H = 4, BT = 128, reverse = false, hasScale = true, scale = 1.4426950216, idx_t = i32, N = 5, NT = 19 }
instance setup_varlen_2048x4_bt128_n5_fwd_scale_i64 { varlen = true, B = 1, T = 2048, H = 4, BT = 128, reverse = false, hasScale = true, scale = 1.4426950216, idx_t = i64, N = 5, NT = 19 }
instance setup_varlen_2048x4_bt128_n5_rev_noscale_i32 { varlen = true, B = 1, T = 2048, H = 4, BT = 128, reverse = true, hasScale = false, scale = 0.0, idx_t = i32, N = 5, NT = 19 }
instance setup_varlen_2048x4_bt128_n5_rev_noscale_i64 { varlen = true, B = 1, T = 2048, H = 4, BT = 128, reverse = true, hasScale = false, scale = 0.0, idx_t = i64, N = 5, NT = 19 }
instance setup_varlen_2048x4_bt128_n5_rev_scale_i32 { varlen = true, B = 1, T = 2048, H = 4, BT = 128, reverse = true, hasScale = true, scale = 1.4426950216, idx_t = i32, N = 5, NT = 19 }
instance setup_varlen_2048x4_bt128_n5_rev_scale_i64 { varlen = true, B = 1, T = 2048, H = 4, BT = 128, reverse = true, hasScale = true, scale = 1.4426950216, idx_t = i64, N = 5, NT = 19 }
instance setup_varlen_1x32_bt64_n1_fwd_noscale_i32 { varlen = true, B = 1, T = 1, H = 32, BT = 64, reverse = false, hasScale = false, scale = 0.0, idx_t = i32, N = 1, NT = 1 }
instance setup_varlen_1x32_bt64_n1_fwd_noscale_i64 { varlen = true, B = 1, T = 1, H = 32, BT = 64, reverse = false, hasScale = false, scale = 0.0, idx_t = i64, N = 1, NT = 1 }
instance setup_varlen_1x32_bt64_n1_fwd_scale_i32 { varlen = true, B = 1, T = 1, H = 32, BT = 64, reverse = false, hasScale = true, scale = 1.4426950216, idx_t = i32, N = 1, NT = 1 }
instance setup_varlen_1x32_bt64_n1_fwd_scale_i64 { varlen = true, B = 1, T = 1, H = 32, BT = 64, reverse = false, hasScale = true, scale = 1.4426950216, idx_t = i64, N = 1, NT = 1 }
instance setup_varlen_1x32_bt64_n1_rev_noscale_i32 { varlen = true, B = 1, T = 1, H = 32, BT = 64, reverse = true, hasScale = false, scale = 0.0, idx_t = i32, N = 1, NT = 1 }
instance setup_varlen_1x32_bt64_n1_rev_noscale_i64 { varlen = true, B = 1, T = 1, H = 32, BT = 64, reverse = true, hasScale = false, scale = 0.0, idx_t = i64, N = 1, NT = 1 }
instance setup_varlen_1x32_bt64_n1_rev_scale_i32 { varlen = true, B = 1, T = 1, H = 32, BT = 64, reverse = true, hasScale = true, scale = 1.4426950216, idx_t = i32, N = 1, NT = 1 }
instance setup_varlen_1x32_bt64_n1_rev_scale_i64 { varlen = true, B = 1, T = 1, H = 32, BT = 64, reverse = true, hasScale = true, scale = 1.4426950216, idx_t = i64, N = 1, NT = 1 }
instance setup_varlen_65536x32_bt64_n6_fwd_noscale_i32 { varlen = true, B = 1, T = 65536, H = 32, BT = 64, reverse = false, hasScale = false, scale = 0.0, idx_t = i32, N = 6, NT = 1027 }
instance setup_varlen_65536x32_bt64_n6_fwd_noscale_i64 { varlen = true, B = 1, T = 65536, H = 32, BT = 64, reverse = false, hasScale = false, scale = 0.0, idx_t = i64, N = 6, NT = 1027 }
instance setup_varlen_65536x32_bt64_n6_fwd_scale_i32 { varlen = true, B = 1, T = 65536, H = 32, BT = 64, reverse = false, hasScale = true, scale = 1.4426950216, idx_t = i32, N = 6, NT = 1027 }
instance setup_varlen_65536x32_bt64_n6_fwd_scale_i64 { varlen = true, B = 1, T = 65536, H = 32, BT = 64, reverse = false, hasScale = true, scale = 1.4426950216, idx_t = i64, N = 6, NT = 1027 }
instance setup_varlen_65536x32_bt64_n6_rev_noscale_i32 { varlen = true, B = 1, T = 65536, H = 32, BT = 64, reverse = true, hasScale = false, scale = 0.0, idx_t = i32, N = 6, NT = 1027 }
instance setup_varlen_65536x32_bt64_n6_rev_noscale_i64 { varlen = true, B = 1, T = 65536, H = 32, BT = 64, reverse = true, hasScale = false, scale = 0.0, idx_t = i64, N = 6, NT = 1027 }
instance setup_varlen_65536x32_bt64_n6_rev_scale_i32 { varlen = true, B = 1, T = 65536, H = 32, BT = 64, reverse = true, hasScale = true, scale = 1.4426950216, idx_t = i32, N = 6, NT = 1027 }
instance setup_varlen_65536x32_bt64_n6_rev_scale_i64 { varlen = true, B = 1, T = 65536, H = 32, BT = 64, reverse = true, hasScale = true, scale = 1.4426950216, idx_t = i64, N = 6, NT = 1027 }

witness setup_fixed_1x63x1_bt16_fwd_noscale
```
