# `rotary_varlen_bf16`: rotary position embedding over variable-length batches, fla

Every covered launch ends normally; for every sequence `n` (a row of a padded batch, or `[cu_seqlens[n], cu_seqlens[n+1])` of a packed one), token `l` of it, head `h` and rotated channel `c < 2R`, at position `p = l + offset[n]`: when `p >= 0`, `y[token, h, c]` is a finite `bfloat16` within `2^-8 |ref| + 2^-22 (|a cs| + |b sn|) + 2^-132` of the exact rotation `ref` of the initial values (`a` the channel's own value, `b` its partner's, `cs`, `sn` the table entries of the pair at row `p`); when `p < 0` (left padding under a tensor of offsets) the channel's bytes are unchanged; every other byte is unchanged.

The kernel is `rotary_embedding_kernel` of `source/rotary.py` (lines 63-154); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.RotaryVarlen.claim` in `Claim.lean`.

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
spec rotary_varlen_bf16
  "Every covered launch ends normally; for every sequence `n` (a row of a padded batch, or `[cu_seqlens[n], cu_seqlens[n+1])`
   of a packed one), token `l` of it, head `h` and rotated channel `c < 2R`, at position `p = l + offset[n]`: when
   `p >= 0`, `y[token, h, c]` is a finite `bfloat16` within `2^-8 |ref| + 2^-22 (|a cs| + |b sn|) + 2^-132` of the exact
   rotation `ref` of the initial values (`a` the channel's own value, `b` its partner's, `cs`, `sn` the table entries of
   the pair at row `p`); when `p < 0` (left padding under a tensor of offsets) the channel's bytes are unchanged; every
   other byte is unchanged."
title "rotary position embedding over variable-length batches, fla"
namespace Claims.RotaryVarlen
source "source/rotary.py" lines "63-154" kernel "rotary_embedding_kernel"

param varlen : bool        "`IS_VARLEN = cu_seqlens is not None`"
param offT : bool          "`IS_SEQLEN_OFFSETS_TENSOR`: `seqlen_offsets` is a tensor of one offset per sequence (else one `int`)"
param interleaved : bool   "`INTERLEAVED` (GPT-J `true`, GPT-NeoX `false`)"
param idxD : dtype {i32, i64}   "the dtype of `cu_seqlens` and `chunk_indices` (packed batches)"
param offD : dtype {i32, i64}   "the dtype of the tensor `seqlen_offsets` (`int32` when it is one `int`, where it is not read)"
param B : const            "`B = x.shape[0]`, the grid's axis 1 (`1` for a packed batch)"
param T : int32            "`T = x.shape[1]` (`do_not_specialize`: a runtime `int32`; the packed batch's total tokens)"
param H : const            "`H = x.shape[2]`, the grid's axis 2"
param D : const            "`D = x.shape[3]`"
param R : const            "`R = cos.shape[1]`, the rotated pairs (`rotary_dim = 2 R`)"
param TR : const           "`TR = cos.shape[0]`, the positions in the tables"
param BT : const           "`BT`: tokens per program"
param BD : const           "`BD = triton.next_power_of_2(2 R)`"
param N : nat              "packed: the sequences (`cu_seqlens.shape[0] - 1`)"
param NT : nat             "packed: `len(chunk_indices)`, the grid's axis 0"
param off : int32          "`seqlen_offsets` when it is one `int` (unused when `offT`)"

tensor x : bf16[B, T, H, D] in     "`x`: contiguous `[B, T, H, D]`"
tensor cos : bf16[TR, R] in        "`cos`: contiguous `[TR, R]`"
tensor sin : bf16[TR, R] in        "`sin`: contiguous `[TR, R]`"
tensor y : bf16[B, T, H, D] inout  "`y`: the host's fresh output (`zeros_like(x)`, its channels from `2 R` on copied from `x`); the rotated channels are written"
tensor cu : idxD[N + 1] in when varlen         "packed: `cu_seqlens`"
tensor ci : idxD[NT, 2] in when varlen         "packed: `chunk_indices`, `[NT, 2]`"
tensor offs : offD[if varlen then N else B] in when offT   "a tensor of offsets: `[N]` (`[B]` padded)"

let nseq := if varlen then N else B  "the sequences: `N` packed, `B` padded"
let nt := if varlen then NT else cdiv(T, BT)  "the grid's axis 0: `len(chunk_indices)` packed, `cdiv(T, BT)` padded"

launch rotary_embedding_kernel(x, cos, sin, y, if varlen then some(cu) else none, if varlen then some(ci) else none,
    if offT then offs else off, T, B, H, D, R, TR, BT, BD, offT, varlen, interleaved, False)
  grid (nt, B, H)
  blocks if interleaved then [[BT], [BT, 1], [BD], [1, BD], [BT, BD]] else [[BT], [BT, 1], [BD // 2], [1, BD // 2], [BT, BD // 2]]
  python (x, cos, sin, y, if varlen then cu else None, if varlen then ci else None, if offT then offs else off,
    T, B, H, D, R, TR, BT, BD, offT, varlen, interleaved, False)
  num_warps = 4  num_stages = 2
translate style int_conv = "cast", same_dtype = "convert"

require bt_pow2 : pow2(BT)     "`BT` is a power of two (`triton.next_power_of_2`; `tl.arange`)"
require bd_pow2 : pow2(BD)     "`BD` is a power of two (`triton.next_power_of_2`)"
require block_le : BT * BD <= 2^20  "the tile has at most `2^20` elements (Triton's largest block; the host's are `<= 128 * 256`)"
require r_pos : 1 <= R         "`R >= 1`"
require r_bd : 2 * R <= BD     "`BD = next_power_of_2(2 R)`"
require r_d : 2 * R <= D       "the host's assert: `2 R <= D`"
require d_le : D <= 256        "the host's assert: `D <= 256`"
require t_ctx : T <= 2^22      "`T` is a context length (a padded row's tokens, or the packed batch's): at most `2^22`"
require off_ctx : off <= 2^22  "an `int` offset (the cache's length in decoding) is a prefix length, a context length: at most `2^22`"
require off_tr : not offT -> off + T <= TR  "the host's assert: `seqlen_offsets + T <= TR` for an `int` offset"
require tr_lt : TR * R < 2^62  "the tables' element indices stay far inside `int64`"
require size_lt : B * T * H * D < 2^62  "`x`'s element indices stay far inside `int64`"
require varlen_b : varlen -> B == 1  "a packed batch is `[1, T, H, D]`"
require n_lt : varlen -> N < 2^31  "**kernel limit**: fewer than `2^31` sequences (line 88 truncates the sequence index to `int32`)"
require tr_t : not varlen -> T <= TR  "the host's assert: a padded batch's `T <= TR`"
require b_le : B <= 8192       "`B`, a padded batch's sequences, is a batch size: at most `8192`"
require n_le : varlen -> N <= 8192  "`N`, a packed batch's sequences, is a batch size: at most `8192`"

def cuv(i : nat) : int := cu[i]  "`cu_seqlens[i]`"
def seqn(r : nat) : int := ci[r, 0]  "`chunk_indices[r, 0]`: the sequence of program `r`"
def chk(r : nat) : int := ci[r, 1]   "`chunk_indices[r, 1]`: the chunk of program `r` in its sequence"
def bos(n : nat) : nat := if varlen then nat(cuv(n)) else n * T
  "sequence `n`'s first flat token: `cu_seqlens[n]` packed, `n * T` padded"
def len(n : nat) : nat := if varlen then nat(cuv(n + 1) - cuv(n)) else T
  "sequence `n`'s length: `cu_seqlens[n + 1] - cu_seqlens[n]` packed, `T` padded"
def offn(n : nat) : int := if offT then offs[n] else off
  "sequence `n`'s offset: `seqlen_offsets[n]` from the tensor, else the one `int`"
def xat(t : nat, h : nat, c : nat) : real := x[t // T, t % T, h, c]  "`x[t, h, c]`, `t` the flat token"
def pairc(c : nat) : nat := if interleaved then c // 2 else if c < R then c else nat(c - R)
  "the pair of rotated channel `c < 2 R`: `c // 2` (interleaved) or `c mod R`"
def partner(c : nat) : nat :=
    if interleaved then (if c % 2 == 0 then c + 1 else nat(c - 1)) else if c < R then c + R else nat(c - R)
  "the other channel of `c`'s pair: `c +- 1` by parity (interleaved), `c +- R` (not)"
def first(c : nat) : prop := if interleaved then c % 2 == 0 else c < R
  "whether `c` is the first of its pair (`a cs - b sn`) or the second (`a cs + b sn`)"
def ref(t : nat, h : nat, c : nat, p : nat) : real :=
    if first(c) then xat(t, h, c) * cos[p, pairc(c)] - xat(t, h, partner(c)) * sin[p, pairc(c)]
    else xat(t, h, c) * cos[p, pairc(c)] + xat(t, h, partner(c)) * sin[p, pairc(c)]
  "the exact rotation of channel `c` of flat token `t`, head `h`, at table position `p`"
def tol(t : nat, h : nat, c : nat, p : nat) : real :=
    2^-8 * |ref(t, h, c, p)| + 2^-22 * (|xat(t, h, c) * cos[p, pairc(c)]| + |xat(t, h, partner(c)) * sin[p, pairc(c)]|) + 2^-132
  "one `bfloat16` rounding of the result, the `float32` arithmetic before it, the subnormal floors"

assume x_vals : forall b < B, t < T, h < H, c < 2 * R: finite(x[b, t, h, c]) and |x[b, t, h, c]| <= 2^125
  "the rotated channels of `x` are finite with `|x| <= 2^125` (so a rotated value stays inside `bfloat16`'s range); the channels from `2 R` on are never read"
assume cos_vals : forall n < nseq: forall l < len(n), k < R: 0 <= l + offn(n) ->
    finite(cos[nat(l + offn(n)), k]) and |cos[nat(l + offn(n)), k]| <= 1
  "the `cos` rows the launch reads (position `l + offset >= 0`) are finite with `|.| <= 1`"
assume sin_vals : forall n < nseq: forall l < len(n), k < R: 0 <= l + offn(n) ->
    finite(sin[nat(l + offn(n)), k]) and |sin[nat(l + offn(n)), k]| <= 1
  "the `sin` rows the launch reads are finite with `|.| <= 1`"
assume tables : varlen ->
    (cuv(0) == 0 and cuv(N) == T and (forall i < N: 0 <= cuv(i) and cuv(i) <= cuv(i + 1)) and
     (forall r < NT: 0 <= seqn(r) and seqn(r) < N and 0 <= chk(r) and
        chk(r) * BT < cuv(nat(seqn(r)) + 1) - cuv(nat(seqn(r)))) and
     (forall r < NT, r2 < NT: r != r2 -> not (seqn(r) == seqn(r2) and chk(r) == chk(r2))) and
     (forall n < N, j < T: j * BT < cuv(n + 1) - cuv(n) -> exists r < NT: seqn(r) == n and chk(r) == j))
  "the packed metadata as `prepare_chunk_indices` builds it: `cu_seqlens` non-decreasing from `0` to `T`; each row of `chunk_indices` names a sequence `n < N` and a chunk that starts inside it; the rows are distinct; every such chunk has a row (any order)"
assume offs_vals : offT -> forall n < nseq: -2^31 <= offs[n] and len(n) + offs[n] <= TR and offs[n] <= 2^22
  "a tensor of offsets: every offset (negative under left padding) is at least `-2^31`, with `len + offset <= TR` (the host's `torch._assert_async`) and at most `2^22` (a context length)"

writes y[b, t, h, c] for b < B, t < T, h < H, c < 2 * R
  "the rotated channels of every token and head"

ensure rot : forall n < nseq: forall l < len(n), h < H, c < 2 * R: 0 <= l + offn(n) ->
    finite(y[(bos(n) + l) // T, (bos(n) + l) % T, h, c]) and
    |y[(bos(n) + l) // T, (bos(n) + l) % T, h, c] - ref(bos(n) + l, h, c, nat(l + offn(n)))| <= tol(bos(n) + l, h, c, nat(l + offn(n)))
  "a rotated channel at a non-negative position is a finite `bfloat16` within `tol` of the exact rotation of the initial `x`, `cos`, `sin`"
ensure skip : forall n < nseq: forall l < len(n), h < H, c < 2 * R: l + offn(n) < 0 ->
    identical(y[(bos(n) + l) // T, (bos(n) + l) % T, h, c], init(y[(bos(n) + l) // T, (bos(n) + l) % T, h, c]))
  "a rotated channel at a negative position (a left-padding token under a tensor of offsets) keeps its bytes"
gen x := "rng.normal(size=shape).astype(np.float32)"
  "normal activations"
gen cos := "rng.uniform(-1, 1, size=shape)"
  "table entries in `[-1, 1]`"
gen sin := "rng.uniform(-1, 1, size=shape)"
  "table entries in `[-1, 1]`"
gen cu := "(lambda c: np.concatenate([[0], np.cumsum((c - 1) * BT + 1 + np.clip(T - ((c - 1) * BT + 1).sum() - np.arange(N) * (BT - 1), 0, BT - 1)[rng.permutation(N)])]))(1 + rng.multinomial(NT - N, np.ones(N) / N)) if varlen else np.zeros(shape)"
  "a table of `N` sequences with `NT` chunks in all"
gen ci := "np.array([(n, c) for n in range(N) for c in range(-(-int(cu[n + 1] - cu[n]) // BT))]).reshape(shape) if varlen else np.zeros(shape)"
  "`prepare_chunk_indices`: one row `(sequence, chunk)` per chunk, in order"
gen offs := "rng.integers(-(T // 2), TR - T + 1, size=shape)"
  "offsets, negative (left padding) or not, with `len + offset <= TR`"

instance setup_neox_padded_b2_t2048_h4_d128_r128 { varlen = false, offT = false, interleaved = false, idxD = i32, offD = i32, B = 2, T = 2048, H = 4, D = 128, R = 64, TR = 2048, BT = 16, BD = 128, N = 2, NT = 128, off = 0 }
instance setup_neox_padded_b2_t4096_h4_d256_r256 { varlen = false, offT = false, interleaved = false, idxD = i32, offD = i32, B = 2, T = 4096, H = 4, D = 256, R = 128, TR = 4096, BT = 32, BD = 256, N = 2, NT = 128, off = 0 }
instance setup_neox_padded_b1_t1_h1_d64_r64 { varlen = false, offT = false, interleaved = false, idxD = i32, offD = i32, B = 1, T = 1, H = 1, D = 64, R = 32, TR = 1, BT = 1, BD = 64, N = 1, NT = 1, off = 0 }
instance setup_neox_padded_b3_t1000_h8_d64_r64_off7 { varlen = false, offT = false, interleaved = false, idxD = i32, offD = i32, B = 3, T = 1000, H = 8, D = 64, R = 32, TR = 1007, BT = 8, BD = 64, N = 3, NT = 125, off = 7 }
instance setup_neox_padded_b2_t256_h4_d128_r64 { varlen = false, offT = false, interleaved = false, idxD = i32, offD = i32, B = 2, T = 256, H = 4, D = 128, R = 32, TR = 256, BT = 2, BD = 64, N = 2, NT = 128, off = 0 }
instance setup_neox_packed_b1_t2048_h4_d128_r128_n4_i64 { varlen = true, offT = false, interleaved = false, idxD = i64, offD = i32, B = 1, T = 2048, H = 4, D = 128, R = 64, TR = 2048, BT = 16, BD = 128, N = 4, NT = 130, off = 0 }
instance setup_neox_packed_b1_t4096_h4_d256_r256_n4_i32 { varlen = true, offT = false, interleaved = false, idxD = i32, offD = i32, B = 1, T = 4096, H = 4, D = 256, R = 128, TR = 4096, BT = 32, BD = 256, N = 4, NT = 130, off = 0 }
instance setup_neox_packed_b1_t777_h2_d64_r32_n9_i32 { varlen = true, offT = false, interleaved = false, idxD = i32, offD = i32, B = 1, T = 777, H = 2, D = 64, R = 16, TR = 777, BT = 8, BD = 32, N = 9, NT = 101, off = 0 }
instance setup_neox_packed_b1_t5_h2_d128_r128_n5_i64 { varlen = true, offT = false, interleaved = false, idxD = i64, offD = i32, B = 1, T = 5, H = 2, D = 128, R = 64, TR = 5, BT = 1, BD = 128, N = 5, NT = 5, off = 0 }
instance setup_neox_padded_b4_t8192_h32_d128_r128 { varlen = false, offT = false, interleaved = false, idxD = i32, offD = i32, B = 4, T = 8192, H = 32, D = 128, R = 64, TR = 8192, BT = 64, BD = 128, N = 4, NT = 128, off = 0 }
instance setup_neox_packed_b1_t32768_h32_d128_r128_n16_i32 { varlen = true, offT = false, interleaved = false, idxD = i32, offD = i32, B = 1, T = 32768, H = 32, D = 128, R = 64, TR = 32768, BT = 128, BD = 128, N = 16, NT = 263, off = 0 }
instance setup_gptj_padded_b2_t2048_h4_d128_r128 { varlen = false, offT = false, interleaved = true, idxD = i32, offD = i32, B = 2, T = 2048, H = 4, D = 128, R = 64, TR = 2048, BT = 16, BD = 128, N = 2, NT = 128, off = 0 }
instance setup_gptj_padded_b2_t4096_h4_d256_r256 { varlen = false, offT = false, interleaved = true, idxD = i32, offD = i32, B = 2, T = 4096, H = 4, D = 256, R = 128, TR = 4096, BT = 32, BD = 256, N = 2, NT = 128, off = 0 }
instance setup_gptj_padded_b1_t1_h1_d64_r64 { varlen = false, offT = false, interleaved = true, idxD = i32, offD = i32, B = 1, T = 1, H = 1, D = 64, R = 32, TR = 1, BT = 1, BD = 64, N = 1, NT = 1, off = 0 }
instance setup_gptj_padded_b3_t1000_h8_d64_r64_off7 { varlen = false, offT = false, interleaved = true, idxD = i32, offD = i32, B = 3, T = 1000, H = 8, D = 64, R = 32, TR = 1007, BT = 8, BD = 64, N = 3, NT = 125, off = 7 }
instance setup_gptj_padded_b2_t256_h4_d128_r64 { varlen = false, offT = false, interleaved = true, idxD = i32, offD = i32, B = 2, T = 256, H = 4, D = 128, R = 32, TR = 256, BT = 2, BD = 64, N = 2, NT = 128, off = 0 }
instance setup_gptj_packed_b1_t2048_h4_d128_r128_n4_i64 { varlen = true, offT = false, interleaved = true, idxD = i64, offD = i32, B = 1, T = 2048, H = 4, D = 128, R = 64, TR = 2048, BT = 16, BD = 128, N = 4, NT = 130, off = 0 }
instance setup_gptj_packed_b1_t4096_h4_d256_r256_n4_i32 { varlen = true, offT = false, interleaved = true, idxD = i32, offD = i32, B = 1, T = 4096, H = 4, D = 256, R = 128, TR = 4096, BT = 32, BD = 256, N = 4, NT = 129, off = 0 }
instance setup_gptj_packed_b1_t777_h2_d64_r32_n9_i32 { varlen = true, offT = false, interleaved = true, idxD = i32, offD = i32, B = 1, T = 777, H = 2, D = 64, R = 16, TR = 777, BT = 8, BD = 32, N = 9, NT = 103, off = 0 }
instance setup_gptj_packed_b1_t5_h2_d128_r128_n5_i64 { varlen = true, offT = false, interleaved = true, idxD = i64, offD = i32, B = 1, T = 5, H = 2, D = 128, R = 64, TR = 5, BT = 1, BD = 128, N = 5, NT = 5, off = 0 }
instance setup_gptj_padded_b4_t8192_h32_d128_r128 { varlen = false, offT = false, interleaved = true, idxD = i32, offD = i32, B = 4, T = 8192, H = 32, D = 128, R = 64, TR = 8192, BT = 64, BD = 128, N = 4, NT = 128, off = 0 }
instance setup_gptj_packed_b1_t32768_h32_d128_r128_n16_i32 { varlen = true, offT = false, interleaved = true, idxD = i32, offD = i32, B = 1, T = 32768, H = 32, D = 128, R = 64, TR = 32768, BT = 128, BD = 128, N = 16, NT = 262, off = 0 }
instance setup_neox_padded_b8_t1_h32_d128_r128_off4095 { varlen = false, offT = false, interleaved = false, idxD = i32, offD = i32, B = 8, T = 1, H = 32, D = 128, R = 64, TR = 4096, BT = 1, BD = 128, N = 8, NT = 1, off = 4095 }
instance setup_gptj_padded_b8_t1_h32_d128_r128_off4095 { varlen = false, offT = false, interleaved = true, idxD = i32, offD = i32, B = 8, T = 1, H = 32, D = 128, R = 64, TR = 4096, BT = 1, BD = 128, N = 8, NT = 1, off = 4095 }
instance setup_neox_padded_b4_t2048_h32_d64_r64 { varlen = false, offT = false, interleaved = false, idxD = i32, offD = i32, B = 4, T = 2048, H = 32, D = 64, R = 32, TR = 2048, BT = 16, BD = 64, N = 4, NT = 128, off = 0 }
instance setup_gptj_padded_b2_t2048_h1_d128_r128 { varlen = false, offT = false, interleaved = true, idxD = i32, offD = i32, B = 2, T = 2048, H = 1, D = 128, R = 64, TR = 2048, BT = 16, BD = 128, N = 2, NT = 128, off = 0 }
instance setup_neox_padded_b2_t2048_h4_d256_r64 { varlen = false, offT = false, interleaved = false, idxD = i32, offD = i32, B = 2, T = 2048, H = 4, D = 256, R = 32, TR = 2048, BT = 16, BD = 64, N = 2, NT = 128, off = 0 }
instance setup_gptj_padded_b2_t2048_h4_d256_r64 { varlen = false, offT = false, interleaved = true, idxD = i32, offD = i32, B = 2, T = 2048, H = 4, D = 256, R = 32, TR = 2048, BT = 16, BD = 64, N = 2, NT = 128, off = 0 }
instance setup_neox_packed_b1_t4096_h4_d128_r128_n1_i64 { varlen = true, offT = false, interleaved = false, idxD = i64, offD = i32, B = 1, T = 4096, H = 4, D = 128, R = 64, TR = 4096, BT = 32, BD = 128, N = 1, NT = 128, off = 0 }
instance setup_neox_padded_b4_t512_h32_d64_r64_offt_i32 { varlen = false, offT = true, interleaved = false, idxD = i32, offD = i32, B = 4, T = 512, H = 32, D = 64, R = 32, TR = 2048, BT = 4, BD = 64, N = 4, NT = 128, off = 0 }
instance setup_neox_padded_b8_t1_h32_d64_r64_offt_i32 { varlen = false, offT = true, interleaved = false, idxD = i32, offD = i32, B = 8, T = 1, H = 32, D = 64, R = 32, TR = 2048, BT = 1, BD = 64, N = 8, NT = 1, off = 0 }
instance setup_gptj_padded_b4_t512_h32_d64_r64_offt_i32 { varlen = false, offT = true, interleaved = true, idxD = i32, offD = i32, B = 4, T = 512, H = 32, D = 64, R = 32, TR = 2048, BT = 4, BD = 64, N = 4, NT = 128, off = 0 }
instance setup_gptj_padded_b8_t1_h32_d64_r64_offt_i32 { varlen = false, offT = true, interleaved = true, idxD = i32, offD = i32, B = 8, T = 1, H = 32, D = 64, R = 32, TR = 2048, BT = 1, BD = 64, N = 8, NT = 1, off = 0 }
instance setup_neox_padded_b2_t2048_h4_d128_r128_offt_i64 { varlen = false, offT = true, interleaved = false, idxD = i32, offD = i64, B = 2, T = 2048, H = 4, D = 128, R = 64, TR = 4096, BT = 16, BD = 128, N = 2, NT = 128, off = 0 }
instance setup_neox_packed_b1_t777_h2_d64_r32_n3_i32_offt_i64 { varlen = true, offT = true, interleaved = false, idxD = i32, offD = i64, B = 1, T = 777, H = 2, D = 64, R = 16, TR = 1024, BT = 8, BD = 32, N = 3, NT = 98, off = 0 }

witness setup_gptj_padded_b1_t1_h1_d64_r64
```
