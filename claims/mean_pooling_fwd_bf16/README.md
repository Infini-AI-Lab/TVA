# `mean_pooling_fwd_bf16`: the mean over each chunk of tokens (bfloat16), fla

Every covered launch ends normally; for every output row `g` (chunk `c` of row `b`, `g = b * cdiv(T, BT) + c`, on a fixed-length launch; the chunk named by row `g` of `chunk_indices` on a variable-length one), every head `h` and every feature `j < D`, `o[g, h, j]` is a `bfloat16` value which, when the chunk's inputs are finite and their magnitudes leave room (`inrange`), is finite and within `tol` of the exact mean over the chunk's positions; every other byte is unchanged.

The kernel is `mean_pooling_fwd_kernel` of `source/pooling.py` (lines 71-117); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.MeanPoolingFwd.claim` in `Claim.lean`.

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
spec mean_pooling_fwd_bf16
  "Every covered launch ends normally; for every output row `g` (chunk `c` of row `b`, `g = b * cdiv(T, BT) + c`, on a
   fixed-length launch; the chunk named by row `g` of `chunk_indices` on a variable-length one), every head `h` and
   every feature `j < D`, `o[g, h, j]` is a `bfloat16` value which, when the chunk's inputs are finite and their
   magnitudes leave room (`inrange`), is finite and within `tol` of the exact mean over the chunk's positions; every
   other byte is unchanged."
title "the mean over each chunk of tokens (bfloat16), fla"
namespace Claims.MeanPoolingFwd
source "source/pooling.py" lines "71-117" kernel "mean_pooling_fwd_kernel"

param varlen : bool    "`IS_VARLEN = cu_seqlens is not None`"
param B : nat          "`B = x.shape[0]` (`1` on a variable-length launch)"
param T : int32        "`T = x.shape[1]` (`do_not_specialize`: a runtime `int32`)"
param H : const        "`H = x.shape[2]`"
param D : const        "`D = x.shape[3]`"
param BT : const       "`BT = chunk_size`"
param BD : const       "the feature block (the host's `64`, one configuration of the source's autotune list)"
param idxD : dtype {i32, i64}  "variable length: the tables' dtype (`cu_seqlens`'s; `chunk_indices` carries it)"
param N : nat          "variable length: the number of sequences (`cu_seqlens` has `N + 1` entries)"
param NT : nat         "variable length: the number of rows `NT = len(chunk_indices)`"

let nt := if varlen then NT else cdiv(T, BT)
  "the chunks per program row: `NT` (variable length) or `triton.cdiv(T, BT)` (fixed length)"
let nrows := if varlen then NT else B * cdiv(T, BT)
  "the number of output rows (`B * NT`, the output's first two axes)"

tensor x : bf16[B, T, H, D] in "`x`, contiguous `[B, T, H, D]`"
tensor o : bf16[if varlen then NT else B * cdiv(T, BT), H, D] out "`o`, fresh, contiguous `[B, NT, H, D]` (flattened to `[B * NT, H, D]`)"
tensor cu : idxD[N + 1] in when varlen "`cu_seqlens` (variable length only)"
tensor ci : idxD[NT, 2] in when varlen "`chunk_indices`: `[NT, 2]`, contiguous (variable length only)"

launch mean_pooling_fwd_kernel(x, o, cu, ci, T, H, D, BT, BD, varlen)
  grid (cdiv(D, BD) * nt, B * H)
  blocks [[BT], [BD], [BT, 1], [1, BD], [BT, BD]]
  num_warps = 2  num_stages = 3

translate style same_dtype = "convert"

require bd_ge : 16 <= BD  "`BD` is at least `16` (the source's autotune list)"
require bd_le : BD <= 128  "`BD` is at most `128`; a power of two (`blocks`): the values of the source's autotune list"
require B_pos : 0 < B  "at least one batch row"
require H_pos : 0 < H  "at least one head"
require D_pos : 0 < D  "at least one feature"
require T_le : T <= 2^22  "`T` is a context length (the tokens of a row, or of the packed batch)"
require B_le : B <= 8192  "`B`, the batch rows, is a batch size"
require D_le : D <= 2^17  "`D`, the features of a head, is a model dimension"
require BH_lt : B * H < 2^16  "CUDA's limit on the grid's axis 1, `B * H`"
require varlen_B : varlen -> B == 1  "variable length: `B = 1` (the entry point checks it)"
require N_lt : varlen -> N < 2^31  "variable length: a sequence index is an `int32` (after line 99's `.to(tl.int32)`)"
require N_le : varlen -> N <= 8192  "variable length: `N`, the number of sequences, is a batch size"

def seqn(r : nat) : int := ci[r, 0]  "`chunk_indices[r, 0]`: the sequence of row `r`"
def chk(r : nat) : int := ci[r, 1]   "`chunk_indices[r, 1]`: the chunk within it"
def start(g : nat) : nat :=
    if varlen then nat(cu[nat(seqn(g))]) + nat(chk(g)) * BT
    else g // nt * T + g % nt * BT
  "the first position of output row `g` on the flat time axis"
def stop(g : nat) : nat :=
    if varlen then min(start(g) + BT, nat(cu[nat(seqn(g)) + 1]))
    else min(start(g) + BT, g // nt * T + T)
  "one past the last position of output row `g`"
def len(g : nat) : nat := nat(stop(g) - start(g))  "the number of positions of row `g`, `L`"
def xat(p : nat, h : nat, j : nat) : real := x[p // T, p % T, h, j]
  "`x[p, h, j]`, `p` on the flat time axis"
def refsum(g : nat, h : nat, j : nat) : real := sum(p in start(g)..stop(g): xat(p, h, j))
  "the exact sum over row `g`'s positions at `(h, j)`"
def abssum(g : nat, h : nat, j : nat) : real := sum(p in start(g)..stop(g): |xat(p, h, j)|)
  "the sum of the magnitudes"
def mean(g : nat, h : nat, j : nat) : real := refsum(g, h, j) / len(g)  "the exact mean"
def absmean(g : nat, h : nat, j : nat) : real := abssum(g, h, j) / len(g)  "the mean magnitude"
def inrange(g : nat, h : nat, j : nat) : prop :=
    (forall p in start(g)..stop(g): finite(x[p // T, p % T, h, j])) and abssum(g, h, j) <= 2^125
  "the element is in range: its terms are finite and `sum |x| <= 2^125`"
def tol(g : nat, h : nat, j : nat) : real :=
    2^-8 * |mean(g, h, j)| + (flog2(BT) + 5) * 2^-24 * absmean(g, h, j) + 2^-132
  "one `bfloat16` rounding of the result, `(log2 BT + 5) 2^-24 A / L` for the `float32` sum, the division and their effect, `2^-132` for the subnormal roundings"

assume tables : varlen ->
    (0 <= cu[0] and (forall i < N: cu[i] <= cu[i + 1]) and cu[N] <= T and
     forall r < NT: 0 <= ci[r, 0] and ci[r, 0] < N and 0 <= ci[r, 1] and
       ci[r, 1] * BT < cu[nat(ci[r, 0]) + 1] - cu[nat(ci[r, 0])])
  "`cu_seqlens` nonnegative, nondecreasing and at most `T`; each row of `chunk_indices` names a sequence `n < N` and a chunk `c >= 0` that starts inside it (`prepare_chunk_indices` builds such a table, rows in order; any such table is covered)"

ensure out : forall g < nrows, h < H, j < D:
    inrange(g, h, j) -> finite(o[g, h, j]) and |o[g, h, j] - mean(g, h, j)| <= tol(g, h, j)
  "a finite `bfloat16` value within `tol` of the exact mean, wherever the chunk is in range"

gen cu := "(lambda m: (lambda e: np.concatenate([[0], np.cumsum((m - 1) * BT + 1 + np.minimum(e, np.maximum(0, T - ((NT - N) * BT + N) - np.concatenate([[0], np.cumsum(e)[:-1]]))))]))(rng.integers(0, BT, N)))(np.diff(np.concatenate([[0], np.sort(rng.choice(np.arange(1, NT), N - 1, replace=False)), [NT]]))) if varlen else np.zeros(shape)"
  "a table of `N` sequences with `NT` chunks in all"
gen ci := "np.array([(n, c) for n in range(N) for c in range(-(-int(cu[n + 1] - cu[n]) // BT))]).reshape(shape) if varlen else np.zeros(shape)"
  "`prepare_chunk_indices`: one row `(sequence, chunk)` per chunk, in order"

instance setup_test_fixed_1x63x1x30_bt16 { varlen = false, B = 1, T = 63, H = 1, D = 30, BT = 16, BD = 64, idxD = i32, N = 0, NT = 0 }
instance setup_test_fixed_2x500x4x60_bt32 { varlen = false, B = 2, T = 500, H = 4, D = 60, BT = 32, BD = 64, idxD = i32, N = 0, NT = 0 }
instance setup_test_fixed_2x1000x5x128_bt64 { varlen = false, B = 2, T = 1000, H = 5, D = 128, BT = 64, BD = 64, idxD = i32, N = 0, NT = 0 }
instance setup_test_fixed_3x1024x6x500_bt64 { varlen = false, B = 3, T = 1024, H = 6, D = 500, BT = 64, BD = 64, idxD = i32, N = 0, NT = 0 }
instance setup_test_fixed_4x2048x8x1024_bt128 { varlen = false, B = 4, T = 2048, H = 8, D = 1024, BT = 128, BD = 64, idxD = i32, N = 0, NT = 0 }
instance setup_test_varlen_15x2x60_bt32_n1_i32 { varlen = true, B = 1, T = 15, H = 2, D = 60, BT = 32, BD = 64, idxD = i32, N = 1, NT = 1 }
instance setup_test_varlen_15x2x60_bt32_n1_i64 { varlen = true, B = 1, T = 15, H = 2, D = 60, BT = 32, BD = 64, idxD = i64, N = 1, NT = 1 }
instance setup_test_varlen_1000x3x100_bt64_n3_i32 { varlen = true, B = 1, T = 1000, H = 3, D = 100, BT = 64, BD = 64, idxD = i32, N = 3, NT = 16 }
instance setup_test_varlen_1000x3x100_bt64_n3_i64 { varlen = true, B = 1, T = 1000, H = 3, D = 100, BT = 64, BD = 64, idxD = i64, N = 3, NT = 16 }
instance setup_test_varlen_2000x4x256_bt64_n5_i32 { varlen = true, B = 1, T = 2000, H = 4, D = 256, BT = 64, BD = 64, idxD = i32, N = 5, NT = 35 }
instance setup_test_varlen_2000x4x256_bt64_n5_i64 { varlen = true, B = 1, T = 2000, H = 4, D = 256, BT = 64, BD = 64, idxD = i64, N = 5, NT = 35 }
instance setup_test_varlen_2048x4x500_bt128_n5_i32 { varlen = true, B = 1, T = 2048, H = 4, D = 500, BT = 128, BD = 64, idxD = i32, N = 5, NT = 19 }
instance setup_test_varlen_2048x4x500_bt128_n5_i64 { varlen = true, B = 1, T = 2048, H = 4, D = 500, BT = 128, BD = 64, idxD = i64, N = 5, NT = 19 }
instance setup_test_varlen_2048x2x1024_bt128_n4_i32 { varlen = true, B = 1, T = 2048, H = 2, D = 1024, BT = 128, BD = 64, idxD = i32, N = 4, NT = 18 }
instance setup_test_varlen_2048x2x1024_bt128_n4_i64 { varlen = true, B = 1, T = 2048, H = 2, D = 1024, BT = 128, BD = 64, idxD = i64, N = 4, NT = 18 }
instance setup_nsa_fixed_1x63x1x64_bt32 { varlen = false, B = 1, T = 63, H = 1, D = 64, BT = 32, BD = 64, idxD = i32, N = 0, NT = 0 }
instance setup_nsa_fixed_3x111x1x100_bt32 { varlen = false, B = 3, T = 111, H = 1, D = 100, BT = 32, BD = 64, idxD = i32, N = 0, NT = 0 }
instance setup_nsa_fixed_3x1024x2x60_bt32 { varlen = false, B = 3, T = 1024, H = 2, D = 60, BT = 32, BD = 64, idxD = i32, N = 0, NT = 0 }
instance setup_nsa_fixed_3x1024x2x128_bt32 { varlen = false, B = 3, T = 1024, H = 2, D = 128, BT = 32, BD = 64, idxD = i32, N = 0, NT = 0 }
instance setup_nsa_fixed_4x2048x2x64_bt32 { varlen = false, B = 4, T = 2048, H = 2, D = 64, BT = 32, BD = 64, idxD = i32, N = 0, NT = 0 }
instance setup_nsa_varlen_15x1x64_bt32_n1_i32 { varlen = true, B = 1, T = 15, H = 1, D = 64, BT = 32, BD = 64, idxD = i32, N = 1, NT = 1 }
instance setup_nsa_varlen_15x1x64_bt32_n1_i64 { varlen = true, B = 1, T = 15, H = 1, D = 64, BT = 32, BD = 64, idxD = i64, N = 1, NT = 1 }
instance setup_nsa_varlen_800x1x64_bt16_n4_i32 { varlen = true, B = 1, T = 800, H = 1, D = 64, BT = 16, BD = 64, idxD = i32, N = 4, NT = 51 }
instance setup_nsa_varlen_800x1x64_bt16_n4_i64 { varlen = true, B = 1, T = 800, H = 1, D = 64, BT = 16, BD = 64, idxD = i64, N = 4, NT = 51 }
instance setup_nsa_varlen_1000x2x64_bt32_n3_i32 { varlen = true, B = 1, T = 1000, H = 2, D = 64, BT = 32, BD = 64, idxD = i32, N = 3, NT = 32 }
instance setup_nsa_varlen_1000x2x64_bt32_n3_i64 { varlen = true, B = 1, T = 1000, H = 2, D = 64, BT = 32, BD = 64, idxD = i64, N = 3, NT = 32 }
instance setup_nsa_varlen_2000x2x100_bt32_n5_i32 { varlen = true, B = 1, T = 2000, H = 2, D = 100, BT = 32, BD = 64, idxD = i32, N = 5, NT = 65 }
instance setup_nsa_varlen_2000x2x100_bt32_n5_i64 { varlen = true, B = 1, T = 2000, H = 2, D = 100, BT = 32, BD = 64, idxD = i64, N = 5, NT = 65 }
instance setup_nsa_varlen_65536x4x128_bt64_n6_i32 { varlen = true, B = 1, T = 65536, H = 4, D = 128, BT = 64, BD = 64, idxD = i32, N = 6, NT = 1027 }
instance setup_nsa_varlen_65536x4x128_bt64_n6_i64 { varlen = true, B = 1, T = 65536, H = 4, D = 128, BT = 64, BD = 64, idxD = i64, N = 6, NT = 1027 }

witness setup_test_fixed_1x63x1x30_bt16
```
