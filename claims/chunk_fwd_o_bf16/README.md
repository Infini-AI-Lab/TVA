# `chunk_fwd_o_bf16`: chunked linear-attention output (bfloat16), fla

Every covered launch ends normally; for every chunk `r` of the batch (a 64-token chunk of a row, or the chunk a row of `chunk_indices` names), token `t` in it, value head `j` and column `e`, `o[t, j, e]` is a `bfloat16` value which, when the element is in range (finite inputs, magnitudes with room), is finite and within `tol` of `ref = sigma * (G * (q . S_r) + sum_{s <= t in the chunk} (q[t] . k[s]) * w_s * v[s, j, e])` (`G`, `w_s` the gates of `g` or `g_gamma`, `1` with neither); every other byte is unchanged.

The kernel is `chunk_fwd_kernel_o` of `source/chunk_o.py`; `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.ChunkFwdO.claim` in `Claim.lean`.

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
spec chunk_fwd_o_bf16
  "Every covered launch ends normally; for every chunk `r` of the batch (a 64-token chunk of a row, or the chunk a row of
   `chunk_indices` names), token `t` in it, value head `j` and column `e`, `o[t, j, e]` is a `bfloat16` value which, when
   the element is in range (finite inputs, magnitudes with room), is finite and within `tol` of
   `ref = sigma * (G * (q . S_r) + sum_{s <= t in the chunk} (q[t] . k[s]) * w_s * v[s, j, e])` (`G`, `w_s` the gates of
   `g` or `g_gamma`, `1` with neither); every other byte is unchanged."
title "chunked linear-attention output (bfloat16), fla"
namespace Claims.ChunkFwdO
source "source/chunk_o.py" kernel "chunk_fwd_kernel_o"

param varlen : bool     "`IS_VARLEN = cu_seqlens is not None`"
param useG : bool       "`USE_G = g is not None`"
param useGamma : bool   "`USE_G_GAMMA = g_gamma is not None`"
param svf : bool        "`STATE_V_FIRST = state_v_first`"
param B : nat           "`B = q.shape[0]` (`1` on a variable-length launch)"
param T : int32         "`T = q.shape[1]`"
param H : const         "`H = q.shape[2]`"
param HV : const        "`HV = v.shape[2]`"
param K : const         "`K = q.shape[-1]`"
param V : const         "`V = v.shape[-1]`"
param bk : const        "the configuration: `BK = BV = bk` (`32`, `64` or `128`, with `2`, `4` or `8` warps)"
param scale : double    "`scale` (the Python float; `K ** -0.5` by default)"
param idxD : dtype {i32, i64}  "the tables' dtype (`cu_seqlens`'s; `chunk_indices` carries it)"
param N : nat           "variable length: the number of sequences (`cu_seqlens` has `N + 1` entries)"
param NT : nat          "variable length: the number of rows `NT = len(chunk_indices)`"

let nch := if varlen then NT else cdiv(T, 64)
  "the grid's chunk count `NT`: `len(chunk_indices)` (variable length) or `cdiv(T, 64)`"
let nrows := if varlen then NT else B * cdiv(T, 64)
  "the chunks of the batch, the states `h` holds: `len(chunk_indices)` (variable length) or `B * cdiv(T, 64)`"

tensor q : bf16[B * T, H, K] in                      "`q`, contiguous `[B, T, H, K]`"
tensor k : bf16[B * T, H, K] in                      "`k`, contiguous `[B, T, H, K]`"
tensor v : bf16[B * T, HV, V] in                     "`v`, contiguous `[B, T, HV, V]`"
tensor h : bf16[if varlen then NT else B * cdiv(T, 64), HV, if svf then V else K, if svf then K else V] in
  "the chunk states: `[B, NT, HV, K, V]` (`[B, NT, HV, V, K]` with `state_v_first`), chunk `r` of the batch at `r`"
tensor g : f32[B * T, HV] in when useG               "`g`, contiguous `[B, T, HV]`"
tensor gg : f32[HV] in when useGamma                 "`g_gamma`, `[HV]`: value head `j`'s decay"
tensor o : bf16[B * T, HV, V] inout                  "`o = empty_like(v)`, written at the chunks' tokens"
tensor cu : idxD[N + 1] in when varlen               "variable length: `cu_seqlens`"
tensor ci : idxD[NT, 2] in when varlen               "variable length: `chunk_indices`, `[NT, 2]` contiguous"

launch chunk_fwd_kernel_o(q, k, v, h, if useG then some(g) else none, if useGamma then some(gg) else none, o,
    if varlen then some(cu) else none, if varlen then some(ci) else none,
    scale, T, H, HV, K, V, 64, bk, bk, useG, useGamma, svf, varlen)
  grid (cdiv(V, bk) * nch, B * HV)
  blocks [[64], [bk], [64, 64], [64, bk], [bk, 64], [bk, bk], [64, 1], [1, 64], [bk, 1], [1, bk]]
  num_warps = bk // 16  num_stages = 3
translate style same_dtype = "convert"

require B_pos : 0 < B                        "at least one batch row"
require H_pos : 0 < H                        "at least one query/key head"
require HV_pos : 0 < HV                      "at least one value head"
require hv_dvd : HV % H == 0                 "`H` divides `HV` (grouped value heads)"
require bk_ok : bk == 32 or bk == 64 or bk == 128  "`BK = BV` is `32`, `64` or `128`: the source's configurations"
require K_pos : 0 < K                        "`1 <= K`"
require K_le : K <= 256                      "head dim `K <= 256`"
require V_pos : 0 < V                        "`1 <= V`"
require V_le : V <= 512                      "head dim `V <= 512`"
require T_wrap : (not varlen and 2 <= B) -> T + 63 < 2^31
  "on a fixed-length batch of two rows or more, `T + 63` does not wrap in the kernel's `int32` `tl.cdiv`"
require T_le : T <= 2^22                     "`T` is a context length"
require B_le : B <= 8192                     "`B`, the batch rows, is a batch size"
require one_gate : not (useG and useGamma)   "at most one kind of gate"
require varlen_B : varlen -> B == 1          "variable length: `B = 1`"
require N_le : varlen -> N <= 8192           "variable length: `N`, the sequences, is a batch size"
require scale_ok : 1 / 2^64 <= scale and scale <= 2^64  "`scale` is a finite double in `[2^-64, 2^64]`"

def cuAt(i : nat) : int := cu[i]             "`cu_seqlens[i]`"
def seqAt(r : nat) : int := ci[r, 0]         "`chunk_indices[r, 0]`: the sequence"
def chkAt(r : nat) : int := ci[r, 1]         "`chunk_indices[r, 1]`: the chunk within it"
def rowLo(r : nat) : nat :=
    if varlen then nat(cuAt(nat(seqAt(r))) + 64 * chkAt(r)) else (r // cdiv(T, 64)) * T + 64 * (r % cdiv(T, 64))
  "chunk `r`'s first token of the flat token axis"
def rowHi(r : nat) : nat :=
    if varlen then min(rowLo(r) + 64, nat(cuAt(nat(seqAt(r)) + 1)))
    else min(rowLo(r) + 64, (r // cdiv(T, 64)) * T + T)
  "one past chunk `r`'s last token"
def qh(j : nat) : nat := j // (HV // H)      "the query/key head of value head `j`"
def hh(r : nat, j : nat, x : nat, e : nat) : real := if svf then h[r, j, e, x] else h[r, j, x, e]
  "chunk `r`'s state `S_r[j, x, e]`"
def lhh(r : nat, j : nat, x : nat, e : nat) : real :=
    if svf then liftmag(bf16, h[r, j, e, x]) else liftmag(bf16, h[r, j, x, e])
  "its lifted magnitude `liftMag S_r[j, x, e]`"
def hhfin(r : nat, j : nat, x : nat, e : nat) : prop := if svf then finite(h[r, j, e, x]) else finite(h[r, j, x, e])
  "the state entry is finite"
def gam(j : nat) : real := gg[j]             "`g_gamma[j]`, value head `j`'s decay (base 2)"
let sig := scale                             "`scale` as a real"

def QS(r : nat, t : nat, j : nat, e : nat) : real := sum(x < K: q[t, qh(j), x] * hh(r, j, x, e))
  "the inter-chunk dot `sum_x q[t, qh j, x] * S_r[j, x, e]`"
def PQS(r : nat, t : nat, j : nat, e : nat) : real :=
    sum(x < K: liftmag(bf16, q[t, qh(j), x]) * lhh(r, j, x, e))
  "its lifted magnitude"
def Aqk(t : nat, s : nat, j : nat) : real := sum(x < K: q[t, qh(j), x] * k[s, qh(j), x])
  "the score `sum_x q[t, qh j, x] * k[s, qh j, x]`"
def PA(t : nat, s : nat, j : nat) : real := sum(x < K: liftmag(bf16, q[t, qh(j), x]) * liftmag(bf16, k[s, qh(j), x]))
  "its lifted magnitude"
def gate(r : nat, t : nat, j : nat) : real :=
    if useG then exp2(g[t, j]) else if useGamma then exp2(gam(j) * (t - rowLo(r) + 1)) else 1
  "token `t`'s gate: `2^g[t, j]`; with `g_gamma`, `2^(gamma_j * (i + 1))`, `i` the local position; `1` with neither"
def wgt(r : nat, t : nat, s : nat, j : nat) : real :=
    if useG then exp2(g[t, j] - g[s, j]) else if useGamma then exp2(gam(j) * (t - s)) else 1
  "the pair's gate: `2^(g[t, j] - g[s, j])`; with `g_gamma`, `2^(gamma_j * (t - s))`; `1` with neither"

def ref(r : nat, t : nat, j : nat, e : nat) : real :=
    sig * (gate(r, t, j) * QS(r, t, j, e) + sum(s in rowLo(r)..(t + 1): Aqk(t, s, j) * wgt(r, t, s, j) * v[s, j, e]))
  "the exact output: `scale * (2^g[t] * q . S_r + sum_{s <= t} (q[t] . k[s]) * 2^(g[t] - g[s]) * v[s])`"
def Mabs(r : nat, t : nat, j : nat, e : nat) : real :=
    sum(s in rowLo(r)..(t + 1): |Aqk(t, s, j)| * wgt(r, t, s, j) * |v[s, j, e]|)
  "the intra-chunk term's magnitude: the scale of the `bfloat16` rounding of the scores"
def Mag(r : nat, t : nat, j : nat, e : nat) : real :=
    gate(r, t, j) * PQS(r, t, j, e)
      + sum(s in rowLo(r)..(t + 1): wgt(r, t, s, j) * PA(t, s, j) * liftmag(bf16, v[s, j, e]))
  "the lifted magnitude the dots' errors are relative to"
def Flo(r : nat, t : nat, j : nat, e : nat) : real :=
    1 + gate(r, t, j) + PQS(r, t, j, e)
      + sum(s in rowLo(r)..(t + 1): (1 + wgt(r, t, s, j) + PA(t, s, j)) * liftmag(bf16, v[s, j, e]))
  "the scale of the absolute floors"
def gamErr(j : nat) : real := if useGamma then 1 / 2^15 * |gam(j)| else 0
  "the relative error the `g_gamma` gates' computation adds (the `float32` products and their difference)"
def tol(r : nat, t : nat, j : nat, e : nat) : real :=
    1 / 2^8 * |ref(r, t, j, e)|
      + (1 + 1 / 2^8) * sig * (1 / 2^8 * Mabs(r, t, j, e) + (1 / 2^13 + gamErr(j)) * Mag(r, t, j, e)
          + 1 / 2^100 * Flo(r, t, j, e))
      + 1 / 2^130
  "the tolerance: the store's rounding of `ref`, the scores' rounding, the dots', `exp2`'s and the roundings' relative
   errors, the `g_gamma` exponents, and absolute floors"

def InRange(r : nat, t : nat, j : nat, e : nat) : prop :=
    (forall x < K: finite(q[t, qh(j), x]) and hhfin(r, j, x, e)) and
    (forall s in rowLo(r)..(t + 1): forall x < K: finite(k[s, qh(j), x])) and
    (forall s in rowLo(r)..rowHi(r): finite(v[s, j, e])) and
    (useGamma -> finite(gg[j]) and |gam(j)| <= 64 and gam(j) <= 1) and
    (useG -> g[t, j] <= 64 and forall s in rowLo(r)..(t + 1):
        finite(g[s, j]) and |g[s, j]| <= 2^64 and g[t, j] - g[s, j] <= 64) and
    PQS(r, t, j, e) <= 2^100 and gate(r, t, j) * PQS(r, t, j, e) <= 2^100 and
    (forall s in rowLo(r)..(t + 1): PA(t, s, j) <= 2^100 and wgt(r, t, s, j) * PA(t, s, j) <= 2^100) and
    Mag(r, t, j, e) + Flo(r, t, j, e) <= 2^100 and sig * (Mag(r, t, j, e) + Flo(r, t, j, e)) <= 2^100
  "the values the element reads are finite, the gates are moderate, and the magnitudes leave room in `float32`"

assume tables : varlen -> (0 <= cuAt(0) and (forall i < N: cuAt(i) <= cuAt(i + 1)) and cuAt(N) <= T and
    (forall r < NT: 0 <= seqAt(r) and seqAt(r) < N and 0 <= chkAt(r) and
        chkAt(r) * 64 < cuAt(nat(seqAt(r)) + 1) - cuAt(nat(seqAt(r)))) and
    (forall r < NT, r2 < NT: r != r2 -> not (seqAt(r) == seqAt(r2) and chkAt(r) == chkAt(r2))) and
    (forall n < N, c < T: c * 64 < cuAt(n + 1) - cuAt(n) ->
        exists r < NT: seqAt(r) == n and chkAt(r) == c))
  "the tables as `prepare_chunk_indices` builds them (or the same rows in any order, with `h`'s chunks in that order)"

writes o[rowLo(r) + q2, j, c2] for r < nrows, q2 < 64, j < HV, c2 < V if rowLo(r) + q2 < rowHi(r)
  "every token of every chunk, every value head and column"

ensure out_bound : forall r < nrows: forall t in rowLo(r)..rowHi(r): forall j < HV, e < V:
    InRange(r, t, j, e) -> finite(o[t, j, e]) and |o[t, j, e] - ref(r, t, j, e)| <= tol(r, t, j, e)
  "when the element is in range, a finite `bfloat16` within `tol` of `ref`"

gen cu := "np.concatenate([[0], np.cumsum([(((NT // N) + (1 if i < NT % N else 0)) - 1) * 64 + max(1, min(64, (T - (NT - N) * 64) // N)) for i in range(N)])]) if varlen else np.zeros(shape, dtype=np.int64)"
gen ci := "np.array([[n, c] for n in range(N) for c in range(-(-(cu[n + 1] - cu[n]) // 64))] or [[0, 0]]).reshape(shape) if varlen else np.zeros(shape, dtype=np.int64)"
gen g := "rng.standard_normal(shape) * 0.1"
gen gg := "-rng.random(shape) * 0.5"

instance setup_test_g { varlen = false, useG = true, useGamma = false, svf = false, B = 2, T = 128, H = 2, HV = 2, K = 64, V = 64, bk = 64, scale = 0.125, idxD = i32, N = 0, NT = 0 }
instance setup_test_gva { varlen = false, useG = true, useGamma = false, svf = false, B = 2, T = 128, H = 2, HV = 4, K = 64, V = 64, bk = 64, scale = 0.125, idxD = i32, N = 0, NT = 0 }
instance setup_test_nog { varlen = false, useG = false, useGamma = false, svf = false, B = 2, T = 128, H = 2, HV = 2, K = 64, V = 64, bk = 64, scale = 0.125, idxD = i32, N = 0, NT = 0 }
instance setup_det_varlen { varlen = true, useG = true, useGamma = false, svf = false, B = 1, T = 8192, H = 8, HV = 8, K = 128, V = 128, bk = 64, scale = 0.08838834764831843, idxD = i32, N = 2, NT = 129 }
instance setup_qwen3next { varlen = true, useG = true, useGamma = false, svf = true, B = 1, T = 32768, H = 16, HV = 32, K = 128, V = 128, bk = 64, scale = 0.08838834764831843, idxD = i32, N = 8, NT = 512 }
instance setup_gdn_default { varlen = true, useG = true, useGamma = false, svf = true, B = 1, T = 2000, H = 6, HV = 6, K = 256, V = 512, bk = 64, scale = 0.0625, idxD = i64, N = 5, NT = 35 }
instance setup_bench_h96 { varlen = false, useG = true, useGamma = false, svf = false, B = 1, T = 8192, H = 96, HV = 96, K = 128, V = 128, bk = 64, scale = 0.08838834764831843, idxD = i32, N = 0, NT = 0 }
instance setup_bench_h64_nog { varlen = false, useG = false, useGamma = false, svf = false, B = 4, T = 4096, H = 64, HV = 64, K = 128, V = 128, bk = 64, scale = 0.08838834764831843, idxD = i32, N = 0, NT = 0 }
instance setup_bench_d256 { varlen = false, useG = true, useGamma = false, svf = false, B = 8, T = 2048, H = 32, HV = 32, K = 256, V = 256, bk = 64, scale = 0.0625, idxD = i32, N = 0, NT = 0 }
instance setup_dims_60_100 { varlen = false, useG = true, useGamma = false, svf = false, B = 2, T = 500, H = 4, HV = 4, K = 60, V = 100, bk = 64, scale = 0.12909944487358058, idxD = i32, N = 0, NT = 0 }
instance setup_grid_edge { varlen = false, useG = true, useGamma = false, svf = true, B = 2047, T = 1, H = 16, HV = 32, K = 128, V = 128, bk = 64, scale = 0.08838834764831843, idxD = i32, N = 0, NT = 0 }
instance setup_retnet { varlen = false, useG = false, useGamma = true, svf = false, B = 2, T = 4096, H = 8, HV = 8, K = 128, V = 256, bk = 64, scale = 0.08838834764831843, idxD = i32, N = 0, NT = 0 }
instance setup_retnet_varlen { varlen = true, useG = false, useGamma = true, svf = false, B = 1, T = 8192, H = 8, HV = 8, K = 128, V = 256, bk = 64, scale = 0.08838834764831843, idxD = i64, N = 4, NT = 130 }
instance setup_lightning_h96 { varlen = false, useG = false, useGamma = true, svf = false, B = 1, T = 8192, H = 96, HV = 96, K = 128, V = 128, bk = 64, scale = 0.08838834764831843, idxD = i32, N = 0, NT = 0 }
instance setup_lightning_h16 { varlen = false, useG = false, useGamma = true, svf = false, B = 4, T = 2048, H = 16, HV = 16, K = 128, V = 128, bk = 64, scale = 0.08838834764831843, idxD = i32, N = 0, NT = 0 }
instance setup_test_g_bk32 { varlen = false, useG = true, useGamma = false, svf = false, B = 2, T = 128, H = 2, HV = 2, K = 64, V = 64, bk = 32, scale = 0.125, idxD = i32, N = 0, NT = 0 }
instance setup_det_varlen_bk32 { varlen = true, useG = true, useGamma = false, svf = false, B = 1, T = 8192, H = 8, HV = 8, K = 128, V = 128, bk = 32, scale = 0.08838834764831843, idxD = i32, N = 2, NT = 129 }
instance setup_dims_60_100_bk32 { varlen = false, useG = true, useGamma = false, svf = false, B = 2, T = 500, H = 4, HV = 4, K = 60, V = 100, bk = 32, scale = 0.12909944487358058, idxD = i32, N = 0, NT = 0 }
instance setup_bench_h96_bk128 { varlen = false, useG = true, useGamma = false, svf = false, B = 1, T = 8192, H = 96, HV = 96, K = 128, V = 128, bk = 128, scale = 0.08838834764831843, idxD = i32, N = 0, NT = 0 }
instance setup_bench_h64_nog_bk128 { varlen = false, useG = false, useGamma = false, svf = false, B = 4, T = 4096, H = 64, HV = 64, K = 128, V = 128, bk = 128, scale = 0.08838834764831843, idxD = i32, N = 0, NT = 0 }
instance setup_bench_d256_bk128 { varlen = false, useG = true, useGamma = false, svf = false, B = 8, T = 2048, H = 32, HV = 32, K = 256, V = 256, bk = 128, scale = 0.0625, idxD = i32, N = 0, NT = 0 }
instance setup_qwen3next_bk128 { varlen = true, useG = true, useGamma = false, svf = true, B = 1, T = 32768, H = 16, HV = 32, K = 128, V = 128, bk = 128, scale = 0.08838834764831843, idxD = i32, N = 8, NT = 512 }
instance setup_gdn_default_bk128 { varlen = true, useG = true, useGamma = false, svf = true, B = 1, T = 2000, H = 6, HV = 6, K = 256, V = 512, bk = 128, scale = 0.0625, idxD = i64, N = 5, NT = 35 }
instance setup_dims_60_100_bk128 { varlen = false, useG = true, useGamma = false, svf = false, B = 2, T = 500, H = 4, HV = 4, K = 60, V = 100, bk = 128, scale = 0.12909944487358058, idxD = i32, N = 0, NT = 0 }
instance setup_retnet_bk128 { varlen = false, useG = false, useGamma = true, svf = false, B = 2, T = 4096, H = 8, HV = 8, K = 128, V = 256, bk = 128, scale = 0.08838834764831843, idxD = i32, N = 0, NT = 0 }
instance setup_lightning_h96_bk128 { varlen = false, useG = false, useGamma = true, svf = false, B = 1, T = 8192, H = 96, HV = 96, K = 128, V = 128, bk = 128, scale = 0.08838834764831843, idxD = i32, N = 0, NT = 0 }
instance setup_qwen3next_1m { varlen = true, useG = true, useGamma = false, svf = true, B = 1, T = 1048576, H = 16, HV = 32, K = 128, V = 128, bk = 64, scale = 0.08838834764831843, idxD = i32, N = 256, NT = 16384 } notest
instance setup_qwen3next_1m_bk128 { varlen = true, useG = true, useGamma = false, svf = true, B = 1, T = 1048576, H = 16, HV = 32, K = 128, V = 128, bk = 128, scale = 0.08838834764831843, idxD = i32, N = 256, NT = 16384 } notest

witness setup_test_g_bk32
```
