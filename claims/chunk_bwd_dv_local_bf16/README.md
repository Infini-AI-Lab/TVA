# `chunk_bwd_dv_local_bf16`: intra-chunk value gradient (bfloat16), fla

Every covered launch ends normally; for every sequence `n`, token `p` of it, value head `hv < HV` and column `e < V`, `dv[p, hv, e]` is a finite `bfloat16` within `tol` of `ref = sum_{j = p}^{chunkEnd - 1} A[p, j] * dO[j, hv, e]`, `A = sigma * kq * 2^(g[j] - g[p])` (the gate factor `1` without a gate); every other byte is unchanged.

The kernel is `chunk_bwd_kernel_dv_local` of `source/chunk_o.py`; `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.ChunkBwdDvLocal.claim` in `Claim.lean`.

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
spec chunk_bwd_dv_local_bf16
  "Every covered launch ends normally; for every sequence `n`, token `p` of it, value head `hv < HV` and column `e < V`,
   `dv[p, hv, e]` is a finite `bfloat16` within `tol` of `ref = sum_{j = p}^{chunkEnd - 1} A[p, j] * dO[j, hv, e]`,
   `A = sigma * kq * 2^(g[j] - g[p])` (the gate factor `1` without a gate); every other byte is unchanged."
title "intra-chunk value gradient (bfloat16), fla"
namespace Claims.ChunkBwdDvLocal
source "source/chunk_o.py" kernel "chunk_bwd_kernel_dv_local"

param varlen : bool     "`IS_VARLEN = cu_seqlens is not None`"
param useG : bool       "`USE_G = g is not None`"
param B : nat           "`B = k.shape[0]` (`1` on a variable-length launch)"
param T : int32         "`T = k.shape[1]`"
param H : const         "`H = k.shape[2]`"
param HV : const        "`HV = do.shape[2]`"
param K : const         "`K = k.shape[-1]`"
param V : const         "`V = do.shape[-1]`"
param BT : const        "`BT = chunk_size`"
param BK : const        "the host's `min(max(next_power_of_2(K), 16), 128)`"
param BV : const        "the same for `V`"
param scale : double    "`scale` (the Python float)"
param idx_t : dtype {i32, i64}  "the tables' dtype (`cu_seqlens`'s; `chunk_indices` carries it)"
param N : nat           "variable length: the number of sequences (`cu_seqlens` has `N + 1` entries)"
param NT : nat          "variable length: the number of rows `NT = len(chunk_indices)`"

tensor q : bf16[B * T, H, K] in                      "`q`, contiguous `[B, T, H, K]`"
tensor k : bf16[B * T, H, K] in                      "`k`, contiguous `[B, T, H, K]`"
tensor g : f32[B * T, HV] in when useG               "`g`, contiguous `[B, T, HV]`"
tensor dO : bf16[B * T, HV, V] in                    "`do`, contiguous `[B, T, HV, V]`"
tensor dv : bf16[B * T, HV, V] inout                 "`dv = empty_like(do)`, written at the sequences' tokens"
tensor cu_seqlens : idx_t[N + 1] in when varlen      "variable length: `cu_seqlens`"
tensor chunk_indices : idx_t[NT, 2] in when varlen   "variable length: `chunk_indices`, `[NT, 2]` contiguous"

let nchunks := if varlen then NT else cdiv(T, BT)
  "the grid's `x`: `NT = len(chunk_indices)` (variable length) or `cdiv(T, BT)`"
let nseq := if varlen then N else B   "the number of sequences: `N`, or the rows of a fixed-length batch"

launch chunk_bwd_kernel_dv_local(q, k, if useG then some(g) else none, none, none, dO, dv,
    if varlen then some(cu_seqlens) else none, if varlen then some(chunk_indices) else none,
    scale, T, H, HV, K, V, BT, BK, BV, useG, 0, 0, varlen)
  grid (nchunks, B * HV)
  blocks [[BT], [BK], [BV], [BT, BT], [BT, BK], [BK, BT], [BT, BV], [BT, 1], [1, BT], [1, BK], [BK, 1], [1, BV]]
  num_warps = 4  num_stages = 3
translate style same_dtype = "convert"

require bt_ok : BT == 16 or BT == 32 or BT == 64   "`chunk_size` is `16`, `32` or `64`"
require bk_ok : pow2(BK) and 16 <= BK and BK <= 128  "`BK` a power of two in `[16, 128]`"
require bv_ok : pow2(BV) and 16 <= BV and BV <= 128  "`BV` a power of two in `[16, 128]`"
require K_ok : 0 < K and K <= 256            "head dim `1 <= K <= 256`"
require V_pos : 0 < V                        "`1 <= V`"
require V_le : V <= 2^16                     "`V <= 2^16`: the `int32` constants built from `V` do not wrap"
require hvv_lt : HV * V < 2^31               "`HV * V < 2^31`"
require H_pos : 0 < H                        "`H >= 1`"
require HV_pos : 0 < HV                      "`HV >= 1`"
require hv_dvd : HV % H == 0                 "`H` divides `HV` (grouped value heads)"
require B_pos : 0 < B                        "at least one batch row"
require varlen_B : varlen -> B == 1          "variable length: `B = 1`"
require T_ctx : T <= 2^22                    "`T` is a context length"
require B_le : B <= 8192                     "`B`, the batch rows, is a batch size"
require N_le : varlen -> N <= 8192           "variable length: `N`, the sequences, is a batch size"
require grid1_lt : B * HV < 2^16             "the grid's `y` axis (a limit of the kernel)"
require scale_ok : 1 / 2^32 <= scale and scale <= 2^32  "`scale` in `[2^-32, 2^32]`"

def cu(i : nat) : int := cu_seqlens[i]       "`cu_seqlens[i]`"
def seqat(r : nat) : int := chunk_indices[r, 0]   "`chunk_indices[r, 0]`: the sequence"
def chkat(r : nat) : int := chunk_indices[r, 1]   "`chunk_indices[r, 1]`: the chunk within it"
def lo(n : nat) : nat := if varlen then nat(cu(n)) else n * T   "sequence `n`'s first token of the flat token axis"
def hi(n : nat) : nat := if varlen then nat(cu(n + 1)) else n * T + T   "one past sequence `n`'s last token"
def cstart(n : nat, p : nat) : nat := lo(n) + (nat(p - lo(n)) // BT) * BT   "the start of token `p`'s chunk"
def cend(n : nat, p : nat) : nat := min(cstart(n, p) + BT, hi(n))   "the end of token `p`'s chunk"
def hk(hv : nat) : nat := hv // (HV // H)    "the query/key head of value head `hv`"

let sig := scale     "the host's double, a real"
let u := 1 / 2^24    "one `float32` rounding"

def kq(p : nat, j : nat, hv : nat) : real := sum(c < K: k[p, hk(hv), c] * q[j, hk(hv), c])
  "`sum_c k[p, h, c] * q[j, h, c]`, exact"
def kqmag(p : nat, j : nat, hv : nat) : real :=
    sum(c < K: liftmag(bf16, k[p, hk(hv), c]) * liftmag(bf16, q[j, hk(hv), c]))
  "its magnitude `sum_c liftMag k * liftMag q`"
def dg(p : nat, j : nat, hv : nat) : real := g[j, hv] - g[p, hv]   "the gate difference `g[j, hv] - g[p, hv]`, exact"
def wt(p : nat, j : nat, hv : nat) : real := if useG then exp2(dg(p, j, hv)) else 1
  "the exact gate factor `2^(g[j] - g[p])` (`1` without a gate)"
def aex(p : nat, j : nat, hv : nat) : real := sig * kq(p, j, hv) * wt(p, j, hv)
  "the exact entry `A[p, j] = sigma * kq * gate`"
def dov(j : nat, hv : nat, e : nat) : real := dO[j, hv, e]   "`dO[j, hv, e]`"
def domag(j : nat, hv : nat, e : nat) : real := liftmag(bf16, dO[j, hv, e])   "its lifted magnitude"
def ref(n : nat, p : nat, hv : nat, e : nat) : real :=
    sum(j in p..cend(n, p): aex(p, j, hv) * dov(j, hv, e))
  "the exact value gradient: `sum_{j = p}^{chunkEnd - 1} A[p, j] * dO[j, hv, e]`"
def werr(p : nat, j : nat, hv : nat) : real :=
    if useG then exp2(dg(p, j, hv)) * (exp2(u * |dg(p, j, hv)| + 1 / 2^149) * (1 + 1 / 2^22) - 1) + 1 / 2^126 else 0
  "the gate's error: the computed `exp2(fl(g[j] - g[p]))` is within `wErr` of `2^(g[j] - g[p])`; `0` without a gate"
def wup(p : nat, j : nat, hv : nat) : real := wt(p, j, hv) + werr(p, j, hv)   "the gate's upper bound, `wt + wErr`"
def amag(p : nat, j : nat, hv : nat) : real :=
    sig * (kqmag(p, j, hv) + 1 / 2^94) * (wt(p, j, hv) + 1 / 2^112) + 1 / 2^86
  "the magnitude behind entry `(p, j)`, with floors for the absolute errors of the `tl.dot`s and `exp2`"
def tol(n : nat, p : nat, hv : nat, e : nat) : real :=
    1 / 2^7 * sum(j in p..cend(n, p): |aex(p, j, hv)| * |dov(j, hv, e)|)
      + 1 / 2^13 * sum(j in p..cend(n, p): amag(p, j, hv) * domag(j, hv, e)) + 1 / 2^100
  "the tolerance: `2^-7 * sum |Aex * do| + 2^-13 * sum aMag * liftMag do + 2^-100`"

assume tables : varlen -> (0 <= cu(0) and (forall i < N: cu(i) <= cu(i + 1)) and cu(N) <= T and
    (forall r < NT: 0 <= seqat(r) and seqat(r) < N and 0 <= chkat(r) and
        chkat(r) * BT < cu(nat(seqat(r)) + 1) - cu(nat(seqat(r)))) and
    (forall r < NT, r2 < NT: r != r2 -> not (seqat(r) == seqat(r2) and chkat(r) == chkat(r2))) and
    (forall n < N, c < T: c * BT < cu(n + 1) - cu(n) ->
        exists r < NT: seqat(r) == n and chkat(r) == c))
  "the tables as `prepare_chunk_indices` builds them"
assume vals_tok : forall n < nseq: forall p in lo(n)..hi(n):
    (forall h < H, c < K: finite(q[p, h, c]) and finite(k[p, h, c])) and
    (forall hv < HV, e < V: finite(dO[p, hv, e]) and |dO[p, hv, e]| <= 2^100) and
    (useG -> forall hv < HV: finite(g[p, hv]))
  "every `q`, `k`, `do` component of a sequence finite, `|do| <= 2^100`, and with a gate every `g` finite"
assume vals_pair : forall n < nseq: forall p in lo(n)..hi(n): forall j in p..cend(n, p): forall hv < HV:
    (useG -> dg(p, j, hv) <= 64) and kqmag(p, j, hv) <= 2^100 and sig * kqmag(p, j, hv) * (1 + wup(p, j, hv)) <= 2^100
  "every pair `p <= j` of one chunk: `g[j] - g[p] <= 64`, `kqMag <= 2^100`, `sigma * kqMag * (1 + wUp) <= 2^100`"
assume vals_out : forall n < nseq: forall p in lo(n)..hi(n): forall hv < HV, e < V:
    sum(j in p..cend(n, p): sig * kqmag(p, j, hv) * wup(p, j, hv) * domag(j, hv, e)) <= 2^120
  "every output: room for the second `tl.dot` and the store"

writes dv[lo(n) + q2, hv, c2] for n < nseq, q2 < T, hv < HV, c2 < V if q2 < hi(n) - lo(n)
  "every token of every sequence, every value head and column"

ensure dv_bound : forall n < nseq: forall p in lo(n)..hi(n): forall hv < HV, e < V:
    finite(dv[p, hv, e]) and |dv[p, hv, e] - ref(n, p, hv, e)| <= tol(n, p, hv, e)
  "a finite `bfloat16` within `tol` of `ref`"

gen cu_seqlens := "np.concatenate([[0], np.cumsum([(((NT // N) + (1 if i < NT % N else 0)) - 1) * BT + max(1, min(BT, (T - (NT - N) * BT) // N)) for i in range(N)])]) if varlen else np.zeros(shape, dtype=np.int64)"
gen chunk_indices := "np.array([[n, c] for n in range(N) for c in range(-(-(cu_seqlens[n + 1] - cu_seqlens[n]) // BT))] or [[0, 0]]).reshape(shape) if varlen else np.zeros(shape, dtype=np.int64)"
gen g := "rng.standard_normal(shape) * 3"
gen dO := "rng.standard_normal(shape)"

instance setup_t63_g { varlen = false, useG = true, B = 1, T = 63, H = 1, HV = 1, K = 64, V = 64, BT = 64, BK = 64, BV = 64, scale = 0.125, idx_t = i32, N = 0, NT = 0 }
instance setup_t63_nog { varlen = false, useG = false, B = 1, T = 63, H = 1, HV = 1, K = 64, V = 64, BT = 64, BK = 64, BV = 64, scale = 0.125, idx_t = i32, N = 0, NT = 0 }
instance setup_t500_g { varlen = false, useG = true, B = 2, T = 500, H = 4, HV = 4, K = 60, V = 60, BT = 64, BK = 64, BV = 64, scale = 0.12909944487358058, idx_t = i32, N = 0, NT = 0 }
instance setup_t500_nog { varlen = false, useG = false, B = 2, T = 500, H = 4, HV = 4, K = 60, V = 60, BT = 64, BK = 64, BV = 64, scale = 0.12909944487358058, idx_t = i32, N = 0, NT = 0 }
instance setup_t1000_g { varlen = false, useG = true, B = 2, T = 1000, H = 2, HV = 8, K = 128, V = 128, BT = 64, BK = 128, BV = 128, scale = 0.08838834764831845, idx_t = i32, N = 0, NT = 0 }
instance setup_t1000_nog { varlen = false, useG = false, B = 2, T = 1000, H = 2, HV = 8, K = 128, V = 128, BT = 64, BK = 128, BV = 128, scale = 0.08838834764831845, idx_t = i32, N = 0, NT = 0 }
instance setup_t1024_g { varlen = false, useG = true, B = 3, T = 1024, H = 4, HV = 4, K = 100, V = 100, BT = 64, BK = 128, BV = 128, scale = 0.1, idx_t = i32, N = 0, NT = 0 }
instance setup_t1024_nog { varlen = false, useG = false, B = 3, T = 1024, H = 4, HV = 4, K = 100, V = 100, BT = 64, BK = 128, BV = 128, scale = 0.1, idx_t = i32, N = 0, NT = 0 }
instance setup_bt16_g { varlen = false, useG = true, B = 1, T = 64, H = 2, HV = 4, K = 32, V = 32, BT = 16, BK = 32, BV = 32, scale = 0.1767766952966369, idx_t = i32, N = 0, NT = 0 }
instance setup_bt16_nog { varlen = false, useG = false, B = 1, T = 64, H = 2, HV = 4, K = 32, V = 32, BT = 16, BK = 32, BV = 32, scale = 0.1767766952966369, idx_t = i32, N = 0, NT = 0 }
instance setup_bt32_g { varlen = false, useG = true, B = 1, T = 64, H = 2, HV = 4, K = 32, V = 32, BT = 32, BK = 32, BV = 32, scale = 0.1767766952966369, idx_t = i32, N = 0, NT = 0 }
instance setup_bt32_nog { varlen = false, useG = false, B = 1, T = 64, H = 2, HV = 4, K = 32, V = 32, BT = 32, BK = 32, BV = 32, scale = 0.1767766952966369, idx_t = i32, N = 0, NT = 0 }
instance setup_gdn_g { varlen = false, useG = true, B = 2, T = 1024, H = 6, HV = 6, K = 256, V = 512, BT = 64, BK = 128, BV = 128, scale = 0.0625, idx_t = i32, N = 0, NT = 0 }
instance setup_gdn_nog { varlen = false, useG = false, B = 2, T = 1024, H = 6, HV = 6, K = 256, V = 512, BT = 64, BK = 128, BV = 128, scale = 0.0625, idx_t = i32, N = 0, NT = 0 }
instance setup_qwen_g { varlen = false, useG = true, B = 1, T = 2048, H = 16, HV = 32, K = 128, V = 128, BT = 64, BK = 128, BV = 128, scale = 0.08838834764831845, idx_t = i32, N = 0, NT = 0 }
instance setup_qwen_nog { varlen = false, useG = false, B = 1, T = 2048, H = 16, HV = 32, K = 128, V = 128, BT = 64, BK = 128, BV = 128, scale = 0.08838834764831845, idx_t = i32, N = 0, NT = 0 }
instance setup_var1_g { varlen = true, useG = true, B = 1, T = 15, H = 4, HV = 4, K = 60, V = 60, BT = 64, BK = 64, BV = 64, scale = 0.12909944487358058, idx_t = i64, N = 1, NT = 1 }
instance setup_var1_nog { varlen = true, useG = false, B = 1, T = 15, H = 4, HV = 4, K = 60, V = 60, BT = 64, BK = 64, BV = 64, scale = 0.12909944487358058, idx_t = i64, N = 1, NT = 1 }
instance setup_var5_g { varlen = true, useG = true, B = 1, T = 2000, H = 4, HV = 4, K = 100, V = 100, BT = 64, BK = 128, BV = 128, scale = 0.1, idx_t = i64, N = 5, NT = 35 }
instance setup_var5_nog { varlen = true, useG = false, B = 1, T = 2000, H = 4, HV = 4, K = 100, V = 100, BT = 64, BK = 128, BV = 128, scale = 0.1, idx_t = i64, N = 5, NT = 35 }
instance setup_var3g_g { varlen = true, useG = true, B = 1, T = 1000, H = 2, HV = 8, K = 64, V = 64, BT = 64, BK = 64, BV = 64, scale = 0.125, idx_t = i64, N = 3, NT = 16 }
instance setup_var3g_nog { varlen = true, useG = false, B = 1, T = 1000, H = 2, HV = 8, K = 64, V = 64, BT = 64, BK = 64, BV = 64, scale = 0.125, idx_t = i64, N = 3, NT = 16 }
instance setup_var6_g { varlen = true, useG = true, B = 1, T = 4096, H = 4, HV = 8, K = 64, V = 64, BT = 64, BK = 64, BV = 64, scale = 0.125, idx_t = i64, N = 6, NT = 68 }
instance setup_var6_nog { varlen = true, useG = false, B = 1, T = 4096, H = 4, HV = 8, K = 64, V = 64, BT = 64, BK = 64, BV = 64, scale = 0.125, idx_t = i64, N = 6, NT = 68 }
instance setup_b1_g { varlen = false, useG = true, B = 1, T = 8192, H = 96, HV = 96, K = 128, V = 128, BT = 64, BK = 128, BV = 128, scale = 0.08838834764831845, idx_t = i32, N = 0, NT = 0 }
instance setup_b1_nog { varlen = false, useG = false, B = 1, T = 8192, H = 96, HV = 96, K = 128, V = 128, BT = 64, BK = 128, BV = 128, scale = 0.08838834764831845, idx_t = i32, N = 0, NT = 0 }
instance setup_b2_g { varlen = false, useG = true, B = 2, T = 16384, H = 16, HV = 16, K = 128, V = 128, BT = 64, BK = 128, BV = 128, scale = 0.08838834764831845, idx_t = i32, N = 0, NT = 0 }
instance setup_b2_nog { varlen = false, useG = false, B = 2, T = 16384, H = 16, HV = 16, K = 128, V = 128, BT = 64, BK = 128, BV = 128, scale = 0.08838834764831845, idx_t = i32, N = 0, NT = 0 }
instance setup_b3_g { varlen = false, useG = true, B = 4, T = 2048, H = 16, HV = 16, K = 128, V = 128, BT = 64, BK = 128, BV = 128, scale = 0.08838834764831845, idx_t = i32, N = 0, NT = 0 }
instance setup_b3_nog { varlen = false, useG = false, B = 4, T = 2048, H = 16, HV = 16, K = 128, V = 128, BT = 64, BK = 128, BV = 128, scale = 0.08838834764831845, idx_t = i32, N = 0, NT = 0 }
instance setup_b4_g { varlen = false, useG = true, B = 4, T = 4096, H = 64, HV = 64, K = 128, V = 128, BT = 64, BK = 128, BV = 128, scale = 0.08838834764831845, idx_t = i32, N = 0, NT = 0 }
instance setup_b4_nog { varlen = false, useG = false, B = 4, T = 4096, H = 64, HV = 64, K = 128, V = 128, BT = 64, BK = 128, BV = 128, scale = 0.08838834764831845, idx_t = i32, N = 0, NT = 0 }
instance setup_b5_g { varlen = false, useG = true, B = 8, T = 2048, H = 32, HV = 32, K = 256, V = 256, BT = 64, BK = 128, BV = 128, scale = 0.0625, idx_t = i32, N = 0, NT = 0 }
instance setup_b5_nog { varlen = false, useG = false, B = 8, T = 2048, H = 32, HV = 32, K = 256, V = 256, BT = 64, BK = 128, BV = 128, scale = 0.0625, idx_t = i32, N = 0, NT = 0 }
instance setup_b6_g { varlen = false, useG = true, B = 8, T = 1024, H = 8, HV = 8, K = 64, V = 64, BT = 64, BK = 64, BV = 64, scale = 0.125, idx_t = i32, N = 0, NT = 0 }
instance setup_b6_nog { varlen = false, useG = false, B = 8, T = 1024, H = 8, HV = 8, K = 64, V = 64, BT = 64, BK = 64, BV = 64, scale = 0.125, idx_t = i32, N = 0, NT = 0 }
instance setup_gdn_default_g { varlen = false, useG = true, B = 8, T = 2048, H = 6, HV = 6, K = 256, V = 512, BT = 64, BK = 128, BV = 128, scale = 0.0625, idx_t = i32, N = 0, NT = 0 }
instance setup_gdn_default_nog { varlen = false, useG = false, B = 8, T = 2048, H = 6, HV = 6, K = 256, V = 512, BT = 64, BK = 128, BV = 128, scale = 0.0625, idx_t = i32, N = 0, NT = 0 }
instance setup_rows_g { varlen = false, useG = true, B = 4369, T = 16, H = 15, HV = 15, K = 16, V = 16, BT = 16, BK = 16, BV = 16, scale = 0.25, idx_t = i32, N = 0, NT = 0 }
instance setup_rows_nog { varlen = false, useG = false, B = 4369, T = 16, H = 15, HV = 15, K = 16, V = 16, BT = 16, BK = 16, BV = 16, scale = 0.25, idx_t = i32, N = 0, NT = 0 }
instance setup_var3_g { varlen = true, useG = true, B = 1, T = 1000, H = 4, HV = 4, K = 64, V = 64, BT = 64, BK = 64, BV = 64, scale = 0.125, idx_t = i64, N = 3, NT = 16 }
instance setup_var3_nog { varlen = true, useG = false, B = 1, T = 1000, H = 4, HV = 4, K = 64, V = 64, BT = 64, BK = 64, BV = 64, scale = 0.125, idx_t = i64, N = 3, NT = 16 }
instance setup_train_i32_g { varlen = true, useG = true, B = 1, T = 65536, H = 16, HV = 32, K = 128, V = 128, BT = 64, BK = 128, BV = 128, scale = 0.08838834764831845, idx_t = i32, N = 6, NT = 1027 }
instance setup_train_i32_nog { varlen = true, useG = false, B = 1, T = 65536, H = 16, HV = 32, K = 128, V = 128, BT = 64, BK = 128, BV = 128, scale = 0.08838834764831845, idx_t = i32, N = 6, NT = 1027 }
instance setup_train_i64_g { varlen = true, useG = true, B = 1, T = 65536, H = 16, HV = 32, K = 128, V = 128, BT = 64, BK = 128, BV = 128, scale = 0.08838834764831845, idx_t = i64, N = 6, NT = 1027 }
instance setup_train_i64_nog { varlen = true, useG = false, B = 1, T = 65536, H = 16, HV = 32, K = 128, V = 128, BT = 64, BK = 128, BV = 128, scale = 0.08838834764831845, idx_t = i64, N = 6, NT = 1027 }

witness setup_bt16_g unfold
```
