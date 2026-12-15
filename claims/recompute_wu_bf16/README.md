# `recompute_wu_bf16`: the WY representation's `w` and `u` of the gated DeltaNet's chunks (bfloat16), fla

Every covered launch ends normally; for every sequence `n` (a row of a padded batch, or `[cu[n], cu[n+1])` of a packed one), token `p` of it, value head `h` and column, `u[p, h, c]` is a finite `bfloat16` within `tolU` of `sum_s A[p, h, s] * vb[s, h, c]` (`vb` the kernel's own `bfloat16` operand of line 115) and `w[p, h, c]` is a finite `bfloat16` within `tolW` of the exact `sum_s A[p, h, s] * k[s, h / (HV / H), c] * beta[s, h] * 2^g[s, h]`, `s` over the 64-token chunk of `p` inside its sequence; every other byte is unchanged.

The kernel is `recompute_w_u_fwd_kernel` of `source/wy_fast.py`; `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.RecomputeWU.claim` in `Claim.lean`.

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
spec recompute_wu_bf16
  "Every covered launch ends normally; for every sequence `n` (a row of a padded batch, or `[cu[n], cu[n+1])` of a packed
   one), token `p` of it, value head `h` and column, `u[p, h, c]` is a finite `bfloat16` within `tolU` of
   `sum_s A[p, h, s] * vb[s, h, c]` (`vb` the kernel's own `bfloat16` operand of line 115) and `w[p, h, c]` is a finite
   `bfloat16` within `tolW` of the exact `sum_s A[p, h, s] * k[s, h / (HV / H), c] * beta[s, h] * 2^g[s, h]`, `s` over the
   64-token chunk of `p` inside its sequence; every other byte is unchanged."
title "the WY representation's `w` and `u` of the gated DeltaNet's chunks (bfloat16), fla"
namespace Claims.RecomputeWU
source "source/wy_fast.py" kernel "recompute_w_u_fwd_kernel"

param isVarlen : bool   "`IS_VARLEN = cu_seqlens is not None`"
param beta_t : dtype {f32, bf16}  "`beta.dtype`: `float32` or `bfloat16`"
param idx : dtype {i32, i64}      "the tables' dtype (`cu_seqlens`'s; `chunk_indices` carries it)"
param B : nat           "`B = k.shape[0]` (`1` for a packed batch)"
param T : int32         "`T = k.shape[1]`, the runtime scalar `T` (the packed batch's total tokens)"
param H : const         "`H = k.shape[2]`, the key heads"
param HV : const        "`HV = v.shape[2]`, the value heads"
param K : const         "`K = k.shape[3]`"
param V : const         "`V = v.shape[3]`"
param N : nat           "`N`, the packed sequences (`cu_seqlens.shape[0] - 1`; unused when padded)"
param NT : nat          "`NT = len(chunk_indices)`, the grid's axis 0 when packed (unused when padded)"

tensor k : bf16[B * T, H, K] in            "`k`: contiguous `bfloat16` `[B, T, H, K]`"
tensor v : bf16[B * T, HV, V] in           "`v`: contiguous `bfloat16` `[B, T, HV, V]`"
tensor beta : beta_t[B * T, HV] in         "`beta`: contiguous `[B, T, HV]`, `float32` or `bfloat16`"
tensor A : bf16[B * T, HV, 64] in          "`A`: contiguous `bfloat16` `[B, T, HV, 64]`"
tensor g : f32[B * T, HV] in               "`g`: contiguous `float32` `[B, T, HV]`"
tensor w : bf16[B * T, HV, K] out          "`w`: the fresh output `[B, T, HV, K]`, `bfloat16`"
tensor u : bf16[B * T, HV, V] out          "`u`: the fresh output `[B, T, HV, V]`, `bfloat16`"
tensor cu : idx[N + 1] in when isVarlen    "`cu_seqlens`: `[N + 1]`"
tensor ci : idx[NT, 2] in when isVarlen    "`chunk_indices`: `[NT, 2]`"

let g0 := if isVarlen then NT else cdiv(T, 64)
  "the grid's axis 0 (source line 191): `len(chunk_indices)` packed, `cdiv(T, 64)` padded"
let nseq := if isVarlen then N else B   "the number of sequences: `N`, or the rows of a padded batch"

launch recompute_w_u_fwd_kernel(k, v, beta, w, u, A, g, cu, ci, T, H, HV, K, V, 64, 64, 64, True, isVarlen)
  grid (g0, B * HV)
  blocks [[64], [64, 1], [1, 64], [64, 64]]
  num_warps = 4  num_stages = 3
translate style int_conv = "cast"

require h_pos : 1 <= H                      "at least one key head"
require hv_pos : 1 <= HV                    "at least one value head"
require hv_div : HV % H == 0                "`HV` is a multiple of `H` (grouped value attention; `chunk_gated_delta_rule` checks it, `fla/ops/gated_delta_rule/chunk.py:526-530`)"
require k_pos : 1 <= K                      "`K >= 1`"
require v_pos : 1 <= V                      "`V >= 1`"
require K_lt : K + 64 <= 2^31               "the column offsets `o_k` (line 124) and the comparison with `K` (line 125) are `int32`"
require V_lt : V + 64 <= 2^31               "as `K_lt`, lines 110-111"
require t_ctx : T <= 2^22                   "`T` is a context length (the sequence length, or the packed batch's total tokens)"
require b_batch : B <= 8192                 "`B` is a batch size (the padded batch's sequences; `1` when packed)"
require n_batch : isVarlen -> N <= 8192     "`N` is a batch size (the packed batch's sequences)"
require size_lt : (B * T + 64) * HV * (K + V + 64) < 2^62
  "the element offsets, masked lanes included, stay far inside `int64` (tensors far below `2^62` elements)"
require varlen_b : isVarlen -> B == 1       "a packed batch is `[1, T, ., .]` (`chunk_gated_delta_rule` requires it with `cu_seqlens`, `chunk.py:551-553`)"
require n_lt : isVarlen -> N < 2^31         "**kernel limit**: fewer than `2^31` sequences (line 94 truncates the sequence index to `int32`)"

def cuAt(i : nat) : int := cu[i]                 "`cu_seqlens[i]`"
def seqAt(r : nat) : int := ci[r, 0]             "`chunk_indices[r, 0]`: the sequence of program `r`"
def chkAt(r : nat) : int := ci[r, 1]             "`chunk_indices[r, 1]`: the chunk of program `r` in its sequence"
def lo(n : nat) : nat := if isVarlen then nat(cuAt(n)) else n * T
  "sequence `n`'s first token of the flat token axis"
def hi(n : nat) : nat := if isVarlen then nat(cuAt(n + 1)) else n * T + T   "one past sequence `n`'s last token"
def cs(n : nat, p : nat) : nat := lo(n) + (nat(p - lo(n)) // 64) * 64   "the first token of flat token `p`'s chunk"
def hk(h : nat) : nat := h // (HV // H)    "the key head that value head `h` reads"

def vbr(f : nat, h : nat, c : nat) : real := cvt(bf16, fmul(cvt(beta_t, v[f, h, c]), beta[f, h]))
  "line 115's operand `b_vb` for `v[f, h, c]`: with a `float32` `beta`, the `bfloat16` rounding of the `float32` product `v * beta`; with a `bfloat16` `beta`, the `bfloat16` product"
def vbmag(f : nat, h : nat, c : nat) : real := liftmag(bf16, cvt(bf16, fmul(cvt(beta_t, v[f, h, c]), beta[f, h])))
  "its lifted magnitude"
def uRef(n : nat, p : nat, h : nat, c : nat) : real :=
    sum(j < 64 where cs(n, p) + j < hi(n): A[p, h, j] * vbr(cs(n, p) + j, h, c))
  "the reference of `u[p, h, c]`: `sum_j A[p, h, j] * vb[cs + j, h, c]` over the columns inside the sequence"
def uMag(n : nat, p : nat, h : nat, c : nat) : real :=
    sum(j < 64 where cs(n, p) + j < hi(n): liftmag(bf16, A[p, h, j]) * vbmag(cs(n, p) + j, h, c))
  "the products' lifted magnitudes, the `L` of `Device.DotBF16` for line 116's dot"
def tolU(n : nat, p : nat, h : nat, c : nat) : real :=
    1 / 2^8 * |uRef(n, p, h, c)| + 1 / 2^15 * uMag(n, p, h, c) + 1 / 2^119
  "the tolerance of `u`: one `bfloat16` rounding of the result, the dot product's error relative to `L`, an absolute floor"

def kbX(f : nat, h : nat, c : nat) : real := k[f, hk(h), c] * beta[f, h]   "`k[f, h / (HV/H), c] * beta[f, h]`, exactly"
def gE(f : nat, h : nat) : real := exp2(g[f, h])                          "`2^g[f, h]`, exactly"
def wRef(n : nat, p : nat, h : nat, c : nat) : real :=
    sum(j < 64 where cs(n, p) + j < hi(n): A[p, h, j] * kbX(cs(n, p) + j, h, c) * gE(cs(n, p) + j, h))
  "the reference of `w[p, h, c]`: `sum_j A[p, h, j] * k * beta * 2^g` over the columns inside the sequence, exactly"
def wMag(n : nat, p : nat, h : nat, c : nat) : real :=
    sum(j < 64 where cs(n, p) + j < hi(n): liftmag(bf16, A[p, h, j]) * |kbX(cs(n, p) + j, h, c)| * gE(cs(n, p) + j, h))
  "`sum_j liftMag A * |k * beta| * 2^g`: the scale of the per-term roundings (line 132) and of the dot product's error"
def wFloor(n : nat, p : nat, h : nat, c : nat) : real :=
    sum(j < 64 where cs(n, p) + j < hi(n): liftmag(bf16, A[p, h, j]) * (|kbX(cs(n, p) + j, h, c)| + 1))
  "`sum_j liftMag A * (|k * beta| + 1)`: the scale of the absolute floors"
def tolW(n : nat, p : nat, h : nat, c : nat) : real :=
    1 / 2^6 * wMag(n, p, h, c) + 1 / 2^124 * wFloor(n, p, h, c) + 1 / 2^119
  "the tolerance of `w`"

assume vals_k : forall f < B * T, h < H, c < K: finite(k[f, h, c]) and |k[f, h, c]| <= 2^32
  "every `k` element finite, `|k| <= 2^32`"
assume vals_v : forall f < B * T, h < HV, c < V: finite(v[f, h, c]) and |v[f, h, c]| <= 2^32
  "every `v` element finite, `|v| <= 2^32`"
assume vals_beta : forall f < B * T, h < HV: finite(beta[f, h]) and |beta[f, h]| <= 2^8
  "every `beta` element finite, `|beta| <= 2^8`"
assume vals_g : forall f < B * T, h < HV: finite(g[f, h]) and g[f, h] <= 8
  "every `g` element finite, `g <= 8` (any negative value)"
assume vals_A : forall f < B * T, h < HV, j < 64: finite(A[f, h, j]) and |A[f, h, j]| <= 2^64
  "every `A` element (all 64 columns of every row) finite, `|A| <= 2^64`"
assume tables : isVarlen -> (cuAt(0) == 0 and cuAt(N) == T and (forall i < N: cuAt(i) <= cuAt(i + 1)) and
    (forall r < NT: 0 <= seqAt(r) and seqAt(r) < N and 0 <= chkAt(r) and
        chkAt(r) * 64 < cuAt(nat(seqAt(r)) + 1) - cuAt(nat(seqAt(r)))) and
    (forall r < NT, r2 < NT: r != r2 -> not (seqAt(r) == seqAt(r2) and chkAt(r) == chkAt(r2))) and
    (forall n < N, c < T: c * 64 < cuAt(n + 1) - cuAt(n) ->
        exists r < NT: seqAt(r) == n and chkAt(r) == c))
  "`cu_seqlens` non-decreasing from `0` to `T`, and `chunk_indices` listing each (sequence, chunk of 64 tokens) pair exactly once, in any order, as `prepare_chunk_indices` builds it"

ensure u_bound : forall n < nseq: forall p in lo(n)..hi(n): forall h < HV, c < V:
    finite(u[p, h, c]) and |u[p, h, c] - uRef(n, p, h, c)| <= tolU(n, p, h, c)
  "every `u[p, h, c]` is a finite `bfloat16` within `tolU` of `uRef`"
ensure w_bound : forall n < nseq: forall p in lo(n)..hi(n): forall h < HV, c < K:
    finite(w[p, h, c]) and |w[p, h, c] - wRef(n, p, h, c)| <= tolW(n, p, h, c)
  "every `w[p, h, c]` is a finite `bfloat16` within `tolW` of `wRef`"

gen cu := "(np.concatenate([[0], np.cumsum([0] * (N - NT) + [5] * (NT - 1) + [T - 5 * (NT - 1)])]) if NT < N else np.concatenate([[0], np.cumsum([(((NT // N) + (1 if i < NT % N else 0)) - 1) * 64 + ((T - 64 * (NT - N)) // N + (1 if i < (T - 64 * (NT - N)) % N else 0)) for i in range(N)])])) if isVarlen else np.zeros(shape, dtype=np.int64)"
gen ci := "np.array([[n, c] for n in range(N) for c in range(-(-(cu[n + 1] - cu[n]) // 64))] or [[0, 0]]).reshape(shape) if isVarlen else np.zeros(shape, dtype=np.int64)"
gen g := "-np.abs(rng.standard_normal(shape))"

instance setup_chunk_b4_t1024_h4_d128 { isVarlen = false, B = 4, T = 1024, H = 4, HV = 4, K = 128, V = 128, N = 0, NT = 0, beta_t = f32, idx = i64 }  "`tests/ops/test_gdn.py:157, 162` (`test_chunk`), in `float16` there, here in `bfloat16`: `B = 4`, `T = 1024`, `H = 4`, `HV = 4`, `K = 128`, `V = 128`, padded, `float32` `beta`; `NT = 16`."
instance setup_chunk_b2_t75_h4_d64 { isVarlen = false, B = 2, T = 75, H = 4, HV = 4, K = 64, V = 64, N = 0, NT = 0, beta_t = f32, idx = i64 }  "`tests/ops/test_gdn.py:158`, in `float16` there, here in `bfloat16`: `B = 2`, `T = 75`, `H = 4`, `HV = 4`, `K = 64`, `V = 64`, padded, `float32` `beta`; `NT = 2`."
instance setup_chunk_b2_t500_h3_d60 { isVarlen = false, B = 2, T = 500, H = 3, HV = 3, K = 60, V = 60, N = 0, NT = 0, beta_t = f32, idx = i64 }  "`tests/ops/test_gdn.py:159`, in `float16` there, here in `bfloat16`: `B = 2`, `T = 500`, `H = 3`, `HV = 3`, `K = 60`, `V = 60`, padded, `float32` `beta`; `NT = 8`."
instance setup_chunk_b2_t1000_h3_d64 { isVarlen = false, B = 2, T = 1000, H = 3, HV = 3, K = 64, V = 64, N = 0, NT = 0, beta_t = f32, idx = i64 }  "`tests/ops/test_gdn.py:160`, in `float16` there, here in `bfloat16`: `B = 2`, `T = 1000`, `H = 3`, `HV = 3`, `K = 64`, `V = 64`, padded, `float32` `beta`; `NT = 16`."
instance setup_chunk_b3_t1024_h4_d100 { isVarlen = false, B = 3, T = 1024, H = 4, HV = 4, K = 100, V = 100, N = 0, NT = 0, beta_t = f32, idx = i64 }  "`tests/ops/test_gdn.py:161`, in `float16` there, here in `bfloat16`: `B = 3`, `T = 1024`, `H = 4`, `HV = 4`, `K = 100`, `V = 100`, padded, `float32` `beta`; `NT = 16`."
instance setup_chunk_b2_t1500_h4_d128 { isVarlen = false, B = 2, T = 1500, H = 4, HV = 4, K = 128, V = 128, N = 0, NT = 0, beta_t = f32, idx = i64 }  "`tests/ops/test_gdn.py:163`, in `float16` there, here in `bfloat16`: `B = 2`, `T = 1500`, `H = 4`, `HV = 4`, `K = 128`, `V = 128`, padded, `float32` `beta`; `NT = 24`."
instance setup_chunk_b4_t2048_h8_d64 { isVarlen = false, B = 4, T = 2048, H = 8, HV = 8, K = 64, V = 64, N = 0, NT = 0, beta_t = f32, idx = i64 }  "`tests/ops/test_gdn.py:164`, in `float16` there, here in `bfloat16`: `B = 4`, `T = 2048`, `H = 8`, `HV = 8`, `K = 64`, `V = 64`, padded, `float32` `beta`; `NT = 32`."
instance setup_chunk_b2_t256_h2_hv4_d64 { isVarlen = false, B = 2, T = 256, H = 2, HV = 4, K = 64, V = 64, N = 0, NT = 0, beta_t = f32, idx = i64 }  "`tests/ops/test_gdn.py:165`, in `float16` there, here in `bfloat16`: `B = 2`, `T = 256`, `H = 2`, `HV = 4`, `K = 64`, `V = 64`, padded, `float32` `beta`; `NT = 4`."
instance setup_chunk_b2_t512_h2_hv8_d64 { isVarlen = false, B = 2, T = 512, H = 2, HV = 8, K = 64, V = 64, N = 0, NT = 0, beta_t = f32, idx = i64 }  "`tests/ops/test_gdn.py:166`, in `float16` there, here in `bfloat16`: `B = 2`, `T = 512`, `H = 2`, `HV = 8`, `K = 64`, `V = 64`, padded, `float32` `beta`; `NT = 8`."
instance setup_chunk_b2_t1024_h4_hv8_d128 { isVarlen = false, B = 2, T = 1024, H = 4, HV = 8, K = 128, V = 128, N = 0, NT = 0, beta_t = f32, idx = i64 }  "`tests/ops/test_gdn.py:167`, in `float16` there, here in `bfloat16`: `B = 2`, `T = 1024`, `H = 4`, `HV = 8`, `K = 128`, `V = 128`, padded, `float32` `beta`; `NT = 16`."
instance setup_wu_b2_t128_h2_d64 { isVarlen = false, B = 2, T = 128, H = 2, HV = 2, K = 64, V = 64, N = 0, NT = 0, beta_t = bf16, idx = i64 }  "`tests/ops/test_gdn_kernels.py:165, 167` (`test_recompute_w_u_fwd`; the test's `bfloat16` `beta`, line 185): `B = 2`, `T = 128`, `H = 2`, `HV = 2`, `K = 64`, `V = 64`, padded, `bfloat16` `beta`; `NT = 2`."
instance setup_wu_b2_t128_h2_hv4_d64 { isVarlen = false, B = 2, T = 128, H = 2, HV = 4, K = 64, V = 64, N = 0, NT = 0, beta_t = bf16, idx = i64 }  "`tests/ops/test_gdn_kernels.py:166`: `B = 2`, `T = 128`, `H = 2`, `HV = 4`, `K = 64`, `V = 64`, padded, `bfloat16` `beta`; `NT = 2`."
instance setup_wu_b1_t256_h4_d32 { isVarlen = false, B = 1, T = 256, H = 4, HV = 4, K = 32, V = 32, N = 0, NT = 0, beta_t = bf16, idx = i64 }  "`tests/ops/test_gdn_kernels.py:168` (run in `float16` there): `B = 1`, `T = 256`, `H = 4`, `HV = 4`, `K = 32`, `V = 32`, padded, `bfloat16` `beta`; `NT = 4`."
instance setup_qwen3next_b2_t4096 { isVarlen = false, B = 2, T = 4096, H = 16, HV = 32, K = 128, V = 128, N = 0, NT = 0, beta_t = f32, idx = i64 }  "Qwen3-Next's gated DeltaNet heads (16 key, 32 value heads of 128): `B = 2`, `T = 4096`, `H = 16`, `HV = 32`, `K = 128`, `V = 128`, padded, `float32` `beta`; `NT = 64`."
instance setup_fla_gdn_b2_t4096 { isVarlen = false, B = 2, T = 4096, H = 6, HV = 6, K = 256, V = 512, N = 0, NT = 0, beta_t = f32, idx = i64 }  "fla's `GatedDeltaNet` defaults (`fla/layers/gated_deltanet.py:93-96`: 6 heads, head dim 256, `expand_v = 2`): `B = 2`, `T = 4096`, `H = 6`, `HV = 6`, `K = 256`, `V = 512`, padded, `float32` `beta`; `NT = 64`."
instance setup_doc_b4_t2048_h4_hv8_d512 { isVarlen = false, B = 4, T = 2048, H = 4, HV = 8, K = 512, V = 512, N = 0, NT = 0, beta_t = bf16, idx = i64 }  "the example of `chunk_gated_delta_rule`'s docstring (`fla/ops/gated_delta_rule/chunk.py:487, 491`: `bfloat16` `beta`): `B = 4`, `T = 2048`, `H = 4`, `HV = 8`, `K = 512`, `V = 512`, padded, `bfloat16` `beta`; `NT = 32`."
instance setup_varlen_h4_d60_n1 { isVarlen = true, B = 1, T = 15, H = 4, HV = 4, K = 60, V = 60, N = 1, NT = 1, beta_t = f32, idx = i64 }  "`tests/ops/test_gdn.py:758` (`test_chunk_varlen`), in `float16` there, here in `bfloat16`: `B = 1`, `T = 15`, `H = 4`, `HV = 4`, `K = 60`, `V = 60`, packed, `cu_seqlens = [0, 15]`, `i64`, `float32` `beta`; `NT = 1`."
instance setup_varlen_h4_d64_n3 { isVarlen = true, B = 1, T = 1000, H = 4, HV = 4, K = 64, V = 64, N = 3, NT = 16, beta_t = f32, idx = i64 }  "`tests/ops/test_gdn.py:759-760`, in `float16` there, here in `bfloat16`: `B = 1`, `T = 1000`, `H = 4`, `HV = 4`, `K = 64`, `V = 64`, packed, `cu_seqlens = [0, 256, 500, 1000]`, `i64`, `float32` `beta`; `NT = 16`."
instance setup_varlen_h4_d100_n5 { isVarlen = true, B = 1, T = 2000, H = 4, HV = 4, K = 100, V = 100, N = 5, NT = 35, beta_t = f32, idx = i64 }  "`tests/ops/test_gdn.py:761`, in `float16` there, here in `bfloat16`: `B = 1`, `T = 2000`, `H = 4`, `HV = 4`, `K = 100`, `V = 100`, packed, `cu_seqlens = [0, 15, 100, 300, 1200, 2000]`, `i64`, `float32` `beta`; `NT = 35`."
instance setup_varlen_h2_hv4_d64_n3 { isVarlen = true, B = 1, T = 1000, H = 2, HV = 4, K = 64, V = 64, N = 3, NT = 16, beta_t = f32, idx = i64 }  "`tests/ops/test_gdn.py:762`, in `float16` there, here in `bfloat16`: `B = 1`, `T = 1000`, `H = 2`, `HV = 4`, `K = 64`, `V = 64`, packed, `cu_seqlens = [0, 256, 500, 1000]`, `i64`, `float32` `beta`; `NT = 16`."
instance setup_varlen_h2_hv8_d64_n3 { isVarlen = true, B = 1, T = 1000, H = 2, HV = 8, K = 64, V = 64, N = 3, NT = 16, beta_t = f32, idx = i64 }  "`tests/ops/test_gdn.py:763`, in `float16` there, here in `bfloat16`: `B = 1`, `T = 1000`, `H = 2`, `HV = 8`, `K = 64`, `V = 64`, packed, `cu_seqlens = [0, 256, 500, 1000]`, `i64`, `float32` `beta`; `NT = 16`."
instance setup_wu_varlen_h2_d64 { isVarlen = true, B = 1, T = 128, H = 2, HV = 2, K = 64, V = 64, N = 2, NT = 2, beta_t = bf16, idx = i64 }  "`tests/ops/test_gdn_kernels.py:1099, 1102` (`test_recompute_w_u_fwd_varlen`; the test's `bfloat16` `beta`, line 1120): `B = 1`, `T = 128`, `H = 2`, `HV = 2`, `K = 64`, `V = 64`, packed, `cu_seqlens = [0, 64, 128]`, `i64`, `bfloat16` `beta`; `NT = 2`."
instance setup_wu_varlen_h2_hv4_d64 { isVarlen = true, B = 1, T = 256, H = 2, HV = 4, K = 64, V = 64, N = 2, NT = 4, beta_t = bf16, idx = i64 }  "`tests/ops/test_gdn_kernels.py:1100`: `B = 1`, `T = 256`, `H = 2`, `HV = 4`, `K = 64`, `V = 64`, packed, `cu_seqlens = [0, 128, 256]`, `i64`, `bfloat16` `beta`; `NT = 4`."
instance setup_wu_varlen_h1_d64 { isVarlen = true, B = 1, T = 128, H = 1, HV = 1, K = 64, V = 64, N = 2, NT = 2, beta_t = bf16, idx = i64 }  "`tests/ops/test_gdn_kernels.py:1101`: `B = 1`, `T = 128`, `H = 1`, `HV = 1`, `K = 64`, `V = 64`, packed, `cu_seqlens = [0, 64, 128]`, `i64`, `bfloat16` `beta`; `NT = 2`."
instance setup_doc_varlen_h4_hv8_d512 { isVarlen = true, B = 1, T = 8192, H = 4, HV = 8, K = 512, V = 512, N = 4, NT = 128, beta_t = bf16, idx = i64 }  "the packed example of `chunk_gated_delta_rule`'s docstring (`fla/ops/gated_delta_rule/chunk.py:491, 502`): `B = 1`, `T = 8192`, `H = 4`, `HV = 8`, `K = 512`, `V = 512`, packed, `cu_seqlens = [0, 2048, 4096, 6144, 8192]`, `i64`, `bfloat16` `beta`; `NT = 128`."
instance setup_qwen3next_varlen_i32 { isVarlen = true, B = 1, T = 16384, H = 16, HV = 32, K = 128, V = 128, N = 8, NT = 260, beta_t = f32, idx = i32 }  "Qwen3-Next's heads over a packed batch with `int32` `cu_seqlens`: `B = 1`, `T = 16384`, `H = 16`, `HV = 32`, `K = 128`, `V = 128`, packed, `cu_seqlens = [0, 1, 777, 2048, 4097, 8192, 8256, 12000, 16384]`, `i32`, `float32` `beta`; `NT = 260`."
instance setup_edge_t1_k1_v1 { isVarlen = false, B = 1, T = 1, H = 1, HV = 1, K = 1, V = 1, N = 0, NT = 0, beta_t = f32, idx = i64 }  "one token, `K = V = 1`: `B = 1`, `T = 1`, `H = 1`, `HV = 1`, `K = 1`, `V = 1`, padded, `float32` `beta`; `NT = 1`."
instance setup_edge_varlen_empty { isVarlen = true, B = 1, T = 70, H = 2, HV = 2, K = 64, V = 64, N = 4, NT = 3, beta_t = f32, idx = i32 }  "packed, with empty sequences: `B = 1`, `T = 70`, `H = 2`, `HV = 2`, `K = 64`, `V = 64`, packed, `cu_seqlens = [0, 0, 5, 5, 70]`, `i32`, `float32` `beta`; `NT = 3`."
instance setup_edge_varlen_132x1 { isVarlen = true, B = 1, T = 132, H = 2, HV = 4, K = 128, V = 64, N = 132, NT = 132, beta_t = f32, idx = i64 }  "packed, 132 one-token sequences: `B = 1`, `T = 132`, `H = 2`, `HV = 4`, `K = 128`, `V = 64`, packed, `cu_seqlens = [0, 1, …, 132]`, `i64`, `float32` `beta`; `NT = 132`."
instance setup_gdp_b2_t4096_h6_k256_v512 { isVarlen = false, B = 2, T = 4096, H = 6, HV = 6, K = 256, V = 512, N = 0, NT = 0, beta_t = bf16, idx = i64 }  "fla's `GatedDeltaProduct` defaults (`fla/layers/gated_deltaproduct.py:38-51`: 6 heads, `K = 256`, `V = 512`, 2 Householder steps, so `T = 2·2048` interleaved tokens; `bfloat16` `beta`, line 229, through `fla/ops/gated_delta_product/chunk.py:82`): `B = 2`, `T = 4096`, `H = 6`, `HV = 6`, `K = 256`, `V = 512`, padded, `bfloat16` `beta`; `NT = 64`."
instance setup_gdp_varlen_h6_k256_v512 { isVarlen = true, B = 1, T = 4096, H = 6, HV = 6, K = 256, V = 512, N = 3, NT = 65, beta_t = bf16, idx = i64 }  "`GatedDeltaProduct` over a packed batch (`cu_seqlens · 2`, `fla/ops/gated_delta_product/chunk.py:42`): `B = 1`, `T = 4096`, `H = 6`, `HV = 6`, `K = 256`, `V = 512`, packed, `cu_seqlens = [0, 1000, 2600, 4096]`, `i64`, `bfloat16` `beta`; `NT = 65`."
instance setup_precond_b2_t2048_h6_k256_v512 { isVarlen = false, B = 2, T = 2048, H = 6, HV = 6, K = 256, V = 512, N = 0, NT = 0, beta_t = bf16, idx = i64 }  "fla's `PrecondGatedDeltaNet` defaults (`fla/layers/precond_gated_deltanet.py:106-109`; `bfloat16` `beta`, line 321, through `fla/ops/precond_gated_delta_rule/chunk.py:87`): `B = 2`, `T = 2048`, `H = 6`, `HV = 6`, `K = 256`, `V = 512`, padded, `bfloat16` `beta`; `NT = 32`."
instance setup_mom_varlen_h4_k256_v512 { isVarlen = true, B = 1, T = 4096, H = 4, HV = 4, K = 256, V = 512, N = 5, NT = 66, beta_t = bf16, idx = i64 }  "fla's `MoM` defaults (`fla/layers/mom.py:298-308`: 4 heads, `K = 256`, `V = 512`), the memories' tokens packed (`bfloat16` `beta`, lines 498, 503, 596, 736): `B = 1`, `T = 4096`, `H = 4`, `HV = 4`, `K = 256`, `V = 512`, packed, `cu_seqlens = [0, 700, 1500, 2048, 2900, 4096]`, `i64`, `bfloat16` `beta`; `NT = 66`."

witness setup_edge_t1_k1_v1
```
