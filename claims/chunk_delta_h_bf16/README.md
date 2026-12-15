# `chunk_delta_h_bf16`: chunked gated delta rule, state recurrence (`chunk_gated_delta_rule_fwd_kernel_h_blockdim64`)

The state recurrence of the chunked gated delta rule's forward (flash-linear-attention): per sequence, value head and value column, the stored `bfloat16` states `h[t]`, the new values `v_new = u - w h[t]`, and the `float32` states `Y t` the kernel carries, one exact step apart up to a tolerance.

The kernel is `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` of `source/chunk_delta_h.py` (lines 58-349); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.ChunkDeltaH.claim` in `Claim.lean`.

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
spec chunk_delta_h_bf16
  "The state recurrence of the chunked gated delta rule's forward (flash-linear-attention): per sequence, value head and value
   column, the stored `bfloat16` states `h[t]`, the new values `v_new = u - w h[t]`, and the `float32` states `Y t` the kernel
   carries, one exact step apart up to a tolerance."
title "chunked gated delta rule, state recurrence (`chunk_gated_delta_rule_fwd_kernel_h_blockdim64`)"
namespace Claims.ChunkDeltaH
source "source/chunk_delta_h.py" lines "58-349" kernel "chunk_gated_delta_rule_fwd_kernel_h_blockdim64"

param varlen : bool    "`IS_VARLEN = cu_seqlens is not None`"
param useG : bool      "`USE_G = g is not None`"
param useH0 : bool     "`USE_INITIAL_STATE = initial_state is not None`"
param storeHt : bool   "`STORE_FINAL_STATE = output_final_state`"
param vf : bool        "`STATE_V_FIRST`: the state, `h`, `h0` and `ht` are `[V, K]` in their last two axes"
param B : nat          "`k.shape[0]`"
param T : int32        "`k.shape[1]` (`do_not_specialize`)"
param H : const        "key heads"
param HV : const       "value heads"
param K : const        "`k.shape[3]`"
param V : const        "`u.shape[3]`"
param N : nat          "the number of sequences: `B` (fixed length) or `len(cu_seqlens) - 1`"
param cuD : dtype {i32, i64}   "`cu_seqlens`' dtype"
host cuAt : nat -> nat   "`cu_seqlens[i]` (variable length)"
host cb : nat -> nat   "`chunk_offsets[n]`: the host's `prepare_chunk_offsets` (variable length); `n * cdiv(T, 64)` for fixed length"

tensor k : bf16[B, T, H, K] in
tensor w : bf16[B, T, HV, K] in
tensor u : bf16[B, T, HV, V] in
tensor g : f32[B, T, HV] in when useG
tensor h : bf16[B * (if varlen then cb(N) else cdiv(T, 64)), HV, K, V] strides [HV * K * V, K * V, if vf then 1 else V, if vf then K else 1] out
  "the stored states: `h.shape[1]` is `len(chunk_indices)` (variable length) or `cdiv(T, 64)`; the flat chunk index is `b * NT + chunk`; with `STATE_V_FIRST` the last two axes are laid out `[V, K]`"
tensor vn : bf16[B, T, HV, V] out   "`v_new`, `torch.empty_like(u)`"
tensor hin : f32[N, HV, K, V] strides [HV * K * V, K * V, if vf then 1 else V, if vf then K else 1] in when useH0
  "`initial_state` (`h0`)"
tensor ht : f32[N, HV, K, V] strides [HV * K * V, K * V, if vf then 1 else V, if vf then K else 1] out when storeHt
  "`final_state`"
tensor cu : cuD[N + 1] in when varlen    "`cu_seqlens`"
tensor co : i64[N + 1] in when varlen    "`chunk_offsets`"

launch chunk_gated_delta_rule_fwd_kernel_h_blockdim64(k, u, w, vn, if useG then some(g) else none, none, h,
    if useH0 then some(hin) else none, if storeHt then some(ht) else none,
    if varlen then some(cu) else none, if varlen then some(co) else none, T, H, HV, K, V, 64, 32,
    useG, False, useH0, storeHt, True, vf, varlen)
  grid (cdiv(V, 32) * N * HV)
  blocks [[32], [64], [64, 32], [32, 64], [64, 64], [64, 1], [1, 32], [32, 1], [1, 64]]
  num_warps = 4 num_stages = 3

require H_pos : 0 < H
require HV_pos : 0 < HV
require H_dvd : HV % H == 0                 "`H` divides `HV`"
require HV_lt : HV < 2^16
require K_pos : 0 < K
require K_le : K <= 256                      "the host asserts it"
require V_pos : 0 < V
require V_lt : V < 2^16
require HVV_lt : HV * V < 2^31               "the compile-time products `HV*V` are `int32` constants"
require N_pos : 0 < N
require T_lt : T + 64 < 2^31
require T_ctx : T <= 2^22                    "`T` is a context length"
require N_batch : N <= 8192 and B <= 8192
require THV_lt : useG -> T * HV < 2^31       "with the gate, `last_idx * HV` is an `int32` product"
require fixed_N : not varlen -> N == B
require var_B : varlen -> B == 1
require var_cu0 : varlen -> cuAt(0) == 0
require var_mono : varlen -> forall n < N: cuAt(n) <= cuAt(n + 1)
require var_end : varlen -> cuAt(N) == T      "every token belongs to a sequence"
require cb0 : cb(0) == 0
require cb_step : forall n < N: cb(n + 1) == cb(n) + (if varlen then cdiv(cuAt(n + 1) - cuAt(n), 64) else cdiv(T, 64))
  "`cb[n]` is the first chunk of sequence `n`: the chunks of the sequences before it (`n * cdiv(T, 64)` for fixed length)"

assume cu_vals : varlen -> forall i in 0..N + 1: cu[i] == cuAt(i)       "`cu_seqlens` holds the host's entries"
assume co_vals : varlen -> forall i in 0..N + 1: co[i] == cb(i)       "`chunk_offsets` is what `prepare_chunk_offsets` builds"

# ---- sequences and chunks
def rowOf(n : nat) : nat := if varlen then 0 else n         "sequence `n`'s batch row"
def startOf(n : nat) : nat := if varlen then cuAt(n) else 0   "its first token in that row"
def lenOf(n : nat) : nat := if varlen then nat(cuAt(n + 1) - cuAt(n)) else T
def nch(n : nat) : nat := cdiv(lenOf(n), 64)       "the chunks of sequence `n`"
def cl(n : nat, t : nat) : nat := min(64, nat(lenOf(n) - 64 * t))    "the tokens of chunk `t`"
def kHead(hv : nat) : nat := hv // (HV // H)       "the key head of value head `hv`"

# ---- the inputs, as exact values
def kc(n : nat, hv : nat, t : nat, i : nat, c : nat) : real := k[rowOf(n), startOf(n) + 64 * t + i, kHead(hv), c]
def wc(n : nat, hv : nat, t : nat, i : nat, c : nat) : real := w[rowOf(n), startOf(n) + 64 * t + i, hv, c]
def uc(n : nat, hv : nat, t : nat, i : nat, j : nat) : real := u[rowOf(n), startOf(n) + 64 * t + i, hv, j]
def gq(n : nat, hv : nat, s : nat) : real := g[rowOf(n), startOf(n) + s, hv]
def glast(n : nat, hv : nat, t : nat) : real := if useG then gq(n, hv, nat(64 * t + cl(n, t) - 1)) else 0
  "the gate at chunk `t`'s last token (`0` without the gate)"
def dgv(n : nat, hv : nat, t : nat, i : nat) : real := if useG then glast(n, hv, t) - gq(n, hv, 64 * t + i) else 0
def gam(n : nat, hv : nat, t : nat) : real := pow(2, glast(n, hv, t))        "the chunk's decay `2^g_last`"
def Gam(n : nat, hv : nat, t : nat, i : nat) : real := pow(2, dgv(n, hv, t, i))   "token `i`'s factor `2^(g_last - g)`"

# ---- the stored states, read back
def Hs(n : nat, hv : nat, j : nat, t : nat, c : nat) : real := h[cb(n) + t, hv, c, j]
def h0v(n : nat, hv : nat, j : nat, c : nat) : real := if useH0 then hin[n, hv, c, j] else 0

# ---- one exact step
def vrefS(n : nat, hv : nat, j : nat, t : nat, i : nat) : real :=
  uc(n, hv, t, i, j) - sum(c < K: wc(n, hv, t, i, c) * Hs(n, hv, j, t, c))
  "the exact new value of token `i` of chunk `t` from the stored state `h[t]`: `u[i, j] - sum_c w[i, c] h[t][c]`"
def Step(n : nat, hv : nat, j : nat, t : nat, Y : nat -> nat -> f32, c : nat) : real :=
  gam(n, hv, t) * Y(t, c) + sum(i < cl(n, t): kc(n, hv, t, i, c) * Gam(n, hv, t, i) * vrefS(n, hv, j, t, i))
  "one exact step of the recurrence from the state `Y t` (the `float32` state, row `c`)"

# ---- norms and tolerances
def hn(n : nat, hv : nat, j : nat, t : nat) : real := sqrt(sum(c < K: Hs(n, hv, j, t, c)^2))   "`||h[t]||`"
def hl(n : nat, hv : nat, j : nat, t : nat) : real := sqrt(sum(c < K: liftmag(bf16, h[cb(n) + t, hv, c, j])^2))
def wl(n : nat, hv : nat, t : nat, i : nat) : real :=
  sqrt(sum(c < K: liftmag(bf16, w[rowOf(n), startOf(n) + 64 * t + i, hv, c])^2))
def vAbs(n : nat, hv : nat, j : nat, t : nat, i : nat) : real :=
  |vrefS(n, hv, j, t, i)| + 2^-5 * (|uc(n, hv, t, i, j)| + wl(n, hv, t, i) * hl(n, hv, j, t))
  "the magnitude of the new value for the tolerances"
def tolV(n : nat, hv : nat, j : nat, t : nat, i : nat) : real := 2^-8 * vAbs(n, hv, j, t, i) + 2^-100
def kl(n : nat, hv : nat, t : nat) : real :=
  sqrt(sum(i < cl(n, t): sum(c < K: liftmag(bf16, k[rowOf(n), startOf(n) + 64 * t + i, kHead(hv), c])^2)))
def kmat(n : nat, hv : nat, t : nat, a : nat, i : nat) : real := kc(n, hv, t, i, a)  "the `K x cl` matrix `k^T` of chunk `t`"
def sKn(n : nat, hv : nat, t : nat) : real := specnorm(kmat(n, hv, t), K, cl(n, t))   "its spectral norm"
def gnorm(n : nat, hv : nat, j : nat, t : nat) : real :=
  sqrt(sum(i < cl(n, t): (Gam(n, hv, t, i) * vAbs(n, hv, j, t, i))^2))
def errStep(n : nat, hv : nat, j : nat, t : nat) : real :=
  2^-8 * sKn(n, hv, t) * gnorm(n, hv, j, t) + 2^-15 * (kl(n, hv, t) * gnorm(n, hv, j, t) + gam(n, hv, t) * hn(n, hv, j, t)) + 2^-36
  "the tolerance of one step of the `float32` state"
def errE(n : nat, hv : nat, t : nat) : real := if useG then 2^-22 * gam(n, hv, t) + 2^-126 else 0
def eB(n : nat, hv : nat, t : nat) : real := gam(n, hv, t) + errE(n, hv, t)
def padB(n : nat, hv : nat, t : nat) : real :=
  if t == 0 then 0 else
    (1 + device.relDot16(64) + 3 * 2^-24) * (eB(n, hv, nat(t - 1)) * (1 + 2^-24) * padB(n, hv, t - 1) + 2^-150 + device.absDot16(64)) + 4 * 2^-150
  "the bound on the padded state rows entering chunk `t`"

def Vals() : prop :=
  (forall b < B, t < T, hk < H, c < K: finite(k[b, t, hk, c]) and |k[b, t, hk, c]| <= 2^16) and
  (forall b < B, t < T, hv < HV, c < K: finite(w[b, t, hv, c]) and |w[b, t, hv, c]| <= 2^16) and
  (forall b < B, t < T, hv < HV, j < V: finite(u[b, t, hv, j]) and |u[b, t, hv, j]| <= 2^16) and
  (useG -> forall b < B, t < T, hv < HV: finite(g[b, t, hv]) and |g[b, t, hv]| <= 2^24) and
  (useH0 -> forall n < N, hv < HV, c < K, j < V: finite(hin[n, hv, c, j]) and |hin[n, hv, c, j]| <= 2^16) and
  (forall n < N, hv < HV: forall t < nch(n): glast(n, hv, t) <= 8 and (forall i < cl(n, t): dgv(n, hv, t, i) <= 8)) and
  (forall n < N, hv < HV: forall t in 0..nch(n) + 1: padB(n, hv, t) <= 2^100)
  "the inputs' values covered: finite and bounded, the gate's range, and the padded rows' bound"
def StOk(n : nat, hv : nat, j : nat, t : nat) : prop :=
  (forall c < K: finite(h[cb(n) + t, hv, c, j])) and hn(n, hv, j, t) <= 2^40
  "the stored state `h[t]` is in range: finite `bfloat16`, `||h[t]|| <= 2^40`"

ensure vnew : forall n < N, hv < HV, j < V: forall s < lenOf(n):
    Vals() -> (forall t2 in 0..s // 64 + 1: StOk(n, hv, j, t2)) ->
      finite(vn[rowOf(n), startOf(n) + s, hv, j]) and
      |vn[rowOf(n), startOf(n) + s, hv, j] - vrefS(n, hv, j, s // 64, s % 64)| <= tolV(n, hv, j, s // 64, s % 64)
  "`v_new` is within `tolV` of `vrefS` where the inputs and the stored states are in range"
ensure states : forall n < N, hv < HV, j < V:
    exists Y : nat -> nat -> f32:
      (Vals() -> forall c < K: finite(Y(0, c)) and Y(0, c) == h0v(n, hv, j, c)) and
      (forall t < nch(n), c < K: finite(Y(t, c)) -> identical(h[cb(n) + t, hv, c, j], cvt(bf16, Y(t, c)))) and
      (forall t < nch(n): Vals() -> (forall t2 in 0..t + 1: StOk(n, hv, j, t2)) ->
        (forall c < K: finite(Y(t, c)) and finite(Y(t + 1, c))) and
        sqrt(sum(c < K: (Y(t + 1, c) - Step(n, hv, j, t, Y, c))^2)) <= errStep(n, hv, j, t)) and
      (storeHt -> forall c < K: identical(ht[n, hv, c, j], Y(nch(n), c)))
  "the `float32` states `Y t, c` the kernel carries (any value, a non-finite one included): with the inputs in range `Y 0` is the
   initial state (finite); a finite `Y t c` is rounded to `bfloat16` exactly into `h[t]`; with the inputs and the stored states
   up to `t` in range, `Y t` and `Y (t + 1)` are finite and `Y (t + 1)` is within `errStep` of one exact step of `Y t`; `ht` is `Y (nch)`"

gen g := "-np.abs(rng.standard_normal(shape)) * 0.05"
gen k := "rng.standard_normal(shape) * 0.05"
gen w := "rng.standard_normal(shape) * 0.05"
gen u := "rng.standard_normal(shape)"
gen hin := "rng.standard_normal(shape)"
gen cu := "np.array(cuAt)"
gen co := "np.array(cb)"

instance setup_f1 { varlen = false, useG = true, useH0 = true, storeHt = true, vf = false, B = 4, T = 1024, H = 4, HV = 4, K = 128, V = 128, N = 4, cuD = i64, cuAt = [0], cb = [0, 16, 32, 48, 64] }
instance setup_f2 { varlen = false, useG = true, useH0 = true, storeHt = true, vf = false, B = 2, T = 75, H = 4, HV = 4, K = 64, V = 64, N = 2, cuD = i64, cuAt = [0], cb = [0, 2, 4] }
instance setup_f3 { varlen = false, useG = true, useH0 = true, storeHt = true, vf = false, B = 2, T = 500, H = 3, HV = 3, K = 60, V = 60, N = 2, cuD = i64, cuAt = [0], cb = [0, 8, 16] }
instance setup_f4 { varlen = false, useG = true, useH0 = true, storeHt = true, vf = false, B = 2, T = 1000, H = 3, HV = 3, K = 64, V = 64, N = 2, cuD = i64, cuAt = [0], cb = [0, 16, 32] }
instance setup_f5 { varlen = false, useG = true, useH0 = true, storeHt = true, vf = false, B = 3, T = 1024, H = 4, HV = 4, K = 100, V = 100, N = 3, cuD = i64, cuAt = [0], cb = [0, 16, 32, 48] }
instance setup_f6 { varlen = false, useG = true, useH0 = true, storeHt = true, vf = false, B = 2, T = 1500, H = 4, HV = 4, K = 128, V = 128, N = 2, cuD = i64, cuAt = [0], cb = [0, 24, 48] }
instance setup_f7 { varlen = false, useG = true, useH0 = true, storeHt = true, vf = false, B = 4, T = 2048, H = 8, HV = 8, K = 64, V = 64, N = 4, cuD = i64, cuAt = [0], cb = [0, 32, 64, 96, 128] }
instance setup_f8 { varlen = false, useG = true, useH0 = true, storeHt = true, vf = false, B = 2, T = 256, H = 2, HV = 4, K = 64, V = 64, N = 2, cuD = i64, cuAt = [0], cb = [0, 4, 8] }
instance setup_f9 { varlen = false, useG = true, useH0 = true, storeHt = true, vf = false, B = 2, T = 512, H = 2, HV = 8, K = 64, V = 64, N = 2, cuD = i64, cuAt = [0], cb = [0, 8, 16] }
instance setup_f10 { varlen = false, useG = true, useH0 = true, storeHt = true, vf = false, B = 2, T = 1024, H = 4, HV = 8, K = 128, V = 128, N = 2, cuD = i64, cuAt = [0], cb = [0, 16, 32] }
instance setup_f11 { varlen = false, useG = true, useH0 = true, storeHt = true, vf = false, B = 1, T = 64, H = 2, HV = 4, K = 32, V = 32, N = 1, cuD = i64, cuAt = [0], cb = [0, 1] }
instance setup_qf_00 { varlen = false, useG = true, useH0 = false, storeHt = false, vf = false, B = 2, T = 4096, H = 16, HV = 32, K = 128, V = 128, N = 2, cuD = i64, cuAt = [0], cb = [0, 64, 128] }
instance setup_qf_01 { varlen = false, useG = true, useH0 = false, storeHt = true, vf = false, B = 2, T = 4096, H = 16, HV = 32, K = 128, V = 128, N = 2, cuD = i64, cuAt = [0], cb = [0, 64, 128] }
instance setup_qf_10 { varlen = false, useG = true, useH0 = true, storeHt = false, vf = false, B = 2, T = 4096, H = 16, HV = 32, K = 128, V = 128, N = 2, cuD = i64, cuAt = [0], cb = [0, 64, 128] }
instance setup_qf_11 { varlen = false, useG = true, useH0 = true, storeHt = true, vf = false, B = 2, T = 4096, H = 16, HV = 32, K = 128, V = 128, N = 2, cuD = i64, cuAt = [0], cb = [0, 64, 128] }
instance setup_gdn_f { varlen = false, useG = true, useH0 = true, storeHt = true, vf = false, B = 2, T = 2048, H = 6, HV = 6, K = 256, V = 512, N = 2, cuD = i64, cuAt = [0], cb = [0, 32, 64] }
instance setup_v1 { varlen = true, useG = true, useH0 = true, storeHt = true, vf = false, B = 1, T = 15, H = 4, HV = 4, K = 60, V = 60, N = 1, cuD = i64, cuAt = [0, 15], cb = [0, 1] }
instance setup_v2 { varlen = true, useG = true, useH0 = true, storeHt = true, vf = false, B = 1, T = 1000, H = 4, HV = 4, K = 64, V = 64, N = 3, cuD = i64, cuAt = [0, 256, 500, 1000], cb = [0, 4, 8, 16] }
instance setup_v3 { varlen = true, useG = true, useH0 = true, storeHt = true, vf = false, B = 1, T = 2000, H = 4, HV = 4, K = 100, V = 100, N = 5, cuD = i64, cuAt = [0, 15, 100, 300, 1200, 2000], cb = [0, 1, 3, 7, 22, 35] }
instance setup_v4 { varlen = true, useG = true, useH0 = true, storeHt = true, vf = false, B = 1, T = 1000, H = 2, HV = 4, K = 64, V = 64, N = 3, cuD = i64, cuAt = [0, 256, 500, 1000], cb = [0, 4, 8, 16] }
instance setup_v5 { varlen = true, useG = true, useH0 = true, storeHt = true, vf = false, B = 1, T = 1000, H = 2, HV = 8, K = 64, V = 64, N = 3, cuD = i64, cuAt = [0, 256, 500, 1000], cb = [0, 4, 8, 16] }
instance setup_v6 { varlen = true, useG = true, useH0 = true, storeHt = true, vf = false, B = 1, T = 8192, H = 4, HV = 4, K = 60, V = 60, N = 1, cuD = i64, cuAt = [0, 8192], cb = [0, 128] }
instance setup_v7 { varlen = true, useG = true, useH0 = true, storeHt = true, vf = false, B = 1, T = 1000, H = 4, HV = 4, K = 64, V = 64, N = 3, cuD = i32, cuAt = [0, 256, 500, 1000], cb = [0, 4, 8, 16] }
instance setup_qv_00 { varlen = true, useG = true, useH0 = false, storeHt = false, vf = false, B = 1, T = 8097, H = 16, HV = 32, K = 128, V = 128, N = 5, cuD = i32, cuAt = [0, 1000, 4000, 4000, 4001, 8097], cb = [0, 16, 63, 63, 64, 128] }
instance setup_qv_01 { varlen = true, useG = true, useH0 = false, storeHt = true, vf = false, B = 1, T = 8097, H = 16, HV = 32, K = 128, V = 128, N = 5, cuD = i32, cuAt = [0, 1000, 4000, 4000, 4001, 8097], cb = [0, 16, 63, 63, 64, 128] }
instance setup_qv_10 { varlen = true, useG = true, useH0 = true, storeHt = false, vf = false, B = 1, T = 8097, H = 16, HV = 32, K = 128, V = 128, N = 5, cuD = i64, cuAt = [0, 1000, 4000, 4000, 4001, 8097], cb = [0, 16, 63, 63, 64, 128] }
instance setup_qv_11 { varlen = true, useG = true, useH0 = true, storeHt = true, vf = false, B = 1, T = 8097, H = 16, HV = 32, K = 128, V = 128, N = 5, cuD = i64, cuAt = [0, 1000, 4000, 4000, 4001, 8097], cb = [0, 16, 63, 63, 64, 128] }
instance setup_gdn_v { varlen = true, useG = true, useH0 = true, storeHt = true, vf = false, B = 1, T = 4096, H = 6, HV = 6, K = 256, V = 512, N = 3, cuD = i32, cuAt = [0, 2000, 2048, 4096], cb = [0, 32, 33, 65] }
instance setup_vf1 { varlen = false, useG = true, useH0 = true, storeHt = true, vf = true, B = 1, T = 63, H = 1, HV = 1, K = 64, V = 64, N = 1, cuD = i64, cuAt = [0], cb = [0, 1] }
instance setup_vf2 { varlen = false, useG = true, useH0 = true, storeHt = true, vf = true, B = 2, T = 500, H = 3, HV = 3, K = 60, V = 60, N = 2, cuD = i64, cuAt = [0], cb = [0, 8, 16] }
instance setup_vf3 { varlen = false, useG = true, useH0 = true, storeHt = true, vf = true, B = 3, T = 1024, H = 4, HV = 4, K = 128, V = 128, N = 3, cuD = i64, cuAt = [0], cb = [0, 16, 32, 48] }
instance setup_vf4 { varlen = false, useG = true, useH0 = true, storeHt = true, vf = true, B = 4, T = 2048, H = 8, HV = 8, K = 64, V = 64, N = 4, cuD = i64, cuAt = [0], cb = [0, 32, 64, 96, 128] }
instance setup_vf_gdn_00 { varlen = true, useG = true, useH0 = false, storeHt = false, vf = true, B = 1, T = 4096, H = 6, HV = 6, K = 256, V = 512, N = 3, cuD = i32, cuAt = [0, 2000, 2048, 4096], cb = [0, 32, 33, 65] }
instance setup_vf_gdn_01 { varlen = true, useG = true, useH0 = false, storeHt = true, vf = true, B = 1, T = 4096, H = 6, HV = 6, K = 256, V = 512, N = 3, cuD = i32, cuAt = [0, 2000, 2048, 4096], cb = [0, 32, 33, 65] }
instance setup_vf_gdn_10 { varlen = true, useG = true, useH0 = true, storeHt = false, vf = true, B = 1, T = 4096, H = 6, HV = 6, K = 256, V = 512, N = 3, cuD = i32, cuAt = [0, 2000, 2048, 4096], cb = [0, 32, 33, 65] }
instance setup_vf_gdn_11 { varlen = true, useG = true, useH0 = true, storeHt = true, vf = true, B = 1, T = 4096, H = 6, HV = 6, K = 256, V = 512, N = 3, cuD = i32, cuAt = [0, 2000, 2048, 4096], cb = [0, 32, 33, 65] }
instance setup_vf_gdn_f { varlen = false, useG = true, useH0 = false, storeHt = true, vf = true, B = 2, T = 2048, H = 6, HV = 6, K = 256, V = 512, N = 2, cuD = i64, cuAt = [0], cb = [0, 32, 64] }
instance setup_vf_qv { varlen = true, useG = true, useH0 = true, storeHt = true, vf = true, B = 1, T = 8097, H = 16, HV = 32, K = 128, V = 128, N = 5, cuD = i64, cuAt = [0, 1000, 4000, 4000, 4001, 8097], cb = [0, 16, 63, 63, 64, 128] }
instance setup_d1 { varlen = false, useG = false, useH0 = true, storeHt = true, vf = false, B = 1, T = 63, H = 1, HV = 1, K = 64, V = 64, N = 1, cuD = i64, cuAt = [0], cb = [0, 1] }
instance setup_d2 { varlen = false, useG = false, useH0 = true, storeHt = true, vf = false, B = 2, T = 100, H = 4, HV = 4, K = 60, V = 60, N = 2, cuD = i64, cuAt = [0], cb = [0, 2, 4] }
instance setup_d3 { varlen = false, useG = false, useH0 = true, storeHt = true, vf = false, B = 2, T = 1000, H = 3, HV = 3, K = 128, V = 128, N = 2, cuD = i64, cuAt = [0], cb = [0, 16, 32] }
instance setup_d4 { varlen = false, useG = false, useH0 = true, storeHt = true, vf = false, B = 2, T = 1024, H = 4, HV = 4, K = 128, V = 128, N = 2, cuD = i64, cuAt = [0], cb = [0, 16, 32] }
instance setup_d5 { varlen = false, useG = false, useH0 = true, storeHt = true, vf = false, B = 3, T = 2000, H = 4, HV = 4, K = 128, V = 128, N = 3, cuD = i64, cuAt = [0], cb = [0, 32, 64, 96] }
instance setup_d6 { varlen = false, useG = false, useH0 = true, storeHt = true, vf = false, B = 4, T = 2048, H = 8, HV = 8, K = 64, V = 64, N = 4, cuD = i64, cuAt = [0], cb = [0, 32, 64, 96, 128] }
instance setup_d7 { varlen = false, useG = false, useH0 = true, storeHt = true, vf = false, B = 1, T = 64, H = 2, HV = 2, K = 32, V = 32, N = 1, cuD = i64, cuAt = [0], cb = [0, 1] }
instance setup_dv1 { varlen = true, useG = false, useH0 = true, storeHt = true, vf = false, B = 1, T = 15, H = 2, HV = 2, K = 64, V = 64, N = 1, cuD = i32, cuAt = [0, 15], cb = [0, 1] }
instance setup_dv2 { varlen = true, useG = false, useH0 = true, storeHt = true, vf = false, B = 1, T = 500, H = 3, HV = 3, K = 60, V = 60, N = 2, cuD = i32, cuAt = [0, 111, 500], cb = [0, 2, 9] }
instance setup_dv3 { varlen = true, useG = false, useH0 = true, storeHt = true, vf = false, B = 1, T = 1000, H = 3, HV = 3, K = 64, V = 64, N = 4, cuD = i32, cuAt = [0, 256, 500, 900, 1000], cb = [0, 4, 8, 15, 17] }
instance setup_dv4 { varlen = true, useG = false, useH0 = true, storeHt = true, vf = false, B = 1, T = 2000, H = 4, HV = 4, K = 100, V = 100, N = 7, cuD = i32, cuAt = [0, 15, 100, 300, 1200, 1599, 1800, 2000], cb = [0, 1, 3, 7, 22, 29, 33, 37] }
instance setup_dn_f { varlen = false, useG = false, useH0 = false, storeHt = false, vf = false, B = 2, T = 4096, H = 16, HV = 16, K = 128, V = 128, N = 2, cuD = i64, cuAt = [0], cb = [0, 64, 128] }
instance setup_dn_00 { varlen = true, useG = false, useH0 = false, storeHt = false, vf = false, B = 1, T = 8097, H = 16, HV = 16, K = 128, V = 128, N = 5, cuD = i32, cuAt = [0, 1000, 4000, 4000, 4001, 8097], cb = [0, 16, 63, 63, 64, 128] }
instance setup_dn_01 { varlen = true, useG = false, useH0 = false, storeHt = true, vf = false, B = 1, T = 8097, H = 16, HV = 16, K = 128, V = 128, N = 5, cuD = i32, cuAt = [0, 1000, 4000, 4000, 4001, 8097], cb = [0, 16, 63, 63, 64, 128] }
instance setup_dn_10 { varlen = true, useG = false, useH0 = true, storeHt = false, vf = false, B = 1, T = 8097, H = 16, HV = 16, K = 128, V = 128, N = 5, cuD = i64, cuAt = [0, 1000, 4000, 4000, 4001, 8097], cb = [0, 16, 63, 63, 64, 128] }
instance setup_dn_11 { varlen = true, useG = false, useH0 = true, storeHt = true, vf = false, B = 1, T = 8097, H = 16, HV = 16, K = 128, V = 128, N = 5, cuD = i32, cuAt = [0, 1000, 4000, 4000, 4001, 8097], cb = [0, 16, 63, 63, 64, 128] }
instance setup_d_gv { varlen = true, useG = false, useH0 = true, storeHt = true, vf = false, B = 1, T = 1000, H = 2, HV = 4, K = 64, V = 64, N = 3, cuD = i64, cuAt = [0, 256, 500, 1000], cb = [0, 4, 8, 16] }
instance setup_d_vf { varlen = true, useG = false, useH0 = true, storeHt = true, vf = true, B = 1, T = 1000, H = 2, HV = 4, K = 64, V = 64, N = 3, cuD = i64, cuAt = [0, 256, 500, 1000], cb = [0, 4, 8, 16] }
instance setup_min { varlen = false, useG = true, useH0 = false, storeHt = false, vf = false, B = 1, T = 1, H = 1, HV = 1, K = 1, V = 1, N = 1, cuD = i64, cuAt = [0], cb = [0, 1] }

witness setup_min
```
