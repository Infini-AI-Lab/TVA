# `ssd_chunk_scan_bf16`: Mamba-2 SSD chunk scan of a packed prefill batch, SGLang

Mamba-2 SSD chunk scan of a packed prefill batch (SGLang): each token's output is the entering state read out by `C` and decayed, plus the causal intra-chunk sum of `cb * exp(dA_t - dA_s) * dt_s * x_s`, plus `D * x`.

The kernel is `_chunk_scan_fwd_kernel` of `source/ssd_chunk_scan.py` (lines 92-488); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.SsdChunkScan.claim` in `Claim.lean`.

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
spec ssd_chunk_scan_bf16
  "Mamba-2 SSD chunk scan of a packed prefill batch (SGLang): each token's output is the entering state read out by `C` and decayed, plus
   the causal intra-chunk sum of `cb * exp(dA_t - dA_s) * dt_s * x_s`, plus `D * x`."
title "Mamba-2 SSD chunk scan of a packed prefill batch, SGLang"
namespace Claims.SsdChunkScan
source "source/ssd_chunk_scan.py" lines "92-488" kernel "_chunk_scan_fwd_kernel"

param hasInit : bool    "`HAS_INITSTATES`: `initial_states` (and the metadata) given; `False` when SGLang passes `None`"
param nheads : nat      "`x.shape[2]`: the grid's `z`"
param headdim : int32   "`x.shape[3]` (`hdim`)"
param dstate : int32    "`C.shape[3]`"
param ngroups : nat     "`C.shape[2]`"
param chunk : int32     "`chunk_size` (`dt.shape[3]`)"
param seqlen : int32    "`x.shape[1]`, the packed tokens"
param nc : nat          "`nchunks = cdiv(seqlen, chunk_size)` (`dt.shape[2]`)"
param nreq : nat        "`num_requests`"
param nmeta : nat       "the grid's `y`: `len(chunk_offsets)` with initial states, `nchunks` without"
param BSD : const {16, 32, 64, 128}      "`BLOCK_SIZE_DSTATE = max(next_power_of_2(dstate), 16)`"
param xT : int32        "`x.stride(1)`: the token stride of `x` (`x.stride(2) = headdim`)"
param cT : int32        "`C.stride(1)`: the token stride of `C` (`C.stride(2) = dstate`)"
host qsl : nat -> nat   "`query_start_loc`: request `r` holds the tokens `qsl(r) <= t < qsl(r + 1)`"

let ratio := nheads // ngroups     "`nheads // ngroups`"

tensor cb : f32[nc, ngroups, chunk, chunk] in        "`[1, nchunks, ngroups, chunk_size, chunk_size]`, contiguous"
tensor x : bf16[seqlen, nheads, headdim] strides [xT, headdim, 1] in    "`[1, seqlen, nheads, headdim]`: a row slice of a wider buffer"
tensor dt : f32[nheads, nc, chunk] in                "`[1, nheads, nchunks, chunk_size]`"
tensor dA : f32[nheads, nc, chunk] in                "`dA_cumsum`"
tensor seq_idx : i32[seqlen] in                      "`[1, seqlen]`"
tensor C : bf16[seqlen, ngroups, dstate] strides [cT, dstate, 1] in   "`[1, seqlen, ngroups, dstate]`: a row slice of a wider buffer"
tensor states : f32[nc, nheads, headdim, dstate] in  "the chunk states (state passing's output)"
tensor D : bf16[nheads] in
tensor initst : f32[nreq, nheads, headdim, dstate] in when hasInit   "`initial_states`"
tensor chunk_indices : i32[nmeta] in when hasInit
tensor chunk_offsets : i32[nmeta] in when hasInit
tensor out : bf16[seqlen, nheads, headdim] out       "`[1, seqlen, nheads, headdim]`, given by the caller"

launch _chunk_scan_fwd_kernel(cb, x, none, out, none, dt, dA, seq_idx, C, states, D,
    if hasInit then some(initst) else none, if hasInit then some(chunk_indices) else none,
    if hasInit then some(chunk_offsets) else none, int32(if hasInit then nmeta else 0),
    chunk, headdim, dstate, 1, seqlen, int32(ratio),
    int32(nc * (ngroups * (chunk * chunk))), int32(ngroups * (chunk * chunk)), int32(chunk * chunk), chunk, 1,
    int32(seqlen * xT), xT, headdim, 1,
    0, 0, 0, 0,
    int32(seqlen * (nheads * headdim)), int32(nheads * headdim), headdim, 1,
    int32(nheads * (nc * chunk)), chunk, int32(nc * chunk), 1,
    int32(nheads * (nc * chunk)), chunk, int32(nc * chunk), 1,
    seqlen, 1,
    int32(seqlen * cT), cT, dstate, 1,
    int32(nc * (nheads * (headdim * dstate))), int32(nheads * (headdim * dstate)), int32(headdim * dstate), dstate, 1,
    int32(if hasInit then nheads * (headdim * dstate) else 0), int32(if hasInit then headdim * dstate else 0),
    int32(if hasInit then dstate else 0), int32(if hasInit then 1 else 0),
    1,
    True, True, False, False, True, BSD, True, if hasInit then True else False, 64, 64, 32)
  grid (cdiv(chunk, 64) * cdiv(headdim, 64), nmeta, nheads)
  blocks [[64], [BSD], [32], [64, BSD], [BSD, 64], [64, 64], [64, 32], [32, 64], [64, 1], [1, BSD], [1, 64], [BSD, 1], [1, 32], [32, 1]]
  num_warps = 4 num_stages = 1
translate style int_conv = "cast"

require nheads_pos : 0 < nheads
require nc_eq : nc == cdiv(seqlen, chunk)
require headdim_pos : 0 < headdim
require dstate_pos : 0 < dstate
require groups_pos : 0 < ngroups
require groups_dvd : nheads % ngroups == 0                "asserted, line 510"
require bsd_pow2 : pow2(BSD)
require bsd_ge : 16 <= BSD
require bsd_le : BSD <= 128
require N_le : dstate <= BSD
require bsd_min : BSD == 16 or BSD < 2 * dstate         "`BSD = max(next_power_of_2(dstate), 16)`"
require cs_pow2 : pow2(chunk)                            "the code base asserts it"
require cs_le : chunk <= 2^14
require nreq_pos : 0 < nreq
require qsl_zero : qsl(0) == 0
require qsl_lt : forall r < nreq: qsl(r) < qsl(r + 1)    "every request has a token"
require qsl_end : qsl(nreq) == seqlen
require T_ctx : seqlen <= 2^22
require nreq_batch : nreq <= 8192
require nmeta_eq : nmeta == (if hasInit then hostN else nc)
require xT_ge : nheads * headdim <= xT
require cT_ge : ngroups * dstate <= cT
require x_arg : seqlen * xT < 2^31
require c_arg : seqlen * cT < 2^31
require out_arg : seqlen * (nheads * headdim) < 2^31
require x_off : (2 * chunk + 64) * xT + 64 < 2^31
require c_off : (2 * chunk + 64) * cT + 2 * BSD < 2^31
require out_off : (2 * chunk + 64) * (nheads * headdim) + 64 < 2^31
require cb_i32 : nc * (ngroups * (chunk * chunk)) < 2^31
require dt_i32 : nheads * (nc * chunk) < 2^31
require st_i32 : nc * (nheads * (headdim * dstate)) < 2^31
require init_i32 : hasInit -> (nreq - 1) * (nheads * (headdim * dstate)) < 2^31

let hostN := cdiv(seqlen, chunk) + sum(r in 1..nreq where qsl(r) % chunk != 0: 1)
  "the host's `N`: `ceil(seqlen / chunk_size)` plus one per later request whose start is not a multiple of `chunk_size`"
let uB := 2^-8        "`bfloat16`'s unit roundoff"
let uF := 2^-24       "`float32`'s unit roundoff"
let mB := 2^-126      "the smallest normal `bfloat16`, `liftMag`'s floor"
let etaF := 2^-150    "one `float32` rounding's absolute term"
let etaB := 2^-134    "one `bfloat16` rounding's absolute term"
let nIt := cdiv(chunk, 32)    "the trips of the loop of line 397"

def reqOf(t : nat) : nat := sum(r in 1..nreq where qsl(r) <= t: 1)
  "the request of token `t` (`seq_idx[0, t]`)"
def pcount(r : nat) : nat := if r == 0 then 0 else pcount(r - 1) + (if qsl(r) % chunk > 0 then 1 else 0)
  "the host's loop counter `p` after request `r`"
def sBeg(r : nat) : nat := qsl(r) // chunk + pcount(r)     "the loop's `_s`"
def sEnd(r : nat) : nat := qsl(r + 1) // chunk + pcount(r) + (if qsl(r + 1) % chunk > 0 then 1 else 0)   "the loop's `_e`"
def idxStep(k : nat, r : nat) : int :=
    if r == 0 then k else idxStep(k, r - 1) - (if sBeg(r) <= k and k < sEnd(r) then pcount(r) else 0)
  "`chunk_indices[k]` after the loop's first `r` trips: `arange(N)`, then `chunk_indices[_s:_e] -= p` on each later request"
def offStep(k : nat, r : nat) : nat :=
    if r == 0 then 0 else (if sBeg(r) == k then qsl(r) % chunk else offStep(k, r - 1))
  "`chunk_offsets[k]` after the loop's first `r` trips: zeros, then `chunk_offsets[_s] = s % chunk_size` on each later request"
def hostIdx(k : nat) : int := idxStep(k, nat(nreq - 1))   "`chunk_indices[k]` as the host builds it"
def hostOff(k : nat) : nat := offStep(k, nat(nreq - 1))   "`chunk_offsets[k]` as the host builds it"

assume seq_ok : forall t < seqlen: seq_idx[t] == reqOf(t)   "`seq_idx` is the host's"
assume idx_ok : hasInit -> forall k < nmeta: chunk_indices[k] == hostIdx(k)
assume offs_ok : hasInit -> forall k < nmeta: chunk_offsets[k] == hostOff(k)
assume cb_zero : not hasInit -> forall t < seqlen, s < seqlen, g < ngroups:
    t // chunk * chunk <= s -> s <= t -> reqOf(s) != reqOf(t) -> cb[t // chunk, g, t % chunk, nat(s - t // chunk * chunk)] == 0
  "without initial states `cb` is zero across requests (SGLang's `_bmm_chunk_fwd` with `seq_idx`)"

def chk(t : nat) : nat := t // chunk       "the physical chunk of token `t`"
def lTok(t : nat) : nat := max(chk(t) * chunk, qsl(reqOf(t)))   "the first token of `t`'s logical chunk"
def lOff(t : nat) : nat := nat(lTok(t) - chk(t) * chunk)         "its offset in the physical chunk"
def fromInit(t : nat) : prop := 1 <= reqOf(t) and chk(t) * chunk <= qsl(reqOf(t))
  "`t`'s logical chunk starts from its request's initial state"
def xv(s : nat, h : nat, p : nat) : real := x[s, h, p]
def Cv(t : nat, g : nat, n : nat) : real := C[t, g, n]
def dAv(h : nat, c : nat, i : nat) : real := dA[h, c, i]
def dtv(h : nat, c : nat, i : nat) : real := dt[h, c, i]
def Dv(h : nat) : real := D[h]
def cbv(c : nat, g : nat, i : nat, j : nat) : real := cb[c, g, i, j]
def Sv(t : nat, h : nat, p : nat, n : nat) : real :=
    if fromInit(t) then (if hasInit then initst[reqOf(t), h, p, n] else 0) else states[chk(t), h, p, n]
  "the state entering `t`'s logical chunk"
def gated(t : nat) : prop := not hasInit and fromInit(t)
def SvL(t : nat, h : nat, p : nat, n : nat) : real := if gated(t) then states[chk(t), h, p, n] else Sv(t, h, p, n)
def dSt(t : nat, h : nat) : real :=
    dAv(h, chk(t), t % chunk) - (if 0 < lOff(t) then dAv(h, chk(t), nat(lOff(t) - 1)) else 0)
def dS(t : nat, h : nat, s : nat) : real := dAv(h, chk(t), t % chunk) - dAv(h, chk(t), nat(s - chk(t) * chunk))
def cbTS(t : nat, h : nat, s : nat) : real := cbv(chk(t), h // ratio, t % chunk, nat(s - chk(t) * chunk))
def dtS(t : nat, h : nat, s : nat) : real := dtv(h, chk(t), nat(s - chk(t) * chunk))
def kLo(t : nat) : nat := if hasInit then lTok(t) else chk(t) * chunk
  "the first token whose weight the kernel computes for row `t`"
def sig(t : nat, h : nat, p : nat) : real := sum(n < dstate: Cv(t, h // ratio, n) * Sv(t, h, p, n))
def wTS(t : nat, h : nat, s : nat) : real := cbTS(t, h, s) * exp(dS(t, h, s)) * dtS(t, h, s)
def yRef(t : nat, h : nat, p : nat) : real :=
    exp(dSt(t, h)) * sig(t, h, p) + sum(s in lTok(t)..(t + 1): wTS(t, h, s) * xv(s, h, p)) + Dv(h) * xv(t, h, p)
  "the exact output"

def relD(K : nat) : real := device.relDot16(K)
def absD(K : nat) : real := device.absDot16(K)
def expRel(X : real) : real := 2^-22 + 2^-23 * X
def errE(x : real, e : real) : real := (1 + expRel(|x| + e)) * exp(x + e) - exp(x) + 2^-140
def eHat(x : real, e : real) : real := exp(x) + errE(x, e)
def dErrSt(t : nat, h : nat) : real := if 0 < lOff(t) then uF * |dSt(t, h)| + etaF else 0
def dErrS(t : nat, h : nat, s : nat) : real := uF * |dS(t, h, s)| + etaF
def mSig(t : nat, h : nat, p : nat) : real := sum(n < dstate: |Cv(t, h // ratio, n)| * |Sv(t, h, p, n)|)
def cSum(t : nat, h : nat) : real := sum(n < dstate: |Cv(t, h // ratio, n)|)
def lSig(t : nat, h : nat, p : nat) : real :=
    sum(n < dstate: (|Cv(t, h // ratio, n)| + mB) * ((1 + uB) * |Sv(t, h, p, n)| + etaB + mB))
def lSigL(t : nat, h : nat, p : nat) : real :=
    sum(n < dstate: (|Cv(t, h // ratio, n)| + mB) * ((1 + uB) * |SvL(t, h, p, n)| + etaB + mB))
def eSig(t : nat, h : nat, p : nat) : real :=
    uB * mSig(t, h, p) + etaB * cSum(t, h) + relD(BSD) * lSig(t, h, p) + absD(BSD)
def eSt(t : nat, h : nat) : real := errE(dSt(t, h), dErrSt(t, h))
def hSt(t : nat, h : nat) : real := eHat(dSt(t, h), dErrSt(t, h))
def aSig(t : nat, h : nat, p : nat) : real := (1 + uF) * (mSig(t, h, p) + eSig(t, h, p)) * hSt(t, h) + etaF
def wMag(t : nat, h : nat, s : nat) : real := |cbTS(t, h, s)| * eHat(dS(t, h, s), dErrS(t, h, s)) * |dtS(t, h, s)|
def wAbs(t : nat, h : nat, s : nat) : real := 2^-133 + 2^-148 * |dtS(t, h, s)|
def wHat(t : nat, h : nat, s : nat) : real := (1 + uB + 3 * uF) * wMag(t, h, s) + wAbs(t, h, s)
def mW(t : nat, h : nat, p : nat) : real := sum(s in lTok(t)..(t + 1): wHat(t, h, s) * |xv(s, h, p)|)
def lW(t : nat, h : nat, p : nat) : real := sum(s in lTok(t)..(t + 1): (wHat(t, h, s) + mB) * (|xv(s, h, p)| + mB))
def errDot(t : nat, h : nat, p : nat) : real :=
    2 * nIt * ((relD(32) + 2^-21) * (aSig(t, h, p) + lW(t, h, p)) + absD(32) + 2^-140)
def aAcc(t : nat, h : nat, p : nat) : real := aSig(t, h, p) + mW(t, h, p) + errDot(t, h, p)
def mag(t : nat, h : nat, p : nat) : real := |yRef(t, h, p)| + hSt(t, h) * lSig(t, h, p) + lW(t, h, p)
def expErr(t : nat, h : nat, p : nat) : real :=
    mSig(t, h, p) * eSt(t, h) +
    sum(s in lTok(t)..(t + 1): (|cbTS(t, h, s)| * |dtS(t, h, s)| * errE(dS(t, h, s), dErrS(t, h, s)) + wAbs(t, h, s)) * |xv(s, h, p)|)
def tol(t : nat, h : nat, p : nat) : real :=
    (nIt + 256) * 2^-15 * mag(t, h, p) + 2 * expErr(t, h, p) + 2^-110 * (1 + hSt(t, h))
  "the tolerance of `out[0, t, h, p]`"

def vals() : prop :=
  (forall t < seqlen, g < ngroups, n < dstate: finite(C[t, g, n])) and
  (forall t < seqlen, h < nheads, p < headdim: finite(x[t, h, p])) and
  (forall h < nheads: finite(D[h])) and
  (forall c < nc, h < nheads, p < headdim, n < dstate: finite(states[c, h, p, n]) and |states[c, h, p, n]| <= 2^120) and
  (hasInit -> forall r < nreq, h < nheads, p < headdim, n < dstate: finite(initst[r, h, p, n]) and |initst[r, h, p, n]| <= 2^120) and
  (forall h < nheads, c < nc, i < chunk: finite(dt[h, c, i])) and
  (forall h < nheads, c < nc, i < chunk: finite(dA[h, c, i]) and dA[h, c, i] <= 0) and
  (forall t < seqlen, g < ngroups: forall s in lTok(t)..(t + 1): finite(cb[chk(t), g, t % chunk, nat(s - chk(t) * chunk)])) and
  (forall t < seqlen, h < nheads, p < headdim:
     dSt(t, h) <= 64 and
     (forall s in kLo(t)..(t + 1): dS(t, h, s) <= 64 and |cbTS(t, h, s)| * eHat(dS(t, h, s), dErrS(t, h, s)) <= 2^120 and wMag(t, h, s) <= 2^120) and
     lSigL(t, h, p) <= 2^120 and
     hSt(t, h) * (mSig(t, h, p) + eSig(t, h, p)) <= 2^120 and
     aSig(t, h, p) + lW(t, h, p) <= 2^120 and
     aAcc(t, h, p) + |xv(t, h, p) * Dv(h)| <= 2^120)
  "the inputs' values covered"

ensure out : forall t < seqlen, h < nheads, p < headdim:
    vals() -> finite(out[t, h, p]) and |out[t, h, p] - yRef(t, h, p)| <= tol(t, h, p)

gen seq_idx := "np.repeat(np.arange(nreq), np.diff(qsl))"
gen chunk_indices := "np.arange(nmeta) if not hasInit else (lambda arr: ([arr.__setitem__(slice(s // chunk + p, e // chunk + p + (e % chunk > 0)), arr[s // chunk + p: e // chunk + p + (e % chunk > 0)] - p) for s, e, p in zip(qsl[1:nreq], qsl[2:nreq + 1], np.cumsum(np.array(qsl[1:nreq]) % chunk > 0))], arr)[1])(np.arange(nmeta, dtype=np.int64))"
gen chunk_offsets := "np.zeros(shape, np.int64) if not hasInit else (lambda s, p: (lambda o: (o.__setitem__(s // chunk + p, s % chunk), o)[1])(np.zeros(shape, np.int64)))(np.array(qsl[1:nreq], dtype=np.int64), np.cumsum(np.array(qsl[1:nreq], dtype=np.int64) % chunk > 0))"
gen cb := "np.where(np.logical_not(hasInit) & (np.indices((nc, chunk, chunk))[2] <= np.indices((nc, chunk, chunk))[1]) & (np.concatenate([np.repeat(np.arange(nreq), np.diff(qsl)), np.full(nc * chunk, nreq - 1)])[np.indices((nc, chunk, chunk))[0] * chunk + np.indices((nc, chunk, chunk))[1]] != np.concatenate([np.repeat(np.arange(nreq), np.diff(qsl)), np.full(nc * chunk, nreq - 1)])[np.indices((nc, chunk, chunk))[0] * chunk + np.indices((nc, chunk, chunk))[2]]), 0.0, 1.0)[:, None, :, :] * rng.standard_normal(shape)"
gen dt := "np.abs(rng.standard_normal(shape)) * 0.05"
gen dA := "-np.cumsum(dt, axis=-1)"

instance setup_1 { hasInit = true, nheads = 8, headdim = 64, dstate = 128, ngroups = 8, chunk = 256, seqlen = 1, nc = 1, nreq = 1, nmeta = 1, BSD = 128, xT = 2560, cT = 2560, qsl = [0, 1] }
instance setup_2 { hasInit = true, nheads = 8, headdim = 64, dstate = 128, ngroups = 8, chunk = 256, seqlen = 256, nc = 1, nreq = 1, nmeta = 1, BSD = 128, xT = 2560, cT = 2560, qsl = [0, 256] }
instance setup_3 { hasInit = true, nheads = 16, headdim = 64, dstate = 64, ngroups = 16, chunk = 8, seqlen = 39, nc = 5, nreq = 4, nmeta = 7, BSD = 64, xT = 3072, cT = 3072, qsl = [0, 16, 18, 26, 39] }
instance setup_4 { hasInit = true, nheads = 16, headdim = 64, dstate = 64, ngroups = 16, chunk = 256, seqlen = 773, nc = 4, nreq = 4, nmeta = 7, BSD = 64, xT = 3072, cT = 3072, qsl = [0, 270, 358, 570, 773] }
instance setup_5 { hasInit = true, nheads = 4, headdim = 32, dstate = 32, ngroups = 4, chunk = 8, seqlen = 36, nc = 5, nreq = 2, nmeta = 5, BSD = 32, xT = 384, cT = 384, qsl = [0, 16, 36] }
instance setup_6 { hasInit = true, nheads = 13, headdim = 5, dstate = 5, ngroups = 13, chunk = 256, seqlen = 8, nc = 1, nreq = 4, nmeta = 4, BSD = 16, xT = 195, cT = 195, qsl = [0, 5, 6, 7, 8] }
instance setup_7 { hasInit = true, nheads = 8, headdim = 21, dstate = 21, ngroups = 8, chunk = 128, seqlen = 726, nc = 6, nreq = 4, nmeta = 9, BSD = 32, xT = 504, cT = 504, qsl = [0, 138, 363, 501, 726] }
instance setup_8 { hasInit = true, nheads = 4, headdim = 16, dstate = 16, ngroups = 4, chunk = 8, seqlen = 128, nc = 16, nreq = 5, nmeta = 16, BSD = 16, xT = 192, cT = 192, qsl = [0, 64, 96, 112, 120, 128] }
instance setup_9 { hasInit = true, nheads = 32, headdim = 80, dstate = 128, ngroups = 8, chunk = 128, seqlen = 3478, nc = 28, nreq = 6, nmeta = 33, BSD = 128, xT = 4608, cT = 4608, qsl = [0, 1000, 1001, 3050, 3114, 3178, 3478] }
instance setup_10 { hasInit = true, nheads = 64, headdim = 64, dstate = 128, ngroups = 8, chunk = 256, seqlen = 8192, nc = 32, nreq = 2, nmeta = 32, BSD = 128, xT = 6144, cT = 6144, qsl = [0, 4096, 8192] } notest
instance setup_11 { hasInit = true, nheads = 16, headdim = 64, dstate = 128, ngroups = 1, chunk = 256, seqlen = 620, nc = 3, nreq = 41, nmeta = 43, BSD = 128, xT = 1280, cT = 1280, qsl = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60, 63, 66, 69, 72, 75, 78, 81, 84, 87, 90, 93, 96, 99, 102, 105, 108, 111, 114, 117, 120, 620] }
instance setup_12 { hasInit = false, nheads = 8, headdim = 64, dstate = 128, ngroups = 8, chunk = 256, seqlen = 1, nc = 1, nreq = 1, nmeta = 1, BSD = 128, xT = 2560, cT = 2560, qsl = [0, 1] }
instance setup_13 { hasInit = false, nheads = 8, headdim = 64, dstate = 128, ngroups = 8, chunk = 256, seqlen = 256, nc = 1, nreq = 1, nmeta = 1, BSD = 128, xT = 2560, cT = 2560, qsl = [0, 256] }
instance setup_14 { hasInit = false, nheads = 16, headdim = 64, dstate = 64, ngroups = 16, chunk = 8, seqlen = 39, nc = 5, nreq = 4, nmeta = 5, BSD = 64, xT = 3072, cT = 3072, qsl = [0, 16, 18, 26, 39] }
instance setup_15 { hasInit = false, nheads = 16, headdim = 64, dstate = 64, ngroups = 16, chunk = 256, seqlen = 773, nc = 4, nreq = 4, nmeta = 4, BSD = 64, xT = 3072, cT = 3072, qsl = [0, 270, 358, 570, 773] }
instance setup_16 { hasInit = false, nheads = 4, headdim = 32, dstate = 32, ngroups = 4, chunk = 8, seqlen = 36, nc = 5, nreq = 2, nmeta = 5, BSD = 32, xT = 384, cT = 384, qsl = [0, 16, 36] }
instance setup_17 { hasInit = false, nheads = 13, headdim = 5, dstate = 5, ngroups = 13, chunk = 256, seqlen = 8, nc = 1, nreq = 4, nmeta = 1, BSD = 16, xT = 195, cT = 195, qsl = [0, 5, 6, 7, 8] }
instance setup_18 { hasInit = false, nheads = 8, headdim = 21, dstate = 21, ngroups = 8, chunk = 128, seqlen = 726, nc = 6, nreq = 4, nmeta = 6, BSD = 32, xT = 504, cT = 504, qsl = [0, 138, 363, 501, 726] }
instance setup_19 { hasInit = false, nheads = 4, headdim = 16, dstate = 16, ngroups = 4, chunk = 8, seqlen = 128, nc = 16, nreq = 5, nmeta = 16, BSD = 16, xT = 192, cT = 192, qsl = [0, 64, 96, 112, 120, 128] }
instance setup_20 { hasInit = false, nheads = 32, headdim = 80, dstate = 128, ngroups = 8, chunk = 128, seqlen = 3478, nc = 28, nreq = 6, nmeta = 28, BSD = 128, xT = 4608, cT = 4608, qsl = [0, 1000, 1001, 3050, 3114, 3178, 3478] }
instance setup_21 { hasInit = false, nheads = 64, headdim = 64, dstate = 128, ngroups = 8, chunk = 256, seqlen = 8192, nc = 32, nreq = 2, nmeta = 32, BSD = 128, xT = 6144, cT = 6144, qsl = [0, 4096, 8192] } notest
instance setup_22 { hasInit = false, nheads = 16, headdim = 64, dstate = 128, ngroups = 1, chunk = 256, seqlen = 620, nc = 3, nreq = 41, nmeta = 3, BSD = 128, xT = 1280, cT = 1280, qsl = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60, 63, 66, 69, 72, 75, 78, 81, 84, 87, 90, 93, 96, 99, 102, 105, 108, 111, 114, 117, 120, 620] }
instance setup_23 { hasInit = true, nheads = 128, headdim = 64, dstate = 128, ngroups = 8, chunk = 128, seqlen = 8192, nc = 64, nreq = 3, nmeta = 66, BSD = 128, xT = 10240, cT = 10240, qsl = [0, 3000, 5000, 8192] } notest
instance setup_24 { hasInit = false, nheads = 128, headdim = 64, dstate = 128, ngroups = 8, chunk = 128, seqlen = 8192, nc = 64, nreq = 3, nmeta = 64, BSD = 128, xT = 10240, cT = 10240, qsl = [0, 3000, 5000, 8192] } notest
instance setup_25 { hasInit = true, nheads = 128, headdim = 80, dstate = 128, ngroups = 8, chunk = 128, seqlen = 8192, nc = 64, nreq = 2, nmeta = 65, BSD = 128, xT = 12288, cT = 12288, qsl = [0, 5000, 8192] } notest
instance setup_26 { hasInit = false, nheads = 128, headdim = 80, dstate = 128, ngroups = 8, chunk = 128, seqlen = 8192, nc = 64, nreq = 2, nmeta = 64, BSD = 128, xT = 12288, cT = 12288, qsl = [0, 5000, 8192] } notest

witness setup_1 unfold
```
