# `ssd_chunk_state_bf16`: Mamba-2 SSD chunk states of a packed prefill batch, SGLang

Mamba-2 SSD chunk states of a packed prefill batch (SGLang): `states[c, h, p, n]` is the sum over the chunk's tokens of the last request in the chunk of `x * B * exp(dA_last - dA_t) * dt`.

The kernel is `_chunk_state_fwd_kernel` of `source/ssd_chunk_state.py` (lines 77-224); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.SsdChunkState.claim` in `Claim.lean`.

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
spec ssd_chunk_state_bf16
  "Mamba-2 SSD chunk states of a packed prefill batch (SGLang): `states[c, h, p, n]` is the sum over the chunk's tokens of the last
   request in the chunk of `x * B * exp(dA_last - dA_t) * dt`."
title "Mamba-2 SSD chunk states of a packed prefill batch, SGLang"
namespace Claims.SsdChunkState
source "source/ssd_chunk_state.py" lines "77-224" kernel "_chunk_state_fwd_kernel"

param seqlen : int32    "`x.shape[1]`, the packed tokens"
param nheads : nat      "`x.shape[2]`: the grid's `z`"
param headdim : int32   "`x.shape[3]`, the kernel's `hdim`"
param dstate : int32    "`B.shape[3]`"
param ngroups : nat     "`B.shape[2]`"
param chunk : int32     "`chunk_size` (`dt.shape[3]`)"
param nc : nat         "`nchunks = cdiv(seqlen, chunk_size)` (`dt.shape[2]`)"
param nreq : nat        "the number of requests packed into the batch"
param sXb : int64       "`x.stride(0)`"
param sXs, sXh, sXp : int32   "`x.stride(1..3)`"
param sBb : int64       "`B.stride(0)`"
param sBs, sBg, sBn : int32   "`B.stride(1)`, `B.stride(2)`, `B.stride(-1)`"
host qsl : nat -> nat   "`query_start_loc`: request `r` holds the tokens `qsl(r) <= t < qsl(r + 1)`"

let ratio := nheads // ngroups    "`nheads // ngroups`"

tensor x : bf16[seqlen, nheads, headdim] strides [sXs, sXh, sXp] in   "`[1, seqlen, nheads, headdim]`, any strides"
tensor B : bf16[seqlen, ngroups, dstate] strides [sBs, sBg, sBn] in   "`[1, seqlen, ngroups, dstate]`, any strides"
tensor dt : f32[nheads, nc, chunk] in           "`[1, nheads, nchunks, chunk_size]`, contiguous"
tensor dA : f32[nheads, nc, chunk] in           "`dA_cumsum`, as `dt`"
tensor seq_idx : i32[seqlen] in                 "`[1, seqlen]`, contiguous"
tensor states : f32[nc, nheads, headdim, dstate] out   "`[1, nchunks, nheads, headdim, dstate]`, allocated by the host"

launch _chunk_state_fwd_kernel(x, B, states, dt, dA, seq_idx, headdim, dstate, chunk, 1, seqlen, int32(ratio),
    sXb, sXs, sXh, sXp, sBb, sBs, sBg, sBn,
    int64(nc * (nheads * (headdim * dstate))), int32(nheads * (headdim * dstate)), int32(headdim * dstate), dstate, 1,
    int64(nheads * (nc * chunk)), chunk, int32(nc * chunk), 1,
    int64(nheads * (nc * chunk)), chunk, int32(nc * chunk), 1,
    seqlen, 1, True, 64, 128, 64)
  grid (cdiv(headdim, 64) * cdiv(dstate, 128), nc, nheads) blocks [[64], [128], [64], [64, 64], [64, 128], [64, 128]]
  num_stages = 2 num_warps = 4

require nc_eq : nc == cdiv(seqlen, chunk)
require seqlen_pos : 0 < seqlen
require heads_pos : 0 < nheads
require headdim_pos : 0 < headdim
require dstate_pos : 0 < dstate
require groups_pos : 0 < ngroups
require groups_dvd : nheads % ngroups == 0       "`nheads % ngroups == 0` (asserted, line 234)"
require chunk_pow2 : pow2(chunk)                 "the code base asserts it"
require chunk_le : chunk <= 2^16                 "so the loop runs at most `1024` `tl.dot` steps"
require nreq_pos : 0 < nreq
require qsl_zero : qsl(0) == 0
require qsl_lt : forall r < nreq: qsl(r) < qsl(r + 1)      "every request has a token"
require qsl_end : qsl(nreq) == seqlen
require seqlen_ctx : seqlen <= 2^22
require nreq_le : nreq <= 8192
require headdim_lt : headdim + 63 < 2^31
require dstate_lt : dstate + 127 < 2^31
require tok_lt : nc * chunk < 2^31
require batch_lt : nc * (nheads * (headdim * dstate)) < 2^63 and nheads * (nc * chunk) < 2^63
require xhead_lt : (nheads - 1) * sXh < 2^31
require bhead_lt : (ngroups - 1) * sBg < 2^31
require xtile_lt : (headdim + 63) * sXp + 64 * sXs < 2^31
require btile_lt : (dstate + 127) * sBn + 64 * sBs < 2^31
require dt_lt : (nheads - 1) * (nc * chunk) < 2^31       "the head offset `pid_h * nchunks * chunk_size` does not wrap"
require st_lt : nheads * (headdim * dstate) < 2^31
require sttile_lt : (headdim + 63) * dstate + dstate + 127 < 2^31
require sx_ratio : ratio < 2^31

def reqOf(t : nat) : nat := sum(r in 1..nreq where qsl(r) <= t: 1)
  "the request of token `t` (`seq_idx[0, t]`)"
assume seq_ok : forall t < seqlen: seq_idx[t] == reqOf(t)   "`seq_idx` is the host's"

def endTok(c : nat) : nat := nat(min((c + 1) * chunk, seqlen) - 1)   "the last token of physical chunk `c`"
def eReq(c : nat) : nat := reqOf(endTok(c))                          "the request running at the end of chunk `c`"
def xV(t : nat, h : nat, p : nat) : real := x[t, h, p]
def bV(t : nat, h : nat, n : nat) : real := B[t, h // ratio, n]
def dtV(c : nat, h : nat, t : nat) : real := dt[h, c, nat(t - c * chunk)]
def dRef(c : nat, h : nat, t : nat) : real := dA[h, c, nat(chunk - 1)] - dA[h, c, nat(t - c * chunk)]
  "the decay exponent of token `t` in chunk `c`"
def wRef(c : nat, h : nat, t : nat) : real := exp(dRef(c, h, t)) * dtV(c, h, t)
def sRef(c : nat, h : nat, p : nat, n : nat) : real :=
    sum(t in c * chunk..(endTok(c) + 1) where reqOf(t) == eReq(c): xV(t, h, p) * bV(t, h, n) * wRef(c, h, t))
  "the exact chunk state"
def dErr(c : nat, h : nat, t : nat) : real := |dRef(c, h, t)| * 2^-24 + 2^-150
def expRel(c : nat, h : nat, t : nat) : real := 2^-22 + 2^-23 * (|dRef(c, h, t)| + dErr(c, h, t))
def errE(c : nat, h : nat, t : nat) : real :=
    (1 + expRel(c, h, t)) * exp(dRef(c, h, t) + dErr(c, h, t)) - exp(dRef(c, h, t)) + 2^-140
def eHat(c : nat, h : nat, t : nat) : real := exp(dRef(c, h, t)) + errE(c, h, t)
def errS(c : nat, h : nat, t : nat) : real :=
    |dtV(c, h, t)| * errE(c, h, t) + 2^-24 * (eHat(c, h, t) * |dtV(c, h, t)|) + 2^-150
def sHat(c : nat, h : nat, t : nat) : real := |wRef(c, h, t)| + errS(c, h, t)
def errP(c : nat, h : nat, t : nat, n : nat) : real :=
    |bV(t, h, n)| * errS(c, h, t) + 2^-24 * (|bV(t, h, n)| * sHat(c, h, t)) + 2^-150
def pHat(c : nat, h : nat, t : nat, n : nat) : real := |bV(t, h, n) * wRef(c, h, t)| + errP(c, h, t, n)
def errB(c : nat, h : nat, t : nat, n : nat) : real := errP(c, h, t, n) + 2^-8 * pHat(c, h, t, n) + 2^-134
def bHat(c : nat, h : nat, t : nat, n : nat) : real := |bV(t, h, n) * wRef(c, h, t)| + errB(c, h, t, n)
def dotMag(c : nat, h : nat, p : nat, n : nat) : real :=
    sum(t in c * chunk..(endTok(c) + 1) where reqOf(t) == eReq(c): liftmag(bf16, x[t, h, p]) * max(bHat(c, h, t, n), 2^-126))
def steps(c : nat) : int := (endTok(c) + 1 - c * chunk + 63) // 64
def inMag(c : nat, h : nat, p : nat, n : nat) : real :=
    sum(t in c * chunk..(endTok(c) + 1) where reqOf(t) == eReq(c): (1 + |xV(t, h, p)|) * (1 + |bV(t, h, n)|) * (1 + |dtV(c, h, t)|))
def tol(c : nat, h : nat, p : nat, n : nat) : real :=
    2^-8 * (1 + steps(c) * 2^-6) * dotMag(c, h, p, n) + 2^-100 * inMag(c, h, p, n)
  "the tolerance of `states[0, c, h, p, n]`"

def vals() : prop :=
  (forall t < seqlen, h < nheads, p < headdim: finite(x[t, h, p])) and
  (forall t < seqlen, g < ngroups, n < dstate: finite(B[t, g, n])) and
  (forall h < nheads, c < nc, i < chunk: finite(dt[h, c, i]) and finite(dA[h, c, i]) and dA[h, c, i] <= 0) and
  (forall c < nc, h < nheads: forall t in c * chunk..(endTok(c) + 1): reqOf(t) == eReq(c) ->
     dRef(c, h, t) <= 64 and eHat(c, h, t) * |dtV(c, h, t)| <= 2^126 and
     (forall n < dstate: |bV(t, h, n)| * sHat(c, h, t) <= 2^126)) and
  (forall c < nc, h < nheads, p < headdim, n < dstate: dotMag(c, h, p, n) <= 2^120)
  "the inputs' values covered"

ensure state : forall c < nc, h < nheads, p < headdim, n < dstate:
    vals() -> finite(states[c, h, p, n]) and |states[c, h, p, n] - sRef(c, h, p, n)| <= tol(c, h, p, n)

gen seq_idx := "np.repeat(np.arange(nreq), np.diff(np.array(qsl[:nreq + 1])))"
gen dt := "np.abs(rng.standard_normal(shape)) * 0.1"
gen dA := "-np.cumsum(dt, axis=-1)"

instance setup_1 { seqlen = 112, nheads = 3, headdim = 5, dstate = 5, ngroups = 3, chunk = 16, nc = 7, nreq = 1, qsl = [0, 112],
  sXb = 1680, sXs = 15, sXh = 5, sXp = 1, sBb = 1680, sBs = 15, sBg = 5, sBn = 1 }
instance setup_2 { seqlen = 128, nheads = 32, headdim = 128, dstate = 128, ngroups = 32, chunk = 32, nc = 4, nreq = 1, qsl = [0, 128],
  sXb = 524288, sXs = 4096, sXh = 128, sXp = 1, sBb = 524288, sBs = 4096, sBg = 128, sBn = 1 }
instance setup_3 { seqlen = 36, nheads = 16, headdim = 64, dstate = 64, ngroups = 16, chunk = 8, nc = 5, nreq = 2, qsl = [0, 16, 36],
  sXb = 36864, sXs = 1024, sXh = 64, sXp = 1, sBb = 36864, sBs = 1024, sBg = 64, sBn = 1 }
instance setup_4 { seqlen = 773, nheads = 16, headdim = 64, dstate = 64, ngroups = 16, chunk = 256, nc = 4, nreq = 4, qsl = [0, 270, 358, 570, 773],
  sXb = 791552, sXs = 1024, sXh = 64, sXp = 1, sBb = 791552, sBs = 1024, sBg = 64, sBn = 1 }
instance setup_5 { seqlen = 363, nheads = 13, headdim = 32, dstate = 32, ngroups = 13, chunk = 128, nc = 3, nreq = 2, qsl = [0, 138, 363],
  sXb = 151008, sXs = 416, sXh = 32, sXp = 1, sBb = 151008, sBs = 416, sBg = 32, sBn = 1 }
instance setup_6 { seqlen = 35, nheads = 4, headdim = 21, dstate = 21, ngroups = 4, chunk = 256, nc = 1, nreq = 2, qsl = [0, 5, 35],
  sXb = 2940, sXs = 84, sXh = 21, sXp = 1, sBb = 2940, sBs = 84, sBg = 21, sBn = 1 }
instance setup_7 { seqlen = 3478, nheads = 80, headdim = 64, dstate = 128, ngroups = 1, chunk = 256, nc = 14, nreq = 6, qsl = [0, 1000, 1001, 3050, 3114, 3178, 3478],
  sXb = 18697728, sXs = 5376, sXh = 64, sXp = 1, sBb = 18697728, sBs = 5376, sBg = 128, sBn = 1 } notest
instance setup_8 { seqlen = 8192, nheads = 128, headdim = 64, dstate = 128, ngroups = 8, chunk = 256, nc = 32, nreq = 1, qsl = [0, 8192],
  sXb = 83886080, sXs = 10240, sXh = 64, sXp = 1, sBb = 83886080, sBs = 10240, sBg = 128, sBn = 1 } notest
instance setup_9 { seqlen = 620, nheads = 128, headdim = 80, dstate = 128, ngroups = 8, chunk = 256, nc = 3, nreq = 41, qsl = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60, 63, 66, 69, 72, 75, 78, 81, 84, 87, 90, 93, 96, 99, 102, 105, 108, 111, 114, 117, 120, 620],
  sXb = 7618560, sXs = 12288, sXh = 80, sXp = 1, sBb = 7618560, sBs = 12288, sBg = 128, sBn = 1 } notest
instance setup_10 { seqlen = 2000, nheads = 64, headdim = 64, dstate = 256, ngroups = 1, chunk = 256, nc = 8, nreq = 2, qsl = [0, 300, 2000],
  sXb = 9216000, sXs = 4608, sXh = 64, sXp = 1, sBb = 9216000, sBs = 4608, sBg = 256, sBn = 1 } notest
instance setup_e1 { seqlen = 32768, nheads = 128, headdim = 64, dstate = 128, ngroups = 8, chunk = 256, nc = 128, nreq = 2, qsl = [0, 8000, 32768],
  sXb = 335544320, sXs = 10240, sXh = 64, sXp = 1, sBb = 335544320, sBs = 10240, sBg = 128, sBn = 1 } notest
instance setup_e2 { seqlen = 200, nheads = 8, headdim = 64, dstate = 128, ngroups = 1, chunk = 256, nc = 1, nreq = 200, qsl = identity,
  sXb = 153600, sXs = 768, sXh = 64, sXp = 1, sBb = 153600, sBs = 768, sBg = 128, sBn = 1 }
instance setup_e3 { seqlen = 9, nheads = 4, headdim = 16, dstate = 16, ngroups = 2, chunk = 1, nc = 9, nreq = 3, qsl = [0, 3, 5, 9],
  sXb = 1152, sXs = 128, sXh = 16, sXp = 1, sBb = 1152, sBs = 128, sBg = 16, sBn = 1 }
instance setup_e4 { seqlen = 16, nheads = 4, headdim = 16, dstate = 16, ngroups = 4, chunk = 2, nc = 8, nreq = 3, qsl = [0, 7, 8, 16],
  sXb = 1024, sXs = 64, sXh = 16, sXp = 1, sBb = 1024, sBs = 64, sBg = 16, sBn = 1 }
instance setup_e5 { seqlen = 37, nheads = 1, headdim = 1, dstate = 1, ngroups = 1, chunk = 16, nc = 3, nreq = 1, qsl = [0, 37],
  sXb = 37, sXs = 1, sXh = 1, sXp = 1, sBb = 37, sBs = 1, sBg = 1, sBn = 1 }
instance setup_e6 { seqlen = 257, nheads = 6, headdim = 65, dstate = 129, ngroups = 3, chunk = 64, nc = 5, nreq = 2, qsl = [0, 100, 257],
  sXb = 299148, sXs = 1164, sXh = 65, sXp = 1, sBb = 299148, sBs = 1164, sBg = 129, sBn = 1 }
instance setup_e7 { seqlen = 180000, nheads = 128, headdim = 80, dstate = 128, ngroups = 8, chunk = 256, nc = 704, nreq = 1, qsl = [0, 180000],
  sXb = 2211840000, sXs = 12288, sXh = 80, sXp = 1, sBb = 2211840000, sBs = 12288, sBg = 128, sBn = 1 } notest

witness setup_e5
```
