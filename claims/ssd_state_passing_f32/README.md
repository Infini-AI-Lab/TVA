# `ssd_state_passing_f32`: Mamba-2 SSD state passing, SGLang

Mamba-2 SSD state passing (SGLang): the state is carried across the physical chunks of a packed prefill batch, `s = exp(dA) * s + states[c]`, switching to a request's initial state where a new request ends a chunk (counting only that request's part of the decay).

The kernel is `_state_passing_fwd_kernel` of `source/ssd_state_passing.py` (lines 79-231); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.SsdStatePassing.claim` in `Claim.lean`.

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
spec ssd_state_passing_f32
  "Mamba-2 SSD state passing (SGLang): the state is carried across the physical chunks of a packed prefill batch, `s = exp(dA) * s +
   states[c]`, switching to a request's initial state where a new request ends a chunk (counting only that request's part of the decay)."
title "Mamba-2 SSD state passing, SGLang"
namespace Claims.SsdStatePassing
source "source/ssd_state_passing.py" lines "79-231" kernel "_state_passing_fwd_kernel"

param hasInit : bool   "`HAS_INITSTATES`: `initial_states` and `chunk_offsets` given; `False` when SGLang passes `None`"
param nheads : nat     "`states.shape[2]`: the grid's `z`"
param dim : int32      "`states.shape[3]` (`headdim * dstate` flattened)"
param nchunks : int32  "`states.shape[1]`, the physical chunks"
param seqlen : int32   "`seq_idx.shape[1]`, the packed tokens"
param chunk : int32    "`chunk_size` (`dA_cumsum.shape[3]`)"
param nreq : nat       "`num_requests`"
param nmeta : int32    "`len(chunk_offsets)`, passed as `chunk_meta_num` (`0` without initial states)"
host qsl : nat -> nat  "`query_start_loc`: request `r` holds the tokens `qsl(r) <= t < qsl(r + 1)`"

tensor states : f32[nchunks, nheads, dim] in        "`[1, nchunks, nheads, dim]`, contiguous"
tensor dA : f32[nheads, nchunks, chunk] in          "`dA_cumsum`, `[1, nheads, nchunks, chunk_size]`, contiguous"
tensor initst : f32[nreq, nheads, dim] in when hasInit   "`initial_states`, `[num_requests, nheads, dim]`"
tensor seq_idx : i32[seqlen] in                     "`[1, seqlen]`: the request of each token"
tensor chunk_offsets : i32[nmeta] in when hasInit   "the host's `chunk_offsets`"
tensor out : f32[nchunks, nheads, dim] out          "`[1, nchunks, nheads, dim]`, allocated by the host"
tensor finalst : f32[nheads, dim] out               "`final_states`, `[1, nheads, dim]`, allocated by the host"

launch _state_passing_fwd_kernel(states, out, finalst, dA, if hasInit then some(initst) else none, seq_idx,
    if hasInit then some(chunk_offsets) else none, nmeta, dim, nchunks, seqlen, chunk,
    int32(nchunks * (nheads * dim)), int32(nheads * dim), int32(dim), 1,
    int32(nchunks * (nheads * dim)), int32(nheads * dim), int32(dim), 1,
    int32(nheads * dim), int32(dim), 1,
    int32(nheads * (nchunks * chunk)), int32(chunk), int32(nchunks * chunk), 1,
    int32(if hasInit then nheads * dim else 0), int32(if hasInit then dim else 0), int32(if hasInit then 1 else 0),
    int32(seqlen), 1,
    if hasInit then True else False, True, True, 1024)
  grid (cdiv(dim, 1024), 1, nheads) blocks [[1024]] num_warps = 4 num_stages = 3

require heads_pos : 0 < nheads
require dim_pos : 0 < dim
require dim_lt : dim + 1023 < 2^31         "the lanes `pid_m * 1024 + arange(1024)` stay below `2^31`"
require chunk_pow2 : pow2(chunk)           "`chunk_size` is a power of two (the code base asserts it)"
require nreq_pos : 0 < nreq
require nreq_le : nreq <= 8192
require qsl_zero : qsl(0) == 0
require qsl_lt : forall r < nreq: qsl(r) < qsl(r + 1)      "every request has a token"
require qsl_end : qsl(nreq) == seqlen
require seqlen_ctx : seqlen <= 2^22
require nchunks_eq : nchunks == cdiv(seqlen, chunk)
require nmeta_eq : nmeta == (if hasInit then hostN else 0)
require tok_lt : nchunks * chunk < 2^31
require dA_lt : nheads * (nchunks * chunk) < 2^31
require st_lt : nchunks * (nheads * dim) < 2^31
require init_lt : hasInit -> (nreq - 1) * (nheads * dim) < 2^31

let hostN := cdiv(seqlen, chunk) + sum(r in 1..nreq where qsl(r) % chunk != 0: 1)
  "the host's `N`: `ceil(seqlen / chunk_size)` plus one per later request whose start is not a multiple of `chunk_size`"
let rho := 2^-23 + 2^-47    "`tl.mul_add`'s relative constant (two roundings, or one)"

def reqOf(t : nat) : nat := sum(r in 1..nreq where qsl(r) <= t: 1)
  "the request of token `t`: the later requests that start at or before `t` (`seq_idx[0, t]`)"
def pcount(r : nat) : nat := if r == 0 then 0 else pcount(r - 1) + (if qsl(r) % chunk > 0 then 1 else 0)
  "the host's loop counter `p` after request `r` (the insertions so far)"
def sBeg(r : nat) : nat := qsl(r) // chunk + pcount(r)     "the loop's `_s = s // chunk_size + p`"
def offStep(k : nat, r : nat) : nat := if r == 0 then 0 else (if sBeg(r) == k then qsl(r) % chunk else offStep(k, r - 1))
  "`chunk_offsets[k]` after the loop's first `r` trips: zeros, then `chunk_offsets[_s] = s % chunk_size` on each later request"
def hostOff(k : nat) : nat := offStep(k, nat(nreq - 1))   "`chunk_offsets[k]` as the host builds it"

assume seq_ok : forall t < seqlen: seq_idx[t] == reqOf(t)   "`seq_idx` is the host's"
assume offs_ok : hasInit -> forall k < nmeta: chunk_offsets[k] == hostOff(k)   "`chunk_offsets` is the host's"

def endTok(c : nat) : nat := nat(min((c + 1) * chunk, seqlen) - 1)   "the last token of physical chunk `c`"
def eReq(c : nat) : nat := reqOf(endTok(c))                          "the request running at the end of chunk `c`"
def isReset(c : nat) : prop := c * chunk <= qsl(eReq(c))              "chunk `c` starts that request"
def offR(c : nat) : nat := nat(qsl(eReq(c)) - c * chunk)             "the offset in chunk `c` of that request's first token"
def hasSub(c : nat) : prop := isReset(c) and 0 < offR(c)
def newV(c : nat, h : nat, m : nat) : real := states[c, h, m]
def startV(r : nat, h : nat, m : nat) : real := if hasInit then initst[r, h, m] else 0
def dRef(h : nat, c : nat) : real := dA[h, c, nat(chunk - 1)] - (if hasSub(c) then dA[h, c, nat(offR(c) - 1)] else 0)
  "the decay exponent of chunk `c`"
def sRef(h : nat, m : nat, c : nat) : real := if c == 0 then startV(0, h, m) else
    exp(dRef(h, nat(c - 1))) * (if isReset(nat(c - 1)) then startV(eReq(nat(c - 1)), h, m) else sRef(h, m, c - 1)) + newV(nat(c - 1), h, m)
  "the exact recurrence: the state entering chunk `c`"
def xRef(h : nat, m : nat, c : nat) : real := if isReset(c) then startV(eReq(c), h, m) else sRef(h, m, c)
def dErr(h : nat, c : nat) : real := if hasSub(c) then |dRef(h, c)| * 2^-24 + 2^-150 else 0
def expRel(h : nat, c : nat) : real := 2^-22 + 2^-23 * (|dRef(h, c)| + dErr(h, c))
def errE(h : nat, c : nat) : real := (1 + expRel(h, c)) * exp(dRef(h, c) + dErr(h, c)) - exp(dRef(h, c)) + 2^-140
def eHat(h : nat, c : nat) : real := exp(dRef(h, c)) + errE(h, c)
def tol(h : nat, m : nat, c : nat) : real := if c == 0 then 0 else
    eHat(h, nat(c - 1)) * (if isReset(nat(c - 1)) then 0 else tol(h, m, c - 1)) + errE(h, nat(c - 1)) * |xRef(h, m, nat(c - 1))| +
    rho * (eHat(h, nat(c - 1)) * (|xRef(h, m, nat(c - 1))| + (if isReset(nat(c - 1)) then 0 else tol(h, m, c - 1))) + |newV(nat(c - 1), h, m)|) +
    3 * 2^-150
  "the tolerance of the state entering chunk `c`"
def tolIn(h : nat, m : nat, c : nat) : real := if isReset(c) then 0 else tol(h, m, c)

def vals() : prop :=
  (forall c < nchunks, h < nheads, m < dim: finite(states[c, h, m])) and
  (hasInit -> forall r < nreq, h < nheads, m < dim: finite(initst[r, h, m])) and
  (forall h < nheads, c < nchunks, p < chunk: finite(dA[h, c, p]) and dA[h, c, p] <= 0) and
  (forall h < nheads, m < dim, c < nchunks:
     dRef(h, c) <= 64 and eHat(h, c) * (|xRef(h, m, c)| + tolIn(h, m, c)) + |newV(c, h, m)| <= 2^126)
  "the inputs' values covered: finite, `dA_cumsum <= 0`, each decay exponent at most `64`, each update below `2^126`"

ensure out0 : forall h < nheads, m < dim:
    if hasInit then out[0, h, m] == initst[0, h, m] else out[0, h, m] == lit(f32, 0)
  "`out[0, 0]` is the first request's initial state (up to NaN payload), or `+0`"
ensure out_mid : forall h < nheads, m < dim, c in 1..nchunks:
    vals() -> finite(out[c, h, m]) and |out[c, h, m] - sRef(h, m, c)| <= tol(h, m, c)
ensure final : forall h < nheads, m < dim:
    vals() -> finite(finalst[h, m]) and |finalst[h, m] - sRef(h, m, nchunks)| <= tol(h, m, nchunks)

gen seq_idx := "np.repeat(np.arange(nreq), np.diff(qsl))"
gen chunk_offsets := "np.zeros(shape, np.int64) if not hasInit else (lambda s, p: (lambda o: (o.__setitem__(s // chunk + p, s % chunk), o)[1])(np.zeros(shape, np.int64)))(np.array(qsl[1:nreq], dtype=np.int64), np.cumsum(np.array(qsl[1:nreq], dtype=np.int64) % chunk > 0))"
gen dA := "-np.abs(rng.standard_normal(shape)) * 0.1"

instance setup_1 { hasInit = true, nheads = 8, dim = 8192, nchunks = 1, seqlen = 1, chunk = 256, nreq = 1, nmeta = 1, qsl = [0, 1] } notest
instance setup_2 { hasInit = true, nheads = 8, dim = 8192, nchunks = 1, seqlen = 256, chunk = 256, nreq = 1, nmeta = 1, qsl = [0, 256] } notest
instance setup_3 { hasInit = true, nheads = 4, dim = 512, nchunks = 5, seqlen = 36, chunk = 8, nreq = 2, nmeta = 5, qsl = [0, 16, 36] }
instance setup_4 { hasInit = true, nheads = 4, dim = 80, nchunks = 97, seqlen = 773, chunk = 8, nreq = 4, nmeta = 100, qsl = [0, 270, 358, 570, 773] } notest
instance setup_5 { hasInit = true, nheads = 16, dim = 8192, nchunks = 4, seqlen = 773, chunk = 256, nreq = 4, nmeta = 7, qsl = [0, 270, 358, 570, 773] } notest
instance setup_6 { hasInit = true, nheads = 16, dim = 8192, nchunks = 5, seqlen = 572, chunk = 128, nreq = 8, nmeta = 12, qsl = [0, 5, 6, 7, 8, 308, 315, 443, 572] } notest
instance setup_7 { hasInit = true, nheads = 32, dim = 10240, nchunks = 28, seqlen = 3478, chunk = 128, nreq = 6, nmeta = 33, qsl = [0, 1000, 1001, 3050, 3114, 3178, 3478] } notest
instance setup_8 { hasInit = true, nheads = 128, dim = 8192, nchunks = 32, seqlen = 8192, chunk = 256, nreq = 2, nmeta = 32, qsl = [0, 4096, 8192] } notest
instance setup_9 { hasInit = true, nheads = 8, dim = 8192, nchunks = 10, seqlen = 620, chunk = 64, nreq = 41, nmeta = 50, qsl = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60, 63, 66, 69, 72, 75, 78, 81, 84, 87, 90, 93, 96, 99, 102, 105, 108, 111, 114, 117, 120, 620] } notest
instance setup_10 { hasInit = false, nheads = 8, dim = 8192, nchunks = 1, seqlen = 1, chunk = 256, nreq = 1, nmeta = 0, qsl = [0, 1] } notest
instance setup_11 { hasInit = false, nheads = 8, dim = 8192, nchunks = 1, seqlen = 256, chunk = 256, nreq = 1, nmeta = 0, qsl = [0, 256] } notest
instance setup_12 { hasInit = false, nheads = 4, dim = 512, nchunks = 5, seqlen = 36, chunk = 8, nreq = 2, nmeta = 0, qsl = [0, 16, 36] }
instance setup_13 { hasInit = false, nheads = 4, dim = 80, nchunks = 97, seqlen = 773, chunk = 8, nreq = 4, nmeta = 0, qsl = [0, 270, 358, 570, 773] } notest
instance setup_14 { hasInit = false, nheads = 16, dim = 8192, nchunks = 4, seqlen = 773, chunk = 256, nreq = 4, nmeta = 0, qsl = [0, 270, 358, 570, 773] } notest
instance setup_15 { hasInit = false, nheads = 16, dim = 8192, nchunks = 5, seqlen = 572, chunk = 128, nreq = 8, nmeta = 0, qsl = [0, 5, 6, 7, 8, 308, 315, 443, 572] } notest
instance setup_16 { hasInit = false, nheads = 32, dim = 10240, nchunks = 28, seqlen = 3478, chunk = 128, nreq = 6, nmeta = 0, qsl = [0, 1000, 1001, 3050, 3114, 3178, 3478] } notest
instance setup_17 { hasInit = false, nheads = 128, dim = 8192, nchunks = 32, seqlen = 8192, chunk = 256, nreq = 2, nmeta = 0, qsl = [0, 4096, 8192] } notest
instance setup_18 { hasInit = false, nheads = 8, dim = 8192, nchunks = 10, seqlen = 620, chunk = 64, nreq = 41, nmeta = 0, qsl = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60, 63, 66, 69, 72, 75, 78, 81, 84, 87, 90, 93, 96, 99, 102, 105, 108, 111, 114, 117, 120, 620] } notest
instance small_init { hasInit = true, nheads = 2, dim = 1030, nchunks = 3, seqlen = 24, chunk = 8, nreq = 3, nmeta = 5, qsl = [0, 5, 13, 24] }
instance small_noinit { hasInit = false, nheads = 2, dim = 1030, nchunks = 3, seqlen = 24, chunk = 8, nreq = 3, nmeta = 0, qsl = [0, 5, 13, 24] }
instance small_init_long { hasInit = true, nheads = 1, dim = 1100, nchunks = 7, seqlen = 50, chunk = 8, nreq = 4, nmeta = 9, qsl = [0, 20, 29, 40, 50] }
instance small_noinit_long { hasInit = false, nheads = 1, dim = 40, nchunks = 7, seqlen = 50, chunk = 8, nreq = 4, nmeta = 0, qsl = [0, 20, 29, 40, 50] }

witness setup_10
```
