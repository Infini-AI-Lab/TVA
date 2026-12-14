import Claim
import TVA.Proof

/-!
# The proof's own value-level arithmetic

Every number the numeric facts of the proof talk about is read from a memory `m₀` (the launch's
initial one), at the element index of the tensor (`valB`, `valF`: the element's value as a
rational, `0` when absent). `yRef m₀ d`, `tol m₀ d`, `Vals m₀ d`, ... are the proof's own
bookkeeping of the derivation (they carry the whole Tolerances computation in `ℝ`); the generated
`yRef`, `tol`, `vals` over the value functions of `Pre` are reached from them by the bridge lemmas of
`Proof.Bridge`. Nothing here is the claim: the claim's `Inst.ok`, `Pre`, `Post` are the generated ones.
-/

namespace Claims.SsdChunkScan.Pf

open TVA

/-- The grid's `y` is below `2^16` (the generated `grid_y`). -/
theorem _root_.Claims.SsdChunkScan.Inst.ok.nmeta_lt {d : Inst} (hd : d.ok) : d.nmeta < 2 ^ 16 := hd.grid_y

/-- `BLOCK_SIZE_M`, `BLOCK_SIZE_N`, `BLOCK_SIZE_K` (line 544), the constants of the signature. -/
abbrev BM : Nat := 64
abbrev BN : Nat := 64
abbrev BK : Nat := 32

/-- The grid's `x`: `cdiv(chunk_size, 64) · cdiv(headdim, 64)`. -/
def gx (d : Inst) : Nat := ((d.chunk + BM - 1) / BM) * ((d.headdim + BN - 1) / BN)

/-- `headdim · dstate`, one head's state. -/
def PN (d : Inst) : Nat := d.headdim * d.dstate

/-- The grid has fewer than `2^31` programs (the generated `grid_size`, with `gx`). -/
theorem _root_.Claims.SsdChunkScan.Inst.ok.grid_lt {d : Inst} (hd : d.ok) :
    gx d * d.nmeta * d.nheads < 2 ^ 31 := hd.grid_size

/-- `st_i32` with `PN`. -/
theorem st_i32_PN {d : Inst} (hd : d.ok) : d.nc * (d.nheads * PN d) < 2 ^ 31 := hd.st_i32

/-- `init_i32` as a statement about natural numbers. -/
theorem init_i32_PN {d : Inst} (hd : d.ok) (hI : d.hasInit = true) :
    (d.nreq - 1) * (d.nheads * PN d) < 2 ^ 31 := by
  have h := hd.init_i32 hI
  have hn := hd.nreq_pos
  have e : ((d.nreq : ℤ) - 1) = ((d.nreq - 1 : Nat) : ℤ) := by omega
  rw [e] at h
  have h2 : (((d.nreq - 1) * (d.nheads * PN d) : Nat) : ℤ) < ((2 ^ 31 : Nat) : ℤ) := by
    unfold PN; push_cast at h ⊢; linarith
  exact_mod_cast h2

/-- Element `(0, c, g, i, j)` of `cb`. -/
def cbIdx (d : Inst) (c g i j : Nat) : Nat :=
  c * (d.ngroups * (d.chunk * d.chunk)) + g * (d.chunk * d.chunk) + i * d.chunk + j

/-- Element `(0, t, g, n)` of `C`. -/
def cIdx (d : Inst) (t g n : Nat) : Nat := t * d.cT + g * d.dstate + n

/-- Element `(0, c, h, p, n)` of `states`. -/
def stIdx (d : Inst) (c h p n : Nat) : Nat := c * (d.nheads * PN d) + h * PN d + p * d.dstate + n

/-- Element `(r, h, p, n)` of `initial_states`. -/
def inIdx (d : Inst) (r h p n : Nat) : Nat := r * (d.nheads * PN d) + h * PN d + p * d.dstate + n

/-- The generated element indices are those above. -/
theorem cbIdx_gen (d : Inst) (c g i j : Nat) : cbIdx d c g i j = _root_.Claims.SsdChunkScan.cbIdx d c g i j := by
  unfold cbIdx _root_.Claims.SsdChunkScan.cbIdx; ring
theorem cIdx_gen (d : Inst) (t g n : Nat) : cIdx d t g n = CIdx d t g n := rfl
theorem stIdx_gen (d : Inst) (c h p n : Nat) : stIdx d c h p n = statesIdx d c h p n := by
  unfold stIdx statesIdx PN; ring
theorem inIdx_gen (d : Inst) (r h p n : Nat) : inIdx d r h p n = initstIdx d r h p n := by
  unfold inIdx initstIdx PN; ring

def val32 (m : Mem) (b : Buf .i32) (i : Nat) : Int :=
  match m.read .i32 (b.ptr (i : Int)).addr with
  | some v => v.toInt
  | none => 0

/-- The value of element `i` of a `float32` buffer in memory `m` (`0` when absent). -/
def valF (m : Mem) (b : Buf .f32) (i : Nat) : ℚ :=
  match m.read .f32 (b.ptr (i : Int)).addr with
  | some v => v.toRat
  | none => 0

/-- The `bfloat16` value at element `i` of a buffer, if present. -/
def rdB (m : Mem) (b : Buf .bf16) (i : Nat) : Option BF16 := m.read .bf16 (b.ptr (i : Int)).addr

/-- The value of element `i` of a `bfloat16` buffer (`0` when absent). -/
def valB (m : Mem) (b : Buf .bf16) (i : Nat) : ℚ :=
  match rdB m b i with
  | some v => v.toRat
  | none => 0

/-- Element `i` of a `float32` buffer is a finite value. -/
def finF (m : Mem) (b : Buf .f32) (i : Nat) : Prop :=
  ∃ v : F32, m.read .f32 (b.ptr (i : Int)).addr = some v ∧ v.isFinite = true

/-- Element `i` of a `bfloat16` buffer is a finite value. -/
def finB (m : Mem) (b : Buf .bf16) (i : Nat) : Prop :=
  ∃ v : BF16, rdB m b i = some v ∧ v.isFinite = true

/-- `chunk_indices[k]` as a natural number (it is never negative: `Proof.Geom`). -/
def hostIdx (d : Inst) (k : Nat) : Nat := (_root_.Claims.SsdChunkScan.hostIdx d k).toNat

/-- `chunk_offsets[k]`. -/
def hostOff (d : Inst) (k : Nat) : Nat := _root_.Claims.SsdChunkScan.hostOff d k

/-- The metadata are the host's: `seq_idx[0, t]` is the request of token `t`, and
with initial states `chunk_indices`, `chunk_offsets` are what
`query_start_loc_to_chunk_indices_offsets` builds (lines 647–679), all from `query_start_loc`. -/
def MetaOk (d : Inst) (m : Mem) : Prop :=
  (∀ t, t < d.seqlen → m.read .i32 (d.seq_idx.ptr (t : Int)).addr = some (IntV.ofNat (reqOf d t))) ∧
  (d.hasInit = true → ∀ k, k < d.nmeta →
    m.read .i32 (d.chunk_indices.ptr (k : Int)).addr = some (IntV.ofNat (hostIdx d k))) ∧
  (d.hasInit = true → ∀ k, k < d.nmeta →
    m.read .i32 (d.chunk_offsets.ptr (k : Int)).addr = some (IntV.ofNat (hostOff d k)))

/-- Without initial states, `cb` is zero across requests: for tokens `s ≤ t` of one physical chunk
that belong to different requests, `cb[0, c, g, t mod chunk, s mod chunk]` is a zero (SGLang's
`_bmm_chunk_fwd` with `seq_idx` writes `+0` there, `ssd_combined.py:165`). The kernel's loop then
sums over the whole physical chunk (lines 397–420), and these entries add nothing. -/
def CbZero (d : Inst) (m : Mem) : Prop :=
  d.hasInit = false → ∀ t s g, t < d.seqlen → t / d.chunk * d.chunk ≤ s → s ≤ t → reqOf d s ≠ reqOf d t →
    g < d.ngroups → ∃ v : F32,
      m.read .f32 (d.cb.ptr (cbIdx d (t / d.chunk) g (t % d.chunk) (s - t / d.chunk * d.chunk) : Int)).addr =
        some v ∧ v.isFinite = true ∧ v.toRat = 0


/-! ### The reference, from the host's inputs -/

/-- Its offset in the physical chunk. -/
def lOff (d : Inst) (t : Nat) : Nat := lTok d t - chk d t * d.chunk

/-- Token `t`'s logical chunk starts from its request's initial state: the request is not the
first and starts in `t`'s chunk. (The first request starts at token `0`; in chunk `0` its state is
`states[0, 0]`, which the host's state passing sets to its initial state.) -/
def fromInit (d : Inst) (t : Nat) : Bool :=
  decide (1 ≤ reqOf d t) && decide (chk d t * d.chunk ≤ d.qsl (reqOf d t))

/-- The group of head `h`: `h // (nheads // ngroups)`. -/
def grp (d : Inst) (h : Nat) : Nat := h / ratio d

/-- `x[0, s, h, p]` as a real. -/
noncomputable def xv (m₀ : Mem) (d : Inst) (s h p : Nat) : ℝ := (valB m₀ d.x (xIdx d s h p) : ℝ)

/-- `C[0, t, g, n]` as a real. -/
noncomputable def Cv (m₀ : Mem) (d : Inst) (t g n : Nat) : ℝ := (valB m₀ d.C (cIdx d t g n) : ℝ)

/-- `dA_cumsum[0, h, c, i]` as a real. -/
noncomputable def dAv (m₀ : Mem) (d : Inst) (h c i : Nat) : ℝ := (valF m₀ d.dA (dtIdx d h c i) : ℝ)

/-- `dt[0, h, c, i]` as a real. -/
noncomputable def dtv (m₀ : Mem) (d : Inst) (h c i : Nat) : ℝ := (valF m₀ d.dt (dtIdx d h c i) : ℝ)

/-- `D[h]` as a real. -/
noncomputable def Dv (m₀ : Mem) (d : Inst) (h : Nat) : ℝ := (valB m₀ d.D h : ℝ)

/-- `cb[0, c, g, i, j]` as a real. -/
noncomputable def cbv (m₀ : Mem) (d : Inst) (c g i j : Nat) : ℝ := (valF m₀ d.cb (cbIdx d c g i j) : ℝ)

/-- **The state entering `t`'s logical chunk**, element `(p, n)` for head `h`: when its logical
chunk starts `t`'s request (`fromInit`), the request's initial state (`0` without initial
states: the request starts from the zero state); otherwise `states[0, c]`, the state entering the
physical chunk `c` of the request running there, state passing's output (its `out[0]` is the first
request's initial state, `0` without initial states). -/
noncomputable def Sv (m₀ : Mem) (d : Inst) (t h p n : Nat) : ℝ :=
  if fromInit d t then
    (if d.hasInit then (valF m₀ d.initst (inIdx d (reqOf d t) h p n) : ℝ) else 0)
  else (valF m₀ d.states (stIdx d (chk d t) h p n) : ℝ)

/-- Without initial states the kernel zeroes the state term of a row whose logical chunk starts
its request (line 340's `tl.where`), after reading out `states[0, c]` all the same. -/
def gated (d : Inst) (t : Nat) : Bool := !d.hasInit && fromInit d t

/-- The state the kernel reads out at token `t` (lines 355–361): `Sv`, or `states[0, c]` on a
`gated` row. -/
noncomputable def SvL (m₀ : Mem) (d : Inst) (t h p n : Nat) : ℝ :=
  if gated d t then (valF m₀ d.states (stIdx d (chk d t) h p n) : ℝ) else Sv m₀ d t h p n

/-- The decay exponent of the entering state at token `t`: `dA_cumsum` at `t`'s position, less
its value just before the logical chunk's start when that start is inside the chunk. -/
noncomputable def dSt (m₀ : Mem) (d : Inst) (t h : Nat) : ℝ :=
  dAv m₀ d h (chk d t) (t % d.chunk) -
    (if 0 < lOff d t then dAv m₀ d h (chk d t) (lOff d t - 1) else 0)

/-- The decay exponent from token `s` to token `t` (same chunk). -/
noncomputable def dS (m₀ : Mem) (d : Inst) (t h s : Nat) : ℝ :=
  dAv m₀ d h (chk d t) (t % d.chunk) - dAv m₀ d h (chk d t) (s - chk d t * d.chunk)

/-- `cb[0, c, g, t mod chunk, s mod chunk]` for tokens `t`, `s` of chunk `c`. -/
noncomputable def cbTS (m₀ : Mem) (d : Inst) (t h s : Nat) : ℝ :=
  cbv m₀ d (chk d t) (grp d h) (t % d.chunk) (s - chk d t * d.chunk)

/-- `dt` of token `s` (in `t`'s chunk). -/
noncomputable def dtS (m₀ : Mem) (d : Inst) (t h s : Nat) : ℝ :=
  dtv m₀ d h (chk d t) (s - chk d t * d.chunk)

/-- The tokens of `t`'s logical chunk up to `t`: `lTok t ≤ s ≤ t`. -/
def toks (d : Inst) (t : Nat) : Finset Nat := Finset.Ico (lTok d t) (t + 1)

/-- The tokens `s ≤ t` whose weight the kernel computes for row `t` (lines 397–413): those of the
logical chunk with initial states, those of the whole physical chunk without. -/
def kToks (d : Inst) (t : Nat) : Finset Nat :=
  if d.hasInit then toks d t else Finset.Ico (chk d t * d.chunk) (t + 1)

/-- `Σ_n C[0, t, g, n]·S[p, n]`, the entering state read out by `C`. -/
noncomputable def sig (m₀ : Mem) (d : Inst) (t h p : Nat) : ℝ :=
  ∑ n ∈ Finset.range d.dstate, Cv m₀ d t (grp d h) n * Sv m₀ d t h p n

/-- The weight of token `s` in `t`'s output: `cb·exp(dA_t − dA_s)·dt_s`. -/
noncomputable def wTS (m₀ : Mem) (d : Inst) (t h s : Nat) : ℝ :=
  cbTS m₀ d t h s * Real.exp (dS m₀ d t h s) * dtS m₀ d t h s

/-- **The exact output** at token `t`, head `h`, channel `p`:
`exp(dSt)·Σ_n C·S + Σ_{s ∈ toks t} cb·exp(dA_t − dA_s)·dt_s·x_s + D·x_t`. -/
noncomputable def yRef (m₀ : Mem) (d : Inst) (t h p : Nat) : ℝ :=
  Real.exp (dSt m₀ d t h) * sig m₀ d t h p +
    (∑ s ∈ toks d t, wTS m₀ d t h s * xv m₀ d s h p) + Dv m₀ d h * xv m₀ d t h p

/-! ### The tolerance

From the IEEE rounding bounds and the device facts (README, Tolerances): `FloatV.sub_err`,
`mul_err`, `add_err`, `fma_err`, `cvt_err` (`float32`: `u = 2^-24`, `η = 2^-150`; `bfloat16`:
`u = 2^-8`, `η = 2^-134`), `Device.ExpF32` at `X = |d| + δ` (relative `2^-22 + 2^-23·X`, absolute
`2^-140`), and `Device.DotBF16`
(`relDot16 K = (K+2)·2^-22`, `absDot16 K = (K+2)·2^-126`, relative to lifted magnitudes). -/

/-- `bfloat16`'s unit roundoff `2^-8`. -/
noncomputable def uB : ℝ := 2 ^ (-8 : ℤ)
/-- `float32`'s unit roundoff `2^-24`. -/
noncomputable def uF : ℝ := 2 ^ (-24 : ℤ)
/-- The smallest normal `bfloat16`, `2^-126` (`liftMag`'s floor). -/
noncomputable def mB : ℝ := 2 ^ (-126 : ℤ)
/-- One `float32` rounding's absolute term. -/
noncomputable def etaF : ℝ := 2 ^ (-150 : ℤ)
/-- One `bfloat16` rounding's absolute term. -/
noncomputable def etaB : ℝ := 2 ^ (-134 : ℤ)
/-- `Device.DotBF16`'s constants, as reals. -/
noncomputable def relD (K : Nat) : ℝ := (Device.relDot16 K : ℝ)
noncomputable def absD (K : Nat) : ℝ := (Device.absDot16 K : ℝ)

/-- `Device.ExpF32`'s relative constant at `X`. -/
noncomputable def expRel (X : ℝ) : ℝ := 2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * X

/-- The error of a computed `tl.exp(x̃)` against `exp(x)` when `|x̃ − x| ≤ δ`:
`(1 + rel)·exp(x + δ) − exp(x) + 2^-140`, `rel` at `X = |x| + δ`. -/
noncomputable def errE (x δ : ℝ) : ℝ :=
  (1 + expRel (|x| + δ)) * Real.exp (x + δ) - Real.exp x + 2 ^ (-140 : ℤ)

/-- A bound on the computed `tl.exp`'s magnitude. -/
noncomputable def eHat (x δ : ℝ) : ℝ := Real.exp x + errE x δ

/-- The error of the computed decay exponent of the entering state (line 344's IEEE `-`; exact
when the boundary is the `+0` of line 269). -/
noncomputable def dErrSt (m₀ : Mem) (d : Inst) (t h : Nat) : ℝ :=
  if 0 < lOff d t then uF * |dSt m₀ d t h| + etaF else 0

/-- The error of the computed decay exponent from `s` to `t` (line 408's IEEE `-`). -/
noncomputable def dErrS (m₀ : Mem) (d : Inst) (t h s : Nat) : ℝ := uF * |dS m₀ d t h s| + etaF

/-- `Σ_n |C|·|S|`. -/
noncomputable def mSig (m₀ : Mem) (d : Inst) (t h p : Nat) : ℝ :=
  ∑ n ∈ Finset.range d.dstate, |Cv m₀ d t (grp d h) n| * |Sv m₀ d t h p n|

/-- `Σ_n |C|`. -/
noncomputable def cSum (m₀ : Mem) (d : Inst) (t h : Nat) : ℝ :=
  ∑ n ∈ Finset.range d.dstate, |Cv m₀ d t (grp d h) n|

/-- A bound on the lifted magnitude of line 361's `tl.dot` (`liftMag C · liftMag bf16(S)`), for
the reference's state. -/
noncomputable def lSig (m₀ : Mem) (d : Inst) (t h p : Nat) : ℝ :=
  ∑ n ∈ Finset.range d.dstate,
    (|Cv m₀ d t (grp d h) n| + mB) * ((1 + uB) * |Sv m₀ d t h p n| + etaB + mB)

/-- The same for the state the kernel reads (`SvL`): the room of line 361's `tl.dot`. -/
noncomputable def lSigL (m₀ : Mem) (d : Inst) (t h p : Nat) : ℝ :=
  ∑ n ∈ Finset.range d.dstate,
    (|Cv m₀ d t (grp d h) n| + mB) * ((1 + uB) * |SvL m₀ d t h p n| + etaB + mB)

/-- The error of line 361's `tl.dot` against `Σ C·S`: the `bfloat16` rounding of `S` (line 360)
and the dot's own error. -/
noncomputable def eSig (m₀ : Mem) (d : Inst) (t h p : Nat) : ℝ :=
  uB * mSig m₀ d t h p + etaB * cSum m₀ d t h + relD d.BSD * lSig m₀ d t h p + absD d.BSD

/-- The computed scale's error and magnitude bound (line 344). -/
noncomputable def eSt (m₀ : Mem) (d : Inst) (t h : Nat) : ℝ := errE (dSt m₀ d t h) (dErrSt m₀ d t h)
noncomputable def hSt (m₀ : Mem) (d : Inst) (t h : Nat) : ℝ := eHat (dSt m₀ d t h) (dErrSt m₀ d t h)

/-- A bound on `|acc₀|`. -/
noncomputable def aSig (m₀ : Mem) (d : Inst) (t h p : Nat) : ℝ :=
  (1 + uF) * (mSig m₀ d t h p + eSig m₀ d t h p) * hSt m₀ d t h + etaF

/-- `|cb|·eHat·|dt|`, the magnitude of token `s`'s computed weight before its roundings. -/
noncomputable def wMag (m₀ : Mem) (d : Inst) (t h s : Nat) : ℝ :=
  |cbTS m₀ d t h s| * eHat (dS m₀ d t h s) (dErrS m₀ d t h s) * |dtS m₀ d t h s|

/-- The absolute terms of the weight's three roundings. -/
noncomputable def wAbs (m₀ : Mem) (d : Inst) (t h s : Nat) : ℝ :=
  2 ^ (-133 : ℤ) + 2 ^ (-148 : ℤ) * |dtS m₀ d t h s|

/-- A bound on the computed weight's magnitude. -/
noncomputable def wHat (m₀ : Mem) (d : Inst) (t h s : Nat) : ℝ :=
  (1 + uB + 3 * uF) * wMag m₀ d t h s + wAbs m₀ d t h s

/-- `Σ_s |w̃_s|·|x_s|`. -/
noncomputable def mW (m₀ : Mem) (d : Inst) (t h p : Nat) : ℝ :=
  ∑ s ∈ toks d t, wHat m₀ d t h s * |xv m₀ d s h p|

/-- A bound on the lifted magnitudes of line 420's `tl.dot`s (`liftMag w̃ · liftMag x`). -/
noncomputable def lW (m₀ : Mem) (d : Inst) (t h p : Nat) : ℝ :=
  ∑ s ∈ toks d t, (wHat m₀ d t h s + mB) * (|xv m₀ d s h p| + mB)

/-- The trips of the loop of line 397, at most `cdiv(chunk_size, 32)`. -/
def nIt (d : Inst) : Nat := (d.chunk + BK - 1) / BK

/-- The accumulated error of line 420's `tl.dot_add`s over the trips (each within
`(relDot16 32 + 2^-21)·(|acc| + lifted) + absDot16 32 + 2^-140`: the dot into the accumulator, or
the zero-accumulator dot followed by the fusable addition, README step 4). -/
noncomputable def errDot (m₀ : Mem) (d : Inst) (t h p : Nat) : ℝ :=
  2 * (nIt d : ℝ) * ((relD BK + 2 ^ (-21 : ℤ)) * (aSig m₀ d t h p + lW m₀ d t h p) + absD BK +
    2 ^ (-140 : ℤ))

/-- A bound on `|acc|` after the loop. -/
noncomputable def aAcc (m₀ : Mem) (d : Inst) (t h p : Nat) : ℝ :=
  aSig m₀ d t h p + mW m₀ d t h p + errDot m₀ d t h p

/-- The magnitude of output `(t, h, p)`: `|yRef|`, plus the lifted magnitudes of its two sums, the
state term's scaled by the computed decay's bound (`hSt·lSig`) and the loop's (`lW`). -/
noncomputable def mag (m₀ : Mem) (d : Inst) (t h p : Nat) : ℝ :=
  |yRef m₀ d t h p| + hSt m₀ d t h * lSig m₀ d t h p + lW m₀ d t h p

/-- The decays' `tl.exp` errors times what they multiply (`ExpF32`'s error `eSt` of the entering
state's decay times `Σ|C||S|`, and each weight's `errE` times `|cb|·|dt|·|x|`), and the weights'
absolute rounding terms `wAbs·|x|`. -/
noncomputable def expErr (m₀ : Mem) (d : Inst) (t h p : Nat) : ℝ :=
  mSig m₀ d t h p * eSt m₀ d t h +
    ∑ s ∈ toks d t, (|cbTS m₀ d t h s| * |dtS m₀ d t h s| * errE (dS m₀ d t h s) (dErrS m₀ d t h s) +
      wAbs m₀ d t h s) * |xv m₀ d s h p|

/-- **The tolerance** of `out[0, t, h, p]`: `(nIt + 256)·2^-15·mag` (the roundings and the store's
`bfloat16` rounding, `2^-7`, and the loop's `nIt` trips of `tl.dot`s, `2^-15` each), twice the
decays' `tl.exp` errors `expErr`, and a floor `2^-110·(1 + hSt)`. -/
noncomputable def tol (m₀ : Mem) (d : Inst) (t h p : Nat) : ℝ :=
  ((nIt d : ℝ) + 256) * 2 ^ (-15 : ℤ) * mag m₀ d t h p + 2 * expErr m₀ d t h p +
    2 ^ (-110 : ℤ) * (1 + hSt m₀ d t h)

/-- Element `i` of a `float32` buffer is a finite value of magnitude at most `2^120` (below
`bfloat16`'s overflow threshold, so its rounding to `bfloat16` is finite). -/
def finF120 (m : Mem) (b : Buf .f32) (i : Nat) : Prop :=
  ∃ v : F32, m.read .f32 (b.ptr (i : Int)).addr = some v ∧ v.isFinite = true ∧
    |v.toRat| ≤ 2 ^ 120

/-- The inputs' values covered: every value the reference reads is finite (`cb` on the pairs of
tokens `s ≤ t` of one logical chunk); every chunk state and initial state the kernel reads, and
rounds to `bfloat16` at line 360, at most `2^120` in magnitude; every `dA_cumsum` entry at most `0`
(real use: the cumulative sums of `A·dt` with `A < 0`, `dt ≥ 0`); and, a limit of the kernel's
`float32` arithmetic, every intermediate the kernel computes for an output in range: the decay
exponents at most `64`, and the products `|cb|·exp` (line 408) and `|cb|·exp·|dt|` (line 410) on
every pair the loop computes (`kToks`), the read-out of the state the kernel reads (`lSigL`), the
state term, the accumulator and the `D` term below `2^120` (README, Tolerances and Exclusions). -/
def Vals (m₀ : Mem) (d : Inst) : Prop :=
  (∀ t g n, t < d.seqlen → g < d.ngroups → n < d.dstate → finB m₀ d.C (cIdx d t g n)) ∧
  (∀ t h p, t < d.seqlen → h < d.nheads → p < d.headdim → finB m₀ d.x (xIdx d t h p)) ∧
  (∀ h, h < d.nheads → finB m₀ d.D h) ∧
  (∀ c h p n, c < d.nc → h < d.nheads → p < d.headdim → n < d.dstate → finF120 m₀ d.states (stIdx d c h p n)) ∧
  (d.hasInit = true → ∀ r h p n, r < d.nreq → h < d.nheads → p < d.headdim → n < d.dstate →
    finF120 m₀ d.initst (inIdx d r h p n)) ∧
  (∀ h c i, h < d.nheads → c < d.nc → i < d.chunk → finF m₀ d.dt (dtIdx d h c i)) ∧
  (∀ h c i, h < d.nheads → c < d.nc → i < d.chunk →
    ∃ v : F32, m₀.read .f32 (d.dA.ptr (dtIdx d h c i : Int)).addr = some v ∧
      v.isFinite = true ∧ v.toRat ≤ 0) ∧
  (∀ t g s, t < d.seqlen → g < d.ngroups → s ∈ toks d t →
    finF m₀ d.cb (cbIdx d (chk d t) g (t % d.chunk) (s - chk d t * d.chunk))) ∧
  (∀ t h p, t < d.seqlen → h < d.nheads → p < d.headdim →
    dSt m₀ d t h ≤ 64 ∧
    (∀ s ∈ kToks d t, dS m₀ d t h s ≤ 64 ∧
      |cbTS m₀ d t h s| * eHat (dS m₀ d t h s) (dErrS m₀ d t h s) ≤ 2 ^ 120 ∧
      wMag m₀ d t h s ≤ 2 ^ 120) ∧
    lSigL m₀ d t h p ≤ 2 ^ 120 ∧
    hSt m₀ d t h * (mSig m₀ d t h p + eSig m₀ d t h p) ≤ 2 ^ 120 ∧
    aSig m₀ d t h p + lW m₀ d t h p ≤ 2 ^ 120 ∧
    aAcc m₀ d t h p + |xv m₀ d t h p * Dv m₀ d h| ≤ 2 ^ 120)

end Claims.SsdChunkScan.Pf
