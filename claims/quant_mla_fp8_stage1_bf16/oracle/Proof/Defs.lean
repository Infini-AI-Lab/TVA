import Claim
import TVA.Proof

/-!
# The grid, the footprints, the shared cell, and what each program logs

Program `p` of the grid `(S, H)` handles token `ps p = p % S` and head `ph p = p / S % H`. It reads
the `D` elements of its row of `x` (`Rf`), writes nothing privately, and updates the one shared cell,
`x_s[0]` (`cell`), with one `tl.atomic_max`. Its post-condition (`Qp`) says that its log is that one
step, paired with the quotient `v` it brings (`MaxStep`: the cell's new value is what
`tl.fBound` allows for `v`), and that `v` is a finite `float32` within `2^-22·e + 2^-148` of the
row's exact quotient `e = max(rowMax, eps) / fp8_max` (`Good`).
-/

namespace Claims.QuantMlaFp8Stage1

open TVA

/-! ## The grid -/

/-- The launch has `S · H` programs. -/
theorem launch_size (d : Inst) : (launch d).size = d.S * d.H := by
  simp [Launch.size, launch]

/-- The token of program `p`. -/
def ps (d : Inst) (p : Nat) : Nat := p % d.S

/-- The head of program `p`. -/
def ph (d : Inst) (p : Nat) : Nat := p / d.S % d.H

theorem launch_pid0 (d : Inst) (p : Nat) : ((launch d).ctx p).pid 0 = ps d p := by
  simp [Launch.ctx, launch, ps]

theorem launch_pid1 (d : Inst) (p : Nat) : ((launch d).ctx p).pid 1 = ph d p := by
  simp [Launch.ctx, launch, ph]

theorem ps_lt {d : Inst} {p : Nat} (hp : p < d.S * d.H) : ps d p < d.S := by
  have hS : 0 < d.S := by
    rcases Nat.eq_zero_or_pos d.S with h | h
    · rw [h, Nat.zero_mul] at hp; omega
    · exact h
  exact Nat.mod_lt _ hS

theorem ph_lt {d : Inst} {p : Nat} (hp : p < d.S * d.H) : ph d p < d.H := by
  have hH : 0 < d.H := by
    rcases Nat.eq_zero_or_pos d.H with h | h
    · rw [h, Nat.mul_zero] at hp; omega
    · exact h
  exact Nat.mod_lt _ hH

/-- The program of token `s`, head `h` is `s + S·h`. -/
theorem pid_of {d : Inst} {s h : Nat} (hs : s < d.S) (hh : h < d.H) :
    s + d.S * h < d.S * d.H ∧ ps d (s + d.S * h) = s ∧ ph d (s + d.S * h) = h := by
  have hS : 0 < d.S := by omega
  refine ⟨?_, ?_, ?_⟩
  · have : d.S * h + d.S ≤ d.S * d.H := by
      rw [← Nat.mul_succ]; exact Nat.mul_le_mul_left _ hh
    omega
  · simp only [ps]; rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hs]
  · simp only [ph]
    rw [show (s + d.S * h) / d.S = h by
      rw [Nat.add_mul_div_left _ _ hS, Nat.div_eq_of_lt hs, Nat.zero_add]]
    exact Nat.mod_eq_of_lt hh

/-- `BLOCK` is a power of two, at most `2^20`. -/
theorem block_ok {d : Inst} (hd : d.ok) : (∃ e, d.BLOCK = 2 ^ e) ∧ d.BLOCK ≤ 2 ^ 20 := by
  have h := hd.blocks [d.BLOCK] (by simp [blockShapes])
  exact ⟨h.1 d.BLOCK (by simp), by simpa using h.2⟩

theorem block_pos {d : Inst} (hd : d.ok) : 0 < d.BLOCK := by
  obtain ⟨⟨e, he⟩, -⟩ := block_ok hd
  rw [he]; exact Nat.two_pow_pos e

/-- The launch is valid. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid := by
  refine ⟨by simpa [launch] using hd.grid_x, by simpa [launch] using hd.grid_y, by simp [launch],
    by rw [launch_size]; simpa using hd.grid_size, rfl, rfl, rfl, ?_⟩
  exact hd.blocks

/-! ## Footprints and the shared cell -/

/-- The elements of `x` that the row of token `s`, head `h` holds. -/
def rowElems (d : Inst) (h s : Nat) : Set Nat := {k | ∃ j, j < d.D ∧ k = xIdx d h s j}

/-- The read footprint of the row of token `s`, head `h`. -/
def Rf (d : Inst) (h s : Nat) : Set Int := d.x.elems (rowElems d h s)

/-- The shared cell: `x_s[0]`. -/
def cell (d : Inst) : Set (DType × Int) := {(DType.f32, (d.xs.ptr 0).addr)}

/-- The cell's bytes are the bytes of the tensor `xs`. -/
theorem cellBytes_cell (d : Inst) : cellBytes (cell d) = d.xs.elems (xsElems d) := by
  ext y
  constructor
  · rintro ⟨c, hc, hy⟩
    rw [cell, Set.mem_singleton_iff] at hc
    subst hc
    exact ⟨0, ⟨0, Nat.zero_lt_one, rfl⟩, by simpa using hy⟩
  · rintro ⟨j, ⟨i0, hi0, hj⟩, hy⟩
    have : j = 0 := by simp only [xsIdx] at hj; omega
    subst this
    exact ⟨_, rfl, by simpa using hy⟩

/-- The rows read lie among the elements of the tensor `x`. -/
theorem rowElems_sub {d : Inst} {h s : Nat} (hh : h < d.H) (hs : s < d.S) :
    rowElems d h s ⊆ xElems d := by
  rintro k ⟨j, hj, rfl⟩
  exact ⟨h, s, j, hh, hs, hj, rfl⟩

/-! ## What a program brings -/

/-- A row's largest absolute value, exact (the spec's inner `max`). -/
noncomputable def rowMax (d : Inst) (x : Nat → Nat → Nat → BF16) (h s : Nat) : ℝ :=
  ⨆ j_ : Fin d.D, |(x h s j_.val).toReal|

/-- `eps` as the kernel receives it. -/
noncomputable def epsR (d : Inst) : ℝ := (FloatV.hostF32 d.eps).toReal

/-- `fp8_max` as the kernel receives it. -/
noncomputable def fmaxR (d : Inst) : ℝ := (FloatV.hostF32 d.fmax).toReal

/-- A row's exact quotient. -/
noncomputable def rowQ (d : Inst) (x : Nat → Nat → Nat → BF16) (h s : Nat) : ℝ :=
  max (rowMax d x h s) (epsR d) / fmaxR d

/-- What one atomic step does to the cell at `a`, with the operand it carries: with `some v`, the
new value is one `tl.fBound` allows for `v`; with `none`, it leaves the cell alone. -/
def MaxStep (a : Int) : AtomicStep → Option F32 → Prop
  | s, none => MapsCell DType.f32 a id s
  | s, some v => StepRel DType.f32 a (fun o n => tl.fBound true o v n) s

/-- A program's quotient: finite and within the division's bound of its row's exact quotient. -/
def Good (d : Inst) (x : Nat → Nat → Nat → BF16) (h s : Nat) (v : F32) : Prop :=
  v.isFinite = true ∧
    |v.toReal - rowQ d x h s| ≤ (2 : ℝ) ^ (-22 : ℤ) * rowQ d x h s + (2 : ℝ) ^ (-148 : ℤ)

/-- **What program `(h, s)` leaves**: its log is paired with one good quotient. -/
def Qp (d : Inst) (x : Nat → Nat → Nat → BF16) (h s : Nat) (log : List AtomicStep) : Prop :=
  ∃ v : F32, Good d x h s v ∧ Paired (MaxStep (d.xs.ptr 0).addr) log {v}

theorem Qp_perm (d : Inst) (x : Nat → Nat → Nat → BF16) (h s : Nat) :
    PermInv (fun (_ : Unit) (log : List AtomicStep) (_ : Mem) => Qp d x h s log) := by
  intro _ l l' _ hp ⟨v, hv, hpair⟩
  exact ⟨v, hv, hpair.perm hp⟩

end Claims.QuantMlaFp8Stage1
