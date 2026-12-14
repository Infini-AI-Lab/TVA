import Claim
import TVA.Proof

/-!
# `compute_position_i64`: what the proof uses of the generated claim

The walk reads the initial memory directly (`valOf`: the value an `int32` element holds), so its facts about each
request (`ReqOk`) are stated on memory; `req_ok` derives them from the generated `Pre`. The generated
`Inst.ok` facts are given in the forms the walk uses.
-/

namespace Claims.ComputePosition

open TVA

/-- The value element `i` of an `int32` buffer holds in `m` (`0` when absent). -/
def valOf (m : Mem) (b : Buf .i32) (i : Nat) : Int :=
  match m.read .i32 (b.ptr (i : Int)).addr with
  | some x => x.toInt
  | none => 0

/-- Request `b`'s new tokens, `extend_seq_lens[b]`. -/
def mlen (d : Inst) (m : Mem) (b : Nat) : Int := valOf m d.extend_seq_lens b

/-- Request `b`'s prefix, `extend_prefix_lens[b]` with prefixes, `0` without. -/
def mpre (d : Inst) (m : Mem) (b : Nat) : Int :=
  if d.hasPrefix then valOf m d.extend_prefix_lens b else 0

/-- Request `b`'s first position in the flat output: the sum of the lengths of the requests before it. -/
def mstart (d : Inst) (m : Mem) (b : Nat) : Int := ∑ i ∈ Finset.range b, mlen d m i

/-- Request `b`'s entries are in range: a nonnegative length whose `int32` ceiling does not wrap, with prefixes
a prefix whose `int32` sum with each position does not wrap, and a start below `2^31`. -/
def ReqOk (d : Inst) (m : Mem) (b : Nat) : Prop :=
  0 ≤ mlen d m b ∧ mlen d m b + 511 < 2 ^ 31 ∧ mpre d m b + mlen d m b ≤ 2 ^ 31 ∧ mstart d m b < 2 ^ 31

/-- The elements of `positions` the launch writes: the first `mstart(bs)`. -/
def posOut (d : Inst) (init : Mem) : Set Nat := {j : Nat | (j : Int) < mstart d init d.bs}

/-! ## Reads -/

theorem valOf_of_read {m : Mem} {b : Buf .i32} {i : Nat} {v : I32}
    (h : m.read .i32 (b.ptr (i : Int)).addr = some v) : valOf m b i = v.toInt := by
  simp only [valOf, h]

/-- The value an `int32` element holds in `m` (`default` when the bytes are absent). -/
def pk32 (m : Mem) (b : Buf .i32) (j : Nat) : I32 := (m.read .i32 (b.ptr (j : Int)).addr).getD default

/-- The value an `int64` element holds in `m` (`default` when the bytes are absent). -/
def pk64 (m : Mem) (b : Buf .i64) (j : Nat) : I64 := (m.read .i64 (b.ptr (j : Int)).addr).getD default

theorem read_pk32 {b : Buf .i32} {m : Mem} (hv : b.Valid m) {i : Nat} (hi : i < b.len) :
    m.read .i32 (b.ptr (i : Int)).addr = some (pk32 m b i) := by
  obtain ⟨v, hv'⟩ := b.read_some hv hi
  simp only [pk32, hv', Option.getD_some]

theorem read_pk64 {b : Buf .i64} {m : Mem} (hv : b.Valid m) {i : Nat} (hi : i < b.len) :
    m.read .i64 (b.ptr (i : Int)).addr = some (pk64 m b i) := by
  obtain ⟨v, hv'⟩ := b.read_some hv hi
  simp only [pk64, hv', Option.getD_some]

theorem valOf_pick {b : Buf .i32} {m : Mem} (hv : b.Valid m) {i : Nat} (hi : i < b.len) :
    valOf m b i = (pk32 m b i).toInt := valOf_of_read (read_pk32 hv hi)

/-! ## The generated `Inst.ok` in the forms the walk uses -/

/-- A storage that holds every element `i < n` has at least `n` elements. -/
theorem len_of_fits1 {n len : Nat} (h : ∀ i, i < n → i < len) : n ≤ len := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · exact Nat.zero_le _
  · have := h (n - 1) (by omega); omega

namespace Inst.ok

theorem grid_lt {d : Inst} (hd : d.ok) : d.bs < 2 ^ 31 := hd.grid_x

theorem lens_len {d : Inst} (hd : d.ok) : d.bs ≤ d.extend_seq_lens.len :=
  len_of_fits1 fun i hi => by simpa [extend_seq_lensIdx] using hd.extend_seq_lens_fits i hi

theorem start_len {d : Inst} (hd : d.ok) : d.bs ≤ d.extend_start_loc.len :=
  len_of_fits1 fun i hi => by simpa [extend_start_locIdx] using hd.extend_start_loc_fits i hi

theorem prefix_len {d : Inst} (hd : d.ok) (hP : d.hasPrefix = true) : d.bs ≤ d.extend_prefix_lens.len :=
  len_of_fits1 fun i hi => by simpa [extend_prefix_lensIdx] using hd.extend_prefix_lens_fits hP i hi

theorem total_len {d : Inst} (hd : d.ok) : d.total ≤ d.positions.len :=
  len_of_fits1 fun i hi => by simpa [positionsIdx] using hd.positions_fits i hi

end Inst.ok

theorem seq_mem (d : Inst) {j : Nat} (hj : j < d.bs) : j ∈ extend_seq_lensElems d := ⟨j, hj, rfl⟩
theorem prefix_mem (d : Inst) {j : Nat} (hj : j < d.bs) : j ∈ extend_prefix_lensElems d := ⟨j, hj, rfl⟩
theorem start_mem (d : Inst) {j : Nat} (hj : j < d.bs) : j ∈ extend_start_locElems d := ⟨j, hj, rfl⟩
theorem pos_mem (d : Inst) {j : Nat} (hj : j < d.total) : j ∈ positionsElems d := ⟨j, hj, rfl⟩

/-! ## What the generated `Pre` gives the walk -/

theorem v_pos {d : Inst} {init : Mem} (h : Pre d init) : d.positions.Valid init := h.1
theorem v_st {d : Inst} {init : Mem} (h : Pre d init) : d.extend_start_loc.Valid init := h.2.1
theorem v_pf {d : Inst} {init : Mem} (h : Pre d init) (hP : d.hasPrefix = true) :
    d.extend_prefix_lens.Valid init := h.2.2.1 hP
theorem v_seq {d : Inst} {init : Mem} (h : Pre d init) : d.extend_seq_lens.Valid init := h.2.2.2.1

/-- The initial values the walk reads are the values `Pre` names, and `Assumes` holds of them. -/
theorem pre_vals {d : Inst} {init : Mem} (hpre : Pre d init) :
    ∃ (seqv' prefv' : Nat → I32), Assumes d seqv' prefv' ∧
      (∀ b, b < d.bs → mlen d init b = len d seqv' b) ∧
      (∀ b, b ≤ d.bs → mstart d init b = start d seqv' b) ∧
      (∀ b, b < d.bs → mpre d init b = pre d prefv' b) := by
  obtain ⟨-, -, -, -, seqv', prefv', hr_seq, hr_pf, hA⟩ := hpre
  have e_len : ∀ b, b < d.bs → mlen d init b = len d seqv' b := fun b hb =>
    valOf_of_read (i := b) (hr_seq b hb)
  refine ⟨seqv', prefv', hA, e_len, fun b hb => ?_, fun b hb => ?_⟩
  · simp only [mstart, start]
    exact Finset.sum_congr rfl fun i hi => e_len i (by have := Finset.mem_range.mp hi; omega)
  · simp only [mpre, pre]
    split_ifs with hP
    · exact valOf_of_read (i := b) (hr_pf hP b hb)
    · rfl

/-- Request `b`'s entries are in range. -/
theorem req_ok {d : Inst} {init : Mem} (hpre : Pre d init) (b : Nat) (hb : b < d.bs) : ReqOk d init b := by
  obtain ⟨seqv', prefv', hA, e_len, e_start, e_pre⟩ := pre_vals hpre
  obtain ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩ := hA.req b hb
  have := e_len b hb
  have := e_pre b hb
  have := e_start b (le_of_lt hb)
  refine ⟨?_, ?_, ?_, ?_⟩ <;> push_cast at * <;> omega

/-- The sum of the lengths is within `positions`'s tensor. -/
theorem start_total {d : Inst} {init : Mem} (hpre : Pre d init) : mstart d init d.bs ≤ (d.total : Int) := by
  obtain ⟨seqv', prefv', hA, -, e_start, -⟩ := pre_vals hpre
  rw [e_start d.bs le_rfl]; exact hA.total_ok

end Claims.ComputePosition
