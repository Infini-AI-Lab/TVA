import Claim
import TVA.Proof
import Proof.Compat

/-!
# `compute_position_i64`: shared definitions

The launch, the running sums of the lengths, the footprints of one program of the grid, and the
postcondition of one program.
-/

namespace Claims.ComputePosition

open TVA

/-! ## The launch -/

/-- The grid has one program per request. -/
theorem launch_size (d : Inst) : (launch d).size = d.bs := Launch.size_grid1 _ _ _

/-- Program `i` of the grid has `program_id(0) = i`. -/
theorem launch_pid (d : Inst) (i : Fin (launch d).size) : ((launch d).ctx i).pid 0 = (i : Nat) := by
  have hi : (i : Nat) < d.bs := lt_of_lt_of_eq i.isLt (launch_size d)
  simp [Launch.ctx, launch, Launch.grid1, Nat.mod_eq_of_lt hi]

/-- The launch is valid: fewer than `2^31` programs, block shape `[512]`. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid :=
  Launch.valid_grid1 hd.grid_x hd.blocks

/-! ## The running sums -/

/-- `mstart (b + 1) = mstart b + mlen b`. -/
theorem start_succ (d : Inst) (m : Mem) (b : Nat) :
    mstart d m (b + 1) = mstart d m b + mlen d m b := by
  simp only [mstart, Finset.sum_range_succ]

theorem start_zero (d : Inst) (m : Mem) : mstart d m 0 = 0 := by simp [mstart]

/-- The lengths of the batch are nonnegative, so the running sums grow. -/
theorem start_mono {d : Inst} {init : Mem} (hpre : Pre d init) {a c : Nat} (hac : a ≤ c)
    (hc : c ≤ d.bs) : mstart d init a ≤ mstart d init c := by
  induction c, hac using Nat.le_induction with
  | base => exact le_refl _
  | succ c hac ih =>
    rw [start_succ]
    have h0 := ((req_ok hpre) c (by omega)).1
    have := ih (by omega)
    linarith

theorem start_nonneg {d : Inst} {init : Mem} (hpre : Pre d init) {b : Nat} (hb : b ≤ d.bs) :
    0 ≤ mstart d init b := by
  have := start_mono hpre (Nat.zero_le b) hb
  rwa [start_zero] at this

/-- Request `b`'s positions end before those of any later request mstart. -/
theorem start_succ_le {d : Inst} {init : Mem} (hpre : Pre d init) {b c : Nat} (hbc : b < c)
    (hc : c ≤ d.bs) : mstart d init b + mlen d init b ≤ mstart d init c := by
  rw [← start_succ]
  exact start_mono hpre hbc hc

/-- Every request's positions lie in `positions`. -/
theorem start_len_le {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {b : Nat}
    (hb : b < d.bs) : mstart d init b + mlen d init b ≤ (d.positions.len : Int) :=
  le_trans (start_succ_le hpre hb (le_refl _))
    (le_trans (start_total hpre) (by exact_mod_cast hd.total_len))

/-! ## The footprints -/

/-- The elements of `positions` program `b` writes: its request's positions. -/
def posElems (d : Inst) (init : Mem) (b : Nat) : Set Nat :=
  {j | ∃ p : Nat, (p : Int) < mlen d init b ∧ (j : Int) = mstart d init b + (p : Int)}

/-- The read footprint of program `b`: the lengths `0 … b`, and its `extend_prefix_lens[b]`. -/
def R (d : Inst) (b : Nat) : Set Int :=
  d.extend_seq_lens.elems {i | i ≤ b} ∪
    (if d.hasPrefix = true then d.extend_prefix_lens.elems {b} else ∅)

/-- The write footprint of program `b`: its positions and its mstart. -/
def W (d : Inst) (init : Mem) (b : Nat) : Set Int :=
  d.positions.elems (posElems d init b) ∪ d.extend_start_loc.elems {b}

/-- What program `b`'s positions hold in `m`, for its positions `j < mlen` with `j < n`. -/
def QPos (d : Inst) (init : Mem) (b : Nat) (n : Int) (m : Mem) : Prop :=
  ∀ j : Nat, (j : Int) < mlen d init b → (j : Int) < n → ∃ v : I64,
    m.read .i64 (d.positions.ptr (mstart d init b + (j : Int))).addr = some v ∧
    v.toInt = mpre d init b + (j : Int)

/-- What program `b` leaves: its positions and its mstart. -/
def Q (d : Inst) (init : Mem) (b : Nat) (m : Mem) : Prop :=
  QPos d init b (mlen d init b) m ∧
    ∃ v : I32, m.read .i32 (d.extend_start_loc.ptr (b : Int)).addr = some v ∧
      v.toInt = mstart d init b

/-- The elements of `positions` trip `t` of program `b` writes. -/
def tripElems (d : Inst) (init : Mem) (b t : Nat) : Set Nat :=
  {j | ∃ l : Nat, l < 512 ∧ (t : Int) * 512 + (l : Int) < mlen d init b ∧
    (j : Int) = mstart d init b + ((t : Int) * 512 + (l : Int))}

theorem tripElems_sub (d : Inst) (init : Mem) (b t : Nat) :
    tripElems d init b t ⊆ posElems d init b := by
  rintro j ⟨l, -, hlt, hj⟩
  refine ⟨t * 512 + l, by push_cast; exact hlt, ?_⟩
  push_cast
  exact hj

/-- Program `b`'s positions are below the sum of all lengths, inside `positions`. -/
theorem posElems_lt {d : Inst} {init : Mem} (hpre : Pre d init) {b : Nat} (hb : b < d.bs)
    {j : Nat} (hj : j ∈ posElems d init b) : (j : Int) < mstart d init d.bs := by
  obtain ⟨p, hp, hjp⟩ := hj
  have := start_succ_le hpre hb (le_refl _)
  linarith

/-- Program `b`'s positions lie in the tensor `positions`. -/
theorem posElems_tot {d : Inst} {init : Mem} (hpre : Pre d init) {b : Nat} (hb : b < d.bs) :
    ∀ j ∈ posElems d init b, j < d.total := by
  intro j hj
  have h1 := posElems_lt hpre hb hj
  have h2 := (start_total hpre)
  have : (j : Int) < (d.total : Int) := by linarith
  exact_mod_cast this

theorem posElems_sub {d : Inst} {init : Mem} (hpre : Pre d init) {b : Nat} (hb : b < d.bs) :
    posElems d init b ⊆ positionsElems d := fun j hj => pos_mem d (posElems_tot hpre hb j hj)

/-! ## Pointers and values -/

/-- `b.ptr 0 + k` for an integer scalar `k` of value `x` is `b.ptr x`. -/
theorem ptr_zero_add {dt : DType} {sg : Bool} {w : Nat} (b : Buf dt) (k : IntV sg w) {x : Int}
    (hk : k.toInt = x) : b.ptr 0 + k = b.ptr x := by
  rw [Ptr.add_int, Buf.ptr_offset, hk, zero_add]

end Claims.ComputePosition
