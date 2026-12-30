import Proof.Row

/-!
# The grid, the footprints, and what each program leaves

Program `r` of the grid `(R)` handles row `r`: it reads the elements `r·n + j`, `j < n`, of
`partial_max` and `partial_sum` (`Rf`), writes element `r` of `row_max` and of `row_sum` (`Wf`),
and leaves there what `Post` asks for (`Qf`, with the inputs `pmOf`, `psOf` read from the initial
memory).
-/

namespace Claims.SoftmaxCombine

open TVA

/-- `partial_max[r, j]` as read in the initial memory (any value where nothing is read). -/
def pmOf (d : Inst) (init : Mem) (r j : Nat) : F32 :=
  (init.read .f32 (d.partial_max.ptr (partial_maxIdx d r j)).addr).getD default

/-- `partial_sum[r, j]` as read in the initial memory. -/
def psOf (d : Inst) (init : Mem) (r j : Nat) : F32 :=
  (init.read .f32 (d.partial_sum.ptr (partial_sumIdx d r j)).addr).getD default

/-- The elements of row `r` of `partial_max` and `partial_sum` (`r·n + j`, `j < n`). -/
def rowSet (d : Inst) (r : Nat) : Set Nat := {k | ∃ j, j < d.num_splits ∧ k = r * d.num_splits + j}

/-- The read footprint of program `r`. -/
def Rf (d : Inst) (r : Nat) : Set Int := d.partial_max.elems (rowSet d r) ∪ d.partial_sum.elems (rowSet d r)

/-- The write footprint of program `r`: element `r` of `row_max` and of `row_sum`. -/
def Wf (d : Inst) (r : Nat) : Set Int := d.row_max.elems {r} ∪ d.row_sum.elems {r}

/-- What program `r` leaves: the values `Post` asks for in `row_max[r]` and `row_sum[r]`. -/
def Qf (d : Inst) (init : Mem) (r : Nat) (m : Mem) : Prop :=
  ∃ cm cs : F32, m.read .f32 (d.row_max.ptr (r : Int)).addr = some cm ∧
    m.read .f32 (d.row_sum.ptr (r : Int)).addr = some cs ∧
    (MaxOk d (pmOf d init) r →
      (∃ j, j < d.num_splits ∧ FloatV.NaNEq cm (pmOf d init r j)) ∧
      ∀ j, j < d.num_splits → FloatV.le (pmOf d init r j) cm = true) ∧
    (SumOk d (pmOf d init) (psOf d init) r →
      cs.isFinite = true ∧
      |cs.toReal - ref d (pmOf d init) (psOf d init) r| ≤
        tolW d * wt d (pmOf d init) (psOf d init) r + tolS d * sabs d (pmOf d init) (psOf d init) r +
          tol0 d)

/-- The launch has `R` programs. -/
theorem launch_size (d : Inst) : (launch d).size = d.R := by simp [launch]

/-- Program `p`'s `program_id(0)` is `p`. -/
theorem launch_pid0 (d : Inst) {p : Nat} (hp : p < d.R) : ((launch d).ctx p).pid 0 = p := by
  simp only [Launch.ctx, launch, Launch.grid1]
  exact Nat.mod_eq_of_lt hp

/-- The launch is valid. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid :=
  Launch.valid_grid1 hd.grid_x hd.blocks

/-- `(a - 1)·b + (b - 1) + 1 = a·b` for positive `a`, `b`. -/
theorem last_idx {a b : Nat} (ha : 0 < a) (hb : 0 < b) : (a - 1) * b + (b - 1) + 1 = a * b := by
  obtain ⟨a', rfl⟩ : ∃ a', a = a' + 1 := ⟨a - 1, by omega⟩
  obtain ⟨b', rfl⟩ : ∃ b', b = b' + 1 := ⟨b - 1, by omega⟩
  simp only [Nat.add_sub_cancel]
  ring

/-- `partial_max` holds `R·n` elements. -/
theorem Inst.ok.pm_len {d : Inst} (hd : d.ok) : d.R * d.num_splits ≤ d.partial_max.len := by
  rcases Nat.eq_zero_or_pos d.R with h | h
  · simp [h]
  · have hn := hd.n_pos
    have := hd.partial_max_fits (d.R - 1) (d.num_splits - 1) (by omega) (by omega)
    simp only [partial_maxIdx] at this
    have h1 := last_idx h (show 0 < d.num_splits by omega)
    omega

/-- `partial_sum` holds `R·n` elements. -/
theorem Inst.ok.ps_len {d : Inst} (hd : d.ok) : d.R * d.num_splits ≤ d.partial_sum.len := by
  rcases Nat.eq_zero_or_pos d.R with h | h
  · simp [h]
  · have hn := hd.n_pos
    have := hd.partial_sum_fits (d.R - 1) (d.num_splits - 1) (by omega) (by omega)
    simp only [partial_sumIdx] at this
    have h1 := last_idx h (show 0 < d.num_splits by omega)
    omega

/-- Row `r`'s elements are below `R·n`. -/
theorem row_idx_lt {d : Inst} {r j : Nat} (hr : r < d.R) (hj : j < d.num_splits) :
    r * d.num_splits + j < d.R * d.num_splits := by
  have : (r + 1) * d.num_splits ≤ d.R * d.num_splits := Nat.mul_le_mul_right _ hr
  rw [Nat.succ_mul] at this
  omega

/-- Row `r`'s elements lie among the tensor's. -/
theorem rowSet_sub_pm {d : Inst} {r : Nat} (hr : r < d.R) : rowSet d r ⊆ partial_maxElems d := by
  rintro k ⟨j, hj, rfl⟩
  exact ⟨r, j, hr, hj, rfl⟩

theorem rowSet_sub_ps {d : Inst} {r : Nat} (hr : r < d.R) : rowSet d r ⊆ partial_sumElems d := by
  rintro k ⟨j, hj, rfl⟩
  exact ⟨r, j, hr, hj, rfl⟩

/-- Element `r` of the outputs lies among the tensors'. -/
theorem single_sub_max {d : Inst} {r : Nat} (hr : r < d.R) : ({r} : Set Nat) ⊆ row_maxElems d := by
  rintro k rfl; exact ⟨k, hr, rfl⟩

theorem single_sub_sum {d : Inst} {r : Nat} (hr : r < d.R) : ({r} : Set Nat) ⊆ row_sumElems d := by
  rintro k rfl; exact ⟨k, hr, rfl⟩

end Claims.SoftmaxCombine
