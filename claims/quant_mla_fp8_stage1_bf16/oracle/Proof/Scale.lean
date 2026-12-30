import Proof.Defs

/-!
# The rows' quotients and the claim's `ref`

`ref = max(amax, eps) / fp8_max` is at least every row's quotient (`rowQ_le_ref`) and, with at least
one row, equal to one of them (`exists_rowQ_eq_ref`): `amax` is the largest of the rows' maxima.
`scale_bound` turns "at least the initial value and the best row's quotient, and equal to the
initial value or to some row's quotient" into the claim's bound.
-/

namespace Claims.QuantMlaFp8Stage1

open TVA

/-- `amax` is the largest of the rows' maxima. -/
theorem amax_eq (d : Inst) (x : Nat → Nat → Nat → BF16) :
    amax d x = ⨆ h_ : Fin d.H, ⨆ s_ : Fin d.S, rowMax d x h_.val s_.val := rfl

theorem rowMax_le_amax (d : Inst) (x : Nat → Nat → Nat → BF16) {h s : Nat} (hh : h < d.H)
    (hs : s < d.S) : rowMax d x h s ≤ amax d x := by
  rw [amax_eq]
  have h1 : rowMax d x h s ≤ ⨆ s_ : Fin d.S, rowMax d x h s_.val :=
    le_ciSup (f := fun s_ : Fin d.S => rowMax d x h s_.val) (Set.finite_range _).bddAbove ⟨s, hs⟩
  exact le_trans h1 (le_ciSup (f := fun h_ : Fin d.H => ⨆ s_ : Fin d.S, rowMax d x h_.val s_.val)
    (Set.finite_range _).bddAbove ⟨h, hh⟩)

theorem exists_rowMax_eq (d : Inst) (x : Nat → Nat → Nat → BF16) (hH : 0 < d.H) (hS : 0 < d.S) :
    ∃ h s, h < d.H ∧ s < d.S ∧ rowMax d x h s = amax d x := by
  have : Nonempty (Fin d.H) := ⟨⟨0, hH⟩⟩
  have : Nonempty (Fin d.S) := ⟨⟨0, hS⟩⟩
  obtain ⟨h, hh⟩ := exists_eq_ciSup_of_finite
    (f := fun h_ : Fin d.H => ⨆ s_ : Fin d.S, rowMax d x h_.val s_.val)
  obtain ⟨s, hs⟩ := exists_eq_ciSup_of_finite (f := fun s_ : Fin d.S => rowMax d x h.val s_.val)
  exact ⟨h.val, s.val, h.isLt, s.isLt, by rw [amax_eq, ← hh]; exact hs⟩

/-- `fp8_max` as the kernel receives it is positive. -/
theorem fmaxR_pos {d : Inst} (hd : d.ok) : 0 < fmaxR d := by
  have := hd.fmax_range.2
  unfold fmaxR; linarith

theorem ref_eq (d : Inst) (x : Nat → Nat → Nat → BF16) :
    ref d x = max (amax d x) (epsR d) / fmaxR d := rfl

theorem rowQ_le_ref {d : Inst} (hd : d.ok) (x : Nat → Nat → Nat → BF16) {h s : Nat} (hh : h < d.H)
    (hs : s < d.S) : rowQ d x h s ≤ ref d x := by
  unfold rowQ
  rw [ref_eq]
  exact div_le_div_of_nonneg_right (max_le_max (rowMax_le_amax d x hh hs) le_rfl)
    (fmaxR_pos hd).le

theorem exists_rowQ_eq_ref {d : Inst} (x : Nat → Nat → Nat → BF16) (hH : 0 < d.H) (hS : 0 < d.S) :
    ∃ h s, h < d.H ∧ s < d.S ∧ rowQ d x h s = ref d x := by
  obtain ⟨h, s, hh, hs, he⟩ := exists_rowMax_eq d x hH hS
  exact ⟨h, s, hh, hs, by unfold rowQ; rw [ref_eq, he]⟩

theorem rowQ_nonneg {d : Inst} (hd : d.ok) (x : Nat → Nat → Nat → BF16) (h s : Nat) :
    0 ≤ rowQ d x h s := by
  unfold rowQ
  have he : 0 < epsR d := hd.eps_pos.2
  exact div_nonneg (le_trans he.le (le_max_right _ _)) (fmaxR_pos hd).le

/-- **The claim's bound** from the cell's facts: `y ≥ x0`, `y ≥ R - t`, and `y = x0` or
`y ≤ R + t`. -/
theorem scale_bound {y x0 R t : ℝ} (h1 : x0 ≤ y) (h2 : R - t ≤ y) (h3 : y = x0 ∨ y ≤ R + t)
    (ht : 0 ≤ t) : |y - max x0 R| ≤ t := by
  rw [abs_le]
  constructor
  · rcases le_total x0 R with h | h
    · rw [max_eq_right h]; linarith
    · rw [max_eq_left h]; linarith
  · rcases h3 with h | h
    · rw [h]; linarith [le_max_left x0 R]
    · linarith [le_max_right x0 R]

end Claims.QuantMlaFp8Stage1
