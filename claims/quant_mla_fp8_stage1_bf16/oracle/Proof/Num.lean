import Proof.Defs

/-!
# The numerics of one program

The row's values widen exactly to `float32` and their `tl.abs` is exact (the kit's
`FloatV.NaNEq.widen_bf16_f32`, `FloatV.NaNEq.abs_exact`), the
`tl.max` reduction along any tree gives the row's largest `|x|` exactly (`maxAll_row`), the
`tl.maximum` with `eps` the larger of the two, and the platform's division by `fp8_max`
(`div.full.f32`, `Device.DivFull`) a finite quotient within `2^-22·q + 2^-148` of the exact
quotient `q` (`div_q`).
-/

namespace Claims.QuantMlaFp8Stage1

open TVA

/-- **The row's `tl.max`.** The lanes below `D` hold `|y l|`, the others `0` (all finite); any
tree's maximum is finite and is the largest `|y j|`, `j < D` (`0` for `D = 0`). -/
theorem maxAll_row {B D : Nat} (hDB : D ≤ B) {a : Tensor [B] F32} {y : Nat → ℝ}
    (ha_in : ∀ (l : Nat) (hl : l < B), l < D →
      (a.get1 ⟨l, hl⟩).isFinite = true ∧ (a.get1 ⟨l, hl⟩).toReal = |y l|)
    (ha_out : ∀ (l : Nat) (hl : l < B), ¬ l < D →
      (a.get1 ⟨l, hl⟩).isFinite = true ∧ (a.get1 ⟨l, hl⟩).toReal = 0)
    {r : F32} (hr : ∃ t : Tree, t.Covers B ∧
      t.Eval (FloatV.MaxRel true) (fun j => if h : j < B then a.get1 ⟨j, h⟩ else default) r) :
    r.isFinite = true ∧ r.toReal = ⨆ j : Fin D, |y j.val| := by
  obtain ⟨t, hcov, hev⟩ := hr
  have hmem : ∀ i, i ∈ t.leaves ↔ i < B := fun i => by
    rw [hcov.mem_iff, List.mem_range]
  set v := (fun j => if h : j < B then a.get1 ⟨j, h⟩ else default : Nat → F32) with hv
  have hvfin : ∀ i, i < B → (v i).isFinite = true ∧ 0 ≤ (v i).toReal := by
    intro i hi
    simp only [hv, dite_eq_left hi]
    by_cases hiD : i < D
    · obtain ⟨h1, h2⟩ := ha_in i hi hiD
      exact ⟨h1, by rw [h2]; exact abs_nonneg _⟩
    · obtain ⟨h1, h2⟩ := ha_out i hi hiD
      exact ⟨h1, by rw [h2]⟩
  have hvin : ∀ i, i < D → (v i).toReal = |y i| := by
    intro i hi
    simp only [hv, dite_eq_left (lt_of_lt_of_le hi hDB)]
    exact (ha_in i _ hi).2
  obtain ⟨⟨i, hi, hri⟩, hle⟩ := Tree.eval_maxRel_toReal hev
    (fun i hi => Format.not_isNaN_of_isFinite (hvfin i ((hmem i).mp hi)).1)
  have hiB := (hmem i).mp hi
  refine ⟨hri ▸ (hvfin i hiB).1, le_antisymm ?_ ?_⟩
  · rw [hri]
    by_cases hiD : i < D
    · rw [hvin i hiD]
      exact le_ciSup (f := fun j : Fin D => |y j.val|) (Set.finite_range _).bddAbove ⟨i, hiD⟩
    · have h0 : (v i).toReal = 0 := by
        simp only [hv, dite_eq_left hiB]
        exact (ha_out i hiB hiD).2
      rw [h0]
      exact Real.iSup_nonneg fun j => abs_nonneg _
  · refine Real.iSup_le (fun j => ?_) (hri ▸ (hvfin i hiB).2)
    rw [← hvin j.val j.isLt]
    exact hle j.val ((hmem j.val).mpr (lt_of_lt_of_le j.isLt hDB))

/-- **The division by `fp8_max`** (`div.full.f32`): a finite nonnegative dividend by a divisor at
least `4` gives a finite quotient within `2^-22·q + 2^-148` of the exact `q`. -/
theorem div_q {P : Platform} (hP : Device P) {a b q : F32} (ha : a.isFinite = true)
    (hb : b.isFinite = true) (hb4 : 4 ≤ b.toReal) (ha0 : 0 ≤ a.toReal)
    (hdiv : P.div Format.binary32 a b q) :
    q.isFinite = true ∧ |q.toReal - a.toReal / b.toReal| ≤
      (2 : ℝ) ^ (-22 : ℤ) * (a.toReal / b.toReal) + (2 : ℝ) ^ (-148 : ℤ) := by
  have hbR : (4 : ℝ) ≤ (b.toRat : ℝ) := hb4
  have haR : (0 : ℝ) ≤ (a.toRat : ℝ) := ha0
  have hb4q : (4 : ℚ) ≤ b.toRat := by exact_mod_cast hbR
  have ha0q : (0 : ℚ) ≤ a.toRat := by exact_mod_cast haR
  have hamax : |a.toReal| ≤ ((Format.binary32.maxVal : ℚ) : ℝ) :=
    FloatV.abs_toReal_le_maxVal Format.binary32_regular ha
  have hlt : ((Format.binary32.maxVal : ℚ) : ℝ) < 2 ^ 128 := by exact_mod_cast Format.binary32_maxVal_lt
  have haq : a.toRat < 2 ^ 128 := by
    have : (a.toRat : ℝ) < 2 ^ 128 := by
      have h1 : (a.toRat : ℝ) = a.toReal := rfl
      rw [h1]; exact lt_of_le_of_lt (le_trans (le_abs_self _) hamax) hlt
    exact_mod_cast this
  have hbne : b.toRat ≠ 0 := by intro h; rw [h] at hb4q; norm_num at hb4q
  have hq : |a.toRat / b.toRat| ≤ 2 ^ 126 := by
    have hbpos : (0 : ℚ) < b.toRat := by linarith
    rw [abs_of_nonneg (div_nonneg ha0q hbpos.le), div_le_iff₀ hbpos]
    nlinarith
  obtain ⟨hfin, herr⟩ := hP.divFull a b q hdiv ha hb hbne hq
  refine ⟨hfin, ?_⟩
  have hbpos : (0 : ℚ) < b.toRat := by linarith
  rw [abs_of_nonneg (div_nonneg ha0q hbpos.le)] at herr
  have herrR : ((|q.toRat - a.toRat / b.toRat| : ℚ) : ℝ) ≤
      (((2 : ℚ) ^ (-22 : ℤ) * (a.toRat / b.toRat) + (2 : ℚ) ^ (-148 : ℤ) : ℚ) : ℝ) := by
    exact_mod_cast herr
  push_cast at herrR
  exact herrR

end Claims.QuantMlaFp8Stage1
