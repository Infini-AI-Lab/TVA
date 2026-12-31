import Claim
import TVA.Proof
import TVA
import Proof.NumFacts
import Proof.NumWide
import Proof.NumMerge

/-!
# The middle of the merge branch

`tl.maximum`, the two subtractions, the two exponentials and their sum, turned into the reference
maximum, weights and sum.
-/

namespace Claims.MergeAttnStates

open TVA

/-! ## The exponential of the subtracted value -/

/-- **The exponential of the subtracted value is accurate**, for finite `x ≤ M`
(`Softmax.exp_sub_lane`, with `d·e^(−d) ≤ 1`). -/
theorem exp_sub_mid {P : Platform} (hE : Device.ExpF32 P)
    (hN : Device.ExpF32NegInf P) {x M u e : F32}
    (hxf : x.isFinite = true) (hMfin : M.isFinite = true)
    (hle : x.toReal ≤ M.toReal)
    (hu : FloatV.NaNEq (FloatV.sub x M) u)
    (he : P.math .exp .binary32 u e) :
    e.isFinite = true ∧
      |e.toReal - Real.exp (x.toReal - M.toReal)| ≤
        (2 : ℝ) ^ (-20 : ℤ) + (2 : ℝ) ^ (-21 : ℤ) ∧
      e.toReal ≤ 1 + (2 : ℝ) ^ (-18 : ℤ) := by
  obtain ⟨hef, herr⟩ := Softmax.exp_sub_lane hE hN hxf hMfin hle hu he
  have hE1 : Real.exp (x.toReal - M.toReal) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
  have hdE : (M.toReal - x.toReal) * Real.exp (x.toReal - M.toReal) ≤ 1 := by
    have h := Softmax.mul_exp_neg_le_one (M.toReal - x.toReal)
    rwa [neg_sub] at h
  have hb : ((2 : ℝ) ^ (-22 : ℤ) * (M.toReal - x.toReal) + 2 ^ (-21 : ℤ)) *
      Real.exp (x.toReal - M.toReal) + 2 ^ (-139 : ℤ) ≤ (2 : ℝ) ^ (-20 : ℤ) + (2 : ℝ) ^ (-21 : ℤ) := by
    have h2 := mul_le_mul_of_nonneg_left hdE (by positivity : (0 : ℝ) ≤ 2 ^ (-22 : ℤ))
    have h3 := mul_le_mul_of_nonneg_left hE1 (by positivity : (0 : ℝ) ≤ 2 ^ (-21 : ℤ))
    have h4 : (2 : ℝ) ^ (-22 : ℤ) * 1 + 2 ^ (-21 : ℤ) * 1 + 2 ^ (-139 : ℤ) ≤
        2 ^ (-20 : ℤ) + 2 ^ (-21 : ℤ) := by norm_num
    linarith
  have herr' := herr.trans hb
  refine ⟨hef, herr', ?_⟩
  have h5 : (1 : ℝ) + ((2 : ℝ) ^ (-20 : ℤ) + 2 ^ (-21 : ℤ)) ≤ 1 + 2 ^ (-18 : ℤ) := by norm_num
  linarith [(abs_le.mp herr').2]

/-- **The weight of one side**: the exponential of the subtracted value, with the `−∞` cases. -/
theorem exp_side_mid {P : Platform} (hE : Device.ExpF32 P)
    (hN : Device.ExpF32NegInf P) {x M u e : F32} {m : ℝ}
    (hxf : x.isFinite = true ∨ x = negInfC) (hMfin : M.isFinite = true)
    (hm : m = M.toReal) (hle : x.toReal ≤ m)
    (hu : FloatV.NaNEq (FloatV.sub x M) u)
    (he : P.math .exp .binary32 u e) :
    e.isFinite = true ∧
      |e.toReal - side x m| ≤ (2 : ℝ) ^ (-20 : ℤ) + (2 : ℝ) ^ (-21 : ℤ) ∧
      e.toReal ≤ 1 + (2 : ℝ) ^ (-18 : ℤ) := by
  rcases eq_or_ne x negInfC with hx | hx
  · subst hx
    rw [negInfC_eq_negInf] at hu
    obtain ⟨hef, he0⟩ := Softmax.exp_sub_negInf hN hMfin hu he
    refine ⟨hef, ?_, ?_⟩
    · rw [he0, side_negInf m, sub_zero, abs_zero]; positivity
    · rw [he0]; positivity
  · have hxf' : x.isFinite = true := by rcases hxf with h | h; exact h; exact absurd h hx
    have hle' : x.toReal ≤ M.toReal := by rw [← hm]; exact hle
    obtain ⟨h1, h2, h3⟩ := exp_sub_mid hE hN hxf' hMfin hle' hu he
    have hside : side x m = Real.exp (x.toReal - M.toReal) := by
      rw [side_of_ne hx, hm]
    exact ⟨h1, by rw [hside]; exact h2, h3⟩

/-- The reference weight is nonnegative. -/
theorem side_nonneg_aux (x : F32) (m : ℝ) : 0 ≤ side x m := by
  unfold side
  split_ifs with h
  · norm_num
  · exact (Real.exp_pos _).le

/-- The reference sum is at least one. -/
theorem one_le_refSum_aux {p s : F32} (hne : ¬ (p = negInfC ∧ s = negInfC)) :
    1 ≤ refSumM p s := by
  have hpn : 0 ≤ side p (refMaxM p s) := side_nonneg_aux p _
  have hsn : 0 ≤ side s (refMaxM p s) := side_nonneg_aux s _
  rcases eq_or_ne p negInfC with hp | hp
  · have hs : s ≠ negInfC := fun h => hne ⟨hp, h⟩
    have hm : refMaxM p s = s.toReal := by rw [hp]; exact refMax_negInf_left s
    have hside : side s (refMaxM p s) = 1 := by
      rw [side_of_ne hs, hm]; simp
    have hzero : side p (refMaxM p s) = 0 := by rw [hp]; exact side_negInf _
    unfold refSumM
    rw [hzero, hside]
    norm_num
  · rcases eq_or_ne s negInfC with hs | hs
    · have hm : refMaxM p s = p.toReal := by
        simp [refMaxM, hp, hs]
      have hside : side p (refMaxM p s) = 1 := by
        rw [side_of_ne hp, hm]; simp
      have hzero : side s (refMaxM p s) = 0 := by rw [hs]; exact side_negInf _
      unfold refSumM
      rw [hzero, hside]
      norm_num
    · have hm : refMaxM p s = max p.toReal s.toReal := refMax_eq_max hp hs
      rcases le_total p.toReal s.toReal with h | h
      · have hside : side s (refMaxM p s) = 1 := by
          rw [side_of_ne hs, hm, max_eq_right h]; simp
        unfold refSumM
        rw [hside]
        linarith
      · have hside : side p (refMaxM p s) = 1 := by
          rw [side_of_ne hp, hm, max_eq_left h]; simp
        unfold refSumM
        rw [hside]
        linarith

/-- **The lse of the merge branch.** -/
theorem merge_lse_mid {P : Platform} (hE : Device.ExpF32 P)
    (hN : Device.ExpF32NegInf P) {p s M u v pe se o : F32}
    (hp : p.isNaN = false) (hs : s.isNaN = false)
    (hpf : p.isFinite = true ∨ p = negInfC) (hsf : s.isFinite = true ∨ s = negInfC)
    (hne : ¬ (p = negInfC ∧ s = negInfC))
    (hM : FloatV.MaxRel true p s M)
    (hu : FloatV.NaNEq (FloatV.sub p M) u)
    (hv : FloatV.NaNEq (FloatV.sub s M) v)
    (he1 : P.math .exp .binary32 u pe)
    (he2 : P.math .exp .binary32 v se)
    (ho : FloatV.NaNEq (FloatV.add pe se) o) :
    LseMid p s M u v pe se o := by
  have hMn : M.isNaN = false :=
    FloatV.isNaN_of_mem hp hs (FloatV.MaxRel.mem hM hp hs)
  have hMfin : M.isFinite = true := by
    rcases eq_or_ne p negInfC with hpe | hpe
    · have hse : s ≠ negInfC := fun h => hne ⟨hpe, h⟩
      have hMeq : M = s := FloatV.MaxRel.negInf_left Format.binary32_regular Format.binary32_ieee
        (by rw [← negInfC_eq_negInf]; exact hpe ▸ hM) hs
      rw [hMeq]
      rcases hsf with hf | hf
      · exact hf
      · exact absurd hf hse
    · rcases eq_or_ne s negInfC with hse | hse
      · have hMeq : M = p := FloatV.MaxRel.negInf_right Format.binary32_regular Format.binary32_ieee
          (by rw [← negInfC_eq_negInf]; exact hse ▸ hM) hp
        rw [hMeq]
        rcases hpf with hf | hf
        · exact hf
        · exact absurd hf hpe
      · rcases hM with h | ⟨-, -, hmem⟩
        · simp only [ite_true] at h
          have hmem2 : FloatV.max p s = p ∨ FloatV.max p s = s := FloatV.max_mem hp hs
          have hnan : (FloatV.max p s).isNaN = false := FloatV.isNaN_of_mem hp hs hmem2
          have hMeq : M = FloatV.max p s := h.eq hnan
          rw [hMeq]
          rcases hmem2 with h' | h'
          · rw [h']
            rcases hpf with hf | hf
            · exact hf
            · exact absurd hf hpe
          · rw [h']
            rcases hsf with hf | hf
            · exact hf
            · exact absurd hf hse
        · rcases hmem with h' | h'
          · rw [h']
            rcases hpf with hf | hf
            · exact hf
            · exact absurd hf hpe
          · rw [h']
            rcases hsf with hf | hf
            · exact hf
            · exact absurd hf hse
  have hMval : M.toReal = refMaxM p s :=
    maxRel_toReal_refMax hM hp hs hpf hsf hne
  have hinf_le : ∀ {x : F32}, x.isNaN = false → (negInfC : F32).toReal ≤ x.toReal := by
    intro x hx
    have h2 := FloatV.negInf_toRat_le (f := Format.binary32) Format.binary32_regular
      (by decide) hx
    have h3 : ((FloatV.negInf.toRat : ℚ) : ℝ) ≤ ((x.toRat : ℚ) : ℝ) := Rat.cast_le.mpr h2.1
    simpa [FloatV.toReal, negInfC_eq_negInf] using h3
  have hple : p.toReal ≤ refMaxM p s := by
    rcases eq_or_ne p negInfC with hpe | hpe
    · rw [hpe, refMax_negInf_left]
      exact hinf_le hs
    · rcases eq_or_ne s negInfC with hse | hse
      · rw [hse, refMax_negInf_right hpe]
      · rw [refMax_eq_max hpe hse]
        exact le_max_left _ _
  have hsle : s.toReal ≤ refMaxM p s := by
    rcases eq_or_ne p negInfC with hpe | hpe
    · rw [hpe, refMax_negInf_left]
    · rcases eq_or_ne s negInfC with hse | hse
      · rw [hse, refMax_negInf_right hpe]
        exact hinf_le hp
      · rw [refMax_eq_max hpe hse]
        exact le_max_right _ _
  obtain ⟨hpefin, hpe, hpe18⟩ :=
    exp_side_mid hE hN hpf hMfin hMval.symm hple hu he1
  obtain ⟨hsefin, hse, hse18⟩ :=
    exp_side_mid hE hN hsf hMfin hMval.symm hsle hv he2
  have hpen : |pe.toReal| ≤ 1 + (2 : ℝ) ^ (-18 : ℤ) := by
    rw [abs_le]
    have hE20 : (2 : ℝ) ^ (-20 : ℤ) + (2 : ℝ) ^ (-21 : ℤ) ≤ 1 + (2 : ℝ) ^ (-18 : ℤ) := by
      norm_num
    exact ⟨by linarith [side_nonneg_aux p (refMaxM p s), (abs_le.mp hpe).1, hE20], hpe18⟩
  have hsen : |se.toReal| ≤ 1 + (2 : ℝ) ^ (-18 : ℤ) := by
    rw [abs_le]
    have hE20 : (2 : ℝ) ^ (-20 : ℤ) + (2 : ℝ) ^ (-21 : ℤ) ≤ 1 + (2 : ℝ) ^ (-18 : ℤ) := by
      norm_num
    exact ⟨by linarith [side_nonneg_aux s (refMaxM p s), (abs_le.mp hse).1, hE20], hse18⟩
  have hsum3R : |pe.toReal + se.toReal| ≤ 3 := by
    have h1 := abs_add_le pe.toReal se.toReal
    have h2 : (1 + (2 : ℝ) ^ (-18 : ℤ)) + (1 + (2 : ℝ) ^ (-18 : ℤ)) ≤ 3 := by norm_num
    linarith [h1, hpen, hsen, h2]
  obtain ⟨hOfin, hOerr0⟩ := FloatV.NaNEq.add_err_f32 ho hpefin hsefin
    (hsum3R.trans (by norm_num))
  have hOerr : |o.toReal - (pe.toReal + se.toReal)| ≤
      (2 : ℝ) ^ (-22 : ℤ) + (2 : ℝ) ^ (-150 : ℤ) := by
    have h2 := mul_le_mul_of_nonneg_left hsum3R (by positivity : (0 : ℝ) ≤ 2 ^ (-24 : ℤ))
    have h3 : (2 : ℝ) ^ (-24 : ℤ) * 3 ≤ (2 : ℝ) ^ (-22 : ℤ) := by norm_num
    linarith
  have hside_abs : |(pe.toReal + se.toReal) - refSumM p s| ≤
      (2 : ℝ) ^ (-20 : ℤ) + (2 : ℝ) ^ (-21 : ℤ) +
        ((2 : ℝ) ^ (-20 : ℤ) + (2 : ℝ) ^ (-21 : ℤ)) := by
    have he : (pe.toReal + se.toReal) - refSumM p s =
        (pe.toReal - side p (refMaxM p s)) + (se.toReal - side s (refMaxM p s)) := by
      unfold refSumM
      ring
    have htri := abs_add_le (pe.toReal - side p (refMaxM p s))
      (se.toReal - side s (refMaxM p s))
    rw [he]
    linarith [htri, hpe, hse]
  have hpo : |o.toReal - refSumM p s| ≤ (2 : ℝ) ^ (-18 : ℤ) := by
    have he : o.toReal - refSumM p s = (o.toReal - (pe.toReal + se.toReal)) +
        ((pe.toReal + se.toReal) - refSumM p s) := by ring
    have htri := abs_add_le (o.toReal - (pe.toReal + se.toReal))
      ((pe.toReal + se.toReal) - refSumM p s)
    have hnum : ((2 : ℝ) ^ (-22 : ℤ) + (2 : ℝ) ^ (-150 : ℤ)) +
        ((2 : ℝ) ^ (-20 : ℤ) + (2 : ℝ) ^ (-21 : ℤ) +
          ((2 : ℝ) ^ (-20 : ℤ) + (2 : ℝ) ^ (-21 : ℤ))) ≤ (2 : ℝ) ^ (-18 : ℤ) := by norm_num
    rw [he]
    linarith [htri, hOerr, hside_abs, hnum]
  have ho0 : 1 - (2 : ℝ) ^ (-18 : ℤ) ≤ o.toReal := by
    have h1 := (abs_le.mp hside_abs).1
    have h2 := (abs_le.mp hOerr).1
    have h3 := one_le_refSum_aux hne
    have hnum : ((2 : ℝ) ^ (-22 : ℤ) + (2 : ℝ) ^ (-150 : ℤ)) +
        ((2 : ℝ) ^ (-20 : ℤ) + (2 : ℝ) ^ (-21 : ℤ) +
          ((2 : ℝ) ^ (-20 : ℤ) + (2 : ℝ) ^ (-21 : ℤ))) ≤ (2 : ℝ) ^ (-18 : ℤ) := by norm_num
    linarith
  have ho1 : o.toReal ≤ 2 + (2 : ℝ) ^ (-16 : ℤ) := by
    have h2 := (abs_le.mp hOerr).2
    have h4 : pe.toReal + se.toReal ≤ 2 + (2 : ℝ) ^ (-17 : ℤ) := by
      have h5 : (1 + (2 : ℝ) ^ (-18 : ℤ)) + (1 + (2 : ℝ) ^ (-18 : ℤ)) ≤
          2 + (2 : ℝ) ^ (-17 : ℤ) := by norm_num
      linarith [hpen, hsen, h5]
    have hnum : ((2 : ℝ) ^ (-22 : ℤ) + (2 : ℝ) ^ (-150 : ℤ)) +
        (2 : ℝ) ^ (-17 : ℤ) ≤ (2 : ℝ) ^ (-16 : ℤ) := by norm_num
    linarith
  have hpe1' : pe.toReal ≤ 1 + (2 : ℝ) ^ (-16 : ℤ) := by
    have h5 : (1 : ℝ) + (2 : ℝ) ^ (-18 : ℤ) ≤ 1 + (2 : ℝ) ^ (-16 : ℤ) := by norm_num
    linarith [hpe18, h5]
  have hse1' : se.toReal ≤ 1 + (2 : ℝ) ^ (-16 : ℤ) := by
    have h5 : (1 : ℝ) + (2 : ℝ) ^ (-18 : ℤ) ≤ 1 + (2 : ℝ) ^ (-16 : ℤ) := by norm_num
    linarith [hse18, h5]
  exact ⟨hMn, Or.inl hMfin, hMfin, hMval, hpefin, hpe1', hsefin, hse1', hpe, hse,
    ho0, ho1, hOfin, hpo⟩

end Claims.MergeAttnStates
