import Proof.RowNmax

/-!
# The exponentials of a row's trip

`re_scale = tl.exp (e_max − n_e_max)` and `p = tl.exp (qk − n_e_max)`.
-/

namespace Claims.ExtendAttn

open TVA

noncomputable section

/-- **`tl.exp (a − b)`** for finite `a ≤ b` (`Softmax.exp_sub_lane`): finite and of magnitude at
most `1 + 2^-20`. -/
theorem exp_sub_le {P : Platform} (hP : Device P) {a b d r : F32} (ha : a.isFinite = true)
    (hb : b.isFinite = true) (hab : a.toReal ≤ b.toReal) (hd : FloatV.NaNEq (FloatV.sub a b) d) (hr : P.math .exp .binary32 d r) :
    r.isFinite = true ∧ |r.toReal| ≤ 1 + 1 / 2 ^ 20 := by
  obtain ⟨hf, he⟩ := Softmax.exp_sub_lane hP.expF32 hP.expF32NegInf ha hb hab hd hr
  refine ⟨hf, ?_⟩
  set E := Real.exp (a.toReal - b.toReal)
  have h1 : (b.toReal - a.toReal) * E ≤ 1 := by
    simpa [E, neg_sub] using Softmax.mul_exp_neg_le_one (b.toReal - a.toReal)
  have h2 : E ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
  have h3 := abs_sub_abs_le_abs_sub r.toReal E
  rw [abs_of_pos (show 0 < E from Real.exp_pos _)] at h3
  rw [show ((2 : ℝ) ^ (-22 : ℤ) * (b.toReal - a.toReal) + 2 ^ (-21 : ℤ)) * E =
    2 ^ (-22 : ℤ) * ((b.toReal - a.toReal) * E) + 2 ^ (-21 : ℤ) * E by ring] at he
  have h4 : (2 : ℝ) ^ (-22 : ℤ) * ((b.toReal - a.toReal) * E) ≤ 2 ^ (-22 : ℤ) := by
    simpa using mul_le_mul_of_nonneg_left h1 (by positivity : (0 : ℝ) ≤ 2 ^ (-22 : ℤ))
  have h5 : (2 : ℝ) ^ (-21 : ℤ) * E ≤ 2 ^ (-21 : ℤ) := by
    simpa using mul_le_mul_of_nonneg_left h2 (by positivity : (0 : ℝ) ≤ 2 ^ (-21 : ℤ))
  calc |r.toReal| ≤ 1 + 2 ^ (-22 : ℤ) + 2 ^ (-21 : ℤ) + 2 ^ (-139 : ℤ) := by linarith
    _ ≤ 1 + 1 / 2 ^ 20 := by norm_num

end

end Claims.ExtendAttn
