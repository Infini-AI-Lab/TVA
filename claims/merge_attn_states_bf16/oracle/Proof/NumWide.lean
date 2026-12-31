import Claim
import TVA.Proof
import TVA
import Proof.Vals

/-!
# Numerical tools

Elementary bounds on `Real.log`, a wide variant of `AddRel.err`, and the
conversion into `bfloat16` up to the overflow threshold (`Format.roundRat_rn_err_slack`).
-/

namespace Claims.MergeAttnStates

open TVA

/-! ## Real analysis -/

/-- **The mean value bound for `log`.** -/
theorem log_sub_le {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    |Real.log a - Real.log b| ≤ |a - b| / min a b := by
  rcases le_total a b with h | h
  · have hmin : min a b = a := min_eq_left h
    have hl : Real.log b - Real.log a ≤ (b - a) / a := by
      have h1 := Real.log_le_sub_one_of_pos (div_pos hb ha)
      rw [Real.log_div hb.ne' ha.ne'] at h1
      have he : b / a - 1 = (b - a) / a := by field_simp
      rwa [he] at h1
    have h1 : |Real.log a - Real.log b| = Real.log b - Real.log a := by
      rw [abs_of_nonpos (show Real.log a - Real.log b ≤ 0 by linarith [Real.log_le_log ha h])]
      ring
    have h2 : |a - b| = b - a := by
      rw [abs_of_nonpos (show a - b ≤ 0 by linarith)]; ring
    rw [hmin, h1, h2]
    exact hl
  · have hmin : min a b = b := min_eq_right h
    have hl : Real.log a - Real.log b ≤ (a - b) / b := by
      have h1 := Real.log_le_sub_one_of_pos (div_pos ha hb)
      rw [Real.log_div ha.ne' hb.ne'] at h1
      have he : a / b - 1 = (a - b) / b := by field_simp
      rwa [he] at h1
    have h1 : |Real.log a - Real.log b| = Real.log a - Real.log b := by
      rw [abs_of_nonneg (show 0 ≤ Real.log a - Real.log b by linarith [Real.log_le_log hb h])]
    have h2 : |a - b| = a - b := by
      rw [abs_of_nonneg (show 0 ≤ a - b by linarith)]
    rw [hmin, h1, h2]
    exact hl

/-- Two nearby positive arguments, the second not too small, have nearby logs. -/
theorem log_close {a b : ℝ} (ha : 0 < a) (hb : 1 - 2 ^ (-18 : ℤ) ≤ b)
    (h : |a - b| ≤ 2 ^ (-18 : ℤ)) : |Real.log a - Real.log b| ≤ 2 ^ (-17 : ℤ) := by
  have hbpos : (0 : ℝ) < b := by
    have : (0 : ℝ) < 1 - 2 ^ (-18 : ℤ) := by norm_num
    linarith
  have hamin : 1 - 2 ^ (-17 : ℤ) ≤ a := by
    have h2 := (abs_sub_le_iff.mp h).2
    have h1 : (1 : ℝ) - 2 ^ (-18 : ℤ) - 2 ^ (-18 : ℤ) = 1 - 2 ^ (-17 : ℤ) := by norm_num
    linarith
  have hpow : (2 : ℝ) ^ (-18 : ℤ) ≤ 2 ^ (-17 : ℤ) := by norm_num
  have hmin : 1 - 2 ^ (-17 : ℤ) ≤ min a b := le_min hamin (by linarith)
  have hminpos : (0 : ℝ) < min a b := by
    have : (0 : ℝ) < 1 - 2 ^ (-17 : ℤ) := by norm_num
    linarith
  have hnum : (2 : ℝ) ^ (-18 : ℤ) / (1 - 2 ^ (-17 : ℤ)) ≤ 2 ^ (-17 : ℤ) := by norm_num
  have hle : |a - b| / min a b ≤ (2 : ℝ) ^ (-18 : ℤ) / (1 - 2 ^ (-17 : ℤ)) := by
    have h1 : |a - b| / min a b ≤ (2 : ℝ) ^ (-18 : ℤ) / min a b :=
      (div_le_div_iff_of_pos_right hminpos).mpr h
    have h2 : (2 : ℝ) ^ (-18 : ℤ) / min a b ≤ (2 : ℝ) ^ (-18 : ℤ) / (1 - 2 ^ (-17 : ℤ)) :=
      (div_le_div_iff_of_pos_left (by positivity) hminpos (by norm_num)).mpr hmin
    linarith
  exact (log_sub_le ha hbpos).trans (hle.trans hnum)

/-- A convex combination is bounded by the largest element. -/
theorem abs_le_max_of_weights {w₁ w₂ x y : ℝ} (h₁ : 0 ≤ w₁) (h₂ : 0 ≤ w₂) (h : w₁ + w₂ = 1) :
    |w₁ * x + w₂ * y| ≤ max |x| |y| := by
  have hx : |x| ≤ max |x| |y| := le_max_left _ _
  have hy : |y| ≤ max |x| |y| := le_max_right _ _
  have h1 : |w₁ * x| = w₁ * |x| := by rw [abs_mul, abs_of_nonneg h₁]
  have h2 : |w₂ * y| = w₂ * |y| := by rw [abs_mul, abs_of_nonneg h₂]
  have h3 : w₁ * |x| ≤ w₁ * max |x| |y| := mul_le_mul_of_nonneg_left hx h₁
  have h4 : w₂ * |y| ≤ w₂ * max |x| |y| := mul_le_mul_of_nonneg_left hy h₂
  have h5 : w₁ * max |x| |y| + w₂ * max |x| |y| = max |x| |y| := by
    rw [← add_mul, h, one_mul]
  calc |w₁ * x + w₂ * y| ≤ |w₁ * x| + |w₂ * y| := abs_add_le _ _
    _ = w₁ * |x| + w₂ * |y| := by rw [h1, h2]
    _ ≤ max |x| |y| := by linarith

/-! ## The wide addition bound -/

/-! ## Rounding into `bfloat16` -/

/-- **The `float32` to `bfloat16` conversion of an in-range finite value**: it is finite and
within one `bfloat16` rounding of the input. -/
theorem cvtWith_bf16_rn {x : F32} (hx : x.isFinite = true)
    (hq : |x.toRat| ≤ (255 + 255 / 512) * 2 ^ (120 : ℤ)) :
    (FloatV.cvtWith .rn x : BF16).isFinite = true ∧
      |(FloatV.cvtWith .rn x : BF16).toRat - x.toRat| ≤
        |(FloatV.cvtWith .rn x : BF16).toRat| * 2 ^ (-8 : ℤ) + 2 ^ (-134 : ℤ) := by
  have hq' : |x.toReal| ≤ ((Format.bfloat16.maxVal : ℚ) : ℝ) * (1 + ((Format.bfloat16.u : ℚ) : ℝ) / 2) := by
    rw [Format.bfloat16_maxVal_real, Format.bfloat16_u_real]
    have : ((|x.toRat| : ℚ) : ℝ) ≤ (((255 + 255 / 512) * 2 ^ (120 : ℤ) : ℚ) : ℝ) := by exact_mod_cast hq
    push_cast at this
    unfold FloatV.toReal; exact this.trans (le_of_eq (by norm_num))
  obtain ⟨h1, -⟩ := FloatV.cvt_err_real_slack Format.bfloat16_regular hx hq'
  have h2 := (FloatV.cvt_err_of_isFinite Format.bfloat16_regular (by decide) hx h1).2
  rw [Format.bfloat16_u, Format.bfloat16_eta] at h2
  exact ⟨h1, h2⟩

end Claims.MergeAttnStates
