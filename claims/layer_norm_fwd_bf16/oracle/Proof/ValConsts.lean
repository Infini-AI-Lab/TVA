import Proof.TolBase

/-! The values of the three `float32` constants of the row: the divisor `D`, the `1` of the
reciprocal, and `eps` widened from `float64` (`d.eps` is a `float64` value of the claim). -/

namespace Claims.LayerNormFwd

open TVA
open Format

noncomputable section

/-- The `float32` conversion of `eps` is finite and within one rounding (`FloatV.hostF32_err_real`). -/
theorem epsV_facts {d : Inst} (hd : d.ok) :
    (FloatV.hostF32 d.eps).isFinite = true ∧
      |(FloatV.hostF32 d.eps).toReal - epsR d| ≤ u32 * epsR d + eta32 := by
  have h0 := epsR_pos hd
  obtain ⟨h1, h2⟩ := FloatV.hostF32_err_real hd.eps_fin
    (by rw [abs_of_pos h0]; exact (epsR_le hd).trans (by norm_num))
  exact ⟨h1, by rw [abs_of_pos h0] at h2; unfold u32 eta32; exact h2⟩

/-- The `float32` conversion of `eps` is finite. -/
theorem epsV_isFinite {d : Inst} (hd : d.ok) : (FloatV.hostF32 d.eps).isFinite = true :=
  (epsV_facts hd).1

/-- The `float64 → float32` conversion of `eps` is within one rounding. -/
theorem epsV_err {d : Inst} (hd : d.ok) :
    |(FloatV.hostF32 d.eps).toReal - epsR d| ≤ u32 * epsR d + eta32 := (epsV_facts hd).2

/-- Widening `eps` keeps it at most `2^126 + 2^103`. -/
theorem epsV_le {d : Inst} (hd : d.ok) :
    (FloatV.hostF32 d.eps).toReal ≤ (2 : ℝ) ^ (126 : ℤ) + 2 ^ (103 : ℤ) := by
  have h := (abs_le.mp (epsV_err hd)).2
  have h1 := epsR_le hd
  unfold u32 eta32 at h
  have h2 : (2 : ℝ) ^ (-24 : ℤ) * epsR d ≤ 2 ^ (-24 : ℤ) * 2 ^ (126 : ℤ) :=
    mul_le_mul_of_nonneg_left h1 (by positivity)
  have h3 : (2 : ℝ) ^ (-24 : ℤ) * 2 ^ (126 : ℤ) + 2 ^ (-150 : ℤ) ≤ 2 ^ (103 : ℤ) := by norm_num
  linarith

/-- The divisor's value is `D` (`FloatV.litF32_natCast`). -/
theorem dv_toReal {d : Inst} (hd : d.ok) :
    (FloatV.litF32 (FloatV.ofRat (d.D : ℚ))).toReal = (d.D : ℝ) :=
  (FloatV.litF32_natCast (by have := hd.d_le; omega)).2

/-- The divisor's value is finite. -/
theorem dv_isFinite {d : Inst} (hd : d.ok) :
    (FloatV.litF32 (FloatV.ofRat (d.D : ℚ))).isFinite = true :=
  (FloatV.litF32_natCast (by have := hd.d_le; omega)).1

/-- The `1` of the reciprocal is `1` (`FloatV.litF32_one`). -/
theorem one_toReal :
    (FloatV.litF32 (FloatV.ofPat (0x3FF0000000000000 : ℕ) : F64)).toReal = 1 := by
  rw [FloatV.litF32_one]; exact FloatV.toReal_ofRat_one_f32

/-- The `1` of the reciprocal is finite. -/
theorem one_isFinite :
    (FloatV.litF32 (FloatV.ofPat (0x3FF0000000000000 : ℕ) : F64)).isFinite = true := by
  rw [FloatV.litF32_one]; exact FloatV.isFinite_ofRat_one_f32

end

end Claims.LayerNormFwd
