import TVA.Proof

/-!
# The `rstd` chain: `addc`, `sqrt`, `div`

The kernel computes `s2 = fl(s1 + eps)`, `q = fl(√s2)`, `r = fl(1/q)` and wants `r ≈ (√(A+eps))⁻¹`
where `A` is the exact sum of squares and `s1` the computed one.
-/

set_option maxHeartbeats 1000000

namespace Claims.L2NormFwd

open TVA

lemma inv_q_abs_sub_le {x q u b : ℝ} (_hx : 0 ≤ x) (hq : 0 < q)
    (hu : 0 < u) (hu4 : u ≤ 1/4) (hb : 0 < b) (hbx : b ≤ u * Real.sqrt x)
    (h : |q - Real.sqrt x| ≤ u * Real.sqrt x + b) :
    |1/q - (Real.sqrt x)⁻¹| ≤ 4 * u * (Real.sqrt x)⁻¹ := by
  have hxpos : 0 < Real.sqrt x := by
    have h0 : 0 < u * Real.sqrt x := lt_of_lt_of_le hb hbx
    exact pos_of_mul_pos_right h0 hu.le
  have hqge : Real.sqrt x * (1 - 2 * u) ≤ q := by
    have h1 := (abs_le.1 h).1
    nlinarith [h1, hbx]
  have hqpos2 : 0 < Real.sqrt x * (1 - 2 * u) := by nlinarith
  have hid : |1/q - (Real.sqrt x)⁻¹| * (q * Real.sqrt x) = |Real.sqrt x - q| := by
    have hpos : 0 < q * Real.sqrt x := mul_pos hq hxpos
    rw [show 1/q - (Real.sqrt x)⁻¹ = (Real.sqrt x - q) / (q * Real.sqrt x) by
      field_simp]
    rw [abs_div, abs_of_pos hpos]
    field_simp
  have hstep : |1/q - (Real.sqrt x)⁻¹| * (Real.sqrt x * (1 - 2 * u) * Real.sqrt x)
      ≤ u * Real.sqrt x + b := by
    have key : |1/q - (Real.sqrt x)⁻¹| * (q * Real.sqrt x) ≤ u * Real.sqrt x + b := by
      rw [hid, abs_sub_comm]; exact h
    have hnn : (0:ℝ) ≤ |1/q - (Real.sqrt x)⁻¹| := abs_nonneg _
    have hle : Real.sqrt x * (1 - 2 * u) * Real.sqrt x ≤ q * Real.sqrt x :=
      mul_le_mul_of_nonneg_right hqge hxpos.le
    nlinarith [mul_le_mul_of_nonneg_left hle hnn, key]
  have hu4' : 0 < 1 - 2 * u := by linarith
  have hstep2 : |1/q - (Real.sqrt x)⁻¹| * (Real.sqrt x * Real.sqrt x * (1 - 2 * u))
      ≤ 2 * u * Real.sqrt x := by
    nlinarith [hstep, hbx]
  have hstep2' : |1/q - (Real.sqrt x)⁻¹| * (Real.sqrt x * (1 - 2 * u)) * Real.sqrt x
      ≤ 2 * u * Real.sqrt x := by nlinarith [hstep2]
  have hdiv : |1/q - (Real.sqrt x)⁻¹| * (Real.sqrt x * (1 - 2 * u)) ≤ 2 * u :=
    le_of_mul_le_mul_right hstep2' hxpos
  have hhalf : |1/q - (Real.sqrt x)⁻¹| * Real.sqrt x * (1/2) ≤ 2 * u := by
    have hnn : (0:ℝ) ≤ |1/q - (Real.sqrt x)⁻¹| * Real.sqrt x := by positivity
    nlinarith [hdiv, hu4', hnn]
  have hfin : |1/q - (Real.sqrt x)⁻¹| * Real.sqrt x ≤ 4 * u := by linarith
  have heq : 4 * u * (Real.sqrt x)⁻¹ = 4 * u / Real.sqrt x := by
    rw [div_eq_mul_inv]
  rw [heq, le_div_iff₀ hxpos]
  linarith

/-! ## The host's `eps` as the device's `float32` -/

/-- A `rstd` bound relative to the device's `eps` transfers to the host's `eps` with the full
`2^-12`. -/
theorem eps_transfer {A e e32 r : ℝ} (hA0 : 0 ≤ A) (he : (2 : ℝ) ^ (-125 : ℤ) ≤ e)
    (he32 : |e32 - e| ≤ (2 : ℝ) ^ (-24 : ℤ) * e + (2 : ℝ) ^ (-150 : ℤ))
    (hr : |r - (Real.sqrt (A + e32))⁻¹|
      ≤ ((2 : ℝ) ^ (-12 : ℤ) - (2 : ℝ) ^ (-16 : ℤ)) * (Real.sqrt (A + e32))⁻¹) :
    |r - (Real.sqrt (A + e))⁻¹| ≤ (2 : ℝ) ^ (-12 : ℤ) * (Real.sqrt (A + e))⁻¹ := by
  set δ : ℝ := (2 : ℝ) ^ (-24 : ℤ) + (2 : ℝ) ^ (-25 : ℤ) with hδ
  have hδ0 : 0 ≤ δ := by rw [hδ]; positivity
  have hVpos : 0 < A + e := by
    have h : (0 : ℝ) < (2 : ℝ) ^ (-125 : ℤ) := by norm_num
    linarith
  have hdiff : |(A + e32) - (A + e)| ≤ δ * (A + e) := by
    have h1 : (A + e32) - (A + e) = e32 - e := by ring
    rw [h1]
    have h2 : (2 : ℝ) ^ (-150 : ℤ) ≤ (2 : ℝ) ^ (-25 : ℤ) * e := by
      have h := mul_le_mul_of_nonneg_left he (by norm_num : (0 : ℝ) ≤ (2 : ℝ) ^ (-25 : ℤ))
      calc (2 : ℝ) ^ (-150 : ℤ) = (2 : ℝ) ^ (-25 : ℤ) * (2 : ℝ) ^ (-125 : ℤ) := by norm_num
        _ ≤ (2 : ℝ) ^ (-25 : ℤ) * e := h
    have h3 : (2 : ℝ) ^ (-24 : ℤ) * e + (2 : ℝ) ^ (-150 : ℤ) ≤ δ * (A + e) := by
      rw [hδ]
      nlinarith [h2, hVpos, hA0]
    linarith [he32, h3]
  -- `Norm.inv_sqrt_of_rel`: `A + e32` is within `δ` (relative) of `A + e`
  have hc0 : (0 : ℝ) ≤ (2 : ℝ) ^ (-12 : ℤ) - (2 : ℝ) ^ (-16 : ℤ) := by norm_num
  have h := Norm.inv_sqrt_of_rel hVpos hδ0 (by rw [hδ]; norm_num) hc0 hdiff
    (by simpa only [one_div] using hr)
  simp only [one_div] at h
  refine h.trans (mul_le_mul_of_nonneg_right ?_ (inv_nonneg.mpr (Real.sqrt_nonneg _)))
  rw [hδ]; norm_num

end Claims.L2NormFwd
