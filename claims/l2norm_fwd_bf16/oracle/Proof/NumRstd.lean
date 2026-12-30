import TVA.Proof

/-!
# The `rstd` chain: `addc`, `sqrt`, `div`

The kernel computes `s2 = fl(s1 + eps)`, `q = fl(√s2)`, `r = fl(1/q)` and wants `r ≈ (√(A+eps))⁻¹`
where `A` is the exact sum of squares and `s1` the computed one.
-/

set_option maxHeartbeats 1000000

namespace Claims.L2NormFwd

open TVA

/-- If `|x - y| ≤ κ y`, `0 ≤ x`, `0 < y`, `0 ≤ κ ≤ 1`, then `|√x - √y| (2-κ) ≤ κ √y`. -/
lemma sqrt_abs_sub_le {x y κ : ℝ} (hx : 0 ≤ x) (hy : 0 < y)
    (hκ0 : 0 ≤ κ) (hκ1 : κ ≤ 1) (h : |x - y| ≤ κ * y) :
    |Real.sqrt x - Real.sqrt y| * (2 - κ) ≤ κ * Real.sqrt y := by
  have hy' : 0 < Real.sqrt y := Real.sqrt_pos.2 hy
  have hsq : (Real.sqrt x - Real.sqrt y) * (Real.sqrt x + Real.sqrt y) = x - y := by
    have h1 : Real.sqrt x * Real.sqrt x = x := Real.mul_self_sqrt hx
    have h2 : Real.sqrt y * Real.sqrt y = y := Real.mul_self_sqrt hy.le
    nlinarith
  have hsum_nonneg : (0:ℝ) ≤ Real.sqrt x + Real.sqrt y := by
    have := Real.sqrt_nonneg x; linarith
  have habs : |x - y| = |Real.sqrt x - Real.sqrt y| * (Real.sqrt x + Real.sqrt y) := by
    rw [← abs_of_nonneg hsum_nonneg, ← abs_mul, hsq]
  have hxge : y - κ * y ≤ x := by
    have := abs_le.1 h; linarith [this.1]
  have hfac : (1 - κ) ^ 2 ≤ 1 - κ := by nlinarith
  have hxy : y * (1 - κ) ^ 2 ≤ x := by
    have := mul_le_mul_of_nonneg_left hfac hy.le
    linarith
  have hsqrtx : Real.sqrt y * (1 - κ) ≤ Real.sqrt x := by
    have h1 : Real.sqrt (y * (1 - κ) ^ 2) ≤ Real.sqrt x := Real.sqrt_le_sqrt hxy
    rw [Real.sqrt_mul hy.le, Real.sqrt_sq_eq_abs, abs_of_nonneg (by linarith)] at h1
    exact h1
  have hsum : Real.sqrt y * (2 - κ) ≤ Real.sqrt x + Real.sqrt y := by nlinarith
  have hstep : |Real.sqrt x - Real.sqrt y| * (Real.sqrt y * (2 - κ))
      ≤ |Real.sqrt x - Real.sqrt y| * (Real.sqrt x + Real.sqrt y) :=
    mul_le_mul_of_nonneg_left hsum (abs_nonneg _)
  rw [← habs] at hstep
  have hyy : Real.sqrt y * Real.sqrt y = y := Real.mul_self_sqrt hy.le
  have hexp : |Real.sqrt x - Real.sqrt y| * (2 - κ) * Real.sqrt y
      ≤ κ * Real.sqrt y * Real.sqrt y := by
    nlinarith [hstep, h, hyy]
  exact le_of_mul_le_mul_right (by linarith) hy'

/-- If `|x - y| ≤ κ y`, `0 ≤ x`, `0 < y`, `0 ≤ κ ≤ 1/2`, then
`|(√x)⁻¹ - (√y)⁻¹| ≤ κ/((2-κ)(1-κ)) * (√y)⁻¹`. -/
lemma inv_sqrt_abs_sub_le {x y κ : ℝ} (hx : 0 ≤ x) (hy : 0 < y)
    (hκ0 : 0 ≤ κ) (hκ1 : κ ≤ 1/2) (h : |x - y| ≤ κ * y) :
    |(Real.sqrt x)⁻¹ - (Real.sqrt y)⁻¹|
      ≤ κ / ((2 - κ) * (1 - κ)) * (Real.sqrt y)⁻¹ := by
  have hy' : 0 < Real.sqrt y := Real.sqrt_pos.2 hy
  have hxge : y - κ * y ≤ x := by
    have := abs_le.1 h; linarith [this.1]
  have hfac : (1 - κ) ^ 2 ≤ 1 - κ := by nlinarith
  have hxy : y * (1 - κ) ^ 2 ≤ x := by
    have := mul_le_mul_of_nonneg_left hfac hy.le
    linarith
  have hsqrtx : Real.sqrt y * (1 - κ) ≤ Real.sqrt x := by
    have h1 : Real.sqrt (y * (1 - κ) ^ 2) ≤ Real.sqrt x := Real.sqrt_le_sqrt hxy
    rw [Real.sqrt_mul hy.le, Real.sqrt_sq_eq_abs, abs_of_nonneg (by linarith)] at h1
    exact h1
  have hsqrtxpos : 0 < Real.sqrt x := by
    have h0 : 0 < Real.sqrt y * (1 - κ) := by nlinarith
    linarith
  have hkey : |Real.sqrt x - Real.sqrt y| * (2 - κ) ≤ κ * Real.sqrt y :=
    sqrt_abs_sub_le hx hy hκ0 (by linarith) h
  have hxne : Real.sqrt x ≠ 0 := ne_of_gt hsqrtxpos
  have hyne : Real.sqrt y ≠ 0 := ne_of_gt hy'
  have hid : |(Real.sqrt x)⁻¹ - (Real.sqrt y)⁻¹| * (Real.sqrt x * Real.sqrt y)
      = |Real.sqrt x - Real.sqrt y| := by
    have hpos : 0 < Real.sqrt x * Real.sqrt y := mul_pos hsqrtxpos hy'
    rw [show (Real.sqrt x)⁻¹ - (Real.sqrt y)⁻¹
        = (Real.sqrt y - Real.sqrt x) / (Real.sqrt x * Real.sqrt y) by
      field_simp]
    rw [abs_div, abs_of_pos hpos, abs_sub_comm]
    field_simp
  have hmul : |(Real.sqrt x)⁻¹ - (Real.sqrt y)⁻¹| * (Real.sqrt x * Real.sqrt y) * (2 - κ)
      ≤ κ * Real.sqrt y := by rw [hid]; exact hkey
  have hlow : Real.sqrt y * (1 - κ) * Real.sqrt y ≤ Real.sqrt x * Real.sqrt y :=
    mul_le_mul_of_nonneg_right hsqrtx hy'.le
  have hnn : (0:ℝ) ≤ |(Real.sqrt x)⁻¹ - (Real.sqrt y)⁻¹| := abs_nonneg _
  have h2 : Real.sqrt y * (1 - κ) * (2 - κ) * Real.sqrt y ≤ Real.sqrt x * Real.sqrt y * (2 - κ) := by
    nlinarith [hlow, hκ1, hy'.le, mul_nonneg (mul_nonneg hy'.le (by linarith : (0:ℝ) ≤ 1 - κ)) (by linarith : (0:ℝ) ≤ 2 - κ)]
  have hcomb : |(Real.sqrt x)⁻¹ - (Real.sqrt y)⁻¹| * (Real.sqrt y * (1 - κ) * (2 - κ)) * Real.sqrt y
      ≤ κ * Real.sqrt y := by
    have h1 : |(Real.sqrt x)⁻¹ - (Real.sqrt y)⁻¹| * (Real.sqrt y * (1 - κ) * (2 - κ) * Real.sqrt y)
        ≤ |(Real.sqrt x)⁻¹ - (Real.sqrt y)⁻¹| * (Real.sqrt x * Real.sqrt y * (2 - κ)) :=
      mul_le_mul_of_nonneg_left h2 hnn
    nlinarith [h1, hmul]
  have hdiv : |(Real.sqrt x)⁻¹ - (Real.sqrt y)⁻¹| * (Real.sqrt y * ((2 - κ) * (1 - κ))) ≤ κ := by
    have hh : |(Real.sqrt x)⁻¹ - (Real.sqrt y)⁻¹| * (Real.sqrt y * (1 - κ) * (2 - κ)) * Real.sqrt y ≤ κ * Real.sqrt y := hcomb
    have := le_of_mul_le_mul_right hh hy'
    linarith [this]
  have h1κ : 0 < 1 - κ := by linarith
  have h2κ : 0 < 2 - κ := by linarith
  have hposD : 0 < ((2 - κ) * (1 - κ)) * Real.sqrt y := by positivity
  have heq : κ / (((2 - κ) * (1 - κ)) * Real.sqrt y)
      = κ / ((2 - κ) * (1 - κ)) * (Real.sqrt y)⁻¹ := by
    field_simp
  rw [← heq]
  rw [le_div_iff₀ hposD]
  nlinarith [hdiv]

/-- Reciprocal bound for `q` from `|q - √x| ≤ u√x + b`. -/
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
