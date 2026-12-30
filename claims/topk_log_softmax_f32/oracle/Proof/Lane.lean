import Proof.Max

/-!
# One lane

The platform's `exp` of the rounded difference `v_i - m`: `lane_bound` bounds `num_i` against
`e^(x_i - m)` by `(4u|t_i| + 11u)·e^(t_i) + 2^-137` (`Softmax.exp_sub_lane`, `Softmax.exp_sub_negInf`).
-/
namespace Claims.TopkLogSoftmax

open TVA

/-! ## The rounded difference `v_i − m` and the platform's `exp` at `0` -/

/-- `e^{-x} ≤ 2^{-k}` for `x ≥ k`, since `e ≥ 2`. -/
lemma exp_neg_le_pow2 {x : ℝ} {k : Nat} (hx : (k : ℝ) ≤ x) :
    Real.exp (-x) ≤ (2 : ℝ) ^ (-(k : ℤ)) := by
  have h1 : Real.exp (k : ℝ) ≤ Real.exp x := Real.exp_le_exp.mpr hx
  have h2 : Real.exp (k : ℝ) = (Real.exp 1) ^ k := by
    rw [← Real.exp_nat_mul]; norm_num
  have h3 : (2 : ℝ) ≤ Real.exp 1 := le_of_lt Real.exp_one_gt_two
  have h4 : (2 : ℝ) ^ k ≤ (Real.exp 1) ^ k := pow_le_pow_left₀ (by norm_num) h3 k
  have h5 : (2 : ℝ) ^ k ≤ Real.exp x := by rw [h2] at h1; linarith
  have h6 : Real.exp (-x) = (Real.exp x)⁻¹ := by rw [← Real.exp_neg]
  have h9 : (2 : ℝ) ^ (-(k : ℤ)) = ((2 : ℝ) ^ k)⁻¹ := by
    rw [zpow_neg, zpow_natCast]
  rw [h6, h9]
  exact (inv_le_inv₀ (Real.exp_pos x) (by positivity)).mpr h5

/-- A constant of `float32` as a real. -/
lemma b32_u_cast : ((Format.binary32.u : ℚ) : ℝ) = uR := by
  unfold uR
  rw [Format.binary32_u]
  norm_num

/-- A constant of `float32` as a real. -/
lemma b32_eta_cast : ((Format.binary32.eta : ℚ) : ℝ) = etaR := by
  unfold etaR
  rw [Format.binary32_eta]
  norm_num

/-- A constant of `float32` as a real. -/
lemma b32_maxVal_cast :
    ((Format.binary32.maxVal : ℚ) : ℝ) = ((2 : ℝ) ^ 24 - 1) * 2 ^ 104 := by
  rw [Format.binary32_maxVal]
  norm_num

/-- `e^-14 ≤ 2^-15`. -/
lemma exp_neg14_le : Real.exp (-(14 : ℝ)) ≤ (2 : ℝ) ^ (-15 : ℤ) := by
  have h2 : (2.7 : ℝ) ≤ Real.exp 1 := le_of_lt (lt_trans (by norm_num) Real.exp_one_gt_d9)
  have h3 : (2.7 : ℝ) ^ 14 ≤ (Real.exp 1) ^ 14 := pow_le_pow_left₀ (by norm_num) h2 14
  have h4 : (32768 : ℝ) ≤ (2.7 : ℝ) ^ 14 := by norm_num
  have h1 : Real.exp (14 : ℝ) = (Real.exp 1) ^ 14 := by
    rw [← Real.exp_nat_mul]; norm_num
  have h5 : (32768 : ℝ) ≤ Real.exp (14 : ℝ) := by rw [h1]; linarith
  have h8 : Real.exp (-(14 : ℝ)) = (Real.exp (14 : ℝ))⁻¹ := by
    rw [← Real.exp_neg]
  have h7 : (2 : ℝ) ^ (-15 : ℤ) = ((32768 : ℝ))⁻¹ := by norm_num
  rw [h8, h7]
  exact (inv_le_inv₀ (Real.exp_pos 14) (by norm_num)).mpr h5

/-- `w · e^-w` is bounded. -/
lemma mul_exp_neg_le {w : ℝ} (_hw : 0 ≤ w) :
    w * Real.exp (-w) ≤ 14 * Real.exp (-w) + (2 : ℝ) ^ (-15 : ℤ) := by
  rcases le_or_gt w 14 with h | h
  · have h1 : w * Real.exp (-w) ≤ 14 * Real.exp (-w) :=
      mul_le_mul_of_nonneg_right h (Real.exp_pos (-w)).le
    have h2 : (0 : ℝ) ≤ (2 : ℝ) ^ (-15 : ℤ) := by norm_num
    linarith
  · have hpos : 0 < w - 14 := by linarith
    have h1 : w - 14 ≤ Real.exp (w - 14) := by
      have h2 := Real.add_one_le_exp (w - 14)
      linarith
    have h3 : Real.exp (-w) = Real.exp (-(w - 14)) * Real.exp (-14) := by
      rw [← Real.exp_add]; ring_nf
    have h4 : (w - 14) * Real.exp (-(w - 14)) ≤ 1 := by
      have h5 := (Real.exp_pos (-(w - 14))).le
      have h6 : (w - 14) * Real.exp (-(w - 14)) ≤ Real.exp (w - 14) * Real.exp (-(w - 14)) :=
        mul_le_mul_of_nonneg_right h1 h5
      have h7 : Real.exp (w - 14) * Real.exp (-(w - 14)) = 1 := by
        rw [← Real.exp_add]; ring_nf; simp
      linarith
    have h9 : (w - 14) * Real.exp (-w) ≤ Real.exp (-14) := by
      rw [h3]
      have heq : (w - 14) * (Real.exp (-(w - 14)) * Real.exp (-14))
          = ((w - 14) * Real.exp (-(w - 14))) * Real.exp (-14) := by ring
      rw [heq]
      calc ((w - 14) * Real.exp (-(w - 14))) * Real.exp (-14) ≤ 1 * Real.exp (-14) :=
            mul_le_mul_of_nonneg_right h4 (Real.exp_pos (-14)).le
        _ = Real.exp (-14) := by ring
    have h10 : Real.exp (-14) ≤ (2 : ℝ) ^ (-15 : ℤ) := exp_neg14_le
    have hsplit : w * Real.exp (-w) = 14 * Real.exp (-w) + (w - 14) * Real.exp (-w) := by ring
    linarith

/-- A finite `float32` is not `-∞`. -/
lemma finite_ne_negInf {x : F32} (hx : x.isFinite = true) : x ≠ FloatV.negInf :=
  FloatV.ne_negInf_of_isFinite Format.binary32_ieee hx

/-- The bound for one lane: `s = fl(v_i − m)` is either `−∞` (a masked lane, or an overflow), or a
finite rounding of `t = v_i − m ≤ 0`; then the platform's `exp` is within the stated error. -/
lemma lane_bound {P : Platform} (hexp : Device.ExpF32 P)
    (hninf : Device.ExpF32NegInf P) {mv x rsm num : F32}
    (hmv : mv.isFinite = true) (hxle : x.toRat ≤ mv.toRat)
    (hxok : x.isFinite = true ∨ x = FloatV.negInf)
    (hrsm : FloatV.NaNEq (FloatV.sub x mv) rsm)
    (hnum : P.math .exp .binary32 rsm num) :
    num.isFinite = true ∧
      |num.toReal - ER mv x| ≤
        (4 * uR * |tR mv x| + 11 * uR) * ER mv x + (2 : ℝ) ^ (-137 : ℤ) := by
  rcases hxok with hxfin | rfl
  · have hxm : x.toReal ≤ mv.toReal := by
      simp only [FloatV.toReal_eq]; exact_mod_cast hxle
    obtain ⟨h1, h2⟩ := Softmax.exp_sub_lane hexp hninf hxfin hmv hxm hrsm hnum
    refine ⟨h1, ?_⟩
    have ht : tR mv x = x.toReal - mv.toReal := by simp only [tR, mR, FloatV.toReal_eq]
    have hgap : mv.toReal - x.toReal = |tR mv x| := by rw [ht, abs_of_nonpos (by linarith)]; ring
    rw [ER_eq_exp (finite_ne_negInf hxfin), ht]
    rw [hgap] at h2
    rw [← ht] at h2 ⊢
    have hE := (Real.exp_pos (tR mv x)).le
    have hc : ((2 : ℝ) ^ (-22 : ℤ) * |tR mv x| + 2 ^ (-21 : ℤ)) * Real.exp (tR mv x) ≤
        (4 * uR * |tR mv x| + 11 * uR) * Real.exp (tR mv x) := by
      refine mul_le_mul_of_nonneg_right ?_ hE
      have e1 : (2 : ℝ) ^ (-22 : ℤ) = 4 * uR := by unfold uR; norm_num
      have e2 : (2 : ℝ) ^ (-21 : ℤ) ≤ 11 * uR := by unfold uR; norm_num
      rw [e1]; linarith
    have e3 : (2 : ℝ) ^ (-139 : ℤ) ≤ 2 ^ (-137 : ℤ) := by norm_num
    linarith
  · obtain ⟨h1, h2⟩ := Softmax.exp_sub_negInf hninf hmv hrsm hnum
    refine ⟨h1, ?_⟩
    rw [ER_eq_zero rfl, h2]
    simp only [sub_zero, abs_zero, mul_zero, zero_add]
    positivity

end Claims.TopkLogSoftmax
