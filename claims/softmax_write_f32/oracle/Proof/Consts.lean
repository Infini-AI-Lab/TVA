import Claim
import TVA.Proof

/-!
# Constants and real facts

`uR = 2^-24` and `etaR = 2^-150` (one `float32` rounding), the `float32` facts the walk uses
(`−∞`, the largest finite value), `exp` facts in the reals (`w·e^{-w} ≤ 1`, `e^{-y}` for large `y`,
`e^x` near `0`, `e^τ` for `τ ≤ 64.08`).
-/

namespace Claims.SoftmaxWrite

open TVA

/-- One `float32` rounding, relative: `2^-24`. -/
noncomputable def uR : ℝ := 2 ^ (-24 : ℤ)

/-- One `float32` rounding, absolute: `2^-150`. -/
noncomputable def etaR : ℝ := 2 ^ (-150 : ℤ)

lemma uR_pos : 0 < uR := by unfold uR; positivity
lemma etaR_pos : 0 < etaR := by unfold etaR; positivity

lemma b32_reg : Format.binary32.Regular := Format.binary32_regular
lemma b32_ieee : Format.binary32.specials = .ieee := rfl

/-- `float32`'s rounding constants as reals. -/
lemma b32_u_cast : ((Format.binary32.u : ℚ) : ℝ) = uR := by
  unfold uR; rw [Format.binary32_u]; norm_num

lemma b32_eta_cast : ((Format.binary32.eta : ℚ) : ℝ) = etaR := by
  unfold etaR; rw [Format.binary32_eta]; norm_num

lemma b32_maxVal_cast :
    ((Format.binary32.maxVal : ℚ) : ℝ) = ((2 : ℝ) ^ 24 - 1) * 2 ^ 104 := by
  rw [Format.binary32_maxVal]; norm_num

lemma b32_maxVal_ge : (2 : ℝ) ^ 127 ≤ ((Format.binary32.maxVal : ℚ) : ℝ) := by
  rw [b32_maxVal_cast]; norm_num

/-- `−∞` is not NaN. -/
lemma negInf_isNaN32 : (FloatV.negInf : F32).isNaN = false := FloatV.negInf_isNaN b32_ieee

/-- `−∞` is not finite. -/
lemma negInf_not_finite : (FloatV.negInf : F32).isFinite = false := by decide

/-- The rational value of `−∞` in `float32` is `−2^128`. -/
lemma negInf_toRat : (FloatV.negInf : F32).toRat = -((2 : ℚ) ^ 128) := by
  show Format.binary32.toRat (FloatV.negInf : F32).pat = _
  rw [FloatV.negInf_pat]
  have hisinf : Format.binary32.isInf
      (Format.binary32.setSign true Format.binary32.infMag) = true := by
    rw [Format.isInf_setSign]; exact Format.isInf_infMag b32_ieee
  rw [Format.toRat_of_isInf b32_reg hisinf, Format.sign_setSign]
  simp only [ite_true]
  have hb : Format.binary32.bias + 1 = (128 : Int) := by decide
  rw [hb]
  norm_num

/-- The largest finite `float32` is below `2^128`. -/
lemma maxVal_lt_two_pow : Format.binary32.maxVal < (2 : ℚ) ^ 128 := by
  have h := Format.maxVal_lt_inf b32_reg b32_ieee
  have hb : Format.binary32.bias = 127 := rfl
  rw [hb] at h
  simpa using h

/-- `−float('inf')` as Triton builds it (`litF32` of the double `−∞`) is `−∞`. -/
lemma negInfC_eq : (FloatV.litF32 (FloatV.ofPat 0xFFF0000000000000) : F32) = FloatV.negInf := by
  decide

/-- `0.0` as Triton builds it is `+0`. -/
lemma zeroC_eq : (FloatV.litF32 (FloatV.ofPat 0) : F32) = FloatV.ofPat 0 := by decide

/-! ## `exp` in the reals -/

/-- `w ≤ e^w`. -/
lemma le_exp_self (w : ℝ) : w ≤ Real.exp w := by
  have := Real.add_one_le_exp w; linarith

/-- `w·e^{-w} ≤ 1` for every `w`. -/
lemma mul_exp_neg_le_one (w : ℝ) : w * Real.exp (-w) ≤ 1 := by
  have h1 := le_exp_self w
  have h2 := (Real.exp_pos (-w)).le
  have h3 : Real.exp w * Real.exp (-w) = 1 := by rw [← Real.exp_add]; simp
  nlinarith

/-- `2^288 ≤ e^{y/2}` for `y ≥ 2^15`. -/
lemma exp_half_big {y : ℝ} (hy : (2 : ℝ) ^ 15 ≤ y) : (2 : ℝ) ^ 288 ≤ Real.exp (y / 2) := by
  have h1 : Real.exp (y / 2) = Real.exp (y / 64) ^ 32 := by
    rw [← Real.exp_nat_mul]; congr 1; push_cast; ring
  have h2 : (2 : ℝ) ^ 9 ≤ Real.exp (y / 64) := by
    have := Real.add_one_le_exp (y / 64)
    have h3 : (2 : ℝ) ^ 9 ≤ y / 64 + 1 := by
      have : (2 : ℝ) ^ 15 / 64 ≤ y / 64 := by linarith
      norm_num at this ⊢; linarith
    linarith
  rw [h1]
  calc (2 : ℝ) ^ 288 = ((2 : ℝ) ^ 9) ^ 32 := by rw [← pow_mul]
    _ ≤ Real.exp (y / 64) ^ 32 := pow_le_pow_left₀ (by positivity) h2 32

/-- **Far below the maximum**: `(2 + y)·e^{-y} ≤ 2^-287` for `y ≥ 2^15`. -/
lemma two_add_mul_exp_neg_le {y : ℝ} (hy : (2 : ℝ) ^ 15 ≤ y) :
    (2 + y) * Real.exp (-y) ≤ 2 ^ (-287 : ℤ) := by
  have hE := exp_half_big hy
  have h1 : 2 + y ≤ 2 * Real.exp (y / 2) := by
    have := Real.add_one_le_exp (y / 2); linarith
  have h2 : Real.exp (-y) = Real.exp (-(y / 2)) * Real.exp (-(y / 2)) := by
    rw [← Real.exp_add]; ring_nf
  have h3 : Real.exp (y / 2) * Real.exp (-(y / 2)) = 1 := by
    rw [← Real.exp_add]; simp
  have h4 : Real.exp (-(y / 2)) ≤ 2 ^ (-288 : ℤ) := by
    rw [Real.exp_neg, zpow_neg]
    exact inv_anti₀ (by positivity) hE
  have h5 : 0 < Real.exp (-(y / 2)) := Real.exp_pos _
  rw [h2]
  calc (2 + y) * (Real.exp (-(y / 2)) * Real.exp (-(y / 2)))
      ≤ (2 * Real.exp (y / 2)) * (Real.exp (-(y / 2)) * Real.exp (-(y / 2))) :=
        mul_le_mul_of_nonneg_right h1 (by positivity)
    _ = 2 * (Real.exp (y / 2) * Real.exp (-(y / 2))) * Real.exp (-(y / 2)) := by ring
    _ = 2 * Real.exp (-(y / 2)) := by rw [h3]; ring
    _ ≤ 2 * 2 ^ (-288 : ℤ) := by linarith
    _ = 2 ^ (-287 : ℤ) := by
      rw [show (-287 : ℤ) = 1 + (-288) by norm_num, zpow_add₀ (by norm_num : (2 : ℝ) ≠ 0)]; norm_num

/-- `e^{-y} ≤ 2^-287` for `y ≥ 2^15`. -/
lemma exp_neg_big {y : ℝ} (hy : (2 : ℝ) ^ 15 ≤ y) : Real.exp (-y) ≤ 2 ^ (-287 : ℤ) := by
  have h := two_add_mul_exp_neg_le hy
  have h0 : 0 ≤ y := le_trans (by positivity) hy
  have h1 : Real.exp (-y) ≤ (2 + y) * Real.exp (-y) := by
    have := (Real.exp_pos (-y)).le; nlinarith
  linarith

/-- `|e^x − 1| ≤ |x|·(1 + |x|)` for `|x| ≤ 1`. -/
lemma abs_exp_sub_one_le {x : ℝ} (hx : |x| ≤ 1) : |Real.exp x - 1| ≤ |x| * (1 + |x|) := by
  have h := Real.abs_exp_sub_one_sub_id_le hx
  have h2 : |Real.exp x - 1| ≤ |Real.exp x - 1 - x| + |x| := by
    have := abs_add_le (Real.exp x - 1 - x) x
    rwa [show Real.exp x - 1 - x + x = Real.exp x - 1 by ring] at this
  have h3 : x ^ 2 = |x| * |x| := by rw [← sq_abs]; ring
  nlinarith

/-- `e^τ ≤ 7·10^27` for `τ ≤ 64.08` (`e^64.08 ≈ 6.75·10^27`, below `2^93 ≈ 9.9·10^27`). -/
lemma exp_le_big {τ : ℝ} (h : τ ≤ 64.08) : Real.exp τ ≤ 7 * 10 ^ 27 := by
  have h1 : Real.exp τ ≤ Real.exp (((64 : ℕ) : ℝ) * 1 + 0.08) := Real.exp_le_exp.mpr (by norm_num; linarith)
  rw [Real.exp_add, Real.exp_nat_mul] at h1
  have he1 := Real.exp_one_lt_d9
  have he0 := (Real.exp_pos 1).le
  have h2 : Real.exp 1 ^ 64 ≤ (2.7182818286 : ℝ) ^ 64 := pow_le_pow_left₀ he0 he1.le 64
  have h3 : Real.exp (0.08 : ℝ) ≤ 1.09 := by
    have := Real.exp_bound' (x := (0.08 : ℝ)) (by norm_num) (by norm_num) (n := 3) (by norm_num)
    norm_num [Finset.sum_range_succ, Nat.factorial] at this
    linarith
  have h4 : (2.7182818286 : ℝ) ^ 64 * 1.09 ≤ 7 * 10 ^ 27 := by norm_num
  have h5 : Real.exp 1 ^ 64 * Real.exp 0.08 ≤ (2.7182818286 : ℝ) ^ 64 * 1.09 :=
    mul_le_mul h2 h3 (Real.exp_pos _).le (by positivity)
  push_cast at h1
  linarith

end Claims.SoftmaxWrite
