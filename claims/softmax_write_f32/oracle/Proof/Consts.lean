import Claim
import TVA.Proof

/-!
# Constants and real facts

`uR = 2^-24` and `etaR = 2^-150` (one `float32` rounding), the `float32` facts the walk uses
(`−∞`, the largest finite value), and `e^τ` for `τ ≤ 64.08`.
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

lemma b32_maxVal_ge : (2 : ℝ) ^ 127 ≤ ((Format.binary32.maxVal : ℚ) : ℝ) := by
  simpa using Format.binary32_maxVal_ge

/-- `−∞` is not NaN. -/
lemma negInf_isNaN32 : (FloatV.negInf : F32).isNaN = false := FloatV.negInf_isNaN b32_ieee

/-- `−∞` is not finite. -/
lemma negInf_not_finite : (FloatV.negInf : F32).isFinite = false := FloatV.negInf_isFinite b32_ieee

/-! ## `exp` in the reals -/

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
