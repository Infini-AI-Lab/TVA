import Claim
import TVA.Proof

/-!
# Constants and real facts

`uR = 2^-24` and `etaR = 2^-150` (one `float32` rounding) and the `float32` facts the walk uses
(the rest is the kit's: `FloatV.negInf_*`, `Softmax.mul_exp_neg_le_one`, `List.sum_map_range`, …).
-/

namespace Claims.SoftmaxCombine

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
lemma b32_u_cast : ((Format.binary32.u : ℚ) : ℝ) = uR := Format.binary32_u_real

lemma b32_eta_cast : ((Format.binary32.eta : ℚ) : ℝ) = etaR := Format.binary32_eta_real

lemma b32_maxVal_ge : (2 : ℝ) ^ 127 ≤ ((Format.binary32.maxVal : ℚ) : ℝ) :=
  Format.two_pow_le_binary32_maxVal_real (by norm_num)

/-- `−∞` is not NaN. -/
lemma negInf_isNaN32 : (FloatV.negInf : F32).isNaN = false := FloatV.negInf_isNaN b32_ieee

end Claims.SoftmaxCombine
