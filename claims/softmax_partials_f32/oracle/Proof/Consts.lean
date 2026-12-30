import Claim
import TVA.Proof

/-!
# Constants and real facts

`uR = 2^-24` and `etaR = 2^-150` (one `float32` rounding), the `float32` facts the walk uses
(`−∞`, the largest finite value), list sums as `Finset` sums, and the depth of a `tl.sum` over a block.
-/

namespace Claims.SoftmaxPartials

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

/-! ## Sums -/

/-- A list sum over `range n` is the `Finset` sum. -/
lemma list_range_sum_eq {M : Type*} [AddCommMonoid M] (f : Nat → M) (n : Nat) :
    ((List.range n).map f).sum = ∑ i ∈ Finset.range n, f i := by
  induction n with
  | zero => simp
  | succ m ih =>
      rw [List.range_succ, List.map_append, List.sum_append, Finset.sum_range_succ]
      simp [ih]

/-- The depth bound of a `tl.sum` over at most `4096` lanes. -/
lemma sumBound_le {P : Platform} (hsd : Device.SumDepth P) {B : Nat} (hB : B ≤ 4096) :
    tl.sumBound P B ≤ 12 := by
  have h1 : Nat.clog 2 B ≤ 12 := Nat.clog_le_of_le_pow (by simpa using hB)
  unfold tl.sumBound
  exact max_le (le_trans (hsd B) h1) h1

end Claims.SoftmaxPartials
