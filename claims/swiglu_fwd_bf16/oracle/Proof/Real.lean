import Claim
import TVA.Proof
import Proof.Spec

/-!
# `swiglu_fwd_bf16`: the real-number bounds of one lane

The facts about reals and formats the lane needs besides the sigmoid (the kit's `Sigmoid.f32`):

* `exp_885`: `e^88.5 ≤ 0.82·2^128`, and `one_add_exp_le`;
* `eta_rel`, `xs_err`: the first product `fl(a·S)` against `a·σ(a)`;
* `out_err`: the two products and the `bfloat16` rounding: within `zTol` of `zRef`.
-/

namespace Claims.SwigluFwd

open TVA

/-! ## Formats -/

/-- A `float32` value within `2^-150` of `0` is `0` (the smallest subnormal is `2^-149`). -/
theorem f32_zero_of_small {r : F32} (h : |r.toReal| ≤ 2 ^ (-150 : ℤ)) : r.toReal = 0 := by
  by_contra hne
  have h2 := FloatV.two_eta_le_abs_toReal Format.binary32_regular hne
  rw [Format.binary32_eta_real] at h2
  have : (0 : ℝ) < 2 ^ (-150 : ℤ) := by positivity
  linarith

/-- A `bfloat16` value within `2^-134` of `0` is `0` (the smallest subnormal is `2^-133`). -/
theorem bf16_zero_of_small {r : BF16} (h : |r.toReal| ≤ 2 ^ (-134 : ℤ)) : r.toReal = 0 := by
  by_contra hne
  have h2 := FloatV.two_eta_le_abs_toReal Format.bfloat16_regular hne
  rw [Format.bfloat16_eta_real] at h2
  have : (0 : ℝ) < 2 ^ (-134 : ℤ) := by positivity
  linarith

/-- A nonzero `bfloat16` is at least `2^-133` in magnitude. -/
theorem bf16_abs_ge {a : BF16} (h : a.toReal ≠ 0) : 2 ^ (-133 : ℤ) ≤ |a.toReal| := by
  have h2 := FloatV.two_eta_le_abs_toReal Format.bfloat16_regular h
  rw [Format.bfloat16_eta_real] at h2
  have : (2 : ℝ) * 2 ^ (-134 : ℤ) = 2 ^ (-133 : ℤ) := by
    rw [show (-133 : ℤ) = -134 + 1 by norm_num, zpow_add_one₀ (by norm_num)]
    ring
  linarith

/-- A finite `bfloat16` is at most `255·2^120` in magnitude. -/
theorem bf16_abs_le {a : BF16} (h : a.isFinite = true) : |a.toReal| ≤ 255 * 2 ^ 120 := by
  have h2 := FloatV.abs_toReal_le_maxVal Format.bfloat16_regular h
  rw [Format.bfloat16_maxVal_real] at h2
  linarith

/-! ## The exponential -/

/-- `e^88.5 ≤ 0.82·2^128` (`128·ln 2 > 88.7228`). -/
theorem exp_885 : Real.exp (177 / 2) ≤ 41 / 50 * 2 ^ 128 := by
  have hl : (0.6931471803 : ℝ) < Real.log 2 := Real.log_two_gt_d9
  have h2 : Real.exp (128 * Real.log 2) = 2 ^ 128 := by
    rw [show (128 : ℝ) = ((128 : ℕ) : ℝ) by norm_num, Real.exp_nat_mul,
      Real.exp_log (by norm_num)]
  set z := 128 * Real.log 2 - 177 / 2 with hz
  have hz0 : (2228 / 10000 : ℝ) ≤ z := by rw [hz]; linarith
  have hsplit : Real.exp (177 / 2) * Real.exp z = 2 ^ 128 := by
    rw [← Real.exp_add, hz, show 177 / 2 + (128 * Real.log 2 - 177 / 2) = 128 * Real.log 2 by ring,
      h2]
  have hez : 1 + z ≤ Real.exp z := by linarith [Real.add_one_le_exp z]
  have hpos : 0 < Real.exp (177 / 2) := Real.exp_pos _
  nlinarith

/-- For `a ≥ -88.5`, `1 + e^-a ≤ 2^128`. -/
theorem one_add_exp_le {a : ℝ} (ha : -(177 / 2) ≤ a) : 1 + Real.exp (-a) ≤ 2 ^ 128 := by
  have h1 : Real.exp (-a) ≤ Real.exp (177 / 2) := Real.exp_le_exp.mpr (by linarith)
  have h2 := exp_885
  nlinarith

theorem k24 : (2 : ℝ) ^ (-24 : ℤ) = 1 / 16777216 := by norm_num
theorem k16 : (2 : ℝ) ^ (-16 : ℤ) = 1 / 65536 := by norm_num
theorem k150 : (2 : ℝ) ^ (-150 : ℤ) = 1 / 2 ^ 150 := by norm_num

/-! ## The sigmoid -/

/-! ## The products and the rounding -/

/-- The absolute error `2^-150` of the first product is relative for a nonzero `bfloat16` input
`a ≥ -88.5`: `2^-150 ≤ 2^-15·|a|·σ`, `σ = 1/(1 + e^-a)`. -/
theorem eta_rel {a : ℝ} (ha : -(177 / 2) ≤ a) (ha0 : 2 ^ (-133 : ℤ) ≤ |a|) :
    (2 : ℝ) ^ (-150 : ℤ) ≤ 2 ^ (-15 : ℤ) * |a| * (1 / (1 + Real.exp (-a))) := by
  have hu1 : 1 ≤ 1 + Real.exp (-a) := by linarith [Real.exp_pos (-a)]
  have hu0 : 0 < 1 + Real.exp (-a) := by linarith
  rw [show (2 : ℝ) ^ (-150 : ℤ) = 1 / 2 ^ 150 by norm_num,
    show (2 : ℝ) ^ (-15 : ℤ) = 1 / 32768 by norm_num]
  rw [show (2 : ℝ) ^ (-133 : ℤ) = 1 / 2 ^ 133 by norm_num] at ha0
  by_cases h1 : |a| ≤ 1
  · -- `e^-a ≤ e < 3`, so `σ ≥ 1/4`
    have he : Real.exp (-a) ≤ 3 := by
      have : -a ≤ 1 := by have := neg_abs_le a; linarith
      have h2 := Real.exp_le_exp.mpr this
      have h3 := Real.exp_one_lt_d9
      linarith
    have hs : (1 : ℝ) / 4 ≤ 1 / (1 + Real.exp (-a)) := one_div_le_one_div_of_le hu0 (by linarith)
    have : (1 : ℝ) / 2 ^ 150 ≤ 1 / 32768 * (1 / 2 ^ 133) * (1 / 4) := by norm_num
    have h4 : 1 / 32768 * (1 / 2 ^ 133) * (1 / 4) ≤ 1 / 32768 * |a| * (1 / (1 + Real.exp (-a))) := by
      apply mul_le_mul _ hs (by norm_num) (by positivity)
      exact mul_le_mul_of_nonneg_left ha0 (by norm_num)
    linarith
  · push Not at h1
    have hs : (1 : ℝ) / 2 ^ 128 ≤ 1 / (1 + Real.exp (-a)) :=
      one_div_le_one_div_of_le hu0 (one_add_exp_le ha)
    have : (1 : ℝ) / 2 ^ 150 ≤ 1 / 32768 * 1 * (1 / 2 ^ 128) := by norm_num
    have h4 : 1 / 32768 * 1 * (1 / 2 ^ 128) ≤ 1 / 32768 * |a| * (1 / (1 + Real.exp (-a))) := by
      apply mul_le_mul _ hs (by norm_num) (by positivity)
      exact mul_le_mul_of_nonneg_left h1.le (by norm_num)
    linarith

/-- The first product `P = fl(a·S)`: within `2^-14` of `a·σ`, relatively, when `S` is within
`2^-16` of `σ` and the absolute error is relative (`eta_rel`). -/
theorem xs_err {a σ S P : ℝ} (hσ : 0 < σ) (hS : |S - σ| ≤ 2 ^ (-16 : ℤ) * σ)
    (heta : (2 : ℝ) ^ (-150 : ℤ) ≤ 2 ^ (-15 : ℤ) * |a| * σ)
    (hP : |P - a * S| ≤ |a * S| * 2 ^ (-24 : ℤ) + 2 ^ (-150 : ℤ)) :
    |P - a * σ| ≤ 2 ^ (-14 : ℤ) * |a * σ| := by
  rw [k16] at hS
  rw [k24] at hP
  rw [show (2 : ℝ) ^ (-15 : ℤ) = 1 / 32768 by norm_num] at heta
  rw [show (2 : ℝ) ^ (-14 : ℤ) = 1 / 16384 by norm_num]
  have hSle : |S| ≤ (1 + 1 / 65536) * σ := by
    have : |S| ≤ |σ| + |S - σ| := by
      have : S = σ + (S - σ) := by ring
      conv_lhs => rw [this]
      exact abs_add_le _ _
    rw [abs_of_pos hσ] at this; linarith
  have haS : |a * S| ≤ (1 + 1 / 65536) * (|a| * σ) := by
    rw [abs_mul]; nlinarith [abs_nonneg a]
  have hdiff : |a * S - a * σ| ≤ 1 / 65536 * (|a| * σ) := by
    rw [← mul_sub, abs_mul]; nlinarith [abs_nonneg a]
  have htri : |P - a * σ| ≤ |P - a * S| + |a * S - a * σ| := by
    have : P - a * σ = (P - a * S) + (a * S - a * σ) := by ring
    rw [this]; exact abs_add_le _ _
  rw [abs_mul, abs_of_pos hσ]
  nlinarith [abs_nonneg a]

/-- The second product and the `bfloat16` rounding: from `P` within `2^-14` of `w = a·σ`, the
product `Z = fl(P·b)` and its rounding `O` are within `zTol` of `w·b`. -/
theorem out_err {w b P Z O : ℝ} (hP : |P - w| ≤ 2 ^ (-14 : ℤ) * |w|)
    (hZ : |Z - P * b| ≤ |P * b| * 2 ^ (-24 : ℤ) + 2 ^ (-150 : ℤ))
    (hO : |O - Z| ≤ |Z| * 2 ^ (-8 : ℤ) + 2 ^ (-134 : ℤ)) :
    |O - w * b| ≤ zTol (w * b) := by
  unfold zTol
  rw [k24, k150] at hZ
  rw [show (2 : ℝ) ^ (-14 : ℤ) = 1 / 16384 by norm_num] at hP
  rw [show (2 : ℝ) ^ (-8 : ℤ) = 1 / 256 by norm_num, show (2 : ℝ) ^ (-134 : ℤ) = 1 / 2 ^ 134 by norm_num] at hO
  rw [show (2 : ℝ) ^ (-8 : ℤ) = 1 / 256 by norm_num, show (2 : ℝ) ^ (-13 : ℤ) = 1 / 8192 by norm_num,
    show (2 : ℝ) ^ (-133 : ℤ) = 1 / 2 ^ 133 by norm_num]
  have hPb : |P * b - w * b| ≤ 1 / 16384 * |w * b| := by
    rw [← sub_mul, abs_mul, abs_mul]; nlinarith [abs_nonneg b]
  have hPb2 : |P * b| ≤ (1 + 1 / 16384) * |w * b| := by
    have : |P * b| ≤ |w * b| + |P * b - w * b| := by
      have : P * b = w * b + (P * b - w * b) := by ring
      conv_lhs => rw [this]
      exact abs_add_le _ _
    linarith
  have hZw : |Z - w * b| ≤ (1 / 16384 + (1 + 1 / 16384) * (1 / 16777216)) * |w * b| + 1 / 2 ^ 150 := by
    have : |Z - w * b| ≤ |Z - P * b| + |P * b - w * b| := by
      have : Z - w * b = (Z - P * b) + (P * b - w * b) := by ring
      rw [this]; exact abs_add_le _ _
    nlinarith [abs_nonneg (w * b)]
  have hZ2 : |Z| ≤ |w * b| + |Z - w * b| := by
    have : Z = w * b + (Z - w * b) := by ring
    conv_lhs => rw [this]
    exact abs_add_le _ _
  have htri : |O - w * b| ≤ |O - Z| + |Z - w * b| := by
    have : O - w * b = (O - Z) + (Z - w * b) := by ring
    rw [this]; exact abs_add_le _ _
  nlinarith [abs_nonneg (w * b)]

/-- The product's room: `|P·b| ≤ (1 + 2^-14)·|w·b|`. -/
theorem pb_le {w b P : ℝ} (hP : |P - w| ≤ 2 ^ (-14 : ℤ) * |w|) :
    |P * b| ≤ (1 + 2 ^ (-14 : ℤ)) * |w * b| := by
  have hPb : |P * b - w * b| ≤ 2 ^ (-14 : ℤ) * |w * b| := by
    rw [← sub_mul, abs_mul, abs_mul]
    have := mul_le_mul_of_nonneg_right hP (abs_nonneg b)
    linarith
  have : |P * b| ≤ |w * b| + |P * b - w * b| := by
    have : P * b = w * b + (P * b - w * b) := by ring
    conv_lhs => rw [this]
    exact abs_add_le _ _
  linarith

/-- The rounding's room: `|Z| ≤ (1 + 2^-13)·|w·b| + 2^-150`. -/
theorem z_le {w b P Z : ℝ} (hP : |P - w| ≤ 2 ^ (-14 : ℤ) * |w|)
    (hZ : |Z - P * b| ≤ |P * b| * 2 ^ (-24 : ℤ) + 2 ^ (-150 : ℤ)) :
    |Z| ≤ (1 + 2 ^ (-13 : ℤ)) * |w * b| + 2 ^ (-150 : ℤ) := by
  have h1 := pb_le (b := b) hP
  rw [show (2 : ℝ) ^ (-14 : ℤ) = 1 / 16384 by norm_num] at h1
  rw [k24, k150] at hZ
  rw [show (2 : ℝ) ^ (-13 : ℤ) = 1 / 8192 by norm_num, k150]
  have : |Z| ≤ |P * b| + |Z - P * b| := by
    have : Z = P * b + (Z - P * b) := by ring
    conv_lhs => rw [this]
    exact abs_add_le _ _
  nlinarith [abs_nonneg (w * b)]

end Claims.SwigluFwd
