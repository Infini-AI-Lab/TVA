import Claim
import TVA.Proof

/-!
# `sigmoid_gate_mul_bf16`: the output of one lane

The sigmoid itself is the kit's (`Sigmoid.f32_of_bf16`: within `2^-16` of `σ(a)` for a gate
`a > -89`, `+0` below). The output: `bf16_cvt_near` (the rounding to `bfloat16` of a `float32`
value up to `2^118` beyond `bfloat16`'s largest finite value is finite, within one rounding: the
sigmoid the facts allow may exceed `1` by a few units in the last place, so `x·S` may exceed the
largest `bfloat16` slightly when `x` is that value), and `out_err` (the product and the rounding:
within `(2^-8 + 2^-14)·|v| + 2^-133` of the exact `v = x·sigmoid(a)`).
-/

namespace Claims.SigmoidGateMul

open TVA

/-! ## Constants -/

theorem k24 : (2 : ℝ) ^ (-24 : ℤ) = 1 / 16777216 := by norm_num
theorem k16 : (2 : ℝ) ^ (-16 : ℤ) = 1 / 65536 := by norm_num
theorem k150 : (2 : ℝ) ^ (-150 : ℤ) = 1 / 2 ^ 150 := by norm_num

/-! ## The rounding to `bfloat16` near its largest value -/

/-- A rational in `[2^127, 2^128)` has `Int.log 2` equal to `127`. -/
theorem log_127 {a : ℚ} (h1 : (2 : ℚ) ^ (127 : ℤ) ≤ a) (h2 : a < (2 : ℚ) ^ (128 : ℤ)) :
    Int.log 2 a = 127 := by
  have ha : 0 < a := lt_of_lt_of_le (by positivity) h1
  have := Format.le_log_of_le ha h1
  have := Format.log_lt_of_lt ha h2
  omega

/-- **No overflow just above the range**: a magnitude `a` with `maxVal < a ≤ maxVal + 2^118`
rounds (to nearest, without saturation) to a finite `bfloat16` magnitude. -/
theorem bf16_roundRat_fin (zs : Bool) {q : ℚ} (hgt : Format.bfloat16.maxVal < |q|)
    (hle : |q| ≤ Format.bfloat16.maxVal + 2 ^ 118) :
    Format.bfloat16.roundRat .rn false zs q < 2 ^ Format.bfloat16.width ∧
      Format.bfloat16.isFinite (Format.bfloat16.roundRat .rn false zs q) = true := by
  have hf := Format.bfloat16_regular
  have hmax : Format.bfloat16.maxVal = 255 * 2 ^ 120 := by rw [Format.bfloat16_maxVal]; norm_num
  rw [hmax] at hgt hle
  have hq0 : q ≠ 0 := by
    intro h; rw [h, abs_zero] at hgt; norm_num at hgt
  have ha : 0 < |q| := abs_pos.mpr hq0
  generalize hA : |q| = a at ha hgt hle
  have hlog : Int.log 2 a = 127 := log_127 (by
    have : (2 : ℚ) ^ (127 : ℤ) ≤ 255 * 2 ^ 120 := by norm_num
    linarith) (by
    have : (255 : ℚ) * 2 ^ 120 + 2 ^ 118 < (2 : ℚ) ^ (128 : ℤ) := by norm_num
    linarith)
  have hQ : Format.bfloat16.qexp a = 120 := by
    rw [Format.qexp_eq ha, hlog]
    have hm : Format.bfloat16.m = 7 := rfl
    have he : Format.bfloat16.emin = -126 := by decide
    rw [hm, he]; norm_num
  obtain ⟨hN, hQb, hsub⟩ := Format.roundSig_bounds (f := Format.bfloat16) .rn ha
  -- the rounded significand is at most `255`
  have herr := Format.roundSig_rn_err ha (Format.bfloat16.qexp a)
  rw [hQ] at herr
  have hN255 : (Format.roundSig .rn a 120 : ℚ) ≤ 255 := by
    have hp : (2 : ℚ) ^ (120 : ℤ) = 2 ^ 120 := by norm_num
    rw [hp] at herr
    have h1 := (abs_le.mp herr).2
    have h3 : (Format.roundSig .rn a 120 : ℚ) * 2 ^ 120 < 256 * 2 ^ 120 := by
      have : (255 : ℚ) * 2 ^ 120 + 2 ^ 118 + 2 ^ 120 / 2 < 256 * 2 ^ 120 := by norm_num
      linarith
    have h4 : (Format.roundSig .rn a 120 : ℚ) < 256 :=
      lt_of_mul_lt_mul_right h3 (by positivity)
    have h5 : Format.roundSig .rn a 120 < 256 := by exact_mod_cast h4
    have h6 : Format.roundSig .rn a 120 ≤ 255 := by omega
    exact_mod_cast h6
  have hno : (Format.roundSig .rn a (Format.bfloat16.qexp a) : ℚ) * (2 : ℚ) ^ (Format.bfloat16.qexp a) ≤
      Format.bfloat16.maxVal := by
    rw [hmax, hQ]
    have h2 : (0 : ℚ) ≤ (2 : ℚ) ^ (120 : ℤ) := by positivity
    have := mul_le_mul_of_nonneg_right hN255 h2
    calc _ ≤ (255 : ℚ) * (2 : ℚ) ^ (120 : ℤ) := this
      _ = 255 * 2 ^ 120 := by norm_num
  have hmag : Format.bfloat16.roundMag .rn false a =
      Format.bfloat16.pack (Format.roundSig .rn a (Format.bfloat16.qexp a)) (Format.bfloat16.qexp a) := by
    unfold Format.roundMag Format.encode; rw [Format.pow2_eq, ite_eq_left hno]
  have hle' := Format.pack_le_maxMag hf hN hQb hsub hno
  have hlt := hle'.trans_lt (Format.maxMag_lt hf)
  have hpat : Format.bfloat16.roundRat .rn false zs q = Format.bfloat16.setSign (decide (q < 0))
      (Format.bfloat16.pack (Format.roundSig .rn a (Format.bfloat16.qexp a)) (Format.bfloat16.qexp a)) := by
    rw [Format.roundRat_of_ne hq0, hA, hmag, Format.setSign_of_lt hlt]
    by_cases h : q < 0 <;> simp [h]
  rw [hpat]
  refine ⟨Format.setSign_lt _ _, ?_⟩
  rw [Format.isFinite_setSign]
  exact Format.isFinite_of_mag_le hf (by rw [Format.mag_of_lt hlt]; exact hle')

/-- **The rounding of a `float32` to `bfloat16`, up to `2^118` beyond the largest `bfloat16`**:
finite, within `|z|·2^-8 + 2^-134` of `z`. -/
theorem bf16_cvt_near {z : F32} (hz : z.isFinite = true)
    (hm : |z.toReal| ≤ 255 * 2 ^ 120 + 2 ^ 118) :
    (FloatV.cvt z : BF16).isFinite = true ∧
      |(FloatV.cvt z : BF16).toReal - z.toReal| ≤ |z.toReal| * 2 ^ (-8 : ℤ) + 2 ^ (-134 : ℤ) := by
  by_cases hin : |z.toReal| ≤ 255 * 2 ^ 120
  · obtain ⟨h1, h2⟩ := FloatV.cvt_err_real (g := Format.bfloat16) Format.bfloat16_regular hz
      (by rw [Format.bfloat16_maxVal_real]; linarith)
    rw [Format.bfloat16_u_real, Format.bfloat16_eta_real] at h2
    exact ⟨h1, h2⟩
  push Not at hin
  have hmax : (Format.bfloat16.maxVal : ℚ) = 255 * 2 ^ 120 := by
    rw [Format.bfloat16_maxVal]; norm_num
  have hq1 : Format.bfloat16.maxVal < |z.toRat| := by
    rw [hmax]
    have : ((255 * 2 ^ 120 : ℚ) : ℝ) < ((|z.toRat| : ℚ) : ℝ) := by
      push_cast; exact hin
    exact_mod_cast this
  have hq2 : |z.toRat| ≤ Format.bfloat16.maxVal + 2 ^ 118 := by
    rw [hmax]
    have : ((|z.toRat| : ℚ) : ℝ) ≤ ((255 * 2 ^ 120 + 2 ^ 118 : ℚ) : ℝ) := by
      push_cast; exact hm
    exact_mod_cast this
  obtain ⟨hlt, hfin⟩ := bf16_roundRat_fin (Format.binary32.sign z.pat) hq1 hq2
  have hc : (FloatV.cvt z : BF16) =
      FloatV.ofPat (Format.bfloat16.roundRat .rn false (Format.binary32.sign z.pat) z.toRat) := by
    unfold FloatV.cvt; rw [Format.cvt_of_finite _ .rn false hz]; rfl
  have hofin : (FloatV.cvt z : BF16).isFinite = true := by
    rw [hc, FloatV.isFinite_ofPat hlt]; exact hfin
  refine ⟨hofin, ?_⟩
  have herr := Format.roundRat_rn_err_of_finite Format.bfloat16_regular (by decide)
    (Format.binary32.sign z.pat) hfin
  rw [← FloatV.toRat_ofPat hlt, ← hc] at herr
  -- the result is finite, so at most `maxVal < |z|` in magnitude
  have hole : |(FloatV.cvt z : BF16).toReal| ≤ |z.toReal| := by
    have := FloatV.abs_toReal_le_maxVal Format.bfloat16_regular hofin
    rw [Format.bfloat16_maxVal_real] at this
    linarith
  have herr' : |(FloatV.cvt z : BF16).toReal - z.toReal| ≤
      |(FloatV.cvt z : BF16).toReal| * 2 ^ (-8 : ℤ) + 2 ^ (-134 : ℤ) := by
    have h1 : ((|(FloatV.cvt z : BF16).toRat - z.toRat| : ℚ) : ℝ) ≤
        ((|(FloatV.cvt z : BF16).toRat| * Format.bfloat16.u + Format.bfloat16.eta : ℚ) : ℝ) := by
      exact_mod_cast herr
    push_cast at h1
    rw [Format.bfloat16_u_real, Format.bfloat16_eta_real] at h1
    exact h1
  have hp : (0 : ℝ) ≤ 2 ^ (-8 : ℤ) := by positivity
  nlinarith [mul_le_mul_of_nonneg_right hole hp]

/-! ## The product and the rounding -/

/-- **The product and the rounding**: from `S` within `2^-16` of `σ > 0`, the product
`Z = fl(b·S)` and its `bfloat16` rounding `O` (`|O - Z| ≤ |Z|·2^-8 + 2^-134`) are within
`(2^-8 + 2^-14)·|b·σ| + 2^-133` of `b·σ`. -/
theorem out_err {b σ S Z O : ℝ} (hσ : 0 < σ) (hS : |S - σ| ≤ 2 ^ (-16 : ℤ) * σ)
    (hZ : |Z - b * S| ≤ |b * S| * 2 ^ (-24 : ℤ) + 2 ^ (-150 : ℤ))
    (hO : |O - Z| ≤ |Z| * 2 ^ (-8 : ℤ) + 2 ^ (-134 : ℤ)) :
    |O - b * σ| ≤ (2 ^ (-8 : ℤ) + 2 ^ (-14 : ℤ)) * |b * σ| + 2 ^ (-133 : ℤ) := by
  rw [k16] at hS
  rw [k24, k150] at hZ
  rw [show (2 : ℝ) ^ (-8 : ℤ) = 1 / 256 by norm_num, show (2 : ℝ) ^ (-134 : ℤ) = 1 / 2 ^ 134 by norm_num] at hO
  rw [show (2 : ℝ) ^ (-8 : ℤ) = 1 / 256 by norm_num, show (2 : ℝ) ^ (-14 : ℤ) = 1 / 16384 by norm_num,
    show (2 : ℝ) ^ (-133 : ℤ) = 1 / 2 ^ 133 by norm_num]
  have hdiff : |b * S - b * σ| ≤ 1 / 65536 * |b * σ| := by
    rw [← mul_sub, abs_mul, abs_mul, abs_of_pos hσ]; nlinarith [abs_nonneg b]
  have hbS : |b * S| ≤ (1 + 1 / 65536) * |b * σ| := by
    have : |b * S| ≤ |b * σ| + |b * S - b * σ| := by
      have : b * S = b * σ + (b * S - b * σ) := by ring
      conv_lhs => rw [this]
      exact abs_add_le _ _
    linarith
  have hZw : |Z - b * σ| ≤ (1 / 65536 + (1 + 1 / 65536) * (1 / 16777216)) * |b * σ| + 1 / 2 ^ 150 := by
    have : |Z - b * σ| ≤ |Z - b * S| + |b * S - b * σ| := by
      have : Z - b * σ = (Z - b * S) + (b * S - b * σ) := by ring
      rw [this]; exact abs_add_le _ _
    nlinarith [abs_nonneg (b * σ)]
  have hZ2 : |Z| ≤ |b * σ| + |Z - b * σ| := by
    have : Z = b * σ + (Z - b * σ) := by ring
    conv_lhs => rw [this]
    exact abs_add_le _ _
  have htri : |O - b * σ| ≤ |O - Z| + |Z - b * σ| := by
    have : O - b * σ = (O - Z) + (Z - b * σ) := by ring
    rw [this]; exact abs_add_le _ _
  nlinarith [abs_nonneg (b * σ)]

end Claims.SigmoidGateMul
