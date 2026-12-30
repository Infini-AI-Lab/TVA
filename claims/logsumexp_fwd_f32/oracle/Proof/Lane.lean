import Proof.Consts

/-!
# One lane: the float facts

* `scale_lane`: the product `x · scale₃₂` of a finite input with the scale's `float32` value is
  within `3u·|x·σ| + 5u` of `x·σ` (`σ` the host's double);
* `sub_valid_ieee`, `sub_valid_fused`: a lane's `v − m`, IEEE or fusable;
* `sub_masked_ieee`, `sub_masked_fused`: a masked lane's `−∞ − m` is `−∞`, or (fused) a finite
  value at most `−2^126` (`FloatV.AddRel.negInf_add_f32`).
-/

namespace Claims.LogsumexpFwd

open TVA

/-- `−∞` is not NaN. -/
lemma negInf_isNaN32 : (FloatV.negInf : F32).isNaN = false := FloatV.negInf_isNaN b32_ieee

/-- A finite `float32` is at most `2^128` in magnitude, as a real. -/
lemma abs_toReal_le {x : F32} (hx : x.isFinite = true) : |x.toReal| ≤ 2 ^ 128 := by
  have h := FloatV.abs_toRat_le_maxVal b32_reg hx
  have h2 : |x.toRat| ≤ (2 : ℚ) ^ 128 := le_trans h Format.binary32_maxVal_lt.le
  rw [FloatV.toReal_eq, ← Rat.cast_abs]
  exact_mod_cast h2

/-! ## The scale -/

/-- **A lane times the scale.** For a finite input `x` and a finite double `σ` with
`|σ| ≤ 2^126` and `|x·σ| ≤ 2^20`, the IEEE product with `hostF32 σ` is finite and within
`3u·|x·σ| + 5u` of `x·σ`. -/
lemma scale_lane {x : F32} {σ : F64} {v : F32} (hx : x.isFinite = true) (hσ : σ.isFinite = true)
    (hσ1 : |σ.toReal| ≤ 2 ^ 126) (hy : |x.toReal * σ.toReal| ≤ 2 ^ 20)
    (hv : FloatV.NaNEq (FloatV.mul x (FloatV.hostF32 σ)) v) :
    v.isFinite = true ∧ |v.toReal - x.toReal * σ.toReal| ≤
      3 * uR * |x.toReal * σ.toReal| + 5 * uR := by
  have hu := uR_pos
  have he := etaR_pos
  obtain ⟨hcf, hce⟩ := FloatV.hostF32_err_real hσ (le_trans hσ1 (by norm_num))
  set s := (FloatV.hostF32 σ : F32) with hsdef
  replace hce : |s.toReal - σ.toReal| ≤ |σ.toReal| * uR + etaR := by unfold uR etaR; linarith
  have hxabs := abs_toReal_le hx
  -- `|x·s − x·σ| ≤ u·|x·σ| + 4u`
  have hd1 : |x.toReal * s.toReal - x.toReal * σ.toReal| ≤ uR * |x.toReal * σ.toReal| + 4 * uR := by
    have e1 : x.toReal * s.toReal - x.toReal * σ.toReal = x.toReal * (s.toReal - σ.toReal) := by ring
    rw [e1, abs_mul]
    have h2 : |x.toReal| * |s.toReal - σ.toReal| ≤ |x.toReal| * (|σ.toReal| * uR + etaR) :=
      mul_le_mul_of_nonneg_left hce (abs_nonneg _)
    have h3 : |x.toReal| * etaR ≤ 2 ^ 128 * etaR := mul_le_mul_of_nonneg_right hxabs he.le
    have h4 : (2 : ℝ) ^ 128 * etaR = 4 * uR := by unfold etaR uR; norm_num
    have h5 : |x.toReal| * (|σ.toReal| * uR) = uR * |x.toReal * σ.toReal| := by rw [abs_mul]; ring
    nlinarith
  have hxs : |x.toReal * s.toReal| ≤ 2 ^ 21 := by
    have h1 : |x.toReal * s.toReal| ≤ |x.toReal * σ.toReal| +
        |x.toReal * s.toReal - x.toReal * σ.toReal| := by
      have := abs_add_le (x.toReal * σ.toReal) (x.toReal * s.toReal - x.toReal * σ.toReal)
      rwa [add_sub_cancel] at this
    have h2 : uR * |x.toReal * σ.toReal| ≤ uR * 2 ^ 20 := mul_le_mul_of_nonneg_left hy hu.le
    have h3 : uR * 2 ^ 20 + 4 * uR ≤ 1 := by unfold uR; norm_num
    nlinarith
  have hxsmax : |x.toReal * s.toReal| ≤ ((Format.binary32.maxVal : ℚ) : ℝ) := by
    have := b32_maxVal_ge; linarith [show (2 : ℝ) ^ 21 ≤ 2 ^ 127 by norm_num]
  obtain ⟨hmf, hme⟩ := FloatV.mul_err_real b32_reg hx hcf hxsmax
  rw [b32_u_cast, b32_eta_cast] at hme
  obtain ⟨hvf, -, hvr⟩ := FloatV.NaNEq.exact_of_isFinite hv hmf
  refine ⟨hvf, ?_⟩
  rw [hvr]
  have hsplit : |(FloatV.mul x s).toReal - x.toReal * σ.toReal| ≤
      |(FloatV.mul x s).toReal - x.toReal * s.toReal| +
        |x.toReal * s.toReal - x.toReal * σ.toReal| := by
    have := abs_add_le ((FloatV.mul x s).toReal - x.toReal * s.toReal)
      (x.toReal * s.toReal - x.toReal * σ.toReal)
    rwa [show (FloatV.mul x s).toReal - x.toReal * s.toReal +
      (x.toReal * s.toReal - x.toReal * σ.toReal) =
      (FloatV.mul x s).toReal - x.toReal * σ.toReal by ring] at this
  have hxs2 : |x.toReal * s.toReal| ≤ |x.toReal * σ.toReal| + uR * |x.toReal * σ.toReal| + 4 * uR := by
    have := abs_add_le (x.toReal * σ.toReal) (x.toReal * s.toReal - x.toReal * σ.toReal)
    rw [add_sub_cancel] at this
    linarith
  have hy0 := abs_nonneg (x.toReal * σ.toReal)
  have hq1 : |x.toReal * s.toReal| * uR ≤
      (|x.toReal * σ.toReal| + uR * |x.toReal * σ.toReal| + 4 * uR) * uR :=
    mul_le_mul_of_nonneg_right hxs2 hu.le
  have hsmall : uR * uR * |x.toReal * σ.toReal| ≤ uR * |x.toReal * σ.toReal| := by
    have : uR * uR ≤ uR := by nlinarith [uR_le]
    exact mul_le_mul_of_nonneg_right this hy0
  have hsmall2 : 4 * uR * uR + etaR ≤ uR := by unfold uR etaR; norm_num
  nlinarith

/-! ## The subtraction of a valid lane -/

/-- `v − m` with IEEE rounding, finite operands. -/
lemma sub_valid_ieee {v mx s : F32} (hv : v.isFinite = true) (hm : mx.isFinite = true)
    (hroom : |v.toReal - mx.toReal| ≤ 2 ^ 127) (hs : FloatV.NaNEq (FloatV.sub v mx) s) :
    s.isFinite = true ∧ |s.toReal - (v.toReal - mx.toReal)| ≤
      uR * |v.toReal - mx.toReal| + etaR := by
  obtain ⟨hsf, he⟩ := hs.sub_err_f32 hv hm (le_of_le_of_eq hroom (by norm_num))
  exact ⟨hsf, by unfold uR etaR; exact he⟩

/-- `v − m` that a product may feed (`AddRel`), finite operands. -/
lemma sub_valid_fused {b : Bool} {v mx s : F32} (hv : v.isFinite = true) (hm : mx.isFinite = true)
    (hroom : |v.toReal| + |mx.toReal| ≤ 2 ^ 126) (hs : AddRel b v (FloatV.neg mx) s) :
    s.isFinite = true ∧ |s.toReal - (v.toReal - mx.toReal)| ≤
      3 * uR * (|v.toReal| + |mx.toReal|) + 4 * etaR := by
  have hnf : (FloatV.neg mx).isFinite = true := by rw [FloatV.isFinite_neg]; exact hm
  obtain ⟨hf, he⟩ := FloatV.AddRel.err_f32 hs hv hnf
    (by rw [FloatV.toReal_neg, abs_neg]; exact le_of_le_of_eq hroom (by norm_num))
  rw [FloatV.toReal_neg, abs_neg, ← sub_eq_add_neg,
    show (2 : ℝ) ^ (-148 : ℤ) = 4 * 2 ^ (-150 : ℤ) by norm_num] at he
  exact ⟨hf, by unfold uR etaR; exact he⟩

/-! ## The subtraction of a masked lane -/

/-- `−∞ − m` with IEEE rounding is `−∞` (`m` finite). -/
lemma sub_masked_ieee {mx s : F32} (hm : mx.isFinite = true)
    (hs : FloatV.NaNEq (FloatV.sub FloatV.negInf mx) s) : s = FloatV.negInf := by
  rw [FloatV.sub_negInf_left b32_ieee hm] at hs
  exact hs.eq negInf_isNaN32

/-- `−∞ − m` that a product may feed (`AddRel`): `−∞`, or a finite value at most `−2^126`
(`m` finite, `|m| ≤ 2^120`). -/
lemma sub_masked_fused {b : Bool} {mx s : F32} (hm : mx.isFinite = true)
    (hm1 : |mx.toReal| ≤ 2 ^ 120) (hs : AddRel b FloatV.negInf (FloatV.neg mx) s) :
    s = FloatV.negInf ∨ (s.isFinite = true ∧ s.toReal ≤ -2 ^ 126) := by
  refine FloatV.AddRel.negInf_add_f32 (by rw [FloatV.isFinite_neg]; exact hm) ?_ hs
  rw [FloatV.toRat_neg, abs_neg]
  have : ((|mx.toRat| : ℚ) : ℝ) ≤ 2 ^ 120 := by rw [Rat.cast_abs, ← FloatV.toReal_eq]; exact hm1
  exact_mod_cast this

end Claims.LogsumexpFwd
