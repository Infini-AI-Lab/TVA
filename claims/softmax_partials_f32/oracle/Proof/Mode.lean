import Proof.Block

/-!
# One lane in each mode

* `lane_notemp`: without temperatures, a finite logit `x ≤ m` (both at most `2^126`):
  `t = x − m` (IEEE) is within `δ = u·|D| + η` of `D = x − m`, and `lane_exp` applies.
* `div_lane`: with temperatures, `x / t` (`div.full.f32`) of a finite `x` by a finite `t > 0`
  with `|x/t| ≤ 2^16` is finite and within `2^-22·|y| + 2^-148` of `y = x/t`.
* `lane_temps`: the fusable `ŷ − m` of such a quotient `ŷ ≤ m` is within
  `δ = 3u·|D| + 10.01u·|y| + 2^-146` of `D = y − m`, and `lane_exp` applies.
-/

namespace Claims.SoftmaxPartials

open TVA

/-- The relative weight of one valid lane in `block_sum`. -/
noncomputable def rho (δ D : ℝ) : ℝ := 1.1 * δ + 4.4 * uR + 2.2 * uR * |D|

lemma rho_nonneg {δ D : ℝ} (h : 0 ≤ δ) : 0 ≤ rho δ D := by
  unfold rho; have := uR_pos; positivity

/-- **A lane without temperatures.** -/
theorem lane_notemp {P : Platform} (hexp : Device.ExpF32 P) {x m t e : F32}
    (hx : x.isFinite = true) (hm : m.isFinite = true) (hx126 : |x.toReal| ≤ 2 ^ 126)
    (hm126 : |m.toReal| ≤ 2 ^ 126) (hle : x.toReal ≤ m.toReal)
    (ht : FloatV.NaNEq (FloatV.sub x m) t) (he : P.math .exp .binary32 t e) :
    e.isFinite = true ∧ |e.toReal| ≤ 2 ∧
      |e.toReal - Real.exp (x.toReal - m.toReal)| ≤
        Real.exp (x.toReal - m.toReal) *
          rho (uR * |x.toReal - m.toReal| + etaR) (x.toReal - m.toReal) +
        2 ^ (-140 : ℤ) * (1 + 2 ^ (-20 : ℤ)) := by
  have hmv := b32_maxVal_ge
  have hdab : |x.toReal - m.toReal| ≤ ((Format.binary32.maxVal : ℚ) : ℝ) := by
    have : |x.toReal - m.toReal| ≤ |x.toReal| + |m.toReal| := abs_sub _ _
    have h2 : (2 : ℝ) ^ 126 + 2 ^ 126 = 2 ^ 127 := by norm_num
    linarith
  obtain ⟨hsubf, hsuberr⟩ := FloatV.sub_err_real b32_reg hx hm hdab
  rw [b32_u_cast, b32_eta_cast] at hsuberr
  obtain ⟨htf, -, htr⟩ := ht.exact_of_isFinite hsubf
  rw [← htr] at hsuberr
  set D := x.toReal - m.toReal with hD
  have hu := uR_pos
  have hη := etaR_pos
  have hδ : uR * |D| + etaR ≤ 2 ^ (-4 : ℤ) + 2 ^ (-22 : ℤ) * |D| := by
    have h1 : uR * |D| ≤ 2 ^ (-22 : ℤ) * |D| :=
      mul_le_mul_of_nonneg_right (by unfold uR; norm_num) (abs_nonneg _)
    have h2 : etaR ≤ 2 ^ (-4 : ℤ) := by unfold etaR; norm_num
    linarith
  have hD0 : D ≤ 2 ^ (-5 : ℤ) := by
    have : (0 : ℝ) ≤ 2 ^ (-5 : ℤ) := by positivity
    linarith
  exact lane_exp hexp htf (by positivity) (by rw [mul_comm]; exact hsuberr) hδ hD0 he

/-- **The default division** of a finite `x` by a finite `t > 0`, `|x/t| ≤ 2^16`. -/
theorem div_lane {P : Platform} (hdiv : Device.DivFull P) {x T v : F32}
    (hx : x.isFinite = true) (hT : T.isFinite = true) (hTpos : 0 < T.toReal)
    (hy : |x.toReal / T.toReal| ≤ 2 ^ 16) (h : P.div .binary32 x T v) :
    v.isFinite = true ∧
      |v.toReal - x.toReal / T.toReal| ≤ 2 ^ (-22 : ℤ) * |x.toReal / T.toReal| + 2 ^ (-148 : ℤ) := by
  have hT0 : T.toRat ≠ 0 := by
    intro h0
    rw [FloatV.toReal_eq, h0] at hTpos
    simp at hTpos
  have hy' := hy
  rw [FloatV.toReal_eq, FloatV.toReal_eq] at hy'
  have hq : |x.toRat / T.toRat| ≤ 2 ^ 126 := by
    have h1 : ((|x.toRat / T.toRat| : ℚ) : ℝ) ≤ 2 ^ 16 := by push_cast; exact hy'
    have h2 : ((|x.toRat / T.toRat| : ℚ) : ℝ) ≤ ((2 ^ 126 : ℚ) : ℝ) := by
      push_cast; linarith [show (2 : ℝ) ^ 16 ≤ 2 ^ 126 by norm_num]
    exact_mod_cast h2
  obtain ⟨hvf, hverr⟩ := hdiv x T v h hx hT hT0 hq
  refine ⟨hvf, ?_⟩
  have h3 : ((|v.toRat - x.toRat / T.toRat| : ℚ) : ℝ) ≤
      ((2 ^ (-22 : ℤ) * |x.toRat / T.toRat| + 2 ^ (-148 : ℤ) : ℚ) : ℝ) := by exact_mod_cast hverr
  rw [FloatV.toReal_eq, FloatV.toReal_eq, FloatV.toReal_eq]
  push_cast at h3
  exact h3

set_option maxHeartbeats 2000000 in
/-- **A lane with temperatures**: the quotient `ŷ` (within `2^-22·|y| + 2^-148` of `y`, `|y| ≤ 2^16`),
at most the finite max `m` (`|m| ≤ 2^17`), through the fusable subtraction and `tl.exp`. -/
theorem lane_temps {P : Platform} (hexp : Device.ExpF32 P) {fusion : Bool} {v m t e : F32} {y : ℝ}
    (hv : v.isFinite = true) (hvy : |v.toReal - y| ≤ 2 ^ (-22 : ℤ) * |y| + 2 ^ (-148 : ℤ))
    (hy : |y| ≤ 2 ^ 16) (hm : m.isFinite = true) (hm17 : |m.toReal| ≤ 2 ^ 17)
    (hle : v.toReal ≤ m.toReal)
    (ht : AddRel fusion v (FloatV.neg m) t) (he : P.math .exp .binary32 t e) :
    e.isFinite = true ∧ |e.toReal| ≤ 2 ∧
      |e.toReal - Real.exp (y - m.toReal)| ≤
        Real.exp (y - m.toReal) *
          rho (3 * uR * |y - m.toReal| + 10.01 * uR * |y| + 2 ^ (-146 : ℤ)) (y - m.toReal) +
        2 ^ (-140 : ℤ) * (1 + 2 ^ (-20 : ℤ)) := by
  have hu : uR = 1 / 16777216 := by unfold uR; norm_num
  have e22 : (2 : ℝ) ^ (-22 : ℤ) = 1 / 4194304 := by norm_num
  have e4 : (2 : ℝ) ^ (-4 : ℤ) = 1 / 16 := by norm_num
  have e5 : (2 : ℝ) ^ (-5 : ℤ) = 1 / 32 := by norm_num
  have hnm : (FloatV.neg m).isFinite = true := by
    have hn : (FloatV.neg m).pat = Format.neg _ m.pat :=
      FloatV.pat_ofPat (Format.neg_lt _)
    unfold FloatV.isFinite; rw [hn]
    unfold Format.neg
    rw [Format.isFinite_setSign]; exact hm
  have hnmv : (FloatV.neg m).toRat = -m.toRat := FloatV.toRat_neg m
  -- `|v| ≤ 2^17`
  have hvy' := hvy
  rw [e22] at hvy'
  generalize hc148 : (2 : ℝ) ^ (-148 : ℤ) = c148 at hvy'
  have hc148v : c148 ≤ 1 / 2 ^ 140 := by rw [← hc148]; norm_num
  have hc148p : 0 ≤ c148 := by rw [← hc148]; positivity
  have hvabs : |v.toReal| ≤ |y| + (1 / 4194304 * |y| + c148) := by
    have := abs_sub_abs_le_abs_sub v.toReal y
    linarith
  have hv17 : |v.toReal| ≤ 2 ^ 17 := by
    have : (1 : ℝ) / 4194304 * |y| ≤ 1 / 4194304 * 2 ^ 16 := by gcongr
    have h2 : (1 : ℝ) / 2 ^ 140 ≤ 1 := by norm_num
    linarith
  -- the fusable subtraction
  have hroomQ : |v.toRat| + |(FloatV.neg m).toRat| ≤
      Format.binary32.maxVal / 2 - 2 * Format.binary32.eta := by
    rw [hnmv, abs_neg]
    have h1 : ((|v.toRat| + |m.toRat| : ℚ) : ℝ) ≤ 2 ^ 18 := by
      push_cast
      rw [← FloatV.toReal_eq, ← FloatV.toReal_eq]
      linarith [show (2 : ℝ) ^ 17 + 2 ^ 17 = 2 ^ 18 by norm_num]
    have h2 : (|v.toRat| + |m.toRat| : ℚ) ≤ 2 ^ 18 := by exact_mod_cast h1
    rw [Format.binary32_maxVal, Format.binary32_eta]
    have h3 : (2 : ℚ) ^ 18 ≤ ((2 ^ 24 - 1) * 2 ^ 104) / 2 - 2 * 2 ^ (-150 : ℤ) := by norm_num
    linarith
  obtain ⟨htf, hterr⟩ := FloatV.AddRel.err b32_reg (by decide) (by rw [Format.binary32_u]; norm_num)
    ht hv hnm hroomQ
  rw [hnmv, abs_neg] at hterr
  have hterrR : |t.toReal - (v.toReal - m.toReal)| ≤ 3 * uR * (|v.toReal| + |m.toReal|) + 4 * etaR := by
    have h1 : ((|t.toRat - (v.toRat + -m.toRat)| : ℚ) : ℝ) ≤
        ((3 * Format.binary32.u * (|v.toRat| + |m.toRat|) + 4 * Format.binary32.eta : ℚ) : ℝ) := by
      exact_mod_cast hterr
    push_cast at h1
    rw [b32_u_cast, b32_eta_cast] at h1
    rw [FloatV.toReal_eq, FloatV.toReal_eq, FloatV.toReal_eq]
    rw [show ((t.toRat : ℝ) - ((v.toRat : ℝ) - (m.toRat : ℝ))) = (t.toRat : ℝ) - ((v.toRat : ℝ) + -(m.toRat : ℝ))
      by ring]
    exact h1
  set D := y - m.toReal with hD
  have hmabs : |m.toReal| ≤ |y| + |D| := by
    have := abs_sub_abs_le_abs_sub m.toReal y
    have h2 : |m.toReal - y| = |D| := by rw [hD, abs_sub_comm]
    linarith
  -- `δ`
  have hδ : |t.toReal - D| ≤ 3 * uR * |D| + 10.01 * uR * |y| + 2 ^ (-146 : ℤ) := by
    have h1 : |t.toReal - D| ≤ |t.toReal - (v.toReal - m.toReal)| + |v.toReal - y| := by
      have := abs_add_le (t.toReal - (v.toReal - m.toReal)) (v.toReal - y)
      rwa [show t.toReal - (v.toReal - m.toReal) + (v.toReal - y) = t.toReal - D by rw [hD]; ring] at this
    have h147 : c148 * (1 + 3 * uR) + 4 * etaR ≤ 2 ^ (-146 : ℤ) := by
      rw [← hc148, hu]; unfold etaR; norm_num
    rw [hu] at h147 ⊢
    rw [hu] at hterrR
    have hy0 := abs_nonneg y
    have hD0 := abs_nonneg D
    have k1 : 3 * (1 / 16777216 : ℝ) * (|v.toReal| + |m.toReal|) ≤
        3 * (1 / 16777216) * ((|y| + (1 / 4194304 * |y| + c148)) + (|y| + |D|)) := by
      gcongr
    generalize (2 : ℝ) ^ (-146 : ℤ) = c147 at *
    nlinarith
  have hD5 : D ≤ 2 ^ (-5 : ℤ) := by
    rw [e5]
    have h1 := (abs_le.mp hvy').1
    have : (1 : ℝ) / 4194304 * |y| ≤ 1 / 4194304 * 2 ^ 16 := by gcongr
    have h2 : (1 : ℝ) / 2 ^ 140 ≤ 0.001 := by norm_num
    rw [hD]; linarith
  have hδ4 : 3 * uR * |D| + 10.01 * uR * |y| + 2 ^ (-146 : ℤ) ≤ 2 ^ (-4 : ℤ) + 2 ^ (-22 : ℤ) * |D| := by
    rw [hu, e4, e22]
    have : 10.01 * (1 / 16777216 : ℝ) * |y| ≤ 10.01 * (1 / 16777216) * 2 ^ 16 := by gcongr
    have h2 : (2 : ℝ) ^ (-146 : ℤ) ≤ 0.001 := by norm_num
    have hD0 := abs_nonneg D
    nlinarith
  have hδ0 : 0 ≤ 3 * uR * |D| + 10.01 * uR * |y| + 2 ^ (-146 : ℤ) := by have := uR_pos; positivity
  exact lane_exp hexp htf hδ0 hδ hδ4 hD5 he

end Claims.SoftmaxPartials
