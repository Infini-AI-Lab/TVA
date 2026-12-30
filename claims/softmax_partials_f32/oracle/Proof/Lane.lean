import Proof.Consts

/-!
# One lane: `tl.exp` of the shifted value

`lane_exp`: for a finite `t` within `δ` of a real `D ≤ 2^-5` (the exact `y − m` of a lane), with
`δ ≤ 2^-4 + 2^-22·|D|`, `tl.exp(t)` is finite, at most `2` in magnitude, and within
`e^D·(1.1·δ + 4.4u + 2.2u·|D|) + 2^-140·(1 + 2^-20)` of `e^D`. Near the maximum (`|D| ≤ 2^16`)
from `Device.ExpF32.near_lin`; far from it (`D < −2^16`) from `Device.ExpF32.far`.

`lane_junk`: for `t = −∞` (`tl.exp` gives `+0`) or a finite `t ≤ −2^126`, `tl.exp(t)` is finite
and at most `2^-140·(1 + 2^-20)` in magnitude (`Softmax.exp_masked_lane`).

`div_negInf_pos` (`Device.DivF32InfDividend.negInf_div`) and `addRel_negInf`
(`FloatV.AddRel.negInf_add_f32`): a masked lane through the division by the temperature and the
fusable subtraction of the maximum.
-/

namespace Claims.SoftmaxPartials

open TVA

/-- `−∞ / t = −∞` for a finite positive `t`. -/
theorem div_negInf_pos {P : Platform} (hdiv : Device.DivF32InfDividend P) {t r : F32}
    (ht : t.isFinite = true) (hpos : 0 < t.toReal) (h : P.div .binary32 FloatV.negInf t r) :
    r = FloatV.negInf :=
  Device.DivF32InfDividend.negInf_div hdiv ht hpos h

/-- A fusable `−∞ + (−m)`, `|m| ≤ 2^20`: `−∞`, or a finite value at most `−2^126`. -/
theorem addRel_negInf {fusion : Bool} {m r : F32} (hm : m.isFinite = true)
    (hm20 : |m.toRat| ≤ 2 ^ 20) (h : AddRel fusion FloatV.negInf (FloatV.neg m) r) :
    r = FloatV.negInf ∨ (r.isFinite = true ∧ r.toReal ≤ -2 ^ 126) :=
  FloatV.AddRel.negInf_add_f32 (by rw [FloatV.isFinite_neg]; exact hm)
    (by rw [FloatV.toRat_neg, abs_neg]; exact hm20.trans (by norm_num)) h

set_option maxHeartbeats 1000000 in
/-- **A valid lane**: `tl.exp(t)` for a finite `t` within `δ` of `D`. -/
theorem lane_exp {P : Platform} (hexp : Device.ExpF32 P) {t e : F32} {D δ : ℝ}
    (ht : t.isFinite = true) (hδ0 : 0 ≤ δ) (htD : |t.toReal - D| ≤ δ)
    (hδ : δ ≤ 2 ^ (-4 : ℤ) + 2 ^ (-22 : ℤ) * |D|) (hD : D ≤ 2 ^ (-5 : ℤ))
    (he : P.math .exp .binary32 t e) :
    e.isFinite = true ∧ |e.toReal| ≤ 2 ∧
      |e.toReal - Real.exp D| ≤
        Real.exp D * (1.1 * δ + 4.4 * uR + 2.2 * uR * |D|) + 2 ^ (-140 : ℤ) * (1 + 2 ^ (-20 : ℤ)) := by
  have hED := Real.exp_pos D
  have hrho : 0 ≤ 1.1 * δ + 4.4 * uR + 2.2 * uR * |D| := by have := uR_pos; positivity
  by_cases hD16 : |D| ≤ 2 ^ 16
  · -- near the maximum: `Device.ExpF32.near_lin`
    have hδ12 : δ ≤ 1 / 12 := by
      have := mul_le_mul_of_nonneg_left hD16 (by positivity : (0 : ℝ) ≤ 2 ^ (-22 : ℤ))
      have e : (2 : ℝ) ^ (-4 : ℤ) + 2 ^ (-22 : ℤ) * 2 ^ 16 ≤ 1 / 12 := by norm_num
      generalize (2 : ℝ) ^ (-22 : ℤ) * 2 ^ 16 = K at this e
      generalize (2 : ℝ) ^ (-22 : ℤ) * |D| = K' at this hδ
      generalize (2 : ℝ) ^ (-4 : ℤ) = K'' at e hδ
      linarith
    have hD5 : D ≤ 1 / 32 := hD.trans_eq (by norm_num)
    obtain ⟨h1, h2⟩ := Device.ExpF32.near_lin hexp he ht htD hδ12 (by linarith)
    have hc : (11 / 10 * δ + 11 / 10 * (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * |D|)) * Real.exp D =
        Real.exp D * (1.1 * δ + 4.4 * uR + 2.2 * uR * |D|) := by
      unfold uR
      rw [show (2 : ℝ) ^ (-22 : ℤ) = 4 * 2 ^ (-24 : ℤ) by norm_num,
        show (2 : ℝ) ^ (-23 : ℤ) = 2 * 2 ^ (-24 : ℤ) by norm_num]
      ring
    rw [hc] at h2
    have h3 : (2 : ℝ) ^ (-140 : ℤ) ≤ 2 ^ (-140 : ℤ) * (1 + 2 ^ (-20 : ℤ)) := by norm_num
    refine ⟨h1, ?_, by linarith⟩
    -- `|e| ≤ e^D·(1 + ρ) + 2^-140 ≤ 2`
    have hE : Real.exp D ≤ 1 + 2 * (1 / 32) := by
      calc Real.exp D ≤ Real.exp (1 / 32) := Real.exp_le_exp.mpr hD5
        _ ≤ 1 + 2 * (1 / 32) := Softmax.exp_le_one_add_two_mul (by norm_num) (by norm_num)
    have hr1 : 1.1 * δ + 4.4 * uR + 2.2 * uR * |D| ≤ 1 / 4 := by
      have hu : uR * |D| ≤ 2 ^ (-24 : ℤ) * 2 ^ 16 := by
        unfold uR; exact mul_le_mul_of_nonneg_left hD16 (by positivity)
      have e : (2 : ℝ) ^ (-24 : ℤ) * 2 ^ 16 ≤ 1 / 100 := by norm_num
      have e2 : uR ≤ 1 / 100 := by unfold uR; norm_num
      generalize (2 : ℝ) ^ (-24 : ℤ) * 2 ^ 16 = K at hu e
      linarith
    have habs : |e.toReal| ≤ Real.exp D + |e.toReal - Real.exp D| := by
      have := abs_add_le (Real.exp D) (e.toReal - Real.exp D)
      rwa [add_sub_cancel, abs_of_pos hED] at this
    have h4 : Real.exp D * (1.1 * δ + 4.4 * uR + 2.2 * uR * |D|) ≤ Real.exp D * (1 / 4) :=
      mul_le_mul_of_nonneg_left hr1 hED.le
    have e5 : (2 : ℝ) ^ (-140 : ℤ) ≤ 1 / 100 := by norm_num
    generalize (2 : ℝ) ^ (-140 : ℤ) = c at h2 e5
    linarith
  · -- far below the maximum: `Device.ExpF32.far`, and `e^D` is tiny
    push Not at hD16
    have hDneg : D < -2 ^ 16 := by
      rcases le_or_gt 0 D with h0 | h0
      · rw [abs_of_nonneg h0] at hD16
        have : (2 : ℝ) ^ (-5 : ℤ) < 2 ^ 16 := by norm_num
        linarith
      · rw [abs_of_neg h0] at hD16; linarith
    have hDabs : |D| = -D := abs_of_neg (by linarith)
    have htle : t.toReal ≤ -2 ^ 15 := by
      have h1 := (abs_le.mp htD).2
      rw [hDabs] at hδ
      have h2 : (2 : ℝ) ^ (-22 : ℤ) * -D ≤ -D / 4 := by
        have : (2 : ℝ) ^ (-22 : ℤ) ≤ 1 / 4 := by norm_num
        nlinarith
      have h3 : (2 : ℝ) ^ (-4 : ℤ) ≤ 1 := by norm_num
      generalize (2 : ℝ) ^ (-22 : ℤ) = k at h2 hδ
      generalize (2 : ℝ) ^ (-4 : ℤ) = k' at h3 hδ
      linarith
    obtain ⟨h1, h2⟩ := Device.ExpF32.far hexp ht htle he
    have hEt : Real.exp D ≤ 2 ^ (-200 : ℤ) := by
      apply Softmax.exp_le_two_zpow
      have hl := Real.log_two_lt_d9
      have hl0 := Real.log_pos (by norm_num : (1 : ℝ) < 2)
      push_cast; nlinarith
    refine ⟨h1, h2.trans (by norm_num), ?_⟩
    have htri : |e.toReal - Real.exp D| ≤ |e.toReal| + Real.exp D := by
      have := abs_sub e.toReal (Real.exp D); rwa [abs_of_pos hED] at this
    have h4 := mul_nonneg hED.le hrho
    have e5 : (2 : ℝ) ^ (-140 : ℤ) + 2 ^ (-200 : ℤ) + 2 ^ (-200 : ℤ) ≤ 2 ^ (-140 : ℤ) * (1 + 2 ^ (-20 : ℤ)) := by
      norm_num
    generalize (2 : ℝ) ^ (-140 : ℤ) * (1 + 2 ^ (-20 : ℤ)) = c at *
    generalize (2 : ℝ) ^ (-140 : ℤ) = c1 at *
    generalize (2 : ℝ) ^ (-200 : ℤ) = c2 at *
    linarith

/-- **A masked lane**: `tl.exp(t)` for `t = −∞` or a finite `t ≤ −2^126`. -/
theorem lane_junk {P : Platform} (hexp : Device.ExpF32 P) (hninf : Device.ExpF32NegInf P)
    {t e : F32} (ht : t = FloatV.negInf ∨ (t.isFinite = true ∧ t.toReal ≤ -2 ^ 126))
    (he : P.math .exp .binary32 t e) :
    e.isFinite = true ∧ |e.toReal| ≤ 2 ^ (-140 : ℤ) * (1 + 2 ^ (-20 : ℤ)) := by
  obtain ⟨h1, h2⟩ := Softmax.exp_masked_lane hexp hninf ht he
  exact ⟨h1, h2.trans (by norm_num)⟩

end Claims.SoftmaxPartials
