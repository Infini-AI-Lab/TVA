import Proof.Enc

/-!
# One lane: `tl.exp` of the shifted value

`lane_exp`: for a finite `t` within `δ` of a real `D ≤ 2^-5` (the exact `y − m` of a lane), with
`δ ≤ 2^-4 + 2^-22·|D|`, `tl.exp(t)` is finite, at most `2` in magnitude, and within
`e^D·(1.1·δ + 4.4u + 2.2u·|D|) + 2^-140·(1 + 2^-20)` of `e^D`. Near the maximum (`|D| ≤ 2^16`)
from `Device.ExpF32` at `X = |t|` and `|e^(t−D) − 1| ≤ δ(1 + δ)`; far from it (`D < −2^16`) both
`tl.exp(t)` and `e^D` are below `2^-140 + 2^-286`.

`lane_junk`: for `t = −∞` (`tl.exp` gives `+0`) or a finite `t ≤ −2^126`, `tl.exp(t)` is finite
and at most `2^-140·(1 + 2^-20)` in magnitude.
-/

namespace Claims.SoftmaxPartials

open TVA

/-- The platform's `exp` at `X = |τ|`, unpacked. -/
lemma exp_acc {P : Platform} (hexp : Device.ExpF32 P) {t e : F32} (ht : t.isFinite = true)
    (hroom : (1 + (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * |t.toReal|)) * Real.exp t.toReal
      + 2 ^ (-140 : ℤ) ≤ ((Format.binary32.maxVal : ℚ) : ℝ))
    (he : P.math .exp .binary32 t e) :
    e.isFinite = true ∧ |e.toReal - Real.exp t.toReal| ≤
      (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * |t.toReal|) * Real.exp t.toReal + 2 ^ (-140 : ℤ) := by
  obtain ⟨ref, href, h⟩ := hexp |t.toReal| (abs_nonneg _)
  simp only [MathFn.ref, Option.some.injEq] at href
  subst href
  have hdom : t.toReal ∈ Set.Icc (-|t.toReal|) |t.toReal| :=
    ⟨neg_abs_le _, le_abs_self _⟩
  have hr := h t e he ht hdom (by simp [MathFn.natDom])
    (by rw [abs_of_pos (Real.exp_pos _)]; exact hroom)
  rw [abs_of_pos (Real.exp_pos _)] at hr
  exact hr

/-- **Far below the maximum**: `tl.exp(t)` of a finite `t ≤ −2^15` is finite and at most
`2^-140 + 2^-200` in magnitude. -/
lemma exp_far {P : Platform} (hexp : Device.ExpF32 P) {t e : F32} (ht : t.isFinite = true)
    (hle : t.toReal ≤ -2 ^ 15) (he : P.math .exp .binary32 t e) :
    e.isFinite = true ∧ |e.toReal| ≤ 2 ^ (-140 : ℤ) + 2 ^ (-200 : ℤ) := by
  set τ := t.toReal with hτ
  set y := -τ with hy
  have hy15 : (2 : ℝ) ^ 15 ≤ y := by rw [hy]; linarith
  have hy0 : 0 ≤ y := le_trans (by positivity) hy15
  have hτy : τ = -y := by rw [hy]; ring
  have habs : |τ| = y := by rw [hτy, abs_neg, abs_of_nonneg hy0]
  have hfar := two_add_mul_exp_neg_le hy15
  have hE0 := (Real.exp_pos (-y)).le
  have hc : (1 + (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * y)) * Real.exp (-y) ≤ (2 + y) * Real.exp (-y) := by
    have h1 : (1 + ((2 : ℝ) ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * y)) ≤ 2 + y := by
      have h2 : (2 : ℝ) ^ (-22 : ℤ) ≤ 1 := by norm_num
      have h3 : (2 : ℝ) ^ (-23 : ℤ) * y ≤ y := by
        have : (2 : ℝ) ^ (-23 : ℤ) ≤ 1 := by norm_num
        nlinarith
      linarith
    exact mul_le_mul_of_nonneg_right h1 hE0
  have hroom : (1 + (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * |τ|)) * Real.exp τ + 2 ^ (-140 : ℤ) ≤
      ((Format.binary32.maxVal : ℚ) : ℝ) := by
    rw [habs, hτy]
    have := b32_maxVal_ge
    have h4 : (2 : ℝ) ^ (-287 : ℤ) + 2 ^ (-140 : ℤ) ≤ 2 ^ 127 := by
      have h1 : (2 : ℝ) ^ (-287 : ℤ) ≤ 1 := zpow_le_one_of_nonpos₀ (by norm_num) (by norm_num)
      have h2 : (2 : ℝ) ^ (-140 : ℤ) ≤ 1 := zpow_le_one_of_nonpos₀ (by norm_num) (by norm_num)
      have : (2 : ℝ) ≤ 2 ^ 127 := by norm_num
      linarith
    linarith
  obtain ⟨hef, herr⟩ := exp_acc hexp ht hroom he
  refine ⟨hef, ?_⟩
  rw [← hτ, habs, hτy] at herr
  have h1 : |e.toReal| ≤ Real.exp (-y) + |e.toReal - Real.exp (-y)| := by
    have := abs_add_le (Real.exp (-y)) (e.toReal - Real.exp (-y))
    rwa [add_sub_cancel, abs_of_nonneg hE0] at this
  have h2 : Real.exp (-y) + (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * y) * Real.exp (-y) =
      (1 + (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * y)) * Real.exp (-y) := by ring
  have h3 : (2 : ℝ) ^ (-287 : ℤ) ≤ 2 ^ (-200 : ℤ) := zpow_le_zpow_right₀ (by norm_num) (by norm_num)
  linarith

/-- `δ(1 + δ) ≤ 1.079·δ` and `e^δ`-type factors for `0 ≤ δ ≤ 0.079`. -/
lemma small_factor {δ : ℝ} (h0 : 0 ≤ δ) (h1 : δ ≤ 0.079) : δ * (1 + δ) ≤ 1.079 * δ := by nlinarith

set_option maxHeartbeats 2000000 in
/-- **A valid lane**: `tl.exp(t)` for a finite `t` within `δ` of `D`. -/
theorem lane_exp {P : Platform} (hexp : Device.ExpF32 P) {t e : F32} {D δ : ℝ}
    (ht : t.isFinite = true) (hδ0 : 0 ≤ δ) (htD : |t.toReal - D| ≤ δ)
    (hδ : δ ≤ 2 ^ (-4 : ℤ) + 2 ^ (-22 : ℤ) * |D|) (hD : D ≤ 2 ^ (-5 : ℤ))
    (he : P.math .exp .binary32 t e) :
    e.isFinite = true ∧ |e.toReal| ≤ 2 ∧
      |e.toReal - Real.exp D| ≤
        Real.exp D * (1.1 * δ + 4.4 * uR + 2.2 * uR * |D|) + 2 ^ (-140 : ℤ) * (1 + 2 ^ (-20 : ℤ)) := by
  have hu : uR = 1 / 16777216 := by unfold uR; norm_num
  have e4 : (2 : ℝ) ^ (-4 : ℤ) = 1 / 16 := by norm_num
  have e10 : (2 : ℝ) ^ (-5 : ℤ) = 1 / 32 := by norm_num
  have e22 : (2 : ℝ) ^ (-22 : ℤ) = 1 / 4194304 := by norm_num
  have e23 : (2 : ℝ) ^ (-23 : ℤ) = 1 / 8388608 := by norm_num
  have hED := Real.exp_pos D
  set τ := t.toReal with hτ
  rcases le_or_gt |D| (2 ^ 16) with hnear | hfar
  · -- near the maximum
    have hδ' := hδ
    rw [e4, e22] at hδ'
    have hD' := hD
    rw [e10] at hD'
    have hδs : δ ≤ 0.079 := by
      have : |D| / 4194304 ≤ 2 ^ 16 / 4194304 := by gcongr
      linarith
    have hτD := abs_le.mp htD
    have hτle : τ ≤ 0.12 := by linarith
    have hτabs : |τ| ≤ |D| + δ := by
      have := abs_sub_abs_le_abs_sub τ D
      linarith
    have ha : |τ| ≤ 2 ^ 17 := by linarith
    have hexp08 : Real.exp (0.12 : ℝ) ≤ 1.13 := by
      have := Real.exp_bound' (x := (0.12 : ℝ)) (by norm_num) (by norm_num) (n := 3) (by norm_num)
      norm_num [Finset.sum_range_succ, Nat.factorial] at this
      linarith
    have hexpτ : Real.exp τ ≤ 1.13 := le_trans (Real.exp_le_exp.mpr hτle) hexp08
    have hEτ0 := Real.exp_pos τ
    have hc : (2 : ℝ) ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * |τ| ≤ 0.01 := by
      rw [e22, e23]
      have : |τ| / 8388608 ≤ 2 ^ 17 / 8388608 := by gcongr
      linarith
    have hroom : (1 + (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * |τ|)) * Real.exp τ + 2 ^ (-140 : ℤ) ≤
        ((Format.binary32.maxVal : ℚ) : ℝ) := by
      have h2 : (1 + ((2 : ℝ) ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * |τ|)) * Real.exp τ ≤ (1 + 0.01) * 1.13 :=
        mul_le_mul (by linarith) hexpτ hEτ0.le (by norm_num)
      have := b32_maxVal_ge
      have h3 : (2 : ℝ) ^ (-140 : ℤ) ≤ 1 := zpow_le_one_of_nonpos₀ (by norm_num) (by norm_num)
      have h4 : (2 : ℝ) ≤ 2 ^ 127 := by norm_num
      generalize (1 + ((2 : ℝ) ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * |τ|)) * Real.exp τ = X at h2 ⊢
      generalize (2 : ℝ) ^ (-140 : ℤ) = a at h3 ⊢
      linarith
    obtain ⟨hef, herr⟩ := exp_acc hexp ht hroom he
    rw [← hτ] at herr
    generalize hA140 : (2 : ℝ) ^ (-140 : ℤ) = a140 at herr ⊢
    have ha140 : a140 ≤ 0.001 := by rw [← hA140]; norm_num
    have ha140' : 0 ≤ a140 := by rw [← hA140]; positivity
    -- `e^τ = e^D · e^(τ−D)`
    have hsplit : Real.exp τ = Real.exp D * Real.exp (τ - D) := by
      rw [← Real.exp_add]; ring_nf
    have hd1 : |τ - D| ≤ 1 := by linarith
    have hx := abs_exp_sub_one_le hd1
    have hx2 : |Real.exp (τ - D) - 1| ≤ 1.079 * δ := by
      have h1 : |τ - D| * (1 + |τ - D|) ≤ δ * (1 + δ) :=
        mul_le_mul htD (by linarith) (by positivity) hδ0
      have := small_factor hδ0 hδs
      linarith
    have hEτD : |Real.exp τ - Real.exp D| ≤ Real.exp D * (1.079 * δ) := by
      rw [hsplit, show Real.exp D * Real.exp (τ - D) - Real.exp D = Real.exp D * (Real.exp (τ - D) - 1)
        by ring, abs_mul, abs_of_pos hED]
      exact mul_le_mul_of_nonneg_left hx2 hED.le
    have hEτ' : Real.exp τ ≤ Real.exp D * 1.086 := by
      have h1 := (abs_le.mp hEτD).2
      have h2 : Real.exp D * (1.079 * δ) ≤ Real.exp D * 0.086 :=
        mul_le_mul_of_nonneg_left (by linarith) hED.le
      linarith
    have herr' : |e.toReal - Real.exp τ| ≤ 0.01 * Real.exp τ + a140 := by
      have := mul_le_mul_of_nonneg_right hc hEτ0.le
      rw [e22, e23] at herr this
      linarith
    have herr2 : |e.toReal - Real.exp τ| ≤ ((1 / 4194304 : ℝ) + 1 / 8388608 * |τ|) * Real.exp τ + a140 := by
      rw [e22, e23] at herr; exact herr
    refine ⟨hef, ?_, ?_⟩
    · have h1 : |e.toReal| ≤ Real.exp τ + |e.toReal - Real.exp τ| := by
        have := abs_add_le (Real.exp τ) (e.toReal - Real.exp τ)
        rwa [add_sub_cancel, abs_of_pos hEτ0] at this
      nlinarith
    · have h1 : |e.toReal - Real.exp D| ≤ |e.toReal - Real.exp τ| + |Real.exp τ - Real.exp D| := by
        have := abs_add_le (e.toReal - Real.exp τ) (Real.exp τ - Real.exp D)
        rwa [show e.toReal - Real.exp τ + (Real.exp τ - Real.exp D) = e.toReal - Real.exp D by ring]
          at this
      have hA : ((1 / 4194304 : ℝ) + 1 / 8388608 * |τ|) * Real.exp τ ≤
          (1 / 4194304 + 1 / 8388608 * (|D| + δ)) * (Real.exp D * 1.086) := by
        have h1 : (1 / 4194304 : ℝ) + 1 / 8388608 * |τ| ≤ 1 / 4194304 + 1 / 8388608 * (|D| + δ) := by
          linarith
        exact mul_le_mul h1 hEτ' hEτ0.le (by positivity)
      have hfin : (1 / 4194304 + 1 / 8388608 * (|D| + δ)) * (Real.exp D * 1.086) +
          Real.exp D * (1.079 * δ) ≤ Real.exp D * (1.1 * δ + 4.4 * uR + 2.2 * uR * |D|) := by
        rw [hu]
        have e1 : (1 / 4194304 + 1 / 8388608 * (|D| + δ)) * (Real.exp D * 1.086) +
            Real.exp D * (1.079 * δ) = Real.exp D * ((1 / 4194304 * 1.086) + (1 / 8388608 * 1.086) * |D| +
              (1 / 8388608 * 1.086 + 1.079) * δ) := by ring
        rw [e1]
        apply mul_le_mul_of_nonneg_left _ hED.le
        have hD0 := abs_nonneg D
        nlinarith
      have h20 : a140 ≤ a140 * (1 + 2 ^ (-20 : ℤ)) := by
        have : (0 : ℝ) ≤ a140 * 2 ^ (-20 : ℤ) := by positivity
        nlinarith
      linarith
  · -- far below the maximum: `D < −2^16`
    have hD' := hD
    rw [e10] at hD'
    have hDneg : D < -2 ^ 16 := by
      by_contra hc
      push Not at hc
      have h1 : |D| ≤ 2 ^ 16 := abs_le.mpr ⟨hc, by linarith⟩
      linarith
    have habsD : |D| = -D := abs_of_neg (by linarith)
    have hτle : τ ≤ -2 ^ 15 := by
      have h1 := (abs_le.mp htD).2
      have hδ' := hδ
      rw [habsD, e4, e22] at hδ'
      linarith
    obtain ⟨hef, he1⟩ := exp_far hexp ht hτle he
    have hED' : Real.exp D ≤ 2 ^ (-287 : ℤ) := by
      have := exp_neg_big (y := -D) (by linarith)
      rwa [neg_neg] at this
    have h2 : 0 ≤ Real.exp D * (1.1 * δ + 4.4 * uR + 2.2 * uR * |D|) := by
      have := uR_pos
      positivity
    have h1 : |e.toReal - Real.exp D| ≤ |e.toReal| + Real.exp D := by
      have := abs_sub (e.toReal) (Real.exp D)
      rwa [abs_of_pos hED] at this
    have h5 : (2 : ℝ) ^ (-287 : ℤ) ≤ 2 ^ (-200 : ℤ) := zpow_le_zpow_right₀ (by norm_num) (by norm_num)
    have h3 : (2 : ℝ) ^ (-140 : ℤ) + 2 ^ (-200 : ℤ) + 2 ^ (-200 : ℤ) ≤
        2 ^ (-140 : ℤ) * (1 + 2 ^ (-20 : ℤ)) := by norm_num
    have h4 : (2 : ℝ) ^ (-140 : ℤ) + 2 ^ (-200 : ℤ) ≤ 2 := by norm_num
    generalize (2 : ℝ) ^ (-140 : ℤ) * (1 + 2 ^ (-20 : ℤ)) = c at *
    generalize (2 : ℝ) ^ (-140 : ℤ) = a at *
    generalize (2 : ℝ) ^ (-287 : ℤ) = b at *
    generalize (2 : ℝ) ^ (-200 : ℤ) = b2 at *
    exact ⟨hef, by linarith, by linarith⟩

/-- **A masked or `−∞` lane**: `tl.exp` of `−∞` or of a finite value at most `−2^126`. -/
theorem lane_junk {P : Platform} (hexp : Device.ExpF32 P) (hninf : Device.ExpF32NegInf P)
    {t e : F32} (ht : t = FloatV.negInf ∨ (t.isFinite = true ∧ t.toReal ≤ -2 ^ 126))
    (he : P.math .exp .binary32 t e) :
    e.isFinite = true ∧ |e.toReal| ≤ 2 ^ (-140 : ℤ) * (1 + 2 ^ (-20 : ℤ)) := by
  rcases ht with h | ⟨hf, hle⟩
  · subst h
    have := hninf e he
    subst this
    refine ⟨FloatV.isFinite_ofPat_zero b32_reg, ?_⟩
    rw [FloatV.toReal_eq, FloatV.toRat_ofPat_zero]
    simp only [Rat.cast_zero, abs_zero]
    positivity
  · obtain ⟨hef, h1⟩ := exp_far hexp hf (by
      have : (2 : ℝ) ^ 15 ≤ 2 ^ 126 := by norm_num
      linarith) he
    refine ⟨hef, le_trans h1 ?_⟩
    norm_num

end Claims.SoftmaxPartials
