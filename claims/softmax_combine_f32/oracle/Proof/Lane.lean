import Proof.Consts

/-!
# One lane: `s · tl.exp(m − M)`

`lane_valid`: for a finite partial maximum `m ≤ M` (both at most `2^126` in magnitude) and a finite
partial sum `|s| ≤ 2^64`, the lane's `s · tl.exp(m − M)` is finite and within
`cA·|s|·e^d + cG·|s|·e^d·g + cS·|s| + η` of `s·e^d` (`d = m − M`, `g = M − m`). Near the maximum
(`g ≤ 2^16`) from the subtraction's rounding, `Device.ExpF32` at `X = |m − M|` and the product's
rounding; far from it (`g > 2^16`) every term but the absolute ones is below `2^-280`.

`lane_negInf`: for `m = −∞` the lane is `s · (+0)`, at most `η` in magnitude.
-/

namespace Claims.SoftmaxCombine

open TVA

/-- The relative constant of one lane, per unit of `|s|·e^d`. -/
noncomputable def cA : ℝ := 1.3 * 2 ^ (-22 : ℤ)

/-- The constant of one lane per unit of `|s|·e^d·g`. -/
noncomputable def cG : ℝ := 0.8 * 2 ^ (-22 : ℤ)

/-- The constant of one lane per unit of `|s|` (`tl.exp`'s absolute error). -/
noncomputable def cS : ℝ := 2 ^ (-140 : ℤ) * (1 + 2 ^ (-20 : ℤ))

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

set_option maxHeartbeats 2000000 in
/-- **A lane with a finite partial maximum.** -/
theorem lane_valid {P : Platform} (hexp : Device.ExpF32 P) {m M s t e p : F32}
    (hm : m.isFinite = true) (hM : M.isFinite = true)
    (hm126 : |m.toReal| ≤ 2 ^ 126) (hM126 : |M.toReal| ≤ 2 ^ 126) (hle : m.toReal ≤ M.toReal)
    (hs : s.isFinite = true) (hs64 : |s.toReal| ≤ 2 ^ 64)
    (ht : FloatV.NaNEq (FloatV.sub m M) t) (he : P.math .exp .binary32 t e)
    (hp : FloatV.NaNEq (FloatV.mul s e) p) :
    p.isFinite = true ∧
      |p.toReal - s.toReal * Real.exp (m.toReal - M.toReal)| ≤
        cA * |s.toReal| * Real.exp (m.toReal - M.toReal) +
        cG * |s.toReal| * Real.exp (m.toReal - M.toReal) * (M.toReal - m.toReal) +
        cS * |s.toReal| + etaR := by
  have hu := uR_pos
  have hη := etaR_pos
  have hmv := b32_maxVal_ge
  set a := m.toReal with ha
  set b := M.toReal with hb
  set g := b - a with hg
  have hg0 : 0 ≤ g := by rw [hg]; linarith
  -- the subtraction
  have hdab : |a - b| ≤ ((Format.binary32.maxVal : ℚ) : ℝ) := by
    have : |a - b| ≤ |a| + |b| := abs_sub _ _
    have h2 : (2 : ℝ) ^ 126 + 2 ^ 126 = 2 ^ 127 := by norm_num
    linarith
  obtain ⟨hsubf, hsuberr⟩ := FloatV.sub_err_real b32_reg hm hM hdab
  rw [b32_u_cast, b32_eta_cast] at hsuberr
  obtain ⟨htf, -, htr⟩ := ht.exact_of_isFinite hsubf
  set τ := t.toReal with hτ
  rw [← htr] at hsuberr
  have habsd : |a - b| = g := by rw [abs_sub_comm, hg, abs_of_nonneg hg0]
  rw [habsd] at hsuberr
  -- `δ = τ − d`
  have hδ : |τ - (a - b)| ≤ g * uR + etaR := hsuberr
  have hτle : τ ≤ etaR := by
    have := (abs_le.mp hδ).2
    have hgu : g * uR ≤ g := by
      have : uR ≤ 1 := by unfold uR; norm_num
      nlinarith
    linarith
  have hη1 : etaR ≤ 1 := by unfold etaR; norm_num
  have hexpτ : Real.exp τ ≤ 3 := by
    have h1 : Real.exp τ ≤ Real.exp 1 := Real.exp_le_exp.mpr (by linarith)
    have h2 := Real.exp_one_lt_d9
    linarith
  have hτe : |τ| * Real.exp τ ≤ 3 := by
    rcases le_or_gt τ 0 with h | h
    · rw [abs_of_nonpos h]
      have := mul_exp_neg_le_one (-τ)
      rw [neg_neg] at this; linarith
    · rw [abs_of_pos h]
      have h1 : τ ≤ 1 := by linarith
      nlinarith [Real.exp_pos τ]
  -- `tl.exp`
  have hroom : (1 + (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * |τ|)) * Real.exp τ + 2 ^ (-140 : ℤ) ≤
      ((Format.binary32.maxVal : ℚ) : ℝ) := by
    have e1 : (1 + (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * |τ|)) * Real.exp τ =
        (1 + 2 ^ (-22 : ℤ)) * Real.exp τ + 2 ^ (-23 : ℤ) * (|τ| * Real.exp τ) := by ring
    rw [e1]
    have h1 : (1 + (2 : ℝ) ^ (-22 : ℤ)) * Real.exp τ ≤ (1 + 2 ^ (-22 : ℤ)) * 3 :=
      mul_le_mul_of_nonneg_left hexpτ (by positivity)
    have h2 : (2 : ℝ) ^ (-23 : ℤ) * (|τ| * Real.exp τ) ≤ 2 ^ (-23 : ℤ) * 3 :=
      mul_le_mul_of_nonneg_left hτe (by positivity)
    have h3 : (1 + (2 : ℝ) ^ (-22 : ℤ)) * 3 + 2 ^ (-23 : ℤ) * 3 + 2 ^ (-140 : ℤ) ≤ 2 ^ 127 := by
      norm_num
    linarith
  obtain ⟨hef, heerr⟩ := exp_acc hexp htf hroom he
  rw [← hτ] at heerr
  set ε := e.toReal with hε
  have hEτ0 := (Real.exp_pos τ).le
  have he5 : |ε| ≤ 5 := by
    have h1 : |ε| ≤ Real.exp τ + |ε - Real.exp τ| := by
      have := abs_add_le (Real.exp τ) (ε - Real.exp τ)
      rwa [add_sub_cancel, abs_of_nonneg hEτ0] at this
    have e1 : (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * |τ|) * Real.exp τ =
        2 ^ (-22 : ℤ) * Real.exp τ + 2 ^ (-23 : ℤ) * (|τ| * Real.exp τ) := by ring
    rw [e1] at heerr
    have h2 : (2 : ℝ) ^ (-22 : ℤ) * Real.exp τ ≤ 2 ^ (-22 : ℤ) * 3 :=
      mul_le_mul_of_nonneg_left hexpτ (by positivity)
    have h3 : (2 : ℝ) ^ (-23 : ℤ) * (|τ| * Real.exp τ) ≤ 2 ^ (-23 : ℤ) * 3 :=
      mul_le_mul_of_nonneg_left hτe (by positivity)
    have h4 : (3 : ℝ) + 2 ^ (-22 : ℤ) * 3 + 2 ^ (-23 : ℤ) * 3 + 2 ^ (-140 : ℤ) ≤ 5 := by norm_num
    linarith
  -- the product
  set σ := s.toReal with hσ
  have hse : |σ * ε| ≤ ((Format.binary32.maxVal : ℚ) : ℝ) := by
    rw [abs_mul]
    have h1 : |σ| * |ε| ≤ 2 ^ 64 * 5 := mul_le_mul hs64 he5 (abs_nonneg _) (by positivity)
    have h2 : (2 : ℝ) ^ 64 * 5 ≤ 2 ^ 127 := by norm_num
    linarith
  obtain ⟨hmulf, hmulerr⟩ := FloatV.mul_err_real b32_reg hs hef hse
  rw [b32_u_cast, b32_eta_cast] at hmulerr
  obtain ⟨hpf, -, hpr⟩ := hp.exact_of_isFinite hmulf
  refine ⟨hpf, ?_⟩
  rw [hpr]
  set π := (FloatV.mul s e).toReal with hπ
  set E := Real.exp (a - b) with hE
  have hE0 : 0 < E := Real.exp_pos _
  have hS0 : 0 ≤ |σ| := abs_nonneg _
  -- `|p − s·e| ≤ u|s||e| + η`, so `|p − s·e^d| ≤ |s|·((1+u)|e − e^d| + u·e^d) + η`
  have hpe : |π - σ * E| ≤ |σ| * ((1 + uR) * |ε - E| + uR * E) + etaR := by
    have h1 : |π - σ * E| ≤ |π - σ * ε| + |σ| * |ε - E| := by
      have := abs_add_le (π - σ * ε) (σ * (ε - E))
      rw [abs_mul] at this
      rwa [show π - σ * ε + σ * (ε - E) = π - σ * E by ring] at this
    have h2 : |ε| ≤ E + |ε - E| := by
      have := abs_add_le E (ε - E)
      rwa [add_sub_cancel, abs_of_pos hE0] at this
    have h3 : |σ * ε| * uR ≤ |σ| * (E + |ε - E|) * uR := by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h2 hS0) hu.le
    have e1 : |σ| * ((1 + uR) * |ε - E| + uR * E) = |σ| * |ε - E| + |σ| * (E + |ε - E|) * uR := by
      ring
    rw [e1]
    linarith
  rcases le_or_gt g (2 ^ 16) with hgs | hgb
  · -- near the maximum
    have hδ0 : |τ - (a - b)| ≤ 2 ^ (-8 : ℤ) + etaR := by
      have h1 : g * uR ≤ 2 ^ 16 * uR := mul_le_mul_of_nonneg_right hgs hu.le
      have h2 : (2 : ℝ) ^ 16 * uR = 2 ^ (-8 : ℤ) := by unfold uR; norm_num
      linarith
    have hη0 : etaR ≤ 2 ^ (-150 : ℤ) := le_of_eq rfl
    set D := |τ - (a - b)| with hD
    have hD1 : D ≤ 1 := by
      have : (2 : ℝ) ^ (-8 : ℤ) + 2 ^ (-150 : ℤ) ≤ 1 := by norm_num
      linarith
    -- `e^τ = e^d·e^δ`
    have hsplit : Real.exp τ = E * Real.exp (τ - (a - b)) := by
      rw [hE, ← Real.exp_add]; ring_nf
    have hδe := abs_exp_sub_one_le hD1
    rw [← hD] at hδe
    have hρ : D * (1 + D) ≤ 0.004 := by
      have h1 : D * (1 + D) ≤ (2 ^ (-8 : ℤ) + 2 ^ (-150 : ℤ)) * (1 + (2 ^ (-8 : ℤ) + 2 ^ (-150 : ℤ))) :=
        mul_le_mul hδ0 (by linarith) (by positivity) (by positivity)
      have h2 : ((2 : ℝ) ^ (-8 : ℤ) + 2 ^ (-150 : ℤ)) * (1 + (2 ^ (-8 : ℤ) + 2 ^ (-150 : ℤ))) ≤ 0.004 := by
        norm_num
      exact le_trans h1 h2
    have hτE : |Real.exp τ - E| ≤ E * (D * (1 + D)) := by
      rw [hsplit, show E * Real.exp (τ - (a - b)) - E = E * (Real.exp (τ - (a - b)) - 1) by ring,
        abs_mul, abs_of_pos hE0]
      exact mul_le_mul_of_nonneg_left hδe hE0.le
    have hEτ : Real.exp τ ≤ 1.004 * E := by
      have := (abs_le.mp hτE).2
      have h2 : E * (D * (1 + D)) ≤ E * 0.004 := mul_le_mul_of_nonneg_left hρ hE0.le
      linarith
    have hτabs : |τ| ≤ g + D := by
      have h1 : |τ| ≤ |a - b| + |τ - (a - b)| := by
        have := abs_add_le (a - b) (τ - (a - b))
        rwa [add_sub_cancel] at this
      rw [habsd] at h1; exact h1
    -- `|e − e^d| ≤ α·E + β·g·E + 2^-140`
    have hDu : D ≤ g * uR + etaR := hδ
    have hD1' : D * (1 + D) ≤ 1.004 * (g * uR + etaR) := by
      have h1 : 1 + D ≤ 1.004 := by
        have h5 := hδ0
        unfold etaR at h5
        have : (2 : ℝ) ^ (-8 : ℤ) + 2 ^ (-150 : ℤ) ≤ 0.004 := by norm_num
        have h6 := le_trans h5 this
        linarith
      have h2 : D * (1 + D) ≤ D * 1.004 := mul_le_mul_of_nonneg_left h1 (abs_nonneg _)
      linarith
    have hee : |ε - E| ≤ 1.007 * 2 ^ (-22 : ℤ) * E + 0.76 * 2 ^ (-22 : ℤ) * (g * E) +
        2 ^ (-140 : ℤ) := by
      have h1 : |ε - E| ≤ |ε - Real.exp τ| + |Real.exp τ - E| := by
        have := abs_add_le (ε - Real.exp τ) (Real.exp τ - E)
        rwa [show ε - Real.exp τ + (Real.exp τ - E) = ε - E by ring] at this
      -- the `exp` part
      have h2 : (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * |τ|) * Real.exp τ ≤
          (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (g + D)) * (1.004 * E) :=
        mul_le_mul (by have := mul_le_mul_of_nonneg_left hτabs (show (0 : ℝ) ≤ 2 ^ (-23 : ℤ) by positivity); linarith)
          hEτ hEτ0 (by positivity)
      -- the subtraction part
      have h3 : E * (D * (1 + D)) ≤ E * (1.004 * (g * uR + etaR)) := mul_le_mul_of_nonneg_left hD1' hE0.le
      have h4 : (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (g + D)) * (1.004 * E) ≤
          (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (g + (2 ^ (-8 : ℤ) + 2 ^ (-150 : ℤ)))) * (1.004 * E) :=
        mul_le_mul_of_nonneg_right (by
          have := mul_le_mul_of_nonneg_left (show g + D ≤ g + (2 ^ (-8 : ℤ) + 2 ^ (-150 : ℤ)) by linarith)
            (show (0 : ℝ) ≤ 2 ^ (-23 : ℤ) by positivity)
          linarith) (by positivity)
      have hgE : 0 ≤ g * E := mul_nonneg hg0 hE0.le
      have e1 : (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (g + (2 ^ (-8 : ℤ) + 2 ^ (-150 : ℤ)))) * (1.004 * E) +
          E * (1.004 * (g * uR + etaR)) =
          ((2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (2 ^ (-8 : ℤ) + 2 ^ (-150 : ℤ))) * 1.004 + 1.004 * etaR) * E +
          (2 ^ (-23 : ℤ) * 1.004 + 1.004 * uR) * (g * E) := by ring
      have c1 : ((2 : ℝ) ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (2 ^ (-8 : ℤ) + 2 ^ (-150 : ℤ))) * 1.004 + 1.004 * etaR
          ≤ 1.007 * 2 ^ (-22 : ℤ) := by unfold etaR; norm_num
      have c2 : (2 : ℝ) ^ (-23 : ℤ) * 1.004 + 1.004 * uR ≤ 0.76 * 2 ^ (-22 : ℤ) := by unfold uR; norm_num
      have k1 := mul_le_mul_of_nonneg_right c1 hE0.le
      have k2 := mul_le_mul_of_nonneg_right c2 hgE
      generalize (2 : ℝ) ^ (-22 : ℤ) = w1 at *
      generalize (2 : ℝ) ^ (-23 : ℤ) = w2 at *
      generalize (2 : ℝ) ^ (-8 : ℤ) = w3 at *
      generalize (2 : ℝ) ^ (-150 : ℤ) = w4 at *
      generalize (2 : ℝ) ^ (-140 : ℤ) = w5 at *
      linarith
    -- assemble
    have hfin : (1 + uR) * |ε - E| + uR * E ≤ cA * E + cG * (E * g) + cS := by
      have h1 : (1 + uR) * |ε - E| ≤ (1 + uR) * (1.007 * 2 ^ (-22 : ℤ) * E +
          0.76 * 2 ^ (-22 : ℤ) * (g * E) + 2 ^ (-140 : ℤ)) := mul_le_mul_of_nonneg_left hee (by positivity)
      have hgE : 0 ≤ g * E := mul_nonneg hg0 hE0.le
      have e1 : (1 + uR) * (1.007 * 2 ^ (-22 : ℤ) * E + 0.76 * 2 ^ (-22 : ℤ) * (g * E) + 2 ^ (-140 : ℤ)) + uR * E
          = ((1 + uR) * (1.007 * 2 ^ (-22 : ℤ)) + uR) * E + ((1 + uR) * (0.76 * 2 ^ (-22 : ℤ))) * (g * E) +
            (1 + uR) * 2 ^ (-140 : ℤ) := by ring
      have c1 : (1 + uR) * (1.007 * 2 ^ (-22 : ℤ)) + uR ≤ cA := by unfold uR cA; norm_num
      have c2 : (1 + uR) * (0.76 * (2 : ℝ) ^ (-22 : ℤ)) ≤ cG := by unfold uR cG; norm_num
      have c3 : (1 + uR) * (2 : ℝ) ^ (-140 : ℤ) ≤ cS := by unfold uR cS; norm_num
      have k1 := mul_le_mul_of_nonneg_right c1 hE0.le
      have k2 := mul_le_mul_of_nonneg_right c2 hgE
      rw [show E * g = g * E by ring]
      generalize (2 : ℝ) ^ (-22 : ℤ) = w1 at *
      generalize (2 : ℝ) ^ (-23 : ℤ) = w2 at *
      generalize (2 : ℝ) ^ (-8 : ℤ) = w3 at *
      generalize (2 : ℝ) ^ (-150 : ℤ) = w4 at *
      generalize (2 : ℝ) ^ (-140 : ℤ) = w5 at *
      linarith
    have h1 := mul_le_mul_of_nonneg_left hfin hS0
    have e1 : |σ| * (cA * E + cG * (E * g) + cS) = cA * |σ| * E + cG * |σ| * E * g + cS * |σ| := by ring
    linarith
  · -- far below the maximum: everything but the absolute terms is negligible
    have hτneg : τ ≤ -2 ^ 15 := by
      have h1 := (abs_le.mp hδ).2
      have h2 : g * uR ≤ g / 4 := by
        have : uR ≤ 1 / 4 := by unfold uR; norm_num
        nlinarith
      have h3 : etaR ≤ 1 := hη1
      have h4 : (2 : ℝ) ^ 15 ≤ 3 * 2 ^ 16 / 4 - 1 := by norm_num
      have : a - b = -g := by rw [hg]; ring
      linarith
    set y := -τ with hy
    have hy15 : (2 : ℝ) ^ 15 ≤ y := by rw [hy]; linarith
    have hτy : |τ| = y := by rw [abs_of_neg (by linarith), hy]
    have hτy' : τ = -y := by rw [hy]; ring
    have hk := two_add_mul_exp_neg_le hy15
    have h287 : (2 : ℝ) ^ (-287 : ℤ) ≤ 2 ^ (-200 : ℤ) :=
      zpow_le_zpow_right₀ (by norm_num) (by norm_num)
    replace hk := le_trans hk h287
    have hey : |ε| ≤ 2 ^ (-200 : ℤ) + 2 ^ (-140 : ℤ) := by
      have h1 : |ε| ≤ Real.exp τ + |ε - Real.exp τ| := by
        have := abs_add_le (Real.exp τ) (ε - Real.exp τ)
        rwa [add_sub_cancel, abs_of_nonneg hEτ0] at this
      rw [hτy, hτy'] at heerr
      rw [hτy'] at h1
      have h2 : Real.exp (-y) + (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * y) * Real.exp (-y) ≤
          (2 + y) * Real.exp (-y) := by
        have h3 : (1 : ℝ) + (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * y) ≤ 2 + y := by
          have : (2 : ℝ) ^ (-23 : ℤ) * y ≤ y := by
            have : (2 : ℝ) ^ (-23 : ℤ) ≤ 1 := by norm_num
            nlinarith
          have : (2 : ℝ) ^ (-22 : ℤ) ≤ 1 := by norm_num
          linarith
        have := mul_le_mul_of_nonneg_right h3 (Real.exp_pos (-y)).le
        linarith
      linarith
    have hEg : E ≤ 2 ^ (-200 : ℤ) := by
      have : a - b = -g := by rw [hg]; ring
      rw [hE, this]
      exact le_trans (Real.exp_le_exp.mpr (by linarith)) (le_trans (exp_neg_big (y := g) (by linarith)) h287)
    have h1 : |π - σ * E| ≤ |π| + |σ| * E := by
      have := abs_sub (π) (σ * E)
      rwa [abs_mul, abs_of_pos hE0] at this
    have h2 : |π| ≤ (1 + uR) * (|σ| * |ε|) + etaR := by
      have := abs_add_le (σ * ε) (π - σ * ε)
      rw [add_sub_cancel, abs_mul] at this
      rw [abs_mul] at hmulerr
      nlinarith
    have h3 : |σ| * |ε| ≤ |σ| * (2 ^ (-200 : ℤ) + 2 ^ (-140 : ℤ)) := mul_le_mul_of_nonneg_left hey hS0
    have h4 : |σ| * E ≤ |σ| * 2 ^ (-200 : ℤ) := mul_le_mul_of_nonneg_left hEg hS0
    have h5 : (1 + uR) * (|σ| * |ε|) ≤ (1 + uR) * (|σ| * (2 ^ (-200 : ℤ) + 2 ^ (-140 : ℤ))) :=
      mul_le_mul_of_nonneg_left h3 (by positivity)
    have c1 : (1 + uR) * (2 ^ (-200 : ℤ) + 2 ^ (-140 : ℤ)) + 2 ^ (-200 : ℤ) ≤ cS := by
      unfold uR cS; norm_num
    have k1 := mul_le_mul_of_nonneg_left c1 hS0
    have hr0 : 0 ≤ cA * |σ| * E + cG * |σ| * E * g := by
      have : 0 ≤ cA := by unfold cA; positivity
      have : 0 ≤ cG := by unfold cG; positivity
      positivity
    have e1 : |σ| * ((1 + uR) * (2 ^ (-200 : ℤ) + 2 ^ (-140 : ℤ)) + 2 ^ (-200 : ℤ)) =
        (1 + uR) * (|σ| * (2 ^ (-200 : ℤ) + 2 ^ (-140 : ℤ))) + |σ| * 2 ^ (-200 : ℤ) := by ring
    have e2 : cS * |σ| = |σ| * cS := by ring
    linarith

/-- **A lane whose partial maximum is `−∞`** (and `M` finite): `s · tl.exp(−∞ − M) = s · (+0)`. -/
theorem lane_negInf {P : Platform} (hninf : Device.ExpF32NegInf P) {M s t e p : F32}
    (hM : M.isFinite = true) (hs : s.isFinite = true)
    (ht : FloatV.NaNEq (FloatV.sub FloatV.negInf M) t) (he : P.math .exp .binary32 t e)
    (hp : FloatV.NaNEq (FloatV.mul s e) p) :
    p.isFinite = true ∧ |p.toReal| ≤ etaR := by
  rw [FloatV.sub_negInf_left b32_ieee hM] at ht
  have ht' : t = FloatV.negInf := ht.eq negInf_isNaN32
  subst ht'
  have he' := hninf e he
  subst he'
  have hz := FloatV.isFinite_ofPat_zero (f := Format.binary32) b32_reg
  obtain ⟨hmf, hmerr⟩ := FloatV.mul_err_real b32_reg hs hz (by
    rw [FloatV.toReal_ofPat_zero, mul_zero, abs_zero]
    exact le_trans (by positivity) b32_maxVal_ge)
  rw [b32_eta_cast] at hmerr
  obtain ⟨hpf, -, hpr⟩ := hp.exact_of_isFinite hmf
  refine ⟨hpf, ?_⟩
  rw [hpr]
  simpa using hmerr

end Claims.SoftmaxCombine
