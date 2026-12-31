import TVA.Proof.Float.Sum
import TVA.Proof.Float.ExpBounds
import TVA.Device.Sm90
import Mathlib.Analysis.Complex.ExponentialBounds

/-!
# The device facts on `float32`, unpacked

The facts of `TVA.Device.Sm90` state an accuracy behind `∃ ref, fn.ref = some ref ∧ …`
(`Device.MathAcc`) or in `ℚ` (`Device.DivAcc`), with a domain, the function's natural domain and
a room condition. The lemmas here unpack each fact once, on real values, with the reference
function written in and the room discharged where it always holds; they are named after the fact,
so `hP.expF32.apply …` reads as the fact applied:

* `Device.ExpF32.apply` (a bound `X ≥ |x|`, room as a hypothesis), `ExpF32.apply_le88` (`x ≤ 88`:
  no room hypothesis), `ExpF32.far` (`x ≤ −2^15`: the result is at most `2^-140 + 2^-200`);
* `Device.DivFull.apply` (`|x/y| ≤ 2^126`), `Device.RsqrtF32.apply` (`x ≥ 2^-126`),
  `Device.SqrtF32.apply` (`x = 0` or `x ≥ 2^-126`), `Device.LogF32.apply` (`x > 0`),
  `Device.Exp2F32.apply` (room as a hypothesis), `Exp2F32.apply_le127` (`x ≤ 127`);
* `Device.ExpF32.near` (an argument `t` within `δ` of a real `D`: the error against `e^D`),
  `ExpF32.near_lin` (the same, linear in `δ ≤ 1/12`);
* `Device.DivF32InfDividend.negInf_div`: `−∞ / y = −∞` for a finite `y > 0`;
* `Device.Log2F32.apply` (`x > 0`); `Device.ExpF32.lt_89_of_exp_le`, `ExpF32.lt_89_of_room` (an
  exponential that fits `float32`, or `ExpF32.apply`'s room, has an argument below `89`);
  `Device.DivFull.apply_rat` (the fact in `ℚ`), `DivFull.sign_rat` (the result keeps the quotient's
  sign), `DivFull.recip` (`1 / s` for `|s| ≥ 2^-126`: error and sign);
* `Device.SumDepth.sumBound_le`: a float reduction over `n ≤ 2^k` positions has a tree of depth
  at most `k`.

Each gives `r.isFinite = true ∧ |r.toReal − ref x| ≤ rel·|ref x| + abs` with the fact's constants.
-/
namespace TVA.Device

/-- **The depth of a float reduction's tree** from `Device.SumDepth`: over `n ≤ 2^k` positions,
`tl.sumBound P n ≤ k`. -/
theorem SumDepth.sumBound_le {P : Platform} (h : Device.SumDepth P) {n k : ℕ} (hn : n ≤ 2 ^ k) :
    tl.sumBound P n ≤ k := by
  have h1 : Nat.clog 2 n ≤ k := Nat.clog_le_of_le_pow hn
  unfold tl.sumBound
  exact max_le ((h n).trans h1) h1

/-- **`tl.exp` on `float32`, unpacked** (`Device.ExpF32` at a bound `X ≥ |x|`): with room, the
result is finite and within `(2^-22 + 2^-23·X)·e^x + 2^-140` of `e^x`. -/
theorem ExpF32.apply {P : Platform} (h : Device.ExpF32 P) {x r : F32}
    (hr : P.math .exp .binary32 x r) (hx : x.isFinite = true) {X : ℝ} (hX : |x.toReal| ≤ X)
    (hroom : (1 + (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * X)) * Real.exp x.toReal + 2 ^ (-140 : ℤ) ≤
      ((Format.binary32.maxVal : ℚ) : ℝ)) :
    r.isFinite = true ∧ |r.toReal - Real.exp x.toReal| ≤
      (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * X) * Real.exp x.toReal + 2 ^ (-140 : ℤ) := by
  obtain ⟨ref, href, hacc⟩ := h X ((abs_nonneg _).trans hX)
  simp only [MathFn.ref, Option.some.injEq] at href
  subst href
  have he := Real.exp_pos x.toReal
  have hr' := hacc x r hr hx (abs_le.mp hX) (by simp [MathFn.natDom])
    (by rw [abs_of_pos he]; exact hroom)
  rwa [abs_of_pos he] at hr'

/-- **`tl.exp` on `float32` for an argument at most `88`**: the room of `Device.ExpF32` holds, so
the result is finite and within `(2^-22 + 2^-23·X)·e^x + 2^-140` of `e^x`, for any `X ≥ |x|`. -/
theorem ExpF32.apply_le88 {P : Platform} (h : Device.ExpF32 P) {x r : F32}
    (hr : P.math .exp .binary32 x r) (hx : x.isFinite = true) (h88 : x.toReal ≤ 88)
    {X : ℝ} (hX : |x.toReal| ≤ X) :
    r.isFinite = true ∧ |r.toReal - Real.exp x.toReal| ≤
      (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * X) * Real.exp x.toReal + 2 ^ (-140 : ℤ) := by
  have he := Real.exp_pos x.toReal
  have hroom : (1 + (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * |x.toReal|)) * Real.exp x.toReal +
      2 ^ (-140 : ℤ) ≤ ((Format.binary32.maxVal : ℚ) : ℝ) := by
    rw [Format.binary32_maxVal_real]
    rcases le_total 0 x.toReal with h0 | h0
    · rw [abs_of_nonneg h0]
      have hl := Real.log_two_gt_d9
      have h1 : Real.exp x.toReal ≤ (2 : ℝ) ^ (127 : ℤ) :=
        Softmax.exp_le_two_zpow (by push_cast; nlinarith)
      have h2 : 1 + ((2 : ℝ) ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * x.toReal) ≤ 3 / 2 := by
        have : (2 : ℝ) ^ (-23 : ℤ) * x.toReal ≤ 2 ^ (-23 : ℤ) * 88 :=
          mul_le_mul_of_nonneg_left h88 (by positivity)
        have e1 : (2 : ℝ) ^ (-23 : ℤ) * 88 ≤ 1 / 4 := by norm_num
        have e2 : (2 : ℝ) ^ (-22 : ℤ) ≤ 1 / 4 := by norm_num
        linarith
      have h3 := mul_le_mul h2 h1 he.le (by norm_num)
      have e3 : (3 / 2 : ℝ) * 2 ^ (127 : ℤ) + 2 ^ (-140 : ℤ) ≤ (2 ^ 24 - 1) * 2 ^ 104 := by norm_num
      exact le_trans (add_le_add h3 le_rfl) e3
    · rw [abs_of_nonpos h0]
      have h1 : Real.exp x.toReal ≤ 1 := Real.exp_le_one_iff.mpr h0
      have h2 : (-x.toReal) * Real.exp x.toReal ≤ 1 := by
        have := Softmax.mul_exp_neg_le_one (-x.toReal); rwa [neg_neg] at this
      have e : (1 + ((2 : ℝ) ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * -x.toReal)) * Real.exp x.toReal =
          (1 + 2 ^ (-22 : ℤ)) * Real.exp x.toReal + 2 ^ (-23 : ℤ) * ((-x.toReal) * Real.exp x.toReal) := by
        ring
      rw [e]
      have h3 : (1 + (2 : ℝ) ^ (-22 : ℤ)) * Real.exp x.toReal ≤ (1 + 2 ^ (-22 : ℤ)) * 1 :=
        mul_le_mul_of_nonneg_left h1 (by positivity)
      have h4 : (2 : ℝ) ^ (-23 : ℤ) * ((-x.toReal) * Real.exp x.toReal) ≤ 2 ^ (-23 : ℤ) * 1 :=
        mul_le_mul_of_nonneg_left h2 (by positivity)
      have e3 : (1 + (2 : ℝ) ^ (-22 : ℤ)) * 1 + 2 ^ (-23 : ℤ) * 1 + 2 ^ (-140 : ℤ) ≤
          (2 ^ 24 - 1) * 2 ^ 104 := by norm_num
      linarith
  obtain ⟨h1, h2⟩ := h.apply hr hx (le_refl _) hroom
  refine ⟨h1, h2.trans ?_⟩
  have : (2 : ℝ) ^ (-23 : ℤ) * |x.toReal| ≤ 2 ^ (-23 : ℤ) * X :=
    mul_le_mul_of_nonneg_left hX (by positivity)
  have := mul_le_mul_of_nonneg_right this he.le
  nlinarith

/-- **`tl.exp` far below zero**: for a finite `t ≤ −2^15`, the result is finite and at most
`2^-140 + 2^-200` in magnitude. -/
theorem ExpF32.far {P : Platform} (h : Device.ExpF32 P) {t e : F32} (ht : t.isFinite = true)
    (hle : t.toReal ≤ -2 ^ 15) (he : P.math .exp .binary32 t e) :
    e.isFinite = true ∧ |e.toReal| ≤ 2 ^ (-140 : ℤ) + 2 ^ (-200 : ℤ) := by
  obtain ⟨h1, h2⟩ := h.apply_le88 he ht (by linarith) (le_refl _)
  refine ⟨h1, ?_⟩
  set y := -t.toReal with hy
  have hy15 : (2 : ℝ) ^ 15 ≤ y := by linarith
  have habs : |t.toReal| = y := by rw [abs_of_neg (by linarith), hy]
  have ht' : t.toReal = -(y / 2) + -(y / 2) := by rw [hy]; ring
  set E := Real.exp (-(y / 2)) with hE
  have hE0 : 0 < E := Real.exp_pos _
  have hexp : Real.exp t.toReal = E * E := by rw [ht', Real.exp_add]
  have hk : (y / 2) * E ≤ 1 := Softmax.mul_exp_neg_le_one _
  have hsmall : E ≤ (2 : ℝ) ^ (-(202 : ℕ) : ℤ) :=
    Softmax.exp_neg_le_two_zpow (by push_cast; linarith)
  have hE1 : E ≤ 1 := hsmall.trans (by norm_num)
  rw [habs, hexp] at h2
  have h3 : |e.toReal| ≤ E * E + |e.toReal - E * E| := by
    have := abs_add_le (E * E) (e.toReal - E * E)
    rwa [add_sub_cancel, abs_of_pos (mul_pos hE0 hE0)] at this
  -- `(1 + 2^-22 + 2^-23·y)·E² ≤ 2·E`
  have h4 : (1 + (2 : ℝ) ^ (-22 : ℤ)) * (E * E) ≤ (1 + 2 ^ (-22 : ℤ)) * E :=
    mul_le_mul_of_nonneg_left (by nlinarith) (by positivity)
  have h5 : (2 : ℝ) ^ (-23 : ℤ) * y * (E * E) ≤ 2 ^ (-22 : ℤ) * E := by
    have : y * E ≤ 2 := by linarith
    have e : (2 : ℝ) ^ (-23 : ℤ) * y * (E * E) = 2 ^ (-23 : ℤ) * (y * E) * E := by ring
    rw [e]
    have := mul_le_mul_of_nonneg_left this (by positivity : (0 : ℝ) ≤ 2 ^ (-23 : ℤ))
    have := mul_le_mul_of_nonneg_right this hE0.le
    have e2 : (2 : ℝ) ^ (-23 : ℤ) * 2 = 2 ^ (-22 : ℤ) := by norm_num
    nlinarith
  have h6 : (2 : ℝ) * E ≤ 2 ^ (-200 : ℤ) := by
    have : (2 : ℝ) * 2 ^ (-(202 : ℕ) : ℤ) ≤ 2 ^ (-200 : ℤ) := by norm_num
    linarith
  have h7 : (1 + (2 : ℝ) ^ (-22 : ℤ)) * E + 2 ^ (-22 : ℤ) * E ≤ 2 * E := by
    have : (1 + (2 : ℝ) ^ (-22 : ℤ)) + 2 ^ (-22 : ℤ) ≤ 2 := by norm_num
    nlinarith
  nlinarith

/-- `|e^s − 1| ≤ e^δ − 1` for `|s| ≤ δ`. -/
private theorem abs_exp_sub_one_le_exp_sub_one {s δ : ℝ} (h : |s| ≤ δ) :
    |Real.exp s - 1| ≤ Real.exp δ - 1 := by
  rcases le_total 0 s with h0 | h0
  · rw [abs_of_nonneg (by linarith [Real.one_le_exp h0])]
    have := Real.exp_le_exp.mpr ((le_abs_self s).trans h); linarith
  · rw [abs_of_nonpos (by linarith [Real.exp_le_one_iff.mpr h0])]
    have h1 : Real.exp s * Real.exp (-s) = 1 := by rw [← Real.exp_add]; simp
    have h2 : 1 - s ≤ Real.exp (-s) := by linarith [Real.add_one_le_exp (-s)]
    have h3 : Real.exp (-s) ≤ Real.exp δ := Real.exp_le_exp.mpr ((neg_le_abs s).trans h)
    have h4 : 0 < Real.exp s := Real.exp_pos s
    -- `1 − e^s ≤ e^(−s) − 1` since `e^s + e^(−s) ≥ 2`
    have h5 : 2 ≤ Real.exp s + Real.exp (-s) := by
      nlinarith [sq_nonneg (Real.exp s - Real.exp (-s)), Real.exp_pos (-s)]
    linarith

/-- **`tl.exp` on `float32` of a rounded argument**: a finite `t` within `δ` of a real `D` with
`D + δ ≤ 88` gives a finite result within
`((1 + 2^-22 + 2^-23·(|D| + δ))·e^δ − 1)·e^D + 2^-140` of `e^D`. The argument's error and the
device's error compose into one factor; `ExpF32.near_lin` linearises it for `δ ≤ 1/12`. -/
theorem ExpF32.near {P : Platform} (h : Device.ExpF32 P) {t r : F32}
    (hr : P.math .exp .binary32 t r) (ht : t.isFinite = true) {D δ : ℝ}
    (htD : |t.toReal - D| ≤ δ) (hroom : D + δ ≤ 88) :
    r.isFinite = true ∧ |r.toReal - Real.exp D| ≤
      ((1 + 2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (|D| + δ)) * Real.exp δ - 1) * Real.exp D +
        2 ^ (-140 : ℤ) := by
  have hX : |t.toReal| ≤ |D| + δ := by
    have := abs_add_le (t.toReal - D) D; rw [sub_add_cancel] at this; linarith
  have h88 : t.toReal ≤ 88 := by have := (abs_le.mp htD).2; linarith
  obtain ⟨h1, h2⟩ := h.apply_le88 hr ht h88 hX
  refine ⟨h1, ?_⟩
  have hED := Real.exp_pos D
  have het : Real.exp t.toReal = Real.exp D * Real.exp (t.toReal - D) := by
    rw [← Real.exp_add]; ring_nf
  have hle : Real.exp t.toReal ≤ Real.exp D * Real.exp δ := by
    rw [het]; exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (abs_le.mp htD).2) hED.le
  have hdiff : |Real.exp t.toReal - Real.exp D| ≤ (Real.exp δ - 1) * Real.exp D := by
    rw [het, show Real.exp D * Real.exp (t.toReal - D) - Real.exp D =
      Real.exp D * (Real.exp (t.toReal - D) - 1) by ring, abs_mul, abs_of_pos hED, mul_comm]
    exact mul_le_mul_of_nonneg_right (abs_exp_sub_one_le_exp_sub_one htD) hED.le
  have hc0 : (0 : ℝ) ≤ 2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (|D| + δ) := by
    have : 0 ≤ |D| + δ := (abs_nonneg _).trans hX; positivity
  have h3 : (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (|D| + δ)) * Real.exp t.toReal ≤
      (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (|D| + δ)) * (Real.exp D * Real.exp δ) :=
    mul_le_mul_of_nonneg_left hle hc0
  have htri : |r.toReal - Real.exp D| ≤ |r.toReal - Real.exp t.toReal| +
      |Real.exp t.toReal - Real.exp D| := abs_sub_le _ _ _
  have e : ((1 + 2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (|D| + δ)) * Real.exp δ - 1) * Real.exp D =
      (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (|D| + δ)) * (Real.exp D * Real.exp δ) +
        (Real.exp δ - 1) * Real.exp D := by ring
  rw [e]; linarith

/-- **`tl.exp` on `float32` of a rounded argument, linear form**: a finite `t` within `δ ≤ 1/12`
of `D` with `D + δ ≤ 88` gives a finite result within
`(1.1·δ + 1.1·(2^-22 + 2^-23·|D|))·e^D + 2^-140` of `e^D`. -/
theorem ExpF32.near_lin {P : Platform} (h : Device.ExpF32 P) {t r : F32}
    (hr : P.math .exp .binary32 t r) (ht : t.isFinite = true) {D δ : ℝ}
    (htD : |t.toReal - D| ≤ δ) (hδ : δ ≤ 1 / 12) (hroom : D + δ ≤ 88) :
    r.isFinite = true ∧ |r.toReal - Real.exp D| ≤
      (11 / 10 * δ + 11 / 10 * (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * |D|)) * Real.exp D +
        2 ^ (-140 : ℤ) := by
  obtain ⟨h1, h2⟩ := h.near hr ht htD hroom
  refine ⟨h1, h2.trans ?_⟩
  have hδ0 : 0 ≤ δ := (abs_nonneg _).trans htD
  have hexp : Real.exp δ ≤ 1 + 13 / 12 * δ := by
    have := (abs_le.mp (Real.abs_exp_sub_one_sub_id_le (x := δ)
      (by rw [abs_of_nonneg hδ0]; linarith))).2
    nlinarith
  have hED := (Real.exp_pos D).le
  set B : ℝ := 2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * |D| with hB
  have hB0 : 0 ≤ B := by positivity
  have hk : (2 : ℝ) ^ (-23 : ℤ) ≤ 1 / 1000 := by norm_num
  have e : (1 + 2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (|D| + δ)) = 1 + B + 2 ^ (-23 : ℤ) * δ := by
    rw [hB]; ring
  rw [e]
  have h3 : (1 + B + 2 ^ (-23 : ℤ) * δ) * Real.exp δ - 1 ≤ 11 / 10 * δ + 11 / 10 * B := by
    have h4 : (1 + B + 2 ^ (-23 : ℤ) * δ) * Real.exp δ ≤ (1 + B + 2 ^ (-23 : ℤ) * δ) * (1 + 13 / 12 * δ) :=
      mul_le_mul_of_nonneg_left hexp (by positivity)
    have h5 : 2 ^ (-23 : ℤ) * δ ≤ 1 / 1000 * δ := mul_le_mul_of_nonneg_right hk hδ0
    nlinarith
  exact add_le_add (mul_le_mul_of_nonneg_right h3 hED) le_rfl

/-- **`−∞ / y` on `float32`** (`Device.DivF32InfDividend`): for a finite `y > 0`, the result is
`−∞` (a masked lane loaded as `-inf` divided by a positive temperature). -/
theorem DivF32InfDividend.negInf_div {P : Platform} (h : Device.DivF32InfDividend P) {y r : F32}
    (hy : y.isFinite = true) (hy0 : 0 < y.toReal) (hr : P.div .binary32 FloatV.negInf y r) :
    r = FloatV.negInf := by
  have hz : y.isZero = false := by
    cases hc : y.isZero
    · rfl
    · have : y.toRat = 0 := FloatV.toRat_of_isZero hc
      rw [FloatV.toReal_eq, this] at hy0; simp at hy0
  have hs : y.sign = false := by
    cases hc : y.sign
    · rfl
    · have h1 : y.toRat ≤ 0 := by
        show Format.binary32.toRat y.pat ≤ 0
        rw [Format.toRat_eq]
        have : Format.binary32.sign y.pat = true := hc
        rw [ite_eq_left this]
        exact neg_nonpos.mpr (Format.magVal_nonneg _)
      have : (y.toRat : ℝ) ≤ 0 := by exact_mod_cast h1
      rw [FloatV.toReal_eq] at hy0; linarith
  rw [h FloatV.negInf y (FloatV.negInf_isInf Format.binary32_ieee) hy hz r hr, FloatV.negInf_sign, hs]
  rfl

/-- **The default `float32` division, unpacked** (`Device.DivFull`, on real values): for finite
`x`, `y ≠ 0` and `|x/y| ≤ 2^126`, finite and within `2^-22·|x/y| + 2^-148` of `x/y`. -/
theorem DivFull.apply {P : Platform} (h : Device.DivFull P) {x y r : F32} (hr : P.div .binary32 x y r)
    (hx : x.isFinite = true) (hy : y.isFinite = true) (hy0 : y.toReal ≠ 0)
    (hq : |x.toReal / y.toReal| ≤ (2 : ℝ) ^ (126 : ℤ)) :
    r.isFinite = true ∧ |r.toReal - x.toReal / y.toReal| ≤
      (2 : ℝ) ^ (-22 : ℤ) * |x.toReal / y.toReal| + (2 : ℝ) ^ (-148 : ℤ) := by
  have hy0' : y.toRat ≠ 0 := by
    intro h0; apply hy0; rw [FloatV.toReal_eq, h0, Rat.cast_zero]
  have hq' : |x.toRat / y.toRat| ≤ (2 : ℚ) ^ 126 := by
    have h1 : ((|x.toRat / y.toRat| : ℚ) : ℝ) ≤ (((2 : ℚ) ^ 126 : ℚ) : ℝ) := by
      push_cast; simpa [FloatV.toReal_eq] using hq
    exact_mod_cast h1
  obtain ⟨h1, h2⟩ := h x y r hr hx hy hy0' hq'
  refine ⟨h1, ?_⟩
  have h3 : ((|r.toRat - x.toRat / y.toRat| : ℚ) : ℝ) ≤
      ((((2 : ℚ) ^ (-22 : ℤ)) * |x.toRat / y.toRat| + (2 : ℚ) ^ (-148 : ℤ) : ℚ) : ℝ) := by
    exact_mod_cast h2
  push_cast at h3
  simpa only [FloatV.toReal_eq] using h3

/-- `√(2^-126) = 2^-63`. -/
private theorem sqrt_two_zpow_neg126 : Real.sqrt ((2 : ℝ) ^ (-126 : ℤ)) = 2 ^ (-63 : ℤ) := by
  rw [show (2 : ℝ) ^ (-126 : ℤ) = ((2 : ℝ) ^ (-63 : ℤ)) ^ 2 by
    rw [← zpow_natCast, ← zpow_mul]; norm_num]
  exact Real.sqrt_sq (by positivity)

/-- **`tl.math.rsqrt` on `float32`, unpacked** (`Device.RsqrtF32`): for a finite `x ≥ 2^-126`
(no room needed: `1/√x ≤ 2^63`), finite and within `2^-22/√x + 2^-149` of `1/√x`. -/
theorem RsqrtF32.apply {P : Platform} (h : Device.RsqrtF32 P) {x r : F32}
    (hr : P.math .rsqrt .binary32 x r) (hx : x.isFinite = true)
    (hlo : (2 : ℝ) ^ (-126 : ℤ) ≤ x.toReal) :
    r.isFinite = true ∧ |r.toReal - 1 / Real.sqrt x.toReal| ≤
      (2 : ℝ) ^ (-22 : ℤ) * (1 / Real.sqrt x.toReal) + (2 : ℝ) ^ (-149 : ℤ) := by
  obtain ⟨ref, href, hacc⟩ := h
  simp only [MathFn.ref, Option.some.injEq] at href
  subst href
  have hpos : 0 < x.toReal := lt_of_lt_of_le (by positivity) hlo
  have hsp : 0 < Real.sqrt x.toReal := Real.sqrt_pos.mpr hpos
  have hs : 0 ≤ 1 / Real.sqrt x.toReal := by positivity
  have hsq : (2 : ℝ) ^ (-63 : ℤ) ≤ Real.sqrt x.toReal := by
    rw [← sqrt_two_zpow_neg126]; exact Real.sqrt_le_sqrt hlo
  have hinv : 1 / Real.sqrt x.toReal ≤ 2 ^ (63 : ℤ) := by
    rw [div_le_iff₀ hsp]
    have e : (1 : ℝ) = 2 ^ (63 : ℤ) * 2 ^ (-63 : ℤ) := by norm_num
    rw [e]; exact mul_le_mul_of_nonneg_left hsq (by positivity)
  have hroom : (1 + (2 : ℝ) ^ (-22 : ℤ)) * |1 / Real.sqrt x.toReal| + (2 : ℝ) ^ (-149 : ℤ) ≤
      ((Format.binary32.maxVal : ℚ) : ℝ) := by
    rw [abs_of_nonneg hs, Format.binary32_maxVal_real]
    have := mul_le_mul_of_nonneg_left hinv (by positivity : (0 : ℝ) ≤ 1 + 2 ^ (-22 : ℤ))
    have e3 : (1 + (2 : ℝ) ^ (-22 : ℤ)) * 2 ^ (63 : ℤ) + 2 ^ (-149 : ℤ) ≤ (2 ^ 24 - 1) * 2 ^ 104 := by
      norm_num
    linarith
  obtain ⟨h1, h2⟩ := hacc x r hr hx (Set.mem_Ici.mpr hlo) (Set.mem_Ioi.mpr hpos) hroom
  rw [abs_of_nonneg hs] at h2
  exact ⟨h1, h2⟩

/-- **`tl.sqrt` on `float32`, unpacked** (`Device.SqrtF32`): for a finite `x` that is `0` or at
least `2^-126` (no room needed), finite and within `2^-22·√x + 2^-149` of `√x`. -/
theorem SqrtF32.apply {P : Platform} (h : Device.SqrtF32 P) {x r : F32}
    (hr : P.math .sqrt .binary32 x r) (hx : x.isFinite = true)
    (hdom : x.toReal = 0 ∨ (2 : ℝ) ^ (-126 : ℤ) ≤ x.toReal) :
    r.isFinite = true ∧ |r.toReal - Real.sqrt x.toReal| ≤
      (2 : ℝ) ^ (-22 : ℤ) * Real.sqrt x.toReal + (2 : ℝ) ^ (-149 : ℤ) := by
  obtain ⟨ref, href, hacc⟩ := h
  simp only [MathFn.ref, Option.some.injEq] at href
  subst href
  have hnn : 0 ≤ x.toReal := by
    rcases hdom with h0 | h0
    · rw [h0]
    · exact le_trans (by positivity) h0
  have hs := Real.sqrt_nonneg x.toReal
  have hmax : x.toReal ≤ ((2 : ℝ) ^ (64 : ℤ)) ^ 2 := by
    have h1 := (abs_le.mp (FloatV.abs_toReal_le_maxVal Format.binary32_regular hx)).2
    rw [Format.binary32_maxVal_real] at h1
    have e : ((2 ^ 24 - 1) * 2 ^ 104 : ℝ) ≤ ((2 : ℝ) ^ (64 : ℤ)) ^ 2 := by norm_num
    linarith
  have hsq : Real.sqrt x.toReal ≤ 2 ^ (64 : ℤ) := by
    have := Real.sqrt_le_sqrt hmax
    rwa [Real.sqrt_sq (by positivity)] at this
  have hroom : (1 + (2 : ℝ) ^ (-22 : ℤ)) * |Real.sqrt x.toReal| + (2 : ℝ) ^ (-149 : ℤ) ≤
      ((Format.binary32.maxVal : ℚ) : ℝ) := by
    rw [abs_of_nonneg hs, Format.binary32_maxVal_real]
    have := mul_le_mul_of_nonneg_left hsq (by positivity : (0 : ℝ) ≤ 1 + 2 ^ (-22 : ℤ))
    have e3 : (1 + (2 : ℝ) ^ (-22 : ℤ)) * 2 ^ (64 : ℤ) + 2 ^ (-149 : ℤ) ≤ (2 ^ 24 - 1) * 2 ^ 104 := by
      norm_num
    linarith
  obtain ⟨h1, h2⟩ := hacc x r hr hx hdom (Set.mem_Ici.mpr hnn) hroom
  rw [abs_of_nonneg hs] at h2
  exact ⟨h1, h2⟩

/-- **`tl.log` on `float32`, unpacked** (`Device.LogF32`): for a finite `x > 0` (no room needed:
`|ln x| ≤ 149`), finite and within `2^-22·|ln x| + 2^-149` of `ln x`. -/
theorem LogF32.apply {P : Platform} (h : Device.LogF32 P) {x r : F32}
    (hr : P.math .log .binary32 x r) (hx : x.isFinite = true) (hx0 : 0 < x.toReal) :
    r.isFinite = true ∧ |r.toReal - Real.log x.toReal| ≤
      (2 : ℝ) ^ (-22 : ℤ) * |Real.log x.toReal| + (2 : ℝ) ^ (-149 : ℤ) := by
  obtain ⟨ref, href, hacc⟩ := h
  simp only [MathFn.ref, Option.some.injEq] at href
  subst href
  have hl := Real.log_two_lt_d9
  have hl0 := Real.log_pos (by norm_num : (1 : ℝ) < 2)
  have hup : Real.log x.toReal ≤ 128 := by
    have h1 := (abs_le.mp (FloatV.abs_toReal_le_maxVal Format.binary32_regular hx)).2
    rw [Format.binary32_maxVal_real] at h1
    have h2 : x.toReal ≤ (2 : ℝ) ^ (128 : ℤ) := h1.trans (by norm_num)
    have h3 := Real.log_le_log hx0 h2
    rw [Real.log_zpow] at h3
    push_cast at h3; nlinarith
  have hlo : -149 ≤ Real.log x.toReal := by
    have h1 := FloatV.two_eta_le_abs_toReal Format.binary32_regular (ne_of_gt hx0)
    rw [Format.binary32_eta_real, abs_of_pos hx0] at h1
    have h2 : (2 : ℝ) ^ (-149 : ℤ) ≤ x.toReal := le_trans (by norm_num) h1
    have h3 := Real.log_le_log (by positivity) h2
    rw [Real.log_zpow] at h3
    push_cast at h3; nlinarith
  have habs : |Real.log x.toReal| ≤ 149 := abs_le.mpr ⟨hlo, by linarith⟩
  have hroom : (1 + (2 : ℝ) ^ (-22 : ℤ)) * |Real.log x.toReal| + (2 : ℝ) ^ (-149 : ℤ) ≤
      ((Format.binary32.maxVal : ℚ) : ℝ) := by
    rw [Format.binary32_maxVal_real]
    have := mul_le_mul_of_nonneg_left habs (by positivity : (0 : ℝ) ≤ 1 + 2 ^ (-22 : ℤ))
    have e3 : (1 + (2 : ℝ) ^ (-22 : ℤ)) * 149 + 2 ^ (-149 : ℤ) ≤ (2 ^ 24 - 1) * 2 ^ 104 := by
      norm_num
    linarith
  exact hacc x r hr hx (Set.mem_univ _) (Set.mem_Ioi.mpr hx0) hroom

/-- **`tl.math.exp2` on `float32`, unpacked** (`Device.Exp2F32`): with room, finite and within
`2^-22·2^x + 2^-126` of `2^x` (the real power). -/
theorem Exp2F32.apply {P : Platform} (h : Device.Exp2F32 P) {x r : F32}
    (hr : P.math .exp2 .binary32 x r) (hx : x.isFinite = true)
    (hroom : (1 + (2 : ℝ) ^ (-22 : ℤ)) * (2 : ℝ) ^ x.toReal + (2 : ℝ) ^ (-126 : ℤ) ≤
      ((Format.binary32.maxVal : ℚ) : ℝ)) :
    r.isFinite = true ∧ |r.toReal - (2 : ℝ) ^ x.toReal| ≤
      (2 : ℝ) ^ (-22 : ℤ) * (2 : ℝ) ^ x.toReal + (2 : ℝ) ^ (-126 : ℤ) := by
  obtain ⟨ref, href, hacc⟩ := h
  simp only [MathFn.ref, Option.some.injEq] at href
  subst href
  have hp : 0 < (2 : ℝ) ^ x.toReal := Real.rpow_pos_of_pos (by norm_num) _
  have hr' := hacc x r hr hx (Set.mem_univ _) (Set.mem_univ _) (by rw [abs_of_pos hp]; exact hroom)
  rwa [abs_of_pos hp] at hr'

/-- **`tl.math.exp2` on `float32` for an argument at most `127`**: the room holds, so the result
is finite and within `2^-22·2^x + 2^-126` of `2^x`. -/
theorem Exp2F32.apply_le127 {P : Platform} (h : Device.Exp2F32 P) {x r : F32}
    (hr : P.math .exp2 .binary32 x r) (hx : x.isFinite = true) (h127 : x.toReal ≤ 127) :
    r.isFinite = true ∧ |r.toReal - (2 : ℝ) ^ x.toReal| ≤
      (2 : ℝ) ^ (-22 : ℤ) * (2 : ℝ) ^ x.toReal + (2 : ℝ) ^ (-126 : ℤ) := by
  refine h.apply hr hx ?_
  have h1 : (2 : ℝ) ^ x.toReal ≤ (2 : ℝ) ^ (127 : ℝ) :=
    Real.rpow_le_rpow_of_exponent_le (by norm_num) h127
  have e : (2 : ℝ) ^ (127 : ℝ) = (2 : ℝ) ^ (127 : ℤ) := by
    rw [← Real.rpow_intCast]; norm_num
  rw [e] at h1
  rw [Format.binary32_maxVal_real]
  have := mul_le_mul_of_nonneg_left h1 (by positivity : (0 : ℝ) ≤ 1 + 2 ^ (-22 : ℤ))
  have e3 : (1 + (2 : ℝ) ^ (-22 : ℤ)) * 2 ^ (127 : ℤ) + 2 ^ (-126 : ℤ) ≤ (2 ^ 24 - 1) * 2 ^ 104 := by
    norm_num
  linarith

/-! ## More facts unpacked: `log2`, the reach of `tl.exp`, the division in `ℚ` -/

/-- **`tl.math.log2` on `float32`, unpacked** (`Device.Log2F32`): for a finite `x > 0` (no room
needed: `|log₂ x| ≤ 149`), finite and within `2^-22·|log₂ x| + 2^-149` of `log₂ x`. -/
theorem Log2F32.apply {P : Platform} (h : Device.Log2F32 P) {x r : F32}
    (hr : P.math .log2 .binary32 x r) (hx : x.isFinite = true) (hx0 : 0 < x.toReal) :
    r.isFinite = true ∧ |r.toReal - Real.logb 2 x.toReal| ≤
      (2 : ℝ) ^ (-22 : ℤ) * |Real.logb 2 x.toReal| + (2 : ℝ) ^ (-149 : ℤ) := by
  obtain ⟨ref, href, hacc⟩ := h
  simp only [MathFn.ref, Option.some.injEq] at href
  subst href
  have hup : Real.logb 2 x.toReal ≤ 128 := by
    have h1 := (abs_le.mp (FloatV.abs_toReal_le_maxVal Format.binary32_regular hx)).2
    rw [Format.binary32_maxVal_real] at h1
    have h2 : x.toReal ≤ (2 : ℝ) ^ (128 : ℝ) := h1.trans (by norm_num)
    have h3 := Real.logb_le_logb_of_le (b := 2) (by norm_num) hx0 h2
    rwa [Real.logb_rpow (by norm_num) (by norm_num)] at h3
  have hlo : -149 ≤ Real.logb 2 x.toReal := by
    have h1 := FloatV.two_eta_le_abs_toReal Format.binary32_regular (ne_of_gt hx0)
    rw [Format.binary32_eta_real, abs_of_pos hx0] at h1
    have e : (2 : ℝ) ^ (-149 : ℝ) = (2 : ℝ) ^ (-149 : ℤ) := by
      rw [← Real.rpow_intCast]; norm_num
    have h2 : (2 : ℝ) ^ (-149 : ℝ) ≤ x.toReal := le_trans (by rw [e]; norm_num) h1
    have h3 := Real.logb_le_logb_of_le (b := 2) (by norm_num) (by positivity) h2
    rwa [Real.logb_rpow (by norm_num) (by norm_num)] at h3
  have habs : |Real.logb 2 x.toReal| ≤ 149 := abs_le.mpr ⟨by linarith, by linarith⟩
  have hroom : (1 + (2 : ℝ) ^ (-22 : ℤ)) * |Real.logb 2 x.toReal| + (2 : ℝ) ^ (-149 : ℤ) ≤
      ((Format.binary32.maxVal : ℚ) : ℝ) := by
    rw [Format.binary32_maxVal_real]
    have := mul_le_mul_of_nonneg_left habs (by positivity : (0 : ℝ) ≤ 1 + 2 ^ (-22 : ℤ))
    have e3 : (1 + (2 : ℝ) ^ (-22 : ℤ)) * 149 + 2 ^ (-149 : ℤ) ≤ (2 ^ 24 - 1) * 2 ^ 104 := by
      norm_num
    linarith
  exact hacc x r hr hx (Set.mem_univ _) (Set.mem_Ioi.mpr hx0) hroom

/-- **An exponential that fits `float32` has an argument below `89`**: `e^t ≤ maxVal` gives
`t < 89` (`maxVal < 2^128` and `128·ln 2 < 89`). -/
theorem ExpF32.lt_89_of_exp_le {t : ℝ} (h : Real.exp t ≤ ((Format.binary32.maxVal : ℚ) : ℝ)) :
    t < 89 := by
  by_contra hc
  push Not at hc
  have hmax : ((Format.binary32.maxVal : ℚ) : ℝ) < (2 : ℝ) ^ 128 := by
    rw [Format.binary32_maxVal_real]; norm_num
  have hlog : (128 : ℝ) * Real.log 2 < 89 := by nlinarith [Real.log_two_lt_d9]
  have hexp2 : Real.exp (128 * Real.log 2) = (2 : ℝ) ^ 128 := by
    rw [show (128 : ℝ) = ((128 : ℕ) : ℝ) by norm_num, Real.exp_nat_mul, Real.exp_log (by norm_num)]
  have h1 : (2 : ℝ) ^ 128 < Real.exp t := by
    rw [← hexp2]; exact Real.exp_lt_exp.mpr (by linarith)
  linarith

/-- **The room of `Device.ExpF32` forces the argument below `89`**: for any `X ≥ 0`, the room
`(1 + 2^-22 + 2^-23·X)·e^t + 2^-140 ≤ maxVal` (as `ExpF32.apply` takes it, e.g. at `X = |t|`)
gives `t < 89`. -/
theorem ExpF32.lt_89_of_room {t X : ℝ} (hX : 0 ≤ X)
    (h : (1 + (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * X)) * Real.exp t + 2 ^ (-140 : ℤ) ≤
      ((Format.binary32.maxVal : ℚ) : ℝ)) : t < 89 := by
  refine lt_89_of_exp_le (le_trans ?_ h)
  have he := Real.exp_pos t
  have h1 : (0 : ℝ) ≤ (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * X) * Real.exp t := by positivity
  have h2 : (0 : ℝ) ≤ 2 ^ (-140 : ℤ) := by positivity
  nlinarith

/-- **The default `float32` division in `ℚ`** (`Device.DivFull`, with the platform's relation
first): for finite `x`, `y ≠ 0` and `|x/y| ≤ 2^126`, finite and within `2^-22·|x/y| + 2^-148`. -/
theorem DivFull.apply_rat {P : Platform} (h : Device.DivFull P) {x y r : F32}
    (hr : P.div .binary32 x y r) (hx : x.isFinite = true) (hy : y.isFinite = true)
    (hy0 : y.toRat ≠ 0) (hq : |x.toRat / y.toRat| ≤ (2 : ℚ) ^ 126) :
    r.isFinite = true ∧ |r.toRat - x.toRat / y.toRat| ≤
      (2 : ℚ) ^ (-22 : ℤ) * |x.toRat / y.toRat| + (2 : ℚ) ^ (-148 : ℤ) :=
  h x y r hr hx hy hy0 hq

/-- **The default `float32` division keeps the quotient's sign**: for finite `x`, `y ≠ 0` with
`2^-147 ≤ |x/y| ≤ 2^126`, the result is positive when `x/y` is and negative when `x/y` is. -/
theorem DivFull.sign_rat {P : Platform} (h : Device.DivFull P) {x y r : F32}
    (hr : P.div .binary32 x y r) (hx : x.isFinite = true) (hy : y.isFinite = true)
    (hy0 : y.toRat ≠ 0) (hq : |x.toRat / y.toRat| ≤ (2 : ℚ) ^ 126)
    (hlo : (2 : ℚ) ^ (-147 : ℤ) ≤ |x.toRat / y.toRat|) :
    (0 < x.toRat / y.toRat → 0 < r.toRat) ∧ (x.toRat / y.toRat < 0 → r.toRat < 0) := by
  obtain ⟨-, hb⟩ := h x y r hr hx hy hy0 hq
  have hlt : (2 : ℚ) ^ (-22 : ℤ) * |x.toRat / y.toRat| + 2 ^ (-148 : ℤ) < |x.toRat / y.toRat| := by
    have : (2 : ℚ) ^ (-148 : ℤ) < (1 - 2 ^ (-22 : ℤ)) * 2 ^ (-147 : ℤ) := by norm_num
    nlinarith
  refine ⟨fun hpos => ?_, fun hneg => ?_⟩
  · rw [abs_of_pos hpos] at hlt hb
    have := (abs_le.mp hb).1
    linarith
  · rw [abs_of_neg hneg] at hlt hb
    have := (abs_le.mp hb).2
    linarith

/-- **A reciprocal `1 / s` with the default `float32` division** (`Device.DivFull`), for a finite
`s` with `|s| ≥ 2^-126`: finite, within `2^-22·|1/s| + 2^-148` of `1/s`, and of `s`'s sign. -/
theorem DivFull.recip {P : Platform} (h : Device.DivFull P) {s r : F32}
    (hr : P.div .binary32 (FloatV.ofRat 1 : F32) s r) (hs : s.isFinite = true)
    (hs2 : (2 : ℝ) ^ (-126 : ℤ) ≤ |s.toReal|) :
    r.isFinite = true ∧
      |r.toReal - 1 / s.toReal| ≤ 2 ^ (-22 : ℤ) * |1 / s.toReal| + 2 ^ (-148 : ℤ) ∧
      (0 < s.toRat → 0 < r.toRat) ∧ (s.toRat < 0 → r.toRat < 0) := by
  have hs2q : (2 : ℚ) ^ (-126 : ℤ) ≤ |s.toRat| := by
    have : ((2 : ℚ) ^ (-126 : ℤ) : ℝ) ≤ ((|s.toRat| : ℚ) : ℝ) := by
      push_cast; exact hs2
    exact_mod_cast this
  have hs0 : s.toRat ≠ 0 := by
    intro h0; rw [h0, abs_zero] at hs2q; exact absurd hs2q (not_le.mpr (by positivity))
  have hspos : 0 < |s.toRat| := abs_pos.mpr hs0
  have hq : |(FloatV.ofRat 1 : F32).toRat / s.toRat| ≤ 2 ^ 126 := by
    rw [FloatV.toRat_ofRat_one_f32, abs_div, abs_one, div_le_iff₀ hspos]
    calc (1 : ℚ) = 2 ^ 126 * 2 ^ (-126 : ℤ) := by norm_num
      _ ≤ 2 ^ 126 * |s.toRat| := by gcongr
  have hmax : |s.toRat| < 2 ^ 128 :=
    lt_of_le_of_lt (FloatV.abs_toRat_le_maxVal Format.binary32_regular hs) Format.binary32_maxVal_lt
  have hinv : (2 : ℚ) ^ (-147 : ℤ) ≤ |(FloatV.ofRat 1 : F32).toRat / s.toRat| := by
    rw [FloatV.toRat_ofRat_one_f32, abs_div, abs_one, le_div_iff₀ hspos]
    calc (2 : ℚ) ^ (-147 : ℤ) * |s.toRat| ≤ 2 ^ (-147 : ℤ) * 2 ^ 128 := by gcongr
      _ ≤ 1 := by norm_num
  have hsg := DivFull.sign_rat h hr FloatV.isFinite_ofRat_one_f32 hs hs0 hq hinv
  obtain ⟨hrf, hb⟩ := h _ s r hr FloatV.isFinite_ofRat_one_f32 hs hs0 hq
  rw [FloatV.toRat_ofRat_one_f32] at hb hsg
  refine ⟨hrf, ?_, fun hpos => hsg.1 (by positivity), fun hneg => hsg.2 ?_⟩
  · have : ((|r.toRat - 1 / s.toRat| : ℚ) : ℝ) ≤
        (((2 : ℚ) ^ (-22 : ℤ) * |1 / s.toRat| + 2 ^ (-148 : ℤ) : ℚ) : ℝ) := by exact_mod_cast hb
    push_cast at this
    simpa [FloatV.toReal_eq] using this
  · rw [one_div]; exact inv_lt_zero.mpr hneg

end TVA.Device
