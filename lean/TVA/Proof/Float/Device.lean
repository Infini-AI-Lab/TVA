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

end TVA.Device
