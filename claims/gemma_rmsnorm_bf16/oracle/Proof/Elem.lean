import Proof.Ops

/-!
# `gemma_rmsnorm_bf16`: one output element

`out = x * rstd * (1.0 + w)`: the IEEE sum `c = 1.0 + w`, two `float32` products, then the store's
rounding to `bfloat16`. With `rstd` within `2^-18` of `R` (relative), the widened inputs `X`, `w`
exact, `|X|·R ≤ 2^9` and `|w| ≤ 2^64`, the stored element is finite and within
`(2^-8 + 2^-17)·|X·R·W| + 2^-148·|W| + 2^-133` of `X·R·W`, `W = 1 + w` (`elem_err`).
-/

set_option maxHeartbeats 1000000

namespace Claims.GemmaRmsNorm

open TVA

/-- `u·x ≤ x` for a small `u ≥ 0` and `x ≥ 0`. -/
theorem small_mul {u x : ℝ} (hu : u ≤ 1 / 1000000) (hx : 0 ≤ x) : u * x ≤ x := by
  have h := mul_le_mul_of_nonneg_right (hu.trans (by norm_num : (1 : ℝ) / 1000000 ≤ 1)) hx
  linarith

/-- The error of `z2 = fl(fl(X·r)·c)` against `X·R·W` from the parts' errors, on real numbers. -/
theorem elem_real {X R W r z1 c z2 u k η : ℝ} (hR0 : 0 < R) (hu0 : 0 ≤ u) (hu1 : u ≤ 1 / 1000000)
    (hk0 : 0 ≤ k) (hk1 : k ≤ 64 * u) (hη0 : 0 ≤ η) (hη1 : η ≤ 1 / 2)
    (hP : |X| * R ≤ (2 : ℝ) ^ (9 : ℤ))
    (hr : |r - R| ≤ k * R)
    (hc : |c - W| ≤ u * |W| + η)
    (hz1 : |z1 - X * r| ≤ u * |X * r| + η)
    (hz2 : |z2 - z1 * c| ≤ u * |z1 * c| + η) :
    |z2 - X * R * W| ≤ (68 * u) * (|X| * R * |W|) + 2 * η * |W| + (2 : ℝ) ^ (10 : ℤ) * η + 2 * η := by
  set a : ℝ := |X| with ha
  set b : ℝ := |W| with hb
  have ha0 : 0 ≤ a := abs_nonneg _
  have hb0 : 0 ≤ b := abs_nonneg _
  set P : ℝ := a * R with hPdef
  have hP0 : 0 ≤ P := by positivity
  have hk1' : k ≤ 1 / 10000 := by linarith
  -- `r ≥ 0`, `a·r ≤ (1 + k)·P`
  have hrhi : r ≤ (1 + k) * R := by have := (abs_le.mp hr).2; linarith
  have hrlo : (1 - k) * R ≤ r := by have := (abs_le.mp hr).1; linarith
  have hr0 : 0 ≤ r := by
    have : 0 ≤ (1 - k) * R := mul_nonneg (by linarith) hR0.le
    linarith
  have hXr : |X * r| = a * r := by rw [abs_mul, abs_of_nonneg hr0]
  have har : a * r ≤ (1 + k) * P := by
    have := mul_le_mul_of_nonneg_left hrhi ha0
    rw [hPdef]; linarith
  -- magnitudes
  have hcab : |c| ≤ (1 + u) * b + η := by
    have h := abs_sub_abs_le_abs_sub c W
    linarith
  have hz1ab : |z1| ≤ (1 + u) * (1 + k) * P + η := by
    have h := abs_sub_abs_le_abs_sub z1 (X * r)
    rw [hXr] at h hz1
    have h2 : (1 + u) * (a * r) ≤ (1 + u) * ((1 + k) * P) := mul_le_mul_of_nonneg_left har (by linarith)
    nlinarith
  -- the four parts
  have hsplit : z2 - X * R * W =
      (z2 - z1 * c) + (z1 - X * r) * c + X * (r - R) * c + X * R * (c - W) := by ring
  have hE0 : |z2 - z1 * c| ≤ u * (((1 + u) * (1 + k) * P + η) * ((1 + u) * b + η)) + η := by
    have h1 : |z1 * c| ≤ ((1 + u) * (1 + k) * P + η) * ((1 + u) * b + η) := by
      rw [abs_mul]; exact mul_le_mul hz1ab hcab (abs_nonneg _) (by positivity)
    have := mul_le_mul_of_nonneg_left h1 hu0
    linarith
  have hE1 : |(z1 - X * r) * c| ≤ (u * ((1 + k) * P) + η) * ((1 + u) * b + η) := by
    rw [abs_mul]
    have h1 : |z1 - X * r| ≤ u * ((1 + k) * P) + η := by
      rw [hXr] at hz1
      have := mul_le_mul_of_nonneg_left har hu0
      linarith
    exact mul_le_mul h1 hcab (abs_nonneg _) (by positivity)
  have hE2 : |X * (r - R) * c| ≤ k * P * ((1 + u) * b + η) := by
    rw [abs_mul, abs_mul]
    have h1 : a * |r - R| ≤ k * P := by
      have := mul_le_mul_of_nonneg_left hr ha0
      rw [hPdef]; linarith
    exact mul_le_mul h1 hcab (abs_nonneg _) (by positivity)
  have hE3 : |X * R * (c - W)| ≤ P * (u * b + η) := by
    rw [abs_mul, abs_mul, abs_of_pos hR0]
    exact mul_le_mul_of_nonneg_left hc hP0
  have hE : |z2 - X * R * W| ≤ u * (((1 + u) * (1 + k) * P + η) * ((1 + u) * b + η)) + η +
      (u * ((1 + k) * P) + η) * ((1 + u) * b + η) + k * P * ((1 + u) * b + η) + P * (u * b + η) := by
    rw [hsplit]
    refine (abs_add_le _ _).trans ?_
    refine (add_le_add (abs_add_le _ _) le_rfl).trans ?_
    refine (add_le_add (add_le_add (abs_add_le _ _) le_rfl) le_rfl).trans ?_
    linarith
  -- expand
  set Y : ℝ := P * b with hY
  have hY0 : 0 ≤ Y := by positivity
  have hexp : u * (((1 + u) * (1 + k) * P + η) * ((1 + u) * b + η)) + η +
      (u * ((1 + k) * P) + η) * ((1 + u) * b + η) + k * P * ((1 + u) * b + η) + P * (u * b + η) =
      (u * (1 + u) * (1 + u) * (1 + k) + u * (1 + k) * (1 + u) + k * (1 + u) + u) * Y +
        (u * (1 + u) + (1 + u)) * η * b +
        (u * (1 + u) * (1 + k) + u * (1 + k) + k + 1) * (P * η) + (u + 1) * (η * η) + η := by
    rw [hY]; ring
  rw [hexp] at hE
  have hc1 : u * (1 + u) * (1 + u) * (1 + k) + u * (1 + k) * (1 + u) + k * (1 + u) + u ≤ 68 * u := by
    have h1 : u * u ≤ u / 1000000 := by nlinarith
    have h2 : u * k ≤ u / 10000 := by nlinarith
    have h3 : u * u * u ≤ u / 1000000 := by nlinarith
    have h4 : u * u * k ≤ u / 1000000 := by nlinarith
    have h5 : u * u * u * k ≤ u / 1000000 := by nlinarith
    nlinarith
  have hc2 : u * (1 + u) + (1 + u) ≤ 2 := by nlinarith
  have hc3 : u * (1 + u) * (1 + k) + u * (1 + k) + k + 1 ≤ 2 := by nlinarith
  have hPη : P * η ≤ (2 : ℝ) ^ (9 : ℤ) * η := mul_le_mul_of_nonneg_right hP hη0
  have hηη : (u + 1) * (η * η) ≤ 2 * (η * η) := by nlinarith
  have hηη2 : η * η ≤ η / 2 := by nlinarith
  have t1 := mul_le_mul_of_nonneg_right hc1 hY0
  have t2 := mul_le_mul_of_nonneg_right hc2 (mul_nonneg hη0 hb0)
  have t3 := mul_le_mul_of_nonneg_right hc3 (mul_nonneg hP0 hη0)
  have e10 : (2 : ℝ) ^ (10 : ℤ) = 2 * (2 : ℝ) ^ (9 : ℤ) := by norm_num
  rw [e10]
  linarith [hE, t1, t2, t3, hPη, hηη, hηη2]

/-- **One output element.** -/
theorem elem_err {xf one wf c r z1 z2 : F32} {y16 : BF16} {X w R : ℝ}
    (hxf : xf.isFinite = true) (hxv : xf.toReal = X) (hof : one.isFinite = true)
    (hov : one.toReal = 1) (hwf : wf.isFinite = true) (hwv : wf.toReal = w)
    (hrf : r.isFinite = true) (hR0 : 0 < R)
    (hr : |r.toReal - R| ≤ (2 : ℝ) ^ (-18 : ℤ) * R)
    (hXR : |X| * R ≤ (2 : ℝ) ^ (9 : ℤ)) (hW : |w| ≤ (2 : ℝ) ^ (64 : ℤ))
    (hc : FloatV.NaNEq (FloatV.add one wf) c)
    (h1 : FloatV.NaNEq (FloatV.mul xf r) z1) (h2 : FloatV.NaNEq (FloatV.mul z1 c) z2)
    (h3 : FloatV.NaNEq (FloatV.cvtWith .rn z2) y16) :
    y16.isFinite = true ∧
      |y16.toReal - X * R * (1 + w)| ≤
        ((2 : ℝ) ^ (-8 : ℤ) + (2 : ℝ) ^ (-17 : ℤ)) * |X * R * (1 + w)| +
          (2 : ℝ) ^ (-148 : ℤ) * |1 + w| + (2 : ℝ) ^ (-133 : ℤ) := by
  set u : ℝ := (2 : ℝ) ^ (-24 : ℤ) with hu
  have hu0 : 0 < u := by rw [hu]; positivity
  have hu1 : u ≤ 1 / 1000000 := by rw [hu]; norm_num
  clear_value u
  set η : ℝ := (2 : ℝ) ^ (-150 : ℤ) with hη
  have hη0 : 0 < η := by rw [hη]; positivity
  set W : ℝ := 1 + w with hWdef
  set a : ℝ := |X| with ha
  have ha0 : 0 ≤ a := abs_nonneg _
  -- `c = 1.0 + w`
  have hWb : |W| ≤ (2 : ℝ) ^ (64 : ℤ) + 1 := by
    have := abs_add_le (1 : ℝ) w
    rw [abs_one] at this
    rw [hWdef]; linarith
  have hcroom : |one.toReal + wf.toReal| ≤ (2 : ℝ) ^ (127 : ℤ) := by
    rw [hov, hwv, ← hWdef]
    have : (2 : ℝ) ^ (64 : ℤ) + 1 ≤ (2 : ℝ) ^ (127 : ℤ) := by norm_num
    linarith
  obtain ⟨hcf, hcerr⟩ := add32 hc hof hwf hcroom
  rw [hov, hwv, ← hWdef, ← hu] at hcerr
  have hcab : |c.toReal| ≤ (2 : ℝ) ^ (66 : ℤ) := by
    have h := abs_sub_abs_le_abs_sub c.toReal W
    have h2 : u * |W| ≤ |W| := small_mul hu1 (abs_nonneg W)
    have e : 2 * ((2 : ℝ) ^ (64 : ℤ) + 1) + (2 : ℝ) ^ (-150 : ℤ) ≤ (2 : ℝ) ^ (66 : ℤ) := by norm_num
    generalize (2 : ℝ) ^ (-150 : ℤ) = c0 at *
    generalize (2 : ℝ) ^ (64 : ℤ) = c64 at *
    generalize (2 : ℝ) ^ (66 : ℤ) = c66 at *
    linarith
  -- `r` against `R`
  have hk : (2 : ℝ) ^ (-18 : ℤ) = 64 * u := by rw [hu]; norm_num
  rw [hk] at hr
  have hrhi : r.toReal ≤ (1 + 64 * u) * R := by have := (abs_le.mp hr).2; linarith
  have hrlo : (1 - 64 * u) * R ≤ r.toReal := by have := (abs_le.mp hr).1; linarith
  have hr0 : 0 ≤ r.toReal := by
    have : 0 ≤ (1 - 64 * u) * R := mul_nonneg (by linarith) hR0.le
    linarith
  have hXr : |X * r.toReal| = a * r.toReal := by rw [abs_mul, abs_of_nonneg hr0]
  have hXr_le : a * r.toReal ≤ 2 * (2 : ℝ) ^ (9 : ℤ) := by
    have h1 := mul_le_mul_of_nonneg_left hrhi ha0
    have h2 : a * ((1 + 64 * u) * R) = (1 + 64 * u) * (a * R) := by ring
    have h3 : (1 + 64 * u) * (a * R) ≤ 2 * (2 : ℝ) ^ (9 : ℤ) := by
      have : 1 + 64 * u ≤ 2 := by linarith
      have h4 : 0 ≤ a * R := by positivity
      nlinarith
    linarith
  -- the first product
  have hXr_room : |xf.toReal * r.toReal| ≤ (2 : ℝ) ^ (127 : ℤ) := by
    rw [hxv, hXr]
    have e : 2 * (2 : ℝ) ^ (9 : ℤ) ≤ (2 : ℝ) ^ (127 : ℤ) := by norm_num
    linarith
  obtain ⟨hz1f, hz1⟩ := mul32 h1 hxf hrf hXr_room
  rw [hxv, ← hu] at hz1
  have hz1b : |z1.toReal| ≤ (2 : ℝ) ^ (11 : ℤ) := by
    have h := abs_sub_abs_le_abs_sub z1.toReal (X * r.toReal)
    rw [hXr] at h hz1
    have h2 : u * (a * r.toReal) ≤ (1 / 1000000) * (2 * (2 : ℝ) ^ (9 : ℤ)) :=
      mul_le_mul hu1 hXr_le (mul_nonneg ha0 hr0) (by norm_num)
    have e : 2 * (2 : ℝ) ^ (9 : ℤ) + (1 / 1000000) * (2 * (2 : ℝ) ^ (9 : ℤ)) + (2 : ℝ) ^ (-150 : ℤ) ≤
        (2 : ℝ) ^ (11 : ℤ) := by norm_num
    generalize (2 : ℝ) ^ (-150 : ℤ) = c0 at *
    generalize (2 : ℝ) ^ (9 : ℤ) = c9 at *
    generalize (2 : ℝ) ^ (11 : ℤ) = c11 at *
    linarith
  -- the second product
  have hz1c : |z1.toReal * c.toReal| ≤ (2 : ℝ) ^ (77 : ℤ) := by
    rw [abs_mul]
    have h := mul_le_mul hz1b hcab (abs_nonneg _) (by positivity)
    have e : (2 : ℝ) ^ (11 : ℤ) * (2 : ℝ) ^ (66 : ℤ) = (2 : ℝ) ^ (77 : ℤ) := by norm_num
    linarith
  have hz2_room : |z1.toReal * c.toReal| ≤ (2 : ℝ) ^ (127 : ℤ) :=
    hz1c.trans (by norm_num)
  obtain ⟨hz2f, hz2⟩ := mul32 h2 hz1f hcf hz2_room
  rw [← hu] at hz2
  -- the rounding to `bfloat16`
  have hz2a : |z2.toReal| ≤ (2 : ℝ) ^ (127 : ℤ) := by
    have h := abs_sub_abs_le_abs_sub z2.toReal (z1.toReal * c.toReal)
    have h2 : u * |z1.toReal * c.toReal| ≤ |z1.toReal * c.toReal| := small_mul hu1 (abs_nonneg _)
    have e : 2 * (2 : ℝ) ^ (77 : ℤ) + (2 : ℝ) ^ (-150 : ℤ) ≤ (2 : ℝ) ^ (127 : ℤ) := by norm_num
    generalize (2 : ℝ) ^ (-150 : ℤ) = c0 at *
    generalize (2 : ℝ) ^ (77 : ℤ) = c77 at *
    generalize (2 : ℝ) ^ (127 : ℤ) = c127 at *
    linarith
  obtain ⟨hyf, hy⟩ := cvt16 h3 hz2f hz2a
  refine ⟨hyf, ?_⟩
  -- the error of `z2` against `X·R·W`
  have hE := elem_real (X := X) (R := R) (W := W) (r := r.toReal) (z1 := z1.toReal) (c := c.toReal)
    (z2 := z2.toReal) (k := 64 * u) hR0 hu0.le hu1 (by positivity) le_rfl hη0.le
    (by rw [hη]; norm_num) hXR hr hcerr hz1 hz2
  have hYabs : |X * R * W| = |X| * R * |W| := by rw [abs_mul, abs_mul, abs_of_pos hR0]
  rw [hYabs]
  set Y : ℝ := |X| * R * |W| with hY
  have hY0 : 0 ≤ Y := by positivity
  set E : ℝ := |z2.toReal - X * R * W| with hEdef
  have hz2Y : |z2.toReal| ≤ Y + E := by
    have h := abs_sub_abs_le_abs_sub z2.toReal (X * R * W)
    rw [hYabs] at h
    linarith
  have htri : |y16.toReal - X * R * W| ≤ |y16.toReal - z2.toReal| + E := abs_sub_le _ _ _
  have hc8 : (0 : ℝ) ≤ (2 : ℝ) ^ (-8 : ℤ) := by positivity
  have hfin1 : |y16.toReal - X * R * W| ≤
      (2 : ℝ) ^ (-8 : ℤ) * Y + (1 + (2 : ℝ) ^ (-8 : ℤ)) * E + (2 : ℝ) ^ (-134 : ℤ) := by
    have : (2 : ℝ) ^ (-8 : ℤ) * |z2.toReal| ≤ (2 : ℝ) ^ (-8 : ℤ) * (Y + E) :=
      mul_le_mul_of_nonneg_left hz2Y hc8
    linarith
  have hfin2 : (1 + (2 : ℝ) ^ (-8 : ℤ)) * E ≤ (1 + (2 : ℝ) ^ (-8 : ℤ)) *
      ((68 * u) * Y + 2 * η * |W| + (2 : ℝ) ^ (10 : ℤ) * η + 2 * η) :=
    mul_le_mul_of_nonneg_left hE (by positivity)
  have hcoef : (1 + (2 : ℝ) ^ (-8 : ℤ)) * (68 * u) ≤ (2 : ℝ) ^ (-17 : ℤ) := by rw [hu]; norm_num
  have hcb : (1 + (2 : ℝ) ^ (-8 : ℤ)) * (2 * η) ≤ (2 : ℝ) ^ (-148 : ℤ) := by rw [hη]; norm_num
  have hcc : (1 + (2 : ℝ) ^ (-8 : ℤ)) * ((2 : ℝ) ^ (10 : ℤ) * η + 2 * η) + (2 : ℝ) ^ (-134 : ℤ) ≤
      (2 : ℝ) ^ (-133 : ℤ) := by rw [hη]; norm_num
  have t1 := mul_le_mul_of_nonneg_right hcoef hY0
  have t2 := mul_le_mul_of_nonneg_right hcb (abs_nonneg W)
  have hexp : (1 + (2 : ℝ) ^ (-8 : ℤ)) * ((68 * u) * Y + 2 * η * |W| + (2 : ℝ) ^ (10 : ℤ) * η + 2 * η) =
      ((1 + (2 : ℝ) ^ (-8 : ℤ)) * (68 * u)) * Y + ((1 + (2 : ℝ) ^ (-8 : ℤ)) * (2 * η)) * |W| +
        (1 + (2 : ℝ) ^ (-8 : ℤ)) * ((2 : ℝ) ^ (10 : ℤ) * η + 2 * η) := by ring
  rw [hexp] at hfin2
  have hgoal : ((2 : ℝ) ^ (-8 : ℤ) + (2 : ℝ) ^ (-17 : ℤ)) * Y =
      (2 : ℝ) ^ (-8 : ℤ) * Y + (2 : ℝ) ^ (-17 : ℤ) * Y := by ring
  rw [hgoal]
  clear_value η
  generalize (2 : ℝ) ^ (-8 : ℤ) = c8 at *
  generalize (2 : ℝ) ^ (-17 : ℤ) = c17 at *
  generalize (2 : ℝ) ^ (-148 : ℤ) = c148 at *
  generalize (2 : ℝ) ^ (-133 : ℤ) = c133 at *
  generalize (2 : ℝ) ^ (-134 : ℤ) = c134 at *
  generalize (2 : ℝ) ^ (10 : ℤ) = c10 at *
  linarith

end Claims.GemmaRmsNorm
