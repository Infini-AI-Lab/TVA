import TVA.Proof.Float.Device

/-!
# `tl.exp` of a rounded argument: other forms of `Device.ExpF32.near`

`Device.ExpF32.near` bounds `tl.exp(t)` for a finite `t` within `δ` of a real `D` by
`((1 + 2^-22 + 2^-23·(|D| + δ))·e^δ − 1)·e^D + 2^-140`. The forms here are the ones claims state:

* `Device.ExpF32.near_errE`: the same bound written `(1 + rel)·e^(D+δ) − e^D + 2^-140` with
  `rel = 2^-22 + 2^-23·(|D| + δ)` (a claim's `errE`);
* `Device.ExpF32.room_le64`: `D ≤ 64` and `δ ≤ |D|·2^-24 + 2^-150` (one `float32` rounding of `D`)
  leave the room `D + δ ≤ 88`; `Device.ExpF32.near_le64` is `near_errE` with that room;
* `Device.ExpF32.near_quad`: for `δ ≤ 1`, the factor `e^δ` bounded by `1 + δ·(1 + δ)`:
  within `(rel·(1 + δ·(1 + δ)) + δ·(1 + δ))·e^D + 2^-140`, sharper than `near_lin`'s `11/10`;
* `Device.ExpF32.near_lin_sharp`: for `δ ≤ 1/4` and `|D| ≤ 2^20`, the linear form with the factor
  `1 + δ`: within `(1 + δ)·(δ + rel)·e^D + 2^-140`.
-/
namespace TVA.Device

/-- **`Device.ExpF32.near` in the `errE` form**: a finite `t` within `δ` of `D` with
`D + δ ≤ 88` gives a finite result within
`(1 + (2^-22 + 2^-23·(|D| + δ)))·e^(D+δ) − e^D + 2^-140` of `e^D`. -/
theorem ExpF32.near_errE {P : Platform} (h : Device.ExpF32 P) {t r : F32}
    (hr : P.math .exp .binary32 t r) (ht : t.isFinite = true) {D δ : ℝ}
    (htD : |t.toReal - D| ≤ δ) (hroom : D + δ ≤ 88) :
    r.isFinite = true ∧ |r.toReal - Real.exp D| ≤
      (1 + (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (|D| + δ))) * Real.exp (D + δ) - Real.exp D +
        2 ^ (-140 : ℤ) := by
  obtain ⟨h1, h2⟩ := h.near hr ht htD hroom
  refine ⟨h1, h2.trans (le_of_eq ?_)⟩
  rw [Real.exp_add]; ring

/-- **The room of `ExpF32.near` for a rounded exponent at most `64`**: `D ≤ 64` and
`δ ≤ |D|·2^-24 + 2^-150` give `D + δ ≤ 88`. -/
theorem ExpF32.room_le64 {D δ : ℝ} (hD : D ≤ 64)
    (hδ : δ ≤ |D| * 2 ^ (-24 : ℤ) + 2 ^ (-150 : ℤ)) : D + δ ≤ 88 := by
  have k2 : (2 : ℝ) ^ (-150 : ℤ) ≤ 1 := by norm_num
  rw [show (2 : ℝ) ^ (-24 : ℤ) = 1 / 16777216 by norm_num] at hδ
  rcases abs_cases D with ⟨h, -⟩ | ⟨h, -⟩ <;> rw [h] at hδ <;> linarith

/-- **`ExpF32.near_errE` for a rounded exponent at most `64`**: a finite `t` within
`δ ≤ |D|·2^-24 + 2^-150` of `D ≤ 64` gives a finite result within
`(1 + (2^-22 + 2^-23·(|D| + δ)))·e^(D+δ) − e^D + 2^-140` of `e^D`. -/
theorem ExpF32.near_le64 {P : Platform} (h : Device.ExpF32 P) {t r : F32}
    (hr : P.math .exp .binary32 t r) (ht : t.isFinite = true) {D δ : ℝ} (hD : D ≤ 64)
    (hδ : δ ≤ |D| * 2 ^ (-24 : ℤ) + 2 ^ (-150 : ℤ)) (htD : |t.toReal - D| ≤ δ) :
    r.isFinite = true ∧ |r.toReal - Real.exp D| ≤
      (1 + (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (|D| + δ))) * Real.exp (D + δ) - Real.exp D +
        2 ^ (-140 : ℤ) :=
  h.near_errE hr ht htD (ExpF32.room_le64 hD hδ)

/-- `e^δ ≤ 1 + δ·(1 + δ)` for `0 ≤ δ ≤ 1`. -/
private theorem exp_le_one_add_mul_one_add {δ : ℝ} (h0 : 0 ≤ δ) (h1 : δ ≤ 1) :
    Real.exp δ ≤ 1 + δ * (1 + δ) := by
  have := (abs_le.mp (Real.abs_exp_sub_one_sub_id_le (x := δ) (by rw [abs_of_nonneg h0]; exact h1))).2
  nlinarith

/-- **`tl.exp` of a rounded argument, the `1 + δ` form**: a finite `t` within `δ ≤ 1` of `D` with
`D + δ ≤ 88` gives a finite result within
`((2^-22 + 2^-23·(|D| + δ))·(1 + δ·(1 + δ)) + δ·(1 + δ))·e^D + 2^-140` of `e^D`. -/
theorem ExpF32.near_quad {P : Platform} (h : Device.ExpF32 P) {t r : F32}
    (hr : P.math .exp .binary32 t r) (ht : t.isFinite = true) {D δ : ℝ}
    (htD : |t.toReal - D| ≤ δ) (hδ : δ ≤ 1) (hroom : D + δ ≤ 88) :
    r.isFinite = true ∧ |r.toReal - Real.exp D| ≤
      ((2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (|D| + δ)) * (1 + δ * (1 + δ)) + δ * (1 + δ)) *
        Real.exp D + 2 ^ (-140 : ℤ) := by
  obtain ⟨h1, h2⟩ := h.near hr ht htD hroom
  refine ⟨h1, h2.trans ?_⟩
  have hδ0 : 0 ≤ δ := (abs_nonneg _).trans htD
  have hc0 : (0 : ℝ) ≤ 2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (|D| + δ) := by positivity
  have hexp := exp_le_one_add_mul_one_add hδ0 hδ
  have h3 : (1 + 2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (|D| + δ)) * Real.exp δ ≤
      (1 + 2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (|D| + δ)) * (1 + δ * (1 + δ)) :=
    mul_le_mul_of_nonneg_left hexp (by linarith)
  have h4 : (1 + 2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (|D| + δ)) * Real.exp δ - 1 ≤
      (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (|D| + δ)) * (1 + δ * (1 + δ)) + δ * (1 + δ) := by
    nlinarith
  exact add_le_add (mul_le_mul_of_nonneg_right h4 (Real.exp_pos D).le) le_rfl

/-- `e^δ ≤ 1 + δ + (5/9)·δ²` for `0 ≤ δ ≤ 1/4`. -/
private theorem exp_le_quad59 {δ : ℝ} (h0 : 0 ≤ δ) (h1 : δ ≤ 1 / 4) :
    Real.exp δ ≤ 1 + δ + 5 / 9 * δ ^ 2 := by
  have h := Real.exp_bound' h0 (by linarith) (n := 3) (by norm_num)
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at h
  norm_num at h
  have h3 : δ ^ 3 ≤ δ ^ 2 * (1 / 4) := by
    have : δ ^ 3 = δ ^ 2 * δ := by ring
    rw [this]; exact mul_le_mul_of_nonneg_left h1 (sq_nonneg _)
  nlinarith

/-- **`tl.exp` of a rounded argument, linear with the factor `1 + δ`**: a finite `t` within
`δ ≤ 1/4` of `D` (`|D| ≤ 2^20`, `D + δ ≤ 88`) gives a finite result within
`(1 + δ)·(δ + 2^-22 + 2^-23·(|D| + δ))·e^D + 2^-140` of `e^D` (`near_lin` has `11/10`). -/
theorem ExpF32.near_lin_sharp {P : Platform} (h : Device.ExpF32 P) {t r : F32}
    (hr : P.math .exp .binary32 t r) (ht : t.isFinite = true) {D δ : ℝ}
    (htD : |t.toReal - D| ≤ δ) (hδ : δ ≤ 1 / 4) (hD : |D| ≤ 2 ^ 20) (hroom : D + δ ≤ 88) :
    r.isFinite = true ∧ |r.toReal - Real.exp D| ≤
      (1 + δ) * (δ + (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (|D| + δ))) * Real.exp D +
        2 ^ (-140 : ℤ) := by
  obtain ⟨h1, h2⟩ := h.near hr ht htD hroom
  refine ⟨h1, h2.trans ?_⟩
  have hδ0 : 0 ≤ δ := (abs_nonneg _).trans htD
  refine add_le_add (mul_le_mul_of_nonneg_right ?_ (Real.exp_pos D).le) le_rfl
  have hR : (2 : ℝ) ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (|D| + δ) ≤ 4 / 5 := by
    have := mul_le_mul_of_nonneg_left (by linarith : |D| + δ ≤ 2 ^ 20 + 1)
      (by positivity : (0 : ℝ) ≤ 2 ^ (-23 : ℤ))
    have e : (2 : ℝ) ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (2 ^ 20 + 1) ≤ 4 / 5 := by norm_num
    linarith
  have hR0 : (0 : ℝ) ≤ 2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (|D| + δ) := by positivity
  have e : (1 + 2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (|D| + δ) : ℝ) =
      1 + (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (|D| + δ)) := by ring
  rw [e]
  generalize (2 : ℝ) ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (|D| + δ) = R at hR hR0 ⊢
  have hexp := exp_le_quad59 hδ0 hδ
  have h3 : (1 + R) * Real.exp δ ≤ (1 + R) * (1 + δ + 5 / 9 * δ ^ 2) :=
    mul_le_mul_of_nonneg_left hexp (by linarith)
  have h4 : R * δ ^ 2 ≤ 4 / 5 * δ ^ 2 := mul_le_mul_of_nonneg_right hR (sq_nonneg _)
  nlinarith

end TVA.Device
