import TVA.Proof.Softmax.Exp

/-!
# Two bounds on the exponential

Real-analysis facts float proofs keep needing next to `TVA.Proof.Softmax.Exp` (whose
`exp_le_two_zpow`, `two_zpow_le_exp`, `abs_exp_sub_exp_le`, `one_add_pow_le` cover most cases):

* `Softmax.mul_exp_neg_le_one`: `x·e^(−x) ≤ 1` for every real `x` (the factor `(1 + c·|x|)·e^x` of
  `Device.ExpF32` stays bounded at negative arguments);
* `Softmax.exp_neg_le_two_zpow`: `e^(−x) ≤ 2^(−k)` for `x ≥ k ≥ 0`.
-/
namespace TVA.Softmax

/-- **`x·e^(−x) ≤ 1`** for every real `x`: bounds the factor `(1 + c·|x|)·e^x` of `Device.ExpF32`
at a negative argument. -/
theorem mul_exp_neg_le_one (x : ℝ) : x * Real.exp (-x) ≤ 1 := by
  have h1 := Real.add_one_le_exp x
  have h2 := Real.exp_pos (-x)
  have h3 : Real.exp x * Real.exp (-x) = 1 := by rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  nlinarith

/-- **`e^(−x) ≤ 2^(−k)`** for `x ≥ k ≥ 0`: a far-negative exponential is below a power of two. -/
theorem exp_neg_le_two_zpow {x : ℝ} {k : ℕ} (h : (k : ℝ) ≤ x) :
    Real.exp (-x) ≤ (2 : ℝ) ^ (-(k : ℤ)) := by
  apply exp_le_two_zpow
  have hl : Real.log 2 ≤ 1 := by
    have := Real.log_le_sub_one_of_pos (by norm_num : (0 : ℝ) < 2); linarith
  have hl0 := Real.log_pos (by norm_num : (1 : ℝ) < 2)
  have hk : (0 : ℝ) ≤ k := Nat.cast_nonneg k
  push_cast
  nlinarith

end TVA.Softmax
