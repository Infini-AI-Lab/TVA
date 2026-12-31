import TVA.Proof.Float.Tree

/-!
# Sharp bounds on `(1 + x)^n`

The growth factor of a chain of `n` roundings, each within a relative `x`, is `(1 + x)^n`
(`Tree.errBound`, `sum_err_approx`, …). `Tree.one_add_pow_le` bounds it by `1 + 2nx` (`n·x ≤ 1`);
the lemmas here are sharp to first order, for tolerances that leave no factor `2`:

* `Tree.one_add_pow_mul_le_one`: `(1 + x)^n·(1 − n·x) ≤ 1` (any `n`), so
  `Tree.one_add_pow_le_inv`: `(1 + x)^n ≤ 1/(1 − n·x)` and `Tree.one_add_pow_le_div`:
  `(1 + x)^n ≤ 1 + n·x/(1 − n·x)` for `n·x < 1`;
* `Tree.one_add_pow_le_of_le`: `n·x ≤ c < 1` gives `(1 + x)^n ≤ 1 + n·x/(1 − c)` (for example
  `c = 1/16`: `1 + (16/15)·n·x`);
* `Tree.one_add_pow_le_sq`: `(1 + x)^n ≤ 1 + n·x·(1 + n·x)` for `n·x ≤ 1`;
* `Tree.one_add_pow_sub_one_le`: `(1 + x)^n − 1 ≤ n·x·(1 + x)^n` (any `n`).

They hold in any ordered field (`ℚ` for `Tree.errBound`, `ℝ` for real bounds). With concrete
numbers, finish with `norm_num` (`(1 + 3·2^-24)^511 ≤ 1 + (3/4)·2^-13` is `one_add_pow_le_div`
then `norm_num`).
-/
namespace TVA.Tree

variable {α : Type*} [Field α] [LinearOrder α] [IsStrictOrderedRing α]

/-- **The geometric bound**: `(1 + x)^n·(1 − n·x) ≤ 1` for `x ≥ 0` and every `n`. -/
theorem one_add_pow_mul_le_one {x : α} (hx : 0 ≤ x) (n : ℕ) :
    (1 + x) ^ n * (1 - n * x) ≤ 1 := by
  induction n with
  | zero => simp
  | succ k ih =>
    have h1 : (0 : α) ≤ 1 + x := by linarith
    have hge : (1 : α) ≤ (1 + x) ^ (k + 1) := one_le_pow₀ (by linarith)
    have hmul : (1 + x) * ((1 + x) ^ k * (1 - (k : α) * x)) ≤ (1 + x) * 1 :=
      mul_le_mul_of_nonneg_left ih h1
    have hx1 : x * 1 ≤ x * (1 + x) ^ (k + 1) := mul_le_mul_of_nonneg_left hge hx
    rw [pow_succ] at hx1 ⊢
    push_cast
    have e : (1 + x) ^ k * (1 + x) * (1 - (k + 1) * x) =
        (1 + x) * ((1 + x) ^ k * (1 - (k : α) * x)) - x * ((1 + x) ^ k * (1 + x)) := by ring
    rw [e]; linarith

/-- `(1 + x)^n ≤ 1/(1 − n·x)` for `x ≥ 0` and `n·x < 1`. -/
theorem one_add_pow_le_inv {x : α} (hx : 0 ≤ x) {n : ℕ} (h : n * x < 1) :
    (1 + x) ^ n ≤ 1 / (1 - n * x) := by
  rw [le_div_iff₀ (by linarith)]
  exact one_add_pow_mul_le_one hx n

/-- **`(1 + x)^n ≤ 1 + n·x/(1 − n·x)`** for `x ≥ 0` and `n·x < 1`: sharp to first order. -/
theorem one_add_pow_le_div {x : α} (hx : 0 ≤ x) {n : ℕ} (h : n * x < 1) :
    (1 + x) ^ n ≤ 1 + n * x / (1 - n * x) := by
  have e : 1 + n * x / (1 - n * x) = 1 / (1 - n * x) := by
    field_simp [(by linarith : (1 : α) - n * x ≠ 0)]
    ring
  rw [e]; exact one_add_pow_le_inv hx h

/-- **`(1 + x)^n ≤ 1 + n·x/(1 − c)`** for `x ≥ 0` and `n·x ≤ c < 1` (with `c = 1/16`: at most
`1 + (16/15)·n·x`). -/
theorem one_add_pow_le_of_le {x c : α} (hx : 0 ≤ x) {n : ℕ} (h : n * x ≤ c) (hc : c < 1) :
    (1 + x) ^ n ≤ 1 + n * x / (1 - c) := by
  refine (one_add_pow_le_div hx (lt_of_le_of_lt h hc)).trans ?_
  have hnx : 0 ≤ (n : α) * x := mul_nonneg (Nat.cast_nonneg n) hx
  have h1 : 0 < 1 - c := by linarith
  have := div_le_div_of_nonneg_left hnx h1 (by linarith : 1 - c ≤ 1 - n * x)
  linarith

/-- **`(1 + x)^n ≤ 1 + n·x·(1 + n·x)`** for `x ≥ 0` and `n·x ≤ 1`. -/
theorem one_add_pow_le_sq {x : α} (hx : 0 ≤ x) {n : ℕ} (h : n * x ≤ 1) :
    (1 + x) ^ n ≤ 1 + n * x * (1 + n * x) := by
  induction n with
  | zero => simp
  | succ k ih =>
    push_cast at h ⊢
    have hk : (k : α) * x ≤ 1 := by nlinarith
    have ih' := ih hk
    have h1 : (0 : α) ≤ 1 + x := by linarith
    have hk0 : (0 : α) ≤ k := Nat.cast_nonneg k
    -- `k²·x ≤ k + 1` from `(k + 1)·x ≤ 1`
    have hkk : (k : α) * k * x ≤ k + 1 := by nlinarith
    rw [pow_succ]
    calc (1 + x) ^ k * (1 + x) ≤ (1 + k * x * (1 + k * x)) * (1 + x) :=
          mul_le_mul_of_nonneg_right ih' h1
      _ ≤ 1 + (k + 1) * x * (1 + (k + 1) * x) := by nlinarith [mul_nonneg hx hx, mul_nonneg hk0 hx]

/-- `(1 + x)^n − 1 ≤ n·x·(1 + x)^n` for `x ≥ 0` and every `n`. -/
theorem one_add_pow_sub_one_le {x : α} (hx : 0 ≤ x) (n : ℕ) :
    (1 + x) ^ n - 1 ≤ n * x * (1 + x) ^ n := by
  induction n with
  | zero => simp
  | succ n ih =>
    have e : (1 + x) ^ (n + 1) - 1 = (1 + x) * ((1 + x) ^ n - 1) + x := by ring
    rw [e]
    push_cast
    have h2 : (1 + x) * ((1 + x) ^ n - 1) ≤ (1 + x) * (n * x * (1 + x) ^ n) :=
      mul_le_mul_of_nonneg_left ih (by linarith)
    have h3 : x ≤ x * (1 + x) ^ (n + 1) := by
      have : 1 ≤ (1 + x) ^ (n + 1) := one_le_pow₀ (by linarith)
      nlinarith
    have e2 : (1 + x) * (n * x * (1 + x) ^ n) = n * x * (1 + x) ^ (n + 1) := by ring
    nlinarith

end TVA.Tree
