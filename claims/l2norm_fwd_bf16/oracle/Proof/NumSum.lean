import TVA.Proof

/-!
# The squared-sum error bound

`tl.sum1c` computes, on each row, a tree-shaped sum of `n ≤ 512` `f32` values, along a tree of
depth at most `n − 1 ≤ 511`. `Norm.sumsq_err` needs a bound `(1 + 3·2⁻²⁴)^511 ≤ 1 + c`; the kit's
`Tree.one_add_pow_le` gives `c = 2·511·3·2⁻²⁴`, too weak for the `2⁻¹³` the row sum is stated
with, so the sharper `c = (3/4)·2⁻¹³` comes from the kit's `Tree.one_add_pow_le_div`.
-/

namespace Claims.L2NormFwd

open TVA

/-- `(1 + 3·2⁻²⁴)^k ≤ 1 + (3/4)·2⁻¹³` for `k ≤ 511`. -/
theorem one_add_pow_le_quarter (k : Nat) (hk : k ≤ 511) :
    (1 + 3 * (2 : ℚ) ^ (-24 : ℤ)) ^ k ≤ 1 + (3/4) * (2 : ℚ) ^ (-13 : ℤ) := by
  have hmono : (1 + 3 * (2 : ℚ) ^ (-24 : ℤ)) ^ k ≤ (1 + 3 * (2 : ℚ) ^ (-24 : ℤ)) ^ 511 :=
    pow_le_pow_right₀ (by norm_num) hk
  exact hmono.trans ((Tree.one_add_pow_le_div (by positivity) (by norm_num)).trans (by norm_num))

end Claims.L2NormFwd
