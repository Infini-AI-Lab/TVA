import TVA.Proof

/-!
# The growth factor of the squared-sum tree

`tl.sum` of `n ≤ 512` squares along any tree has depth at most `511`: the factor
`(1 + 3·2⁻²⁴)^511 ≤ 1 + (3/4)·2⁻¹³` (`one_add_pow_le_quarter`) is what `Norm.sumsq_err` takes. (The
kit's `Tree.one_add_pow_le` gives `1 + 2·511·3·2⁻²⁴`, twice as much: too loose for the claim's
`2^-12`.)
-/

namespace Claims.LayerNormGatedFwd

open TVA

/-- The geometric series bound: for `c ≥ 0`, `(1 + c)^k · (1 − k·c) ≤ 1`. -/
theorem geom_mul_le_one (c : ℚ) (hc : 0 ≤ c) (k : Nat) :
    (1 + c) ^ k * (1 - (k : ℚ) * c) ≤ 1 := by
  induction k with
  | zero => norm_num
  | succ k ih =>
    have h1 : (0:ℚ) ≤ 1 + c := by linarith
    have hge : (1:ℚ) ≤ (1 + c) ^ (k + 1) := one_le_pow₀ (by linarith)
    have hmul : (1 + c) * ((1 + c) ^ k * (1 - (k : ℚ) * c)) ≤ (1 + c) * 1 :=
      mul_le_mul_of_nonneg_left ih h1
    have hpow : (1 + c) ^ (k + 1) = (1 + c) ^ k * (1 + c) := pow_succ _ _
    have hcast : ((k + 1 : Nat) : ℚ) = (k : ℚ) + 1 := by push_cast; ring
    rw [hpow, hcast]
    nlinarith [hmul, hge, hc, mul_nonneg hc (pow_nonneg h1 k)]

/-- `(1 + 3·2⁻²⁴)^511 ≤ 1 + (3/4)·2⁻¹³`, the sharper form of `one_add_pow_le`. -/
theorem one_add_pow_511_le_quarter :
    ((1 + 3 * (2 : ℚ) ^ (-24 : ℤ)) ^ 511 : ℚ) ≤ 1 + (3/4) * (2 : ℚ) ^ (-13 : ℤ) := by
  have hc : (0:ℚ) ≤ 3 * (2 : ℚ) ^ (-24 : ℤ) := by positivity
  have key : (1 + 3 * (2 : ℚ) ^ (-24 : ℤ)) ^ 511 *
      (1 - (511 : ℚ) * (3 * (2 : ℚ) ^ (-24 : ℤ))) ≤ 1 :=
    geom_mul_le_one _ hc 511
  have hpos : (0:ℚ) < 1 - (511 : ℚ) * (3 * (2 : ℚ) ^ (-24 : ℤ)) := by norm_num
  have h2 : (1 + 3 * (2 : ℚ) ^ (-24 : ℤ)) ^ 511 ≤
      1 / (1 - (511 : ℚ) * (3 * (2 : ℚ) ^ (-24 : ℤ))) := by
    rw [le_div_iff₀ hpos]
    simpa using key
  have h3 : (1:ℚ) / (1 - (511 : ℚ) * (3 * (2 : ℚ) ^ (-24 : ℤ))) ≤
      1 + (3/4) * (2 : ℚ) ^ (-13 : ℤ) := by
    norm_num
  exact h2.trans h3

/-- `(1 + 3·2⁻²⁴)^k ≤ 1 + (3/4)·2⁻¹³` for `k ≤ 511`. -/
theorem one_add_pow_le_quarter (k : Nat) (hk : k ≤ 511) :
    (1 + 3 * (2 : ℚ) ^ (-24 : ℤ)) ^ k ≤ 1 + (3/4) * (2 : ℚ) ^ (-13 : ℤ) := by
  have hmono : (1 + 3 * (2 : ℚ) ^ (-24 : ℤ)) ^ k ≤ (1 + 3 * (2 : ℚ) ^ (-24 : ℤ)) ^ 511 :=
    pow_le_pow_right₀ (by norm_num) hk
  exact hmono.trans one_add_pow_511_le_quarter

end Claims.LayerNormGatedFwd
