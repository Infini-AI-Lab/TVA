import TVA.Proof

/-!
# The growth factor of the squared-sum tree

`tl.sum` of `n ≤ 512` squares along any tree has depth at most `511`: the factor
`(1 + 3·2⁻²⁴)^511 ≤ 1/(1 − 511·3·2⁻²⁴) ≤ 1 + (3/4)·2⁻¹³` (`Tree.one_add_pow_le_inv`,
`one_add_pow_le_quarter`) is what `Norm.sumsq_err` takes. (The
kit's `Tree.one_add_pow_le` gives `1 + 2·511·3·2⁻²⁴`, twice as much: too loose for the claim's
`2^-12`.)
-/

namespace Claims.LayerNormGatedFwd

open TVA

/-- `(1 + 3·2⁻²⁴)^k ≤ 1 + (3/4)·2⁻¹³` for `k ≤ 511`. -/
theorem one_add_pow_le_quarter (k : Nat) (hk : k ≤ 511) :
    (1 + 3 * (2 : ℚ) ^ (-24 : ℤ)) ^ k ≤ 1 + (3/4) * (2 : ℚ) ^ (-13 : ℤ) := by
  have hmono : (1 + 3 * (2 : ℚ) ^ (-24 : ℤ)) ^ k ≤ (1 + 3 * (2 : ℚ) ^ (-24 : ℤ)) ^ 511 :=
    pow_le_pow_right₀ (by norm_num) hk
  exact hmono.trans ((Tree.one_add_pow_le_inv (by positivity) (by norm_num)).trans (by norm_num))

end Claims.LayerNormGatedFwd
