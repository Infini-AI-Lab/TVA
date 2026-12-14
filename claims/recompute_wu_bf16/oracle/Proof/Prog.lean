import Proof.Cfg
import TVA.Proof
import Proof.Lane

/-!
# The loop bounds

The proof walks the generated code (`Translated`, in `Claim.lean`) directly. This file holds the
one arithmetic fact about its loop bounds.
-/

namespace Claims.RecomputeWU

open TVA

/-- The loop bound `tl.cdiv(N, 64)` as Python computes it is the natural `(N + 63) / 64`. -/
theorem fd_bound (N : Nat) :
    (IntV.ofInt (tl.py.floordiv ((N : ℤ) + (((64 : Nat) : ℤ) - 1)) ((64 : Nat) : ℤ)) : I32) =
      IntV.ofNat ((N + (64 - 1)) / 64) := by
  have : tl.py.floordiv ((N : ℤ) + (((64 : Nat) : ℤ) - 1)) ((64 : Nat) : ℤ) = (((N + (64 - 1)) / 64 : Nat) : ℤ) := by
    unfold tl.py.floordiv
    rw [Int.fdiv_eq_ediv_of_nonneg _ (by norm_num)]
    omega
  rw [this]; rfl

end Claims.RecomputeWU
