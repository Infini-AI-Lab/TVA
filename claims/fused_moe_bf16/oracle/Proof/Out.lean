import TVA.Proof
import Claim

/-!
# What one element of `C` holds

`OutEl` is the content of the claim's `Ensures.out` for one element: the clause for the flat index `f`, the column
`c` and the position `pos` that holds `f`, about the value `cv` of `C f c`, with the values of `A`, `B`, `W` and
`expert_ids` as functions. A program of the grid establishes it for every element of its tile; the tiles
together are the claim's `Ensures` (`Proof.Foot`).
-/

namespace Claims.FusedMoe

open TVA

/-- The clause of `Ensures.out` at `(f, c, pos)`, for the stored value `cv`. -/
def OutEl (d : Inst) (A : Nat → Nat → BF16) (B : Nat → Nat → Nat → BF16) (W : Nat → F32) (EID : Nat → I32)
    (f c pos : Nat) (cv : BF16) : Prop :=
  (if (EID (pos / d.BM)).toInt = -(1 : ℤ) then FloatV.NaNEq cv (FloatV.ofRat (0 : ℚ) : BF16) else (∀ k, k < d.K → (A (f / d.top_k) k).isFinite = true) → ((∀ k, k < d.K → (B (Int.toNat ((EID (pos / d.BM)).toInt)) c k).isFinite = true) → ((dotMag_ok d A B f (Int.toNat ((EID (pos / d.BM)).toInt)) c ∧ dotMag d A B f (Int.toNat ((EID (pos / d.BM)).toInt)) c ≤ ((2 ^ 120 : ℕ) : ℝ)) → (∃ u : F32, ((u.isFinite = true) ∧ (u.isFinite = true ∧ dsum_ok d A B f (Int.toNat ((EID (pos / d.BM)).toInt)) c ∧ tol_ok d A B f (Int.toNat ((EID (pos / d.BM)).toInt)) c ∧ |u.toReal - (dsum d A B f (Int.toNat ((EID (pos / d.BM)).toInt)) c)| ≤ tol d A B f (Int.toNat ((EID (pos / d.BM)).toInt)) c)) ∧ (if d.rw = true then (FloatV.NaNEq cv ((FloatV.mul u (W f)).cvt : BF16)) ∧ ((dsum_ok d A B f (Int.toNat ((EID (pos / d.BM)).toInt)) c ∧ tol_ok d A B f (Int.toNat ((EID (pos / d.BM)).toInt)) c ∧ (W f).isFinite = true ∧ ((|dsum d A B f (Int.toNat ((EID (pos / d.BM)).toInt)) c|) + (tol d A B f (Int.toNat ((EID (pos / d.BM)).toInt)) c)) * (|(W f).toReal|) ≤ ((2 ^ 126 : ℕ) : ℝ)) → (((FloatV.mul u (W f)).isFinite = true) ∧ (cv.isFinite = true))) else (FloatV.NaNEq cv (u.cvt : BF16)) ∧ ((dsum_ok d A B f (Int.toNat ((EID (pos / d.BM)).toInt)) c ∧ tol_ok d A B f (Int.toNat ((EID (pos / d.BM)).toInt)) c ∧ (|dsum d A B f (Int.toNat ((EID (pos / d.BM)).toInt)) c|) + (tol d A B f (Int.toNat ((EID (pos / d.BM)).toInt)) c) ≤ ((Format.bfloat16.maxVal : ℚ) : ℝ)) → (cv.isFinite = true)))))))

end Claims.FusedMoe
