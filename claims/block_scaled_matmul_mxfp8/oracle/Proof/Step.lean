import Claim
import TVA.Proof
import Proof.Basic
import Proof.Tol
import Proof.Num

/-!
# One step of the loop

The accumulator's error after `t` steps of `tl.dot_scaled` bounds it after `t + 1`, the room
condition the library's rule asks for follows from the room assumption of the claim, and at the end of the loop the
accumulator is within `vTol` of the exact result.
-/

namespace Claims.BlockScaledMxfp8

open TVA

/-- Step `t`'s products, summed over `Fin 128`, are `chunkSum p t`. -/
theorem sum_chunk {d : Inst} {m : Mem} {i j : Nat} (t : Nat) :
    (∑ k : Fin 128, prods d m i j (128 * t + (k : Nat))) = chunkSum (prods d m i j) t :=
  (Fin.sum_univ_eq_sum_range (fun k => prods d m i j (128 * t + k)) 128).trans rfl

/-- Step `t`'s products' magnitudes, summed over `Fin 128`, are `chunkAbsQ p t`. -/
theorem sum_abs_chunk {d : Inst} {m : Mem} {i j : Nat} (t : Nat) :
    (∑ k : Fin 128, |prods d m i j (128 * t + (k : Nat))|) = chunkAbsQ (prods d m i j) t :=
  (Fin.sum_univ_eq_sum_range (fun k => |prods d m i j (128 * t + k)|) 128).trans rfl

/-- **One loop step**: if the accumulator is within `tolQ p t` of `partSumQ p t`, one
`tl.dot_scaled` step (with the library rule's error) leaves it within `tolQ p (t + 1)`. -/
theorem step_inv {p : Nat → ℚ} {t : Nat} {acc acc' cs : ℚ}
    (hinv : |acc - partSumQ p t| ≤ tolQ p t) (hcs : cs = chunkSum p t)
    (hstep : |acc' - (acc + cs)| ≤ rhoQ * (|acc| + chunkAbsQ p t) + alphaQ) :
    |acc' - partSumQ p (t + 1)| ≤ tolQ p (t + 1) := by
  have hsucc : partSumQ p (t + 1) = partSumQ p t + chunkSum p t := partSum_succ p t
  have hsplit : acc' - partSumQ p (t + 1) = (acc' - (acc + cs)) + (acc - partSumQ p t) := by
    rw [hsucc, hcs]; ring
  have h1 : |acc' - partSumQ p (t + 1)| ≤ |acc' - (acc + cs)| + |acc - partSumQ p t| := by
    rw [hsplit]; exact abs_add_le _ _
  have ha : |acc| ≤ |partSumQ p t| + tolQ p t := abs_le_of_abs_sub_le hinv
  have hchunk : 0 ≤ chunkAbsQ p t := by
    simp only [chunkAbsQ]
    exact Finset.sum_nonneg (fun e _ => abs_nonneg _)
  have hρ : (0:ℚ) ≤ rhoQ := le_of_lt rho_pos
  have hmul : rhoQ * (|acc| + chunkAbsQ p t) ≤ rhoQ * (|partSumQ p t| + tolQ p t + chunkAbsQ p t) :=
    mul_le_mul_of_nonneg_left (by linarith) hρ
  have htol : tolQ p (t + 1) =
      tolQ p t + rhoQ * (|partSumQ p t| + tolQ p t + chunkAbsQ p t) + alphaQ := by
    simp only [tolQ]
  rw [htol]
  linarith

/-- **The room of one step**: an accumulator within `tolQ p t` of `partSumQ p t` leaves room in
`float32` for one more step of `128` products, when the output element has room (the claim's `room` assumption). -/
theorem room_step {p : Nat → ℚ} {t K : Nat} {acc : ℚ}
    (hinv : |acc - partSumQ p t| ≤ tolQ p t) (htK : 128 * (t + 1) ≤ K) (htT : t ≤ K / 128)
    (hroom : dotAbsQ p K + tolQ p (K / 128) ≤ 2 ^ (127 : ℤ)) :
    |acc| + chunkAbsQ p t + (rhoQ * (|acc| + chunkAbsQ p t) + alphaQ) ≤
      Format.binary32.maxVal := by
  have ha : |acc| ≤ |partSumQ p t| + tolQ p t := abs_le_of_abs_sub_le hinv
  have hmag : |partSumQ p t| + chunkAbsQ p t ≤ dotAbsQ p K := mag_le_dotAbs p htK
  have ht2 : tolQ p t ≤ tolQ p (K / 128) := tol_mono p htT
  have hchunk : 0 ≤ chunkAbsQ p t := by
    simp only [chunkAbsQ]
    exact Finset.sum_nonneg (fun e _ => abs_nonneg _)
  have hX : |acc| + chunkAbsQ p t ≤ 2 ^ (127 : ℤ) := by linarith
  exact room_le hX

/-- **The end of the loop**: an accumulator within `tolQ` of `partSumQ` after `K / 128` steps is
within `2^-14 μ + 2^-108` of the exact result. -/
theorem acc_ref_bound {d : Inst} (hd : d.ok) {p : Nat → ℚ} {acc : ℚ}
    (hinv : |acc - partSumQ p (d.K / 128)| ≤ tolQ p (d.K / 128)) :
    |acc - dotSumQ p d.K| ≤ 2 ^ (-14 : ℤ) * stepMagQ p (d.K / 128) + 2 ^ (-108 : ℤ) := by
  have hK : d.K ≤ 2 ^ 17 := hd.K_ok.2
  have hT : d.K / 128 ≤ 2 ^ 10 := by
    have h : (2:Nat) ^ 17 = 131072 := by norm_num
    omega
  have href : partSumQ p (d.K / 128) = dotSumQ p d.K := partSum_ref hd _
  have htol := tol_le_vTol p hT
  rw [href] at hinv
  linarith

end Claims.BlockScaledMxfp8
