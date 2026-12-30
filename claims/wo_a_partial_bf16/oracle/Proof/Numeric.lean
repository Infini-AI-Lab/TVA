import Proof.Defs

/-!
# Numeric facts

The partial sums and magnitudes split at a trip's boundary; the step constants `rho`, `alpha` of
`acc += tl.dot` with 128 products; the loop's bound after 4 trips fits the claim's tolerance
(`bound4_le`); and the room `DotLift.dotAdd_step` asks for.
-/

namespace Claims.WoAPartial

open TVA

/-- `dotMag` is nonnegative. -/
theorem dotMag_nonneg (va vb : Nat → BF16) (n : Nat) : 0 ≤ dotMag va vb n :=
  Finset.sum_nonneg fun _ _ => mul_nonneg (Device.liftMag_nonneg _ _) (Device.liftMag_nonneg _ _)

/-- `dotMag` grows with the number of terms. -/
theorem dotMag_mono {va vb : Nat → BF16} {n m : Nat} (h : n ≤ m) :
    dotMag va vb n ≤ dotMag va vb m :=
  Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_subset_range.mpr h)
    fun _ _ _ => mul_nonneg (Device.liftMag_nonneg _ _) (Device.liftMag_nonneg _ _)

/-- The exact partial sum is bounded by its lifted magnitude. -/
theorem abs_dotSum_le (va vb : Nat → BF16) (n : Nat) : |dotSum va vb n| ≤ dotMag va vb n :=
  (Finset.abs_sum_le_sum_abs _ _).trans
    (Finset.sum_le_sum fun _ _ => Device.abs_mul_le_liftMag _ _ _ _)

/-- Trip `t`'s 128 values: `v (128·t + q)`. -/
def blk (t : Nat) (v : Nat → BF16) : Nat → BF16 := fun q => v (128 * t + q)

/-- The partial sum after trip `t` is the one before plus the trip's 128 products. -/
theorem dotSum_succ (va vb : Nat → BF16) (t : Nat) :
    dotSum va vb (128 * (t + 1)) = dotSum va vb (128 * t) + dotSum (blk t va) (blk t vb) 128 := by
  unfold dotSum blk
  rw [show 128 * (t + 1) = 128 * t + 128 by ring, Finset.sum_range_add]

/-- The same split for the lifted magnitudes. -/
theorem dotMag_succ (va vb : Nat → BF16) (t : Nat) :
    dotMag va vb (128 * (t + 1)) = dotMag va vb (128 * t) + dotMag (blk t va) (blk t vb) 128 := by
  unfold dotMag blk
  rw [show 128 * (t + 1) = 128 * t + 128 by ring, Finset.sum_range_add]

/-- A sum over `Fin 128` is `dotSum`. -/
theorem sum_fin_dotSum (va vb : Nat → BF16) :
    (∑ k : Fin 128, (va k).toRat * (vb k).toRat) = dotSum va vb 128 :=
  Fin.sum_univ_eq_sum_range (fun k => (va k).toRat * (vb k).toRat) 128

/-- A sum over `Fin 128` of lifted magnitudes is `dotMag`. -/
theorem sum_fin_dotMag (va vb : Nat → BF16) :
    (∑ k : Fin 128, Device.liftMag .bf16 (va k).toRat * Device.liftMag .bf16 (vb k).toRat) =
      dotMag va vb 128 :=
  Fin.sum_univ_eq_sum_range
    (fun k => Device.liftMag .bf16 (va k).toRat * Device.liftMag .bf16 (vb k).toRat) 128

/-- `rho` is nonnegative. -/
theorem rho_nonneg : 0 ≤ rho := by
  unfold rho DotLoop.stepRel Device.relDot16; norm_num [Format.binary32_u]

/-- `alpha` is nonnegative. -/
theorem alpha_nonneg : 0 ≤ alpha := by
  unfold alpha DotLoop.stepAbs Device.absDot16; norm_num [Format.binary32_u, Format.binary32_eta]

/-- `relDot16 128` and `absDot16 128` are nonnegative. -/
theorem rel_nonneg : 0 ≤ Device.relDot16 128 := by unfold Device.relDot16; norm_num
theorem abs_nonneg' : 0 ≤ Device.absDot16 128 := by unfold Device.absDot16; norm_num

/-- **The loop's bound after its 4 trips fits the tolerance**:
`bound rho alpha 4 B ≤ (2^-13 + 2^-18)·B + 2^-112`. -/
theorem bound4_le {B : ℚ} (hB : 0 ≤ B) :
    DotLoop.bound rho alpha 4 B ≤ (1 / 2 ^ 13 + 1 / 2 ^ 18) * B + 1 / 2 ^ 112 := by
  have h1 : (1 + rho) ^ 4 - 1 ≤ 1 / 2 ^ 13 + 1 / 2 ^ 18 := by
    unfold rho DotLoop.stepRel Device.relDot16; norm_num [Format.binary32_u]
  have h2 : (4 : ℚ) * (1 + rho) ^ 4 * alpha ≤ 1 / 2 ^ 112 := by
    unfold rho alpha DotLoop.stepRel DotLoop.stepAbs Device.relDot16 Device.absDot16
    norm_num [Format.binary32_u, Format.binary32_eta]
  unfold DotLoop.bound
  push_cast
  nlinarith [mul_le_mul_of_nonneg_right h1 hB]

/-- The bound after `t ≤ 4` trips is at most `2^-10·B + 2^-110`. -/
theorem bound_small {t : Nat} (ht : t ≤ 4) {B : ℚ} (hB : 0 ≤ B) :
    DotLoop.bound rho alpha t B ≤ 1 / 2 ^ 10 * B + 1 / 2 ^ 110 := by
  have hr : rho ≤ 1 / 2 ^ 14 := by
    unfold rho DotLoop.stepRel Device.relDot16; norm_num [Format.binary32_u]
  have ha : alpha ≤ 1 / 2 ^ 116 := by
    unfold alpha DotLoop.stepAbs Device.absDot16; norm_num [Format.binary32_u, Format.binary32_eta]
  have htq : (t : ℚ) ≤ 4 := by exact_mod_cast ht
  have ht0 : (0 : ℚ) ≤ t := Nat.cast_nonneg t
  have hb := DotLoop.bound_le rho_nonneg alpha_nonneg (t := t) (by nlinarith [rho_nonneg]) hB
  have h3 : 2 * (t : ℚ) * (rho * B + alpha) ≤ 8 * (1 / 2 ^ 14 * B + 1 / 2 ^ 116) := by
    have h4 : rho * B + alpha ≤ 1 / 2 ^ 14 * B + 1 / 2 ^ 116 := by
      nlinarith [mul_le_mul_of_nonneg_right hr hB]
    have h5 : 0 ≤ rho * B + alpha := by nlinarith [rho_nonneg, alpha_nonneg]
    nlinarith
  nlinarith

/-- The room `DotLift.dotAdd_step` asks for, from `|acc| ≤ 2^121` and `A ≤ 2^120`. -/
theorem room_le {vc A : ℚ} (hvc : |vc| ≤ 2 ^ 121) (hA : A ≤ 2 ^ 120) :
    2 * ((1 + Device.relDot16 128) * (|vc| + A) + Device.absDot16 128 +
        2 * Format.binary32.eta) ≤ Format.binary32.maxVal := by
  have hA0 : |vc| + A ≤ 2 ^ 121 + 2 ^ 120 := by linarith
  have hr : Device.relDot16 128 = 130 / 2 ^ 22 := by unfold Device.relDot16; norm_num
  have ha : Device.absDot16 128 = 130 / 2 ^ 126 := by unfold Device.absDot16; norm_num
  rw [hr, ha, Format.binary32_eta, Format.binary32_maxVal]
  have : (1 + (130 : ℚ) / 2 ^ 22) * (|vc| + A) ≤ (1 + 130 / 2 ^ 22) * (2 ^ 121 + 2 ^ 120) :=
    mul_le_mul_of_nonneg_left hA0 (by norm_num)
  norm_num at this ⊢
  linarith

end Claims.WoAPartial
