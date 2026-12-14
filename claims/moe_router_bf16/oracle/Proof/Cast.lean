import Proof.Defs
import TVA.Proof

/-!
# Casts: `binary32`'s rounding unit and smallest-error constants, in `ℝ`

The library's error lemmas are stated in `ℚ`; the claim's tolerances are in `ℝ`. These are the
identities that move between them, plus the basic positivity facts.
-/

namespace Claims.MoeRouter

open TVA

/-- `binary32` is a regular format. -/
theorem bin32_regular : Format.binary32.Regular :=
  Format.binary32_regular

/-- `binary32` has infinities and NaNs. -/
theorem bin32_specials : Format.binary32.specials ≠ .finite := by
  simp [Format.binary32]

/-- `u ≤ 1/16` for `binary32`. -/
theorem bin32_u_le : Format.binary32.u ≤ 1 / 16 := by
  rw [Format.binary32_u]
  norm_num

/-- `0 < u` for `binary32`. -/
theorem bin32_u_pos : (0 : ℚ) < Format.binary32.u := by
  rw [Format.binary32_u]
  norm_num

/-- The library's `u`, as `u32`. -/
theorem u32_eq : ((Format.binary32.u : ℚ) : ℝ) = u32 := by
  rw [Format.binary32_u]
  norm_num [u32]

/-- The library's `eta`, as `eta32`. -/
theorem eta32_eq : ((Format.binary32.eta : ℚ) : ℝ) = eta32 := by
  rw [Format.binary32_eta]
  norm_num [eta32]

/-- `0 < u32`. -/
theorem u32_pos : (0 : ℝ) < u32 := by
  norm_num [u32]

/-- `0 < eta32`. -/
theorem eta32_pos : (0 : ℝ) < eta32 := by
  norm_num [eta32]

/-- `u32 ≤ 1/16`. -/
theorem u32_le : u32 ≤ 1 / 16 := by
  norm_num [u32]

/-- The largest finite `binary32`, in `ℝ`. -/
theorem maxVal32_eq :
    ((Format.binary32.maxVal : ℚ) : ℝ) = (2 : ℝ) ^ (128 : ℤ) - (2 : ℝ) ^ (104 : ℤ) := by
  rw [Format.binary32_maxVal]
  norm_num

theorem zero_bf16_rat : (FloatV.ofPat 0 : BF16).toRat = 0 := by decide +kernel
theorem zero_bf16_fin : (FloatV.ofPat 0 : BF16).isFinite = true := by decide +kernel

/-- `tolL` is nonnegative. -/
theorem tolL_nonneg (d : Inst) (S : ℝ) (hS : 0 ≤ S) : 0 ≤ tolL d S := by
  have hu : 0 ≤ u32 := by unfold u32; positivity
  have he : 0 ≤ eta32 := by unfold eta32; positivity
  have hG1 : 1 ≤ (1 + 3 * u32) ^ Nat.clog 2 d.BLOCK := one_le_pow₀ (by linarith)
  rw [tolL_eq]
  generalize (1 + 3 * u32) ^ Nat.clog 2 d.BLOCK = G at hG1 ⊢
  have : 0 ≤ (1 + u32) * S + d.hidden * eta32 := by positivity
  have : 0 ≤ (G - 1) * ((1 + u32) * S + d.hidden * eta32) := mul_nonneg (by linarith) this
  have : 0 ≤ 4 * eta32 * ((d.BLOCK - 1 : ℕ) : ℝ) * G := by positivity
  have : 0 ≤ u32 * S := mul_nonneg hu hS
  have : 0 ≤ (d.hidden : ℝ) * eta32 := by positivity
  linarith

end Claims.MoeRouter
