import Proof.YBound

/-! The two products of the output chain: `bhat` (the deviation times the reciprocal standard
deviation) and `by0` (that times the weight).  Their magnitudes are what makes the bias addition
finite. -/

namespace Claims.LayerNormFwd

open TVA
open Format

noncomputable section

set_option maxHeartbeats 1000000

/-- **The output chain's magnitudes**: the two products are finite, `bhat` is below `2^111` and
`by0` is below `2^127 - 2^110`, which leaves the bias addition inside the `float32` range. -/
theorem y_hat_by0_bd {d : Inst} (hd : d.ok) {xs rs : Nat → Nat → BF16} {t j : Nat} (hok : cond_ok d xs rs t) (hj : j < d.D)
    {bx0 bmean bx brstd bw bhat by0 : F32}
    (hval : bx0.toReal = sv d xs rs t j) (hbx0fin : bx0.isFinite = true)
    (hbdd : |sv d xs rs t j| ≤ 2 ^ 57)
    (hmeanfin : bmean.isFinite = true)
    (hmean : |bmean.toReal - meanRef d xs rs t| ≤ meanTol d xs rs t)
    (hrstdfin : brstd.isFinite = true)
    (hrstd : |brstd.toReal - rstdRef d xs rs t| ≤ rstdTol d xs rs t)
    (hdev : AddRel true bx0 (FloatV.neg bmean) bx) (hbxfin : bx.isFinite = true)
    (hmul1 : FloatV.NaNEq (FloatV.mul bx brstd) bhat)
    (hbwfin : bw.isFinite = true) (hbwbd : |bw.toReal| ≤ 2 ^ 16)
    (hmul2 : FloatV.NaNEq (FloatV.mul bhat bw) by0) :
    bhat.isFinite = true ∧ by0.isFinite = true ∧
      |bhat.toReal| ≤ 2 ^ 111 ∧ |by0.toReal| ≤ 2 ^ 127 - 2 ^ 110 := by
  obtain ⟨-, hbmag⟩ :=
    y_bhat_bd hd hok hj hval hbx0fin hbdd hmeanfin hmean hrstdfin hrstd hdev hbxfin
  have hbmagR : |bx.toReal * brstd.toReal| ≤ (2 : ℝ) ^ (110 : ℤ) := by
    rw [abs_mul]; simpa using hbmag
  -- the two products (`FloatV.NaNEq.mul_err_f32`)
  obtain ⟨hbhatfin, herr1⟩ := hmul1.mul_err_f32 hbxfin hrstdfin (hbmagR.trans (by norm_num))
  have hbhat_tight : |bhat.toReal| ≤ (2 : ℝ) ^ (110 : ℤ) * (1 + 2 ^ (-24 : ℤ)) + 2 ^ (-150 : ℤ) := by
    have h := abs_sub_abs_le_abs_sub bhat.toReal (bx.toReal * brstd.toReal)
    have h1 := mul_le_mul_of_nonneg_left hbmagR (by positivity : (0 : ℝ) ≤ 2 ^ (-24 : ℤ))
    linarith
  have hprod2 : |bhat.toReal * bw.toReal|
      ≤ ((2 : ℝ) ^ (110 : ℤ) * (1 + 2 ^ (-24 : ℤ)) + 2 ^ (-150 : ℤ)) * 2 ^ 16 := by
    rw [abs_mul]; exact mul_le_mul hbhat_tight hbwbd (abs_nonneg _) (by positivity)
  obtain ⟨hby0fin, herr2⟩ := hmul2.mul_err_f32 hbhatfin hbwfin (hprod2.trans (by norm_num))
  -- the second product stays below `2^127 - 2^110`
  have hby0_bound : |by0.toReal| ≤ (2 : ℝ) ^ 127 - (2 : ℝ) ^ 110 := by
    have h := abs_sub_abs_le_abs_sub by0.toReal (bhat.toReal * bw.toReal)
    have h1 := mul_le_mul_of_nonneg_left hprod2 (by positivity : (0 : ℝ) ≤ 2 ^ (-24 : ℤ))
    have hnum : ((2 : ℝ) ^ (110 : ℤ) * (1 + 2 ^ (-24 : ℤ)) + 2 ^ (-150 : ℤ)) * 2 ^ 16
        + 2 ^ (-24 : ℤ) * (((2 : ℝ) ^ (110 : ℤ) * (1 + 2 ^ (-24 : ℤ)) + 2 ^ (-150 : ℤ)) * 2 ^ 16)
        + 2 ^ (-150 : ℤ) ≤ (2 : ℝ) ^ 127 - (2 : ℝ) ^ 110 := by norm_num
    linarith
  have hnum : (2 : ℝ) ^ (110 : ℤ) * (1 + 2 ^ (-24 : ℤ)) + 2 ^ (-150 : ℤ) ≤ (2 : ℝ) ^ 111 := by
    norm_num
  exact ⟨hbhatfin, hby0fin, hbhat_tight.trans hnum, hby0_bound⟩

end

end Claims.LayerNormFwd
