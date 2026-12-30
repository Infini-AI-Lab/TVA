import Proof.Lanes

/-!
# `layer_norm_gated_fwd_bf16`: the `rstd` of one row

From the row's sum of squares `s1` (within `(7/8)·2^-13·A + (11/16)·2^-137` of the exact
`A = Σ x_j²`, `RowSum.sum_err_bd`), the kernel computes `var = s1 / D` (`div.full.f32`, `D` exact
in `float32`: `Norm.mean_err`), `s2 = var + eps` (fusable, `eps` the host's `float32`:
`Norm.add_eps_err`), `sq = tl.sqrt(s2)`, `rstd = 1 / sq` (`Norm.rstd_sqrt_div`): `rstd` is within
`2^-12` (relative) of `1 / sqrt(A/D + eps)` (`rstd_row`).
-/

set_option maxHeartbeats 2000000

namespace Claims.LayerNormGatedFwd

open TVA
open TVA TVA.Format

/-- **The `rstd` of a row**: finite, within `2^-12` (relative) of `1 / sqrt(A/D + eps)`. -/
theorem rstd_row {d : Inst} (hd : d.ok) {P : Platform} (hsqrt_acc : Device.SqrtF32 P)
    (hdiv_full : Device.DivFull P) {fusion : Bool} {A : ℝ} (hA0 : 0 ≤ A)
    (hAe : A + d.eps.toReal ≤ (2 : ℝ) ^ (125 : ℤ))
    {s1 bv s2 sq r : F32} (hs1fin : s1.isFinite = true)
    (hs1 : |s1.toReal - A| ≤ (7 / 8) * (2 : ℝ) ^ (-13 : ℤ) * A + (11 / 16) * (2 : ℝ) ^ (-137 : ℤ))
    (hdv : P.div .binary32 s1 (FloatV.litF32 (FloatV.ofRat (d.D : ℚ))) bv)
    (haddc : AddRel fusion bv (FloatV.hostF32 d.eps) s2)
    (hsq : P.math .sqrt .binary32 s2 sq)
    (hrd : P.div .binary32 (FloatV.litF32 (FloatV.ofPat 0x3FF0000000000000)) sq r) :
    r.isFinite = true ∧
      |r.toReal - (Real.sqrt (A / d.D + d.eps.toReal))⁻¹| ≤
        (2 : ℝ) ^ (-12 : ℤ) * (Real.sqrt (A / d.D + d.eps.toReal))⁻¹ := by
  have hD1 : (1 : ℝ) ≤ d.D := by exact_mod_cast hd.d_pos
  have hDpos : (0 : ℝ) < d.D := by linarith
  have he : (2 : ℝ) ^ (-125 : ℤ) ≤ d.eps.toReal := hd.eps_lo.1.2
  have he0 : (0 : ℝ) < d.eps.toReal := lt_of_lt_of_le (by positivity) he
  have hA125 : A ≤ (2 : ℝ) ^ (125 : ℤ) := by linarith
  -- the mean (`Norm.mean_err`, `D` exact in `float32`)
  obtain ⟨hDf, hDv⟩ := FloatV.litF32_natCast (n := d.D) (le_trans hd.d_le (by norm_num))
  obtain ⟨hqf, hqerr⟩ := Norm.mean_err (N := (d.D : ℝ)) hdiv_full hA0 hD1 (by positivity) hs1fin hs1
    (by
      have := mul_le_mul_of_nonneg_left hD1 (by positivity : (0 : ℝ) ≤ 2 ^ (126 : ℤ))
      have h1 : (1 + 7 / 8 * (2 : ℝ) ^ (-13 : ℤ)) * A ≤ (1 + 7 / 8 * 2 ^ (-13 : ℤ)) * 2 ^ (125 : ℤ) :=
        mul_le_mul_of_nonneg_left hA125 (by positivity)
      have e : (1 + 7 / 8 * (2 : ℝ) ^ (-13 : ℤ)) * 2 ^ (125 : ℤ) + 11 / 16 * 2 ^ (-137 : ℤ) ≤
          2 ^ (126 : ℤ) * 1 := by norm_num
      linarith)
    hDf hDv hdv
  -- `+ eps` (`Norm.add_eps_err`, `eps` the host's `float32`)
  have hm0 : 0 ≤ A / d.D := div_nonneg hA0 hDpos.le
  have hm125 : A / d.D + d.eps.toReal ≤ (2 : ℝ) ^ (125 : ℤ) := by
    have : A / d.D ≤ A := div_le_self hA0 hD1
    linarith
  obtain ⟨hef, heerr⟩ := FloatV.hostF32_err_real hd.eps_lo.1.1
    (by rw [abs_of_pos he0]; linarith)
  obtain ⟨hvf, hverr⟩ := Norm.add_eps_err (ε₀ := 2 ^ (-125 : ℤ)) hm0 (by norm_num) (by positivity)
    (by positivity) he hqf hqerr hef heerr
    (by
      have h1 := mul_le_mul_of_nonneg_left (by linarith : A / d.D ≤ 2 ^ (125 : ℤ))
        (by positivity : (0 : ℝ) ≤ 1 + (7 / 8 * 2 ^ (-13 : ℤ) + 2 ^ (-22 : ℤ) * (1 + 7 / 8 * 2 ^ (-13 : ℤ))))
      have h2 := mul_le_mul_of_nonneg_left (by linarith : d.eps.toReal ≤ 2 ^ (125 : ℤ))
        (by positivity : (0 : ℝ) ≤ 1 + 2 ^ (-24 : ℤ))
      have e : (1 + (7 / 8 * (2 : ℝ) ^ (-13 : ℤ) + 2 ^ (-22 : ℤ) * (1 + 7 / 8 * 2 ^ (-13 : ℤ)))) *
          2 ^ (125 : ℤ) + ((1 + 2 ^ (-22 : ℤ)) * (11 / 16 * 2 ^ (-137 : ℤ)) + 2 ^ (-148 : ℤ)) +
          (1 + 2 ^ (-24 : ℤ)) * 2 ^ (125 : ℤ) + 2 ^ (-150 : ℤ) ≤ 2 ^ (127 : ℤ) - 2 ^ (104 : ℤ) := by
        norm_num
      linarith)
    haddc
  -- `1 / sqrt(s2)` (`Norm.rstd_sqrt_div`)
  rw [FloatV.litF32_one] at hrd
  obtain ⟨hrf, hrerr⟩ := Norm.rstd_sqrt_div hsqrt_acc hdiv_full (le_trans he (le_add_of_nonneg_left hm0)) (by positivity)
    (by norm_num) hvf hverr hsq FloatV.isFinite_ofRat_one_f32 FloatV.toReal_ofRat_one_f32 hrd
  refine ⟨hrf, ?_⟩
  rw [← one_div]
  refine hrerr.trans (mul_le_mul_of_nonneg_right (by norm_num) (by positivity))

end Claims.LayerNormGatedFwd
