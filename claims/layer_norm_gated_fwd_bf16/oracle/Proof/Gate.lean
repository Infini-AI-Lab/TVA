import Proof.SigReal
import TVA.Proof

/-!
# `layer_norm_gated_fwd_bf16`: `tl.sigmoid` of one gate

`tl.sigmoid(g)` is `1 / (1 + exp(-g))`: the negation, `tl.exp`, the IEEE `+ 1`, `div.full.f32`.
For a finite `bfloat16` gate `g`, widened exactly to `float32`, the result `s` is finite and within
`2^-15·σ(g) + 2^-128` of `σ(g) = 1 / (1 + e^-g)` (`gate_err`), from the kit's
`Sigmoid.f32_of_bf16`: either `g ≤ -89`, `s = +0` and `σ(g) ≤ 2^-128` (`sig_le_of_overflow`), or
`s` within `2^-16·σ(g)`.
-/

namespace Claims.LayerNormGatedFwd

open TVA

/-- **`tl.sigmoid` of a gate**: finite, within `2^-15·σ(g) + 2^-128` of `σ(g)`. -/
theorem gate_err {P : Platform} (hexp : Device.ExpF32 P) (hovf : Device.ExpF32Overflow P)
    (hdiv : Device.DivFull P) (hinf : Device.DivF32InfDivisor P)
    {gb : BF16} {gf nx ex den s : F32}
    (hgf : gf.isFinite = true) (hgfR : gf.toReal = gb.toReal)
    (hnx : FloatV.NaNEq (FloatV.neg gf) nx) (hex : P.math .exp .binary32 nx ex)
    (hden : FloatV.NaNEq (FloatV.add (FloatV.ofRat 1) ex) den)
    (hs : P.div .binary32 (FloatV.ofRat 1) den s) :
    s.isFinite = true ∧
      |s.toReal - lsig gb.toReal| ≤ (2 : ℝ) ^ (-15 : ℤ) * lsig gb.toReal + (2 : ℝ) ^ (-128 : ℤ) := by
  have hσ0 := sig_pos gb.toReal
  have hσ15 := mul_pos (by positivity : (0 : ℝ) < (2 : ℝ) ^ (-15 : ℤ)) hσ0
  rcases Sigmoid.f32_of_bf16 hexp hovf hdiv hinf hgf hgfR hnx hex hden hs with
    ⟨hle, rfl⟩ | ⟨-, hsf, hserr⟩
  · -- overflow: `s = +0` while `σ(g) ≤ 2^-128`
    refine ⟨FloatV.isFinite_zero_f32, ?_⟩
    rw [FloatV.toReal_ofPat_zero, zero_sub, abs_neg, abs_of_pos hσ0]
    have := sig_le_of_overflow (v := gb.toReal) (by linarith)
    linarith
  · refine ⟨hsf, ?_⟩
    have hl : lsig gb.toReal = 1 / (1 + Real.exp (-gb.toReal)) := rfl
    have : (0 : ℝ) < 2 ^ (-128 : ℤ) := by positivity
    rw [hl] at hσ0 hσ15 ⊢
    have e : (2 : ℝ) ^ (-16 : ℤ) * (1 / (1 + Real.exp (-gb.toReal))) ≤
        2 ^ (-15 : ℤ) * (1 / (1 + Real.exp (-gb.toReal))) :=
      mul_le_mul_of_nonneg_right (by norm_num) hσ0.le
    linarith

end Claims.LayerNormGatedFwd
