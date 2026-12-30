import Claim
import TVA.Proof
import Proof.Real

/-!
# `sigmoid_gate_mul_bf16`: one lane

`lane`: for finite `bfloat16` inputs `a` (the row's gate) and `b` (an element of the row), every
result the device facts allow for the lane's chain (the widening of `a`, `tl.sigmoid`'s negation,
`tl.exp`, `1 + ·` and `/`, the widening of `b`, the product `b·S`, the rounding to `bfloat16`)
satisfies `YOk d a b`:

* `a ≤ -89`: the sigmoid is `+0` (`Sigmoid.f32_of_bf16`), so the product and the output are zeros;
* `a > -89`: the sigmoid is within `2^-16` of `σ(a)` (`Sigmoid.f32_of_bf16`); the product is one
  IEEE rounding, the conversion one rounding to `bfloat16` (`bf16_cvt_near`, also just above
  `bfloat16`'s range), and `out_err` gives the tolerance.
-/

namespace Claims.SigmoidGateMul

open TVA

/-- An output `o` for the gate `a` and the input `b` is right: the spec's clause `out_ok` at one
element (`sig`, `yTol` of the claim). -/
def YOk (d : Inst) (a b o : BF16) : Prop :=
  o.isFinite = true ∧
    (if a.isFinite = true ∧ a.toReal ≤ -(89 : ℝ) then o.isFinite = true ∧ |o.toReal| ≤ (0 : ℝ)
     else o.isFinite = true ∧ (b.isFinite = true ∧ a.isFinite = true) ∧
       |o.toReal - b.toReal * sig d a.toReal| ≤ yTol d (b.toReal * sig d a.toReal))

/-- **One lane**: every result the device facts allow for the chain satisfies `YOk`. -/
theorem lane {P : Platform} (hexp : Device.ExpF32 P) (hov : Device.ExpF32Overflow P)
    (hdiv : Device.DivFull P) (hinf : Device.DivF32InfDivisor P) (d : Inst)
    {a b : BF16} (ha : a.isFinite = true) (hb : b.isFinite = true)
    {gf nx ex den s xf z : F32} {o : BF16}
    (hgf : FloatV.NaNEq (FloatV.cvtWith .rn a) gf)
    (hnx : FloatV.NaNEq (FloatV.neg gf) nx)
    (hex : P.math .exp .binary32 nx ex)
    (hden : FloatV.NaNEq (FloatV.add (FloatV.ofRat 1) ex) den)
    (hs : P.div .binary32 (FloatV.ofRat 1) den s)
    (hxf : FloatV.NaNEq (FloatV.cvtWith .rn b) xf)
    (hz : FloatV.NaNEq (FloatV.mul xf s) z)
    (ho : FloatV.NaNEq (FloatV.cvtWith .rn z) o) : YOk d a b o := by
  obtain ⟨hgff, hgfv⟩ := hgf.widen_bf16_f32 ha
  obtain ⟨hxff, hxfv⟩ := hxf.widen_bf16_f32 hb
  rcases Sigmoid.f32_of_bf16 hexp hov hdiv hinf hgff hgfv hnx hex hden hs with
    ⟨hle, rfl⟩ | ⟨hgt, hsf, hsig⟩
  · -- `a ≤ -89`: a zero sigmoid, a zero product, a zero output
    have hz0 := hz.mul_zero Format.binary32_regular hxff
      (FloatV.isFinite_ofPat_zero Format.binary32_regular) (by simp)
    obtain ⟨h1, h2⟩ := ho.cvt_zero Format.bfloat16_regular hz0.1 hz0.2
    refine ⟨h1, ?_⟩
    rw [ite_eq_left ⟨ha, hle⟩]
    exact ⟨h1, by rw [h2, abs_zero]⟩
  · -- `a > -89`: the product, then the rounding
    set σ := 1 / (1 + Real.exp (-a.toReal)) with hσ
    have hσ0 : 0 < σ := by positivity
    have hσ1 : σ ≤ 1 := by
      rw [hσ, div_le_one (by positivity)]; linarith [Real.exp_pos (-a.toReal)]
    have hSle : |s.toReal| ≤ 1 + 2 ^ (-16 : ℤ) := by
      have := abs_sub_abs_le_abs_sub s.toReal σ
      rw [abs_of_pos hσ0] at this
      have := mul_le_mul_of_nonneg_left hσ1 (by positivity : (0 : ℝ) ≤ 2 ^ (-16 : ℤ))
      linarith
    have hb1 : |b.toReal| ≤ 255 * 2 ^ 120 := by
      have h2 := FloatV.abs_toReal_le_maxVal Format.bfloat16_regular hb
      rw [Format.bfloat16_maxVal_real] at h2; linarith
    have hbs : |xf.toReal * s.toReal| ≤ 255 * 2 ^ 120 * (1 + 2 ^ (-16 : ℤ)) := by
      rw [abs_mul, hxfv]; exact mul_le_mul hb1 hSle (abs_nonneg _) (by positivity)
    obtain ⟨hp1, hp2⟩ := hz.mul_err_real Format.binary32_regular hxff hsf (by
      rw [Format.binary32_maxVal_real]
      have : (255 : ℝ) * 2 ^ 120 * (1 + 2 ^ (-16 : ℤ)) ≤ (2 ^ 24 - 1) * 2 ^ 104 := by norm_num
      linarith)
    rw [Format.binary32_u_real, Format.binary32_eta_real, hxfv] at hp2
    have hzle : |z.toReal| ≤ 255 * 2 ^ 120 + 2 ^ 118 := by
      have := abs_sub_abs_le_abs_sub z.toReal (b.toReal * s.toReal)
      rw [hxfv] at hbs
      have h3 : |b.toReal * s.toReal| * 2 ^ (-24 : ℤ) ≤ 255 * 2 ^ 120 * (1 + 2 ^ (-16 : ℤ)) * 2 ^ (-24 : ℤ) :=
        mul_le_mul_of_nonneg_right hbs (by positivity)
      have e : (255 : ℝ) * 2 ^ 120 * (1 + 2 ^ (-16 : ℤ)) + 255 * 2 ^ 120 * (1 + 2 ^ (-16 : ℤ)) * 2 ^ (-24 : ℤ) +
          2 ^ (-150 : ℤ) ≤ 255 * 2 ^ 120 + 2 ^ 118 := by norm_num
      generalize (2 : ℝ) ^ (-24 : ℤ) = k at *
      generalize (2 : ℝ) ^ (-16 : ℤ) = k' at *
      generalize (2 : ℝ) ^ (-150 : ℤ) = k'' at *
      linarith
    rw [FloatV.cvtWith_rn] at ho
    obtain ⟨ho1, ho2⟩ := bf16_cvt_near hp1 hzle
    obtain ⟨hofin, -, hor⟩ := ho.exact_of_isFinite ho1
    rw [← hor] at ho2
    refine ⟨hofin, ?_⟩
    rw [ite_eq_right (fun h => absurd h.2 (not_le.mpr hgt))]
    exact ⟨hofin, ⟨hb, ha⟩, out_err hσ0 hsig hp2 ho2⟩

end Claims.SigmoidGateMul
