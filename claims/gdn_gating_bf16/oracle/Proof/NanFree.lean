import Proof.Consts
import TVA.Proof

/-!
# `float32` operations on finite operands give no NaN

Rounding to nearest never produces a NaN pattern (`Format.roundRat_rn_cases`: a finite pattern or
an infinity), so the sum and the product of two finite `float32` values are not NaN: they are
finite or an infinity.
-/

namespace Claims.GdnGating

open TVA

/-- A `float32` round-to-nearest pattern fits the width. -/
theorem roundRat_lt_width (zs : Bool) (q : ℚ) :
    Format.binary32.roundRat .rn false zs q < 2 ^ Format.binary32.width :=
  Format.roundRat_rn_lt Format.binary32_regular (by decide) zs q

/-- **`float32` rounding to nearest never gives a NaN.** -/
theorem roundRat_isNaN_false (zs : Bool) (q : ℚ) :
    Format.binary32.isNaN (Format.binary32.roundRat .rn false zs q) = false := by
  rcases Format.roundRat_rn_cases Format.binary32_regular Format.binary32_ieee zs q with
    ⟨h, -⟩ | ⟨h, -⟩
  · exact Format.not_isNaN_of_isFinite h
  · rw [h, Format.isNaN_setSign]; decide

/-- The sum of two finite `float32` values is not a NaN. -/
theorem add_isNaN_false {x y : F32} (hx : x.isFinite = true) (hy : y.isFinite = true) :
    (FloatV.add x y).isNaN = false := by
  unfold FloatV.add
  rw [Format.add_of_finite (f := Format.binary32) RoundMode.rn hx hy,
    FloatV.isNaN_ofPat (roundRat_lt_width _ _)]
  exact roundRat_isNaN_false _ _

/-- The product of two finite `float32` values is not a NaN. -/
theorem mul_isNaN_false {x y : F32} (hx : x.isFinite = true) (hy : y.isFinite = true) :
    (FloatV.mul x y).isNaN = false := by
  unfold FloatV.mul
  rw [Format.mul_of_finite (f := Format.binary32) RoundMode.rn hx hy,
    FloatV.isNaN_ofPat (roundRat_lt_width _ _)]
  exact roundRat_isNaN_false _ _

end Claims.GdnGating
