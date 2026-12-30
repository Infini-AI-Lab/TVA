import Proof.Consts
import TVA.Proof

/-!
# The `float32` constants `oneF32` and `twentyF32`

The constants Triton builds for the Python numbers `1.0` and `20.0` are finite `float32` values of value `1` and `20` (they are exact, since both numbers are representable).
-/

namespace Claims.GdnGating

open TVA

/-- The constant `1` that `tl.sigmoid` builds (`FloatV.ofRat 1`) is `oneF32`. -/
theorem ofRat_one_eq : (FloatV.ofRat 1 : F32) = oneF32 := FloatV.litF32_one.symm

/-- The constant `20` that `tl.itof` makes of the integer `20` (`FloatV.ofRat 20`) is `twentyF32`. -/
theorem ofRat_twenty_eq : (FloatV.ofRat ((20 : Int) : ℚ) : F32) = twentyF32 := by
  unfold twentyF32
  decide +kernel

/-- The `float32` constant `oneF32` has value `1`. -/
theorem oneF32_toRat : oneF32.toRat = 1 := by
  rw [← ofRat_one_eq]; exact FloatV.toRat_ofRat_one_f32

/-- `oneF32` is finite. -/
theorem oneF32_isFinite : oneF32.isFinite = true := by
  rw [← ofRat_one_eq]; exact FloatV.isFinite_ofRat_one_f32

/-- `twentyF32` is the exact `float32` of `20`. -/
private theorem twentyF32_exact : (FloatV.ofRat ((20 : Int) : ℚ) : F32).isFinite = true ∧
    (FloatV.ofRat ((20 : Int) : ℚ) : F32).toRat = (20 : Int) ∧
    (FloatV.ofRat ((20 : Int) : ℚ) : F32).toReal = (20 : Int) :=
  FloatV.ofRat_intCast_exact Format.binary32_regular (by decide)
    (by rw [Format.binary32_maxVal]; norm_num)

/-- The `float32` constant `twentyF32` has value `20`. -/
theorem twentyF32_toRat : twentyF32.toRat = 20 := by
  rw [← ofRat_twenty_eq, twentyF32_exact.2.1]; norm_num

/-- `twentyF32` is finite. -/
theorem twentyF32_isFinite : twentyF32.isFinite = true := by
  rw [← ofRat_twenty_eq]; exact twentyF32_exact.1

end Claims.GdnGating
