import Proof.Defs
import TVA.Proof

/-!
# The `float32` constants of the model, as real numbers

The model builds its `float32` constants from `float64` literals through `c32`.  These lemmas
record each constant's value and whether it is finite or NaN: `30.0` and `2.0` through the kit's
`FloatV.litF32_natCast` (the double pattern is `ofRat n`, checked by `decide`), `1.0` and `-inf`
through `FloatV.litF32_one` and `FloatV.litF32_negInf`.
-/

namespace Claims.MoeRouter

open TVA

/-- The double `30.0` is the rational `30`. -/
private theorem f64_30 : (FloatV.ofPat 0x403E000000000000 : F64) = FloatV.ofRat ((30 : ℕ) : ℚ) := by
  decide +kernel

/-- The double `2.0` is the rational `2`. -/
private theorem f64_2 : (FloatV.ofPat 0x4000000000000000 : F64) = FloatV.ofRat ((2 : ℕ) : ℚ) := by
  decide +kernel

private theorem c30_spec :
    (c32 0x403E000000000000 : F32).isFinite = true ∧ (c32 0x403E000000000000 : F32).toReal = 30 := by
  rw [c32, f64_30]; exact_mod_cast FloatV.litF32_natCast (n := 30) (by norm_num)

private theorem c2_spec :
    (c32 0x4000000000000000 : F32).isFinite = true ∧ (c32 0x4000000000000000 : F32).toReal = 2 := by
  rw [c32, f64_2]; exact_mod_cast FloatV.litF32_natCast (n := 2) (by norm_num)

/-- The constant `30.0` is a finite `float32`. -/
theorem c30_isFinite : (c32 0x403E000000000000 : F32).isFinite = true := c30_spec.1

/-- The constant `2.0` is a finite `float32`. -/
theorem c2_isFinite : (c32 0x4000000000000000 : F32).isFinite = true := c2_spec.1

/-- The constant `1.0` is a finite `float32`. -/
theorem c1_isFinite : (c32 0x3FF0000000000000 : F32).isFinite = true := by
  rw [c32, FloatV.litF32_one]; exact FloatV.isFinite_ofRat_one_f32

/-- The constant `-inf` is not a NaN. -/
theorem cninf_isNaN : (c32 0xFFF0000000000000 : F32).isNaN = false := by
  rw [c32, FloatV.litF32_negInf]; exact FloatV.negInf_isNaN Format.binary32_ieee

/-- Minus infinity is below every finite value in the order `tl.argmaxAll` uses. -/
theorem cninf_sortKey_lt {x : F32} (hx : x.isFinite = true) :
    FloatV.sortKey (c32 0xFFF0000000000000) < FloatV.sortKey x := by
  rw [c32, FloatV.litF32_negInf]
  unfold FloatV.sortKey
  rw [← Format.toRat_lt_iff_orderKey]
  have := FloatV.lt_toRat_of_isFinite_f32 hx
  rw [← FloatV.negInf_toRat_f32] at this
  exact this

/-- The constant `30.0` has the value `30`. -/
theorem c30_val : (c32 0x403E000000000000 : F32).toReal = 30 := c30_spec.2

/-- The constant `2.0` has the value `2`. -/
theorem c2_val : (c32 0x4000000000000000 : F32).toReal = 2 := c2_spec.2

/-- The constant `1.0` has the value `1`. -/
theorem c1_val : (c32 0x3FF0000000000000 : F32).toReal = 1 := by
  rw [c32, FloatV.litF32_one]; exact FloatV.toReal_ofRat_one_f32

end Claims.MoeRouter
