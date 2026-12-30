import Proof.Defs

/-!
# The kernel's `float32` constants

The values of the constants the model builds: the divisor `d` (lines 75, 77), the source's
`0.044715`, `0.7978845608028654`, `2.0`, `1.0`, `0.5`, `0.0` (lines 84–90) and `tl.sigmoid`'s `1`.
The divisor is an integer below `2^24`, exact in `float32` (`FloatV.litF32_natCast`).
-/

namespace Claims.GeluAndMulSparse

open TVA

/-- The `float32` constant Triton builds for a Python `float` operand of a `float32` operation
(`FloatV.litF32` of the double's `float64` pattern). -/
def c32 (bits : Nat) : F32 := FloatV.litF32 (FloatV.ofPat bits)
noncomputable section

/-- **The divisor `d`** of lines 75 and 77, built in `float32`: finite, of value `d`. -/
theorem dconst {n : ℕ} (_hn1 : 1 ≤ n) (hn : n ≤ 32768) :
    (FloatV.litF32 (FloatV.ofRat (n : ℚ))).isFinite = true ∧
      (FloatV.litF32 (FloatV.ofRat (n : ℚ))).toReal = (n : ℝ) :=
  FloatV.litF32_natCast (by omega)

/-- A `float32` constant given by its exact rational value. -/
theorem const_of {x : F32} {q : ℚ} (hf : x.isFinite = true) (hq : x.toRat = q) :
    x.isFinite = true ∧ x.toReal = (q : ℝ) := ⟨hf, by unfold FloatV.toReal; rw [hq]⟩

/-- The source's `0.044715` in `float32`: `12003091 / 2^28`. -/
theorem c_a : (c32 0x3FA6E4E26D4801F7).isFinite = true ∧
    (c32 0x3FA6E4E26D4801F7).toReal = ((12003091 / 268435456 : ℚ) : ℝ) :=
  const_of (by decide +kernel) (by decide +kernel)
/-- The source's `0.7978845608028654` in `float32`: `6693141 / 2^23`. -/
theorem c_k : (c32 0x3FE9884533D43651).isFinite = true ∧
    (c32 0x3FE9884533D43651).toReal = ((6693141 / 8388608 : ℚ) : ℝ) :=
  const_of (by decide +kernel) (by decide +kernel)
/-- `2.0` in `float32`. -/
theorem c_two : (c32 0x4000000000000000).isFinite = true ∧
    (c32 0x4000000000000000).toReal = ((2 : ℚ) : ℝ) :=
  const_of (by decide +kernel) (by decide +kernel)
/-- `1.0` in `float32`. -/
theorem c_one : (c32 0x3FF0000000000000).isFinite = true ∧
    (c32 0x3FF0000000000000).toReal = ((1 : ℚ) : ℝ) :=
  const_of (by decide +kernel) (by decide +kernel)
/-- `0.5` in `float32`. -/
theorem c_half : (c32 0x3FE0000000000000).isFinite = true ∧
    (c32 0x3FE0000000000000).toReal = ((1 / 2 : ℚ) : ℝ) :=
  const_of (by decide +kernel) (by decide +kernel)
/-- `0.0` in `float32` is `+0`. -/
theorem c_zero : c32 0 = FloatV.ofPat 0 := by decide +kernel
/-- `tl.sigmoid`'s `1` (`FloatV.ofRat 1`) in `float32`. -/
theorem c_sig1 : (FloatV.ofRat 1 : F32).isFinite = true ∧ (FloatV.ofRat 1 : F32).toReal = ((1 : ℚ) : ℝ) :=
  const_of (by decide +kernel) (by decide +kernel)

end

end Claims.GeluAndMulSparse
