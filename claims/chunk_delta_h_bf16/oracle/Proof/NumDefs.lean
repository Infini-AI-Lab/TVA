import Proof.Consts
import TVA.Proof

/-!
# `chunk_delta_h_bf16`: the quantities of the numeric core

Real-valued counterparts of the claim's quantities, so that the numeric lemmas are about numbers.
-/

set_option maxHeartbeats 800000

namespace Claims.ChunkDeltaH.P

open TVA

/-- The constants of the padded rows' bound: `float32`'s unit and floor, `2^-126`, the dot constants
at `64`. -/
noncomputable def u32 : ℝ := 2 ^ (-24 : ℤ)
noncomputable def e32 : ℝ := 2 ^ (-150 : ℤ)
noncomputable def mu : ℝ := 2 ^ (-126 : ℤ)
noncomputable def rD : ℝ := (Device.relDot16 64 : ℝ)
noncomputable def aD : ℝ := (Device.absDot16 64 : ℝ)

/-- The lifted magnitude of a `bfloat16` element, as a real. -/
noncomputable def lmB (x : BF16) : ℝ := (Device.liftMag .bf16 x.toRat : ℝ)

/-- The magnitude of a new value for the tolerance: `|vref| + 2^-5·Z`. -/
noncomputable def vAbsA (vref Z : ℝ) : ℝ := |vref| + 2 ^ (-5 : ℤ) * Z

end Claims.ChunkDeltaH.P
