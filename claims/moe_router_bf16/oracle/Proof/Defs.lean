import Claim

/-!
# The proof's helper definition

`c32 p` is the `float32` constant Triton builds for the Python number whose `float64` pattern is `p`
(`FloatV.litF32`, `TVA.Triton.Promote`); the statements of the proof write the model's constants with it.
-/

namespace Claims.MoeRouter

open TVA

def c32 (p : Nat) : F32 := FloatV.litF32 (FloatV.ofPat p)

end Claims.MoeRouter
