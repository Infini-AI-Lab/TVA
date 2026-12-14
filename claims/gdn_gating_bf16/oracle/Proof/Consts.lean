import Claim

namespace Claims.GdnGating

open TVA

/-- The `float32` constant Triton builds for the Python number `1.0` (and the integer `1`): its
`float64` pattern `0x3FF0000000000000`, in the dtype of the operation (`float32`). It is `beta`,
`1 / beta` (the compile-time `1.0`), and the `1` of `1 + tl.exp(...)` and of `tl.sigmoid`'s
`1 / (1 + math.exp(-x))`. -/
def oneF32 : F32 := FloatV.litF32 (FloatV.ofPat 0x3FF0000000000000)

/-- The `float32` constant Triton builds for the Python number `20.0`, the default `threshold`
(`float64` pattern `0x4034000000000000`). -/
def twentyF32 : F32 := FloatV.litF32 (FloatV.ofPat 0x4034000000000000)

end Claims.GdnGating
