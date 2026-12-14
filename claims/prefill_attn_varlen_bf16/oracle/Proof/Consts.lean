import Claim

/-!
# Constants of the source

The `float32` constants and the `tl.dot` configuration the kernel's lines use.
-/

namespace Claims.PrefillAttnVarlen

open TVA

/-- The `float32` `+0` (`other=0.0`, the `tl.where` value `0` beside `float("-inf")`). -/
def zf32 : F32 := FloatV.litF32 (FloatV.ofPat 0)

/-- The `float32` `+∞` (`float("inf")` of line 110, in an arithmetic operation on `float32`). -/
def pinf32 : F32 := FloatV.litF32 (FloatV.ofPat 0x7FF0000000000000)

/-- The `float32` `−∞` (`float("-inf")` of line 140, a `tl.where` value). -/
def ninf32 : F32 := FloatV.litF32 (FloatV.ofPat 0xFFF0000000000000)

/-- The `tl.dot` configuration of lines 132 and 171: `bfloat16` operands, the default `float32`
accumulator, the default `input_precision` (`tf32`; no effect on 16-bit operands) and the default
`max_num_imprecise_acc` (`0`, not an fp8 dot). -/
def cfgBF16 : DotCfg :=
  { a := .bf16, b := .bf16, acc := .f32, precision := .tf32, maxImpreciseAcc := 0 }

end Claims.PrefillAttnVarlen
