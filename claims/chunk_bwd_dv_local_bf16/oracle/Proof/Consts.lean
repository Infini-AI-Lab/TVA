import Claim

/-!
# Constants of the source

The two constants the proof names: the kernel's `+0.0` (`other=0.0`, the `tl.where` value `0`) and the
`tl.dot` configuration. Both are the literals of the generated code, written once.
-/

namespace Claims.ChunkBwdDvLocal

open TVA

/-- The `float32` `+0` (`other=0.0`; the `tl.where` value `0` beside a `float32` block). -/
def zf32 : F32 := FloatV.litF32 (FloatV.ofPat 0)

/-- The `tl.dot` configuration of lines 136 and 148: `bfloat16` operands, the default `float32`
accumulator, the default `input_precision` (`tf32`; no effect on 16-bit operands) and the default
`max_num_imprecise_acc` (`0`, not an fp8 dot). -/
def cfgBF16 : DotCfg :=
  { a := .bf16, b := .bf16, acc := .f32, precision := .tf32, maxImpreciseAcc := 0 }

end Claims.ChunkBwdDvLocal
