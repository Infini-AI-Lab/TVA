import Claim

/-!
# The `tl.dot` configuration of the key loop
-/

namespace Claims.AttnFwd

open TVA

/-- The `tl.dot` configuration of lines 73 and 103: `float16` operands into `float32`, no
`input_precision` (the default `tf32`, which Triton ignores for `float16` operands) and no
`max_num_imprecise_acc` (`0`). -/
def cfg16 : DotCfg := { a := .f16, b := .f16, acc := .f32, precision := .tf32, maxImpreciseAcc := 0 }

end Claims.AttnFwd
