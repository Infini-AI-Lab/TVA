import Claim

/-!
# Proof-local constants

The two dot configurations of the kernel (lines 116 and 132) and the two index conversions that
the head of the body (lines 94-95) performs on the elements of `cu_seqlens` and `chunk_indices`.
-/

namespace Claims.RecomputeWU

open TVA

/-- The configuration of line 116's `tl.dot(b_A, b_vb, allow_tf32=False)`: `bfloat16` operands, the
default `float32` result, `allow_tf32=False` (`input_precision = "ieee"`), the default
`max_num_imprecise_acc` (`0` for a 16-bit dot). -/
def cfgU : DotCfg :=
  { a := .bf16, b := .bf16, acc := .f32, precision := .ieee, maxImpreciseAcc := 0 }

/-- The configuration of line 132's `tl.dot(b_A, b_kb.to(b_k.dtype))`: as `cfgU`, with the default
`input_precision` (`tf32`; Triton ignores it for `bfloat16` operands). -/
def cfgW : DotCfg :=
  { a := .bf16, b := .bf16, acc := .f32, precision := .tf32, maxImpreciseAcc := 0 }

/-- `x.to(tl.int32)` of an element of an `int32` or `int64` table: the identity on `int32`, the pure
conversion (`IntV.cast`) on `int64`. -/
def idxToI32 : (sD : DType) → sD.Val → I32
  | .i32, x => x
  | .i64, x => IntV.cast x
  | _, _ => IntV.ofInt 0

/-- `x.to(tl.int64)` of an element of an `int32` or `int64` table. -/
def idxToI64 : (sD : DType) → sD.Val → I64
  | .i32, x => IntV.cast x
  | .i64, x => x
  | _, _ => IntV.ofInt 0

end Claims.RecomputeWU
