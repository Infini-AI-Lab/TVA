import Claim

/-!
# Value helpers for the lengths' dtype

`seq_lens` may be `int64` or `int32`. The facts about the lengths (`Proof/Loads.lean`) are stated
once for the signed integer type of the dtype's width, `IntV true (wOf dt)`: for `int64` and
`int32` that type is `dt`'s own (`toW dt` and `ofW dt` are the identity there). These are values
only; the walk (`Proof/Body.lean`) goes over the generated code of `model`.
-/

namespace Claims.NumKvSplits

open TVA

/-! ## Value helpers -/

/-- The width of the lengths' dtype: `64` for `int64`, `32` otherwise. -/
def wOf : DType → Nat
  | .i64 => 64
  | _ => 32

/-- An element of `seq_lens` as a signed integer of its width (the identity for `int64` and
`int32`; `0` for any other dtype, which no covered launch has). -/
def toW : (dt : DType) → dt.Val → IntV true (wOf dt)
  | .i64, x => x
  | .i32, x => x
  | _, _ => 0

/-- A signed integer of the lengths' width as an element of `seq_lens` (the identity for `int64`
and `int32`). -/
def ofW : (dt : DType) → IntV true (wOf dt) → dt.Val
  | .i64, x => x
  | .i32, x => x
  | dt, _ => dt.ofBits 0

/-- The start of the integer `tl.max` fold: the smallest value of the type, below every element,
so the fold is the maximum of the elements. -/
def wMin (dt : DType) : IntV true (wOf dt) := IntV.ofInt (-2 ^ (wOf dt - 1))

/-- The start of the integer `tl.min` fold: the largest value of the type. -/
def wMax (dt : DType) : IntV true (wOf dt) := IntV.ofInt (2 ^ (wOf dt - 1) - 1)

/-- The `float32` constant Triton builds for the Python float `64.0` (`litF32` of the double
`0x4050000000000000`). -/
def c64 : F32 := FloatV.litF32 (FloatV.ofPat 0x4050000000000000)

/-- The `float32` constant Triton builds for the Python float `1.0` (`litF32` of the double
`0x3FF0000000000000`). -/
def c1 : F32 := FloatV.litF32 (FloatV.ofPat 0x3FF0000000000000)

end Claims.NumKvSplits
