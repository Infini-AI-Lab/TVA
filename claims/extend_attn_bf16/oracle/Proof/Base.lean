import Claim

/-!
# Constants and integer-type helpers of the proof

The `float32` constants the translated kernel builds, the `tl.dot` configuration, and the element type of `qo_indptr` (`QI`, with the conversions `toQ`, `loadQo`, `qToI64` that the translation inserts at each width).
-/

namespace Claims.ExtendAttn

open TVA

/-! ## Constants of the source -/

/-- The `float32` `+0` (`other=0.0`; `deno == 0.0`, line 607). -/
def zf32 : F32 := FloatV.litF32 (FloatV.ofPat 0)

/-- The `float32` `+∞` (`float("inf")` of line 265, in an arithmetic operation on `float32`). -/
def pinf32 : F32 := FloatV.litF32 (FloatV.ofPat 0x7FF0000000000000)

/-- The `float32` `−∞` (`float("-inf")` of lines 395, 398, 561, 564: a `tl.where` value and a
comparison operand). -/
def ninf32 : F32 := FloatV.litF32 (FloatV.ofPat 0xFFF0000000000000)

/-- The `float32` of `-1e20` (the double `0xc415af1d78b58c40`; a `tl.where` value, lines 398,
564). -/
def neg1e20 : F32 := FloatV.litF32 (FloatV.ofPat 0xC415AF1D78B58C40)

/-- The `float32` `1.0` (a `tl.where` value, line 626). -/
def one32 : F32 := FloatV.litF32 (FloatV.ofPat 0x3FF0000000000000)

/-- The `tl.dot` configuration of lines 344, 437, 520 and 593: `bfloat16` operands, the
`float32` accumulator (the default, and `out_dtype=tl.float32` at line 520), the default
`input_precision` (`tf32`; no effect on 16-bit operands) and the default
`max_num_imprecise_acc` (`0`, not an fp8 dot). -/
def cfgBF16 : DotCfg :=
  { a := .bf16, b := .bf16, acc := .f32, precision := .tf32, maxImpreciseAcc := 0 }

/-! ## The types of `qo_indptr`

An extend batch passes an `int64` `qo_indptr`, a target verification an `int32` one
(`SETUP.md`). Triton compiles the kernel for the pointer's element type, and the values computed
from it (`cur_seq_extend_start_idx`, `cur_seq_len_extend`, and every offset and bound built from
them) have that type. `qo32` selects it; `qoD`, `QI`, `loadQo`, `toQ`, `qToI64` give the type and
the operations of each case. -/

/-- Its width in bits. -/
def qoW : Bool → Nat
  | true => 32
  | false => 64

/-- The integers of `qo_indptr`'s element type (`I32` or `I64`). -/
abbrev QI (qo32 : Bool) : Type := IntV true (qoW qo32)

/-- A scalar load of `qo_indptr` (`tl.load1`), its element an integer of `QI`. -/
def loadQo : (qo32 : Bool) → Ptr (qoD qo32) → Prog (QI qo32)
  | true, p => tl.load1 p
  | false, p => tl.load1 p

/-- An `int32` operand of an operator whose other operand has `qo_indptr`'s type, as the front end
promotes it (`BinOp.typing?`: two signed integers compute in the wider): unchanged when that type
is `int32`, `tl.convert .i32 .i64` when it is `int64`. -/
def toQ {s : Shape} : (qo32 : Bool) → Tensor s I32 → Prog (Tensor s (QI qo32))
  | true, x => pure x
  | false, x => tl.convert .i32 .i64 x

/-- An operand of `qo_indptr`'s type beside an `int64` one: `tl.convert .i32 .i64` when it is
`int32`, unchanged when it is `int64`. -/
def qToI64 {s : Shape} : (qo32 : Bool) → Tensor s (QI qo32) → Prog (Tensor s I64)
  | true, x => tl.convert .i32 .i64 x
  | false, x => pure x

/-- The start of the integer `tl.max` folds (`Tensor.foldRows`, `Tensor.foldAll` with
`IntV.max`): the `int32` minimum, below every element, so each fold is the maximum of its
(nonempty) axis. -/
def imin32 : I32 := IntV.ofInt (-2 ^ 31)
end Claims.ExtendAttn
