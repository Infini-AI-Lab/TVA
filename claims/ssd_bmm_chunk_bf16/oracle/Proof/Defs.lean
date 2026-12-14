import Claim

/-!
# The proof's helper definitions

The `tl.dot` configuration, the `float32` zero and the sign-extended offsets the proof's statements use (`body_eq` in `Proof.Base` shows the model's body is the program written with them).
-/

namespace Claims.SsdBmm

open TVA

/-- The `tl.dot` configuration of line 161: `bfloat16` operands (`dot_dtype = tl.bfloat16`), the
default `float32` accumulator, the default `input_precision` (`tf32`; no effect on 16-bit
operands) and the default `max_num_imprecise_acc` (`0`: not an fp8 dot). -/
def cfgBF16 : DotCfg :=
  { a := .bf16, b := .bf16, acc := .f32, precision := .tf32, maxImpreciseAcc := 0 }

/-- The `float32` `+0.0`: `other=0.0` (lines 153, 159, before its conversion to `bfloat16`) and
the `tl.where` value `0.0` beside the `float32` `acc` (line 179). -/
def zf32 : F32 := FloatV.litF32 (FloatV.ofPat 0)

/-- An `int32` scalar sign-extended to `int64` (`tl.convert`, exact): the promotion of an `int32`
operand of an operator whose other operand is `int64`. -/
def wide (x : I32) : Prog I64 := do
  return (← tl.convert .i32 .i64 (Tensor.scalar x)).item

/-- The offset added to `a_ptr` (lines 125–129) or `b_ptr` (lines 130–134), `pid_b * s +
pid_c * chunk_size * s_seqlen + pid_h * s_head`, as the `int64` operand of the pointer `+`, with
the sign extensions in the order the translation emits them. For an `int32` batch stride `s`:
`chunk_size`, the seqlen stride, then the wrapping `int32` product `pid_b * s`, then the head
stride, each sign-extended (`wide`). For an `int64` `s`: `pid_b` sign-extended (the promotion to
the other operand's `int64`) first, then `chunk_size`, the seqlen stride and the head stride; the
wrapping `int64` product `pid_b * s`. -/
def offAB (pid_b : I32) (pid_c pid_h : I64) (bs : IntArg) (cs ss hs : I32) : Prog I64 :=
  match bs with
  | .inl s => do
    let c ← wide cs
    let q ← wide ss
    let b ← wide (pid_b * s)
    let h ← wide hs
    return (b + pid_c * c * q) + pid_h * h
  | .inr s => do
    let b ← wide pid_b
    let c ← wide cs
    let q ← wide ss
    let h ← wide hs
    return (b * s + pid_c * c * q) + pid_h * h

/-- The offset added to `out_ptr` (lines 182–184), `pid_b * stride_out_batch +
pid_c * stride_out_chunk + pid_h * stride_out_head`, as `offAB`: for an `int32` batch stride the
chunk stride, the wrapping `int32` product `pid_b * s`, the head stride; for an `int64` one `pid_b`,
the chunk stride, the head stride, then the wrapping `int64` product. -/
def offOut (pid_b : I32) (pid_c pid_h : I64) (bs : IntArg) (cc hh : I32) : Prog I64 :=
  match bs with
  | .inl s => do
    let c ← wide cc
    let b ← wide (pid_b * s)
    let h ← wide hh
    return (b + pid_c * c) + pid_h * h
  | .inr s => do
    let b ← wide pid_b
    let c ← wide cc
    let h ← wide hh
    return (b * s + pid_c * c) + pid_h * h

end Claims.SsdBmm
