import Claim

/-!
# `chunk_delta_h_bf16`: constants and types of the proof

The `float32` zero and the dot configuration the generated loop bodies spell out, and the types of the
loop's state (the four state blocks and the row offsets, `[64, BV]` blocks or their transposes).
-/

namespace Claims.ChunkDeltaH.P

open TVA

/-- The chunk size `BT = 64` and the block of value columns `BV = 32`: the constants the kernel
is compiled with (the launch's `64` and `32`). -/
def BT : Nat := 64
def BV : Nat := 32

/-- The `float32` `+0` (`other=0.0`, the `tl.where` value `0` beside a `float32` tensor). -/
def zf32 : F32 := FloatV.litF32 (FloatV.ofPat 0)

/-- The `tl.dot` configuration of the dots of the loop body: `bfloat16` operands, the default
`float32` accumulator, the default `input_precision` (`tf32`; no effect on 16-bit operands) and the
default `max_num_imprecise_acc` (`0`, not an fp8 dot). -/
def cfgBF16 : DotCfg :=
  { a := .bf16, b := .bf16, acc := .f32, precision := .tf32, maxImpreciseAcc := 0 }

/-- The state of the loop (`[K, V]` layout): the four `[64, BV]` blocks and the four row offsets. -/
abbrev St (bv : Nat) : Type :=
  Tensor [64, bv] F32 × Tensor [64, bv] F32 × Tensor [64, bv] F32 × Tensor [64, bv] F32 ×
    Tensor [64] I32 × Tensor [64] I32 × Tensor [64] I32 × Tensor [64] I32

/-- The state of the loop (`[V, K]` layout): the four `[BV, 64]` blocks and the four row offsets. -/
abbrev StV (bv : Nat) : Type :=
  Tensor [bv, 64] F32 × Tensor [bv, 64] F32 × Tensor [bv, 64] F32 × Tensor [bv, 64] F32 ×
    Tensor [64] I32 × Tensor [64] I32 × Tensor [64] I32 × Tensor [64] I32

end Claims.ChunkDeltaH.P
