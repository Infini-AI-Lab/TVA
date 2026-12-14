import Claim

/-!
# The proof's helper definitions

The `tl.dot` configuration, the `float32` zero and the sign-extended offsets the proof's statements use (`body_eq` in `Proof.Base` shows the model's body is the program written with them).
-/

namespace Claims.SsdBmm

open TVA

/-! ## The proof's names for the generated claim

The block sizes of the host's configuration, the numbers the grid and `out`'s strides are made of
(as the model's arguments write them), the class of a Python integer argument, and the exact dot
product and its tolerance in `ℚ`, which the walk's numerics are stated with. -/

/-- `BLOCK_SIZE_M`, `BLOCK_SIZE_N`, `BLOCK_SIZE_K` (the host's line 239). -/
def BM : Nat := 64
def BN : Nat := 128
def BK : Nat := 32

/-- `nchunks = ceil(seqlen / chunk_size)` (line 217). -/
def nch (d : Inst) : Nat := (d.T + d.C - 1) / d.C

/-- `out`'s strides, as the model's arguments write them: `stride(1) = (ngroups·C)·C`,
`stride(2) = C·C`; `stride(0) = nchunks·oC`. -/
def oC (d : Inst) : Nat := d.G * d.C * d.C
def oH (d : Inst) : Nat := d.C * d.C
def oB (d : Inst) : Nat := nch d * oC d

/-- The grid's `x`: `cdiv(chunk_size, 64) · cdiv(chunk_size, 128)`; its `z`: `nchunks · ngroups`. -/
def gx (d : Inst) : Nat := (d.C + BM - 1) / BM * ((d.C + BN - 1) / BN)
def gz (d : Inst) : Nat := nch d * d.G

/-- Element `(0, c, g, m, n)` of `out`: the generated `outIdx`, in the form the walk uses. -/
def oIdx (d : Inst) (c g m n : Nat) : Nat := c * oC d + g * oH d + m * d.C + n

/-- The class of a Python integer argument: `int32` in `[-2^31, 2^31)`, else `int64` (the model's
`if -2^31 ≤ x ∧ x < 2^31 then .inl else .inr`). -/
abbrev IntArg := I32 ⊕ I64
def intArg (x : ℤ) : IntArg :=
  if -(2 ^ 31 : ℤ) ≤ x ∧ x < 2 ^ 31 then Sum.inl (IntV.ofInt x) else Sum.inr (IntV.ofInt x)

/-- The number of `tl.dot` steps of the loop (line 148): `cdiv(K, 32)`. -/
def steps (K : Nat) : Nat := (K + BK - 1) / BK

/-- The exact dot product of row values `va` and column values `vb` over `k < K`. -/
def dotSum (va vb : Nat → BF16) (K : Nat) : ℚ := ∑ k ∈ Finset.range K, (va k).toRat * (vb k).toRat

/-- The sum of the products' lifted magnitudes. -/
def dotMag (va vb : Nat → BF16) (K : Nat) : ℚ :=
  ∑ k ∈ Finset.range K, Device.liftMag .bf16 (va k).toRat * Device.liftMag .bf16 (vb k).toRat

/-- The tolerance `T·2^-16·dotMag + 2^-112`, `T = steps K`. -/
def tol (va vb : Nat → BF16) (K : Nat) : ℚ := (steps K : ℚ) / 2 ^ 16 * dotMag va vb K + 1 / 2 ^ 112

/-- The `int32` value at element `i` of an `int32` buffer in memory `m` (`0` when absent). -/
def val32 (m : Mem) (b : Buf .i32) (i : Nat) : Int :=
  match m.read .i32 (b.ptr (i : Int)).addr with
  | some v => v.toInt
  | none => 0

/-- The two positions `(m, n)` of chunk `c` are tokens (`tm`, `tn` below `seqlen`) whose `seq_idx`
entries in `init` agree: the pairs the kernel's request mask `seq_idx_m == seq_idx_n` keeps. -/
def Agree (d : Inst) (init : Mem) (c m n : Nat) : Prop :=
  c * d.C + m < d.T ∧ c * d.C + n < d.T ∧
    val32 init d.seq_idx (c * d.C + m) = val32 init d.seq_idx (c * d.C + n)

/-- What the loop and the final `tl.where` leave in a kept lane of the tile (rows `tm` of `a`, `tn`
of `b`, group `g`, read from `init`): for any finite row values with `dotMag ≤ 2^120`, the lane's
value `v` is finite and within `tol` of `dotSum`. -/
def KeptLane (d : Inst) (init : Mem) (c g m n : Nat) (v : F32) : Prop :=
  ∀ va vb : Nat → BF16,
    (∀ k, k < d.K → init.read .bf16 (d.a.ptr (aIdx d (c * d.C + m) g k : Int)).addr = some (va k) ∧
      (va k).isFinite = true) →
    (∀ k, k < d.K → init.read .bf16 (d.b.ptr (bIdx d (c * d.C + n) g k : Int)).addr = some (vb k) ∧
      (vb k).isFinite = true) →
    dotMag va vb d.K ≤ 2 ^ 120 →
    v.isFinite = true ∧ |v.toRat - dotSum va vb d.K| ≤ tol va vb d.K

/-- What a program leaves in a lane `(c, g, m, n)` of its tile of `out`: a `float32` value `v`, which
is a `KeptLane` result where the request mask keeps the lane (`Agree`), and `+0.0` elsewhere. -/
def LaneOut (d : Inst) (init mem : Mem) (c g m n : Nat) : Prop :=
  ∃ v : F32, mem.read .f32 (d.out.ptr (oIdx d c g m n : Int)).addr = some v ∧
    (Agree d init c m n → KeptLane d init c g m n v) ∧
    (¬ Agree d init c m n → FloatV.NaNEq (FloatV.ofPat 0) v)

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
