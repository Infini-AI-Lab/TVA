import Claim
import TVA.Proof

/-!
# `dequant_group_fp8_bf16`: the unrolled loop as pieces

The kernel's `tl.static_range(0, HIDDEN, 2048)` is unrolled by the translator: each signature's
body is the widening of `program_id(0)` to `int64`, then one copy of the loop body per start
`0, 2048, …`. `piece` is one copy (the generated text, with the start `st` and `HIDDEN` as
parameters), `chain t n` the copies for the starts `2048·t, …, 2048·(t + n)`, and `model_body`
states the model's body at every covered `HIDDEN` in these terms (by `rfl`).
-/

namespace Claims.DequantGroupFp8

open TVA

/-- One copy of the loop body: the generated text at the start `st` with `HIDDEN = H`. -/
def piece (q_ptr : Ptr .f8e4nv) (s_ptr : Ptr .f32) (out_ptr : Ptr .bf16) (NGROUPS : Nat) (row : I64)
    (st H : Int) : Prog Unit := do
  let offs : Tensor [2048] I32 := (bc (IntV.ofInt st : I32) : Tensor [2048] I32) + (tl.arange 0 2048)
  let mask : Tensor [2048] Bool := Tensor.lt offs (bc (IntV.ofInt H : I32) : Tensor [2048] I32)
  let _t2 : Tensor [2048] F8E4 ← tl.convert .f32 .f8e4nv (tl.full [2048] (FloatV.litF32 (FloatV.ofPat 0) : F32))
  let _t3 : Tensor [2048] F8E4 ← tl.load ((q_ptr + (row * (IntV.ofInt H : I64))) + offs) (some mask) (some _t2)
  let qv : Tensor [2048] F32 ← tl.cvtFrom8 _t3
  let _t5 : Tensor [2048] I32 ← tl.idiv offs (bc (IntV.ofInt 128 : I32) : Tensor [2048] I32)
  let sv : Tensor [2048] F32 ← tl.load ((s_ptr + (row * (IntV.ofNat NGROUPS : I64))) + _t5) (some mask) (some (bc (FloatV.litF32 (FloatV.ofPat 0) : F32) : Tensor [2048] F32))
  let _t7 : Tensor [2048] F32 ← tl.mul qv sv
  let _t8 : Tensor [2048] BF16 ← tl.cvt _t7
  tl.store ((out_ptr + (row * (IntV.ofInt H : I64))) + offs) _t8 (some mask)

/-- The copies of the loop body for the starts `2048·t, …, 2048·(t + n)` (`n + 1` copies). -/
def chain (q_ptr : Ptr .f8e4nv) (s_ptr : Ptr .f32) (out_ptr : Ptr .bf16) (NGROUPS : Nat) (row : I64)
    (H : Int) : Nat → Nat → Prog Unit
  | t, 0 => piece q_ptr s_ptr out_ptr NGROUPS row ((2048 * t : Nat) : Int) H
  | t, n + 1 => piece q_ptr s_ptr out_ptr NGROUPS row ((2048 * t : Nat) : Int) H >>= fun _ =>
      chain q_ptr s_ptr out_ptr NGROUPS row H (t + 1) n

/-- The widened `program_id(0)`, then the copies. -/
def body (q_ptr : Ptr .f8e4nv) (s_ptr : Ptr .f32) (out_ptr : Ptr .bf16) (NGROUPS : Nat) (H : Int)
    (n : Nat) (c : Ctx) : Prog Unit := do
  let _t1 : Tensor [] I64 ← tl.convert .i32 .i64 (Tensor.scalar (tl.program_id c 0))
  chain q_ptr s_ptr out_ptr NGROUPS _t1.item H 0 n

/-- Every covered `HIDDEN` is one of the nine sizes. -/
theorem hidden_cases {d : Inst} (hd : d.ok) :
    d.HIDDEN = 2048 ∨ d.HIDDEN = 2560 ∨ d.HIDDEN = 3072 ∨ d.HIDDEN = 3584 ∨ d.HIDDEN = 4096 ∨
      d.HIDDEN = 5120 ∨ d.HIDDEN = 6144 ∨ d.HIDDEN = 7168 ∨ d.HIDDEN = 8192 := hd.HIDDEN_const

/-- **The model's body** at every covered launch: the widened `program_id(0)`, then the
`(HIDDEN - 1) / 2048 + 1` copies of the loop body (the dispatcher's row for `HIDDEN`, by `rfl`). -/
theorem model_body {d : Inst} (hd : d.ok) (c : Ctx) :
    (model d).body c =
      body (d.q.ptr 0) (d.s.ptr 0) (d.out.ptr 0) d.NGROUPS (d.HIDDEN : Int) ((d.HIDDEN - 1) / 2048) c := by
  rcases hidden_cases hd with h | h | h | h | h | h | h | h | h <;> (simp only [model, h]; rfl)

end Claims.DequantGroupFp8
