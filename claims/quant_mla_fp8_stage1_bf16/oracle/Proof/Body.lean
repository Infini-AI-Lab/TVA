import Proof.Num

/-!
# The program, split at its atomic

The generated program is its private part (`pre`: the row's load and the arithmetic, ending with
the quotient) followed by the one `tl.atomic_max` (`body_eq`, by the associativity of `bind`).
-/

namespace Claims.QuantMlaFp8Stage1

open TVA

/-- The private part of the program at context `c`: everything before the atomic, returning the
quotient (the generated code's lines, verbatim). -/
def pre (d : Inst) (c : Ctx) : Prog (Tensor [] F32) := do
  let _t1 : Tensor [d.BLOCK] BF16 ← tl.load
    (d.x.ptr 0 + ((tl.program_id c 1 * (IntV.ofNat d.sh : I32)) + (tl.program_id c 0 * (IntV.ofNat d.ss : I32))) +
      (tl.arange 0 d.BLOCK : Tensor [d.BLOCK] I32))
    (some (Tensor.lt (tl.arange 0 d.BLOCK : Tensor [d.BLOCK] I32) (bc (IntV.ofNat d.D : I32) : Tensor [d.BLOCK] I32)))
    (some (bc (FloatV.litBF16 (FloatV.ofPat 0)) : Tensor [d.BLOCK] BF16))
  let x : Tensor [d.BLOCK] F32 ← tl.cvt _t1
  let _t3 ← tl.abs x
  let _t4 ← tl.maxAll true _t3
  let _t5 ← tl.maximum (Tensor.scalar _t4) (Tensor.scalar (FloatV.hostF32 d.eps))
  tl.div (Tensor.scalar _t5.item) (Tensor.scalar (FloatV.hostF32 d.fmax))

/-- The atomic, for the quotient `t6`. -/
def post (d : Inst) (t6 : Tensor [] F32) : Prog Unit :=
  tl.atomic_max_unused (Tensor.scalar (d.xs.ptr 0)) (Tensor.scalar t6.item)

theorem body_eq (d : Inst) (c : Ctx) : (model d).body c = (pre d c).bind (post d) := by
  simp only [model, Translated.Claims.QuantMlaFp8Stage1._per_tensor_quant_mla_fp8_stage1,
    Translated.Claims.QuantMlaFp8Stage1.gen__per_tensor_quant_mla_fp8_stage1, pre,
    Prog.bind_eq, Prog.bind_assoc]
  rfl

end Claims.QuantMlaFp8Stage1
