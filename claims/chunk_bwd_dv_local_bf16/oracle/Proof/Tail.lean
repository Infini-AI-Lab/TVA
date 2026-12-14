import Proof.Consts
import TVA.Proof
import Proof.Util

/-!
# The generated loop bodies, named

The model's body is the generated code of its signature (`Translated.Claims.ChunkBwdDvLocal.gen_<sig>`);
its loop bodies are the generated definitions `gen_<sig>_L128` (the `K` loop, one trip) and
`gen_<sig>_L142` (the `V` loop, one trip). The six signatures' loop bodies are the same text, so
the names below stand for all of them: `kBody` and `vBody` are the generated definitions of one
signature, partially applied to the instance's constants. The proof walks the generated body of
each signature in `Proof.SafeProg`.
-/

namespace Claims.ChunkBwdDvLocal

open TVA

/-- One trip of the `K` loop (generated, line 128): the generated `gen_<sig>_L128` applied to the
instance's constants. -/
abbrev kBody (d : Inst) (q k : Ptr .bf16) (o_t : Tensor [d.BT] I64) (m_t : Tensor [d.BT] Bool) :=
  Translated.Claims.ChunkBwdDvLocal.gen_chunk_bwd_kernel_dv_local_g_i32_L128
    (FloatV.hostF32 d.scale) d.H d.K d.BT d.BK q k o_t m_t

/-- One trip of the `V` loop (generated, line 142): the generated `gen_<sig>_L142` applied to the
instance's constants. -/
abbrev vBody (d : Inst) (do_ dv : Ptr .bf16) (o_t : Tensor [d.BT] I64) (m_t : Tensor [d.BT] Bool)
    (b_A : Tensor [d.BT, d.BT] BF16) :=
  Translated.Claims.ChunkBwdDvLocal.gen_chunk_bwd_kernel_dv_local_g_i32_L142
    d.HV d.V d.BT d.BV do_ dv o_t m_t b_A

/-- The table dtype of a covered instance is `int32` or `int64`, and `int32` on a fixed-length launch. -/
theorem idx_of {d : Inst} (hd : d.ok) :
    (d.varlen = false → d.idxD = .i32) ∧ (d.idxD = .i32 ∨ d.idxD = .i64) := by
  refine ⟨hd.idx_fixed, ?_⟩
  cases hv : d.varlen
  · exact Or.inl (hd.idx_fixed hv)
  · exact hd.idx_ok hv

/-- `x.to(tl.float32)` of a `float32` tensor, written `tl.convert .f32 .f32`: no change. -/
theorem safe_conv_f32_self {E : Env} {R W : Set ℤ} {α : Type} {Q : α → Mem → Prop} {m : Mem}
    {s : Shape} {x : Tensor s F32} {k : Tensor s F32 → Prog α}
    (hk : Safe E R W Q m (k x)) :
    Safe E R W Q m (tl.convert .f32 .f32 x >>= k) :=
  (safe_convert_iff (d := .f32) (d' := .f32) (y := x) (fun i r => by
    show FloatRel E.P .binary32 .binary32 (x.get i) r ↔ r = x.get i
    exact FloatRel.self_iff)).2 hk

/-- `x.to(tl.bfloat16)` of a `bfloat16` tensor, written `tl.convert .bf16 .bf16`: no change. -/
theorem safe_conv_bf16_self {E : Env} {R W : Set ℤ} {α : Type} {Q : α → Mem → Prop} {m : Mem}
    {s : Shape} {x : Tensor s BF16} {k : Tensor s BF16 → Prog α}
    (hk : Safe E R W Q m (k x)) :
    Safe E R W Q m (tl.convert .bf16 .bf16 x >>= k) :=
  (safe_convert_iff (d := .bf16) (d' := .bf16) (y := x) (fun i r => by
    show FloatRel E.P .bfloat16 .bfloat16 (x.get i) r ↔ r = x.get i
    exact FloatRel.self_iff)).2 hk

end Claims.ChunkBwdDvLocal
