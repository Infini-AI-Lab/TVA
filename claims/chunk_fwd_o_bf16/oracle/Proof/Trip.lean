import Proof.Consts
import TVA.Proof
import Proof.Dots
import Proof.Lanes

/-!
# One trip of the loop

`trip_svf`, `trip_nosvf`: the generated loop body (`gen_<sig>_L135`, which is the same for every
signature with the same `STATE_V_FIRST`; the proof names the one of `none_none_none`) on trip `t`
keeps the invariants `OInv`, `AInv` and leaves memory as it is.
-/

open TVA
namespace Claims.ChunkFwdO

variable {E : Env} {R W : Set Int} {α : Type} {Q : α → Mem → Prop} {m : Mem}
variable {d : Inst} {V : Vv d} {g : Geo} {r : Nat}

/-- **One trip** of the loop, `STATE_V_FIRST`. -/
theorem trip_svf (hP : Device E.P) (hd : d.ok) (hpre : Pre d V.m0) (hg : Geo.Ok V g r)
    {q k v h o : Ptr .bf16} {o_t : Tensor [BT] I64} {m_t : Tensor [BT] Bool} {o_v : Tensor [d.bk] I64}
    (hl : TailLanes d g q k v h o o_t m_t o_v) {t : Nat} (ht : t < nK d) {i_k : I32}
    (hik : i_k.toInt = (t : Int)) {bo : Tensor [BT, d.bk] F32} {bA : Tensor [BT, BT] F32}
    (hO : OInv V g r t bo) (hA : AInv V g t bA) (hs : d.svf = true) :
    Safe E (Rs d) ∅ (fun st m' => m' = V.m0 ∧ OInv V g r (t + 1) st.1 ∧ AInv V g (t + 1) st.2)
      V.m0 (Translated.Claims.ChunkFwdO.gen_chunk_fwd_kernel_o_none_none_none_svf_L135
        d.H d.K d.V d.bk d.bk q k h o_t m_t o_v i_k (bo, bA)) := by
  simp only [Translated.Claims.ChunkFwdO.gen_chunk_fwd_kernel_o_none_none_none_svf_L135,
    Prog.bind_eq]
  have hV : d.V < 2 ^ 31 := by have := hd.V_le; omega
  refine safe_conv_V hV ?_
  refine safe_load_q hd hpre hg hl rfl ht (ok_get hd ht hik) fun vq hvq => ?_
  refine safe_load_k hd hpre hg hl rfl (ok_get hd ht hik) fun vk hvk => ?_
  refine safe_load_h_svf hd hpre hg hl rfl hs (ok_get hd ht hik) fun vh hvh => ?_
  refine dotO_safe hP hd ht hO hvq hvh fun bo' hO' => ?_
  exact dotA_safe hP hd ht hA hvq hvk fun bA' hA' => safe_ret ⟨rfl, hO', hA'⟩

/-- **One trip** of the loop, otherwise. -/
theorem trip_nosvf (hP : Device E.P) (hd : d.ok) (hpre : Pre d V.m0) (hg : Geo.Ok V g r)
    {q k v h o : Ptr .bf16} {o_t : Tensor [BT] I64} {m_t : Tensor [BT] Bool} {o_v : Tensor [d.bk] I64}
    (hl : TailLanes d g q k v h o o_t m_t o_v) {t : Nat} (ht : t < nK d) {i_k : I32}
    (hik : i_k.toInt = (t : Int)) {bo : Tensor [BT, d.bk] F32} {bA : Tensor [BT, BT] F32}
    (hO : OInv V g r t bo) (hA : AInv V g t bA) (hs : d.svf = false) :
    Safe E (Rs d) ∅ (fun st m' => m' = V.m0 ∧ OInv V g r (t + 1) st.1 ∧ AInv V g (t + 1) st.2)
      V.m0 (Translated.Claims.ChunkFwdO.gen_chunk_fwd_kernel_o_none_none_none_no_svf_L135
        d.H d.K d.V d.bk d.bk q k h o_t m_t o_v i_k (bo, bA)) := by
  simp only [Translated.Claims.ChunkFwdO.gen_chunk_fwd_kernel_o_none_none_none_no_svf_L135,
    Prog.bind_eq]
  have hV : d.V < 2 ^ 31 := by have := hd.V_le; omega
  refine safe_conv_V hV ?_
  refine safe_load_q hd hpre hg hl rfl ht (ok_get hd ht hik) fun vq hvq => ?_
  refine safe_load_k hd hpre hg hl rfl (ok_get hd ht hik) fun vk hvk => ?_
  refine safe_load_h hd hpre hg hl rfl hs (ok_get hd ht hik) fun vh hvh => ?_
  refine dotO_safe hP hd ht hO hvq hvh fun bo' hO' => ?_
  exact dotA_safe hP hd ht hA hvq hvk fun bA' hA' => safe_ret ⟨rfl, hO', hA'⟩

end Claims.ChunkFwdO
