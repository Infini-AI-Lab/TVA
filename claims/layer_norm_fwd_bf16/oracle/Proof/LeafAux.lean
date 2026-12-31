import Proof.Setup

/-! Small generic facts the row's leaf needs: reads framed against a disjoint write, element
sets, and a row's lanes in its program's block image. (The fused addition weakened to the plain
one is the kit's `AddRel.to_fusion_true`, a tree lifted along it `Tree.Eval.imp`; the masked
lane's zero constant `TVA.ConvRel.f32_bf16_zero`; `2^57 ≤ maxVal`
`Format.two_pow_le_binary32_maxVal`.) -/

namespace Claims.LayerNormFwd

open TVA
open Format

noncomputable section

/-- **A read that stays in one buffer is unaffected by a write to a disjoint buffer.** -/
theorem read_frame {dty : DType} {B : Buf dty} {S : Set Nat} {j : Nat} (hj : j ∈ S)
    {dty' : DType} {C : Buf dty'} {T : Set Nat}
    (hdj : Disjoint (B.elems S) (C.elems T))
    {m m' : Mem} (hframe : ∀ x ∉ C.elems T, m' x = m x) :
    m'.read dty (B.ptr (j : Int)).addr = m.read dty (B.ptr (j : Int)).addr := by
  refine Mem.read_congr (fun x hx => ?_)
  exact hframe x
    (not_mem_right hdj (Buf.span_sub_elems B hj) (subset_refl (C.elems T)) hx)

/-- **Element sets shrink with their index sets.** -/
theorem elems_disjoint_mono {dty dty' : DType} {B : Buf dty} {C : Buf dty'} {S T S' T' : Set Nat}
    (h : Disjoint (B.elems S) (C.elems T)) (hS : S' ⊆ S) (hT : T' ⊆ T) :
    Disjoint (B.elems S') (C.elems T') :=
  Disjoint.mono (Buf.elems_mono B hS) (Buf.elems_mono C hT) h

/-- The lane `j` of row `t` is in the block image of its program instance. -/
theorem mem_img_mat {d : Inst} {p t j : Nat} (hp : t / 32 = p) (ht : t < d.T)
    (hj : j < d.D) (hjBD : j < d.BD) :
    idx d t j ∈ Buf.img (fun ix : Idx [32, d.BD] => idx d (32 * p + (ix.1 : Nat)) (ix.2.1 : Nat))
      (fun ix : Idx [32, d.BD] => decide (32 * p + (ix.1 : Nat) < d.T ∧ (ix.2.1 : Nat) < d.D)) := by
  have hrmod : t % 32 < 32 := Nat.mod_lt _ (by norm_num)
  have h32 : 32 * p + t % 32 = t := by
    rw [← hp]
    exact Nat.div_add_mod t 32
  refine ⟨⟨⟨t % 32, hrmod⟩, ⟨j, hjBD⟩, ()⟩, ?_, ?_⟩
  · dsimp only
    rw [h32]
    simp [ht, hj]
  · dsimp only
    rw [h32]

/-- Row `t` is in the row image of its program instance. -/
theorem mem_img_row {d : Inst} {p t : Nat} (hp : t / 32 = p) (ht : t < d.T) :
    t ∈ Buf.img (fun ix : Idx [32] => 32 * p + (ix.1 : Nat))
      (fun ix : Idx [32] => decide (32 * p + (ix.1 : Nat) < d.T)) := by
  have hrmod : t % 32 < 32 := Nat.mod_lt _ (by norm_num)
  have h32 : 32 * p + t % 32 = t := by
    rw [← hp]
    exact Nat.div_add_mod t 32
  refine ⟨⟨⟨t % 32, hrmod⟩, ()⟩, ?_, ?_⟩
  · dsimp only
    rw [h32]
    exact decide_eq_true ht
  · dsimp only
    rw [h32]

end

end Claims.LayerNormFwd
