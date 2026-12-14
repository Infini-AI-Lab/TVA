import TVA

/-! The spec's claim (`Spec.VecAdd.claim`, generated from `spec.tvs`) is equivalent to the
hand-written claim `Claims.VecAdd.claim` (`claims/vec_add_f32/Claim.lean`). -/

namespace Spec.VecAdd

open TVA

/-- The two claims' instances: the same fields. -/
def instEquiv : Spec.VecAdd.Inst ≃ Claims.VecAdd.Inst where
  toFun d := ⟨d.n, d.BLOCK_SIZE, d.x, d.y, d.output⟩
  invFun d := ⟨d.n, d.BLOCK_SIZE, d.x, d.y, d.output⟩
  left_inv d := rfl
  right_inv d := rfl

theorem elems_eq (d : Inst) : xElems d = {j | j < d.n} ∧ yElems d = {j | j < d.n} ∧
    outputElems d = {j | j < d.n} := by
  refine ⟨?_, ?_, ?_⟩ <;> ext e <;> simp [xElems, yElems, outputElems, xIdx, yIdx, outputIdx]

theorem ok_iff (d : Inst) : d.ok ↔ (instEquiv d).ok := by
  obtain ⟨hx, hy, ho⟩ := elems_eq d
  constructor
  · intro h
    have hb := h.blocks [d.BLOCK_SIZE] (by simp [blockShapes])
    simp only [Shape.TritonOk, List.mem_singleton, forall_eq, List.prod_cons, List.prod_nil,
      mul_one] at hb
    refine ⟨hb.1, hb.2, h.n_int32, TVA.Claim.forall_lt_iff_le.1 h.x_fits,
      TVA.Claim.forall_lt_iff_le.1 h.y_fits, TVA.Claim.forall_lt_iff_le.1 h.output_fits, ?_, ?_⟩
    · have := h.output_x_disj; rw [ho, hx] at this; exact this
    · have := h.output_y_disj; rw [ho, hy] at this; exact this
  · intro h
    dsimp only [instEquiv, Equiv.coe_fn_mk] at h
    obtain ⟨e, he⟩ := h.block_pow2
    have hB : 1 ≤ d.BLOCK_SIZE := by rw [show d.BLOCK_SIZE = 2 ^ e from he]; exact Nat.one_le_two_pow
    refine ⟨h.n_lt, ?_, TVA.Claim.forall_lt_iff_le.2 h.x_len, TVA.Claim.forall_lt_iff_le.2 h.y_len,
      TVA.Claim.forall_lt_iff_le.2 h.output_len, ?_, ?_, ?_, ?_⟩
    · -- the translation's range assumptions: `1 ≤ BLOCK_SIZE < 2^31`
      have hle : d.BLOCK_SIZE ≤ 2 ^ 20 := by simpa using h.block_le
      simp only [Translated.Spec.VecAdd.add_kernel_ok, Translated.Spec.VecAdd.gen_add_kernel_ok]
      omega
    · rw [ho, hx]; exact h.output_x
    · rw [ho, hy]; exact h.output_y
    · have : (d.n + d.BLOCK_SIZE - 1) / d.BLOCK_SIZE ≤ d.n := by
        rw [Nat.div_le_iff_le_mul_add_pred (by omega)]
        have : d.n ≤ d.BLOCK_SIZE * d.n := Nat.le_mul_of_pos_left _ (by omega)
        omega
      have := h.n_lt; dsimp only at this; omega
    · intro s hs
      simp only [blockShapes, List.mem_singleton] at hs
      subst hs
      exact ⟨by simpa using h.block_pow2, by simpa using h.block_le⟩

theorem post_iff (d : Inst) (init fin : Mem) :
    Post d init fin ↔ Claims.VecAdd.Post (instEquiv d) init fin := by
  obtain ⟨-, -, ho⟩ := elems_eq d
  constructor
  · rintro ⟨x, y, o, hx, hy, ho', ⟨hs⟩, hf⟩
    refine ⟨fun j hj => ⟨x j, y j, o j, hx j hj, hy j hj, ho' j hj, ?_⟩, ?_⟩
    · rcases hs j hj with h | h
      · exact Or.inl h.symm
      · exact Or.inr ⟨h.2, h.1⟩
    · rw [ho] at hf; exact hf
  · rintro ⟨h, hf⟩
    dsimp only [instEquiv, Equiv.coe_fn_mk] at h hf
    classical
    let pick := fun (m : Mem) (b : Buf .f32) (j : Nat) => (m.read .f32 (b.ptr j).addr).getD default
    refine ⟨pick init d.x, pick init d.y, pick fin d.output, ?_, ?_, ?_, ⟨?_⟩, ?_⟩
    · intro j hj; obtain ⟨a, b, c, ha, hb, hc, -⟩ := h j hj; simp only [pick, xIdx, ha, Option.getD_some]
    · intro j hj; obtain ⟨a, b, c, ha, hb, hc, -⟩ := h j hj; simp only [pick, yIdx, hb, Option.getD_some]
    · intro j hj; obtain ⟨a, b, c, ha, hb, hc, -⟩ := h j hj; simp only [pick, outputIdx, hc, Option.getD_some]
    · intro j hj
      obtain ⟨a, b, c, ha, hb, hc, hab⟩ := h j hj
      simp only [pick, ha, hb, hc, Option.getD_some]
      rcases hab with h | h
      · exact Or.inl h.symm
      · exact Or.inr ⟨h.2, h.1⟩
    · rw [ho]; exact hf

/-- **The spec means what the hand-written claim says.** -/
theorem claim_iff : Spec.VecAdd.claim.Holds ↔ Claims.VecAdd.claim.Holds :=
  TVA.Claim.holds_iff_of_equiv Spec.VecAdd.claim Claims.VecAdd.claim instEquiv ok_iff
    (fun _ => rfl) (fun _ => rfl) (fun _ _ _ => Iff.rfl)
    (fun d _ init _ fin => post_iff d init fin)

end Spec.VecAdd
