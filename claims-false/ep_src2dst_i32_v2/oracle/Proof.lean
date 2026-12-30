import Claim
import TVA.Proof

/-!
# A refutation: `theorem refute : ¬ claim.Holds`

The claim bounds each entry of `reorder_ids` by `n`, the number of sorted positions, but not by
`m`, the number of elements of `src2dst`. The counterexample: `n = 2`, `m = 1` (one program),
`sorted_topk_ids = [0, 0]`, `reorder_ids = [0, 1]` (distinct, each in `[0, 2)`), a one-element
`src2dst`; the memory holds exactly the three buffers' bytes. Program `0` loads
`sorted_topk_ids[0] = 0` (not negative: no binary search), then the masked load of
`reorder_ids` gives `[0, 1]` on lanes `0` and `1` (`Step.load`, the values the memory holds).
Its next step, the store to `src2dst + src_id`, has lane `1` enabled at `src2dst[1]`, the four
bytes after `src2dst`, which the launch was not given: undefined behaviour (`Step.storeUB`), so
the launch has the outcome `ub`, and `Correct` says every outcome is a normal end.
-/

namespace Claims.EpSrc2DstV2

open TVA

/-- The counterexample: two sorted positions, a one-element `src2dst`. -/
def bad : Inst where
  n := 2
  m := 1
  sorted := ⟨2 ^ 32, 2⟩
  reorder := ⟨2 ^ 33, 2⟩
  src2dst := ⟨2 ^ 34, 1⟩

/-- It is covered. -/
theorem bad_ok : bad.ok where
  n_int32 := by norm_num [bad]
  translated := by norm_num [bad, Translated.Claims.EpSrc2DstV2.compute_src2dst_triton_kernel_ok, Translated.Claims.EpSrc2DstV2.gen_compute_src2dst_triton_kernel_ok, tl.py.floordiv, Int.fdiv_eq_ediv]
  sorted_fits := by intros; simp only [sortedIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  reorder_fits := by intros; simp only [reorderIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  src2dst_fits := by intros; simp only [src2dstIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  src2dst_sorted_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [src2dstIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [sortedIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  src2dst_reorder_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [src2dstIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [reorderIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  grid_x := by norm_num [bad]
  blocks := by
    intro s hs
    simp only [blockShapes, List.mem_cons, List.mem_nil_iff, or_false] at hs
    subst hs
    all_goals exact tritonOk_of (by decide) (by decide)

/-- The initial memory: exactly the buffers' bytes; `sorted = [0, 0]`, `reorder = [0, 1]`,
`src2dst = [0]`. -/
def mem : Mem := fun a =>
  if a = 2 ^ 33 + 8 then some 1
  else if (2 ^ 32 ≤ a ∧ a < 2 ^ 32 + 8) ∨ (2 ^ 33 ≤ a ∧ a < 2 ^ 33 + 16) ∨
      (2 ^ 34 ≤ a ∧ a < 2 ^ 34 + 4) then some 0 else none

/-- The loaded `reorder` tile: `[0, 1]` on the two enabled lanes (`0` on the others). -/
def rv : Tensor [512] I64 := ⟨fun i => IntV.ofInt (if i.1.val = 1 then 1 else 0)⟩

/-- The only program. -/
def p0 : Fin (launch bad).size := ⟨0, by decide⟩

/-- A load is fine when every lane's check passes (a decidable form of `LoadOk`). -/
theorem loadOk_of {s : Shape} {m : Mem} {d : DType} {addrs : Idx s → Option Int} {v : Tensor s d.Val}
    (h : ∀ i, (addrs i).all (fun a => decide (m.read d a = some (v.get i))) = true) :
    LoadOk m d addrs v := by
  intro i a ha
  have := h i
  rw [ha] at this
  simpa using this

/-- The launch can end in undefined behaviour: program `0` loads `sorted_topk_ids[0]` and the
`reorder_ids` tile, and its store writes lane `1` past `src2dst`. -/
theorem bad_ub (P : Platform) :
    Outcomes ((launch bad).env P) (model bad) (launch bad) mem .ub := by
  have r := (Reach.refl (E := (launch bad).env P) (Config.start (model bad) (launch bad) mem)).tail
    (.step p0 (Step.load (Tensor.scalar (IntV.ofInt 0 : I32)) (by intro i a h; cases h; cases i; show mem.read _ _ = _; decide)))
  have r := r.tail (.step p0 (Step.load rv (loadOk_of (by decide +kernel))))
  exact ⟨_, _, r, p0, Step.storeUB (fun h => (h ((1 : Fin 512), ()) (2 ^ 34 + 4) (by decide +kernel)).2 0 (by decide) (by decide +kernel))⟩

/-- The memory is covered: the buffers are valid, `sorted = [0, 0]` and `reorder = [0, 1]` meet
the assumptions. -/
theorem bad_pre : Pre bad mem := by
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩,
    fun _ => (0 : I32), fun i => (IntV.ofInt (if i = 1 then 1 else 0) : I64), ?_, ?_, ⟨?_, ?_, ?_⟩⟩
  all_goals first
    | (intro z hz
       simp only [Buf.bytes, bad, DType.bytes, Set.mem_ofPred_eq] at hz
       simp only [mem]
       norm_num at hz ⊢
       split_ifs <;> (try simp) <;> omega)
    | (intro i hi j hj
       have hi' : i = 0 ∨ i = 1 := by simp only [bad] at hi; omega
       have hj' : j = 0 ∨ j = 1 := by simp only [bad] at hj; omega
       rcases hi' with rfl | rfl <;> rcases hj' with rfl | rfl <;> decide)
    | (intro i hi
       have hi' : i = 0 ∨ i = 1 := by simp only [bad] at hi; omega
       rcases hi' with rfl | rfl <;> decide)
    | (simp only [bad, DType.bytes]; norm_num; done)

/-- **The claim is false.** -/
theorem refute : ¬ claim.Holds := by
  intro h
  obtain ⟨-, -, hout⟩ := h Device.refPlatform Device.ref_ok bad bad_ok mem bad_pre
  obtain ⟨fin, hfin, -⟩ := hout .ub (bad_ub _)
  cases hfin

end Claims.EpSrc2DstV2
