import Claim
import TVA.Proof

/-!
# A refutation: `/-- **The claim is false.** -/
theorem refute : ¬ claim.Holds`

The claim covers every entry value of `topk_ids`, also with an expert map. The counterexample:
one local and one global expert, one `int32` entry, `BLOCK_SIZE = 1` (one program), the map
`[0]`, and the entry `1`. Program `0` computes `tl.cdiv(1, 1)` twice (two `pick`s of the `//`),
enters the loop and loads the entry `1` (`Step.load`, with the value the memory holds). The entry
is non-negative, so the gather `expert_map + 1` is enabled, and it reads the four bytes after the
map's end, which the launch was not given: undefined behaviour (`Step.loadUB`), so the launch has
the outcome `ub`, and `Correct` says every outcome is a normal end.
-/

namespace Claims.CountExpertTokensV2

open TVA

/-- The counterexample: `HAS_EXPERT_MAP`, one `int32` entry, a one-entry map. -/
def bad : Inst where
  dtype := .i32
  hasMap := true
  numLocal := 1
  numGlobal := 1
  numel := 1
  B := 1
  ids := ⟨2 ^ 32, 1⟩
  emap := ⟨2 ^ 33, 1⟩
  out := ⟨2 ^ 34, 1⟩

set_option linter.unusedTactic false
set_option linter.unnecessarySeqFocus false
set_option linter.unreachableTactic false

/-- It is covered. -/
theorem bad_ok : bad.ok where
  dtype_dtype := by decide
  numLocal_int32 := by norm_num [bad]
  numel_int32 := by norm_num [bad]
  numel_b := by norm_num [bad]
  translated := by norm_num [bad, Translated.Claims.CountExpertTokensV2.count_kernel_ok, Translated.Claims.CountExpertTokensV2.gen_count_kernel_i32_some_ok, Translated.Claims.CountExpertTokensV2.gen_count_kernel_i32_none_ok, Translated.Claims.CountExpertTokensV2.gen_count_kernel_i64_some_ok, Translated.Claims.CountExpertTokensV2.gen_count_kernel_i64_none_ok, tl.py.floordiv, Int.fdiv_eq_ediv] <;> dsimp only [bad] <;> norm_num [Translated.Claims.CountExpertTokensV2.count_kernel_ok, Translated.Claims.CountExpertTokensV2.gen_count_kernel_i32_some_ok, Translated.Claims.CountExpertTokensV2.gen_count_kernel_i32_none_ok, Translated.Claims.CountExpertTokensV2.gen_count_kernel_i64_some_ok, Translated.Claims.CountExpertTokensV2.gen_count_kernel_i64_none_ok, tl.py.floordiv, Int.fdiv_eq_ediv]
  ids_fits := by intros; simp only [idsIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  emap_fits := by intros; simp only [emapIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  out_fits := by intros; simp only [outIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  out_ids_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [outIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [idsIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  out_emap_disj := fun _ => Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [outIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [emapIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  grid_x := by norm_num [bad]
  blocks := by
    intro s hs
    simp only [blockShapes, List.mem_cons, List.mem_nil_iff, or_false] at hs
    subst hs
    exact tritonOk_of (by decide) (by decide)

/-- The initial memory: exactly the three buffers' bytes; `topk_ids[0] = 1`, every other byte `0`. -/
def mem : Mem := fun a =>
  if a = 2 ^ 32 then some 1
  else if (2 ^ 32 < a ∧ a < 2 ^ 32 + 4) ∨ (2 ^ 33 ≤ a ∧ a < 2 ^ 33 + 4) ∨
      (2 ^ 34 ≤ a ∧ a < 2 ^ 34 + 4) then some 0 else none

/-- The launch can end in undefined behaviour: program `0` takes the two `//` of `tl.cdiv`, loads
`topk_ids[0] = 1`, and its next step, the gather of `expert_map[1]`, reads past the map. -/
theorem bad_ub (P : Platform) :
    Outcomes ((launch bad).env P) (model bad) (launch bad) mem .ub := by
  refine ⟨_, _, .tail (.tail (.tail (.refl _) (.step ⟨0, by decide⟩ (Step.pick
      (Tensor.scalar (IntV.ofInt 1 : I32)) ?h1))) (.step ⟨0, by decide⟩ (Step.pick
      (Tensor.scalar (IntV.ofInt 1 : I32)) ?h2))) (.step ⟨0, by decide⟩ (Step.load
      (Tensor.full (IntV.ofInt 1 : I32)) ?h3)), ⟨0, by decide⟩, ?h4⟩
  case h1 =>
    intro i
    simp [bad, Tensor.scalar, IntV.div?]
    decide
  case h2 =>
    intro i
    simp [bad, Tensor.scalar, IntV.div?]
    decide
  case h3 =>
    intro i a h
    obtain rfl : i = ((0 : Fin 1), ()) := Subsingleton.elim (α := Fin 1 × Unit) _ _
    obtain rfl : a = 2 ^ 32 :=
      Option.some.inj (h.symm.trans (by decide : _ = some ((2 : Int) ^ 32)))
    decide
  case h4 =>
    exact Step.loadUB ⟨((0 : Fin 1), ()), 2 ^ 33 + 4, by decide, by decide⟩

/-- The memory is covered: the buffers are valid. -/
theorem bad_pre : Pre bad mem := by
  refine ⟨⟨?_, ?_, ?_, ?_⟩, fun _ => ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩
  all_goals first
    | (intro z hz
       simp only [Buf.bytes, bad, DType.bytes, Set.mem_ofPred_eq] at hz
       simp only [mem]
       norm_num at hz ⊢
       split_ifs <;> (try simp) <;> omega)
    | (simp only [bad, DType.bytes]; norm_num)

/-- **The claim is false.** -/
theorem refute_hand : ¬ claim.Holds := by
  intro h
  obtain ⟨-, -, hout⟩ := h Device.refPlatform Device.ref_ok bad bad_ok mem bad_pre
  obtain ⟨fin, hfin, -⟩ := hout .ub (bad_ub _)
  cases hfin

theorem refute : ¬ claim.Holds := refute_hand

end Claims.CountExpertTokensV2
