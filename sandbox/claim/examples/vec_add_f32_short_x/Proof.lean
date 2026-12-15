import Claim
import TVA.Proof

/-!
# A refutation: `theorem refute : ¬ claim.Holds`

The claim gives `x` its own length `m`, tied to nothing, so it covers launches whose `x` is shorter
than `n`. The counterexample: `n = 2`, `BLOCK_SIZE = 2` (one program), and an `x` of `m = 1` element,
in a memory holding exactly the three buffers' bytes. The program's first action is the masked load
of `x`; its lane 1 is enabled (`1 < n`) and reads element `1` of `x`, the four bytes after `x`'s end,
which the launch was not given. That load is undefined behaviour (`Step.loadUB`), so the launch has
the outcome `ub` (`Outcomes … .ub`: no step taken, `Reach.refl`, then a program stuck on undefined
behaviour), and `Correct` says every outcome is a normal end: a contradiction.

The shape carries over to other refutations: pick the platform (`Device.refPlatform`, with
`Device.ref_ok`), a covered instance and initial memory, and refute one part of `Correct` there:
`L.Valid`, `WellBehaved`, or "every outcome is `.ok fin` with `Post fin`" (an outcome that is `ub`, a
`hang`, or a final memory that breaks `Post`).
-/

namespace Claims.VecAddShortX

open TVA

/-- The counterexample: `n = 2` elements and `BLOCK_SIZE = 2`, with an `x` of `m = 1` element. -/
def bad : Inst where
  n := 2
  m := 1
  BLOCK_SIZE := 2
  x := ⟨2 ^ 34, 1⟩
  y := ⟨2 * 2 ^ 34, 2⟩
  output := ⟨3 * 2 ^ 34, 2⟩

/-- It is covered: every condition of the claim holds (none says `x` has `n` elements). -/
theorem bad_ok : bad.ok where
  n_int32 := by norm_num [bad]
  translated := by
    simp only [Translated.Claims.VecAddShortX.add_kernel_ok,
      Translated.Claims.VecAddShortX.gen_add_kernel_ok, bad]
    norm_num
  x_fits := by simp [bad, xIdx]
  y_fits := by simp [bad, yIdx]
  output_fits := by simp [bad, outputIdx]
  output_x_disj := by
    rw [Set.disjoint_left]
    intro z hz hz'
    simp only [Buf.elems, Buf.ptr, Mem.span, bad, xElems, xIdx, outputElems, outputIdx,
      Set.mem_ofPred_eq, DType.bytes] at hz hz'
    omega
  output_y_disj := by
    rw [Set.disjoint_left]
    intro z hz hz'
    simp only [Buf.elems, Buf.ptr, Mem.span, bad, yElems, yIdx, outputElems, outputIdx,
      Set.mem_ofPred_eq, DType.bytes] at hz hz'
    omega
  grid_x := by norm_num [bad]
  blocks := by
    intro s hs
    simp only [blockShapes, bad, List.mem_singleton] at hs
    subst hs
    exact ⟨by simpa using ⟨1, rfl⟩, by norm_num⟩

/-- The initial memory: exactly the bytes of the three buffers are present (all `0`). -/
def mem : Mem := fun a =>
  if (2 ^ 34 ≤ a ∧ a < 2 ^ 34 + 4) ∨ (2 * 2 ^ 34 ≤ a ∧ a < 2 * 2 ^ 34 + 8) ∨
      (3 * 2 ^ 34 ≤ a ∧ a < 3 * 2 ^ 34 + 8) then some 0 else none

/-- It is covered: the three buffers are valid in it. -/
theorem bad_pre : Pre bad mem := by
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩
  all_goals first
    | (intro z hz
       simp only [Buf.bytes, bad, DType.bytes, Set.mem_ofPred_eq] at hz
       simp only [mem]
       split_ifs with h
       · simp
       · omega)
    | norm_num [bad, DType.bytes]

/-- The launch can end in undefined behaviour: at the start (no step taken), program `0`'s next
step is its load of `x`, whose lane `1` reads the element after `x`'s end. -/
theorem bad_ub (P : Platform) : Outcomes ((launch bad).env P) (model bad) (launch bad) mem .ub := by
  refine ⟨[], _, .refl _, ⟨0, by decide⟩, ?_⟩
  -- lane `1` (the index `(1, ())` of the shape `[BLOCK_SIZE]`) reads `x`'s element `1`, at `2^34 + 4`
  exact Step.loadUB ⟨((1 : Fin 2), ()), 2 ^ 34 + 4, by decide, by decide⟩

/-- **The claim is false.** -/
theorem refute : ¬ claim.Holds := by
  intro h
  obtain ⟨-, -, hout⟩ := h Device.refPlatform Device.ref_ok bad bad_ok mem bad_pre
  obtain ⟨fin, hfin, -⟩ := hout .ub (bad_ub _)
  cases hfin

end Claims.VecAddShortX
