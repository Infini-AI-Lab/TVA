import Claim
import TVA.Proof

/-!
# A refutation: `theorem refute : ¬ claim.Holds`

The claim says nothing of `x`'s length. The counterexample: one row of `128` columns,
`BLOCK_SIZE = 128`, one program, and an `x` of **one** element, in a memory holding exactly the two
buffers' bytes. Program `0`'s first memory access is the masked load of row `0`; its lane `1` is
enabled (`1 < n_cols`) and reads element `1` of `x`, the four bytes after `x`'s end, which are not
present. That load is undefined behaviour (`Step.loadUB`), so the launch has the outcome `ub`,
which `Correct` excludes.
-/

namespace Claims.SoftmaxV2

open TVA

/-- The counterexample: a `1 × 128` matrix, one program, an `x` of one element. -/
def bad : Inst where
  n_rows := 1
  n_cols := 128
  input_row_stride := 128
  output_row_stride := 128
  BLOCK_SIZE := 128
  num_stages := 4
  num_programs := 1
  x := ⟨2 ^ 34, 1⟩
  y := ⟨2 ^ 35, 128⟩

theorem bad_ok : bad.ok where
  block_pow2 := ⟨7, rfl⟩
  block_le := by norm_num [bad]
  cols_le := le_refl _
  cols_dim := by norm_num [bad]
  grid_pos := fun _ => by norm_num [bad]
  grid_lt := by norm_num [bad]
  rows_grid := by norm_num [bad]
  in_stride_lt := by norm_num [bad]
  out_stride_lt := by norm_num [bad]
  in_off := by norm_num [bad]
  out_off := by norm_num [bad]
  y_len := fun r j hr hj => by simp only [bad, outIdx] at *; omega
  out_rows := Or.inl le_rfl
  y_x := by
    rw [Set.disjoint_left]
    intro z hz hz'
    simp only [Buf.elems, Buf.ptr, Mem.span, Set.mem_ofPred_eq, DType.bytes] at hz hz'
    obtain ⟨k, ⟨r, j, hr, hj, rfl⟩, hz⟩ := hz
    obtain ⟨k', ⟨r', j', hr', hj', rfl⟩, hz'⟩ := hz'
    simp only [bad, inIdx, outIdx] at *
    omega

/-- The initial memory: exactly the bytes of the two buffers are present (all `0`). -/
def mem : Mem := fun a =>
  if (2 ^ 34 ≤ a ∧ a < 2 ^ 34 + 4) ∨ (2 ^ 35 ≤ a ∧ a < 2 ^ 35 + 512) then some 0 else none

theorem bad_pre : Pre bad mem := by
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩
  all_goals first
    | (intro z hz
       simp only [Buf.bytes, bad, DType.bytes, Set.mem_ofPred_eq] at hz
       simp only [mem]
       split_ifs with h
       · simp
       · omega)
    | norm_num [bad, DType.bytes]

/-- At the start, program `0`'s next step is the load of row `0`, whose lane `1` reads the element
after `x`'s end. -/
theorem bad_ub (P : Platform) : Outcomes ((launch bad).env P) (model bad) (launch bad) mem .ub := by
  refine ⟨[], _, .refl _, ⟨0, by decide⟩, ?_⟩
  exact Step.loadUB ⟨((1 : Fin 128), ()), 2 ^ 34 + 4, by decide, by decide⟩

/-- **The claim is false.** -/
theorem refute : ¬ claim.Holds := by
  intro h
  obtain ⟨-, -, hout⟩ := h Device.refPlatform Device.ref_ok bad bad_ok mem bad_pre
  obtain ⟨fin, hfin, -⟩ := hout .ub (bad_ub _)
  cases hfin

end Claims.SoftmaxV2
