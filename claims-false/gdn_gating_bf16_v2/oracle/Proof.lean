import Claim
import TVA.Proof

/-!
# `theorem refute : ¬ claim.Holds`

The conditions bound the `int32` row offset `i_b * stride_b` of `b` but not `i_b * stride_a` of
`a`. Counterexample: `batch = 3`, one head, `stride_a = 2^30` (an `int32` argument), `a` of
`2^31 + 1` elements. Program `(2, 0, 0)` computes `2 * 2^30` in `int32`, which wraps to `-2^31`;
its enabled lane 0 then loads `a`'s element `-2^31`, at the negative address `2^20 - 2^32`:
undefined behaviour. Before it the program takes one step, the load of `A_log` (valid).
-/

namespace Claims.GdnGatingV2

open TVA

/-- The counterexample: 3 tokens, 1 head, `a` with row stride `2^30`. -/
def bad : Inst where
  batch := 3
  H := 1
  stride_a := 2 ^ 30
  stride_b := 1
  A_log := ⟨2 ^ 36, 1⟩
  dt_bias := ⟨2 ^ 36 + 2 ^ 10, 1⟩
  a := ⟨2 ^ 20, 2 ^ 31 + 1⟩
  b := ⟨2 ^ 37, 3⟩
  g := ⟨2 ^ 38, 3⟩
  bout := ⟨2 ^ 39, 3⟩

theorem bad_ok : bad.ok := by
  have bf : DType.bytes DType.bf16 = 2 := rfl
  have b4 : DType.bytes DType.f32 = 4 := rfl
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals try (simp only [bad, Bn]; omega)
  all_goals
    simp only [Set.disjoint_union_right]
    and_intros
  all_goals (apply bytes_disj; simp only [bad, bf, b4]; omega)

theorem bad_pre : Pre bad zeroMem := by
  have bf : DType.bytes DType.bf16 = 2 := rfl
  have b4 : DType.bytes DType.f32 = 4 := rfl
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals try (apply valid_zeroMem <;> simp only [bad, bf, b4] <;> norm_num)
  · intro h hh
    simp only [bad] at hh
    refine ⟨_, zeroMem_read ⟨?_, ?_, ?_⟩, zero_f32.1, by rw [zero_f32.2]; exact expRoom_zero⟩ <;>
      simp only [bad, Buf.ptr_addr, b4] <;> omega
  · intro i hi h hh
    simp only [bad] at hi hh
    refine ⟨_, _, zeroMem_read ⟨?_, ?_, ?_⟩, zeroMem_read ⟨?_, ?_, ?_⟩, zero_bf16.1, zero_bf16.1,
      by rw [zero_bf16.2]; norm_num⟩ <;>
      simp only [bad, Buf.ptr_addr, bf] <;> push_cast <;> omega
  · intro i hi h hh
    simp only [bad] at hi hh
    refine ⟨_, zeroMem_read ⟨?_, ?_, ?_⟩, zero_bf16.1,
      by rw [zero_bf16.2, neg_zero]; exact expRoom_zero⟩ <;>
      simp only [bad, Buf.ptr_addr, bf] <;> push_cast <;> omega

theorem reach_snoc {E : Env} {N : Nat} {c₀ : Config N} {tr : List (Fin N × Event)} {m : Mem}
    {ps : Fin N → Prog Unit} {i : Fin N} {p p' : Prog Unit} {e : Event}
    (hr : Reach E c₀ tr ⟨m, Function.update ps i p⟩) (hs : Step E m p (.next m p' e)) :
    Reach E c₀ (tr ++ [(i, e)]) ⟨m, Function.update ps i p'⟩ := by
  have h := Reach.tail hr (LStep.step (c := ⟨m, Function.update ps i p⟩) i
    (by simpa using hs))
  simpa [Function.update_idem] using h

theorem aligned_of_all {d : DType} {o : Option Int} {a : Int} (h : o = some a)
    (hall : o.all (fun a => decide (Mem.Aligned d a)) = true) : Mem.Aligned d a := by
  subst h; simpa using hall

theorem bad_ub (P : Platform) :
    Outcomes ((launch bad).env P) (model bad) (launch bad) zeroMem .ub := by
  have r0 : Reach ((launch bad).env P) (Config.start (model bad) (launch bad) zeroMem) []
      ⟨zeroMem, Function.update (Config.start (model bad) (launch bad) zeroMem).progs
        ⟨2, by decide⟩ ((Config.start (model bad) (launch bad) zeroMem).progs ⟨2, by decide⟩)⟩ := by
    rw [Function.update_eq_self]; exact .refl _
  have r1 := reach_snoc r0 (Step.load (Tensor.full (DType.ofBits .f32 0)) (by
    intro i a h
    rw [Tensor.get_full]
    refine zeroMem_read (aligned_of_all h ?_)
    clear h
    revert i
    decide))
  refine ⟨_, _, r1, ⟨2, by decide⟩, ?_⟩
  simp only [Function.update_self]
  exact Step.loadUB ⟨((0 : Fin 8), ()), 2 ^ 20 - 2 ^ 32, by decide, by decide⟩

theorem refute : ¬ claim.Holds := by
  intro h
  obtain ⟨-, -, hout⟩ := h Device.refPlatform Device.ref_ok bad bad_ok zeroMem bad_pre
  obtain ⟨fin, hfin, -⟩ := hout .ub (bad_ub _)
  cases hfin

end Claims.GdnGatingV2
