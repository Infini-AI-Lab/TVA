import Claim
import TVA.Proof
import Proof.Walk

/-!
# The proof of `sigmoid_gate_mul_bf16`

Program `t` of the grid `(N,)` reads `gate[t]` and row `t` of `x` and writes row `t` of `out`.
The footprints of distinct programs are disjoint (distinct rows of `out`; `out` shares no byte
with `gate` or `x`: `out_gate_disj`, `out_x_disj`), so `correct_of_safe` composes the programs:

1. `Proof/Real.lean`: the real-number bounds (the sigmoid chain of `tl.sigmoid`, the rounding to
   `bfloat16` just above its range, the product and the rounding);
2. `Proof/Lane.lean`: one lane, from the device facts to `YOk` (`lane`);
3. `Proof/Walk.lean`: the index arithmetic, the footprints, and one program walked line by line
   (`safe_program`): it is safe and leaves `Qp`;
4. `main` below: the launch is valid, the footprints are disjoint, and the programs' `Qp` give
   `Post`.
-/

namespace Claims.SigmoidGateMul

open TVA

/-- The programs' results, together with the untouched bytes, give `Post`. -/
theorem hpost {d : Inst} {init : Mem} (hpre : Pre d init) {fin : Mem}
    (hloc : ∀ i : Fin (launch d).size,
      ∃ m, Qp d init i.val m ∧ ∀ x ∈ R d i ∪ W d i, fin x = m x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ W d i) → fin x = init x) :
    Post d init fin := by
  obtain ⟨-, -, -, gP, xP, hrg, hrx, -⟩ := hpre
  -- element `(t, j)` as `fin` holds it
  have hcell : ∀ t, t < d.N → ∀ j, j < d.D → ∃ o : BF16,
      fin.read .bf16 (d.out.ptr (outIdx d t j)).addr = some o ∧ YOk d (gP t) (xP t j) o := by
    intro t ht j hj
    have ht' : t < (launch d).size := by rw [launch_size]; exact ht
    obtain ⟨m, ⟨a, ha, hQ⟩, hagree⟩ := hloc ⟨t, ht'⟩
    obtain ⟨b, o, hb, ho, hok⟩ := hQ j hj
    have haP : a = gP t := Option.some.inj (ha.symm.trans (hrg t ht))
    have hbP : b = xP t j := Option.some.inj (hb.symm.trans (hrx t j ht hj))
    subst haP hbP
    refine ⟨o, ?_, hok⟩
    rw [Mem.read_congr fun z hz => hagree z (Or.inr (d.out.span_sub_elems
      (show outIdx d t j ∈ rowE d t by simp only [rowE, outIdx, Set.mem_ofPred_eq]; omega) hz))]
    exact ho
  let oF : Nat → Nat → BF16 := fun t j => (fin.read .bf16 (d.out.ptr (outIdx d t j)).addr).getD default
  have hoF : ∀ t, t < d.N → ∀ j, j < d.D →
      fin.read .bf16 (d.out.ptr (outIdx d t j)).addr = some (oF t j) ∧ YOk d (gP t) (xP t j) (oF t j) := by
    intro t ht j hj
    obtain ⟨o, ho, hok⟩ := hcell t ht j hj
    have h : oF t j = o := by simp only [oF, ho, Option.getD_some]
    rw [h]; exact ⟨ho, hok⟩
  exact ⟨oF, gP, xP, fun t j ht hj => (hoF t ht j hj).1, hrg, hrx,
    ⟨fun t ht j hj => (hoF t ht j hj).2⟩, fun z hz => hfr z (not_mem_W hz)⟩

/-- **The claim.** -/
theorem main : claim.Holds := by
  intro P hP d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  refine correct_of_safe (R d) (W d) (fun i m => Qp d init i.val m) (launch_valid hd)
    (fun i => safe_program hd hpre hP i) (fun i j hij => hdisj hd i j hij) (fun i => hRW hd i)
    (fun fin hloc hfr => hpost hpre hloc hfr)

end Claims.SigmoidGateMul
