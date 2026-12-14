import Claim
import TVA.Proof
import Proof.Defs
import Proof.Foot

/-!
# The programs' footprints are disjoint

Every program writes its own row of `output` and its own element of `output_lse`, and reads the
four input buffers' elements of its own `(t, h)`. The claim's conditions are per element: distinct
view elements are distinct storage elements (`output_inj`, `output_lse_inj`) and the elements of an
output are disjoint from those of every other tensor, so the footprints sit in those element sets.
-/

namespace Claims.MergeAttnStates

open TVA

/-! ## The footprints lie in the claim's element sets -/

/-- `Rin` lies in the two inputs' elements. -/
private theorem Rin_sub {d : Inst} {t h : Nat} (ht : t < d.T) (hh : h < d.H) :
    Rin d t h ⊆ d.prefix_output.elems (prefix_outputElems d) ∪
      d.suffix_output.elems (suffix_outputElems d) := by
  unfold Rin
  refine Set.union_subset ?_ ?_
  · by_cases hp : t < d.ptwc
    · rw [ite_eq_left hp]
      exact (row_p_sub d hp hh).trans Set.subset_union_left
    · rw [ite_eq_right hp]
      exact Set.empty_subset _
  · exact (row_s_sub d ht hh).trans Set.subset_union_right

/-- `Rlse` lies in the two lse inputs' elements. -/
private theorem Rlse_sub {d : Inst} {t h : Nat} (ht : t < d.T) (hh : h < d.H) :
    Rlse d t h ⊆ d.prefix_lse.elems (prefix_lseElems d) ∪ d.suffix_lse.elems (suffix_lseElems d) := by
  unfold Rlse
  refine Set.union_subset ?_ ?_
  · by_cases hp : t < d.ptwc
    · rw [ite_eq_left hp]
      exact (span_pl_sub d hp hh).trans Set.subset_union_left
    · rw [ite_eq_right hp]
      exact Set.empty_subset _
  · exact (span_sl_sub d ht hh).trans Set.subset_union_right

/-- `Rout` lies in `output`'s elements. -/
private theorem Rout_sub {d : Inst} {t h : Nat} (ht : t < d.T) (hh : h < d.H) :
    Rout d t h ⊆ d.output.elems (outputElems d) := row_o_sub d ht hh

/-- `RlseOut` lies in `output_lse`'s elements (when passed). -/
private theorem RlseOut_sub {d : Inst} (ho : d.outLse = true) {t h : Nat}
    (ht : t < d.T) (hh : h < d.H) : RlseOut d t h ⊆ d.output_lse.elems (output_lseElems d) := by
  unfold RlseOut
  rw [ite_eq_left ho]
  exact span_ol_sub d ht hh

/-! ## Disjointness of the tensors, in the unions the footprints need -/

private theorem out_pfxsfx {d : Inst} (hd : d.ok) :
    Disjoint (d.output.elems (outputElems d))
      (d.prefix_output.elems (prefix_outputElems d) ∪ d.suffix_output.elems (suffix_outputElems d)) :=
  Disjoint.union_right hd.output_prefix_output_disj hd.output_suffix_output_disj

private theorem out_plseslse {d : Inst} (hd : d.ok) :
    Disjoint (d.output.elems (outputElems d))
      (d.prefix_lse.elems (prefix_lseElems d) ∪ d.suffix_lse.elems (suffix_lseElems d)) :=
  Disjoint.union_right hd.output_prefix_lse_disj hd.output_suffix_lse_disj

private theorem olse_pfxsfx {d : Inst} (hd : d.ok) (ho : d.outLse = true) :
    Disjoint (d.output_lse.elems (output_lseElems d))
      (d.prefix_output.elems (prefix_outputElems d) ∪ d.suffix_output.elems (suffix_outputElems d)) :=
  Disjoint.union_right (hd.output_lse_prefix_output_disj ho) (hd.output_lse_suffix_output_disj ho)

private theorem olse_plseslse {d : Inst} (hd : d.ok) (ho : d.outLse = true) :
    Disjoint (d.output_lse.elems (output_lseElems d))
      (d.prefix_lse.elems (prefix_lseElems d) ∪ d.suffix_lse.elems (suffix_lseElems d)) :=
  Disjoint.union_right (hd.output_lse_prefix_lse_disj ho) (hd.output_lse_suffix_lse_disj ho)

/-! ## Distinct programs write distinct elements -/

/-- Two different `(t, h)` write `output` rows that do not overlap: distinct elements of the tensor
are distinct elements of the storage. -/
private theorem Rout_disj {d : Inst} (hd : d.ok) {t h t' h' : Nat}
    (ht : t < d.T) (hh : h < d.H) (ht' : t' < d.T) (hh' : h' < d.H)
    (hne : (t, h) ≠ (t', h')) :
    Disjoint (Rout d t h) (Rout d t' h') := by
  unfold Rout
  refine Buf.elems_disjoint d.output ?_
  rw [Set.disjoint_left]
  intro e he he'
  obtain ⟨h1, h2⟩ := he
  obtain ⟨h1', h2'⟩ := he'
  obtain ⟨e1, e2, e3⟩ := hd.output_inj t h (e - oIdx d t h 0) t' h' (e - oIdx d t' h' 0)
    ht hh (by omega) ht' hh' (by omega) (by simp only [outputIdx, oIdx] at h1 h1' ⊢; omega)
  exact hne (by rw [e1, e2])

/-- Two different `(t, h)` write different `output_lse` elements. -/
private theorem RlseOut_disj {d : Inst} (hd : d.ok) {t h t' h' : Nat}
    (ht : t < d.T) (hh : h < d.H) (ht' : t' < d.T) (hh' : h' < d.H)
    (hne : (t, h) ≠ (t', h')) :
    Disjoint (RlseOut d t h) (RlseOut d t' h') := by
  by_cases ho : d.outLse
  · unfold RlseOut
    rw [ite_eq_left ho, ite_eq_left ho]
    have hinj : olIdx d t h ≠ olIdx d t' h' := by
      intro he
      obtain ⟨e1, e2⟩ := hd.output_lse_inj ho h t h' t' hh ht hh' ht' he
      exact hne (by rw [e1, e2])
    refine Buf.span_disjoint d.output_lse ?_
    intro hcast
    exact hinj (by exact_mod_cast hcast)
  · simp [RlseOut, ho]

/-! ## The two theorems -/

/-- No program writes a byte another program reads or writes. -/
theorem disj_write {d : Inst} (hd : d.ok) (init : Mem) :
    ∀ i j : Fin (launch d).size, i ≠ j →
      Disjoint (Wq d init i) (Rq d init j ∪ Wq d init j) := by
  intro i j hij
  have hti := pidT_lt d i
  have hhi := pidH_lt d i
  have htj := pidT_lt d j
  have hhj := pidH_lt d j
  have hth : (pidT d i, pidH d i) ≠ (pidT d j, pidH d j) := by
    intro he
    exact hij (pid_pair (congrArg Prod.fst he) (congrArg Prod.snd he))
  have hAC : Disjoint (Rout d (pidT d i) (pidH d i)) (Rlse d (pidT d j) (pidH d j)) :=
    (out_plseslse hd).mono (Rout_sub hti hhi) (Rlse_sub htj hhj)
  have hAD : Disjoint (Rout d (pidT d i) (pidH d i)) (Rin d (pidT d j) (pidH d j)) :=
    (out_pfxsfx hd).mono (Rout_sub hti hhi) (Rin_sub htj hhj)
  have hAE : Disjoint (Rout d (pidT d i) (pidH d i)) (Rout d (pidT d j) (pidH d j)) :=
    Rout_disj hd hti hhi htj hhj hth
  have hBC : Disjoint (RlseOut d (pidT d i) (pidH d i)) (Rlse d (pidT d j) (pidH d j)) := by
    by_cases ho : d.outLse
    · exact (olse_plseslse hd ho).mono (RlseOut_sub ho hti hhi) (Rlse_sub htj hhj)
    · simp [RlseOut, ho]
  have hBD : Disjoint (RlseOut d (pidT d i) (pidH d i)) (Rin d (pidT d j) (pidH d j)) := by
    by_cases ho : d.outLse
    · exact (olse_pfxsfx hd ho).mono (RlseOut_sub ho hti hhi) (Rin_sub htj hhj)
    · simp [RlseOut, ho]
  have hBE : Disjoint (RlseOut d (pidT d i) (pidH d i)) (Rout d (pidT d j) (pidH d j)) := by
    by_cases ho : d.outLse
    · exact (hd.output_output_lse_disj ho).symm.mono (RlseOut_sub ho hti hhi) (Rout_sub htj hhj)
    · simp [RlseOut, ho]
  have hBF : Disjoint (RlseOut d (pidT d i) (pidH d i)) (RlseOut d (pidT d j) (pidH d j)) :=
    RlseOut_disj hd hti hhi htj hhj hth
  have hAF : Disjoint (Rout d (pidT d i) (pidH d i)) (RlseOut d (pidT d j) (pidH d j)) := by
    by_cases ho : d.outLse
    · exact (hd.output_output_lse_disj ho).mono (Rout_sub hti hhi) (RlseOut_sub ho htj hhj)
    · simp [RlseOut, ho]
  unfold Wq Rq Wf Rf
  exact Disjoint.union_left
    (Disjoint.union_right (Disjoint.union_right hAC hAD) (Disjoint.union_right hAE hAF))
    (Disjoint.union_right (Disjoint.union_right hBC hBD) (Disjoint.union_right hBE hBF))

/-- No program reads a byte it writes. -/
theorem disj_read_write {d : Inst} (hd : d.ok) (init : Mem) :
    ∀ i : Fin (launch d).size, Disjoint (Rq d init i) (Wq d init i) := by
  intro i
  have hti := pidT_lt d i
  have hhi := pidH_lt d i
  have hCE : Disjoint (Rlse d (pidT d i) (pidH d i)) (Rout d (pidT d i) (pidH d i)) :=
    (out_plseslse hd).symm.mono (Rlse_sub hti hhi) (Rout_sub hti hhi)
  have hDE : Disjoint (Rin d (pidT d i) (pidH d i)) (Rout d (pidT d i) (pidH d i)) :=
    (out_pfxsfx hd).symm.mono (Rin_sub hti hhi) (Rout_sub hti hhi)
  have hCF : Disjoint (Rlse d (pidT d i) (pidH d i)) (RlseOut d (pidT d i) (pidH d i)) := by
    by_cases ho : d.outLse
    · exact (olse_plseslse hd ho).symm.mono (Rlse_sub hti hhi) (RlseOut_sub ho hti hhi)
    · simp [RlseOut, ho]
  have hDF : Disjoint (Rin d (pidT d i) (pidH d i)) (RlseOut d (pidT d i) (pidH d i)) := by
    by_cases ho : d.outLse
    · exact (olse_pfxsfx hd ho).symm.mono (Rin_sub hti hhi) (RlseOut_sub ho hti hhi)
    · simp [RlseOut, ho]
  unfold Rq Wq Rf Wf
  exact Disjoint.union_left
    (Disjoint.union_right hCE hCF)
    (Disjoint.union_right hDE hDF)

end Claims.MergeAttnStates
