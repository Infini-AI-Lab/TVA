import Claim
import TVA.Proof
import Proof.Consts
import Proof.Lane
import Proof.Row
import Proof.Defs
import Proof.Walk

/-!
# `softmax_combine_f32`: the proof

The route is `correct_of_safe`, one program (one row) at a time.

1. `Proof.Defs`: program `r` reads row `r` of `partial_max` and `partial_sum` (`Rf`), writes
   element `r` of `row_max` and `row_sum` (`Wf`), and leaves what `Post` asks for (`Qf`).
2. The numerics: `Proof.Lane` (one lane `s · tl.exp(m − M)`: the subtraction, `Device.ExpF32` at
   `X = |m − M|`, the product; a `−∞` lane gives `s · (+0)`), `Proof.Row` (the `tl.max` of the
   lanes is a partial maximum and no partial maximum is larger; the `tl.sum` along a tree of depth
   at most `9` is within the claim's tolerance).
3. `Proof.Walk`: each program is `Safe`, one `tl.*` operation at a time (the `int32` offset
   `row · n` does not wrap).
4. `main`: the launch is valid, the footprints are disjoint, and the programs' results give
   `Post`.
-/

namespace Claims.SoftmaxCombine

open TVA

/-- A program's write footprint lies among the outputs' elements. -/
theorem Wf_sub {d : Inst} {r : Nat} (hr : r < d.R) :
    Wf d r ⊆ d.row_max.elems (row_maxElems d) ∪ d.row_sum.elems (row_sumElems d) :=
  Set.union_subset_union (d.row_max.elems_mono (single_sub_max hr))
    (d.row_sum.elems_mono (single_sub_sum hr))

/-- A program's writes meet no program's reads. -/
theorem disj_WR {d : Inst} (hd : d.ok) {r q : Nat} (hr : r < d.R) (hq : q < d.R) :
    Disjoint (Wf d r) (Rf d q) := by
  have a1 := d.row_max.elems_mono (single_sub_max hr)
  have a2 := d.row_sum.elems_mono (single_sub_sum hr)
  have b1 := d.partial_max.elems_mono (rowSet_sub_pm hq)
  have b2 := d.partial_sum.elems_mono (rowSet_sub_ps hq)
  refine Disjoint.union_left (Disjoint.union_right ?_ ?_) (Disjoint.union_right ?_ ?_)
  · exact hd.row_max_partial_max_disj.mono a1 b1
  · exact hd.row_max_partial_sum_disj.mono a1 b2
  · exact hd.row_sum_partial_max_disj.mono a2 b1
  · exact hd.row_sum_partial_sum_disj.mono a2 b2

/-- **The claim.** -/
theorem main : claim.Holds := by
  intro P hP (d : Inst) hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  have hsz : ∀ p : Fin (launch d).size, (p : Nat) < d.R := fun p => lt_of_lt_of_eq p.isLt (launch_size d)
  refine correct_of_safe (fun p => Rf d p) (fun p => Wf d p) (fun p m => Qf d init p m)
    (launch_valid hd) (fun p => safe_program hP hd hpre p) ?_ ?_ ?_
  · -- distinct programs: disjoint writes, and no write meets another's reads
    intro p q hpq
    have hp := hsz p
    have hq := hsz q
    have hne : (p : Nat) ≠ (q : Nat) := fun h => hpq (Fin.ext h)
    have hs : Disjoint ({(p : Nat)} : Set Nat) {(q : Nat)} := Set.disjoint_singleton.mpr hne
    refine Disjoint.union_right (disj_WR hd hp hq) ?_
    have a1 := d.row_max.elems_mono (single_sub_max hp)
    have a2 := d.row_sum.elems_mono (single_sub_sum hp)
    have b1 := d.row_max.elems_mono (single_sub_max hq)
    have b2 := d.row_sum.elems_mono (single_sub_sum hq)
    refine Disjoint.union_left (Disjoint.union_right ?_ ?_) (Disjoint.union_right ?_ ?_)
    · exact d.row_max.elems_disjoint hs
    · exact hd.row_max_row_sum_disj.mono a1 b2
    · exact hd.row_max_row_sum_disj.symm.mono a2 b1
    · exact d.row_sum.elems_disjoint hs
  · intro p
    exact (disj_WR hd (hsz p) (hsz p)).symm
  · intro fin hloc hfr
    let pick := fun (m : Mem) (b : Buf .f32) (k : Nat) => (m.read .f32 (b.ptr k).addr).getD default
    have hq : ∀ r, r < d.R → ∃ cm cs : F32,
        fin.read .f32 (d.row_max.ptr (r : Int)).addr = some cm ∧
        fin.read .f32 (d.row_sum.ptr (r : Int)).addr = some cs ∧
        (MaxOk d (pmOf d init) r →
          (∃ j, j < d.num_splits ∧ FloatV.NaNEq cm (pmOf d init r j)) ∧
          ∀ j, j < d.num_splits → FloatV.le (pmOf d init r j) cm = true) ∧
        (SumOk d (pmOf d init) (psOf d init) r →
          cs.isFinite = true ∧
          |cs.toReal - ref d (pmOf d init) (psOf d init) r| ≤
            tolW d * wt d (pmOf d init) (psOf d init) r +
              tolS d * sabs d (pmOf d init) (psOf d init) r + tol0 d) := by
      intro r hr
      obtain ⟨m, hQ, hag⟩ := hloc ⟨r, by rw [launch_size]; exact hr⟩
      obtain ⟨cm, cs, h1, h2, h3, h4⟩ := hQ
      refine ⟨cm, cs, ?_, ?_, h3, h4⟩
      · rw [← h1]
        exact Mem.read_congr fun x hx =>
          hag x (Or.inr (Or.inl (d.row_max.span_sub_elems (Set.mem_singleton r) hx)))
      · rw [← h2]
        exact Mem.read_congr fun x hx =>
          hag x (Or.inr (Or.inr (d.row_sum.span_sub_elems (Set.mem_singleton r) hx)))
    have hpmr : ∀ i0 i1, i0 < d.R → i1 < d.num_splits →
        init.read .f32 (d.partial_max.ptr (partial_maxIdx d i0 i1)).addr = some (pmOf d init i0 i1) := by
      intro i0 i1 h0 h1
      obtain ⟨v, hv⟩ := Buf.read_some d.partial_max hpre.1 (hd.partial_max_fits i0 i1 h0 h1)
      simp only [pmOf]; rw [hv]; rfl
    have hpsr : ∀ i0 i1, i0 < d.R → i1 < d.num_splits →
        init.read .f32 (d.partial_sum.ptr (partial_sumIdx d i0 i1)).addr = some (psOf d init i0 i1) := by
      intro i0 i1 h0 h1
      obtain ⟨v, hv⟩ := Buf.read_some d.partial_sum hpre.2.1 (hd.partial_sum_fits i0 i1 h0 h1)
      simp only [psOf]; rw [hv]; rfl
    refine ⟨pmOf d init, psOf d init, fun r => pick fin d.row_max r, fun r => pick fin d.row_sum r,
      hpmr, hpsr, ?_, ?_, ⟨?_, ?_⟩, fun z hz => hfr z fun p hzp => hz (Wf_sub (hsz p) hzp)⟩
    · intro r hr
      obtain ⟨cm, cs, h1, -⟩ := hq r hr
      simp only [pick, row_maxIdx, h1, Option.getD_some]
    · intro r hr
      obtain ⟨cm, cs, -, h2, -⟩ := hq r hr
      simp only [pick, row_sumIdx, h2, Option.getD_some]
    · intro r hr hok
      obtain ⟨cm, cs, h1, -, h3, -⟩ := hq r hr
      have e : pick fin d.row_max r = cm := by simp only [pick, h1, Option.getD_some]
      rw [e]
      exact h3 hok
    · intro r hr hok
      obtain ⟨cm, cs, -, h2, -, h4⟩ := hq r hr
      have e : pick fin d.row_sum r = cs := by simp only [pick, h2, Option.getD_some]
      rw [e]
      obtain ⟨hcf, hb⟩ := h4 hok
      have hall := hok.2
      have hmxok : mx_ok d (pmOf d init) r := fun j _ hj => hj
      refine ⟨hcf, hcf, fun j hj hf => ⟨(hall j hj).2.1, hf, hmxok⟩,
        fun j hj hf => ⟨(hall j hj).2.1, hf, hmxok, hmxok, hf⟩, fun j hj _ => (hall j hj).2.1, hb⟩

end Claims.SoftmaxCombine
