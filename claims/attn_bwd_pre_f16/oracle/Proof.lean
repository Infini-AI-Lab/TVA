import Claim
import TVA.Proof
import Proof.Basic
import Proof.Index
import Proof.Lanes
import Proof.Value
import Proof.Safe

/-!
# `attn_bwd_pre_f16`: the claim

The launch is valid (`launch_valid`), each program is safe with the read set `R` and the write set
`W` of its rows (`prog_safe`: lanes are pointers into `O`, `DO`, `Delta`, with no `int32` wrap; the
products and the sum are bounded by `row_value`), the programs' write sets are pairwise disjoint
(`writeSet_disjoint`), and every row below `Z · H · N_CTX` is written by some program
(`write_cover`). `correct_of_safe` then gives `Post`.
-/

namespace Claims.AttnBwdPre

open TVA


/-- The read footprint of program `i`, as `meets_independent` wants it. -/
def Rf (d : Inst) (init : Mem) (i : Fin (launch d).size) : Set Int := R d init i

/-- The write footprint of program `i`, as `meets_independent` wants it. -/
def Wf (d : Inst) (init : Mem) (i : Fin (launch d).size) : Set Int := W d init i

/-- What program `i` leaves, as `meets_independent` wants it. -/
def Qf (d : Inst) (init : Mem) (i : Fin (launch d).size) (m : Mem) : Prop := Q d init i m

/-- **The frame and the rows give `Post`.** If every program leaves the rows it writes as
`RowQ` says, and every byte no program writes is unchanged, then the launch's result satisfies
`Post`: the values are read back from the memories (`pick`), and each row's bound is `RowQ`'s, cast to `ℝ`. -/
theorem post_of_rows (d : Inst) (hd : d.ok) {init fin : Mem} (hpre : Pre d init)
    (hloc : ∀ i, ∃ m, Qf d init i m ∧ ∀ x ∈ Rf d init i ∪ Wf d init i, fin x = m x)
    (hfr : ∀ x, (∀ i, x ∉ Wf d init i) → fin x = init x) : Post d init fin := by
  obtain ⟨hOv, hDOv, -⟩ := hpre
  -- row `r` holds a value `c` in `fin` with `RowQ`'s property
  have hrow : ∀ r, r < d.Z * d.H * d.N_CTX → RowQ d init fin r := by
    intro r hr
    obtain ⟨i, l, hrow⟩ := write_cover d hd hr
    obtain ⟨m', hQ, hagree⟩ := hloc i
    obtain ⟨c, hc, hspec⟩ := hQ l
    refine ⟨c, ?_, fun vo vdo hvo hvdo => ?_⟩
    · rw [← hrow, ← hc]
      refine Mem.read_congr fun x hx => hagree x ?_
      exact Or.inr (Buf.span_sub_elems d.Delta (S := writeSet d i) (j := writeRow d i l)
        ⟨l, rfl⟩ hx)
    · rw [← hrow] at hvo hvdo
      exact hspec vo vdo hvo hvdo
  let pick16 := fun (m : Mem) (b : Buf .f16) (j : Nat) => (m.read .f16 (b.ptr j).addr).getD default
  let pick32 := fun (m : Mem) (b : Buf .f32) (j : Nat) => (m.read .f32 (b.ptr j).addr).getD default
  have hOr : ∀ i0 i1, i0 < d.Z * d.H * d.N_CTX → i1 < d.HEAD_DIM →
      init.read .f16 (d.O.ptr (OIdx d i0 i1)).addr = some (pick16 init d.O (OIdx d i0 i1)) := by
    intro i0 i1 h0 h1
    obtain ⟨v, hv⟩ := Buf.read_some d.O hOv (hd.O_fits i0 i1 h0 h1)
    simp only [pick16, hv, Option.getD_some]
  have hDOr : ∀ i0 i1, i0 < d.Z * d.H * d.N_CTX → i1 < d.HEAD_DIM →
      init.read .f16 (d.DO.ptr (DOIdx d i0 i1)).addr = some (pick16 init d.DO (DOIdx d i0 i1)) := by
    intro i0 i1 h0 h1
    obtain ⟨v, hv⟩ := Buf.read_some d.DO hDOv (hd.DO_fits i0 i1 h0 h1)
    simp only [pick16, hv, Option.getD_some]
  have hDr : ∀ i0, i0 < d.Z * d.H * d.N_CTX →
      fin.read .f32 (d.Delta.ptr (DeltaIdx d i0)).addr = some (pick32 fin d.Delta (DeltaIdx d i0)) := by
    intro i0 h0
    obtain ⟨c, hc, -⟩ := hrow i0 h0
    simp only [pick32, DeltaIdx, hc, Option.getD_some]
  refine ⟨fun i0 i1 => pick16 init d.O (OIdx d i0 i1), fun i0 i1 => pick16 init d.DO (DOIdx d i0 i1),
    fun i0 => pick32 fin d.Delta (DeltaIdx d i0), hOr, hDOr, hDr, ⟨?_⟩, ?_⟩
  · intro r hr hfin
    obtain ⟨c, hc, hspec⟩ := hrow r hr
    have hDr' := hDr r hr
    simp only [DeltaIdx] at hDr'
    have hcc : pick32 fin d.Delta (DeltaIdx d r) = c := by
      simp only [pick32, DeltaIdx, hc, Option.getD_some]
    have hfO : ∀ k, k < d.HEAD_DIM →
        init.read .f16 (d.O.ptr ↑(r * d.HEAD_DIM + k)).addr = some (pick16 init d.O (OIdx d r k)) ∧
          (pick16 init d.O (OIdx d r k)).isFinite = true := fun k hk =>
      ⟨hOr r k hr hk, (hfin k hk).1⟩
    have hfD : ∀ k, k < d.HEAD_DIM →
        init.read .f16 (d.DO.ptr ↑(r * d.HEAD_DIM + k)).addr = some (pick16 init d.DO (DOIdx d r k)) ∧
          (pick16 init d.DO (DOIdx d r k)).isFinite = true := fun k hk =>
      ⟨hDOr r k hr hk, (hfin k hk).2⟩
    obtain ⟨hcf, hbound⟩ := hspec (fun k => pick16 init d.O (OIdx d r k))
      (fun k => pick16 init d.DO (DOIdx d r k)) hfO hfD
    rw [hcc]
    refine ⟨hcf, fun k hk => hfin k hk, fun k hk => hfin k hk, ?_⟩
    have h1 : dotSum d (fun i0 i1 => pick16 init d.O (OIdx d i0 i1))
        (fun i0 i1 => pick16 init d.DO (DOIdx d i0 i1)) r =
        ((dotQ (fun k => pick16 init d.O (OIdx d r k)) (fun k => pick16 init d.DO (DOIdx d r k))
          d.HEAD_DIM : ℚ) : ℝ) := by
      simp only [dotSum, dotQ, FloatV.toReal_eq]; push_cast; rfl
    have h2 : dotAbs d (fun i0 i1 => pick16 init d.O (OIdx d i0 i1))
        (fun i0 i1 => pick16 init d.DO (DOIdx d i0 i1)) r =
        ((dotAbsQ (fun k => pick16 init d.O (OIdx d r k)) (fun k => pick16 init d.DO (DOIdx d r k))
          d.HEAD_DIM : ℚ) : ℝ) := by
      simp only [dotAbs, dotAbsQ, FloatV.toReal_eq]; push_cast; rfl
    rw [h1, FloatV.toReal_eq, ← Rat.cast_sub, ← Rat.cast_abs]
    have h3 : tol d (((dotAbsQ (fun k => pick16 init d.O (OIdx d r k))
        (fun k => pick16 init d.DO (DOIdx d r k)) d.HEAD_DIM : ℚ) : ℝ)) =
        ((tolQ (dotAbsQ (fun k => pick16 init d.O (OIdx d r k))
          (fun k => pick16 init d.DO (DOIdx d r k)) d.HEAD_DIM) : ℚ) : ℝ) := by
      simp only [tol, tolQ]; push_cast; rfl
    rw [h2, h3]
    exact_mod_cast hbound
  · intro z hz
    exact hfr z fun i hzi => hz (d.Delta.elems_mono (fun e he => outSet_sub d (writeSet_sub d hd i he)) hzi)

/-- **The claim.** The launch is valid, each program is safe (`prog_safe`), the footprints are
disjoint, and the programs' rows give `Post`. -/
theorem main : claim.Holds := by
  intro P hP d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  refine correct_of_safe (Rf d init) (Wf d init) (Qf d init) (launch_valid d hd)
    (fun i => prog_safe hd hpre ((launch d).env P) hP.sumDepth i) ?_ ?_ ?_
  · -- no program writes another's bytes
    intro i j hij
    simp only [R, W, Rf, Wf]
    refine Disjoint.union_right (Disjoint.union_right ?_ ?_) ?_
    · exact (hd.Delta_O).mono (d.Delta.elems_mono (writeSet_sub d hd i))
        (d.O.elems_mono (readSet_sub d hd j))
    · exact (hd.Delta_DO).mono (d.Delta.elems_mono (writeSet_sub d hd i))
        (d.DO.elems_mono (readSet_sub d hd j))
    · exact d.Delta.elems_disjoint (writeSet_disjoint d hd hij)
  · -- no program reads what it writes
    intro i
    simp only [R, W, Rf, Wf]
    refine Disjoint.union_left ?_ ?_
    · exact (hd.Delta_O.symm).mono (d.O.elems_mono (readSet_sub d hd i))
        (d.Delta.elems_mono (writeSet_sub d hd i))
    · exact (hd.Delta_DO.symm).mono (d.DO.elems_mono (readSet_sub d hd i))
        (d.Delta.elems_mono (writeSet_sub d hd i))
  · -- the programs' results give `Post`
    intro fin hloc hfr
    exact post_of_rows d hd hpre hloc hfr

end Claims.AttnBwdPre
