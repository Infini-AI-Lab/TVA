import Claim
import TVA.Proof
import Proof.Defs
import Proof.Foot
import Proof.Walk
import Proof.Chain

/-!
# The proof of `dequant_group_fp8_bf16`

Program `r` of the grid `(rows)` reads row `r` of `q` and `s` and writes row `r` of `out`, so the
footprints of distinct programs are disjoint, and `correct_of_safe` composes the programs:

1. `Proof/Defs.lean`: the unrolled loop as copies of one body (`piece`, `chain`), and the model's
   body at every covered `HIDDEN` in those terms (`model_body`, by `rfl`);
2. `Proof/Foot.lean`: the footprints `R`, `W`, the per-element post-condition `ElemOK`, and their
   disjointness;
3. `Proof/Walk.lean`: one copy, walked line by line (`safe_piece`);
4. `Proof/Chain.lean`: the copies of a program by induction (`safe_chain`), and one program
   (`safe_program`);
5. `main` below: the launch is valid, the footprints are disjoint, and the rows give `Post`.
-/

namespace Claims.DequantGroupFp8

open TVA

/-- **The claim.** Each program is safe on its own row (`safe_program`); the rows' footprints are
disjoint, and together they give `Post`. -/
theorem main : claim.Holds := by
  intro P hP d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  have hsize : (launch d).size = d.rows := by simp [launch]
  have hrow : ∀ i : Fin (launch d).size, (i : Nat) < d.rows := fun i => hsize ▸ i.isLt
  obtain ⟨hvq, hvs, hvo⟩ := id hpre
  refine correct_of_safe (fun i => R d i) (fun i => W d i) (fun i m => Q d init i m) ?_
    (fun i => ?_) ?_ ?_ ?_
  · -- the launch is valid
    exact Launch.valid_grid1 hd.grid_x hd.blocks
  · -- program `i`
    refine safe_program hP hd hpre (hrow i) _ ?_
    simp only [Launch.ctx, launch, Launch.grid1]
    exact Nat.mod_eq_of_lt (hrow i)
  · -- no program writes what another reads or writes
    intro i j hij
    refine Disjoint.union_right (w_r_disjoint hd (hrow i) (hrow j))
      (d.out.elems_disjoint (cols_disjoint_rows fun h => hij (Fin.ext h)))
  · -- no program reads what it writes
    intro i
    exact (w_r_disjoint hd (hrow i) (hrow i)).symm
  · -- the programs' results give `Post`
    intro fin hloc hfr
    have hcell : ∀ r, r < d.rows → ∀ c, c < d.HIDDEN → ElemOK d init fin r c := by
      intro r hr c hc
      obtain ⟨m, hQ, hagree⟩ := hloc ⟨r, hsize ▸ hr⟩
      exact elemOK_congr (fun x hx => hagree x (Or.inr (d.out.span_sub_elems
        (show outIdx d r c ∈ cols d r 0 d.HIDDEN from ⟨c, Nat.zero_le _, hc, hc, rfl⟩) hx)))
        (hQ c hc)
    let qF : Nat → Nat → F8E4 := fun i0 i1 => (init.read .f8e4nv (d.q.ptr (qIdx d i0 i1)).addr).getD default
    let sF : Nat → Nat → F32 := fun i0 i1 => (init.read .f32 (d.s.ptr (sIdx d i0 i1)).addr).getD default
    let oF : Nat → Nat → BF16 := fun i0 i1 => (fin.read .bf16 (d.out.ptr (outIdx d i0 i1)).addr).getD default
    have hq : ∀ i0 i1, i0 < d.rows → i1 < d.HIDDEN →
        init.read .f8e4nv (d.q.ptr (qIdx d i0 i1)).addr = some (qF i0 i1) := by
      intro i0 i1 h0 h1
      obtain ⟨v, hv⟩ := d.q.read_some hvq (hd.q_fits i0 i1 h0 h1)
      simp only [qF, hv, Option.getD_some]
    have hs : ∀ i0 i1, i0 < d.rows → i1 < d.NGROUPS →
        init.read .f32 (d.s.ptr (sIdx d i0 i1)).addr = some (sF i0 i1) := by
      intro i0 i1 h0 h1
      obtain ⟨v, hv⟩ := d.s.read_some hvs (hd.s_fits i0 i1 h0 h1)
      simp only [sF, hv, Option.getD_some]
    have ho : ∀ i0 i1, i0 < d.rows → i1 < d.HIDDEN →
        fin.read .bf16 (d.out.ptr (outIdx d i0 i1)).addr = some (oF i0 i1) := by
      intro i0 i1 h0 h1
      obtain ⟨a, b, o, -, -, hro, -⟩ := hcell i0 h0 i1 h1
      simp only [oF, hro, Option.getD_some]
    refine ⟨qF, sF, oF, hq, hs, ho, ⟨fun r hr c hc hfin => ?_⟩,
      fun z hz => hfr z fun i hzi => hz (d.out.elems_mono (cols_sub (hrow i)).1 hzi)⟩
    obtain ⟨a, b, o, ha, hb, hro, hab⟩ := hcell r hr c hc
    have h1 : qF r c = a := Option.some.inj ((hq r c hr hc).symm.trans ha)
    have h2 : sF r (c / 128) = b := by
      obtain ⟨-, -, hNG⟩ := sizes hd
      exact Option.some.inj ((hs r (c / 128) hr (by omega)).symm.trans hb)
    have h3 : oF r c = o := Option.some.inj ((ho r c hr hc).symm.trans hro)
    rw [h1] at hfin
    rw [h1, h2, h3]
    exact hab hfin

end Claims.DequantGroupFp8
