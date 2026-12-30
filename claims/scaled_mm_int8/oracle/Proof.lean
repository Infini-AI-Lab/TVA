import Proof.Body
import Proof.Dots
import Proof.Loop
import Proof.Masks
import Proof.Zero

/-!
# `scaled_mm_int8`

Proof of `main : claim.Holds`, for the generated claim.

1. `Proof.Basic`, `Proof.Lane`, `Proof.Foot`: the facts of the generated conditions (`Inst.ok`) the
   proof uses (the tile, the grid, the storages), the values the inputs hold (`vA`, `vB`, `vSA`,
   `vSB`, `vBias`, read from the initial memory), `LaneQ` (the generated clause of `Ensures.out`
   at one element), and the footprints of program `p`: it reads its tiles of `A`, `B`, the scales
   and the bias (`Rfp`), writes its tile of `C` (`Wfp`), and leaves `LaneQ` in every element of
   that tile (`Qfp`).
2. `Proof.Dots`, `Proof.Zero`, `Proof.Masks`, `Proof.Loop`: the reduction loop. The `int32`
   accumulator never wraps (`Device.DotI8` applies), so after `t` trips it is the exact partial
   dot product; the invariant holds at trip `0` and each trip (`loop_safe`) keeps it.
3. `Proof.Value`, `Proof.Bridge`, `Proof.Tail`, `Proof.Body`: the epilogue, a `float32` chain
   (convert, two scale products, optional bias) and one rounding to the output dtype, stays within
   `tol` and `outTol` of the real value (bounded over `ℚ`, then read as the generated `ℝ`
   quantities); `safe_program` walks the whole body of one program, at each of the four
   signatures of the generated model.
4. Here, `main`, by `correct_of_safe`: each program is safe, a program's writes are disjoint from
   every other program's reads and writes, and the tiles cover `C`; the last step proves the
   generated `Post`, with the values the inputs hold and the values `C` holds.
-/

namespace Claims.ScaledMmInt8

open TVA

/-- **The claim.** Each program is safe on its own tile (`safe_program`); the tiles' footprints
are disjoint, and together they give `Post`. -/
theorem main : claim.Holds := by
  intro P hP d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  refine correct_of_safe (fun i => Rfp d i) (fun i => Wfp d i) (fun i m => Qfp d init i m)
    (launch_valid hd) (fun i => ?_) ?_ ?_ ?_
  · -- each program is safe
    exact safe_program P d hd init hpre hP.dotI8 (hP.dotTotal _) ((launch d).ctx i) i
      (Launch.ctx_grid1_pid0_fin i) (lt_of_lt_of_eq i.isLt (launch_size d))
  · -- no program writes another program's read or write footprint
    intro i j hij
    have hij' : (i : Nat) ≠ (j : Nat) := fun h => hij (Fin.ext h)
    simp only [Rfp, Wfp]
    refine Disjoint.union_right (Disjoint.union_right (Disjoint.union_right
      (Disjoint.union_right (Disjoint.union_right ?_ ?_) ?_) ?_) ?_) ?_
    · exact hd.c_a_disj.mono (d.c.elems_mono (cTile_sub d i)) (d.a.elems_mono (aTile_sub d j))
    · exact hd.c_b_disj.mono (d.c.elems_mono (cTile_sub d i)) (d.b.elems_mono (bTile_sub d j))
    · exact hd.c_sa_disj.mono (d.c.elems_mono (cTile_sub d i)) (d.sa.elems_mono (saTile_sub hd j))
    · exact hd.c_sb_disj.mono (d.c.elems_mono (cTile_sub d i)) (d.sb.elems_mono (sbTile_sub hd j))
    · by_cases hb : d.hasBias = true
      · exact (hd.c_bias_disj hb).mono (d.c.elems_mono (cTile_sub d i))
          (d.bias.elems_mono (biasTile_sub d j))
      · have hbt : biasTile d j = ∅ := by unfold biasTile; rw [ite_eq_right hb]
        have hbe : d.bias.elems (biasTile d j) = ∅ := by rw [hbt]; simp [Buf.elems]
        rw [hbe]
        simp
    · exact Buf.elems_disjoint d.c (cTile_disjoint hd hij')
  · -- no program reads what it writes
    intro i
    simp only [Rfp, Wfp]
    refine Disjoint.union_left (Disjoint.union_left (Disjoint.union_left
      (Disjoint.union_left ?_ ?_) ?_) ?_) ?_
    · exact (hd.c_a_disj.mono (d.c.elems_mono (cTile_sub d i)) (d.a.elems_mono (aTile_sub d i))).symm
    · exact (hd.c_b_disj.mono (d.c.elems_mono (cTile_sub d i)) (d.b.elems_mono (bTile_sub d i))).symm
    · exact (hd.c_sa_disj.mono (d.c.elems_mono (cTile_sub d i)) (d.sa.elems_mono (saTile_sub hd i))).symm
    · exact (hd.c_sb_disj.mono (d.c.elems_mono (cTile_sub d i)) (d.sb.elems_mono (sbTile_sub hd i))).symm
    · by_cases hb : d.hasBias = true
      · exact ((hd.c_bias_disj hb).mono (d.c.elems_mono (cTile_sub d i))
          (d.bias.elems_mono (biasTile_sub d i))).symm
      · have hbt : biasTile d i = ∅ := by unfold biasTile; rw [ite_eq_right hb]
        have hbe : d.bias.elems (biasTile d i) = ∅ := by rw [hbt]; simp [Buf.elems]
        rw [hbe]
        simp
  · -- the programs' results give `Post`
    intro fin hloc hfr
    -- every element `(i, j)` of `C` holds the value its program left, which is `LaneQ`
    have hcell : ∀ i j, i < d.M → j < d.N → ∃ c : d.od.Val,
        fin.read d.od (d.c.ptr (cIdx d i j)).addr = some c ∧
          LaneQ d (vA init d) (vB init d) (vSA init d) (vSB init d) (vBias init d) i j c := by
      intro i j hi hj
      obtain ⟨hp, hpm, hpn⟩ := cover hd hi hj
      obtain ⟨m, hQ, hagree⟩ := hloc ⟨i / d.BM * gridN d + j / d.BN, (launch_size d).symm ▸ hp⟩
      have hi' : i % d.BM < d.BM := Nat.mod_lt _ (BM_pos hd)
      have hj' : j % d.BN < d.BN := Nat.mod_lt _ (BN_pos hd)
      have hpmi : pm d (i / d.BM * gridN d + j / d.BN) * d.BM + i % d.BM = i := by
        rw [hpm, Nat.mul_comm]
        exact Nat.div_add_mod i d.BM
      have hpni : pn d (i / d.BM * gridN d + j / d.BN) * d.BN + j % d.BN = j := by
        rw [hpn, Nat.mul_comm]
        exact Nat.div_add_mod j d.BN
      obtain ⟨c, hread, hLane⟩ := hQ (i % d.BM) (j % d.BN) hi' hj'
        (by rw [hpmi]; exact hi) (by rw [hpni]; exact hj)
      rw [hpmi, hpni] at hread hLane
      refine ⟨c, ?_, hLane⟩
      refine (Mem.read_congr fun x hx => hagree x (Or.inr ?_)).trans hread
      exact ⟨_, ⟨i % d.BM, j % d.BN, hi', hj', by rw [hpmi]; exact hi,
        by rw [hpni]; exact hj, by rw [hpmi, hpni]; rfl⟩, hx⟩
    refine ⟨vA init d, vB init d, vSA init d, vSB init d,
      fun i j => (fin.read d.od (d.c.ptr (cIdx d i j)).addr).getD (DType.ofBits d.od 0),
      vBias init d, ?_, ?_, ?_, ?_, ?_, ?_, ⟨?_⟩, fun z hz => hfr z fun i hzi => hz ?_⟩
    · intro i0 i1 hi0 hi1
      exact read_vA hd hpre hi0 hi1
    · intro i0 i1 hi0 hi1
      exact read_vB hd hpre hi0 hi1
    · intro i0 hi0
      exact read_vSA' hd hpre hi0
    · intro i0 hi0
      exact read_vSB' hd hpre hi0
    · intro i0 i1 hi0 hi1
      obtain ⟨c, hc, -⟩ := hcell i0 i1 hi0 hi1
      simp only [hc, Option.getD_some]
    · intro hb i0 hi0
      exact read_vBias hd hpre hb hi0
    · intro i hi j hj
      obtain ⟨c, hc, hL⟩ := hcell i j hi hj
      simp only [hc, Option.getD_some]
      exact hL
    · exact d.c.elems_mono (cTile_sub d i) hzi

end Claims.ScaledMmInt8
