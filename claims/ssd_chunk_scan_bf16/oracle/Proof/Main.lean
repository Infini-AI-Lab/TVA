import Proof.SafeProg
import Proof.Bridge
import Proof.Translated

/-!
# The launch

The launch is valid, each program is safe (`SafeProg`: one theorem per signature of the generated
body), the tiles are disjoint and no program reads `out`'s elements; the programs' results give
the generated `Post` (`Bridge`).
-/

namespace Claims.SsdChunkScan.Pf

open TVA

/-- The launch is valid: the grid is within CUDA's limits and the block shapes are powers of two. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid :=
  ⟨hd.grid_x.trans_le' (by exact le_rfl), hd.grid_y, hd.grid_z, hd.grid_size, rfl, rfl, rfl, hd.blocks⟩

/-- One program of the launch is safe on its tile: dispatch on the signature. -/
theorem tile_safe {E : Env} {d : Inst} {init : Mem} (hd : d.ok) (hpre : Pre d init) (dev : Dev E)
    {i k pm pn h : Nat} (hi : i < gx d * d.nmeta * d.nheads)
    (hkd : kOf d i = k) (hpmd : pmOf d i = pm) (hpnd : pnOf d i = pn) (hhd : hOf d i = h) :
    Safe E (R d) (Wt d k pm pn h) (fun _ m => Qt d init k pm pn h m) init
      ((model d).body ((launch d).ctx i)) := by
  rcases bsd_cases hd with hb | hb | hb | hb <;> by_cases hN : d.hasInit = true
  · exact safe_some_16 hd hpre dev hN hb hi hkd hpmd hpnd hhd
  · exact safe_none_16 hd hpre dev (by simpa using hN) hb hi hkd hpmd hpnd hhd
  · exact safe_some_32 hd hpre dev hN hb hi hkd hpmd hpnd hhd
  · exact safe_none_32 hd hpre dev (by simpa using hN) hb hi hkd hpmd hpnd hhd
  · exact safe_some_64 hd hpre dev hN hb hi hkd hpmd hpnd hhd
  · exact safe_none_64 hd hpre dev (by simpa using hN) hb hi hkd hpmd hpnd hhd
  · exact safe_some_128 hd hpre dev hN hb hi hkd hpmd hpnd hhd
  · exact safe_none_128 hd hpre dev (by simpa using hN) hb hi hkd hpmd hpnd hhd

end Claims.SsdChunkScan.Pf

namespace Claims.SsdChunkScan

open TVA Pf

/-- **The claim.** Each program is safe on its own tile; the tiles are disjoint and no program reads
`out`'s elements; the programs' results give `Post`. -/
theorem main : claim.Holds := by
  intro P hP d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  have dev : Dev ((launch d).env P) :=
    ⟨hP.mathTotal _ _, hP.dotTotal _, hP.expF32, hP.dotBF16, rfl⟩
  refine correct_of_safe (fun _ => R d) (fun i => W d i) (fun i m => Q d init i m)
    (launch_valid hd) (fun i => ?_) ?_ ?_ ?_
  · have hi : (i : Nat) < gx d * d.nmeta * d.nheads := i.isLt
    exact tile_safe hd hpre dev hi rfl rfl rfl rfl
  · intro i j hij
    have hi : (i : Nat) < gx d * d.nmeta * d.nheads := i.isLt
    have hj : (j : Nat) < gx d * d.nmeta * d.nheads := j.isLt
    refine Disjoint.union_right ?_ (W_disjoint hd hi hj (fun h' => hij (Fin.ext h')))
    exact disjoint_compl_right.mono_left (W_sub hd hi)
  · intro i
    exact (disjoint_compl_left.mono_right (W_sub hd i.isLt))
  · intro fin hloc hfr
    refine post_of_tiles hd hpre (fun t h p ht hh hp => ?_) (fun z hz => hfr z fun i hzi => hz ?_)
    · obtain ⟨k, pm, pn, ii, jj, hk, hpm, hpn, hii, hjj, hri, hcj, htk, hpk⟩ := owner hd p ht hp
      have hi := progOf_lt hd hk hh hpm hpn
      obtain ⟨m, hQ, hagree⟩ := hloc ⟨progOf d k pm pn h, hi⟩
      have hkk := kOf_progOf hd hk hpm hpn (h := h)
      have hpp := pmOf_progOf hd hpm hpn (k := k) (h := h)
      have hnn := pnOf_progOf hd hpm hpn (k := k) (h := h)
      have hhh := hOf_progOf hd hk hpm hpn (h := h)
      unfold Q at hQ
      rw [hkk, hpp, hnn, hhh] at hQ
      obtain ⟨v, hv, hvals⟩ := hQ ii jj hii hjj hri hcj
      rw [htk, hpk] at hv hvals
      refine ⟨v, ?_, hvals⟩
      unfold rdB at hv ⊢
      rw [Mem.read_congr (fun x hx => hagree x (Or.inr ?_))]
      · exact hv
      · have hmem : outIdx d t h p ∈ {x | Tile2.ElemAt (lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim)
            (d.nheads * d.headdim) 1 (fun ii : Fin BM => rowOf d k pm ii) (fun jj : Fin BN => colOf pn jj)
            (lend d k) d.headdim x} := by
          refine ⟨⟨ii, hii⟩, ⟨jj, hjj⟩, hri, hcj, ?_⟩
          rw [← htk, ← hpk]; unfold outIdx tokOf; simp only; ring
        have hW : W d (progOf d k pm pn h) = d.out.elems {x | Tile2.ElemAt
            (lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim) (d.nheads * d.headdim) 1
            (fun ii : Fin BM => rowOf d k pm ii) (fun jj : Fin BN => colOf pn jj) (lend d k) d.headdim x} := by
          unfold W Wt Buf.tileAt; rw [hkk, hpp, hnn, hhh]
        rw [hW]
        exact d.out.span_sub_elems hmem hx
    · have hi : (i : Nat) < gx d * d.nmeta * d.nheads := i.isLt
      exact W_sub hd hi hzi

end Claims.SsdChunkScan
