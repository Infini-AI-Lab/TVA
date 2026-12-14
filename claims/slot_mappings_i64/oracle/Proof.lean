import Proof.Basic
import Proof.Loop
import Proof.Store
import Proof.Pad
import Proof.Lane
import Proof.TripNoCP
import Proof.TripCP
import Proof.Req
import Proof.Program
import Proof.Post

/-!
# `slot_mappings_i64`: `_compute_slot_mappings_kernel`

Program `i` of the grid is `(g, b) = (i % G, i / G)`. The proof walks the translated kernel:

1. `Proof.Pad`: the padding program `(g, R)` stores `-1` over `[qsl R, N)` (`safe_trip_pad`);
2. `Proof.TripNoCP`, `Proof.TripCP`: one trip of a request's loop stores each token's slot, for
   `CP_SIZE = 1` and `CP_SIZE ≠ 1` (the lanes' local positions, the block numbers read);
3. `Proof.Loop`: the loop over trips (`safe_tokLoop`); `Proof.Program` walks each program;
4. `main`: by `correct_of_safe`, every program reading only elements of the inputs' tensors
   (`Rall`), the write footprints of distinct programs disjoint (`Proof.Post`), and the programs'
   stores giving `Post`.
-/

namespace Claims.SlotMappings

open TVA Classical

/-- **The claim.** -/
theorem main : claim.Holds := by
  intro P _ d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  have hRD := Rall_disjoint hd
  refine correct_of_safe (fun _ => Rall d)
    (fun i => Wp d init ((i : Nat) % d.G) ((i : Nat) / d.G))
    (fun i m => Qp d init ((i : Nat) % d.G) ((i : Nat) / d.G) m) (launch_valid hd)
    (fun i => safe_program hd hpre _ i) ?_ ?_ ?_
  · intro i j hij
    obtain ⟨hgi, hbi⟩ := prog_lt hd i
    obtain ⟨hgj, hbj⟩ := prog_lt hd j
    refine Disjoint.union_right ?_ ?_
    · exact Set.disjoint_of_subset_left (Wp_sub_outT hpre hgi (by omega)) hRD
    · refine Wp_disjoint hd hpre (by omega) (by omega) ?_
      by_contra h
      push Not at h
      apply hij
      apply Fin.ext
      rw [← Nat.mod_add_div (i : Nat) d.G, ← Nat.mod_add_div (j : Nat) d.G, h.1, h.2]
  · intro i
    obtain ⟨hgi, hbi⟩ := prog_lt hd i
    exact (Set.disjoint_of_subset_left (Wp_sub_outT hpre hgi (by omega)) hRD).symm
  · intro fin hloc hfr
    exact post_of hd hpre fin hloc hfr

end Claims.SlotMappings
