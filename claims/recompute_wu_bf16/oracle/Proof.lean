import TVA.Proof
import Proof.Valid
import Proof.Post

/-!
# The proof of `recompute_wu_bf16`

Program `(it, b·HV + h)` of the grid owns the tile of `u` and of `w` of the chunk `it` of one
sequence and the value head `h`. It only reads the inputs, so the proof is the
independent-programs route (`correct_of_safe`). It is stated against the generated claim:
`Inst.ok`, `Pre` and `Post` as `tva-spec lean` writes them, and the generated `uRef`, `tolU`,
`wRef`, `tolW` evaluated on the values the initial memory holds.

1. `Reads`: the value readers and the value functions of the initial memory (`kF`, `vF`,
   `betaF`, `cuF`, ...), and the facts `Inst.ok` and `Pre` give (lengths, values, the packed
   batch's tables).
2. `Num`, `Lane`: the rounding chains. `kb = k·beta·2^g` rounded three times is within
   `(2^-7 + 2^-10)·|k beta|·2^g + 2^-125 (|k beta| + 1)` of the exact value; `vb = v·beta` is
   finite and small.
3. `Cell`, `Spec`, `Steps`, `UBound`: an element of the `bfloat16` dot (`Device.DotBF16`) rounded
   to `bfloat16` meets the generated `tolU` (`u_lane_bound`) and `tolW` (`w_lane_bound`) against
   the generated reference, from the lanes of the operands.
4. `Defs`, `Geo`, `Fit`: the programs (chunk, sequence, head), their footprints (the elements of
   the tensors' views), and the `int64` arithmetic of the offsets.
5. `Lanes`, `Loads`, `VecLoads`, `TileLoads`, `Pre`, `UTrip`, `WTrip`, `Stable`, `Loops`, `Tail`,
   `Body`, `Body32`, `Body16`, `Safe`: the generated dispatcher is walked directly (once for each
   dtype of `beta`, for a packed and for a padded batch): the head, the loads, one trip of each
   loop (the generated `gen_<signature>_L109`, `_L123`) and the loops themselves.
6. `Foot`, `Ok`, `Post`, `Valid`: different programs write different tokens; the programs'
   results give the generated `Post` (values read back from the final memory, the finiteness
   conditions `uRef_ok`, ..., the frame); the launch is valid.
-/

namespace Claims.RecomputeWU

open TVA

/-- **The claim.** Each program is safe on its own tile (`safe_program`); different programs write
disjoint bytes and none writes an input; the programs' results give `Post` (`post_of_Q`). -/
theorem main : claim.Holds := by
  intro P hP d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  refine correct_of_safe (fun i => Rall d) (fun i => Wf d init i) (fun i m => Qf d init i m)
    (launch_valid hd) (fun i => ?_) (fun i j hij => ?_) (fun i => ?_) (fun fin hloc hfr => ?_)
  · exact safe_program hP hd hpre i
  · exact Set.disjoint_union_right.mpr ⟨Wf_disjoint_R hd hpre i, Wf_disjoint hd hpre hij⟩
  · exact (Wf_disjoint_R hd hpre i).symm
  · exact post_of_Q hd hpre hloc hfr

end Claims.RecomputeWU
