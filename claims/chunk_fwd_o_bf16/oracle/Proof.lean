import Proof.Consts
import TVA.Proof
import Proof.SafeProg
import Proof.Post

/-!
# The proof of `chunk_fwd_o_bf16`

Program `(pid0, pid1)` of the grid computes one `64 × BV` tile of one chunk's output and writes
only that tile of `o`; programs read only the inputs. So the proof is the independent-programs
route (`correct_of_safe`):

1. `Consts`, `Defs`, `Facts`: the values the launch reads (`Vv`: the initial memory and the
   tables `Pre` names; `V.q`, `V.h`, … the tensors' values in the generated claim's layout), the
   rational values of the dots' invariants, the generated quantities (`InRange`, `ref`, `tol`)
   at them, the footprints `Rs` (the elements of every input tensor) and `Wg` (the program's tile
   of `o`) and the post-condition `Qg`, and size facts from the generated `Inst.ok`.
2. `GeoOf`, `Foot`: the program's scalars (`geoOf`), the launch is valid, distinct programs write
   distinct elements of `o`, and none writes what any program reads.
3. `SafeProg` (written by a script, `gen_safeprog.py`): one program is safe. It walks the
   generated body of each of the 18 signatures statement by statement, with the helpers of `Peel`,
   `Walk`, `Prologue`, `ConvIdx` (the scalars, the table entries, the pointers and offsets), the
   loop over `K` (`Trip`, `LoopSafe`: the generated `gen_<sig>_L135`, one trip at a time, with
   `Loop`, `Dots`, `DotStep`, `Sums`, `Lanes`, `Load`), the gates (`Gate`, `GateDefs`, `GammaIdx`,
   `Num*`, `FloatLane`) and the epilogue (`Epi`, `EpiLane`, `NumEp`).
4. `Post`: the programs' results give the generated `Post` directly.
-/

namespace Claims.ChunkFwdO

open TVA

/-- **The claim.** -/
theorem main : claim.Holds := by
  intro P hP d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  have hpre0 := hpre
  obtain ⟨-, -, -, -, -, -, -, -, -, cu, ci, rcu, rci, hA⟩ := hpre
  let V : Vv d := ⟨init, cu, ci, hA, rcu, rci⟩
  refine correct_of_safe (fun _ => Rs d) (fun i => Wg d (geoOf V i))
    (fun i m => Qg V (geoOf V i) (geoOf V i).itg m) (launch_valid hd) (fun i => ?_)
    (fun i j hij => w_disjoint hd V (lt_size i) (lt_size j) (fun h => hij (Fin.ext h)))
    (fun i => rw_disjoint hd V (lt_size i)) ?_
  · exact safe_program hP hd (lt_size i) V hpre0
  · intro fin hloc hfr
    refine post_of_Q hd V hpre0 (fin := fin) (fun i hi => ?_)
      (fun x hx => hfr x fun i => hx i (lt_size i))
    obtain ⟨m, hm, hag⟩ := hloc ⟨i, by show i < grid0 d * (d.B * d.HV) * 1; omega⟩
    exact ⟨m, hm, hag⟩

end Claims.ChunkFwdO
