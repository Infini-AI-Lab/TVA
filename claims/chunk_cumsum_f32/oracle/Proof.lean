import Claim
import TVA.Proof
import Proof.Basic
import Proof.Facts
import Proof.Geo
import Proof.GeoBound
import Proof.GeoCover
import Proof.GeoDisj
import Proof.GeoSum
import Proof.LaneArith
import Proof.Post
import Proof.Safe
import Proof.Util

/-!
# The proof of `chunk_cumsum_f32`

Program `i` of the grid is the (chunk, batch row, head) triple `(chkOf, nOf, headOf)`; its lane `l`
reads and writes element `elem i l` of `s` and `o`, when `en i l` (the lane is inside the
sequence). Its footprints are `R i` (those elements of `s`, plus its entries of the two tables) and
`W i` (those elements of `o`). `correct_of_safe` composes the programs; `cuf` and `cif` are the
table values the precondition names (`cu_seqlens[i]`, `chunk_indices[r, c]`):

1. `Facts`, `Geo`, `GeoBound`, `LaneArith`: the generated conditions turned into facts, the
   geometry (`elem`, `en`, `pos`, the sequence bounds from `Assumes`) and the `int64` arithmetic of
   the body's scalars;
2. `Safe.safe_program`: one program, walked line by line with the rules of `TVA.Proof.Rules`; its
   scan is bounded by `Tail.tail_safe` (`GeoSum`, `NumScan`, `NumArith`: the float error of the
   `tl.cumsum` tree against the generated `tol`);
3. `GeoDisj`: distinct programs write disjoint elements of `o`, and nobody reads what it writes
   (the generated `o_s_disj`, `o_cu_seqlens_disj`, `o_chunk_indices_disj`);
4. `GeoCover`, `Post`: every position of every sequence and every head is some program's lane, so
   the programs' results give the generated `Post`.
-/

namespace Claims.ChunkCumsum

open TVA

/-- **The claim**: each program is safe (`safe_program`), footprints are disjoint (`GeoDisj`), and
`main_post` turns the programs' results into the generated `Post`. -/
theorem main : claim.Holds := by
  intro P _ d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  obtain ⟨hvs, hvo, -, -, cuf, cif, hcu, hci, hA⟩ := hpre
  have hsH : ∀ i0 i1, i0 < d.B * d.T → i1 < d.H →
      init.read .f32 (d.s.ptr (sIdx d i0 i1)).addr = some (sVal d init i0 i1) :=
    fun i0 i1 h0 h1 => sVal_read hd hvs h0 h1
  refine correct_of_safe (fun i => R d cuf cif i) (fun i => W d cuf cif i)
    (fun i m => Q d (sVal d init) cuf cif i m) (launch_valid hd) ?_ ?_ ?_ ?_
  · intro i
    exact safe_program hd hvs hvo hsH hcu hci hA _ (lt_of_lt_of_eq i.isLt (launch_size d))
      (launch_pid d i)
  · intro i j hij
    have hi : (i : Nat) < gridSize d := lt_of_lt_of_eq i.isLt (launch_size d)
    have hj : (j : Nat) < gridSize d := lt_of_lt_of_eq j.isLt (launch_size d)
    have hij' : (i : Nat) ≠ (j : Nat) := fun h => hij (Fin.ext h)
    exact hdisj_all hd hA hi hj hij'
  · intro i
    have hi : (i : Nat) < gridSize d := lt_of_lt_of_eq i.isLt (launch_size d)
    exact R_disjoint_W hd hA hi
  · intro fin hloc hfr
    exact main_post hd hA hvs hvo hcu hloc hfr

end Claims.ChunkCumsum
