import Claim
import TVA.Proof
import Proof.Basic
import Proof.Geo
import Proof.Num
import Proof.Value
import Proof.Lanes
import Proof.Tail
import Proof.Walk
import Proof.Program
import Proof.Disj
import Proof.Vals

/-!
# The proof of `mean_pooling_fwd_bf16`

Program `i` of the grid handles feature block `iD i`, head `hOf i` and output row `outRow i` (a
chunk of `L` positions of one sequence). It reads a `[BT, BD]` tile of `x` (and, on a
variable-length launch, four table entries) and writes `BD` columns of one row of `o`
(`Geo.R`, `Geo.W`). `correct_of_safe` composes the programs:

1. `Basic`, `Geo`, `Lanes`: the grid, the geometry and the `int64` arithmetic;
2. `Program.safe_program`: one program, walked line by line (`Walk.tail_safe`, `Tail.rest_safe`);
   each stored column is bounded by `Value.lane_value` (`Num.mean_err`: the tree sum, the
   division and the rounding against `tol`);
3. `Disj`: distinct programs write disjoint elements of `o`, nobody writes what anyone reads, and
   every element of the output has its program, which gives `Post`.
-/

namespace Claims.MeanPoolingFwd

open TVA

/-- **The programs' results give `Post`.** -/
theorem main_post {d : Inst} (hd : d.ok) {init fin : Mem} (hpre : Pre d init)
    {cu : Nat → d.idxD.Val} {ci : Nat → Nat → d.idxD.Val}
    (hcuR : d.varlen = true → ∀ i0, i0 < (d.N + 1) →
      init.read d.idxD (d.cu.ptr (cuIdx d i0)).addr = some (cu i0))
    (hciR : d.varlen = true → ∀ i0 i1, i0 < d.NT → i1 < 2 →
      init.read d.idxD (d.ci.ptr (ciIdx d i0 i1)).addr = some (ci i0 i1))
    (hloc : ∀ i : Fin (launch d).size, ∃ m, Q d init cu ci i m ∧ ∀ x ∈ R d cu ci i ∪ W d i, fin x = m x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ W d i) → fin x = init x) : Post d init fin := by
  have hsz := launch_size d
  -- every element `(g, h, j)` of the output has its stored value and its `LaneOut`
  have key : ∀ g h j, g < nrows d → h < d.H → j < d.D → ∃ c : BF16,
      fin.read .bf16 (d.o.ptr (oIdx d g h j)).addr = some c ∧ LaneOut d (px d init) cu ci g h j c := by
    intro g h j hg hh hj
    have hjb : j / d.BD < nD d := by
      have := (nD_mul d hd).1
      exact (Nat.div_lt_iff_lt_mul (bd_pos hd)).mpr (by omega)
    obtain ⟨hlt, hro, hho, hid⟩ := prog_props hd hg hh hjb
    let ii : Fin (launch d).size := ⟨progOf d g h (j / d.BD), by rw [hsz]; exact hlt⟩
    have hii : (ii : Nat) = progOf d g h (j / d.BD) := rfl
    obtain ⟨m, hQ, hag⟩ := hloc ii
    have hl : j % d.BD < d.BD := Nat.mod_lt _ (bd_pos hd)
    have hkap : iD d ii * d.BD + j % d.BD = j := by
      rw [hii, hid]; exact Nat.div_add_mod' j d.BD
    obtain ⟨c, hc, hspec⟩ := hQ ⟨j % d.BD, hl⟩
      (by show iD d ii * d.BD + j % d.BD < d.D; rw [hkap]; exact hj)
    simp only [Fin.val_mk] at hc hspec
    rw [hii, hro, hho] at hc hspec
    rw [show iD d (progOf d g h (j / d.BD)) * d.BD + j % d.BD = j from by
      rw [← hii]; exact hkap] at hc hspec
    refine ⟨c, ?_, hspec⟩
    rw [← hc]
    refine Mem.read_congr fun x hx => hag x (Or.inr ?_)
    refine d.o.span_sub_elems (S := wset d ii) ?_ hx
    refine ⟨⟨j % d.BD, hl⟩, by show iD d ii * d.BD + j % d.BD < d.D; rw [hkap]; exact hj, ?_⟩
    unfold eO
    rw [hii, hro, hho, ← hii, hkap]
    unfold oIdx; ring
  -- the values the initial memory holds
  have hrx : ∀ i0 i1 i2 i3, i0 < d.B → i1 < d.T → i2 < d.H → i3 < d.D →
      init.read .bf16 (d.x.ptr (xIdx d i0 i1 i2 i3)).addr = some (px d init i0 i1 i2 i3) := by
    intro i0 i1 i2 i3 h0 h1 h2 h3
    obtain ⟨v, hv⟩ := Buf.read_some d.x hpre.1 (hd.x_fits i0 i1 i2 i3 h0 h1 h2 h3)
    simp only [px, hv, Option.getD_some]
  let po := fun (i0 i1 i2 : Nat) => (fin.read .bf16 (d.o.ptr (oIdx d i0 i1 i2)).addr).getD default
  refine ⟨px d init, po, cu, ci, hrx, ?_, hcuR, hciR, ⟨?_⟩, ?_⟩
  · intro g h j hg hh hj
    obtain ⟨c, hc, -⟩ := key g h j hg hh hj
    simp only [po, hc, Option.getD_some]
  · intro g hg h hh j hj hin
    obtain ⟨c, hc, H⟩ := key g h j hg hh hj
    have hpo : po g h j = c := by simp only [po, hc, Option.getD_some]
    rw [hpo]
    exact H hin
  · intro z hz
    exact hfr z fun ii hzi => hz (W_sub hd (lt_of_lt_of_eq ii.isLt hsz) hzi)

/-- **The claim**: each program is safe (`safe_program`), the footprints are disjoint (`Disj`), and
`main_post` turns the programs' results into `Post`. -/
theorem main : claim.Holds := by
  intro P hP d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  have hpre0 := hpre
  obtain ⟨-, -, -, -, cu, ci, hcuR, hciR, hA⟩ := hpre
  have hsz := launch_size d
  refine correct_of_safe (fun i => R d cu ci i) (fun i => W d i) (fun i m => Q d init cu ci i m)
    (launch_valid hd) ?_ ?_ ?_ ?_
  · intro i
    exact safe_program hd hA hpre0 hcuR hciR (E := (launch d).env P) hP (lt_of_lt_of_eq i.isLt hsz)
      (launch_pid0 d i) (launch_pid1 d i)
  · intro i j hij
    have hi := lt_of_lt_of_eq i.isLt hsz
    have hj := lt_of_lt_of_eq j.isLt hsz
    have hij' : (i : Nat) ≠ (j : Nat) := fun h => hij (Fin.ext h)
    exact Disjoint.union_right (W_disjoint_R hd hA hi hj)
      (d.o.elems_disjoint (wset_disjoint hd hi hj hij'))
  · intro i
    have hi := lt_of_lt_of_eq i.isLt hsz
    exact (W_disjoint_R hd hA hi hi).symm
  · intro fin hloc hfr
    exact main_post hd hpre0 hcuR hciR hloc hfr

end Claims.MeanPoolingFwd
