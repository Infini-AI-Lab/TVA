import Proof.Walk32
import Proof.Walk64

/-!
# The proof of `get_last_loc_i32`

Program `p` of the grid `cdiv(num_tokens, 256)` serves the requests of its block (`Block.Tile p
256 num_tokens`): it reads their `prefix_lens` and `req_pool_indices` elements and the table
entries of the requests with a prefix (`gat`), and writes their `result` elements. The footprints
of distinct programs are disjoint, and `correct_of_safe` composes the programs:

1. `Proof.Basic`: the footprints `R`, `W`, the post-condition `Q`, the gathered index `tix` and its
   bounds (`tix_ok`, from `Pre`'s `last_in_table`), the generated offsets as the block pattern's
   (`offs_eq`, `mask_eq`);
2. `Proof.Walk32`, `Proof.Walk64`: one program at each signature (`int32` and `int64`
   `prefix_lens`), walked line by line on the generated code: the two block loads
   (`safe_load_block`), the conversions, the gather (`safe_load_buf`: lane `l` reads element
   `tix (p * 256 + l)` when its request is in range and has a prefix, and gets `-1` otherwise), and
   the block store (`safe_store_block`);
3. `main`: the launch is valid, the footprints are disjoint (the generated `*_disj` conditions,
   the gathered elements lying in the table), and the blocks cover `[0, num_tokens)`.
-/

namespace Claims.GetLastLoc

open TVA Block

/-- **One program** of the grid, at either signature. -/
theorem safe_program {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (E : Env)
    {p : Nat} (hp : p < G d) (c : Ctx) (hc : c.pid 0 = p) :
    Safe E (R d init p) (W d p) (fun _ m => Q d init p m) init ((model d).body c) := by
  rcases hd.dL_dtype with h | h
  · exact safe_i32 h hd hpre E hp c hc
  · exact safe_i64 h hd hpre E hp c hc

theorem launch_size (d : Inst) : (launch d).size = G d := Launch.size_grid1 _ _ _

theorem launch_pid (d : Inst) (i : Fin (launch d).size) : ((launch d).ctx i).pid 0 = i := by
  have hi : (i : Nat) < G d := lt_of_lt_of_eq i.isLt (launch_size d)
  simp only [Launch.ctx, launch, Launch.grid1]
  exact Nat.mod_eq_of_lt (by simpa [G] using hi)

/-- Element `j < num_tokens` is in the block of a program of the grid. -/
theorem div_lt_G {d : Inst} {j : Nat} (hj : j < d.num_tokens) : j / 256 < G d := by
  simp only [G]
  rw [Nat.div_lt_iff_lt_mul (by norm_num)]
  have h1 := Nat.div_add_mod (d.num_tokens + 256 - 1) 256
  have h2 := Nat.mod_lt (d.num_tokens + 256 - 1) (show 0 < 256 by norm_num)
  omega

/-- The gathered elements lie in the table. -/
theorem gat_sub {d : Inst} {init : Mem} (hpre : Pre d init) (p : Nat) :
    gat d init p ⊆ req_to_tokenElems d := by
  rintro _ ⟨j, hj, hpos, rfl⟩
  obtain ⟨-, h1, h2⟩ := tix_ok hpre hj.2.2 hpos
  exact ⟨(tix d init j).toNat, by omega, rfl⟩

theorem tile_sub_res (d : Inst) (p : Nat) : W d p ⊆ d.result.elems (resultElems d) :=
  d.result.elems_mono fun j hj => ⟨j, hj.2.2, rfl⟩

/-- No program's writes meet any program's reads. -/
theorem W_R {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (p q : Nat) :
    Disjoint (W d p) (R d init q) := by
  refine Disjoint.union_right (Disjoint.union_right ?_ ?_) ?_
  · exact hd.result_prefix_lens_disj.mono (tile_sub_res d p)
      (d.prefix_lens.elems_mono fun j hj => show j ∈ prefix_lensElems d from ⟨j, hj.2.2, rfl⟩)
  · exact hd.result_req_pool_indices_disj.mono (tile_sub_res d p)
      (d.req_pool_indices.elems_mono fun j hj => show j ∈ req_pool_indicesElems d from ⟨j, hj.2.2, rfl⟩)
  · exact hd.result_req_to_token_disj.mono (tile_sub_res d p)
      (d.req_to_token.elems_mono (gat_sub hpre q))

/-- **The claim.** -/
theorem main : claim.Holds := by
  intro P _ d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  refine correct_of_safe (fun i => R d init i) (fun i => W d i) (fun i m => Q d init i m)
    (Launch.valid_grid1 hd.grid_x hd.blocks)
    (fun i => safe_program hd hpre _ (lt_of_lt_of_eq i.isLt (launch_size d)) _ (launch_pid d i))
    (fun i j hij => Disjoint.union_right (W_R hd hpre i j)
      (d.result.tile_disjoint fun h => hij (Fin.ext h)))
    (fun i => (W_R hd hpre i i).symm) ?_
  intro fin hloc hfr
  obtain ⟨hvrtt, hvrp, hvpl, -, plf, rpf, hplr, hrpr, -⟩ := hpre
  have hres : ∀ j, j < d.num_tokens → ∃ r, fin.read d.dL (d.result.ptr j).addr = some r ∧
      dLInt r = val d init j := by
    intro j hj
    have hjt := tile_div (B := 256) (by norm_num) hj
    have hjG : j / 256 < (launch d).size := lt_of_lt_of_eq (div_lt_G hj) (launch_size d).symm
    obtain ⟨m, hQ, hagree⟩ := hloc ⟨j / 256, hjG⟩
    obtain ⟨r, hr, hv⟩ := hQ j hjt
    refine ⟨r, ?_, hv⟩
    rw [Mem.read_congr fun x hx => hagree x (Or.inr (d.result.span_sub_tile hjt hx))]
    exact hr
  have hrtt : ∀ i, i < d.table_len → init.read .i32 (d.req_to_token.ptr i).addr =
      some (pick init d.req_to_token i) := by
    intro i hi
    obtain ⟨v, hv⟩ := Buf.read_some d.req_to_token hvrtt (lt_of_lt_of_le hi (rtt_len hd))
    exact read_pick hv
  refine ⟨pick init d.req_to_token, pick init d.req_pool_indices, pick init d.prefix_lens,
    pick fin d.result, hrtt, fun j hj => read_pick (hrpr j hj),
    fun j hj => read_pick (hplr j hj), fun j hj => ?_, ⟨fun j hj => ?_⟩,
    fun z hz => hfr z fun i hzi => hz (tile_sub_res d i hzi)⟩
  · obtain ⟨r, hr, -⟩ := hres j hj
    exact read_pick hr
  · obtain ⟨r, hr, hv⟩ := hres j hj
    rw [pick_eq hr, hv]
    rfl

end Claims.GetLastLoc
