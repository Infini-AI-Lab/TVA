import Proof.Walk

/-!
# The proof of `dcp_local_seq_lens_i32`

Program `p` of the grid `cdiv(max_num_reqs, 128)` reads its block of `seq_lens` (the entries below
`num_reqs`) and writes its block of `dcp_local_seq_lens` (the entries below `max_num_reqs`). The
footprints of distinct programs are disjoint, and `correct_of_safe` composes the programs:

1. `Proof.Count`: the count `owned d s` of the tokens `p < s` on rank `R` is the kernel's formula
   `s // (D·I) · I + min(max(s % (D·I) - R·I, 0), I)` (`owned_eq`);
2. `Proof.Basic`: the footprints `R`, `W`, the post-condition `Q`, the generated offsets and masks
   as the block pattern's (`offs_eq`, `mask_eq`), `//` and `%` defined on any lane by a positive
   divisor (`div?_some`, `rem?_some`);
3. `Proof.Walk`: one program, walked line by line on the generated code. The lanes past
   `num_reqs` load nothing and hold any value (`tl.load` without `other`); their `//` and `%` are
   defined (the divisor `dcp_size * cp_interleave` is positive), and `tl.where` stores `0` there.
   The lanes of requests compute the formula exactly in `int32`;
4. `main`: the launch is valid, the footprints are disjoint (`out_seq_lens_disj`), and the blocks
   cover `[0, max_num_reqs)`.
-/

namespace Claims.DcpLocalSeqLens

open TVA Block

theorem launch_size (d : Inst) : (launch d).size = G d := Launch.size_grid1 _ _ _

theorem launch_pid (d : Inst) (i : Fin (launch d).size) : ((launch d).ctx i).pid 0 = i := by
  have hi : (i : Nat) < G d := lt_of_lt_of_eq i.isLt (launch_size d)
  simp only [Launch.ctx, launch, Launch.grid1]
  exact Nat.mod_eq_of_lt (by simpa [G] using hi)

/-- Element `j < max_num_reqs` is in the block of a program of the grid. -/
theorem div_lt_G {d : Inst} {j : Nat} (hj : j < d.M) : j / 128 < G d := by
  simp only [G]
  rw [Nat.div_lt_iff_lt_mul (by norm_num)]
  have h1 := Nat.div_add_mod (d.M + 128 - 1) 128
  have h2 := Nat.mod_lt (d.M + 128 - 1) (show 0 < 128 by norm_num)
  omega

theorem tile_sub_out (d : Inst) (p : Nat) : W d p ⊆ d.out.elems (outElems d) :=
  d.out.elems_mono fun j hj => ⟨j, hj.2.2, rfl⟩

/-- No program's writes meet any program's reads. -/
theorem W_R {d : Inst} (hd : d.ok) (p q : Nat) : Disjoint (W d p) (R d q) :=
  hd.out_seq_lens_disj.mono (tile_sub_out d p)
    (d.seq_lens.elems_mono fun j hj => show j ∈ seq_lensElems d from ⟨j, hj.2.2, rfl⟩)

/-- **The claim.** -/
theorem main : claim.Holds := by
  intro P _ d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  refine correct_of_safe (fun i => R d i) (fun i => W d i) (fun i m => Q d init i m)
    (Launch.valid_grid1 hd.grid_x hd.blocks)
    (fun i => safe_program hd hpre _ (lt_of_lt_of_eq i.isLt (launch_size d)) _ (launch_pid d i))
    (fun i j hij => Disjoint.union_right (W_R hd i j)
      (d.out.tile_disjoint fun h => hij (Fin.ext h)))
    (fun i => (W_R hd i i).symm) ?_
  intro fin hloc hfr
  obtain ⟨-, -, slf, hslr, -⟩ := hpre
  have hres : ∀ j, j < d.M → ∃ r, fin.read .i32 (d.out.ptr j).addr = some r ∧
      r.toInt = val d init j := by
    intro j hj
    have hjt := tile_div (B := 128) (by norm_num) hj
    have hjG : j / 128 < (launch d).size := lt_of_lt_of_eq (div_lt_G hj) (launch_size d).symm
    obtain ⟨m, hQ, hagree⟩ := hloc ⟨j / 128, hjG⟩
    obtain ⟨r, hr, hv⟩ := hQ j hjt
    refine ⟨r, ?_, hv⟩
    rw [Mem.read_congr fun x hx => hagree x (Or.inr (d.out.span_sub_tile hjt hx))]
    exact hr
  refine ⟨pick fin d.out, pick init d.seq_lens, fun j hj => ?_, fun j hj => read_pick (hslr j hj),
    ⟨fun j hj hjN => ?_, fun j hj hjN => ?_⟩, fun z hz => hfr z fun i hzi => hz (tile_sub_out d i hzi)⟩
  · obtain ⟨r, hr, -⟩ := hres j hj
    exact read_pick hr
  · obtain ⟨r, hr, hv⟩ := hres j hj
    rw [pick_eq hr, hv]
    simp only [val, hjN, ↓reduceIte]
  · obtain ⟨r, hr, hv⟩ := hres j hj
    rw [pick_eq hr, hv]
    simp only [val, show ¬ j < d.N by omega, ↓reduceIte]

end Claims.DcpLocalSeqLens
