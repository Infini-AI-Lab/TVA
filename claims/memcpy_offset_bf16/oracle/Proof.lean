import Proof.Post

/-!
# The proof of `memcpy_offset_bf16`

The launch copies `N = sz[0] · chunk_size` flat elements (`offset[0]`, `sz[0]` read from the initial
memory). Program `p` of the grid copies the elements `j` of its block (`Block.Tile p 8192 N j`), from
source element `so + j` to destination element `dso + j` (the element offset
`O = offset[0] · chunk_size` on the source with `offset_src`, on the destination without it); it
reads `offset[0]`, `sz[0]` and its source elements and writes its destination elements, and
`correct_of_safe` composes the programs:

1. `Proof.Defs`: the footprints `R`, `W`, the post-condition `Q`, and the facts `Pre` gives
   (`Vals`, `bounds`: a nonempty copy's rows lie in both views; all values below `2^40`);
2. `Proof.Tail`: the copy itself, once the offset and the size are `int64` values (`tail_src`,
   `tail_dst`): the lanes `p · 8192 + l`, the mask, the masked load and store;
3. `Proof.Walk`: one program at each of the eight signatures, walked on the generated code (the
   scalar loads of `offset[0]` and `sz[0]`, widened from `int32` where they are, times
   `chunk_size`), ending with the tail;
4. `Proof.Post`: the footprints are disjoint (blocks, and the generated `*_disj`), `dst` stays
   valid, and every element a program writes is one of the claim's `writes`;
5. `main`: each copied element `(r, c)` is the flat element `r · cs + c < N` of program
   `(r · cs + c) / 8192`, whose `Q` gives it.
-/

namespace Claims.MemcpyOffset

open TVA Block

theorem launch_size (d : Inst) : (launch d).size = G d := Launch.size_grid1 _ _ _

theorem launch_pid (d : Inst) (i : Fin (launch d).size) : ((launch d).ctx i).pid 0 = i := by
  have hi : (i : Nat) < G d := lt_of_lt_of_eq i.isLt (launch_size d)
  simp only [Launch.ctx, launch, Launch.grid1]
  exact Nat.mod_eq_of_lt (by simpa [G] using hi)

/-- **The claim.** -/
theorem main : claim.Holds := by
  intro P _ d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  have hv := vals hpre
  refine correct_of_safe (fun i => R d init i) (fun i => W d init i) (fun i m => Q d init i m)
    (Launch.valid_grid1 hd.grid_x hd.blocks)
    (fun i => safe_program hd hpre _ (lt_of_lt_of_eq i.isLt (launch_size d)) _ (launch_pid d i))
    (fun i j hij => Disjoint.union_right (W_R hd hv i j) (W_W fun h => hij (Fin.ext h)))
    (fun i => (W_R hd hv i i).symm) ?_
  intro fin hloc hfr
  have hvf := dst_valid_fin hpre.1 hloc hfr
  obtain ⟨-, hvs, hvsz, hvoff, -⟩ := hpre
  -- each copied flat element: the final destination element is the initial source element
  have key : ∀ j, j < N d init →
      pick fin d.dst (dso d init + j) = pick init d.src (so d init + j) := by
    intro j hj
    obtain ⟨ht, hG⟩ := tile_of hv hj
    obtain ⟨m, ⟨hQ, -⟩, hag⟩ := hloc ⟨j / 8192, lt_of_lt_of_eq hG (launch_size d).symm⟩
    obtain ⟨v, hsv, hdv⟩ := hQ j ht
    have hfv : fin.read .bf16 (d.dst.ptr (dso d init + j : Nat)).addr = some v := by
      rw [Mem.read_congr fun x hx => hag x (Or.inr (d.dst.span_sub_elems (show dso d init + j ∈ dstSet d init (j / 8192) from ⟨j, ht, rfl⟩) hx))]
      exact hdv
    rw [pick_eq hfv, pick_eq hsv]
  have hrow : ∀ r c, c < d.chunk_size → ((r : Nat) : ℤ) < szV d init → r * d.chunk_size + c < N d init := by
    intro r c hc hr
    have := hv.sz_nonneg
    exact join_j (s := (szV d init).toNat) (by omega) hc
  refine ⟨fun i0 i1 => pick fin d.dst (dstIdx d i0 i1), fun i0 i1 => pick init d.src (srcIdx d i0 i1),
    fun i => pick init d.sz i, fun i => pick init d.offset i, ?_, ?_, ?_, ?_, ⟨?_, ?_⟩,
    fun z hz => hfr z fun i hzi => hz (d.dst.elems_mono (dstSet_writes hv i) hzi)⟩
  · intro i0 i1 h0 h1
    obtain ⟨v, hv'⟩ := d.dst.read_some hvf (hd.dst_fits i0 i1 h0 h1)
    exact read_pick hv'
  · intro i0 i1 h0 h1
    obtain ⟨v, hv'⟩ := d.src.read_some hvs (hd.src_fits i0 i1 h0 h1)
    exact read_pick hv'
  · intro i0 h0
    obtain ⟨v, hv'⟩ := d.sz.read_some hvsz (hd.sz_fits i0 h0)
    exact read_pick hv'
  · intro i0 h0
    obtain ⟨v, hv'⟩ := d.offset.read_some hvoff (hd.offset_fits i0 h0)
    exact read_pick hv'
  · intro hm r _ c hc hrs
    have hj := hrow r c hc hrs
    have e1 : dstIdx d r c = dso d init + (r * d.chunk_size + c) := by
      simp only [dstIdx, dso, hm, ↓reduceIte, Nat.zero_add]
    have e2 : srcIdx d (Int.toNat (odtInt (pick init d.offset 0)) + r) c =
        so d init + (r * d.chunk_size + c) := by
      simp only [srcIdx, so, hm, ↓reduceIte, O, offV]
      ring
    show pick fin d.dst (dstIdx d r c) = pick init d.src (srcIdx d (Int.toNat (odtInt (pick init d.offset 0)) + r) c)
    rw [e1, e2]
    exact key _ hj
  · intro hm r _ c hc hrs
    have hj := hrow r c hc hrs
    have hm' : d.offset_src = false := by simpa using hm
    have e1 : dstIdx d (Int.toNat (odtInt (pick init d.offset 0)) + r) c =
        dso d init + (r * d.chunk_size + c) := by
      simp only [dstIdx, dso, hm', Bool.false_eq_true, ↓reduceIte, O, offV]
      ring
    have e2 : srcIdx d r c = so d init + (r * d.chunk_size + c) := by
      simp only [srcIdx, so, hm', Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
    show pick fin d.dst (dstIdx d (Int.toNat (odtInt (pick init d.offset 0)) + r) c) = pick init d.src (srcIdx d r c)
    rw [e1, e2]
    exact key _ hj

end Claims.MemcpyOffset
