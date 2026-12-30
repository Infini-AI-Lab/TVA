import Proof.Walk

/-!
# The proof of `mla_kv_gather_nope_bf16`

Program `p` of the grid `(n_loc,)` reads the slot `loc[p]` and the `nope_dim` elements of the
pool row it names, and writes row `p` of `cache_k_nope`. Distinct programs write distinct output
rows (`cache_k_nope_inj`), and no program writes what any program reads (the generated `*_disj`
conditions), so `correct_of_safe` composes them:

1. `Proof.Basic`: the footprints `R`, `W`, the post-condition `Q`, the slot `rowv` and its bound
   (`row_ok`, from `Pre`'s `slots`), the translation's ranges (`tr`);
2. `Proof.Walk`: the load of the pool row and the store of the output row (`safe_tail`), common to
   both signatures;
3. here: the slot's load at each signature (`int32`: load and `tl.convert` to `int64`; `int64`:
   the load alone), then `main`.
-/

namespace Claims.MlaKvGatherNope

open TVA

/-- **One program** at the signature `i32`. -/
theorem safe_i32 {d : Inst} (hdt : d.idx_t = .i32) (hd : d.ok) {init : Mem} (hpre : Pre d init)
    (E : Env) {p : Nat} (hp : p < d.n_loc) (c : Ctx) (hc : c.pid 0 = p) :
    Safe E (R d init p) (W d p) (fun _ m => Q d init p m) init ((model d).body c) := by
  have hpid : (tl.program_id c 0).toInt = (p : Int) := by
    rw [tl.program_id, hc]; exact IntV.I32.toInt_ofNat (lt_trans hp hd.grid_x)
  have hlen : p < d.loc.len := hd.loc_fits p hp
  have hvloc := hpre.2.2.1
  have tail := fun loc hloc => safe_tail hd hpre E hp loc hloc (tl.program_id c 0) hpid
  have hR : Mem.span d.idx_t (d.loc.ptr (p : Nat)).addr ⊆ R d init p :=
    fun z hz => Or.inl (d.loc.span_sub_elems (Set.mem_singleton p) hz)
  obtain ⟨idx_t, n, kr, bs, ns, nd, kv, out, loc⟩ := d
  simp only at hdt
  subst hdt
  simp only [model, Translated.Claims.MlaKvGatherNope.get_mla_kv_buffer_kernel_norope,
    Translated.Claims.MlaKvGatherNope.gen_get_mla_kv_buffer_kernel_norope_i32]
  rw [Buf.ptr_zero_add_int loc hpid]
  refine safe_load1_buf loc hlen hvloc hR fun t1 ht1 => ?_
  refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun t2 ht2 => ?_
  refine tail t2.item ?_
  refine (ConvRel.toInt_i32_i64 (ht2 ())).trans ?_
  show t1.toInt = idx_tInt (loc.val init p)
  rw [Buf.val_of_read ht1]
  rfl

/-- **One program** at the signature `i64`. -/
theorem safe_i64 {d : Inst} (hdt : d.idx_t = .i64) (hd : d.ok) {init : Mem} (hpre : Pre d init)
    (E : Env) {p : Nat} (hp : p < d.n_loc) (c : Ctx) (hc : c.pid 0 = p) :
    Safe E (R d init p) (W d p) (fun _ m => Q d init p m) init ((model d).body c) := by
  have hpid : (tl.program_id c 0).toInt = (p : Int) := by
    rw [tl.program_id, hc]; exact IntV.I32.toInt_ofNat (lt_trans hp hd.grid_x)
  have hlen : p < d.loc.len := hd.loc_fits p hp
  have hvloc := hpre.2.2.1
  have tail := fun loc hloc => safe_tail hd hpre E hp loc hloc (tl.program_id c 0) hpid
  have hR : Mem.span d.idx_t (d.loc.ptr (p : Nat)).addr ⊆ R d init p :=
    fun z hz => Or.inl (d.loc.span_sub_elems (Set.mem_singleton p) hz)
  obtain ⟨idx_t, n, kr, bs, ns, nd, kv, out, loc⟩ := d
  simp only at hdt
  subst hdt
  simp only [model, Translated.Claims.MlaKvGatherNope.get_mla_kv_buffer_kernel_norope,
    Translated.Claims.MlaKvGatherNope.gen_get_mla_kv_buffer_kernel_norope_i64]
  rw [Buf.ptr_zero_add_int loc hpid]
  refine safe_load1_buf loc hlen hvloc hR fun t1 ht1 => ?_
  refine tail t1 ?_
  show t1.toInt = idx_tInt (loc.val init p)
  rw [Buf.val_of_read ht1]
  rfl

/-- No program's writes meet any program's reads. -/
theorem W_R {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {p q : Nat}
    (hp : p < d.n_loc) (hq : q < d.n_loc) : Disjoint (W d p) (R d init q) := by
  refine Disjoint.union_right ?_ ?_
  · exact hd.cache_k_nope_loc_disj.mono (d.cache_k_nope.elems_mono (outSet_sub hp))
      (d.loc.elems_mono (Set.singleton_subset_iff.mpr (show q ∈ locElems d from ⟨q, hq, rfl⟩)))
  · exact hd.cache_k_nope_kv_buffer_disj.mono (d.cache_k_nope.elems_mono (outSet_sub hp))
      (d.kv_buffer.elems_mono (kvSet_sub (row_ok hpre hq)))

/-- **The claim.** -/
theorem main : claim.Holds := by
  intro P _ d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  have hsz : (launch d).size = d.n_loc := Launch.size_grid1 _ _ _
  have hlt : ∀ i : Fin (launch d).size, (i : Nat) < d.n_loc := fun i => lt_of_lt_of_eq i.isLt hsz
  refine correct_of_safe (fun i => R d init i) (fun i => W d i) (fun i m => Q d init i m)
    (Launch.valid_grid1 hd.grid_x hd.blocks) (fun i => ?_) (fun i j hij => ?_)
    (fun i => (W_R hd hpre (hlt i) (hlt i)).symm) ?_
  · rcases hd.idx_t_dtype with h | h
    · exact safe_i32 h hd hpre _ (hlt i) _ (Launch.ctx_grid1_pid0_fin i)
    · exact safe_i64 h hd hpre _ (hlt i) _ (Launch.ctx_grid1_pid0_fin i)
  · refine Disjoint.union_right (W_R hd hpre (hlt i) (hlt j)) ?_
    exact d.cache_k_nope.elems_disjoint
      (outSet_disj hd (hlt i) (hlt j) fun h => hij (Fin.ext h))
  intro fin hloc hfr
  have hvkv := hpre.1
  have hvloc := hpre.2.2.1
  -- each output element, read in `fin`, holds the pool element of its row's slot
  have hres : ∀ t, t < d.n_loc → ∀ c, c < d.nope_dim → ∃ v,
      init.read .bf16 (d.kv_buffer.ptr (kv_bufferIdx d (rowv d init t).toNat c)).addr = some v ∧
      fin.read .bf16 (d.cache_k_nope.ptr (cache_k_nopeIdx d t c)).addr = some v := by
    intro t ht c hc
    obtain ⟨m, hQ, hagree⟩ := hloc ⟨t, lt_of_lt_of_eq ht hsz.symm⟩
    obtain ⟨v, hv1, hv2⟩ := hQ c hc
    refine ⟨v, hv1, ?_⟩
    rw [Mem.read_congr fun x hx => hagree x (Or.inr (d.cache_k_nope.span_sub_elems (show cache_k_nopeIdx d t c ∈ outSet d t from ⟨c, hc, rfl⟩) hx))]
    exact hv2
  have hkv : ∀ i0 i1, i0 < d.kv_rows → i1 < d.nope_dim →
      init.read .bf16 (d.kv_buffer.ptr (kv_bufferIdx d i0 i1)).addr =
        some (d.kv_buffer.val init (kv_bufferIdx d i0 i1)) := by
    intro i0 i1 h0 h1
    exact Buf.read_val d.kv_buffer hvkv (hd.kv_buffer_fits i0 i1 h0 h1)
  refine ⟨fun i0 i1 => d.kv_buffer.val init (kv_bufferIdx d i0 i1),
    fun i0 i1 => d.cache_k_nope.val fin (cache_k_nopeIdx d i0 i1), fun i => d.loc.val init i,
    hkv, fun i0 i1 h0 h1 => ?_, fun i0 h0 => ?_, ?_, fun z hz => ?_⟩
  · obtain ⟨v, -, hv⟩ := hres i0 h0 i1 h1
    exact Buf.read_val_of_read hv
  · exact Buf.read_val d.loc hvloc (hd.loc_fits i0 h0)
  · refine ⟨fun t ht c hc => ?_⟩
    obtain ⟨v, hv1, hv2⟩ := hres t ht c hc
    show d.cache_k_nope.val fin (cache_k_nopeIdx d t c) =
      d.kv_buffer.val init (kv_bufferIdx d (rowv d init t).toNat c)
    rw [Buf.val_of_read hv1, Buf.val_of_read hv2]
  · exact hfr z fun i hzi => hz (d.cache_k_nope.elems_mono (outSet_sub (hlt i)) hzi)

end Claims.MlaKvGatherNope
