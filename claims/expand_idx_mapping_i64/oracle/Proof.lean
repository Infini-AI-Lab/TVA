import Claim
import TVA.Proof

/-!
# The proof of `expand_idx_mapping_i64`

Program `r` of the grid is request `r`. It reads only `cu_num_logits` and `idx_mapping` (`R`),
writes only its own logits `cu[r] … cu[r+1] - 1` of both outputs (`W d cu r`, the elements
`seg d cu r` of each), and leaves there the request's state slot and the position within the request
(`Q`). The running sums are nondecreasing, so the segments of different requests are disjoint and
`correct_of_safe` composes the programs:

1. the running sums: `cu` is nonnegative and nondecreasing up to `B`, and at most `L`;
2. the segments and footprints, and their disjointness;
3. `safe_program`: one program, walked line by line on the generated code;
4. `main`: the values of `Post` are read from the initial and the final memory.
-/

namespace Claims.ExpandIdxMapping

open TVA

/-! ## The running sums -/

section Sums

variable {d : Inst} {cv : Nat → I32}

/-- `cu` is nondecreasing up to `B`. -/
theorem cu_mono (hass : Assumes d cv) {a : Nat} : ∀ b, a ≤ b → b ≤ d.B → cu d cv a ≤ cu d cv b
  | 0, hab, _ => by
    have : a = 0 := by omega
    subst this; exact le_refl _
  | b + 1, hab, hb => by
    rcases Nat.eq_or_lt_of_le hab with h | h
    · rw [h]
    · have ih := cu_mono hass (a := a) b (by omega) (by omega)
      have hn := (hass.counts b (by omega)).1
      simp only [cnt] at hn
      linarith

/-- Every `cu[r]`, `r ≤ B`, is in `[0, L]`. -/
theorem cu_bound (hass : Assumes d cv) {r : Nat} (hr : r ≤ d.B) :
    0 ≤ cu d cv r ∧ cu d cv r ≤ d.L :=
  ⟨hass.ends.1.trans (cu_mono hass r (by omega) hr),
    (cu_mono hass d.B hr (le_refl _)).trans hass.ends.2⟩

end Sums

/-! ## Segments and footprints -/

/-- The logits of request `r`: `cu[r] ≤ j < cu[r+1]`. -/
def seg (d : Inst) (cv : Nat → I32) (r : Nat) : Set Nat :=
  {j | cu d cv r ≤ (j : Int) ∧ (j : Int) < cu d cv (r + 1)}

/-- Every program may read `cu_num_logits` and `idx_mapping`. -/
def R (d : Inst) : Set Int :=
  d.cu_num_logits.elems (cu_num_logitsElems d) ∪ d.idx_mapping.elems (idx_mappingElems d)

/-- Program `r` writes its request's logits of both outputs. -/
def W (d : Inst) (cv : Nat → I32) (r : Nat) : Set Int :=
  d.expanded_idx_mapping.elems (seg d cv r) ∪ d.expanded_local_pos.elems (seg d cv r)

/-- What program `r` leaves: at each of its logits `j`, the request's slot and `j - cu[r]`. -/
def Q (d : Inst) (cv : Nat → I32) (init : Mem) (r : Nat) (m : Mem) : Prop :=
  ∀ j ∈ seg d cv r,
    (∃ v, init.read .i64 (d.idx_mapping.ptr (r : Int)).addr = some v ∧
      m.read .i64 (d.expanded_idx_mapping.ptr (j : Int)).addr = some v) ∧
    ∃ w : I32, m.read .i32 (d.expanded_local_pos.ptr (j : Int)).addr = some w ∧
      w.toInt = (j : Int) - cu d cv r

theorem seg_lt {d : Inst} {cv : Nat → I32} (hass : Assumes d cv) {r : Nat} (hr : r < d.B) :
    ∀ j ∈ seg d cv r, j < d.L := by
  intro j hj
  have h1 := (cu_bound hass (r := r + 1) (by omega)).2
  have h2 := hj.2
  omega

theorem seg_sub_eidx {d : Inst} {cv : Nat → I32} (hass : Assumes d cv) {r : Nat} (hr : r < d.B) :
    seg d cv r ⊆ expanded_idx_mappingElems d :=
  fun j hj => ⟨j, seg_lt hass hr j hj, rfl⟩

theorem seg_sub_epos {d : Inst} {cv : Nat → I32} (hass : Assumes d cv) {r : Nat} (hr : r < d.B) :
    seg d cv r ⊆ expanded_local_posElems d :=
  fun j hj => ⟨j, seg_lt hass hr j hj, rfl⟩

theorem seg_disjoint {d : Inst} {cv : Nat → I32} (hass : Assumes d cv) {r r' : Nat}
    (hr : r < d.B) (hr' : r' < d.B) (h : r ≠ r') : Disjoint (seg d cv r) (seg d cv r') := by
  wlog hlt : r < r' generalizing r r'
  · exact (this hr' hr (Ne.symm h) (by omega)).symm
  refine Set.disjoint_left.mpr fun j h1 h2 => ?_
  have hm : cu d cv (r + 1) ≤ cu d cv r' := cu_mono hass _ (by omega) (by omega)
  have := h1.2
  have := h2.1
  omega

theorem W_disjoint_R {d : Inst} {cv : Nat → I32} (hd : d.ok) (hass : Assumes d cv) {r : Nat}
    (hr : r < d.B) : Disjoint (W d cv r) (R d) := by
  have he := d.expanded_idx_mapping.elems_mono (seg_sub_eidx hass hr)
  have hp := d.expanded_local_pos.elems_mono (seg_sub_epos hass hr)
  refine Disjoint.union_left (Disjoint.union_right ?_ ?_) (Disjoint.union_right ?_ ?_)
  · exact hd.expanded_idx_mapping_cu_num_logits_disj.mono_left he
  · exact hd.expanded_idx_mapping_idx_mapping_disj.mono_left he
  · exact hd.expanded_local_pos_cu_num_logits_disj.mono_left hp
  · exact hd.expanded_local_pos_idx_mapping_disj.mono_left hp

theorem W_disjoint_W {d : Inst} {cv : Nat → I32} (hd : d.ok) (hass : Assumes d cv) {r r' : Nat}
    (hr : r < d.B) (hr' : r' < d.B) (h : r ≠ r') : Disjoint (W d cv r) (W d cv r') := by
  have hs := seg_disjoint hass hr hr' h
  have hx : Disjoint (d.expanded_idx_mapping.elems (seg d cv r))
      (d.expanded_local_pos.elems (seg d cv r')) :=
    hd.expanded_idx_mapping_expanded_local_pos_disj.mono
      (d.expanded_idx_mapping.elems_mono (seg_sub_eidx hass hr))
      (d.expanded_local_pos.elems_mono (seg_sub_epos hass hr'))
  have hy : Disjoint (d.expanded_local_pos.elems (seg d cv r))
      (d.expanded_idx_mapping.elems (seg d cv r')) :=
    (hd.expanded_idx_mapping_expanded_local_pos_disj.mono
      (d.expanded_idx_mapping.elems_mono (seg_sub_eidx hass hr'))
      (d.expanded_local_pos.elems_mono (seg_sub_epos hass hr))).symm
  refine Disjoint.union_left (Disjoint.union_right ?_ hx) (Disjoint.union_right hy ?_)
  · exact d.expanded_idx_mapping.elems_disjoint hs
  · exact d.expanded_local_pos.elems_disjoint hs

/-- An element of `seg` is `cu[r] + j` with `j < cnt r ≤ BLOCK`: one the spec says is written. -/
theorem seg_writes {d : Inst} {cv : Nat → I32} (hass : Assumes d cv) {r : Nat} (hr : r < d.B)
    {j : Nat} (hj : j ∈ seg d cv r) :
    ∃ r' jj, r' < d.B ∧ jj < d.BLOCK ∧ (jj : ℤ) < cnt d cv r' ∧
      j = Int.toNat ((cu d cv r') + (jj : ℤ)) := by
  obtain ⟨h0, -⟩ := cu_bound hass (r := r) (by omega)
  obtain ⟨-, h3⟩ := hass.counts r hr
  have hj1 := hj.1
  have hj2 := hj.2
  simp only [cnt] at h3 ⊢
  refine ⟨r, j - (Int.toNat (cu d cv r)), hr, by omega, by omega, by omega⟩

/-! ## One program -/

/-- `b.ptr 0 + r` is element `r` of `b`. -/
theorem buf_ptr_add {d' : DType} (b : Buf d') {r : Nat} (hr : r < 2 ^ 31) :
    b.ptr 0 + (IntV.ofNat r : I32) = b.ptr (r : Int) := by
  rw [Ptr.add_int, IntV.I32.toInt_ofNat hr, Buf.ptr_offset, Int.zero_add]

/-- `b.ptr r + 1` is element `r + 1` of `b`. -/
theorem buf_ptr_succ {d' : DType} (b : Buf d') (r : Nat) :
    b.ptr (r : Int) + (IntV.ofInt 1 : I32) = b.ptr ((r + 1 : Nat) : Int) := by
  rw [Ptr.add_int, IntV.I32.toInt_ofInt ⟨by norm_num, by norm_num⟩, Buf.ptr_offset]
  push_cast; rfl

theorem block_le {d : Inst} (hd : d.ok) : d.BLOCK ≤ 2 ^ 20 := by
  have h := (hd.blocks [d.BLOCK] (by simp [blockShapes])).2
  simpa using h

/-- **One program** of the launch, request `r`, is safe from `init`. -/
theorem safe_program {d : Inst} (hd : d.ok) {init : Mem}
    (hvi : d.idx_mapping.Valid init) (hve : d.expanded_idx_mapping.Valid init)
    (hvp : d.expanded_local_pos.Valid init)
    {cv : Nat → I32} (hass : Assumes d cv)
    (hcu : ∀ i0, i0 < d.B + 1 →
      init.read .i32 (d.cu_num_logits.ptr (cu_num_logitsIdx d i0)).addr = some (cv i0))
    (E : Env) (c : Ctx) {r : Nat} (hr : r < d.B) (hc : c.pid 0 = r) :
    Safe E (R d) (W d cv r) (fun _ m => Q d cv init r m) init ((model d).body c) := by
  have hr31 : r < 2 ^ 31 := by have := hd.grid_x; omega
  have hBL := block_le hd
  have hpid : tl.program_id c 0 = (IntV.ofNat r : I32) := by rw [tl.program_id, hc]
  simp only [model, Translated.Claims.ExpandIdxMapping.expand_idx_mapping_kernel,
    Translated.Claims.ExpandIdxMapping.gen_expand_idx_mapping_kernel, hpid]
  rw [buf_ptr_add d.cu_num_logits hr31, buf_ptr_succ, buf_ptr_add d.idx_mapping hr31]
  refine safe_load1 (d := .i32) (hcu r (by omega))
    (fun x hx => Or.inl (d.cu_num_logits.span_sub_elems (S := cu_num_logitsElems d)
      ⟨r, by omega, rfl⟩ hx)) ?_
  refine safe_load1 (d := .i32) (hcu (r + 1) (by omega))
    (fun x hx => Or.inl (d.cu_num_logits.span_sub_elems (S := cu_num_logitsElems d)
      ⟨r + 1, by omega, rfl⟩ hx)) ?_
  refine safe_load1_buf d.idx_mapping (hd.idx_mapping_fits r hr) hvi
    (fun x hx => Or.inr (d.idx_mapping.span_sub_elems (S := idx_mappingElems d) ⟨r, hr, rfl⟩ hx))
    fun sv hsv => ?_
  -- the values: `start = cu[r]`, `num_tokens = cnt r`
  obtain ⟨hs0, -⟩ := cu_bound hass (r := r) (by omega)
  obtain ⟨hn0, hn1⟩ := hass.counts r hr
  have hcnt : cnt d cv r = cu d cv (r + 1) - cu d cv r := rfl
  have hnum : (cv (r + 1) - cv r).toInt = cnt d cv r := by
    have hfit : IntV.SFits 32 ((cv (r + 1)).toInt - (cv r).toInt) := by
      have : (cv (r + 1)).toInt - (cv r).toInt = cnt d cv r := rfl
      rw [this]; exact IntV.I32.sfits_of_nonneg hn0 (by omega)
    rw [IntV.toInt_sub rfl rfl hfit]; rfl
  -- the stores: lane `i` is element `cu[r] + i`, enabled when `i < cnt r`
  let s0 : Nat := (cu d cv r).toNat
  have hs0' : (s0 : Int) = (cv r).toInt := Int.toNat_of_nonneg hs0
  let g : Idx [d.BLOCK] → Nat := fun i => s0 + i.1.val
  let en : Idx [d.BLOCK] → Bool := fun i => decide ((i.1.val : Int) < cnt d cv r)
  have hl : ∀ i : Fin d.BLOCK, ((tl.arange 0 d.BLOCK).get (i, ())).toInt = ((i : Nat) : Int) :=
    fun i => IntV.I32.toInt_tl_arange (n := d.BLOCK) (by omega) i
  have hmask : ∀ i, (Tensor.lt (tl.arange 0 d.BLOCK)
      (bc (cv (r + 1) - cv r) : Tensor [d.BLOCK] I32)).get i = en i := by
    rintro ⟨i, ⟨⟩⟩
    show IntV.lt ((tl.arange 0 d.BLOCK).get (i, ())) (cv (r + 1) - cv r) = en (i, ())
    rw [IntV.lt_eq, hnum, hl i]
  have hc : cnt d cv r = (cv (r + 1)).toInt - (cv r).toInt := rfl
  have hg : ∀ i, ((g i : Nat) : Int) = (cv r).toInt + ((i.1 : Nat) : Int) := by
    intro i; simp only [g]; push_cast; rw [hs0']
  have hseg : ∀ i, en i = true → g i ∈ seg d cv r := by
    intro i hi
    have hi' : ((i.1 : Nat) : Int) < cnt d cv r := by simpa [en] using hi
    have := hg i
    refine ⟨?_, ?_⟩ <;> simp only [cu] <;> omega
  have himg : Buf.img g en ⊆ seg d cv r := by
    rintro _ ⟨i, hi, rfl⟩; exact hseg i hi
  have hinj : ∀ i j, en i = true → en j = true → g i = g j → i = j := by
    rintro ⟨i, ⟨⟩⟩ ⟨j, ⟨⟩⟩ _ _ h
    have h2 : s0 + (i : Nat) = s0 + (j : Nat) := h
    exact Prod.ext (Fin.ext (by dsimp only; omega)) rfl
  have hptr : ∀ {d' : DType} (b : Buf d') i, en i = true →
      ((b.ptr 0 + cv r) + tl.arange 0 d.BLOCK).get i = b.ptr (g i : Int) := by
    rintro d' b ⟨i, ⟨⟩⟩ _
    show (b.ptr 0 + cv r).offset (((tl.arange 0 d.BLOCK).get (i, ())).toInt) = _
    rw [Ptr.add_int, Buf.ptr_offset, Buf.ptr_offset, hl i]
    simp only [g]
    push_cast
    rw [hs0']
    ring_nf
  have hWe : d.expanded_idx_mapping.elems (Buf.img g en) ⊆ W d cv r :=
    Set.subset_union_of_subset_left (d.expanded_idx_mapping.elems_mono himg) _
  refine safe_store_buf d.expanded_idx_mapping
    (Buf.addrs_of_get d.expanded_idx_mapping hmask (hptr d.expanded_idx_mapping))
    (fun i hi => hd.expanded_idx_mapping_fits _ (seg_lt hass hr _ (hseg i hi))) hinj hve hWe
    fun m1 hm1 hfr1 hpres1 => ?_
  refine safe_last ?_
  have hdisj : Disjoint (d.expanded_idx_mapping.elems (seg d cv r))
      (d.expanded_local_pos.elems (seg d cv r)) :=
    hd.expanded_idx_mapping_expanded_local_pos_disj.mono
      (d.expanded_idx_mapping.elems_mono (seg_sub_eidx hass hr))
      (d.expanded_local_pos.elems_mono (seg_sub_epos hass hr))
  have hWp : d.expanded_local_pos.elems (Buf.img g en) ⊆
      W d cv r \ d.expanded_idx_mapping.elems (Buf.img g en) := by
    intro x hx
    have hx' := d.expanded_local_pos.elems_mono himg hx
    refine ⟨Or.inr hx', fun hx2 => ?_⟩
    exact Set.disjoint_left.mp hdisj (d.expanded_idx_mapping.elems_mono himg hx2) hx'
  have hvp1 : d.expanded_local_pos.Valid m1 :=
    Buf.valid_of_agree hvp fun x hx => hpres1 x (hvp.2.2.2 x hx)
  refine safe_store_buf d.expanded_local_pos
    (Buf.addrs_of_get d.expanded_local_pos hmask (hptr d.expanded_local_pos))
    (fun i hi => hd.expanded_local_pos_fits _ (seg_lt hass hr _ (hseg i hi))) hinj hvp1 hWp
    fun m2 hm2 hfr2 _ => safe_ret ?_
  -- what the program leaves
  intro j hj
  have hj1 : (cv r).toInt ≤ (j : Int) := hj.1
  have hj2 : (j : Int) < (cv (r + 1)).toInt := hj.2
  have hjs : s0 ≤ j := by omega
  have hjl : j - s0 < d.BLOCK := by omega
  let i : Idx [d.BLOCK] := (⟨j - s0, hjl⟩, ())
  have hgi : g i = j := by simp only [g, i]; omega
  have hjv : (((j - s0 : Nat)) : Int) = (j : Int) - (cv r).toInt := by
    push_cast [Nat.cast_sub hjs]; rw [hs0']
  have hei : en i = true := by
    simp only [en, i, decide_eq_true_eq]
    rw [hjv]; omega
  refine ⟨⟨sv, hsv, ?_⟩, ⟨(tl.arange 0 d.BLOCK).get i, ?_, ?_⟩⟩
  · have h1 : m1.read .i64 (d.expanded_idx_mapping.ptr (j : Int)).addr = some sv := by
      have := hm1 i hei
      rw [hgi] at this
      exact this
    rw [← h1]
    refine Mem.read_congr fun x hx => hfr2 x fun hx2 => ?_
    have hx1 : x ∈ d.expanded_idx_mapping.elems (seg d cv r) :=
      d.expanded_idx_mapping.span_sub_elems hj hx
    exact Set.disjoint_left.mp hdisj hx1 (d.expanded_local_pos.elems_mono himg hx2)
  · have h2 := hm2 i hei
    rw [hgi] at h2
    exact h2
  · show ((tl.arange 0 d.BLOCK).get (⟨j - s0, hjl⟩, ())).toInt = _
    rw [hl, hjv]; rfl

/-! ## The launch -/

theorem launch_size (d : Inst) : (launch d).size = d.B := Launch.size_grid1 _ _ _

theorem launch_pid (d : Inst) (i : Fin (launch d).size) : ((launch d).ctx i).pid 0 = (i : Nat) := by
  have hi : (i : Nat) < d.B := lt_of_lt_of_eq i.isLt (launch_size d)
  simp [Launch.ctx, launch, Launch.grid1, Nat.mod_eq_of_lt hi]

theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid :=
  Launch.valid_grid1 hd.grid_x hd.blocks

/-- A byte of element `j` of a buffer that lies in the footprint of the elements `S` puts `j`
in `S`. -/
theorem mem_of_span_elems {d' : DType} (b : Buf d') {S : Set Nat} {j : Nat} {z : Int}
    (hz : z ∈ Mem.span d' (b.ptr (j : Int)).addr) (h : z ∈ b.elems S) : j ∈ S := by
  obtain ⟨j', hj', hz'⟩ := h
  by_contra hjS
  have hne : (j : Int) ≠ (j' : Int) := by
    intro h; apply hjS; have : j = j' := by exact_mod_cast h
    rw [this]; exact hj'
  exact Set.disjoint_left.mp (b.span_disjoint hne) hz hz'

/-- A byte of element `j` of `b` lies in no program's footprint when `j` is in no segment and
the other output shares no byte with `b`'s elements. -/
theorem not_mem_W {d : Inst} (hd : d.ok) {cv : Nat → I32} (hass : Assumes d cv)
    {r : Nat} (hr : r < d.B) {j : Nat} (hjL : j < d.L) (hs : j ∉ seg d cv r) :
    (∀ z ∈ Mem.span .i64 (d.expanded_idx_mapping.ptr (j : Int)).addr, z ∉ W d cv r) ∧
    (∀ z ∈ Mem.span .i32 (d.expanded_local_pos.ptr (j : Int)).addr, z ∉ W d cv r) := by
  have hdisj := hd.expanded_idx_mapping_expanded_local_pos_disj
  refine ⟨fun z hz hW => ?_, fun z hz hW => ?_⟩
  · rcases hW with h | h
    · exact hs (mem_of_span_elems _ hz h)
    · have h1 : z ∈ d.expanded_idx_mapping.elems (expanded_idx_mappingElems d) :=
        d.expanded_idx_mapping.span_sub_elems (S := expanded_idx_mappingElems d) ⟨j, hjL, rfl⟩ hz
      exact Set.disjoint_left.mp hdisj h1 (d.expanded_local_pos.elems_mono (seg_sub_epos hass hr) h)
  · rcases hW with h | h
    · have h1 : z ∈ d.expanded_local_pos.elems (expanded_local_posElems d) :=
        d.expanded_local_pos.span_sub_elems (S := expanded_local_posElems d) ⟨j, hjL, rfl⟩ hz
      exact Set.disjoint_left.mp hdisj (d.expanded_idx_mapping.elems_mono (seg_sub_eidx hass hr) h) h1
    · exact hs (mem_of_span_elems _ hz h)

/-- **The claim.** Each program is safe on its own segment (`safe_program`); the segments are
disjoint from each other and from the inputs, and together they give `Post`. -/
theorem main : claim.Holds := by
  intro P _ (d : Inst) hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  obtain ⟨hvi, hve, hvp, hvc, cv, hcu, hass⟩ := hpre
  have hlt : ∀ i : Fin (launch d).size, (i : Nat) < d.B :=
    fun i => lt_of_lt_of_eq i.isLt (launch_size d)
  refine correct_of_safe (fun _ => R d) (fun i => W d cv i) (fun i m => Q d cv init i m)
    (launch_valid hd) (fun i => ?_) ?_ ?_ ?_
  · exact safe_program hd hvi hve hvp hass hcu _ _ (hlt i) (launch_pid d i)
  · intro i j hij
    have hij' : (i : Nat) ≠ j := fun h => hij (Fin.ext h)
    exact Disjoint.union_right (W_disjoint_R hd hass (hlt i))
      (W_disjoint_W hd hass (hlt i) (hlt j) hij')
  · intro i
    exact (W_disjoint_R hd hass (hlt i)).symm
  · intro fin hloc hfr
    -- what each program left, read in the final memory
    have hfinal : ∀ r, r < d.B → ∀ j ∈ seg d cv r,
        (∃ v, init.read .i64 (d.idx_mapping.ptr (r : Int)).addr = some v ∧
          fin.read .i64 (d.expanded_idx_mapping.ptr (j : Int)).addr = some v) ∧
        ∃ w : I32, fin.read .i32 (d.expanded_local_pos.ptr (j : Int)).addr = some w ∧
          w.toInt = (j : Int) - cu d cv r := by
      intro r hr j hjs
      obtain ⟨m, hQ, hagree⟩ := hloc ⟨r, by rw [launch_size]; exact hr⟩
      obtain ⟨⟨v, hv, hm⟩, w, hw, hwv⟩ := hQ j hjs
      refine ⟨⟨v, hv, ?_⟩, w, ?_, hwv⟩
      · rw [Mem.read_congr fun x hx =>
          hagree x (Or.inr (Or.inl (d.expanded_idx_mapping.span_sub_elems hjs hx)))]
        exact hm
      · rw [Mem.read_congr fun x hx =>
          hagree x (Or.inr (Or.inr (d.expanded_local_pos.span_sub_elems hjs hx)))]
        exact hw
    -- every element of both outputs reads as some value in `fin`
    have hrdE : ∀ j, j < d.L → ∃ w, fin.read .i64 (d.expanded_idx_mapping.ptr (j : Int)).addr = some w := by
      intro j hj
      by_cases hs : ∃ r, ∃ hr : r < d.B, j ∈ seg d cv r
      · obtain ⟨r, hr, hjs⟩ := hs
        obtain ⟨⟨v, -, hm⟩, -⟩ := hfinal r hr j hjs
        exact ⟨v, hm⟩
      · push Not at hs
        obtain ⟨v, hv⟩ := d.expanded_idx_mapping.read_some hve (hd.expanded_idx_mapping_fits j hj)
        refine ⟨v, ?_⟩
        rw [Mem.read_congr fun x hx => hfr x (fun i => (not_mem_W hd hass (hlt i) hj (hs i (hlt i))).1 x hx)]
        exact hv
    have hrdP : ∀ j, j < d.L → ∃ w, fin.read .i32 (d.expanded_local_pos.ptr (j : Int)).addr = some w := by
      intro j hj
      by_cases hs : ∃ r, ∃ hr : r < d.B, j ∈ seg d cv r
      · obtain ⟨r, hr, hjs⟩ := hs
        obtain ⟨-, w, hw, -⟩ := hfinal r hr j hjs
        exact ⟨w, hw⟩
      · push Not at hs
        obtain ⟨v, hv⟩ := d.expanded_local_pos.read_some hvp (hd.expanded_local_pos_fits j hj)
        refine ⟨v, ?_⟩
        rw [Mem.read_congr fun x hx => hfr x (fun i => (not_mem_W hd hass (hlt i) hj (hs i (hlt i))).2 x hx)]
        exact hv
    choose! ev hev using hrdE
    choose! pv hpv using hrdP
    -- the initial values of `idx_mapping`
    have hrdi : ∀ i, i < d.B → ∃ v, init.read .i64 (d.idx_mapping.ptr (i : Int)).addr = some v :=
      fun i hi => d.idx_mapping.read_some hvi (hd.idx_mapping_fits i hi)
    choose! iv hiv using hrdi
    refine ⟨iv, ev, pv, cv, fun i hi => hiv i hi, fun i hi => hev i hi, fun i hi => hpv i hi, hcu,
      ⟨?_, ?_⟩, ?_⟩
    · intro r hr j hj
      obtain ⟨hc0, -⟩ := cu_bound hass (r := r) (by omega)
      have hjs : Int.toNat (cu d cv r + (j : ℤ)) ∈ seg d cv r := by
        have : (j : Int) < cnt d cv r := by omega
        simp only [cnt] at this
        exact ⟨by omega, by omega⟩
      obtain ⟨⟨v, hv, hm⟩, -⟩ := hfinal r hr _ hjs
      have hvv : v = iv r := Option.some.inj (hv.symm.trans (hiv r hr))
      have hjL := seg_lt hass hr _ hjs
      exact (Option.some.inj ((hev _ hjL).symm.trans hm)).trans hvv
    · intro r hr j hj
      obtain ⟨hc0, -⟩ := cu_bound hass (r := r) (by omega)
      have hjs : Int.toNat (cu d cv r + (j : ℤ)) ∈ seg d cv r := by
        have : (j : Int) < cnt d cv r := by omega
        simp only [cnt] at this
        exact ⟨by omega, by omega⟩
      obtain ⟨-, w, hw, hwv⟩ := hfinal r hr _ hjs
      have hjL := seg_lt hass hr _ hjs
      have hww : pv _ = w := Option.some.inj ((hpv _ hjL).symm.trans hw)
      rw [hww, hwv]
      omega
    · intro z hz
      refine hfr z fun i hzi => hz ?_
      rcases hzi with h | h
      · exact Or.inl (d.expanded_idx_mapping.elems_mono (fun j hj => seg_writes hass (hlt i) hj) h)
      · exact Or.inr (d.expanded_local_pos.elems_mono (fun j hj => seg_writes hass (hlt i) hj) h)

end Claims.ExpandIdxMapping
