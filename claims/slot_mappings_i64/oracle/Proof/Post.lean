import Proof.Program

/-!
# `slot_mappings_i64`: the footprints of distinct programs, and `Post`

Programs `(g, b)` and `(g', b')` write the elements `(g, t)` for `t` in `[qsl b, hiB b)`:
distinct groups write distinct rows (`t < N ≤ S`), and the ranges of distinct `b` are disjoint
because `query_start_loc` is nondecreasing. Every program reads elements of the inputs' tensors
only, which the output's tensor does not share. The values of the generated `Post` are read off
the memories (`Buf.val`).
-/

namespace Claims.SlotMappings

open TVA Classical

/-- The ranges of `b < b'` are ordered. -/
theorem hiB_le_qsl {d : Inst} {init : Mem} (hpre : Pre d init) {b b' : Nat} (hbb : b < b')
    (hb' : b' ≤ d.R) : hiB d init b ≤ qsl d init b' := by
  have hb : b < d.R := by omega
  simp only [hiB, hb, ite_true]
  exact qsl_mono hpre (by omega) hb'

/-- The write footprints of programs `(g, b) ≠ (g', b')` are disjoint. -/
theorem Wp_disjoint {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {g b g' b' : Nat}
    (hb : b ≤ d.R) (hb' : b' ≤ d.R) (hne : g ≠ g' ∨ b ≠ b') :
    Disjoint (Wp d init g b) (Wp d init g' b') := by
  refine Buf.elems_disjoint _ (Set.disjoint_left.mpr ?_)
  rintro j ⟨t, ht1, ht2, rfl⟩ ⟨t', ht1', ht2', hj⟩
  have htN : (t : Int) < d.N := lt_of_lt_of_le ht2 (range_ok hpre hb).2
  have htN' : (t' : Int) < d.N := lt_of_lt_of_le ht2' (range_ok hpre hb').2
  have hS := hd.N_S
  have htS : t < d.S := by omega
  have htS' : t' < d.S := by omega
  have hgg : g = g' := by
    have h1 : (g * d.S + t) / d.S = g := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt htS, zero_add]
    have h2 : (g' * d.S + t') / d.S = g' := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt htS', zero_add]
    rw [← h1, ← h2, hj]
  subst hgg
  have htt : t = t' := by omega
  subst htt
  have hbb : b ≠ b' := by rcases hne with h | h; exact absurd rfl h; exact h
  rcases Nat.lt_or_gt_of_ne hbb with h | h
  · have := hiB_le_qsl hpre h hb'; omega
  · have := hiB_le_qsl hpre h hb; omega

/-- A program's write footprint lies in the output's tensor. -/
theorem Wp_sub_outT {d : Inst} {init : Mem} (hpre : Pre d init) {g b : Nat}
    (hg : g < d.G) (hb : b ≤ d.R) : Wp d init g b ⊆ outT d :=
  d.slot_mappings.elems_mono (tok_sub hg (range_ok hpre hb).2)

/-- The output's tensor shares no byte with an input's tensor. -/
theorem Rall_disjoint {d : Inst} (hd : d.ok) : Disjoint (outT d) (Rall d) := by
  simp only [Rall, Set.disjoint_union_right]
  refine ⟨⟨⟨⟨⟨⟨⟨⟨hd.slot_mappings_idx_mapping_disj, hd.slot_mappings_query_start_loc_disj⟩,
    hd.slot_mappings_positions_disj⟩, hd.slot_mappings_block_table_ptrs_disj⟩,
    hd.slot_mappings_block_table_strides_disj⟩, hd.slot_mappings_block_sizes_disj⟩,
    hd.slot_mappings_slot_mapping_enabled_disj⟩, hd.slot_mappings_dcp_sharded_disj⟩, ?_⟩
  refine Set.disjoint_left.mpr fun z hz ⟨g, hg, hzg⟩ => ?_
  exact Set.disjoint_left.mp (hd.slot_mappings_bt_disj g hg) hz hzg

/-- Program `b * G + g` is `(g, b)`. -/
theorem prog_of {d : Inst} (hd : d.ok) {g b : Nat} (hg : g < d.G) (hb : b ≤ d.R) :
    b * d.G + g < (launch d).size ∧ (b * d.G + g) % d.G = g ∧ (b * d.G + g) / d.G = b := by
  have hG := hd.G_pos
  refine ⟨?_, ?_, ?_⟩
  · rw [launch_size]
    have : b * d.G + g < (b + 1) * d.G := by rw [Nat.add_mul]; omega
    have : (b + 1) * d.G ≤ (d.R + 1) * d.G := Nat.mul_le_mul_right _ (by omega)
    rw [Nat.mul_comm d.G]; omega
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hg]
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hg, zero_add]

/-- **The specification** from the programs' results. -/
theorem post_of {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (fin : Mem)
    (hloc : ∀ i : Fin (launch d).size, ∃ m, Qp d init ((i : Nat) % d.G) ((i : Nat) / d.G) m ∧
      ∀ x ∈ Rall d ∪ Wp d init ((i : Nat) % d.G) ((i : Nat) / d.G), fin x = m x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ Wp d init ((i : Nat) % d.G) ((i : Nat) / d.G)) →
      fin x = init x) : Post d init fin := by
  -- the element `(g, t)` of program `(g, b)` reads what that program left
  have hread : ∀ g b (t : Nat), g < d.G → b ≤ d.R → qsl d init b ≤ (t : Int) →
      (t : Int) < hiB d init b → ∃ w : I64,
        fin.read .i64 (d.slot_mappings.ptr ((g * d.S + t : Nat) : Int)).addr = some w ∧
          w.toInt = valI d init g b t := by
    intro g b t hg hb h1 h2
    obtain ⟨hlt, hmod, hdiv⟩ := prog_of hd hg hb
    obtain ⟨m, hQ, hag⟩ := hloc ⟨b * d.G + g, hlt⟩
    simp only [hmod, hdiv] at hQ hag
    obtain ⟨w, hw1, hw2⟩ := hQ t h1 h2
    refine ⟨w, ?_, hw2⟩
    rw [Mem.read_congr fun x hx => hag x (Or.inr ⟨g * d.S + t, ⟨t, h1, h2, rfl⟩, hx⟩)]
    exact hw1
  have hfr' : ∀ x, (∀ g b, g < d.G → b ≤ d.R → x ∉ Wp d init g b) → fin x = init x :=
    fun x hx => hfr x fun i => hx _ _ (prog_lt hd i).1 (by have := (prog_lt hd i).2; omega)
  have hqlen : ∀ b, b < d.R + 1 → b < d.query_start_loc.len := fun b hb => by
    have := hd.query_start_loc_fits b hb; simpa [query_start_locIdx] using this
  refine ⟨idxF d init, qslF d init, posF d init, fun g t => Buf.val fin d.slot_mappings (g * d.S + t),
    btF d init, ?_, ?_, ?_, ?_, ?_, ⟨?_, ?_⟩, ?_⟩
  · intro i0 hi0
    have := hd.idx_mapping_fits i0 hi0
    exact Buf.read_val _ (pre_idx_valid hpre) (by simpa [idx_mappingIdx] using this)
  · intro i0 hi0
    exact Buf.read_val _ (pre_qsl_valid hpre) (hqlen i0 hi0)
  · intro i0 hi0
    have := hd.positions_fits i0 hi0
    exact Buf.read_val _ (pre_pos_valid hpre) (by simpa [positionsIdx] using this)
  · -- every element of the output's tensor can be read in the final memory
    intro g t hg ht
    have hex : ∃ w : I64, fin.read .i64 (d.slot_mappings.ptr ((g * d.S + t : Nat) : Int)).addr = some w := by
      by_cases hcov : ∃ b, b ≤ d.R ∧ qsl d init b ≤ (t : Int) ∧ (t : Int) < hiB d init b
      · obtain ⟨b, hb, h1, h2⟩ := hcov
        obtain ⟨w, hw, -⟩ := hread g b t hg hb h1 h2
        exact ⟨w, hw⟩
      · obtain ⟨v, hv⟩ := d.slot_mappings.read_some (pre_out_valid hpre) (hd.slot_mappings_fits g t hg ht)
        refine ⟨v, ?_⟩
        rw [← hv]
        refine Mem.read_congr fun x hx => hfr' x fun g' b' hg' hb' hxW => ?_
        obtain ⟨e', ⟨t', h1', h2', rfl⟩, hx'⟩ := hxW
        have hne : g' * d.S + t' = g * d.S + t := by
          by_contra hne
          exact Set.disjoint_left.mp (d.slot_mappings.span_disjoint (by exact_mod_cast hne)) hx' hx
        have hN' : t' < d.N := by
          have := (range_ok hpre hb').2
          omega
        obtain ⟨-, rfl⟩ := hd.slot_mappings_inj g' t' g t hg' hN' hg ht hne
        exact hcov ⟨b', hb', h1', h2'⟩
    obtain ⟨w, hw⟩ := hex
    show fin.read .i64 (d.slot_mappings.ptr ((g * d.S + t : Nat) : Int)).addr = some (Buf.val fin d.slot_mappings (g * d.S + t))
    rw [Buf.val_of_read hw]; exact hw
  · intro g r c hg hr hc
    exact Buf.read_val _ (pre_bt_valid hpre hg) (hd.bt_fits g r c hg hr hc)
  · -- the tokens
    intro g hg b hb t ht h1 h2
    obtain ⟨w, hw, hw2⟩ := hread g b t hg hb.le h1 (by simp only [hiB, hb, ite_true]; exact h2)
    show (Buf.val fin d.slot_mappings (g * d.S + t)).toInt = slotV d init g b t
    rw [Buf.val_of_read hw, hw2]
    simp [valI, hb]
  · -- the padding
    intro g hg t ht h1
    obtain ⟨w, hw, hw2⟩ := hread g d.R t hg (le_refl _) h1 (by simp only [hiB, lt_irrefl, ite_false]; exact_mod_cast ht)
    show (Buf.val fin d.slot_mappings (g * d.S + t)).toInt = -1
    rw [Buf.val_of_read hw, hw2]
    simp [valI]
  · -- the frame
    intro z hz
    refine hfr' z fun g b hg hb hzW => hz ?_
    refine d.slot_mappings.elems_mono ?_ hzW
    rintro j ⟨t, h1, h2, rfl⟩
    have h0 := qsl_mono hpre (Nat.zero_le b) hb
    have := (range_ok hpre hb).2
    exact ⟨g, t, hg, by omega, by show (qslF d init 0).toInt ≤ (t : Int); exact le_trans h0 h1, rfl⟩

end Claims.SlotMappings
