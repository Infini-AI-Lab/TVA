import Proof.Basic

/-!
# `write_req_to_token_pool_i32`: the footprints do not meet

Every read footprint lies in the tensors' elements, which share no byte with the table's tensor
(the generated `*_disj`); every write footprint lies in the table's tensor; and two programs that
write use distinct rows, each written only within its first `seq_lens[b] ≤ max_context_len`
elements.
-/

namespace Claims.WriteReqToTokenPool

open TVA

/-- A window inside one row of the table lies in the table's tensor. -/
theorem win_sub_elems {d : Inst} {r p L : Int} (hr : 0 < L → 0 ≤ r ∧ r < d.rows) (hp : 0 ≤ p)
    (hpL : p + L ≤ d.max_context_len) :
    win (r * (d.max_context_len : Int) + p) L ⊆ req_to_tokenElems d := by
  rintro e ⟨o, ho, he⟩
  have hL : 0 < L := lt_of_le_of_lt (by positivity) ho
  obtain ⟨hr0, hr1⟩ := hr hL
  refine ⟨r.toNat, p.toNat + o, by omega, by omega, ?_⟩
  have e1 : (r.toNat : Int) = r := Int.toNat_of_nonneg hr0
  have e2 : (p.toNat : Int) = p := Int.toNat_of_nonneg hp
  have : (e : Int) = ((r.toNat * d.max_context_len + (p.toNat + o) : Nat) : Int) := by
    push_cast; rw [e1, e2]; linarith
  exact_mod_cast this

/-- A program's write footprint lies in the table's tensor. -/
theorem W_sub_tbl {d : Inst} {init : Mem} (hpre : Pre d init) {b : Nat} (hb : b < d.bs) :
    W d init b ⊆ tbl d := by
  obtain ⟨-, -, hsm, hr⟩ := req_facts hpre hb
  refine d.req_to_token.elems_mono ?_
  have := win_sub_elems (d := d) (r := rpi d init b) (p := 0) (L := seq d init b) hr le_rfl
    (by linarith)
  simpa [rowElems] using this

/-- A program's read footprint shares no byte with the table's tensor. -/
theorem R_disj_tbl {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {b : Nat}
    (hb : b < d.bs) : Disjoint (tbl d) (R d init b) := by
  have hcb := (cum_bounds hpre b hb.le).1
  simp only [R, tbl]
  refine Disjoint.union_right (Disjoint.union_right (Disjoint.union_right (Disjoint.union_right
    (Disjoint.union_right (Disjoint.union_right ?_ ?_) ?_) ?_) ?_) ?_) ?_
  · exact hd.req_to_token_req_pool_indices_disj.mono_right (d.req_pool_indices.elems_mono (S := {b}) (T := req_pool_indicesElems d)
      fun j (hj : j ∈ ({b} : Set Nat)) => ⟨j, by rw [Set.mem_singleton_iff.mp hj]; exact hb, rfl⟩)
  · exact hd.req_to_token_prefix_pointers_disj.mono_right (d.prefix_pointers.elems_mono (S := {b}) (T := prefix_pointersElems d)
      fun j (hj : j ∈ ({b} : Set Nat)) => ⟨j, by rw [Set.mem_singleton_iff.mp hj]; exact hb, rfl⟩)
  · exact hd.req_to_token_prefix_lens_disj.mono_right (d.prefix_lens.elems_mono (S := {b}) (T := prefix_lensElems d)
      fun j (hj : j ∈ ({b} : Set Nat)) => ⟨j, by rw [Set.mem_singleton_iff.mp hj]; exact hb, rfl⟩)
  · exact hd.req_to_token_seq_lens_disj.mono_right (d.seq_lens.elems_mono (S := {b}) (T := seq_lensElems d)
      fun j (hj : j ∈ ({b} : Set Nat)) => ⟨j, by rw [Set.mem_singleton_iff.mp hj]; exact hb, rfl⟩)
  · exact hd.req_to_token_extend_lens_disj.mono_right (d.extend_lens.elems_mono (S := {i | i < b}) (T := extend_lensElems d)
      fun j (hj : j < b) => ⟨j, by omega, rfl⟩)
  · by_cases hp : pre d init b ≤ 0
    · rw [win_empty hp]; simp [Buf.elems]
    · push Not at hp
      obtain ⟨hpl, -, -⟩ := prefix_facts hd hpre hb hp
      have hplen : d.plen b > 0 := by omega
      exact (hd.req_to_token_prefixT_disj b hb hplen).mono_right ((d.prefixT b).elems_mono (S := win 0 (pre d init b)) (T := prefixTElems d b)
        fun j ⟨o, ho, he⟩ => ⟨o, by omega, by simp only [prefixTIdx]; omega⟩)
  · refine hd.req_to_token_out_cache_loc_disj.mono_right (d.out_cache_loc.elems_mono (S := win (cumM d init b) (seq d init b - pre d init b)) (T := out_cache_locElems d) ?_)
    rintro j ⟨o, ho, he⟩
    have := window_facts hpre hb
    exact ⟨j, by omega, rfl⟩

/-- Programs read nothing they write. -/
theorem R_disj_W {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {b : Nat}
    (hb : b < d.bs) : Disjoint (R d init b) (W d init b) :=
  ((R_disj_tbl hd hpre hb).mono_left (W_sub_tbl hpre hb)).symm

/-- Two distinct programs write disjoint elements of the table. -/
theorem W_disj_W {d : Inst} {init : Mem} (hpre : Pre d init) {b c : Nat} (hb : b < d.bs)
    (hc : c < d.bs) (hbc : b ≠ c) : Disjoint (W d init b) (W d init c) := by
  by_cases hsb : seq d init b ≤ 0
  · simp only [W, rowElems, win_empty hsb, Buf.elems]; simp
  by_cases hsc : seq d init c ≤ 0
  · simp only [W, rowElems, win_empty hsc, Buf.elems]; simp
  push Not at hsb hsc
  have hne := rows_facts hpre hb hc hbc hsb hsc
  obtain ⟨-, -, hsmb, hrb0⟩ := req_facts hpre hb
  obtain ⟨-, -, hsmc, hrc0⟩ := req_facts hpre hc
  have hrb0 := (hrb0 hsb).1
  have hrc0 := (hrc0 hsc).1
  refine d.req_to_token.elems_disjoint (Set.disjoint_left.mpr ?_)
  rintro e ⟨o, ho, he⟩ ⟨o', ho', he'⟩
  have h0 : (0 : Int) ≤ o := by positivity
  have h0' : (0 : Int) ≤ o' := by positivity
  rcases lt_or_gt_of_ne hne with h | h
  · have : rpi d init b + 1 ≤ rpi d init c := h
    nlinarith
  · have : rpi d init c + 1 ≤ rpi d init b := h
    nlinarith

end Claims.WriteReqToTokenPool
