import Proof.Basic

/-!
# `kv_indices_i32`: Reads and writes of one program do not meet.
-/

namespace Claims.KvIndices

open TVA

/-- The elements program `b` writes are elements of the `kv_indices` view. -/
theorem outElems_sub {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {b : Nat}
    (hb : b < d.bs) : ∀ k ∈ outElems d init b, k ∈ kv_indicesElems d := by
  rintro k ⟨p, hp, hk⟩
  have hs := ind_step hd hpre hb
  have hle := (ind_tot hd hpre (b := b + 1) (by omega)).2
  have hz := (ind_tot hd hpre (b := b) (by omega)).1
  have hlt : (k : Int) < (d.kv_total : Int) := by omega
  exact ⟨k, by exact_mod_cast hlt, rfl⟩

/-- The elements program `b` reads of the table are elements of the table's view. -/
theorem tabElems_sub {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {b : Nat}
    (hb : b < d.bs) : ∀ k ∈ tabElems d init b, k ∈ req_to_tokenElems d := by
  rintro k ⟨p, hp, hk⟩
  have h := ((req_tab hd hpre hb).2 p hp).2
  have hlt : (k : Int) < (d.table_len : Int) := by omega
  exact ⟨k, by exact_mod_cast hlt, rfl⟩

/-- Request `b < bs` is in each per-request view. -/
theorem mem_bs {d : Inst} {b : Nat} (hb : b < d.bs) :
    b ∈ req_pool_indicesElems d ∧ b ∈ seq_lensElems d ∧ b ∈ kv_start_idxElems d ∧
      b ∈ kv_indptrElems d :=
  ⟨⟨b, hb, rfl⟩, ⟨b, hb, rfl⟩, ⟨b, hb, rfl⟩, ⟨b, by omega, rfl⟩⟩

/-- A program reads nothing it writes: its output window is disjoint from its inputs. -/
theorem R_disj_W_aux {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init)
    (i : Fin (launch d).size) : Disjoint (R d init (i : Nat)) (W d init (i : Nat)) := by
  have hi : (i : Nat) < d.bs := lt_of_lt_of_eq i.isLt (launch_size d)
  have hWs := outElems_sub hd hpre hi
  have hm := mem_bs hi
  have h1 : Disjoint (d.req_pool_indices.elems {(i : Nat)})
      (d.kv_indices.elems (outElems d init (i : Nat))) :=
    (elems_disjoint_view _ _ hd.kv_indices_req_pool_indices_disj hWs
      (fun k hk => by rw [Set.mem_singleton_iff] at hk; subst hk; exact hm.1)).symm
  have h2 : Disjoint (d.kv_indptr.elems {(i : Nat)})
      (d.kv_indices.elems (outElems d init (i : Nat))) :=
    (elems_disjoint_view _ _ hd.kv_indices_kv_indptr_disj hWs
      (fun k hk => by rw [Set.mem_singleton_iff] at hk; subst hk; exact hm.2.2.2)).symm
  have h3 : Disjoint (d.seq_lens.elems {(i : Nat)})
      (d.kv_indices.elems (outElems d init (i : Nat))) :=
    (elems_disjoint_view _ _ hd.kv_indices_seq_lens_disj hWs
      (fun k hk => by rw [Set.mem_singleton_iff] at hk; subst hk; exact hm.2.1)).symm
  have h4 : Disjoint (if d.hasStart = true then d.kv_start_idx.elems {(i : Nat)} else ∅)
      (d.kv_indices.elems (outElems d init (i : Nat))) := by
    by_cases hh : d.hasStart = true
    · rw [ite_eq_left hh]
      exact (elems_disjoint_view _ _ (hd.kv_indices_kv_start_idx_disj hh) hWs
        (fun k hk => by rw [Set.mem_singleton_iff] at hk; subst hk; exact hm.2.2.1)).symm
    · rw [ite_eq_right hh]
      exact Set.empty_disjoint _
  have h5 : Disjoint (d.req_to_token.elems (tabElems d init (i : Nat)))
      (d.kv_indices.elems (outElems d init (i : Nat))) :=
    (elems_disjoint_view _ _ hd.kv_indices_req_to_token_disj hWs
      (tabElems_sub hd hpre hi)).symm
  unfold R W
  simp only [Set.disjoint_union_left]
  exact ⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩

end Claims.KvIndices
