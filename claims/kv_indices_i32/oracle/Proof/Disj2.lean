import Proof.Disj1

/-!
# `kv_indices_i32`: Output windows of distinct programs are disjoint from the others' footprints.
-/

namespace Claims.KvIndices

open TVA

/-- A program's output window is disjoint from every other program's reads and writes. -/
theorem W_disj_aux {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init)
    {i j : Fin (launch d).size} (hij : i ≠ j) :
    Disjoint (W d init (i : Nat)) (R d init (j : Nat) ∪ W d init (j : Nat)) := by
  have hi : (i : Nat) < d.bs := lt_of_lt_of_eq i.isLt (launch_size d)
  have hj : (j : Nat) < d.bs := lt_of_lt_of_eq j.isLt (launch_size d)
  have hne : (i : Nat) ≠ (j : Nat) := fun h => hij (Fin.ext h)
  have hstep : ∀ b, b < d.bs → indI d init b ≤ indI d init (b + 1) := by
    intro b hb
    have h1 := ind_step hd hpre hb
    have h2 := (req_ok hd hpre hb).1
    omega
  have hmono : ∀ a b, a ≤ b → b ≤ d.bs → indI d init a ≤ indI d init b := by
    intro a b hab hb
    refine Nat.le_induction (m := a) (P := fun n _ => n ≤ d.bs → indI d init a ≤ indI d init n)
      ?_ ?_ b hab hb
    · intro _
      exact le_refl _
    · intro n hn ih hbn
      have h1 : indI d init a ≤ indI d init n := ih (by omega)
      have h2 : indI d init n ≤ indI d init (n + 1) := hstep n (by omega)
      omega
  have hout : Disjoint (outElems d init (i : Nat)) (outElems d init (j : Nat)) := by
    rw [Set.disjoint_left]
    rintro k ⟨p, hp, hkp⟩ ⟨q, hq, hkq⟩
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · have hm := hmono ((i : Nat) + 1) (j : Nat) (by omega) (by omega)
      have hs := ind_step hd hpre hi
      have hsl := (req_ok hd hpre hi).1
      omega
    · have hm := hmono ((j : Nat) + 1) (i : Nat) (by omega) (by omega)
      have hs := ind_step hd hpre hj
      have hsl := (req_ok hd hpre hj).1
      omega
  have hsub := outElems_sub hd hpre hi
  have hm := mem_bs hj
  have hA : Disjoint (d.kv_indices.elems (outElems d init (i : Nat)))
      (d.req_pool_indices.elems {(j : Nat)}) :=
    elems_disjoint_view d.kv_indices d.req_pool_indices hd.kv_indices_req_pool_indices_disj hsub
      (fun k hk => by rw [Set.mem_singleton_iff] at hk; subst hk; exact hm.1)
  have hB : Disjoint (d.kv_indices.elems (outElems d init (i : Nat)))
      (d.kv_indptr.elems {(j : Nat)}) :=
    elems_disjoint_view d.kv_indices d.kv_indptr hd.kv_indices_kv_indptr_disj hsub
      (fun k hk => by rw [Set.mem_singleton_iff] at hk; subst hk; exact hm.2.2.2)
  have hC : Disjoint (d.kv_indices.elems (outElems d init (i : Nat)))
      (d.seq_lens.elems {(j : Nat)}) :=
    elems_disjoint_view d.kv_indices d.seq_lens hd.kv_indices_seq_lens_disj hsub
      (fun k hk => by rw [Set.mem_singleton_iff] at hk; subst hk; exact hm.2.1)
  have hD : Disjoint (d.kv_indices.elems (outElems d init (i : Nat)))
      (if d.hasStart = true then d.kv_start_idx.elems {(j : Nat)} else ∅) := by
    split_ifs with hs
    · exact elems_disjoint_view d.kv_indices d.kv_start_idx (hd.kv_indices_kv_start_idx_disj hs) hsub
        (fun k hk => by rw [Set.mem_singleton_iff] at hk; subst hk; exact hm.2.2.1)
    · exact disjoint_bot_right
  have hE : Disjoint (d.kv_indices.elems (outElems d init (i : Nat)))
      (d.req_to_token.elems (tabElems d init (j : Nat))) :=
    elems_disjoint_view d.kv_indices d.req_to_token hd.kv_indices_req_to_token_disj hsub
      (tabElems_sub hd hpre hj)
  have hW : Disjoint (d.kv_indices.elems (outElems d init (i : Nat)))
      (d.kv_indices.elems (outElems d init (j : Nat))) :=
    Buf.elems_disjoint d.kv_indices hout
  rw [Set.disjoint_left]
  intro x hx hr
  simp only [R, Set.mem_union] at hr
  rcases hr with ((((h1 | h2) | h3) | h4) | h5) | h6
  · exact Set.disjoint_left.mp hA hx h1
  · exact Set.disjoint_left.mp hB hx h2
  · exact Set.disjoint_left.mp hC hx h3
  · exact Set.disjoint_left.mp hD hx h4
  · exact Set.disjoint_left.mp hE hx h5
  · exact Set.disjoint_left.mp hW hx h6

end Claims.KvIndices
