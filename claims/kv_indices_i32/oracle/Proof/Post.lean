import Proof.Basic

/-!
# `kv_indices_i32`: The postcondition from the programs' results.
-/

namespace Claims.KvIndices

open TVA

/-- The programs' windows give `Post`: each output element is the table entry, and every other byte is unchanged. -/
theorem post_of_aux {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {fin : Mem}
    (hloc : ∀ i : Fin (launch d).size,
      ∃ m, Q d init (i : Nat) m ∧ ∀ x ∈ R d init (i : Nat) ∪ W d init (i : Nat), fin x = m x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ W d init (i : Nat)) → fin x = init x) :
    Post d init fin := by
  have hrt := (pre_rt hpre)
  have hrp := (pre_rp hpre)
  have hsl := (pre_sl hpre)
  have hkp := (pre_kp hpre)
  have hko := (pre_ko hpre)
  have hst := (pre_st hpre)
  let pr : Nat → I32 := fun i => (init.read .i32 (d.req_to_token.ptr (i : Int)).addr).getD 0
  let pf : Nat → I32 := fun i => (fin.read .i32 (d.kv_indices.ptr (i : Int)).addr).getD 0
  -- the windows' values, read back
  have hwin : ∀ b, b < d.bs → ∀ j : Nat, (j : Int) < slenI d init b →
      ∃ v : I32, init.read .i32 (d.req_to_token.ptr
          (rpiI d init b * (d.max_context_len : Int) + sidxI d init b + (j : Int))).addr = some v ∧
        fin.read .i32 (d.kv_indices.ptr (indI d init b + (j : Int))).addr = some v := by
    intro b hb j hj
    have hbs : b < (launch d).size := by rw [launch_size]; exact hb
    obtain ⟨m, hQ, hag⟩ := hloc ⟨b, hbs⟩
    have hQb : Q d init b m := hQ
    have hagb : ∀ x ∈ R d init b ∪ W d init b, fin x = m x := hag
    obtain ⟨-, hw⟩ := req_ok hd hpre hb |> fun h => (⟨h.1, h.2.2.2.2⟩ : _ ∧ _)
    set K : Int := rpiI d init b * (d.max_context_len : Int) + sidxI d init b + (j : Int) with hK
    have hK0 : 0 ≤ K := (hw j hj).1
    have hKlen : K < (d.req_to_token.len : Int) := (hw j hj).2
    have hcast : (K.toNat : Int) = K := Int.toNat_of_nonneg hK0
    have hkn : K.toNat < d.req_to_token.len := by
      have h2 : (K.toNat : Int) < (d.req_to_token.len : Int) := by rw [hcast]; exact hKlen
      omega
    obtain ⟨v, hv⟩ := Buf.read_some d.req_to_token hrt (i := K.toNat) hkn
    have hvK : init.read .i32 (d.req_to_token.ptr K).addr = some v := by
      simpa only [hcast] using hv
    have hind0 : 0 ≤ indI d init b := (ind_rng hd hpre (b := b) (le_of_lt hb)).1
    have hj0 : (0 : Int) ≤ (j : Int) := Int.natCast_nonneg j
    have hsum0 : 0 ≤ indI d init b + (j : Int) := by linarith
    have hjeq : (((indI d init b + (j : Int)).toNat : Nat) : Int) = indI d init b + (j : Int) :=
      Int.toNat_of_nonneg hsum0
    have hfin : fin.read .i32 (d.kv_indices.ptr (indI d init b + (j : Int))).addr =
        m.read .i32 (d.kv_indices.ptr (indI d init b + (j : Int))).addr := by
      apply Mem.read_congr
      intro x hx
      refine hagb x (Or.inr ?_)
      exact ⟨(indI d init b + (j : Int)).toNat, ⟨j, hj, hjeq⟩, by simpa only [hjeq] using hx⟩
    refine ⟨v, hvK, ?_⟩
    rw [hfin, hQb j hj]
    simpa only [hK] using hvK
  have hmem : ∀ b, b < d.bs → ∀ j : Nat, (j : Int) < slenI d init b →
      (indI d init b + (j : Int)).toNat < d.kv_total := by
    intro b hb j hj
    have hs := ind_step hd hpre hb
    have hle := (ind_tot hd hpre (b := b + 1) (by omega)).2
    have hz := (ind_tot hd hpre (b := b) (by omega)).1
    omega
  refine ⟨pr, pickP d init, pickL d init, pickK d init, pickS d init, pf, ?_, ?_, ?_, ?_, ?_, ?_, ⟨?_⟩, ?_⟩
  · intro i hi
    obtain ⟨v, hv⟩ := Buf.read_some d.req_to_token hrt (hd.req_to_token_fits i hi)
    simp only [req_to_tokenIdx] at hv ⊢
    simp only [pr, hv, Option.getD_some]
  · intro i hi
    obtain ⟨v, hv⟩ := Buf.read_some d.req_pool_indices hrp (hd.req_pool_indices_fits i hi)
    simp only [req_pool_indicesIdx] at hv ⊢
    simp only [pickP, hv, Option.getD_some]
  · intro i hi
    obtain ⟨v, hv⟩ := Buf.read_some d.seq_lens hsl (hd.seq_lens_fits i hi)
    simp only [seq_lensIdx] at hv ⊢
    simp only [pickL, hv, Option.getD_some]
  · intro i hi
    obtain ⟨v, hv⟩ := Buf.read_some d.kv_indptr hkp (hd.kv_indptr_fits i hi)
    simp only [kv_indptrIdx] at hv ⊢
    simp only [pickK, hv, Option.getD_some]
  · intro hs i hi
    obtain ⟨v, hv⟩ := Buf.read_some d.kv_start_idx (hst hs) (hd.kv_start_idx_fits hs i hi)
    simp only [kv_start_idxIdx] at hv ⊢
    simp only [pickS, hv, Option.getD_some]
  · -- every element of the output reads back
    intro i hi
    have hfi : fin.read .i32 (d.kv_indices.ptr (i : Int)).addr ≠ none := by
      by_cases hw : ∃ b, b < d.bs ∧ ∃ j : Nat, (j : Int) < slenI d init b ∧
          i = (indI d init b + (j : Int)).toNat
      · obtain ⟨b, hb, j, hj, rfl⟩ := hw
        obtain ⟨v, -, hv⟩ := hwin b hb j hj
        have hc : (((indI d init b + (j : Int)).toNat : Nat) : Int) = indI d init b + (j : Int) :=
          Int.toNat_of_nonneg (by have := (ind_rng hd hpre (b := b) (le_of_lt hb)).1; omega)
        rw [hc, hv]
        simp
      · have hnw : ∀ i' : Fin (launch d).size, ∀ x ∈ Mem.span .i32 (d.kv_indices.ptr (i : Int)).addr,
            x ∉ W d init (i' : Nat) := by
          intro i' x hx hxW
          obtain ⟨j', ⟨p, hp, hj'⟩, hx'⟩ := hxW
          have hib : (i' : Nat) < d.bs := lt_of_lt_of_eq i'.isLt (launch_size d)
          have hne : (i : Int) ≠ (j' : Int) := by
            intro h
            apply hw
            refine ⟨i', hib, p, hp, ?_⟩
            have h1 : (j' : Int) = indI d init i' + (p : Int) := hj'
            have h2 : (i : Int) = indI d init i' + (p : Int) := by rw [h, h1]
            have h0 := (ind_rng hd hpre (b := i') (le_of_lt hib)).1
            omega
          exact Set.disjoint_left.mp (d.kv_indices.span_disjoint (i := (i : Int)) (j := (j' : Int)) hne) hx hx'
        have hread : fin.read .i32 (d.kv_indices.ptr (i : Int)).addr =
            init.read .i32 (d.kv_indices.ptr (i : Int)).addr :=
          Mem.read_congr fun x hx => hfr x (fun i' => hnw i' x hx)
        obtain ⟨v, hv⟩ := Buf.read_some d.kv_indices hko (hd.kv_indices_fits i hi)
        have hv' : init.read .i32 (d.kv_indices.ptr (i : Int)).addr = some v := hv
        rw [hread, hv']
        simp
    obtain ⟨v, hv⟩ := Option.ne_none_iff_exists'.mp hfi
    simp only [kv_indicesIdx] at hv ⊢
    simp only [pf, hv, Option.getD_some]
  · intro b hb j hj
    have hj' : (j : Int) < slenI d init b := by
      have : (j : Int) < ((Int.toNat (slenI d init b) : Nat) : Int) := by exact_mod_cast hj
      have h2 : (Int.toNat (slenI d init b) : Int) = max (slenI d init b) 0 := Int.toNat_eq_max _
      omega
    obtain ⟨v, hv1, hv2⟩ := hwin b hb j hj'
    have hc1 : (((indI d init b + (j : Int)).toNat : Nat) : Int) = indI d init b + (j : Int) :=
      Int.toNat_of_nonneg (by have := (ind_rng hd hpre (b := b) (le_of_lt hb)).1; omega)
    have hK0 := ((req_ok hd hpre hb).2.2.2.2 j hj').1
    have hc2 : ((Int.toNat (rpiI d init b * (d.max_context_len : Int) + sidxI d init b + (j : Int)) : Nat) : Int) =
        rpiI d init b * (d.max_context_len : Int) + sidxI d init b + (j : Int) := Int.toNat_of_nonneg hK0
    change pf (Int.toNat (indI d init b + (j : Int))) =
      pr (Int.toNat (rpiI d init b * (d.max_context_len : Int) + sidxI d init b + (j : Int)))
    simp only [pf, pr]
    rw [hc1, hc2, hv1, hv2]
  · intro z hz
    refine hfr z ?_
    intro i hzw
    have hib : (i : Nat) < d.bs := Nat.lt_of_lt_of_eq i.isLt (launch_size d)
    refine hz (d.kv_indices.elems_mono (S := outElems d init (i : Nat)) ?_ hzw)
    intro k hk
    obtain ⟨p, hp, hke⟩ := hk
    have hmx := ((pre_picks hpre).ctx_ok (i : Nat) hib).1
    refine ⟨(i : Nat), p, hib, ?_, hp, ?_⟩
    · have : (p : Int) < (d.maxLen : Int) := lt_of_lt_of_le hp hmx
      exact_mod_cast this
    · show k = Int.toNat (indI d init (i : Nat) + (p : Int))
      omega

end Claims.KvIndices
