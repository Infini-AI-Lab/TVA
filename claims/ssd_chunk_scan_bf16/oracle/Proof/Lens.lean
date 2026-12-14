import Proof.Geom

/-!
# The storages' lengths

The generated `*_fits` conditions say every element of a tensor is inside its storage; the walk uses
the whole-extent forms (the last element's index plus one is at most the length).
-/

namespace Claims.SsdChunkScan.Pf

open TVA

/-- A packed batch has a token. -/
theorem T_pos {d : Inst} (hd : d.ok) : 0 < d.seqlen := by
  have key : ∀ n, 1 ≤ n → n ≤ d.nreq → d.qsl 1 ≤ d.qsl n := by
    intro n hn
    induction n, hn using Nat.le_induction with
    | base => intro _; exact le_rfl
    | succ n hn ih =>
      intro h
      exact (ih (by omega)).trans (hd.qsl_lt n (by omega)).le
  have h1 : d.qsl 0 < d.qsl 1 := hd.qsl_lt 0 hd.nreq_pos
  have h2 := key d.nreq hd.nreq_pos le_rfl
  have := hd.qsl_end
  have := hd.qsl_zero
  omega

theorem last2 (A B : Nat) (hA : 0 < A) (hB : 0 < B) : (A - 1) * B + (B - 1) + 1 = A * B := by
  obtain ⟨a, rfl⟩ : ∃ a, A = a + 1 := ⟨A - 1, by omega⟩
  obtain ⟨b, rfl⟩ : ∃ b, B = b + 1 := ⟨B - 1, by omega⟩
  simp only [Nat.add_sub_cancel]; ring

theorem last3 (A B C : Nat) (hA : 0 < A) (hB : 0 < B) (hC : 0 < C) :
    (A - 1) * (B * C) + (B - 1) * C + (C - 1) + 1 = A * (B * C) := by
  obtain ⟨a, rfl⟩ : ∃ a, A = a + 1 := ⟨A - 1, by omega⟩
  obtain ⟨b, rfl⟩ : ∃ b, B = b + 1 := ⟨B - 1, by omega⟩
  obtain ⟨c, rfl⟩ : ∃ c, C = c + 1 := ⟨C - 1, by omega⟩
  simp only [Nat.add_sub_cancel]; ring

theorem last4 (A B C E : Nat) (hA : 0 < A) (hB : 0 < B) (hC : 0 < C) (hE : 0 < E) :
    (A - 1) * ((B * C) * E) + (B - 1) * (C * E) + (C - 1) * E + (E - 1) + 1 = A * (B * (C * E)) := by
  obtain ⟨a, rfl⟩ : ∃ a, A = a + 1 := ⟨A - 1, by omega⟩
  obtain ⟨b, rfl⟩ : ∃ b, B = b + 1 := ⟨B - 1, by omega⟩
  obtain ⟨c, rfl⟩ : ∃ c, C = c + 1 := ⟨C - 1, by omega⟩
  obtain ⟨e, rfl⟩ : ∃ e, E = e + 1 := ⟨E - 1, by omega⟩
  simp only [Nat.add_sub_cancel]; ring

theorem cs_pos' {d : Inst} (hd : d.ok) : 0 < d.chunk := geom_cs_pos hd

theorem nc_pos' {d : Inst} (hd : d.ok) : 0 < d.nc := by
  have := T_pos hd
  have := cs_pos' hd
  rw [hd.nc_eq]
  exact Nat.div_pos (by omega) (by omega)

theorem cb_len {d : Inst} (hd : d.ok) : d.nc * (d.ngroups * (d.chunk * d.chunk)) ≤ d.cb.len := by
  have hc := cs_pos' hd; have hn := nc_pos' hd
  have h := hd.cb_fits (d.nc - 1) (d.ngroups - 1) (d.chunk - 1) (d.chunk - 1) (by omega)
    (by have := hd.groups_pos; omega) (by omega) (by omega)
  have e := last4 d.nc d.ngroups d.chunk d.chunk hn hd.groups_pos hc hc
  unfold _root_.Claims.SsdChunkScan.cbIdx at h
  omega

theorem x_len {d : Inst} (hd : d.ok) : (d.seqlen - 1) * d.xT + d.nheads * d.headdim ≤ d.x.len := by
  have hT := T_pos hd
  have h := hd.x_fits (d.seqlen - 1) (d.nheads - 1) (d.headdim - 1) (by omega)
    (by have := hd.nheads_pos; omega) (by have := hd.headdim_pos; omega)
  have e := last2 d.nheads d.headdim hd.nheads_pos hd.headdim_pos
  unfold xIdx at h
  omega

theorem dt_len {d : Inst} (hd : d.ok) : d.nheads * (d.nc * d.chunk) ≤ d.dt.len := by
  have hc := cs_pos' hd; have hn := nc_pos' hd
  have h := hd.dt_fits (d.nheads - 1) (d.nc - 1) (d.chunk - 1) (by have := hd.nheads_pos; omega)
    (by omega) (by omega)
  have e := last3 d.nheads d.nc d.chunk hd.nheads_pos hn hc
  unfold dtIdx at h
  omega

theorem dA_len {d : Inst} (hd : d.ok) : d.nheads * (d.nc * d.chunk) ≤ d.dA.len := by
  have hc := cs_pos' hd; have hn := nc_pos' hd
  have h := hd.dA_fits (d.nheads - 1) (d.nc - 1) (d.chunk - 1) (by have := hd.nheads_pos; omega)
    (by omega) (by omega)
  have e := last3 d.nheads d.nc d.chunk hd.nheads_pos hn hc
  unfold dAIdx at h
  omega

theorem seq_len {d : Inst} (hd : d.ok) : d.seqlen ≤ d.seq_idx.len := by
  have hT := T_pos hd
  have h := hd.seq_idx_fits (d.seqlen - 1) (by omega)
  unfold seq_idxIdx at h
  omega

theorem C_len {d : Inst} (hd : d.ok) : (d.seqlen - 1) * d.cT + d.ngroups * d.dstate ≤ d.C.len := by
  have hT := T_pos hd
  have h := hd.C_fits (d.seqlen - 1) (d.ngroups - 1) (d.dstate - 1) (by omega)
    (by have := hd.groups_pos; omega) (by have := hd.dstate_pos; omega)
  have e := last2 d.ngroups d.dstate hd.groups_pos hd.dstate_pos
  unfold CIdx at h
  omega

theorem states_len {d : Inst} (hd : d.ok) : d.nc * (d.nheads * PN d) ≤ d.states.len := by
  have hn := nc_pos' hd
  have h := hd.states_fits (d.nc - 1) (d.nheads - 1) (d.headdim - 1) (d.dstate - 1) (by omega)
    (by have := hd.nheads_pos; omega) (by have := hd.headdim_pos; omega)
    (by have := hd.dstate_pos; omega)
  have e := last4 d.nc d.nheads d.headdim d.dstate hn hd.nheads_pos hd.headdim_pos hd.dstate_pos
  unfold statesIdx at h
  unfold PN
  omega

theorem D_len {d : Inst} (hd : d.ok) : d.nheads ≤ d.D.len := by
  have h := hd.D_fits (d.nheads - 1) (by have := hd.nheads_pos; omega)
  unfold DIdx at h
  have := hd.nheads_pos
  omega

theorem init_len {d : Inst} (hd : d.ok) (hI : d.hasInit = true) :
    d.nreq * (d.nheads * PN d) ≤ d.initst.len := by
  have hn := hd.nreq_pos
  have h := hd.initst_fits hI (d.nreq - 1) (d.nheads - 1) (d.headdim - 1) (d.dstate - 1) (by omega)
    (by have := hd.nheads_pos; omega) (by have := hd.headdim_pos; omega)
    (by have := hd.dstate_pos; omega)
  have e := last4 d.nreq d.nheads d.headdim d.dstate hn hd.nheads_pos hd.headdim_pos hd.dstate_pos
  unfold initstIdx at h
  unfold PN
  omega

/-- The host's metadata: `nmeta` rows. -/
theorem nmeta_pos' {d : Inst} (hd : d.ok) (hI : d.hasInit = true) : 0 < d.nmeta := by
  rw [hd.nmeta_eq]; simp only [hI, ↓reduceIte]
  have := nc_pos' hd
  unfold _root_.Claims.SsdChunkScan.hostN
  have := geom_cs_pos hd
  rw [← hd.nc_eq]; omega

theorem idx_len {d : Inst} (hd : d.ok) (hI : d.hasInit = true) : d.nmeta ≤ d.chunk_indices.len := by
  have hm := nmeta_pos' hd hI
  have h := hd.chunk_indices_fits hI (d.nmeta - 1) (by omega)
  unfold chunk_indicesIdx at h
  omega

theorem offs_len {d : Inst} (hd : d.ok) (hI : d.hasInit = true) : d.nmeta ≤ d.chunk_offsets.len := by
  have hm := nmeta_pos' hd hI
  have h := hd.chunk_offsets_fits hI (d.nmeta - 1) (by omega)
  unfold chunk_offsetsIdx at h
  omega

theorem out_len {d : Inst} (hd : d.ok) : d.seqlen * (d.nheads * d.headdim) ≤ d.out.len := by
  have hT := T_pos hd
  have h := hd.out_fits (d.seqlen - 1) (d.nheads - 1) (d.headdim - 1) (by omega)
    (by have := hd.nheads_pos; omega) (by have := hd.headdim_pos; omega)
  have e := last3 d.seqlen d.nheads d.headdim hT hd.nheads_pos hd.headdim_pos
  unfold outIdx at h
  omega

end Claims.SsdChunkScan.Pf
