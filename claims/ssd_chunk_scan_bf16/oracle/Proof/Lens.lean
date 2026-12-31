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

theorem nc_pos' {d : Inst} (hd : d.ok) : 0 < d.nc := by
  have := T_pos hd
  have := geom_cs_pos hd
  rw [hd.nc_eq]
  exact Nat.div_pos (by omega) (by omega)

theorem cb_len {d : Inst} (hd : d.ok) : d.nc * (d.ngroups * (d.chunk * d.chunk)) ≤ d.cb.len := by
  simpa only [Nat.mul_assoc] using Nat.mul_le_of_fits4 hd.cb_fits

theorem x_len {d : Inst} (hd : d.ok) : (d.seqlen - 1) * d.xT + d.nheads * d.headdim ≤ d.x.len :=
  Nat.le_of_fits3_outer_strided (T_pos hd) hd.nheads_pos hd.headdim_pos hd.x_fits

theorem dt_len {d : Inst} (hd : d.ok) : d.nheads * (d.nc * d.chunk) ≤ d.dt.len := by
  rw [← Nat.mul_assoc]; exact Nat.mul_le_of_fits3 hd.dt_fits

theorem dA_len {d : Inst} (hd : d.ok) : d.nheads * (d.nc * d.chunk) ≤ d.dA.len := by
  rw [← Nat.mul_assoc]; exact Nat.mul_le_of_fits3 hd.dA_fits

theorem seq_len {d : Inst} (hd : d.ok) : d.seqlen ≤ d.seq_idx.len :=
  Nat.le_of_fits1 hd.seq_idx_fits

theorem C_len {d : Inst} (hd : d.ok) : (d.seqlen - 1) * d.cT + d.ngroups * d.dstate ≤ d.C.len :=
  Nat.le_of_fits3_outer_strided (T_pos hd) hd.groups_pos hd.dstate_pos hd.C_fits

theorem states_len {d : Inst} (hd : d.ok) : d.nc * (d.nheads * PN d) ≤ d.states.len := by
  unfold PN; simpa only [Nat.mul_assoc] using Nat.mul_le_of_fits4 hd.states_fits

theorem D_len {d : Inst} (hd : d.ok) : d.nheads ≤ d.D.len :=
  Nat.le_of_fits1 hd.D_fits

theorem init_len {d : Inst} (hd : d.ok) (hI : d.hasInit = true) :
    d.nreq * (d.nheads * PN d) ≤ d.initst.len := by
  unfold PN; simpa only [Nat.mul_assoc] using Nat.mul_le_of_fits4 (hd.initst_fits hI)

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
  rw [← Nat.mul_assoc]; exact Nat.mul_le_of_fits3 hd.out_fits

end Claims.SsdChunkScan.Pf
