import Proof.Head

/-!
# `attn_bwd_f16`: facts from the generated `Inst.ok`

The generated conditions (`<t>_fits`, `<t>_<u>_disj`, `off_lt`, `sm_le`, `grid_z`) in the form the proof
walks use them: whole-tensor length, the elements of a tensor as the set below `G · N_CTX · HEAD_DIM`,
the outputs' disjointness from the inputs and each other, the `int32` bounds, and `sm_scale`.
Each is stated about `Inst.ok` (`hd.q_len`, ...), derived from the generated fields.
-/

namespace Claims.AttnBwd

open TVA

/-- A storage that holds every element of a tensor with `n` rows of `w` columns, row-major, has
`n * w` elements. -/
theorem len_of_fits {n w len : Nat} {idx : Nat → Nat → Nat}
    (hid : ∀ i0 i1, idx i0 i1 = i0 * w + i1) (h : ∀ i0 i1, i0 < n → i1 < w → idx i0 i1 < len) :
    n * w ≤ len := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  rcases Nat.eq_zero_or_pos w with rfl | hw
  · simp
  have := h (n - 1) (w - 1) (by omega) (by omega)
  rw [hid] at this
  have h2 : (n - 1) * w + (w - 1) + 1 = n * w := by
    obtain ⟨k, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
    simp only [Nat.add_sub_cancel]
    rw [Nat.add_mul, one_mul]; omega
  omega

theorem Inst.ok.q_len {d : Inst} (hd : d.ok) : G d * d.N_CTX * d.HEAD_DIM ≤ d.Q.len :=
  len_of_fits (idx := QIdx d) (fun _ _ => rfl) hd.Q_fits
theorem Inst.ok.k_len {d : Inst} (hd : d.ok) : G d * d.N_CTX * d.HEAD_DIM ≤ d.K.len :=
  len_of_fits (idx := KIdx d) (fun _ _ => rfl) hd.K_fits
theorem Inst.ok.v_len {d : Inst} (hd : d.ok) : G d * d.N_CTX * d.HEAD_DIM ≤ d.V.len :=
  len_of_fits (idx := VIdx d) (fun _ _ => rfl) hd.V_fits
theorem Inst.ok.do_len {d : Inst} (hd : d.ok) : G d * d.N_CTX * d.HEAD_DIM ≤ d.DO.len :=
  len_of_fits (idx := DOIdx d) (fun _ _ => rfl) hd.DO_fits
theorem Inst.ok.dq_len {d : Inst} (hd : d.ok) : G d * d.N_CTX * d.HEAD_DIM ≤ d.DQ.len :=
  len_of_fits (idx := DQIdx d) (fun _ _ => rfl) hd.DQ_fits
theorem Inst.ok.dk_len {d : Inst} (hd : d.ok) : G d * d.N_CTX * d.HEAD_DIM ≤ d.DK.len :=
  len_of_fits (idx := DKIdx d) (fun _ _ => rfl) hd.DK_fits
theorem Inst.ok.dv_len {d : Inst} (hd : d.ok) : G d * d.N_CTX * d.HEAD_DIM ≤ d.DV.len :=
  len_of_fits (idx := DVIdx d) (fun _ _ => rfl) hd.DV_fits
theorem Inst.ok.m_len {d : Inst} (hd : d.ok) : G d * d.N_CTX ≤ d.M.len := by
  rcases Nat.eq_zero_or_pos (G d * d.N_CTX) with h | h
  · omega
  · have := hd.M_fits (G d * d.N_CTX - 1) (by simp only [G] at h ⊢; omega)
    simp only [MIdx] at this; omega
theorem Inst.ok.d_len {d : Inst} (hd : d.ok) : G d * d.N_CTX ≤ d.D.len := by
  rcases Nat.eq_zero_or_pos (G d * d.N_CTX) with h | h
  · omega
  · have := hd.D_fits (G d * d.N_CTX - 1) (by simp only [G] at h ⊢; omega)
    simp only [DIdx] at this; omega

/-- The elements of a 4-D tensor's view are the elements below `G · N_CTX · HEAD_DIM`. -/
theorem elems_tSet (d : Inst) (hD : 0 < d.HEAD_DIM) {idx : Nat → Nat → Nat}
    (hid : ∀ i0 i1, idx i0 i1 = i0 * d.HEAD_DIM + i1)
    {S : Set Nat} (hS : S = {e | ∃ i0 i1, i0 < d.Z * d.H * d.N_CTX ∧ i1 < d.HEAD_DIM ∧ e = idx i0 i1}) :
    S = tSet d := by
  subst hS
  ext e
  simp only [Set.mem_ofPred_eq, tSet, G]
  constructor
  · rintro ⟨i0, i1, h0, h1, rfl⟩
    rw [hid]
    have : (i0 + 1) * d.HEAD_DIM ≤ d.Z * d.H * d.N_CTX * d.HEAD_DIM := Nat.mul_le_mul_right _ h0
    nlinarith
  · intro h
    exact ⟨e / d.HEAD_DIM, e % d.HEAD_DIM, by
      rw [Nat.div_lt_iff_lt_mul hD]; exact h, Nat.mod_lt _ hD, by
      rw [hid]; exact (Nat.div_add_mod' e d.HEAD_DIM).symm⟩

theorem QElems_eq (d : Inst) (hD : 0 < d.HEAD_DIM) : QElems d = tSet d :=
  elems_tSet d hD (idx := QIdx d) (fun _ _ => rfl) rfl
theorem KElems_eq (d : Inst) (hD : 0 < d.HEAD_DIM) : KElems d = tSet d :=
  elems_tSet d hD (idx := KIdx d) (fun _ _ => rfl) rfl
theorem VElems_eq (d : Inst) (hD : 0 < d.HEAD_DIM) : VElems d = tSet d :=
  elems_tSet d hD (idx := VIdx d) (fun _ _ => rfl) rfl
theorem DOElems_eq (d : Inst) (hD : 0 < d.HEAD_DIM) : DOElems d = tSet d :=
  elems_tSet d hD (idx := DOIdx d) (fun _ _ => rfl) rfl
theorem DQElems_eq (d : Inst) (hD : 0 < d.HEAD_DIM) : DQElems d = tSet d :=
  elems_tSet d hD (idx := DQIdx d) (fun _ _ => rfl) rfl
theorem DKElems_eq (d : Inst) (hD : 0 < d.HEAD_DIM) : DKElems d = tSet d :=
  elems_tSet d hD (idx := DKIdx d) (fun _ _ => rfl) rfl
theorem DVElems_eq (d : Inst) (hD : 0 < d.HEAD_DIM) : DVElems d = tSet d :=
  elems_tSet d hD (idx := DVIdx d) (fun _ _ => rfl) rfl

theorem MElems_eq (d : Inst) : MElems d = rSet d := by
  ext e
  simp only [MElems, rSet, G, Set.mem_ofPred_eq, MIdx]
  constructor
  · rintro ⟨i0, h0, rfl⟩; exact h0
  · intro h; exact ⟨e, h, rfl⟩
theorem DElems_eq (d : Inst) : DElems d = rSet d := by
  ext e
  simp only [DElems, rSet, G, Set.mem_ofPred_eq, DIdx]
  constructor
  · rintro ⟨i0, h0, rfl⟩; exact h0
  · intro h; exact ⟨e, h, rfl⟩

theorem Inst.ok.hD {d : Inst} (hd : d.ok) : 0 < d.HEAD_DIM := by
  have := hd.hd; omega

/-- The outputs share no byte with the inputs. -/
theorem Inst.ok.out_in {d : Inst} (hd : d.ok) : Disjoint (outBytes d) (inBytes d) := by
  have hD := hd.hD
  have h1 := hd.DQ_Q_disj; have h2 := hd.DQ_K_disj; have h3 := hd.DQ_V_disj; have h4 := hd.DQ_DO_disj
  have h5 := hd.DQ_M_disj; have h6 := hd.DQ_D_disj
  have h7 := hd.DK_Q_disj; have h8 := hd.DK_K_disj; have h9 := hd.DK_V_disj; have h10 := hd.DK_DO_disj
  have h11 := hd.DK_M_disj; have h12 := hd.DK_D_disj
  have h13 := hd.DV_Q_disj; have h14 := hd.DV_K_disj; have h15 := hd.DV_V_disj; have h16 := hd.DV_DO_disj
  have h17 := hd.DV_M_disj; have h18 := hd.DV_D_disj
  simp only [QElems_eq d hD, KElems_eq d hD, VElems_eq d hD, DOElems_eq d hD, DQElems_eq d hD,
    DKElems_eq d hD, DVElems_eq d hD, MElems_eq d, DElems_eq d] at *
  simp only [outBytes, inBytes, Set.disjoint_union_left, Set.disjoint_union_right]
  tauto

theorem Inst.ok.dq_dk {d : Inst} (hd : d.ok) : Disjoint (d.DQ.elems (tSet d)) (d.DK.elems (tSet d)) := by
  have := hd.DQ_DK_disj
  rwa [DQElems_eq d hd.hD, DKElems_eq d hd.hD] at this
theorem Inst.ok.dq_dv {d : Inst} (hd : d.ok) : Disjoint (d.DQ.elems (tSet d)) (d.DV.elems (tSet d)) := by
  have := hd.DQ_DV_disj
  rwa [DQElems_eq d hd.hD, DVElems_eq d hd.hD] at this
theorem Inst.ok.dk_dv {d : Inst} (hd : d.ok) : Disjoint (d.DK.elems (tSet d)) (d.DV.elems (tSet d)) := by
  have := hd.DK_DV_disj
  rwa [DKElems_eq d hd.hD, DVElems_eq d hd.hD] at this

/-- `BATCH · N_HEAD < 2^16`: the grid's axis 2. -/
theorem Inst.ok.g_lt {d : Inst} (hd : d.ok) : G d < 2 ^ 16 := hd.grid_z

/-- The `int32` bounds on the offsets and strides. -/
theorem Inst.ok.size_lt {d : Inst} (hd : d.ok) :
    (G d - 1) * d.N_CTX * d.HEAD_DIM < 2 ^ 31 ∧ d.H * d.N_CTX * d.HEAD_DIM < 2 ^ 31 := by
  refine ⟨?_, hd.stride_lt⟩
  have h := hd.off_lt
  rcases Nat.eq_zero_or_pos (G d) with h0 | h0
  · rw [h0]; norm_num
  · have hc : (((d.Z * d.H : ℕ) : ℤ) - 1) = ((G d - 1 : ℕ) : ℤ) := by
      simp only [G] at h0 ⊢; push_cast [Nat.cast_sub (by omega : 1 ≤ d.Z * d.H)]; ring
    rw [hc] at h
    exact_mod_cast h

/-- `sm_scale` is a finite `float32` of magnitude at most `2^16`. -/
theorem Inst.ok.sm {d : Inst} (hd : d.ok) : (smF d).isFinite = true ∧ |(smF d).toRat| ≤ 2 ^ 16 := by
  obtain ⟨h1, h2⟩ := hd.sm_le
  refine ⟨h1, ?_⟩
  have h3 : |((smF d).toRat : ℝ)| ≤ ((2 ^ 16 : ℚ) : ℝ) := by
    have := h2
    rw [smF, FloatV.toReal_eq] at *
    norm_num at this ⊢
    exact this
  rw [← Rat.cast_abs] at h3
  exact_mod_cast h3

end Claims.AttnBwd
