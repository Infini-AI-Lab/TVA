import Proof.Lens

/-!
# Arithmetic of the instance

Small facts about `Inst.ok` that the walk repeatedly needs: positivity of the sizes, the group of a
head, and the range of the logical chunk's rows and of a tile's rows and columns.
-/

namespace Claims.SsdChunkScan.Pf

open TVA

/-- `chunk_size` is positive. -/
theorem cs_pos {d : Inst} (hd : d.ok) : 0 < d.chunk := by
  obtain ⟨a, ha⟩ := hd.cs_pow2
  rw [ha]; exact Nat.two_pow_pos a

/-- `nheads // ngroups` is positive. -/
theorem ratio_pos {d : Inst} (hd : d.ok) : 0 < ratio d := by
  obtain ⟨m, hm⟩ := Nat.dvd_of_mod_eq_zero hd.groups_dvd
  have : 0 < d.nheads := hd.nheads_pos
  unfold ratio
  have hG := hd.groups_pos
  rw [hm, Nat.mul_div_cancel_left _ hG]
  rcases Nat.eq_zero_or_pos m with h | h
  · rw [h] at hm; omega
  · exact h

/-- The group of a head is below `ngroups`. -/
theorem grp_lt {d : Inst} (hd : d.ok) {h : Nat} (hh : h < d.nheads) : grp d h < d.ngroups := by
  obtain ⟨m, hm⟩ := Nat.dvd_of_mod_eq_zero hd.groups_dvd
  have hG := hd.groups_pos
  have hr : ratio d = m := by unfold ratio; rw [hm, Nat.mul_div_cancel_left _ hG]
  unfold grp; rw [hr]
  have hm0 : 0 < m := by have := hd.nheads_pos; rcases Nat.eq_zero_or_pos m with h | h <;> [(rw [h] at hm; omega); exact h]
  rw [Nat.div_lt_iff_lt_mul hm0]
  rw [hm] at hh
  linarith [Nat.mul_comm d.ngroups m]

/-- The head's group times `x` is inside `G·x`. -/
theorem grp_mul_le {d : Inst} (hd : d.ok) {h : Nat} (hh : h < d.nheads) (x : Nat) :
    (grp d h + 1) * x ≤ d.ngroups * x := Nat.mul_le_mul_right _ (grp_lt hd hh)

/-- A tile row is below `2·cs + 64`. -/
theorem rowOf_lt {d : Inst} (hd : d.ok) {k pm ii : Nat} (hk : k < d.nmeta) (hpm : pm < nmt d)
    (hii : ii < BM) : rowOf d k pm ii < 2 * d.chunk + 64 := by
  have h1 := lo_lt hd hk
  have h2 : BM * pm < d.chunk := by
    unfold nmt at hpm
    have := cs_pos hd
    unfold BM at *
    omega
  unfold rowOf; unfold BM at *; omega

/-- Elements of an input that lie in its tensor are inside the read footprint (`out`'s elements are
disjoint from every input's tensor, a generated condition). -/
theorem elems_R {d : Inst} {α : DType} {b : Buf α} {S E : Set Nat} (hS : S ⊆ E)
    (h : Disjoint (d.out.elems (outElems d)) (b.elems E)) : b.elems S ⊆ R d :=
  fun _ hx hy => Set.disjoint_left.mp h hy (b.elems_mono hS hx)

/-- The tensor's elements of the state buffer the kernel reads (`initial_states` when `u`, else the
chunk states). -/
def stElems (d : Inst) (u : Bool) : Set Nat := if u then initstElems d else statesElems d

/-- The state buffer the kernel reads is one of the inputs: valid. -/
theorem stBuf_valid {d : Inst} {init : Mem} (hst : d.states.Valid init)
    (hin : d.hasInit = true → d.initst.Valid init) (u : Bool) (hu : u = true → d.hasInit = true) :
    (stBuf d u).Valid init := by
  cases u
  · simpa [stBuf] using hst
  · simpa [stBuf] using hin (hu rfl)

/-- The elements of the state buffer in its tensor are outside `out`. -/
theorem stBuf_R {d : Inst} (hd : d.ok) (u : Bool) (hu : u = true → d.hasInit = true) {S : Set Nat}
    (hS : S ⊆ stElems d u) : (stBuf d u).elems S ⊆ R d := by
  cases u
  · exact elems_R (b := d.states) (by simpa [stElems] using hS) hd.out_states_disj
  · exact elems_R (b := d.initst) (by simpa [stElems] using hS) (hd.out_initst_disj (hu rfl))

/-- The last state element a tile of head `h` reads is inside the buffer. -/
theorem st_len {d : Inst} (hd : d.ok) {u : Bool} {c r h : Nat} (hh : h < d.nheads)
    (hc : u = false → c < d.nc) (hur : u = true → d.hasInit = true ∧ r < d.nreq) :
    stBase d u c r h + (d.dstate - 1) * 1 + (d.headdim - 1) * d.dstate < (stBuf d u).len := by
  have hN := hd.dstate_pos
  have hP := hd.headdim_pos
  have hPN : d.dstate - 1 + (d.headdim - 1) * d.dstate < PN d := by
    unfold PN
    have : (d.headdim - 1) * d.dstate + d.dstate = d.headdim * d.dstate := by
      rw [← Nat.succ_mul]; congr 1; omega
    rw [Nat.mul_comm d.headdim d.dstate] at *; rw [Nat.mul_comm] at this ⊢; omega
  have e2 : (h + 1) * PN d ≤ d.nheads * PN d := Nat.mul_le_mul_right _ hh
  have e2' : (h + 1) * PN d = h * PN d + PN d := by rw [Nat.add_mul, Nat.one_mul]
  cases u
  · have e1 : (c + 1) * (d.nheads * PN d) ≤ d.nc * (d.nheads * PN d) := Nat.mul_le_mul_right _ (hc rfl)
    have e1' : (c + 1) * (d.nheads * PN d) = c * (d.nheads * PN d) + d.nheads * PN d := by
      rw [Nat.add_mul, Nat.one_mul]
    have := (states_len hd)
    simp only [stBase, stBuf, Bool.false_eq_true, ite_false] at *
    omega
  · obtain ⟨hi, hr⟩ := hur rfl
    have e1 : (r + 1) * (d.nheads * PN d) ≤ d.nreq * (d.nheads * PN d) := Nat.mul_le_mul_right _ hr
    have e1' : (r + 1) * (d.nheads * PN d) = r * (d.nheads * PN d) + d.nheads * PN d := by
      rw [Nat.add_mul, Nat.one_mul]
    have := init_len hd hi
    simp only [stBase, stBuf, ite_true] at *
    omega

/-- There is a chunk. -/
theorem nc_pos {d : Inst} (hd : d.ok) : 0 < d.nc := by
  have := T_pos hd
  have := cs_pos hd
  rw [hd.nc_eq]
  exact Nat.div_pos (by omega) (by omega)

/-- A `cs × cs` block of `cb` of chunk `lc k` and the group of head `h` is inside `cb`. -/
theorem cb_tile_len {d : Inst} (hd : d.ok) {k h : Nat} (hk : k < d.nmeta) (hh : h < d.nheads) :
    cbIdx d (lc d k) (grp d h) 0 0 + (d.chunk - 1) * d.chunk + (d.chunk - 1) * 1 < d.cb.len := by
  have hc := lc_lt hd hk
  have hg := grp_lt hd hh
  have hcs := cs_pos hd
  have e1 : (lc d k + 1) * (d.ngroups * (d.chunk * d.chunk)) ≤ d.nc * (d.ngroups * (d.chunk * d.chunk)) :=
    Nat.mul_le_mul_right _ hc
  have e1' : (lc d k + 1) * (d.ngroups * (d.chunk * d.chunk)) =
      lc d k * (d.ngroups * (d.chunk * d.chunk)) + d.ngroups * (d.chunk * d.chunk) := by rw [Nat.add_mul, Nat.one_mul]
  have e2 : (grp d h + 1) * (d.chunk * d.chunk) ≤ d.ngroups * (d.chunk * d.chunk) := Nat.mul_le_mul_right _ hg
  have e2' : (grp d h + 1) * (d.chunk * d.chunk) = grp d h * (d.chunk * d.chunk) + d.chunk * d.chunk := by
    rw [Nat.add_mul, Nat.one_mul]
  have e3 : (d.chunk - 1) * d.chunk + (d.chunk - 1) * 1 < d.chunk * d.chunk := by
    have : (d.chunk - 1) * d.chunk + d.chunk = d.chunk * d.chunk := by
      rw [← Nat.succ_mul]; congr 1; omega
    omega
  have := (cb_len hd)
  unfold cbIdx
  omega

/-- Element `u < cs` of the `dt`/`dA_cumsum` row of chunk `lc k` and head `h` is inside the buffer. -/
theorem dtIdx_lt {d : Inst} (hd : d.ok) {k h u : Nat} (hk : k < d.nmeta) (hh : h < d.nheads)
    (hu : u < d.chunk) : dtIdx d h (lc d k) u < d.nheads * (d.nc * d.chunk) := by
  have hc := lc_lt hd hk
  have e1 : (lc d k + 1) * d.chunk ≤ d.nc * d.chunk := Nat.mul_le_mul_right _ hc
  have e1' : (lc d k + 1) * d.chunk = lc d k * d.chunk + d.chunk := by rw [Nat.add_mul, Nat.one_mul]
  have e2 : (h + 1) * (d.nc * d.chunk) ≤ d.nheads * (d.nc * d.chunk) := Nat.mul_le_mul_right _ hh
  have e2' : (h + 1) * (d.nc * d.chunk) = h * (d.nc * d.chunk) + d.nc * d.chunk := by
    rw [Nat.add_mul, Nat.one_mul]
  unfold dtIdx
  omega

/-- The `x` tile of rows `< lend` and channels `< P` of head `h` in chunk `lc k` is inside `x`. -/
theorem x_tile_len {d : Inst} (hd : d.ok) {k h : Nat} (hk : k < d.nmeta) (hh : h < d.nheads)
    (hl : 0 < lend d k) :
    xIdx d (lc d k * d.chunk) h 0 + (lend d k - 1) * d.xT + (d.headdim - 1) * 1 < d.x.len := by
  have hlend := lend_le hd hk
  have e1 : (lc d k * d.chunk + (lend d k - 1)) * d.xT ≤ (d.seqlen - 1) * d.xT :=
    Nat.mul_le_mul_right _ (by omega)
  have e1' : (lc d k * d.chunk + (lend d k - 1)) * d.xT =
      lc d k * d.chunk * d.xT + (lend d k - 1) * d.xT := Nat.add_mul _ _ _
  have e2 : (h + 1) * d.headdim ≤ d.nheads * d.headdim := Nat.mul_le_mul_right _ hh
  have e2' : (h + 1) * d.headdim = h * d.headdim + d.headdim := by rw [Nat.add_mul, Nat.one_mul]
  have := (x_len hd)
  have := hd.headdim_pos
  unfold xIdx
  omega

/-- `headdim` fits `int32`. -/
theorem P_lt31 {d : Inst} (hd : d.ok) : d.headdim < 2 ^ 31 := by
  have h1 := hd.x_off
  have h2 := hd.xT_ge
  have h3 : d.headdim ≤ d.nheads * d.headdim := Nat.le_mul_of_pos_left _ hd.nheads_pos
  have h4 : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
  omega

/-- A token's logical chunk starts at its chunk's first row plus `lOff`. -/
theorem lTok_eq {d : Inst} (t : Nat) : lTok d t = chk d t * d.chunk + lOff d t := by
  unfold lOff
  have : chk d t * d.chunk ≤ lTok d t := by unfold lTok; exact le_max_left _ _
  omega

/-- A valid tile row's logical chunk starts at or after row `lo k` of the chunk (at it, with initial
states; without, `lo k = 0`). -/
theorem lTok_tile {d : Inst} (hd : d.ok) {k pm ii : Nat} (hk : k < d.nmeta)
    (hr : RowOk d k pm ii) : lc d k * d.chunk + lo d k ≤ lTok d (tokOf d k pm ii) := by
  have hrow : lo d k ≤ rowOf d k pm ii ∧ rowOf d k pm ii < lend d k := ⟨by unfold rowOf; omega, hr⟩
  obtain ⟨-, hchk, -, hlOff⟩ := tok_of_row hd hk hrow
  have h1 : chk d (tokOf d k pm ii) = lc d k := hchk
  have h0 := lTok_eq (d := d) (tokOf d k pm ii)
  rw [h1] at h0
  by_cases hI : d.hasInit = true
  · have h2 : lOff d (tokOf d k pm ii) = lo d k := hlOff hI
    omega
  · have : d.hasInit = false := by simpa using hI
    have := lo_noinit this k
    omega

/-- `headdim` leaves room for the `int32` tile offsets: `headdim + 256 < 2^31`. -/
theorem P_small {d : Inst} (hd : d.ok) : d.headdim + 256 < 2 ^ 31 := by
  have h1 := hd.x_off
  have h2 := hd.xT_ge
  have h3 : d.headdim ≤ d.nheads * d.headdim := Nat.le_mul_of_pos_left _ hd.nheads_pos
  have h4 : 66 * d.xT ≤ (2 * d.chunk + 64) * d.xT :=
    Nat.mul_le_mul_right _ (by have := cs_pos hd; omega)
  omega

/-- Without initial states, chunk `k < nmeta = nc` starts below `seqlen`. -/
theorem noinit_start_lt {d : Inst} (hd : d.ok) (hN : d.hasInit = false) {k : Nat}
    (hk : k < d.nmeta) : k * d.chunk < d.seqlen := by
  have h1 := lc_lt hd hk
  rw [lc_noinit hN] at h1
  rw [hd.nc_eq] at h1
  have hcs := cs_pos hd
  have h2 : (k + 1) * d.chunk ≤ d.seqlen + d.chunk - 1 := (Nat.le_div_iff_mul_le hcs).mp h1
  rw [Nat.succ_mul] at h2
  omega

/-- A logical chunk's physical chunk starts below `seqlen`. -/
theorem lc_start_lt {d : Inst} (hd : d.ok) {k : Nat} (hk : k < d.nmeta) : lc d k * d.chunk < d.seqlen := by
  have h1 := lc_lt hd hk
  rw [hd.nc_eq] at h1
  have hcs := cs_pos hd
  have h2 : (lc d k + 1) * d.chunk ≤ d.seqlen + d.chunk - 1 := (Nat.le_div_iff_mul_le hcs).mp h1
  rw [Nat.succ_mul] at h2
  omega

/-- The request before a chunk is an `int32` value. -/
theorem prevReq_lt {d : Inst} (hd : d.ok) (c : Nat) : prevReq d c < 2 ^ 31 := by
  unfold prevReq; split_ifs
  · exact reqOf_lt hd _
  · norm_num

/-- The grid's `y` is positive. -/
theorem nmeta_pos {d : Inst} (hd : d.ok) : 0 < d.nmeta := by
  have h := hd.nmeta_eq
  have hn := nc_pos hd
  split_ifs at h with hi
  · rw [h]; unfold hostN; rw [hd.nc_eq] at hn; omega
  · rw [h]; exact hn

end Claims.SsdChunkScan.Pf
