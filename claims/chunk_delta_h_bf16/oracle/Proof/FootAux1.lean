import Proof.Defs

/-!
# `chunk_delta_h_bf16`: arithmetic of the cells, sequences and chunks

Mixed-radix numbers (the element maps `hIdx`, `uIdx`, `sIdx`), the order of `cu_seqlens` and of
the sequences' first chunks, and the bounds of the cells a program writes.
-/

set_option maxHeartbeats 800000

namespace Claims.ChunkDeltaH.P
open TVA

/-- Two numbers `x * D + e` with `e < D` determine `x` and `e`. -/
theorem pair_inj {x x' e e' D : Nat} (he : e < D) (he' : e' < D)
    (h : x * D + e = x' * D + e') : x = x' ∧ e = e' := by
  rcases lt_trichotomy x x' with hx | hx | hx
  · have := Nat.mul_le_mul_right D (Nat.succ_le_of_lt hx); rw [Nat.succ_mul] at this; omega
  · subst hx; omega
  · have := Nat.mul_le_mul_right D (Nat.succ_le_of_lt hx); rw [Nat.succ_mul] at this; omega

/-- `x * D + e < X * D` when `x < X` and `e < D`. -/
theorem pair_lt {x X e D : Nat} (hx : x < X) (he : e < D) : x * D + e < X * D := by
  have := Nat.mul_le_mul_right D (Nat.succ_le_of_lt hx); rw [Nat.succ_mul] at this; omega

/-- A four-digit mixed-radix number determines its digits. -/
theorem idx4_inj {B C D a a' b b' c c' e e' : Nat} (hb : b < B) (hb' : b' < B) (hc : c < C)
    (hc' : c' < C) (he : e < D) (he' : e' < D)
    (h : ((a * B + b) * C + c) * D + e = ((a' * B + b') * C + c') * D + e') :
    a = a' ∧ b = b' ∧ c = c' ∧ e = e' := by
  obtain ⟨h1, h2⟩ := pair_inj he he' h
  obtain ⟨h3, h4⟩ := pair_inj hc hc' h1
  obtain ⟨h5, h6⟩ := pair_inj hb hb' h3
  exact ⟨h5, h6, h4, h2⟩

/-- A four-digit mixed-radix number is below the product of the radices. -/
theorem idx4_lt {A B C D a b c e : Nat} (ha : a < A) (hb : b < B) (hc : c < C) (he : e < D) :
    ((a * B + b) * C + c) * D + e < A * B * C * D :=
  pair_lt (pair_lt (pair_lt ha hb) hc) he

/-! ## Sequences and chunks -/

/-- `cu_seqlens` is nondecreasing up to `N`. -/
theorem cuAt_mono {d : Inst} (hd : d.ok) (hv : d.varlen = true) {m n : Nat} (hmn : m ≤ n)
    (hn : n ≤ d.N) : cuAt d m ≤ cuAt d n := by
  induction n, hmn using Nat.le_induction with
  | base => exact le_rfl
  | succ n hmn ih =>
    exact le_trans (ih (by omega)) (hd.var_mono hv n (by omega))

/-- `cu_seqlens[N] = T`. -/
theorem cuAt_N {d : Inst} (hd : d.ok) (hv : d.varlen = true) : cuAt d d.N = d.T :=
  hd.var_end hv

/-- A sequence's tokens end by `T`. -/
theorem start_add_len_le {d : Inst} (hd : d.ok) {n : Nat} (hn : n < d.N) :
    startOf d n + lenOf d n ≤ d.T := by
  by_cases hv : d.varlen = true
  · simp only [startOf, lenOf, hv, ite_true]
    have h1 := cuAt_mono hd hv (m := n) (n := n + 1) (by omega) (by omega)
    have h2 := cuAt_mono hd hv (m := n + 1) (n := d.N) (by omega) le_rfl
    have h3 := cuAt_N hd hv
    simp only [cuAt] at h1 h2 h3
    omega
  · simp only [startOf, lenOf, hv]; simp

/-- Token `s` of sequence `n` (`s < len n`) is a token of its row. -/
theorem tok_lt {d : Inst} (hd : d.ok) {n s : Nat} (hn : n < d.N) (hs : s < lenOf d n) :
    startOf d n + s < d.T := by
  have := start_add_len_le hd hn
  omega

/-- The row of a sequence is a row. -/
theorem row_lt {d : Inst} (hd : d.ok) {n : Nat} (hn : n < d.N) : rowOf d n < d.B := by
  by_cases hv : d.varlen = true
  · simp only [rowOf, hv, ite_true]; rw [hd.var_B hv]; omega
  · simp only [rowOf, hv]; simpa [hd.fixed_N hv] using hn

/-- A sequence's tokens lie before the first token of a later sequence (as flat positions of the
packed batch or the rows). -/
theorem tok_lt_next {d : Inst} (hd : d.ok) {n n' s : Nat} (hn : n < n') (hn' : n' < d.N)
    (hs : s < lenOf d n) :
    rowOf d n * d.T + (startOf d n + s) < rowOf d n' * d.T + startOf d n' := by
  by_cases hv : d.varlen = true
  · simp only [startOf, lenOf, rowOf, hv, ite_true] at hs ⊢
    have h1 := cuAt_mono hd hv (m := n + 1) (n := n') (by omega) (by omega)
    simp only [cuAt] at h1
    omega
  · simp only [startOf, lenOf, rowOf, hv] at hs ⊢
    simp only [Bool.false_eq_true, ite_false] at hs ⊢
    have := Nat.mul_le_mul_right d.T (Nat.succ_le_of_lt hn)
    rw [Nat.succ_mul] at this
    omega

/-- A fixed-length sequence has `cdiv(T, 64)` chunks. -/
theorem nch_fixed {d : Inst} (hv : d.varlen = false) (n : Nat) :
    nch d n = (d.T + BT - 1) / BT := by
  simp [nch, lenOf, hv, BT]

/-- The first chunk of the next sequence follows this sequence's chunks. -/
theorem cbase_succ {d : Inst} (hd : d.ok) {n : Nat} (hn : n < d.N) :
    cbase d (n + 1) = cbase d n + nch d n := by
  have h := hd.cb_step n hn
  by_cases hv : d.varlen = true
  · have hm := hd.var_mono hv n hn
    simp only [hv, ite_true] at h
    simp only [cbase, nch, lenOf, hv, ite_true]
    omega
  · simp only [hv, Bool.false_eq_true, ite_false] at h
    simp only [cbase, nch, lenOf, hv, Bool.false_eq_true, ite_false]
    omega

/-- The first chunks of sequences are nondecreasing. -/
theorem cbase_mono {d : Inst} (hd : d.ok) {n n' : Nat} (h : n ≤ n') (hn' : n' ≤ d.N) :
    cbase d n ≤ cbase d n' := by
  induction n', h using Nat.le_induction with
  | base => exact le_rfl
  | succ n' _ ih => rw [cbase_succ hd (by omega)]; have := ih (by omega); omega

/-- The chunks of sequence `n` come before the first chunk of a later sequence. -/
theorem cbase_add_nch_le {d : Inst} (hd : d.ok) {n n' : Nat} (h : n < n') (hn' : n' ≤ d.N) :
    cbase d n + nch d n ≤ cbase d n' := by
  rw [← cbase_succ hd (by omega)]; exact cbase_mono hd h hn'

/-- A fixed-length batch's first chunks. -/
theorem cbase_fixed {d : Inst} (hd : d.ok) (hv : d.varlen = false) {n : Nat} (hn : n ≤ d.N) :
    cbase d n = n * ((d.T + BT - 1) / BT) := by
  induction n with
  | zero => simpa [cbase] using hd.cb0
  | succ n ih => rw [cbase_succ hd (by omega), ih (by omega), nch_fixed hv]; ring

/-- A chunk of a sequence is a chunk of `h`. -/
theorem chunk_lt {d : Inst} (hd : d.ok) {n t : Nat} (hn : n < d.N) (ht : t < nch d n) :
    cbase d n + t < d.B * NTt d := by
  by_cases hv : d.varlen = true
  · have h1 := cbase_add_nch_le hd (n := n) (n' := d.N) hn le_rfl
    have : NTt d = cbase d d.N := by simp [NTt, hv]
    rw [this, hd.var_B hv]; omega
  · have hv' : d.varlen = false := by simpa using hv
    have h1 := cbase_add_nch_le hd (n := n) (n' := d.N) hn le_rfl
    have h2 : cbase d d.N = d.N * ((d.T + BT - 1) / BT) := cbase_fixed hd hv' le_rfl
    have h3 : NTt d = (d.T + BT - 1) / BT := by simp [NTt, hv']
    rw [h3, ← hd.fixed_N (by simp [hv'])]
    omega

/-! ## Bounds of the element maps -/

/-- The cells of `h` are inside its tensor. -/
theorem hIdx_lt {d : Inst} {c₀ hv c j : Nat} (hc₀ : c₀ < d.B * NTt d) (hhv : hv < d.HV)
    (hc : c < d.K) (hj : j < d.V) : hIdx d c₀ hv c j < d.B * NTt d * d.HV * d.K * d.V := by
  unfold hIdx
  split_ifs
  · exact lt_of_lt_of_eq (idx4_lt hc₀ hhv hj hc) (by ring)
  · exact idx4_lt hc₀ hhv hc hj

/-- The cells of `v_new` are inside its tensor. -/
theorem uIdx_lt {d : Inst} {b t hv j : Nat} (hb : b < d.B) (ht : t < d.T) (hhv : hv < d.HV)
    (hj : j < d.V) : uIdx d b t hv j < d.B * d.T * d.HV * d.V :=
  idx4_lt hb ht hhv hj

/-- The cells of `ht` are inside its tensor. -/
theorem sIdx_lt {d : Inst} {n hv c j : Nat} (hn : n < d.N) (hhv : hv < d.HV) (hc : c < d.K)
    (hj : j < d.V) : sIdx d n hv c j < d.N * d.HV * d.K * d.V := by
  unfold sIdx
  split_ifs
  · exact lt_of_lt_of_eq (idx4_lt hn hhv hj hc) (by ring)
  · exact idx4_lt hn hhv hc hj

/-- The tokens of chunk `t` are tokens of the sequence. -/
theorem cl_lt {d : Inst} {n t i : Nat} (hi : i < cl d n t) : BT * t + i < lenOf d n := by
  unfold cl BT at *; omega

/-! ## The cells are elements of the tensors -/

section Mem

open Claims.ChunkDeltaH (hElems vnElems uElems kElems wElems gElems htElems hinElems)

theorem hIdx_mem {d : Inst} {c₀ hv c j : Nat} (hc₀ : c₀ < d.B * NTt d) (hhv : hv < d.HV)
    (hc : c < d.K) (hj : j < d.V) : hIdx d c₀ hv c j ∈ hElems d :=
  ⟨c₀, hv, c, j, by simpa [NTt, BT] using hc₀, hhv, hc, hj, hIdx_eq d c₀ hv c j⟩

theorem uIdx_mem {d : Inst} {b t hv j : Nat} (hb : b < d.B) (ht : t < d.T) (hhv : hv < d.HV)
    (hj : j < d.V) : uIdx d b t hv j ∈ vnElems d :=
  ⟨b, t, hv, j, hb, ht, hhv, hj, vnIdx_eq d b t hv j⟩

theorem uIdx_mem_u {d : Inst} {b t hv j : Nat} (hb : b < d.B) (ht : t < d.T) (hhv : hv < d.HV)
    (hj : j < d.V) : uIdx d b t hv j ∈ uElems d :=
  ⟨b, t, hv, j, hb, ht, hhv, hj, uIdx_eq d b t hv j⟩

theorem kIdx_mem {d : Inst} {b t hk c : Nat} (hb : b < d.B) (ht : t < d.T) (hhk : hk < d.H)
    (hc : c < d.K) : kIdx d b t hk c ∈ kElems d :=
  ⟨b, t, hk, c, hb, ht, hhk, hc, kIdx_eq d b t hk c⟩

theorem wIdx_mem {d : Inst} {b t hv c : Nat} (hb : b < d.B) (ht : t < d.T) (hhv : hv < d.HV)
    (hc : c < d.K) : wIdx d b t hv c ∈ wElems d :=
  ⟨b, t, hv, c, hb, ht, hhv, hc, wIdx_eq d b t hv c⟩

theorem gIdx_mem {d : Inst} {b t hv : Nat} (hb : b < d.B) (ht : t < d.T) (hhv : hv < d.HV) :
    gIdx d b t hv ∈ gElems d :=
  ⟨b, t, hv, hb, ht, hhv, gIdx_eq d b t hv⟩

theorem sIdx_mem_ht {d : Inst} {n hv c j : Nat} (hn : n < d.N) (hhv : hv < d.HV) (hc : c < d.K)
    (hj : j < d.V) : sIdx d n hv c j ∈ htElems d :=
  ⟨n, hv, c, j, hn, hhv, hc, hj, htIdx_eq d n hv c j⟩

theorem sIdx_mem_hin {d : Inst} {n hv c j : Nat} (hn : n < d.N) (hhv : hv < d.HV) (hc : c < d.K)
    (hj : j < d.V) : sIdx d n hv c j ∈ hinElems d :=
  ⟨n, hv, c, j, hn, hhv, hc, hj, hinIdx_eq d n hv c j⟩

end Mem

end Claims.ChunkDeltaH.P
