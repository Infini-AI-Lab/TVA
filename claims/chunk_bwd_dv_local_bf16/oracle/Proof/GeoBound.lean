import Proof.Consts
import TVA.Proof
import Proof.Geo

/-!
# Bounds of the program geometry

Every program's sequence is a covered sequence, its value head is inside `HV`, and the token of an
enabled lane is inside its sequence, hence inside the flat `[B·T]` token axis.
-/

namespace Claims.ChunkBwdDvLocal

open TVA

/-- `BT` is positive. -/
theorem bt_pos {d : Inst} (hd : d.ok) : 0 < d.BT := by
  rcases hd.bt3 with h | h | h <;> omega

/-- A program's value head is below `HV`. -/
theorem hvOf_lt {d : Inst} (hd : d.ok) (bh : Nat) : hvOf d bh < d.HV := Nat.mod_lt _ hd.HV_pos

/-- A program of the grid has its batch row below `B`. -/
theorem bOf_lt {d : Inst} (hd : d.ok) {bh : Nat} (hbh : bh < nRows d) : bOf d bh < d.B := by
  unfold bOf
  rw [Nat.div_lt_iff_lt_mul hd.HV_pos]
  exact hbh

/-- On a variable-length launch the batch row is `0`. -/
theorem bOf_eq_zero {d : Inst} (hd : d.ok) (h : d.varlen = true) {bh : Nat} (hbh : bh < nRows d) :
    bOf d bh = 0 := by
  have hb := bOf_lt hd hbh
  have h1 := hd.varlen_B h
  omega

/-- The query/key head of a value head below `HV` is below `H`. -/
theorem hk_lt_of {d : Inst} (hd : d.ok) {hv : Nat} (hhv : hv < d.HV) : hk d hv < d.H := by
  have hHV := hd.HV_pos
  obtain ⟨m, hm⟩ := hd.hv_dvd'
  have hm0 : 0 < m := by
    rcases Nat.eq_zero_or_pos m with h | h
    · rw [h] at hm; omega
    · exact h
  have hdiv : d.HV / d.H = m := by
    rw [hm]; exact Nat.mul_div_cancel_left m hd.H_pos
  unfold hk
  rw [hdiv, Nat.div_lt_iff_lt_mul hm0]
  rw [hm] at hhv
  exact hhv

/-- A program's row is below the number of rows of the table (variable length). -/
theorem row_lt_NT {d : Inst} (hv : d.varlen = true) {r : Nat} (hr : r < nChunks d) : r < d.NT := by
  simpa [nChunks, nchunks, hv] using hr

/-- A program's sequence is below the number of sequences. -/
theorem nOf_lt {d : Inst} (hd : d.ok) (V : Vv d) {r bh : Nat}
    (hr : r < nChunks d) (hbh : bh < nRows d) : nOf d V r bh < nseq d := by
  cases hvv : d.varlen
  · rw [nOf_false hvv, nSeq_false hvv]
    exact bOf_lt hd hbh
  · rw [nOf_true hvv, nSeq_true hvv]
    obtain ⟨-, -, -, hseq, -⟩ := V.tab hvv
    obtain ⟨h1, h2, -, -⟩ := hseq r (row_lt_NT hvv hr)
    omega

/-- A lane is enabled exactly when its offset `chunk·BT + l` is below the sequence length. -/
theorem en_iff {d : Inst} {V : Vv d} (r bh l : Nat) :
    en d V r bh l = true ↔ chkOf d V r bh * d.BT + l < lenOf d V r bh := by
  simp [en]

/-- Every sequence ends within the flat tensor's `B·T` tokens. -/
theorem hi_le_BT {d : Inst} (hd : d.ok) (V : Vv d) {n : Nat}
    (hn : n < nseq d) : hi d V.cu n ≤ d.B * d.T := by
  cases hvv : d.varlen
  · rw [hi_false hvv, nSeq_false hvv] at *
    have hb : n + 1 ≤ d.B := hn
    calc n * d.T + d.T = (n + 1) * d.T := by ring
      _ ≤ d.B * d.T := Nat.mul_le_mul_right _ hb
  · rw [hi_true hvv, nSeq_true hvv] at *
    obtain ⟨-, hmono, hcuT, -, -⟩ := V.tab hvv
    have h1 : 0 ≤ cu d V.cu (n + 1) := cuAt_nonneg (V.tab hvv) (by omega)
    have h2 : cu d V.cu (n + 1) ≤ cu d V.cu d.N := cuAt_mono_le (V.tab hvv) (by omega) (by omega)
    have h3 : (cu d V.cu (n + 1)).toNat ≤ (cu d V.cu d.N).toNat := Int.toNat_le_toNat h2
    have h4 : (cu d V.cu d.N).toNat ≤ d.T := by
      have hnn : (0 : Int) ≤ cu d V.cu d.N := le_trans h1 h2
      omega
    have h5 : d.T ≤ d.B * d.T := by
      have hb : 1 ≤ d.B := hd.B_pos
      nlinarith
    exact le_trans h3 (le_trans h4 h5)

/-- An enabled lane's token is inside its sequence. -/
theorem pos_lt_hi {d : Inst} (V : Vv d) {r bh l : Nat}
    (hn : nOf d V r bh < nseq d) (he : en d V r bh l = true) : pos d V r bh l < hi d V.cu (nOf d V r bh) := by
  rw [en_iff] at he
  have hbl := baseOf_add_len V r bh hn
  unfold pos
  omega

/-- An enabled lane's token is at least its sequence's start. -/
theorem lo_le_pos (d : Inst) (V : Vv d) (r bh l : Nat) : lo d V.cu (nOf d V r bh) ≤ pos d V r bh l := by
  unfold pos baseOf; omega

/-- An enabled lane's token is inside the flat token axis. -/
theorem pos_lt {d : Inst} (hd : d.ok) (V : Vv d) {r bh l : Nat}
    (hr : r < nChunks d) (hbh : bh < nRows d) (he : en d V r bh l = true) :
    pos d V r bh l < d.B * d.T :=
  lt_of_lt_of_le (pos_lt_hi V (nOf_lt hd V hr hbh) he)
    (hi_le_BT hd V (nOf_lt hd V hr hbh))

/-- Element `(tok, hv, e)` of a `[B·T, HV, V]` tensor is inside it. -/
theorem oIdx_lt {d : Inst} {tok hv e : Nat} (ht : tok < d.B * d.T) (hh : hv < d.HV)
    (he : e < d.V) : oIdx d tok hv e < d.B * d.T * d.HV * d.V := by
  unfold oIdx
  have h1 : (tok * d.HV + hv) * d.V + e < (tok * d.HV + hv) * d.V + d.V := by omega
  have h2 : (tok * d.HV + hv) * d.V + d.V = (tok * d.HV + hv + 1) * d.V := by ring
  have h3 : tok * d.HV + hv + 1 ≤ (tok + 1) * d.HV := by
    have : (tok + 1) * d.HV = tok * d.HV + d.HV := by ring
    omega
  have h4 : (tok + 1) * d.HV ≤ d.B * d.T * d.HV := Nat.mul_le_mul_right _ ht
  calc oIdx d tok hv e < (tok * d.HV + hv + 1) * d.V := by unfold oIdx; omega
    _ ≤ (d.B * d.T * d.HV) * d.V := Nat.mul_le_mul_right _ (le_trans h3 h4)

/-- A program's written elements are inside `dv`'s tensor. -/
theorem wSet_lt {d : Inst} (hd : d.ok) (V : Vv d) {r bh : Nat}
    (hr : r < nChunks d) (hbh : bh < nRows d) :
    ∀ x ∈ wSet d V r bh, x < d.dv.len := by
  rintro x ⟨l, e, hl, he, hev, rfl⟩
  exact lt_of_lt_of_le (oIdx_lt (pos_lt hd V hr hbh he) (hvOf_lt hd bh) hev) hd.dv_len

/-- A program's write footprint lies in the elements of `dv`'s tensor. -/
theorem W_subset_dvElems {d : Inst} (hd : d.ok) (V : Vv d) {r bh : Nat}
    (hr : r < nChunks d) (hbh : bh < nRows d) : W d V r bh ⊆ d.dv.elems (dvElems d) := by
  refine Buf.elems_mono d.dv ?_
  rintro x ⟨l, e, hl, he, hev, rfl⟩
  exact ⟨pos d V r bh l, hvOf d bh, e, pos_lt hd V hr hbh he, hvOf_lt hd bh, hev, by
    unfold wEl; rw [dvIdx_eq]⟩

end Claims.ChunkBwdDvLocal
