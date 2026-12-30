import Proof.Seg
import Proof.TripAux

/-!
# `chunk_delta_h_bf16`: the inputs' values at the cells a program reads

`Vals` says every input element is finite and bounded; here it is read at the element of a token
of a sequence, and the values `kq`, `wq`, `uq`, `gq` are those of the elements read.
-/

set_option maxHeartbeats 800000

namespace Claims.ChunkDeltaH.P

open TVA

/-- The cells of `w` are inside its tensor. -/
theorem wIdx_lt {d : Inst} {b t hv c : Nat} (hb : b < d.B) (ht : t < d.T) (hhv : hv < d.HV)
    (hc : c < d.K) : wIdx d b t hv c < d.B * d.T * d.HV * d.K :=
  idx4_lt hb ht hhv hc

/-- The cells of `k` are inside its tensor. -/
theorem kIdx_lt {d : Inst} {b t hk c : Nat} (hb : b < d.B) (ht : t < d.T) (hhk : hk < d.H)
    (hc : c < d.K) : kIdx d b t hk c < d.B * d.T * d.H * d.K :=
  idx4_lt hb ht hhk hc

/-- The cells of `g` are inside its tensor. -/
theorem gIdx_lt {d : Inst} {b t hv : Nat} (hb : b < d.B) (ht : t < d.T) (hhv : hv < d.HV) :
    gIdx d b t hv < d.B * d.T * d.HV := by
  unfold gIdx
  exact pair_lt (by
    have : (b + 1) * d.T ≤ d.B * d.T := Nat.mul_le_mul_right _ hb
    have : (b + 1) * d.T = b * d.T + d.T := by ring
    omega) hhv

/-! ## Reading the values -/

theorem wV_of_rd {init : Mem} {d : Inst} {n hv t i c : Nat} {x : BF16}
    (h : rdB init d.w (wIdx d (rowOf d n) (startOf d n + (BT * t + i)) hv c) = some x) :
    wV init d (rowOf d n) (startOf d n + 64 * t + i) hv c = x := by
  have e : startOf d n + 64 * t + i = startOf d n + (BT * t + i) := by unfold BT; omega
  rw [e]; exact Buf.val_of_read h

theorem uV_of_rd {init : Mem} {d : Inst} {n hv t i j : Nat} {x : BF16}
    (h : rdB init d.u (uIdx d (rowOf d n) (startOf d n + (BT * t + i)) hv j) = some x) :
    uV init d (rowOf d n) (startOf d n + 64 * t + i) hv j = x := by
  have e : startOf d n + 64 * t + i = startOf d n + (BT * t + i) := by unfold BT; omega
  rw [e]; exact Buf.val_of_read h

theorem kV_of_rd {init : Mem} {d : Inst} {n hv t i c : Nat} {x : BF16}
    (h : rdB init d.k (kIdx d (rowOf d n) (startOf d n + (BT * t + i)) (kHead d hv) c) = some x) :
    kV init d (rowOf d n) (startOf d n + 64 * t + i) (kHead d hv) c = x := by
  have e : startOf d n + 64 * t + i = startOf d n + (BT * t + i) := by unfold BT; omega
  rw [e]; exact Buf.val_of_read h

theorem hV_of_rd {m : Mem} {d : Inst} {n hv j t c : Nat} {x : BF16}
    (h : rdB m d.h (hIdx d (cbase d n + t) hv c j) = some x) : hV m d (d.cb n + t) hv c j = x :=
  Buf.val_of_read h

theorem wc_of_rd {init : Mem} {d : Inst} {n hv t i c : Nat} {x : BF16}
    (h : rdB init d.w (wIdx d (rowOf d n) (startOf d n + (BT * t + i)) hv c) = some x) :
    wc init d n hv t i c = x.toReal := congrArg _ (wV_of_rd h)

theorem uc_of_rd {init : Mem} {d : Inst} {n hv t i j : Nat} {x : BF16}
    (h : rdB init d.u (uIdx d (rowOf d n) (startOf d n + (BT * t + i)) hv j) = some x) :
    uc init d n hv t i j = x.toReal := congrArg _ (uV_of_rd h)

theorem kc_of_rd {init : Mem} {d : Inst} {n hv t i c : Nat} {x : BF16}
    (h : rdB init d.k (kIdx d (rowOf d n) (startOf d n + (BT * t + i)) (kHead d hv) c) = some x) :
    kc init d n hv t i c = x.toReal := congrArg _ (kV_of_rd h)

theorem Hs_of_rd {m : Mem} {d : Inst} {n hv j t c : Nat} {x : BF16}
    (h : rdB m d.h (hIdx d (cbase d n + t) hv c j) = some x) : Hs m d n hv j t c = x.toReal :=
  congrArg _ (hV_of_rd h)

theorem gq_of_rd {init : Mem} {d : Inst} {n hv s : Nat} {x : F32}
    (h : rdF init d.g (gTok d n hv s) = some x) : gq init d n hv s = x.toReal :=
  congrArg _ (Buf.val_of_read h)

theorem hinV_of_rd {init : Mem} {d : Inst} {n hv c j : Nat} {x : F32}
    (h : rdF init d.hin (sIdx d n hv c j) = some x) : hinV init d n hv c j = x :=
  Buf.val_of_read h

/-- `g_last` is the gate at the chunk's last token. -/
theorem glast_eq {init : Mem} {d : Inst} {n hv t : Nat} (hG : d.useG = true) (hcl : 0 < cl d n t) :
    glast init d n hv t = gq init d n hv (BT * t + cl d n t - 1) := by
  simp only [glast, Claims.ChunkDeltaH.glast, hG, ite_true]
  congr 1
  unfold BT; omega

/-- The decay exponent of token `i`. -/
theorem dgv_eq {init : Mem} {d : Inst} {n hv t i : Nat} (hG : d.useG = true) :
    dgv init d n hv t i = glast init d n hv t - gq init d n hv (BT * t + i) := by
  simp only [dgv, Claims.ChunkDeltaH.dgv, hG, ite_true]
  rfl

/-- A bound on the exact value of a float element is one on its rational value. -/
theorem abs_toRat_le {f : Format} {x : FloatV f} {N : Nat} (h : |x.toReal| ≤ ((N : Nat) : ℝ)) :
    |x.toRat| ≤ (N : ℚ) := by
  have : |(x.toRat : ℝ)| ≤ ((N : ℚ) : ℝ) := by simpa [FloatV.toReal] using h
  exact_mod_cast this

/-- `Vals` at a token of a sequence: the `w` element read is finite and at most `2^16`. -/
theorem vals_w {d : Inst} (hd : d.ok) {init : Mem} (hV : Vals init d) {n hv s c : Nat}
    (hn : n < d.N) (hhv : hv < d.HV) (hs : s < lenOf d n) (hc : c < d.K) {x : BF16}
    (hx : rdB init d.w (wIdx d (rowOf d n) (startOf d n + s) hv c) = some x) :
    x.isFinite = true ∧ |x.toRat| ≤ 2 ^ 16 := by
  have h := hV.1.1.1.1.1.2 (rowOf d n) (row_lt hd hn) (startOf d n + s) (tok_lt hd hn hs) hv hhv c hc
  have e : wV init d (rowOf d n) (startOf d n + s) hv c = x := Buf.val_of_read hx
  rw [e] at h
  exact ⟨h.1, by have := abs_toRat_le (N := 2 ^ 16) h.2.2; push_cast at this; exact this⟩

/-- `Vals` at a token of a sequence: the `u` element read is finite and at most `2^16`. -/
theorem vals_u {d : Inst} (hd : d.ok) {init : Mem} (hV : Vals init d) {n hv s j : Nat}
    (hn : n < d.N) (hhv : hv < d.HV) (hs : s < lenOf d n) (hj : j < d.V) {x : BF16}
    (hx : rdB init d.u (uIdx d (rowOf d n) (startOf d n + s) hv j) = some x) :
    x.isFinite = true ∧ |x.toRat| ≤ 2 ^ 16 := by
  have h := hV.1.1.1.1.2 (rowOf d n) (row_lt hd hn) (startOf d n + s) (tok_lt hd hn hs) hv hhv j hj
  have e : uV init d (rowOf d n) (startOf d n + s) hv j = x := Buf.val_of_read hx
  rw [e] at h
  exact ⟨h.1, by have := abs_toRat_le (N := 2 ^ 16) h.2.2; push_cast at this; exact this⟩

/-- `Vals` at a token of a sequence: the `k` element read is finite and at most `2^16`. -/
theorem vals_k {d : Inst} (hd : d.ok) {init : Mem} (hV : Vals init d) {n hv s c : Nat}
    (hn : n < d.N) (hhv : hv < d.HV) (hs : s < lenOf d n) (hc : c < d.K) {x : BF16}
    (hx : rdB init d.k (kIdx d (rowOf d n) (startOf d n + s) (kHead d hv) c) = some x) :
    x.isFinite = true ∧ |x.toRat| ≤ 2 ^ 16 := by
  have h := hV.1.1.1.1.1.1 (rowOf d n) (row_lt hd hn) (startOf d n + s) (tok_lt hd hn hs)
    (kHead d hv) (kHead_lt hd hhv) c hc
  have e : kV init d (rowOf d n) (startOf d n + s) (kHead d hv) c = x := Buf.val_of_read hx
  rw [e] at h
  exact ⟨h.1, by have := abs_toRat_le (N := 2 ^ 16) h.2.2; push_cast at this; exact this⟩

/-- When the gate is used, its entries read from the initial memory are finite with absolute value
at most `2 ^ 24`. -/
theorem vals_g {d : Inst} (hd : d.ok) {init : Mem} (hV : Vals init d) (hG : d.useG = true)
    {n hv s : Nat} (hn : n < d.N) (hhv : hv < d.HV) (hs : s < lenOf d n) {x : F32}
    (hx : rdF init d.g (gTok d n hv s) = some x) :
    x.isFinite = true ∧ |x.toRat| ≤ 2 ^ 24 := by
  have h := hV.1.1.1.2 hG (rowOf d n) (row_lt hd hn) (startOf d n + s) (tok_lt hd hn hs) hv hhv
  have e : gV init d (rowOf d n) (startOf d n + s) hv = x := Buf.val_of_read hx
  rw [e] at h
  exact ⟨h.1, by have := abs_toRat_le (N := 2 ^ 24) h.2.2; push_cast at this; exact this⟩

/-- When the initial state is used, its entries are finite with absolute value at most `2 ^ 16`. -/
theorem vals_h0 {d : Inst} {init : Mem} (hV : Vals init d) (hU : d.useH0 = true)
    {n hv c j : Nat} (hn : n < d.N) (hhv : hv < d.HV) (hc : c < d.K) (hj : j < d.V) {x : F32}
    (hx : rdF init d.hin (sIdx d n hv c j) = some x) :
    x.isFinite = true ∧ |x.toRat| ≤ 2 ^ 16 := by
  have h := hV.1.1.2 hU n hn hv hhv c hc j hj
  have e : hinV init d n hv c j = x := Buf.val_of_read hx
  rw [e] at h
  exact ⟨h.1, by have := abs_toRat_le (N := 2 ^ 16) h.2.2; push_cast at this; exact this⟩

/-- The gate's range in chunk `t`: `g_last ≤ 8` and `g_last - g ≤ 8` for each token. -/
theorem Vals.glast_dgv {d : Inst} {init : Mem} (hV : Vals init d) {n hv t : Nat} (hn : n < d.N)
    (hhv : hv < d.HV) (ht : t < nch d n) :
    glast init d n hv t ≤ 8 ∧ ∀ i, i < cl d n t → dgv init d n hv t i ≤ 8 := by
  have h := hV.1.2 n hn hv hhv t ht
  refine ⟨by simpa using h.1.2, fun i hi => by simpa using (h.2 i hi).2⟩

/-- The padded rows' bound. -/
theorem Vals.padB_le {d : Inst} {init : Mem} (hV : Vals init d) {n hv t : Nat} (hn : n < d.N)
    (hhv : hv < d.HV) (ht : t ≤ nch d n) : padB init d n hv t ≤ 2 ^ 100 := by
  have h := hV.2 n hn hv hhv t (Nat.zero_le _) (by omega)
  exact_mod_cast h.2

end Claims.ChunkDeltaH.P
