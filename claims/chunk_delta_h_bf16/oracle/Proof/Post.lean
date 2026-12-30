import Proof.PostOk
import Proof.Foot

/-!
# `chunk_delta_h_bf16`: the programs' results give `Post`

Every column of every sequence and value head is a column of one program, which leaves `Col`
(`Proof.Defs`). The generated `Post` states, for the tensors' elements read from the initial
(inputs) and final (outputs) memory, the facts of `Ensures`: each is a clause of `Col` (the
clauses' finiteness conditions come from `Vals` and `StOk`, `Proof.PostOk`) once every element of
`h` and `v_new` is shown to belong to a sequence's chunk and token (`cover_h`, `cover_vn`).
-/

set_option maxHeartbeats 800000

namespace Claims.ChunkDeltaH.P

open TVA

/-- If `f 0 = 0` and `i < f m`, some step `n < m` has `f n ≤ i < f (n + 1)`. -/
theorem exists_step (f : Nat → Nat) (h0 : f 0 = 0) {i : Nat} :
    ∀ {m : Nat}, i < f m → ∃ n, n < m ∧ f n ≤ i ∧ i < f (n + 1)
  | 0, h => by rw [h0] at h; omega
  | m + 1, h => by
    by_cases hm : i < f m
    · obtain ⟨n, hn, h1, h2⟩ := exists_step f h0 hm
      exact ⟨n, by omega, h1, h2⟩
    · exact ⟨m, by omega, by omega, h⟩

/-- Every token of the batch belongs to a sequence. -/
theorem cover_vn {d : Inst} (hd : d.ok) {i0 i1 : Nat} (h0 : i0 < d.B) (h1 : i1 < d.T) :
    ∃ n s, n < d.N ∧ s < lenOf d n ∧ rowOf d n = i0 ∧ startOf d n + s = i1 := by
  by_cases hv : d.varlen = true
  · have hB := hd.var_B hv
    obtain ⟨n, hn, h2, h3⟩ : ∃ n, n < d.N ∧ d.cuAt n ≤ i1 ∧ i1 < d.cuAt (n + 1) :=
      exists_step (cuAt d) (hd.var_cu0 hv) (m := d.N) (i := i1) (by rw [cuAt_N hd hv]; exact h1)
    refine ⟨n, i1 - d.cuAt n, hn, ?_, ?_, ?_⟩
    · simp only [lenOf, hv, ite_true]; omega
    · simp only [rowOf, hv, ite_true]; omega
    · simp only [startOf, hv, ite_true]; omega
  · have hf : d.varlen = false := by simpa using hv
    refine ⟨i0, i1, by rw [hd.fixed_N hv]; exact h0, ?_, ?_, ?_⟩
    · simp [lenOf, hf]; exact h1
    · simp [rowOf, hf]
    · simp [startOf, hf]

/-- Every chunk row of `h` is a chunk of a sequence. -/
theorem cover_h {d : Inst} (hd : d.ok) {i0 : Nat}
    (h : i0 < d.B * (if d.varlen = true then d.cb d.N else (d.T + 64 - 1) / 64)) :
    ∃ n t, n < d.N ∧ t < nch d n ∧ cbase d n + t = i0 := by
  by_cases hv : d.varlen = true
  · have hB := hd.var_B hv
    simp only [hv, ite_true] at h
    obtain ⟨n, hn, h2, h3⟩ : ∃ n, n < d.N ∧ d.cb n ≤ i0 ∧ i0 < d.cb (n + 1) :=
      exists_step (cbase d) hd.cb0 (m := d.N) (i := i0) (by rw [hB, one_mul] at h; exact h)
    have hs := cbase_succ hd hn
    exact ⟨n, i0 - d.cb n, hn, by simp only [cbase] at hs ⊢; omega, by simp only [cbase] at hs ⊢; omega⟩
  · have hf : d.varlen = false := by simpa using hv
    simp only [hv, ite_false, Bool.false_eq_true] at h
    have hN := hd.fixed_N hv
    have hC : 0 < (d.T + 64 - 1) / 64 := by
      rcases Nat.eq_zero_or_pos ((d.T + 64 - 1) / 64) with h0 | h0
      · rw [h0] at h; simp at h
      · exact h0
    have hn : i0 / ((d.T + 64 - 1) / 64) < d.N := by
      rw [hN, Nat.div_lt_iff_lt_mul hC]; exact h
    refine ⟨i0 / ((d.T + 64 - 1) / 64), i0 % ((d.T + 64 - 1) / 64), hn, ?_, ?_⟩
    · rw [nch_fixed hf]; unfold BT; exact Nat.mod_lt _ hC
    · rw [cbase_fixed hd hf (by omega)]
      unfold BT
      have := Nat.div_add_mod i0 ((d.T + 64 - 1) / 64)
      rw [mul_comm]; exact this

/-- Each column's facts, from the programs' results. -/
theorem col_of_locals {d : Inst} (hd : d.ok) {init fin : Mem}
    (hloc : ∀ i : Fin (launch d).size, ∃ m, Q d init i m ∧ ∀ x ∈ Rset d ∪ W d i, fin x = m x)
    {n hv j : Nat} (hn : n < d.N) (hhv : hv < d.HV) (hj : j < d.V) : Col d init fin n hv j := by
  have hjv : j / BV < NV d := by unfold NV BV at *; omega
  obtain ⟨i, hi⟩ : ∃ i, i = progOf d n hv (j / BV) := ⟨_, rfl⟩
  have hlt : i < gridN d := by
    have h1 : n * d.HV + hv < d.N * d.HV := pair_lt hn hhv
    have h2 := pair_lt h1 hjv
    have : gridN d = d.N * d.HV * NV d := by unfold gridN; change NV d * d.N * d.HV = _; ring
    rw [hi, this]; exact h2
  obtain ⟨hn1, hhv1, hjv1, hdec⟩ := decode hd hlt
  have hdec' := hdec.trans hi
  unfold progOf at hdec'
  obtain ⟨h1, h2⟩ := pair_inj hjv1 hjv hdec'
  obtain ⟨h3, h4⟩ := pair_inj hhv1 hhv h1
  have hblk : inBlk d (jvOf d i) (BV * jvOf d i + j % BV) := by
    rw [h2]; unfold inBlk BV at *; omega
  have hjj : j % BV < BV := Nat.mod_lt _ (by unfold BV; omega)
  have ej : BV * jvOf d i + j % BV = j := by rw [h2]; unfold BV; omega
  obtain ⟨m, hQ, hframe⟩ := hloc ⟨i, by rw [launch_size]; exact hlt⟩
  have hC := hQ (j % BV) hjj hblk
  have hsub := colCells_sub_W hd hlt hjj hblk
  rw [h3, h4, ej] at hC hsub
  refine (Col_congr (m := m) (m' := fin) fun x hx => ?_).mp hC
  exact hframe x (Or.inr (hsub hx))

/-- **The programs' results give `Post`.** -/
theorem post_of_locals {d : Inst} (hd : d.ok) {init fin : Mem} (hpre : Pre d init)
    (hloc : ∀ i : Fin (launch d).size, ∃ m, Q d init i m ∧ ∀ x ∈ Rset d ∪ W d i, fin x = m x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ W d i) → fin x = init x) : Post d init fin := by
  have hCol : ∀ n hv j, n < d.N → hv < d.HV → j < d.V → Col d init fin n hv j :=
    fun n hv j hn hhv hj => col_of_locals hd hloc hn hhv hj
  refine ⟨kV init d, wV init d, uV init d, gV init d, hV fin d, vnV fin d, hinV init d, htV fin d,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro i0 i1 i2 i3 h0 h1 h2 h3
    obtain ⟨x, hx⟩ := Buf.read_some d.k hpre.1 (hd.k_fits i0 i1 i2 i3 h0 h1 h2 h3)
    have hb : Buf.val init d.k (kIdx d i0 i1 i2 i3) = x := Buf.val_of_read (by rw [kIdx_eq]; exact hx)
    show _ = some (Buf.val init d.k (kIdx d i0 i1 i2 i3))
    rw [hb]; exact hx
  · intro i0 i1 i2 i3 h0 h1 h2 h3
    obtain ⟨x, hx⟩ := Buf.read_some d.w hpre.2.1 (hd.w_fits i0 i1 i2 i3 h0 h1 h2 h3)
    have hb : Buf.val init d.w (wIdx d i0 i1 i2 i3) = x := Buf.val_of_read (by rw [wIdx_eq]; exact hx)
    show _ = some (Buf.val init d.w (wIdx d i0 i1 i2 i3))
    rw [hb]; exact hx
  · intro i0 i1 i2 i3 h0 h1 h2 h3
    obtain ⟨x, hx⟩ := Buf.read_some d.u hpre.2.2.1 (hd.u_fits i0 i1 i2 i3 h0 h1 h2 h3)
    have hb : Buf.val init d.u (uIdx d i0 i1 i2 i3) = x := Buf.val_of_read (by rw [uIdx_eq]; exact hx)
    show _ = some (Buf.val init d.u (uIdx d i0 i1 i2 i3))
    rw [hb]; exact hx
  · intro hG i0 i1 i2 h0 h1 h2
    obtain ⟨x, hx⟩ := Buf.read_some d.g (hpre.2.2.2.1 hG) (hd.g_fits hG i0 i1 i2 h0 h1 h2)
    have hb : Buf.val init d.g (gIdx d i0 i1 i2) = x := Buf.val_of_read (by rw [gIdx_eq]; exact hx)
    show _ = some (Buf.val init d.g (gIdx d i0 i1 i2))
    rw [hb]; exact hx
  · intro i0 i1 i2 i3 h0 h1 h2 h3
    obtain ⟨n, t, hn, ht, rfl⟩ := cover_h hd h0
    obtain ⟨x, hx⟩ := (hCol n i1 i3 hn h1 h3).2.1 t ht i2 h2
    have hb := Buf.val_of_read hx
    rw [← hIdx_eq] at *
    show _ = some (Buf.val fin d.h (hIdx d (cbase d n + t) i1 i2 i3))
    rw [hb]; exact hx
  · intro i0 i1 i2 i3 h0 h1 h2 h3
    obtain ⟨n, s, hn, hs, rfl, rfl⟩ := cover_vn hd h0 h1
    obtain ⟨x, hx, -⟩ := (hCol n i2 i3 hn h2 h3).1 s hs
    have hb := Buf.val_of_read hx
    rw [← vnIdx_eq] at *
    show _ = some (Buf.val fin d.vn (uIdx d (rowOf d n) (startOf d n + s) i2 i3))
    rw [hb]; exact hx
  · intro hU i0 i1 i2 i3 h0 h1 h2 h3
    obtain ⟨x, hx⟩ := Buf.read_some d.hin (hpre.2.2.2.2.2.2.1 hU)
      (hd.hin_fits hU i0 i1 i2 i3 h0 h1 h2 h3)
    have hb : Buf.val init d.hin (sIdx d i0 i1 i2 i3) = x := Buf.val_of_read (by rw [hinIdx_eq]; exact hx)
    show _ = some (Buf.val init d.hin (sIdx d i0 i1 i2 i3))
    rw [hb]; exact hx
  · intro hst i0 i1 i2 i3 h0 h1 h2 h3
    obtain ⟨Y, -, -, -, hT⟩ := (hCol i0 i1 i3 h0 h1 h3).2.2
    have hx := hT hst i2 h2
    have hb := Buf.val_of_read hx
    rw [← htIdx_eq] at *
    show _ = some (Buf.val fin d.ht (sIdx d i0 i1 i2 i3))
    rw [hb]; exact hx
  · refine ⟨?_, ?_⟩
    · intro n hn hv hhv j hj s hs Vh hSt
      obtain ⟨x, hx, hxx⟩ := (hCol n hv j hn hhv hj).1 s hs
      have hb : vnV fin d (rowOf d n) (startOf d n + s) hv j = x := Buf.val_of_read hx
      have hS : ∀ t', t' ≤ s / BT → StOk fin d n hv j t' := fun t' ht' =>
        hSt t' (Nat.zero_le _) (by unfold BT at ht'; omega)
      obtain ⟨h1, h2⟩ := hxx Vh hS
      have hi : s % 64 < cl d n (s / 64) := by rw [cl_eq']; unfold BT; omega
      have hS0 : StOk fin d n hv j (s / 64) := hSt (s / 64) (Nat.zero_le _) (by omega)
      rw [hb]
      exact ⟨h1, h1, vrefS_ok' Vh hd hn hhv hj hS0 hi, tolV_ok' Vh hd hn hhv hj hS0 hi, h2⟩
    · intro n hn hv hhv j hj
      obtain ⟨-, -, Y, hY0, hY1, hY2, hY3⟩ := hCol n hv j hn hhv hj
      refine ⟨Y, ⟨⟨?_, ?_⟩, ?_⟩, ?_⟩
      · intro Vh c hc
        obtain ⟨f1, f2⟩ := hY0 Vh c hc
        refine ⟨f1, f1, ?_, f2⟩
        intro hU
        exact (Vh.1.1.2 hU n hn hv hhv c hc j hj).1
      · intro t ht c hc hfin
        exact Buf.val_of_read (hY1 t ht c hc hfin)
      · intro t ht Vh hSt
        have hS : ∀ t', t' ≤ t → StOk fin d n hv j t' := fun t' h =>
          hSt t' (Nat.zero_le _) (by omega)
        obtain ⟨hfin, hnorm⟩ := hY2 t ht Vh hS
        have hS0 : StOk fin d n hv j t := hS t le_rfl
        refine ⟨hfin, fun c hc => ⟨(hfin c hc).2, Step_ok' Vh hd hn hhv hj hS0 ht (hfin c hc).1 hc⟩,
          errStep_ok' Vh hd hn hhv hj hS0 ht, ?_⟩
        simpa only [Claims.ChunkDeltaH.colNorm, zpow_ofNat] using hnorm
      · intro hst c hc
        exact Buf.val_of_read (hY3 hst c hc)
  · intro z hz
    refine hfr z fun i hzi => hz ?_
    exact W_sub_outputs hd (lt_of_lt_of_eq i.isLt (launch_size d)) hzi

end Claims.ChunkDeltaH.P
