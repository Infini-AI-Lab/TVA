import Proof.TripAux

/-!
# `chunk_delta_h_bf16`: the main loop

The main loop is `tl.forRange 0 NT 1 st0 body` with `NT = nch` trips (variable length: the `int64`
induction variable; fixed length: the `int32` one); trip `t` runs the body with `i_t = t`.
-/

set_option maxHeartbeats 800000

namespace Claims.ChunkDeltaH.P

open TVA

/-- **The `int64` loop** is a loop of `nch` trips. -/
theorem safe_loop_var {d : Inst} (hd : d.ok) {E : Env} {R : Set Int} {σ α : Type} {n : Nat}
    (hn : n < d.N) {NT : I64} (hNT : NT.toInt = (nch d n : Int))
    {I : Nat → σ → Mem → Prop} {Wt : Nat → Set Int} {Wk : Set Int} {Qf : α → Mem → Prop} {m : Mem}
    (body : I64 → σ → Prog σ) {st0 : σ} {k : σ → Prog α}
    (hWt : ∀ t u, t < u → u < nch d n → Disjoint (Wt t) (Wt u))
    (hdis : Disjoint (iterW Wt (nch d n)) Wk) (h0 : I 0 st0 m)
    (hstep : ∀ t, t < nch d n → ∀ i_t : I64, i_t.toInt = (t : Int) →
      ∀ st m₁, I t st m₁ → Safe E R (Wt t) (fun st' m₂ => I (t + 1) st' m₂) m₁ (body i_t st))
    (hk : ∀ st m₁, I (nch d n) st m₁ → Safe E R Wk Qf m₁ (k st)) :
    Safe E R (iterW Wt (nch d n) ∪ Wk) Qf m
      (tl.forRange (IntV.ofInt 0 : I64) NT (IntV.ofInt 1 : I64) st0 body >>= k) := by
  have hT22 := hd.T_ctx
  have hlen : lenOf d n ≤ d.T := by have := start_add_len_le hd hn; omega
  have hnch : nch d n ≤ 2 ^ 16 := by simp only [nch, BT]; omega
  have hlo : (IntV.ofInt 0 : I64).toInt = 0 := IntV.toInt_ofInt_zero
  have hstp : (IntV.ofInt 1 : I64).toInt = 1 := IntV.toInt_ofInt_one (by norm_num)
  have hrange : tl.RangeOk (IntV.ofInt 0 : I64) NT (IntV.ofInt 1 : I64) := by
    unfold tl.RangeOk
    rw [hlo, hstp, hNT]
    simp only [IntV.maxInt, ite_true]
    refine ⟨by norm_num, ?_, by norm_num, by norm_num⟩
    have : (nch d n : Int) ≤ 2 ^ 16 := by exact_mod_cast hnch
    norm_num; linarith
  have hc : tl.tripCount (IntV.ofInt 0 : I64).toInt NT.toInt (IntV.ofInt 1 : I64).toInt = nch d n := by
    rw [hlo, hstp, hNT]; simp [tl.tripCount]
  have key := safe_forRange hrange I Wt (Wk := Wk) (m := m) (k := k) (init := st0) (body := body)
    (by rw [hc]; exact hWt) (by rw [hc]; exact hdis) h0 (fun t ht st m₁ hI => ?_) (by rw [hc]; exact hk)
  · rw [hc] at key; exact key
  · rw [hc] at ht
    have hiT : (IntV.ofInt ((IntV.ofInt 0 : I64).toInt + t * (IntV.ofInt 1 : I64).toInt) : I64).toInt = (t : Int) := by
      rw [hlo, hstp, zero_add, mul_one]
      exact IntV.I64.toInt_ofInt ⟨by omega, by omega⟩
    exact hstep t ht _ hiT st m₁ hI

/-- **The `int32` loop** is a loop of `nch` trips. -/
theorem safe_loop_fix {d : Inst} (hd : d.ok) {E : Env} {R : Set Int} {σ α : Type} {n : Nat}
    (hn : n < d.N) (hfix : d.varlen = false) {NT : I32} (hNT : NT.toInt = (nch d n : Int))
    {I : Nat → σ → Mem → Prop} {Wt : Nat → Set Int} {Wk : Set Int} {Qf : α → Mem → Prop} {m : Mem}
    (body : I32 → σ → Prog σ) {st0 : σ} {k : σ → Prog α}
    (hWt : ∀ t u, t < u → u < nch d n → Disjoint (Wt t) (Wt u))
    (hdis : Disjoint (iterW Wt (nch d n)) Wk) (h0 : I 0 st0 m)
    (hstep : ∀ t, t < nch d n → ∀ i_t : I32, i_t.toInt = (t : Int) →
      ∀ st m₁, I t st m₁ → Safe E R (Wt t) (fun st' m₂ => I (t + 1) st' m₂) m₁ (body i_t st))
    (hk : ∀ st m₁, I (nch d n) st m₁ → Safe E R Wk Qf m₁ (k st)) :
    Safe E R (iterW Wt (nch d n) ∪ Wk) Qf m
      (tl.forRange (IntV.ofInt 0 : I32) NT (IntV.ofInt 1 : I32) st0 body >>= k) := by
  have hT22 := hd.T_ctx
  have hlenT : lenOf d n = d.T := by simp [lenOf, hfix]
  have hTl := hd.T_lt
  have hnch : nch d n ≤ 2 ^ 16 := by simp only [nch, BT]; omega
  have hlo : (IntV.ofInt 0 : I32).toInt = 0 := IntV.toInt_ofInt_zero
  have hstp : (IntV.ofInt 1 : I32).toInt = 1 := IntV.toInt_ofInt_one (by norm_num)
  have hrange : tl.RangeOk (IntV.ofInt 0 : I32) NT (IntV.ofInt 1 : I32) := by
    unfold tl.RangeOk
    rw [hlo, hstp, hNT]
    simp only [IntV.maxInt, ite_true]
    refine ⟨by norm_num, ?_, by norm_num, by norm_num⟩
    have : (nch d n : Int) ≤ 2 ^ 16 := by exact_mod_cast hnch
    norm_num; linarith
  have hc : tl.tripCount (IntV.ofInt 0 : I32).toInt NT.toInt (IntV.ofInt 1 : I32).toInt = nch d n := by
    rw [hlo, hstp, hNT]; simp [tl.tripCount]
  have key := safe_forRange hrange I Wt (Wk := Wk) (m := m) (k := k) (init := st0) (body := body)
    (by rw [hc]; exact hWt) (by rw [hc]; exact hdis) h0 (fun t ht st m₁ hI => ?_) (by rw [hc]; exact hk)
  · rw [hc] at key; exact key
  · rw [hc] at ht
    have hiT32 : (IntV.ofInt ((IntV.ofInt 0 : I32).toInt + t * (IntV.ofInt 1 : I32).toInt) : I32).toInt = (t : Int) := by
      rw [hlo, hstp, zero_add, mul_one]
      exact IntV.I32.toInt_ofInt ⟨by omega, by omega⟩
    exact hstep t ht _ hiT32 st m₁ hI

end Claims.ChunkDeltaH.P
