import Proof.Consts

section
/-!
# What the generated `Pre` gives, on the values read from the initial memory

The generated `Pre` names the input values by functions (`b_start_loc`, `b_seq_len`, `q`, `k`, `v`)
and states the `Assumes` about them; the functions agree with what the initial memory holds at
every element of the tensors (the reads). `assumes_of_pre` moves the `Assumes` to the readers
`bslF d init`, ..., and the lemmas below are its consequences the walk uses: the sequences' bounds,
the finiteness of the values, the bound on the scores' magnitudes, and the `Ensures`' finiteness
conditions.
-/

namespace Claims.PrefillAttnVarlen

open TVA

/-! ## `kv_group_num` -/

theorem kvg_eq {d : Inst} (hd : d.ok) : kvg d = d.H / d.HKV := hd.kv_group

/-- `kv_group_num ≥ 1`. -/
theorem kvg_pos {d : Inst} (hd : d.ok) (hH : 0 < d.H) : 0 < kvg d := by
  have hdv : d.HKV ∣ d.H := Nat.dvd_of_mod_eq_zero hd.kv_dvd
  rw [kvg_eq hd]
  exact Nat.div_pos (Nat.le_of_dvd hH hdv) hd.kv_pos

/-- `kv_group_num` divides: the key/value head of a query head is a key/value head. -/
theorem kvh_lt {d : Inst} (hd : d.ok) {h : Nat} (hh : h < d.H) : kvh d h < d.HKV := by
  have hdv : d.HKV ∣ d.H := Nat.dvd_of_mod_eq_zero hd.kv_dvd
  have hkv : 0 < kvg d := kvg_pos hd (by omega)
  unfold kvh
  rw [Nat.div_lt_iff_lt_mul hkv]
  have : d.HKV * kvg d = d.H := by rw [kvg_eq hd]; exact Nat.mul_div_cancel' hdv
  omega

/-! ## `int32` element offsets -/

/-- The claim's `int32` offset bound, over `ℤ`, in `ℕ` form (for a nonempty tensor). -/
theorem i32N {T H s0 s1 L : Nat} (hT : 0 < T) (hH : 0 < H)
    (h : (((T : ℤ) - 1) * s0 + ((H : ℤ) - 1) * s1) + L ≤ ((2 ^ 31 : ℕ) : ℤ)) :
    (T - 1) * s0 + (H - 1) * s1 + L ≤ 2 ^ 31 := by
  obtain ⟨T', rfl⟩ : ∃ T', T = T' + 1 := ⟨T - 1, by omega⟩
  obtain ⟨H', rfl⟩ : ∃ H', H = H' + 1 := ⟨H - 1, by omega⟩
  simp only [Nat.add_sub_cancel]
  push_cast at h
  have : ((T' * s0 + H' * s1 + L : ℕ) : ℤ) ≤ ((2 ^ 31 : ℕ) : ℤ) := by push_cast; linarith
  exact_mod_cast this

/-! ## `sm_scale` -/

/-- `sm_scale` as a rational in `[2^-64, 2^64]`. -/
theorem scale_rat {d : Inst} (hd : d.ok) :
    d.sm_scale.isFinite = true ∧ (1 / 2 ^ 64 : ℚ) ≤ d.sm_scale.toRat ∧ d.sm_scale.toRat ≤ 2 ^ 64 := by
  obtain ⟨⟨hf, h1⟩, ⟨-, h2⟩⟩ := hd.scale
  refine ⟨hf, ?_, ?_⟩
  · have e : (2 : ℝ) ^ (-64 : ℤ) = ((1 / 2 ^ 64 : ℚ) : ℝ) := by norm_num
    have h1' : ((1 / 2 ^ 64 : ℚ) : ℝ) ≤ (d.sm_scale.toRat : ℝ) := by rw [← e]; exact h1
    exact_mod_cast h1'
  · have h2' : (d.sm_scale.toRat : ℝ) ≤ ((2 ^ 64 : ℚ) : ℝ) := by
      have : ((2 ^ 64 : ℕ) : ℝ) = ((2 ^ 64 : ℚ) : ℝ) := by norm_num
      rw [← this]; exact h2
    exact_mod_cast h2'

/-! ## The `Assumes` on the values read from the memory -/

/-- **The `Assumes` hold of the values the initial memory holds.** -/
theorem assumes_of_pre {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) :
    Assumes d (bslF d init) (bsqF d init) (qF d init) (kF d init) (vF d init) := by
  obtain ⟨-, -, -, -, -, -, bsl, bsq, q, k, v, h1, h2, h3, h4, h5, A⟩ := hpre
  have hst : ∀ b, b < d.batch → bslF d init b = bsl b := fun b hb => by
    unfold bslF; rw [h1 b hb]; rfl
  have hsq : ∀ b, b < d.batch → bsqF d init b = bsq b := fun b hb => by
    unfold bsqF; rw [h2 b hb]; rfl
  have hq : ∀ i0 i1 i2, i0 < d.total → i1 < d.H → i2 < d.Lk → qF d init i0 i1 i2 = q i0 i1 i2 :=
    fun i0 i1 i2 a b c => by unfold qF; rw [h3 i0 i1 i2 a b c]; rfl
  have hk : ∀ i0 i1 i2, i0 < d.total → i1 < d.HKV → i2 < d.Lk → kF d init i0 i1 i2 = k i0 i1 i2 :=
    fun i0 i1 i2 a b c => by unfold kF; rw [h4 i0 i1 i2 a b c]; rfl
  have hv : ∀ i0 i1 i2, i0 < d.total → i1 < d.HKV → i2 < d.Lk → vF d init i0 i1 i2 = v i0 i1 i2 :=
    fun i0 i1 i2 a b c => by unfold vF; rw [h5 i0 i1 i2 a b c]; rfl
  have hstE : ∀ b, b < d.batch → st d (bslF d init) b = st d bsl b := fun b hb => by
    unfold st; rw [hst b hb]
  have hlnE : ∀ b, b < d.batch → ln d (bsqF d init) b = ln d bsq b := fun b hb => by
    unfold ln; rw [hsq b hb]
  have hseq : ∀ b, b < d.batch → st d bsl b + ln d bsq b ≤ d.total := fun b hb => by
    have := A.seq_ok b hb
    unfold st ln; omega
  have hkvh : ∀ h, h < d.H → h / d.kv_group_num < d.HKV := fun h hh => kvh_lt hd hh
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro b hb
    have := A.seq_ok b hb
    rwa [hst b hb, hsq b hb]
  · intro b hb b2 hb2
    rintro ⟨⟨hne, hl1⟩, hl2⟩
    rw [hlnE b hb] at hl1
    rw [hlnE b2 hb2] at hl2
    rw [hstE b hb, hstE b2 hb2, hlnE b hb, hlnE b2 hb2]
    exact A.seq_disj b hb b2 hb2 ⟨⟨hne, hl1⟩, hl2⟩
  · intro b hb p hp h hh e he
    rw [hlnE b hb] at hp
    have hT := hseq b hb
    rw [hstE b hb, hq _ h e (by omega) hh he]
    exact A.vals_q b hb p hp h hh e he
  · intro b hb j hj g hg e he
    rw [hlnE b hb] at hj
    have hT := hseq b hb
    rw [hstE b hb, hk _ g e (by omega) hg he, hv _ g e (by omega) hg he]
    exact A.vals_kv b hb j hj g hg e he
  · intro b hb h hh p hp j hj
    rw [hlnE b hb] at hp hj
    have hT := hseq b hb
    have hg := hkvh h hh
    have hE : scoremag d (qF d init) (kF d init) (bslF d init) b h p j =
        scoremag d q k bsl b h p j := by
      unfold scoremag
      rw [hstE b hb]
      congr 1
      refine Finset.sum_congr rfl fun e he => ?_
      rw [hq _ h e (by omega) hh (Finset.mem_range.1 he), hk _ _ e (by omega) hg (Finset.mem_range.1 he)]
    have hO : scoremag_ok d (qF d init) (kF d init) (bslF d init) b h p j ↔
        scoremag_ok d q k bsl b h p j := by
      unfold scoremag_ok
      rw [hstE b hb]
      refine and_congr Iff.rfl (forall_congr' fun e => imp_congr_right fun he => ?_)
      rw [hq _ h e (by omega) hh he, hk _ _ e (by omega) hg he]
    obtain ⟨a1, a2⟩ := A.vals_score b hb h hh p hp j hj
    exact ⟨hO.2 a1, by rw [hE]; exact a2⟩

/-! ## Consequences the walk uses -/

variable {d : Inst} {init : Mem}

/-- A sequence of the batch lies inside the tokens. -/
theorem seq_le (hd : d.ok) (hpre : Pre d init) {b : Nat} (hb : b < d.batch) :
    startOf d init b + lenOf d init b ≤ d.total := by
  have := (assumes_of_pre hd hpre).seq_ok b hb
  unfold startOf lenOf st ln; omega

/-- A sequence is at most `max_input_len` long. -/
theorem lenOf_le (hd : d.ok) (hpre : Pre d init) {b : Nat} (hb : b < d.batch) :
    lenOf d init b ≤ d.maxLen := by
  have := (assumes_of_pre hd hpre).seq_ok b hb
  unfold lenOf ln; omega

/-- A sequence of the batch is at most `2^17` long. -/
theorem len_le (hd : d.ok) (hpre : Pre d init) {b : Nat} (hb : b < d.batch) :
    lenOf d init b ≤ 2 ^ 17 := by
  have := lenOf_le hd hpre hb
  have := hd.maxLen_le
  omega

/-- A query component of a sequence is finite. -/
theorem q_fin (hd : d.ok) (hpre : Pre d init) {b p h e : Nat} (hb : b < d.batch)
    (hp : p < lenOf d init b) (hh : h < d.H) (he : e < d.Lk) :
    (qF d init (startOf d init b + p) h e).isFinite = true :=
  (assumes_of_pre hd hpre).vals_q b hb p hp h hh e he

/-- A key component of a sequence is finite. -/
theorem k_fin (hd : d.ok) (hpre : Pre d init) {b j g e : Nat} (hb : b < d.batch)
    (hj : j < lenOf d init b) (hg : g < d.HKV) (he : e < d.Lk) :
    (kF d init (startOf d init b + j) g e).isFinite = true :=
  ((assumes_of_pre hd hpre).vals_kv b hb j hj g hg e he).1.1

/-- A value component of a sequence is finite. -/
theorem v_fin (hd : d.ok) (hpre : Pre d init) {b j g e : Nat} (hb : b < d.batch)
    (hj : j < lenOf d init b) (hg : g < d.HKV) (he : e < d.Lk) :
    (vF d init (startOf d init b + j) g e).isFinite = true :=
  ((assumes_of_pre hd hpre).vals_kv b hb j hj g hg e he).1.2

/-- A value component of a sequence is at most `2^120`. -/
theorem v_le (hd : d.ok) (hpre : Pre d init) {b j g e : Nat} (hb : b < d.batch)
    (hj : j < lenOf d init b) (hg : g < d.HKV) (he : e < d.Lk) :
    |(vF d init (startOf d init b + j) g e).toReal| ≤ ((2 ^ 120 : ℕ) : ℝ) :=
  ((assumes_of_pre hd hpre).vals_kv b hb j hj g hg e he).2.2

/-- A query–key pair of a sequence has score magnitude at most `2^12`. -/
theorem scoreMag_le (hd : d.ok) (hpre : Pre d init) {b h p j : Nat} (hb : b < d.batch)
    (hh : h < d.H) (hp : p < lenOf d init b) (hj : j < lenOf d init b) :
    scoreMag d init b h p j ≤ 2 ^ 12 := by
  have := ((assumes_of_pre hd hpre).vals_score b hb h hh p hp j hj).2
  exact_mod_cast this

/-- The last key a row attends: `p` when causal, else the sequence's last. -/
theorem lastKey_eq (d : Inst) (init : Mem) (b p : Nat) :
    lastKey d init b p = if d.causal = true then p else lenOf d init b - 1 := by
  unfold lastKey lastk lenOf ln
  split_ifs
  · rfl
  · omega

/-- The last key a row attends is inside the sequence. -/
theorem lastKey_lt {b p : Nat} (hp : p < lenOf d init b) : lastKey d init b p < lenOf d init b := by
  rw [lastKey_eq]
  split_ifs <;> omega

/-- `scoreMag` with the products under the cast, as `Floats.score_lane` states them. -/
theorem scoreMag_eq (d : Inst) (m : Mem) (b h p j : Nat) :
    scoreMag d m b h p j = (d.sm_scale.toRat : ℝ) * ∑ e ∈ Finset.range d.Lk,
      ((Device.liftMag .bf16 (qv d m b h p e) * Device.liftMag .bf16 (kv d m b h j e) : ℚ) : ℝ) := by
  unfold scoreMag scoremag
  simp only [FloatV.toReal, qv, kv, Rat.cast_mul]
  rfl

/-- `vSum` as the sum of the rationals the walk uses. -/
theorem vSum_eq (d : Inst) (m : Mem) (b h p e : Nat) :
    vSum d m b h p e = ∑ j ∈ Finset.range (lastKey d m b p + 1), |((vv d m b h j e : ℚ) : ℝ)| := rfl

/-- Every attended score magnitude is at most the row's bound `Xrow`. -/
theorem le_Xrow {b h p j : Nat} (hj : j ≤ lastKey d init b p) :
    scoreMag d init b h p j ≤ Xrow d init b h p := by
  unfold Xrow xrow
  exact le_ciSup (f := fun j_ : Fin (lastk d (bsqF d init) b p + 1) =>
    scoremag d (qF d init) (kF d init) (bslF d init) b h p j_.val)
    (Set.finite_range _).bddAbove ⟨j, by unfold lastKey at hj; omega⟩

/-- `Xrow` is at most any common bound of the attended score magnitudes. -/
theorem Xrow_le {b h p : Nat} {B : ℝ}
    (hB : ∀ j, j ≤ lastKey d init b p → scoreMag d init b h p j ≤ B) : Xrow d init b h p ≤ B := by
  unfold Xrow xrow
  exact ciSup_le fun j_ => hB j_.val (by have := j_.isLt; unfold lastKey; omega)

/-- A value component is at most `2^120`, as the cast of the rational the walk uses. -/
theorem vv_le (hd : d.ok) (hpre : Pre d init) {b j h e : Nat} (hb : b < d.batch)
    (hj : j < lenOf d init b) (hh : h < d.H) (he : e < d.Lk) :
    |((vv d init b h j e : ℚ) : ℝ)| ≤ 2 ^ 120 := by
  have := v_le hd hpre hb hj (kvh_lt hd hh) he
  have e : ((2 ^ 120 : ℕ) : ℝ) = 2 ^ 120 := by norm_num
  rw [e] at this
  exact this

/-! ## The `Ensures`' finiteness conditions -/

theorem scoremag_ok_of (hd : d.ok) (hpre : Pre d init) {b h p j : Nat} (hb : b < d.batch)
    (hh : h < d.H) (hp : p < lenOf d init b) (hj : j < lenOf d init b) :
    scoremag_ok d (qF d init) (kF d init) (bslF d init) b h p j :=
  ((assumes_of_pre hd hpre).vals_score b hb h hh p hp j hj).1

theorem score_ok_of (hd : d.ok) (hpre : Pre d init) {b h p j : Nat} (hb : b < d.batch)
    (hh : h < d.H) (hp : p < lenOf d init b) (hj : j < lenOf d init b) :
    score_ok d (qF d init) (kF d init) (bslF d init) b h p j :=
  scoremag_ok_of hd hpre hb hh hp hj

end Claims.PrefillAttnVarlen

end
