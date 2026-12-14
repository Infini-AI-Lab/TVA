import Proof.Spec

/-!
# Facts about a valid row

The bounds `Pre` gives about the row of new token `i` of request `b`: its score bound, its keys,
its values, and its trip counts; and the positions the loops have seen at their start and end.
-/

namespace Claims.ExtendAttn

open TVA

private theorem rf_kvh_lt {d : Inst} (hd : d.ok) {h : Nat} (hh : h < d.H) : kvh d h < d.HKV := by
  have hpos := hd.kv_pos
  have hkv : 0 < d.kv_group_num := by
    rw [hd.kv_group]; exact Nat.div_pos (Nat.le_of_dvd (by omega) (Nat.dvd_of_mod_eq_zero hd.kv_dvd)) hpos
  unfold kvh
  rw [Nat.div_lt_iff_lt_mul hkv]
  have : d.HKV * d.kv_group_num = d.H := by rw [hd.kv_group]; exact Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero hd.kv_dvd)
  omega

private theorem rf_bm_pos {d : Inst} (hd : d.ok) : 0 < d.BM := by
  rw [hd.bm]; split_ifs <;> omega

private theorem rf_sig_nonneg {d : Inst} (hd : d.ok) : 0 ≤ sig d := by
  have h := hd.scale_lo
  exact le_trans (by norm_num) h

private theorem rf_scoreMag_nonneg {d : Inst} {init : Mem} (hd : d.ok) (pu : PreU d init) (b h i j : Nat) :
    0 ≤ pu.scoremag b h i j := by
  rw [PreU.scoremag_eq]
  refine mul_nonneg (rf_sig_nonneg hd) (Finset.sum_nonneg fun e _ => ?_)
  have := mul_nonneg (Device.liftMag_nonneg .bf16 (pu.qv b h i e))
    (Device.liftMag_nonneg .bf16 (pu.keyK b h j e))
  exact_mod_cast this

private theorem rf_own_mem {d : Inst} {init : Mem} (pu : PreU d init) {b : Nat}
    (hb : b < d.batch) {i : Nat} (hi : i < pu.ext b) :
    pu.pre b + i ∈ pu.keys b i := by
  rw [PreU.mem_keys, PreU.att_iff]
  refine ⟨by omega, Or.inr ?_, Or.inr (by omega)⟩
  · by_cases hcm : d.cm = true
    · have hm := (mask_facts pu hcm hb).2.2 i hi
      have e : pu.pre b + i - pu.pre b = i := by omega
      simp only [hcm, ite_true, e]
      exact hm.1
    · simp [hcm]

private theorem rf_mem_keys_le {d : Inst} {init : Mem} (pu : PreU d init) {b : Nat}
    (hb : b < d.batch) {i : Nat} (hi : i < pu.ext b) {j : Nat}
    (hj : j ∈ pu.keys b i) : j < pu.pre b + i + 1 := by
  rw [PreU.mem_keys, PreU.att_iff] at hj
  obtain ⟨hj1, hj2, -⟩ := hj
  by_cases hcm : d.cm = true
  · have hm := (mask_facts pu hcm hb).2.2 i hi
    simp only [hcm, ite_true] at hj2
    rcases hj2 with h | h
    · omega
    · by_contra hc
      have := hm.2 (j - pu.pre b) (by omega) (by omega)
      rw [this] at h; exact absurd h (by simp)
  · simp only [hcm, Bool.false_eq_true, ite_false] at hj2
    rcases hj2 with h | h <;> omega

private theorem rf_fin_keys {d : Inst} {init : Mem} (pu : PreU d init) (b i : Nat) :
    Finite {j : Nat // j < pu.pre b + pu.ext b ∧ pu.att b i j} :=
  ((Set.finite_Iio (pu.pre b + pu.ext b)).subset (fun j hj => hj.1)).to_subtype

private theorem rf_xrow_le {d : Inst} {init : Mem} (pu : PreU d init) {b h i : Nat} {c : ℝ}
    (hne : (pu.keys b i).Nonempty) (hc : ∀ j ∈ pu.keys b i, pu.scoremag b h i j ≤ c) :
    pu.xrow b h i ≤ c := by
  obtain ⟨j0, hj0⟩ := hne
  rw [PreU.mem_keys] at hj0
  haveI : Nonempty {j : Nat // j < pu.pre b + pu.ext b ∧ pu.att b i j} := ⟨⟨j0, hj0⟩⟩
  show ⨆ j_ : {j : Nat // j < pu.pre b + pu.ext b ∧ pu.att b i j}, pu.scoremag b h i j_.val ≤ c
  exact ciSup_le fun ⟨j, hj⟩ => hc j (by rw [PreU.mem_keys]; exact hj)

private theorem rf_le_xrow {d : Inst} {init : Mem} (pu : PreU d init) {b h i j : Nat}
    (hj : j ∈ pu.keys b i) : pu.scoremag b h i j ≤ pu.xrow b h i := by
  rw [PreU.mem_keys] at hj
  haveI := rf_fin_keys pu b i
  show pu.scoremag b h i j ≤ ⨆ j_ : {j : Nat // j < pu.pre b + pu.ext b ∧ pu.att b i j}, pu.scoremag b h i j_.val
  exact le_ciSup (f := fun j_ : {j : Nat // j < pu.pre b + pu.ext b ∧ pu.att b i j} => pu.scoremag b h i j_.val)
    (Set.finite_range _).bddAbove ⟨j, hj⟩

/-- **The bounds of a valid row.** The score bound `X` is in `[0, 2^12]`; the row has keys, at most
`2^18`; each key's `scoreMag` is at most `X`; each attended value component (`e < D`) is at most
`2^100`; the trips are at most `2^12 + 2` and the new-token trips at least one. -/
theorem row_facts {d : Inst} (hd : d.ok) {init : Mem} (pu : PreU d init) {i : Nat}
    (hi : i < (launch d).size) {r : Nat} (hr : validRow pu i r) :
    0 ≤ rowX pu i r ∧ rowX pu i r ≤ 2 ^ 12 ∧
    (pu.keys (bOf d i) (mOf d i * d.BM + r)).Nonempty ∧
    (pu.keys (bOf d i) (mOf d i * d.BM + r)).card ≤ nmax ∧
    (∀ j ∈ pu.keys (bOf d i) (mOf d i * d.BM + r),
      pu.scoremag (bOf d i) (hOf d i) (mOf d i * d.BM + r) j ≤ rowX pu i r) ∧
    (∀ j ∈ pu.keys (bOf d i) (mOf d i * d.BM + r), ∀ e, e < d.D →
      |rowVc pu (bOf d i) (hOf d i) e j| ≤ 2 ^ 100) ∧
    pu.tpre (bOf d i) + pu.text (bOf d i) (mOf d i * d.BM + r) ≤ 2 ^ 12 + 2 ∧
    1 ≤ pu.text (bOf d i) (mOf d i * d.BM + r) := by
  obtain ⟨hb, hh, -⟩ := prog_range hi
  have hbm := rf_bm_pos hd
  have hexti : mOf d i * d.BM + r < pu.ext (bOf d i) := hr
  have hown := rf_own_mem pu hb hexti
  have hsz := req_sizes pu hb
  have hsc' : ∀ j ∈ pu.keys (bOf d i) (mOf d i * d.BM + r),
      pu.scoremag (bOf d i) (hOf d i) (mOf d i * d.BM + r) j ≤ 2 ^ 12 := by
    intro j hj
    rw [PreU.mem_keys] at hj
    exact vals_score' pu hb hh hexti hj.1 hj.2
  have hX : pu.xrow (bOf d i) (hOf d i) (mOf d i * d.BM + r) ≤ 2 ^ 12 :=
    rf_xrow_le pu ⟨_, hown⟩ hsc'
  have hX0 : 0 ≤ pu.xrow (bOf d i) (hOf d i) (mOf d i * d.BM + r) :=
    le_trans (rf_scoreMag_nonneg hd pu _ _ _ (pu.pre (bOf d i) + (mOf d i * d.BM + r)))
      (rf_le_xrow pu hown)
  refine ⟨hX0, hX, ⟨_, hown⟩, ?_, ?_, ?_, ?_, ?_⟩
  · calc (pu.keys (bOf d i) (mOf d i * d.BM + r)).card
        ≤ (Finset.range (pu.pre (bOf d i) + pu.ext (bOf d i))).card :=
          Finset.card_le_card pu.keys_sub
      _ ≤ nmax := by simp only [Finset.card_range, nmax]; exact hsz.2.2.2
  · intro j hj
    exact rf_le_xrow pu hj
  · intro j hj e he
    have hj1 := (PreU.mem_keys pu |>.1 hj).1
    have hg := rf_kvh_lt hd hh
    show |((pu.keyV (bOf d i) (hOf d i) j e : ℚ) : ℝ)| ≤ 2 ^ 100
    unfold PreU.keyV
    split_ifs with hjp
    · exact (vals_kb' pu hb hjp hg he).2.2
    · exact (vals_k' pu hb (i := j - pu.pre (bOf d i)) (by omega) hg he).2.2
  · have hT : pu.tpre (bOf d i) + pu.text (bOf d i) (mOf d i * d.BM + r) ≤ 2 ^ 12 + 2 := by
      rw [PreU.tpre_eq, PreU.text_eq]
      have h1 : min (pu.ext (bOf d i)) (((mOf d i * d.BM + r) / d.BM + 1) * d.BM) ≤
          pu.ext (bOf d i) := min_le_left _ _
      have := hsz.2.2.2
      omega
    exact hT
  · rw [PreU.text_eq]
    have h2 : mOf d i * d.BM + r < ((mOf d i * d.BM + r) / d.BM + 1) * d.BM := by
      have h3 := Nat.mod_lt (mOf d i * d.BM + r) hbm
      have h4 := Nat.div_add_mod (mOf d i * d.BM + r) d.BM
      have h5 := Nat.mul_comm d.BM ((mOf d i * d.BM + r) / d.BM)
      rw [Nat.add_mul, Nat.one_mul]
      omega
    have : 1 ≤ min (pu.ext (bOf d i)) (((mOf d i * d.BM + r) / d.BM + 1) * d.BM) := by
      rw [Nat.le_min]; omega
    omega

/-- Every key of a valid row is at most its own position: `j < pre + (m * BM + r) + 1`. -/
theorem mem_keys_lt {d : Inst} (_hd : d.ok) {init : Mem} (pu : PreU d init) {i : Nat}
    (hi : i < (launch d).size) {r : Nat} (hr : validRow pu i r) {j : Nat}
    (hj : j ∈ pu.keys (bOf d i) (mOf d i * d.BM + r)) :
    j < pu.pre (bOf d i) + (mOf d i * d.BM + r) + 1 := by
  exact rf_mem_keys_le pu (prog_range hi).1 hr hj

/-- **The new-token loop starts where the cached-part loop ended**: no key of a valid row lies in the
new tokens skipped by `extend_start` (a window), so the keys below `pre + extStart` are the
cached-part's keys. -/
theorem seen_start {d : Inst} (_hd : d.ok) {init : Mem} (pu : PreU d init) {i : Nat}
    (hi : i < (launch d).size) {r : Nat} (hr : validRow pu i r) :
    seenE pu (bOf d i) (mOf d i * d.BM + r) (extStart d i) =
      seenP pu (bOf d i) (mOf d i * d.BM + r) (pu.tpre (bOf d i)) := by
  obtain ⟨hb, -, -⟩ := prog_range hi
  have hi' : mOf d i * d.BM + r < pu.ext (bOf d i) := hr
  unfold seenE seenP
  refine Finset.filter_congr fun j hj => ?_
  have hjl := rf_mem_keys_le pu hb hi' hj
  have hatt := ((PreU.mem_keys pu).1 hj).2
  rw [PreU.att_iff] at hatt
  rw [PreU.tpre_eq]
  unfold extStart BN
  by_cases hsw : 0 < d.sw
  · simp only [hsw, ite_true]
    rcases hatt.2 with h | h
    · omega
    · omega
  · simp only [hsw, ite_false]
    omega

/-- **The new-token loop sees every key**: once it has passed the block's end, the keys below
`pre + es + 64 K` are all of the row's keys. -/
theorem seen_end {d : Inst} (hd : d.ok) {init : Mem} (pu : PreU d init) {i : Nat}
    (hi : i < (launch d).size) {r : Nat} (hr : validRow pu i r) (hrb : r < d.BM) {es K : Nat}
    (hcov : blockEnd pu i ≤ es + BN * K) :
    seenE pu (bOf d i) (mOf d i * d.BM + r) (es + BN * K) =
      pu.keys (bOf d i) (mOf d i * d.BM + r) := by
  obtain ⟨hb, -, -⟩ := prog_range hi
  have hbm := rf_bm_pos hd
  have hi' : mOf d i * d.BM + r < pu.ext (bOf d i) := hr
  unfold seenE
  refine Finset.filter_true_of_mem fun j hj => ?_
  have hjl := rf_mem_keys_le pu hb hi' hj
  unfold blockEnd at hcov
  have h1 : (mOf d i + 1) * d.BM = mOf d i * d.BM + d.BM := by ring
  unfold BN at hcov ⊢
  omega

end Claims.ExtendAttn
