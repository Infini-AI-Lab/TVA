import Proof.Defs

/-!
# The logical chunks

The combinatorics of the host's metadata (`hostMeta`, `reqOf`): the logical chunks `k < nmeta`
(physical chunk `lc k`, rows `lo k ≤ r < lend k`) partition the tokens `t < seqlen`, every token of
a logical chunk belongs to one request, and the kernel's tests on `seq_idx` pick the state the
reference `fromInit` names.
-/

namespace Claims.SsdChunkScan.Pf

open TVA

/-! ## Arithmetic of the chunk size -/

/-- A number below `b` has a chunk below `⌈b / cs⌉`: `c < ⌊b / cs⌋ + [b mod cs > 0]` iff `c · cs < b`. -/
theorem geom_lt_cdiv {cs c b : Nat} (hcs : 0 < cs) :
    c < b / cs + (if b % cs > 0 then 1 else 0) ↔ c * cs < b := by
  have hb := Nat.div_add_mod' b cs
  have hr := Nat.mod_lt b hcs
  generalize b / cs = q at *
  generalize b % cs = m at *
  subst hb
  rcases lt_trichotomy c q with h | h | h
  · have := Nat.mul_le_mul_right cs (show c + 1 ≤ q from h)
    rw [Nat.add_mul, one_mul] at this
    split <;> omega
  · subst h
    split <;> omega
  · have := Nat.mul_le_mul_right cs (show q + 1 ≤ c from h)
    rw [Nat.add_mul, one_mul] at this
    split <;> omega

/-- `⌈b / cs⌉ = ⌊b / cs⌋ + [b mod cs > 0]`. -/
theorem geom_cdiv {cs b : Nat} (hcs : 0 < cs) :
    (b + cs - 1) / cs = b / cs + (if b % cs > 0 then 1 else 0) := by
  have hb := Nat.div_add_mod' b cs
  have hr := Nat.mod_lt b hcs
  generalize b / cs = q at *
  generalize b % cs = m at *
  subst hb
  have e1 : (q + 1) * cs = q * cs + cs := by ring
  have e2 : (q + 1 + 1) * cs = q * cs + cs + cs := by ring
  split
  · apply Nat.div_eq_of_lt_le (k := q + 1) <;> omega
  · rw [show q * cs + m + cs - 1 = q * cs + (cs - 1) by omega]
    apply Nat.div_eq_of_lt_le (k := q) <;> omega

/-! ## The request of a token -/

theorem geom_qsl_lt {d : Inst} (hd : d.ok) {r r' : Nat} (h : r < r') (h' : r' ≤ d.nreq) :
    d.qsl r < d.qsl r' := by
  induction r', h using Nat.le_induction with
  | base => exact hd.qsl_lt r (by omega)
  | succ r' hr ih => exact lt_trans (ih (by omega)) (hd.qsl_lt r' (by omega))

/-- Auxiliary fact: geom qsl le. -/
theorem geom_qsl_le {d : Inst} (hd : d.ok) {r r' : Nat} (h : r ≤ r') (h' : r' ≤ d.nreq) :
    d.qsl r ≤ d.qsl r' := by
  rcases h.eq_or_lt with rfl | h
  · exact le_rfl
  · exact (geom_qsl_lt hd h h').le

/-- A token's request, from the bounds. -/
theorem geom_reqOf_eq {d : Inst} (hd : d.ok) {t r : Nat} (hr : r < d.nreq) (h1 : d.qsl r ≤ t)
    (h2 : t < d.qsl (r + 1)) : reqOf d t = r := by
  unfold _root_.Claims.SsdChunkScan.reqOf
  rw [Finset.sum_filter, ← Finset.sum_Ico_consecutive _ (show 1 ≤ r + 1 by omega)
    (show r + 1 ≤ d.nreq by omega)]
  have e1 : ∑ x ∈ Finset.Ico 1 (r + 1), (if d.qsl x ≤ t then 1 else 0) = r := by
    rw [Finset.sum_congr rfl (g := fun _ => 1)]
    · simp
    · intro x hx
      rw [Finset.mem_Ico] at hx
      have := geom_qsl_le hd (show x ≤ r by omega) hr.le
      simp only [show d.qsl x ≤ t by omega, ↓reduceIte]
  have e2 : ∑ x ∈ Finset.Ico (r + 1) d.nreq, (if d.qsl x ≤ t then 1 else 0) = 0 := by
    apply Finset.sum_eq_zero
    intro x hx
    rw [Finset.mem_Ico] at hx
    have := geom_qsl_le hd (show r + 1 ≤ x by omega) (by omega)
    simp only [show ¬ d.qsl x ≤ t by omega, ↓reduceIte]
  rw [e1, e2]; rfl

/-- Every token lies between the starts of two consecutive requests. -/
theorem geom_exists_req {d : Inst} (hd : d.ok) {t : Nat} (ht : t < d.seqlen) :
    ∃ r, r < d.nreq ∧ d.qsl r ≤ t ∧ t < d.qsl (r + 1) := by
  have : ∀ j, j ≤ d.nreq → t < d.qsl j → ∃ r, r < j ∧ d.qsl r ≤ t ∧ t < d.qsl (r + 1) := by
    intro j
    induction j with
    | zero => intro _ h; rw [hd.qsl_zero] at h; omega
    | succ j ih =>
      intro hj h
      by_cases h' : t < d.qsl j
      · obtain ⟨r, hr, hr'⟩ := ih (by omega) h'
        exact ⟨r, by omega, hr'⟩
      · exact ⟨j, by omega, by omega, h⟩
  obtain ⟨r, hr, h⟩ := this d.nreq le_rfl (by rw [hd.qsl_end]; exact ht)
  exact ⟨r, hr, h⟩

/-- Auxiliary fact: geom cs pos. -/
theorem geom_cs_pos {d : Inst} (hd : d.ok) : 0 < d.chunk := by
  obtain ⟨a, ha⟩ := hd.cs_pow2
  rw [ha]; exact Nat.two_pow_pos a

/-! ## The host's loop

`pcount d r` is the host's `p` after request `r` (the number of requests among `1, …, r` that do
not start on a chunk boundary), and `sBeg d r = qsl r / cs + pcount d r` is the first logical
chunk of request `r` (`_s` in the host's loop); the logical chunks of request `r` are
`sBeg d r ≤ k < sBeg d (r + 1)`. -/

theorem sBeg_zero {d : Inst} (hd : d.ok) : sBeg d 0 = 0 := by
  simp [sBeg, pcount, hd.qsl_zero]

theorem pcount_le (d : Inst) (r : Nat) : pcount d r ≤ sBeg d r := Nat.le_add_left _ _

theorem sBeg_succ (d : Inst) (r : Nat) : sBeg d (r + 1) =
    d.qsl (r + 1) / d.chunk + pcount d r + (if d.qsl (r + 1) % d.chunk > 0 then 1 else 0) := by
  simp only [sBeg, pcount]; omega

theorem sEnd_eq (d : Inst) (r : Nat) : sEnd d r = sBeg d (r + 1) := by
  rw [sBeg_succ]; simp only [sEnd]

/-- Consecutive requests have consecutive, disjoint, non-empty ranges of logical chunks. -/
theorem sBeg_lt {d : Inst} (hd : d.ok) {r : Nat} (hr : r < d.nreq) : sBeg d r < sBeg d (r + 1) := by
  have hcs := geom_cs_pos hd
  have hlt := hd.qsl_lt r hr
  rw [sBeg_succ]
  unfold sBeg
  have h1 : d.qsl r / d.chunk ≤ d.qsl (r + 1) / d.chunk := Nat.div_le_div_right hlt.le
  have h2 : d.qsl r / d.chunk < d.qsl (r + 1) / d.chunk + (if d.qsl (r + 1) % d.chunk > 0 then 1 else 0) := by
    rw [geom_lt_cdiv hcs]
    exact lt_of_le_of_lt (Nat.div_mul_le_self _ _) hlt
  omega

theorem sBeg_lt_of_lt {d : Inst} (hd : d.ok) {r r' : Nat} (h : r < r') (h' : r' ≤ d.nreq) :
    sBeg d r < sBeg d r' := by
  induction r', h using Nat.le_induction with
  | base => exact sBeg_lt hd (by omega)
  | succ r' hr ih => exact lt_trans (ih (by omega)) (sBeg_lt hd (by omega))

theorem sBeg_le {d : Inst} (hd : d.ok) {r r' : Nat} (h : r ≤ r') (h' : r' ≤ d.nreq) :
    sBeg d r ≤ sBeg d r' := by
  rcases h.eq_or_lt with rfl | h
  · exact le_rfl
  · exact (sBeg_lt_of_lt hd h h').le

/-- Every logical chunk `k < sBeg d nreq` belongs to a request. -/
theorem geom_exists_meta_req {d : Inst} (hd : d.ok) {k : Nat} (hk : k < sBeg d d.nreq) :
    ∃ r, r < d.nreq ∧ sBeg d r ≤ k ∧ k < sBeg d (r + 1) := by
  have : ∀ j, j ≤ d.nreq → k < sBeg d j → ∃ r, r < j ∧ sBeg d r ≤ k ∧ k < sBeg d (r + 1) := by
    intro j
    induction j with
    | zero => intro _ h; rw [sBeg_zero hd] at h; omega
    | succ j ih =>
      intro hj h
      by_cases h' : k < sBeg d j
      · obtain ⟨r, hr, hr'⟩ := ih (by omega) h'
        exact ⟨r, by omega, hr'⟩
      · exact ⟨j, by omega, by omega, h⟩
  obtain ⟨r, hr, h⟩ := this d.nreq le_rfl hk
  exact ⟨r, hr, h⟩

/-- The host's loop after its first `j` trips: what it holds for the logical chunks of requests
`0, …, j` and the untouched tail. -/
theorem idx_inv {d : Inst} (hd : d.ok) : ∀ j, j < d.nreq →
    (∀ r, r ≤ j → ∀ k, sBeg d r ≤ k → k < sBeg d (r + 1) →
      idxStep d k j = (k : ℤ) - (pcount d r : ℤ) ∧
      offStep d k j = if k = sBeg d r then d.qsl r % d.chunk else 0) ∧
    (∀ k, sBeg d (j + 1) ≤ k → idxStep d k j = (k : ℤ) ∧ offStep d k j = 0) := by
  intro j
  induction j with
  | zero =>
    intro _
    refine ⟨?_, fun k _ => ⟨rfl, rfl⟩⟩
    intro r hr k _ _
    obtain rfl : r = 0 := by omega
    simp [idxStep, offStep, sBeg_zero hd, pcount, hd.qsl_zero]
  | succ j ih =>
    intro hj
    obtain ⟨h2, h3⟩ := ih (by omega)
    have hlt := sBeg_lt hd hj
    have hE := sEnd_eq d (j + 1)
    refine ⟨?_, ?_⟩
    · intro r hr k hk1 hk2
      rcases Nat.lt_or_ge r (j + 1) with hr' | hr'
      · have hle := sBeg_le hd (show r + 1 ≤ j + 1 by omega) (by omega)
        obtain ⟨e1, e2⟩ := h2 r (by omega) k hk1 hk2
        have hne : sBeg d (j + 1) ≠ k := by omega
        have hc : ¬(sBeg d (j + 1) ≤ k ∧ k < sEnd d (j + 1)) := by omega
        simp only [idxStep, offStep, hc, hne, ↓reduceIte, sub_zero]
        exact ⟨e1, e2⟩
      · obtain rfl : r = j + 1 := by omega
        obtain ⟨e1, e2⟩ := h3 k hk1
        have hc : sBeg d (j + 1) ≤ k ∧ k < sEnd d (j + 1) := by omega
        simp only [idxStep, offStep, hc, and_self, ↓reduceIte, e1]
        refine ⟨trivial, ?_⟩
        by_cases hk : sBeg d (j + 1) = k
        · simp [hk]
        · have : k ≠ sBeg d (j + 1) := fun h => hk h.symm
          simp [hk, this, e2]
    · intro k hk
      obtain ⟨e1, e2⟩ := h3 k (by omega)
      have hne : sBeg d (j + 1) ≠ k := by omega
      have hc : ¬(sBeg d (j + 1) ≤ k ∧ k < sEnd d (j + 1)) := by omega
      simp only [idxStep, offStep, hc, hne, ↓reduceIte, sub_zero]
      exact ⟨e1, e2⟩

/-- The host's insertions counted: `p` after the last request. -/
theorem geom_filter_count (d : Inst) : ∀ m : Nat,
    ∑ r ∈ (Finset.Ico 1 (m + 1)).filter (fun r => d.qsl r % d.chunk ≠ 0), 1 = pcount d m := by
  intro m
  induction m with
  | zero => simp [pcount]
  | succ m ih =>
    rw [Finset.sum_filter] at ih ⊢
    rw [Finset.sum_Ico_succ_top (by omega), ih]
    simp only [pcount]
    by_cases h : d.qsl (m + 1) % d.chunk = 0 <;> simp [h]

/-- The grid's `y` with initial states is `sBeg d nreq`. -/
theorem geom_hostN {d : Inst} (hd : d.ok) : hostN d = sBeg d d.nreq := by
  have hcs := geom_cs_pos hd
  have hn := hd.nreq_pos
  obtain ⟨m, hm⟩ : ∃ m, d.nreq = m + 1 := ⟨d.nreq - 1, by omega⟩
  unfold _root_.Claims.SsdChunkScan.hostN
  rw [hm, geom_filter_count, sBeg_succ, ← hm, hd.qsl_end, geom_cdiv hcs]
  omega

/-- What the host's loop leaves for the logical chunks of request `r`. -/
theorem geom_hostMeta {d : Inst} (hd : d.ok) {r k : Nat} (hr : r < d.nreq) (h1 : sBeg d r ≤ k)
    (h2 : k < sBeg d (r + 1)) :
    hostIdx d k = k - pcount d r ∧
      hostOff d k = if k = sBeg d r then d.qsl r % d.chunk else 0 := by
  have hn := hd.nreq_pos
  obtain ⟨e1, e2⟩ := (idx_inv hd (d.nreq - 1) (by omega)).1 r (by omega) k h1 h2
  have hle : pcount d r ≤ k := le_trans (pcount_le d r) h1
  have hj : Int.toNat ((d.nreq : ℤ) - 1) = d.nreq - 1 := by omega
  constructor
  · unfold hostIdx _root_.Claims.SsdChunkScan.hostIdx
    rw [hj, e1]; omega
  · unfold hostOff _root_.Claims.SsdChunkScan.hostOff
    rw [hj, e2]

/-- The host's chunk index as an integer, for the logical chunks of request `r`. -/
theorem hostIdx_int {d : Inst} (hd : d.ok) {r k : Nat} (hr : r < d.nreq) (h1 : sBeg d r ≤ k)
    (h2 : k < sBeg d (r + 1)) :
    _root_.Claims.SsdChunkScan.hostIdx d k = (k : ℤ) - (pcount d r : ℤ) := by
  have hn := hd.nreq_pos
  obtain ⟨e1, -⟩ := (idx_inv hd (d.nreq - 1) (by omega)).1 r (by omega) k h1 h2
  have hj : Int.toNat ((d.nreq : ℤ) - 1) = d.nreq - 1 := by omega
  unfold _root_.Claims.SsdChunkScan.hostIdx
  rw [hj, e1]

/-! ## The logical chunks with initial states -/

/-- **The logical chunk `k` of request `r`** (with initial states): its physical chunk `c = k - p`
meets the request, its first token is the later of the chunk's and the request's first token, and
its end is the earlier of the chunk's end and the request's end. -/
theorem geom_chunk {d : Inst} (hd : d.ok) (hI : d.hasInit = true) {r k : Nat} (hr : r < d.nreq)
    (h1 : sBeg d r ≤ k) (h2 : k < sBeg d (r + 1)) :
    lc d k = k - pcount d r ∧ pcount d r ≤ k ∧ lc d k * d.chunk < d.qsl (r + 1) ∧
      d.qsl r < lc d k * d.chunk + d.chunk ∧
      lc d k * d.chunk + lo d k = max (lc d k * d.chunk) (d.qsl r) ∧
      lc d k * d.chunk + lend d k = min (lc d k * d.chunk + d.chunk) (d.qsl (r + 1)) := by
  have hcs := geom_cs_pos hd
  obtain ⟨hi, ho⟩ := geom_hostMeta hd hr h1 h2
  have hlc : lc d k = k - pcount d r := by simp [lc, hI, hi]
  have hlo : lo d k = if k = sBeg d r then d.qsl r % d.chunk else 0 := by simp [lo, hI, ho]
  have hins : pcount d r ≤ k := le_trans (pcount_le d r) h1
  have hnm : d.nmeta = sBeg d d.nreq := by simp [hd.nmeta_eq, hI, geom_hostN hd]
  have hbT : d.qsl (r + 1) ≤ d.seqlen := by
    rw [← hd.qsl_end]; exact geom_qsl_le hd (by omega) le_rfl
  have hSr : sBeg d r = d.qsl r / d.chunk + pcount d r := rfl
  have hSr1 := sBeg_succ d r
  obtain ⟨c, hc⟩ : ∃ c, c = k - pcount d r := ⟨_, rfl⟩
  rw [hlc, ← hc]
  have e1 : (c + 1) * d.chunk = c * d.chunk + d.chunk := by ring
  have hq : c * d.chunk < d.qsl (r + 1) := by
    rw [← geom_lt_cdiv hcs]; omega
  have hdiv := Nat.div_add_mod' (d.qsl r) d.chunk
  have hmod := Nat.mod_lt (d.qsl r) hcs
  have hd1 : d.qsl r < (d.qsl r / d.chunk + 1) * d.chunk := (Nat.div_lt_iff_lt_mul hcs).1 (Nat.lt_succ_self _)
  have e2 : (d.qsl r / d.chunk + 1) * d.chunk = d.qsl r / d.chunk * d.chunk + d.chunk := by ring
  have ha : d.qsl r < c * d.chunk + d.chunk := by
    have : d.qsl r / d.chunk ≤ c := by omega
    have := Nat.mul_le_mul_right d.chunk this
    omega
  refine ⟨rfl, hins, hq, ha, ?_, ?_⟩
  · rw [hlo]
    by_cases hk : k = sBeg d r
    · have : c = d.qsl r / d.chunk := by omega
      subst this
      simp only [hk, ↓reduceIte]
      omega
    · have : d.qsl r / d.chunk + 1 ≤ c := by omega
      have := Nat.mul_le_mul_right d.chunk this
      simp only [hk, ↓reduceIte]
      omega
  · -- the end row
    have hb := Nat.div_add_mod' (d.qsl (r + 1)) d.chunk
    have hbm := Nat.mod_lt (d.qsl (r + 1)) hcs
    have hB : k + 1 = sBeg d (r + 1) →
        (d.qsl (r + 1) % d.chunk > 0 ∧ c * d.chunk + d.qsl (r + 1) % d.chunk = d.qsl (r + 1)) ∨
        (d.qsl (r + 1) % d.chunk = 0 ∧ d.qsl (r + 1) = c * d.chunk + d.chunk) := by
      intro hk
      by_cases hm : d.qsl (r + 1) % d.chunk > 0
      · left
        have : c = d.qsl (r + 1) / d.chunk := by simp only [hm, ↓reduceIte] at hSr1; omega
        subst this
        exact ⟨hm, by omega⟩
      · right
        have : c + 1 = d.qsl (r + 1) / d.chunk := by simp only [hm, ↓reduceIte] at hSr1; omega
        rw [← this] at hb
        omega
    have hlend : k + 1 < d.nmeta → k + 1 = sBeg d (r + 1) → r + 1 < d.nreq := by
      intro hk hkk
      by_contra hcon
      have : r + 1 = d.nreq := by omega
      rw [this] at hkk
      omega
    unfold lend lm
    rw [hlc, ← hc]
    simp only [hI, true_and]
    by_cases hcond : k + 1 < d.nmeta ∧ hostIdx d (k + 1) = hostIdx d k
    · obtain ⟨hk1, hid⟩ := hcond
      simp only [hk1, hid, and_self, ↓reduceIte]
      rcases Nat.lt_or_ge (k + 1) (sBeg d (r + 1)) with hA | hA
      · have := (geom_hostMeta hd hr (by omega) hA).1
        omega
      · have hkk : k + 1 = sBeg d (r + 1) := by omega
        have hr1 : r + 1 < d.nreq := hlend hk1 hkk
        have hlt := sBeg_lt hd hr1
        obtain ⟨hi', ho'⟩ := geom_hostMeta hd hr1 (by omega) (by omega)
        simp only [hkk, ↓reduceIte] at ho'
        have hins1 : pcount d (r + 1) = pcount d r + (if d.qsl (r + 1) % d.chunk > 0 then 1 else 0) := rfl
        rcases hB hkk with ⟨hm, hh⟩ | ⟨hm, hh⟩
        · rw [hkk, ho']
          omega
        · have hm' : ¬ d.qsl (r + 1) % d.chunk > 0 := by omega
          simp only [hm', ↓reduceIte] at hins1
          omega
    · simp only [hcond, ↓reduceIte]
      rcases Nat.lt_or_ge (k + 1) (sBeg d (r + 1)) with hA | hA
      · have hq1 : (c + 1) * d.chunk < d.qsl (r + 1) := by
          rw [← geom_lt_cdiv hcs]; omega
        omega
      · have hkk : k + 1 = sBeg d (r + 1) := by omega
        rcases hB hkk with ⟨hm, hh⟩ | ⟨hm, hh⟩
        · have hr1 : r + 1 = d.nreq := by
            by_contra hne
            have hr1 : r + 1 < d.nreq := by omega
            have hlt := sBeg_lt hd hr1
            have hlt2 := sBeg_lt_of_lt hd hr1 le_rfl
            obtain ⟨hi', -⟩ := geom_hostMeta hd hr1 (by omega) (by omega)
            have hins1 : pcount d (r + 1) = pcount d r + (if d.qsl (r + 1) % d.chunk > 0 then 1 else 0) := rfl
            simp only [hm, ↓reduceIte] at hins1
            exact hcond ⟨by omega, by omega⟩
          rw [hr1, hd.qsl_end] at *
          omega
        · omega

/-- The request of a token. -/
theorem reqOf_spec {d : Inst} (hd : d.ok) {t : Nat} (ht : t < d.seqlen) :
    reqOf d t < d.nreq ∧ d.qsl (reqOf d t) ≤ t ∧ t < d.qsl (reqOf d t + 1) := by
  obtain ⟨r, hr, h1, h2⟩ := geom_exists_req hd ht
  rw [geom_reqOf_eq hd hr h1 h2]
  exact ⟨hr, h1, h2⟩

/-- `qsl (r + 1)` is at most `seqlen`. -/
theorem geom_qsl_succ_le {d : Inst} (hd : d.ok) {r : Nat} (hr : r < d.nreq) :
    d.qsl (r + 1) ≤ d.seqlen := by
  rw [← hd.qsl_end]; exact geom_qsl_le hd (by omega) le_rfl

/-- A chunk is below `nchunks` iff it starts below `seqlen`. -/
theorem geom_lt_nc {d : Inst} (hd : d.ok) (hcs : 0 < d.chunk) {c : Nat} : c < d.nc ↔ c * d.chunk < d.seqlen := by
  rw [hd.nc_eq]
  rw [Nat.lt_iff_add_one_le, Nat.le_div_iff_mul_le hcs]
  have : (c + 1) * d.chunk = c * d.chunk + d.chunk := by ring
  omega

/-- Without initial states, logical chunk `k` is physical chunk `k`. -/
theorem lc_noinit {d : Inst} (h : d.hasInit = false) (k : Nat) : lc d k = k := by
  simp [lc, h]

/-- Auxiliary fact: lo noinit. -/
theorem lo_noinit {d : Inst} (h : d.hasInit = false) (k : Nat) : lo d k = 0 := by
  simp [lo, h]

/-- Auxiliary fact: lend noinit. -/
theorem lend_noinit {d : Inst} (h : d.hasInit = false) (k : Nat) :
    lend d k = min d.chunk (d.seqlen - k * d.chunk) := by
  simp [lend, lm, lc, h]

/-- Without initial states, the grid's `y` is `nchunks`. -/
theorem geom_nmeta_noinit {d : Inst} (hd : d.ok) (h : d.hasInit = false) : d.nmeta = d.nc := by
  rw [hd.nmeta_eq, h]; rfl

/-- With initial states, the grid's `y` is `sBeg d nreq`. -/
theorem geom_nmeta_init {d : Inst} (hd : d.ok) (h : d.hasInit = true) :
    d.nmeta = sBeg d d.nreq := by
  simp [hd.nmeta_eq, h, geom_hostN hd]

/-- With initial states, the logical chunk `k < nmeta` belongs to a request. -/
theorem geom_init_req {d : Inst} (hd : d.ok) (hI : d.hasInit = true) {k : Nat} (hk : k < d.nmeta) :
    ∃ r, r < d.nreq ∧ sBeg d r ≤ k ∧ k < sBeg d (r + 1) := by
  apply geom_exists_meta_req hd
  rw [geom_nmeta_init hd hI] at hk
  exact hk

/-- **The request of a logical chunk** (with initial states): the tokens of its rows belong to one
request `r`, its physical chunk is `k - p`, and it starts at the request's first token or the
chunk's. -/
theorem geom_row {d : Inst} (hd : d.ok) (hI : d.hasInit = true) {k : Nat} (hk : k < d.nmeta) :
    ∃ r, r < d.nreq ∧ pcount d r ≤ k ∧ lc d k = k - pcount d r ∧
      (∀ row, lo d k ≤ row → row < lend d k → reqOf d (lc d k * d.chunk + row) = r) ∧
      lc d k * d.chunk + lo d k = max (lc d k * d.chunk) (d.qsl r) := by
  obtain ⟨r, hr, h1, h2⟩ := geom_init_req hd hI hk
  obtain ⟨hlc, hins, -, -, hlo, hle⟩ := geom_chunk hd hI hr h1 h2
  refine ⟨r, hr, hins, hlc, fun row hrow1 hrow2 => ?_, hlo⟩
  have := geom_qsl_succ_le hd hr
  apply geom_reqOf_eq hd hr <;> omega

/-- A token's logical chunk starts no later than the token. -/
theorem lTok_le {d : Inst} (hd : d.ok) {t : Nat} (ht : t < d.seqlen) : lTok d t ≤ t := by
  obtain ⟨-, h1, -⟩ := reqOf_spec hd ht
  have := Nat.div_mul_le_self t d.chunk
  unfold lTok chk
  omega

/-- Tokens of `t`'s chunk before its logical chunk belong to earlier requests. -/
theorem reqOf_ne_of_lt_lTok {d : Inst} (hd : d.ok) {t s : Nat} (ht : t < d.seqlen)
    (h1 : chk d t * d.chunk ≤ s) (h2 : s < lTok d t) : reqOf d s ≠ reqOf d t := by
  intro h
  have hs : s < d.seqlen := lt_of_lt_of_le h2 (le_trans (lTok_le hd ht) ht.le)
  obtain ⟨-, hq, -⟩ := reqOf_spec hd hs
  rw [h] at hq
  unfold lTok at h2
  omega

/-- The logical chunks are inside the physical chunks and inside `seqlen`. -/
theorem lc_lt {d : Inst} (hd : d.ok) {k : Nat} (hk : k < d.nmeta) : lc d k < d.nc := by
  have hcs := geom_cs_pos hd
  by_cases hI : d.hasInit = true
  · obtain ⟨r, hr, h1, h2⟩ := geom_init_req hd hI hk
    obtain ⟨-, -, hq, -⟩ := geom_chunk hd hI hr h1 h2
    have := geom_qsl_succ_le hd hr
    rw [geom_lt_nc hd hcs]
    omega
  · have h : d.hasInit = false := by simpa using hI
    rw [lc_noinit h]
    rwa [geom_nmeta_noinit hd h] at hk

/-- Auxiliary fact: lo lt. -/
theorem lo_lt {d : Inst} (hd : d.ok) {k : Nat} (hk : k < d.nmeta) : lo d k < d.chunk := by
  have hcs := geom_cs_pos hd
  by_cases hI : d.hasInit = true
  · obtain ⟨r, hr, h1, h2⟩ := geom_init_req hd hI hk
    obtain ⟨-, -, -, ha, hlo, -⟩ := geom_chunk hd hI hr h1 h2
    omega
  · have h : d.hasInit = false := by simpa using hI
    rw [lo_noinit h]
    exact hcs

/-- Auxiliary fact: lend le. -/
theorem lend_le {d : Inst} (hd : d.ok) {k : Nat} (hk : k < d.nmeta) :
    lend d k ≤ d.chunk ∧ lc d k * d.chunk + lend d k ≤ d.seqlen := by
  have hcs := geom_cs_pos hd
  by_cases hI : d.hasInit = true
  · obtain ⟨r, hr, h1, h2⟩ := geom_init_req hd hI hk
    obtain ⟨-, -, -, -, -, hle⟩ := geom_chunk hd hI hr h1 h2
    have := geom_qsl_succ_le hd hr
    omega
  · have h : d.hasInit = false := by simpa using hI
    have := (geom_lt_nc hd hcs).1 (by rwa [geom_nmeta_noinit hd h] at hk)
    rw [lend_noinit h, lc_noinit h]
    omega

/-- **Every token is in a logical chunk.** -/
theorem cover {d : Inst} (hd : d.ok) {t : Nat} (ht : t < d.seqlen) :
    ∃ k, k < d.nmeta ∧ lc d k = chk d t ∧ lo d k ≤ t % d.chunk ∧ t % d.chunk < lend d k := by
  have hcs := geom_cs_pos hd
  have hdm := Nat.div_add_mod' t d.chunk
  have hmod := Nat.mod_lt t hcs
  by_cases hI : d.hasInit = true
  · obtain ⟨hr, h1, h2⟩ := reqOf_spec hd ht
    generalize reqOf d t = r at *
    have hS : sBeg d r ≤ t / d.chunk + pcount d r := by
      have := Nat.div_le_div_right (c := d.chunk) h1
      unfold sBeg; omega
    have hS' : t / d.chunk + pcount d r < sBeg d (r + 1) := by
      rw [sBeg_succ]
      have : t / d.chunk < d.qsl (r + 1) / d.chunk + (if d.qsl (r + 1) % d.chunk > 0 then 1 else 0) := by
        rw [geom_lt_cdiv hcs]
        exact lt_of_le_of_lt (Nat.div_mul_le_self _ _) h2
      omega
    have hk : t / d.chunk + pcount d r < d.nmeta := by
      have := sBeg_le hd (show r + 1 ≤ d.nreq by omega) le_rfl
      rw [geom_nmeta_init hd hI]
      omega
    obtain ⟨hlc, -, -, -, hlo, hle⟩ := geom_chunk hd hI hr hS hS'
    have hlc' : lc d (t / d.chunk + pcount d r) = t / d.chunk := by rw [hlc, Nat.add_sub_cancel]
    rw [hlc'] at hlo hle
    refine ⟨_, hk, hlc', ?_, ?_⟩
    · generalize t / d.chunk = c at *
      omega
    · generalize t / d.chunk = c at *
      omega
  · have h : d.hasInit = false := by simpa using hI
    have hk : t / d.chunk < d.nmeta := by
      rw [geom_nmeta_noinit hd h, geom_lt_nc hd hcs]
      have := Nat.div_mul_le_self t d.chunk
      omega
    refine ⟨t / d.chunk, hk, lc_noinit h _, ?_, ?_⟩
    · rw [lo_noinit h]; exact Nat.zero_le _
    · rw [lend_noinit h]
      have := Nat.div_mul_le_self t d.chunk
      omega

/-- **No token is in two logical chunks.** -/
theorem unique {d : Inst} (hd : d.ok) {k k' r : Nat} (hk : k < d.nmeta) (hk' : k' < d.nmeta)
    (hc : lc d k = lc d k') (h1 : lo d k ≤ r ∧ r < lend d k) (h2 : lo d k' ≤ r ∧ r < lend d k') :
    k = k' := by
  by_cases hI : d.hasInit = true
  · obtain ⟨ρ, -, hi, hlc, hreq, -⟩ := geom_row hd hI hk
    obtain ⟨ρ', -, hi', hlc', hreq', -⟩ := geom_row hd hI hk'
    have e := (hreq r h1.1 h1.2).symm.trans (hc ▸ hreq' r h2.1 h2.2)
    subst e
    omega
  · have h : d.hasInit = false := by simpa using hI
    rwa [lc_noinit h, lc_noinit h] at hc

/-- **A row of a logical chunk.** Token `t = lc k · cs + r` with `lo k ≤ r < lend k` lies in
physical chunk `lc k` at row `r`, its logical chunk starts at row `lo k` (with initial states), and
it is below `seqlen`. -/
theorem tok_of_row {d : Inst} (hd : d.ok) {k r : Nat} (hk : k < d.nmeta)
    (hr : lo d k ≤ r ∧ r < lend d k) :
    lc d k * d.chunk + r < d.seqlen ∧ chk d (lc d k * d.chunk + r) = lc d k ∧
      (lc d k * d.chunk + r) % d.chunk = r ∧
      (d.hasInit = true → lOff d (lc d k * d.chunk + r) = lo d k) := by
  have hcs := geom_cs_pos hd
  obtain ⟨hl1, hl2⟩ := lend_le hd hk
  have hchk : chk d (lc d k * d.chunk + r) = lc d k := by
    unfold chk
    apply Nat.div_eq_of_lt_le (k := lc d k)
    · omega
    · have : (lc d k + 1) * d.chunk = lc d k * d.chunk + d.chunk := by ring
      omega
  have hdm := Nat.div_add_mod' (lc d k * d.chunk + r) d.chunk
  refine ⟨by omega, hchk, by unfold chk at hchk; rw [hchk] at hdm; omega, fun hI => ?_⟩
  obtain ⟨ρ, -, -, -, hreq, hlo⟩ := geom_row hd hI hk
  unfold lOff lTok
  rw [hreq r hr.1 hr.2, hchk]
  omega

/-- All the tokens of a logical chunk belong to one request (with initial states). -/
theorem req_same {d : Inst} (hd : d.ok) (hI : d.hasInit = true) {k r r' : Nat} (hk : k < d.nmeta)
    (hr : lo d k ≤ r ∧ r < lend d k) (hr' : lo d k ≤ r' ∧ r' < lend d k) :
    reqOf d (lc d k * d.chunk + r) = reqOf d (lc d k * d.chunk + r') := by
  obtain ⟨ρ, -, -, -, hreq, -⟩ := geom_row hd hI hk
  rw [hreq r hr.1 hr.2, hreq r' hr'.1 hr'.2]

/-- Token `t`'s previous chunk ends in another request exactly when the request of `t` is not the
first and starts in `t`'s chunk. -/
theorem geom_prev_ne_iff {d : Inst} (hd : d.ok) {t : Nat} (ht : t < d.seqlen) :
    prevReq d (chk d t) ≠ reqOf d t ↔ 1 ≤ reqOf d t ∧ chk d t * d.chunk ≤ d.qsl (reqOf d t) := by
  have hcs := geom_cs_pos hd
  have hle : chk d t * d.chunk ≤ t := Nat.div_mul_le_self t d.chunk
  obtain ⟨hρ, hρ1, hρ2⟩ := reqOf_spec hd ht
  unfold prevReq
  by_cases hc : 1 ≤ chk d t
  · have hpos : d.chunk ≤ chk d t * d.chunk := by simpa using Nat.mul_le_mul_right d.chunk hc
    have hu : chk d t * d.chunk - 1 < d.seqlen := by omega
    obtain ⟨hσ, hσ1, hσ2⟩ := reqOf_spec hd hu
    simp only [hc, ↓reduceIte]
    generalize reqOf d (chk d t * d.chunk - 1) = σ at *
    generalize reqOf d t = ρ at *
    constructor
    · intro hne
      have hlt : σ < ρ := by
        by_contra hnot
        have := geom_qsl_le hd (show ρ + 1 ≤ σ by omega) hσ.le
        omega
      have := geom_qsl_le hd (show σ + 1 ≤ ρ by omega) hρ.le
      omega
    · rintro ⟨-, h⟩ rfl
      omega
  · have h0 : chk d t = 0 := by omega
    rw [h0]
    simp
    omega

/-- **With initial states**, the kernel's test (lines 245–251) names `fromInit`: the logical chunk
starts after its chunk's first row, or the token before the chunk belongs to another request. -/
theorem fromInit_init {d : Inst} (hd : d.ok) (h : d.hasInit = true) {k r : Nat}
    (hk : k < d.nmeta) (hr : lo d k ≤ r ∧ r < lend d k) :
    fromInit d (lc d k * d.chunk + r) = true ↔
      (0 < lo d k ∨ prevReq d (lc d k) ≠ reqOf d (lc d k * d.chunk + r)) := by
  obtain ⟨ht, hchk, -, -⟩ := tok_of_row hd hk hr
  obtain ⟨ρ, hρ, -, -, hreq, hlo⟩ := geom_row hd h hk
  have key := geom_prev_ne_iff hd ht
  rw [hchk] at key
  have hf : fromInit d (lc d k * d.chunk + r) = true ↔ 1 ≤ reqOf d (lc d k * d.chunk + r) ∧
      lc d k * d.chunk ≤ d.qsl (reqOf d (lc d k * d.chunk + r)) := by
    unfold fromInit
    rw [hchk]
    simp
  rw [hf, ← key]
  constructor
  · intro hh; exact Or.inr hh
  · rintro (hpos | hne)
    · rw [key, hreq r hr.1 hr.2]
      refine ⟨?_, by omega⟩
      by_contra h0
      obtain rfl : ρ = 0 := by omega
      have := hd.qsl_zero
      omega
    · exact hne

/-- **Without initial states**, a token is `fromInit` exactly when the token before its chunk
belongs to another request (the `tl.where` of line 337). -/
theorem fromInit_noinit {d : Inst} (hd : d.ok) {t : Nat} (ht : t < d.seqlen) :
    fromInit d t = true ↔ prevReq d (chk d t) ≠ reqOf d t := by
  rw [geom_prev_ne_iff hd ht]
  unfold fromInit
  simp

/-- A token not `fromInit` has its logical chunk start at its chunk's first row. -/
theorem lOff_of_not_fromInit {d : Inst} (hd : d.ok) {t : Nat} (_ht : t < d.seqlen)
    (h : fromInit d t = false) : lOff d t = 0 := by
  have h' : ¬(1 ≤ reqOf d t ∧ chk d t * d.chunk ≤ d.qsl (reqOf d t)) := by
    unfold fromInit at h
    simpa using h
  have := hd.qsl_zero
  unfold lOff lTok
  by_cases h0 : reqOf d t = 0
  · rw [h0]; omega
  · omega

/-- The tokens whose weights the kernel's loop computes: from row `lo k` up to the token. -/
theorem kToks_eq {d : Inst} (hd : d.ok) {k r : Nat} (hk : k < d.nmeta)
    (hr : lo d k ≤ r ∧ r < lend d k) :
    kToks d (lc d k * d.chunk + r) = Finset.Ico (lc d k * d.chunk + lo d k) (lc d k * d.chunk + r + 1) := by
  obtain ⟨-, hchk, -, hlOff⟩ := tok_of_row hd hk hr
  unfold kToks
  by_cases hI : d.hasInit = true
  · have hl := hlOff hI
    have hle : chk d (lc d k * d.chunk + r) * d.chunk ≤ lTok d (lc d k * d.chunk + r) := by
      unfold lTok; exact le_max_left _ _
    unfold toks lOff at *
    rw [hchk] at hle hl
    simp only [hI, ↓reduceIte]
    congr 1
    omega
  · have h : d.hasInit = false := by simpa using hI
    simp only [h, Bool.false_eq_true, ↓reduceIte, hchk, lo_noinit h, Nat.add_zero]

/-- `seq_idx[t] = reqOf t` for every token (`MetaOk`), and a request number is below `2^31`. -/
theorem reqOf_lt {d : Inst} (hd : d.ok) (t : Nat) : reqOf d t < 2 ^ 31 := by
  have h1 := hd.nreq_batch
  have h2 : reqOf d t ≤ d.nreq - 1 := by
    unfold _root_.Claims.SsdChunkScan.reqOf
    rw [Finset.sum_filter]
    refine le_trans (Finset.sum_le_sum (g := fun _ => 1) (fun r _ => by split <;> omega)) ?_
    simp
  omega

/-- The metadata of the launch with initial states, as `int32` values below `2^31`: the physical
chunk and row of every logical chunk. -/
theorem meta_lt {d : Inst} (hd : d.ok) {k : Nat} (hk : k < d.nmeta) :
    lc d k < 2 ^ 31 ∧ lo d k < 2 ^ 31 := by
  have h1 := lc_lt hd hk
  have h2 := lo_lt hd hk
  have h3 := hd.cs_le
  have h4 := hd.T_ctx
  have h5 : d.nc ≤ d.seqlen + d.chunk := by
    rw [hd.nc_eq]
    exact le_trans (Nat.div_le_self _ _) (by have := geom_cs_pos hd; omega)
  constructor <;> omega

/-- The next logical chunk's entry (line 272–276, 289–293): the physical chunk is `-1` past the
end; otherwise it is the host's `chunk_indices[k + 1]`. And the kernel's cut of the limit. -/
theorem lend_eq_init {d : Inst} (_hd : d.ok) (h : d.hasInit = true) {k : Nat} (_hk : k < d.nmeta) :
    (k + 1 < d.nmeta ∧ hostIdx d (k + 1) = hostIdx d k → lend d k = min (hostOff d (k + 1)) (lm d k)) ∧
    (¬ (k + 1 < d.nmeta ∧ hostIdx d (k + 1) = hostIdx d k) → lend d k = lm d k) := by
  constructor
  · intro hc
    simp [lend, h, hc]
  · intro hc
    simp only [lend, h, true_and]
    simp only [hc, ↓reduceIte]

end Claims.SsdChunkScan.Pf
