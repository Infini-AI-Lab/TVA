import Proof.Basic

/-!
# Basic bounds on a program's indices

Program `i` of a valid launch has `ax0 d i < g0 d`, `ax1 d i < B`, `ax2 d i < H`; an enabled lane
of program `i` has its flat token inside the launch's tokens.
-/

namespace Claims.RotaryVarlen

open TVA

theorem idxVal_eq {dt : DType} (v : dt.Val) : idxVal dt v = idxDInt v := by
  cases dt <;> rfl

/-- What the packed metadata gives, read from the initial memory (the reader-level consequences of
the generated assumption `tables`). -/
structure SeqFacts (d : Inst) (init : Mem) : Prop where
  cu_some : ∀ n, n ≤ d.N → ∃ v, idxAt d.cu init n = some v ∧ 0 ≤ v
  cu_zero : cuN d init 0 = 0
  cu_last : cuN d init d.N = d.T
  cu_mono : ∀ n, n < d.N → cuN d init n ≤ cuN d init (n + 1)
  ci_some : ∀ i, i < 2 * d.NT → ∃ v, idxAt d.ci init i = some v ∧ 0 ≤ v
  ci_ok : ∀ i, i < d.NT → chSeq d init i < d.N ∧ chChunk d init i * d.BT < seqLen d init (chSeq d init i)
  ci_all : ∀ n j, n < d.N → j * d.BT < seqLen d init n →
    ∃ i, i < d.NT ∧ chSeq d init i = n ∧ chChunk d init i = j
  ci_once : ∀ i i', i < d.NT → i' < d.NT → chSeq d init i = chSeq d init i' →
    chChunk d init i = chChunk d init i' → i = i'

/-- The packed metadata facts, from the generated `Pre`. -/
theorem seq_facts {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init)
    (hv : d.isVarlen = true) : SeqFacts d init := by
  obtain ⟨-, -, -, -, -, -, -, x, cu, offs, cos, sin, ci, -, hcu, -, -, -, hci, hA⟩ := hpre
  have hcu := hcu hv
  have hci := hci hv
  have htab := hA.tables hv
  obtain ⟨⟨⟨⟨⟨h0, hN⟩, hmono⟩, hcik⟩, hdist⟩, hall⟩ := htab
  have hcuAt : ∀ n, n ≤ d.N → idxAt d.cu init n = some (cuv d cu n) := fun n hn => by
    have h : init.read d.idxD (d.cu.ptr (n : Int)).addr = some (cu n) := hcu n (by omega)
    simp only [idxAt, h, Option.map_some, cuv, idxVal_eq]
  have hciAt : ∀ r k, r < d.NT → k < 2 → idxAt d.ci init (2 * r + k) = some (idxDInt (ci r k)) := fun r k hr hk => by
    have h : init.read d.idxD (d.ci.ptr ((2 * r + k : Nat) : Int)).addr = some (ci r k) := by
      rw [show 2 * r + k = r * 2 + k by ring]; exact hci r k hr hk
    simp only [idxAt, h, Option.map_some, idxVal_eq]
  have hcuT : ∀ k n, n + k = d.N → cuv d cu n ≤ d.T := by
    intro k
    induction k with
    | zero => intro n hn; have : n = d.N := by omega
              subst this; exact hN.le
    | succ k ih => intro n hn
                   have := (hmono n (by omega)).2
                   have := ih (n + 1) (by omega)
                   omega
  have hcu0 : ∀ n, n ≤ d.N → 0 ≤ cuv d cu n := fun n hn => by
    rcases Nat.lt_or_ge n d.N with h | h
    · exact (hmono n h).1
    · have : n = d.N := by omega
      subst this; rw [hN]; positivity
  have hcuN : ∀ n, n ≤ d.N → ((cuN d init n : Nat) : Int) = cuv d cu n := fun n hn => by
    simp only [cuN, hcuAt n hn, Option.getD_some]
    exact Int.toNat_of_nonneg (hcu0 n hn)
  have hchS : ∀ r, r < d.NT → ((chSeq d init r : Nat) : Int) = seqn d ci r := fun r hr => by
    have h0' := hciAt r 0 hr (by omega)
    rw [Nat.add_zero] at h0'
    simp only [chSeq, h0', Option.getD_some]
    have := Int.toNat_of_nonneg (hcik r hr).1.1.1
    simpa [seqn] using this
  have hchC : ∀ r, r < d.NT → ((chChunk d init r : Nat) : Int) = chk d ci r := fun r hr => by
    simp only [chChunk, hciAt r 1 hr (by omega), Option.getD_some]
    have := Int.toNat_of_nonneg (hcik r hr).1.2
    simpa [chk] using this
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro n hn; exact ⟨_, hcuAt n hn, hcu0 n hn⟩
  · have := hcuN 0 (by omega); rw [h0] at this; omega
  · have := hcuN d.N le_rfl; rw [hN] at this; omega
  · intro n hn
    have h1 := hcuN n hn.le
    have h2 := hcuN (n + 1) hn
    have := (hmono n hn).2
    omega
  · intro i hi
    have hr : i / 2 < d.NT := by omega
    have hk : i % 2 < 2 := Nat.mod_lt _ (by omega)
    have := hciAt (i / 2) (i % 2) hr hk
    rw [show 2 * (i / 2) + i % 2 = i by omega] at this
    refine ⟨_, this, ?_⟩
    have := hcik (i / 2) hr
    rcases Nat.mod_two_eq_zero_or_one i with h | h
    · simp only [h]; simpa [seqn] using this.1.1.1
    · simp only [h]; simpa [chk] using this.1.2
  · intro i hi
    have hs := hchS i hi
    have hc := hchC i hi
    obtain ⟨⟨⟨hs0, hsN⟩, hc0⟩, hlt⟩ := hcik i hi
    refine ⟨?_, ?_⟩
    · omega
    · have hsn : chSeq d init i < d.N := by omega
      have h1 := hcuN (chSeq d init i) hsn.le
      have h2 := hcuN (chSeq d init i + 1) hsn
      have hm := (hmono (chSeq d init i) hsn).2
      have hs' : Int.toNat (seqn d ci i) = chSeq d init i := by omega
      rw [hs'] at hlt
      simp only [seqLen]
      have hb : chk d ci i * (d.BT : Int) < ((cuN d init (chSeq d init i + 1) - cuN d init (chSeq d init i) : Nat) : Int) := by
        rw [Nat.cast_sub (by omega)]; omega
      have hb2 : ((chChunk d init i * d.BT : Nat) : Int) < ((cuN d init (chSeq d init i + 1) - cuN d init (chSeq d init i) : Nat) : Int) := by
        rw [Nat.cast_mul, hc]; exact hb
      exact_mod_cast hb2
  · intro n j hn hj
    have hBT : 0 < d.BT := by obtain ⟨e, he⟩ := hd.bt_pow2; rw [he]; positivity
    have h1 := hcuN n hn.le
    have h2 := hcuN (n + 1) hn
    have hm := (hmono n hn).2
    have hjT : j < d.T := by
      have h3 := hcuT (d.N - (n + 1)) (n + 1) (by omega)
      have h4 : j ≤ j * d.BT := Nat.le_mul_of_pos_right _ hBT
      simp only [seqLen] at hj
      have : ((cuN d init (n + 1) - cuN d init n : Nat) : Int) = cuv d cu (n + 1) - cuv d cu n := by
        rw [Nat.cast_sub (by omega)]; omega
      have hj' : ((j * d.BT : Nat) : Int) < cuv d cu (n + 1) - cuv d cu n := by
        rw [← this]; exact_mod_cast hj
      omega
    have hj2 : ((j * d.BT : ℕ) : ℤ) < cuv d cu (n + 1) - cuv d cu n := by
      simp only [seqLen] at hj
      have : ((cuN d init (n + 1) - cuN d init n : Nat) : Int) = cuv d cu (n + 1) - cuv d cu n := by
        rw [Nat.cast_sub (by omega)]; omega
      rw [← this]; exact_mod_cast hj
    obtain ⟨r, hr, hs, hc⟩ := hall n hn j hjT hj2
    refine ⟨r, hr, ?_, ?_⟩
    · have := hchS r hr; omega
    · have := hchC r hr; omega
  · intro i i' hi hi' hs hc
    by_contra hne
    have h1 := hchS i hi
    have h2 := hchS i' hi'
    have h3 := hchC i hi
    have h4 := hchC i' hi'
    have := hdist i hi i' hi' hne
    apply this
    constructor
    · rw [← h1, ← h2, hs]
    · rw [← h3, ← h4, hc]

theorem idxVal_eq_offD {dt : DType} (v : dt.Val) : idxVal dt v = offDInt v := by
  cases dt <;> rfl

/-- The values `Pre` chooses, with the quantities the walk reads from the initial memory
(`lenAt`, `bosAt`, `offAt`) equal to the generated `len`, `bos`, `offn` of them. -/
theorem pre_witness {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) :
    ∃ (x : Nat → Nat → Nat → Nat → BF16) (cu : Nat → d.idxD.Val) (offs : Nat → d.offD.Val)
      (cos : Nat → Nat → BF16) (sin : Nat → Nat → BF16) (ci : Nat → Nat → d.idxD.Val),
      (∀ i0 i1 i2 i3, i0 < d.B → i1 < d.T → i2 < d.H → i3 < d.D →
        init.read .bf16 (d.x.ptr (xIdx d i0 i1 i2 i3)).addr = some (x i0 i1 i2 i3)) ∧
      (d.varlen = true → ∀ i0, i0 < (d.N + 1) →
        init.read d.idxD (d.cu.ptr (cuIdx d i0)).addr = some (cu i0)) ∧
      (d.offT = true → ∀ i0, i0 < (if d.varlen = true then d.N else d.B) →
        init.read d.offD (d.offs.ptr (offsIdx d i0)).addr = some (offs i0)) ∧
      (∀ i0 i1, i0 < d.TR → i1 < d.R →
        init.read .bf16 (d.cos.ptr (cosIdx d i0 i1)).addr = some (cos i0 i1)) ∧
      (∀ i0 i1, i0 < d.TR → i1 < d.R →
        init.read .bf16 (d.sin.ptr (sinIdx d i0 i1)).addr = some (sin i0 i1)) ∧
      Assumes d x cu offs cos sin ci ∧
      (∀ n, n < nSeq d → len d cu n = lenAt d init n ∧ bos d cu n = bosAt d init n ∧
        offn d offs n = offAt d init n) := by
  have hpre' := hpre
  obtain ⟨-, -, -, -, -, -, -, x, cu, offs, cos, sin, ci, hx, hcu, hoffs, hcos, hsin, hci, hA⟩ := hpre'
  refine ⟨x, cu, offs, cos, sin, ci, hx, hcu, hoffs, hcos, hsin, hA, ?_⟩
  intro n hn
  by_cases hv : d.isVarlen = true
  · have hnN : n < d.N := by simpa [nSeq, hv] using hn
    have hcu' := hcu hv
    have htab := (hA.tables hv)
    obtain ⟨⟨⟨⟨⟨h0, hN⟩, hmono⟩, -⟩, -⟩, -⟩ := htab
    have hAt : ∀ m, m ≤ d.N → idxAt d.cu init m = some (cuv d cu m) := fun m hm => by
      have h : init.read d.idxD (d.cu.ptr (m : Int)).addr = some (cu m) := hcu' m (by omega)
      simp only [idxAt, h, Option.map_some, cuv, idxVal_eq]
    have hnn := hmono n hnN
    have hN0 : 0 ≤ cuv d cu (n + 1) := by
      rcases Nat.lt_or_ge (n + 1) d.N with h | h
      · exact (hmono (n + 1) h).1
      · have : n + 1 = d.N := by omega
        rw [this, hN]; positivity
    refine ⟨?_, ?_, ?_⟩
    · simp only [len, lenAt, seqLen, cuN, hv, ite_true, hAt n hnN.le, hAt (n + 1) hnN, Option.getD_some]
      omega
    · simp only [bos, bosAt, cuN, hv, ite_true, hAt n hnN.le, Option.getD_some]
    · by_cases ho : d.offT = true
      · have h : init.read d.offD (d.offs.ptr (n : Int)).addr = some (offs n) := by
          have := hoffs ho n (by simpa [hv] using hnN); exact this
        simp only [offn, offAt, ho, ite_true, idxAt, h, Option.map_some, Option.getD_some,
          idxVal_eq_offD]
      · simp [offn, offAt, ho]
  · have hv2 : d.isVarlen = false := by cases h : d.isVarlen <;> simp_all
    have hnB : n < d.B := by simpa [nSeq, hv2] using hn
    refine ⟨?_, ?_, ?_⟩
    · simp [len, lenAt, hv2]
    · simp [bos, bosAt, hv2]
    · by_cases ho : d.offT = true
      · have h : init.read d.offD (d.offs.ptr (n : Int)).addr = some (offs n) := by
          have := hoffs ho n (by simpa [hv2] using hnB); exact this
        simp only [offn, offAt, ho, ite_true, idxAt, h, Option.map_some, Option.getD_some,
          idxVal_eq_offD]
      · simp [offn, offAt, ho]

/-- Grid axis 0 of a program of the launch is below its extent. -/
theorem ax0_lt {d : Inst} {i : Nat} (hi : i < (launch d).size) : ax0 d i < g0 d := by
  have h := hi
  rw [launch_size] at h
  have hg : 0 < g0 d := by
    rcases Nat.eq_zero_or_pos (g0 d) with h0 | hpos
    · rw [h0] at h; simp at h
    · exact hpos
  exact Nat.mod_lt _ hg

/-- Grid axis 1 of a program of the launch is below the batch size. -/
theorem ax1_lt {d : Inst} {i : Nat} (hi : i < (launch d).size) : ax1 d i < d.B := by
  have h := hi
  rw [launch_size] at h
  have hB : 0 < d.B := by
    rcases Nat.eq_zero_or_pos d.B with h0 | hpos
    · rw [h0] at h; simp at h
    · exact hpos
  exact Nat.mod_lt _ hB

/-- Grid axis 2 of a program of the launch is below the number of heads. -/
theorem ax2_lt {d : Inst} {i : Nat} (hi : i < (launch d).size) : ax2 d i < d.H := by
  have h := hi
  rw [launch_size] at h
  have hp : 0 < g0 d * d.B := by
    rcases Nat.eq_zero_or_pos (g0 d * d.B) with h0 | hpos
    · rw [h0] at h; simp at h
    · exact hpos
  rw [ax2, Nat.div_lt_iff_lt_mul hp]
  calc i < g0 d * d.B * d.H := h
    _ = d.H * (g0 d * d.B) := Nat.mul_comm _ _

/-- `cu_seqlens` is non-decreasing. -/
theorem cuN_mono_le {d : Inst} {init : Mem} (hs : SeqFacts d init) {n n' : Nat}
    (hnn' : n ≤ n') (hN : n' ≤ d.N) : cuN d init n ≤ cuN d init n' := by
  induction n' with
  | zero =>
      have : n = 0 := by omega
      subst this; exact le_rfl
  | succ k ih =>
      rcases Nat.eq_or_lt_of_le hnn' with he | hlt
      · subst he; exact le_rfl
      · have h1 : cuN d init n ≤ cuN d init k := ih (by omega) (by omega)
        have h2 := hs.cu_mono k (by omega)
        omega

/-- Program `i`'s sequence is one of the launch's. -/
theorem seqI_lt {d : Inst} (_hd : d.ok) {init : Mem} (hpre : Pre d init) {i : Nat}
    (hi : i < (launch d).size) : seqI d init i < nSeq d := by
  by_cases hv : d.isVarlen = true
  · have hs := seq_facts _hd hpre hv
    have hg : g0 d = d.NT := by simp [g0, hv]
    have hax : ax0 d i < d.NT := by rw [← hg]; exact ax0_lt hi
    have hci := hs.ci_ok (ax0 d i) hax
    rw [seqI_true hv]
    simp only [nSeq, hv, ite_true]
    exact hci.1
  · have hv2 : d.isVarlen = false := by cases h : d.isVarlen <;> simp_all
    have hax := ax1_lt (d := d) hi
    rw [seqI_false hv2]
    simp only [nSeq, hv2]
    exact hax

/-- An enabled lane's flat token is one of the launch's tokens. -/
theorem tokI_lt {d : Inst} (_hd : d.ok) {init : Mem} (hpre : Pre d init) {i l : Nat}
    (hi : i < (launch d).size) (hl : laneOn d init i l) : tokI d init i l < nTok d := by
  obtain ⟨hlloc, -, -⟩ := hl
  by_cases hv : d.isVarlen = true
  · have hs := seq_facts _hd hpre hv
    have hg : g0 d = d.NT := by simp [g0, hv]
    have hax : ax0 d i < d.NT := by rw [← hg]; exact ax0_lt hi
    have hci := hs.ci_ok (ax0 d i) hax
    set n := seqI d init i with hn
    have hnlt : n < d.N := by rw [hn, seqI_true hv]; exact hci.1
    have hlen : lenI d init i = seqLen d init n := by
      simp [lenI, lenAt, hv, hn]
    have hbos : bosI d init i = cuN d init n := by
      simp [bosI, bosAt, hv, hn]
    have hlocN : locI d init i l < seqLen d init n := by
      have := hlloc; rw [hlen] at this; exact Int.ofNat_lt.mp this
    have hmono : cuN d init n ≤ cuN d init (n + 1) := hs.cu_mono n (by omega)
    have hstep : cuN d init (n + 1) ≤ cuN d init d.N := cuN_mono_le hs (by omega) le_rfl
    have hlast : cuN d init d.N = d.T := hs.cu_last
    have hseqLen : seqLen d init n = cuN d init (n + 1) - cuN d init n := rfl
    rw [tokI, hbos]
    simp only [nTok, hv, ite_true]
    omega
  · have hv2 : d.isVarlen = false := by cases h : d.isVarlen <;> simp_all
    have hax := ax1_lt (d := d) hi
    have hlocT : locI d init i l < d.T := by
      have := hlloc
      simp [lenI, lenAt, hv2] at this
      exact this
    have hmul : ax1 d i * d.T + d.T ≤ d.B * d.T := by
      rw [← Nat.succ_mul]
      exact Nat.mul_le_mul_right _ (by omega)
    have hbos : bosI d init i = ax1 d i * d.T := by
      simp [bosI, bosAt, hv2, seqI_false hv2]
    have hntok : nTok d = d.B * d.T := by simp [nTok, hv2]
    rw [tokI, hbos, hntok]
    omega

theorem varlen_false {d : Inst} (h : d.isVarlen ≠ true) : d.isVarlen = false := by
  cases h' : d.isVarlen <;> simp_all

/-- A sequence's length is at most the launch's tokens. -/
theorem lenAt_le_T {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {n : Nat}
    (hn : n < nSeq d) : lenAt d init n ≤ d.T := by
  by_cases hv : d.isVarlen = true
  · have hs := seq_facts hd hpre hv
    have hnN : n < d.N := by simpa [nSeq, hv] using hn
    have h1 : cuN d init n ≤ cuN d init (n + 1) := hs.cu_mono n hnN
    have h2 : cuN d init (n + 1) ≤ cuN d init d.N := cuN_mono_le hs (by omega) le_rfl
    have h3 : cuN d init d.N = d.T := hs.cu_last
    have h4 : lenAt d init n = seqLen d init n := by simp [lenAt, hv]
    rw [h4]
    simp only [seqLen]
    omega
  · have hv2 : d.isVarlen = false := varlen_false hv
    simp [lenAt, hv2]

/-- Token `l` of sequence `n` sits at a table position inside the tables. -/
theorem pos_lt_TR {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {n l : Nat}
    (hn : n < nSeq d) (hl : l < lenAt d init n) :
    (l : Int) + offAt d init n < (d.TR : Int) := by
  by_cases ho : d.offT = true
  · obtain ⟨x, cu, offs, cos, sin, ci, hxr, hcur, hoffr, hcosr, hsinr, hA, hlink⟩ := pre_witness hd hpre
    obtain ⟨hlenl, hbosl, hoffl⟩ := hlink n hn
    have hv := hA.offs_vals ho n hn
    have hoffn : offAt d init n = offDInt (offs n) := by rw [← hoffl]; simp [offn, ho]
    rw [hoffn]
    have hli : (l : Int) < (lenAt d init n : Int) := by exact_mod_cast hl
    have hlen' : (len d cu n : Int) = (lenAt d init n : Int) := by rw [hlenl]
    have := hv.1.2
    omega
  · have ho2 : d.offT = false := by cases h : d.offT <;> simp_all
    have hle := hd.off_tr (by simp [ho2])
    have hlen := lenAt_le_T hd hpre hn
    have hoffn : offAt d init n = (d.off : Int) := by simp [offAt, ho2]
    rw [hoffn]
    have hli : (l : Int) < (lenAt d init n : Int) := by exact_mod_cast hl
    have hle' : (d.off : Int) + (d.T : Int) ≤ (d.TR : Int) := by exact_mod_cast hle
    omega


theorem xok_of_real {v : BF16} (h : v.isFinite = true) (hb : |v.toReal| ≤ ((2 ^ 125 : ℕ) : ℝ)) :
    XOk v := by
  refine ⟨h, ?_⟩
  have h2 : ((|v.toRat| : ℚ) : ℝ) ≤ (((2 : ℚ) ^ 125 : ℚ) : ℝ) := by
    rw [Rat.cast_abs]; simp only [FloatV.toReal] at hb
    have e : (((2 : ℚ) ^ 125 : ℚ) : ℝ) = ((2 ^ 125 : ℕ) : ℝ) := by push_cast; norm_num
    rw [e]; exact hb
  exact_mod_cast h2

theorem tabok_of_real {v : BF16} (h : v.isFinite = true) (hb : |v.toReal| ≤ (1 : ℝ)) : TabOk v := by
  refine ⟨h, ?_⟩
  have h2 : ((|v.toRat| : ℚ) : ℝ) ≤ ((1 : ℚ) : ℝ) := by
    rw [Rat.cast_abs]; simp only [FloatV.toReal] at hb; push_cast at hb ⊢; exact hb
  exact_mod_cast h2

/-- Every rotated channel of `x` that the launch can read is a covered activation. -/
theorem pre_x_vals {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) :
    ∀ j, j < nTok d * d.H * d.D → j % d.D < 2 * d.R → ∃ v, bfAt d.x init j = some v ∧ XOk v := by
  intro j hj hjm
  obtain ⟨x, cu, offs, cos, sin, ci, hxr, hcur, hoffr, hcosr, hsinr, hA, hlink⟩ :=
    pre_witness hd hpre
  have hD : 0 < d.D := by have := hd.r_d; have := hd.r_pos; omega
  have hH : 0 < d.H := by
    rcases Nat.eq_zero_or_pos d.H with h0 | h0
    · rw [h0] at hj; simp at hj
    · exact h0
  set c := j % d.D with hc
  set h := (j / d.D) % d.H with hh
  set t := (j / d.D) / d.H with ht
  have hjeq : j = tokIdx d t h c := by
    simp only [tokIdx]
    have e1 := Nat.div_add_mod j d.D
    have e2 := Nat.div_add_mod (j / d.D) d.H
    calc j = d.D * (j / d.D) + j % d.D := e1.symm
      _ = d.D * (d.H * (j / d.D / d.H) + (j / d.D) % d.H) + j % d.D := by rw [e2]
      _ = _ := by ring
  have htlt : t < nTok d := by
    rw [ht, Nat.div_lt_iff_lt_mul hH, Nat.div_lt_iff_lt_mul hD]
    calc j < nTok d * d.H * d.D := hj
      _ = _ := by ring
  have hsp := tok_split hd htlt
  have hcD : c < d.D := Nat.mod_lt _ hD
  have hhH : h < d.H := Nat.mod_lt _ hH
  have hread := hxr _ _ h c hsp.1 hsp.2 hhH hcD
  have hxv := hA.x_vals _ hsp.1 _ hsp.2 h hhH c hjm
  refine ⟨x (t / d.T) (t % d.T) h c, ?_, xok_of_real hxv.1 hxv.2.2⟩
  simp only [bfAt]
  rw [hjeq, ← xIdx_eq_tokIdx d t h c]
  exact hread

/-- The `cos` and `sin` rows a lane reads are covered table entries. -/
theorem pre_cos_vals {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) :
    ∀ n l k, n < nSeq d → l < lenAt d init n → 0 ≤ (l : Int) + offAt d init n → k < d.R →
      ∃ v, bfAt d.cos init (((l : Int) + offAt d init n).toNat * d.R + k) = some v ∧ TabOk v := by
  intro n l k hn hl hp hk
  obtain ⟨x, cu, offs, cos, sin, ci, hxr, hcur, hoffr, hcosr, hsinr, hA, hlink⟩ :=
    pre_witness hd hpre
  obtain ⟨hlenl, hbosl, hoffl⟩ := hlink n hn
  have hpTR := pos_lt_TR hd hpre hn hl
  have hpTR' : ((l : Int) + offAt d init n).toNat < d.TR := by omega
  have hl' : l < len d cu n := by rw [hlenl]; exact hl
  have hp' : (0 : ℤ) ≤ (l : ℤ) + offn d offs n := by rw [hoffl]; exact hp
  have hv := hA.cos_vals n hn l hl' k hk hp'
  rw [hoffl] at hv
  refine ⟨cos (((l : Int) + offAt d init n).toNat) k, ?_, tabok_of_real hv.1 hv.2.2⟩
  have := hcosr _ k hpTR' hk
  simpa only [bfAt, cosIdx] using this

theorem pre_sin_vals {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) :
    ∀ n l k, n < nSeq d → l < lenAt d init n → 0 ≤ (l : Int) + offAt d init n → k < d.R →
      ∃ v, bfAt d.sin init (((l : Int) + offAt d init n).toNat * d.R + k) = some v ∧ TabOk v := by
  intro n l k hn hl hp hk
  obtain ⟨x, cu, offs, cos, sin, ci, hxr, hcur, hoffr, hcosr, hsinr, hA, hlink⟩ :=
    pre_witness hd hpre
  obtain ⟨hlenl, hbosl, hoffl⟩ := hlink n hn
  have hpTR := pos_lt_TR hd hpre hn hl
  have hpTR' : ((l : Int) + offAt d init n).toNat < d.TR := by omega
  have hl' : l < len d cu n := by rw [hlenl]; exact hl
  have hp' : (0 : ℤ) ≤ (l : ℤ) + offn d offs n := by rw [hoffl]; exact hp
  have hv := hA.sin_vals n hn l hl' k hk hp'
  rw [hoffl] at hv
  refine ⟨sin (((l : Int) + offAt d init n).toNat) k, ?_, tabok_of_real hv.1 hv.2.2⟩
  have := hsinr _ k hpTR' hk
  simpa only [bfAt, sinIdx] using this

/-- `TR` is an `int32` constexpr (the translation's range assumption). -/
theorem Inst.ok.tr_i32 {d : Inst} (hd : d.ok) : d.TR < 2 ^ 31 := by
  have h := hd.translated
  have hidx := hd.idxD_dtype
  have hoffd := hd.offD_dtype
  revert h hidx hoffd
  obtain ⟨varlen, offT, interleaved, idxD, offD, B, T, H, D, R', TR, BT, BD, N, NT, off, x, cos, sin, y, cu, ci, offs⟩ := d
  intro h hidx hoffd
  dsimp only at hidx hoffd ⊢
  rcases hidx with rfl | rfl <;> rcases hoffd with rfl | rfl <;> cases varlen <;> cases offT <;>
    cases interleaved <;>
    simp only [Translated.Claims.RotaryVarlen.rotary_embedding_kernel_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i32_ptr_i32_interleaved_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i32_ptr_i32_no_interleaved_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i32_ptr_i64_interleaved_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i32_ptr_i64_no_interleaved_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i32_int_interleaved_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i32_int_no_interleaved_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i64_ptr_i32_interleaved_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i64_ptr_i32_no_interleaved_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i64_ptr_i64_interleaved_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i64_ptr_i64_no_interleaved_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i64_int_interleaved_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i64_int_no_interleaved_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_ptr_i32_interleaved_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_ptr_i32_no_interleaved_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_ptr_i64_interleaved_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_ptr_i64_no_interleaved_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_int_interleaved_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_int_no_interleaved_ok, Bool.false_eq_true, ↓reduceIte, ite_true, ite_false] at h <;> omega

end Claims.RotaryVarlen
