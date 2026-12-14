import Proof.Defs
import TVA.Proof
import Proof.Numeric

/-!
# From the programs' results to `Post`

Program `i` leaves its tile of `out` as `Q d init i` says, and touches nothing else. Every element
of `out`'s `nchunks × G × C × C` range belongs to exactly one program's tile, and every byte
outside it is written by no program, so the assembled memory is `Post`.
-/

namespace Claims.SsdBmm

open TVA

set_option maxHeartbeats 800000

/-! ## Small arithmetic helpers -/

/-- `BLOCK_SIZE_M` is positive. -/
theorem BM_pos : 0 < BM := by simp [BM]

/-- `BLOCK_SIZE_N` is positive. -/
theorem BN_pos : 0 < BN := by simp [BN]

/-- There is at least one column block. -/
theorem numPidN_pos {d : Inst} (hd : d.ok) : 0 < numPidN d := by
  unfold numPidN
  apply Nat.div_pos _ BN_pos
  have h := hd.C_ge
  simp only [BN]
  omega

/-- The grid's `x` is positive. -/
theorem gx_pos {d : Inst} (hd : d.ok) : 0 < gx d := by
  unfold gx
  have h1 : 0 < (d.C + BM - 1) / BM := by
    apply Nat.div_pos _ BM_pos
    have h := hd.C_ge
    simp only [BM]
    omega
  exact Nat.mul_pos h1 (numPidN_pos hd)

/-- `(a·b + c) / b = a` for `c < b`. -/
theorem add_mul_div {a b c : Nat} (hb : 0 < b) (hc : c < b) : (a * b + c) / b = a := by
  rw [Nat.mul_comm a b, Nat.mul_add_div hb, Nat.div_eq_of_lt hc, Nat.add_zero]

/-- `(a·b + c) % b = c` for `c < b`. -/
theorem add_mul_mod {a b c : Nat} (hc : c < b) : (a * b + c) % b = c := by
  rw [Nat.mul_comm a b, Nat.mul_add_mod, Nat.mod_eq_of_lt hc]

/-- A row `m` of the chunk is in a row block below `cdiv(C, 64)`. -/
theorem div_BM_lt {C m : Nat} (h : m < C) : m / BM < (C + BM - 1) / BM := by
  rw [Nat.div_lt_iff_lt_mul BM_pos]
  have h1 := Nat.div_add_mod (C + BM - 1) BM
  have h2 := Nat.mod_lt (C + BM - 1) BM_pos
  simp only [BM] at h1 h2 ⊢
  omega

/-- A column `n` of the chunk is in a column block below `num_pid_n`. -/
theorem div_BN_lt {d : Inst} {n : Nat} (h : n < d.C) : n / BN < numPidN d := by
  unfold numPidN
  rw [Nat.div_lt_iff_lt_mul BN_pos]
  have h1 := Nat.div_add_mod (d.C + BN - 1) BN
  have h2 := Nat.mod_lt (d.C + BN - 1) BN_pos
  simp only [BN] at h1 h2 ⊢
  omega

/-- The program of chunk `c`, group `g` and tile `(pm, pn)`. -/
def progOf (d : Inst) (c g pm pn : Nat) : Nat :=
  (c * d.G + g) * gx d + (pm * numPidN d + pn)

/-- The elements a program stores are elements of the tensor `out`. -/
theorem tileElems_sub_outElems {d : Inst} {c g pm pn : Nat} (hc : c < nch d) (hg : g < d.G) :
    tileElems d c g pm pn ⊆ outElems d := by
  rintro j ⟨m, n, hm, hn, h1, h2, rfl⟩
  exact ⟨c, g, pm * BM + m, pn * BN + n, hc, hg, h1, h2, rfl⟩

/-- A program's chunk is below `nchunks`. -/
theorem cOf_lt {d : Inst} (i : Fin (launch d).size) : cOf d i < nch d := by
  have hi : (i : Nat) < gx d * gz d := by
    rw [← launch_size']
    exact i.isLt
  have h1 : (i : Nat) / gx d < gz d := Nat.div_lt_of_lt_mul hi
  have h2 : (i : Nat) / gx d < d.G * nch d := by
    rw [gz] at h1
    rw [Nat.mul_comm]
    exact h1
  unfold cOf
  exact Nat.div_lt_of_lt_mul h2

/-- A program's group is below `ngroups`. -/
theorem hOf_lt {d : Inst} (hd : d.ok) (i : Fin (launch d).size) : hOf d i < d.G := by
  unfold hOf
  exact Nat.mod_lt _ hd.G_pos

/-! ## The assembly -/

/-- **Every lane of `out` holds what its program left**: memories that agree with the programs'
`Q`-memories on their footprints give `LaneOut` for every element `(c, g, m, n)` of the tensor. -/
theorem lane_of_Q {d : Inst} (hd : d.ok) {init fin : Mem}
    (hloc : ∀ i : Fin (launch d).size,
      ∃ m, Q d init i m ∧ ∀ x ∈ R d init i ∪ W d init i, fin x = m x)
    {c g m n : Nat} (hc : c < nch d) (hg : g < d.G) (hm : m < d.C) (hn : n < d.C) :
    LaneOut d init fin c g m n := by
  have hgx : 0 < gx d := gx_pos hd
  have hnp : 0 < numPidN d := numPidN_pos hd
  have hpm : m / BM < (d.C + BM - 1) / BM := div_BM_lt hm
  have hpn : n / BN < numPidN d := div_BN_lt hn
  have hp : m / BM * numPidN d + n / BN < gx d := by
    have h1 : (m / BM + 1) * numPidN d ≤ (d.C + BM - 1) / BM * numPidN d :=
      Nat.mul_le_mul_right _ (by omega)
    have h2 : m / BM * numPidN d + n / BN < (m / BM + 1) * numPidN d := by
      conv_rhs => rw [Nat.add_mul, Nat.one_mul]
      exact Nat.add_lt_add_left hpn _
    have h3 : (d.C + BM - 1) / BM * numPidN d = gx d := rfl
    calc m / BM * numPidN d + n / BN < (m / BM + 1) * numPidN d := h2
      _ ≤ (d.C + BM - 1) / BM * numPidN d := h1
      _ = gx d := h3
  have hq : c * d.G + g + 1 ≤ nch d * d.G := by
    have h1 : (c + 1) * d.G ≤ nch d * d.G := Nat.mul_le_mul_right _ (by omega)
    have h2 : c * d.G + g + 1 ≤ (c + 1) * d.G := by
      conv_rhs => rw [Nat.add_mul, Nat.one_mul]
      omega
    exact le_trans h2 h1
  have hlt : progOf d c g (m / BM) (n / BN) < (launch d).size := by
    rw [launch_size', progOf, gz]
    have h1 : (c * d.G + g + 1) * gx d ≤ (nch d * d.G) * gx d :=
      Nat.mul_le_mul_right _ hq
    have h2 : (c * d.G + g) * gx d + (m / BM * numPidN d + n / BN) <
        (c * d.G + g + 1) * gx d := by
      conv_rhs => rw [Nat.add_mul, Nat.one_mul]
      exact Nat.add_lt_add_left hp _
    have h3 := lt_of_lt_of_le h2 h1
    rw [Nat.mul_comm (gx d) (nch d * d.G)]
    exact h3
  set i : Fin (launch d).size := ⟨progOf d c g (m / BM) (n / BN), hlt⟩ with hi_def
  have hival : (i : Nat) = progOf d c g (m / BM) (n / BN) := by rw [hi_def]
  obtain ⟨m₀, hQ, hagree⟩ := hloc i
  have hcOf : cOf d i = c := by
    unfold cOf
    rw [hival, progOf, add_mul_div hgx hp, add_mul_div hd.G_pos hg]
  have hhOf : hOf d i = g := by
    unfold hOf
    rw [hival, progOf, add_mul_div hgx hp, add_mul_mod hg]
  have hmOf : mOf d i = m / BM := by
    unfold mOf
    rw [hival, progOf, add_mul_mod hp, add_mul_div hnp hpn]
  have hnOf : nOf d i = n / BN := by
    unfold nOf
    rw [hival, progOf, add_mul_mod hp, add_mul_mod hpn]
  have hmsum : m / BM * BM + m % BM = m := by
    rw [Nat.mul_comm, Nat.div_add_mod]
  have hnsum : n / BN * BN + n % BN = n := by
    rw [Nat.mul_comm, Nat.div_add_mod]
  have hQ' : LaneOut d init m₀ c g m n := by
    have h := hQ (m % BM) (n % BN) (Nat.mod_lt _ BM_pos) (Nat.mod_lt _ BN_pos)
      (by rw [hmOf, hmsum]; exact hm)
      (by rw [hnOf, hnsum]; exact hn)
    rwa [hcOf, hhOf, hmOf, hnOf, hmsum, hnsum] at h
  obtain ⟨v, hread, hrest⟩ := hQ'
  refine ⟨v, ?_, hrest⟩
  have hcongr : m₀.read .f32 (d.out.ptr (oIdx d c g m n : Int)).addr
      = fin.read .f32 (d.out.ptr (oIdx d c g m n : Int)).addr := by
    refine Mem.read_congr (m₁ := m₀) (m₂ := fin) (fun x hx => ?_)
    have hj : oIdx d c g m n ∈ tileElems d (cOf d i) (hOf d i) (mOf d i) (nOf d i) := by
      refine ⟨m % BM, n % BN, Nat.mod_lt _ BM_pos, Nat.mod_lt _ BN_pos, ?_, ?_, ?_⟩
      · rw [hmOf, hmsum]; exact hm
      · rw [hnOf, hnsum]; exact hn
      · rw [hcOf, hhOf, hmOf, hnOf, hmsum, hnsum]
    have hxW : x ∈ W d init i := d.out.span_sub_elems hj hx
    exact (hagree x (Or.inr hxW)).symm
  exact hcongr.symm.trans hread

/-- **The frame**: a byte outside `out`'s tensor is written by no program. -/
theorem frame_of_hfr {d : Inst} (hd : d.ok) {init fin : Mem}
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ W d init i) → fin x = init x) :
    ∀ z, z ∉ d.out.elems (outElems d) → fin z = init z := by
  intro z hz
  exact hfr z fun i hzi =>
    hz (d.out.elems_mono (tileElems_sub_outElems (cOf_lt i) (hOf_lt hd i)) hzi)

/-- `NaNEq` is symmetric. -/
theorem nanEq_symm {f : Format} {x y : FloatV f} (h : FloatV.NaNEq x y) : FloatV.NaNEq y x := by
  rcases h with h | h
  · exact Or.inl h.symm
  · exact Or.inr ⟨h.2, h.1⟩

/-- The `int32` value `val32` reads is the entry the read names. -/
theorem val32_of_read {init : Mem} {b : Buf .i32} {t : Nat} {w : I32}
    (h : init.read .i32 (b.ptr (t : Int)).addr = some w) : val32 init b t = w.toInt := by
  unfold val32
  rw [h]

/-- **The assembly**: the lanes' results and the frame give `Post`. The value functions `a`, `b`,
`out` are the values the memories hold (`Option.getD`; every read is `some`). -/
theorem post_of_Q {d : Inst} (hd : d.ok) {init fin : Mem} (hpre : Pre d init)
    (hloc : ∀ i : Fin (launch d).size,
      ∃ m, Q d init i m ∧ ∀ x ∈ R d init i ∪ W d init i, fin x = m x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ W d init i) → fin x = init x) :
    Post d init fin := by
  obtain ⟨hva, hvb, -, -, f, hf, -⟩ := hpre
  have hf' : ∀ t, t < d.T → init.read .i32 (d.seq_idx.ptr (t : Int)).addr = some (f t) := hf
  let pick : (m : Mem) → (dt : DType) → (b : Buf dt) → Nat → dt.Val :=
    fun m dt b j => (m.read dt (b.ptr (j : Int)).addr).getD default
  have hareads : ∀ i0 i1 i2, i0 < d.T → i1 < d.G → i2 < d.K →
      init.read .bf16 (d.a.ptr (aIdx d i0 i1 i2)).addr = some (pick init .bf16 d.a (aIdx d i0 i1 i2)) := by
    intro i0 i1 i2 h0 h1 h2
    obtain ⟨v, hv⟩ := Buf.read_some d.a hva (hd.a_fits i0 i1 i2 h0 h1 h2)
    simp only [pick, hv, Option.getD_some]
  have hbreads : ∀ i0 i1 i2, i0 < d.T → i1 < d.G → i2 < d.K →
      init.read .bf16 (d.b.ptr (bIdx d i0 i1 i2)).addr = some (pick init .bf16 d.b (bIdx d i0 i1 i2)) := by
    intro i0 i1 i2 h0 h1 h2
    obtain ⟨v, hv⟩ := Buf.read_some d.b hvb (hd.b_fits i0 i1 i2 h0 h1 h2)
    simp only [pick, hv, Option.getD_some]
  have hlane := fun {c g m n : Nat} (hc : c < nch d) (hg : g < d.G) (hm : m < d.C) (hn : n < d.C) =>
    lane_of_Q hd hloc hc hg hm hn
  have houts : ∀ c g m n, c < nch d → g < d.G → m < d.C → n < d.C →
      fin.read .f32 (d.out.ptr (outIdx d c g m n)).addr =
        some (pick fin .f32 d.out (outIdx d c g m n)) := by
    intro c g m n hc hg hm hn
    obtain ⟨v, hv, -⟩ := hlane hc hg hm hn
    have hv' : fin.read .f32 (d.out.ptr (outIdx d c g m n)).addr = some v := hv
    simp only [pick, hv', Option.getD_some]
  refine ⟨fun i0 i1 i2 => pick init .bf16 d.a (aIdx d i0 i1 i2),
    fun i0 i1 i2 => pick init .bf16 d.b (bIdx d i0 i1 i2), f,
    fun c g m n => pick fin .f32 d.out (outIdx d c g m n), hareads, hbreads, hf, houts, ⟨?_⟩,
    frame_of_hfr hd hfr⟩
  intro c hc g hg m hm n hn
  obtain ⟨v, hread, hkeep, hzero⟩ := hlane hc hg hm hn
  have hov : pick fin .f32 d.out (outIdx d c g m n) = v := by
    have hv' : fin.read .f32 (d.out.ptr (outIdx d c g m n)).addr = some v := hread
    simp only [pick, hv', Option.getD_some]
  simp only [hov]
  have hag : same d f c m n ↔ Agree d init c m n := by
    constructor
    · rintro ⟨⟨h1, h2⟩, h3⟩
      refine ⟨h1, h2, ?_⟩
      rw [val32_of_read (hf' _ h1), val32_of_read (hf' _ h2), h3]
    · rintro ⟨h1, h2, h3⟩
      refine ⟨⟨h1, h2⟩, ?_⟩
      rw [val32_of_read (hf' _ h1), val32_of_read (hf' _ h2)] at h3
      exact IntV.toInt_inj.mp h3
  by_cases hs : same d f c m n
  · simp only [hs, ↓reduceIte]
    have hs' := hag.mp hs
    have hk := hkeep hs'
    obtain ⟨⟨hMT, hNT⟩, -⟩ := hs
    rintro ⟨hfin, -, hmag⟩
    let va : Nat → BF16 := fun k => pick init .bf16 d.a (aIdx d (c * d.C + m) g k)
    let vb : Nat → BF16 := fun k => pick init .bf16 d.b (bIdx d (c * d.C + n) g k)
    have hdm : dmag d (fun i0 i1 i2 => pick init .bf16 d.a (aIdx d i0 i1 i2))
        (fun i0 i1 i2 => pick init .bf16 d.b (bIdx d i0 i1 i2)) c g m n = ((dotMag va vb d.K : ℚ) : ℝ) := by
      simp only [dmag, dotMag, va, vb]
      push_cast
      rfl
    have hds : dsum d (fun i0 i1 i2 => pick init .bf16 d.a (aIdx d i0 i1 i2))
        (fun i0 i1 i2 => pick init .bf16 d.b (bIdx d i0 i1 i2)) c g m n = ((dotSum va vb d.K : ℚ) : ℝ) := by
      simp only [dsum, dotSum, va, vb, FloatV.toReal_eq]
      push_cast
      rfl
    have hth : tolv d (fun i0 i1 i2 => pick init .bf16 d.a (aIdx d i0 i1 i2))
        (fun i0 i1 i2 => pick init .bf16 d.b (bIdx d i0 i1 i2)) c g m n = ((tol va vb d.K : ℚ) : ℝ) := by
      simp only [tolv, tol, steps, BK, hdm]
      push_cast
      norm_num
    have hmag' : dotMag va vb d.K ≤ 2 ^ 120 := by
      rw [hdm] at hmag
      exact_mod_cast hmag
    obtain ⟨hvf, hbd⟩ := hk va vb
      (fun k hk' => ⟨hareads _ _ _ hMT hg hk', (hfin k hk').1⟩)
      (fun k hk' => ⟨hbreads _ _ _ hNT hg hk', (hfin k hk').2⟩) hmag'
    refine ⟨hvf, hvf, fun k hk' => hfin k hk', fun k hk' => hfin k hk', ?_⟩
    rw [hds, hth]
    have h2 : ((v.toRat - dotSum va vb d.K : ℚ) : ℝ) = (v.toReal : ℝ) - ((dotSum va vb d.K : ℚ) : ℝ) := by
      rw [FloatV.toReal_eq]; push_cast; rfl
    rw [← h2]
    exact_mod_cast hbd
  · simp only [hs, ↓reduceIte]
    have hs' : ¬ Agree d init c m n := fun h => hs (hag.mpr h)
    have h0 := hzero hs'
    have := nanEq_symm h0
    rwa [FloatV.ofRat_zero]

end Claims.SsdBmm
