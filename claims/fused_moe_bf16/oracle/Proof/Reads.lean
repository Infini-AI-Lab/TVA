import TVA.Proof
import Claim

/-!
# The values of the initial memory, and what `Inst.ok` and `Pre` give

The claim's `Pre` and `Post` speak of value functions that the memory's reads pin. The proof reads
those values off the initial memory itself (`Av`, `Bv`, `Wv`, `Sv`, `EIDv`, `NTPv`: the value an
element reads, `default` when it does not read), so a program's invariant can name them without a
choice. `ntpOf`, `entryOf`, `eOf` are the claim's `ntp`, `entry` and the block's expert at these values.

* `asm`: the claim's `Assumes` holds of these values (from `Pre`'s values, which read the same).
* `b_off'`, `cfg_facts`, `topk_lt` and the accessors turn the generated `Inst.ok` and `Pre` fields into the
  facts the walk uses.
-/

namespace Claims.FusedMoe

open TVA

/-! ## The values the initial memory holds -/

/-- Element `(r, k)` of `A` as the initial memory reads it. -/
def Av (d : Inst) (init : Mem) (r k : Nat) : BF16 :=
  (init.read .bf16 (d.A.ptr (AIdx d r k)).addr).getD default

/-- Element `(e, c, k)` of `B` as the initial memory reads it. -/
def Bv (d : Inst) (init : Mem) (e c k : Nat) : BF16 :=
  (init.read .bf16 (d.B.ptr (BIdx d e c k)).addr).getD default

/-- The routing weight of flat index `f`. -/
def Wv (d : Inst) (init : Mem) (f : Nat) : F32 :=
  (init.read .f32 (d.W.ptr (WIdx d f)).addr).getD default

/-- Entry `pos` of `sorted_token_ids`. -/
def Sv (d : Inst) (init : Mem) (pos : Nat) : I32 :=
  (init.read .i32 (d.S.ptr (SIdx d pos)).addr).getD default

/-- Entry `pm` of `expert_ids`. -/
def EIDv (d : Inst) (init : Mem) (pm : Nat) : I32 :=
  (init.read .i32 (d.EID.ptr (EIDIdx d pm)).addr).getD default

/-- Entry `i` of `num_tokens_post_padded`. -/
def NTPv (d : Inst) (init : Mem) (i : Nat) : I32 :=
  (init.read .i32 (d.NTP.ptr (NTPIdx d i)).addr).getD default

/-- The padded total. -/
def ntpOf (d : Inst) (init : Mem) : Nat := ntp d (NTPv d init)

/-- The flat index of position `pos`. -/
def entryOf (d : Inst) (init : Mem) (pos : Nat) : ℤ := entry d (Sv d init) pos

/-- The expert of block `pm`, as an integer. -/
def eOf (d : Inst) (init : Mem) (pm : Nat) : ℤ := (EIDv d init pm).toInt

/-- The row of `A` that lane `l` of block `pmN` reads: its flat index divided by `top_k`. -/
def arow (d : Inst) (init : Mem) (pmN l : Nat) : Nat :=
  (entryOf d init (pmN * d.BM + l)).toNat / d.top_k

/-- The column of `B` that lane `j` of column tile `pnN` reads: `(pid_n * BN + j) % N`. -/
def bcol (d : Inst) (pnN j : Nat) : Nat := (pnN * d.BN + j) % d.N

/-! ## The initial memory reads these values -/

theorem Av_read {d : Inst} (hd : d.ok) {init : Mem} (hv : d.A.Valid init) {r k : Nat} (hr : r < d.M)
    (hk : k < d.K) : init.read .bf16 (d.A.ptr (AIdx d r k)).addr = some (Av d init r k) := by
  obtain ⟨v, hv'⟩ := Buf.read_some d.A hv (hd.A_fits r k hr hk)
  unfold Av; rw [hv']; rfl

theorem Bv_read {d : Inst} (hd : d.ok) {init : Mem} (hv : d.B.Valid init) {e c k : Nat} (he : e < d.E)
    (hc : c < d.N) (hk : k < d.K) :
    init.read .bf16 (d.B.ptr (BIdx d e c k)).addr = some (Bv d init e c k) := by
  obtain ⟨v, hv'⟩ := Buf.read_some d.B hv (hd.B_fits e c k he hc hk)
  unfold Bv; rw [hv']; rfl

/-! ## `Pre` -/

theorem pre_va {d : Inst} {init : Mem} (hpre : Pre d init) : d.A.Valid init := hpre.1
theorem pre_vb {d : Inst} {init : Mem} (hpre : Pre d init) : d.B.Valid init := hpre.2.1
theorem pre_vc {d : Inst} {init : Mem} (hpre : Pre d init) : d.C.Valid init := hpre.2.2.1
theorem pre_vw {d : Inst} {init : Mem} (hpre : Pre d init) (h : d.rw = true) : d.W.Valid init :=
  hpre.2.2.2.1 h
theorem pre_vs {d : Inst} {init : Mem} (hpre : Pre d init) (h : d.naive = false) : d.S.Valid init :=
  hpre.2.2.2.2.1 (by simp [h])
theorem pre_ve {d : Inst} {init : Mem} (hpre : Pre d init) : d.EID.Valid init := hpre.2.2.2.2.2.1
theorem pre_vn {d : Inst} {init : Mem} (hpre : Pre d init) : d.NTP.Valid init := hpre.2.2.2.2.2.2.1

theorem Wv_read {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (hrw : d.rw = true) {f : Nat}
    (hf : f < d.nv) : init.read .f32 (d.W.ptr (WIdx d f)).addr = some (Wv d init f) := by
  obtain ⟨v, hv'⟩ := Buf.read_some d.W (pre_vw hpre hrw) (hd.W_fits hrw f hf)
  unfold Wv; rw [hv']; rfl

/-! ## `Inst.ok` -/

/-- The tile sizes and group size, as small numerals. -/
theorem cfg_facts {d : Inst} (hd : d.ok) :
    (d.BM = 16 ∨ d.BM = 32 ∨ d.BM = 64 ∨ d.BM = 128) ∧
    (d.BN = 32 ∨ d.BN = 64 ∨ d.BN = 128 ∨ d.BN = 256) ∧
    (d.BK = 64 ∨ d.BK = 128 ∨ d.BK = 256) ∧ 0 < d.GM := by
  have h := hd.cfg
  omega

/-- `GROUP_SIZE_M` is at most `64`. -/
theorem gm_le {d : Inst} (hd : d.ok) : d.GM ≤ 64 := by
  have h := hd.cfg
  omega

/-- The block sizes the hosts pick are powers of two. -/
theorem pow2_of_cfg {k : Nat} (h : k = 1 ∨ k = 16 ∨ k = 32 ∨ k = 64 ∨ k = 128 ∨ k = 256) :
    ∃ e, k = 2 ^ e := by
  rcases h with rfl | rfl | rfl | rfl | rfl | rfl
  · exact ⟨0, by norm_num⟩
  · exact ⟨4, by norm_num⟩
  · exact ⟨5, by norm_num⟩
  · exact ⟨6, by norm_num⟩
  · exact ⟨7, by norm_num⟩
  · exact ⟨8, by norm_num⟩

/-- No `int64` offset of `B` wraps, also at the loop's masked last trips. -/
theorem b_off' {d : Inst} (hd : d.ok) {e c k : Nat} (he : e < d.E) (hc : c < d.N) (hk : k < d.K + d.BK) :
    e * d.stride_be + c * d.stride_bn + k < 2 ^ 63 := by
  have h := hd.b_off
  have h1 : (e : ℤ) ≤ (d.E : ℤ) - 1 := by omega
  have h2 : (c : ℤ) ≤ (d.N : ℤ) - 1 := by omega
  have h3 : (e : ℤ) * d.stride_be ≤ ((d.E : ℤ) - 1) * d.stride_be :=
    mul_le_mul_of_nonneg_right h1 (by positivity)
  have h4 : (c : ℤ) * d.stride_bn ≤ ((d.N : ℤ) - 1) * d.stride_bn :=
    mul_le_mul_of_nonneg_right h2 (by positivity)
  have h5 : ((e * d.stride_be + c * d.stride_bn + k : Nat) : ℤ) < ((2 ^ 63 : Nat) : ℤ) := by
    push_cast at h ⊢
    nlinarith
  exact_mod_cast h5

/-- `top_k` fits `int64` (from the translation's range assumptions). -/
theorem topk_lt {d : Inst} (hd : d.ok) : d.top_k < 2 ^ 63 := by
  have h := hd.translated
  rw [hd.ctype_dtype] at h
  simp only [Translated.Claims.FusedMoe.fused_moe_kernel_ok,
    Translated.Claims.FusedMoe.gen_fused_moe_kernel_some_some_ok,
    Translated.Claims.FusedMoe.gen_fused_moe_kernel_some_none_ok,
    Translated.Claims.FusedMoe.gen_fused_moe_kernel_none_some_ok,
    Translated.Claims.FusedMoe.gen_fused_moe_kernel_none_none_ok] at h
  cases hn : d.naive <;> cases hr : d.rw <;> simp [hn, hr] at h <;> omega

/-- **The claim's `Assumes` holds of the values the memory reads.** -/
theorem asm {d : Inst} {init : Mem} (hpre : Pre d init) :
    Assumes d (NTPv d init) (Sv d init) (EIDv d init) (Wv d init) := by
  obtain ⟨-, -, -, -, -, -, -, NTP, S, EID, W, hN, hS, hE, hW, hA⟩ := hpre
  have hn0 : NTPv d init 0 = NTP 0 := by
    unfold NTPv; rw [hN 0 (by norm_num)]; rfl
  have hnt : ntp d (NTPv d init) = ntp d NTP := by unfold ntp; rw [hn0]
  have hent : ∀ pos, pos < ntp d NTP → entry d (Sv d init) pos = entry d S pos := by
    intro pos hpos
    unfold entry
    by_cases hn : d.naive = true
    · simp [hn]
    · have hpe : pos < d.EM := lt_of_lt_of_le hpos hA.ntp_em
      have : Sv d init pos = S pos := by
        unfold Sv; rw [hS hn pos hpe]; rfl
      simp [hn, hpe, this]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hn0]; exact hA.ntp_nonneg
  · rw [hnt]; exact hA.ntp_bm
  · rw [hnt]; exact hA.ntp_em
  · rw [hnt]; exact hA.elen_ok
  · intro pos hpos
    rw [hnt] at hpos
    rw [hent pos hpos]; exact hA.s1 pos hpos
  · intro pos hpos pos2 hpos2 h
    rw [hnt] at hpos hpos2
    rw [hent pos hpos, hent pos2 hpos2] at h
    exact hA.s2 pos hpos pos2 hpos2 h
  · intro pm hpm hlt
    rw [hnt] at hlt
    have : EIDv d init pm = EID pm := by
      unfold EIDv; rw [hE pm hpm]; rfl
    rw [this]; exact hA.erange pm hpm hlt
  · intro hrw f hf
    have : Wv d init f = W f := by
      unfold Wv; rw [hW hrw f hf]; rfl
    rw [this]; exact hA.wfin hrw f hf

theorem pre_ntpEx {d : Inst} {init : Mem} (hpre : Pre d init) :
    init.read .i32 (d.NTP.ptr (0 : Nat)).addr = some (NTPv d init 0) := by
  obtain ⟨-, -, -, -, -, -, -, NTP, S, EID, W, hN, -⟩ := hpre
  have := hN 0 (by norm_num)
  unfold NTPv
  rw [this]; exact this

theorem pre_s1 {d : Inst} {init : Mem} (hpre : Pre d init) {pos : Nat} (h : pos < ntpOf d init) :
    0 ≤ entryOf d init pos := (asm hpre).s1 pos h

theorem pre_s2 {d : Inst} {init : Mem} (hpre : Pre d init) {pos pos' : Nat} (h : pos < ntpOf d init)
    (h' : pos' < ntpOf d init) (hent : entryOf d init pos < (d.nv : Int))
    (heq : entryOf d init pos' = entryOf d init pos) : pos' = pos :=
  (asm hpre).s2 pos h pos' h' ⟨hent, heq⟩

theorem pre_ntpBM {d : Inst} {init : Mem} (hpre : Pre d init) : d.BM ∣ ntpOf d init :=
  Nat.dvd_of_mod_eq_zero (asm hpre).ntp_bm

theorem pre_ntpEM {d : Inst} {init : Mem} (hpre : Pre d init) : ntpOf d init ≤ d.EM :=
  (asm hpre).ntp_em

theorem pre_ntp_nonneg {d : Inst} {init : Mem} (hpre : Pre d init) : 0 ≤ (NTPv d init 0).toInt :=
  (asm hpre).ntp_nonneg

/-- Every block below the padded total has an entry of `expert_ids`. -/
theorem pre_elen {d : Inst} {init : Mem} (hpre : Pre d init) {pm : Nat} (h : pm * d.BM < ntpOf d init)
    (hBM : 0 < d.BM) : pm < d.elen := by
  have h1 := (asm hpre).elen_ok
  have h2 : pm * d.BM < d.elen * d.BM := lt_of_lt_of_le h h1
  exact Nat.lt_of_mul_lt_mul_right h2

theorem pre_erange {d : Inst} {init : Mem} (hpre : Pre d init) {pm : Nat} (h : pm * d.BM < ntpOf d init)
    (hBM : 0 < d.BM) :
    eOf d init pm = -1 ∨ ∃ z : Nat, eOf d init pm = (z : Int) ∧ z < d.E := by
  rcases (asm hpre).erange pm (pre_elen hpre h hBM) h with h1 | ⟨h0, h2⟩
  · exact Or.inl h1
  · exact Or.inr ⟨(EIDv d init pm).toInt.toNat, by unfold eOf; omega, by omega⟩

theorem pre_wfin {d : Inst} {init : Mem} (hpre : Pre d init) (hrw : d.rw = true) {f : Nat}
    (hf : f < d.nv) : (Wv d init f).isFinite = true := (asm hpre).wfin hrw f hf

end Claims.FusedMoe
