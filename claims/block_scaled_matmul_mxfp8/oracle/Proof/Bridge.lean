import Claim
import TVA.Proof
import Proof.Basic
import Proof.Foot
import Proof.Tol
import Proof.Num

/-!
# The claim's value functions, and the proof's readers of the initial memory

The claim states its guarantee about value functions `a b a_scale b_scale` (what `Pre` says the
initial memory holds). The proof reads values straight from the memory (`xa`, `sa`, `sb`, `bValM`,
over `ℚ`); this file shows that they are the claim's values (at the readers `aR`, `bR`, `asR`,
`bsR`), that the claim's assumptions give the facts the loop needs, and that the proof's `ℚ`
tolerances are the claim's real ones.
-/

namespace Claims.BlockScaledMxfp8

open TVA Classical

theorem sIdx_lt (d : Inst) (r k : Nat) : sIdx d r k < 512 := by
  unfold sIdx; omega

theorem a_scaleIdx_eq (d : Inst) (i k : Nat) :
    a_scaleIdx d 0 (i / 128) (k / 128) (sIdx d i k / 256) (sIdx d i k % 256) = sIdxO d.K i k := by
  have h : 256 * (sIdx d i k / 256) + sIdx d i k % 256 = sIdx d i k := Nat.div_add_mod _ _
  have hs : sIdx d i k = 16 * (i % 32) + 4 * (i % 128 / 32) + k % 128 / 32 := rfl
  simp only [a_scaleIdx, sIdxO]
  nlinarith [h, hs]

theorem b_scaleIdx_eq (d : Inst) (i k : Nat) :
    b_scaleIdx d 0 (i / 128) (k / 128) (sIdx d i k / 256) (sIdx d i k % 256) = sIdxO d.K i k := by
  have h : 256 * (sIdx d i k / 256) + sIdx d i k % 256 = sIdx d i k := Nat.div_add_mod _ _
  have hs : sIdx d i k = 16 * (i % 32) + 4 * (i % 128 / 32) + k % 128 / 32 := rfl
  simp only [b_scaleIdx, sIdxO]
  nlinarith [h, hs]

/-- The proof's scale byte of `a` is the claim's reader of `a_scale`. -/
theorem sa_eq (d : Inst) (m : Mem) (i k : Nat) :
    sa d m i k = asR d m 0 (i / 128) (k / 128) (sIdx d i k / 256) (sIdx d i k % 256) := by
  unfold sa rdU8 asR
  rw [a_scaleIdx_eq]
  rfl

theorem sb_eq (d : Inst) (m : Mem) (j k : Nat) :
    sb d m j k = bsR d m 0 (j / 128) (k / 128) (sIdx d j k / 256) (sIdx d j k % 256) := by
  unfold sb rdU8 bsR
  rw [b_scaleIdx_eq]
  rfl

theorem scaleQ_cast (d : Inst) (s : U8) : ((scaleQ s : ℚ) : ℝ) = scaleV d s.bits.toNat := by
  simp [scaleQ, scaleV, Rat.cast_zpow]

theorem scaled_cast (d : Inst) (x : ℚ) (s : U8) :
    ((scaled x s : ℚ) : ℝ) = (x : ℝ) * scaleV d s.bits.toNat := by
  simp only [scaled, Rat.cast_mul, scaleQ_cast d]

theorem mixed_iff {d : Inst} (hd : d.ok) : mixed d ↔ d.EB = 2 := by
  unfold mixed
  rcases hd.dtype_eb with ⟨h1, h2⟩ | ⟨h1, h2⟩
  · simp [h1, h2]
  · simp [h1, h2]

theorem bdtBits_eq {dt : DType} (h : dt = .f8e4nv ∨ dt = .u8) (x : dt.Val) :
    bdtBits x = dt.toBits x := by
  rcases h with rfl | rfl <;> rfl

theorem bdt_cases {d : Inst} (hd : d.ok) : d.bdt = .f8e4nv ∨ d.bdt = .u8 := hd.bdt_dtype

theorem EB_cases {d : Inst} (hd : d.ok) : d.EB = 1 ∨ d.EB = 2 := by
  rcases hd.dtype_eb with h | h
  · exact Or.inr h.2
  · exact Or.inl h.2

/-- `a`, `b`, `a_scale`, `b_scale` are the values the initial memory holds (the reading clauses of `Pre`
and `Post`). -/
structure Reads (d : Inst) (init : Mem) (a : Nat → Nat → F8E4)
    (as : Nat → Nat → Nat → Nat → Nat → U8) (b : Nat → Nat → d.bdt.Val)
    (bs : Nat → Nat → Nat → Nat → Nat → U8) : Prop where
  a : ∀ i0 i1, i0 < d.M → i1 < d.K → init.read .f8e4nv (d.a.ptr (aIdx d i0 i1)).addr = some (a i0 i1)
  b : ∀ i0 i1, i0 < d.N → i1 < d.K / d.EB →
    init.read d.bdt (d.b.ptr (bIdx d i0 i1)).addr = some (b i0 i1)
  as : ∀ i0 i1 i2 i3 i4, i0 < 1 → i1 < d.M / 128 → i2 < d.K / 128 → i3 < 2 → i4 < 256 →
    init.read .u8 (d.a_scale.ptr (a_scaleIdx d i0 i1 i2 i3 i4)).addr = some (as i0 i1 i2 i3 i4)
  bs : ∀ i0 i1 i2 i3 i4, i0 < 1 → i1 < d.N / 128 → i2 < d.K / 128 → i3 < 2 → i4 < 256 →
    init.read .u8 (d.b_scale.ptr (b_scaleIdx d i0 i1 i2 i3 i4)).addr = some (bs i0 i1 i2 i3 i4)

/-- The readers of the initial memory read what it holds. -/
theorem reads_readers {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) :
    Reads d init (aR d init) (asR d init) (bR d init) (bsR d init) :=
  ⟨reads_a hd hpre, reads_b hd hpre, reads_as hd hpre, reads_bs hd hpre⟩

section generic

variable {d : Inst} {init : Mem} {a : Nat → Nat → F8E4} {as : Nat → Nat → Nat → Nat → Nat → U8}
  {b : Nat → Nat → d.bdt.Val} {bs : Nat → Nat → Nat → Nat → Nat → U8}

theorem xa_eq (hr : Reads d init a as b bs) {i k : Nat} (hi : i < d.M) (hk : k < d.K) :
    xa d init i k = a i k := by
  have h := hr.a i k hi hk
  simp only [xa, rd8, aIdx] at h ⊢
  rw [h]; rfl

theorem sa_eq' (hd : d.ok) (hr : Reads d init a as b bs) {i k : Nat} (hi : i < d.M) (hk : k < d.K) :
    sa d init i k = as 0 (i / 128) (k / 128) (sIdx d i k / 256) (sIdx d i k % 256) := by
  have hM := hd.M_ok.1.2
  have hK := hd.K_ok.1.2
  have h := hr.as 0 (i / 128) (k / 128) (sIdx d i k / 256) (sIdx d i k % 256) (by norm_num)
    (by omega) (by omega) (by have := sIdx_lt d i k; omega) (Nat.mod_lt _ (by norm_num))
  have e := sa_eq d init i k
  simp only [asR, h, Option.getD_some] at e
  exact e

theorem sb_eq' (hd : d.ok) (hr : Reads d init a as b bs) {j k : Nat} (hj : j < d.N) (hk : k < d.K) :
    sb d init j k = bs 0 (j / 128) (k / 128) (sIdx d j k / 256) (sIdx d j k % 256) := by
  have hN := hd.N_ok.1.2
  have hK := hd.K_ok.1.2
  have h := hr.bs 0 (j / 128) (k / 128) (sIdx d j k / 256) (sIdx d j k % 256) (by norm_num)
    (by omega) (by omega) (by have := sIdx_lt d j k; omega) (Nat.mod_lt _ (by norm_num))
  have e := sb_eq d init j k
  simp only [bsR, h, Option.getD_some] at e
  exact e

/-- Reading `b` through the claim's index. -/
theorem rdBits_eq_b (hd : d.ok) (hr : Reads d init a as b bs) {j k : Nat}
    (hj : j < d.N) (hk : k < d.K / d.EB) :
    rdBits init d.b (bIdx d j k) = bdtBits (b j k) := by
  have h := hr.b j k hj hk
  unfold rdBits
  rw [h, bdtBits_eq (bdt_cases hd)]
  rfl

theorem xbBitsM_eq (hd : d.ok) (hr : Reads d init a as b bs) {j k : Nat}
    (hj : j < d.N) (hk : k < d.K) :
    xbBitsM d init j k = xbBits d b j k := by
  have hK := hd.K_ok
  unfold xbBitsM xbBits
  by_cases hm : d.EB = 2
  · have hmx : mixed d := (mixed_iff hd).2 hm
    simp only [hm, hmx, ite_true]
    have h1 := rdBits_eq_b hd hr hj (k := k / 2) (by rw [hm]; omega)
    have e : bIdx d j (k / 2) = j * (d.K / 2) + k / 2 := by simp only [bIdx, hm]
    rw [e] at h1
    rw [h1, Nat.shiftRight_eq_div_pow]
  · have hmx : ¬ mixed d := fun h => hm ((mixed_iff hd).1 h)
    have hE : d.EB = 1 := by rcases EB_cases hd with h | h <;> [exact h; exact absurd h hm]
    simp only [hm, hmx, ite_false]
    have h1 := rdBits_eq_b hd hr hj (k := k) (by rw [hE]; omega)
    have e : bIdx d j k = j * d.K + k := by simp only [bIdx, hE, Nat.div_one]
    rw [e] at h1
    exact h1

theorem bFmt_eq (hd : d.ok) (x : Nat) :
    (if mixed d then ((Format.e2m1.toRat x : ℚ) : ℝ) else ((Format.e4m3.toRat x : ℚ) : ℝ)) =
      (((bFmtM d).toRat x : ℚ) : ℝ) := by
  unfold bFmtM
  by_cases hm : d.EB = 2
  · simp [hm, (mixed_iff hd).2 hm]
  · have hmx : ¬ mixed d := fun h => hm ((mixed_iff hd).1 h)
    simp [hm, hmx]

theorem bValM_cast (hd : d.ok) (hr : Reads d init a as b bs) {j k : Nat}
    (hj : j < d.N) (hk : k < d.K) :
    ((bValM d init j k : ℚ) : ℝ) = bVal d b j k := by
  unfold bVal bValM
  rw [xbBitsM_eq hd hr hj hk]
  exact (bFmt_eq hd _).symm

theorem bFinM_iff (hd : d.ok) (hr : Reads d init a as b bs) {j k : Nat}
    (hj : j < d.N) (hk : k < d.K) :
    bFinM d init j k = true ↔ bFin d b j k := by
  unfold bFin bFinM bFmtM
  rw [xbBitsM_eq hd hr hj hk]
  by_cases hm : d.EB = 2
  · simp [hm, (mixed_iff hd).2 hm]
  · have hmx : ¬ mixed d := fun h => hm ((mixed_iff hd).1 h)
    simp [hm, hmx]

theorem aVal_eq (hr : Reads d init a as b bs) {i k : Nat} (hi : i < d.M) (hk : k < d.K) :
    (((xa d init i k).toRat : ℚ) : ℝ) = aVal d a i k := by
  rw [xa_eq hr hi hk]; rfl

theorem aFin_iff (hr : Reads d init a as b bs) {i k : Nat} (hi : i < d.M) (hk : k < d.K) :
    (xa d init i k).isFinite = true ↔ aFin d a i k := by
  rw [xa_eq hr hi hk]; exact Iff.rfl

theorem prod_cast (hd : d.ok) (hr : Reads d init a as b bs) {i j k : Nat} (hi : i < d.M)
    (hj : j < d.N) (hk : k < d.K) :
    ((prods d init i j k : ℚ) : ℝ) = prodV d a b as bs i j k := by
  unfold prods prodQ prodV
  rw [Rat.cast_mul, scaled_cast d, scaled_cast d, aVal_eq hr hi hk, ← bValM_cast hd hr hj hk,
    sa_eq' hd hr hi hk, sb_eq' hd hr hj hk]
  rfl



/-! ### The claim's sums and tolerances are the proof's -/

theorem partSum_cast (hd : d.ok) (hr : Reads d init a as b bs) {i j t : Nat} (hi : i < d.M)
    (hj : j < d.N) (ht : 128 * t ≤ d.K) :
    partSum d a b as bs i j t = ((partSumQ (prods d init i j) t : ℚ) : ℝ) := by
  unfold partSum partSumQ
  rw [Rat.cast_sum]
  refine Finset.sum_congr rfl fun k hk => ?_
  have := Finset.mem_range.1 hk
  exact (prod_cast hd hr hi hj (by omega)).symm

theorem chunkAbs_cast (hd : d.ok) (hr : Reads d init a as b bs) {i j t : Nat} (hi : i < d.M)
    (hj : j < d.N) (ht : 128 * (t + 1) ≤ d.K) :
    chunkAbs d a b as bs i j t = ((chunkAbsQ (prods d init i j) t : ℚ) : ℝ) := by
  unfold chunkAbs chunkAbsQ
  rw [Rat.cast_sum]
  refine Finset.sum_congr rfl fun k hk => ?_
  have := Finset.mem_range.1 hk
  rw [Rat.cast_abs, prod_cast hd hr hi hj (by omega)]

theorem dotAbs_cast (hd : d.ok) (hr : Reads d init a as b bs) {i j : Nat} (hi : i < d.M)
    (hj : j < d.N) :
    dotAbs d a b as bs i j = ((dotAbsQ (prods d init i j) d.K : ℚ) : ℝ) := by
  unfold dotAbs dotAbsQ
  rw [Rat.cast_sum]
  refine Finset.sum_congr rfl fun k hk => ?_
  rw [Rat.cast_abs, prod_cast hd hr hi hj (Finset.mem_range.1 hk)]

theorem ref_cast (hd : d.ok) (hr : Reads d init a as b bs) {i j : Nat} (hi : i < d.M)
    (hj : j < d.N) :
    ref d a b as bs i j = ((dotSumQ (prods d init i j) d.K : ℚ) : ℝ) := by
  unfold ref dotSumQ
  rw [Rat.cast_sum]
  refine Finset.sum_congr rfl fun k hk => ?_
  rw [prod_cast hd hr hi hj (Finset.mem_range.1 hk)]

theorem tol_cast (hd : d.ok) (hr : Reads d init a as b bs) {i j : Nat} (hi : i < d.M)
    (hj : j < d.N) {t : Nat} (ht : t ≤ d.K / 128) :
    tol d a b as bs i j t = ((tolQ (prods d init i j) t : ℚ) : ℝ) := by
  have hK := hd.K_ok.1.2
  induction t with
  | zero => simp [tol, tolQ]
  | succ t ih =>
    have ih := ih (by omega)
    have e : Int.toNat (((t + 1 : ℕ) : ℤ) - 1) = t := by omega
    have h1 := partSum_cast hd hr hi hj (t := t) (by omega)
    have h2 := chunkAbs_cast hd hr hi hj (t := t) (by omega)
    simp only [tol, tolQ, e, ih, h1, h2]
    push_cast
    rfl

theorem tolOut_cast (hd : d.ok) (hr : Reads d init a as b bs) {i j : Nat} (hi : i < d.M)
    (hj : j < d.N) :
    tolOut d a b as bs i j = ((tolQ (prods d init i j) (d.K / 128) : ℚ) : ℝ) :=
  tol_cast hd hr hi hj le_rfl

theorem magOut_cast (hd : d.ok) (hr : Reads d init a as b bs) {i j : Nat} (hi : i < d.M)
    (hj : j < d.N) :
    magOut d a b as bs i j = ((stepMagQ (prods d init i j) (d.K / 128) : ℚ) : ℝ) := by
  have hK := hd.K_ok.1.2
  unfold magOut stepMagQ
  rw [Rat.cast_sum]
  refine Finset.sum_congr rfl fun t ht => ?_
  have := Finset.mem_range.1 ht
  rw [Rat.cast_add, Rat.cast_abs, partSum_cast hd hr hi hj (by omega),
    chunkAbs_cast hd hr hi hj (by omega)]

theorem vTol_cast (hd : d.ok) (hr : Reads d init a as b bs) {i j : Nat} (hi : i < d.M)
    (hj : j < d.N) :
    vTol d a b as bs i j =
      ((2 ^ (-14 : ℤ) * stepMagQ (prods d init i j) (d.K / 128) + 2 ^ (-108 : ℤ) : ℚ) : ℝ) := by
  unfold vTol
  rw [magOut_cast hd hr hi hj]
  push_cast
  rfl

theorem cTol_cast (hd : d.ok) (hr : Reads d init a as b bs) {i j : Nat} (hi : i < d.M)
    (hj : j < d.N) :
    cTol d a b as bs i j =
      ((2 ^ (-11 : ℤ) * |dotSumQ (prods d init i j) d.K| +
        2 ^ (-14 : ℤ) * stepMagQ (prods d init i j) (d.K / 128) + 2 ^ (-24 : ℤ) : ℚ) : ℝ) := by
  unfold cTol
  rw [magOut_cast hd hr hi hj, ref_cast hd hr hi hj]
  push_cast
  rfl

/-! ### The claim's assumptions, as the facts the loop needs -/

theorem a_dom_mem (hd : d.ok) (hr : Reads d init a as b bs) (hasm : Assumes d a as b bs)
    {i k : Nat} (hi : i < d.M) (hk : k < d.K) :
    (xa d init i k).isFinite = true ∧ Device.e8m0Dom (sa d init i k).bits.toNat ∧
      Device.scaledDomBF16 (scaled (xa d init i k).toRat (sa d init i k)) := by
  obtain ⟨⟨hf, he⟩, q, hq, hdom⟩ := hasm.a_dom i hi k hk
  have hs := sa_eq' hd hr hi hk
  refine ⟨(aFin_iff hr hi hk).2 hf, ?_, ?_⟩
  · rw [hs]; exact he
  · have e : scaled (xa d init i k).toRat (sa d init i k) = q := by
      refine Rat.cast_injective (α := ℝ) ?_
      rw [scaled_cast d, aVal_eq hr hi hk, hq, hs]
      rfl
    rw [e]; exact hdom

theorem b_dom_mem (hd : d.ok) (hr : Reads d init a as b bs) (hasm : Assumes d a as b bs)
    {j k : Nat} (hj : j < d.N) (hk : k < d.K) :
    bFinM d init j k = true ∧ Device.e8m0Dom (sb d init j k).bits.toNat ∧
      Device.scaledDomBF16 (scaled (bValM d init j k) (sb d init j k)) := by
  obtain ⟨⟨hf, he⟩, q, hq, hdom⟩ := hasm.b_dom j hj k hk
  have hs := sb_eq' hd hr hj hk
  refine ⟨(bFinM_iff hd hr hj hk).2 hf, ?_, ?_⟩
  · rw [hs]; exact he
  · have e : scaled (bValM d init j k) (sb d init j k) = q := by
      refine Rat.cast_injective (α := ℝ) ?_
      rw [scaled_cast d, bValM_cast hd hr hj hk, hq, hs]
      rfl
    rw [e]; exact hdom

theorem room_mem (hd : d.ok) (hr : Reads d init a as b bs) (hasm : Assumes d a as b bs)
    {i j : Nat} (hi : i < d.M) (hj : j < d.N) :
    dotAbsQ (prods d init i j) d.K + tolQ (prods d init i j) (d.K / 128) ≤ 2 ^ 127 := by
  have h := hasm.room i hi j hj
  rw [dotAbs_cast hd hr hi hj, tolOut_cast hd hr hi hj] at h
  have h2 : (((dotAbsQ (prods d init i j) d.K + tolQ (prods d init i j) (d.K / 128) : ℚ)) : ℝ) ≤
      ((2 ^ 127 : ℚ) : ℝ) := by
    rw [Rat.cast_add]
    refine le_trans h (le_of_eq ?_)
    norm_num
  exact_mod_cast h2

end generic

end Claims.BlockScaledMxfp8
