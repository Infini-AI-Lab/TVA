import TVA.Proof

/-!
# Pattern facts for the per-element numerics

General facts about IEEE patterns that the element lemma (`Proof.Elem`) uses: a rounding to
nearest without saturation is never NaN in a format with infinities, so neither is a product of
non-NaN operands (unless `0 · ∞`) nor a conversion of a non-NaN value; their signs; two values
with the same nonzero value are the same pattern; a value of `bfloat16` widens to `float32` with
its value (infinities included).
-/
namespace Claims.Relu2Fp8Quant

open TVA

section
variable {f : Format}

/-- The infinity magnitude is not a NaN (a format with infinities). -/
theorem isNaN_infMag (hs : f.specials = .ieee) : f.isNaN f.infMag = false := by
  have h := Format.isInf_infMag (f := f) hs
  unfold Format.isInf at h; unfold Format.isNaN
  rw [hs] at h ⊢
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  simp [h.1, h.2]

/-- A value with the sign bit clear is not negative. -/
theorem sign_of_lt {n : ℕ} (h : n < f.signBit) : f.sign n = false := by
  unfold Format.sign; rw [Nat.div_eq_of_lt h]; rfl

/-- **A rounding to nearest without saturation is never NaN** (a format with infinities: an
overflow gives `±∞`); its pattern fits, and it has the sign of `q` (of `zs` for `q = 0`). -/
theorem roundRat_ok (hf : f.Regular) (hs : f.specials = .ieee) (zs : Bool) (q : ℚ) :
    f.roundRat .rn false zs q < 2 ^ f.width ∧ f.isNaN (f.roundRat .rn false zs q) = false ∧
      f.sign (f.roundRat .rn false zs q) = (if q = 0 then zs else decide (q < 0)) := by
  by_cases hq0 : q = 0
  · subst hq0
    obtain ⟨h1, h2, -⟩ := Format.roundRat_zero_spec (f := f) (rnd := .rn) (sat := false) (zs := zs) hf
    refine ⟨h1, Format.not_isNaN_of_isFinite h2, ?_⟩
    rw [Format.roundRat_zero, Format.sign_setSign]; simp
  · have ha : 0 < |q| := abs_pos.mpr hq0
    have hmag : f.roundMag .rn false |q| ≤ f.maxMag ∨ f.roundMag .rn false |q| = f.infMag := by
      obtain ⟨hN, hQ, hsub⟩ := Format.roundSig_bounds (f := f) .rn ha
      unfold Format.roundMag Format.encode
      split_ifs with h1 h2
      · left; exact Format.pack_le_maxMag hf hN hQ hsub (by rwa [Format.pow2_eq] at h1)
      · exact absurd h2 (by decide)
      · right; rw [hs]
    have hlt : f.roundMag .rn false |q| < f.signBit := by
      rcases hmag with h | h
      · exact h.trans_lt (Format.maxMag_lt hf)
      · rw [h]; exact FloatV.infMag_lt_signBit
    have hpat : f.roundRat .rn false zs q = f.setSign (decide (q < 0)) (f.roundMag .rn false |q|) := by
      rw [Format.roundRat_of_ne hq0, Format.setSign_of_lt hlt]
      by_cases h : q < 0 <;> simp [h]
    rw [hpat, Format.isNaN_setSign, Format.sign_setSign, ite_eq_right_iff.mpr (fun h => absurd h hq0)]
    refine ⟨Format.setSign_lt _ _, ?_, rfl⟩
    rcases hmag with h | h
    · exact Format.not_isNaN_of_isFinite
        (Format.isFinite_of_mag_le hf (by rw [Format.mag_of_lt hlt]; exact h))
    · rw [h]; exact isNaN_infMag hs

/-- The pattern of `±∞` fits, is not NaN, and has the given sign. -/
theorem infPat_ok (hs : f.specials = .ieee) (b : Bool) :
    f.infPat b < 2 ^ f.width ∧ f.isNaN (f.infPat b) = false ∧ f.sign (f.infPat b) = b := by
  unfold Format.infPat; rw [hs]
  exact ⟨Format.setSign_lt _ _, by rw [Format.isNaN_setSign]; exact isNaN_infMag hs,
    Format.sign_setSign _ _⟩

/-- A non-NaN value of sign `false` has a nonnegative value. -/
theorem toRat_nonneg_of_sign {n : ℕ} (h : f.sign n = false) : 0 ≤ f.toRat n := by
  rw [Format.toRat_eq, h]; exact Format.magVal_nonneg _

/-- A negative value has the sign bit set. -/
theorem sign_of_toRat_neg {n : ℕ} (h : f.toRat n < 0) : f.sign n = true := by
  by_contra h'
  have := toRat_nonneg_of_sign (f := f) (Bool.eq_false_iff.mpr h')
  linarith

/-- A positive value has the sign bit clear. -/
theorem sign_of_toRat_pos {n : ℕ} (h : 0 < f.toRat n) : f.sign n = false := by
  by_contra h'
  rw [Format.toRat_eq, Bool.eq_true_of_not_eq_false h'] at h
  have := Format.magVal_nonneg (f := f) (f.mag n)
  simp only [ite_true] at h
  linarith

end

namespace V
variable {f : Format}

/-- **Two values with the same nonzero value are the same pattern** (every pattern: values are
ordered by their order keys, and a nonzero key determines sign and magnitude). -/
theorem eq_of_toRat {x y : FloatV f} (h : x.toRat = y.toRat) (h0 : x.toRat ≠ 0) : x = y := by
  have hk := (Format.toRat_eq_iff_orderKey (f := f) x.pat y.pat).mp h
  have hx0 : f.mag x.pat ≠ 0 := by
    intro hm; apply h0
    exact Format.toRat_of_isZero (by unfold Format.isZero; simp [hm])
  have hy0 : f.mag y.pat ≠ 0 := by
    intro hm; apply h0; rw [h]
    exact Format.toRat_of_isZero (by unfold Format.isZero; simp [hm])
  have hs : f.sign x.pat = f.sign y.pat ∧ f.mag x.pat = f.mag y.pat := by
    unfold Format.orderKey at hk
    cases hsx : f.sign x.pat <;> cases hsy : f.sign y.pat <;>
      simp only [hsx, hsy, Bool.false_eq_true, ite_true, ite_false] at hk <;>
      first | exact ⟨rfl, by omega⟩ | (exfalso; omega)
  apply FloatV.ext_pat
  rw [← Format.eq_setSign (FloatV.pat_lt x), ← Format.eq_setSign (FloatV.pat_lt y)]
  unfold Format.setSign; rw [hs.1, hs.2]

/-- **A product of non-NaN values is not NaN** unless it is `0 · ∞` (a format with infinities). -/
theorem mul_not_nan (hf : f.Regular) (hs : f.specials = .ieee) {x y : FloatV f}
    (hx : x.isNaN = false) (hy : y.isNaN = false)
    (hz : ¬ ((x.isInf = true ∨ y.isInf = true) ∧ (x.isZero = true ∨ y.isZero = true))) :
    (FloatV.mul x y).isNaN = false := by
  unfold FloatV.mul Format.mul
  have hx' : f.isNaN x.pat = false := hx
  have hy' : f.isNaN y.pat = false := hy
  rw [hx', hy']
  simp only [Bool.or_false, Bool.false_eq_true, ite_false]
  split_ifs with h1 h2
  · exfalso; apply hz
    simp only [Bool.or_eq_true] at h1 h2
    exact ⟨h1, h2⟩
  · obtain ⟨hlt, hn, -⟩ := infPat_ok hs (f.sign x.pat != f.sign y.pat)
    rw [FloatV.isNaN_ofPat hlt]; exact hn
  · obtain ⟨hlt, hn, -⟩ := roundRat_ok hf hs (f.sign x.pat != f.sign y.pat) (f.toRat x.pat * f.toRat y.pat)
    rw [FloatV.isNaN_ofPat hlt]; exact hn

/-- **A conversion (to nearest, not saturating) of a non-NaN value is not NaN, and keeps its
sign** (into a format with infinities). -/
theorem cvt_ok {g : Format} (hg : g.Regular) (hs : g.specials = .ieee) {x : FloatV f}
    (hx : x.isNaN = false) :
    (FloatV.cvt x : FloatV g).isNaN = false ∧ (FloatV.cvt x : FloatV g).sign = x.sign := by
  unfold FloatV.cvt Format.cvt
  have hx' : f.isNaN x.pat = false := hx
  rw [hx']
  simp only [Bool.false_eq_true, ite_false]
  split_ifs with h1
  · obtain ⟨hlt, hn, hsg⟩ := infPat_ok hs (f.sign x.pat)
    exact ⟨by rw [FloatV.isNaN_ofPat hlt]; exact hn, by rw [FloatV.sign_ofPat hlt]; exact hsg⟩
  · obtain ⟨hlt, hn, hsg⟩ := roundRat_ok hg hs (f.sign x.pat) (f.toRat x.pat)
    refine ⟨by rw [FloatV.isNaN_ofPat hlt]; exact hn, ?_⟩
    rw [FloatV.sign_ofPat hlt, hsg]
    show _ = f.sign x.pat
    by_cases h0 : f.toRat x.pat = 0
    · simp [h0]
    · by_cases hneg : f.toRat x.pat < 0
      · simp [h0, hneg, sign_of_toRat_neg hneg]
      · have hpos : 0 < f.toRat x.pat := lt_of_le_of_ne (not_lt.mp hneg) (Ne.symm h0)
        simp [h0, hneg, sign_of_toRat_pos hpos]

/-- A conversion of a NaN gives a NaN (into `float32`). -/
theorem cvt_nan_f32 {x : FloatV f} (hx : x.isNaN = true) : (FloatV.cvt x : F32).isNaN = true := by
  unfold FloatV.cvt Format.cvt
  have hx' : f.isNaN x.pat = true := hx
  rw [ite_eq_left hx']; decide +kernel

/-- The saturating conversion of a NaN into `float8e4nv` is a NaN. -/
theorem cvtSat_nan {x : F32} (hx : x.isNaN = true) : (FloatV.cvtSat .rn x : F8E4).isNaN = true := by
  unfold FloatV.cvtSat Format.cvt
  have hx' : Format.binary32.isNaN x.pat = true := hx
  rw [ite_eq_left hx']; decide +kernel

/-- `x != x` holds exactly for a NaN. -/
theorem ne_self (x : FloatV f) : FloatV.ne x x = x.isNaN := by
  unfold FloatV.ne FloatV.eq Format.cmp
  cases h : x.isNaN
  · have h' : f.isNaN x.pat = false := h
    simp [h']
  · have h' : f.isNaN x.pat = true := h
    simp [h']

/-- An infinite value is `+∞` or `−∞`. -/
theorem inf_cases {x : FloatV f} (hx : x.isInf = true) (hs : f.specials = .ieee) :
    x = FloatV.posInf ∨ x = FloatV.negInf := by
  have hx' : f.isInf x.pat = true := hx
  unfold Format.isInf at hx'; rw [hs] at hx'
  simp only [Bool.and_eq_true, beq_iff_eq] at hx'
  have hmag : f.mag x.pat = f.infMag := by
    unfold Format.expField Format.fracField at hx'
    unfold Format.infMag
    rw [← Nat.div_add_mod (f.mag x.pat) (2 ^ f.m), hx'.1, hx'.2, Nat.mul_comm]; simp
  have hp := Format.eq_setSign (FloatV.pat_lt x)
  unfold Format.setSign at hp
  rw [hmag] at hp
  cases hsg : f.sign x.pat
  · left; apply FloatV.ext_pat
    rw [FloatV.posInf, FloatV.pat_ofPat (Format.setSign_lt _ _), ← hp, hsg]
    unfold Format.setSign; rw [Format.mag_of_lt FloatV.infMag_lt_signBit]
  · right; apply FloatV.ext_pat
    rw [FloatV.negInf, FloatV.pat_ofPat (Format.setSign_lt _ _), ← hp, hsg]
    unfold Format.setSign; rw [Format.mag_of_lt FloatV.infMag_lt_signBit]

/-- A non-NaN `bfloat16` widens to `float32` with its value, and not to a NaN. -/
theorem cvt_bf16 {x : BF16} (hx : x.isNaN = false) :
    (FloatV.cvt x : F32).isNaN = false ∧ (FloatV.cvt x : F32).toRat = x.toRat := by
  by_cases hfin : x.isFinite = true
  · obtain ⟨h1, h2, -⟩ := FloatV.cvt_bf16_f32_exact hfin
    exact ⟨Format.not_isNaN_of_isFinite h1, h2⟩
  · have hinf : x.isInf = true := by
      have := FloatV.isFinite_iff.not.mp hfin
      simp only [not_and, Bool.not_eq_false] at this
      exact this hx
    rcases inf_cases hinf rfl with rfl | rfl <;> exact ⟨by decide +kernel, by decide +kernel⟩

end V

end Claims.Relu2Fp8Quant
