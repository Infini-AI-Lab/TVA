import Proof.Consts

/-!
# `−∞` through the division and the fusable subtraction

With temperatures, every lane is divided by the row's temperature `t`, the masked lanes (loaded as
`−∞`) and the `−∞` logits included, and then `tl.subc` subtracts the block's maximum `m`, an
addition the compiler may fuse with the division's last product.

* `div_negInf_pos`: `−∞ / t = −∞` for a finite `t > 0` (`Device.DivF32InfDividend`).
* `addRel_negInf`: a fusable `−∞ + (−m)` for a finite `m` with `|m| ≤ 2^20` is `−∞` or a finite
  value at most `−2^126` (an exact `p` that rounds to `−∞` lies below `−maxVal`; `p + q` stays far
  below `−2^126`, and rounds to a finite value there or to `−∞`).
-/

namespace Claims.SoftmaxPartials

open TVA

/-- `−∞ / t = −∞` for a finite positive `t`. -/
theorem div_negInf_pos {P : Platform} (hdiv : Device.DivF32InfDividend P) {t r : F32}
    (ht : t.isFinite = true) (hpos : 0 < t.toReal) (h : P.div .binary32 FloatV.negInf t r) :
    r = FloatV.negInf := by
  have hz : t.isZero = false := by
    by_contra hc
    have h1 : t.isZero = true := by simpa using hc
    have : t.toRat = 0 := Format.toRat_of_isZero h1
    rw [FloatV.toReal_eq, this] at hpos
    simp at hpos
  have hs : t.sign = false := by
    by_contra hc
    have h1 : t.sign = true := by simpa using hc
    have e := Format.toRat_eq (f := Format.binary32) t.pat
    have h2 : Format.binary32.sign t.pat = true := h1
    rw [h2] at e
    have h3 := Format.magVal_nonneg (f := Format.binary32) (Format.binary32.mag t.pat)
    have h4 : t.toRat ≤ 0 := by
      show Format.binary32.toRat t.pat ≤ 0
      rw [e]; simp only [ite_true]; linarith
    have h5 : (t.toRat : ℝ) ≤ 0 := by exact_mod_cast h4
    rw [FloatV.toReal_eq] at hpos
    linarith
  have hr := hdiv FloatV.negInf t (FloatV.negInf_isInf b32_ieee) ht hz r h
  rw [hr, FloatV.negInf_sign, hs]
  rfl

/-- `float32`'s rounded magnitude of `a > 0` is finite (at most `maxMag`) or `∞`'s. -/
lemma roundMag_cases {a : ℚ} (ha : 0 < a) :
    Format.binary32.roundMag .rn false a = Format.binary32.infMag ∨
      Format.binary32.roundMag .rn false a ≤ Format.binary32.maxMag := by
  obtain ⟨hN, hQ, hsub⟩ := Format.roundSig_bounds (f := Format.binary32) .rn ha
  unfold Format.roundMag Format.encode
  rw [Format.pow2_eq]
  split_ifs with h1 h2
  · exact Or.inr (Format.pack_le_maxMag b32_reg hN hQ hsub h1)
  · simp at h2
  · left; rfl

/-- The rounded magnitude is below the sign bit. -/
lemma roundMag_lt {a : ℚ} (ha : 0 < a) :
    Format.binary32.roundMag .rn false a < Format.binary32.signBit := by
  rcases roundMag_cases ha with h | h
  · rw [h]; exact FloatV.infMag_lt_signBit
  · exact lt_of_le_of_lt h (Format.maxMag_lt b32_reg)

/-- A pattern below the sign bit is positive. -/
lemma sign_of_lt {n : Nat} (h : n < Format.binary32.signBit) : Format.binary32.sign n = false := by
  unfold Format.sign
  rw [Nat.div_eq_of_lt h]
  rfl

/-- **The rounding of a negative `q`**: a finite pattern, or `−∞`'s. -/
lemma roundRat_neg_cases {q : ℚ} (hq : q < 0) (z : Bool) :
    (Format.binary32.isFinite (Format.binary32.roundRat .rn false z q) = true ∧
      Format.binary32.roundRat .rn false z q < 2 ^ Format.binary32.width) ∨
      Format.binary32.roundRat .rn false z q = (FloatV.negInf : F32).pat := by
  have hq0 : q ≠ 0 := ne_of_lt hq
  have ha : 0 < -q := by linarith
  have e : Format.binary32.roundRat .rn false z q =
      Format.binary32.signBit + Format.binary32.roundMag .rn false (-q) := by
    unfold Format.roundRat
    rw [ite_eq_right hq0, ite_eq_left hq, ite_eq_left hq]
  rcases roundMag_cases ha with h | h
  · right
    rw [e, h, FloatV.negInf_pat, Format.setSign_of_lt FloatV.infMag_lt_signBit]
    rfl
  · left
    have hlt : Format.binary32.roundMag .rn false (-q) < Format.binary32.signBit :=
      lt_of_le_of_lt h (Format.maxMag_lt b32_reg)
    have e2 : Format.binary32.roundRat .rn false z q =
        Format.binary32.setSign true (Format.binary32.roundMag .rn false (-q)) := by
      rw [e, Format.setSign_of_lt hlt]; rfl
    rw [e2, Format.isFinite_setSign]
    exact ⟨Format.isFinite_of_mag_le b32_reg (by rw [Format.mag_of_lt hlt]; exact h),
      Format.setSign_lt _ _⟩

/-- An exact value that rounds to `−∞` lies below `−maxVal`. -/
lemma roundsTo_negInf {p : ℚ} (h : RoundsTo p (FloatV.negInf : F32)) :
    p < -Format.binary32.maxVal := by
  rcases h with ⟨-, hfin, -⟩ | ⟨hinf, heq⟩
  · rw [negInf_not_finite] at hfin; cases hfin
  · have hp0 : p ≠ 0 := by
      intro hp
      rw [hp] at heq
      exact absurd heq (by decide)
    -- `p` is negative: a positive `p` rounds to a pattern without the sign bit
    have hpneg : p < 0 := by
      by_contra hc
      have hpos : 0 < p := lt_of_le_of_ne (not_lt.mp hc) (Ne.symm hp0)
      have e : Format.binary32.roundRat .rn false false p = Format.binary32.roundMag .rn false p := by
        unfold Format.roundRat
        rw [ite_eq_right hp0, ite_eq_right (not_lt.mpr hpos.le), ite_eq_right (not_lt.mpr hpos.le)]
        simp
      have hs := sign_of_lt (roundMag_lt hpos)
      rw [← e, heq] at hs
      have := FloatV.negInf_sign (f := Format.binary32)
      unfold FloatV.sign at this
      rw [this] at hs
      cases hs
    by_contra hc
    have hle : |p| ≤ Format.binary32.maxVal := by
      rw [abs_of_neg hpneg]; linarith
    obtain ⟨-, hfin, -⟩ := Format.roundRat_rn_err b32_reg false false hle
    have := (Format.isFinite_iff _).mp hfin
    rw [this.2] at hinf
    cases hinf

/-- **A fusable `−∞ − m`** (`tl.subc` of a masked or `−∞` lane), for a finite `m` with
`|m| ≤ 2^20`: `−∞`, or a finite value at most `−2^126`. -/
theorem addRel_negInf {fusion : Bool} {m r : F32} (hm : m.isFinite = true)
    (hm20 : |m.toRat| ≤ 2 ^ 20) (h : AddRel fusion FloatV.negInf (FloatV.neg m) r) :
    r = FloatV.negInf ∨ (r.isFinite = true ∧ r.toReal ≤ -2 ^ 126) := by
  rcases h with hne | ⟨-, hfu⟩
  · left
    have e : FloatV.add (FloatV.negInf : F32) (FloatV.neg m) = FloatV.sub FloatV.negInf m := by
      have hn : (FloatV.neg m).pat = Format.neg _ m.pat :=
        FloatV.pat_ofPat (Format.neg_lt _)
      unfold FloatV.sub FloatV.add
      rw [hn]; rfl
    rw [e, FloatV.sub_negInf_left b32_ieee hm] at hne
    exact hne.eq negInf_isNaN32
  · have hnm : (FloatV.neg m).isFinite = true := by
      have hn : (FloatV.neg m).pat = Format.neg _ m.pat :=
        FloatV.pat_ofPat (Format.neg_lt _)
      unfold FloatV.isFinite; rw [hn]
      unfold Format.neg
      rw [Format.isFinite_setSign]; exact hm
    have hnmv : (FloatV.neg m).toRat = -m.toRat := FloatV.toRat_neg m
    rcases hfu with ⟨p, q, hp, hq, -, z, hne⟩ | ⟨p, -, hyi, -⟩ | ⟨q, -, -, hr⟩
    · have hpl := roundsTo_negInf hp
      have hql := RoundsTo.abs_le b32_reg (by decide) hq hnm
      rw [hnmv, abs_neg, Format.binary32_u, Format.binary32_eta] at hql
      have hmx := maxVal_lt_two_pow
      have hmx2 : (2 : ℚ) ^ 127 ≤ Format.binary32.maxVal := by
        rw [Format.binary32_maxVal]; norm_num
      have hqb : |q| ≤ 2 ^ 21 := by
        have : (1 + (2 : ℚ) ^ (-24 : ℤ)) * |m.toRat| ≤ (1 + 2 ^ (-24 : ℤ)) * 2 ^ 20 :=
          mul_le_mul_of_nonneg_left hm20 (by positivity)
        have h2 : (1 + (2 : ℚ) ^ (-24 : ℤ)) * 2 ^ 20 + 2 ^ (-150 : ℤ) ≤ 2 ^ 21 := by norm_num
        linarith
      have hpq : p + q < -Format.binary32.maxVal + 2 ^ 21 := by
        have := (abs_le.mp hqb).2; linarith
      have hneg : p + q < 0 := by
        have : (2 : ℚ) ^ 21 < 2 ^ 127 := by norm_num
        linarith
      rcases roundRat_neg_cases hneg z with ⟨hfin, hlt⟩ | hinf
      · right
        have hof : (FloatV.ofPat (Format.binary32.roundRat .rn false z (p + q)) : F32).isFinite = true := by
          rw [FloatV.isFinite_ofPat hlt]; exact hfin
        have hreq := hne.eq_of_isFinite hof
        rw [hreq]
        refine ⟨hof, ?_⟩
        have herr := Format.roundRat_rn_err_of_finite b32_reg (by decide) z hfin
        have hv := FloatV.abs_toRat_le_maxVal b32_reg hof
        rw [FloatV.toRat_ofPat hlt] at hv
        rw [FloatV.toReal_eq, FloatV.toRat_ofPat hlt]
        set v := Format.binary32.toRat (Format.binary32.roundRat .rn false z (p + q)) with hvdef
        rw [Format.binary32_u, Format.binary32_eta] at herr
        have h1 := (abs_le.mp herr).2
        have h2 : |v| * (2 : ℚ) ^ (-24 : ℤ) ≤ Format.binary32.maxVal * 2 ^ (-24 : ℤ) :=
          mul_le_mul_of_nonneg_right hv (by positivity)
        have h3 : v ≤ -2 ^ 126 := by
          have h4 : Format.binary32.maxVal * (2 : ℚ) ^ (-24 : ℤ) ≤ 2 ^ 128 * 2 ^ (-24 : ℤ) :=
            mul_le_mul_of_nonneg_right hmx.le (by positivity)
          have h5 : -(2 : ℚ) ^ 127 + 2 ^ 21 + 2 ^ 128 * 2 ^ (-24 : ℤ) + 2 ^ (-150 : ℤ) ≤ -2 ^ 126 := by
            norm_num
          linarith
        exact_mod_cast h3
      · left
        have e : (FloatV.ofPat (Format.binary32.roundRat .rn false z (p + q)) : F32) = FloatV.negInf := by
          rw [hinf]; exact FloatV.ext_pat (FloatV.pat_ofPat (FloatV.pat_lt _))
        rw [e] at hne
        exact hne.eq negInf_isNaN32
    · rw [(FloatV.isFinite_iff.mp hnm).2] at hyi; cases hyi
    · left; exact hr

end Claims.SoftmaxPartials
