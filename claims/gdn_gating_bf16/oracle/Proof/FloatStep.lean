import Proof.Consts
import TVA.Proof
import Proof.Bridge

/-!
# Float-level stepping lemmas

Each `Safe` rule hands a continuation the result of one `tl.*` operation up to `NaNEq` (equal, or
both NaN).  These lemmas turn such a `NaNEq` fact into the shape the real-arithmetic chains of
`Proof.Softplus`, `Proof.GMain` and `Proof.GLow` want: the result is that
operation's exact rounding, so it carries the library's error bound, and an overflowing result is
exactly `±∞`.
-/

set_option maxHeartbeats 1000000

namespace Claims.GdnGating

open TVA

/-! ## NaN-or-equal, and finiteness -/

/-- Finiteness transfers across a `NaNEq` fact whose left side is finite. -/
theorem fin_of_naneq_fin {f : Format} {x y : FloatV f} (h : FloatV.NaNEq x y)
    (hx : x.isFinite = true) : y.isFinite = true :=
  (FloatV.NaNEq.exact_of_isFinite h hx).1

/-! ## Helper lemmas for the overflow steps -/

/-- Non-finiteness transfers backwards across a `NaNEq` fact. -/
private theorem isFinite_false_of_naneq {f : Format} {x y : FloatV f}
    (h : FloatV.NaNEq x y) (hy : y.isFinite = false) : x.isFinite = false := by
  rw [h.isFinite_eq]; exact hy

/-- A `NaNEq` partner of `-∞` is `-∞`. -/
private theorem eq_negInf_of_naneq {z r : F32} (hz : z = (FloatV.negInf : F32))
    (h : FloatV.NaNEq z r) : r = (FloatV.negInf : F32) := by
  subst hz; exact h.eq (FloatV.negInf_isNaN Format.binary32_ieee)

/-! ## `tl.add`, `tl.mul`

Every lemma below carries finiteness hypotheses on both operands: without them the statements
are false, since a non-finite operand can overflow or produce a NaN. -/

/-- A finite `x + y` (both operands finite) is within one rounding of `x + y`. -/
theorem add_exact_err_fin {x y r : F32} (hx : x.isFinite = true) (hy : y.isFinite = true)
    (hroom : |x.toRat + y.toRat| ≤ Format.binary32.maxVal)
    (h : FloatV.NaNEq (FloatV.add x y) r) :
    r.isFinite = true ∧
      |r.toReal - (x.toReal + y.toReal)| ≤
        |x.toReal + y.toReal| * 2 ^ (-24 : ℤ) + 2 ^ (-150 : ℤ) := by
  obtain ⟨h1, h2⟩ := h.add_err_real Format.binary32_regular hx hy
    (by rw [FloatV.toReal_eq, FloatV.toReal_eq, ← Rat.cast_add, ← Rat.cast_abs]; exact_mod_cast hroom)
  rw [Format.binary32_u_real, Format.binary32_eta_real] at h2
  exact ⟨h1, h2⟩

/-- A finite `x * y` (both operands finite) is within one rounding of `x * y`. -/
theorem mul_exact_err_fin {x y r : F32} (hx : x.isFinite = true) (hy : y.isFinite = true)
    (hroom : |x.toRat * y.toRat| ≤ Format.binary32.maxVal)
    (h : FloatV.NaNEq (FloatV.mul x y) r) :
    r.isFinite = true ∧
      |r.toReal - (x.toReal * y.toReal)| ≤
        |x.toReal * y.toReal| * 2 ^ (-24 : ℤ) + 2 ^ (-150 : ℤ) := by
  obtain ⟨h1, h2⟩ := h.mul_err_real Format.binary32_regular hx hy
    (by rw [FloatV.toReal_eq, FloatV.toReal_eq, ← Rat.cast_mul, ← Rat.cast_abs]; exact_mod_cast hroom)
  rw [Format.binary32_u_real, Format.binary32_eta_real] at h2
  exact ⟨h1, h2⟩

/-- An overflowing `add` of a negative sum, both operands finite, is `-∞`. -/
theorem add_negInf_fin {x y r : F32} (hx : x.isFinite = true) (hy : y.isFinite = true)
    (h : FloatV.NaNEq (FloatV.add x y) r) (hr : r.isFinite = false)
    (hneg : x.toReal + y.toReal < 0) : r = (FloatV.negInf : F32) := by
  have hq : x.toRat + y.toRat < 0 := by
    rw [FloatV.toReal_eq, FloatV.toReal_eq, ← Rat.cast_add] at hneg; exact_mod_cast hneg
  have hpat : FloatV.add x y = FloatV.ofPat (Format.binary32.roundRat RoundMode.rn false
      (Format.binary32.sign x.pat && Format.binary32.sign y.pat) (x.toRat + y.toRat)) := by
    unfold FloatV.add
    rw [Format.add_of_finite RoundMode.rn hx hy]; rfl
  rcases Format.roundRat_rn_neg_cases Format.binary32_regular Format.binary32_ieee _ hq with
    ⟨hfin, -⟩ | ⟨hinf, -⟩
  · have h0 := isFinite_false_of_naneq h hr
    rw [hpat, FloatV.isFinite_ofPat (Format.roundRat_rn_lt Format.binary32_regular (by decide) _ _),
      hfin] at h0
    exact Bool.noConfusion h0
  · exact eq_negInf_of_naneq (by rw [hpat, hinf]; rfl) h

/-- An overflowing `mul` of a negative product, both operands finite, is `-∞`. -/
theorem mul_negInf_fin {x y r : F32} (hx : x.isFinite = true) (hy : y.isFinite = true)
    (h : FloatV.NaNEq (FloatV.mul x y) r) (hr : r.isFinite = false)
    (hneg : x.toReal * y.toReal < 0) : r = (FloatV.negInf : F32) := by
  have hq : x.toRat * y.toRat < 0 := by
    rw [FloatV.toReal_eq, FloatV.toReal_eq, ← Rat.cast_mul] at hneg; exact_mod_cast hneg
  have hpat : FloatV.mul x y = FloatV.ofPat (Format.binary32.roundRat RoundMode.rn false
      (Format.binary32.sign x.pat != Format.binary32.sign y.pat) (x.toRat * y.toRat)) := by
    unfold FloatV.mul
    rw [Format.mul_of_finite RoundMode.rn hx hy]; rfl
  rcases Format.roundRat_rn_neg_cases Format.binary32_regular Format.binary32_ieee _ hq with
    ⟨hfin, -⟩ | ⟨hinf, -⟩
  · have h0 := isFinite_false_of_naneq h hr
    rw [hpat, FloatV.isFinite_ofPat (Format.roundRat_rn_lt Format.binary32_regular (by decide) _ _),
      hfin] at h0
    exact Bool.noConfusion h0
  · exact eq_negInf_of_naneq (by rw [hpat, hinf]; rfl) h

/-- An overflowing `mul` of two finite numbers has an exact product past the edge of the format. -/
theorem mul_big_fin {x y : F32} (hx : x.isFinite = true) (hy : y.isFinite = true)
    (hr : (FloatV.mul x y).isFinite = false) :
    ((1 : ℝ) - 2 ^ (-22 : ℤ)) * (Format.binary32.maxVal : ℝ) ≤ |x.toReal * y.toReal| := by
  have hpat : FloatV.mul x y = FloatV.ofPat (Format.binary32.roundRat RoundMode.rn false
      (Format.binary32.sign x.pat != Format.binary32.sign y.pat)
      (Format.binary32.toRat x.pat * Format.binary32.toRat y.pat)) := by
    unfold FloatV.mul
    rw [Format.mul_of_finite RoundMode.rn hx hy]
  have hq : ((1 : ℚ) - 2 ^ (-22 : ℤ)) * Format.binary32.maxVal ≤
      |Format.binary32.toRat x.pat * Format.binary32.toRat y.pat| := by
    by_contra hcon
    rw [not_le] at hcon
    have hmax : |Format.binary32.toRat x.pat * Format.binary32.toRat y.pat| ≤
        Format.binary32.maxVal := by
      have hlt : ((1 : ℚ) - 2 ^ (-22 : ℤ)) * Format.binary32.maxVal <
          Format.binary32.maxVal := by
        have h1 : (0 : ℚ) < 2 ^ (-22 : ℤ) := by norm_num
        have h2 : (0 : ℚ) < Format.binary32.maxVal := Format.maxVal_pos Format.binary32_regular
        nlinarith
      exact (hcon.trans hlt).le
    have hfin := (FloatV.ofPat_roundRat_err (f := Format.binary32) Format.binary32_regular
      false (Format.binary32.sign x.pat != Format.binary32.sign y.pat) hmax).1
    rw [← hpat] at hfin
    rw [hfin] at hr
    exact Bool.noConfusion hr
  have hreal : ((1 : ℝ) - 2 ^ (-22 : ℤ)) * (Format.binary32.maxVal : ℝ) ≤
      |(Format.binary32.toRat x.pat : ℝ) * (Format.binary32.toRat y.pat : ℝ)| := by
    have h1 : ((((1 : ℚ) - 2 ^ (-22 : ℤ)) * Format.binary32.maxVal : ℚ) : ℝ) ≤
        ((|Format.binary32.toRat x.pat * Format.binary32.toRat y.pat| : ℚ) : ℝ) := by
      exact_mod_cast hq
    calc ((1 : ℝ) - 2 ^ (-22 : ℤ)) * (Format.binary32.maxVal : ℝ)
        = (((1 : ℚ) - 2 ^ (-22 : ℤ)) * Format.binary32.maxVal : ℚ) := by push_cast; ring
      _ ≤ ((|Format.binary32.toRat x.pat * Format.binary32.toRat y.pat| : ℚ) : ℝ) := h1
      _ = |(Format.binary32.toRat x.pat : ℝ) * (Format.binary32.toRat y.pat : ℝ)| := by
          rw [Rat.cast_abs, Rat.cast_mul]
  have hxr : x.toReal = (Format.binary32.toRat x.pat : ℝ) := by
    simp only [FloatV.toReal, FloatV.toRat]
  have hyr : y.toReal = (Format.binary32.toRat y.pat : ℝ) := by
    simp only [FloatV.toReal, FloatV.toRat]
  rw [hxr, hyr]
  exact hreal

/-! ## `tl.cvt` -/

/-- A widening conversion of a finite `bfloat16` is exact. -/
theorem cvt_up {x : BF16} (hx : x.isFinite = true) :
    (FloatV.cvt (g := Format.binary32) x).isFinite = true ∧
      (FloatV.cvt (g := Format.binary32) x).toReal = x.toReal :=
  ⟨(FloatV.cvt_bf16_f32_exact hx).1, (FloatV.cvt_bf16_f32_exact hx).2.2⟩

/-- A narrowing conversion to `bfloat16` is within one `bfloat16` rounding. -/
theorem cvt_down {q : F32} {b : BF16} (hq : q.isFinite = true)
    (hmax : |q.toRat| ≤ Format.bfloat16.maxVal)
    (h : FloatV.NaNEq (FloatV.cvtWith RoundMode.rn (g := Format.bfloat16) q) b) :
    b.isFinite = true ∧
      |b.toReal - q.toReal| ≤ |q.toReal| * 2 ^ (-8 : ℤ) + 2 ^ (-134 : ℤ) := by
  obtain ⟨h1, h2⟩ := h.cvt_err_real Format.bfloat16_regular hq
    (by rw [FloatV.toReal_eq, ← Rat.cast_abs]; exact_mod_cast hmax)
  rw [Format.bfloat16_u_real, Format.bfloat16_eta_real] at h2
  exact ⟨h1, h2⟩

/-! ## `tl.neg` -/

/-- Negation is exact. -/
theorem neg_exact {x r : F32} (hx : x.isFinite = true)
    (h : FloatV.NaNEq (FloatV.neg x) r) : r.isFinite = true ∧ r.toReal = -x.toReal :=
  h.neg_exact hx

/-! ## The platform's approximate operations -/

/-- `tl.exp` on a finite input with room. -/
theorem exp_apply {P : Platform} (hacc : Device.ExpF32 P) {x r : F32}
    (hm : P.math .exp .binary32 x r) (hx : x.isFinite = true) (hroom : ExpRoomP x.toReal) :
    r.isFinite = true ∧
      |r.toReal - Real.exp x.toReal| ≤
        (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * |x.toReal|) * Real.exp x.toReal + 2 ^ (-140 : ℤ) :=
  hacc.apply hm hx le_rfl hroom

/-- `tl.log` on a finite positive input (`Device.LogF32.apply`: no room hypothesis needed). -/
theorem log_apply {P : Platform} (hacc : Device.LogF32 P) {x r : F32}
    (hm : P.math .log .binary32 x r) (hx : x.isFinite = true) (hpos : 0 < x.toReal) :
    r.isFinite = true ∧
      |r.toReal - Real.log x.toReal| ≤ 2 ^ (-22 : ℤ) * |Real.log x.toReal| + 2 ^ (-149 : ℤ) :=
  hacc.apply hm hx hpos

/-- `tl.div` with the full-range rule. -/
theorem div_apply {P : Platform} (hfull : Device.DivFull P) {x y r : F32}
    (hm : P.div .binary32 x y r) (hx : x.isFinite = true) (hy : y.isFinite = true)
    (hy0 : y.toReal ≠ 0) (hq : |x.toReal / y.toReal| ≤ (2 : ℝ) ^ (126 : ℤ)) :
    r.isFinite = true ∧
      |r.toReal - x.toReal / y.toReal| ≤
        2 ^ (-22 : ℤ) * |x.toReal / y.toReal| + 2 ^ (-148 : ℤ) :=
  hfull.apply hm hx hy hy0 hq

end Claims.GdnGating
