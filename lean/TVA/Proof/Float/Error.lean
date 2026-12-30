import TVA.Proof.Float.Value

/-!
# Rounding errors of the float operations

The error bounds a kernel proof uses for each IEEE operation on `FloatV`. With `u = 2^-(m+1)`
and `η = 2^(emin-m-1)` of the format (`Format.u`, `Format.eta`; their values per format are in
`TVA.Proof.Float.Constants`), every operation on finite operands whose exact result `q` is in
range (`|q| ≤ maxVal`) gives a **finite** result within `|q|·u + η` of `q`: a relative error `u`
plus an absolute error `η`, which matters only for results in the subnormal range.

* `add_err`, `sub_err`, `mul_err`, `fma_err`, `divRn_err` (`FloatV.add`, …: what `tl.add`,
  `tl.sub`, `tl.mul`, `tl.fma`, `tl.div_rn` return up to NaN payload), `cvt_err` (a conversion
  to nearest), `ofRat_err` (the nearest float to a rational); `ofPat_roundRat_err` for a rounding
  written out, `ofPat_roundRat_err_normal` (`|q|·u` for `|q| ≥ 2^emin`).
* `sqrtRn_err` (`tl.sqrt_rn`): of a finite `x ≥ 0`, finite, nonnegative, within `√x·u + η`.
* `cvtWith_rz_err`: toward zero, within `2·(|q|·u + η)` and not larger in magnitude.
* The saturating conversion (`cvtSat`, into fp8): `cvtSat_of_le` (in range it is `cvtWith`),
  `cvtSat_of_gt`, `cvtSat_of_isInf` (beyond the range, `±maxVal`), `cvtSat_rn_err` (one
  rounding of the clamped value).
* `toRat_cvt_of_wider`: a conversion into a wider format keeps the value.
* `add_err_real`, …, `cvtWith_rz_err_real`: the same bounds on `toReal`, with the range
  hypothesis in `ℝ`, for proofs that reason in real numbers.

The `tl.*` operation returns the IEEE result up to NaN payload; `FloatV.NaNEq.eq` (with the
finiteness these lemmas give) turns that into equality. The `NaNEq.*` forms do both steps at once,
from the hypothesis the `Safe` rule gives (`h : NaNEq (FloatV.mul x y) r`, used as
`h.mul_err_real …`):

* `NaNEq.add_err_real`, `sub_err_real`, `mul_err_real`, `fma_err_real`, `divRn_err_real`,
  `sqrtRn_err_real`, `cvt_err_real` (any format); `NaNEq.widen_exact` (into a wider format),
  `NaNEq.neg_exact`;
* the same on `float32` with the constants written in and room `2^127`: `NaNEq.add_err_f32`,
  `sub_err_f32`, `mul_err_f32`, `fma_err_f32` (`2^-24·|q| + 2^-150`), `NaNEq.cvt_err_f32_bf16`
  (`2^-8·|x| + 2^-134`), `cvt_err_f32_f16`, `NaNEq.widen_bf16_f32`, `widen_f16_f32` (exact).

Also: `ofRat_intCast_exact`, `cvt_intCast_exact` (an integer of magnitude at most `2^(m+1)` is
exact); `hostF32_eq_cvt`, `hostF32_err_real` (the host's `float32` of a double); and
`cvt_err_real_slack`, `add_err_real_slack`, `sub_err_real_slack`, `mul_err_real_slack` (an exact
result up to `maxVal·(1 + u/2)`, half an ulp above the range, still rounds once to a finite
value).
-/
namespace TVA

namespace FloatV

variable {f : Format}

/-! ## One rounding -/

/-- **One rounding to nearest** of a value in range: finite, within `|q|·u + η`. -/
theorem ofPat_roundRat_err (hf : f.Regular) (sat zs : Bool) {q : ℚ} (hq : |q| ≤ f.maxVal) :
    (ofPat (f.roundRat .rn sat zs q) : FloatV f).isFinite = true ∧
      |(ofPat (f.roundRat .rn sat zs q) : FloatV f).toRat - q| ≤ |q| * f.u + f.eta := by
  obtain ⟨hlt, hfin, herr⟩ := Format.roundRat_rn_err hf sat zs hq
  rw [isFinite_ofPat hlt, toRat_ofPat hlt]
  exact ⟨hfin, herr⟩

/-- **One rounding to nearest in the normal range**: within `|q|·u`. -/
theorem ofPat_roundRat_err_normal (hf : f.Regular) (sat zs : Bool) {q : ℚ}
    (hlo : (2 : ℚ) ^ f.emin ≤ |q|) (hq : |q| ≤ f.maxVal) :
    (ofPat (f.roundRat .rn sat zs q) : FloatV f).isFinite = true ∧
      |(ofPat (f.roundRat .rn sat zs q) : FloatV f).toRat - q| ≤ |q| * f.u := by
  obtain ⟨hlt, hfin, -⟩ := Format.roundRat_rn_err hf sat zs hq
  rw [isFinite_ofPat hlt, toRat_ofPat hlt]
  exact ⟨hfin, Format.roundRat_rn_err_normal hf sat zs hlo hq⟩

/-- The nearest float to an exact rational (`FloatV.ofRat`): finite, within `|q|·u + η`. (The
constant Triton builds for a Python number is `FloatV.litF32`, `litF16`, `litBF16` or `litF8`.) -/
theorem ofRat_err (hf : f.Regular) {q : ℚ} (hq : |q| ≤ f.maxVal) :
    (ofRat q : FloatV f).isFinite = true ∧ |(ofRat q : FloatV f).toRat - q| ≤ |q| * f.u + f.eta :=
  ofPat_roundRat_err hf false false hq

/-! ## The IEEE operations -/

/-- **`x + y`**, finite operands, exact sum in range: finite, within `|x + y|·u + η`. -/
theorem add_err (hf : f.Regular) {x y : FloatV f} (hx : x.isFinite = true) (hy : y.isFinite = true)
    (hmax : |x.toRat + y.toRat| ≤ f.maxVal) :
    (add x y).isFinite = true ∧
      |(add x y).toRat - (x.toRat + y.toRat)| ≤ |x.toRat + y.toRat| * f.u + f.eta := by
  unfold add; rw [Format.add_of_finite .rn hx hy]
  exact ofPat_roundRat_err hf _ _ hmax

/-- **`x - y`**: finite, within `|x − y|·u + η`. -/
theorem sub_err (hf : f.Regular) {x y : FloatV f} (hx : x.isFinite = true) (hy : y.isFinite = true)
    (hmax : |x.toRat - y.toRat| ≤ f.maxVal) :
    (sub x y).isFinite = true ∧
      |(sub x y).toRat - (x.toRat - y.toRat)| ≤ |x.toRat - y.toRat| * f.u + f.eta := by
  unfold sub; rw [Format.sub_of_finite .rn hx hy]
  exact ofPat_roundRat_err hf _ _ hmax

/-- **`x * y`**: finite, within `|x·y|·u + η`. -/
theorem mul_err (hf : f.Regular) {x y : FloatV f} (hx : x.isFinite = true) (hy : y.isFinite = true)
    (hmax : |x.toRat * y.toRat| ≤ f.maxVal) :
    (mul x y).isFinite = true ∧
      |(mul x y).toRat - x.toRat * y.toRat| ≤ |x.toRat * y.toRat| * f.u + f.eta := by
  unfold mul; rw [Format.mul_of_finite .rn hx hy]
  exact ofPat_roundRat_err hf _ _ hmax

/-- **`tl.fma(x, y, z)`**: finite, within `|x·y + z|·u + η`. -/
theorem fma_err (hf : f.Regular) {x y z : FloatV f} (hx : x.isFinite = true) (hy : y.isFinite = true)
    (hz : z.isFinite = true) (hmax : |x.toRat * y.toRat + z.toRat| ≤ f.maxVal) :
    (fma x y z).isFinite = true ∧
      |(fma x y z).toRat - (x.toRat * y.toRat + z.toRat)| ≤ |x.toRat * y.toRat + z.toRat| * f.u + f.eta := by
  unfold fma; rw [Format.fma_of_finite .rn hx hy hz]
  exact ofPat_roundRat_err hf _ _ hmax

/-- **`tl.div_rn(x, y)`**, `y ≠ 0`: finite, within `|x/y|·u + η`. -/
theorem divRn_err (hf : f.Regular) {x y : FloatV f} (hx : x.isFinite = true) (hy : y.isFinite = true)
    (hz : f.isZero y.pat = false) (hmax : |x.toRat / y.toRat| ≤ f.maxVal) :
    (divRn x y).isFinite = true ∧
      |(divRn x y).toRat - x.toRat / y.toRat| ≤ |x.toRat / y.toRat| * f.u + f.eta := by
  unfold divRn; rw [Format.div_of_finite .rn hx hy hz]
  exact ofPat_roundRat_err hf _ _ hmax

/-- **A conversion to nearest** of a finite value in `g`'s range: finite, within
`|x|·u + η` of `g`. -/
theorem cvt_err {g : Format} (hg : g.Regular) {x : FloatV f} (hx : x.isFinite = true)
    (hmax : |x.toRat| ≤ g.maxVal) :
    (cvt x : FloatV g).isFinite = true ∧ |(cvt x : FloatV g).toRat - x.toRat| ≤ |x.toRat| * g.u + g.eta := by
  unfold cvt; rw [Format.cvt_of_finite g .rn false hx]
  exact ofPat_roundRat_err hg _ _ hmax

/-- **`tl.sqrt_rn`** (`FloatV.sqrtRn`) of a finite `x ≥ 0` (or `−0`): finite, nonnegative, within
`√x·u + η` of `√x`. -/
theorem sqrtRn_err (hf : f.Regular) {x : FloatV f} (hx : x.isFinite = true) (h0 : 0 ≤ x.toRat) :
    (sqrtRn x).isFinite = true ∧ 0 ≤ (sqrtRn x).toRat ∧
      |(sqrtRn x).toReal - Real.sqrt x.toReal| ≤ Real.sqrt x.toReal * f.u + f.eta := by
  obtain ⟨hlt, hfin, hnn, herr⟩ := Format.sqrt_rn_err hf hx h0
  unfold sqrtRn toReal
  rw [isFinite_ofPat hlt, toRat_ofPat hlt]
  exact ⟨hfin, hnn, herr⟩

/-- **A conversion toward zero** (`fp_downcast_rounding="rtz"`) of a finite value in `g`'s range:
finite, within `2·(|x|·u + η)` of `g`, and not larger in magnitude. -/
theorem cvtWith_rz_err {g : Format} (hg : g.Regular) {x : FloatV f} (hx : x.isFinite = true)
    (hmax : |x.toRat| ≤ g.maxVal) :
    (cvtWith .rz x : FloatV g).isFinite = true ∧
      |(cvtWith .rz x : FloatV g).toRat - x.toRat| ≤ 2 * (|x.toRat| * g.u + g.eta) ∧
      |(cvtWith .rz x : FloatV g).toRat| ≤ |x.toRat| := by
  unfold cvtWith; rw [Format.cvt_of_finite g .rz false hx]
  obtain ⟨hlt, hfin, herr, habs⟩ := Format.roundRat_rz_err hg false (f.sign x.pat) (q := f.toRat x.pat) hmax
  rw [isFinite_ofPat hlt, toRat_ofPat hlt]
  exact ⟨hfin, herr, habs⟩

/-- **Saturation changes nothing within range**: for a finite `x` with `|x| ≤ maxVal` of `g`,
`cvtSat rnd x = cvtWith rnd x`. -/
theorem cvtSat_of_le {g : Format} (hg : g.Regular) (rnd : RoundMode) {x : FloatV f}
    (hx : x.isFinite = true) (hmax : |x.toRat| ≤ g.maxVal) :
    (cvtSat rnd x : FloatV g) = cvtWith rnd x := by
  unfold cvtSat cvtWith
  rw [Format.cvt_of_finite g rnd true hx, Format.cvt_of_finite g rnd false hx]
  congr 1
  by_cases h0 : f.toRat x.pat = 0
  · rw [h0, Format.roundRat_zero, Format.roundRat_zero]
  · have ha : 0 < |f.toRat x.pat| := abs_pos.mpr h0
    rw [Format.roundRat_of_ne h0, Format.roundRat_of_ne h0, Format.roundMag_of_le hg rnd true ha hmax,
      Format.roundMag_of_le hg rnd false ha hmax]

/-- **Saturation beyond the range**: for a finite `x` with `|x| > maxVal` of `g`, `cvtSat rnd x`
is finite with value `maxVal` of `x`'s sign (either mode). -/
theorem cvtSat_of_gt {g : Format} (hg : g.Regular) (rnd : RoundMode) {x : FloatV f}
    (hx : x.isFinite = true) (hmax : g.maxVal < |x.toRat|) :
    (cvtSat rnd x : FloatV g).isFinite = true ∧
      (cvtSat rnd x : FloatV g).toRat = if x.toRat < 0 then -g.maxVal else g.maxVal := by
  unfold cvtSat
  rw [Format.cvt_of_finite g rnd true hx]
  have h0 : f.toRat x.pat ≠ 0 := by
    intro h
    have : |x.toRat| = 0 := by unfold toRat; rw [h, abs_zero]
    linarith [Format.maxVal_pos hg]
  have hlt := Format.maxMag_lt hg
  have hpat : g.roundRat rnd true (f.sign x.pat) (f.toRat x.pat) =
      g.setSign (decide (f.toRat x.pat < 0)) g.maxMag := by
    have hmax' : g.maxVal < |f.toRat x.pat| := hmax
    rw [Format.roundRat_of_ne h0, Format.roundMag_sat_of_gt hg rnd hmax', Format.setSign_of_lt hlt]
    by_cases h : f.toRat x.pat < 0 <;> simp [h]
  have hw := Format.setSign_lt (f := g) (decide (f.toRat x.pat < 0)) g.maxMag
  rw [hpat, isFinite_ofPat hw, toRat_ofPat hw, Format.isFinite_setSign, Format.toRat_setSign,
    Format.mag_of_lt hlt, Format.magVal_maxMag hg]
  refine ⟨Format.isFinite_of_mag_le hg (by rw [Format.mag_of_lt hlt]), ?_⟩
  by_cases h : f.toRat x.pat < 0 <;> simp [h, toRat]

/-- **Saturation of an infinity**: `cvtSat rnd (±∞)` is `±maxVal` of `g`. -/
theorem cvtSat_of_isInf {g : Format} (hg : g.Regular) (rnd : RoundMode) {x : FloatV f}
    (hx : x.isInf = true) :
    (cvtSat rnd x : FloatV g).isFinite = true ∧
      (cvtSat rnd x : FloatV g).toRat = if x.sign then -g.maxVal else g.maxVal := by
  have hn := isNaN_of_isInf hx
  unfold isNaN at hn
  unfold isInf at hx
  unfold cvtSat Format.cvt
  rw [ite_eq_right (by rw [hn]; decide), ite_eq_left hx, ite_eq_left rfl]
  have hlt := Format.maxMag_lt hg
  have hw := Format.setSign_lt (f := g) (f.sign x.pat) g.maxMag
  rw [isFinite_ofPat hw, toRat_ofPat hw, Format.isFinite_setSign, Format.toRat_setSign,
    Format.mag_of_lt hlt, Format.magVal_maxMag hg]
  exact ⟨Format.isFinite_of_mag_le hg (by rw [Format.mag_of_lt hlt]), rfl⟩

/-- **The saturating conversion to nearest is one rounding of the clamped value.** For a finite
`x`, `cvtSat .rn x` is finite and within `|c|·u + η` of `c = max (−maxVal) (min x maxVal)`:
`x` rounded within range (`cvt_err`), and exactly `±maxVal` beyond it (`cvtSat_of_gt`). -/
theorem cvtSat_rn_err {g : Format} (hg : g.Regular) {x : FloatV f} (hx : x.isFinite = true) :
    (cvtSat .rn x : FloatV g).isFinite = true ∧
      |(cvtSat .rn x : FloatV g).toRat - Max.max (-g.maxVal) (Min.min x.toRat g.maxVal)| ≤
        |Max.max (-g.maxVal) (Min.min x.toRat g.maxVal)| * g.u + g.eta := by
  have hpos := Format.maxVal_pos hg
  by_cases hm : |x.toRat| ≤ g.maxVal
  · have hc : Max.max (-g.maxVal) (Min.min x.toRat g.maxVal) = x.toRat := by
      rw [abs_le] at hm
      rw [min_eq_left hm.2, max_eq_right hm.1]
    rw [hc, cvtSat_of_le hg .rn hx hm, cvtWith_rn]
    exact cvt_err hg hx hm
  · obtain ⟨hfin, hval⟩ := cvtSat_of_gt hg .rn hx (not_le.mp hm)
    refine ⟨hfin, ?_⟩
    have hc : Max.max (-g.maxVal) (Min.min x.toRat g.maxVal) = if x.toRat < 0 then -g.maxVal else g.maxVal := by
      rcases lt_or_ge x.toRat 0 with h | h
      · rw [abs_of_neg h] at hm
        rw [ite_eq_left h, min_eq_left (by linarith), max_eq_left (by linarith)]
      · rw [abs_of_nonneg h] at hm
        rw [ite_eq_right (not_lt.mpr h), min_eq_right (by linarith), max_eq_right (by linarith)]
    rw [hc, hval, sub_self, abs_zero]
    exact add_nonneg (mul_nonneg (abs_nonneg _) Format.u_nonneg) Format.eta_nonneg

/-- **A conversion into a wider format is exact** (both rounding modes). -/
theorem toRat_cvt_of_wider {g : Format} (hf : f.Regular) (hg : g.Regular) (hw : Format.Wider f g)
    (rnd : RoundMode) {x : FloatV f} (hx : x.isFinite = true) :
    (cvtWith rnd x : FloatV g).isFinite = true ∧ (cvtWith rnd x : FloatV g).toRat = x.toRat := by
  unfold cvtWith
  have hlt : Format.cvt f g rnd false x.pat < 2 ^ g.width := by
    rw [Format.cvt_of_finite g rnd false hx]
    by_cases h0 : f.toRat x.pat = 0
    · rw [h0, Format.roundRat_zero]; exact Format.setSign_lt _ _
    · exact (Format.roundRat_spec hg rnd false _ h0
        ((Format.abs_toRat_le_maxVal hf hx).trans hw.2.2)).1
  rw [isFinite_ofPat hlt, toRat_ofPat hlt]
  exact Format.cvt_of_wider hf hg hw rnd false hx

/-! ## On real values -/

/-- A cast inequality of rationals in `ℝ` holds in `ℚ`. -/
private theorem le_of_real {a b : ℚ} (h : (a : ℝ) ≤ (b : ℝ)) : a ≤ b := by exact_mod_cast h

/-- **`x + y` on `toReal`**: finite operands, exact sum in range: finite, within
`|x + y|·u + η`. -/
theorem add_err_real (hf : f.Regular) {x y : FloatV f} (hx : x.isFinite = true)
    (hy : y.isFinite = true) (hmax : |x.toReal + y.toReal| ≤ (f.maxVal : ℝ)) :
    (add x y).isFinite = true ∧
      |(add x y).toReal - (x.toReal + y.toReal)| ≤ |x.toReal + y.toReal| * (f.u : ℝ) + (f.eta : ℝ) := by
  unfold toReal at *
  obtain ⟨h1, h2⟩ := add_err hf hx hy (le_of_real (by push_cast; exact hmax))
  exact ⟨h1, by exact_mod_cast h2⟩

/-- **`x - y` on `toReal`**: finite, within `|x − y|·u + η`. -/
theorem sub_err_real (hf : f.Regular) {x y : FloatV f} (hx : x.isFinite = true)
    (hy : y.isFinite = true) (hmax : |x.toReal - y.toReal| ≤ (f.maxVal : ℝ)) :
    (sub x y).isFinite = true ∧
      |(sub x y).toReal - (x.toReal - y.toReal)| ≤ |x.toReal - y.toReal| * (f.u : ℝ) + (f.eta : ℝ) := by
  unfold toReal at *
  obtain ⟨h1, h2⟩ := sub_err hf hx hy (le_of_real (by push_cast; exact hmax))
  exact ⟨h1, by exact_mod_cast h2⟩

/-- **`x * y` on `toReal`**: finite, within `|x·y|·u + η`. -/
theorem mul_err_real (hf : f.Regular) {x y : FloatV f} (hx : x.isFinite = true)
    (hy : y.isFinite = true) (hmax : |x.toReal * y.toReal| ≤ (f.maxVal : ℝ)) :
    (mul x y).isFinite = true ∧
      |(mul x y).toReal - x.toReal * y.toReal| ≤ |x.toReal * y.toReal| * (f.u : ℝ) + (f.eta : ℝ) := by
  unfold toReal at *
  obtain ⟨h1, h2⟩ := mul_err hf hx hy (le_of_real (by push_cast; exact hmax))
  exact ⟨h1, by exact_mod_cast h2⟩

/-- **`tl.fma(x, y, z)` on `toReal`**: finite, within `|x·y + z|·u + η`. -/
theorem fma_err_real (hf : f.Regular) {x y z : FloatV f} (hx : x.isFinite = true)
    (hy : y.isFinite = true) (hz : z.isFinite = true)
    (hmax : |x.toReal * y.toReal + z.toReal| ≤ (f.maxVal : ℝ)) :
    (fma x y z).isFinite = true ∧
      |(fma x y z).toReal - (x.toReal * y.toReal + z.toReal)| ≤
        |x.toReal * y.toReal + z.toReal| * (f.u : ℝ) + (f.eta : ℝ) := by
  unfold toReal at *
  obtain ⟨h1, h2⟩ := fma_err hf hx hy hz (le_of_real (by push_cast; exact hmax))
  exact ⟨h1, by exact_mod_cast h2⟩

/-- **`tl.div_rn(x, y)` on `toReal`**, `y` not a zero: finite, within `|x/y|·u + η`. -/
theorem divRn_err_real (hf : f.Regular) {x y : FloatV f} (hx : x.isFinite = true)
    (hy : y.isFinite = true) (hz : f.isZero y.pat = false)
    (hmax : |x.toReal / y.toReal| ≤ (f.maxVal : ℝ)) :
    (divRn x y).isFinite = true ∧
      |(divRn x y).toReal - x.toReal / y.toReal| ≤ |x.toReal / y.toReal| * (f.u : ℝ) + (f.eta : ℝ) := by
  unfold toReal at *
  obtain ⟨h1, h2⟩ := divRn_err hf hx hy hz (le_of_real (by push_cast; exact hmax))
  exact ⟨h1, by exact_mod_cast h2⟩

/-- **A conversion to nearest on `toReal`** of a finite value in `g`'s range: finite, within
`|x|·u + η` of `g`. -/
theorem cvt_err_real {g : Format} (hg : g.Regular) {x : FloatV f} (hx : x.isFinite = true)
    (hmax : |x.toReal| ≤ (g.maxVal : ℝ)) :
    (cvt x : FloatV g).isFinite = true ∧
      |(cvt x : FloatV g).toReal - x.toReal| ≤ |x.toReal| * (g.u : ℝ) + (g.eta : ℝ) := by
  unfold toReal at *
  obtain ⟨h1, h2⟩ := cvt_err hg hx (le_of_real (by push_cast; exact hmax))
  exact ⟨h1, by exact_mod_cast h2⟩

/-- **A conversion toward zero on `toReal`** (`fp_downcast_rounding="rtz"`) of a finite value in
`g`'s range: finite, within `2·(|x|·u + η)` of `g`, and not larger in magnitude. -/
theorem cvtWith_rz_err_real {g : Format} (hg : g.Regular) {x : FloatV f} (hx : x.isFinite = true)
    (hmax : |x.toReal| ≤ (g.maxVal : ℝ)) :
    (cvtWith .rz x : FloatV g).isFinite = true ∧
      |(cvtWith .rz x : FloatV g).toReal - x.toReal| ≤ 2 * (|x.toReal| * (g.u : ℝ) + (g.eta : ℝ)) ∧
      |(cvtWith .rz x : FloatV g).toReal| ≤ |x.toReal| := by
  unfold toReal at *
  obtain ⟨h1, h2, h3⟩ := cvtWith_rz_err hg hx (le_of_real (by push_cast; exact hmax))
  exact ⟨h1, by exact_mod_cast h2, by exact_mod_cast h3⟩

/-! ## Exact integers, host constants, rounding just above the range -/

/-- **An integer of magnitude at most `2^(m+1)` is exact** in format `f` (within its range): the
nearest float to it is finite with its value. -/
theorem ofRat_intCast_exact (hf : f.Regular) {z : ℤ} (hz : |z| ≤ 2 ^ (f.m + 1))
    (hmax : |(z : ℚ)| ≤ f.maxVal) :
    (ofRat (z : ℚ) : FloatV f).isFinite = true ∧ (ofRat (z : ℚ) : FloatV f).toRat = z ∧
      (ofRat (z : ℚ) : FloatV f).toReal = z := by
  obtain ⟨h1, h2, h3⟩ := Format.roundRat_intCast hf .rn false false hz hmax
  unfold ofRat
  rw [isFinite_ofPat h1, toReal_eq, toRat_ofPat h1, h3]
  exact ⟨h2, rfl, by push_cast; rfl⟩

/-- **A conversion of an integer value is exact** when the integer fits `g` (at most `2^(m+1)`
and `maxVal`): finite, the same value. -/
theorem cvt_intCast_exact {g : Format} (hg : g.Regular) {x : FloatV f} (hx : x.isFinite = true)
    {z : ℤ} (hxz : x.toRat = z) (hz : |z| ≤ 2 ^ (g.m + 1)) (hmax : |(z : ℚ)| ≤ g.maxVal) :
    (cvt x : FloatV g).isFinite = true ∧ (cvt x : FloatV g).toRat = z ∧
      (cvt x : FloatV g).toReal = z := by
  obtain ⟨h1, h2, h3⟩ := Format.roundRat_intCast hg .rn false (f.sign x.pat) hz hmax
  have hx' : f.toRat x.pat = z := hxz
  unfold cvt
  rw [Format.cvt_of_finite g .rn false hx, hx', isFinite_ofPat h1, toReal_eq, toRat_ofPat h1, h3]
  exact ⟨h2, rfl, by push_cast; rfl⟩

/-- **The host's `float32` of a double that is not NaN** (`hostF32`, the constant of a Python
float argument) is its conversion `cvt`. -/
theorem hostF32_eq_cvt {c : F64} (h : c.isNaN = false) : hostF32 c = (cvt c : F32) := by
  unfold hostF32; rw [ite_eq_right (by rw [h]; decide)]

/-- **The host's `float32` of a finite double** with room (`|c| ≤ 2^127`): finite, within
`2^-24·|c| + 2^-150` (one rounding). Use it for `eps` and scale arguments. -/
theorem hostF32_err_real {c : F64} (hc : c.isFinite = true)
    (hmax : |c.toReal| ≤ (2 : ℝ) ^ (127 : ℤ)) :
    (hostF32 c).isFinite = true ∧
      |(hostF32 c).toReal - c.toReal| ≤ (2 : ℝ) ^ (-24 : ℤ) * |c.toReal| + (2 : ℝ) ^ (-150 : ℤ) := by
  rw [hostF32_eq_cvt (isFinite_iff.mp hc).1]
  obtain ⟨h1, h2⟩ := cvt_err_real (g := Format.binary32) Format.binary32_regular hc
    (hmax.trans Format.binary32_maxVal_ge)
  rw [Format.binary32_u_real, Format.binary32_eta_real] at h2
  exact ⟨h1, by linarith⟩

/-- **A conversion to nearest just above `g`'s range** (`|x| ≤ maxVal·(1 + u/2)`, half an ulp
above `maxVal`) is finite and within one rounding, `|x|·u + η`. -/
theorem cvt_err_real_slack {g : Format} (hg : g.Regular) {x : FloatV f} (hx : x.isFinite = true)
    (hmax : |x.toReal| ≤ (g.maxVal : ℝ) * (1 + (g.u : ℝ) / 2)) :
    (cvt x : FloatV g).isFinite = true ∧
      |(cvt x : FloatV g).toReal - x.toReal| ≤ |x.toReal| * (g.u : ℝ) + (g.eta : ℝ) := by
  have hq : |f.toRat x.pat| ≤ g.maxVal * (1 + g.u / 2) := by
    unfold toReal at hmax; exact_mod_cast hmax
  obtain ⟨hlt, hfin, herr⟩ := Format.roundRat_rn_err_slack hg false (f.sign x.pat) hq
  unfold cvt toReal
  rw [Format.cvt_of_finite g .rn false hx, isFinite_ofPat hlt, toRat_ofPat hlt]
  exact ⟨hfin, by exact_mod_cast herr⟩

/-- **`x + y` with an exact sum just above the range** (`|x + y| ≤ maxVal·(1 + u/2)`): finite,
within `|x + y|·u + η`. -/
theorem add_err_real_slack (hf : f.Regular) {x y : FloatV f} (hx : x.isFinite = true)
    (hy : y.isFinite = true) (hmax : |x.toReal + y.toReal| ≤ (f.maxVal : ℝ) * (1 + (f.u : ℝ) / 2)) :
    (add x y).isFinite = true ∧
      |(add x y).toReal - (x.toReal + y.toReal)| ≤ |x.toReal + y.toReal| * (f.u : ℝ) + (f.eta : ℝ) := by
  have hq : |f.toRat x.pat + f.toRat y.pat| ≤ f.maxVal * (1 + f.u / 2) := by
    unfold toReal at hmax; exact_mod_cast hmax
  obtain ⟨hlt, hfin, herr⟩ := Format.roundRat_rn_err_slack hf false (f.sign x.pat && f.sign y.pat) hq
  unfold add toReal
  rw [Format.add_of_finite .rn hx hy, isFinite_ofPat hlt, toRat_ofPat hlt]
  exact ⟨hfin, by exact_mod_cast herr⟩

/-- **`x - y` with an exact difference just above the range**: finite, within `|x − y|·u + η`. -/
theorem sub_err_real_slack (hf : f.Regular) {x y : FloatV f} (hx : x.isFinite = true)
    (hy : y.isFinite = true) (hmax : |x.toReal - y.toReal| ≤ (f.maxVal : ℝ) * (1 + (f.u : ℝ) / 2)) :
    (sub x y).isFinite = true ∧
      |(sub x y).toReal - (x.toReal - y.toReal)| ≤ |x.toReal - y.toReal| * (f.u : ℝ) + (f.eta : ℝ) := by
  have hq : |f.toRat x.pat - f.toRat y.pat| ≤ f.maxVal * (1 + f.u / 2) := by
    unfold toReal at hmax; exact_mod_cast hmax
  obtain ⟨hlt, hfin, herr⟩ := Format.roundRat_rn_err_slack hf false (f.sign x.pat && !f.sign y.pat) hq
  unfold sub toReal
  rw [Format.sub_of_finite .rn hx hy, isFinite_ofPat hlt, toRat_ofPat hlt]
  exact ⟨hfin, by exact_mod_cast herr⟩

/-- **`x * y` with an exact product just above the range**: finite, within `|x·y|·u + η`. -/
theorem mul_err_real_slack (hf : f.Regular) {x y : FloatV f} (hx : x.isFinite = true)
    (hy : y.isFinite = true) (hmax : |x.toReal * y.toReal| ≤ (f.maxVal : ℝ) * (1 + (f.u : ℝ) / 2)) :
    (mul x y).isFinite = true ∧
      |(mul x y).toReal - x.toReal * y.toReal| ≤ |x.toReal * y.toReal| * (f.u : ℝ) + (f.eta : ℝ) := by
  have hq : |f.toRat x.pat * f.toRat y.pat| ≤ f.maxVal * (1 + f.u / 2) := by
    unfold toReal at hmax; exact_mod_cast hmax
  obtain ⟨hlt, hfin, herr⟩ := Format.roundRat_rn_err_slack hf false (f.sign x.pat != f.sign y.pat) hq
  unfold mul toReal
  rw [Format.mul_of_finite .rn hx hy, isFinite_ofPat hlt, toRat_ofPat hlt]
  exact ⟨hfin, by exact_mod_cast herr⟩

/-! #### A `tl.*` result (`NaNEq`) in real numbers -/

/-- **`tl.add` on finite operands with room**, from the `Safe` rule's `NaNEq`: the result is
finite and within `|x + y|·u + η` of `x + y`. -/
theorem NaNEq.add_err_real (hf : f.Regular) {x y r : FloatV f} (h : NaNEq (add x y) r)
    (hx : x.isFinite = true) (hy : y.isFinite = true) (hmax : |x.toReal + y.toReal| ≤ (f.maxVal : ℝ)) :
    r.isFinite = true ∧
      |r.toReal - (x.toReal + y.toReal)| ≤ |x.toReal + y.toReal| * (f.u : ℝ) + (f.eta : ℝ) := by
  obtain ⟨h1, h2⟩ := FloatV.add_err_real hf hx hy hmax
  rw [h.eq_of_isFinite h1]; exact ⟨h1, h2⟩

/-- **`tl.sub` from its `NaNEq`**: finite, within `|x − y|·u + η`. -/
theorem NaNEq.sub_err_real (hf : f.Regular) {x y r : FloatV f} (h : NaNEq (sub x y) r)
    (hx : x.isFinite = true) (hy : y.isFinite = true) (hmax : |x.toReal - y.toReal| ≤ (f.maxVal : ℝ)) :
    r.isFinite = true ∧
      |r.toReal - (x.toReal - y.toReal)| ≤ |x.toReal - y.toReal| * (f.u : ℝ) + (f.eta : ℝ) := by
  obtain ⟨h1, h2⟩ := FloatV.sub_err_real hf hx hy hmax
  rw [h.eq_of_isFinite h1]; exact ⟨h1, h2⟩

/-- **`tl.mul` from its `NaNEq`**: finite, within `|x·y|·u + η`. -/
theorem NaNEq.mul_err_real (hf : f.Regular) {x y r : FloatV f} (h : NaNEq (mul x y) r)
    (hx : x.isFinite = true) (hy : y.isFinite = true) (hmax : |x.toReal * y.toReal| ≤ (f.maxVal : ℝ)) :
    r.isFinite = true ∧
      |r.toReal - x.toReal * y.toReal| ≤ |x.toReal * y.toReal| * (f.u : ℝ) + (f.eta : ℝ) := by
  obtain ⟨h1, h2⟩ := FloatV.mul_err_real hf hx hy hmax
  rw [h.eq_of_isFinite h1]; exact ⟨h1, h2⟩

/-- **`tl.fma` from its `NaNEq`**: finite, within `|x·y + z|·u + η`. -/
theorem NaNEq.fma_err_real (hf : f.Regular) {x y z r : FloatV f} (h : NaNEq (fma x y z) r)
    (hx : x.isFinite = true) (hy : y.isFinite = true) (hz : z.isFinite = true)
    (hmax : |x.toReal * y.toReal + z.toReal| ≤ (f.maxVal : ℝ)) :
    r.isFinite = true ∧
      |r.toReal - (x.toReal * y.toReal + z.toReal)| ≤
        |x.toReal * y.toReal + z.toReal| * (f.u : ℝ) + (f.eta : ℝ) := by
  obtain ⟨h1, h2⟩ := FloatV.fma_err_real hf hx hy hz hmax
  rw [h.eq_of_isFinite h1]; exact ⟨h1, h2⟩

/-- **`tl.div_rn` from its `NaNEq`**, `y` not a zero: finite, within `|x/y|·u + η`. -/
theorem NaNEq.divRn_err_real (hf : f.Regular) {x y r : FloatV f} (h : NaNEq (divRn x y) r)
    (hx : x.isFinite = true) (hy : y.isFinite = true) (hz : f.isZero y.pat = false)
    (hmax : |x.toReal / y.toReal| ≤ (f.maxVal : ℝ)) :
    r.isFinite = true ∧
      |r.toReal - x.toReal / y.toReal| ≤ |x.toReal / y.toReal| * (f.u : ℝ) + (f.eta : ℝ) := by
  obtain ⟨h1, h2⟩ := FloatV.divRn_err_real hf hx hy hz hmax
  rw [h.eq_of_isFinite h1]; exact ⟨h1, h2⟩

/-- **`tl.sqrt_rn` from its `NaNEq`**, `x ≥ 0`: finite, nonnegative, within `√x·u + η`. -/
theorem NaNEq.sqrtRn_err_real (hf : f.Regular) {x r : FloatV f} (h : NaNEq (sqrtRn x) r)
    (hx : x.isFinite = true) (h0 : 0 ≤ x.toReal) :
    r.isFinite = true ∧ 0 ≤ r.toReal ∧
      |r.toReal - Real.sqrt x.toReal| ≤ Real.sqrt x.toReal * (f.u : ℝ) + (f.eta : ℝ) := by
  have h0' : 0 ≤ x.toRat := by unfold toReal at h0; exact_mod_cast h0
  obtain ⟨h1, h2, h3⟩ := FloatV.sqrtRn_err hf hx h0'
  rw [h.eq_of_isFinite h1]
  exact ⟨h1, by unfold toReal; exact_mod_cast h2, h3⟩

/-- **`x.to(g)` to nearest from its `NaNEq`**, `x` finite in `g`'s range: finite, within
`|x|·u + η` of `g`. -/
theorem NaNEq.cvt_err_real {g : Format} (hg : g.Regular) {x : FloatV f} {r : FloatV g}
    (h : NaNEq (cvtWith .rn x) r) (hx : x.isFinite = true) (hmax : |x.toReal| ≤ (g.maxVal : ℝ)) :
    r.isFinite = true ∧ |r.toReal - x.toReal| ≤ |x.toReal| * (g.u : ℝ) + (g.eta : ℝ) := by
  obtain ⟨h1, h2⟩ := FloatV.cvt_err_real hg hx hmax
  rw [cvtWith_rn] at h
  rw [h.eq_of_isFinite h1]; exact ⟨h1, h2⟩

/-- **`x.to(g)` into a wider format from its `NaNEq`** (either rounding mode): exact. -/
theorem NaNEq.widen_exact {g : Format} (hf : f.Regular) (hg : g.Regular) (hw : Format.Wider f g)
    {rnd : RoundMode} {x : FloatV f} {r : FloatV g} (h : NaNEq (cvtWith rnd x) r)
    (hx : x.isFinite = true) :
    r.isFinite = true ∧ r.toReal = x.toReal ∧ r.toRat = x.toRat := by
  obtain ⟨h1, h2⟩ := toRat_cvt_of_wider hf hg hw rnd hx
  rw [h.eq_of_isFinite h1]
  exact ⟨h1, by rw [toReal_eq, toReal_eq, h2], h2⟩

/-- **`tl.neg`, `-x`, from its `NaNEq`**: exact. -/
theorem NaNEq.neg_exact {x r : FloatV f} (h : NaNEq (neg x) r) (hx : x.isFinite = true) :
    r.isFinite = true ∧ r.toReal = -x.toReal := by
  have h1 : (neg x).isFinite = true := by rw [isFinite_neg]; exact hx
  rw [h.eq_of_isFinite h1]; exact ⟨h1, toReal_neg x⟩

/-! #### `float32` forms, constants written in -/

/-- **`tl.add` on `float32`** with room `2^127`: finite, within `2^-24·|x + y| + 2^-150`. -/
theorem NaNEq.add_err_f32 {x y r : F32} (h : NaNEq (add x y) r) (hx : x.isFinite = true)
    (hy : y.isFinite = true) (hmax : |x.toReal + y.toReal| ≤ (2 : ℝ) ^ (127 : ℤ)) :
    r.isFinite = true ∧ |r.toReal - (x.toReal + y.toReal)| ≤
      (2 : ℝ) ^ (-24 : ℤ) * |x.toReal + y.toReal| + (2 : ℝ) ^ (-150 : ℤ) := by
  obtain ⟨h1, h2⟩ := h.add_err_real Format.binary32_regular hx hy (hmax.trans Format.binary32_maxVal_ge)
  rw [Format.binary32_u_real, Format.binary32_eta_real] at h2
  exact ⟨h1, by linarith⟩

/-- **`tl.sub` on `float32`** with room `2^127`: finite, within `2^-24·|x − y| + 2^-150`. -/
theorem NaNEq.sub_err_f32 {x y r : F32} (h : NaNEq (sub x y) r) (hx : x.isFinite = true)
    (hy : y.isFinite = true) (hmax : |x.toReal - y.toReal| ≤ (2 : ℝ) ^ (127 : ℤ)) :
    r.isFinite = true ∧ |r.toReal - (x.toReal - y.toReal)| ≤
      (2 : ℝ) ^ (-24 : ℤ) * |x.toReal - y.toReal| + (2 : ℝ) ^ (-150 : ℤ) := by
  obtain ⟨h1, h2⟩ := h.sub_err_real Format.binary32_regular hx hy (hmax.trans Format.binary32_maxVal_ge)
  rw [Format.binary32_u_real, Format.binary32_eta_real] at h2
  exact ⟨h1, by linarith⟩

/-- **`tl.mul` on `float32`** with room `2^127`: finite, within `2^-24·|x·y| + 2^-150`. -/
theorem NaNEq.mul_err_f32 {x y r : F32} (h : NaNEq (mul x y) r) (hx : x.isFinite = true)
    (hy : y.isFinite = true) (hmax : |x.toReal * y.toReal| ≤ (2 : ℝ) ^ (127 : ℤ)) :
    r.isFinite = true ∧ |r.toReal - x.toReal * y.toReal| ≤
      (2 : ℝ) ^ (-24 : ℤ) * |x.toReal * y.toReal| + (2 : ℝ) ^ (-150 : ℤ) := by
  obtain ⟨h1, h2⟩ := h.mul_err_real Format.binary32_regular hx hy (hmax.trans Format.binary32_maxVal_ge)
  rw [Format.binary32_u_real, Format.binary32_eta_real] at h2
  exact ⟨h1, by linarith⟩

/-- **`tl.fma` on `float32`** with room `2^127`: finite, within `2^-24·|x·y + z| + 2^-150`. -/
theorem NaNEq.fma_err_f32 {x y z r : F32} (h : NaNEq (fma x y z) r) (hx : x.isFinite = true)
    (hy : y.isFinite = true) (hz : z.isFinite = true)
    (hmax : |x.toReal * y.toReal + z.toReal| ≤ (2 : ℝ) ^ (127 : ℤ)) :
    r.isFinite = true ∧ |r.toReal - (x.toReal * y.toReal + z.toReal)| ≤
      (2 : ℝ) ^ (-24 : ℤ) * |x.toReal * y.toReal + z.toReal| + (2 : ℝ) ^ (-150 : ℤ) := by
  obtain ⟨h1, h2⟩ := h.fma_err_real Format.binary32_regular hx hy hz
    (hmax.trans Format.binary32_maxVal_ge)
  rw [Format.binary32_u_real, Format.binary32_eta_real] at h2
  exact ⟨h1, by linarith⟩

/-- **`x.to(tl.bfloat16)` of a `float32`** with room `2^127`: finite, within
`2^-8·|x| + 2^-134`. -/
theorem NaNEq.cvt_err_f32_bf16 {x : F32} {r : BF16} (h : NaNEq (cvtWith .rn x) r)
    (hx : x.isFinite = true) (hmax : |x.toReal| ≤ (2 : ℝ) ^ (127 : ℤ)) :
    r.isFinite = true ∧ |r.toReal - x.toReal| ≤ (2 : ℝ) ^ (-8 : ℤ) * |x.toReal| + (2 : ℝ) ^ (-134 : ℤ) := by
  obtain ⟨h1, h2⟩ := h.cvt_err_real Format.bfloat16_regular hx (hmax.trans Format.bfloat16_maxVal_ge)
  rw [Format.bfloat16_u_real, Format.bfloat16_eta_real] at h2
  exact ⟨h1, by linarith⟩

/-- **`x.to(tl.float16)` of a `float32`** with `|x| ≤ 65504`: finite, within
`2^-11·|x| + 2^-25`. -/
theorem NaNEq.cvt_err_f32_f16 {x : F32} {r : F16} (h : NaNEq (cvtWith .rn x) r)
    (hx : x.isFinite = true) (hmax : |x.toReal| ≤ 65504) :
    r.isFinite = true ∧ |r.toReal - x.toReal| ≤ (2 : ℝ) ^ (-11 : ℤ) * |x.toReal| + (2 : ℝ) ^ (-25 : ℤ) := by
  obtain ⟨h1, h2⟩ := h.cvt_err_real Format.binary16_regular hx
    (by rw [Format.binary16_maxVal_real]; exact hmax)
  rw [Format.binary16_u_real, Format.binary16_eta_real] at h2
  exact ⟨h1, by linarith⟩

/-- **`x.to(tl.bfloat16)` of an approximation**: a finite `float32` `x` within `κ·|X| + β` of a
real `X`, with room `2^127`, rounds to a finite `bfloat16` within
`(2^-8 + (1 + 2^-8)·κ)·|X| + (1 + 2^-8)·β + 2^-134` of `X`. The last step of an elementwise
kernel that stores a `float32` result as `bfloat16`. -/
theorem NaNEq.cvt_approx_f32_bf16 {x : F32} {r : BF16} {X κ β : ℝ} (h : NaNEq (cvtWith .rn x) r)
    (hx : x.isFinite = true) (hX : |x.toReal - X| ≤ κ * |X| + β)
    (hmax : |x.toReal| ≤ (2 : ℝ) ^ (127 : ℤ)) :
    r.isFinite = true ∧ |r.toReal - X| ≤
      ((2 : ℝ) ^ (-8 : ℤ) + (1 + 2 ^ (-8 : ℤ)) * κ) * |X| + (1 + 2 ^ (-8 : ℤ)) * β +
        (2 : ℝ) ^ (-134 : ℤ) := by
  obtain ⟨h1, h2⟩ := h.cvt_err_f32_bf16 hx hmax
  refine ⟨h1, ?_⟩
  have hxa : |x.toReal| ≤ |X| + (κ * |X| + β) := by
    have := abs_sub_abs_le_abs_sub x.toReal X; linarith
  have h3 : (2 : ℝ) ^ (-8 : ℤ) * |x.toReal| ≤ 2 ^ (-8 : ℤ) * (|X| + (κ * |X| + β)) :=
    mul_le_mul_of_nonneg_left hxa (by positivity)
  have htri : |r.toReal - X| ≤ |r.toReal - x.toReal| + |x.toReal - X| := abs_sub_le _ _ _
  have e : ((2 : ℝ) ^ (-8 : ℤ) + (1 + 2 ^ (-8 : ℤ)) * κ) * |X| + (1 + 2 ^ (-8 : ℤ)) * β =
      2 ^ (-8 : ℤ) * (|X| + (κ * |X| + β)) + (κ * |X| + β) := by ring
  linarith

/-- **`x.to(tl.float16)` of an approximation**: a finite `float32` `x` within `κ·|X| + β` of a
real `X`, with `|x| ≤ 65504`, rounds to a finite `float16` within
`(2^-11 + (1 + 2^-11)·κ)·|X| + (1 + 2^-11)·β + 2^-25` of `X`. -/
theorem NaNEq.cvt_approx_f32_f16 {x : F32} {r : F16} {X κ β : ℝ} (h : NaNEq (cvtWith .rn x) r)
    (hx : x.isFinite = true) (hX : |x.toReal - X| ≤ κ * |X| + β) (hmax : |x.toReal| ≤ 65504) :
    r.isFinite = true ∧ |r.toReal - X| ≤
      ((2 : ℝ) ^ (-11 : ℤ) + (1 + 2 ^ (-11 : ℤ)) * κ) * |X| + (1 + 2 ^ (-11 : ℤ)) * β +
        (2 : ℝ) ^ (-25 : ℤ) := by
  obtain ⟨h1, h2⟩ := h.cvt_err_f32_f16 hx hmax
  refine ⟨h1, ?_⟩
  have hxa : |x.toReal| ≤ |X| + (κ * |X| + β) := by
    have := abs_sub_abs_le_abs_sub x.toReal X; linarith
  have h3 : (2 : ℝ) ^ (-11 : ℤ) * |x.toReal| ≤ 2 ^ (-11 : ℤ) * (|X| + (κ * |X| + β)) :=
    mul_le_mul_of_nonneg_left hxa (by positivity)
  have htri : |r.toReal - X| ≤ |r.toReal - x.toReal| + |x.toReal - X| := abs_sub_le _ _ _
  have e : ((2 : ℝ) ^ (-11 : ℤ) + (1 + 2 ^ (-11 : ℤ)) * κ) * |X| + (1 + 2 ^ (-11 : ℤ)) * β =
      2 ^ (-11 : ℤ) * (|X| + (κ * |X| + β)) + (κ * |X| + β) := by ring
  linarith

/-- **`x.to(tl.float32)` of a `bfloat16`** (`NaNEq`, as the `Safe` rule gives it): exact. -/
theorem NaNEq.widen_bf16_f32 {x : BF16} {r : F32} (h : NaNEq (cvtWith .rn x) r)
    (hx : x.isFinite = true) : r.isFinite = true ∧ r.toReal = x.toReal := by
  obtain ⟨h1, h2, -⟩ := h.widen_exact Format.bfloat16_regular Format.binary32_regular
    Format.wider_bfloat16_binary32 hx
  exact ⟨h1, h2⟩

/-- **`x.to(tl.float32)` of a `float16`**: exact. -/
theorem NaNEq.widen_f16_f32 {x : F16} {r : F32} (h : NaNEq (cvtWith .rn x) r)
    (hx : x.isFinite = true) : r.isFinite = true ∧ r.toReal = x.toReal := by
  obtain ⟨h1, h2, -⟩ := h.widen_exact Format.binary16_regular Format.binary32_regular
    Format.wider_binary16_binary32 hx
  exact ⟨h1, h2⟩

end FloatV

end TVA
