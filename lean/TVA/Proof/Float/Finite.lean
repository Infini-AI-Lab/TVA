import TVA.Proof.Float.Fused

/-!
# A finite result is one rounding

`TVA.Proof.Float.Error` bounds an operation whose exact result `q` is in range
(`|q| ≤ maxVal`). When the result is known to be finite (a hypothesis, or what a later step
needs anyway), no room is needed: a finite rounding to nearest is within one rounding of `q`
also when `|q|` exceeds `maxVal` (it then rounds down to `±maxVal`). Both bounds hold:

* relative to the exact value, `|r − q| ≤ |q|·u + η`, and
* relative to the result, `|r − q| ≤ |r|·u + η` (what bounds an exact value by the float it
  rounds to).

The lemmas, for a format with infinities or a NaN (`specials ≠ .finite`; every standard format):

* `Format.roundRat_rn_err_fin`: a finite rounding to nearest, any `q`, relative to `q`;
  `FloatV.ofPat_roundRat_err_of_isFinite`: both bounds for the `FloatV`.
* On the IEEE operations, finite operands, finite result: `FloatV.add_err_of_isFinite`,
  `sub_err_of_isFinite`, `mul_err_of_isFinite`, `fma_err_of_isFinite`, `divRn_err_of_isFinite`,
  `cvt_err_of_isFinite` (each: both bounds, `.1` relative to `q`, `.2` to the result).
* From the `Safe` rule's `NaNEq` with a finite `r`: `NaNEq.add_err_of_isFinite`, …,
  `NaNEq.cvt_err_of_isFinite` (both bounds); on `float32` in real numbers, constants written in:
  `NaNEq.add_err_f32_of_isFinite`, `sub_…`, `mul_…`, `fma_…` (`2^-24·|q| + 2^-150`),
  `NaNEq.cvt_err_f32_bf16_of_isFinite` (`2^-8·|x| + 2^-134`), `cvt_err_f32_f16_of_isFinite`.
* Never a NaN (a format with infinities): `Format.isNaN_roundRat_rn`, and on finite operands
  `FloatV.isNaN_add_of_isFinite`, `isNaN_sub_of_isFinite`, `isNaN_mul_of_isFinite`,
  `isNaN_cvt_of_isFinite` (`(cvt y : BF16).isNaN = false` for a finite `y`).
* A wider room for a fusable addition (`AddRel`): `FloatV.AddRel.err_wide` asks only
  `|x + y| + u·(|x| + |y|) + 2η ≤ maxVal` (in place of `|x| + |y| ≤ maxVal/2 − 2η`), with
  `AddRel.err_wide_real`, and `AddRel.err_f32_wide` (`float32`, `|x| + |y| ≤ maxVal/2 − 2η` in
  real numbers, beyond `AddRel.err_f32`'s `2^126`).
-/
namespace TVA

namespace Format

variable {f : Format}

/-- **A finite rounding to nearest is within one rounding of the exact value**, `|q|·u + η`, for
every `q` (no room hypothesis: beyond `maxVal` a finite result is `±maxVal`, closer than `q`). -/
theorem roundRat_rn_err_fin (hf : f.Regular) (hs : f.specials ≠ .finite) (zs : Bool) {q : ℚ}
    (h : f.isFinite (f.roundRat .rn false zs q) = true) :
    |f.toRat (f.roundRat .rn false zs q) - q| ≤ |q| * f.u + f.eta := by
  by_cases hq : |q| ≤ f.maxVal
  · exact (roundRat_rn_err hf false zs hq).2.2
  · have herr := roundRat_rn_err_of_finite hf hs zs h
    have hr := abs_toRat_le_maxVal hf h
    have hu := u_nonneg (f := f)
    have : |f.toRat (f.roundRat .rn false zs q)| * f.u ≤ |q| * f.u :=
      mul_le_mul_of_nonneg_right (hr.trans (not_le.mp hq).le) hu
    linarith

/-- **A rounding to nearest is never a NaN** in a format with infinities: it is finite, or the
infinity of `q`'s sign. -/
theorem isNaN_roundRat_rn (hf : f.Regular) (hs : f.specials = .ieee) (zs : Bool) (q : ℚ) :
    f.isNaN (f.roundRat .rn false zs q) = false := by
  rcases roundRat_rn_cases hf hs zs q with ⟨h1, -⟩ | ⟨h1, -⟩
  · exact not_isNaN_of_isFinite h1
  · rw [h1, isNaN_setSign]
    have hi := isInf_infMag (f := f) hs
    unfold isNaN; unfold isInf at hi
    rw [hs] at hi ⊢
    simp only [Bool.and_eq_true, beq_iff_eq] at hi
    simp [hi.1, hi.2]

end Format

namespace FloatV

variable {f : Format}

/-! ## One finite rounding -/

/-- **A finite rounding to nearest, as a value**: within `|q|·u + η` of `q`, and within
`|r|·u + η` of it relative to the result `r`, for every `q`. -/
theorem ofPat_roundRat_err_of_isFinite (hf : f.Regular) (hs : f.specials ≠ .finite) (zs : Bool)
    {q : ℚ} (h : (ofPat (f.roundRat .rn false zs q) : FloatV f).isFinite = true) :
    |(ofPat (f.roundRat .rn false zs q) : FloatV f).toRat - q| ≤ |q| * f.u + f.eta ∧
      |(ofPat (f.roundRat .rn false zs q) : FloatV f).toRat - q| ≤
        |(ofPat (f.roundRat .rn false zs q) : FloatV f).toRat| * f.u + f.eta := by
  have hlt := Format.roundRat_rn_lt hf hs zs q
  rw [isFinite_ofPat hlt] at h
  rw [toRat_ofPat hlt]
  exact ⟨Format.roundRat_rn_err_fin hf hs zs h, Format.roundRat_rn_err_of_finite hf hs zs h⟩

/-- **`x + y` with a finite result** (finite operands, no room hypothesis): within
`|x + y|·u + η` of `x + y` (`.1`), and within `|r|·u + η` relative to the result `r` (`.2`). -/
theorem add_err_of_isFinite (hf : f.Regular) (hs : f.specials ≠ .finite) {x y : FloatV f}
    (hx : x.isFinite = true) (hy : y.isFinite = true) (h : (add x y).isFinite = true) :
    |(add x y).toRat - (x.toRat + y.toRat)| ≤ |x.toRat + y.toRat| * f.u + f.eta ∧
      |(add x y).toRat - (x.toRat + y.toRat)| ≤ |(add x y).toRat| * f.u + f.eta := by
  unfold add at h ⊢; rw [Format.add_of_finite .rn hx hy] at h ⊢
  exact ofPat_roundRat_err_of_isFinite hf hs _ h

/-- **`x - y` with a finite result**: within `|x − y|·u + η` (`.1`), and `|r|·u + η` (`.2`). -/
theorem sub_err_of_isFinite (hf : f.Regular) (hs : f.specials ≠ .finite) {x y : FloatV f}
    (hx : x.isFinite = true) (hy : y.isFinite = true) (h : (sub x y).isFinite = true) :
    |(sub x y).toRat - (x.toRat - y.toRat)| ≤ |x.toRat - y.toRat| * f.u + f.eta ∧
      |(sub x y).toRat - (x.toRat - y.toRat)| ≤ |(sub x y).toRat| * f.u + f.eta := by
  unfold sub at h ⊢; rw [Format.sub_of_finite .rn hx hy] at h ⊢
  exact ofPat_roundRat_err_of_isFinite hf hs _ h

/-- **`x * y` with a finite result**: within `|x·y|·u + η` (`.1`), and `|r|·u + η` (`.2`). -/
theorem mul_err_of_isFinite (hf : f.Regular) (hs : f.specials ≠ .finite) {x y : FloatV f}
    (hx : x.isFinite = true) (hy : y.isFinite = true) (h : (mul x y).isFinite = true) :
    |(mul x y).toRat - x.toRat * y.toRat| ≤ |x.toRat * y.toRat| * f.u + f.eta ∧
      |(mul x y).toRat - x.toRat * y.toRat| ≤ |(mul x y).toRat| * f.u + f.eta := by
  unfold mul at h ⊢; rw [Format.mul_of_finite .rn hx hy] at h ⊢
  exact ofPat_roundRat_err_of_isFinite hf hs _ h

/-- **`tl.fma(x, y, z)` with a finite result**: within `|x·y + z|·u + η` (`.1`), and
`|r|·u + η` (`.2`). -/
theorem fma_err_of_isFinite (hf : f.Regular) (hs : f.specials ≠ .finite) {x y z : FloatV f}
    (hx : x.isFinite = true) (hy : y.isFinite = true) (hz : z.isFinite = true)
    (h : (fma x y z).isFinite = true) :
    |(fma x y z).toRat - (x.toRat * y.toRat + z.toRat)| ≤
        |x.toRat * y.toRat + z.toRat| * f.u + f.eta ∧
      |(fma x y z).toRat - (x.toRat * y.toRat + z.toRat)| ≤ |(fma x y z).toRat| * f.u + f.eta := by
  unfold fma at h ⊢; rw [Format.fma_of_finite .rn hx hy hz] at h ⊢
  exact ofPat_roundRat_err_of_isFinite hf hs _ h

/-- **`tl.div_rn(x, y)` with a finite result**, `y` not a zero: within `|x/y|·u + η` (`.1`), and
`|r|·u + η` (`.2`). -/
theorem divRn_err_of_isFinite (hf : f.Regular) (hs : f.specials ≠ .finite) {x y : FloatV f}
    (hx : x.isFinite = true) (hy : y.isFinite = true) (hz : f.isZero y.pat = false)
    (h : (divRn x y).isFinite = true) :
    |(divRn x y).toRat - x.toRat / y.toRat| ≤ |x.toRat / y.toRat| * f.u + f.eta ∧
      |(divRn x y).toRat - x.toRat / y.toRat| ≤ |(divRn x y).toRat| * f.u + f.eta := by
  unfold divRn at h ⊢; rw [Format.div_of_finite .rn hx hy hz] at h ⊢
  exact ofPat_roundRat_err_of_isFinite hf hs _ h

/-- **A conversion to nearest with a finite result** (any range): within `|x|·u + η` of `g`
(`.1`), and `|r|·u + η` (`.2`). -/
theorem cvt_err_of_isFinite {g : Format} (hg : g.Regular) (hs : g.specials ≠ .finite)
    {x : FloatV f} (hx : x.isFinite = true) (h : (cvt x : FloatV g).isFinite = true) :
    |(cvt x : FloatV g).toRat - x.toRat| ≤ |x.toRat| * g.u + g.eta ∧
      |(cvt x : FloatV g).toRat - x.toRat| ≤ |(cvt x : FloatV g).toRat| * g.u + g.eta := by
  unfold cvt at h ⊢; rw [Format.cvt_of_finite g .rn false hx] at h ⊢
  exact ofPat_roundRat_err_of_isFinite hg hs _ h

/-! ## From the `Safe` rule's `NaNEq`, with a finite result -/

/-- A finite `r` equal up to NaN payload to `a` is `a`. -/
private theorem eq_of_nanEq_isFinite {a r : FloatV f} (h : NaNEq a r) (hr : r.isFinite = true) :
    a = r :=
  h.symm.eq_of_isFinite hr

/-- **`tl.add` with a finite result `r`** (finite operands, no room hypothesis): within
`|x + y|·u + η` of `x + y` (`.1`), and `|r|·u + η` (`.2`). -/
theorem NaNEq.add_err_of_isFinite (hf : f.Regular) (hs : f.specials ≠ .finite) {x y r : FloatV f}
    (h : NaNEq (add x y) r) (hx : x.isFinite = true) (hy : y.isFinite = true)
    (hr : r.isFinite = true) :
    |r.toRat - (x.toRat + y.toRat)| ≤ |x.toRat + y.toRat| * f.u + f.eta ∧
      |r.toRat - (x.toRat + y.toRat)| ≤ |r.toRat| * f.u + f.eta := by
  have he := eq_of_nanEq_isFinite h hr; subst he
  exact FloatV.add_err_of_isFinite hf hs hx hy hr

/-- **`tl.sub` with a finite result `r`**: within `|x − y|·u + η` (`.1`), and `|r|·u + η`
(`.2`). -/
theorem NaNEq.sub_err_of_isFinite (hf : f.Regular) (hs : f.specials ≠ .finite) {x y r : FloatV f}
    (h : NaNEq (sub x y) r) (hx : x.isFinite = true) (hy : y.isFinite = true)
    (hr : r.isFinite = true) :
    |r.toRat - (x.toRat - y.toRat)| ≤ |x.toRat - y.toRat| * f.u + f.eta ∧
      |r.toRat - (x.toRat - y.toRat)| ≤ |r.toRat| * f.u + f.eta := by
  have he := eq_of_nanEq_isFinite h hr; subst he
  exact FloatV.sub_err_of_isFinite hf hs hx hy hr

/-- **`tl.mul` with a finite result `r`**: within `|x·y|·u + η` (`.1`), and `|r|·u + η` (`.2`). -/
theorem NaNEq.mul_err_of_isFinite (hf : f.Regular) (hs : f.specials ≠ .finite) {x y r : FloatV f}
    (h : NaNEq (mul x y) r) (hx : x.isFinite = true) (hy : y.isFinite = true)
    (hr : r.isFinite = true) :
    |r.toRat - x.toRat * y.toRat| ≤ |x.toRat * y.toRat| * f.u + f.eta ∧
      |r.toRat - x.toRat * y.toRat| ≤ |r.toRat| * f.u + f.eta := by
  have he := eq_of_nanEq_isFinite h hr; subst he
  exact FloatV.mul_err_of_isFinite hf hs hx hy hr

/-- **`tl.fma` with a finite result `r`**: within `|x·y + z|·u + η` (`.1`), and `|r|·u + η`
(`.2`). -/
theorem NaNEq.fma_err_of_isFinite (hf : f.Regular) (hs : f.specials ≠ .finite)
    {x y z r : FloatV f} (h : NaNEq (fma x y z) r) (hx : x.isFinite = true)
    (hy : y.isFinite = true) (hz : z.isFinite = true) (hr : r.isFinite = true) :
    |r.toRat - (x.toRat * y.toRat + z.toRat)| ≤ |x.toRat * y.toRat + z.toRat| * f.u + f.eta ∧
      |r.toRat - (x.toRat * y.toRat + z.toRat)| ≤ |r.toRat| * f.u + f.eta := by
  have he := eq_of_nanEq_isFinite h hr; subst he
  exact FloatV.fma_err_of_isFinite hf hs hx hy hz hr

/-- **`tl.div_rn` with a finite result `r`**, `y` not a zero: within `|x/y|·u + η` (`.1`), and
`|r|·u + η` (`.2`). -/
theorem NaNEq.divRn_err_of_isFinite (hf : f.Regular) (hs : f.specials ≠ .finite)
    {x y r : FloatV f} (h : NaNEq (divRn x y) r) (hx : x.isFinite = true) (hy : y.isFinite = true)
    (hz : f.isZero y.pat = false) (hr : r.isFinite = true) :
    |r.toRat - x.toRat / y.toRat| ≤ |x.toRat / y.toRat| * f.u + f.eta ∧
      |r.toRat - x.toRat / y.toRat| ≤ |r.toRat| * f.u + f.eta := by
  have he := eq_of_nanEq_isFinite h hr; subst he
  exact FloatV.divRn_err_of_isFinite hf hs hx hy hz hr

/-- **`x.to(g)` to nearest with a finite result `r`** (any range): within `|x|·u + η` of `g`
(`.1`), and `|r|·u + η` (`.2`). -/
theorem NaNEq.cvt_err_of_isFinite {g : Format} (hg : g.Regular) (hs : g.specials ≠ .finite)
    {x : FloatV f} {r : FloatV g} (h : NaNEq (cvtWith .rn x) r) (hx : x.isFinite = true)
    (hr : r.isFinite = true) :
    |r.toRat - x.toRat| ≤ |x.toRat| * g.u + g.eta ∧ |r.toRat - x.toRat| ≤ |r.toRat| * g.u + g.eta := by
  rw [cvtWith_rn] at h
  have he := eq_of_nanEq_isFinite h hr; subst he
  exact FloatV.cvt_err_of_isFinite hg hs hx hr

/-! ### `float32` in real numbers -/

/-- A `ℚ` bound with `float32`'s `u`, `η` as a real bound with `2^-24`, `2^-150`. -/
private theorem f32_real {a q : ℚ} (h : |a - q| ≤ |q| * Format.binary32.u + Format.binary32.eta) :
    |(a : ℝ) - q| ≤ (2 : ℝ) ^ (-24 : ℤ) * |(q : ℝ)| + (2 : ℝ) ^ (-150 : ℤ) := by
  have h' : ((|a - q| : ℚ) : ℝ) ≤ ((|q| * Format.binary32.u + Format.binary32.eta : ℚ) : ℝ) := by
    exact_mod_cast h
  push_cast at h'
  rw [Format.binary32_u_real, Format.binary32_eta_real] at h'
  linarith [mul_comm |(q : ℝ)| ((2 : ℝ) ^ (-24 : ℤ))]

/-- **`tl.add` on `float32` with a finite result** (no room hypothesis): within
`2^-24·|x + y| + 2^-150`. -/
theorem NaNEq.add_err_f32_of_isFinite {x y r : F32} (h : NaNEq (add x y) r) (hx : x.isFinite = true)
    (hy : y.isFinite = true) (hr : r.isFinite = true) :
    |r.toReal - (x.toReal + y.toReal)| ≤
      (2 : ℝ) ^ (-24 : ℤ) * |x.toReal + y.toReal| + (2 : ℝ) ^ (-150 : ℤ) := by
  have := f32_real (h.add_err_of_isFinite Format.binary32_regular (by decide) hx hy hr).1
  simpa only [toReal_eq, Rat.cast_add] using this

/-- **`tl.sub` on `float32` with a finite result**: within `2^-24·|x − y| + 2^-150`. -/
theorem NaNEq.sub_err_f32_of_isFinite {x y r : F32} (h : NaNEq (sub x y) r) (hx : x.isFinite = true)
    (hy : y.isFinite = true) (hr : r.isFinite = true) :
    |r.toReal - (x.toReal - y.toReal)| ≤
      (2 : ℝ) ^ (-24 : ℤ) * |x.toReal - y.toReal| + (2 : ℝ) ^ (-150 : ℤ) := by
  have := f32_real (h.sub_err_of_isFinite Format.binary32_regular (by decide) hx hy hr).1
  simpa only [toReal_eq, Rat.cast_sub] using this

/-- **`tl.mul` on `float32` with a finite result**: within `2^-24·|x·y| + 2^-150`. -/
theorem NaNEq.mul_err_f32_of_isFinite {x y r : F32} (h : NaNEq (mul x y) r) (hx : x.isFinite = true)
    (hy : y.isFinite = true) (hr : r.isFinite = true) :
    |r.toReal - x.toReal * y.toReal| ≤
      (2 : ℝ) ^ (-24 : ℤ) * |x.toReal * y.toReal| + (2 : ℝ) ^ (-150 : ℤ) := by
  have := f32_real (h.mul_err_of_isFinite Format.binary32_regular (by decide) hx hy hr).1
  simpa only [toReal_eq, Rat.cast_mul] using this

/-- **`tl.fma` on `float32` with a finite result**: within `2^-24·|x·y + z| + 2^-150`. -/
theorem NaNEq.fma_err_f32_of_isFinite {x y z r : F32} (h : NaNEq (fma x y z) r)
    (hx : x.isFinite = true) (hy : y.isFinite = true) (hz : z.isFinite = true)
    (hr : r.isFinite = true) :
    |r.toReal - (x.toReal * y.toReal + z.toReal)| ≤
      (2 : ℝ) ^ (-24 : ℤ) * |x.toReal * y.toReal + z.toReal| + (2 : ℝ) ^ (-150 : ℤ) := by
  have := f32_real (h.fma_err_of_isFinite Format.binary32_regular (by decide) hx hy hz hr).1
  simpa only [toReal_eq, Rat.cast_add, Rat.cast_mul] using this

/-- **`x.to(tl.bfloat16)` of a `float32` with a finite result** (no room hypothesis): within
`2^-8·|x| + 2^-134`. -/
theorem NaNEq.cvt_err_f32_bf16_of_isFinite {x : F32} {r : BF16} (h : NaNEq (cvtWith .rn x) r)
    (hx : x.isFinite = true) (hr : r.isFinite = true) :
    |r.toReal - x.toReal| ≤ (2 : ℝ) ^ (-8 : ℤ) * |x.toReal| + (2 : ℝ) ^ (-134 : ℤ) := by
  have h1 := (h.cvt_err_of_isFinite Format.bfloat16_regular (by decide) hx hr).1
  have h' : ((|r.toRat - x.toRat| : ℚ) : ℝ) ≤
      ((|x.toRat| * Format.bfloat16.u + Format.bfloat16.eta : ℚ) : ℝ) := by exact_mod_cast h1
  push_cast at h'
  rw [Format.bfloat16_u_real, Format.bfloat16_eta_real] at h'
  simp only [toReal_eq]
  linarith [mul_comm |(x.toRat : ℝ)| ((2 : ℝ) ^ (-8 : ℤ))]

/-- **`x.to(tl.float16)` of a `float32` with a finite result** (no room hypothesis): within
`2^-11·|x| + 2^-25`. -/
theorem NaNEq.cvt_err_f32_f16_of_isFinite {x : F32} {r : F16} (h : NaNEq (cvtWith .rn x) r)
    (hx : x.isFinite = true) (hr : r.isFinite = true) :
    |r.toReal - x.toReal| ≤ (2 : ℝ) ^ (-11 : ℤ) * |x.toReal| + (2 : ℝ) ^ (-25 : ℤ) := by
  have h1 := (h.cvt_err_of_isFinite Format.binary16_regular (by decide) hx hr).1
  have h' : ((|r.toRat - x.toRat| : ℚ) : ℝ) ≤
      ((|x.toRat| * Format.binary16.u + Format.binary16.eta : ℚ) : ℝ) := by exact_mod_cast h1
  push_cast at h'
  rw [Format.binary16_u_real, Format.binary16_eta_real] at h'
  simp only [toReal_eq]
  linarith [mul_comm |(x.toRat : ℝ)| ((2 : ℝ) ^ (-11 : ℤ))]

/-! ## Never a NaN -/

/-- A rounding to nearest, as a value, is not a NaN (a format with infinities). -/
private theorem isNaN_ofPat_roundRat (hf : f.Regular) (hs : f.specials = .ieee) (zs : Bool) (q : ℚ) :
    (ofPat (f.roundRat .rn false zs q) : FloatV f).isNaN = false := by
  rw [isNaN_ofPat (Format.roundRat_rn_lt hf (by rw [hs]; decide) zs q)]
  exact Format.isNaN_roundRat_rn hf hs zs q

/-- **`x + y` of finite operands is not a NaN** (a format with infinities). -/
theorem isNaN_add_of_isFinite (hf : f.Regular) (hs : f.specials = .ieee) {x y : FloatV f}
    (hx : x.isFinite = true) (hy : y.isFinite = true) : (add x y).isNaN = false := by
  unfold add; rw [Format.add_of_finite .rn hx hy]; exact isNaN_ofPat_roundRat hf hs _ _

/-- **`x - y` of finite operands is not a NaN** (a format with infinities). -/
theorem isNaN_sub_of_isFinite (hf : f.Regular) (hs : f.specials = .ieee) {x y : FloatV f}
    (hx : x.isFinite = true) (hy : y.isFinite = true) : (sub x y).isNaN = false := by
  unfold sub; rw [Format.sub_of_finite .rn hx hy]; exact isNaN_ofPat_roundRat hf hs _ _

/-- **`x * y` of finite operands is not a NaN** (a format with infinities). -/
theorem isNaN_mul_of_isFinite (hf : f.Regular) (hs : f.specials = .ieee) {x y : FloatV f}
    (hx : x.isFinite = true) (hy : y.isFinite = true) : (mul x y).isNaN = false := by
  unfold mul; rw [Format.mul_of_finite .rn hx hy]; exact isNaN_ofPat_roundRat hf hs _ _

/-- **A conversion to nearest of a finite value is not a NaN** (the target has infinities): it
is finite or an infinity, so a store of it is exact up to NaN payload. -/
theorem isNaN_cvt_of_isFinite {g : Format} (hg : g.Regular) (hs : g.specials = .ieee)
    {x : FloatV f} (hx : x.isFinite = true) : (cvt x : FloatV g).isNaN = false := by
  unfold cvt; rw [Format.cvt_of_finite g .rn false hx]; exact isNaN_ofPat_roundRat hg hs _ _

/-! ## A fusable addition with a wider room -/

/-- **A fusable addition with the wide room** `|x + y| + u·(|x| + |y|) + 2η ≤ maxVal` (in place of
`AddRel.err`'s `|x| + |y| ≤ maxVal/2 − 2η`; operands near `maxVal/2` each may pass): finite and
within `3u·(|x| + |y|) + 4η` of `x + y`. -/
theorem AddRel.err_wide (hf : f.Regular) (hs : f.specials ≠ .finite) (hu : f.u ≤ 1 / 16)
    {fusion : Bool} {x y r : FloatV f} (h : AddRel fusion x y r) (hx : x.isFinite = true)
    (hy : y.isFinite = true)
    (hM : |x.toRat + y.toRat| + f.u * (|x.toRat| + |y.toRat|) + 2 * f.eta ≤ f.maxVal) :
    r.isFinite = true ∧
      |r.toRat - (x.toRat + y.toRat)| ≤ 3 * f.u * (|x.toRat| + |y.toRat|) + 4 * f.eta := by
  have hu0 := Format.u_nonneg (f := f)
  have he0 := Format.eta_nonneg (f := f)
  have hS0 : 0 ≤ |x.toRat| + |y.toRat| := by positivity
  have hxy : |x.toRat + y.toRat| ≤ |x.toRat| + |y.toRat| := abs_add_le _ _
  have hxyM : |x.toRat + y.toRat| ≤ f.maxVal := by
    have h1 : 0 ≤ f.u * (|x.toRat| + |y.toRat|) := mul_nonneg hu0 hS0
    linarith
  rcases h with hne | ⟨-, ⟨p, q, hp, hq, hpq_eq, z, hr⟩ | ⟨p, -, hyi, -⟩ | ⟨q, -, hxi, -⟩⟩
  · obtain ⟨hfin, herr⟩ := add_err hf hx hy hxyM
    rw [hne.eq (isFinite_iff.mp hfin).1]
    refine ⟨hfin, herr.trans ?_⟩
    nlinarith [mul_le_mul_of_nonneg_right hxy hu0]
  · have ep := RoundsTo.err hf hs hp hx
    have eq := RoundsTo.err hf hs hq hy
    have hpq : |p + q| ≤ (1 + f.u) * (|x.toRat| + |y.toRat|) + 2 * f.eta := by
      have h1 := abs_sub_abs_le_abs_sub p x.toRat
      have h2 := abs_sub_abs_le_abs_sub q y.toRat
      have := abs_add_le p q
      nlinarith
    have hpqM : |p + q| ≤ f.maxVal := by
      rcases hpq_eq with hpx' | hqy'
      · have h1 : |p + q| ≤ |x.toRat + y.toRat| + |q - y.toRat| := by
          have e : p + q = (x.toRat + y.toRat) + (q - y.toRat) := by rw [hpx']; ring
          rw [e]; exact abs_add_le _ _
        have h2 : f.u * |y.toRat| ≤ f.u * (|x.toRat| + |y.toRat|) :=
          mul_le_mul_of_nonneg_left (by linarith [abs_nonneg x.toRat]) hu0
        linarith [mul_comm |y.toRat| f.u]
      · have h1 : |p + q| ≤ |x.toRat + y.toRat| + |p - x.toRat| := by
          have e : p + q = (x.toRat + y.toRat) + (p - x.toRat) := by rw [hqy']; ring
          rw [e]; exact abs_add_le _ _
        have h2 : f.u * |x.toRat| ≤ f.u * (|x.toRat| + |y.toRat|) :=
          mul_le_mul_of_nonneg_left (by linarith [abs_nonneg y.toRat]) hu0
        linarith [mul_comm |x.toRat| f.u]
    obtain ⟨hfin, herr⟩ := ofPat_roundRat_err hf false z hpqM
    rw [hr.eq (isFinite_iff.mp hfin).1]
    refine ⟨hfin, ?_⟩
    have e : (ofPat (f.roundRat .rn false z (p + q)) : FloatV f).toRat - (x.toRat + y.toRat) =
        ((ofPat (f.roundRat .rn false z (p + q)) : FloatV f).toRat - (p + q)) +
          (p - x.toRat) + (q - y.toRat) := by ring
    rw [e]
    have t1 := abs_add_le (((ofPat (f.roundRat .rn false z (p + q)) : FloatV f).toRat - (p + q)) +
      (p - x.toRat)) (q - y.toRat)
    have t2 := abs_add_le ((ofPat (f.roundRat .rn false z (p + q)) : FloatV f).toRat - (p + q))
      (p - x.toRat)
    have hb : |p + q| * f.u ≤ ((1 + f.u) * (|x.toRat| + |y.toRat|) + 2 * f.eta) * f.u :=
      mul_le_mul_of_nonneg_right hpq hu0
    nlinarith [mul_nonneg hu0 hS0, mul_nonneg (mul_nonneg hu0 hu0) hS0, mul_nonneg hu0 he0]
  · exfalso; rw [(isFinite_iff.mp hy).2] at hyi; cases hyi
  · exfalso; rw [(isFinite_iff.mp hx).2] at hxi; cases hxi

/-- **`AddRel.err_wide` on real values**: room `|x + y| + u·(|x| + |y|) + 2η ≤ maxVal`; finite,
within `3u·(|x| + |y|) + 4η` of `x + y`. -/
theorem AddRel.err_wide_real (hf : f.Regular) (hs : f.specials ≠ .finite) (hu : f.u ≤ 1 / 16)
    {fusion : Bool} {x y r : FloatV f} (h : AddRel fusion x y r) (hx : x.isFinite = true)
    (hy : y.isFinite = true)
    (hM : |x.toReal + y.toReal| + (f.u : ℝ) * (|x.toReal| + |y.toReal|) + 2 * (f.eta : ℝ) ≤
      (f.maxVal : ℝ)) :
    r.isFinite = true ∧
      |r.toReal - (x.toReal + y.toReal)| ≤
        3 * (f.u : ℝ) * (|x.toReal| + |y.toReal|) + 4 * (f.eta : ℝ) := by
  have hM' : |x.toRat + y.toRat| + f.u * (|x.toRat| + |y.toRat|) + 2 * f.eta ≤ f.maxVal := by
    unfold toReal at hM; exact_mod_cast hM
  obtain ⟨h1, h2⟩ := AddRel.err_wide hf hs hu h hx hy hM'
  refine ⟨h1, ?_⟩
  unfold toReal; exact_mod_cast h2

/-- **A fusable `float32` addition with room `maxVal/2 − 2η`** (`|x| + |y|` in real numbers, up to
about `2^127`, beyond `AddRel.err_f32`'s `2^126`): finite, within
`3·2^-24·(|x| + |y|) + 2^-148`. -/
theorem AddRel.err_f32_wide {fusion : Bool} {x y r : F32} (h : AddRel fusion x y r)
    (hx : x.isFinite = true) (hy : y.isFinite = true)
    (hmax : |x.toReal| + |y.toReal| ≤
      ((Format.binary32.maxVal : ℚ) : ℝ) / 2 - 2 * ((Format.binary32.eta : ℚ) : ℝ)) :
    r.isFinite = true ∧ |r.toReal - (x.toReal + y.toReal)| ≤
      3 * (2 : ℝ) ^ (-24 : ℤ) * (|x.toReal| + |y.toReal|) + (2 : ℝ) ^ (-148 : ℤ) := by
  have hu : Format.binary32.u ≤ 1 / 16 := by rw [Format.binary32_u]; norm_num
  obtain ⟨h1, h2⟩ := AddRel.err_real Format.binary32_regular (by decide) hu h hx hy hmax
  rw [Format.binary32_u_real, Format.binary32_eta_real] at h2
  refine ⟨h1, h2.trans (le_of_eq ?_)⟩
  norm_num

end FloatV

end TVA
