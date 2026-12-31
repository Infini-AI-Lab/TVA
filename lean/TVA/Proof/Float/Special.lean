import TVA.Proof.Float.Finite

/-!
# Congruences up to NaN payload, exact zeros, `−∞` as an operand

* **Congruences.** The IEEE operations give equal results (up to NaN payload) on operands equal up
  to NaN payload: `NaNEq.add_congr`, `sub_congr`, `mul_congr`, `fma_congr`, `divRn_congr`,
  `cvtWith_congr`, `cvt_congr` (a NaN operand gives the canonical NaN in every case).
* **A finite value rounds to itself**: `Format.roundRat_toRat_of_isFinite` (any rounding, any
  zero sign).
* **Adding a zero is exact**: `FloatV.add_zero_left_exact`, `add_zero_right_exact` (a finite
  operand of value `0`, the other finite: the sum is the other operand's value), and from the
  `Safe` rule's `NaNEq`, `NaNEq.add_zero_left` (`+0 + x`), `NaNEq.add_zero_right` (`x + +0`).
* **The `float32` constant `0.0`** (`litF32 (ofPat 0)`, `+0` by `litF32_ofPat_zero`):
  `isFinite_litF32_zero`, `isNaN_litF32_zero`, `toRat_litF32_zero`, `toReal_litF32_zero`.
* **Conversions of `+0`**: `FloatRel.zero_of_std` (between standard formats, every allowed
  result of `+0` is `+0`), `ConvRel.f32_bf16_zero`, `ConvRel.f32_f16_zero`.
* **`−∞` as an operand** (a format with infinities, the others finite): `FloatV.add_negInf_right`
  (`x + (−∞) = −∞`, beside `add_negInf_left`), `FloatV.fma_negInf` (`fma x y (−∞) = −∞`).
-/
namespace TVA

namespace Format

variable {f : Format}

/-- **A finite value rounds to itself** (any mode, saturation and zero sign): rounding its exact
value gives a finite pattern with the same value. -/
theorem roundRat_toRat_of_isFinite (hf : f.Regular) (rnd : RoundMode) (sat zs : Bool) {n : ℕ}
    (hn : f.isFinite n = true) :
    f.roundRat rnd sat zs (f.toRat n) < 2 ^ f.width ∧
      f.isFinite (f.roundRat rnd sat zs (f.toRat n)) = true ∧
      f.toRat (f.roundRat rnd sat zs (f.toRat n)) = f.toRat n := by
  by_cases h0 : f.toRat n = 0
  · rw [h0]; exact roundRat_zero_spec hf
  · have hw : Wider f f := ⟨le_rfl, le_rfl, le_rfl⟩
    have e : f.roundRat rnd sat zs (f.toRat n) = f.roundRat rnd sat (f.sign n) (f.toRat n) := by
      rw [roundRat_of_ne h0, roundRat_of_ne h0]
    rw [e]
    obtain ⟨h1, h2⟩ := roundRat_of_wider hf hf hw rnd sat hn
    exact ⟨(roundRat_spec hf rnd sat _ h0 (abs_toRat_le_maxVal hf hn)).1, h1, h2⟩

end Format

namespace FloatV

variable {f : Format}

/-! ## Congruences up to NaN payload -/

/-- **`x + y` respects `NaNEq`**: operands equal up to NaN payload give sums equal up to NaN
payload (a NaN operand gives the canonical NaN). -/
theorem NaNEq.add_congr {a a' b b' : FloatV f} (ha : NaNEq a a') (hb : NaNEq b b') :
    NaNEq (add a b) (add a' b') := by
  rcases ha with rfl | ⟨ha, ha'⟩
  · rcases hb with rfl | ⟨hb, hb'⟩
    · exact Or.inl rfl
    · left
      simp only [isNaN] at hb hb'
      simp only [add, Format.add, hb, hb', Bool.or_true, ite_true]
  · left
    simp only [isNaN] at ha ha'
    simp only [add, Format.add, ha, ha', Bool.true_or, ite_true]

/-- **`x - y` respects `NaNEq`**. -/
theorem NaNEq.sub_congr {a a' b b' : FloatV f} (ha : NaNEq a a') (hb : NaNEq b b') :
    NaNEq (sub a b) (sub a' b') := by
  rcases ha with rfl | ⟨ha, ha'⟩
  · rcases hb with rfl | ⟨hb, hb'⟩
    · exact Or.inl rfl
    · left
      simp only [isNaN] at hb hb'
      simp only [sub, Format.sub, Format.add, Format.isNaN_neg, hb, hb', Bool.or_true, ite_true]
  · left
    simp only [isNaN] at ha ha'
    simp only [sub, Format.sub, Format.add, ha, ha', Bool.true_or, ite_true]

/-- **`x * y` respects `NaNEq`**. -/
theorem NaNEq.mul_congr {a a' b b' : FloatV f} (ha : NaNEq a a') (hb : NaNEq b b') :
    NaNEq (mul a b) (mul a' b') := by
  rcases ha with rfl | ⟨ha, ha'⟩
  · rcases hb with rfl | ⟨hb, hb'⟩
    · exact Or.inl rfl
    · left
      simp only [isNaN] at hb hb'
      simp only [mul, Format.mul, hb, hb', Bool.or_true, ite_true]
  · left
    simp only [isNaN] at ha ha'
    simp only [mul, Format.mul, ha, ha', Bool.true_or, ite_true]

/-- **`x / y` (`tl.div_rn`) respects `NaNEq`**. -/
theorem NaNEq.divRn_congr {a a' b b' : FloatV f} (ha : NaNEq a a') (hb : NaNEq b b') :
    NaNEq (divRn a b) (divRn a' b') := by
  rcases ha with rfl | ⟨ha, ha'⟩
  · rcases hb with rfl | ⟨hb, hb'⟩
    · exact Or.inl rfl
    · left
      simp only [isNaN] at hb hb'
      simp only [divRn, Format.div, hb, hb', Bool.or_true, ite_true]
  · left
    simp only [isNaN] at ha ha'
    simp only [divRn, Format.div, ha, ha', Bool.true_or, ite_true]

/-- **`tl.fma(x, y, z)` respects `NaNEq`**. -/
theorem NaNEq.fma_congr {a a' b b' c c' : FloatV f} (ha : NaNEq a a') (hb : NaNEq b b')
    (hc : NaNEq c c') : NaNEq (fma a b c) (fma a' b' c') := by
  rcases ha with rfl | ⟨ha, ha'⟩
  · rcases hb with rfl | ⟨hb, hb'⟩
    · rcases hc with rfl | ⟨hc, hc'⟩
      · exact Or.inl rfl
      · left
        simp only [isNaN] at hc hc'
        simp only [fma, Format.fma, hc, hc', Bool.or_true, ite_true]
    · left
      simp only [isNaN] at hb hb'
      simp only [fma, Format.fma, hb, hb', Bool.or_true, Bool.true_or, ite_true]
  · left
    simp only [isNaN] at ha ha'
    simp only [fma, Format.fma, ha, ha', Bool.true_or, ite_true]

/-- **A conversion (`cvtWith rnd`) respects `NaNEq`**: every NaN converts to `g`'s canonical
NaN. -/
theorem NaNEq.cvtWith_congr {g : Format} (rnd : RoundMode) {x x' : FloatV f} (h : NaNEq x x') :
    NaNEq (cvtWith rnd x : FloatV g) (cvtWith rnd x' : FloatV g) := by
  rcases h with rfl | ⟨hx, hx'⟩
  · exact Or.inl rfl
  · left
    simp only [isNaN] at hx hx'
    simp only [cvtWith, Format.cvt, hx, hx', ite_true]

/-- **A conversion to nearest (`cvt`) respects `NaNEq`**. -/
theorem NaNEq.cvt_congr {g : Format} {x x' : FloatV f} (h : NaNEq x x') :
    NaNEq (cvt x : FloatV g) (cvt x' : FloatV g) :=
  NaNEq.cvtWith_congr .rn h

/-! ## Adding a zero -/

/-- **A zero plus a finite `y` is exactly `y`'s value** (`x` finite of value `0`, either sign):
the sum is finite with `y`'s value. -/
theorem add_zero_left_exact (hf : f.Regular) {x y : FloatV f} (hx : x.isFinite = true)
    (hy : y.isFinite = true) (hx0 : x.toRat = 0) :
    (add x y).isFinite = true ∧ (add x y).toRat = y.toRat := by
  have hx0' : f.toRat x.pat = 0 := hx0
  unfold add; rw [Format.add_of_finite .rn hx hy, hx0', zero_add]
  obtain ⟨hlt, h1, h2⟩ := Format.roundRat_toRat_of_isFinite hf .rn false
    (f.sign x.pat && f.sign y.pat) hy
  rw [isFinite_ofPat hlt, toRat_ofPat hlt]; exact ⟨h1, h2⟩

/-- **A finite `x` plus a zero is exactly `x`'s value** (`y` finite of value `0`). -/
theorem add_zero_right_exact (hf : f.Regular) {x y : FloatV f} (hx : x.isFinite = true)
    (hy : y.isFinite = true) (hy0 : y.toRat = 0) :
    (add x y).isFinite = true ∧ (add x y).toRat = x.toRat := by
  have hy0' : f.toRat y.pat = 0 := hy0
  unfold add; rw [Format.add_of_finite .rn hx hy, hy0', add_zero]
  obtain ⟨hlt, h1, h2⟩ := Format.roundRat_toRat_of_isFinite hf .rn false
    (f.sign x.pat && f.sign y.pat) hx
  rw [isFinite_ofPat hlt, toRat_ofPat hlt]; exact ⟨h1, h2⟩

/-- **`tl.add` of `+0` and a finite `x`** (from its `NaNEq`): finite, exactly `x`'s value. -/
theorem NaNEq.add_zero_left (hf : f.Regular) {x r : FloatV f} (h : NaNEq (add (ofPat 0) x) r)
    (hx : x.isFinite = true) : r.isFinite = true ∧ r.toRat = x.toRat := by
  obtain ⟨h1, h2⟩ := add_zero_left_exact hf (isFinite_ofPat_zero hf) hx toRat_ofPat_zero
  rw [h.eq_of_isFinite h1]; exact ⟨h1, h2⟩

/-- **`tl.add` of a finite `x` and `+0`** (from its `NaNEq`): finite, exactly `x`'s value. -/
theorem NaNEq.add_zero_right (hf : f.Regular) {x r : FloatV f} (h : NaNEq (add x (ofPat 0)) r)
    (hx : x.isFinite = true) : r.isFinite = true ∧ r.toRat = x.toRat := by
  obtain ⟨h1, h2⟩ := add_zero_right_exact hf hx (isFinite_ofPat_zero hf) toRat_ofPat_zero
  rw [h.eq_of_isFinite h1]; exact ⟨h1, h2⟩

/-! ## The `float32` constant `0.0` -/

/-- The `float32` constant `0.0` (`litF32 (ofPat 0)`) is finite. -/
theorem isFinite_litF32_zero : (litF32 (ofPat 0) : F32).isFinite = true := by
  rw [litF32_ofPat_zero]; exact isFinite_zero_f32

/-- The `float32` constant `0.0` is not a NaN. -/
theorem isNaN_litF32_zero : (litF32 (ofPat 0) : F32).isNaN = false := by
  rw [litF32_ofPat_zero]; exact isNaN_ofPat_zero Format.binary32_regular

/-- The `float32` constant `0.0` has the value `0`. -/
theorem toRat_litF32_zero : (litF32 (ofPat 0) : F32).toRat = 0 := by
  rw [litF32_ofPat_zero]; exact toRat_ofPat_zero

/-- The `float32` constant `0.0` has the real value `0`. -/
theorem toReal_litF32_zero : (litF32 (ofPat 0) : F32).toReal = 0 := by
  rw [litF32_ofPat_zero]; exact toReal_ofPat_zero

/-! ## `−∞` as an operand -/

/-- **`x + (−∞) = −∞`** for finite `x` (a format with infinities). -/
theorem add_negInf_right (hs : f.specials = .ieee) {x : FloatV f} (hx : x.isFinite = true) :
    add x negInf = negInf := by
  have hxn := isFinite_iff.mp hx
  unfold add Format.add
  have h1 : f.isNaN (negInf : FloatV f).pat = false := negInf_isNaN hs
  have h2 : f.isInf (negInf : FloatV f).pat = true := negInf_isInf hs
  have h3 : f.isNaN x.pat = false := hxn.1
  have h4 : f.isInf x.pat = false := hxn.2
  simp only [h1, h2, h3, h4, Bool.or_false, Bool.false_eq_true, ite_false, ite_true]
  unfold Format.infPat; rw [hs]
  have := negInf_sign (f := f); unfold sign at this; rw [this]
  rfl

/-- **`tl.fma(x, y, −∞) = −∞`** for finite `x`, `y` (a format with infinities). -/
theorem fma_negInf (hs : f.specials = .ieee) {x y : FloatV f} (hx : x.isFinite = true)
    (hy : y.isFinite = true) : fma x y negInf = negInf := by
  have hxn := isFinite_iff.mp hx
  have hyn := isFinite_iff.mp hy
  unfold fma Format.fma
  have h1 : f.isNaN (negInf : FloatV f).pat = false := negInf_isNaN hs
  have h2 : f.isInf (negInf : FloatV f).pat = true := negInf_isInf hs
  have h3 : f.isNaN x.pat = false := hxn.1
  have h4 : f.isInf x.pat = false := hxn.2
  have h5 : f.isNaN y.pat = false := hyn.1
  have h6 : f.isInf y.pat = false := hyn.2
  simp only [h3, h4, h5, h6, h1, h2, Bool.or_false, Bool.false_eq_true, ite_false, ite_true]
  unfold Format.infPat; rw [hs]
  have := negInf_sign (f := f); unfold sign at this; rw [this]
  rfl

end FloatV

namespace FloatRel

variable {P : Platform} {f g : Format}

/-- **A conversion of `+0` between standard formats is `+0`** (every result `FloatRel`
allows). -/
theorem zero_of_std (hf : f.Std) (hg : g.Std) {r : FloatV g}
    (h : FloatRel P f g (FloatV.ofPat 0) r) : r = FloatV.ofPat 0 := by
  by_cases hfg : f = g
  · subst hfg; exact self_iff.mp h
  · have h' := (iff_of_std hf hg hfg).mp h
    rw [FloatV.cvt_ofPat_zero hf.regular] at h'
    exact h'.eq (FloatV.isNaN_ofPat_zero hg.regular)

end FloatRel

namespace ConvRel

variable {P : Platform}

/-- **`x.to(tl.bfloat16)` of the `float32` `+0`** is `+0` (every allowed result). -/
theorem f32_bf16_zero {r : BF16} (h : ConvRel P .f32 .bf16 (FloatV.ofPat 0 : F32) r) :
    r = FloatV.ofPat 0 :=
  FloatRel.zero_of_std Format.binary32_std Format.bfloat16_std h

/-- **`x.to(tl.float16)` of the `float32` `+0`** is `+0` (every allowed result). -/
theorem f32_f16_zero {r : F16} (h : ConvRel P .f32 .f16 (FloatV.ofPat 0 : F32) r) :
    r = FloatV.ofPat 0 :=
  FloatRel.zero_of_std Format.binary32_std Format.binary16_std h

end ConvRel

end TVA
