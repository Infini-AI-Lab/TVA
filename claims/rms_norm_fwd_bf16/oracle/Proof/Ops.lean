import TVA.Proof

/-!
# `rms_norm_fwd_bf16`: one `float32` operation at a time

The operations the walk meets, as the `Safe` rules give them, with the error of each on real
values: an IEEE product (`mul32`), the exact widening of a `bfloat16` (`widen16`), the rounding of
a `float32` to `bfloat16` (`cvt16`), a fusable addition (`addc32`), the device's division
(`div32`, `Device.DivFull`) and `tl.math.rsqrt` (`rsqrt32`, `Device.RsqrtF32`), the conversion of
the row length to `float32` (`itof32`) and the host's `float32` of `eps` (`host32`).
-/

namespace Claims.RmsNormFwd

open TVA

/-- `2^127 ≤ maxVal` of `float32`. -/
theorem maxVal32_ge : (2 : ℝ) ^ (127 : ℤ) ≤ ((Format.binary32.maxVal : ℚ) : ℝ) := by
  rw [Format.binary32_maxVal_real]; norm_num

/-- `2^127 ≤ maxVal` of `bfloat16`. -/
theorem maxVal16_ge : (2 : ℝ) ^ (127 : ℤ) ≤ ((Format.bfloat16.maxVal : ℚ) : ℝ) := by
  rw [Format.bfloat16_maxVal]; push_cast; norm_num

/-- A `float32` product with room: finite, within `2^-24·|x·y| + 2^-150`. -/
theorem mul32 {x y r : F32} (h : FloatV.NaNEq (FloatV.mul x y) r) (hx : x.isFinite = true)
    (hy : y.isFinite = true) (hmax : |x.toReal * y.toReal| ≤ (2 : ℝ) ^ (127 : ℤ)) :
    r.isFinite = true ∧
      |r.toReal - x.toReal * y.toReal| ≤ (2 : ℝ) ^ (-24 : ℤ) * |x.toReal * y.toReal| +
        (2 : ℝ) ^ (-150 : ℤ) := by
  obtain ⟨h1, h2⟩ := FloatV.mul_err_real Format.binary32_regular hx hy (hmax.trans maxVal32_ge)
  obtain ⟨h3, -, h5⟩ := h.exact_of_isFinite h1
  rw [Format.binary32_u_real, Format.binary32_eta_real] at h2
  refine ⟨h3, ?_⟩
  rw [h5]; linarith

/-- The widening of a finite `bfloat16` to `float32` is exact. -/
theorem widen16 {b : BF16} {x : F32} (h : FloatV.NaNEq (FloatV.cvtWith .rn b) x)
    (hb : b.isFinite = true) :
    x.isFinite = true ∧ x.toReal = b.toReal := by
  obtain ⟨h1, h2, h3⟩ := FloatV.cvt_bf16_f32_exact hb
  rw [FloatV.cvtWith_rn] at h
  obtain ⟨h4, -, h6⟩ := h.exact_of_isFinite h1
  exact ⟨h4, by rw [h6, h3]⟩

/-- The rounding of a `float32` with room to `bfloat16`: finite, within `2^-8·|x| + 2^-134`. -/
theorem cvt16 {x : F32} {c : BF16} (h : FloatV.NaNEq (FloatV.cvtWith .rn x) c)
    (hx : x.isFinite = true) (hmax : |x.toReal| ≤ (2 : ℝ) ^ (127 : ℤ)) :
    c.isFinite = true ∧ |c.toReal - x.toReal| ≤ (2 : ℝ) ^ (-8 : ℤ) * |x.toReal| + (2 : ℝ) ^ (-134 : ℤ) := by
  obtain ⟨h1, h2⟩ := FloatV.cvt_err_real (g := Format.bfloat16) Format.bfloat16_regular hx
    (hmax.trans maxVal16_ge)
  rw [FloatV.cvtWith_rn] at h
  obtain ⟨h3, -, h5⟩ := h.exact_of_isFinite h1
  have hu : ((Format.bfloat16.u : ℚ) : ℝ) = (2 : ℝ) ^ (-8 : ℤ) := by
    rw [Format.bfloat16_u]; push_cast; rfl
  have he : ((Format.bfloat16.eta : ℚ) : ℝ) = (2 : ℝ) ^ (-134 : ℤ) := by
    rw [Format.bfloat16_eta]; push_cast; rfl
  rw [hu, he] at h2
  refine ⟨h3, ?_⟩
  rw [h5]; linarith

/-- `+0` of `float32` is finite with value `0`. -/
theorem zero32 : (FloatV.ofPat 0 : F32).isFinite = true ∧ (FloatV.ofPat 0 : F32).toReal = 0 :=
  ⟨by decide, by rw [FloatV.toReal_eq]; have : (FloatV.ofPat 0 : F32).toRat = 0 := by decide +kernel
                 rw [this]; norm_num⟩

/-- `+0` of `bfloat16` is finite with value `0`. -/
theorem zero16 : (FloatV.ofPat 0 : BF16).isFinite = true ∧ (FloatV.ofPat 0 : BF16).toReal = 0 :=
  ⟨by decide, by rw [FloatV.toReal_eq]; have : (FloatV.ofPat 0 : BF16).toRat = 0 := by decide +kernel
                 rw [this]; norm_num⟩

/-- A fusable `float32` addition with room: finite, within `3·2^-24·(|x| + |y|) + 2^-148`. -/
theorem addc32 {fusion : Bool} {x y r : F32} (h : AddRel fusion x y r) (hx : x.isFinite = true)
    (hy : y.isFinite = true) (hmax : |x.toReal| + |y.toReal| ≤ (2 : ℝ) ^ (126 : ℤ)) :
    r.isFinite = true ∧
      |r.toReal - (x.toReal + y.toReal)| ≤
        3 * (2 : ℝ) ^ (-24 : ℤ) * (|x.toReal| + |y.toReal|) + (2 : ℝ) ^ (-148 : ℤ) := by
  have hu : Format.binary32.u ≤ 1 / 16 := by rw [Format.binary32_u]; norm_num
  have hM : |x.toRat| + |y.toRat| ≤ Format.binary32.maxVal / 2 - 2 * Format.binary32.eta := by
    have h1 : ((|x.toRat| + |y.toRat| : ℚ) : ℝ) ≤ (2 : ℝ) ^ (126 : ℤ) := by
      push_cast; simpa only [FloatV.toReal_eq] using hmax
    have h2 : (2 : ℚ) ^ (126 : ℤ) ≤ Format.binary32.maxVal / 2 - 2 * Format.binary32.eta := by
      rw [Format.binary32_maxVal, Format.binary32_eta]; norm_num
    have h3 : |x.toRat| + |y.toRat| ≤ (2 : ℚ) ^ (126 : ℤ) := by exact_mod_cast h1
    exact h3.trans h2
  obtain ⟨h1, h2⟩ := FloatV.AddRel.err Format.binary32_regular (by decide) hu h hx hy hM
  refine ⟨h1, ?_⟩
  rw [Format.binary32_u, Format.binary32_eta] at h2
  have h3 : ((|r.toRat - (x.toRat + y.toRat)| : ℚ) : ℝ) ≤
      ((3 * (2 : ℚ) ^ (-24 : ℤ) * (|x.toRat| + |y.toRat|) + 4 * (2 : ℚ) ^ (-150 : ℤ) : ℚ) : ℝ) := by
    exact_mod_cast h2
  push_cast at h3
  simp only [FloatV.toReal_eq]
  have h4 : (4 : ℝ) * (2 : ℝ) ^ (-150 : ℤ) = (2 : ℝ) ^ (-148 : ℤ) := by norm_num
  linarith

/-- The device's `float32` division (`Device.DivFull`) on real values: finite, within
`2^-22·|x/y| + 2^-148`, for a quotient at most `2^126`. -/
theorem div32 {P : Platform} (hdiv : Device.DivFull P) {x y r : F32} (h : P.div .binary32 x y r)
    (hx : x.isFinite = true) (hy : y.isFinite = true) (hy0 : y.toReal ≠ 0)
    (hq : |x.toReal / y.toReal| ≤ (2 : ℝ) ^ (126 : ℤ)) :
    r.isFinite = true ∧
      |r.toReal - x.toReal / y.toReal| ≤
        (2 : ℝ) ^ (-22 : ℤ) * |x.toReal / y.toReal| + (2 : ℝ) ^ (-148 : ℤ) := by
  have hy0' : y.toRat ≠ 0 := by
    intro h0; apply hy0; rw [FloatV.toReal_eq, h0]; simp
  have hq' : |x.toRat / y.toRat| ≤ (2 : ℚ) ^ (126 : ℤ) := by
    have e : ((|x.toRat / y.toRat| : ℚ) : ℝ) = |x.toReal / y.toReal| := by
      rw [FloatV.toReal_eq, FloatV.toReal_eq]; push_cast; rfl
    have e2 : (((2 : ℚ) ^ (126 : ℤ) : ℚ) : ℝ) = (2 : ℝ) ^ (126 : ℤ) := by push_cast; norm_num
    have h1 : ((|x.toRat / y.toRat| : ℚ) : ℝ) ≤ (((2 : ℚ) ^ (126 : ℤ) : ℚ) : ℝ) := by
      rw [e, e2]; exact hq
    exact_mod_cast h1
  obtain ⟨h1, h2⟩ := hdiv x y r h hx hy hy0' (le_of_le_of_eq hq' (by norm_num))
  refine ⟨h1, ?_⟩
  have h3 : ((|r.toRat - x.toRat / y.toRat| : ℚ) : ℝ) ≤
      ((((2 : ℚ) ^ (-22 : ℤ)) * |x.toRat / y.toRat| + (2 : ℚ) ^ (-148 : ℤ) : ℚ) : ℝ) := by
    exact_mod_cast h2
  push_cast at h3
  simpa only [FloatV.toReal_eq] using h3

/-- `tl.math.rsqrt` on `float32` (`Device.RsqrtF32`) on real values: for a finite `x ≥ 2^-126`
with room, the result is finite, within `2^-22/√x + 2^-149` of `1/√x`. -/
theorem rsqrt32 {P : Platform} (hrs : Device.RsqrtF32 P) {x r : F32}
    (h : P.math .rsqrt .binary32 x r) (hx : x.isFinite = true)
    (hlo : (2 : ℝ) ^ (-126 : ℤ) ≤ x.toReal)
    (hroom : (1 + (2 : ℝ) ^ (-22 : ℤ)) * (1 / Real.sqrt x.toReal) + (2 : ℝ) ^ (-149 : ℤ) ≤
      (2 : ℝ) ^ (127 : ℤ)) :
    r.isFinite = true ∧
      |r.toReal - 1 / Real.sqrt x.toReal| ≤
        (2 : ℝ) ^ (-22 : ℤ) * (1 / Real.sqrt x.toReal) + (2 : ℝ) ^ (-149 : ℤ) := by
  obtain ⟨ref, href, hacc⟩ := hrs
  simp only [MathFn.ref, Option.some.injEq] at href
  subst href
  have hpos : 0 < x.toReal := lt_of_lt_of_le (by positivity) hlo
  have hs : 0 ≤ 1 / Real.sqrt x.toReal := by positivity
  have hroom' : (1 + (2 : ℝ) ^ (-22 : ℤ)) * |1 / Real.sqrt x.toReal| + (2 : ℝ) ^ (-149 : ℤ) ≤
      ((Format.binary32.maxVal : ℚ) : ℝ) := by
    rw [abs_of_nonneg hs]; exact hroom.trans maxVal32_ge
  obtain ⟨h1, h2⟩ := hacc x r h hx (Set.mem_Ici.mpr hlo) (Set.mem_Ioi.mpr hpos) hroom'
  rw [abs_of_nonneg hs] at h2
  exact ⟨h1, h2⟩

/-- The integer `n < 2^24` converted to `float32` (`tl.itof`): finite, within `2^-24·n + 2^-150`. -/
theorem itof32 {n : Nat} (hn : n < 2 ^ 24) {r : F32} (h : tl.ItofRel .binary32 (n : ℤ) r) :
    r.isFinite = true ∧ |r.toReal - (n : ℝ)| ≤ (2 : ℝ) ^ (-24 : ℤ) * n + (2 : ℝ) ^ (-150 : ℤ) := by
  have hz : |(n : ℤ)| < 2 ^ 53 := by
    rw [abs_of_nonneg (by positivity)]
    have : (n : ℤ) < 2 ^ 24 := by exact_mod_cast hn
    linarith
  rw [tl.itofRel_binary32 hz] at h
  subst h
  have hmax : |((n : ℤ) : ℚ)| ≤ Format.binary32.maxVal := by
    rw [Format.binary32_maxVal]
    have : ((n : ℤ) : ℚ) < 2 ^ 24 := by exact_mod_cast hn
    rw [abs_of_nonneg (by positivity)]
    linarith
  obtain ⟨h1, h2⟩ := FloatV.ofRat_err Format.binary32_regular (q := ((n : ℤ) : ℚ)) hmax
  generalize (FloatV.ofRat (((n : ℤ) : ℚ)) : F32) = r at h1 h2 ⊢
  refine ⟨h1, ?_⟩
  rw [Format.binary32_u, Format.binary32_eta] at h2
  have hn0 : |((n : ℤ) : ℚ)| = (n : ℚ) := by
    rw [abs_of_nonneg (by positivity)]; push_cast; rfl
  rw [hn0] at h2
  have h3 : ((|r.toRat - ((n : ℤ) : ℚ)| : ℚ) : ℝ) ≤
      ((((n : ℚ)) * (2 : ℚ) ^ (-24 : ℤ) + (2 : ℚ) ^ (-150 : ℤ) : ℚ) : ℝ) := by
    exact_mod_cast h2
  push_cast at h3
  rw [FloatV.toReal_eq]
  linarith

/-- The host's `float32` of a finite double of magnitude at most `2^127`: finite, within
`2^-24·|c| + 2^-150`. -/
theorem host32 {c : F64} (hc : c.isFinite = true) (hmax : |c.toReal| ≤ (2 : ℝ) ^ (127 : ℤ)) :
    (FloatV.hostF32 c).isFinite = true ∧
      |(FloatV.hostF32 c).toReal - c.toReal| ≤ (2 : ℝ) ^ (-24 : ℤ) * |c.toReal| + (2 : ℝ) ^ (-150 : ℤ) := by
  have hnan : c.isNaN = false := Format.not_isNaN_of_isFinite hc
  have heq : FloatV.hostF32 c = (FloatV.cvt c : F32) := by simp [FloatV.hostF32, hnan]
  rw [heq]
  obtain ⟨h1, h2⟩ := FloatV.cvt_err_real (g := Format.binary32) Format.binary32_regular hc
    (hmax.trans maxVal32_ge)
  rw [Format.binary32_u_real, Format.binary32_eta_real] at h2
  exact ⟨h1, by linarith⟩

end Claims.RmsNormFwd
