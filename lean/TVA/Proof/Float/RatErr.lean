import TVA.Proof.Float.Finite

/-!
# Errors of a `tl.*` result in `ℚ`, and the ranges of `float32` and `bfloat16`

`TVA.Proof.Float.Error` gives the error of a `tl.*` result from its `NaNEq` in real numbers
(`NaNEq.add_err_real`, `NaNEq.mul_err_f32`, …). A proof whose chain is kept in `ℚ` (the exact
values `toRat`, with the format's `u` and `η` as rationals) uses the twins here:

* any format, room `|q| ≤ maxVal`, bound `|q|·u + η`: `NaNEq.add_err`, `NaNEq.sub_err`,
  `NaNEq.mul_err`, `NaNEq.fma_err`, `NaNEq.divRn_err`, `NaNEq.cvt_err`;
* `float32` with the constants written in (room `2^127`, `2^-24·|q| + 2^-150`):
  `NaNEq.add_err_f32_rat`, `sub_err_f32_rat`, `mul_err_f32_rat`, `fma_err_f32_rat`;
  `NaNEq.cvt_err_f32_bf16_rat` (`2^-8·|x| + 2^-134`), `NaNEq.cvt_err_f32_f16_rat`;
* zeros: `NaNEq.mul_zero_rat`, `NaNEq.cvt_zero_rat` (an exact `0` gives a finite zero, in
  `toRat`).

The ranges, as powers of two: `Format.two_pow_le_binary32_maxVal` (`2^n ≤ maxVal` for
`n ≤ 127`, in `ℚ`), `two_zpow_le_binary32_maxVal` (an integer exponent),
`binary32_maxVal_ge_rat`, `bfloat16_maxVal_ge_rat` (`2^127 ≤ maxVal` in `ℚ`), the `ℝ` forms
`two_pow_le_binary32_maxVal_real`, and the same for `bfloat16`; `Format.three_mul_two_pow_le_bfloat16_maxVal`
(`3·2^126 ≤ maxVal`, the room of a `bfloat16` store beyond `2^127`), with
`NaNEq.cvt_err_f32_bf16_maxVal`, the conversion with room `maxVal` itself.
-/
namespace TVA

namespace Format

/-- **`2^n` is at most `float32`'s `maxVal`** for `n ≤ 127` (`ℚ`; e.g. `2^24`, `2^31`). -/
theorem two_pow_le_binary32_maxVal {n : ℕ} (hn : n ≤ 127) : (2 : ℚ) ^ n ≤ binary32.maxVal := by
  rw [binary32_maxVal]
  calc (2 : ℚ) ^ n ≤ 2 ^ 127 := pow_le_pow_right₀ (by norm_num) hn
    _ ≤ (2 ^ 24 - 1) * 2 ^ 104 := by norm_num

/-- **`2^k` is at most `float32`'s `maxVal`** for an integer `k ≤ 127` (`ℚ`). -/
theorem two_zpow_le_binary32_maxVal {k : ℤ} (hk : k ≤ 127) : (2 : ℚ) ^ k ≤ binary32.maxVal := by
  rw [binary32_maxVal]
  calc (2 : ℚ) ^ k ≤ 2 ^ (127 : ℤ) := zpow_le_zpow_right₀ (by norm_num) hk
    _ ≤ (2 ^ 24 - 1) * 2 ^ 104 := by norm_num

/-- **`2^127 ≤ maxVal` of `float32` in `ℚ`** (the `ℚ` twin of `binary32_maxVal_ge`). -/
theorem binary32_maxVal_ge_rat : (2 : ℚ) ^ (127 : ℤ) ≤ binary32.maxVal :=
  two_zpow_le_binary32_maxVal le_rfl

/-- **`2^n` is at most `float32`'s `maxVal`** for `n ≤ 127`, in `ℝ`. -/
theorem two_pow_le_binary32_maxVal_real {n : ℕ} (hn : n ≤ 127) :
    (2 : ℝ) ^ n ≤ ((binary32.maxVal : ℚ) : ℝ) := by
  have := two_pow_le_binary32_maxVal hn
  exact_mod_cast this

/-- **`2^n` is at most `bfloat16`'s `maxVal`** for `n ≤ 127` (`ℚ`). -/
theorem two_pow_le_bfloat16_maxVal {n : ℕ} (hn : n ≤ 127) : (2 : ℚ) ^ n ≤ bfloat16.maxVal := by
  rw [bfloat16_maxVal]
  calc (2 : ℚ) ^ n ≤ 2 ^ 127 := pow_le_pow_right₀ (by norm_num) hn
    _ ≤ (2 ^ 8 - 1) * 2 ^ 120 := by norm_num

/-- **`2^127 ≤ maxVal` of `bfloat16` in `ℚ`** (the `ℚ` twin of `bfloat16_maxVal_ge`). -/
theorem bfloat16_maxVal_ge_rat : (2 : ℚ) ^ (127 : ℤ) ≤ bfloat16.maxVal := by
  rw [bfloat16_maxVal]; norm_num

/-- **`2^n` is at most `bfloat16`'s `maxVal`** for `n ≤ 127`, in `ℝ`. -/
theorem two_pow_le_bfloat16_maxVal_real {n : ℕ} (hn : n ≤ 127) :
    (2 : ℝ) ^ n ≤ ((bfloat16.maxVal : ℚ) : ℝ) := by
  have := two_pow_le_bfloat16_maxVal hn
  exact_mod_cast this

/-- **`3·2^126` is at most `bfloat16`'s `maxVal`** (`255·2^120`): room for a `bfloat16` store
of a value up to `3·2^126`, beyond `2^127`. -/
theorem three_mul_two_pow_le_bfloat16_maxVal : 3 * (2 : ℝ) ^ 126 ≤ ((bfloat16.maxVal : ℚ) : ℝ) := by
  rw [bfloat16_maxVal_real]; norm_num

end Format

namespace FloatV

variable {f : Format}

/-! ## Any format, in `ℚ` -/

/-- **`tl.add` from its `NaNEq`, in `ℚ`**: finite operands, `|x + y| ≤ maxVal`: finite, within
`|x + y|·u + η`. -/
theorem NaNEq.add_err (hf : f.Regular) {x y r : FloatV f} (h : NaNEq (add x y) r)
    (hx : x.isFinite = true) (hy : y.isFinite = true) (hmax : |x.toRat + y.toRat| ≤ f.maxVal) :
    r.isFinite = true ∧ |r.toRat - (x.toRat + y.toRat)| ≤ |x.toRat + y.toRat| * f.u + f.eta := by
  obtain ⟨h1, h2⟩ := FloatV.add_err hf hx hy hmax
  rw [h.eq_of_isFinite h1]; exact ⟨h1, h2⟩

/-- **`tl.sub` from its `NaNEq`, in `ℚ`**: finite, within `|x − y|·u + η`. -/
theorem NaNEq.sub_err (hf : f.Regular) {x y r : FloatV f} (h : NaNEq (sub x y) r)
    (hx : x.isFinite = true) (hy : y.isFinite = true) (hmax : |x.toRat - y.toRat| ≤ f.maxVal) :
    r.isFinite = true ∧ |r.toRat - (x.toRat - y.toRat)| ≤ |x.toRat - y.toRat| * f.u + f.eta := by
  obtain ⟨h1, h2⟩ := FloatV.sub_err hf hx hy hmax
  rw [h.eq_of_isFinite h1]; exact ⟨h1, h2⟩

/-- **`tl.mul` from its `NaNEq`, in `ℚ`**: finite, within `|x·y|·u + η`. -/
theorem NaNEq.mul_err (hf : f.Regular) {x y r : FloatV f} (h : NaNEq (mul x y) r)
    (hx : x.isFinite = true) (hy : y.isFinite = true) (hmax : |x.toRat * y.toRat| ≤ f.maxVal) :
    r.isFinite = true ∧ |r.toRat - x.toRat * y.toRat| ≤ |x.toRat * y.toRat| * f.u + f.eta := by
  obtain ⟨h1, h2⟩ := FloatV.mul_err hf hx hy hmax
  rw [h.eq_of_isFinite h1]; exact ⟨h1, h2⟩

/-- **`tl.fma` from its `NaNEq`, in `ℚ`**: finite, within `|x·y + z|·u + η`. -/
theorem NaNEq.fma_err (hf : f.Regular) {x y z r : FloatV f} (h : NaNEq (fma x y z) r)
    (hx : x.isFinite = true) (hy : y.isFinite = true) (hz : z.isFinite = true)
    (hmax : |x.toRat * y.toRat + z.toRat| ≤ f.maxVal) :
    r.isFinite = true ∧
      |r.toRat - (x.toRat * y.toRat + z.toRat)| ≤ |x.toRat * y.toRat + z.toRat| * f.u + f.eta := by
  obtain ⟨h1, h2⟩ := FloatV.fma_err hf hx hy hz hmax
  rw [h.eq_of_isFinite h1]; exact ⟨h1, h2⟩

/-- **`tl.div_rn` from its `NaNEq`, in `ℚ`**, `y` not a zero: finite, within `|x/y|·u + η`. -/
theorem NaNEq.divRn_err (hf : f.Regular) {x y r : FloatV f} (h : NaNEq (divRn x y) r)
    (hx : x.isFinite = true) (hy : y.isFinite = true) (hz : f.isZero y.pat = false)
    (hmax : |x.toRat / y.toRat| ≤ f.maxVal) :
    r.isFinite = true ∧ |r.toRat - x.toRat / y.toRat| ≤ |x.toRat / y.toRat| * f.u + f.eta := by
  obtain ⟨h1, h2⟩ := FloatV.divRn_err hf hx hy hz hmax
  rw [h.eq_of_isFinite h1]; exact ⟨h1, h2⟩

/-- **`x.to(g)` to nearest from its `NaNEq`, in `ℚ`**, `|x| ≤ maxVal` of `g`: finite, within
`|x|·u + η` of `g`. -/
theorem NaNEq.cvt_err {g : Format} (hg : g.Regular) {x : FloatV f} {r : FloatV g}
    (h : NaNEq (cvtWith .rn x) r) (hx : x.isFinite = true) (hmax : |x.toRat| ≤ g.maxVal) :
    r.isFinite = true ∧ |r.toRat - x.toRat| ≤ |x.toRat| * g.u + g.eta := by
  obtain ⟨h1, h2⟩ := FloatV.cvt_err hg hx hmax
  rw [cvtWith_rn] at h
  rw [h.eq_of_isFinite h1]; exact ⟨h1, h2⟩

/-! ## `float32` in `ℚ`, constants written in -/

/-- A `float32` room `2^127` is within `maxVal`. -/
private theorem f32_room {q : ℚ} (h : |q| ≤ (2 : ℚ) ^ (127 : ℤ)) : |q| ≤ Format.binary32.maxVal :=
  h.trans (Format.two_zpow_le_binary32_maxVal le_rfl)

/-- `|q|·u + η` of `float32` is `2^-24·|q| + 2^-150`. -/
private theorem f32_bound (q : ℚ) :
    |q| * Format.binary32.u + Format.binary32.eta = (2 : ℚ) ^ (-24 : ℤ) * |q| + (2 : ℚ) ^ (-150 : ℤ) := by
  rw [Format.binary32_u, Format.binary32_eta, mul_comm]

/-- **`tl.add` on `float32`, in `ℚ`**, room `2^127`: finite, within `2^-24·|x + y| + 2^-150`. -/
theorem NaNEq.add_err_f32_rat {x y r : F32} (h : NaNEq (add x y) r) (hx : x.isFinite = true)
    (hy : y.isFinite = true) (hmax : |x.toRat + y.toRat| ≤ (2 : ℚ) ^ (127 : ℤ)) :
    r.isFinite = true ∧ |r.toRat - (x.toRat + y.toRat)| ≤
      (2 : ℚ) ^ (-24 : ℤ) * |x.toRat + y.toRat| + (2 : ℚ) ^ (-150 : ℤ) := by
  rw [← f32_bound]; exact h.add_err Format.binary32_regular hx hy (f32_room hmax)

/-- **`tl.sub` on `float32`, in `ℚ`**, room `2^127`: finite, within `2^-24·|x − y| + 2^-150`. -/
theorem NaNEq.sub_err_f32_rat {x y r : F32} (h : NaNEq (sub x y) r) (hx : x.isFinite = true)
    (hy : y.isFinite = true) (hmax : |x.toRat - y.toRat| ≤ (2 : ℚ) ^ (127 : ℤ)) :
    r.isFinite = true ∧ |r.toRat - (x.toRat - y.toRat)| ≤
      (2 : ℚ) ^ (-24 : ℤ) * |x.toRat - y.toRat| + (2 : ℚ) ^ (-150 : ℤ) := by
  rw [← f32_bound]; exact h.sub_err Format.binary32_regular hx hy (f32_room hmax)

/-- **`tl.mul` on `float32`, in `ℚ`**, room `2^127`: finite, within `2^-24·|x·y| + 2^-150`. -/
theorem NaNEq.mul_err_f32_rat {x y r : F32} (h : NaNEq (mul x y) r) (hx : x.isFinite = true)
    (hy : y.isFinite = true) (hmax : |x.toRat * y.toRat| ≤ (2 : ℚ) ^ (127 : ℤ)) :
    r.isFinite = true ∧ |r.toRat - x.toRat * y.toRat| ≤
      (2 : ℚ) ^ (-24 : ℤ) * |x.toRat * y.toRat| + (2 : ℚ) ^ (-150 : ℤ) := by
  rw [← f32_bound]; exact h.mul_err Format.binary32_regular hx hy (f32_room hmax)

/-- **`tl.fma` on `float32`, in `ℚ`**, room `2^127`: finite, within
`2^-24·|x·y + z| + 2^-150`. -/
theorem NaNEq.fma_err_f32_rat {x y z r : F32} (h : NaNEq (fma x y z) r) (hx : x.isFinite = true)
    (hy : y.isFinite = true) (hz : z.isFinite = true)
    (hmax : |x.toRat * y.toRat + z.toRat| ≤ (2 : ℚ) ^ (127 : ℤ)) :
    r.isFinite = true ∧ |r.toRat - (x.toRat * y.toRat + z.toRat)| ≤
      (2 : ℚ) ^ (-24 : ℤ) * |x.toRat * y.toRat + z.toRat| + (2 : ℚ) ^ (-150 : ℤ) := by
  rw [← f32_bound]; exact h.fma_err Format.binary32_regular hx hy hz (f32_room hmax)

/-- **`x.to(tl.bfloat16)` of a `float32`, in `ℚ`**, room `2^127`: finite, within
`2^-8·|x| + 2^-134`. -/
theorem NaNEq.cvt_err_f32_bf16_rat {x : F32} {r : BF16} (h : NaNEq (cvtWith .rn x) r)
    (hx : x.isFinite = true) (hmax : |x.toRat| ≤ (2 : ℚ) ^ (127 : ℤ)) :
    r.isFinite = true ∧ |r.toRat - x.toRat| ≤ (2 : ℚ) ^ (-8 : ℤ) * |x.toRat| + (2 : ℚ) ^ (-134 : ℤ) := by
  have hm : |x.toRat| ≤ Format.bfloat16.maxVal := by
    refine hmax.trans ?_; rw [Format.bfloat16_maxVal]; norm_num
  obtain ⟨h1, h2⟩ := h.cvt_err Format.bfloat16_regular hx hm
  rw [Format.bfloat16_u, Format.bfloat16_eta, mul_comm] at h2
  exact ⟨h1, h2⟩

/-- **`x.to(tl.float16)` of a `float32`, in `ℚ`**, `|x| ≤ 65504`: finite, within
`2^-11·|x| + 2^-25`. -/
theorem NaNEq.cvt_err_f32_f16_rat {x : F32} {r : F16} (h : NaNEq (cvtWith .rn x) r)
    (hx : x.isFinite = true) (hmax : |x.toRat| ≤ 65504) :
    r.isFinite = true ∧ |r.toRat - x.toRat| ≤ (2 : ℚ) ^ (-11 : ℤ) * |x.toRat| + (2 : ℚ) ^ (-25 : ℤ) := by
  obtain ⟨h1, h2⟩ := h.cvt_err Format.binary16_regular hx (by rw [Format.binary16_maxVal]; exact hmax)
  rw [Format.binary16_u, Format.binary16_eta, mul_comm] at h2
  exact ⟨h1, h2⟩

/-- **`x.to(tl.bfloat16)` of a `float32` with room `maxVal` of `bfloat16`** (in `ℝ`, up to
`255·2^120`, beyond `cvt_err_f32_bf16`'s `2^127`; e.g. `Format.three_mul_two_pow_le_bfloat16_maxVal`):
finite, within `2^-8·|x| + 2^-134`. -/
theorem NaNEq.cvt_err_f32_bf16_maxVal {x : F32} {r : BF16} (h : NaNEq (cvtWith .rn x) r)
    (hx : x.isFinite = true) (hmax : |x.toReal| ≤ ((Format.bfloat16.maxVal : ℚ) : ℝ)) :
    r.isFinite = true ∧ |r.toReal - x.toReal| ≤ (2 : ℝ) ^ (-8 : ℤ) * |x.toReal| + (2 : ℝ) ^ (-134 : ℤ) := by
  obtain ⟨h1, h2⟩ := h.cvt_err_real Format.bfloat16_regular hx hmax
  rw [Format.bfloat16_u_real, Format.bfloat16_eta_real] at h2
  exact ⟨h1, by linarith [mul_comm |x.toReal| ((2 : ℝ) ^ (-8 : ℤ))]⟩

/-! ## Zeros in `ℚ` -/

/-- **`tl.mul` with an exact product `0`, in `ℚ`** (finite operands): the result is a finite
zero. -/
theorem NaNEq.mul_zero_rat (hf : f.Regular) {x y r : FloatV f} (h : NaNEq (mul x y) r)
    (hx : x.isFinite = true) (hy : y.isFinite = true) (h0 : x.toRat * y.toRat = 0) :
    r.isFinite = true ∧ r.toRat = 0 := by
  obtain ⟨h1, h2⟩ := h.mul_zero hf hx hy (by rw [toReal_eq, toReal_eq, ← Rat.cast_mul, h0, Rat.cast_zero])
  exact ⟨h1, by rw [toReal_eq] at h2; exact_mod_cast h2⟩

/-- **`x.to(g)` of a zero, in `ℚ`** (`x` finite with value `0`): the result is a finite zero. -/
theorem NaNEq.cvt_zero_rat {g : Format} (hg : g.Regular) {x : FloatV f} {r : FloatV g}
    (h : NaNEq (cvtWith .rn x) r) (hx : x.isFinite = true) (h0 : x.toRat = 0) :
    r.isFinite = true ∧ r.toRat = 0 := by
  obtain ⟨h1, h2⟩ := h.cvt_zero hg hx (by rw [toReal_eq, h0, Rat.cast_zero])
  exact ⟨h1, by rw [toReal_eq] at h2; exact_mod_cast h2⟩

end FloatV

end TVA
