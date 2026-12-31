import TVA.Proof.Norm

/-!
# Layer norm: deviations from the mean and the variance

A layer-norm kernel computes, per row, the mean `m` of `x`, the deviations `d = x − m` (a fusable
`tl.subc`, `AddRel` with `FloatV.neg m`), the variance `mean(d·d)` and `rstd = 1/sqrt(var + eps)`.
The RMSNorm chain (`TVA.Proof.Norm`) has the squares, the tree sum, the mean, `+ eps` and the
factor; what a variance needs besides are the pieces here:

* `Norm.addRel_sharp` (any format), `Norm.addRel_sharp_f32`, `Norm.subc_sharp_f32`: a fusable
  addition within `u·|x + y| + u·(1 + u)·(|x| + |y|) + 3η` of `x + y`, relative to the *result*
  to first order (`FloatV.AddRel.err` has `3u·(|x| + |y|) + 4η`): a deviation `x − m` keeps its
  relative accuracy;
* `Norm.split_of_err`, `Norm.addRel_split`, `Norm.addRel_split_f32`: a fusable addition as
  `(x + y + e)·(1 + c)` with `|c| ≤ 2u` and `|e| ≤ u·max(|x|, |y|) + 4η` (a multiplicative
  factor that composes along a chain);
* `Norm.dev_err`: a deviation `x − m` from a computed mean `m` within `δ` of the exact `μ`;
* `Norm.sum_sq_sub_le`, `Norm.sum_sq_rel`, `Norm.var_rel`: the sum of squares of the computed
  deviations against that of the exact ones (Cauchy–Schwarz: `|Σa² − Σb²| ≤ 2·‖b‖·‖a − b‖ +
  ‖a − b‖²`), as a relative error of `mean(b²) + eps`;
* `Norm.rel_trans`: two relative errors compose (`ρ + σ + ρ·σ`).

The chain: `dev_err` per lane, `sq_err` on the computed deviation `d̂` (`a j = d̂ j ²`),
`sumsq_err`, `mean_err`, `add_eps_err` give `v` within a relative `ρ` of `mean(d̂²) + eps`;
`var_rel` moves it to `mean((x − μ)²) + eps` (`rel_trans`), and `rstd_sqrt_div_sharp` /
`rstd_rsqrt_sharp` give `rstd`.
-/
namespace TVA.Norm

/-! ## A fusable addition, relative to its result -/

section Sharp

variable {f : Format}

/-- **A fusable addition, sharp** (`AddRel`, either `fusion`): finite operands with room
`(1 + u)·(|x| + |y|) + η ≤ maxVal` give a finite result within
`u·|x + y| + u·(1 + u)·(|x| + |y|) + 3η` of `x + y`. -/
theorem addRel_sharp (hf : f.Regular) (hs : f.specials ≠ .finite) (hu : f.u ≤ 1) {fusion : Bool}
    {x y r : FloatV f} (h : AddRel fusion x y r) (hx : x.isFinite = true) (hy : y.isFinite = true)
    (hM : (1 + f.u) * (|x.toRat| + |y.toRat|) + f.eta ≤ f.maxVal) :
    r.isFinite = true ∧ |r.toRat - (x.toRat + y.toRat)| ≤
      f.u * |x.toRat + y.toRat| + f.u * (1 + f.u) * (|x.toRat| + |y.toRat|) + 3 * f.eta := by
  have hu0 := Format.u_nonneg (f := f)
  have he0 := Format.eta_nonneg (f := f)
  have ha := abs_nonneg x.toRat
  have hb := abs_nonneg y.toRat
  have hua : 0 ≤ f.u * (1 + f.u) * |x.toRat| := by positivity
  have hub : 0 ≤ f.u * (1 + f.u) * |y.toRat| := by positivity
  have huη : f.u * f.eta ≤ f.eta := by nlinarith
  have hxy : |x.toRat + y.toRat| ≤ |x.toRat| + |y.toRat| := abs_add_le _ _
  rcases h with hne | ⟨-, hfu⟩
  · obtain ⟨hfin, herr⟩ := FloatV.add_err hf hx hy (by nlinarith)
    rw [hne.eq (FloatV.isFinite_iff.mp hfin).1]
    refine ⟨hfin, herr.trans ?_⟩
    nlinarith
  · rcases hfu with ⟨p, q, hp, hq, hpq, z, hne⟩ | ⟨p, -, hyi, -⟩ | ⟨q, -, hxi, -⟩
    · have ep := RoundsTo.err hf hs hp hx
      have eq := RoundsTo.err hf hs hq hy
      have hpq' : |p + q| ≤ f.maxVal := by
        have h1 := abs_sub_abs_le_abs_sub p x.toRat
        have h2 := abs_sub_abs_le_abs_sub q y.toRat
        have := abs_add_le p q
        rcases hpq with rfl | rfl
        · nlinarith [abs_nonneg q]
        · nlinarith [abs_nonneg p]
      obtain ⟨hfin, herr⟩ := FloatV.ofPat_roundRat_err hf false z hpq'
      rw [hne.eq (FloatV.isFinite_iff.mp hfin).1]
      refine ⟨hfin, ?_⟩
      set res := (FloatV.ofPat (f.roundRat .rn false z (p + q)) : FloatV f).toRat
      rcases hpq with rfl | rfl
      · have h1 : |x.toRat + q| ≤ |x.toRat + y.toRat| + (|y.toRat| * f.u + f.eta) := by
          have e : x.toRat + q = (x.toRat + y.toRat) + (q - y.toRat) := by ring
          rw [e]; exact (abs_add_le _ _).trans (by linarith)
        have h2 : |res - (x.toRat + y.toRat)| ≤ |res - (x.toRat + q)| + |q - y.toRat| := by
          have e : res - (x.toRat + y.toRat) = (res - (x.toRat + q)) + (q - y.toRat) := by ring
          rw [e]; exact abs_add_le _ _
        nlinarith [mul_le_mul_of_nonneg_right h1 hu0]
      · have h1 : |p + y.toRat| ≤ |x.toRat + y.toRat| + (|x.toRat| * f.u + f.eta) := by
          have e : p + y.toRat = (x.toRat + y.toRat) + (p - x.toRat) := by ring
          rw [e]; exact (abs_add_le _ _).trans (by linarith)
        have h2 : |res - (x.toRat + y.toRat)| ≤ |res - (p + y.toRat)| + |p - x.toRat| := by
          have e : res - (x.toRat + y.toRat) = (res - (p + y.toRat)) + (p - x.toRat) := by ring
          rw [e]; exact abs_add_le _ _
        nlinarith [mul_le_mul_of_nonneg_right h1 hu0]
    · exfalso; rw [(FloatV.isFinite_iff.mp hy).2] at hyi; cases hyi
    · exfalso; rw [(FloatV.isFinite_iff.mp hx).2] at hxi; cases hxi

end Sharp

/-- **A fusable addition on `float32`, sharp**: finite operands with `|x| + |y| ≤ 2^126` give a
finite result within `2^-24·|x + y| + 2^-24·(1 + 2^-24)·(|x| + |y|) + 3·2^-150` of `x + y`. -/
theorem addRel_sharp_f32 {fusion : Bool} {x y r : F32} (h : AddRel fusion x y r)
    (hx : x.isFinite = true) (hy : y.isFinite = true)
    (hroom : |x.toReal| + |y.toReal| ≤ (2 : ℝ) ^ (126 : ℤ)) :
    r.isFinite = true ∧ |r.toReal - (x.toReal + y.toReal)| ≤
      2 ^ (-24 : ℤ) * |x.toReal + y.toReal| +
        2 ^ (-24 : ℤ) * (1 + 2 ^ (-24 : ℤ)) * (|x.toReal| + |y.toReal|) + 3 * 2 ^ (-150 : ℤ) := by
  have hroomQ : |x.toRat| + |y.toRat| ≤ 2 ^ (126 : ℤ) := by
    have : ((|x.toRat| + |y.toRat| : ℚ) : ℝ) ≤ (2 : ℝ) ^ (126 : ℤ) := by
      push_cast; exact hroom
    exact_mod_cast this
  obtain ⟨h1, h2⟩ := addRel_sharp Format.binary32_regular (by decide)
    (by rw [Format.binary32_u]; norm_num) h hx hy (by
      rw [Format.binary32_u, Format.binary32_eta, Format.binary32_maxVal]
      have := mul_le_mul_of_nonneg_left hroomQ (by positivity : (0 : ℚ) ≤ 1 + 2 ^ (-24 : ℤ))
      have e : (1 + (2 : ℚ) ^ (-24 : ℤ)) * 2 ^ (126 : ℤ) + 2 ^ (-150 : ℤ) ≤ (2 ^ 24 - 1) * 2 ^ 104 := by
        norm_num
      linarith)
  refine ⟨h1, ?_⟩
  have h3 : ((|r.toRat - (x.toRat + y.toRat)| : ℚ) : ℝ) ≤
      ((Format.binary32.u * |x.toRat + y.toRat| + Format.binary32.u * (1 + Format.binary32.u) *
        (|x.toRat| + |y.toRat|) + 3 * Format.binary32.eta : ℚ) : ℝ) := by exact_mod_cast h2
  push_cast at h3
  rw [Format.binary32_u_real, Format.binary32_eta_real] at h3
  simpa only [FloatV.toReal_eq] using h3

/-- **A fusable subtraction `x − m` on `float32`, sharp** (`tl.subc`: `AddRel` with `FloatV.neg m`):
finite operands with `|x| + |m| ≤ 2^126` give a finite result within
`2^-24·|x − m| + 2^-24·(1 + 2^-24)·(|x| + |m|) + 3·2^-150` of `x − m`. -/
theorem subc_sharp_f32 {fusion : Bool} {x m r : F32} (h : AddRel fusion x (FloatV.neg m) r)
    (hx : x.isFinite = true) (hm : m.isFinite = true)
    (hroom : |x.toReal| + |m.toReal| ≤ (2 : ℝ) ^ (126 : ℤ)) :
    r.isFinite = true ∧ |r.toReal - (x.toReal - m.toReal)| ≤
      2 ^ (-24 : ℤ) * |x.toReal - m.toReal| +
        2 ^ (-24 : ℤ) * (1 + 2 ^ (-24 : ℤ)) * (|x.toReal| + |m.toReal|) + 3 * 2 ^ (-150 : ℤ) := by
  have hnf : (FloatV.neg m).isFinite = true := by rw [FloatV.isFinite_neg]; exact hm
  have hnv : (FloatV.neg m).toReal = -m.toReal := FloatV.toReal_neg m
  obtain ⟨h1, h2⟩ := addRel_sharp_f32 h hx hnf (by rw [hnv, abs_neg]; exact hroom)
  rw [hnv, abs_neg, ← sub_eq_add_neg] at h2
  exact ⟨h1, h2⟩

/-- **A deviation from a computed mean**: `d = x − m` (`tl.subc`) with `m` finite within `δ` of the
exact mean `μ` and `|x| + |m| ≤ 2^126`: `d` is finite and within
`δ + 2^-24·|x − m| + 2^-24·(1 + 2^-24)·(|x| + |m|) + 3·2^-150` of `x − μ`. -/
theorem dev_err {fusion : Bool} {x m d : F32} {μ δ : ℝ} (h : AddRel fusion x (FloatV.neg m) d)
    (hx : x.isFinite = true) (hm : m.isFinite = true) (hmμ : |m.toReal - μ| ≤ δ)
    (hroom : |x.toReal| + |m.toReal| ≤ (2 : ℝ) ^ (126 : ℤ)) :
    d.isFinite = true ∧ |d.toReal - (x.toReal - μ)| ≤
      δ + (2 ^ (-24 : ℤ) * |x.toReal - m.toReal| +
        2 ^ (-24 : ℤ) * (1 + 2 ^ (-24 : ℤ)) * (|x.toReal| + |m.toReal|) + 3 * 2 ^ (-150 : ℤ)) := by
  obtain ⟨h1, h2⟩ := subc_sharp_f32 h hx hm hroom
  refine ⟨h1, ?_⟩
  have e : d.toReal - (x.toReal - μ) = (d.toReal - (x.toReal - m.toReal)) - (m.toReal - μ) := by ring
  rw [e]
  have := abs_sub (d.toReal - (x.toReal - m.toReal)) (m.toReal - μ)
  linarith

/-! ## A fusable addition as a multiplicative factor -/

section Split

variable {α : Type*} [Field α] [LinearOrder α] [IsStrictOrderedRing α]

/-- **An error relative to the result as a factor**: if `|r − t| ≤ |t|·u + η` and
`|t − s| ≤ M·u + η` (`u, η, M ≥ 0`), then `r = (s + e)·(1 + c)` for some `|c| ≤ 2u` and
`|e| ≤ M·u + 4η`. -/
theorem split_of_err {u η M s t r : α} (hu : 0 ≤ u) (hη : 0 ≤ η) (_hM : 0 ≤ M)
    (hrt : |r - t| ≤ |t| * u + η) (hts : |t - s| ≤ M * u + η) :
    ∃ c e : α, |c| ≤ 2 * u ∧ |e| ≤ M * u + 4 * η ∧ r = (s + e) * (1 + c) := by
  by_cases ht : t = 0
  · refine ⟨0, r - s, by simpa using hu, ?_, by simp⟩
    rw [ht] at hrt hts
    simp only [abs_zero, zero_mul, zero_add, sub_zero] at hrt
    have h1 : |r - s| ≤ |r| + |s| := by
      have h2 := abs_add_le r (-s)
      simpa [sub_eq_add_neg] using h2
    have h3 : |s| ≤ M * u + η := by simpa using hts
    nlinarith [abs_nonneg s]
  · have ht' : 0 < |t| := abs_pos.mpr ht
    by_cases hc : |r - t| ≤ 2 * u * |t|
    · refine ⟨(r - t) / t, t - s, ?_, ?_, ?_⟩
      · rw [abs_div]
        exact (div_le_iff₀ ht').mpr (by linarith)
      · linarith
      · field_simp
        ring
    · push Not at hc
      refine ⟨0, r - s, by simpa using hu, ?_, by simp⟩
      have hle : |r - t| ≤ 2 * η := by nlinarith [abs_nonneg t]
      have h1 : |r - s| ≤ |r - t| + |t - s| := by
        have h2 := abs_add_le (r - t) (t - s)
        have e : r - t + (t - s) = r - s := by ring
        rwa [e] at h2
      linarith

end Split

section SplitF

variable {f : Format}

/-- **A fusable addition as a factor** (`AddRel`, either `fusion`, any format with infinities or
NaN and `u ≤ 1`): finite operands with `|x| + |y| ≤ maxVal/2 − 2η` give a finite result
`r = (x + y + e)·(1 + c)` with `|c| ≤ 2u` and `|e| ≤ u·max(|x|, |y|) + 4η`. -/
theorem addRel_split (hf : f.Regular) (hs : f.specials ≠ .finite) (hu1 : f.u ≤ 1) {fusion : Bool}
    {a b res : FloatV f} (h : AddRel fusion a b res) (ha : a.isFinite = true) (hb : b.isFinite = true)
    (hM : |a.toRat| + |b.toRat| ≤ f.maxVal / 2 - 2 * f.eta) :
    res.isFinite = true ∧ ∃ c e : ℚ, |c| ≤ 2 * f.u ∧
      |e| ≤ f.u * max |a.toRat| |b.toRat| + 4 * f.eta ∧
      res.toRat = (a.toRat + b.toRat + e) * (1 + c) := by
  have hu0 : (0 : ℚ) ≤ f.u := Format.u_nonneg
  have he0 : (0 : ℚ) ≤ f.eta := Format.eta_nonneg
  have hmv0 : (0 : ℚ) < f.maxVal := Format.maxVal_pos hf
  have hmax : |a.toRat + b.toRat| ≤ f.maxVal := by
    have h1 : |a.toRat + b.toRat| ≤ |a.toRat| + |b.toRat| := abs_add_le _ _
    nlinarith [hmv0, he0]
  have hM0 : (0 : ℚ) ≤ max |a.toRat| |b.toRat| := le_trans (abs_nonneg _) (le_max_left _ _)
  have hfin_of : ∀ {r : FloatV f} {t : ℚ}, r.isFinite = true → |r.toRat - t| ≤ |t| * f.u + f.eta →
      |t - (a.toRat + b.toRat)| ≤ max |a.toRat| |b.toRat| * f.u + f.eta →
      r.isFinite = true ∧ ∃ c e : ℚ, |c| ≤ 2 * f.u ∧
        |e| ≤ f.u * max |a.toRat| |b.toRat| + 4 * f.eta ∧
        r.toRat = (a.toRat + b.toRat + e) * (1 + c) := by
    intro r t hrf hrt hts
    obtain ⟨c, e, hc, he, hre⟩ := split_of_err hu0 he0 hM0 hrt hts
    exact ⟨hrf, c, e, hc, by nlinarith [he], hre⟩
  rcases h with hne | ⟨-, hfu⟩
  · obtain ⟨haddfin, hadderr⟩ := FloatV.add_err hf ha hb hmax
    rw [hne.eq (FloatV.isFinite_iff.mp haddfin).1]
    exact hfin_of haddfin hadderr (by
      have : (0 : ℚ) ≤ max |a.toRat| |b.toRat| * f.u + f.eta := by nlinarith
      simpa using this)
  · rcases hfu with ⟨p, q, hp, hq, hpq, z, hne⟩ | ⟨p, hp, hbi, hr⟩ | ⟨q, hq, hai, hr⟩
    · have hpabs := RoundsTo.abs_le hf hs hp ha
      have hqabs := RoundsTo.abs_le hf hs hq hb
      have hpqM : |p + q| ≤ f.maxVal := by
        have h1 : |p + q| ≤ |p| + |q| := abs_add_le _ _
        have h3 : f.u * (|a.toRat| + |b.toRat|) ≤ f.u * (f.maxVal / 2 - 2 * f.eta) :=
          mul_le_mul_of_nonneg_left hM hu0
        have h5 : f.u * (f.maxVal / 2) ≤ 1 * (f.maxVal / 2) :=
          mul_le_mul_of_nonneg_right hu1 (by linarith)
        have h4 : f.u * (f.maxVal / 2 - 2 * f.eta) ≤ f.maxVal / 2 := by
          nlinarith [mul_nonneg hu0 he0]
        nlinarith
      obtain ⟨hrfin, hrerr⟩ := FloatV.ofPat_roundRat_err hf false z hpqM
      rw [hne.eq (FloatV.isFinite_iff.mp hrfin).1]
      refine hfin_of hrfin hrerr ?_
      rcases hpq with hpaeq | hqbeq
      · have hqerr := RoundsTo.err hf hs hq hb
        have hbm : f.u * |b.toRat| ≤ f.u * max |a.toRat| |b.toRat| :=
          mul_le_mul_of_nonneg_left (le_max_right _ _) hu0
        rw [hpaeq]
        have heq : a.toRat + q - (a.toRat + b.toRat) = q - b.toRat := by ring
        rw [heq]
        linarith
      · have hperr := RoundsTo.err hf hs hp ha
        have ham : f.u * |a.toRat| ≤ f.u * max |a.toRat| |b.toRat| :=
          mul_le_mul_of_nonneg_left (le_max_left _ _) hu0
        rw [hqbeq]
        have heq : p + b.toRat - (a.toRat + b.toRat) = p - a.toRat := by ring
        rw [heq]
        linarith
    · exfalso
      have hbf : b.isInf = false := (FloatV.isFinite_iff.mp hb).2
      rw [hbi] at hbf
      cases hbf
    · exfalso
      have haf : a.isInf = false := (FloatV.isFinite_iff.mp ha).2
      rw [hai] at haf
      cases haf

end SplitF

/-- **`addRel_split` on `float32`, in `ℝ`**: finite operands with `|x| + |y| ≤ 2^126` give a
finite result `r = (x + y + e)·(1 + c)` with `|c| ≤ 2·2^-24` and
`|e| ≤ 2^-24·max(|x|, |y|) + 4·2^-150`. -/
theorem addRel_split_f32 {fusion : Bool} {a b res : F32} (h : AddRel fusion a b res)
    (ha : a.isFinite = true) (hb : b.isFinite = true)
    (hroom : |a.toReal| + |b.toReal| ≤ (2 : ℝ) ^ (126 : ℤ)) :
    res.isFinite = true ∧ ∃ c e : ℝ, |c| ≤ 2 * 2 ^ (-24 : ℤ) ∧
      |e| ≤ 2 ^ (-24 : ℤ) * max |a.toReal| |b.toReal| + 4 * 2 ^ (-150 : ℤ) ∧
      res.toReal = (a.toReal + b.toReal + e) * (1 + c) := by
  have hroomQ : |a.toRat| + |b.toRat| ≤ 2 ^ (126 : ℤ) := by
    have : ((|a.toRat| + |b.toRat| : ℚ) : ℝ) ≤ (2 : ℝ) ^ (126 : ℤ) := by
      push_cast; exact hroom
    exact_mod_cast this
  obtain ⟨hfin, c, e, hc, he, hre⟩ := addRel_split Format.binary32_regular (by decide)
    (by rw [Format.binary32_u]; norm_num) h ha hb (by
      rw [Format.binary32_eta, Format.binary32_maxVal]
      refine hroomQ.trans ?_
      norm_num)
  refine ⟨hfin, c, e, ?_, ?_, ?_⟩
  · have hc' : |(c : ℝ)| ≤ 2 * ((Format.binary32.u : ℚ) : ℝ) := by exact_mod_cast hc
    rwa [Format.binary32_u_real] at hc'
  · have he' : |(e : ℝ)| ≤ ((Format.binary32.u : ℚ) : ℝ) *
        max |(a.toRat : ℝ)| |(b.toRat : ℝ)| + 4 * ((Format.binary32.eta : ℚ) : ℝ) := by
      exact_mod_cast he
    rw [Format.binary32_u_real, Format.binary32_eta_real] at he'
    simpa [FloatV.toReal] using he'
  · have hre' : (res.toRat : ℝ) =
        (((a.toRat : ℝ) + (b.toRat : ℝ) + (e : ℝ)) * (1 + (c : ℝ))) := by
      exact_mod_cast hre
    simpa [FloatV.toReal] using hre'

/-! ## The sum of squares of perturbed deviations -/

/-- **Sums of squares of two vectors** (Cauchy–Schwarz): `|Σ aⱼ² − Σ bⱼ²| ≤
2·√(Σ bⱼ²)·√(Σ (aⱼ − bⱼ)²) + Σ (aⱼ − bⱼ)²` over `j < n`. -/
theorem sum_sq_sub_le (n : ℕ) (a b : ℕ → ℝ) :
    |∑ j ∈ Finset.range n, a j ^ 2 - ∑ j ∈ Finset.range n, b j ^ 2| ≤
      2 * Real.sqrt (∑ j ∈ Finset.range n, b j ^ 2) *
          Real.sqrt (∑ j ∈ Finset.range n, (a j - b j) ^ 2) +
        ∑ j ∈ Finset.range n, (a j - b j) ^ 2 := by
  set e : ℕ → ℝ := fun j => a j - b j with he
  have hsplit : ∑ j ∈ Finset.range n, a j ^ 2 - ∑ j ∈ Finset.range n, b j ^ 2 =
      2 * ∑ j ∈ Finset.range n, b j * e j + ∑ j ∈ Finset.range n, e j ^ 2 := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [he]; ring
  rw [hsplit]
  have hcs : |∑ j ∈ Finset.range n, b j * e j| ≤
      Real.sqrt (∑ j ∈ Finset.range n, b j ^ 2) * Real.sqrt (∑ j ∈ Finset.range n, e j ^ 2) := by
    rw [← Real.sqrt_mul (Finset.sum_nonneg fun j _ => sq_nonneg _)]
    apply Real.abs_le_sqrt
    exact Finset.sum_mul_sq_le_sq_mul_sq (Finset.range n) b e
  have he0 : 0 ≤ ∑ j ∈ Finset.range n, e j ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
  have := abs_add_le (2 * ∑ j ∈ Finset.range n, b j * e j) (∑ j ∈ Finset.range n, e j ^ 2)
  rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2), abs_of_nonneg he0] at this
  have hsq : ∑ j ∈ Finset.range n, (a j - b j) ^ 2 = ∑ j ∈ Finset.range n, e j ^ 2 := rfl
  rw [hsq]
  nlinarith

/-- **A relative form**: if `Σ (aⱼ − bⱼ)² ≤ θ²·(Σ bⱼ² + K)` (`θ, K ≥ 0`), then
`|Σ aⱼ² − Σ bⱼ²| ≤ (2θ + θ²)·(Σ bⱼ² + K)`. -/
theorem sum_sq_rel {n : ℕ} {a b : ℕ → ℝ} {θ K : ℝ} (hθ : 0 ≤ θ) (hK : 0 ≤ K)
    (he : ∑ j ∈ Finset.range n, (a j - b j) ^ 2 ≤ θ ^ 2 * (∑ j ∈ Finset.range n, b j ^ 2 + K)) :
    |∑ j ∈ Finset.range n, a j ^ 2 - ∑ j ∈ Finset.range n, b j ^ 2| ≤
      (2 * θ + θ ^ 2) * (∑ j ∈ Finset.range n, b j ^ 2 + K) := by
  have h := sum_sq_sub_le n a b
  set B := ∑ j ∈ Finset.range n, b j ^ 2 with hB
  set E := ∑ j ∈ Finset.range n, (a j - b j) ^ 2 with hE
  have hB0 : 0 ≤ B := Finset.sum_nonneg fun j _ => sq_nonneg _
  have hE0 : 0 ≤ E := Finset.sum_nonneg fun j _ => sq_nonneg _
  have hBK : 0 ≤ B + K := by linarith
  have h1 : Real.sqrt B ≤ Real.sqrt (B + K) := Real.sqrt_le_sqrt (by linarith)
  have h2 : Real.sqrt E ≤ θ * Real.sqrt (B + K) := by
    rw [show θ * Real.sqrt (B + K) = Real.sqrt (θ ^ 2 * (B + K)) by
      rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hθ]]
    exact Real.sqrt_le_sqrt he
  have h3 : Real.sqrt B * Real.sqrt E ≤ Real.sqrt (B + K) * (θ * Real.sqrt (B + K)) :=
    mul_le_mul h1 h2 (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
  have h4 : Real.sqrt (B + K) * Real.sqrt (B + K) = B + K := Real.mul_self_sqrt hBK
  nlinarith

/-- **The variance of perturbed deviations, relative**: for computed deviations `a j` of the exact
`b j` with `Σ (aⱼ − bⱼ)² ≤ θ²·(Σ bⱼ² + N·eps)` (`N > 0`, `eps ≥ 0`, `θ ≥ 0`),
`Σ aⱼ²/N + eps` is within `(2θ + θ²)·(Σ bⱼ²/N + eps)` of `Σ bⱼ²/N + eps`. -/
theorem var_rel {n : ℕ} {a b : ℕ → ℝ} {N eps θ : ℝ} (hN : 0 < N) (heps : 0 ≤ eps) (hθ : 0 ≤ θ)
    (he : ∑ j ∈ Finset.range n, (a j - b j) ^ 2 ≤
      θ ^ 2 * (∑ j ∈ Finset.range n, b j ^ 2 + N * eps)) :
    |(∑ j ∈ Finset.range n, a j ^ 2 / N + eps) - (∑ j ∈ Finset.range n, b j ^ 2 / N + eps)| ≤
      (2 * θ + θ ^ 2) * (∑ j ∈ Finset.range n, b j ^ 2 / N + eps) := by
  have h := sum_sq_rel hθ (mul_nonneg hN.le heps) he
  have e1 : (∑ j ∈ Finset.range n, a j ^ 2 / N + eps) - (∑ j ∈ Finset.range n, b j ^ 2 / N + eps) =
      (∑ j ∈ Finset.range n, a j ^ 2 - ∑ j ∈ Finset.range n, b j ^ 2) / N := by
    rw [← Finset.sum_div, ← Finset.sum_div]; ring
  have e2 : (2 * θ + θ ^ 2) * (∑ j ∈ Finset.range n, b j ^ 2 / N + eps) =
      (2 * θ + θ ^ 2) * (∑ j ∈ Finset.range n, b j ^ 2 + N * eps) / N := by
    rw [← Finset.sum_div]; field_simp
  rw [e1, e2, abs_div, abs_of_pos hN]
  exact div_le_div_of_nonneg_right h hN.le

/-- **Two relative errors compose**: `|v − W| ≤ ρ·W` and `|W − V| ≤ σ·V` (`ρ ≥ 0`) give
`|v − V| ≤ (ρ + σ + ρ·σ)·V`. -/
theorem rel_trans {v W V ρ σ : ℝ} (hρ : 0 ≤ ρ) (h1 : |v - W| ≤ ρ * W)
    (h2 : |W - V| ≤ σ * V) : |v - V| ≤ (ρ + σ + ρ * σ) * V := by
  have hW : W ≤ (1 + σ) * V := by have := (abs_le.mp h2).2; linarith
  have h3 : ρ * W ≤ ρ * ((1 + σ) * V) := mul_le_mul_of_nonneg_left hW hρ
  have := abs_sub_le v W V
  nlinarith

end TVA.Norm
