import TVA.Proof.Softmax.Lane
import TVA.Proof.Float.ExpGap

/-!
# One softmax lane with a bounded gap

`Softmax.exp_sub_lane` bounds `tl.exp(x − m)` for any gap `m − x` with
`(2^-22·(m − x) + 2^-21)·e^(x−m) + 2^-139`. When the gap is known to be at most `Z ≤ 2^16`
(scores of bounded size), sharper forms hold:

* `Softmax.exp_sub_lane_gap`: within `2^-22·(1007/1000 + 19/25·Z)·e^(x−m) + 2^-140` (the gap
  coefficient is `3/4` to first order: half from `tl.exp`'s `2^-23·|t|`, a quarter from the
  rounding of `x − m`);
* `Softmax.exp_sub_lane_mul`: the multiplicative form `p = e^(x−m)·f + ρ` with
  `|f − 1| ≤ e^(c₁ + c₂·(m − x)) − 1` and `|ρ| ≤ ζ`, for any `c₁ ≥ 2^-22 + 2^-149`,
  `c₂ ≥ 3·2^-24 + 2^-47`, `ζ ≥ 2^-140` (a factor that composes by multiplication along a loop);
  `Softmax.exists_clamp` is its real-number step;
* `Softmax.exp_sub_negInf_eq`: a masked lane `tl.exp(−∞ − m)` is exactly `+0` (`FloatV.ofPat 0`),
  the equality a program walk rewrites with.
-/
namespace TVA.Softmax

/-- **A masked lane by `tl.sub`, as an equality**: for a finite `m`, `tl.exp(−∞ − m)` is `+0`. -/
theorem exp_sub_negInf_eq {P : Platform} (hninf : Device.ExpF32NegInf P) {m a p : F32}
    (hm : m.isFinite = true) (ha : FloatV.NaNEq (FloatV.sub FloatV.negInf m) a)
    (hp : P.math .exp .binary32 a p) : p = FloatV.ofPat 0 := by
  rw [FloatV.sub_negInf_left Format.binary32_ieee hm] at ha
  have ha' : a = FloatV.negInf := ha.eq (FloatV.negInf_isNaN Format.binary32_ieee)
  rw [ha'] at hp
  exact hninf p hp

/-- **A lane by `tl.sub` with a bounded gap.** For finite `x ≤ m` (`float32`) with
`m − x ≤ Z ≤ 2^16`, `a = x − m` (IEEE, up to NaN payload) and `p = tl.exp(a)`: `p` is finite and
within `2^-22·(1007/1000 + 19/25·Z)·e^(x−m) + 2^-140` of `e^(x−m)`. -/
theorem exp_sub_lane_gap {P : Platform} (hexp : Device.ExpF32 P) {x m a p : F32}
    (hx : x.isFinite = true) (hm : m.isFinite = true) (hxm : x.toReal ≤ m.toReal) {Z : ℝ}
    (hZ : m.toReal - x.toReal ≤ Z) (hZ16 : Z ≤ 2 ^ 16)
    (ha : FloatV.NaNEq (FloatV.sub x m) a) (hp : P.math .exp .binary32 a p) :
    p.isFinite = true ∧ |p.toReal - Real.exp (x.toReal - m.toReal)| ≤
      2 ^ (-22 : ℤ) * (1007 / 1000 + 19 / 25 * Z) * Real.exp (x.toReal - m.toReal) +
        2 ^ (-140 : ℤ) := by
  set d := x.toReal - m.toReal with hd
  have hd0 : d ≤ 0 := by rw [hd]; linarith
  have hdZ : |d| ≤ Z := by rw [abs_of_nonpos hd0]; linarith
  have hZ0 : 0 ≤ Z := (abs_nonneg _).trans hdZ
  obtain ⟨haf, hae⟩ := ha.sub_err_f32 hx hm (hdZ.trans (hZ16.trans (by norm_num)))
  rw [← hd] at hae
  set ε := 2 ^ (-24 : ℤ) * |d| + 2 ^ (-150 : ℤ) with hε
  have hε0 : 0 ≤ ε := by rw [hε]; positivity
  have hε1 : ε ≤ 2 ^ (-24 : ℤ) * Z + 2 ^ (-150 : ℤ) := by
    rw [hε]; have := mul_le_mul_of_nonneg_left hdZ (by positivity : (0 : ℝ) ≤ 2 ^ (-24 : ℤ))
    linarith
  have hεs : ε ≤ 1 / 255 := by
    have h2 := mul_le_mul_of_nonneg_left hZ16 (by positivity : (0 : ℝ) ≤ 2 ^ (-24 : ℤ))
    have h1 : (2 : ℝ) ^ (-24 : ℤ) * 2 ^ 16 + 2 ^ (-150 : ℤ) ≤ 1 / 255 := by norm_num
    generalize (2 : ℝ) ^ (-24 : ℤ) = u at *
    generalize (2 : ℝ) ^ (-150 : ℤ) = η at *
    linarith
  clear_value ε
  obtain ⟨hpf, hpe⟩ := hexp.near_quad hp haf hae (by linarith) (by linarith)
  refine ⟨hpf, hpe.trans ?_⟩
  refine add_le_add (mul_le_mul_of_nonneg_right ?_ (Real.exp_pos d).le) le_rfl
  -- the factor, in units of `k = 2^-22`
  have e23 : (2 : ℝ) ^ (-23 : ℤ) = 2 ^ (-22 : ℤ) / 2 := by norm_num
  have e24 : (2 : ℝ) ^ (-24 : ℤ) = 2 ^ (-22 : ℤ) / 4 := by norm_num
  have e150 : (2 : ℝ) ^ (-150 : ℤ) ≤ 2 ^ (-22 : ℤ) / 1000000 := by norm_num
  rw [e23]
  rw [e24] at hε1
  generalize (2 : ℝ) ^ (-22 : ℤ) = k at *
  generalize (2 : ℝ) ^ (-150 : ℤ) = η at *
  have hk0 : 0 ≤ k := by linarith
  have hd1 : k / 2 * |d| ≤ k / 2 * Z := mul_le_mul_of_nonneg_left hdZ (by linarith)
  have hd2 : k / 2 * ε ≤ k / 2 * (1 / 255) := mul_le_mul_of_nonneg_left hεs (by linarith)
  have hc1 : k + k / 2 * (|d| + ε) ≤ k * (1 + Z / 2 + 1 / 510) := by linarith
  have hq : ε * ε ≤ ε * (1 / 255) := mul_le_mul_of_nonneg_left hεs hε0
  have hq1 : 1 + ε * (1 + ε) ≤ 1 + 1 / 250 := by nlinarith
  have hc0 : 0 ≤ k + k / 2 * (|d| + ε) := by positivity
  have h1 : (k + k / 2 * (|d| + ε)) * (1 + ε * (1 + ε)) ≤ k * (1 + Z / 2 + 1 / 510) * (1 + 1 / 250) :=
    mul_le_mul hc1 hq1 (by positivity) (by positivity)
  have h2 : ε * (1 + ε) ≤ (k / 4 * Z + k / 1000000) * (1 + 1 / 255) := by
    have h3 : ε ≤ k / 4 * Z + k / 1000000 := by linarith
    have := mul_le_mul_of_nonneg_right h3 (by linarith : (0 : ℝ) ≤ 1 + 1 / 255)
    nlinarith
  have hkZ : 0 ≤ k * Z := mul_nonneg hk0 hZ0
  nlinarith

/-- **Clamping an error into a relative and an absolute part**: if `|r − E| ≤ θ·E + ζ`
(`θ, E, ζ ≥ 0`), some `r'` has `|r − r'| ≤ ζ` and `|r' − E| ≤ θ·E`. -/
theorem exists_clamp {r E θ ζ : ℝ} (hθ : 0 ≤ θ) (hE : 0 ≤ E) (hζ : 0 ≤ ζ)
    (h : |r - E| ≤ θ * E + ζ) : ∃ r' : ℝ, |r - r'| ≤ ζ ∧ |r' - E| ≤ θ * E := by
  have hθE : 0 ≤ θ * E := mul_nonneg hθ hE
  have hb := abs_le.mp h
  by_cases h1 : r - E ≤ θ * E
  · by_cases h2 : -(θ * E) ≤ r - E
    · exact ⟨r, by simp; linarith, abs_le.mpr ⟨by linarith, by linarith⟩⟩
    · refine ⟨E - θ * E, ?_, ?_⟩
      · rw [abs_le]; constructor <;> linarith
      · rw [abs_le]; constructor <;> linarith
  · refine ⟨E + θ * E, ?_, ?_⟩
    · rw [abs_le]; constructor <;> linarith
    · rw [abs_le]; constructor <;> linarith

/-- **A lane by `tl.sub`, multiplicative form.** For finite `x ≤ m` (`float32`) with
`m − x ≤ 2^16`, `a = x − m` (IEEE) and `p = tl.exp(a)`: `p` is finite and `p = e^(x−m)·f + ρ` with
`|f − 1| ≤ e^(c₁ + c₂·(m − x)) − 1` and `|ρ| ≤ ζ`, for any `c₁ ≥ 2^-22 + 2^-149`,
`c₂ ≥ 3·2^-24 + 2^-47` and `ζ ≥ 2^-140`. -/
theorem exp_sub_lane_mul {P : Platform} (hexp : Device.ExpF32 P) {x m a p : F32}
    (hx : x.isFinite = true) (hm : m.isFinite = true) (hxm : x.toReal ≤ m.toReal)
    (hgap : m.toReal - x.toReal ≤ 2 ^ 16)
    (ha : FloatV.NaNEq (FloatV.sub x m) a) (hp : P.math .exp .binary32 a p) {c₁ c₂ ζ : ℝ}
    (hc₁ : 2 ^ (-22 : ℤ) + 2 ^ (-149 : ℤ) ≤ c₁) (hc₂ : 3 * 2 ^ (-24 : ℤ) + 2 ^ (-47 : ℤ) ≤ c₂)
    (hζ : 2 ^ (-140 : ℤ) ≤ ζ) :
    p.isFinite = true ∧ ∃ f : ℝ, |f - 1| ≤ Real.exp (c₁ + c₂ * (m.toReal - x.toReal)) - 1 ∧
      |p.toReal - Real.exp (x.toReal - m.toReal) * f| ≤ ζ := by
  set y := m.toReal - x.toReal with hy
  have hy0 : 0 ≤ y := by rw [hy]; linarith
  have hxabs : |x.toReal - m.toReal| = y := by
    rw [abs_of_nonpos (by linarith)]; rw [hy]; ring
  obtain ⟨hdf, hde⟩ := ha.sub_err_f32 hx hm (by rw [hxabs]; exact hgap.trans (by norm_num))
  rw [hxabs] at hde
  set x' := x.toReal - m.toReal with hx'
  have hxy : x' = -y := by rw [hx', hy]; ring
  set xt := a.toReal with hxt
  set δ := 2 ^ (-24 : ℤ) * y + 2 ^ (-150 : ℤ) with hδ
  have hδ0 : 0 ≤ δ := by rw [hδ]; positivity
  have hδ1 : δ ≤ 1 / 2 ^ 8 + 1 / 2 ^ 100 := by
    rw [hδ]
    have := mul_le_mul_of_nonneg_left hgap (by positivity : (0 : ℝ) ≤ 2 ^ (-24 : ℤ))
    have e : (2 : ℝ) ^ (-24 : ℤ) * 2 ^ 16 = 1 / 2 ^ 8 := by norm_num
    have e2 : (2 : ℝ) ^ (-150 : ℤ) ≤ 1 / 2 ^ 100 := by norm_num
    linarith
  have hxt0 : xt ≤ 1 := by
    have := (abs_le.mp hde).2
    rw [hxy] at this
    linarith
  obtain ⟨hrf, hre⟩ := hexp.apply_le88 hp hdf (hxt0.trans (by norm_num)) le_rfl
  refine ⟨hrf, ?_⟩
  set θ := 2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * |xt| with hθ
  have hθ0 : 0 ≤ θ := by rw [hθ]; positivity
  have hxtabs : |xt| ≤ y + δ := by
    have := abs_sub_abs_le_abs_sub xt x'
    have hx'y : |x'| = y := by rw [hxy, abs_neg, abs_of_nonneg hy0]
    linarith
  have hθA : θ + δ ≤ c₁ + c₂ * y := by
    have h3 : (2 : ℝ) ^ (-23 : ℤ) * |xt| ≤ 2 ^ (-23 : ℤ) * (y + δ) :=
      mul_le_mul_of_nonneg_left hxtabs (by positivity)
    have h4 := mul_le_mul_of_nonneg_right hc₂ hy0
    have e : (2 : ℝ) ^ (-23 : ℤ) * (y + δ) + δ = (3 * 2 ^ (-24 : ℤ) + 2 ^ (-47 : ℤ)) * y +
        (2 ^ (-173 : ℤ) + 2 ^ (-150 : ℤ)) := by
      have f1 : (2 : ℝ) ^ (-23 : ℤ) * 2 ^ (-24 : ℤ) = 2 ^ (-47 : ℤ) := by norm_num
      have f2 : (2 : ℝ) ^ (-23 : ℤ) * 2 ^ (-150 : ℤ) = 2 ^ (-173 : ℤ) := by norm_num
      have f3 : (2 : ℝ) ^ (-23 : ℤ) = 2 * 2 ^ (-24 : ℤ) := by norm_num
      rw [hδ]; linear_combination (y * f1 + f2) + y * f3
    have e2 : (2 : ℝ) ^ (-22 : ℤ) + (2 ^ (-173 : ℤ) + 2 ^ (-150 : ℤ)) ≤ 2 ^ (-22 : ℤ) + 2 ^ (-149 : ℤ) := by
      norm_num
    rw [hθ]; linarith
  have hθ1 : θ ≤ 1 / 2 := by
    rw [hθ]
    have h3 : (2 : ℝ) ^ (-23 : ℤ) * |xt| ≤ 2 ^ (-23 : ℤ) * (2 ^ 16 + 1) :=
      mul_le_mul_of_nonneg_left (by linarith) (by positivity)
    have e : (2 : ℝ) ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (2 ^ 16 + 1) ≤ 1 / 2 := by norm_num
    linarith
  have hζ0 : (0 : ℝ) ≤ 2 ^ (-140 : ℤ) := by positivity
  obtain ⟨r', hrr', hr'E⟩ := exists_clamp (r := p.toReal) (E := Real.exp xt) hθ0
    (Real.exp_pos _).le hζ0 hre
  have hEx : Real.exp xt = Real.exp x' * Real.exp (xt - x') := by
    rw [← Real.exp_add]; congr 1; ring
  have hexpx : 0 < Real.exp x' := Real.exp_pos _
  refine ⟨r' / Real.exp x', ?_, ?_⟩
  · set A := c₁ + c₂ * y with hA
    have hr'b := abs_le.mp hr'E
    have hq : r' / Real.exp x' ≤ Real.exp (xt - x') * (1 + θ) := by
      rw [div_le_iff₀ hexpx]
      rw [hEx] at hr'b
      nlinarith [hr'b.2]
    have hq' : Real.exp (xt - x') * (1 - θ) ≤ r' / Real.exp x' := by
      rw [le_div_iff₀ hexpx]
      rw [hEx] at hr'b
      nlinarith [hr'b.1]
    have hxx : |xt - x'| ≤ δ := hde
    have hup : r' / Real.exp x' ≤ Real.exp A := by
      refine hq.trans ?_
      calc Real.exp (xt - x') * (1 + θ) ≤ Real.exp δ * Real.exp θ := by
            apply mul_le_mul (Real.exp_le_exp.mpr (le_trans (le_abs_self _) hxx))
              (by linarith [Real.add_one_le_exp θ]) (by linarith) (Real.exp_pos _).le
        _ = Real.exp (δ + θ) := by rw [← Real.exp_add]
        _ ≤ Real.exp A := Real.exp_le_exp.mpr (by linarith)
    have hlo : 1 - A ≤ r' / Real.exp x' := by
      refine le_trans ?_ hq'
      have h1 : 1 - δ ≤ Real.exp (xt - x') := by
        have := Real.add_one_le_exp (xt - x')
        have := (abs_le.mp hxx).1
        linarith
      have h2 : 0 ≤ 1 - θ := by linarith
      nlinarith [mul_nonneg hδ0 hθ0]
    rw [abs_le]
    constructor
    · have := Real.add_one_le_exp A
      linarith
    · linarith
  · have e : Real.exp x' * (r' / Real.exp x') = r' := by field_simp
    rw [e]
    exact hrr'.trans hζ

end TVA.Softmax
