import TVA.Proof.Float
import TVA.Proof.Softmax.Exp

/-!
# One softmax lane: `tl.exp(x − m)` on `float32`

A softmax (or log-sum-exp) kernel loads a row, masked lanes as `-inf`, takes the row maximum `m`
(`tl.max`; `Tree.eval_maxRel_masked` and its siblings in `TVA.Proof.Float.Max`), and computes
`e = tl.exp(x − m)` for every lane. The lemmas here bound one lane's `e` against the exact
`e^(x − m)`, from the `tl.*` results and the device facts:

* `Softmax.exp_sub_lane`: `x − m` by `tl.sub` (IEEE) for a finite lane `x ≤ m`, any gap: within
  `(2^-22·(m − x) + 2^-21)·e^(x−m) + 2^-139` (a gap beyond the `float32` range rounds to `−∞`,
  and `Device.ExpF32NegInf` gives `0`);
* `Softmax.exp_sub_negInf`: a masked lane `−∞` by `tl.sub`: exactly `0`;
* `Softmax.subc_approx`: `z − m` by `tl.subc` (fusable: `AddRel` with `FloatV.neg m`) of
  approximations `z ≈ Z`, `m ≈ M`: within `ζ + μ + 3·2^-24·(|z| + |m|) + 2^-148` of `Z − M`; then
  `Device.ExpF32.near` / `near_lin` give the exponential (`Softmax.exp_subc_lane` composes the two);
* `Softmax.exp_masked_lane`, `Softmax.exp_subc_masked`: a masked lane through `tl.subc`. The
  model lets `−∞ − m` under fusion be a finite value at most `−2^126` instead of `−∞`
  (`FloatV.AddRel.negInf_add_f32`, the price of not seeing which operand was a product); either
  way `tl.exp` gives a finite value of magnitude at most `2^-140 + 2^-200`.

With a temperature, a lane is `x / τ` (`Device.DivFull.apply`), and a masked lane stays `−∞`
(`Device.DivF32InfDividend.negInf_div`) before `exp_subc_masked`.
-/
namespace TVA.Softmax

/-- **A lane by `tl.sub`, any gap.** For finite `x ≤ m` (`float32`), `a = x − m` (IEEE, up to NaN
payload) and `p = tl.exp(a)`: `p` is finite and within `(2^-22·(m − x) + 2^-21)·e^(x−m) + 2^-139`
of `e^(x−m)`. A difference below the `float32` range rounds to `−∞`, whose `tl.exp` is `0`
(`Device.ExpF32NegInf`). -/
theorem exp_sub_lane {P : Platform} (hexp : Device.ExpF32 P) (hninf : Device.ExpF32NegInf P)
    {x m a p : F32} (hx : x.isFinite = true) (hm : m.isFinite = true)
    (hxm : x.toReal ≤ m.toReal) (ha : FloatV.NaNEq (FloatV.sub x m) a)
    (hp : P.math .exp .binary32 a p) :
    p.isFinite = true ∧ |p.toReal - Real.exp (x.toReal - m.toReal)| ≤
      (2 ^ (-22 : ℤ) * (m.toReal - x.toReal) + 2 ^ (-21 : ℤ)) * Real.exp (x.toReal - m.toReal) +
        2 ^ (-139 : ℤ) := by
  set t := x.toReal - m.toReal with htdef
  have ht0 : t ≤ 0 := by rw [htdef]; linarith
  have hgap : m.toReal - x.toReal = |t| := by rw [abs_of_nonpos ht0, htdef]; ring
  rw [hgap]
  have hEt := Real.exp_pos t
  have hcoef0 : (0 : ℝ) ≤ (2 ^ (-22 : ℤ) * |t| + 2 ^ (-21 : ℤ)) * Real.exp t := by positivity
  have hxy : x.toRat ≤ m.toRat := by
    have : (x.toRat : ℝ) ≤ (m.toRat : ℝ) := hxm
    exact_mod_cast this
  -- `e^t ≤ 2^-200` once `t ≤ −2^15`
  have htiny : ∀ s : ℝ, s ≤ -2 ^ 15 → Real.exp s ≤ 2 ^ (-200 : ℤ) := by
    intro s hs
    apply exp_le_two_zpow
    have hl := Real.log_two_lt_d9
    have hl0 := Real.log_pos (by norm_num : (1 : ℝ) < 2)
    push_cast; nlinarith
  rcases FloatV.sub_finite_or_negInf Format.binary32_regular Format.binary32_ieee hx hm hxy with
    ⟨hsf, hserr⟩ | ⟨hsinf, hslt⟩
  · -- a finite difference
    obtain ⟨haf, -, hav⟩ := ha.exact_of_isFinite hsf
    have haerr : |a.toReal - t| ≤ 2 ^ (-24 : ℤ) * |t| + 2 ^ (-150 : ℤ) := by
      have h1 : ((|(FloatV.sub x m).toRat - (x.toRat - m.toRat)| : ℚ) : ℝ) ≤
          ((|x.toRat - m.toRat| * Format.binary32.u + Format.binary32.eta : ℚ) : ℝ) := by
        exact_mod_cast hserr
      push_cast at h1
      rw [Format.binary32_u_real, Format.binary32_eta_real] at h1
      rw [hav, htdef]
      simp only [FloatV.toReal_eq]; linarith
    by_cases hbig : -2 ^ 16 ≤ t
    · -- a moderate gap: `ExpF32.near_lin` with `δ = 2^-24·|t| + 2^-150`
      have ht16 : |t| ≤ 2 ^ 16 := by rw [abs_of_nonpos ht0]; linarith
      have hδ : 2 ^ (-24 : ℤ) * |t| + 2 ^ (-150 : ℤ) ≤ (1 : ℝ) / 16 := by
        have := mul_le_mul_of_nonneg_left ht16 (by positivity : (0 : ℝ) ≤ 2 ^ (-24 : ℤ))
        have e : (2 : ℝ) ^ (-24 : ℤ) * 2 ^ 16 + 2 ^ (-150 : ℤ) ≤ 1 / 16 := by norm_num
        linarith
      obtain ⟨h1, h2⟩ := Device.ExpF32.near_lin hexp hp haf haerr (hδ.trans (by norm_num))
        (by generalize (2 : ℝ) ^ (-24 : ℤ) * |t| + 2 ^ (-150 : ℤ) = δ at hδ ⊢; linarith)
      refine ⟨h1, h2.trans ?_⟩
      have hc : 11 / 10 * (2 ^ (-24 : ℤ) * |t| + 2 ^ (-150 : ℤ)) +
          11 / 10 * (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * |t|) ≤ (2 : ℝ) ^ (-22 : ℤ) * |t| + 2 ^ (-21 : ℤ) := by
        have ha0 := abs_nonneg t
        have e1 : (11 / 10 : ℝ) * 2 ^ (-24 : ℤ) + 11 / 10 * 2 ^ (-23 : ℤ) ≤ 2 ^ (-22 : ℤ) := by norm_num
        have e2 : (11 / 10 : ℝ) * 2 ^ (-150 : ℤ) + 11 / 10 * 2 ^ (-22 : ℤ) ≤ 2 ^ (-21 : ℤ) := by norm_num
        have := mul_le_mul_of_nonneg_right e1 ha0
        nlinarith
      have := mul_le_mul_of_nonneg_right hc hEt.le
      have e3 : (2 : ℝ) ^ (-140 : ℤ) ≤ 2 ^ (-139 : ℤ) := by norm_num
      linarith
    · -- a large gap: `a ≤ −2^15` and `tl.exp` is tiny
      push Not at hbig
      have hale : a.toReal ≤ -2 ^ 15 := by
        have h1 := (abs_le.mp haerr).2
        have ht' : |t| = -t := abs_of_nonpos ht0
        rw [ht'] at h1
        have : (2 : ℝ) ^ (-24 : ℤ) * -t ≤ -t / 4 := by
          have h2 : (2 : ℝ) ^ (-24 : ℤ) ≤ 1 / 4 := by norm_num
          nlinarith
        have h3 : (2 : ℝ) ^ (-150 : ℤ) ≤ 1 := by norm_num
        generalize (2 : ℝ) ^ (-24 : ℤ) = u at h1 this
        generalize (2 : ℝ) ^ (-150 : ℤ) = η at h1 h3
        linarith
      obtain ⟨h1, h2⟩ := Device.ExpF32.far hexp haf hale hp
      refine ⟨h1, ?_⟩
      have h3 := htiny t (by linarith)
      have htri : |p.toReal - Real.exp t| ≤ |p.toReal| + Real.exp t := by
        have := abs_sub (p.toReal) (Real.exp t); rwa [abs_of_pos hEt] at this
      have e : (2 : ℝ) ^ (-140 : ℤ) + 2 ^ (-200 : ℤ) + 2 ^ (-200 : ℤ) ≤ 2 ^ (-139 : ℤ) := by norm_num
      linarith
  · -- the difference rounds to `−∞`: `tl.exp(−∞) = 0`
    have hnan : (FloatV.sub x m).isNaN = false := by
      rw [hsinf]; exact FloatV.negInf_isNaN Format.binary32_ieee
    have ha' : a = FloatV.negInf := by rw [ha.eq hnan, hsinf]
    rw [ha'] at hp
    have hp0 := hninf p hp
    subst hp0
    refine ⟨FloatV.isFinite_ofPat_zero Format.binary32_regular, ?_⟩
    rw [FloatV.toReal_ofPat_zero, zero_sub, abs_neg, abs_of_pos hEt]
    have htm : t ≤ -2 ^ 15 := by
      have h1 : ((x.toRat - m.toRat : ℚ) : ℝ) < ((-Format.binary32.maxVal : ℚ) : ℝ) := by
        exact_mod_cast hslt
      push_cast at h1
      rw [Format.binary32_maxVal_real] at h1
      rw [htdef]; simp only [FloatV.toReal_eq]; nlinarith
    have h3 := htiny t htm
    have e : (2 : ℝ) ^ (-200 : ℤ) ≤ 2 ^ (-139 : ℤ) := by norm_num
    linarith

/-- **A masked lane by `tl.sub`**: `−∞ − m` (IEEE) is `−∞` for a finite `m`, and `tl.exp(−∞)` is
`0` (`Device.ExpF32NegInf`). -/
theorem exp_sub_negInf {P : Platform} (hninf : Device.ExpF32NegInf P) {m a p : F32}
    (hm : m.isFinite = true) (ha : FloatV.NaNEq (FloatV.sub FloatV.negInf m) a)
    (hp : P.math .exp .binary32 a p) : p.isFinite = true ∧ p.toReal = 0 := by
  rw [FloatV.sub_negInf_left Format.binary32_ieee hm] at ha
  have ha' : a = FloatV.negInf := ha.eq (FloatV.negInf_isNaN Format.binary32_ieee)
  rw [ha'] at hp
  rw [hninf p hp]
  exact ⟨FloatV.isFinite_ofPat_zero Format.binary32_regular, FloatV.toReal_ofPat_zero⟩

/-- **`tl.exp` of a masked lane's argument**: `t = −∞`, or a finite `t ≤ −2^126` (what
`tl.subc` may leave of `−∞ − m`), gives a finite result of magnitude at most `2^-140 + 2^-200`. -/
theorem exp_masked_lane {P : Platform} (hexp : Device.ExpF32 P) (hninf : Device.ExpF32NegInf P)
    {t e : F32} (ht : t = FloatV.negInf ∨ (t.isFinite = true ∧ t.toReal ≤ -2 ^ 126))
    (he : P.math .exp .binary32 t e) :
    e.isFinite = true ∧ |e.toReal| ≤ 2 ^ (-140 : ℤ) + 2 ^ (-200 : ℤ) := by
  rcases ht with h | ⟨hf, hle⟩
  · subst h
    rw [hninf e he]
    refine ⟨FloatV.isFinite_ofPat_zero Format.binary32_regular, ?_⟩
    rw [FloatV.toReal_ofPat_zero, abs_zero]; positivity
  · exact Device.ExpF32.far hexp hf (le_trans hle (by norm_num)) he

/-- **A masked lane by `tl.subc`**: `t = −∞ − m` under a fusable subtraction (`AddRel` with
`FloatV.neg m`, as `tl.subc` writes it), `m` finite with `|m| ≤ 2^120`, then `e = tl.exp(t)`:
finite, of magnitude at most `2^-140 + 2^-200`. -/
theorem exp_subc_masked {P : Platform} (hexp : Device.ExpF32 P) (hninf : Device.ExpF32NegInf P)
    {fusion : Bool} {m t e : F32} (hm : m.isFinite = true) (hm120 : |m.toReal| ≤ 2 ^ 120)
    (ht : AddRel fusion FloatV.negInf (FloatV.neg m) t) (he : P.math .exp .binary32 t e) :
    e.isFinite = true ∧ |e.toReal| ≤ 2 ^ (-140 : ℤ) + 2 ^ (-200 : ℤ) := by
  have hnf : (FloatV.neg m).isFinite = true := by rw [FloatV.isFinite_neg]; exact hm
  have hn120 : |(FloatV.neg m).toRat| ≤ 2 ^ 120 := by
    rw [FloatV.toRat_neg, abs_neg]
    have : ((|m.toRat| : ℚ) : ℝ) ≤ ((2 ^ 120 : ℚ) : ℝ) := by
      push_cast; simpa only [FloatV.toReal_eq] using hm120
    exact_mod_cast this
  rcases FloatV.AddRel.negInf_add_f32 hnf hn120 ht with h | h
  · exact exp_masked_lane hexp hninf (Or.inl h) he
  · exact exp_masked_lane hexp hninf (Or.inr h) he

/-- **`tl.subc` of two approximations.** For finite `z` within `ζ` of `Z` and `m` within `μ` of `M`
(`|z| + |m| ≤ 2^126`), the fusable `t = z − m` (`AddRel` with `FloatV.neg m`) is finite and within
`ζ + μ + 3·2^-24·(|z| + |m|) + 2^-148` of `Z − M`. -/
theorem subc_approx {fusion : Bool} {z m t : F32} {Z M ζ μ : ℝ}
    (hz : z.isFinite = true) (hm : m.isFinite = true) (hzZ : |z.toReal - Z| ≤ ζ)
    (hmM : |m.toReal - M| ≤ μ) (hroom : |z.toReal| + |m.toReal| ≤ 2 ^ (126 : ℤ))
    (ht : AddRel fusion z (FloatV.neg m) t) :
    t.isFinite = true ∧ |t.toReal - (Z - M)| ≤
      ζ + μ + 3 * 2 ^ (-24 : ℤ) * (|z.toReal| + |m.toReal|) + 2 ^ (-148 : ℤ) := by
  have hnf : (FloatV.neg m).isFinite = true := by rw [FloatV.isFinite_neg]; exact hm
  have hnv : (FloatV.neg m).toReal = -m.toReal := FloatV.toReal_neg m
  obtain ⟨h1, h2⟩ := FloatV.AddRel.err_f32 ht hz hnf (by rw [hnv, abs_neg]; exact hroom)
  rw [hnv, abs_neg] at h2
  refine ⟨h1, ?_⟩
  have e : t.toReal - (Z - M) = (t.toReal - (z.toReal + -m.toReal)) + (z.toReal - Z) - (m.toReal - M) := by
    ring
  rw [e]
  have h3 := abs_sub (t.toReal - (z.toReal + -m.toReal) + (z.toReal - Z)) (m.toReal - M)
  have h4 := abs_add_le (t.toReal - (z.toReal + -m.toReal)) (z.toReal - Z)
  linarith

/-- **A lane by `tl.subc`**: `subc_approx`, then `tl.exp` (`Device.ExpF32.near`). With
`δ = ζ + μ + 3·2^-24·(|z| + |m|) + 2^-148` and `Z − M + δ ≤ 88`, `e` is finite and within
`((1 + 2^-22 + 2^-23·(|Z − M| + δ))·e^δ − 1)·e^(Z−M) + 2^-140` of `e^(Z−M)`. -/
theorem exp_subc_lane {P : Platform} (hexp : Device.ExpF32 P) {fusion : Bool} {z m t e : F32}
    {Z M ζ μ : ℝ} (hz : z.isFinite = true) (hm : m.isFinite = true) (hzZ : |z.toReal - Z| ≤ ζ)
    (hmM : |m.toReal - M| ≤ μ) (hroom : |z.toReal| + |m.toReal| ≤ 2 ^ (126 : ℤ))
    (ht : AddRel fusion z (FloatV.neg m) t)
    (h88 : Z - M + (ζ + μ + 3 * 2 ^ (-24 : ℤ) * (|z.toReal| + |m.toReal|) + 2 ^ (-148 : ℤ)) ≤ 88)
    (he : P.math .exp .binary32 t e) :
    e.isFinite = true ∧ |e.toReal - Real.exp (Z - M)| ≤
      ((1 + 2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) *
        (|Z - M| + (ζ + μ + 3 * 2 ^ (-24 : ℤ) * (|z.toReal| + |m.toReal|) + 2 ^ (-148 : ℤ)))) *
          Real.exp (ζ + μ + 3 * 2 ^ (-24 : ℤ) * (|z.toReal| + |m.toReal|) + 2 ^ (-148 : ℤ)) - 1) *
        Real.exp (Z - M) + 2 ^ (-140 : ℤ) := by
  obtain ⟨htf, hterr⟩ := subc_approx hz hm hzZ hmM hroom ht
  exact Device.ExpF32.near hexp he htf hterr h88

end TVA.Softmax
