import TVA.Proof.Float

/-!
# Row normalisation: RMSNorm, L2 norm, the factor `rstd`

A normalisation kernel computes, per row, `rstd = 1 / sqrt(mean(x^2) + eps)` (RMSNorm) or
`1 / sqrt(sum(x^2) + eps)` (L2 norm) in `float32`, and then each output element
`y = x * rstd * w`, rounded to the output's dtype. The lemmas here are the steps of that chain,
each from the `tl.*` results (as the `Safe` rules give them) and the device facts, to a real error
with its constants written in. The relative errors stay symbolic (`ρ`, `α`, …), so a kernel chains
the steps and compares the closed form with its tolerance by `norm_num` at the end.

* `Norm.sq_err`: one lane's square `x * x` (`tl.mul`), `|x| ≤ 2^63`; `Norm.sq_err_of_sq_le`: room
  `x² ≤ 2^127`;
* `Norm.sumsq_err`: `tl.sum(x * x)` along a tree of fusable additions (`sumc_err_approx` with
  `ρ = 2^-24`, `ε = 2^-150`), given `(1 + 3·2^-24)^D ≤ 1 + c` for the tree's depth `D`;
* `Norm.mean_err`: the quotient by the row length `N` (`/`, `Device.DivFull`), `N` an exact
  `float32` (`tl.ItofRel.binary32_exact` for an `int32` length, `FloatV.litF32_natCast` for a
  `tl.constexpr`);
* `Norm.add_eps_err`: `+ eps` (a fusable or IEEE addition) with `eps` the host's `float32` of a double
  (`FloatV.hostF32_err_real`); the absolute errors are charged to `eps ≥ ε₀`, so `v` is within a
  relative `ρ` of `V = mean + eps`;
* `Norm.inv_sqrt_pert` (real): a relative perturbation `ρ ≤ 1/8` of `V` moves `1/√V` by at most
  `(2/3)·ρ`, relative; `Norm.inv_sqrt_of_rel`: an approximation of `1/√v` within `c/√v` is within
  `((2/3)ρ + c·(1 + (2/3)ρ))/√V` of `1/√V`;
* `Norm.inv_sqrt_pert_sharp`, `Norm.inv_sqrt_of_rel_sharp`: the same with
  `κ = ρ/((2 − ρ)(1 − ρ))` (about `ρ/2`) instead of `(2/3)·ρ`, for `ρ < 1`;
* `Norm.rsqrt_rel` (`tl.math.rsqrt`, `Device.RsqrtF32`; `c = 2^-22 + 2^-84`) and
  `Norm.sqrt_div_rel` (`1.0 / tl.sqrt(v)`, `Device.SqrtF32` and `Device.DivFull`;
  `c = 2^-21 + 2^-40`): the factor against `1/√v` for a finite `v ≥ 2^-126`;
* `Norm.rstd_rsqrt`, `Norm.rstd_sqrt_div` (`ρ ≤ 1/8`) and `Norm.rstd_rsqrt_sharp`,
  `Norm.rstd_sqrt_div_sharp` (`ρ ≤ 1/2`): the factor, from `v` within `ρ·V` of `V ≥ 2^-125`;
* `Norm.elem_err`: `x * rstd * c`, two `float32` products, where the weight `c` is exact
  (`w.to(tl.float32)`: `ω = θ = 0`) or itself rounded (`1.0 + w`: `ω = 2^-24`, `θ = 2^-150`); the
  rounding to the output dtype is `FloatV.NaNEq.cvt_approx_f32_bf16` / `cvt_approx_f32_f16`.

A layer norm's deviations `x − mean` and its variance are in `TVA.Proof.Norm.LayerNorm`.

Everything is in the namespace `TVA.Norm`.
-/
namespace TVA.Norm

/-! ## Real numbers -/

/-- **A perturbed inverse square root.** For `V > 0` and `|v − V| ≤ ρ·V` with `0 ≤ ρ ≤ 1/8`,
`|1/√v − 1/√V| ≤ (2/3)·ρ·(1/√V)`. -/
theorem inv_sqrt_pert {v V ρ : ℝ} (hV : 0 < V) (hρ0 : 0 ≤ ρ) (hρ : ρ ≤ 1 / 8)
    (h : |v - V| ≤ ρ * V) :
    |1 / Real.sqrt v - 1 / Real.sqrt V| ≤ (2 / 3) * ρ * (1 / Real.sqrt V) := by
  have hvlo : (1 - ρ) * V ≤ v := by have := (abs_le.mp h).1; nlinarith
  have hv : 0 < v := by
    have : 0 < (1 - ρ) * V := mul_pos (by linarith) hV
    linarith
  set a := Real.sqrt v with ha
  set b := Real.sqrt V with hb
  have ha0 : 0 < a := Real.sqrt_pos.mpr hv
  have hb0 : 0 < b := Real.sqrt_pos.mpr hV
  have ha2 : a * a = v := Real.mul_self_sqrt hv.le
  have hb2 : b * b = V := Real.mul_self_sqrt hV.le
  have hab : (1 - ρ) * b ≤ a := by
    by_contra hc
    replace hc := lt_of_not_ge hc
    have h1 : a * a < ((1 - ρ) * b) * ((1 - ρ) * b) := mul_self_lt_mul_self ha0.le hc
    have h2 : ((1 - ρ) * b) * ((1 - ρ) * b) = (1 - ρ) * (1 - ρ) * V := by rw [← hb2]; ring
    have h3 : (1 - ρ) * (1 - ρ) * V ≤ (1 - ρ) * V := by
      have : (1 - ρ) * (1 - ρ) ≤ 1 - ρ := by nlinarith
      nlinarith
    linarith
  have hid : (1 / a - 1 / b) * (a * b * (a + b)) = V - v := by
    field_simp
    rw [← ha2, ← hb2]
    ring
  have hD : (3 / 2) * (b * b * b) ≤ a * b * (a + b) := by
    have h1 : (1 - ρ) * b * b * ((2 - ρ) * b) ≤ a * b * (a + b) := by
      have h2 : (1 - ρ) * b * b ≤ a * b := mul_le_mul_of_nonneg_right hab hb0.le
      have h3 : (2 - ρ) * b ≤ a + b := by linarith
      exact mul_le_mul h2 h3 (by nlinarith) (by positivity)
    have h4 : (3 / 2) * (b * b * b) ≤ (1 - ρ) * b * b * ((2 - ρ) * b) := by
      have h5 : (3 / 2 : ℝ) ≤ (1 - ρ) * (2 - ρ) := by nlinarith
      have h6 : 0 ≤ b * b * b := by positivity
      nlinarith
    linarith
  have hkey : |1 / a - 1 / b| * ((3 / 2) * (b * b * b)) ≤ ρ * (b * b) := by
    have h1 : |1 / a - 1 / b| * ((3 / 2) * (b * b * b)) ≤ |1 / a - 1 / b| * (a * b * (a + b)) :=
      mul_le_mul_of_nonneg_left hD (abs_nonneg _)
    have h2 : |1 / a - 1 / b| * (a * b * (a + b)) = |V - v| := by
      rw [← hid, abs_mul, abs_of_pos (by positivity : 0 < a * b * (a + b))]
    have h3 : |V - v| ≤ ρ * (b * b) := by rw [abs_sub_comm, hb2]; exact h
    linarith
  have hpos : 0 < (3 / 2) * (b * b * b) := by positivity
  have hR : (2 / 3) * ρ * (1 / b) * ((3 / 2) * (b * b * b)) = ρ * (b * b) := by
    field_simp
  rw [← hR] at hkey
  exact le_of_mul_le_mul_right hkey hpos

/-- **An approximate inverse square root of a perturbed value.** If `r` is within `c·(1/√v)` of
`1/√v` and `v` within `ρ·V` of `V > 0` (`0 ≤ ρ ≤ 1/8`), then `r` is within
`((2/3)·ρ + c·(1 + (2/3)·ρ))·(1/√V)` of `1/√V`. -/
theorem inv_sqrt_of_rel {r v V ρ c : ℝ} (hV : 0 < V) (hρ0 : 0 ≤ ρ) (hρ : ρ ≤ 1 / 8)
    (hc : 0 ≤ c) (hv : |v - V| ≤ ρ * V) (hr : |r - 1 / Real.sqrt v| ≤ c * (1 / Real.sqrt v)) :
    |r - 1 / Real.sqrt V| ≤ ((2 / 3) * ρ + c * (1 + (2 / 3) * ρ)) * (1 / Real.sqrt V) := by
  have hp := inv_sqrt_pert hV hρ0 hρ hv
  have hle : 1 / Real.sqrt v ≤ (1 + (2 / 3) * ρ) * (1 / Real.sqrt V) := by
    have := (abs_le.mp hp).2; linarith
  have h1 : c * (1 / Real.sqrt v) ≤ c * ((1 + (2 / 3) * ρ) * (1 / Real.sqrt V)) :=
    mul_le_mul_of_nonneg_left hle hc
  have htri : |r - 1 / Real.sqrt V| ≤ |r - 1 / Real.sqrt v| + |1 / Real.sqrt v - 1 / Real.sqrt V| :=
    abs_sub_le _ _ _
  have e : ((2 / 3) * ρ + c * (1 + (2 / 3) * ρ)) * (1 / Real.sqrt V) =
      (2 / 3) * ρ * (1 / Real.sqrt V) + c * ((1 + (2 / 3) * ρ) * (1 / Real.sqrt V)) := by ring
  rw [e]; linarith

/-- **A perturbed inverse square root, sharp.** For `V > 0` and `|v − V| ≤ ρ·V` with
`0 ≤ ρ < 1`, `|1/√v − 1/√V| ≤ ρ/((2 − ρ)(1 − ρ))·(1/√V)` (about `ρ/2` for small `ρ`, against
`inv_sqrt_pert`'s `(2/3)·ρ`). -/
theorem inv_sqrt_pert_sharp {v V ρ : ℝ} (hV : 0 < V) (hρ0 : 0 ≤ ρ) (hρ : ρ < 1)
    (h : |v - V| ≤ ρ * V) :
    |1 / Real.sqrt v - 1 / Real.sqrt V| ≤ ρ / ((2 - ρ) * (1 - ρ)) * (1 / Real.sqrt V) := by
  have hvlo : (1 - ρ) * V ≤ v := by have := (abs_le.mp h).1; nlinarith
  have hv : 0 < v := by
    have : 0 < (1 - ρ) * V := mul_pos (by linarith) hV
    linarith
  set a := Real.sqrt v with ha
  set b := Real.sqrt V with hb
  have ha0 : 0 < a := Real.sqrt_pos.mpr hv
  have hb0 : 0 < b := Real.sqrt_pos.mpr hV
  have ha2 : a * a = v := Real.mul_self_sqrt hv.le
  have hb2 : b * b = V := Real.mul_self_sqrt hV.le
  have hab : (1 - ρ) * b ≤ a := by
    by_contra hc
    replace hc := lt_of_not_ge hc
    have h1 : a * a < ((1 - ρ) * b) * ((1 - ρ) * b) := mul_self_lt_mul_self ha0.le hc
    have h2 : ((1 - ρ) * b) * ((1 - ρ) * b) = (1 - ρ) * (1 - ρ) * V := by rw [← hb2]; ring
    have h3 : (1 - ρ) * (1 - ρ) * V ≤ (1 - ρ) * V := by
      have : (1 - ρ) * (1 - ρ) ≤ 1 - ρ := by nlinarith
      nlinarith
    linarith
  have hid : (1 / a - 1 / b) * (a * b * (a + b)) = V - v := by
    field_simp
    rw [← ha2, ← hb2]
    ring
  set K := (2 - ρ) * (1 - ρ) with hK
  have hK0 : 0 < K := by rw [hK]; exact mul_pos (by linarith) (by linarith)
  have hD : K * (b * b * b) ≤ a * b * (a + b) := by
    have h2 : (1 - ρ) * b * b ≤ a * b := mul_le_mul_of_nonneg_right hab hb0.le
    have h3 : (2 - ρ) * b ≤ a + b := by linarith
    have h1 : (1 - ρ) * b * b * ((2 - ρ) * b) ≤ a * b * (a + b) :=
      mul_le_mul h2 h3 (by nlinarith) (by positivity)
    have e : K * (b * b * b) = (1 - ρ) * b * b * ((2 - ρ) * b) := by rw [hK]; ring
    linarith
  have hkey : |1 / a - 1 / b| * (K * (b * b * b)) ≤ ρ * (b * b) := by
    have h1 : |1 / a - 1 / b| * (K * (b * b * b)) ≤ |1 / a - 1 / b| * (a * b * (a + b)) :=
      mul_le_mul_of_nonneg_left hD (abs_nonneg _)
    have h2 : |1 / a - 1 / b| * (a * b * (a + b)) = |V - v| := by
      rw [← hid, abs_mul, abs_of_pos (by positivity : 0 < a * b * (a + b))]
    have h3 : |V - v| ≤ ρ * (b * b) := by rw [abs_sub_comm, hb2]; exact h
    linarith
  have hpos : 0 < K * (b * b * b) := by positivity
  have hR : ρ / K * (1 / b) * (K * (b * b * b)) = ρ * (b * b) := by
    field_simp
  rw [← hR] at hkey
  exact le_of_mul_le_mul_right hkey hpos

/-- **An approximate inverse square root of a perturbed value, sharp.** If `r` is within
`c·(1/√v)` of `1/√v` and `v` within `ρ·V` of `V > 0` (`0 ≤ ρ < 1`), then with
`κ = ρ/((2 − ρ)(1 − ρ))`, `r` is within `(κ + c·(1 + κ))·(1/√V)` of `1/√V`. -/
theorem inv_sqrt_of_rel_sharp {r v V ρ c : ℝ} (hV : 0 < V) (hρ0 : 0 ≤ ρ) (hρ : ρ < 1)
    (hc : 0 ≤ c) (hv : |v - V| ≤ ρ * V) (hr : |r - 1 / Real.sqrt v| ≤ c * (1 / Real.sqrt v)) :
    |r - 1 / Real.sqrt V| ≤
      (ρ / ((2 - ρ) * (1 - ρ)) + c * (1 + ρ / ((2 - ρ) * (1 - ρ)))) * (1 / Real.sqrt V) := by
  have hp := inv_sqrt_pert_sharp hV hρ0 hρ hv
  set κ := ρ / ((2 - ρ) * (1 - ρ)) with hκ
  have hle : 1 / Real.sqrt v ≤ (1 + κ) * (1 / Real.sqrt V) := by
    have := (abs_le.mp hp).2; linarith
  have h1 : c * (1 / Real.sqrt v) ≤ c * ((1 + κ) * (1 / Real.sqrt V)) :=
    mul_le_mul_of_nonneg_left hle hc
  have htri : |r - 1 / Real.sqrt V| ≤ |r - 1 / Real.sqrt v| + |1 / Real.sqrt v - 1 / Real.sqrt V| :=
    abs_sub_le _ _ _
  have e : (κ + c * (1 + κ)) * (1 / Real.sqrt V) =
      κ * (1 / Real.sqrt V) + c * ((1 + κ) * (1 / Real.sqrt V)) := by ring
  rw [e]; linarith

/-! ## The factor `rstd` -/

/-- A finite `float32` is at most `2^128` in magnitude. -/
private theorem toReal_le_two_pow128 {x : F32} (hx : x.isFinite = true) : x.toReal ≤ 2 ^ (128 : ℤ) := by
  have h1 := (abs_le.mp (FloatV.abs_toReal_le_maxVal Format.binary32_regular hx)).2
  rw [Format.binary32_maxVal_real] at h1
  have e : ((2 ^ 24 - 1) * 2 ^ 104 : ℝ) ≤ 2 ^ (128 : ℤ) := by norm_num
  linarith

/-- `2^-64 ≤ 1/√x` for `0 < x ≤ 2^128`. -/
private theorem inv_sqrt_ge {x : ℝ} (hx : 0 < x) (h : x ≤ 2 ^ (128 : ℤ)) :
    (2 : ℝ) ^ (-64 : ℤ) ≤ 1 / Real.sqrt x := by
  have hs : Real.sqrt x ≤ 2 ^ (64 : ℤ) := by
    have e : Real.sqrt ((2 : ℝ) ^ (128 : ℤ)) = 2 ^ (64 : ℤ) := by
      rw [Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity)]; norm_num
    rw [← e]; exact Real.sqrt_le_sqrt h
  have hsp : 0 < Real.sqrt x := Real.sqrt_pos.mpr hx
  rw [le_div_iff₀ hsp]
  have : (2 : ℝ) ^ (-64 : ℤ) * 2 ^ (64 : ℤ) = 1 := by norm_num
  nlinarith [show (0 : ℝ) ≤ 2 ^ (-64 : ℤ) by positivity]

/-- From `|v − V| ≤ ρ·V`, `ρ ≤ 1/8` and `V ≥ 2^-125`: `v ≥ 2^-126`. -/
private theorem v_ge {v V ρ : ℝ} (hV : (2 : ℝ) ^ (-125 : ℤ) ≤ V) (hρ : ρ ≤ 1 / 8)
    (hv : |v - V| ≤ ρ * V) : (2 : ℝ) ^ (-126 : ℤ) ≤ v := by
  have h1 := (abs_le.mp hv).1
  have hV0 : 0 ≤ V := le_trans (by positivity) hV
  have h2 : (7 / 8) * V ≤ v := by nlinarith
  have h3 : (2 : ℝ) ^ (-126 : ℤ) ≤ (7 / 8) * 2 ^ (-125 : ℤ) := by norm_num
  exact h3.trans ((mul_le_mul_of_nonneg_left hV (by norm_num : (0 : ℝ) ≤ 7 / 8)).trans h2)

/-- **`tl.math.rsqrt(v)` against `1/√v`** (`Device.RsqrtF32`): for a finite `v ≥ 2^-126`, the result
is finite and within `(2^-22 + 2^-84)·(1/√v)` of `1/√v` (the absolute error charged to `1/√v`). -/
theorem rsqrt_rel {P : Platform} (hrs : Device.RsqrtF32 P) {v r : F32}
    (hvf : v.isFinite = true) (hv126 : (2 : ℝ) ^ (-126 : ℤ) ≤ v.toReal)
    (hr : P.math .rsqrt .binary32 v r) :
    r.isFinite = true ∧ |r.toReal - 1 / Real.sqrt v.toReal| ≤
      ((2 : ℝ) ^ (-22 : ℤ) + 2 ^ (-84 : ℤ)) * (1 / Real.sqrt v.toReal) := by
  obtain ⟨h1, h2⟩ := hrs.apply hr hvf hv126
  refine ⟨h1, ?_⟩
  have hge := inv_sqrt_ge (lt_of_lt_of_le (by positivity) hv126) (toReal_le_two_pow128 hvf)
  have h3 : (2 : ℝ) ^ (-149 : ℤ) ≤ 2 ^ (-84 : ℤ) * (1 / Real.sqrt v.toReal) := by
    have := mul_le_mul_of_nonneg_left hge (by positivity : (0 : ℝ) ≤ 2 ^ (-84 : ℤ))
    have e : (2 : ℝ) ^ (-84 : ℤ) * 2 ^ (-64 : ℤ) = 2 ^ (-148 : ℤ) := by norm_num
    have e2 : (2 : ℝ) ^ (-149 : ℤ) ≤ 2 ^ (-148 : ℤ) := by norm_num
    linarith
  have e : ((2 : ℝ) ^ (-22 : ℤ) + 2 ^ (-84 : ℤ)) * (1 / Real.sqrt v.toReal) =
      2 ^ (-22 : ℤ) * (1 / Real.sqrt v.toReal) + 2 ^ (-84 : ℤ) * (1 / Real.sqrt v.toReal) := by ring
  rw [e]; linarith

/-- **`1.0 / tl.sqrt(v)` against `1/√v`** (`Device.SqrtF32`, then `Device.DivFull` with an exact
`1`): for a finite `v ≥ 2^-126`, the result is finite and within `(2^-21 + 2^-40)·(1/√v)` of
`1/√v`. -/
theorem sqrt_div_rel {P : Platform} (hsq : Device.SqrtF32 P) (hdiv : Device.DivFull P)
    {v s one r : F32} (hvf : v.isFinite = true) (hv126 : (2 : ℝ) ^ (-126 : ℤ) ≤ v.toReal)
    (hs : P.math .sqrt .binary32 v s)
    (hof : one.isFinite = true) (hov : one.toReal = 1) (hr : P.div .binary32 one s r) :
    r.isFinite = true ∧ |r.toReal - 1 / Real.sqrt v.toReal| ≤
      ((2 : ℝ) ^ (-21 : ℤ) + 2 ^ (-40 : ℤ)) * (1 / Real.sqrt v.toReal) := by
  have hvpos : 0 < v.toReal := lt_of_lt_of_le (by positivity) hv126
  obtain ⟨hsf, hserr⟩ := hsq.apply hs hvf (Or.inr hv126)
  set w := Real.sqrt v.toReal with hw
  have hw0 : 0 < w := Real.sqrt_pos.mpr hvpos
  -- `2^-63 ≤ w`, `1/w ≥ 2^-64`
  have hw63 : (2 : ℝ) ^ (-63 : ℤ) ≤ w := by
    have e : Real.sqrt ((2 : ℝ) ^ (-126 : ℤ)) = 2 ^ (-63 : ℤ) := by
      rw [Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity)]; norm_num
    rw [← e]; exact Real.sqrt_le_sqrt hv126
  have hW64 := inv_sqrt_ge hvpos (toReal_le_two_pow128 hvf)
  rw [← hw] at hW64
  set W := 1 / w with hWdef
  have hWw : W * w = 1 := by rw [hWdef]; field_simp
  have hW0 : 0 < W := by positivity
  -- `|s − w| ≤ σ·w`, `σ = 2^-22 + 2^-86`
  set σ : ℝ := 2 ^ (-22 : ℤ) + 2 ^ (-86 : ℤ) with hσ
  have hsw : |s.toReal - w| ≤ σ * w := by
    have h1 : (2 : ℝ) ^ (-149 : ℤ) ≤ 2 ^ (-86 : ℤ) * w := by
      have := mul_le_mul_of_nonneg_left hw63 (by positivity : (0 : ℝ) ≤ 2 ^ (-86 : ℤ))
      have e : (2 : ℝ) ^ (-86 : ℤ) * 2 ^ (-63 : ℤ) = 2 ^ (-149 : ℤ) := by norm_num
      linarith
    rw [hσ]; linarith
  have hσ1 : σ ≤ 1 / 1000000 := by rw [hσ]; norm_num
  have hσ0 : 0 ≤ σ := by rw [hσ]; positivity
  clear_value σ W w
  have hslo : (1 - σ) * w ≤ s.toReal := by have := (abs_le.mp hsw).1; linarith
  have hs0 : 0 < s.toReal := by
    have : 0 < (1 - σ) * w := mul_pos (by linarith) hw0
    linarith
  -- the quotient `1/s`
  have hq : one.toReal / s.toReal = 1 / s.toReal := by rw [hov]
  have hinvs : 1 / s.toReal ≤ (1 + 2 * σ) * W := by
    rw [div_le_iff₀ hs0]
    have h1 : (1 + 2 * σ) * W * ((1 - σ) * w) ≤ (1 + 2 * σ) * W * s.toReal :=
      mul_le_mul_of_nonneg_left hslo (by positivity)
    have e : (1 + 2 * σ) * W * ((1 - σ) * w) = (1 + 2 * σ) * (1 - σ) * (W * w) := by ring
    rw [e, hWw] at h1
    have : 1 ≤ (1 + 2 * σ) * (1 - σ) := by nlinarith
    linarith
  have hinvs0 : 0 < 1 / s.toReal := by positivity
  have hW63 : W ≤ 2 ^ (63 : ℤ) := by
    rw [hWdef, div_le_iff₀ hw0]
    have : (2 : ℝ) ^ (63 : ℤ) * 2 ^ (-63 : ℤ) = 1 := by norm_num
    nlinarith [show (0 : ℝ) ≤ 2 ^ (63 : ℤ) by positivity]
  have hq126 : |one.toReal / s.toReal| ≤ (2 : ℝ) ^ (126 : ℤ) := by
    rw [hq, abs_of_pos hinvs0]
    have h1 : (1 + 2 * σ) * W ≤ 2 * 2 ^ (63 : ℤ) := by
      have : 1 + 2 * σ ≤ 2 := by linarith
      nlinarith
    have e : (2 : ℝ) * 2 ^ (63 : ℤ) ≤ 2 ^ (126 : ℤ) := by norm_num
    linarith
  obtain ⟨hrf, hrerr⟩ := hdiv.apply hr hof hsf hs0.ne' hq126
  rw [hq, abs_of_pos hinvs0] at hrerr
  refine ⟨hrf, ?_⟩
  -- `|1/s − W| ≤ σ·(1 + 2σ)·W`
  have hdiff : |1 / s.toReal - W| ≤ σ * ((1 + 2 * σ) * W) := by
    have e : 1 / s.toReal - W = (w - s.toReal) * (1 / s.toReal) * W := by
      rw [hWdef]; field_simp
    rw [e, abs_mul, abs_mul, abs_of_pos hinvs0, abs_of_pos hW0, abs_sub_comm]
    have h1 : |s.toReal - w| * (1 / s.toReal) ≤ σ * w * ((1 + 2 * σ) * W) :=
      mul_le_mul hsw hinvs (by positivity) (by positivity)
    have h2 := mul_le_mul_of_nonneg_right h1 hW0.le
    have e2 : σ * w * ((1 + 2 * σ) * W) * W = σ * ((1 + 2 * σ) * W) * (W * w) := by ring
    rw [e2, hWw, mul_one] at h2
    exact h2
  have h148 : (2 : ℝ) ^ (-148 : ℤ) ≤ 2 ^ (-84 : ℤ) * W := by
    have := mul_le_mul_of_nonneg_left hW64 (by positivity : (0 : ℝ) ≤ 2 ^ (-84 : ℤ))
    have e : (2 : ℝ) ^ (-84 : ℤ) * 2 ^ (-64 : ℤ) = 2 ^ (-148 : ℤ) := by norm_num
    linarith
  have htri : |r.toReal - W| ≤ |r.toReal - 1 / s.toReal| + |1 / s.toReal - W| := abs_sub_le _ _ _
  have h22 : (2 : ℝ) ^ (-22 : ℤ) * (1 / s.toReal) ≤ 2 ^ (-22 : ℤ) * ((1 + 2 * σ) * W) :=
    mul_le_mul_of_nonneg_left hinvs (by positivity)
  have hcoef : (2 : ℝ) ^ (-22 : ℤ) * (1 + 2 * σ) + σ * (1 + 2 * σ) + 2 ^ (-84 : ℤ) ≤
      2 ^ (-21 : ℤ) + 2 ^ (-40 : ℤ) := by rw [hσ]; norm_num
  have hcW := mul_le_mul_of_nonneg_right hcoef hW0.le
  have e : ((2 : ℝ) ^ (-22 : ℤ) * (1 + 2 * σ) + σ * (1 + 2 * σ) + 2 ^ (-84 : ℤ)) * W =
      2 ^ (-22 : ℤ) * ((1 + 2 * σ) * W) + σ * ((1 + 2 * σ) * W) + 2 ^ (-84 : ℤ) * W := by ring
  rw [e] at hcW
  generalize (2 : ℝ) ^ (-22 : ℤ) = k22 at *
  generalize (2 : ℝ) ^ (-84 : ℤ) = k84 at *
  generalize (2 : ℝ) ^ (-148 : ℤ) = k148 at *
  generalize (2 : ℝ) ^ (-21 : ℤ) + 2 ^ (-40 : ℤ) = k at *
  linarith

/-- **`rstd = tl.math.rsqrt(v)`** (`Device.RsqrtF32`). For a finite `v` within `ρ·V` of
`V ≥ 2^-125` (`0 ≤ ρ ≤ 1/8`), the result is finite and within
`((2/3)·ρ + (2^-22 + 2^-84)·(1 + (2/3)·ρ))·(1/√V)` of `1/√V`. -/
theorem rstd_rsqrt {P : Platform} (hrs : Device.RsqrtF32 P) {v r : F32} {V ρ : ℝ}
    (hV : (2 : ℝ) ^ (-125 : ℤ) ≤ V) (hρ0 : 0 ≤ ρ) (hρ : ρ ≤ 1 / 8)
    (hvf : v.isFinite = true) (hv : |v.toReal - V| ≤ ρ * V) (hr : P.math .rsqrt .binary32 v r) :
    r.isFinite = true ∧ |r.toReal - 1 / Real.sqrt V| ≤
      ((2 / 3) * ρ + ((2 : ℝ) ^ (-22 : ℤ) + 2 ^ (-84 : ℤ)) * (1 + (2 / 3) * ρ)) * (1 / Real.sqrt V) := by
  have hV0 : 0 < V := lt_of_lt_of_le (by positivity) hV
  obtain ⟨h1, h2⟩ := rsqrt_rel hrs hvf (v_ge hV hρ hv) hr
  exact ⟨h1, inv_sqrt_of_rel hV0 hρ0 hρ (by positivity) hv h2⟩

/-- **`rstd = 1.0 / tl.sqrt(v)`** (`Device.SqrtF32`, then `Device.DivFull` with an exact `1`).
For a finite `v` within `ρ·V` of `V ≥ 2^-125` (`0 ≤ ρ ≤ 1/8`), the result is finite and within
`((2/3)·ρ + (2^-21 + 2^-40)·(1 + (2/3)·ρ))·(1/√V)` of `1/√V`. -/
theorem rstd_sqrt_div {P : Platform} (hsq : Device.SqrtF32 P) (hdiv : Device.DivFull P)
    {v s one r : F32} {V ρ : ℝ}
    (hV : (2 : ℝ) ^ (-125 : ℤ) ≤ V) (hρ0 : 0 ≤ ρ) (hρ : ρ ≤ 1 / 8)
    (hvf : v.isFinite = true) (hv : |v.toReal - V| ≤ ρ * V) (hs : P.math .sqrt .binary32 v s)
    (hof : one.isFinite = true) (hov : one.toReal = 1) (hr : P.div .binary32 one s r) :
    r.isFinite = true ∧ |r.toReal - 1 / Real.sqrt V| ≤
      ((2 / 3) * ρ + ((2 : ℝ) ^ (-21 : ℤ) + 2 ^ (-40 : ℤ)) * (1 + (2 / 3) * ρ)) * (1 / Real.sqrt V) := by
  have hV0 : 0 < V := lt_of_lt_of_le (by positivity) hV
  obtain ⟨h1, h2⟩ := sqrt_div_rel hsq hdiv hvf (v_ge hV hρ hv) hs hof hov hr
  exact ⟨h1, inv_sqrt_of_rel hV0 hρ0 hρ (by positivity) hv h2⟩

/-! ## Sharp forms: `ρ/((2 − ρ)(1 − ρ))` instead of `(2/3)·ρ` -/

/-- From `|v − V| ≤ ρ·V`, `ρ ≤ 1/2` and `V ≥ 2^-125`: `v ≥ 2^-126`. -/
private theorem v_ge_half {v V ρ : ℝ} (hV : (2 : ℝ) ^ (-125 : ℤ) ≤ V) (hρ : ρ ≤ 1 / 2)
    (hv : |v - V| ≤ ρ * V) : (2 : ℝ) ^ (-126 : ℤ) ≤ v := by
  have h1 := (abs_le.mp hv).1
  have hV0 : 0 ≤ V := le_trans (by positivity) hV
  have h2 : (1 / 2) * V ≤ v := by nlinarith
  have h3 : (2 : ℝ) ^ (-126 : ℤ) = (1 / 2) * 2 ^ (-125 : ℤ) := by norm_num
  rw [h3]
  exact (mul_le_mul_of_nonneg_left hV (by norm_num : (0 : ℝ) ≤ 1 / 2)).trans h2

/-- **`rstd = tl.math.rsqrt(v)`, sharp** (`Device.RsqrtF32`). For a finite `v` within `ρ·V` of
`V ≥ 2^-125` (`0 ≤ ρ ≤ 1/2`), with `κ = ρ/((2 − ρ)(1 − ρ))`, the result is finite and within
`(κ + (2^-22 + 2^-84)·(1 + κ))·(1/√V)` of `1/√V`. -/
theorem rstd_rsqrt_sharp {P : Platform} (hrs : Device.RsqrtF32 P) {v r : F32} {V ρ : ℝ}
    (hV : (2 : ℝ) ^ (-125 : ℤ) ≤ V) (hρ0 : 0 ≤ ρ) (hρ : ρ ≤ 1 / 2)
    (hvf : v.isFinite = true) (hv : |v.toReal - V| ≤ ρ * V) (hr : P.math .rsqrt .binary32 v r) :
    r.isFinite = true ∧ |r.toReal - 1 / Real.sqrt V| ≤
      (ρ / ((2 - ρ) * (1 - ρ)) + ((2 : ℝ) ^ (-22 : ℤ) + 2 ^ (-84 : ℤ)) *
        (1 + ρ / ((2 - ρ) * (1 - ρ)))) * (1 / Real.sqrt V) := by
  have hV0 : 0 < V := lt_of_lt_of_le (by positivity) hV
  obtain ⟨h1, h2⟩ := rsqrt_rel hrs hvf (v_ge_half hV hρ hv) hr
  exact ⟨h1, inv_sqrt_of_rel_sharp hV0 hρ0 (by linarith) (by positivity) hv h2⟩

/-- **`rstd = 1.0 / tl.sqrt(v)`, sharp** (`Device.SqrtF32`, then `Device.DivFull` with an exact
`1`). For a finite `v` within `ρ·V` of `V ≥ 2^-125` (`0 ≤ ρ ≤ 1/2`), with
`κ = ρ/((2 − ρ)(1 − ρ))`, the result is finite and within `(κ + (2^-21 + 2^-40)·(1 + κ))·(1/√V)`
of `1/√V`. -/
theorem rstd_sqrt_div_sharp {P : Platform} (hsq : Device.SqrtF32 P) (hdiv : Device.DivFull P)
    {v s one r : F32} {V ρ : ℝ}
    (hV : (2 : ℝ) ^ (-125 : ℤ) ≤ V) (hρ0 : 0 ≤ ρ) (hρ : ρ ≤ 1 / 2)
    (hvf : v.isFinite = true) (hv : |v.toReal - V| ≤ ρ * V) (hs : P.math .sqrt .binary32 v s)
    (hof : one.isFinite = true) (hov : one.toReal = 1) (hr : P.div .binary32 one s r) :
    r.isFinite = true ∧ |r.toReal - 1 / Real.sqrt V| ≤
      (ρ / ((2 - ρ) * (1 - ρ)) + ((2 : ℝ) ^ (-21 : ℤ) + 2 ^ (-40 : ℤ)) *
        (1 + ρ / ((2 - ρ) * (1 - ρ)))) * (1 / Real.sqrt V) := by
  have hV0 : 0 < V := lt_of_lt_of_le (by positivity) hV
  obtain ⟨h1, h2⟩ := sqrt_div_rel hsq hdiv hvf (v_ge_half hV hρ hv) hs hof hov hr
  exact ⟨h1, inv_sqrt_of_rel_sharp hV0 hρ0 (by linarith) (by positivity) hv h2⟩

/-! ## The row statistic -/

/-- **One lane's square** `x * x` (`tl.mul`) of a finite `float32` `|x| ≤ 2^63`: finite and within
`2^-24·x² + 2^-150` of `x²`. -/
theorem sq_err {x r : F32} (h : FloatV.NaNEq (FloatV.mul x x) r) (hx : x.isFinite = true)
    (hx63 : |x.toReal| ≤ 2 ^ (63 : ℤ)) :
    r.isFinite = true ∧ |r.toReal - x.toReal ^ 2| ≤ 2 ^ (-24 : ℤ) * x.toReal ^ 2 + 2 ^ (-150 : ℤ) := by
  have hsq : |x.toReal * x.toReal| = x.toReal ^ 2 := by
    rw [← pow_two, abs_of_nonneg (sq_nonneg _)]
  have hroom : |x.toReal * x.toReal| ≤ (2 : ℝ) ^ (127 : ℤ) := by
    rw [hsq, ← sq_abs]
    have h1 : |x.toReal| ^ 2 ≤ ((2 : ℝ) ^ (63 : ℤ)) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) hx63 2
    have e : ((2 : ℝ) ^ (63 : ℤ)) ^ 2 ≤ 2 ^ (127 : ℤ) := by norm_num
    linarith
  obtain ⟨h1, h2⟩ := h.mul_err_f32 hx hx hroom
  rw [hsq, ← pow_two] at h2
  exact ⟨h1, h2⟩

/-- **One lane's square with room `x² ≤ 2^127`** (`tl.mul` of a finite `float32` by itself):
finite and within `2^-24·x² + 2^-150` of `x²`. `Norm.sq_err` with the room stated on the square. -/
theorem sq_err_of_sq_le {x r : F32} (h : FloatV.NaNEq (FloatV.mul x x) r) (hx : x.isFinite = true)
    (hroom : x.toReal ^ 2 ≤ (2 : ℝ) ^ (127 : ℤ)) :
    r.isFinite = true ∧ |r.toReal - x.toReal ^ 2| ≤ 2 ^ (-24 : ℤ) * x.toReal ^ 2 + 2 ^ (-150 : ℤ) := by
  have hsq : |x.toReal * x.toReal| = x.toReal ^ 2 := by
    rw [← pow_two, abs_of_nonneg (sq_nonneg _)]
  obtain ⟨h1, h2⟩ := h.mul_err_f32 hx hx (by rw [hsq]; exact hroom)
  rw [hsq, ← pow_two] at h2
  exact ⟨h1, h2⟩

/-- **The sum of squares of a row**: `tl.sum` (fusable additions along a tree `t` of depth at most
`D`, `(1 + 3·2^-24)^D ≤ 1 + c`) of `n` leaves, each finite and within `2^-24·aⱼ + 2^-150` of
`aⱼ ≥ 0` (`Norm.sq_err` with `aⱼ = xⱼ²`): finite and within
`(2^-24 + c·(1 + 2^-24))·A + 5·n·(1 + c)·2^-150` of `A = Σ aⱼ`, given room
`(1 + c)·((1 + 2^-24)·A + 5·n·2^-150) ≤ 2^127 − 2^104`. -/
theorem sumsq_err {fusion : Bool} {n D : ℕ} {t : Tree} {leaf : ℕ → F32} {s : F32} {a : ℕ → ℝ}
    {c : ℚ} (ha : ∀ j, j < n → 0 ≤ a j)
    (hleaf : ∀ j, j < n → (leaf j).isFinite = true ∧
      |(leaf j).toReal - a j| ≤ 2 ^ (-24 : ℤ) * a j + 2 ^ (-150 : ℤ))
    (hcov : t.Covers n) (hd : t.depth ≤ D) (hev : t.Eval (AddRel fusion) leaf s)
    (hc : (1 + 3 * (2 : ℚ) ^ (-24 : ℤ)) ^ D ≤ 1 + c)
    (hroom : (1 + (c : ℝ)) * ((1 + 2 ^ (-24 : ℤ)) * ∑ j ∈ Finset.range n, a j +
      5 * n * 2 ^ (-150 : ℤ)) ≤ 2 ^ (127 : ℤ) - 2 ^ (104 : ℤ)) :
    s.isFinite = true ∧ |s.toReal - ∑ j ∈ Finset.range n, a j| ≤
      (2 ^ (-24 : ℤ) + (c : ℝ) * (1 + 2 ^ (-24 : ℤ))) * ∑ j ∈ Finset.range n, a j +
        5 * n * (1 + (c : ℝ)) * 2 ^ (-150 : ℤ) := by
  set A := ∑ j ∈ Finset.range n, a j with hAdef
  have hc0 : (0 : ℚ) ≤ c := by
    have := Tree.one_le_pow (by positivity : (0 : ℚ) ≤ 3 * (2 : ℚ) ^ (-24 : ℤ)) D; linarith
  have hc0R : (0 : ℝ) ≤ c := by exact_mod_cast hc0
  have hS1 : ∑ j ∈ Finset.range n, ((2 : ℝ) ^ (-24 : ℤ) * |a j| + 2 ^ (-150 : ℤ)) =
      2 ^ (-24 : ℤ) * A + n * 2 ^ (-150 : ℤ) := by
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_range, nsmul_eq_mul,
      hAdef]
    congr 2
    exact Finset.sum_congr rfl fun j hj => abs_of_nonneg (ha j (Finset.mem_range.mp hj))
  have hS2 : ∑ j ∈ Finset.range n, ((1 + (2 : ℝ) ^ (-24 : ℤ)) * |a j| + 2 ^ (-150 : ℤ)) =
      (1 + 2 ^ (-24 : ℤ)) * A + n * 2 ^ (-150 : ℤ) := by
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_range, nsmul_eq_mul,
      hAdef]
    congr 2
    exact Finset.sum_congr rfl fun j hj => abs_of_nonneg (ha j (Finset.mem_range.mp hj))
  have hn1 : ((n - 1 : ℕ) : ℝ) ≤ n := by exact_mod_cast Nat.sub_le n 1
  have hη : 4 * (2 : ℝ) ^ (-150 : ℤ) * ((n - 1 : ℕ) : ℝ) * (1 + c) ≤
      (1 + c) * (4 * n * 2 ^ (-150 : ℤ)) := by
    have := mul_le_mul_of_nonneg_left hn1 (by positivity : (0 : ℝ) ≤ 4 * 2 ^ (-150 : ℤ) * (1 + c))
    nlinarith
  obtain ⟨hfin, herr⟩ := sumc_err_approx (ρ := 2 ^ (-24 : ℤ)) (ε := 2 ^ (-150 : ℤ))
    Format.binary32_regular (by decide)
    (by rw [Format.binary32_u]; norm_num) fusion hcov hd hev
    (fun j hj => ⟨(hleaf j hj).1, by rw [abs_of_nonneg (ha j hj)]; exact (hleaf j hj).2⟩)
    (by rw [Format.binary32_u]; exact hc)
    (by
      rw [hS2, Format.binary32_eta_real, Format.binary32_maxVal_real]
      have e : (1 + (c : ℝ)) * ((1 + 2 ^ (-24 : ℤ)) * A + n * 2 ^ (-150 : ℤ)) + (1 + c) * (4 * n * 2 ^ (-150 : ℤ)) =
          (1 + (c : ℝ)) * ((1 + 2 ^ (-24 : ℤ)) * A + 5 * n * 2 ^ (-150 : ℤ)) := by ring
      have e2 : (2 : ℝ) ^ (127 : ℤ) - 2 ^ (104 : ℤ) ≤ (2 ^ 24 - 1) * 2 ^ 104 / 2 - 2 * 2 ^ (-150 : ℤ) := by
        norm_num
      generalize (2 : ℝ) ^ (-150 : ℤ) = η at *
      generalize (2 : ℝ) ^ (-24 : ℤ) = u at *
      generalize (2 : ℝ) ^ (127 : ℤ) - 2 ^ (104 : ℤ) = M at *
      linarith)
  refine ⟨hfin, herr.trans ?_⟩
  rw [hS1, hS2, Format.binary32_eta_real]
  have e : (2 : ℝ) ^ (-24 : ℤ) * A + n * 2 ^ (-150 : ℤ) + c * ((1 + 2 ^ (-24 : ℤ)) * A + n * 2 ^ (-150 : ℤ)) +
      (1 + c) * (4 * n * 2 ^ (-150 : ℤ)) =
      (2 ^ (-24 : ℤ) + (c : ℝ) * (1 + 2 ^ (-24 : ℤ))) * A + 5 * n * (1 + (c : ℝ)) * 2 ^ (-150 : ℤ) := by
    ring
  linarith

/-- **The mean**: `q = s / nf` (`/`, `Device.DivFull`) with `nf` the exact `float32` of the row
length `N ≥ 1` and `s` finite within `α·A + β` of `A ≥ 0`. With room (`(1 + α)·A + β ≤ 2^126·N`),
`q` is finite and within `(α + 2^-22·(1 + α))·(A/N) + ((1 + 2^-22)·β + 2^-148)` of `A/N`. -/
theorem mean_err {P : Platform} (hdiv : Device.DivFull P) {s nf q : F32} {A N α β : ℝ}
    (hA : 0 ≤ A) (hN : 1 ≤ N) (hβ : 0 ≤ β)
    (hsf : s.isFinite = true) (hs : |s.toReal - A| ≤ α * A + β)
    (hroom : (1 + α) * A + β ≤ 2 ^ (126 : ℤ) * N)
    (hnf : nf.isFinite = true) (hnv : nf.toReal = N) (hq : P.div .binary32 s nf q) :
    q.isFinite = true ∧ |q.toReal - A / N| ≤
      (α + 2 ^ (-22 : ℤ) * (1 + α)) * (A / N) + ((1 + 2 ^ (-22 : ℤ)) * β + 2 ^ (-148 : ℤ)) := by
  have hN0 : 0 < N := by linarith
  have hsN : |s.toReal / N - A / N| ≤ α * (A / N) + β := by
    have e : s.toReal / N - A / N = (s.toReal - A) / N := by ring
    rw [e, abs_div, abs_of_pos hN0, div_le_iff₀ hN0]
    have h1 : β ≤ β * N := le_mul_of_one_le_right hβ hN
    have e2 : (α * (A / N) + β) * N = α * A + β * N := by field_simp
    rw [e2]; linarith
  have hAN : 0 ≤ A / N := div_nonneg hA hN0.le
  have hsabs : |s.toReal / N| ≤ (1 + α) * (A / N) + β := by
    have h := abs_sub_abs_le_abs_sub (s.toReal / N) (A / N)
    rw [abs_of_nonneg hAN] at h
    linarith
  have hq126 : |s.toReal / nf.toReal| ≤ (2 : ℝ) ^ (126 : ℤ) := by
    rw [hnv, abs_div, abs_of_pos hN0, div_le_iff₀ hN0]
    have h := abs_sub_abs_le_abs_sub s.toReal A
    rw [abs_of_nonneg hA] at h
    linarith
  have hnf0 : nf.toReal ≠ 0 := by rw [hnv]; exact hN0.ne'
  obtain ⟨hqf, hqerr⟩ := hdiv.apply hq hsf hnf hnf0 hq126
  rw [hnv] at hqerr
  refine ⟨hqf, ?_⟩
  have htri : |q.toReal - A / N| ≤ |q.toReal - s.toReal / N| + |s.toReal / N - A / N| :=
    abs_sub_le _ _ _
  have h1 : (2 : ℝ) ^ (-22 : ℤ) * |s.toReal / N| ≤ 2 ^ (-22 : ℤ) * ((1 + α) * (A / N) + β) :=
    mul_le_mul_of_nonneg_left hsabs (by positivity)
  have e : (α + 2 ^ (-22 : ℤ) * (1 + α)) * (A / N) + ((1 + 2 ^ (-22 : ℤ)) * β + 2 ^ (-148 : ℤ)) =
      2 ^ (-22 : ℤ) * ((1 + α) * (A / N) + β) + 2 ^ (-148 : ℤ) + (α * (A / N) + β) := by ring
  rw [e]; linarith

/-- **`v = q + eps`** (a fusable or IEEE addition, `AddRel`), `q` finite within `a·m + b` of
`m ≥ 0` (`a ≥ 2^-24`, `b ≥ 0`), `e` the `float32` of `eps` (`FloatV.hostF32_err_real`: within
`2^-24·|eps| + 2^-150`) with `eps ≥ ε₀ > 0`. With room (`(1 + a)·m + b + (1 + 2^-24)·eps + 2^-150 ≤
2^127 − 2^104`), `v` is finite and within a relative
`a + 3·2^-24·(1 + a) + ((1 + 3·2^-24)·(b + 2^-150) + 2^-148)/ε₀` of `m + eps`: the absolute errors
are charged to `eps`. -/
theorem add_eps_err {fusion : Bool} {q e v : F32} {m eps a b ε₀ : ℝ}
    (hm : 0 ≤ m) (ha : (2 : ℝ) ^ (-24 : ℤ) ≤ a) (hb : 0 ≤ b) (hε₀ : 0 < ε₀) (heps : ε₀ ≤ eps)
    (hqf : q.isFinite = true) (hq : |q.toReal - m| ≤ a * m + b)
    (hef : e.isFinite = true) (he : |e.toReal - eps| ≤ 2 ^ (-24 : ℤ) * |eps| + 2 ^ (-150 : ℤ))
    (hroom : (1 + a) * m + b + (1 + 2 ^ (-24 : ℤ)) * eps + 2 ^ (-150 : ℤ) ≤ 2 ^ (127 : ℤ) - 2 ^ (104 : ℤ))
    (hv : AddRel fusion q e v) :
    v.isFinite = true ∧ |v.toReal - (m + eps)| ≤
      (a + 3 * 2 ^ (-24 : ℤ) * (1 + a) +
        ((1 + 3 * 2 ^ (-24 : ℤ)) * (b + 2 ^ (-150 : ℤ)) + 2 ^ (-148 : ℤ)) / ε₀) * (m + eps) := by
  have heps0 : 0 < eps := lt_of_lt_of_le hε₀ heps
  rw [abs_of_pos heps0] at he
  set u : ℝ := 2 ^ (-24 : ℤ) with hu
  set η : ℝ := 2 ^ (-150 : ℤ) with hη
  have hu0 : 0 < u := by positivity
  have hη0 : 0 < η := by positivity
  clear_value u η
  have hqa : |q.toReal| ≤ (1 + a) * m + b := by
    have h := abs_sub_abs_le_abs_sub q.toReal m
    rw [abs_of_nonneg hm] at h; linarith
  have hea : |e.toReal| ≤ (1 + u) * eps + η := by
    have h := abs_sub_abs_le_abs_sub e.toReal eps
    rw [abs_of_pos heps0] at h; linarith
  obtain ⟨hvf, hverr⟩ := FloatV.AddRel.err_real Format.binary32_regular (by decide)
    (by rw [Format.binary32_u]; norm_num) hv hqf hef (by
      rw [Format.binary32_maxVal_real, Format.binary32_eta_real]
      have e : (2 : ℝ) ^ (127 : ℤ) - 2 ^ (104 : ℤ) ≤ (2 ^ 24 - 1) * 2 ^ 104 / 2 - 2 * 2 ^ (-150 : ℤ) := by
        norm_num
      generalize (2 : ℝ) ^ (127 : ℤ) - 2 ^ (104 : ℤ) = M at *
      linarith)
  rw [Format.binary32_u_real, Format.binary32_eta_real, ← hu] at hverr
  have e4 : 4 * (2 : ℝ) ^ (-150 : ℤ) = 2 ^ (-148 : ℤ) := by norm_num
  rw [e4] at hverr
  refine ⟨hvf, ?_⟩
  have htri : |v.toReal - (m + eps)| ≤ |v.toReal - (q.toReal + e.toReal)| + |q.toReal - m| +
      |e.toReal - eps| := by
    have e1 : v.toReal - (m + eps) = (v.toReal - (q.toReal + e.toReal)) + (q.toReal - m) +
        (e.toReal - eps) := by ring
    rw [e1]; exact (abs_add_le _ _).trans (add_le_add (abs_add_le _ _) le_rfl)
  have h3 : 3 * u * (|q.toReal| + |e.toReal|) ≤ 3 * u * ((1 + a) * m + b + ((1 + u) * eps + η)) :=
    mul_le_mul_of_nonneg_left (add_le_add hqa hea) (by positivity)
  set Dabs : ℝ := (1 + 3 * u) * (b + η) + 2 ^ (-148 : ℤ) with hD
  have hD0 : 0 ≤ Dabs := by positivity
  have hDe : Dabs ≤ Dabs / ε₀ * (m + eps) := by
    rw [div_mul_eq_mul_div, le_div_iff₀ hε₀]
    have : ε₀ ≤ m + eps := by linarith
    exact mul_le_mul_of_nonneg_left this hD0
  -- the coefficient of `eps`: `u + 3u(1 + u) ≤ a + 3u(1 + a)`
  have hcoef : u + 3 * u * (1 + u) ≤ a + 3 * u * (1 + a) := by nlinarith
  have hepsc : (u + 3 * u * (1 + u)) * eps ≤ (a + 3 * u * (1 + a)) * eps :=
    mul_le_mul_of_nonneg_right hcoef heps0.le
  have e2 : (a + 3 * u * (1 + a) + Dabs / ε₀) * (m + eps) =
      (a + 3 * u * (1 + a)) * m + (a + 3 * u * (1 + a)) * eps + Dabs / ε₀ * (m + eps) := by ring
  rw [e2]
  have e3 : 3 * u * ((1 + a) * m + b + ((1 + u) * eps + η)) + 2 ^ (-148 : ℤ) + (a * m + b) +
      (u * eps + η) = (a + 3 * u * (1 + a)) * m + (u + 3 * u * (1 + u)) * eps + Dabs := by
    rw [hD]; ring
  generalize (2 : ℝ) ^ (-148 : ℤ) = k at *
  linarith

/-! ## The output element -/

/-- **One output element**, `z2 = (x * r) * c` (two `float32` products): `x` exact (`X`), `r`
within `ρ·R` of `R > 0`, the weight `c` within `ω·|W| + θ` of `W` (`ω = θ = 0` for an exact
weight), `|X|·R ≤ K`, with room. With `u = 2^-24`, `η = 2^-150` and `α₁ = ρ + u·(1 + ρ)`, `z2` is
finite and within `κ·|X·R·W| + λ·|W| + μ` of `X·R·W`, where
`κ = (1 + u)·(α₁·(1 + ω) + ω) + u`, `λ = (1 + u)·η·(1 + ω)` and
`μ = (1 + u)·((1 + α₁)·θ·K + η·θ) + η`. -/
theorem elem_err {xf r cf z1 z2 : F32} {X R W ρ ω θ K : ℝ}
    (hxf : xf.isFinite = true) (hxv : xf.toReal = X) (hrf : r.isFinite = true) (hR : 0 < R)
    (hρ : 0 ≤ ρ) (hρ1 : ρ ≤ 1) (hr : |r.toReal - R| ≤ ρ * R)
    (hcf : cf.isFinite = true) (hθ : 0 ≤ θ) (hc : |cf.toReal - W| ≤ ω * |W| + θ)
    (hK : |X| * R ≤ K)
    (hroom1 : (1 + ρ) * K ≤ 2 ^ (127 : ℤ))
    (hroom2 : ((1 + ρ) * (1 + 2 ^ (-24 : ℤ)) * K + 2 ^ (-150 : ℤ)) * ((1 + ω) * |W| + θ) ≤
      2 ^ (127 : ℤ))
    (h1 : FloatV.NaNEq (FloatV.mul xf r) z1) (h2 : FloatV.NaNEq (FloatV.mul z1 cf) z2) :
    z2.isFinite = true ∧ |z2.toReal - X * R * W| ≤
      ((1 + 2 ^ (-24 : ℤ)) * ((ρ + 2 ^ (-24 : ℤ) * (1 + ρ)) * (1 + ω) + ω) + 2 ^ (-24 : ℤ)) *
          |X * R * W| +
        (1 + 2 ^ (-24 : ℤ)) * 2 ^ (-150 : ℤ) * (1 + ω) * |W| +
        ((1 + 2 ^ (-24 : ℤ)) * ((1 + (ρ + 2 ^ (-24 : ℤ) * (1 + ρ))) * θ * K +
          2 ^ (-150 : ℤ) * θ) + 2 ^ (-150 : ℤ)) := by
  set u : ℝ := 2 ^ (-24 : ℤ) with hu
  set η : ℝ := 2 ^ (-150 : ℤ) with hη
  have hu0 : 0 < u := by positivity
  have hη0 : 0 < η := by positivity
  set α₁ := ρ + u * (1 + ρ) with hα₁
  have hα₁0 : 0 ≤ α₁ := by positivity
  clear_value u η α₁
  have ha0 : 0 ≤ |X| := abs_nonneg _
  have hb0 : 0 ≤ |W| := abs_nonneg _
  have haR : 0 ≤ |X| * R := by positivity
  have hK0 : 0 ≤ K := le_trans haR hK
  -- `r` against `R`
  have hrhi : r.toReal ≤ (1 + ρ) * R := by have := (abs_le.mp hr).2; linarith
  have hr0 : 0 ≤ r.toReal := by have := (abs_le.mp hr).1; nlinarith
  have hXr : |xf.toReal * r.toReal| = |X| * r.toReal := by rw [hxv, abs_mul, abs_of_nonneg hr0]
  have hXr_le : |X| * r.toReal ≤ (1 + ρ) * (|X| * R) := by nlinarith
  -- the first product
  obtain ⟨hz1f, hz1⟩ := h1.mul_err_f32 hxf hrf (by
    rw [hXr]; refine hXr_le.trans ?_
    exact (mul_le_mul_of_nonneg_left hK (by linarith)).trans hroom1)
  rw [hXr, ← hu, ← hη] at hz1
  have hz1X : |z1.toReal - X * R| ≤ α₁ * (|X| * R) + η := by
    have e : z1.toReal - X * R = (z1.toReal - xf.toReal * r.toReal) + X * (r.toReal - R) := by
      rw [hxv]; ring
    rw [e]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul]
    have h3 : |X| * |r.toReal - R| ≤ |X| * (ρ * R) := mul_le_mul_of_nonneg_left hr ha0
    have h4 : u * (|X| * r.toReal) ≤ u * ((1 + ρ) * (|X| * R)) := mul_le_mul_of_nonneg_left hXr_le hu0.le
    have e2 : α₁ * (|X| * R) = u * ((1 + ρ) * (|X| * R)) + |X| * (ρ * R) := by rw [hα₁]; ring
    rw [e2]; linarith
  have hz1a : |z1.toReal| ≤ (1 + α₁) * (|X| * R) + η := by
    have h := abs_sub_abs_le_abs_sub z1.toReal (X * R)
    rw [abs_mul, abs_of_pos hR] at h; linarith
  have hca : |cf.toReal| ≤ (1 + ω) * |W| + θ := by
    have h := abs_sub_abs_le_abs_sub cf.toReal W
    linarith
  -- the second product
  have hz1c : |z1.toReal * cf.toReal| ≤ ((1 + ρ) * (1 + u) * K + η) * ((1 + ω) * |W| + θ) := by
    rw [abs_mul]
    have e : 1 + α₁ = (1 + ρ) * (1 + u) := by rw [hα₁]; ring
    have h3 : |z1.toReal| ≤ (1 + ρ) * (1 + u) * K + η := by
      rw [e] at hz1a
      have := mul_le_mul_of_nonneg_left hK (by positivity : (0 : ℝ) ≤ (1 + ρ) * (1 + u))
      linarith
    exact mul_le_mul h3 hca (abs_nonneg _) (by positivity)
  obtain ⟨hz2f, hz2⟩ := h2.mul_err_f32 hz1f hcf (hz1c.trans hroom2)
  rw [← hu, ← hη] at hz2
  refine ⟨hz2f, ?_⟩
  -- `z1·c − X·R·W = (z1 − X·R)·c + X·R·(c − W)`
  have hD0 : |z1.toReal * cf.toReal - X * R * W| ≤
      (α₁ * (1 + ω) + ω) * (|X| * R * |W|) + (1 + α₁) * θ * (|X| * R) + η * (1 + ω) * |W| + η * θ := by
    have e : z1.toReal * cf.toReal - X * R * W =
        (z1.toReal - X * R) * cf.toReal + X * R * (cf.toReal - W) := by ring
    rw [e]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul, abs_mul, abs_of_pos hR]
    have h3 : |z1.toReal - X * R| * |cf.toReal| ≤ (α₁ * (|X| * R) + η) * ((1 + ω) * |W| + θ) :=
      mul_le_mul hz1X hca (abs_nonneg _) (by positivity)
    have h4 : |X| * R * |cf.toReal - W| ≤ |X| * R * (ω * |W| + θ) := mul_le_mul_of_nonneg_left hc haR
    have e2 : (α₁ * (|X| * R) + η) * ((1 + ω) * |W| + θ) + |X| * R * (ω * |W| + θ) =
        (α₁ * (1 + ω) + ω) * (|X| * R * |W|) + (1 + α₁) * θ * (|X| * R) + η * (1 + ω) * |W| +
          η * θ := by ring
    linarith
  have hXRW : |X * R * W| = |X| * R * |W| := by rw [abs_mul, abs_mul, abs_of_pos hR]
  have hz1cabs : |z1.toReal * cf.toReal| ≤ |X| * R * |W| + |z1.toReal * cf.toReal - X * R * W| := by
    have h := abs_sub_abs_le_abs_sub (z1.toReal * cf.toReal) (X * R * W)
    rw [hXRW] at h; linarith
  have htri : |z2.toReal - X * R * W| ≤ |z2.toReal - z1.toReal * cf.toReal| +
      |z1.toReal * cf.toReal - X * R * W| := abs_sub_le _ _ _
  have hθK : (1 + α₁) * θ * (|X| * R) ≤ (1 + α₁) * θ * K :=
    mul_le_mul_of_nonneg_left hK (by positivity)
  rw [hXRW]
  have h5 : u * |z1.toReal * cf.toReal| ≤ u * (|X| * R * |W| + |z1.toReal * cf.toReal - X * R * W|) :=
    mul_le_mul_of_nonneg_left hz1cabs hu0.le
  have e : ((1 + u) * (α₁ * (1 + ω) + ω) + u) * (|X| * R * |W|) + (1 + u) * η * (1 + ω) * |W| +
      ((1 + u) * ((1 + α₁) * θ * K + η * θ) + η) =
      (1 + u) * ((α₁ * (1 + ω) + ω) * (|X| * R * |W|) + (1 + α₁) * θ * K + η * (1 + ω) * |W| + η * θ) +
        u * (|X| * R * |W|) + η := by ring
  rw [e]
  have h7 : (1 + u) * ((α₁ * (1 + ω) + ω) * (|X| * R * |W|) + (1 + α₁) * θ * (|X| * R) +
      η * (1 + ω) * |W| + η * θ) ≤ (1 + u) * ((α₁ * (1 + ω) + ω) * (|X| * R * |W|) +
      (1 + α₁) * θ * K + η * (1 + ω) * |W| + η * θ) :=
    mul_le_mul_of_nonneg_left (by linarith) (by positivity)
  have h8 : (1 + u) * |z1.toReal * cf.toReal - X * R * W| ≤ (1 + u) * ((α₁ * (1 + ω) + ω) *
      (|X| * R * |W|) + (1 + α₁) * θ * (|X| * R) + η * (1 + ω) * |W| + η * θ) :=
    mul_le_mul_of_nonneg_left hD0 (by positivity)
  have e3 : (1 + u) * |z1.toReal * cf.toReal - X * R * W| =
      |z1.toReal * cf.toReal - X * R * W| + u * |z1.toReal * cf.toReal - X * R * W| := by ring
  have e4 : u * (|X| * R * |W| + |z1.toReal * cf.toReal - X * R * W|) =
      u * (|X| * R * |W|) + u * |z1.toReal * cf.toReal - X * R * W| := by ring
  linarith

end TVA.Norm
