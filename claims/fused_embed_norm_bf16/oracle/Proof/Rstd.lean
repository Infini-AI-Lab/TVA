import Proof.Ops

/-!
# `fused_embed_norm_bf16`: the factor `rrms` of one row

From the computed sum of squares `s` (within `54u·A + 2^-129` of the exact `A`, `u = 2^-24`), the
kernel computes `q = s / H` (`div.full.f32` by the exact `float32` constant `H`),
`v = q + float32(eps)` (a fusable addition) and `r = rsqrt(v)`. With `m = A / H` and `V = m + eps`:

* `quot_err`: `s / H` is within `54u·m + 2^-129` of `m` (the divisor is exact, `Proof.Const`),
  and the device's division adds `2^-22` relative (`Proof.Leaf`): `q` is within `59u·m + 2^-128`;
* `v_err`: `v` is within `63u·V` of `V` (`eps ≥ 2^-100` absorbs the absolute terms);
* `inv_sqrt_pert`: a relative perturbation `ρ ≤ 1/8` of `V` moves `1/√V` by at most `(2/3)·ρ`
  relative;
* `rstd_err`: `r` is finite and within `2^-18` of `1/√V`, relative.
-/

namespace Claims.FusedEmbedNorm

open TVA

/-- **The exact quotient by the row length.** `s` within `54u·A + 2^-129` of `A`, and
`H ≥ 1`: `s / H` is within `54u·(A/H) + 2^-129` of `A/H`. -/
theorem quot_err {H : Nat} (hH : 1 ≤ H) {A s : ℝ}
    (hs : |s - A| ≤ 54 * (2 : ℝ) ^ (-24 : ℤ) * A + (2 : ℝ) ^ (-129 : ℤ)) :
    |s / H - A / H| ≤ 54 * (2 : ℝ) ^ (-24 : ℤ) * (A / H) + (2 : ℝ) ^ (-129 : ℤ) := by
  have hHr : (1 : ℝ) ≤ H := by exact_mod_cast hH
  have hHpos : (0 : ℝ) < H := by linarith
  have e : s / H - A / H = (s - A) / H := by ring
  rw [e, abs_div, abs_of_pos hHpos, div_le_iff₀ hHpos]
  have h1 : 54 * (2 : ℝ) ^ (-24 : ℤ) * (A / H) * H = 54 * (2 : ℝ) ^ (-24 : ℤ) * A := by
    field_simp
  have h2 : (2 : ℝ) ^ (-129 : ℤ) ≤ (2 : ℝ) ^ (-129 : ℤ) * H := by
    have : (0 : ℝ) ≤ (2 : ℝ) ^ (-129 : ℤ) := by positivity
    nlinarith
  rw [add_mul, h1]
  linarith

/-- **The sum with `eps`.** `q` within `59u·m + 2^-128` of `m ≥ 0`, `e` within
`u·eps + 2^-150` of `eps ≥ 2^-100`, and `v` within `3u·(|q| + |e|) + 2^-148` of `q + e`:
`v` is within `63u·(m + eps)` of `m + eps`. -/
theorem v_err {m eps q e v : ℝ} (hm0 : 0 ≤ m) (he1 : (2 : ℝ) ^ (-100 : ℤ) ≤ eps)
    (hq : |q - m| ≤ 59 * (2 : ℝ) ^ (-24 : ℤ) * m + (2 : ℝ) ^ (-128 : ℤ))
    (he : |e - eps| ≤ (2 : ℝ) ^ (-24 : ℤ) * eps + (2 : ℝ) ^ (-150 : ℤ))
    (hv : |v - (q + e)| ≤ 3 * (2 : ℝ) ^ (-24 : ℤ) * (|q| + |e|) + (2 : ℝ) ^ (-148 : ℤ)) :
    |v - (m + eps)| ≤ 63 * (2 : ℝ) ^ (-24 : ℤ) * (m + eps) := by
  set u : ℝ := (2 : ℝ) ^ (-24 : ℤ) with hu
  clear_value u
  have hu0 : 0 < u := by positivity
  have hu1 : u ≤ 1 / 1000000 := by rw [hu]; norm_num
  have heps0 : 0 < eps := lt_of_lt_of_le (by positivity) he1
  have hqa : |q| ≤ (1 + 59 * u) * m + (2 : ℝ) ^ (-128 : ℤ) := by
    have h := abs_sub_abs_le_abs_sub q m
    rw [abs_of_nonneg hm0] at h
    linarith
  have hea : |e| ≤ (1 + u) * eps + (2 : ℝ) ^ (-150 : ℤ) := by
    have h := abs_sub_abs_le_abs_sub e eps
    rw [abs_of_pos heps0] at h
    linarith
  have htri : |v - (m + eps)| ≤ |v - (q + e)| + |q - m| + |e - eps| := by
    have h1 : v - (m + eps) = (v - (q + e)) + (q - m) + (e - eps) := by ring
    rw [h1]
    exact (abs_add_le _ _).trans (add_le_add (abs_add_le _ _) le_rfl)
  have h3 : 3 * u * (|q| + |e|) ≤
      3 * u * ((1 + 59 * u) * m + (2 : ℝ) ^ (-128 : ℤ) + ((1 + u) * eps + (2 : ℝ) ^ (-150 : ℤ))) :=
    mul_le_mul_of_nonneg_left (add_le_add hqa hea) (by positivity)
  -- the absolute terms are below `u·eps`
  have hsmall : (2 : ℝ) ^ (-128 : ℤ) + (2 : ℝ) ^ (-150 : ℤ) + (2 : ℝ) ^ (-148 : ℤ) +
      3 * u * ((2 : ℝ) ^ (-128 : ℤ) + (2 : ℝ) ^ (-150 : ℤ)) ≤ u * (2 : ℝ) ^ (-100 : ℤ) := by
    rw [hu]; norm_num
  have hsmall2 : u * (2 : ℝ) ^ (-100 : ℤ) ≤ u * eps := mul_le_mul_of_nonneg_left he1 hu0.le
  have hum : u * u * m ≤ (1 / 1000000) * u * m := by
    have : 0 ≤ u * m := by positivity
    nlinarith
  have hue : u * u * eps ≤ (1 / 1000000) * u * eps := by
    have : 0 ≤ u * eps := by positivity
    nlinarith
  nlinarith [htri, hv, hq, he, h3, hsmall, hsmall2, hum, hue]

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
  -- `a ≥ (1 - ρ)·b`
  have hab : (1 - ρ) * b ≤ a := by
    by_contra hc
    replace hc := lt_of_not_ge hc
    have h1 : a * a < ((1 - ρ) * b) * ((1 - ρ) * b) := mul_self_lt_mul_self ha0.le hc
    have h2 : ((1 - ρ) * b) * ((1 - ρ) * b) = (1 - ρ) * (1 - ρ) * V := by rw [← hb2]; ring
    have h3 : (1 - ρ) * (1 - ρ) * V ≤ (1 - ρ) * V := by
      have : (1 - ρ) * (1 - ρ) ≤ 1 - ρ := by nlinarith
      nlinarith
    linarith
  -- `(1/a − 1/b)·(a·b·(a + b)) = V − v`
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

/-- **The factor.** `r = rsqrt(v)` with `v` within `63u·V` of `V = m + eps`,
`m ∈ [0, 2^125]`, `eps ∈ [2^-100, 2^100]`: `r` is finite and within `2^-18·(1/√V)` of `1/√V`. -/
theorem rstd_err {P : Platform} (hrs : Device.RsqrtF32 P) {v r : F32} {m eps : ℝ}
    (hm0 : 0 ≤ m) (hm : m ≤ (2 : ℝ) ^ (125 : ℤ)) (he1 : (2 : ℝ) ^ (-100 : ℤ) ≤ eps)
    (he2 : eps ≤ (2 : ℝ) ^ (100 : ℤ)) (hvf : v.isFinite = true)
    (hv : |v.toReal - (m + eps)| ≤ 63 * (2 : ℝ) ^ (-24 : ℤ) * (m + eps))
    (hr : P.math .rsqrt .binary32 v r) :
    r.isFinite = true ∧
      |r.toReal - 1 / Real.sqrt (m + eps)| ≤ (2 : ℝ) ^ (-18 : ℤ) * (1 / Real.sqrt (m + eps)) := by
  set u : ℝ := (2 : ℝ) ^ (-24 : ℤ) with hu
  clear_value u
  set V : ℝ := m + eps with hVdef
  have heps0 : 0 < eps := lt_of_lt_of_le (by positivity) he1
  have hV0 : 0 < V := by positivity
  have hρ : 63 * u ≤ 1 / 8 := by rw [hu]; norm_num
  have hρ0 : 0 ≤ 63 * u := by positivity
  -- `v ≥ V/2 ≥ 2^-101`
  have hvlo : V / 2 ≤ v.toReal := by
    have h1 := (abs_le.mp hv).1
    nlinarith
  have hv101 : (2 : ℝ) ^ (-101 : ℤ) ≤ v.toReal := by
    have hV100 : (2 : ℝ) ^ (-100 : ℤ) ≤ V := by linarith
    have : (2 : ℝ) ^ (-101 : ℤ) ≤ V / 2 := by
      have e : (2 : ℝ) ^ (-101 : ℤ) = (2 : ℝ) ^ (-100 : ℤ) / 2 := by norm_num
      rw [e]
      exact div_le_div_of_nonneg_right hV100 (by norm_num)
    exact this.trans hvlo
  have hv126 : (2 : ℝ) ^ (-126 : ℤ) ≤ v.toReal := le_trans (by norm_num) hv101
  -- `1/√v ≤ 2^51`
  have hsv : (2 : ℝ) ^ (-51 : ℤ) ≤ Real.sqrt v.toReal := by
    have e : Real.sqrt ((2 : ℝ) ^ (-102 : ℤ)) = (2 : ℝ) ^ (-51 : ℤ) := by
      rw [Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity)]; norm_num
    rw [← e]
    exact Real.sqrt_le_sqrt (le_trans (by norm_num) hv101)
  have hinv : 1 / Real.sqrt v.toReal ≤ (2 : ℝ) ^ (51 : ℤ) := by
    rw [div_le_iff₀ (lt_of_lt_of_le (by positivity) hsv)]
    have : (2 : ℝ) ^ (51 : ℤ) * (2 : ℝ) ^ (-51 : ℤ) = 1 := by norm_num
    nlinarith
  have hroom : (1 + (2 : ℝ) ^ (-22 : ℤ)) * (1 / Real.sqrt v.toReal) + (2 : ℝ) ^ (-149 : ℤ) ≤
      (2 : ℝ) ^ (127 : ℤ) := by
    have h1 : (1 + (2 : ℝ) ^ (-22 : ℤ)) * (1 / Real.sqrt v.toReal) ≤
        (1 + (2 : ℝ) ^ (-22 : ℤ)) * (2 : ℝ) ^ (51 : ℤ) :=
      mul_le_mul_of_nonneg_left hinv (by positivity)
    have h2 : (1 + (2 : ℝ) ^ (-22 : ℤ)) * (2 : ℝ) ^ (51 : ℤ) + (2 : ℝ) ^ (-149 : ℤ) ≤
        (2 : ℝ) ^ (127 : ℤ) := by norm_num
    linarith
  obtain ⟨hrf, hrerr⟩ := rsqrt32 hrs hr hvf hv126 hroom
  refine ⟨hrf, ?_⟩
  -- the perturbation of `1/√V`
  have hpert := inv_sqrt_pert hV0 hρ0 hρ hv
  set R : ℝ := 1 / Real.sqrt V with hRdef
  have hR0 : 0 < R := by positivity
  -- `R ≥ 2^-63`: `V ≤ 2^126`
  have hVle : V ≤ (2 : ℝ) ^ (126 : ℤ) := by
    have : eps ≤ (2 : ℝ) ^ (125 : ℤ) := le_trans he2 (by norm_num)
    have e : (2 : ℝ) ^ (125 : ℤ) + (2 : ℝ) ^ (125 : ℤ) ≤ (2 : ℝ) ^ (126 : ℤ) := by norm_num
    linarith
  have hsV : Real.sqrt V ≤ (2 : ℝ) ^ (63 : ℤ) := by
    have e : Real.sqrt ((2 : ℝ) ^ (126 : ℤ)) = (2 : ℝ) ^ (63 : ℤ) := by
      rw [Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity)]; norm_num
    rw [← e]
    exact Real.sqrt_le_sqrt hVle
  have hRlo : (2 : ℝ) ^ (-63 : ℤ) ≤ R := by
    rw [hRdef, le_div_iff₀ (Real.sqrt_pos.mpr hV0)]
    have : (2 : ℝ) ^ (-63 : ℤ) * (2 : ℝ) ^ (63 : ℤ) = 1 := by norm_num
    have h0 : (0 : ℝ) ≤ (2 : ℝ) ^ (-63 : ℤ) := by positivity
    nlinarith
  have hsmall : (2 : ℝ) ^ (-149 : ℤ) ≤ u * R := by
    have h1 : (2 : ℝ) ^ (-149 : ℤ) ≤ u * (2 : ℝ) ^ (-63 : ℤ) := by rw [hu]; norm_num
    exact h1.trans (mul_le_mul_of_nonneg_left hRlo (by positivity))
  -- `1/√v ≤ (1 + 42u)·R`
  have hiv : 1 / Real.sqrt v.toReal ≤ (1 + (2 / 3) * (63 * u)) * R := by
    have := (abs_le.mp hpert).2
    linarith
  have h22 : (2 : ℝ) ^ (-22 : ℤ) = 4 * u := by rw [hu]; norm_num
  rw [h22] at hrerr
  have htri : |r.toReal - R| ≤ |r.toReal - 1 / Real.sqrt v.toReal| +
      |1 / Real.sqrt v.toReal - R| := abs_sub_le _ _ _
  have h4 : 4 * u * (1 / Real.sqrt v.toReal) ≤ 4 * u * ((1 + (2 / 3) * (63 * u)) * R) :=
    mul_le_mul_of_nonneg_left hiv (by positivity)
  have huR : u * u * R ≤ (1 / 1000000) * u * R := by
    have h0 : 0 ≤ u * R := by positivity
    have h1 : u ≤ 1 / 1000000 := by rw [hu]; norm_num
    nlinarith
  have h18 : (2 : ℝ) ^ (-18 : ℤ) = 64 * u := by rw [hu]; norm_num
  rw [h18]
  have e4 : 4 * u * ((1 + (2 / 3) * (63 * u)) * R) = 4 * (u * R) + 168 * (u * u * R) := by ring
  have e5 : (2 / 3) * (63 * u) * R = 42 * (u * R) := by ring
  have e6 : 64 * u * R = 64 * (u * R) := by ring
  rw [e4] at h4
  rw [e5] at hpert
  rw [e6]
  have huR0 : 0 ≤ u * R := by rw [hu]; positivity
  generalize (2 : ℝ) ^ (-149 : ℤ) = c at *
  linarith [htri, hrerr, hpert, h4, hsmall, huR, huR0]

end Claims.FusedEmbedNorm
