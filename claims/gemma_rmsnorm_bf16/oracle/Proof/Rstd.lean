import Proof.Ops

/-!
# `gemma_rmsnorm_bf16`: the factor `rstd` of one row

From the computed sum of squares `s` (within `54u·A + 2^-129` of the exact `A`, `u = 2^-24`), the
kernel computes `q = s / float32(N)` (`div.full.f32`), `v = q + float32(eps)` (a fusable addition),
`s1 = tl.sqrt(v)` and `r = 1.0 / s1` (`div.full.f32`). With `m = A / N` and `V = m + eps`:

* `quot_err`: `s / float32(N)` is within `56u·m + 2^-128` of `m`;
* `v_err`: `v` is within `65u·V` of `V` (`eps ≥ 2^-100` absorbs the absolute terms);
* `inv_sqrt_pert`: a relative perturbation `ρ ≤ 1/8` of `V` moves `1/√V` by at most `(2/3)·ρ`
  relative;
* `inv_q_err`: the reciprocal of `tl.sqrt`'s result is within `6u` of `1/√v`, relative;
* `rstd_err`: `r` is finite and within `2^-18` of `1/√V`, relative.
-/

namespace Claims.GemmaRmsNorm

open TVA

/-- **The quotient by the row length.** `s` within `54u·A + 2^-129` of `A ≥ 0`, `nf` within
`u·N + 2^-150` of `N ≥ 1`: `nf > 0` and `s / nf` is within `56u·(A/N) + 2^-128` of `A/N`. -/
theorem quot_err {N : Nat} (hN1 : 1 ≤ N) {A s nf : ℝ} (hA0 : 0 ≤ A)
    (hs : |s - A| ≤ 54 * (2 : ℝ) ^ (-24 : ℤ) * A + (2 : ℝ) ^ (-129 : ℤ))
    (hnf : |nf - N| ≤ (2 : ℝ) ^ (-24 : ℤ) * N + (2 : ℝ) ^ (-150 : ℤ)) :
    0 < nf ∧ |s / nf - A / N| ≤ 56 * (2 : ℝ) ^ (-24 : ℤ) * (A / N) + (2 : ℝ) ^ (-128 : ℤ) := by
  set u : ℝ := (2 : ℝ) ^ (-24 : ℤ) with hu
  clear_value u
  have hN : (1 : ℝ) ≤ N := by exact_mod_cast hN1
  have hNpos : (0 : ℝ) < N := by linarith
  have hu0 : 0 < u := by positivity
  have hu1 : u ≤ 1 / 1000000 := by rw [hu]; norm_num
  have hη : (2 : ℝ) ^ (-150 : ℤ) ≤ u * 1 * (2 : ℝ) ^ (-100 : ℤ) := by rw [hu]; norm_num
  have hηN : (2 : ℝ) ^ (-150 : ℤ) ≤ u * N * (2 : ℝ) ^ (-100 : ℤ) := by
    refine hη.trans ?_
    have := mul_le_mul_of_nonneg_left hN (by positivity : (0 : ℝ) ≤ u)
    have h2 : (0 : ℝ) < (2 : ℝ) ^ (-100 : ℤ) := by positivity
    nlinarith
  have hp100 : (2 : ℝ) ^ (-100 : ℤ) ≤ 1 / 1000000 := by norm_num
  -- `nf ≥ N·(1 - 2u)`
  have hnf_lo : N * (1 - 2 * u) ≤ nf := by
    have h1 := (abs_le.mp hnf).1
    have h2 : u * N * (2 : ℝ) ^ (-100 : ℤ) ≤ u * N :=
      mul_le_of_le_one_right (by positivity) (by norm_num)
    nlinarith
  have hnf_pos : 0 < nf := by
    have : 0 < N * (1 - 2 * u) := by
      have : 0 < 1 - 2 * u := by linarith
      positivity
    linarith
  refine ⟨hnf_pos, ?_⟩
  -- the difference over a common denominator
  have hid : s / nf - A / N = ((s - A) * N - A * (nf - N)) / (nf * N) := by
    field_simp
    ring
  rw [hid, abs_div, abs_of_pos (mul_pos hnf_pos hNpos)]
  have hnum : |(s - A) * N - A * (nf - N)| ≤
      (54 * u * A + (2 : ℝ) ^ (-129 : ℤ)) * N + A * (u * N + (2 : ℝ) ^ (-150 : ℤ)) := by
    have h1 : |(s - A) * N - A * (nf - N)| ≤ |(s - A) * N| + |A * (nf - N)| := abs_sub _ _
    rw [abs_mul, abs_mul, abs_of_pos hNpos, abs_of_nonneg hA0] at h1
    have h2 : |s - A| * N ≤ (54 * u * A + (2 : ℝ) ^ (-129 : ℤ)) * N :=
      mul_le_mul_of_nonneg_right hs hNpos.le
    have h3 : A * |nf - N| ≤ A * (u * N + (2 : ℝ) ^ (-150 : ℤ)) :=
      mul_le_mul_of_nonneg_left hnf hA0
    linarith
  rw [div_le_iff₀ (mul_pos hnf_pos hNpos)]
  refine hnum.trans ?_
  -- `(56u·A/N + 2^-128)·(nf·N) ≥ (56u·A/N + 2^-128)·N²(1 - 2u)`
  have hden : N * (1 - 2 * u) * N ≤ nf * N := mul_le_mul_of_nonneg_right hnf_lo hNpos.le
  have hc0 : 0 ≤ 56 * u * (A / N) + (2 : ℝ) ^ (-128 : ℤ) := by positivity
  refine le_trans ?_ (mul_le_mul_of_nonneg_left hden hc0)
  have hAN : A / N * N = A := div_mul_cancel₀ A hNpos.ne'
  -- expand: `56u·A·N·(1 - 2u) + 2^-128·N²·(1 - 2u)`
  have hexp : (56 * u * (A / N) + (2 : ℝ) ^ (-128 : ℤ)) * (N * (1 - 2 * u) * N) =
      56 * u * A * N * (1 - 2 * u) + (2 : ℝ) ^ (-128 : ℤ) * N * N * (1 - 2 * u) := by
    have : (56 * u * (A / N)) * (N * (1 - 2 * u) * N) = 56 * u * (A / N * N) * N * (1 - 2 * u) := by
      ring
    rw [add_mul, this, hAN]; ring
  rw [hexp]
  -- the `A` terms: `54u·A·N + A·u·N + A·2^-150 ≤ 56u·A·N·(1 - 2u)`
  have hA1 : A * (2 : ℝ) ^ (-150 : ℤ) ≤ A * (u * N * (2 : ℝ) ^ (-100 : ℤ)) :=
    mul_le_mul_of_nonneg_left hηN hA0
  have hA2 : A * (u * N * (2 : ℝ) ^ (-100 : ℤ)) ≤ A * (u * N) * (1 / 1000000) := by
    have : 0 ≤ A * (u * N) := by positivity
    nlinarith
  have hA3 : A * (u * N) * (2 * u) ≤ A * (u * N) * (2 / 1000000) := by
    have : 0 ≤ A * (u * N) := by positivity
    nlinarith
  -- the constant terms: `2^-129·N ≤ 2^-128·N²·(1 - 2u)`
  have hK : (2 : ℝ) ^ (-129 : ℤ) * N ≤ (2 : ℝ) ^ (-128 : ℤ) * N * N * (1 - 2 * u) := by
    have h1 : (2 : ℝ) ^ (-129 : ℤ) ≤ (2 : ℝ) ^ (-128 : ℤ) * N * (1 - 2 * u) := by
      have h2 : (2 : ℝ) ^ (-129 : ℤ) ≤ (2 : ℝ) ^ (-128 : ℤ) * 1 * (1 - 2 / 1000000) := by norm_num
      have h3 : (2 : ℝ) ^ (-128 : ℤ) * 1 * (1 - 2 / 1000000) ≤
          (2 : ℝ) ^ (-128 : ℤ) * N * (1 - 2 * u) := by
        apply mul_le_mul (mul_le_mul_of_nonneg_left hN (by positivity)) (by linarith)
          (by norm_num) (by positivity)
      exact h2.trans h3
    have := mul_le_mul_of_nonneg_right h1 hNpos.le
    nlinarith
  set X : ℝ := A * (u * N) with hX
  have hX0 : 0 ≤ X := by positivity
  have f1 : (54 * u * A + (2 : ℝ) ^ (-129 : ℤ)) * N + A * (u * N + (2 : ℝ) ^ (-150 : ℤ)) =
      55 * X + (2 : ℝ) ^ (-129 : ℤ) * N + A * (2 : ℝ) ^ (-150 : ℤ) := by rw [hX]; ring
  have f2 : 56 * u * A * N * (1 - 2 * u) = 56 * X - 56 * (X * (2 * u)) := by rw [hX]; ring
  rw [f1, f2]
  generalize (2 : ℝ) ^ (-129 : ℤ) = c1 at *
  generalize (2 : ℝ) ^ (-128 : ℤ) = c2 at *
  generalize (2 : ℝ) ^ (-150 : ℤ) = c3 at *
  generalize (2 : ℝ) ^ (-100 : ℤ) = c4 at *
  linarith [hA1, hA2, hA3, hK]

/-- **The sum with `eps`.** `q` within `61u·m + 2^-127` of `m ≥ 0`, `e` within
`u·eps + 2^-150` of `eps ∈ [2^-100, 2^100]`, and `v` within `3u·(|q| + |e|) + 2^-148` of `q + e`:
`v` is within `65u·(m + eps)` of `m + eps`. -/
theorem v_err {m eps q e v : ℝ} (hm0 : 0 ≤ m) (he1 : (2 : ℝ) ^ (-100 : ℤ) ≤ eps)
    (hq : |q - m| ≤ 61 * (2 : ℝ) ^ (-24 : ℤ) * m + (2 : ℝ) ^ (-127 : ℤ))
    (he : |e - eps| ≤ (2 : ℝ) ^ (-24 : ℤ) * eps + (2 : ℝ) ^ (-150 : ℤ))
    (hv : |v - (q + e)| ≤ 3 * (2 : ℝ) ^ (-24 : ℤ) * (|q| + |e|) + (2 : ℝ) ^ (-148 : ℤ)) :
    |v - (m + eps)| ≤ 65 * (2 : ℝ) ^ (-24 : ℤ) * (m + eps) := by
  set u : ℝ := (2 : ℝ) ^ (-24 : ℤ) with hu
  clear_value u
  have hu0 : 0 < u := by positivity
  have hu1 : u ≤ 1 / 1000000 := by rw [hu]; norm_num
  have heps0 : 0 < eps := lt_of_lt_of_le (by positivity) he1
  have hqa : |q| ≤ (1 + 61 * u) * m + (2 : ℝ) ^ (-127 : ℤ) := by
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
      3 * u * ((1 + 61 * u) * m + (2 : ℝ) ^ (-127 : ℤ) + ((1 + u) * eps + (2 : ℝ) ^ (-150 : ℤ))) :=
    mul_le_mul_of_nonneg_left (add_le_add hqa hea) (by positivity)
  -- the absolute terms are below `u·eps`
  have hsmall : (2 : ℝ) ^ (-127 : ℤ) + (2 : ℝ) ^ (-150 : ℤ) + (2 : ℝ) ^ (-148 : ℤ) +
      3 * u * ((2 : ℝ) ^ (-127 : ℤ) + (2 : ℝ) ^ (-150 : ℤ)) ≤ u * (2 : ℝ) ^ (-100 : ℤ) := by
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

/-- **The reciprocal of an approximate square root.** For `x > 0`, `q` within `4u·√x + b` of `√x`
with `b ≤ u·√x` and `u ≤ 2^-24`: `q > 0` and `1/q` is within `6u·(1/√x)` of `1/√x`. -/
theorem inv_q_err {x q u b : ℝ} (hx : 0 < x) (hu0 : 0 ≤ u) (hu : u ≤ (2 : ℝ) ^ (-24 : ℤ))
    (hb0 : 0 ≤ b) (hb : b ≤ u * Real.sqrt x)
    (h : |q - Real.sqrt x| ≤ 4 * u * Real.sqrt x + b) :
    0 < q ∧ |1 / q - 1 / Real.sqrt x| ≤ 6 * u * (1 / Real.sqrt x) := by
  set a := Real.sqrt x with ha
  have ha0 : 0 < a := Real.sqrt_pos.mpr hx
  have hu1 : u ≤ 1 / 1000000 := hu.trans (by norm_num)
  have hd : |q - a| ≤ 5 * u * a := by linarith
  have hqlo : (1 - 5 * u) * a ≤ q := by have := (abs_le.mp hd).1; linarith
  have hq0 : 0 < q := by
    have : 0 < (1 - 5 * u) * a := mul_pos (by linarith) ha0
    linarith
  refine ⟨hq0, ?_⟩
  have hid : 1 / q - 1 / a = (a - q) / (q * a) := by field_simp
  rw [hid, abs_div, abs_of_pos (mul_pos hq0 ha0), abs_sub_comm, div_le_iff₀ (mul_pos hq0 ha0)]
  have e : 6 * u * (1 / a) * (q * a) = 6 * u * q := by field_simp
  rw [e]
  have h1 : 6 * u * ((1 - 5 * u) * a) ≤ 6 * u * q := mul_le_mul_of_nonneg_left hqlo (by positivity)
  have h2 : 5 * u * a ≤ 6 * u * ((1 - 5 * u) * a) := by
    have h3 : 0 ≤ u * a := by positivity
    have h4 : u * (u * a) ≤ (1 / 1000000) * (u * a) := mul_le_mul_of_nonneg_right hu1 h3
    nlinarith
  linarith

/-- **The factor.** `r = 1.0 / sqrt(v)` (`tl.sqrt`, then `div.full.f32`) with `v` within `65u·V` of
`V = m + eps`, `m ∈ [0, 2^125]`, `eps ∈ [2^-100, 2^100]`: `r` is finite and within `2^-18·(1/√V)`
of `1/√V`. -/
theorem rstd_err {P : Platform} (hsq : Device.SqrtF32 P) (hdiv : Device.DivFull P)
    {v s1 r one : F32} {m eps : ℝ}
    (hm0 : 0 ≤ m) (hm : m ≤ (2 : ℝ) ^ (125 : ℤ)) (he1 : (2 : ℝ) ^ (-100 : ℤ) ≤ eps)
    (he2 : eps ≤ (2 : ℝ) ^ (100 : ℤ)) (hvf : v.isFinite = true)
    (hv : |v.toReal - (m + eps)| ≤ 65 * (2 : ℝ) ^ (-24 : ℤ) * (m + eps))
    (hs : P.math .sqrt .binary32 v s1)
    (hof : one.isFinite = true) (hov : one.toReal = 1)
    (hr : P.div .binary32 one s1 r) :
    r.isFinite = true ∧
      |r.toReal - 1 / Real.sqrt (m + eps)| ≤ (2 : ℝ) ^ (-18 : ℤ) * (1 / Real.sqrt (m + eps)) := by
  set u : ℝ := (2 : ℝ) ^ (-24 : ℤ) with hu
  have hu0 : 0 < u := by rw [hu]; positivity
  have hu1 : u ≤ 1 / 1000000 := by rw [hu]; norm_num
  clear_value u
  set V : ℝ := m + eps with hVdef
  have heps0 : 0 < eps := lt_of_lt_of_le (by positivity) he1
  have hV0 : 0 < V := by positivity
  have hρ : 65 * u ≤ 1 / 8 := by rw [hu]; norm_num
  have hρ0 : 0 ≤ 65 * u := by positivity
  have hρV : 65 * u * V ≤ V / 8 := by nlinarith
  -- `v ≥ V/2 ≥ 2^-101`, `v ≤ 2^127`
  have hvlo : V / 2 ≤ v.toReal := by
    have h1 := (abs_le.mp hv).1
    linarith
  have hv101 : (2 : ℝ) ^ (-101 : ℤ) ≤ v.toReal := by
    have hV100 : (2 : ℝ) ^ (-100 : ℤ) ≤ V := by linarith
    have : (2 : ℝ) ^ (-101 : ℤ) ≤ V / 2 := by
      have e : (2 : ℝ) ^ (-101 : ℤ) = (2 : ℝ) ^ (-100 : ℤ) / 2 := by norm_num
      rw [e]
      exact div_le_div_of_nonneg_right hV100 (by norm_num)
    exact this.trans hvlo
  have hv0 : 0 < v.toReal := lt_of_lt_of_le (by positivity) hv101
  have hv126 : (2 : ℝ) ^ (-126 : ℤ) ≤ v.toReal := le_trans (by norm_num) hv101
  have hVle : V ≤ (2 : ℝ) ^ (126 : ℤ) := by
    have e : (2 : ℝ) ^ (125 : ℤ) + (2 : ℝ) ^ (100 : ℤ) ≤ (2 : ℝ) ^ (126 : ℤ) := by norm_num
    linarith
  have hvhi : v.toReal ≤ (2 : ℝ) ^ (128 : ℤ) := by
    have h1 := (abs_le.mp hv).2
    have h2 : 65 * u * V ≤ V := by linarith
    have e : (2 : ℝ) * (2 : ℝ) ^ (126 : ℤ) ≤ (2 : ℝ) ^ (128 : ℤ) := by norm_num
    linarith
  -- `√v ∈ [2^-51, 2^64]`
  have hsv : (2 : ℝ) ^ (-51 : ℤ) ≤ Real.sqrt v.toReal := by
    have e : Real.sqrt ((2 : ℝ) ^ (-102 : ℤ)) = (2 : ℝ) ^ (-51 : ℤ) := by
      rw [Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity)]; norm_num
    rw [← e]
    exact Real.sqrt_le_sqrt (le_trans (by norm_num) hv101)
  have hsvhi : Real.sqrt v.toReal ≤ (2 : ℝ) ^ (64 : ℤ) := by
    have e : Real.sqrt ((2 : ℝ) ^ (128 : ℤ)) = (2 : ℝ) ^ (64 : ℤ) := by
      rw [Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity)]; norm_num
    rw [← e]
    exact Real.sqrt_le_sqrt hvhi
  have hsv0 : 0 < Real.sqrt v.toReal := lt_of_lt_of_le (by positivity) hsv
  -- the square root
  have hroom : (1 + (2 : ℝ) ^ (-22 : ℤ)) * Real.sqrt v.toReal + (2 : ℝ) ^ (-149 : ℤ) ≤
      (2 : ℝ) ^ (127 : ℤ) := by
    have h1 : (1 + (2 : ℝ) ^ (-22 : ℤ)) * Real.sqrt v.toReal ≤
        (1 + (2 : ℝ) ^ (-22 : ℤ)) * (2 : ℝ) ^ (64 : ℤ) :=
      mul_le_mul_of_nonneg_left hsvhi (by positivity)
    have h2 : (1 + (2 : ℝ) ^ (-22 : ℤ)) * (2 : ℝ) ^ (64 : ℤ) + (2 : ℝ) ^ (-149 : ℤ) ≤
        (2 : ℝ) ^ (127 : ℤ) := by norm_num
    linarith
  obtain ⟨hs1f, hs1⟩ := sqrt32 hsq hs hvf hv126 hroom
  have h22 : (2 : ℝ) ^ (-22 : ℤ) = 4 * u := by rw [hu]; norm_num
  rw [h22] at hs1
  have hb : (2 : ℝ) ^ (-149 : ℤ) ≤ u * Real.sqrt v.toReal := by
    have h1 : (2 : ℝ) ^ (-149 : ℤ) ≤ u * (2 : ℝ) ^ (-51 : ℤ) := by rw [hu]; norm_num
    exact h1.trans (mul_le_mul_of_nonneg_left hsv hu0.le)
  obtain ⟨hs1pos, hinvq⟩ := inv_q_err hv0 hu0.le hu.le (by positivity) hb hs1
  -- the division `1.0 / s1`
  set iv : ℝ := 1 / Real.sqrt v.toReal with hiv
  have hiv0 : 0 < iv := by positivity
  have hivhi : iv ≤ (2 : ℝ) ^ (51 : ℤ) := by
    rw [hiv, div_le_iff₀ hsv0]
    have : (2 : ℝ) ^ (51 : ℤ) * (2 : ℝ) ^ (-51 : ℤ) = 1 := by norm_num
    nlinarith
  have hq1 : 1 / s1.toReal ≤ (1 + 6 * u) * iv := by
    have := (abs_le.mp hinvq).2; linarith
  have hq0 : 0 < 1 / s1.toReal := by positivity
  have hqroom : |one.toReal / s1.toReal| ≤ (2 : ℝ) ^ (126 : ℤ) := by
    rw [hov, abs_of_pos hq0]
    have h1 : (1 + 6 * u) * iv ≤ 2 * (2 : ℝ) ^ (51 : ℤ) := by
      have : 1 + 6 * u ≤ 2 := by linarith
      nlinarith
    have e : 2 * (2 : ℝ) ^ (51 : ℤ) ≤ (2 : ℝ) ^ (126 : ℤ) := by norm_num
    linarith
  obtain ⟨hrf, hrerr⟩ := div32 hdiv hr hof hs1f hs1pos.ne' hqroom
  rw [hov, abs_of_pos hq0, h22] at hrerr
  refine ⟨hrf, ?_⟩
  -- the perturbation of `1/√V`
  have hpert := inv_sqrt_pert hV0 hρ0 hρ hv
  set R : ℝ := 1 / Real.sqrt V with hRdef
  have hR0 : 0 < R := by positivity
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
  have hsmall : (2 : ℝ) ^ (-148 : ℤ) ≤ u * R := by
    have h1 : (2 : ℝ) ^ (-148 : ℤ) ≤ u * (2 : ℝ) ^ (-63 : ℤ) := by rw [hu]; norm_num
    exact h1.trans (mul_le_mul_of_nonneg_left hRlo hu0.le)
  -- `iv ≤ (1 + (2/3)·65u)·R`
  have hivR : iv ≤ (1 + (2 / 3) * (65 * u)) * R := by
    have := (abs_le.mp hpert).2
    linarith
  have htri : |r.toReal - R| ≤ |r.toReal - 1 / s1.toReal| + |1 / s1.toReal - iv| + |iv - R| := by
    have e : r.toReal - R = (r.toReal - 1 / s1.toReal) + (1 / s1.toReal - iv) + (iv - R) := by ring
    rw [e]
    exact (abs_add_le _ _).trans (add_le_add (abs_add_le _ _) le_rfl)
  -- collect, in units of `u·R`
  have hivR' : iv ≤ 2 * R := by
    have h1 : (2 / 3) * (65 * u) ≤ 1 := by linarith
    have h2 := mul_le_mul_of_nonneg_right h1 hR0.le
    linarith
  have hA : 4 * u * (1 / s1.toReal) ≤ 4 * u * ((1 + 6 * u) * iv) :=
    mul_le_mul_of_nonneg_left hq1 (by positivity)
  have hB : 4 * u * ((1 + 6 * u) * iv) ≤ 4 * u * iv + 24 * u * u * (2 * R) := by
    have : 24 * u * u * iv ≤ 24 * u * u * (2 * R) :=
      mul_le_mul_of_nonneg_left hivR' (by positivity)
    have e : 4 * u * ((1 + 6 * u) * iv) = 4 * u * iv + 24 * u * u * iv := by ring
    linarith
  have hC : 10 * u * iv ≤ 10 * u * ((1 + (2 / 3) * (65 * u)) * R) :=
    mul_le_mul_of_nonneg_left hivR (by positivity)
  have hD : (2 / 3) * (65 * u) * (1 / Real.sqrt V) = (130 / 3) * (u * R) := by rw [← hRdef]; ring
  rw [hD] at hpert
  have h18 : (2 : ℝ) ^ (-18 : ℤ) = 64 * u := by rw [hu]; norm_num
  rw [h18]
  have huR : u * u * R ≤ (1 / 1000000) * (u * R) := by
    have h0 : 0 ≤ u * R := by positivity
    have h1 := mul_le_mul_of_nonneg_right hu1 h0
    have e : u * (u * R) = u * u * R := by ring
    linarith
  have huR0 : 0 ≤ u * R := by positivity
  have e1 : 10 * u * ((1 + (2 / 3) * (65 * u)) * R) = 10 * (u * R) + (1300 / 3) * (u * u * R) := by ring
  have e2 : 24 * u * u * (2 * R) = 48 * (u * u * R) := by ring
  have e3 : 6 * u * iv = 6 * u * iv := rfl
  have e4 : 64 * u * (1 / Real.sqrt (m + eps)) = 64 * (u * R) := by rw [← hVdef, ← hRdef]; ring
  rw [e4]
  rw [e1] at hC
  rw [e2] at hB
  generalize (2 : ℝ) ^ (-148 : ℤ) = c at *
  have e5 : 6 * u * (1 / Real.sqrt v.toReal) = 6 * u * iv := by rw [hiv]
  rw [e5] at hinvq
  linarith only [htri, hrerr, hinvq, hpert, hA, hB, hC, hsmall, huR, huR0]

end Claims.GemmaRmsNorm
