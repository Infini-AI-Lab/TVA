import TVA.Proof.Softmax.Error

/-!
# The online softmax, with two error rates

`accum` charges one relative rate `ε` to a whole trip: the rescaled state `α·x̂` and the new block
`Y` alike. Its bound `((1 + ε)^t − 1)·M ≈ t·ε·M` therefore compounds the block's error over every
later trip. In an attention kernel the two parts have very different errors: the rescaling `l·α̂`,
`acc·α̂` is one `float32` product (and the error of `α̂ = exp(m_old − m_new)`), while the block
carries the weights `p̂` rounded to `bfloat16`/`float16` and a `tl.dot`. With one rate the block's
large rate is compounded `t` times, which is often looser than the claim's tolerance.

This module keeps the two apart. A trip within `ρ t·(α t·|x̂ t|) + σ t·Z t + η t` of `α t·x̂ t + Y t`
compounds only the carried rate `ρ`; the block rate `σ` is charged once, on the block's magnitude
`Z t`. The bound after `t` trips is at most `(Σ ρ + σ̄)·M + Σ η` up to a factor `∏ (1 + ρ) ≤ 2`
(`bound2_le`, `bound2_le_two`): the block's error is paid once on the final magnitude, not `t`
times. The carried rate may vary by trip (`ρ : ℕ → ℝ`): an `α̂` whose error grows with how far the
maximum moved (`|α̂ − α| ≤ (c + C·(m (t+1) − m t))·α`) gives a sum `Σ ρ` that telescopes.

* `bound2`: the running bound, `0` at `t = 0`, `(1 + ρ)·α·bound2 + ρ·α·M + σ·Z + η` per trip.
* `accum2`: the bound holds for a state following `X (t+1) = α t·X t + Y t` up to the two-rate
  error per trip (`accum`, with two rates).
* `bound2_le`: `bound2 ≤ ∏ (1 + ρ)·((Σ ρ + σ̄)·M + Σ η)` when `0 ≤ α ≤ 1`; `bound2_le_two`:
  `≤ 2·((Σ ρ + σ̄)·M + Σ η)` when `Σ ρ ≤ 1/2` (`prod_one_add_le`).
* `step_err2`, `l_trip2`: one trip from its parts (as `step_err`, `l_trip`), keeping the rates of
  the scaled state and of the block apart.
* `l_err2`, `acc_err2`: the instances for `l` and `acc`; `err_final_mono2`: the output's error,
  `4·(Σρa + σ̄a + Σρl + σ̄l)·V + 4·(Σ ηa + V·Σ ηl)/L`.

Before stating an invariant from these bounds, evaluate it at the claim's extreme cases: a trip
whose block is fully masked (`Z t = 0`, `α t = 1`), the first trip (`m̂ 0 = −∞`: start the bound at
`t = 0` with `x̂ 0 = 0`), subnormal weights against an absolute error `η`, a block with a single key
at the largest dot error, and an absolute allowance that grows with each trip.
-/

namespace TVA

namespace Softmax

open Finset

/-! ## The running bound -/

/-- **The two-rate running bound** for carried rates `ρ`, block rates `σ`, factors `α`, absolute
errors `η`, exact magnitudes `M` and block magnitudes `Z`: `bound2 0 = 0`,
`bound2 (t+1) = (1 + ρ t)·α t·bound2 t + ρ t·α t·M t + σ t·Z t + η t`. -/
noncomputable def bound2 (ρ σ α η M Z : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | t + 1 => (1 + ρ t) * α t * bound2 ρ σ α η M Z t + ρ t * α t * M t + σ t * Z t + η t

/-- The two-rate bound is non-negative for non-negative rates, factors, errors and magnitudes. -/
theorem bound2_nonneg {ρ σ α η M Z : ℕ → ℝ} :
    ∀ {t : ℕ}, (∀ u < t, 0 ≤ ρ u) → (∀ u < t, 0 ≤ σ u) → (∀ u < t, 0 ≤ α u) →
      (∀ u < t, 0 ≤ η u) → (∀ u < t, 0 ≤ M u) → (∀ u < t, 0 ≤ Z u) →
      0 ≤ bound2 ρ σ α η M Z t
  | 0, _, _, _, _, _, _ => le_refl _
  | t + 1, hρ, hσ, hα, hη, hM, hZ => by
    simp only [bound2]
    have ih := bound2_nonneg (t := t) (fun u hu => hρ u (by omega)) (fun u hu => hσ u (by omega))
      (fun u hu => hα u (by omega)) (fun u hu => hη u (by omega)) (fun u hu => hM u (by omega))
      (fun u hu => hZ u (by omega))
    have a := hρ t (by omega)
    have b := hσ t (by omega)
    have c := hα t (by omega)
    have d := hη t (by omega)
    have e := hM t (by omega)
    have f := hZ t (by omega)
    exact add_nonneg (add_nonneg (add_nonneg (mul_nonneg (mul_nonneg (by linarith) c) ih)
      (mul_nonneg (mul_nonneg a c) e)) (mul_nonneg b f)) d

/-- **The running bound of a rescaled accumulation, with two rates.** Let the exact state follow
`X (t+1) = α t·X t + Y t`, with a magnitude `M (t+1) = α t·M t + Z t`, `|Y t| ≤ Z t`, `α t ≥ 0`,
from `|X 0| ≤ M 0`. If the computed state starts at `x 0 = X 0` and, while its error so far is
within the bound, each trip is within `ρ t·(α t·|x t|) + σ t·Z t + η t` of `α t·x t + Y t`
(`ρ t ≥ 0`), then after `t ≤ T` trips `|x t − X t| ≤ bound2 ρ σ α η M Z t`. With `ρ = σ = ε` this
is `accum`'s situation; keep them apart when the block's rate is larger than the rescaling's. -/
theorem accum2 {ρ σ α η X M Y Z x : ℕ → ℝ} {T : ℕ} (hρ : ∀ t < T, 0 ≤ ρ t)
    (hα : ∀ t < T, 0 ≤ α t) (hx0 : x 0 = X 0) (hXM0 : |X 0| ≤ M 0)
    (hX : ∀ t < T, X (t + 1) = α t * X t + Y t) (hM : ∀ t < T, M (t + 1) = α t * M t + Z t)
    (hYZ : ∀ t < T, |Y t| ≤ Z t)
    (hstep : ∀ t < T, |x t - X t| ≤ bound2 ρ σ α η M Z t →
      |x (t + 1) - (α t * x t + Y t)| ≤ ρ t * (α t * |x t|) + σ t * Z t + η t) :
    ∀ t ≤ T, |x t - X t| ≤ bound2 ρ σ α η M Z t := by
  suffices key : ∀ t ≤ T, |X t| ≤ M t ∧ |x t - X t| ≤ bound2 ρ σ α η M Z t from
    fun t ht => (key t ht).2
  intro t
  induction t with
  | zero => intro _; exact ⟨hXM0, by simp [bound2, hx0]⟩
  | succ t ih =>
    intro ht
    have htT : t < T := by omega
    obtain ⟨hXM, he⟩ := ih (by omega)
    have ha := hα t htT
    have hr := hρ t htT
    have hZ := hYZ t htT
    have hs := hstep t htT he
    refine ⟨?_, ?_⟩
    · rw [hX t htT, hM t htT]
      calc |α t * X t + Y t| ≤ |α t * X t| + |Y t| := abs_add_le _ _
        _ ≤ α t * M t + Z t := by
          rw [abs_mul, abs_of_nonneg ha]
          exact add_le_add (mul_le_mul_of_nonneg_left hXM ha) hZ
    · rw [hX t htT]
      simp only [bound2]
      have htri : |x (t + 1) - (α t * X t + Y t)| ≤
          |x (t + 1) - (α t * x t + Y t)| + α t * |x t - X t| := by
        have e : x (t + 1) - (α t * X t + Y t) =
            (x (t + 1) - (α t * x t + Y t)) + α t * (x t - X t) := by ring
        rw [e]
        refine (abs_add_le _ _).trans (le_of_eq ?_)
        rw [abs_mul, abs_of_nonneg ha]
      have hxabs : |x t| ≤ M t + |x t - X t| := by
        have := abs_sub_abs_le_abs_sub (x t) (X t); linarith
      have h1 : ρ t * (α t * |x t|) ≤ ρ t * (α t * M t) + ρ t * (α t * |x t - X t|) := by
        have := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hxabs ha) hr
        linarith
      have h2 : α t * |x t - X t| ≤ α t * bound2 ρ σ α η M Z t :=
        mul_le_mul_of_nonneg_left he ha
      have h3 : ρ t * (α t * |x t - X t|) ≤ ρ t * (α t * bound2 ρ σ α η M Z t) :=
        mul_le_mul_of_nonneg_left h2 hr
      have e2 : (1 + ρ t) * α t * bound2 ρ σ α η M Z t + ρ t * α t * M t + σ t * Z t + η t =
          α t * bound2 ρ σ α η M Z t + ρ t * (α t * bound2 ρ σ α η M Z t) +
            ρ t * (α t * M t) + σ t * Z t + η t := by ring
      rw [e2]
      linarith

/-- The exact magnitudes of `accum2` are non-negative: `M 0 ≥ 0`, `α ≥ 0`, `Z ≥ 0`. -/
theorem accum_mag_nonneg {α M Z : ℕ → ℝ} {T : ℕ} (hM0 : 0 ≤ M 0) (hα : ∀ u < T, 0 ≤ α u)
    (hZ : ∀ u < T, 0 ≤ Z u) (hM : ∀ u < T, M (u + 1) = α u * M u + Z u) :
    ∀ t ≤ T, 0 ≤ M t := by
  intro t
  induction t with
  | zero => intro _; exact hM0
  | succ t ih =>
    intro ht
    rw [hM t (by omega)]
    exact add_nonneg (mul_nonneg (hα t (by omega)) (ih (by omega))) (hZ t (by omega))

/-- **The product of `1 + ρ`:** `∏_{u<t} (1 + ρ u) ≤ 1 + 2·Σ_{u<t} ρ u` for `ρ ≥ 0` with
`Σ_{u<t} ρ u ≤ 1/2` (so the product is at most `2`). -/
theorem prod_one_add_le {ρ : ℕ → ℝ} :
    ∀ {t : ℕ}, (∀ u < t, 0 ≤ ρ u) → ∑ u ∈ range t, ρ u ≤ 1 / 2 →
      ∏ u ∈ range t, (1 + ρ u) ≤ 1 + 2 * ∑ u ∈ range t, ρ u
  | 0, _, _ => by simp
  | t + 1, hρ, hR => by
    rw [prod_range_succ, sum_range_succ] at *
    have hr := hρ t (by omega)
    have hR' : ∑ u ∈ range t, ρ u ≤ 1 / 2 := by linarith
    have ih := prod_one_add_le (t := t) (fun u hu => hρ u (by omega)) hR'
    have hP : 0 ≤ ∏ u ∈ range t, (1 + ρ u) :=
      prod_nonneg fun u hu => by linarith [hρ u (by have := mem_range.mp hu; omega)]
    have := mul_le_mul_of_nonneg_right ih (by linarith : (0 : ℝ) ≤ 1 + ρ t)
    nlinarith

/-- The product of `1 + ρ` over non-negative `ρ` is at least `1`. -/
theorem one_le_prod_one_add {ρ : ℕ → ℝ} {t : ℕ} (hρ : ∀ u < t, 0 ≤ ρ u) :
    1 ≤ ∏ u ∈ range t, (1 + ρ u) := by
  refine one_le_prod₀ fun u hu => ?_
  have := hρ u (mem_range.mp hu)
  linarith

/-- **The two-rate bound in closed form.** With `0 ≤ ρ`, `0 ≤ σ u ≤ σm`, `0 ≤ α u` and `α u ≤ 1`
for `0 < u` (a running maximum), `η ≥ 0`, block magnitudes `Z ≥ 0` and exact magnitudes
`M (u+1) = α u·M u + Z u` from `M 0 ≥ 0`:
`bound2 ρ σ α η M Z t ≤ ∏_{u<t} (1 + ρ u)·((Σ_{u<t} ρ u + σm)·M t + Σ_{u<t} η u)`. The block's
rate is paid once, on the final magnitude `M t`. -/
theorem bound2_le {ρ σ α η M Z : ℕ → ℝ} {σm : ℝ} (hσm : 0 ≤ σm) (hM0 : 0 ≤ M 0) :
    ∀ {t : ℕ}, (∀ u < t, 0 ≤ ρ u) → (∀ u < t, 0 ≤ σ u ∧ σ u ≤ σm) → (∀ u < t, 0 ≤ α u) →
      (∀ u, 0 < u → u < t → α u ≤ 1) → (∀ u < t, 0 ≤ η u) → (∀ u < t, 0 ≤ Z u) →
      (∀ u < t, M (u + 1) = α u * M u + Z u) →
      bound2 ρ σ α η M Z t ≤
        (∏ u ∈ range t, (1 + ρ u)) * ((∑ u ∈ range t, ρ u + σm) * M t + ∑ u ∈ range t, η u)
  | 0, _, _, _, _, _, _, _ => by simp [bound2]; positivity
  | t + 1, hρ, hσ, hα0, hα1, hη, hZ, hM => by
    have ih := bound2_le hσm hM0 (t := t) (fun u hu => hρ u (by omega))
      (fun u hu => hσ u (by omega)) (fun u hu => hα0 u (by omega))
      (fun u hu hu' => hα1 u hu (by omega)) (fun u hu => hη u (by omega))
      (fun u hu => hZ u (by omega)) (fun u hu => hM u (by omega))
    have hMt := accum_mag_nonneg (T := t) hM0 (fun u hu => hα0 u (by omega))
      (fun u hu => hZ u (by omega)) (fun u hu => hM u (by omega)) t le_rfl
    have hB := bound2_nonneg (ρ := ρ) (σ := σ) (α := α) (η := η) (M := M) (Z := Z) (t := t)
      (fun u hu => hρ u (by omega)) (fun u hu => (hσ u (by omega)).1)
      (fun u hu => hα0 u (by omega)) (fun u hu => hη u (by omega))
      (fun u hu => accum_mag_nonneg (T := t) hM0 (fun v hv => hα0 v (by omega))
        (fun v hv => hZ v (by omega)) (fun v hv => hM v (by omega)) u hu.le)
      (fun u hu => hZ u (by omega))
    simp only [bound2]
    rw [prod_range_succ, sum_range_succ, sum_range_succ, hM t (by omega)]
    set P := ∏ u ∈ range t, (1 + ρ u)
    set R := ∑ u ∈ range t, ρ u
    set S := ∑ u ∈ range t, η u
    set B := bound2 ρ σ α η M Z t
    have hr := hρ t (by omega)
    have ⟨hs0, hs1⟩ := hσ t (by omega)
    have ha := hα0 t (by omega)
    have he := hη t (by omega)
    have hz := hZ t (by omega)
    have hP1 : 1 ≤ P := one_le_prod_one_add fun u hu => hρ u (by omega)
    have hR0 : 0 ≤ R := sum_nonneg fun u hu => hρ u (by have := mem_range.mp hu; omega)
    have hS0 : 0 ≤ S := sum_nonneg fun u hu => hη u (by have := mem_range.mp hu; omega)
    -- the carried error: (1 + ρ)·α·B ≤ (1 + ρ)·P·((R + σm)·α·M + α·S)
    have c1 : (1 + ρ t) * α t * B ≤ (1 + ρ t) * α t * (P * ((R + σm) * M t + S)) :=
      mul_le_mul_of_nonneg_left ih (mul_nonneg (by linarith) ha)
    -- α·S ≤ S: S = 0 at the first trip, α ≤ 1 after it
    have c2 : α t * S ≤ S := by
      rcases Nat.eq_zero_or_pos t with h0 | hpos
      · simp [S, h0]
      · exact mul_le_of_le_one_left hS0 (hα1 t hpos (by omega))
    have Q : 1 ≤ P * (1 + ρ t) := by nlinarith
    have hαM : 0 ≤ α t * M t := mul_nonneg ha hMt
    -- each term of the step under its share of the target
    have d1 : (1 + ρ t) * α t * (P * ((R + σm) * M t + S)) ≤
        P * (1 + ρ t) * ((R + σm) * (α t * M t)) + P * (1 + ρ t) * S := by
      have := mul_le_mul_of_nonneg_left c2 (mul_nonneg (by linarith : (0 : ℝ) ≤ P) (by linarith : (0 : ℝ) ≤ 1 + ρ t))
      nlinarith
    have d2 : ρ t * α t * M t ≤ P * (1 + ρ t) * (ρ t * (α t * M t)) := by
      have := mul_le_mul_of_nonneg_right Q (mul_nonneg hr hαM)
      nlinarith
    have d3 : σ t * Z t ≤ P * (1 + ρ t) * (σm * Z t) := by
      have h1 : σ t * Z t ≤ σm * Z t := mul_le_mul_of_nonneg_right hs1 hz
      have := mul_le_mul_of_nonneg_right Q (mul_nonneg hσm hz)
      nlinarith
    have d4 : η t ≤ P * (1 + ρ t) * η t := by nlinarith
    have d5 : 0 ≤ P * (1 + ρ t) * ((R + ρ t) * Z t) :=
      mul_nonneg (by nlinarith) (mul_nonneg (by linarith) hz)
    have goal_eq : P * (1 + ρ t) * ((R + ρ t + σm) * (α t * M t + Z t) + (S + η t)) =
        P * (1 + ρ t) * ((R + σm) * (α t * M t)) + P * (1 + ρ t) * (ρ t * (α t * M t)) +
          P * (1 + ρ t) * (σm * Z t) + P * (1 + ρ t) * ((R + ρ t) * Z t) +
          P * (1 + ρ t) * S + P * (1 + ρ t) * η t := by ring
    rw [goal_eq]
    linarith

/-- **The two-rate bound, simplified:** under `bound2_le`'s conditions and `Σ_{u<t} ρ u ≤ 1/2`,
`bound2 ρ σ α η M Z t ≤ 2·((Σ_{u<t} ρ u + σm)·M t + Σ_{u<t} η u)`. -/
theorem bound2_le_two {ρ σ α η M Z : ℕ → ℝ} {σm : ℝ} {t : ℕ} (hσm : 0 ≤ σm) (hM0 : 0 ≤ M 0)
    (hρ : ∀ u < t, 0 ≤ ρ u) (hσ : ∀ u < t, 0 ≤ σ u ∧ σ u ≤ σm) (hα0 : ∀ u < t, 0 ≤ α u)
    (hα1 : ∀ u, 0 < u → u < t → α u ≤ 1) (hη : ∀ u < t, 0 ≤ η u) (hZ : ∀ u < t, 0 ≤ Z u)
    (hM : ∀ u < t, M (u + 1) = α u * M u + Z u) (hR : ∑ u ∈ range t, ρ u ≤ 1 / 2) :
    bound2 ρ σ α η M Z t ≤ 2 * ((∑ u ∈ range t, ρ u + σm) * M t + ∑ u ∈ range t, η u) := by
  have h := bound2_le hσm hM0 hρ hσ hα0 hα1 hη hZ hM
  have hp := prod_one_add_le hρ hR
  have hMt := accum_mag_nonneg hM0 hα0 hZ hM t le_rfl
  have hR0 : 0 ≤ ∑ u ∈ range t, ρ u := sum_nonneg fun u hu => hρ u (mem_range.mp hu)
  have hS0 : 0 ≤ ∑ u ∈ range t, η u := sum_nonneg fun u hu => hη u (mem_range.mp hu)
  have hI : 0 ≤ (∑ u ∈ range t, ρ u + σm) * M t + ∑ u ∈ range t, η u :=
    add_nonneg (mul_nonneg (by linarith) hMt) hS0
  refine h.trans ?_
  have := mul_le_mul_of_nonneg_right (hp.trans (by linarith : 1 + 2 * ∑ u ∈ range t, ρ u ≤ 2)) hI
  linarith

/-! ## One trip from its parts, with two rates -/

/-- **One trip, with two rates.** As `step_err`: the new state `x'` from the scaled state `a`
(within `ρa·(α·|x|) + ηa` of `α·x`) and the block's contribution `b` (within `ρb·Z + ηb` of `Y`),
through an operation within `ρo·(|a| + Bm) + ηo` of `a + b`, with `Bm ≤ (1 + ρb)·Z + ηB`. Then
`x'` is within `ρ·(α·|x|) + σ·Z + ((1 + ρo)·ηa + ηb + ρo·ηB + ηo)` of `α·x + Y`, for any
`ρ ≥ ρa + ρo·(1 + ρa)` and `σ ≥ ρb + ρo·(1 + ρb)`: the step hypothesis of `accum2`, `l_err2` and
`acc_err2`. -/
theorem step_err2 {ρa ρb ρo ρ σ α x a b Y Z Bm ηa ηb ηB ηo x' : ℝ} (hρo : 0 ≤ ρo) (hα : 0 ≤ α)
    (hZ : 0 ≤ Z) (hρ : ρa + ρo * (1 + ρa) ≤ ρ) (hσ : ρb + ρo * (1 + ρb) ≤ σ)
    (ha : |a - α * x| ≤ ρa * (α * |x|) + ηa) (hb : |b - Y| ≤ ρb * Z + ηb)
    (hBm : Bm ≤ (1 + ρb) * Z + ηB) (ho : |x' - (a + b)| ≤ ρo * (|a| + Bm) + ηo) :
    |x' - (α * x + Y)| ≤ ρ * (α * |x|) + σ * Z + ((1 + ρo) * ηa + ηb + ρo * ηB + ηo) := by
  have hαx : 0 ≤ α * |x| := mul_nonneg hα (abs_nonneg x)
  have hax : |a| ≤ (1 + ρa) * (α * |x|) + ηa := by
    have h1 := abs_sub_abs_le_abs_sub a (α * x)
    rw [abs_mul, abs_of_nonneg hα] at h1
    linarith
  have e : x' - (α * x + Y) = (x' - (a + b)) + (a - α * x) + (b - Y) := by ring
  rw [e]
  have h2 := mul_le_mul_of_nonneg_left (add_le_add hax hBm) hρo
  have h3 := (abs_add_le ((x' - (a + b)) + (a - α * x)) (b - Y)).trans
    (add_le_add (abs_add_le (x' - (a + b)) (a - α * x)) le_rfl)
  have h4 : (ρa + ρo * (1 + ρa)) * (α * |x|) ≤ ρ * (α * |x|) := mul_le_mul_of_nonneg_right hρ hαx
  have h5 : (ρb + ρo * (1 + ρb)) * Z ≤ σ * Z := mul_le_mul_of_nonneg_right hσ hZ
  nlinarith

/-- **One trip of the sum `l`, with two rates.** As `l_trip`: `l' = l·α̂ + r̂`, `α̂` within
`ρα·α + ηα` of `α`, `r̂` a float sum (within `ρs·Σ|p̂| + ηs`) of lanes `p̂ j` within `ρp·p j + ηp`
of exact `p j ≥ 0`, the final operation within `ρo·(|α̂·l| + |r̂|) + ηo`. Then `l'` is within
`ρ·(α·|l|) + σ·Σ p + ((1 + ρo)·(ηα·|l| + ((1 + ρs)·(ηp·|S|) + ηs)) + ηo)` of `α·l + Σ p`, for any
`ρ ≥ ρα + ρo·(1 + ρα)` (the rescaling) and `σ ≥ ρb + ρo·(1 + ρb)` with
`ρb = ρp + ρs·(1 + ρp)` (the block). -/
theorem l_trip2 {κ : Type*} {S : Finset κ} {p p' : κ → ℝ}
    {α α' l r l' ρp ρs ρα ρo ηp ηs ηα ηo ρ σ : ℝ} (hα : 0 ≤ α) (hρs : 0 ≤ ρs) (hρo : 0 ≤ ρo)
    (hp0 : ∀ j ∈ S, 0 ≤ p j) (hp : ∀ j ∈ S, |p' j - p j| ≤ ρp * p j + ηp)
    (hr : |r - ∑ j ∈ S, p' j| ≤ ρs * ∑ j ∈ S, |p' j| + ηs) (hα' : |α' - α| ≤ ρα * α + ηα)
    (ho : |l' - (α' * l + r)| ≤ ρo * (|α' * l| + |r|) + ηo) (hρ : ρα + ρo * (1 + ρα) ≤ ρ)
    (hσ : (ρp + ρs * (1 + ρp)) + ρo * (1 + (ρp + ρs * (1 + ρp))) ≤ σ) :
    |l' - (α * l + ∑ j ∈ S, p j)| ≤ ρ * (α * |l|) + σ * ∑ j ∈ S, p j +
      ((1 + ρo) * (ηα * |l| + ((1 + ρs) * (ηp * S.card) + ηs)) + ηo) := by
  have hb := approx_trans hρs (block_err_one hp) (block_abs_le_one hp0 hp) hr
  have hYZ : |∑ j ∈ S, p j| ≤ ∑ j ∈ S, p j := (abs_of_nonneg (sum_nonneg hp0)).le
  have := step_err2 hρo hα (sum_nonneg hp0) hρ hσ (scale_err hα') hb (abs_le_of_approx hb hYZ) ho
  linarith

/-! ## The online softmax with computed values, two rates -/

section Computed

variable {ι : Type*} {s v : ℕ → ι → ℝ} {B : ℕ → Finset ι}

/-- **The running sum with errors, two rates.** As `l_err`, with the trip's error split into a
carried rate `ρ t` on `α t·|l̂ t|` and a block rate `σ t` on the exact block sum
`R t = Σ_{j ∈ B t} exp (s t j − m̂ (t+1))`: for `t ≤ n`,
`|l̂ t − lsum s B (m̂ t) t| ≤ bound2 ρ σ (alpha m̂) η M R t` with `M t = lsum s B (m̂ t) t`. -/
theorem l_err2 {mh lh ρ σ η : ℕ → ℝ} {n : ℕ} (hρ : ∀ t < n, 0 ≤ ρ t) (hl0 : lh 0 = 0)
    (hstep : ∀ t < n, |lh t - lsum s B (mh t) t| ≤
        bound2 ρ σ (alpha mh) η (fun u => lsum s B (mh u) u)
          (fun u => ∑ j ∈ B u, Real.exp (s u j - mh (u + 1))) t →
      |lh (t + 1) - (alpha mh t * lh t + ∑ j ∈ B t, Real.exp (s t j - mh (t + 1)))| ≤
        ρ t * (alpha mh t * |lh t|) + σ t * ∑ j ∈ B t, Real.exp (s t j - mh (t + 1)) + η t) :
    ∀ t ≤ n, |lh t - lsum s B (mh t) t| ≤
      bound2 ρ σ (alpha mh) η (fun u => lsum s B (mh u) u)
        (fun u => ∑ j ∈ B u, Real.exp (s u j - mh (u + 1))) t :=
  accum2 (X := fun t => lsum s B (mh t) t) (M := fun t => lsum s B (mh t) t)
    (Y := fun t => ∑ j ∈ B t, Real.exp (s t j - mh (t + 1)))
    (Z := fun t => ∑ j ∈ B t, Real.exp (s t j - mh (t + 1)))
    hρ (fun t _ => (alpha_pos mh t).le) (by simp [hl0, lsum_zero]) (by simp [lsum_zero])
    (fun t _ => lsum_succ (mh t) (mh (t + 1)) t) (fun t _ => lsum_succ (mh t) (mh (t + 1)) t)
    (fun t _ => (abs_of_nonneg (sum_nonneg fun _ _ => (Real.exp_pos _).le)).le) hstep

/-- **The accumulator with errors, two rates** (one output column). As `acc_err`, with a carried
rate `ρ t` on `α t·|âcc t|` and a block rate `σ t` on
`Z t = Σ_{j ∈ B t} exp (s t j − m̂ (t+1))·|v t j|`: for `t ≤ n`,
`|âcc t − asum s v B (m̂ t) t| ≤ bound2 ρ σ (alpha m̂) η M Z t` with
`M t = asum s |v| B (m̂ t) t`. -/
theorem acc_err2 {mh ah ρ σ η : ℕ → ℝ} {n : ℕ} (hρ : ∀ t < n, 0 ≤ ρ t) (ha0 : ah 0 = 0)
    (hstep : ∀ t < n, |ah t - asum s v B (mh t) t| ≤
        bound2 ρ σ (alpha mh) η (fun u => asum s (fun w j => |v w j|) B (mh u) u)
          (fun u => ∑ j ∈ B u, Real.exp (s u j - mh (u + 1)) * |v u j|) t →
      |ah (t + 1) - (alpha mh t * ah t + ∑ j ∈ B t, Real.exp (s t j - mh (t + 1)) * v t j)| ≤
        ρ t * (alpha mh t * |ah t|) +
          σ t * ∑ j ∈ B t, Real.exp (s t j - mh (t + 1)) * |v t j| + η t) :
    ∀ t ≤ n, |ah t - asum s v B (mh t) t| ≤
      bound2 ρ σ (alpha mh) η (fun u => asum s (fun w j => |v w j|) B (mh u) u)
        (fun u => ∑ j ∈ B u, Real.exp (s u j - mh (u + 1)) * |v u j|) t :=
  accum2 (X := fun t => asum s v B (mh t) t)
    (M := fun t => asum s (fun u j => |v u j|) B (mh t) t)
    (Y := fun t => ∑ j ∈ B t, Real.exp (s t j - mh (t + 1)) * v t j)
    (Z := fun t => ∑ j ∈ B t, Real.exp (s t j - mh (t + 1)) * |v t j|)
    hρ (fun t _ => (alpha_pos mh t).le) (by simp [ha0, asum_zero]) (by simp [asum_zero])
    (fun t _ => asum_succ (mh t) (mh (t + 1)) t)
    (fun t _ => asum_succ (v := fun u j => |v u j|) (mh t) (mh (t + 1)) t)
    (fun t _ => (abs_sum_le_sum_abs _ _).trans (le_of_eq (sum_congr rfl fun j _ => by
      rw [abs_mul, abs_of_pos (Real.exp_pos _)]))) hstep

/-- **The output of the online softmax, two rates, with a running maximum.** As `err_final_mono`,
with the trips of `l_err2` (carried rates `ρl`, block rates `0 ≤ σl ≤ σL`) and `acc_err2` (`ρa`,
`0 ≤ σa ≤ σA`), `Σ ρl ≤ 1/2`, `Σ ρa ≤ 1/2`, non-negative absolute errors, references that never
decrease after the first trip, every `|v u j| ≤ V`, and room
`2·((Σ ρl + σL)·L + Σ ηl) ≤ L/2` (`L = lsum s B (m̂ n) n > 0`):
`|âcc n / l̂ n − wavg| ≤ 4·(Σ ρa + σA + (Σ ρl + σL))·V + 4·(Σ ηa + V·Σ ηl)/L`. The blocks' rates
`σ` count once, not `n` times as in `err_final_mono`. -/
theorem err_final_mono2 {mh lh ah ρl σl ρa σa ηl ηa : ℕ → ℝ} {σL σA V : ℝ} {n : ℕ}
    (hρl : ∀ t < n, 0 ≤ ρl t) (hρa : ∀ t < n, 0 ≤ ρa t) (hσL : 0 ≤ σL) (hσA : 0 ≤ σA)
    (hσl : ∀ t < n, 0 ≤ σl t ∧ σl t ≤ σL) (hσa : ∀ t < n, 0 ≤ σa t ∧ σa t ≤ σA)
    (hηl : ∀ t < n, 0 ≤ ηl t) (hηa : ∀ t < n, 0 ≤ ηa t)
    (hmono : ∀ t, 0 < t → t < n → mh t ≤ mh (t + 1))
    (hRl : ∑ t ∈ range n, ρl t ≤ 1 / 2) (hRa : ∑ t ∈ range n, ρa t ≤ 1 / 2)
    (hl0 : lh 0 = 0) (ha0 : ah 0 = 0)
    (hlstep : ∀ t < n, |lh t - lsum s B (mh t) t| ≤
        bound2 ρl σl (alpha mh) ηl (fun u => lsum s B (mh u) u)
          (fun u => ∑ j ∈ B u, Real.exp (s u j - mh (u + 1))) t →
      |lh (t + 1) - (alpha mh t * lh t + ∑ j ∈ B t, Real.exp (s t j - mh (t + 1)))| ≤
        ρl t * (alpha mh t * |lh t|) + σl t * ∑ j ∈ B t, Real.exp (s t j - mh (t + 1)) + ηl t)
    (hastep : ∀ t < n, |ah t - asum s v B (mh t) t| ≤
        bound2 ρa σa (alpha mh) ηa (fun u => asum s (fun w j => |v w j|) B (mh u) u)
          (fun u => ∑ j ∈ B u, Real.exp (s u j - mh (u + 1)) * |v u j|) t →
      |ah (t + 1) - (alpha mh t * ah t + ∑ j ∈ B t, Real.exp (s t j - mh (t + 1)) * v t j)| ≤
        ρa t * (alpha mh t * |ah t|) +
          σa t * ∑ j ∈ B t, Real.exp (s t j - mh (t + 1)) * |v t j| + ηa t)
    (hV : ∀ u < n, ∀ j ∈ B u, |v u j| ≤ V) (hL : 0 < lsum s B (mh n) n)
    (hroom : 2 * ((∑ t ∈ range n, ρl t + σL) * lsum s B (mh n) n + ∑ t ∈ range n, ηl t) ≤
      lsum s B (mh n) n / 2) :
    |ah n / lh n - wavg ((range n).sigma B) (fun x => s x.1 x.2) (fun x => v x.1 x.2)| ≤
      4 * (∑ t ∈ range n, ρa t + σA + (∑ t ∈ range n, ρl t + σL)) * V +
        4 * (∑ t ∈ range n, ηa t + V * ∑ t ∈ range n, ηl t) / lsum s B (mh n) n := by
  set L := lsum s B (mh n) n with hLdef
  set Ma := asum s (fun u j => |v u j|) B (mh n) n with hMa
  set Rl := ∑ t ∈ range n, ρl t
  set Ra := ∑ t ∈ range n, ρa t
  set Sl := ∑ t ∈ range n, ηl t
  set Sa := ∑ t ∈ range n, ηa t
  have hα0 : ∀ u < n, 0 ≤ alpha mh u := fun u _ => (alpha_pos mh u).le
  have hα1 : ∀ u, 0 < u → u < n → alpha mh u ≤ 1 := fun u hu hun => alpha_le_one (hmono u hu hun)
  have hel : |lh n - L| ≤ 2 * ((Rl + σL) * L + Sl) :=
    (l_err2 hρl hl0 hlstep n le_rfl).trans
      (bound2_le_two hσL (by simp [lsum_zero]) hρl hσl hα0 hα1 hηl
        (fun _ _ => sum_nonneg fun _ _ => (Real.exp_pos _).le)
        (fun t _ => lsum_succ (mh t) (mh (t + 1)) t) hRl)
  have hea : |ah n - asum s v B (mh n) n| ≤ 2 * ((Ra + σA) * Ma + Sa) :=
    (acc_err2 hρa ha0 hastep n le_rfl).trans
      (bound2_le_two hσA (by simp [asum_zero]) hρa hσa hα0 hα1 hηa
        (fun _ _ => sum_nonneg fun _ _ => mul_nonneg (Real.exp_pos _).le (abs_nonneg _))
        (fun t _ => asum_succ (v := fun u j => |v u j|) (mh t) (mh (t + 1)) t) hRa)
  have hMaV : Ma ≤ V * L := asum_abs_le hV
  have hRa0 : 0 ≤ Ra := sum_nonneg fun u hu => hρa u (mem_range.mp hu)
  have hea' : |ah n - asum s v B (mh n) n| ≤ 2 * ((Ra + σA) * (V * L)) + 2 * Sa := by
    have := mul_le_mul_of_nonneg_left hMaV (by linarith : (0 : ℝ) ≤ Ra + σA)
    linarith
  rw [← asum_div_lsum (mh n) n]
  refine (ratio_err_half hL hel hroom hea' ((abs_asum_le _ _).trans (asum_abs_le hV))).trans
    (le_of_eq ?_)
  field_simp
  ring

end Computed

end Softmax

end TVA
