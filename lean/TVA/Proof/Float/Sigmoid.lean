import TVA.Proof.Float.Device
import TVA.Proof.Float.Max
import TVA.Proof.Float.Facts

/-!
# `tl.sigmoid` on `float32`

Triton's `tl.sigmoid(g)` is `1 / (1 + exp(-g))` (`TVA.Triton.Arith`): `nx = -g` (`tl.neg`, exact),
`ex = tl.exp(nx)` (`Device.ExpF32`), `den = 1 + ex` (the IEEE addition of `FloatV.ofRat 1`) and
`s = 1 / den` (`Device.DivFull`). Two branches cover every argument that matters:

* `Sigmoid.f32`: for a finite `g ≥ −88.5`, `s` is finite and within a relative `2^-16` of
  `σ(g) = 1 / (1 + e^(−g))` (the error of `tl.exp` grows with `|g|`: `2^-23·88.5 ≈ 2^-16.5`);
* `Sigmoid.f32_under`: for `g ≤ −88.72283935546875` (`0x42b17218` negated), `tl.exp(−g)` overflows
  to `+∞` (`Device.ExpF32Overflow`), `1 + ∞ = ∞` and `1 / ∞ = +0` (`Device.DivF32InfDivisor`):
  `s` is `+0`;
* `FloatV.bf16_gap`: no `bfloat16` lies in `(−89, −88.5)`, so for a gate widened from
  `bfloat16` the two branches meet (`Sigmoid.f32_of_bf16`: `a ≤ −89` gives `0`, `a > −89` the
  relative bound).

A `float32` argument in `(−88.7228…, −88.5)` is covered by neither branch (its `tl.exp` is finite
and near the top of `float32`); no current claim needs it.
-/
namespace TVA

/-- No `bfloat16` magnitude lies in `(88.5, 89)`. -/
private theorem bf16_magVal_gap {M : ℕ} (h : Format.bfloat16.magVal M < 89) :
    Format.bfloat16.magVal M ≤ 177 / 2 := by
  rw [Format.magVal_eq] at h ⊢
  have hm : Format.bfloat16.m = 7 := rfl
  have hb : Format.bfloat16.bias = 127 := by decide
  have he : Format.bfloat16.emin = -126 := by decide
  simp only [hm, hb, he] at h ⊢
  split_ifs at h ⊢ with h0
  · have hF : ((M % 2 ^ 7 : ℕ) : ℚ) ≤ 127 := by
      have : M % 2 ^ 7 < 2 ^ 7 := Nat.mod_lt _ (by norm_num)
      exact_mod_cast (by omega : M % 2 ^ 7 ≤ 127)
    have hp : (2 : ℚ) ^ ((-126 : ℤ) - (7 : ℕ)) = 1 / 2 ^ 133 := by norm_num
    rw [hp]
    have h1 : ((M % 2 ^ 7 : ℕ) : ℚ) * (1 / 2 ^ 133) ≤ 127 * (1 / 2 ^ 133) :=
      mul_le_mul_of_nonneg_right hF (by positivity)
    have h2 : (127 : ℚ) * (1 / 2 ^ 133) ≤ 177 / 2 := by norm_num
    linarith
  · set E := M / 2 ^ 7 with hE
    set F := M % 2 ^ 7 with hF
    have hF128 : F < 128 := Nat.mod_lt _ (by norm_num)
    have hval : (((2 ^ 7 + F : ℕ) : ℚ)) = 128 + (F : ℚ) := by push_cast; norm_num
    rw [hval] at h ⊢
    rcases lt_trichotomy E 133 with hlt | heq | hgt
    · have hp : (2 : ℚ) ^ (((E : ℕ) : ℤ) - 127 - (7 : ℕ)) ≤ 2 ^ (-2 : ℤ) := by
        apply zpow_le_zpow_right₀ (by norm_num); push_cast; omega
      have hF' : (F : ℚ) ≤ 127 := by exact_mod_cast (by omega : F ≤ 127)
      have hp0 : (0 : ℚ) ≤ (2 : ℚ) ^ (((E : ℕ) : ℤ) - 127 - (7 : ℕ)) := by positivity
      have h4 : (2 : ℚ) ^ (-2 : ℤ) = 1 / 4 := by norm_num
      rw [h4] at hp
      nlinarith
    · rw [heq] at h ⊢
      have h2 : (2 : ℚ) ^ (((133 : ℕ) : ℤ) - 127 - (7 : ℕ)) = 1 / 2 := by norm_num
      rw [h2] at h ⊢
      have : (F : ℚ) ≤ 49 := by
        have hF' : F < 50 := by
          have : (F : ℚ) < 50 := by linarith
          exact_mod_cast this
        exact_mod_cast (by omega : F ≤ 49)
      linarith
    · have hp : (1 : ℚ) ≤ (2 : ℚ) ^ (((E : ℕ) : ℤ) - 127 - (7 : ℕ)) := by
        apply one_le_zpow₀ (by norm_num); push_cast; omega
      have hF0 : (0 : ℚ) ≤ (F : ℚ) := by positivity
      nlinarith

/-- **The `bfloat16` gap below `−88.5`**: no `bfloat16` lies in `(−89, −88.5)` (the spacing there
is `1/2`), so a `bfloat16` above `−89` is at least `−88.5`. -/
theorem FloatV.bf16_gap {a : BF16} (h : -89 < a.toReal) : -(177 / 2) ≤ a.toReal := by
  by_cases h0 : 0 ≤ a.toReal
  · linarith
  · push Not at h0
    have habs : |a.toRat| = Format.bfloat16.magVal (Format.bfloat16.mag a.pat) :=
      Format.abs_toRat a.pat
    have hq : a.toRat < 0 := by
      have : (a.toRat : ℝ) < 0 := h0
      exact_mod_cast this
    have hq' : -89 < a.toRat := by
      have : (-89 : ℝ) < (a.toRat : ℝ) := h
      exact_mod_cast this
    rw [abs_of_neg hq] at habs
    have hg := bf16_magVal_gap (M := Format.bfloat16.mag a.pat) (by rw [← habs]; linarith)
    rw [← habs] at hg
    have h1 : -(177 / 2 : ℚ) ≤ a.toRat := by linarith
    have h2 := (Rat.cast_le (K := ℝ)).mpr h1
    push_cast at h2
    exact h2

namespace Sigmoid

/-- `e^88.5 ≤ 0.82·2^128` (`128·ln 2 > 88.7228`). -/
private theorem exp_885 : Real.exp (177 / 2) ≤ 41 / 50 * 2 ^ 128 := by
  have hl : (0.6931471803 : ℝ) < Real.log 2 := Real.log_two_gt_d9
  have h2 : Real.exp (128 * Real.log 2) = 2 ^ 128 := by
    rw [show (128 : ℝ) = ((128 : ℕ) : ℝ) by norm_num, Real.exp_nat_mul,
      Real.exp_log (by norm_num)]
  set z := 128 * Real.log 2 - 177 / 2 with hz
  have hz0 : (2228 / 10000 : ℝ) ≤ z := by rw [hz]; linarith
  have hsplit : Real.exp (177 / 2) * Real.exp z = 2 ^ 128 := by
    rw [← Real.exp_add, hz, show 177 / 2 + (128 * Real.log 2 - 177 / 2) = 128 * Real.log 2 by ring,
      h2]
  have hez : 1 + z ≤ Real.exp z := by linarith [Real.add_one_le_exp z]
  have hpos : 0 < Real.exp (177 / 2) := Real.exp_pos _
  nlinarith

/-- The relative error of `tl.exp(−g)` for `g ≥ −88.5`, against `1 + e^(−g)`:
`(2^-22 + 2^-23·|g|)·e^(−g) ≤ 3·2^-18·(1 + e^(−g))`. -/
private theorem exp_rel {g : ℝ} (hg : -(177 / 2) ≤ g) :
    (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * |g|) * Real.exp (-g) ≤
      3 * 2 ^ (-18 : ℤ) * (1 + Real.exp (-g)) := by
  have k22 : (2 : ℝ) ^ (-22 : ℤ) = 1 / 4194304 := by norm_num
  have k23 : (2 : ℝ) ^ (-23 : ℤ) = 1 / 8388608 := by norm_num
  have k18 : (2 : ℝ) ^ (-18 : ℤ) = 1 / 262144 := by norm_num
  rw [k22, k23, k18]
  have he0 : 0 < Real.exp (-g) := Real.exp_pos _
  by_cases h0 : 0 ≤ g
  · have he1 : Real.exp (-g) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
    have hae : g * Real.exp (-g) ≤ 1 := by
      have h1 : g + 1 ≤ Real.exp g := Real.add_one_le_exp g
      have h2 : Real.exp g * Real.exp (-g) = 1 := by rw [← Real.exp_add]; simp
      nlinarith
    rw [abs_of_nonneg h0]
    nlinarith
  · push Not at h0
    rw [abs_of_neg h0]
    nlinarith

/-- **`tl.sigmoid(g)` on `float32`, `g ≥ −88.5`.** For a finite `g ≥ −88.5`, the chain
`nx = −g`, `ex = tl.exp(nx)`, `den = 1 + ex` (IEEE), `s = 1 / den` gives a finite `s` within
`2^-16·σ(g)` of `σ(g) = 1 / (1 + e^(−g))`. -/
theorem f32 {P : Platform} (hexp : Device.ExpF32 P) (hdiv : Device.DivFull P)
    {g nx ex den s : F32} (hg : g.isFinite = true) (hlo : -(177 / 2 : ℝ) ≤ g.toReal)
    (hnx : FloatV.NaNEq (FloatV.neg g) nx) (hex : P.math .exp .binary32 nx ex)
    (hden : FloatV.NaNEq (FloatV.add (FloatV.ofRat 1) ex) den)
    (hs : P.div .binary32 (FloatV.ofRat 1) den s) :
    s.isFinite = true ∧ |s.toReal - 1 / (1 + Real.exp (-g.toReal))| ≤
      2 ^ (-16 : ℤ) * (1 / (1 + Real.exp (-g.toReal))) := by
  obtain ⟨hnxf, hnxv⟩ := hnx.neg_exact hg
  set a := g.toReal with ha
  set e := Real.exp (-a) with he
  have he0 : 0 < e := Real.exp_pos _
  have he885 : e ≤ 41 / 50 * 2 ^ 128 := le_trans (Real.exp_le_exp.mpr (by linarith)) exp_885
  -- `tl.exp(−g)`, with room
  have hroom : (1 + (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * |a|)) * Real.exp nx.toReal + 2 ^ (-140 : ℤ) ≤
      ((Format.binary32.maxVal : ℚ) : ℝ) := by
    rw [hnxv, ← he, Format.binary32_maxVal_real]
    have hrel := exp_rel hlo
    rw [← he] at hrel
    have h1 : (1 + (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * |a|)) * e ≤ e + 3 * 2 ^ (-18 : ℤ) * (1 + e) := by
      linarith
    have e2 : (41 / 50 * 2 ^ 128 : ℝ) + 3 * 2 ^ (-18 : ℤ) * (1 + 41 / 50 * 2 ^ 128) + 2 ^ (-140 : ℤ) ≤
        (2 ^ 24 - 1) * 2 ^ 104 := by norm_num
    have h3 : 3 * (2 : ℝ) ^ (-18 : ℤ) * (1 + e) ≤ 3 * 2 ^ (-18 : ℤ) * (1 + 41 / 50 * 2 ^ 128) :=
      mul_le_mul_of_nonneg_left (by linarith) (by positivity)
    generalize (2 : ℝ) ^ (-18 : ℤ) = k18 at *
    generalize (2 : ℝ) ^ (-140 : ℤ) = k140 at *
    generalize (1 + (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * |a|)) * e = L at *
    linarith
  have hX : |nx.toReal| ≤ |a| := by rw [hnxv, abs_neg]
  obtain ⟨hexf, hE⟩ := Device.ExpF32.apply hexp hex hnxf hX hroom
  rw [hnxv, ← he] at hE
  have hrel := exp_rel hlo
  rw [← he] at hrel
  have hEe : |ex.toReal - e| ≤ 3 * 2 ^ (-18 : ℤ) * (1 + e) + 2 ^ (-140 : ℤ) := by linarith
  -- `den = 1 + ex`
  have hone := FloatV.toReal_ofRat_one_f32
  have hEa : |ex.toReal| ≤ e + (3 * 2 ^ (-18 : ℤ) * (1 + e) + 2 ^ (-140 : ℤ)) := by
    have := abs_sub_abs_le_abs_sub ex.toReal e; rw [abs_of_pos he0] at this; linarith
  have h1E : |(FloatV.ofRat 1 : F32).toReal + ex.toReal| ≤ ((Format.binary32.maxVal : ℚ) : ℝ) := by
    rw [hone, Format.binary32_maxVal_real]
    have h3 : 3 * (2 : ℝ) ^ (-18 : ℤ) * (1 + e) ≤ 3 * 2 ^ (-18 : ℤ) * (1 + 41 / 50 * 2 ^ 128) :=
      mul_le_mul_of_nonneg_left (by linarith) (by positivity)
    have e2 : 1 + (41 / 50 * 2 ^ 128 : ℝ) + (3 * 2 ^ (-18 : ℤ) * (1 + 41 / 50 * 2 ^ 128) +
        2 ^ (-140 : ℤ)) ≤ (2 ^ 24 - 1) * 2 ^ 104 := by norm_num
    have := abs_add_le (1 : ℝ) ex.toReal
    rw [abs_one] at this
    generalize (2 : ℝ) ^ (-18 : ℤ) = k18 at *
    generalize (2 : ℝ) ^ (-140 : ℤ) = k140 at *
    linarith
  obtain ⟨hdf, hd⟩ := hden.add_err_real Format.binary32_regular FloatV.isFinite_ofRat_one_f32 hexf h1E
  rw [hone, Format.binary32_u_real, Format.binary32_eta_real] at hd
  set u := 1 + e with hu
  have hu1 : 1 ≤ u := by linarith
  have hu2 : u ≤ 2 ^ 128 := by
    have : (1 : ℝ) + 41 / 50 * 2 ^ 128 ≤ 2 ^ 128 := by norm_num
    linarith
  -- `|den − u| ≤ (4/5)·2^-16·u`
  set κ : ℝ := 4 / 5 * 2 ^ (-16 : ℤ) with hκ
  have hD : |den.toReal - u| ≤ κ * u := by
    have h1Ea : |1 + ex.toReal| ≤ u + (3 * 2 ^ (-18 : ℤ) * u + 2 ^ (-140 : ℤ)) := by
      have := abs_add_le (1 : ℝ) ex.toReal; rw [abs_one] at this; linarith
    have htri : |den.toReal - u| ≤ |den.toReal - (1 + ex.toReal)| + |ex.toReal - e| := by
      have e1 : den.toReal - u = (den.toReal - (1 + ex.toReal)) + (ex.toReal - e) := by rw [hu]; ring
      rw [e1]; exact abs_add_le _ _
    have h4 : 2 ^ (-24 : ℤ) * |1 + ex.toReal| ≤
        2 ^ (-24 : ℤ) * (u + (3 * 2 ^ (-18 : ℤ) * u + 2 ^ (-140 : ℤ))) :=
      mul_le_mul_of_nonneg_left h1Ea (by positivity)
    have hsmall : (2 : ℝ) ^ (-24 : ℤ) * (1 + 3 * 2 ^ (-18 : ℤ)) + 3 * 2 ^ (-18 : ℤ) +
        (2 ^ (-24 : ℤ) * 2 ^ (-140 : ℤ) + 2 ^ (-150 : ℤ) + 2 ^ (-140 : ℤ)) ≤ 4 / 5 * 2 ^ (-16 : ℤ) := by
      norm_num
    have hk : (2 ^ (-24 : ℤ) * 2 ^ (-140 : ℤ) + 2 ^ (-150 : ℤ) + 2 ^ (-140 : ℤ) : ℝ) ≤
        (2 ^ (-24 : ℤ) * 2 ^ (-140 : ℤ) + 2 ^ (-150 : ℤ) + 2 ^ (-140 : ℤ)) * u :=
      le_mul_of_one_le_right (by positivity) hu1
    rw [hκ]
    have e5 : 2 ^ (-24 : ℤ) * (u + (3 * 2 ^ (-18 : ℤ) * u + 2 ^ (-140 : ℤ))) =
        (2 : ℝ) ^ (-24 : ℤ) * (1 + 3 * 2 ^ (-18 : ℤ)) * u + 2 ^ (-24 : ℤ) * 2 ^ (-140 : ℤ) := by ring
    have e6 : 3 * (2 : ℝ) ^ (-18 : ℤ) * (1 + e) = 3 * 2 ^ (-18 : ℤ) * u := by rw [hu]
    rw [e6] at hEe
    have h7 := mul_le_mul_of_nonneg_right hsmall (by linarith : (0 : ℝ) ≤ u)
    generalize (2 : ℝ) ^ (-24 : ℤ) = k24 at *
    generalize (2 : ℝ) ^ (-18 : ℤ) = k18 at *
    generalize (2 : ℝ) ^ (-140 : ℤ) = k140 at *
    generalize (2 : ℝ) ^ (-150 : ℤ) = k150 at *
    generalize (2 : ℝ) ^ (-16 : ℤ) = k16 at *
    linarith
  have hκ1 : κ ≤ 1 / 50000 := by rw [hκ]; norm_num
  have hκ0 : 0 ≤ κ := by rw [hκ]; positivity
  clear_value κ u
  have hDlo : (1 - κ) * u ≤ den.toReal := by have := (abs_le.mp hD).1; nlinarith
  have hDpos : 0 < den.toReal := by nlinarith
  -- the division `1 / den`
  have hq : (FloatV.ofRat 1 : F32).toReal / den.toReal = 1 / den.toReal := by rw [hone]
  have hd0 : 0 < 1 / den.toReal := by positivity
  set σ := 1 / u with hσ
  have hσ0 : 0 < σ := by positivity
  have huσ : u * σ = 1 := by rw [hσ]; field_simp
  have hinv : 1 / den.toReal ≤ (1 + 2 * κ) * σ := by
    rw [div_le_iff₀ hDpos]
    have h1 : (1 + 2 * κ) * σ * ((1 - κ) * u) ≤ (1 + 2 * κ) * σ * den.toReal :=
      mul_le_mul_of_nonneg_left hDlo (by positivity)
    have e : (1 + 2 * κ) * σ * ((1 - κ) * u) = (1 + 2 * κ) * (1 - κ) * (u * σ) := by ring
    rw [e, huσ] at h1
    have : 1 ≤ (1 + 2 * κ) * (1 - κ) := by nlinarith
    linarith
  have hσ1 : σ ≤ 1 := by rw [hσ, div_le_one (by linarith)]; exact hu1
  have hq126 : |(FloatV.ofRat 1 : F32).toReal / den.toReal| ≤ (2 : ℝ) ^ (126 : ℤ) := by
    rw [hq, abs_of_pos hd0]
    have : (1 + 2 * κ) * σ ≤ 2 := by nlinarith
    have e : (2 : ℝ) ≤ 2 ^ (126 : ℤ) := by norm_num
    linarith
  obtain ⟨hsf, hS⟩ := Device.DivFull.apply hdiv hs FloatV.isFinite_ofRat_one_f32 hdf hDpos.ne' hq126
  rw [hq, abs_of_pos hd0] at hS
  refine ⟨hsf, ?_⟩
  -- `|1/den − σ| ≤ κ·(1 + 2κ)·σ`
  have hdiff : |1 / den.toReal - σ| ≤ κ * ((1 + 2 * κ) * σ) := by
    have e : 1 / den.toReal - σ = (u - den.toReal) * (1 / den.toReal) * σ := by
      rw [hσ]; field_simp
    rw [e, abs_mul, abs_mul, abs_of_pos hd0, abs_of_pos hσ0, abs_sub_comm]
    have h1 : |den.toReal - u| * (1 / den.toReal) ≤ κ * u * ((1 + 2 * κ) * σ) :=
      mul_le_mul hD hinv (by positivity) (by positivity)
    have h2 := mul_le_mul_of_nonneg_right h1 hσ0.le
    have e2 : κ * u * ((1 + 2 * κ) * σ) * σ = κ * ((1 + 2 * κ) * σ) * (u * σ) := by ring
    rw [e2, huσ, mul_one] at h2
    exact h2
  have h148 : (2 : ℝ) ^ (-148 : ℤ) ≤ 2 ^ (-20 : ℤ) * σ := by
    have h1 : (2 : ℝ) ^ (-128 : ℤ) ≤ σ := by
      rw [hσ, le_div_iff₀ (by linarith)]
      have := mul_le_mul_of_nonneg_left hu2 (by positivity : (0 : ℝ) ≤ 2 ^ (-128 : ℤ))
      have e : (2 : ℝ) ^ (-128 : ℤ) * 2 ^ 128 = 1 := by norm_num
      linarith
    have := mul_le_mul_of_nonneg_left h1 (by positivity : (0 : ℝ) ≤ 2 ^ (-20 : ℤ))
    have e : (2 : ℝ) ^ (-20 : ℤ) * 2 ^ (-128 : ℤ) = 2 ^ (-148 : ℤ) := by norm_num
    linarith
  have htri : |s.toReal - σ| ≤ |s.toReal - 1 / den.toReal| + |1 / den.toReal - σ| := abs_sub_le _ _ _
  have h22 : (2 : ℝ) ^ (-22 : ℤ) * (1 / den.toReal) ≤ 2 ^ (-22 : ℤ) * ((1 + 2 * κ) * σ) :=
    mul_le_mul_of_nonneg_left hinv (by positivity)
  have hcoef : (2 : ℝ) ^ (-22 : ℤ) * (1 + 2 * κ) + κ * (1 + 2 * κ) + 2 ^ (-20 : ℤ) ≤ 2 ^ (-16 : ℤ) := by
    have h1 : κ * (1 + 2 * κ) ≤ 4 / 5 * 2 ^ (-16 : ℤ) * (1 + 2 / 50000) := by
      have : κ ≤ 4 / 5 * 2 ^ (-16 : ℤ) := by rw [hκ]
      nlinarith
    have h2 : (2 : ℝ) ^ (-22 : ℤ) * (1 + 2 * κ) ≤ 2 ^ (-22 : ℤ) * (1 + 2 / 50000) :=
      mul_le_mul_of_nonneg_left (by linarith) (by positivity)
    have e : (2 : ℝ) ^ (-22 : ℤ) * (1 + 2 / 50000) + 4 / 5 * 2 ^ (-16 : ℤ) * (1 + 2 / 50000) +
        2 ^ (-20 : ℤ) ≤ 2 ^ (-16 : ℤ) := by norm_num
    generalize (2 : ℝ) ^ (-22 : ℤ) = k22 at *
    generalize (2 : ℝ) ^ (-20 : ℤ) = k20 at *
    generalize (2 : ℝ) ^ (-16 : ℤ) = k16 at *
    linarith
  have hcσ := mul_le_mul_of_nonneg_right hcoef hσ0.le
  have e : ((2 : ℝ) ^ (-22 : ℤ) * (1 + 2 * κ) + κ * (1 + 2 * κ) + 2 ^ (-20 : ℤ)) * σ =
      2 ^ (-22 : ℤ) * ((1 + 2 * κ) * σ) + κ * ((1 + 2 * κ) * σ) + 2 ^ (-20 : ℤ) * σ := by ring
  rw [e] at hcσ
  generalize (2 : ℝ) ^ (-22 : ℤ) = k22 at *
  generalize (2 : ℝ) ^ (-20 : ℤ) = k20 at *
  generalize (2 : ℝ) ^ (-148 : ℤ) = k148 at *
  generalize (2 : ℝ) ^ (-16 : ℤ) = k16 at *
  linarith

/-- **`tl.sigmoid(g)` on `float32`, `g ≤ −88.7228…`**: `tl.exp(−g)` overflows to `+∞`
(`Device.ExpF32Overflow`, from `0x42b17218 = 1453635/16384`), `1 + ∞ = ∞`, and `1 / ∞ = +0`
(`Device.DivF32InfDivisor`): `s = +0`. -/
theorem f32_under {P : Platform} (hov : Device.ExpF32Overflow P)
    (hinf : Device.DivF32InfDivisor P) {g nx ex den s : F32} (hg : g.isFinite = true)
    (hle : g.toReal ≤ -(1453635 / 16384 : ℝ))
    (hnx : FloatV.NaNEq (FloatV.neg g) nx) (hex : P.math .exp .binary32 nx ex)
    (hden : FloatV.NaNEq (FloatV.add (FloatV.ofRat 1) ex) den)
    (hs : P.div .binary32 (FloatV.ofRat 1) den s) : s = FloatV.ofPat 0 := by
  obtain ⟨hnxf, hnxv⟩ := hnx.neg_exact hg
  have hge : (1453635 / 16384 : ℚ) ≤ nx.toRat := by
    have h1 : ((1453635 / 16384 : ℚ) : ℝ) ≤ (nx.toRat : ℝ) := by
      show _ ≤ nx.toReal
      rw [hnxv]; push_cast; linarith
    exact_mod_cast h1
  have hex' : ex = FloatV.posInf := hov nx (Or.inl ⟨hnxf, hge⟩) ex hex
  subst hex'
  rw [FloatV.add_posInf_of_isFinite Format.binary32_ieee FloatV.isFinite_ofRat_one_f32] at hden
  have hden' : den = FloatV.posInf := hden.eq (FloatV.posInf_isNaN Format.binary32_ieee)
  subst hden'
  have hs' := hinf _ _ FloatV.isFinite_ofRat_one_f32
    (FloatV.posInf_isInf Format.binary32_ieee) s hs
  rw [hs', FloatV.sign_ofRat_one_f32, FloatV.posInf_sign]
  rfl

/-- **`tl.sigmoid` of a gate widened from `bfloat16`**: for `g` the exact `float32` of a finite
`bfloat16` `a`, either `a ≤ −89` and `s = +0`, or `a > −89` and `s` is finite and within
`2^-16·σ(a)` of `σ(a)` (`Sigmoid.f32_under`, `Sigmoid.f32`, `FloatV.bf16_gap`). -/
theorem f32_of_bf16 {P : Platform} (hexp : Device.ExpF32 P) (hov : Device.ExpF32Overflow P)
    (hdiv : Device.DivFull P) (hinf : Device.DivF32InfDivisor P) {a : BF16}
    {g nx ex den s : F32} (hg : g.isFinite = true) (hga : g.toReal = a.toReal)
    (hnx : FloatV.NaNEq (FloatV.neg g) nx) (hex : P.math .exp .binary32 nx ex)
    (hden : FloatV.NaNEq (FloatV.add (FloatV.ofRat 1) ex) den)
    (hs : P.div .binary32 (FloatV.ofRat 1) den s) :
    (a.toReal ≤ -89 ∧ s = FloatV.ofPat 0) ∨
      (-89 < a.toReal ∧ s.isFinite = true ∧ |s.toReal - 1 / (1 + Real.exp (-a.toReal))| ≤
        2 ^ (-16 : ℤ) * (1 / (1 + Real.exp (-a.toReal)))) := by
  by_cases hle : a.toReal ≤ -89
  · exact Or.inl ⟨hle, f32_under hov hinf hg (by rw [hga]; linarith) hnx hex hden hs⟩
  · push Not at hle
    have h := f32 hexp hdiv hg (by rw [hga]; exact FloatV.bf16_gap hle) hnx hex hden hs
    rw [hga] at h
    exact Or.inr ⟨hle, h⟩

end Sigmoid

end TVA
