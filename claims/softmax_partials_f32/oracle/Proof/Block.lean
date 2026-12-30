import Proof.Lane

/-!
# One block: the max and the sum

The block's lanes `j < B`: the first `n` hold the block's values, the others are masked.

* `row_max_facts`: the `tl.max` of the lanes (any tree) is one of the first `n` values, and none of
  them is larger, when each is finite or `−∞` and the masked lanes are `−∞`.
* `row_max_finite`: when moreover one value is finite, the max is a finite value `≥` every finite one.
* `block_sum`: the `tl.sum` (a tree of depth at most `12`) of lanes `x_j`, each finite, at most `2`
  in magnitude and within `a_j·ρ_j + 2^-140·(1 + 2^-20)` of `a_j ≥ 0`, is finite and within
  `Σ a_j·(1.001·ρ_j + 12.001u) + 2^-127` of `Σ a_j`.
-/

namespace Claims.SoftmaxPartials

open TVA

/-- A finite `float32` is above `−∞`'s value `−2^128`. -/
lemma finite_gt_negInf {x : F32} (hx : x.isFinite = true) : -((2 : ℚ) ^ 128) < x.toRat := by
  have h := FloatV.abs_toRat_le_maxVal b32_reg hx
  have h2 := maxVal_lt_two_pow
  have := (abs_le.mp h).1
  linarith

/-- **The block's max.** -/
theorem row_max_facts {B n : Nat} (hn : 0 < n) (hnB : n ≤ B) {mv pm : Nat → F32} {mx : F32}
    (hlane : ∀ j, j < n → mv j = pm j) (hmask : ∀ j, n ≤ j → j < B → mv j = FloatV.negInf)
    (hev : ∃ t : Tree, t.Covers B ∧ t.Eval (FloatV.MaxRel true) mv mx)
    (hok : ∀ j, j < n → (pm j).isFinite = true ∨ pm j = FloatV.negInf) :
    (∃ j, j < n ∧ mx = pm j) ∧ (∀ j, j < n → FloatV.le (pm j) mx = true) := by
  obtain ⟨t, hcov, hev⟩ := hev
  have hleaf_lt : ∀ i ∈ t.leaves, i < B := by
    intro i hi
    have h : i ∈ List.range B := hcov.subset hi
    simpa using h
  have hnan : ∀ i, i < B → (mv i).isNaN = false := by
    intro i hi
    by_cases hin : i < n
    · rw [hlane i hin]
      rcases hok i hin with h | h
      · exact (FloatV.isFinite_iff.mp h).1
      · rw [h]; exact negInf_isNaN32
    · rw [hmask i (not_lt.mp hin) hi]; exact negInf_isNaN32
  obtain ⟨⟨i0, hi0, hmx⟩, hle⟩ := Tree.eval_maxRel hev (fun i hi => hnan i (hleaf_lt i hi))
  have hleB : ∀ j, j < B → FloatV.le (mv j) mx = true := by
    intro j hj
    have := hle j (hcov.symm.subset (List.mem_range.mpr hj))
    simpa using this
  have hall : ∀ j, j < n → FloatV.le (pm j) mx = true := by
    intro j hj
    rw [← hlane j hj]; exact hleB j (lt_of_lt_of_le hj hnB)
  refine ⟨?_, hall⟩
  have hi0B := hleaf_lt i0 hi0
  by_cases hi0n : i0 < n
  · exact ⟨i0, hi0n, by rw [hmx, hlane i0 hi0n]⟩
  · have hm : mx = FloatV.negInf := by rw [hmx, hmask i0 (not_lt.mp hi0n) hi0B]
    refine ⟨0, hn, ?_⟩
    rcases hok 0 hn with h | h
    · exfalso
      have h1 := hall 0 hn
      rw [hm, FloatV.le_iff (FloatV.isFinite_iff.mp h).1 negInf_isNaN32, negInf_toRat] at h1
      have := finite_gt_negInf h
      linarith
    · rw [hm, h]

/-- **The block's max is finite** when one value is: it is a finite `pm i0`, at least every finite
`pm j`. -/
theorem row_max_finite {n : Nat} {pm : Nat → F32} {mx : F32}
    (hmx : ∃ j, j < n ∧ mx = pm j) (hle : ∀ j, j < n → FloatV.le (pm j) mx = true)
    (hok : ∀ j, j < n → (pm j).isFinite = true ∨ pm j = FloatV.negInf)
    (hfin : ∃ j, j < n ∧ (pm j).isFinite = true) :
    mx.isFinite = true ∧ (∃ i0, i0 < n ∧ mx = pm i0) ∧
      ∀ j, j < n → (pm j).isFinite = true → (pm j).toReal ≤ mx.toReal := by
  obtain ⟨i0, hi0, hmx0⟩ := hmx
  obtain ⟨j1, hj1, hf1⟩ := hfin
  have hmxnan : mx.isNaN = false := by
    rw [hmx0]
    rcases hok i0 hi0 with h | h
    · exact (FloatV.isFinite_iff.mp h).1
    · rw [h]; exact negInf_isNaN32
  have hmf : mx.isFinite = true := by
    rcases hok i0 hi0 with h | h
    · rw [hmx0]; exact h
    · exfalso
      have h1 := hle j1 hj1
      rw [FloatV.le_iff (FloatV.isFinite_iff.mp hf1).1 hmxnan, hmx0, h, negInf_toRat] at h1
      have := finite_gt_negInf hf1
      linarith
  refine ⟨hmf, ⟨i0, hi0, hmx0⟩, fun j hj hjf => ?_⟩
  have h1 := hle j hj
  rw [FloatV.le_iff (FloatV.isFinite_iff.mp hjf).1 hmxnan] at h1
  rw [FloatV.toReal_eq, FloatV.toReal_eq]
  exact_mod_cast h1

/-! ## The sum -/

/-- `(1 + u)^12 ≤ 1 + 12.001·u`. -/
lemma pow12_le : ((1 : ℚ) + 2 ^ (-24 : ℤ)) ^ 12 ≤ 1 + 12.001 * 2 ^ (-24 : ℤ) := by norm_num

/-- The tree's error bound at depth `12` over at most `4095` nodes, in the reals. -/
lemma errBound_le {B : Nat} (hB : B ≤ 4096) (X : ℚ) (hX : 0 ≤ X) :
    ((Tree.errBound Format.binary32.u Format.binary32.eta 12 (B - 1) X : ℚ) : ℝ) ≤
      12.001 * uR * (X : ℝ) + 4095 * etaR * (1 + 12.001 * uR) := by
  unfold Tree.errBound
  rw [Format.binary32_u, Format.binary32_eta]
  have hp := pow12_le
  have hp1 : (1 : ℚ) ≤ (1 + 2 ^ (-24 : ℤ)) ^ 12 := one_le_pow₀ (by norm_num)
  have hBq : ((B - 1 : Nat) : ℚ) ≤ 4095 := by
    have : B - 1 ≤ 4095 := by omega
    exact_mod_cast this
  have e1 : ((1 + (2 : ℚ) ^ (-24 : ℤ)) ^ 12 - 1) * X ≤ (12.001 * 2 ^ (-24 : ℤ)) * X :=
    mul_le_mul_of_nonneg_right (by linarith) hX
  have e2 : (2 : ℚ) ^ (-150 : ℤ) * ((B - 1 : Nat) : ℚ) * (1 + 2 ^ (-24 : ℤ)) ^ 12 ≤
      2 ^ (-150 : ℤ) * 4095 * (1 + 12.001 * 2 ^ (-24 : ℤ)) := by
    have h1 : (2 : ℚ) ^ (-150 : ℤ) * ((B - 1 : Nat) : ℚ) ≤ 2 ^ (-150 : ℤ) * 4095 :=
      mul_le_mul_of_nonneg_left hBq (by positivity)
    exact mul_le_mul h1 hp (by positivity) (by positivity)
  have hq : ((1 + (2 : ℚ) ^ (-24 : ℤ)) ^ 12 - 1) * X +
      2 ^ (-150 : ℤ) * ((B - 1 : Nat) : ℚ) * (1 + 2 ^ (-24 : ℤ)) ^ 12 ≤
      12.001 * 2 ^ (-24 : ℤ) * X + 2 ^ (-150 : ℤ) * 4095 * (1 + 12.001 * 2 ^ (-24 : ℤ)) := by
    linarith
  have hr : (((1 + (2 : ℚ) ^ (-24 : ℤ)) ^ 12 - 1) * X +
      2 ^ (-150 : ℤ) * ((B - 1 : Nat) : ℚ) * (1 + 2 ^ (-24 : ℤ)) ^ 12 : ℚ) ≤
      ((12.001 * 2 ^ (-24 : ℤ) * X + 2 ^ (-150 : ℤ) * 4095 * (1 + 12.001 * 2 ^ (-24 : ℤ)) : ℚ) : ℝ) := by
    exact_mod_cast hq
  push_cast at hr ⊢
  unfold uR etaR
  linarith

set_option maxHeartbeats 4000000 in
/-- **The block's sum**: lanes close to `a_j ≥ 0`, summed along a tree of depth at most `12`. -/
theorem block_sum {P : Platform} (hsd : Device.SumDepth P) {B : Nat} (hB : B ≤ 4096)
    {xv : Nat → F32} {S : F32} {a ρ : Nat → ℝ}
    (ha : ∀ j, 0 ≤ a j) (hρ : ∀ j, 0 ≤ ρ j)
    (hlane : ∀ j, j < B → (xv j).isFinite = true ∧ |(xv j).toReal| ≤ 2 ∧
      |(xv j).toReal - a j| ≤ a j * ρ j + 2 ^ (-140 : ℤ) * (1 + 2 ^ (-20 : ℤ)))
    (hS : ∃ t : Tree, t.Covers B ∧ t.depth ≤ tl.sumBound P B ∧ t.Eval (AddRel false) xv S) :
    S.isFinite = true ∧
      |S.toReal - ∑ j ∈ Finset.range B, a j| ≤
        ∑ j ∈ Finset.range B, a j * (1.001 * ρ j + 12.001 * uR) + 2 ^ (-127 : ℤ) := by
  have hu := uR_pos
  have hη := etaR_pos
  generalize hab : (2 : ℝ) ^ (-140 : ℤ) * (1 + 2 ^ (-20 : ℤ)) = ab at hlane
  have hab0 : 0 ≤ ab := by rw [← hab]; positivity
  have hBR : (B : ℝ) ≤ 4096 := by exact_mod_cast hB
  -- the sums over the lanes
  set A := ∑ j ∈ Finset.range B, a j with hAdef
  set AR := ∑ j ∈ Finset.range B, a j * ρ j with hARdef
  have hA0 : 0 ≤ A := Finset.sum_nonneg fun j _ => ha j
  have hAR0 : 0 ≤ AR := Finset.sum_nonneg fun j _ => mul_nonneg (ha j) (hρ j)
  have hlanes : |∑ i ∈ Finset.range B, (xv i).toReal - A| ≤ AR + B * ab := by
    rw [hAdef, ← Finset.sum_sub_distrib]
    refine le_trans (Finset.abs_sum_le_sum_abs _ _) ?_
    have h1 : ∑ j ∈ Finset.range B, |(xv j).toReal - a j| ≤ ∑ j ∈ Finset.range B, (a j * ρ j + ab) :=
      Finset.sum_le_sum fun j hj => (hlane j (Finset.mem_range.mp hj)).2.2
    rw [Finset.sum_add_distrib] at h1
    simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul] at h1
    linarith
  -- the magnitudes
  set X := ∑ j ∈ Finset.range B, |(xv j).toReal| with hXdef
  have hX : X ≤ A + AR + B * ab := by
    have h1 : X ≤ ∑ j ∈ Finset.range B, (a j + (a j * ρ j + ab)) :=
      Finset.sum_le_sum fun j hj => by
        have := (hlane j (Finset.mem_range.mp hj)).2.2
        have h2 := abs_add_le (a j) ((xv j).toReal - a j)
        rw [add_sub_cancel, abs_of_nonneg (ha j)] at h2
        linarith
    rw [Finset.sum_add_distrib, Finset.sum_add_distrib] at h1
    simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul] at h1
    linarith
  have hXle : X ≤ 8192 := by
    have h1 : X ≤ ∑ j ∈ Finset.range B, (2 : ℝ) :=
      Finset.sum_le_sum fun j hj => (hlane j (Finset.mem_range.mp hj)).2.1
    simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul] at h1
    linarith
  -- the tree sum
  obtain ⟨t, hcov, hdep, hev⟩ := hS
  have hD := le_trans hdep (sumBound_le hsd hB)
  have hxfin : ∀ i, i < B → (xv i).isFinite = true := fun i hi => (hlane i hi).1
  set Xq : ℚ := ∑ i ∈ Finset.range B, |(xv i).toRat| with hXqdef
  have hXq : (Xq : ℝ) = X := by
    rw [hXqdef, hXdef]; push_cast; rfl
  have hXq0 : (0 : ℚ) ≤ Xq := Finset.sum_nonneg fun i _ => abs_nonneg _
  have hEB := errBound_le hB Xq hXq0
  rw [hXq] at hEB
  have hroom : ((List.range B).map fun i => |(xv i).toRat|).sum +
      Tree.errBound Format.binary32.u Format.binary32.eta 12 (B - 1)
        ((List.range B).map fun i => |(xv i).toRat|).sum ≤ Format.binary32.maxVal := by
    rw [list_range_sum_eq, ← hXqdef]
    have h2 : ((Xq + Tree.errBound Format.binary32.u Format.binary32.eta 12 (B - 1) Xq : ℚ) : ℝ) ≤
        ((Format.binary32.maxVal : ℚ) : ℝ) := by
      rw [Rat.cast_add, hXq]
      have hmv := b32_maxVal_ge
      have h3 : 12.001 * uR * X ≤ 12.001 * uR * 8192 := mul_le_mul_of_nonneg_left hXle (by positivity)
      have h4 : 12.001 * uR * 8192 + 4095 * etaR * (1 + 12.001 * uR) ≤ 8192 := by
        unfold uR etaR; norm_num
      have h5 : (8192 : ℝ) + 8192 ≤ 2 ^ 127 := by norm_num
      linarith
    exact_mod_cast h2
  obtain ⟨hSf, hSerr⟩ := sum_err_depth b32_reg xv hcov hD hev hxfin hroom
  refine ⟨hSf, ?_⟩
  rw [list_range_sum_eq, list_range_sum_eq, ← hXqdef] at hSerr
  have hSerrR : |S.toReal - ∑ i ∈ Finset.range B, (xv i).toReal| ≤
      12.001 * uR * X + 4095 * etaR * (1 + 12.001 * uR) := by
    have h1 : ((|S.toRat - ∑ i ∈ Finset.range B, (xv i).toRat| : ℚ) : ℝ) ≤
        ((Tree.errBound Format.binary32.u Format.binary32.eta 12 (B - 1) Xq : ℚ) : ℝ) := by
      exact_mod_cast hSerr
    have e1 : |S.toReal - ∑ i ∈ Finset.range B, (xv i).toReal| =
        ((|S.toRat - ∑ i ∈ Finset.range B, (xv i).toRat| : ℚ) : ℝ) := by
      push_cast; rfl
    rw [e1]
    linarith
  have htri : |S.toReal - A| ≤ |S.toReal - ∑ i ∈ Finset.range B, (xv i).toReal| +
      |∑ i ∈ Finset.range B, (xv i).toReal - A| := by
    have := abs_add_le (S.toReal - ∑ i ∈ Finset.range B, (xv i).toReal)
      (∑ i ∈ Finset.range B, (xv i).toReal - A)
    rwa [sub_add_sub_cancel] at this
  -- the claim's form
  have hgoal : ∑ j ∈ Finset.range B, a j * (1.001 * ρ j + 12.001 * uR) = 1.001 * AR + 12.001 * uR * A := by
    rw [hARdef, hAdef, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  rw [hgoal]
  have hK : 12.001 * uR * X ≤ 12.001 * uR * (A + AR + B * ab) :=
    mul_le_mul_of_nonneg_left hX (by positivity)
  have hBab : (B : ℝ) * ab ≤ 4096 * ab := mul_le_mul_of_nonneg_right hBR hab0
  have c1 : 12.001 * uR ≤ 0.001 := by unfold uR; norm_num
  have c2 : 4096 * ab * (1 + 12.001 * uR) + 4095 * etaR * (1 + 12.001 * uR) ≤ 2 ^ (-127 : ℤ) := by
    rw [← hab]; unfold uR etaR; norm_num
  have k1 : 12.001 * uR * AR ≤ 0.001 * AR := mul_le_mul_of_nonneg_right c1 hAR0
  have k2 : 12.001 * uR * (B * ab) ≤ 12.001 * uR * (4096 * ab) :=
    mul_le_mul_of_nonneg_left hBab (by positivity)
  have e1 : 12.001 * uR * (A + AR + B * ab) = 12.001 * uR * A + 12.001 * uR * AR + 12.001 * uR * (B * ab) := by
    ring
  have e2 : 4096 * ab * (1 + 12.001 * uR) = 4096 * ab + 12.001 * uR * (4096 * ab) := by ring
  generalize (2 : ℝ) ^ (-127 : ℤ) = w at *
  linarith

end Claims.SoftmaxPartials
