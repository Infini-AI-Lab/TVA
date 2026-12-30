import Proof.Lane

/-!
# One row: the max and the combined sum

The row's lanes `j < B`: the first `n` hold the row's partial maxima `pm j` and sums `ps j`, the
others `−∞` and `+0`.

* `row_max_facts`: the `tl.max` of the lanes (any tree) is one of the `pm j`, and no `pm j` is
  larger, when every `pm j` is finite or `−∞`.
* `row_max_finite`: when moreover one `pm j` is finite, the max is a finite `pm i0`.
* `row_sum_facts`: the `tl.sum` (a tree of depth at most `9`) of the lanes `s · tl.exp(m − M)`
  (`+0` on masked lanes) is finite and within the claim's tolerance of
  `Σ_{finite m_j} s_j e^(m_j − M)`.
-/

namespace Claims.SoftmaxCombine

open TVA

/-- A finite `float32` is above `−∞`'s value `−2^128`. -/
lemma finite_gt_negInf {x : F32} (hx : x.isFinite = true) : -((2 : ℚ) ^ 128) < x.toRat := by
  have h := FloatV.abs_toRat_le_maxVal b32_reg hx
  have h2 := maxVal_lt_two_pow
  have := (abs_le.mp h).1
  linarith

/-- **The row's max.** -/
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

/-- **The row's max is finite** when one partial maximum is: it is a finite `pm i0`, at least every
finite `pm j`. -/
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

/-- A sum over `range B` of terms that vanish past `n` and off `p` is the sum over `p` in
`range n`. -/
lemma sum_filter_range {B n : Nat} (hnB : n ≤ B) (p : Nat → Prop) [DecidablePred p]
    (f : Nat → ℝ) :
    ∑ j ∈ Finset.range B, (if j < n ∧ p j then f j else 0) =
      ∑ j ∈ (Finset.range n).filter p, f j := by
  rw [Finset.sum_filter]
  have hsplit : ∀ g : Nat → ℝ, ∑ i ∈ Finset.range B, g i =
      ∑ i ∈ Finset.range n, g i + ∑ i ∈ Finset.Ico n B, g i := by
    intro g
    rw [Finset.range_eq_Ico, Finset.range_eq_Ico]
    exact (Finset.sum_Ico_consecutive g (Nat.zero_le n) hnB).symm
  rw [hsplit]
  have h2 : ∑ i ∈ Finset.Ico n B, (if i < n ∧ p i then f i else 0) = 0 :=
    Finset.sum_eq_zero fun i hi => by
      have := (Finset.mem_Ico.mp hi).1
      rw [if_neg (fun h => absurd h.1 (by omega))]
  rw [h2, add_zero]
  refine Finset.sum_congr rfl fun i hi => ?_
  have hi' := Finset.mem_range.mp hi
  by_cases hp : p i
  · rw [if_pos ⟨hi', hp⟩, if_pos hp]
  · rw [if_neg (fun h => hp h.2), if_neg hp]

/-- `(1 + u)^9 ≤ 1 + 9.0001·u`. -/
lemma pow9_le : ((1 : ℚ) + 2 ^ (-24 : ℤ)) ^ 9 ≤ 1 + 9.0001 * 2 ^ (-24 : ℤ) := by norm_num

/-- The tree's error bound at depth `9` over at most `511` nodes, in the reals. -/
lemma errBound_le {B : Nat} (hB : B ≤ 512) (X : ℚ) (hX : 0 ≤ X) :
    ((Tree.errBound Format.binary32.u Format.binary32.eta 9 (B - 1) X : ℚ) : ℝ) ≤
      9.0001 * uR * (X : ℝ) + 511 * etaR * (1 + 9.0001 * uR) := by
  unfold Tree.errBound
  rw [Format.binary32_u, Format.binary32_eta]
  have hp := pow9_le
  have hp1 : (1 : ℚ) ≤ (1 + 2 ^ (-24 : ℤ)) ^ 9 := one_le_pow₀ (by norm_num)
  have hBq : ((B - 1 : Nat) : ℚ) ≤ 511 := by
    have : B - 1 ≤ 511 := by omega
    exact_mod_cast this
  have e1 : ((1 + (2 : ℚ) ^ (-24 : ℤ)) ^ 9 - 1) * X ≤ (9.0001 * 2 ^ (-24 : ℤ)) * X :=
    mul_le_mul_of_nonneg_right (by linarith) hX
  have e2 : (2 : ℚ) ^ (-150 : ℤ) * ((B - 1 : Nat) : ℚ) * (1 + 2 ^ (-24 : ℤ)) ^ 9 ≤
      2 ^ (-150 : ℤ) * 511 * (1 + 9.0001 * 2 ^ (-24 : ℤ)) := by
    have h1 : (2 : ℚ) ^ (-150 : ℤ) * ((B - 1 : Nat) : ℚ) ≤ 2 ^ (-150 : ℤ) * 511 :=
      mul_le_mul_of_nonneg_left hBq (by positivity)
    exact mul_le_mul h1 hp (by positivity) (by positivity)
  have hq : ((1 + (2 : ℚ) ^ (-24 : ℤ)) ^ 9 - 1) * X +
      2 ^ (-150 : ℤ) * ((B - 1 : Nat) : ℚ) * (1 + 2 ^ (-24 : ℤ)) ^ 9 ≤
      9.0001 * 2 ^ (-24 : ℤ) * X + 2 ^ (-150 : ℤ) * 511 * (1 + 9.0001 * 2 ^ (-24 : ℤ)) := by
    linarith
  have hr : (((1 + (2 : ℚ) ^ (-24 : ℤ)) ^ 9 - 1) * X +
      2 ^ (-150 : ℤ) * ((B - 1 : Nat) : ℚ) * (1 + 2 ^ (-24 : ℤ)) ^ 9 : ℚ) ≤
      ((9.0001 * 2 ^ (-24 : ℤ) * X + 2 ^ (-150 : ℤ) * 511 * (1 + 9.0001 * 2 ^ (-24 : ℤ)) : ℚ) : ℝ) := by
    exact_mod_cast hq
  push_cast at hr ⊢
  unfold uR etaR
  linarith

set_option maxHeartbeats 4000000 in
/-- **The row's combined sum.** -/
theorem row_sum_facts {P : Platform} (hP : Device P) {B n : Nat} (hn : 0 < n) (hnB : n ≤ B)
    (hB : B ≤ 512) {pm ps xv : Nat → F32} {M S : F32}
    (hMf : M.isFinite = true) (hMeq : ∃ i0, i0 < n ∧ M = pm i0)
    (hMle : ∀ j, j < n → (pm j).isFinite = true → (pm j).toReal ≤ M.toReal)
    (hok : ∀ j, j < n → ((pm j).isFinite = true ∨ pm j = FloatV.negInf) ∧
      ((pm j).isFinite = true → |(pm j).toReal| ≤ 2 ^ 126) ∧
      (ps j).isFinite = true ∧ |(ps j).toReal| ≤ 2 ^ 64)
    (hxv : ∀ j, j < n → ∃ t e : F32, FloatV.NaNEq (FloatV.sub (pm j) M) t ∧
      P.math .exp .binary32 t e ∧ FloatV.NaNEq (FloatV.mul (ps j) e) (xv j))
    (hxm : ∀ j, n ≤ j → j < B → xv j = FloatV.ofPat 0)
    (hS : ∃ t : Tree, t.Covers B ∧ t.depth ≤ tl.sumBound P B ∧ t.Eval (AddRel false) xv S) :
    S.isFinite = true ∧
      |S.toReal - ∑ j ∈ (Finset.range n).filter (fun j => (pm j).isFinite = true),
          (ps j).toReal * Real.exp ((pm j).toReal - M.toReal)| ≤
        2 ^ (-22 : ℤ) * (∑ j ∈ (Finset.range n).filter (fun j => (pm j).isFinite = true),
          |(ps j).toReal| * Real.exp ((pm j).toReal - M.toReal) * (M.toReal - (pm j).toReal + 4)) +
        2 ^ (-139 : ℤ) * (∑ j ∈ (Finset.range n).filter (fun j => (pm j).isFinite = true),
          |(ps j).toReal|) + 2 ^ (-139 : ℤ) := by
  have hu := uR_pos
  have hη := etaR_pos
  obtain ⟨i0, hi0, hMi0⟩ := hMeq
  have hM126 : |M.toReal| ≤ 2 ^ 126 := by rw [hMi0]; exact (hok i0 hi0).2.1 (hMi0 ▸ hMf)
  -- the per-lane quantities
  let fin : Nat → Prop := fun j => j < n ∧ (pm j).isFinite = true
  let g : Nat → ℝ := fun j => M.toReal - (pm j).toReal
  let w : Nat → ℝ := fun j => |(ps j).toReal| * Real.exp ((pm j).toReal - M.toReal)
  let rr : Nat → ℝ := fun j => if fin j then (ps j).toReal * Real.exp ((pm j).toReal - M.toReal) else 0
  let bnd : Nat → ℝ := fun j =>
    (if fin j then cA * w j + cG * (w j * g j) + cS * |(ps j).toReal| else 0) + (if j < n then etaR else 0)
  have hw0 : ∀ j, 0 ≤ w j := fun j => mul_nonneg (abs_nonneg _) (Real.exp_pos _).le
  have hcA : 0 ≤ cA := by unfold cA; positivity
  have hcG : 0 ≤ cG := by unfold cG; positivity
  have hcS : 0 ≤ cS := by unfold cS; positivity
  have hg0 : ∀ j, fin j → 0 ≤ g j := fun j hj => by
    have := hMle j hj.1 hj.2
    show 0 ≤ M.toReal - (pm j).toReal
    linarith
  have hbnd0 : ∀ j, 0 ≤ bnd j := by
    intro j
    have h1 : 0 ≤ (if fin j then cA * w j + cG * (w j * g j) + cS * |(ps j).toReal| else 0) := by
      split_ifs with hj
      · have := hg0 j hj
        have := hw0 j
        positivity
      · exact le_refl _
    have h2 : 0 ≤ (if j < n then etaR else 0) := by split_ifs <;> linarith
    exact add_nonneg h1 h2
  -- each lane
  have hlane : ∀ j, j < B → (xv j).isFinite = true ∧ |(xv j).toReal - rr j| ≤ bnd j := by
    intro j hjB
    by_cases hjn : j < n
    · obtain ⟨ho1, ho2, ho3, ho4⟩ := hok j hjn
      obtain ⟨t, e, ht, he, hp⟩ := hxv j hjn
      rcases ho1 with hf | hinf
      · have hfj : fin j := ⟨hjn, hf⟩
        obtain ⟨hpf, hperr⟩ := lane_valid hP.expF32 hf hMf (ho2 hf) hM126 (hMle j hjn hf) ho3 ho4
          ht he hp
        refine ⟨hpf, ?_⟩
        simp only [rr, bnd, w, g, if_pos hfj, if_pos hjn]
        have e1 : cA * (|(ps j).toReal| * Real.exp ((pm j).toReal - M.toReal)) +
            cG * (|(ps j).toReal| * Real.exp ((pm j).toReal - M.toReal) * (M.toReal - (pm j).toReal)) +
            cS * |(ps j).toReal| =
            cA * |(ps j).toReal| * Real.exp ((pm j).toReal - M.toReal) +
            cG * |(ps j).toReal| * Real.exp ((pm j).toReal - M.toReal) * (M.toReal - (pm j).toReal) +
            cS * |(ps j).toReal| := by ring
        rw [e1]; exact hperr
      · have hnf : ¬ fin j := fun h => by
          have h2 := h.2
          rw [hinf, negInf_not_finite] at h2
          exact Bool.false_ne_true h2
        rw [hinf] at ht
        obtain ⟨hpf, hperr⟩ := lane_negInf hP.expF32NegInf hMf ho3 ht he hp
        refine ⟨hpf, ?_⟩
        simp only [rr, bnd, if_neg hnf, if_pos hjn, sub_zero, zero_add]
        exact hperr
    · have hnf : ¬ fin j := fun h => hjn h.1
      rw [hxm j (not_lt.mp hjn) hjB]
      refine ⟨FloatV.isFinite_ofPat_zero b32_reg, ?_⟩
      simp only [rr, bnd, if_neg hnf, if_neg hjn, FloatV.toReal_ofPat_zero, sub_zero, abs_zero,
        add_zero, le_refl]
  -- the sums over the lanes
  set W := ∑ j ∈ Finset.range B, (if fin j then w j else 0) with hWdef
  set WG := ∑ j ∈ Finset.range B, (if fin j then w j * g j else 0) with hWGdef
  set SA := ∑ j ∈ Finset.range B, (if fin j then |(ps j).toReal| else 0) with hSAdef
  have hW0 : 0 ≤ W := Finset.sum_nonneg fun j _ => by split_ifs <;> simp [hw0 j]
  have hWG0 : 0 ≤ WG := Finset.sum_nonneg fun j _ => by
    split_ifs with hj
    · exact mul_nonneg (hw0 j) (hg0 j hj)
    · exact le_refl _
  have hSA0 : 0 ≤ SA := Finset.sum_nonneg fun j _ => by split_ifs <;> simp
  have hcnt : ∑ j ∈ Finset.range B, (if j < n then etaR else 0) ≤ 512 * etaR := by
    have h1 : ∑ j ∈ Finset.range B, (if j < n then etaR else 0) ≤ ∑ j ∈ Finset.range B, etaR :=
      Finset.sum_le_sum fun j _ => by split_ifs <;> linarith
    simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul] at h1
    have h2 : (B : ℝ) ≤ 512 := by exact_mod_cast hB
    nlinarith
  have hsumbnd : ∑ j ∈ Finset.range B, bnd j ≤ cA * W + cG * WG + cS * SA + 512 * etaR := by
    have e1 : ∑ j ∈ Finset.range B, bnd j =
        cA * W + cG * WG + cS * SA + ∑ j ∈ Finset.range B, (if j < n then etaR else 0) := by
      simp only [bnd, Finset.sum_add_distrib, hWdef, hWGdef, hSAdef, Finset.mul_sum]
      congr 1
      rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      split_ifs <;> ring
    rw [e1]; linarith
  have hrr_abs : ∀ j, |rr j| = if fin j then w j else 0 := by
    intro j
    simp only [rr, w]
    split_ifs
    · rw [abs_mul, abs_of_pos (Real.exp_pos _)]
    · simp
  -- the magnitudes: `Σ|x| ≤ W + Σ bnd`
  set X := ∑ j ∈ Finset.range B, |(xv j).toReal| with hXdef
  have hX : X ≤ W + (cA * W + cG * WG + cS * SA + 512 * etaR) := by
    have h1 : X ≤ ∑ j ∈ Finset.range B, (|rr j| + bnd j) :=
      Finset.sum_le_sum fun j hj => by
        have := (hlane j (Finset.mem_range.mp hj)).2
        have h2 := abs_add_le (rr j) ((xv j).toReal - rr j)
        rw [add_sub_cancel] at h2
        linarith
    rw [Finset.sum_add_distrib] at h1
    have h3 : ∑ j ∈ Finset.range B, |rr j| = W := by
      rw [hWdef]; exact Finset.sum_congr rfl fun j _ => hrr_abs j
    linarith
  -- room: every quantity is small
  have hgw : ∀ j, fin j → w j * g j ≤ |(ps j).toReal| := by
    intro j hj
    have h1 := mul_exp_neg_le_one (g j)
    have e1 : w j * g j = |(ps j).toReal| * (g j * Real.exp (-(g j))) := by
      simp only [w, g]; ring_nf
    rw [e1]
    exact le_trans (mul_le_mul_of_nonneg_left h1 (abs_nonneg _)) (by simp)
  have hwle : ∀ j, fin j → w j ≤ |(ps j).toReal| := by
    intro j hj
    have h1 : Real.exp ((pm j).toReal - M.toReal) ≤ 1 := by
      rw [Real.exp_le_one_iff]; have := hg0 j hj; simp only [g] at this; linarith
    exact le_trans (mul_le_mul_of_nonneg_left h1 (abs_nonneg _)) (by simp)
  have hSAle : SA ≤ 2 ^ 73 := by
    have h1 : SA ≤ ∑ j ∈ Finset.range B, (2 : ℝ) ^ 64 :=
      Finset.sum_le_sum fun j _ => by
        split_ifs with hj
        · exact (hok j hj.1).2.2.2
        · positivity
    simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul] at h1
    have h2 : (B : ℝ) ≤ 512 := by exact_mod_cast hB
    have h3 : (B : ℝ) * 2 ^ 64 ≤ 512 * 2 ^ 64 := mul_le_mul_of_nonneg_right h2 (by positivity)
    have h4 : (512 : ℝ) * 2 ^ 64 = 2 ^ 73 := by norm_num
    linarith
  have hWle : W ≤ SA := Finset.sum_le_sum fun j _ => by
    split_ifs with hj
    · exact hwle j hj
    · exact le_refl _
  have hWGle : WG ≤ SA := Finset.sum_le_sum fun j _ => by
    split_ifs with hj
    · exact hgw j hj
    · exact le_refl _
  have hcAv : cA ≤ 1 := by unfold cA; norm_num
  have hcGv : cG ≤ 1 := by unfold cG; norm_num
  have hcSv : cS ≤ 1 := by unfold cS; norm_num
  have hηv : etaR ≤ 1 := by unfold etaR; norm_num
  have hXle : X ≤ 2 ^ 76 := by
    have h1 : cA * W ≤ W := by nlinarith
    have h2 : cG * WG ≤ WG := by nlinarith
    have h3 : cS * SA ≤ SA := by nlinarith
    have h4 : (2 : ℝ) ^ 73 * 4 + 512 ≤ 2 ^ 76 := by norm_num
    linarith
  -- the tree sum
  obtain ⟨t, hcov, hdep, hev⟩ := hS
  have hD := le_trans hdep (sumBound_le hP.sumDepth hB)
  have hxfin : ∀ i, i < B → (xv i).isFinite = true := fun i hi => (hlane i hi).1
  set Xq : ℚ := ∑ i ∈ Finset.range B, |(xv i).toRat| with hXqdef
  have hXq : (Xq : ℝ) = X := by
    rw [hXqdef, hXdef]; push_cast; rfl
  have hXq0 : (0 : ℚ) ≤ Xq := Finset.sum_nonneg fun i _ => abs_nonneg _
  have hEB := errBound_le hB Xq hXq0
  rw [hXq] at hEB
  have hroom : ((List.range B).map fun i => |(xv i).toRat|).sum +
      Tree.errBound Format.binary32.u Format.binary32.eta 9 (B - 1)
        ((List.range B).map fun i => |(xv i).toRat|).sum ≤ Format.binary32.maxVal := by
    rw [list_range_sum_eq, ← hXqdef]
    have h2 : ((Xq + Tree.errBound Format.binary32.u Format.binary32.eta 9 (B - 1) Xq : ℚ) : ℝ) ≤
        ((Format.binary32.maxVal : ℚ) : ℝ) := by
      rw [Rat.cast_add, hXq]
      have hmv := b32_maxVal_ge
      have h3 : 9.0001 * uR * X ≤ 9.0001 * uR * 2 ^ 76 := mul_le_mul_of_nonneg_left hXle (by positivity)
      have h4 : 9.0001 * uR * 2 ^ 76 + 511 * etaR * (1 + 9.0001 * uR) ≤ 2 ^ 76 := by
        unfold uR etaR; norm_num
      have h5 : (2 : ℝ) ^ 76 + 2 ^ 76 ≤ 2 ^ 127 := by norm_num
      linarith
    exact_mod_cast h2
  obtain ⟨hSf, hSerr⟩ := sum_err_depth b32_reg xv hcov hD hev hxfin hroom
  refine ⟨hSf, ?_⟩
  rw [list_range_sum_eq, list_range_sum_eq, ← hXqdef] at hSerr
  have hSerrR : |S.toReal - ∑ i ∈ Finset.range B, (xv i).toReal| ≤
      9.0001 * uR * X + 511 * etaR * (1 + 9.0001 * uR) := by
    have h1 : ((|S.toRat - ∑ i ∈ Finset.range B, (xv i).toRat| : ℚ) : ℝ) ≤
        ((Tree.errBound Format.binary32.u Format.binary32.eta 9 (B - 1) Xq : ℚ) : ℝ) := by
      exact_mod_cast hSerr
    have e1 : |S.toReal - ∑ i ∈ Finset.range B, (xv i).toReal| =
        ((|S.toRat - ∑ i ∈ Finset.range B, (xv i).toRat| : ℚ) : ℝ) := by
      push_cast; rfl
    rw [e1]
    linarith
  -- the reference
  have hRef : ∑ j ∈ (Finset.range n).filter (fun j => (pm j).isFinite = true),
      (ps j).toReal * Real.exp ((pm j).toReal - M.toReal) = ∑ j ∈ Finset.range B, rr j := by
    rw [← sum_filter_range hnB]
  have hWt : ∑ j ∈ (Finset.range n).filter (fun j => (pm j).isFinite = true),
      |(ps j).toReal| * Real.exp ((pm j).toReal - M.toReal) * (M.toReal - (pm j).toReal + 4) =
      WG + 4 * W := by
    rw [← sum_filter_range hnB, hWGdef, hWdef, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [fin, w, g]
    split_ifs <;> ring
  have hSa : ∑ j ∈ (Finset.range n).filter (fun j => (pm j).isFinite = true), |(ps j).toReal| = SA := by
    rw [← sum_filter_range hnB]
  rw [hRef, hWt, hSa]
  -- assemble
  have hlanes : |∑ i ∈ Finset.range B, (xv i).toReal - ∑ j ∈ Finset.range B, rr j| ≤
      cA * W + cG * WG + cS * SA + 512 * etaR := by
    rw [← Finset.sum_sub_distrib]
    refine le_trans (Finset.abs_sum_le_sum_abs _ _) (le_trans ?_ hsumbnd)
    exact Finset.sum_le_sum fun j hj => (hlane j (Finset.mem_range.mp hj)).2
  have htri : |S.toReal - ∑ j ∈ Finset.range B, rr j| ≤
      |S.toReal - ∑ i ∈ Finset.range B, (xv i).toReal| +
      |∑ i ∈ Finset.range B, (xv i).toReal - ∑ j ∈ Finset.range B, rr j| := by
    have := abs_add_le (S.toReal - ∑ i ∈ Finset.range B, (xv i).toReal)
      (∑ i ∈ Finset.range B, (xv i).toReal - ∑ j ∈ Finset.range B, rr j)
    rwa [sub_add_sub_cancel] at this
  have hK : 9.0001 * uR * X ≤ 9.0001 * uR * (W + (cA * W + cG * WG + cS * SA + 512 * etaR)) :=
    mul_le_mul_of_nonneg_left hX (by positivity)
  -- the constants
  have c1 : cA + 9.0001 * uR * (1 + cA) ≤ 4 * 2 ^ (-22 : ℤ) := by unfold cA uR; norm_num
  have c2 : cG * (1 + 9.0001 * uR) ≤ 2 ^ (-22 : ℤ) := by unfold cG uR; norm_num
  have c3 : cS * (1 + 9.0001 * uR) ≤ 2 ^ (-139 : ℤ) := by unfold cS uR; norm_num
  have c4 : 512 * etaR * (1 + 9.0001 * uR) + 511 * etaR * (1 + 9.0001 * uR) ≤ 2 ^ (-139 : ℤ) := by
    unfold etaR uR; norm_num
  have k1 := mul_le_mul_of_nonneg_right c1 hW0
  have k2 := mul_le_mul_of_nonneg_right c2 hWG0
  have k3 := mul_le_mul_of_nonneg_right c3 hSA0
  have e1 : 9.0001 * uR * (W + (cA * W + cG * WG + cS * SA + 512 * etaR)) + 511 * etaR * (1 + 9.0001 * uR) +
      (cA * W + cG * WG + cS * SA + 512 * etaR) =
      (cA + 9.0001 * uR * (1 + cA)) * W + cG * (1 + 9.0001 * uR) * WG + cS * (1 + 9.0001 * uR) * SA +
      (512 * etaR * (1 + 9.0001 * uR) + 511 * etaR * (1 + 9.0001 * uR)) := by ring
  have e2 : (2 : ℝ) ^ (-22 : ℤ) * (WG + 4 * W) = 4 * 2 ^ (-22 : ℤ) * W + 2 ^ (-22 : ℤ) * WG := by ring
  rw [e2]
  generalize (2 : ℝ) ^ (-22 : ℤ) = w1 at *
  generalize (2 : ℝ) ^ (-139 : ℤ) = w2 at *
  linarith

end Claims.SoftmaxCombine
