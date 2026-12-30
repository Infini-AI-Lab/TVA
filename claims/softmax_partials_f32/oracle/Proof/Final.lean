import Proof.Mode

/-!
# One block in each mode

The lanes `l < B` of a block: the first `n` hold the block's logits `xs l`, the others are masked
(`−∞`). `final_notemp` and `final_temps` take the walk's relations (the max's tree, the subtraction,
`tl.exp`, the sum's tree) and give what the claim asks of the block:

* without temperatures, `max_exact`'s statement, and the sum within
  `2^-21·Σ e^(x−m)(|m − x| + 3) + 2^-127` of `Σ e^(x−m)` over the finite lanes;
* with temperatures, a finite max within the division's error of a finite `y = x/t` and no `y` above
  it by more than that, and the sum within `2^-21·Σ e^(y−m)(|m − y| + 2|y| + 3) + 2^-127`.

`sum_assemble` is the common step: `block_sum` with `a_l = e^(D_l)` on the valid lanes and
`0` elsewhere, and each valid lane's weight bounded by the claim's.
-/

namespace Claims.SoftmaxPartials

open TVA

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
      rw [ite_eq_right_iff.mpr (fun h => absurd h.1 (by omega))]
  rw [h2, add_zero]
  refine Finset.sum_congr rfl fun i hi => ?_
  have hi' := Finset.mem_range.mp hi
  by_cases hp : p i
  · rw [if_pos ⟨hi', hp⟩, if_pos hp]
  · rw [if_neg (fun h => hp h.2), if_neg hp]

set_option maxHeartbeats 2000000 in
/-- **The block's sum**, from per-lane facts. -/
theorem sum_assemble {P : Platform} (hsd : Device.SumDepth P) {B n : Nat} (hnB : n ≤ B)
    (hB : B ≤ 4096) {ee : Nat → F32} {S : F32} (p : Nat → Prop) [DecidablePred p]
    {D δ W : Nat → ℝ} (hδ0 : ∀ l, 0 ≤ δ l) (hW0 : ∀ l, 0 ≤ W l)
    (hcoef : ∀ l, l < n → p l → 1.001 * rho (δ l) (D l) + 12.001 * uR ≤ 2 ^ (-21 : ℤ) * (|D l| + W l + 3))
    (hlv : ∀ l, l < n → p l → (ee l).isFinite = true ∧ |(ee l).toReal| ≤ 2 ∧
      |(ee l).toReal - Real.exp (D l)| ≤
        Real.exp (D l) * rho (δ l) (D l) + 2 ^ (-140 : ℤ) * (1 + 2 ^ (-20 : ℤ)))
    (hlj : ∀ l, l < B → ¬ (l < n ∧ p l) → (ee l).isFinite = true ∧
      |(ee l).toReal| ≤ 2 ^ (-140 : ℤ) * (1 + 2 ^ (-20 : ℤ)))
    (hS : ∃ t : Tree, t.Covers B ∧ t.depth ≤ tl.sumBound P B ∧ t.Eval (AddRel false) ee S) :
    S.isFinite = true ∧
      |S.toReal - ∑ l ∈ (Finset.range n).filter p, Real.exp (D l)| ≤
        2 ^ (-21 : ℤ) * ∑ l ∈ (Finset.range n).filter p, Real.exp (D l) * (|D l| + W l + 3) +
          2 ^ (-127 : ℤ) := by
  have hab2 : (2 : ℝ) ^ (-140 : ℤ) * (1 + 2 ^ (-20 : ℤ)) ≤ 2 := by norm_num
  let a : Nat → ℝ := fun l => if l < n ∧ p l then Real.exp (D l) else 0
  let ρ : Nat → ℝ := fun l => if l < n ∧ p l then rho (δ l) (D l) else 0
  have ha : ∀ l, 0 ≤ a l := fun l => by
    simp only [a]; split_ifs
    · exact (Real.exp_pos _).le
    · exact le_refl _
  have hρ : ∀ l, 0 ≤ ρ l := fun l => by
    simp only [ρ]; split_ifs
    · exact rho_nonneg (hδ0 l)
    · exact le_refl _
  have hlane : ∀ l, l < B → (ee l).isFinite = true ∧ |(ee l).toReal| ≤ 2 ∧
      |(ee l).toReal - a l| ≤ a l * ρ l + 2 ^ (-140 : ℤ) * (1 + 2 ^ (-20 : ℤ)) := by
    intro l hl
    by_cases hv : l < n ∧ p l
    · simp only [a, ρ, if_pos hv]
      exact hlv l hv.1 hv.2
    · simp only [a, ρ, if_neg hv, sub_zero, zero_mul, zero_add]
      obtain ⟨h1, h2⟩ := hlj l hl hv
      exact ⟨h1, le_trans h2 hab2, h2⟩
  obtain ⟨hSf, hSe⟩ := block_sum hsd hB ha hρ hlane hS
  refine ⟨hSf, ?_⟩
  have hA : ∑ j ∈ Finset.range B, a j = ∑ l ∈ (Finset.range n).filter p, Real.exp (D l) :=
    sum_filter_range hnB p _
  have hW : ∑ j ∈ Finset.range B, a j * (1.001 * ρ j + 12.001 * uR) ≤
      2 ^ (-21 : ℤ) * ∑ l ∈ (Finset.range n).filter p, Real.exp (D l) * (|D l| + W l + 3) := by
    rw [Finset.mul_sum, ← sum_filter_range hnB p]
    refine Finset.sum_le_sum fun l _ => ?_
    by_cases hv : l < n ∧ p l
    · simp only [a, ρ, if_pos hv]
      have := hcoef l hv.1 hv.2
      have hE := (Real.exp_pos (D l)).le
      calc Real.exp (D l) * (1.001 * rho (δ l) (D l) + 12.001 * uR)
          ≤ Real.exp (D l) * (2 ^ (-21 : ℤ) * (|D l| + W l + 3)) := mul_le_mul_of_nonneg_left this hE
        _ = 2 ^ (-21 : ℤ) * (Real.exp (D l) * (|D l| + W l + 3)) := by ring
    · simp only [a, ρ, if_neg hv, zero_mul, mul_zero, le_refl]
  rw [hA] at hSe
  exact le_trans hSe (add_le_add_left hW _)

/-- The weight of a lane without temperatures. -/
lemma coef_notemp (D : ℝ) :
    1.001 * rho (uR * |D| + etaR) D + 12.001 * uR ≤ 2 ^ (-21 : ℤ) * (|D| + 0 + 3) := by
  unfold rho uR etaR
  have hD := abs_nonneg D
  norm_num
  nlinarith

/-- The weight of a lane with temperatures. -/
lemma coef_temps (D y : ℝ) :
    1.001 * rho (3 * uR * |D| + 10.01 * uR * |y| + 2 ^ (-146 : ℤ)) D + 12.001 * uR ≤
      2 ^ (-21 : ℤ) * (|D| + 2 * |y| + 3) := by
  unfold rho uR
  have hD := abs_nonneg D
  have hy := abs_nonneg y
  norm_num
  nlinarith

set_option maxHeartbeats 4000000 in
/-- **A block without temperatures.** -/
theorem final_notemp {P : Platform} (hP : Device P) {B n : Nat} (hn : 0 < n) (hnB : n ≤ B)
    (hB : B ≤ 4096) {xs v tt ee : Nat → F32} {m S : F32}
    (hv : ∀ l, l < n → v l = xs l) (hvm : ∀ l, n ≤ l → l < B → v l = FloatV.negInf)
    (hmx : ∃ t : Tree, t.Covers B ∧ t.Eval (FloatV.MaxRel true) v m)
    (ht : ∀ l, l < B → FloatV.NaNEq (FloatV.sub (v l) m) (tt l))
    (he : ∀ l, l < B → P.math .exp .binary32 (tt l) (ee l))
    (hS : ∃ t : Tree, t.Covers B ∧ t.depth ≤ tl.sumBound P B ∧ t.Eval (AddRel false) ee S) :
    ((∀ l, l < n → (xs l).isFinite = true ∨ xs l = FloatV.negInf) →
      (∃ l, l < n ∧ FloatV.NaNEq m (xs l)) ∧ ∀ l, l < n → FloatV.le (xs l) m = true) ∧
    ((∀ l, l < n → xs l = FloatV.negInf ∨ ((xs l).isFinite = true ∧ |(xs l).toReal| ≤ 2 ^ 126)) →
      (∃ l, l < n ∧ (xs l).isFinite = true) →
      S.isFinite = true ∧ m.isFinite = true ∧
      |S.toReal - ∑ l ∈ (Finset.range n).filter (fun l => (xs l).isFinite = true),
          Real.exp ((xs l).toReal - m.toReal)| ≤
        2 ^ (-21 : ℤ) * ∑ l ∈ (Finset.range n).filter (fun l => (xs l).isFinite = true),
          Real.exp ((xs l).toReal - m.toReal) * (|(xs l).toReal - m.toReal| + 0 + 3) +
          2 ^ (-127 : ℤ)) := by
  refine ⟨fun hok => ?_, fun hok hex => ?_⟩
  · obtain ⟨⟨j, hj, hmj⟩, hle⟩ := row_max_facts hn hnB hv hvm hmx hok
    exact ⟨⟨j, hj, by rw [hmj]; exact FloatV.NaNEq.refl _⟩, hle⟩
  · have hok' : ∀ l, l < n → (xs l).isFinite = true ∨ xs l = FloatV.negInf := fun l hl =>
      (hok l hl).elim Or.inr (fun h => Or.inl h.1)
    obtain ⟨hmxe, hle⟩ := row_max_facts hn hnB hv hvm hmx hok'
    obtain ⟨hmf, ⟨i0, hi0, hmi0⟩, hle'⟩ := row_max_finite hmxe hle hok' hex
    have hm126 : |m.toReal| ≤ 2 ^ 126 := by
      rw [hmi0]
      rcases hok i0 hi0 with h | h
      · rw [hmi0, h] at hmf; rw [negInf_not_finite] at hmf; cases hmf
      · exact h.2
    have hsd := hP.sumDepth
    obtain ⟨hSf, hSe⟩ := sum_assemble hsd hnB hB (ee := ee) (S := S) (fun l => (xs l).isFinite = true)
      (D := fun l => (xs l).toReal - m.toReal) (δ := fun l => uR * |(xs l).toReal - m.toReal| + etaR)
      (W := fun _ => 0)
      (fun l => by have := uR_pos; have := etaR_pos; positivity) (fun _ => le_refl _)
      (fun l _ _ => coef_notemp _)
      (fun l hl hf => by
        have h1 := (hok l hl).resolve_left (fun h => by rw [h, negInf_not_finite] at hf; cases hf)
        have := ht l (lt_of_lt_of_le hl hnB)
        rw [hv l hl] at this
        exact lane_notemp hP.expF32 hf hmf h1.2 hm126 (hle' l hl hf) this
          (he l (lt_of_lt_of_le hl hnB)))
      (fun l hlB hnv => by
        have hvl : v l = FloatV.negInf := by
          by_cases hln : l < n
          · have hnf : ¬ (xs l).isFinite = true := fun h => hnv ⟨hln, h⟩
            rw [hv l hln]
            exact (hok l hln).resolve_right (fun h => hnf h.1)
          · exact hvm l (not_lt.mp hln) hlB
        have htt := ht l hlB
        rw [hvl, FloatV.sub_negInf_left b32_ieee hmf] at htt
        exact lane_junk hP.expF32 hP.expF32NegInf (Or.inl (htt.eq negInf_isNaN32)) (he l hlB))
      hS
    exact ⟨hSf, hmf, hSe⟩

set_option maxHeartbeats 4000000 in
/-- **A block with temperatures.** -/
theorem final_temps {P : Platform} (hP : Device P) {fusion : Bool} {B n : Nat} (hn : 0 < n)
    (hnB : n ≤ B) (hB : B ≤ 4096) {xs z0 v tt ee : Nat → F32} {T m S : F32}
    (hT : T.isFinite = true) (hTpos : 0 < T.toReal)
    (hz0 : ∀ l, l < n → z0 l = xs l) (hz0m : ∀ l, n ≤ l → l < B → z0 l = FloatV.negInf)
    (hdv : ∀ l, l < B → P.div .binary32 (z0 l) T (v l))
    (hmx : ∃ t : Tree, t.Covers B ∧ t.Eval (FloatV.MaxRel true) v m)
    (ht : ∀ l, l < B → AddRel fusion (v l) (FloatV.neg m) (tt l))
    (he : ∀ l, l < B → P.math .exp .binary32 (tt l) (ee l))
    (hS : ∃ t : Tree, t.Covers B ∧ t.depth ≤ tl.sumBound P B ∧ t.Eval (AddRel false) ee S)
    (hok : ∀ l, l < n → xs l = FloatV.negInf ∨
      ((xs l).isFinite = true ∧ |(xs l).toReal / T.toReal| ≤ 2 ^ 16))
    (hex : ∃ l, l < n ∧ (xs l).isFinite = true) :
    m.isFinite = true ∧
    (∃ l, l < n ∧ (xs l).isFinite = true ∧
      m.toReal ≤ (xs l).toReal / T.toReal +
        (2 ^ (-22 : ℤ) * |(xs l).toReal / T.toReal| + 2 ^ (-148 : ℤ))) ∧
    (∀ l, l < n → (xs l).isFinite = true →
      (xs l).toReal / T.toReal ≤ m.toReal +
        (2 ^ (-22 : ℤ) * |(xs l).toReal / T.toReal| + 2 ^ (-148 : ℤ))) ∧
    S.isFinite = true ∧
      |S.toReal - ∑ l ∈ (Finset.range n).filter (fun l => (xs l).isFinite = true),
          Real.exp ((xs l).toReal / T.toReal - m.toReal)| ≤
        2 ^ (-21 : ℤ) * ∑ l ∈ (Finset.range n).filter (fun l => (xs l).isFinite = true),
          Real.exp ((xs l).toReal / T.toReal - m.toReal) *
            (|(xs l).toReal / T.toReal - m.toReal| + 2 * |(xs l).toReal / T.toReal| + 3) +
          2 ^ (-127 : ℤ) := by
  -- the quotients
  have hvl : ∀ l, l < B → v l = FloatV.negInf ∨ (l < n ∧ (xs l).isFinite = true ∧
      (v l).isFinite = true ∧ |(v l).toReal - (xs l).toReal / T.toReal| ≤
        2 ^ (-22 : ℤ) * |(xs l).toReal / T.toReal| + 2 ^ (-148 : ℤ)) := by
    intro l hl
    by_cases hln : l < n
    · have h := hdv l hl
      rw [hz0 l hln] at h
      rcases hok l hln with hi | ⟨hf, hy⟩
      · rw [hi] at h
        exact Or.inl (div_negInf_pos hP.divF32InfDividend hT hTpos h)
      · exact Or.inr ⟨hln, hf, div_lane hP.divFull hf hT hTpos hy h⟩
    · have h := hdv l hl
      rw [hz0m l (not_lt.mp hln) hl] at h
      exact Or.inl (div_negInf_pos hP.divF32InfDividend hT hTpos h)
  -- the max
  have hvok : ∀ l, l < n → (v l).isFinite = true ∨ v l = FloatV.negInf := fun l hl =>
    (hvl l (lt_of_lt_of_le hl hnB)).elim Or.inr (fun h => Or.inl h.2.2.1)
  have hvm : ∀ l, n ≤ l → l < B → v l = FloatV.negInf := fun l h1 h2 =>
    (hvl l h2).resolve_right (fun h => by omega)
  obtain ⟨hmxe, hle⟩ := row_max_facts (pm := v) hn hnB (fun _ _ => rfl) hvm hmx hvok
  obtain ⟨j0, hj0, hxj0⟩ := hex
  have hvj0 : (v j0).isFinite = true := by
    rcases hvl j0 (lt_of_lt_of_le hj0 hnB) with h | h
    · exfalso
      rcases hok j0 hj0 with h2 | h2
      · rw [h2, negInf_not_finite] at hxj0; cases hxj0
      · have := hdv j0 (lt_of_lt_of_le hj0 hnB)
        rw [hz0 j0 hj0] at this
        have h3 := (div_lane hP.divFull h2.1 hT hTpos h2.2 this).1
        rw [h, negInf_not_finite] at h3; cases h3
    · exact h.2.2.1
  obtain ⟨hmf, ⟨i0, hi0, hmi0⟩, hle'⟩ := row_max_finite hmxe hle hvok ⟨j0, hj0, hvj0⟩
  -- the finite quotients: `x` finite exactly when `v` is
  have hfin : ∀ l, l < n → (xs l).isFinite = true → (v l).isFinite = true ∧
      |(v l).toReal - (xs l).toReal / T.toReal| ≤
        2 ^ (-22 : ℤ) * |(xs l).toReal / T.toReal| + 2 ^ (-148 : ℤ) ∧
      |(xs l).toReal / T.toReal| ≤ 2 ^ 16 := by
    intro l hl hf
    rcases hvl l (lt_of_lt_of_le hl hnB) with h | h
    · exfalso
      rcases hok l hl with h2 | h2
      · rw [h2, negInf_not_finite] at hf; cases hf
      · have := hdv l (lt_of_lt_of_le hl hnB)
        rw [hz0 l hl] at this
        have h3 := (div_lane hP.divFull h2.1 hT hTpos h2.2 this).1
        rw [h, negInf_not_finite] at h3; cases h3
    · exact ⟨h.2.2.1, h.2.2.2, ((hok l hl).resolve_left (fun h2 => by
        rw [h2, negInf_not_finite] at hf; cases hf)).2⟩
  have hxi0 : (xs i0).isFinite = true := by
    rcases hok i0 hi0 with h | h
    · exfalso
      have := hvl i0 (lt_of_lt_of_le hi0 hnB)
      rcases this with h2 | h2
      · rw [← hmi0] at h2; rw [h2, negInf_not_finite] at hmf; cases hmf
      · rw [h, negInf_not_finite] at h2; exact Bool.false_ne_true h2.2.1
    · exact h.1
  obtain ⟨-, hvi0, hyi0⟩ := hfin i0 hi0 hxi0
  have hm17 : |m.toReal| ≤ 2 ^ 17 := by
    rw [hmi0]
    have := abs_sub_abs_le_abs_sub (v i0).toReal ((xs i0).toReal / T.toReal)
    have h2 : (2 : ℝ) ^ (-22 : ℤ) * |(xs i0).toReal / T.toReal| ≤ 2 ^ (-22 : ℤ) * 2 ^ 16 :=
      mul_le_mul_of_nonneg_left hyi0 (by positivity)
    have h3 : (2 : ℝ) ^ 16 + (2 ^ (-22 : ℤ) * 2 ^ 16 + 2 ^ (-148 : ℤ)) ≤ 2 ^ 17 := by norm_num
    linarith
  refine ⟨hmf, ⟨i0, hi0, hxi0, ?_⟩, fun l hl hf => ?_, ?_⟩
  · rw [hmi0]
    have := (abs_le.mp hvi0).2
    linarith
  · obtain ⟨hvf, hvy, -⟩ := hfin l hl hf
    have h1 := hle' l hl hvf
    have := (abs_le.mp hvy).1
    linarith
  · have hsd := hP.sumDepth
    exact sum_assemble hsd hnB hB (ee := ee) (S := S) (fun l => (xs l).isFinite = true)
      (D := fun l => (xs l).toReal / T.toReal - m.toReal)
      (δ := fun l => 3 * uR * |(xs l).toReal / T.toReal - m.toReal| +
        10.01 * uR * |(xs l).toReal / T.toReal| + 2 ^ (-146 : ℤ))
      (W := fun l => 2 * |(xs l).toReal / T.toReal|)
      (fun l => by have := uR_pos; positivity) (fun l => by positivity)
      (fun l _ _ => coef_temps _ _)
      (fun l hl hf => by
        obtain ⟨hvf, hvy, hy⟩ := hfin l hl hf
        exact lane_temps hP.expF32 hvf hvy hy hmf hm17 (hle' l hl hvf)
          (ht l (lt_of_lt_of_le hl hnB)) (he l (lt_of_lt_of_le hl hnB)))
      (fun l hlB hnv => by
        have hvn : v l = FloatV.negInf := by
          rcases hvl l hlB with h | h
          · exact h
          · exact absurd ⟨h.1, h.2.1⟩ hnv
        have htt := ht l hlB
        rw [hvn] at htt
        have hm20 : |m.toRat| ≤ 2 ^ 20 := by
          have h1 : |m.toReal| ≤ 2 ^ 20 := le_trans hm17 (by norm_num)
          rw [FloatV.toReal_eq] at h1
          exact_mod_cast h1
        exact lane_junk hP.expF32 hP.expF32NegInf (addRel_negInf hmf hm20 htt) (he l hlB))
      hS

end Claims.SoftmaxPartials
