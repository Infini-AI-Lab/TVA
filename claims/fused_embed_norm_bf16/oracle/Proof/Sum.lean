import TVA.Proof

/-!
# `fused_embed_norm_bf16`: the sum of squares of one row

`tl.sum(x * x, axis=0)` (in `_rms_norm`) is a sum along a tree of fusable additions over the
`n = BLOCK` lanes of the block, of depth at most `⌈log₂ BLOCK⌉ ≤ 17` (`Device.SumDepth`).
`sumc_err_depth` bounds its error by `Tree.errBound (3u) (4η) 17 (n − 1) B`; `errBound_le17` turns
that into `52u·B + 2^-130` (`n ≤ 2^17`), and `row_sum_err` composes it with the rounding of each
lane's square: the computed sum is within `54·2^-24·A + 2^-129` of the exact `A = Σ a_j`.
-/

namespace Claims.FusedEmbedNorm

open TVA

/-- The `List.sum` of `sumc_err_depth` as a `Finset.sum` over `Finset.range`. -/
theorem list_sum_range {α : Type} [AddCommMonoid α] (f : Nat → α) (n : Nat) :
    ((List.range n).map f).sum = ∑ i ∈ Finset.range n, f i := by
  induction n with
  | zero => simp
  | succ n ih =>
      rw [List.range_succ, List.map_append, List.sum_append, ih, Finset.sum_range_succ]
      simp

/-- `(1 + 3·2^-24)^17 ≤ 1 + 52·2^-24`. -/
theorem pow17_le : (1 + 3 * (2 : ℚ) ^ (-24 : ℤ)) ^ 17 ≤ 1 + 52 * (2 : ℚ) ^ (-24 : ℤ) := by
  norm_num

/-- The tree's bound at depth `17` over at most `2^17` lanes. -/
theorem errBound_le17 {n : Nat} (hn : n ≤ 131072) {B : ℚ} (hB : 0 ≤ B) :
    Tree.errBound (3 * (2 : ℚ) ^ (-24 : ℤ)) (4 * (2 : ℚ) ^ (-150 : ℤ)) 17 (n - 1) B ≤
      52 * (2 : ℚ) ^ (-24 : ℤ) * B + (2 : ℚ) ^ (-130 : ℤ) := by
  unfold Tree.errBound
  have hp := pow17_le
  have hp1 : (1 : ℚ) ≤ (1 + 3 * (2 : ℚ) ^ (-24 : ℤ)) ^ 17 :=
    one_le_pow₀ (by norm_num)
  have hn' : ((n - 1 : Nat) : ℚ) ≤ 131072 := by
    have : n - 1 ≤ 131072 := by omega
    exact_mod_cast this
  have e1 : ((1 + 3 * (2 : ℚ) ^ (-24 : ℤ)) ^ 17 - 1) * B ≤ 52 * (2 : ℚ) ^ (-24 : ℤ) * B :=
    mul_le_mul_of_nonneg_right (by linarith) hB
  have hn0 : (0 : ℚ) ≤ ((n - 1 : Nat) : ℚ) := by positivity
  have e2 : 4 * (2 : ℚ) ^ (-150 : ℤ) * ((n - 1 : Nat) : ℚ) * (1 + 3 * (2 : ℚ) ^ (-24 : ℤ)) ^ 17 ≤
      4 * (2 : ℚ) ^ (-150 : ℤ) * 131072 * (1 + 52 * (2 : ℚ) ^ (-24 : ℤ)) := by
    apply mul_le_mul _ hp (by positivity) (by positivity)
    exact mul_le_mul_of_nonneg_left hn' (by positivity)
  have e3 : 4 * (2 : ℚ) ^ (-150 : ℤ) * 131072 * (1 + 52 * (2 : ℚ) ^ (-24 : ℤ)) ≤
      (2 : ℚ) ^ (-130 : ℤ) := by norm_num
  linarith

/-- **The row sum.** `s`, a sum along a tree of depth at most `17` over the `n ≤ 2^17` leaves
`leaf j`, each within `2^-24·a_j + 2^-150` of `a_j ≥ 0`, with `Σ a_j ≤ 2^126`, is finite and within
`54·2^-24·Σ a_j + 2^-129` of `Σ a_j`. -/
theorem row_sum_err {n : Nat} (hn : n ≤ 131072) {fusion : Bool} {a : Nat → ℝ} {leaf : Nat → F32}
    {t : Tree} {s : F32} (ha0 : ∀ j, 0 ≤ a j)
    (hleaf : ∀ j, j < n → (leaf j).isFinite = true ∧
      |(leaf j).toReal - a j| ≤ (2 : ℝ) ^ (-24 : ℤ) * a j + (2 : ℝ) ^ (-150 : ℤ))
    (hA : ∑ j ∈ Finset.range n, a j ≤ (2 : ℝ) ^ (126 : ℤ))
    (hcov : t.Covers n) (hd : t.depth ≤ 17) (hev : t.Eval (AddRel fusion) leaf s) :
    s.isFinite = true ∧
      |s.toReal - ∑ j ∈ Finset.range n, a j| ≤
        54 * (2 : ℝ) ^ (-24 : ℤ) * ∑ j ∈ Finset.range n, a j + (2 : ℝ) ^ (-129 : ℤ) := by
  have hu : Format.binary32.u ≤ 1 / 16 := by rw [Format.binary32_u]; norm_num
  set A : ℝ := ∑ j ∈ Finset.range n, a j with hAdef
  have hA0 : 0 ≤ A := Finset.sum_nonneg fun j _ => ha0 j
  set Bq : ℚ := ((List.range n).map fun i => |(leaf i).toRat|).sum with hBqdef
  set Sq : ℚ := ((List.range n).map fun i => (leaf i).toRat).sum with hSqdef
  have hBR : (Bq : ℝ) = ∑ j ∈ Finset.range n, |(leaf j).toReal| := by
    rw [hBqdef, list_sum_range]; push_cast; rfl
  have hSR : (Sq : ℝ) = ∑ j ∈ Finset.range n, (leaf j).toReal := by
    rw [hSqdef, list_sum_range]; push_cast; rfl
  have hBq0 : 0 ≤ Bq := by
    rw [hBqdef, list_sum_range]; exact Finset.sum_nonneg fun i _ => abs_nonneg _
  -- each leaf's magnitude, and the leaves' sums against `A`
  have hn' : (n : ℝ) ≤ 131072 := by exact_mod_cast hn
  have hnη : (n : ℝ) * (2 : ℝ) ^ (-150 : ℤ) ≤ (2 : ℝ) ^ (-133 : ℤ) := by
    have h := mul_le_mul_of_nonneg_right hn' (by positivity : (0 : ℝ) ≤ (2 : ℝ) ^ (-150 : ℤ))
    have e : (131072 : ℝ) * (2 : ℝ) ^ (-150 : ℤ) = (2 : ℝ) ^ (-133 : ℤ) := by norm_num
    linarith
  have hB : ∑ j ∈ Finset.range n, |(leaf j).toReal| ≤
      (1 + (2 : ℝ) ^ (-24 : ℤ)) * A + (2 : ℝ) ^ (-133 : ℤ) := by
    have h : ∀ j ∈ Finset.range n, |(leaf j).toReal| ≤
        (1 + (2 : ℝ) ^ (-24 : ℤ)) * a j + (2 : ℝ) ^ (-150 : ℤ) := by
      intro j hj
      have h1 := (hleaf j (Finset.mem_range.mp hj)).2
      have h2 : |(leaf j).toReal| ≤ |a j| + |(leaf j).toReal - a j| := by
        have := abs_add_le (a j) ((leaf j).toReal - a j)
        rwa [add_sub_cancel] at this
      rw [abs_of_nonneg (ha0 j)] at h2
      linarith
    have h2 := Finset.sum_le_sum h
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_range,
      nsmul_eq_mul] at h2
    linarith
  have hdiff : |(∑ j ∈ Finset.range n, (leaf j).toReal) - A| ≤
      (2 : ℝ) ^ (-24 : ℤ) * A + (2 : ℝ) ^ (-133 : ℤ) := by
    rw [hAdef, ← Finset.sum_sub_distrib]
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    have h := Finset.sum_le_sum fun j (hj : j ∈ Finset.range n) => (hleaf j (Finset.mem_range.mp hj)).2
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_range,
      nsmul_eq_mul] at h
    linarith
  -- room for the tree
  have hBq : (Bq : ℝ) ≤ (1 + (2 : ℝ) ^ (-24 : ℤ)) * (2 : ℝ) ^ (126 : ℤ) + (2 : ℝ) ^ (-133 : ℤ) := by
    rw [hBR]
    refine hB.trans ?_
    have := mul_le_mul_of_nonneg_left hA (by positivity : (0 : ℝ) ≤ 1 + (2 : ℝ) ^ (-24 : ℤ))
    linarith
  have hBqQ : Bq ≤ (1 + (2 : ℚ) ^ (-24 : ℤ)) * (2 : ℚ) ^ (126 : ℤ) + (2 : ℚ) ^ (-133 : ℤ) := by
    have e : (((1 + (2 : ℚ) ^ (-24 : ℤ)) * (2 : ℚ) ^ (126 : ℤ) + (2 : ℚ) ^ (-133 : ℤ) : ℚ) : ℝ) =
        (1 + (2 : ℝ) ^ (-24 : ℤ)) * (2 : ℝ) ^ (126 : ℤ) + (2 : ℝ) ^ (-133 : ℤ) := by
      push_cast; norm_num
    have h : (Bq : ℝ) ≤ (((1 + (2 : ℚ) ^ (-24 : ℤ)) * (2 : ℚ) ^ (126 : ℤ) + (2 : ℚ) ^ (-133 : ℤ) : ℚ) : ℝ) := by
      rw [e]; exact hBq
    exact_mod_cast h
  have herr := errBound_le17 hn hBq0
  have hM : Bq + Tree.errBound (3 * Format.binary32.u) (4 * Format.binary32.eta) 17 (n - 1) Bq ≤
      Format.binary32.maxVal / 2 - 2 * Format.binary32.eta := by
    rw [Format.binary32_u, Format.binary32_eta, Format.binary32_maxVal]
    have h2 : 52 * (2 : ℚ) ^ (-24 : ℤ) * Bq ≤
        52 * (2 : ℚ) ^ (-24 : ℤ) * ((1 + (2 : ℚ) ^ (-24 : ℤ)) * (2 : ℚ) ^ (126 : ℤ) + (2 : ℚ) ^ (-133 : ℤ)) :=
      mul_le_mul_of_nonneg_left hBqQ (by positivity)
    have h3 : (1 + (2 : ℚ) ^ (-24 : ℤ)) * (2 : ℚ) ^ (126 : ℤ) + (2 : ℚ) ^ (-133 : ℤ) +
        (52 * (2 : ℚ) ^ (-24 : ℤ) * ((1 + (2 : ℚ) ^ (-24 : ℤ)) * (2 : ℚ) ^ (126 : ℤ) +
          (2 : ℚ) ^ (-133 : ℤ)) + (2 : ℚ) ^ (-130 : ℤ)) ≤
        (2 ^ 24 - 1) * 2 ^ 104 / 2 - 2 * (2 : ℚ) ^ (-150 : ℤ) := by norm_num
    refine le_trans (add_le_add hBqQ (herr.trans (add_le_add h2 le_rfl))) h3
  have hfinl : ∀ i, i < n → (leaf i).isFinite = true := fun i hi => (hleaf i hi).1
  obtain ⟨hfin, hq⟩ := sumc_err_depth (f := Format.binary32) Format.binary32_regular (by decide) hu
    fusion leaf hcov hd hev hfinl hM
  rw [← hSqdef, ← hBqdef, Format.binary32_u, Format.binary32_eta] at hq
  have hq2 : |s.toRat - Sq| ≤ 52 * (2 : ℚ) ^ (-24 : ℤ) * Bq + (2 : ℚ) ^ (-130 : ℤ) := hq.trans herr
  have hqR : |s.toReal - (Sq : ℝ)| ≤ 52 * (2 : ℝ) ^ (-24 : ℤ) * (Bq : ℝ) + (2 : ℝ) ^ (-130 : ℤ) := by
    have h : ((|s.toRat - Sq| : ℚ) : ℝ) ≤
        ((52 * (2 : ℚ) ^ (-24 : ℤ) * Bq + (2 : ℚ) ^ (-130 : ℤ) : ℚ) : ℝ) := by exact_mod_cast hq2
    push_cast at h
    simpa only [FloatV.toReal_eq] using h
  rw [hSR, hBR] at hqR
  refine ⟨hfin, ?_⟩
  have htri : |s.toReal - A| ≤ |s.toReal - ∑ j ∈ Finset.range n, (leaf j).toReal| +
      |(∑ j ∈ Finset.range n, (leaf j).toReal) - A| := abs_sub_le _ _ _
  have h52 : 52 * (2 : ℝ) ^ (-24 : ℤ) * ∑ j ∈ Finset.range n, |(leaf j).toReal| ≤
      52 * (2 : ℝ) ^ (-24 : ℤ) * ((1 + (2 : ℝ) ^ (-24 : ℤ)) * A + (2 : ℝ) ^ (-133 : ℤ)) :=
    mul_le_mul_of_nonneg_left hB (by positivity)
  have hcoef : (52 * (2 : ℝ) ^ (-24 : ℤ) * (1 + (2 : ℝ) ^ (-24 : ℤ)) + (2 : ℝ) ^ (-24 : ℤ)) * A ≤
      54 * (2 : ℝ) ^ (-24 : ℤ) * A :=
    mul_le_mul_of_nonneg_right (by norm_num) hA0
  have hconst : 52 * (2 : ℝ) ^ (-24 : ℤ) * (2 : ℝ) ^ (-133 : ℤ) + (2 : ℝ) ^ (-130 : ℤ) +
      (2 : ℝ) ^ (-133 : ℤ) ≤ (2 : ℝ) ^ (-129 : ℤ) := by norm_num
  nlinarith [htri, hqR, hdiff, h52, hcoef, hconst]

end Claims.FusedEmbedNorm
