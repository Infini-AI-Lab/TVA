import Proof.NumSum

/-!
# `layer_norm_gated_fwd_bf16`: the sum of squares of one row

`tl.sum(b_xbar * b_xbar, 1)` on one row: `s1` is the computed sum of the squared `float32` values
`bxx`, `a` the row's `bfloat16` inputs (`+0` on the padded lanes). Given that each `bxx j` is within
`u·a_j² + η` of the exact `a_j²`, `s1` is finite and within `(7/8)·2^-13·A + (11/16)·2^-137` of
`A = Σ a_j²` (`Norm.sumsq_err`), over the `n = BD ≤ 512` lanes of the tree.
-/

set_option maxHeartbeats 1000000

namespace Claims.LayerNormGatedFwd

open TVA
open TVA TVA.Format

/-- The exact sum of squares `Σ_{j<n} a_j²` of `n` `bfloat16` values. -/
noncomputable def rs (a : Nat → BF16) (n : Nat) : ℝ := ∑ j ∈ Finset.range n, (a j).toReal ^ 2

/-! ## The row sum over `BD` lanes -/

/-- **The row sum** over the `n ≤ 512` lanes of the tree: `s1`, a sum of the squares `bxx` along any tree of fusable additions, is finite and within `(7/8)·2^-13·A + (11/16)·2^-137` of the exact `A = Σ a_j²`, when `A + e ≤ 2^126` for some `e ≥ 2^-125`. -/
theorem sum_err_bd {n : Nat} (hn : n ≤ 512) {e : ℝ} (fusion : Bool) {a : Nat → BF16}
    {bxx : Nat → F32} {s1 : F32}
    (hfin : ∀ j, j < n → (bxx j).isFinite = true)
    (hb : ∀ j, j < n →
      |(bxx j).toReal - (a j).toReal ^ 2|
        ≤ (2 : ℝ) ^ (-24 : ℤ) * (a j).toReal ^ 2 + (2 : ℝ) ^ (-150 : ℤ))
    (hA : rs a n + e ≤ (2 : ℝ) ^ (126 : ℤ))
    (he : (2 : ℝ) ^ (-125 : ℤ) ≤ e)
    (htree : ∃ tr : Tree, tr.Covers n ∧ tr.Eval (AddRel fusion) bxx s1) :
    s1.isFinite = true ∧
      |s1.toReal - rs a n|
        ≤ (7 / 8) * (2 : ℝ) ^ (-13 : ℤ) * rs a n + (11 / 16) * (2 : ℝ) ^ (-137 : ℤ) := by
  obtain ⟨tr, hcov, hev⟩ := htree
  have hdep : tr.depth ≤ n - 1 := by
    have h1 := Tree.depth_le_nodes tr
    have h2 := Tree.nodes_of_covers hcov
    omega
  have hA0 : 0 ≤ rs a n := Finset.sum_nonneg (fun j _ => sq_nonneg _)
  have hAle : rs a n ≤ (2 : ℝ) ^ (126 : ℤ) := by
    have : (0 : ℝ) ≤ 2 ^ (-125 : ℤ) := by positivity
    linarith
  have hn' : (n : ℝ) ≤ 512 := by exact_mod_cast hn
  obtain ⟨hsf, hserr⟩ := Norm.sumsq_err (c := 3 / 4 * (2 : ℚ) ^ (-13 : ℤ))
    (a := fun j => (a j).toReal ^ 2) (fun j _ => sq_nonneg _) (fun j hj => ⟨hfin j hj, hb j hj⟩)
    hcov hdep hev (one_add_pow_le_quarter _ (by omega))
    (by
      push_cast
      have h1 := mul_le_mul_of_nonneg_left hAle (by positivity : (0 : ℝ) ≤ 1 + 2 ^ (-24 : ℤ))
      have h2 := mul_le_mul_of_nonneg_left hn' (by positivity : (0 : ℝ) ≤ 5 * 2 ^ (-150 : ℤ))
      have h3 : (1 + 2 ^ (-24 : ℤ)) * rs a n + 5 * n * 2 ^ (-150 : ℤ) ≤
          (1 + 2 ^ (-24 : ℤ)) * 2 ^ (126 : ℤ) + 5 * 2 ^ (-150 : ℤ) * 512 := by
        simp only [rs] at h1 ⊢; nlinarith
      refine (mul_le_mul_of_nonneg_left (by simpa only [rs] using h3)
        (by positivity : (0 : ℝ) ≤ 1 + 3 / 4 * 2 ^ (-13 : ℤ))).trans ?_
      norm_num)
  refine ⟨hsf, ?_⟩
  push_cast at hserr
  have h1 : ((2 : ℝ) ^ (-24 : ℤ) + 3 / 4 * 2 ^ (-13 : ℤ) * (1 + 2 ^ (-24 : ℤ))) * rs a n ≤
      7 / 8 * 2 ^ (-13 : ℤ) * rs a n := mul_le_mul_of_nonneg_right (by norm_num) hA0
  have h2 : 5 * (n : ℝ) * (1 + 3 / 4 * 2 ^ (-13 : ℤ)) * 2 ^ (-150 : ℤ) ≤ 11 / 16 * 2 ^ (-137 : ℤ) := by
    have := mul_le_mul_of_nonneg_right hn' (by positivity : (0 : ℝ) ≤ 5 * (1 + 3 / 4 * 2 ^ (-13 : ℤ)) * 2 ^ (-150 : ℤ))
    have e : (512 : ℝ) * (5 * (1 + 3 / 4 * 2 ^ (-13 : ℤ)) * 2 ^ (-150 : ℤ)) ≤ 11 / 16 * 2 ^ (-137 : ℤ) := by
      norm_num
    nlinarith
  simp only [rs] at h1 ⊢
  linarith

end Claims.LayerNormGatedFwd
