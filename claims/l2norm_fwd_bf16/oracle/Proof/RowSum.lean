import Proof.NumSum
import Proof.Defs

/-!
# `l2norm_fwd_bf16`: the sum of squares of one row

`tl.sum(x * x, 1)` on one row: `s1` is the computed sum of the squared `float32` values `bxx`, `a`
the row's `bfloat16` inputs. Given that each `bxx j` is within `u·a_j² + η` of the exact `a_j²`,
`s1` is finite and within `2^-13·A + (3/4)·2^-137` of `A = Σ a_j²` (`Norm.sumsq_err`, with the
depth bound `NumSum.one_add_pow_le_quarter`).
-/

set_option maxHeartbeats 1000000

namespace Claims.L2NormFwd

open TVA
open TVA TVA.Format

/-- **The row sum** over the padded block's width `d.BD`: `s1`, a sum of the squares `bxx` along any tree of
fusable additions, is finite and within `2^-13·A + (3/4)·2^-137` of the exact `A = Σ a_j²`. -/
theorem sum_err_bd {d : Inst} (hd : d.ok) (fusion : Bool) {a : Nat → BF16} {bxx : Nat → F32}
    {s1 : F32}
    (hfin : ∀ j, j < d.BD → (bxx j).isFinite = true)
    (hb : ∀ j, j < d.BD →
      |(bxx j).toReal - (a j).toReal ^ 2|
        ≤ (2 : ℝ) ^ (-24 : ℤ) * (a j).toReal ^ 2 + (2 : ℝ) ^ (-150 : ℤ))
    (hA : rowSum a d.BD + d.eps.toReal ≤ (2 : ℝ) ^ (126 : ℤ))
    (he : (2 : ℝ) ^ (-125 : ℤ) ≤ d.eps.toReal)
    (htree : ∃ tr : Tree, tr.Covers d.BD ∧ tr.Eval (AddRel fusion) bxx s1) :
    s1.isFinite = true ∧
      |s1.toReal - rowSum a d.BD|
        ≤ (2 : ℝ) ^ (-13 : ℤ) * rowSum a d.BD + (3 / 4) * (2 : ℝ) ^ (-137 : ℤ) := by
  obtain ⟨tr, hcov, hev⟩ := htree
  have hdep : tr.depth ≤ d.BD - 1 := by
    have := Tree.depth_le_nodes tr; have := Tree.nodes_of_covers hcov; omega
  have hAsum : ∑ j ∈ Finset.range d.BD, (a j).toReal ^ 2 = rowSum a d.BD := rfl
  have hA0 : 0 ≤ rowSum a d.BD := Finset.sum_nonneg fun j _ => sq_nonneg _
  have hAle : rowSum a d.BD ≤ 2 ^ (126 : ℤ) := by
    have : (0 : ℝ) ≤ d.eps.toReal := le_trans (by positivity) he
    linarith
  have hBD : (d.BD : ℝ) ≤ 512 := by exact_mod_cast hd.bd_le
  obtain ⟨hsf, hserr⟩ := Norm.sumsq_err (c := (3 / 4) * 2 ^ (-13 : ℤ))
    (a := fun j => (a j).toReal ^ 2) (fun j _ => sq_nonneg _) (fun j hj => ⟨hfin j hj, hb j hj⟩)
    hcov hdep hev (one_add_pow_le_quarter _ (by have := hd.bd_le; omega))
    (by
      beta_reduce; rw [hAsum]; push_cast
      have h1 : (1 + 2 ^ (-24 : ℤ)) * rowSum a d.BD + 5 * (d.BD : ℝ) * 2 ^ (-150 : ℤ) ≤
          (1 + 2 ^ (-24 : ℤ)) * 2 ^ (126 : ℤ) + 5 * 512 * 2 ^ (-150 : ℤ) := by
        have := mul_le_mul_of_nonneg_left hAle (by positivity : (0 : ℝ) ≤ 1 + 2 ^ (-24 : ℤ))
        have := mul_le_mul_of_nonneg_left hBD (by positivity : (0 : ℝ) ≤ 5 * 2 ^ (-150 : ℤ))
        nlinarith
      refine (mul_le_mul_of_nonneg_left h1 (by positivity)).trans ?_
      norm_num)
  beta_reduce at hserr
  rw [hAsum] at hserr
  push_cast at hserr
  refine ⟨hsf, hserr.trans ?_⟩
  have h1 : ((2 : ℝ) ^ (-24 : ℤ) + 3 / 4 * 2 ^ (-13 : ℤ) * (1 + 2 ^ (-24 : ℤ))) * rowSum a d.BD ≤
      2 ^ (-13 : ℤ) * rowSum a d.BD := mul_le_mul_of_nonneg_right (by norm_num) hA0
  have h2 : 5 * (d.BD : ℝ) * (1 + 3 / 4 * 2 ^ (-13 : ℤ)) * 2 ^ (-150 : ℤ) ≤ 3 / 4 * 2 ^ (-137 : ℤ) := by
    have := mul_le_mul_of_nonneg_right hBD
      (by positivity : (0 : ℝ) ≤ 5 * (1 + 3 / 4 * 2 ^ (-13 : ℤ)) * 2 ^ (-150 : ℤ))
    have e : (512 : ℝ) * (5 * (1 + 3 / 4 * 2 ^ (-13 : ℤ)) * 2 ^ (-150 : ℤ)) ≤ 3 / 4 * 2 ^ (-137 : ℤ) := by
      norm_num
    nlinarith
  linarith

end Claims.L2NormFwd
