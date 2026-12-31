import Claim
import TVA.Proof
import Proof.Facts

/-!
# `l2norm_bwd_bf16`: the row sum `tl.sum(b_dy * b_y, 1)`

One row: the `BD ≤ 512` lanes `x k` (`dy`) and `y k` (`y`), their IEEE products `p k`, summed along
a tree of fusable additions of depth at most `9` (`tl.sumBound` with `Device.SumDepth`). The lanes
from `D` on are zeros. With `g`, `a` the row's real values, `S = Σ_{k<D} g_k·a_k` and
`A = Σ_{k<D} |g_k·a_k| ≤ 2^124`, the sum is finite and within `29·2^-24·A + 2600·2^-150` of `S`
(`rowsum_err`, from `Dot.sum_mul_err`).
-/

namespace Claims.L2NormBwd

open TVA

/-- `(1 + 3u)^9 ≤ 1 + 27.01·u` for `u = 2^-24`. -/
theorem pow9_le : (1 + 3 * (2 : ℚ) ^ (-24 : ℤ)) ^ 9 ≤ 1 + 2701 / 100 * (2 : ℚ) ^ (-24 : ℤ) := by
  norm_num [zpow_neg]

/-- **The row sum.** The IEEE products `p k` of the lanes `x k`, `y k` (`k < BD ≤ 512`), summed
along a tree of fusable additions of depth at most `Dp ≤ 9`, with the lanes from `D` on zero and
`A = Σ_{k<D} |g_k·a_k| ≤ 2^124`, give a finite `s` within `29·2^-24·A + 2600·2^-150` of
`S = Σ_{k<D} g_k·a_k`. -/
theorem rowsum_err {fusion : Bool} {D BD Dp : Nat} (hDB : D ≤ BD) (hBD : BD ≤ 512) (hDp : Dp ≤ 9)
    (x y p : Nat → F32) {t : Tree} {s : F32} (a g : Nat → ℝ)
    (hp : ∀ k, k < BD → tl.MulRel .f32 (x k) (y k) (p k))
    (hcov : t.Covers BD) (hd : t.depth ≤ Dp) (ht : t.Eval (AddRel fusion) p s)
    (hx : ∀ k, k < BD → (x k).isFinite = true) (hy : ∀ k, k < BD → (y k).isFinite = true)
    (hxg : ∀ k, k < D → (x k).toReal = g k) (hya : ∀ k, k < D → (y k).toReal = a k)
    (hz : ∀ k, D ≤ k → k < BD → (x k).toReal = 0)
    (hA : rowAbs a g D ≤ 2 ^ 124) :
    s.isFinite = true ∧
      |s.toReal - rowDot a g D| ≤ 29 / 2 ^ 24 * rowAbs a g D + 2600 / 2 ^ 150 := by
  have hA0 : 0 ≤ rowAbs a g D := Finset.sum_nonneg fun _ _ => abs_nonneg _
  have hBDr : (BD : ℝ) ≤ 512 := by exact_mod_cast hBD
  obtain ⟨hfin, herr⟩ := Dot.sum_mul_err (Dp := 9) x y p g a hDB hp hcov (hd.trans hDp) ht hx hy
    hxg hya (fun k h1 h2 => Or.inl (hz k h1 h2)) (c := 2701 / 100 * 2 ^ (-24 : ℤ)) (by
      have := pow9_le; push_cast at this ⊢; linarith) (by
      push_cast
      have hb : ((1 : ℝ) + 2701 / 100 * 2 ^ (-24 : ℤ)) * ((1 + 2 ^ (-24 : ℤ)) * 2 ^ 124 +
          5 * 512 * 2 ^ (-150 : ℤ)) ≤ 2 ^ (127 : ℤ) - 2 ^ (104 : ℤ) := by norm_num
      have h1 : (1 + 2 ^ (-24 : ℤ)) * rowAbs a g D + 5 * BD * 2 ^ (-150 : ℤ) ≤
          (1 + 2 ^ (-24 : ℤ)) * 2 ^ 124 + 5 * 512 * 2 ^ (-150 : ℤ) := by
        have := mul_le_mul_of_nonneg_left hA (by positivity : (0 : ℝ) ≤ 1 + 2 ^ (-24 : ℤ))
        have := mul_le_mul_of_nonneg_right hBDr (by positivity : (0 : ℝ) ≤ 5 * 2 ^ (-150 : ℤ))
        linarith
      have := mul_le_mul_of_nonneg_left h1 (by positivity : (0 : ℝ) ≤ 1 + 2701 / 100 * 2 ^ (-24 : ℤ))
      unfold rowAbs at this
      linarith)
  refine ⟨hfin, ?_⟩
  unfold rowDot
  push_cast at herr
  have hc1 : (2 : ℝ) ^ (-24 : ℤ) + 2701 / 100 * 2 ^ (-24 : ℤ) * (1 + 2 ^ (-24 : ℤ)) ≤ 29 / 2 ^ 24 := by
    norm_num
  have hc2 : 5 * (1 + 2701 / 100 * (2 : ℝ) ^ (-24 : ℤ)) * 2 ^ (-150 : ℤ) * 512 ≤ 2600 / 2 ^ 150 := by
    norm_num
  have h1 := mul_le_mul_of_nonneg_right hc1 hA0
  have h2 : 5 * BD * (1 + 2701 / 100 * (2 : ℝ) ^ (-24 : ℤ)) * 2 ^ (-150 : ℤ) ≤
      5 * (1 + 2701 / 100 * (2 : ℝ) ^ (-24 : ℤ)) * 2 ^ (-150 : ℤ) * 512 := by
    have := mul_le_mul_of_nonneg_left hBDr
      (by positivity : (0 : ℝ) ≤ 5 * (1 + 2701 / 100 * (2 : ℝ) ^ (-24 : ℤ)) * 2 ^ (-150 : ℤ))
    linarith
  unfold rowAbs at h1 ⊢
  linarith

end Claims.L2NormBwd
