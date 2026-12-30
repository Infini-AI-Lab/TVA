import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Rat.BigOperators
import Mathlib.Basic.Real.Basic

/-!
# Sums over `List.range` as `Finset` sums

The reduction lemmas of the float kit (`sum_err_depth`, `sumc_err_depth`, …) state their bounds
with sums over a list, `((List.range n).map f).sum`; a claim states its tolerance with
`∑ i ∈ Finset.range n, f i`. `List.sum_map_range` converts one into the other, in any commutative
monoid (`ℚ`, `ℝ`, `ℕ`, `ℤ`); `Rat.cast_list_sum_map` moves a list sum of rationals into `ℝ`.
-/
namespace TVA

/-- **A sum over `List.range n` is the `Finset` sum over `Finset.range n`.** -/
theorem List.sum_map_range {M : Type*} [AddCommMonoid M] (f : ℕ → M) (n : ℕ) :
    ((List.range n).map f).sum = ∑ i ∈ Finset.range n, f i := by
  induction n with
  | zero => simp
  | succ n ih => rw [List.range_succ, List.map_append, List.sum_append, ih, Finset.sum_range_succ]; simp

/-- The real cast of a sum of rationals over a list is the sum of the casts. -/
theorem Rat.cast_list_sum_map {α : Type*} (l : List α) (f : α → ℚ) :
    (((l.map f).sum : ℚ) : ℝ) = (l.map fun i => ((f i : ℚ) : ℝ)).sum := by
  rw [_root_.Rat.cast_list_sum, List.map_map]; rfl

end TVA
