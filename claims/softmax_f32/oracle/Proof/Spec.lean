import Claim
import TVA.Proof

/-!
# The row quantities, for one row of a given length

`Max.lean` and `Row.lean` reason about one row `xs 0 … xs (n-1)` of arbitrary length `n`, which the
generated claim's `row_ok d x r`, `softmax d x r j`, `softmax_max`, `gap` instantiate at the claim's
`x r` and `d.n_cols`. These are the same expressions with the row and its length as arguments;
`Proof.lean` shows the claim's definitions are these ones by `rfl`.
-/
namespace Claims.Softmax

open TVA

/-- A row `xs 0, …, xs (n-1)` whose softmax is defined: every value is finite or `-∞`, and, when the
row is not empty, one value is finite. -/
def RowOk (xs : Nat → F32) (n : Nat) : Prop :=
  (∀ k, k < n → (xs k).isFinite = true ∨ xs k = FloatV.negInf) ∧
    (0 < n → ∃ k, k < n ∧ (xs k).isFinite = true)

/-- `e^a` of an input element `a`, with `e^(-∞) = 0`. -/
noncomputable def expIn (a : F32) : ℝ := if a = FloatV.negInf then 0 else Real.exp a.toReal

/-- The softmax of the row at column `j`: `e^(xs j) / Σ_{k<n} e^(xs k)`. -/
noncomputable def softmaxRef (xs : Nat → F32) (n j : Nat) : ℝ :=
  expIn (xs j) / ∑ k ∈ Finset.range n, expIn (xs k)

/-- The row's largest exact softmax value; `0` for an empty row. -/
noncomputable def softmaxMax (xs : Nat → F32) (n : Nat) : ℝ := ⨆ k : Fin n, softmaxRef xs n k

/-- `log(softmaxMax / σ_j)`. -/
noncomputable def softmaxGap (xs : Nat → F32) (n j : Nat) : ℝ :=
  Real.log (softmaxMax xs n / softmaxRef xs n j)

/-- The tolerance of a row's common factor, `2^-17`. -/
def sumTolQ : ℚ := 2 ^ (-17 : ℤ)

/-- The relative tolerance of each output per unit of `softmaxGap + 4`, `2^-22`. -/
def elemTolQ : ℚ := 2 ^ (-22 : ℤ)

/-- The absolute floor of each output, `2^-133`. -/
def floorTolQ : ℚ := 2 ^ (-133 : ℤ)

end Claims.Softmax
