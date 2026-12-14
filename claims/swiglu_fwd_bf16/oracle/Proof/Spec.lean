import Claim
import TVA.Proof

/-!
# The output's exact value and tolerance, for two `bfloat16` inputs

`Real.lean` and `Lane.lean` bound one lane in terms of `zRef a b`, `zTol` and `ZOk a b o` for the
values `a`, `b`, `o` read from memory; the generated claim's `zref`, `ztol` and `Ensures.out`
state the same at `x r c`, `y r c`, `z r c`. These are the same expressions with the values as
arguments (`Proof.lean` shows the claim's `zref` and `ztol` are these by `rfl`).
-/
namespace Claims.SwigluFwd

open TVA

/-- The exact output `a · sigmoid(a) · b = a · b / (1 + e^-a)`. -/
noncomputable def zRef (a b : ℝ) : ℝ := a * b / (1 + Real.exp (-a))

/-- The tolerance of an output whose exact value is `v`: `(2^-8 + 2^-13)·|v| + 2^-133`. -/
noncomputable def zTol (v : ℝ) : ℝ := (2 ^ (-8 : ℤ) + 2 ^ (-13 : ℤ)) * |v| + 2 ^ (-133 : ℤ)

/-- An output `o` for the inputs `a`, `b` is right: a finite `bfloat16`, zero when `a ≤ -89`
(where `tl.exp(-a)` overflows), and within `zTol` of `zRef a b` otherwise. -/
def ZOk (a b o : BF16) : Prop :=
  o.isFinite = true ∧ (a.toReal ≤ -89 → o.toReal = 0) ∧
    (-89 < a.toReal → |o.toReal - zRef a.toReal b.toReal| ≤ zTol (zRef a.toReal b.toReal))

end Claims.SwigluFwd
