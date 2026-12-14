import Claim
import TVA.Proof

/-!
# The values the proof reads, and the claim's real-valued quantities

`px` reads `x[i0, i1, i2, i3]` from the initial memory; the proof's rational quantities (`refSumQ`,
`absSumQ`, `meanQ`, `absMeanQ`, `tolQ`: the arithmetic of `Proof/Num.lean` is over `ℚ`) are the claim's
`refsum`, `abssum`, `mean`, `absmean`, `tol` read in `ℚ`; the lemmas below identify the two. `LaneOut`
is the `out` clause of `Ensures` at one output element.
-/

namespace Claims.MeanPoolingFwd

open TVA
open scoped BigOperators

/-- `x[i0, i1, i2, i3]` as the initial memory holds it (`default` where it holds nothing: `Pre`
makes every element of the tensor present). -/
def px (d : Inst) (init : Mem) (i0 i1 i2 i3 : Nat) : BF16 :=
  (init.read .bf16 (d.x.ptr (xIdx d i0 i1 i2 i3)).addr).getD default

/-- Element `(p / T, p % T, h, j)` of `x` is element `(p·H + h)·D + j` of its storage. -/
theorem xIdx_flat (d : Inst) (p h j : Nat) :
    xIdx d (p / d.T) (p % d.T) h j = (p * d.H + h) * d.D + j := by
  have hp := Nat.div_add_mod p d.T
  unfold xIdx
  generalize p / d.T = q at *
  generalize p % d.T = r at *
  subst hp
  ring

/-- The exact sum over the positions of output row `g`, in `ℚ`. -/
def refSumQ (d : Inst) (x : Nat → Nat → Nat → Nat → BF16) (cu : Nat → d.idxD.Val)
    (ci : Nat → Nat → d.idxD.Val) (g h j : Nat) : ℚ :=
  ∑ p ∈ Finset.Ico (start d cu ci g) (stop d cu ci g), (x (p / d.T) (p % d.T) h j).toRat

/-- The sum of the magnitudes, in `ℚ`. -/
def absSumQ (d : Inst) (x : Nat → Nat → Nat → Nat → BF16) (cu : Nat → d.idxD.Val)
    (ci : Nat → Nat → d.idxD.Val) (g h j : Nat) : ℚ :=
  ∑ p ∈ Finset.Ico (start d cu ci g) (stop d cu ci g), |(x (p / d.T) (p % d.T) h j).toRat|

/-- The exact mean, in `ℚ`. -/
def meanQ (d : Inst) (x : Nat → Nat → Nat → Nat → BF16) (cu : Nat → d.idxD.Val)
    (ci : Nat → Nat → d.idxD.Val) (g h j : Nat) : ℚ :=
  refSumQ d x cu ci g h j / (len d cu ci g : ℚ)

/-- The mean magnitude, in `ℚ`. -/
def absMeanQ (d : Inst) (x : Nat → Nat → Nat → Nat → BF16) (cu : Nat → d.idxD.Val)
    (ci : Nat → Nat → d.idxD.Val) (g h j : Nat) : ℚ :=
  absSumQ d x cu ci g h j / (len d cu ci g : ℚ)

/-- The tolerance of an element with mean `μ` and mean magnitude `Ā`, chunks of `BT`. -/
def tolQ (BT : Nat) (μ Ā : ℚ) : ℚ :=
  2 ^ (-8 : ℤ) * |μ| + ((Nat.log 2 BT : ℚ) + 5) * 2 ^ (-24 : ℤ) * Ā + 2 ^ (-132 : ℤ)

section
variable {d : Inst} {x : Nat → Nat → Nat → Nat → BF16} {cu : Nat → d.idxD.Val}
  {ci : Nat → Nat → d.idxD.Val} {g h j : Nat}

theorem refsum_eq : refsum d x cu ci g h j = ((refSumQ d x cu ci g h j : ℚ) : ℝ) := by
  unfold refsum refSumQ xat
  push_cast
  rfl

theorem abssum_eq : abssum d x cu ci g h j = ((absSumQ d x cu ci g h j : ℚ) : ℝ) := by
  unfold abssum absSumQ xat
  push_cast
  rfl

theorem mean_eq : mean d x cu ci g h j = ((meanQ d x cu ci g h j : ℚ) : ℝ) := by
  unfold mean meanQ
  rw [refsum_eq]
  push_cast
  rfl

theorem absmean_eq : absmean d x cu ci g h j = ((absMeanQ d x cu ci g h j : ℚ) : ℝ) := by
  unfold absmean absMeanQ
  rw [abssum_eq]
  push_cast
  rfl

theorem tol_eq : tol d x cu ci g h j =
    ((tolQ d.BT (meanQ d x cu ci g h j) (absMeanQ d x cu ci g h j) : ℚ) : ℝ) := by
  unfold tol tolQ
  rw [mean_eq, absmean_eq]
  push_cast
  rfl

/-- The finiteness guards of `mean` and `tol` hold when every position of the row is finite. -/
theorem mean_ok_of (hf : ∀ p, start d cu ci g ≤ p → p < stop d cu ci g →
    (x (p / d.T) (p % d.T) h j).isFinite = true) : mean_ok d x cu ci g h j :=
  fun p h1 h2 => hf p h1 h2

theorem tol_ok_of (hf : ∀ p, start d cu ci g ≤ p → p < stop d cu ci g →
    (x (p / d.T) (p % d.T) h j).isFinite = true) : tol_ok d x cu ci g h j :=
  ⟨fun p h1 h2 => hf p h1 h2, fun p h1 h2 => hf p h1 h2⟩

end

/-- What one lane of the launch leaves in output element `(g, h, j)`, in the claim's own terms: the
`out` clause of `Ensures` at that element, for the value `c` stored there. -/
def LaneOut (d : Inst) (x : Nat → Nat → Nat → Nat → BF16) (cu : Nat → d.idxD.Val)
    (ci : Nat → Nat → d.idxD.Val) (g h j : Nat) (c : BF16) : Prop :=
  inrange d x cu ci g h j → (c.isFinite = true) ∧ (c.isFinite = true ∧ mean_ok d x cu ci g h j ∧
    tol_ok d x cu ci g h j ∧ |c.toReal - mean d x cu ci g h j| ≤ tol d x cu ci g h j)

end Claims.MeanPoolingFwd
