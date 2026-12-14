import Proof.Defs

/-!
# Shared notation of the walks

The kernel's core (lines 319-488) is walked in three phases by `Proof.PhaseA`, `Proof.PhaseBLoop` and
`Proof.PhaseC`; each phase lemma is stated about the generated text (copied verbatim from
`Claim.lean` by a script), per variant. This file only holds the loop's carried state, and the two
functions that widen an `int32` tensor to the integer width in which the variant compares it.
-/

namespace Claims.SsdChunkScan.Pf

open TVA

/-- The width the no-initial-states variant compares `int32` offsets in (`int64`). -/
def widenN {n : Nat} (x : Tensor [n] I32) : Tensor [n] (IntV true 64) := x.castInt

/-- The width the initial-states variant compares `int32` offsets in (`int32`: no cast). -/
def widenI {n : Nat} (x : Tensor [n] I32) : Tensor [n] (IntV true 32) := x

/-- The loop's carried state (line 397): the accumulator and the pointer tiles of `cb`, `x`, `dt`
and `dA_cumsum`. -/
abbrev LoopSt : Type :=
  Tensor [BM, BN] F32 × Tensor [BM, BK] (Ptr .f32) × Tensor [BK, BN] (Ptr .bf16) ×
    Tensor [BK] (Ptr .f32) × Tensor [BK] (Ptr .f32)

/-- `widenN` keeps the value of every lane. -/
theorem widenN_toInt {n : Nat} (x : Tensor [n] I32) (i : Fin n) :
    ((widenN x).get1 i).toInt = (x.get1 i).toInt := by
  show ((Tensor.castInt x : Tensor [n] I64).get1 i).toInt = _
  rw [Tensor.get1_castInt]; exact IntV.toInt_cast _ (by norm_num)

/-- `widenI` keeps the value of every lane. -/
theorem widenI_toInt {n : Nat} (x : Tensor [n] I32) (i : Fin n) :
    ((widenI x).get1 i).toInt = (x.get1 i).toInt := rfl

end Claims.SsdChunkScan.Pf
