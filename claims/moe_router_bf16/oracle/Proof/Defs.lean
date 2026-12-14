import Claim

/-!
# The proof's helper definitions

Numbers only (no statement of the claim): `c32 p` is the `float32` constant Triton builds for the
Python number whose `float64` pattern is `p` (`FloatV.litF32`, `TVA.Triton.Promote`); `u32` and
`eta32` are `binary32`'s rounding unit and smallest-subnormal error; `wRel0`, `wRel1`, `wFloor`
the weights' tolerances as the generated `Ensures` writes them. `tolL_eq` rewrites the generated
`tolL` with these names.
-/

namespace Claims.MoeRouter

open TVA

def c32 (p : Nat) : F32 := FloatV.litF32 (FloatV.ofPat p)

/-- One rounding of `float32`: `u = 2^-24`. -/
noncomputable def u32 : ℝ := 2 ^ (-24 : ℤ)
/-- `η = 2^-150`. -/
noncomputable def eta32 : ℝ := 2 ^ (-150 : ℤ)
noncomputable def wRel0 : ℝ := 2 ^ (-14 : ℤ)
noncomputable def wRel1 : ℝ := 2 ^ (-14 : ℤ)
noncomputable def wFloor : ℝ := 2 ^ (-130 : ℤ)

/-- The generated `tolL`, with `u32` and `eta32`. -/
theorem tolL_eq (d : Inst) (S : ℝ) :
    tolL d S =
      ((1 + 3 * u32) ^ Nat.clog 2 d.BLOCK - 1) * ((1 + u32) * S + d.hidden * eta32) +
        4 * eta32 * (d.BLOCK - 1 : ℕ) * (1 + 3 * u32) ^ Nat.clog 2 d.BLOCK +
        u32 * S + d.hidden * eta32 := by
  have h : Int.toNat ((d.BLOCK : ℤ) - 1) = d.BLOCK - 1 := by omega
  unfold tolL u32 eta32
  rw [h]

end Claims.MoeRouter
