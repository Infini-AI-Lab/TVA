import TVA.Proof

/-!
# The rational form of the tolerance

The loop's arithmetic (`Proof.Tol`) is carried out over `ℚ`, where the library's device facts live
(`Device.DotBF16Chunk`, `FloatV.toRat`). These are the quantities of the claim's `dsum`, `dotMag`,
`pathMag`, `tol` for the values `va`, `vb` of one row of `A` and one column of `B`, as rationals;
`Proof.Bridge` shows each is the claim's real number's source (`dsum d A B f e c = (dotSum va vb K : ℝ)`).
-/

namespace Claims.FusedMoe

open TVA

/-- The number of `tl.dot` steps of the loop (line 330): `cdiv(K, BLOCK_SIZE_K)`. -/
def steps (BK K : Nat) : Nat := (K + BK - 1) / BK

namespace Q

/-- The magnitude by which the tensor core aligns a `bfloat16` operand value `q`. -/
def magB (q : ℚ) : ℚ := Device.liftMag .bf16 q

/-- The sum of the products' lifted magnitudes. -/
def dotMag (va vb : Nat → BF16) (K : Nat) : ℚ :=
  ∑ k ∈ Finset.range K, magB (va k).toRat * magB (vb k).toRat

/-- The product of position `k` of the reduction (`0` past `K`). -/
def prodAt (va vb : Nat → BF16) (K k : Nat) : ℚ := if k < K then (va k).toRat * (vb k).toRat else 0

/-- The lifted product of position `k` (`0` past `K`). -/
def liftAt (va vb : Nat → BF16) (K k : Nat) : ℚ :=
  if k < K then magB (va k).toRat * magB (vb k).toRat else 0

/-- The exact sum of chunk `g` of the reduction, the 64 consecutive positions from `64·g`. -/
def chunkSum (va vb : Nat → BF16) (K g : Nat) : ℚ :=
  ∑ i ∈ Finset.range 64, prodAt va vb K (64 * g + i)

/-- The sum of the lifted products of chunk `g`. -/
def chunkLift (va vb : Nat → BF16) (K g : Nat) : ℚ :=
  ∑ i ∈ Finset.range 64, liftAt va vb K (64 * g + i)

/-- The exact partial sum of the first `g` chunks. -/
def preSum (va vb : Nat → BF16) (K g : Nat) : ℚ := ∑ h ∈ Finset.range g, chunkSum va vb K h

/-- The magnitude the chunked accumulation carries. -/
def pathMag (va vb : Nat → BF16) (BK K : Nat) : ℚ :=
  ∑ g ∈ Finset.range (steps BK K * (BK / 64)),
    max (max |preSum va vb K g| |preSum va vb K (g - g % (BK / 64))|) (chunkLift va vb K g)

/-- The tolerance of the `float32` accumulation: `2^-12·pathMag + 2^-133`. -/
def tol (BK K : Nat) (va vb : Nat → BF16) : ℚ := 2 ^ (-12 : ℤ) * pathMag va vb BK K + 2 ^ (-133 : ℤ)

/-- The exact dot product over `k < K`. -/
def dotSum (va vb : Nat → BF16) (K : Nat) : ℚ := ∑ k ∈ Finset.range K, (va k).toRat * (vb k).toRat

end Q

end Claims.FusedMoe
