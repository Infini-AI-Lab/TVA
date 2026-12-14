import Claim
import TVA.Proof

/-!
# Helper definitions of the proof of `seeded_dropout`

The kernel's own quantities, named so that the facts of the proof can cite them: the `float32` the
model subtracts `p` from (`one32`), the `float32` it receives for `p` (`p32`), the two words of the
Philox key and the lane's 32 random bits (`key0`, `key1`, `rbits`, `rint`: the pieces of the
claim's `randF32`), the divisor `1 - p` (`divisor`), and the range of `p` the claim's guarantees
are stated under (`PRange`).
-/

namespace Claims.SeededDropout

open TVA

/-- The constant `1` of line 130 as the model builds it. -/
def one32 : F32 := FloatV.litF32 (FloatV.ofPat 0x3FF0000000000000)

/-- The `float32` the kernel receives for `p`. -/
abbrev p32 (d : Inst) : F32 := FloatV.hostF32 d.p

/-- The first word of the Philox key: `seed mod 2^32`. -/
def key0 (seed : Int) : BitVec 32 := BitVec.ofInt 32 seed

/-- The second word of the Philox key: the high 32 bits of `seed mod 2^64`. -/
def key1 (seed : Int) : BitVec 32 := BitVec.ofNat 32 ((seed % 2 ^ 64).toNat / 2 ^ 32)

/-- Element `j`'s 32 random bits. -/
def rbits (seed : Int) (j : Nat) : BitVec 32 :=
  (Philox.impl 10 (BitVec.ofNat 32 j) 0 0 0 (key0 seed) (key1 seed)).1

/-- The non-negative integer `uint_to_uniform_float` scales. -/
def rint (seed : Int) (j : Nat) : Nat :=
  let r := (rbits seed j).toNat
  if r < 2 ^ 31 then r else 2 ^ 32 - 1 - r

/-- The claim's `randF32` is `rint` rounded to `float32` times `Philox.scale32`. -/
theorem randF32_eq (seed : Int) (j : Nat) :
    randF32 seed j = FloatV.mul (FloatV.ofRat (rint seed j : ℚ)) Philox.scale32 := rfl

/-- The divisor the kernel computes: the IEEE `float32` `1 - p`. -/
def divisor (d : Inst) : F32 := FloatV.sub one32 (p32 d)

/-- The range of the kernel's `p` under which the claim's guarantees hold: finite, in `[0, 1]`. -/
structure PRange (d : Inst) : Prop where
  fin : (p32 d).isFinite = true
  ge : 0 ≤ (p32 d).toRat
  le : (p32 d).toRat ≤ 1

/-- The claim's premise on `p` gives `PRange`. -/
theorem pRange_of {d : Inst}
    (h : ((FloatV.hostF32 d.p).isFinite = true ∧ (0 : ℝ) ≤ (FloatV.hostF32 d.p).toReal) ∧
      ((FloatV.hostF32 d.p).isFinite = true ∧ (FloatV.hostF32 d.p).toReal ≤ (1 : ℝ))) :
    PRange d :=
  ⟨h.1.1, by have := h.1.2; simp only [FloatV.toReal] at this; exact_mod_cast this,
    by have := h.2.2; simp only [FloatV.toReal] at this; exact_mod_cast this⟩

end Claims.SeededDropout
