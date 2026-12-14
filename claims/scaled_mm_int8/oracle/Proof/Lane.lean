import Proof.Basic

/-!
# `scaled_mm_int8`: the values a lane reads, and what a program leaves in one element

`vA`, `vB`, `vSA`, `vSB`, `vBias` read the values of the inputs from the initial memory (every
element of a valid storage reads as some value). `LaneQ` is what a program must leave in `c[i, j]`
for the values `a b sa sb bias` the inputs hold: the clause of the generated `Ensures.out`, at one
element, with the stored value `c` in place of the value function `c i j`.
-/

namespace Claims.ScaledMmInt8

open TVA

/-- The value of `a[i, k]` in `init` (any value where the read fails). -/
def vA (init : Mem) (d : Inst) (i k : Nat) : I8 :=
  (init.read .i8 (d.a.ptr (aIdx d i k)).addr).getD (DType.ofBits .i8 0)

/-- The value of `b[k, j]` in `init`. -/
def vB (init : Mem) (d : Inst) (k j : Nat) : I8 :=
  (init.read .i8 (d.b.ptr (bIdx d k j)).addr).getD (DType.ofBits .i8 0)

/-- The value of `sa[i]` in `init`. -/
def vSA (init : Mem) (d : Inst) (i : Nat) : F32 :=
  (init.read .f32 (d.sa.ptr (saIdx d i)).addr).getD (DType.ofBits .f32 0)

/-- The value of `sb[j]` in `init`. -/
def vSB (init : Mem) (d : Inst) (j : Nat) : F32 :=
  (init.read .f32 (d.sb.ptr (sbIdx d j)).addr).getD (DType.ofBits .f32 0)

/-- The value of `bias[j]` in `init`. -/
def vBias (init : Mem) (d : Inst) (j : Nat) : d.od.Val :=
  (init.read d.od (d.bias.ptr (biasIdx d j)).addr).getD (DType.ofBits d.od 0)

/-- The element of `scale_a`'s storage that holds row `i`'s scale: `i` for a per-row scale, the one
value `0` otherwise. -/
def saSel (d : Inst) (i : Nat) : Nat := if d.saVec then i else 0

/-- The element of `scale_b`'s storage that holds column `j`'s scale. -/
def sbSel (d : Inst) (j : Nat) : Nat := if d.sbVec then j else 0

/-- What a program leaves in `c[i, j]`, when the inputs hold `a b sa sb bias` and the stored value
is `c`: the clause of `Ensures.out` at `(i, j)`. -/
def LaneQ (d : Inst) (a : Nat → Nat → I8) (b : Nat → Nat → I8) (sa : Nat → F32) (sb : Nat → F32)
    (bias : Nat → d.od.Val) (i j : Nat) (c : d.od.Val) : Prop :=
  ((((if d.saVec = true then (sa i).isFinite = true else (sa 0).isFinite = true) ∧
      (if d.sbVec = true then (sb j).isFinite = true else (sb 0).isFinite = true)) ∧
      ((d.hasBias = true) → (odFin (bias j) = true))) ∧ (room d a b sa sb bias i j)) →
    (∃ v : F32, (((v.isFinite = true) ∧ (v.isFinite = true ∧ R_ok d a b sa sb bias i j ∧
        tol_ok d a b sa sb bias i j ∧
        |v.toReal - (R d a b sa sb bias i j)| ≤ tol d a b sa sb bias i j)) ∧
        (c = (odCvt d.od v))) ∧
      ((R_ok d a b sa sb bias i j ∧ tol_ok d a b sa sb bias i j ∧
        (|R d a b sa sb bias i j|) + (tol d a b sa sb bias i j) ≤ outMax d) →
        ((odFin c = true) ∧ (odFin c = true ∧ R_ok d a b sa sb bias i j ∧
          outTol_ok d a b sa sb bias i j ∧
          |(odReal c) - (R d a b sa sb bias i j)| ≤ outTol d a b sa sb bias i j))))

end Claims.ScaledMmInt8
