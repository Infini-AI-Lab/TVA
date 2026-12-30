import Claim
import TVA.Proof

/-!
# The proof's names

Program `i` of the grid `(16, 2, 8)` has `tile = i % 16`, `group = i / 16 % 2` and
`split = i / 32` (`Launch.ctx`). It stores the rows `m < M` of its `16 × 64` tile of `p`: the
elements `(split, m, group, 64·tile + j)`. This file names the program's coordinates, its
footprints (`R`: the inputs; `W`: its tile of `p`), what it leaves (`Q`, through `LaneOut` and
`KeptLane`), the exact partial sum and its magnitude in `ℚ` (`dotSum`, `dotMag`), the tolerance
(`tolQ`), the `tl.dot` configuration (`cfg`) and the step constants of the loop (`rho`, `alpha`).
-/

namespace Claims.WoAPartial

open TVA

/-- The `tl.dot` configuration of line 62: `bfloat16` operands, a `float32` accumulator, the
default `input_precision` and `max_num_imprecise_acc`. -/
def cfg : DotCfg := { a := .bf16, b := .bf16, acc := .f32, precision := .tf32, maxImpreciseAcc := 0 }

/-- The exact partial sum of the first `n` products `va k · vb k`. -/
def dotSum (va vb : Nat → BF16) (n : Nat) : ℚ := ∑ k ∈ Finset.range n, (va k).toRat * (vb k).toRat

/-- The sum of the first `n` products' lifted magnitudes. -/
def dotMag (va vb : Nat → BF16) (n : Nat) : ℚ :=
  ∑ k ∈ Finset.range n, Device.liftMag .bf16 (va k).toRat * Device.liftMag .bf16 (vb k).toRat

/-- The claim's tolerance in `ℚ`: `(2^-13 + 2^-18)·mag + 2^-112` over the part's 512 products. -/
def tolQ (va vb : Nat → BF16) : ℚ := (1 / 2 ^ 13 + 1 / 2 ^ 18) * dotMag va vb 512 + 1 / 2 ^ 112

/-- The relative error of one trip `acc += tl.dot(x, w)` of 128 products. -/
def rho : ℚ := DotLoop.stepRel Device.relDot16 128

/-- The absolute error of one trip. -/
def alpha : ℚ := DotLoop.stepAbs Device.absDot16 128

/-- Program `i`'s tile of 64 columns: `program_id(0) = i % 16`. -/
def tOf (i : Nat) : Nat := i % 16

/-- Program `i`'s group: `program_id(1) = i / 16 % 2`. -/
def gOf (i : Nat) : Nat := i / 16 % 2

/-- Program `i`'s part of `k`: `program_id(2) = i / 32`. -/
def sOf (i : Nat) : Nat := i / 32

/-- The read footprint of every program: the tensors `x` and `w`. -/
def R (d : Inst) : Set Int := d.x.elems (xElems d) ∪ d.w.elems (wElems d)

/-- The elements of `p` that the program of part `s`, group `g` and tile `t` stores. -/
def tileElems (d : Inst) (s g t : Nat) : Set Nat :=
  {e | ∃ r j, r < d.M ∧ j < 64 ∧ e = pIdx d s r g (t * 64 + j)}

/-- The write footprint of program `i`: its tile of `p`. -/
def W (d : Inst) (i : Nat) : Set Int := d.p.elems (tileElems d (sOf i) (gOf i) (tOf i))

/-- What the loop leaves in row `r`, column `n` of part `s` and group `g`: for any finite row values
read from `init` whose lifted magnitude has room, a finite value within `tolQ` of the exact sum. -/
def KeptLane (d : Inst) (init : Mem) (s r g n : Nat) (v : F32) : Prop :=
  ∀ va vb : Nat → BF16,
    (∀ k, k < 512 → init.read .bf16 (d.x.ptr (xIdx d r g (512 * s + k) : Int)).addr = some (va k) ∧
      (va k).isFinite = true) →
    (∀ k, k < 512 → init.read .bf16 (d.w.ptr (wIdx d g n (512 * s + k) : Int)).addr = some (vb k) ∧
      (vb k).isFinite = true) →
    dotMag va vb 512 ≤ 2 ^ 120 →
    v.isFinite = true ∧ |v.toRat - dotSum va vb 512| ≤ tolQ va vb

/-- Element `(s, r, g, n)` of `p` in `mem` holds a `KeptLane` value. -/
def LaneOut (d : Inst) (init mem : Mem) (s r g n : Nat) : Prop :=
  ∃ v : F32, mem.read .f32 (d.p.ptr (pIdx d s r g n : Int)).addr = some v ∧ KeptLane d init s r g n v

/-- What program `i` leaves: `LaneOut` on each element of its tile. -/
def Q (d : Inst) (init : Mem) (i : Nat) (mem : Mem) : Prop :=
  ∀ r j, r < d.M → j < 64 → LaneOut d init mem (sOf i) r (gOf i) (tOf i * 64 + j)

end Claims.WoAPartial
