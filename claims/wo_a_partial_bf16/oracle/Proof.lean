import Claim
import TVA.Proof
import Proof.Post

/-!
# The proof of `wo_a_partial_bf16`

Program `i` of the grid `(16, 2, 8)` (`tile = i % 16`, `group = i / 16 % 2`, `split = i / 32`)
reads `x` and `w` and stores the rows `m < M` of its `16 × 64` tile of `p`, so the proof is the
independent-programs route, `correct_of_safe`:

1. `Defs`: the program's coordinates, its footprints `R` (the inputs) and `W` (its tile of `p`),
   what it leaves (`Q`), the exact partial sum and its lifted magnitude in `ℚ`, the tolerance.
2. `Lanes`: the integer arithmetic of lines 51–66, lane by lane: no `int32` value wraps on an
   enabled lane (`x_wrap` bounds `m * SX` on the rows `m < M`).
3. `Numeric`: the sums split at a trip's boundary; the loop's bound after its 4 trips,
   `DotLoop.bound (stepRel relDot16 128) (stepAbs absDot16 128) 4 mag`, is at most
   `(2^-13 + 2^-18)·mag + 2^-112` (`bound4_le`); the room each trip needs.
4. `Loop`: the invariant (`inv`) and one trip of `acc += tl.dot(x, w)` (`step_safe`), from
   `Device.DotBF16` by `DotLift.dotAdd_step` and `DotLoop.accum_step`.
5. `Body`: the whole program is `Safe` (`body_safe`): the loop, then the masked store.
6. `Post`: the launch is valid, the tiles are disjoint and none meets the inputs, and the
   programs' results give `Post` (`post_of_Q`).
-/

namespace Claims.WoAPartial

open TVA

/-- **The claim.** Each program is safe on its own tile (`body_safe`); the tiles are disjoint and
no program reads `p`; the programs' results give `Post` (`post_of_Q`). -/
theorem main : claim.Holds := by
  intro P hP d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  exact correct_of_safe (fun _ => R d) (fun i => W d i) (fun i => Q d init i) (launch_valid hd)
    (fun i => body_safe hd hpre hP i) (fun i j hij => w_disjoint hd hij)
    (fun i => rw_disjoint hd i) (fun fin hloc hfr => post_of_Q hd hpre hloc hfr)

end Claims.WoAPartial
