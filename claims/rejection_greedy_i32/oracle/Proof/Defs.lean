import Claim
import TVA.Proof

/-!
# `rejection_greedy_i32`: the proof's own vocabulary

What the proof says about one request, in terms of what the initial memory holds (`rd32`, `startOf`,
`nOf`, `matchLen`) and the row `expect` that a greedy or non-greedy request leaves. These are the
proof's invariant (the walk of the program is stated with them); the claim's `Post` is derived from
them in `Proof.lean`.
-/

namespace Claims.RejectionGreedy

open TVA

/-- The `int32` value memory `m` holds at element `i` of `b`, as an `Int` (`0` when absent). -/
def rd32 (b : Buf .i32) (m : Mem) (i : Int) : Int :=
  match m.read .i32 (b.ptr i).addr with | some v => v.toInt | none => 0

/-- The `int32` truncation of the `int64` value memory `m` holds at element `i` of `b`. -/
def rdt64 (b : Buf .i64) (m : Mem) (i : Int) : Int :=
  match m.read .i64 (b.ptr i).addr with
  | some v => Int.bmod v.toInt (2 ^ 32) | none => 0

/-- Whether request `r` is greedy: always without a mask, else the mask byte (`true` if absent). -/
def greedyAt (d : Inst) (m : Mem) (r : Nat) : Bool :=
  if d.use_mask then
    match m.read .i1 (d.greedy.ptr r).addr with | some v => v | none => true
  else true

/-- Request `r`'s first packed position: `0` for the first request, else `cu[r-1]`. -/
def startOf (d : Inst) (m : Mem) (r : Nat) : Int :=
  if r = 0 then 0 else rd32 d.cu m ((r - 1 : Nat) : Int)

/-- Request `r`'s number of draft tokens: `cu[r] - start`. -/
def nOf (d : Inst) (m : Mem) (r : Nat) : Int := rd32 d.cu m ((r : Int)) - startOf d m r

/-- The first position `p ≥ p₀` of request `r`'s drafts whose draft differs from the target's
truncated argmax, walking at most `fuel` positions; the walk stops at `n_r`. -/
def firstDiff (d : Inst) (m : Mem) (r : Nat) : Nat → Int → Int
  | 0, p => p
  | fuel + 1, p =>
      if p < nOf d m r then
        if rd32 d.draft m (startOf d m r + p) = rdt64 d.target m (startOf d m r + p) then
          firstDiff d m r fuel (p + 1)
        else p
      else p

/-- The number of leading positions of request `r` whose draft equals the target. -/
def matchLen (d : Inst) (m : Mem) (r : Nat) : Int := firstDiff d m r (nOf d m r).toNat 0

/-- The flat index of column `j` of request `r`'s row of the output. -/
def oidx (d : Inst) (r j : Nat) : Nat := r * (d.S + 1) + j

/-- The value the launch leaves at column `j` of request `r`'s row (`none`: the initial value). -/
def expect (d : Inst) (init : Mem) (r j : Nat) : Option Int :=
  let n := nOf d init r
  let k := matchLen d init r
  if greedyAt d init r = false then none
  else if (j : Int) < min (k + 1) n then some (rdt64 d.target init (startOf d init r + j))
  else if (j : Int) = n ∧ k = n then some (rd32 d.bonus init ((r : Int)))
  else none

end Claims.RejectionGreedy
