import Proof.RowInit
import Proof.Facts

/-!
# The loops' invariants

For the rows of the program's block that lie inside the request, the carried state
`(acc, deno, e_max)` is, after `n` cached-part trips or `k` new-token trips, a `RowFl` of the positions
the row has attended so far (`seenP`, `seenE`), against the exact data of the row (`rowSc`, `rowVc`).
-/

namespace Claims.ExtendAttn

open TVA

noncomputable section

/-- The exact scores of new token `i` of request `b`, head `h`, against each position. -/
def rowSc {d : Inst} {init : Mem} (pu : PreU d init) (b h i : Nat) : ℕ → ℝ := fun j => pu.score b h i j

/-- The exact values: `rowVc e j` is component `e` of the value at position `j`. -/
def rowVc {d : Inst} {init : Mem} (pu : PreU d init) (b h : Nat) : ℕ → ℕ → ℝ :=
  fun e j => ((pu.keyV b h j e : ℚ) : ℝ)

/-- The positions of the row's keys the cached-part loop has seen after `n` trips. -/
def seenP {d : Inst} {init : Mem} (pu : PreU d init) (b i n : Nat) : Finset ℕ :=
  (pu.keys b i).filter (· < min (BN * n) (pu.pre b))

/-- The positions of the row's keys below `pre_b + x`: seen once the new-token loop has passed
`x` new tokens. -/
def seenE {d : Inst} {init : Mem} (pu : PreU d init) (b i x : Nat) : Finset ℕ :=
  (pu.keys b i).filter (· < pu.pre b + x)

/-- The row's score bound `X`, the computed scores' error and bound. -/
def rowX {d : Inst} {init : Mem} (pu : PreU d init) (i r : Nat) : ℝ :=
  pu.xrow (bOf d i) (hOf d i) (mOf d i * d.BM + r)

/-- **The cached-part loop's invariant** after `n` trips: memory untouched, and each valid row's state
is a `RowFl` of the keys it has seen. -/
def LoopInvP {d : Inst} {init : Mem} (pu : PreU d init) (i : Nat) (n : Nat) (st : LoopSt d) (m : Mem) : Prop :=
  m = init ∧ ∀ r : Fin d.BM, validRow pu i r →
    RowFl (rowSc pu (bOf d i) (hOf d i) (mOf d i * d.BM + r))
      (rowVc pu (bOf d i) (hOf d i)) d.D d.BD (dlt d (rowX pu i r))
      (rowX pu i r + dlt d (rowX pu i r)) n (g2 + n * g1p)
      (seenP pu (bOf d i) (mOf d i * d.BM + r) n) (st.2.2.get1 r) (st.2.1.get1 r)
      (fun e => st.1.get2 r e)

/-- **The new-token loop's invariant** after `k` trips that started at the new token `es`: memory
untouched, and each valid row's state is a `RowFl` of the keys below `pre + es + 64 k`, after
`Tp + k` trips. -/
def LoopInvE {d : Inst} {init : Mem} (pu : PreU d init) (i : Nat) (es k : Nat) (st : LoopSt d) (m : Mem) : Prop :=
  m = init ∧ ∀ r : Fin d.BM, validRow pu i r →
    RowFl (rowSc pu (bOf d i) (hOf d i) (mOf d i * d.BM + r))
      (rowVc pu (bOf d i) (hOf d i)) d.D d.BD (dlt d (rowX pu i r))
      (rowX pu i r + dlt d (rowX pu i r)) (pu.tpre (bOf d i) + k)
      (g2 + pu.tpre (bOf d i) * g1p + k * g1e)
      (seenE pu (bOf d i) (mOf d i * d.BM + r) (es + BN * k)) (st.2.2.get1 r) (st.2.1.get1 r)
      (fun e => st.1.get2 r e)

end

end Claims.ExtendAttn
