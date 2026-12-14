import Proof.Cfg
import TVA.Proof
import Proof.Pre

/-!
# One program: what the grid and the tables give it

The launch's size and a program's grid coordinates, and the entries of `cu_seqlens` and
`chunk_indices` a packed program reads.
-/

namespace Claims.RecomputeWU

open TVA

/-- The launch has `g0 · (B·HV) · 1` programs. -/
theorem launch_size_eq (d : Inst) : (launch d).size = g0 d * (d.B * d.HV) * 1 := rfl

/-- Program `i`'s axis-0 coordinate is `p0Of`. -/
theorem ctx_pid0 (d : Inst) (i : Fin (launch d).size) : ((launch d).ctx i).pid 0 = p0Of d i := rfl

/-- Program `i`'s axis-1 coordinate is `bhOf`. -/
theorem ctx_pid1 (d : Inst) (i : Fin (launch d).size) : ((launch d).ctx i).pid 1 = bhOf d i := rfl

/-- `cu_seqlens[n]` is present, as the natural number `cuN`. -/
theorem idxAt_cu {d : Inst} {init : Mem} (hS : SeqOk d init) {n : Nat} (hn : n ≤ d.N) :
    idxAt d.cu init n = some ((cuN d init n : Nat) : Int) := by
  obtain ⟨x, hx, h0⟩ := hS.cu_some n hn
  unfold cuN; rw [hx]; simp [Int.toNat_of_nonneg h0]

/-- A `chunk_indices` entry is present and non-negative. -/
theorem idxAt_ci {d : Inst} {init : Mem} (hS : SeqOk d init) {j : Nat} (hj : j < 2 * d.NT) :
    idxAt d.ci init j = some (((idxAt d.ci init j).getD 0).toNat : Int) := by
  obtain ⟨x, hx, h0⟩ := hS.ci_some j hj
  rw [hx]; simp [Int.toNat_of_nonneg h0]

/-- `cu_seqlens` is among the inputs. -/
theorem cu_sub_R (d : Inst) : d.cu.bytes ⊆ Rall d := fun x hx => by simp [Rall, hx]
/-- `chunk_indices` is among the inputs. -/
theorem ci_sub_R (d : Inst) : d.ci.bytes ⊆ Rall d := fun x hx => by simp [Rall, hx]

end Claims.RecomputeWU
