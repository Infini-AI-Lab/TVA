import Proof.Consts
import TVA.Proof
import Proof.GeoBound

/-!
# The launch

The launch is a valid grid of `nChunks · nRows` programs, and program number `i` has
`program_id(0) = i % nChunks` and `program_id(1) = i / nChunks`.
-/

namespace Claims.ChunkBwdDvLocal

open TVA

/-- The grid has `nChunks · nRows` programs. -/
theorem launch_size (d : Inst) : (launch d).size = nChunks d * nRows d := by
  simp [Launch.size, launch]

/-- Program `i`'s first grid coordinate. -/
theorem launch_pid0 (d : Inst) (i : Nat) : ((launch d).ctx i).pid 0 = i % nChunks d := by
  simp [Launch.ctx, launch]

/-- Program `i`'s second grid coordinate. -/
theorem launch_pid1 (d : Inst) (i : Nat) :
    ((launch d).ctx i).pid 1 = i / nChunks d % nRows d := by
  simp [Launch.ctx, launch]

/-- The launch is valid: its block shapes are the generated `blocks` condition. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid := by
  refine ⟨?_, ?_, ?_, ?_, rfl, rfl, rfl, hd.blocks⟩
  · simpa [launch] using hd.grid0_lt
  · simpa [launch, nRows] using hd.grid1_lt
  · simp [launch]
  · rw [launch_size]; exact hd.grid_lt
end Claims.ChunkBwdDvLocal
