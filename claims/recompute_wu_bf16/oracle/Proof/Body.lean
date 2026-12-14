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

end Claims.RecomputeWU
