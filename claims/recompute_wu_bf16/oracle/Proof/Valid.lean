import Proof.Cfg
import TVA.Proof
import Proof.Foot

/-!
# The launch is valid
-/

namespace Claims.RecomputeWU

open TVA

/-- **The launch is valid**: the grid is within CUDA's limits, the blocks are Triton's shapes. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid :=
  ⟨hd.grid_x, hd.grid_y, by simp [launch], by
    have := hd.grid_size; show g0 d * (d.B * d.HV) * 1 < 2 ^ 31; omega,
    rfl, rfl, rfl, hd.blocks⟩

end Claims.RecomputeWU
