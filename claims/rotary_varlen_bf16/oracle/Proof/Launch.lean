import Proof.Basic

/-!
# The launch is valid
-/

namespace Claims.RotaryVarlen

open TVA

/-- Every covered launch is valid: its grid fits the limits and its block shapes are Triton's. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid := by
  refine ⟨?_, ?_, ?_, ?_, rfl, rfl, rfl, hd.blocks⟩
  · simpa [launch] using hd.grid_x
  · simpa [launch] using hd.grid_y
  · simpa [launch] using hd.grid_z
  · simpa [launch, Launch.size] using hd.grid_size

end Claims.RotaryVarlen
