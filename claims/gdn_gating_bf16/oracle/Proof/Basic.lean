import Proof.Consts
import TVA.Proof

/-!
# `gdn_gating_bf16`: the launch and the program's context

The grid `(batch, 1, cdiv(H, 8))` is valid on every covered instance, `debug = false`, and
program `i` of it has `pid 0 = i % batch`, `pid 1 = 0`, `pid 2 = i / batch`.
-/

namespace Claims.GdnGating

open TVA

/-- The number of head blocks, `cdiv(num_heads, 8)`, the grid's third axis. -/
abbrev Bn (d : Inst) : Nat := (d.H + 8 - 1) / 8

/-- The launch has `batch * Bn d` programs. -/
theorem launch_size (d : Inst) : (launch d).size = d.batch * Bn d := by
  simp [Launch.size, launch, Bn]

/-- `Bn d ≤ d.H`: the number of blocks of 8 heads does not exceed the heads. -/
theorem bn_le (d : Inst) : Bn d ≤ d.H := by
  unfold Bn
  omega

/-- For more than one head, the number of blocks is strictly below the head count. -/
theorem bn_lt {d : Inst} (h : 1 < d.H) : Bn d < d.H := by
  unfold Bn
  omega

/-- For at most one head, there is at most one block. -/
theorem bn_le_one {d : Inst} (h : d.H ≤ 1) : Bn d ≤ 1 := by
  unfold Bn
  omega

/-- The grid has fewer than `2^31` programs. -/
theorem launch_size_lt {d : Inst} (hd : d.ok) : (launch d).size < 2 ^ 31 := by
  rw [launch_size]
  have h := hd.grid_size
  simpa [Bn] using h

/-- Every covered launch is valid. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid := by
  refine ⟨hd.grid_x, by simp [launch], hd.grid_z, launch_size_lt hd, rfl, rfl, rfl, ?_⟩
  exact hd.blocks

/-- Every covered launch has `debug = false`. -/
theorem launch_debug (d : Inst) : (launch d).debug = false := rfl

end Claims.GdnGating
