import Proof.Defs

/-!
# `attn_bwd_f16`: the launch and its programs

The grid, the program coordinates (`pidX`, `head`), and the launch is valid.
-/

namespace Claims.AttnBwd

open TVA

/-- Axis 0 of the grid: the number of blocks of `128` key rows. -/
def gx (d : Inst) : Nat := d.N_CTX / 128

/-- Program `i`'s block of key (and query) rows: its coordinate on axis 0. -/
def pidX (d : Inst) (i : Nat) : Nat := i % gx d

/-- Program `i`'s head `b = z·N_HEAD + h`: its coordinate on axis 2. -/
def head (d : Inst) (i : Nat) : Nat := i / gx d

/-- The launch has `gx · 1 · G` programs. -/
theorem launch_size (d : Inst) : (launch d).size = gx d * 1 * G d := by
  simp [Launch.size, launch, gx, G]

/-- Program `i` has `program_id(0) = pidX i`. -/
theorem launch_pid0 (d : Inst) (i : Nat) : ((launch d).ctx i).pid 0 = pidX d i := by
  simp [Launch.ctx, launch, pidX, gx]

/-- Program `i` has `program_id(2) = head i`. -/
theorem launch_pid2 (d : Inst) (i : Nat) : ((launch d).ctx i).pid 2 = head d i := by
  simp [Launch.ctx, launch, head, gx]

/-- **The launch is valid** on every covered instance: the grid and the block shapes are the
generated conditions `grid_x`, `grid_y`, `grid_z`, `grid_size`, `blocks`. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid :=
  ⟨hd.grid_x, hd.grid_y, hd.grid_z, by rw [launch_size]; exact hd.grid_size, rfl, rfl, rfl, hd.blocks⟩

end Claims.AttnBwd
