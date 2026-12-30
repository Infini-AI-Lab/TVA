import Claim
import TVA.Proof

/-!
# Facts read off the generated conditions

`Inst.ok` states `blocks` (the block shape `[BT]` is a Triton shape), the per-element `*_fits`
conditions and the bounds on the numbers. This file turns them into the facts the walk uses: `BT` is a
power of two at most `2^20`, each storage holds at least the number of elements its tensor has, and
the grid is below `2^31`.
-/

namespace Claims.ChunkCumsum

open TVA

/-- The generated `blocks` condition at the one block shape: `BT` is a power of two at most `2^20`. -/
theorem blocks_facts {d : Inst} (hd : d.ok) : (∃ e, d.BT = 2 ^ e) ∧ d.BT ≤ 2 ^ 20 :=
  Shape.tritonOk_single.mp (hd.blocks [d.BT] (by simp [blockShapes]))

theorem Inst.ok.bt_pow2 {d : Inst} (hd : d.ok) : ∃ e, d.BT = 2 ^ e := (blocks_facts hd).1

theorem Inst.ok.bt_le {d : Inst} (hd : d.ok) : d.BT ≤ 2 ^ 20 := (blocks_facts hd).2

/-- The grid: `nt · B · H` programs (`launch`). -/
def gridSize (d : Inst) : Nat := nt d * d.B * d.H

theorem Inst.ok.grid_lt {d : Inst} (hd : d.ok) : gridSize d < 2 ^ 31 := hd.grid_x

theorem Inst.ok.T_lt {d : Inst} (hd : d.ok) : d.T < 2 ^ 31 := hd.T_int32

theorem Inst.ok.N_lt {d : Inst} (hd : d.ok) (hv : d.varlen = true) : d.N < 2 ^ 31 := by
  have := hd.N_le hv; omega

/-- `s` holds the tensor `[B·T, H]`: at least `B·T·H` elements. -/
theorem Inst.ok.s_len {d : Inst} (hd : d.ok) : d.B * d.T * d.H ≤ d.s.len :=
  Nat.mul_le_of_fits2 hd.s_fits

/-- `o` holds the tensor `[B·T, H]`: at least `B·T·H` elements. -/
theorem Inst.ok.o_len {d : Inst} (hd : d.ok) : d.B * d.T * d.H ≤ d.o.len :=
  Nat.mul_le_of_fits2 hd.o_fits

/-- `cu_seqlens` holds its `N + 1` entries. -/
theorem Inst.ok.cu_len {d : Inst} (hd : d.ok) (hv : d.varlen = true) : d.N + 1 ≤ d.cu_seqlens.len :=
  Nat.le_of_fits1 (hd.cu_seqlens_fits hv)

/-- `chunk_indices` holds its `2·NT` entries. -/
theorem Inst.ok.ci_len {d : Inst} (hd : d.ok) (hv : d.varlen = true) : 2 * d.NT ≤ d.chunk_indices.len :=
  Nat.mul_comm 2 d.NT ▸ Nat.mul_le_of_fits2 (hd.chunk_indices_fits hv)

end Claims.ChunkCumsum
