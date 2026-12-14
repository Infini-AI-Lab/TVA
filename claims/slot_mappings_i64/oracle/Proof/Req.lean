import Proof.TripCP

/-!
# `slot_mappings_i64`: one program

Program `(g, b)` of the grid, walked on the translated kernel: the padding program `b = R` loads
`query_start_loc[R]` and runs the loop `gen_..._L103`; a request's program loads the group's
scalars (the block table's address, its row stride, the block size, the flags), the request's row
and token range, and runs the loop `gen_..._L121_2` (`CP_SIZE = 1`) or `gen_..._L121`. Each loop is
`safe_tokLoop` over the trip lemmas of `Proof.Pad`, `Proof.TripNoCP` and `Proof.TripCP`.
-/

namespace Claims.SlotMappings

open TVA Classical

/-- The block table's address, read back as a pointer, is the table. -/
theorem intToPtr_base {b : Buf .i32} (h0 : 0 ≤ b.base) (h1 : b.base < 2 ^ 64) :
    tl.intToPtr .i32 (IntV.ofInt b.base : U64) = b.ptr 0 := by
  simp only [tl.intToPtr, Buf.ptr, Int.zero_mul, add_zero]
  congr 1
  show ((BitVec.ofInt 64 b.base).toNat : Int) = b.base
  rw [BitVec.toNat_ofInt, Int.toNat_of_nonneg (Int.emod_nonneg _ (by norm_num)),
    Int.emod_eq_of_lt h0 (by norm_num; omega)]

/-- The block table's address read back as a pointer is a multiple of 16 when the address is. -/
theorem hint_base {base : Int} (h16 : (16 : Int) ∣ base) :
    (16 : Int) ∣ HintVal.val (tl.intToPtr .i32 (IntV.ofInt base : U64)) := by
  show (16 : Int) ∣ ((BitVec.ofInt 64 base).toNat : Int)
  rw [BitVec.toNat_ofInt, Int.toNat_of_nonneg (Int.emod_nonneg _ (by norm_num))]
  rw [Int.emod_def]
  exact dvd_sub h16 (Dvd.dvd.mul_right (by norm_num) _)

/-- Group `g`'s entries of the per-group tensors: row stride, block size, flags. -/
theorem table_facts {d : Inst} {init : Mem} (hpre : Pre d init) {g : Nat} (hg : g < d.G) :
    ∃ (vst : I64) (vsz : I32) (ven vsh : Bool),
      init.read .i64 (d.block_table_strides.ptr (g : Int)).addr = some vst ∧ vst.toInt = d.bstride g ∧
      init.read .i32 (d.block_sizes.ptr (g : Int)).addr = some vsz ∧ vsz.toInt = d.bsz g ∧
      init.read .i1 (d.slot_mapping_enabled.ptr (g : Int)).addr = some ven ∧
        (ven = true ↔ d.en g = 1) ∧
      init.read .i1 (d.dcp_sharded.ptr (g : Int)).addr = some vsh ∧ (vsh = true ↔ d.sh g = 1) := by
  obtain ⟨str, sz, en, sh, h1, h2, h3, h4, hA⟩ := unpack hpre
  obtain ⟨⟨⟨t1, t2⟩, t3⟩, t4⟩ := hA.table_ok g hg
  exact ⟨str g, sz g, en g, sh g, h1 g hg, t1, h2 g hg, t2, h3 g hg, t3, h4 g hg, t4⟩

end Claims.SlotMappings
