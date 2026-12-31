import TVA.Proof.Mem
import TVA.Proof.Int.Basic

/-!
# Buffers and the accesses that address their elements

A claim states its footprints and specification with buffers (`Buf`, `TVA.Memory`): `b.elems S`
is the bytes of the elements `S` of `b`, `b.Valid m` says every element can be read and written.
Most loads and stores address elements of one buffer: lane `i` addresses element `g i` of `b` when
its mask enables it (`en i`), which `b.Addrs (tl.addrs ptrs mask) g en` states
(`TVA.Triton.Memory`). From that:

* the access's bytes are `b.elems (Buf.img g en)` (`Buf.Addrs.accBytes`);
* lanes on distinct elements touch distinct bytes (`Buf.Addrs.distinct`);
* a valid buffer's elements can be read and written (`Buf.read_some`, `Buf.writable`), and an
  element's value in a memory is `b.val m j` (`Buf.read_val`, `Buf.val_of_read`);
* a buffer pointer plus a scalar integer of value `x` is element `i + x` (`Buf.ptr_add_int`,
  `Buf.ptr_zero_add_int`), and lane `i` of `b.ptr 0 + offs` is element `offs[i]`
  (`Tensor.get_ptrAdd_zero`, `Tensor.get_ptrAdd_buf`); two pointers with one address are equal
  (`Ptr.ext_addr`);
* at an `Int` index `0 ≤ i < len`: `Buf.read_some_int`, `Buf.aligned_int`, `Buf.writable_int`,
  `Buf.span_sub_elems_int`, `Buf.read_val_int`; `Int`-valued readers `Buf.rd32`, `Buf.rd64`,
  `Buf.rdt64` (`rd32_of_read`, `rd32_eq_val`, `rd32_bounds`, …);
* a valid buffer's length: `Buf.Valid.len_mul_le`, `Buf.Valid.len_le`,
  `Buf.Valid.len_le_of_bytes2` (`4`, `8`); a buffer in a memory with every byte present is valid
  (`Buf.valid_of_present`).

How this fits: the load and store rules for buffers (`safe_load_buf`, `safe_store_buf`,
`TVA.Proof.Rules.Memory`) take `Buf.Addrs` and give each lane its element, so a per-program
`Safe` proof never unfolds `accBytes`. An access pattern (a 1-D block, a 2-D tile, a block pointer)
only proves `Buf.Addrs` once, from its lanes' pointers (`Buf.addrs_of_get`).
-/
namespace TVA

namespace Buf

variable {d : DType} {s : Shape}

/-- An element below `len` of a valid buffer can be written. -/
theorem writable (b : Buf d) {m : Mem} (hv : b.Valid m) {i : Nat} (hi : i < b.len) :
    m.Writable d (b.ptr i).addr :=
  ⟨b.aligned hv hi, fun _ hk => hv.2.2.2 _ (b.span_sub hi (Mem.mem_span hk))⟩

/-- An element below `len` of a valid buffer can be read. -/
theorem read_some (b : Buf d) {m : Mem} (hv : b.Valid m) {i : Nat} (hi : i < b.len) :
    ∃ v, m.read d (b.ptr i).addr = some v :=
  Mem.read_some_of_writable (b.writable hv hi)

/-- **A buffer pointer plus a scalar integer** of value `x` (`x_ptr + row * stride`) is the
pointer to element `i + x`. -/
theorem ptr_add_int (b : Buf d) {sg : Bool} {w : Nat} {k : IntV sg w} {i x : Int}
    (h : k.toInt = x) : b.ptr i + k = b.ptr (i + x) := by
  rw [Ptr.add_int, h, ptr_offset]

/-- The kernel argument `b.ptr 0` plus a scalar integer of value `x` is the pointer to element
`x`. -/
theorem ptr_zero_add_int (b : Buf d) {sg : Bool} {w : Nat} {k : IntV sg w} {x : Int}
    (h : k.toInt = x) : b.ptr 0 + k = b.ptr x := by
  rw [ptr_add_int b h, zero_add]

/-- The value of element `j` of `b` in memory `m` (`d.ofBits 0` where the read fails): name the
initial values of an input in a post-condition with it. -/
def val (m : Mem) (b : Buf d) (j : Nat) : d.Val := (m.read d (b.ptr j).addr).getD (d.ofBits 0)

/-- An element that reads as `v` has the value `v`. -/
theorem val_of_read {m : Mem} {b : Buf d} {j : Nat} {v : d.Val}
    (h : m.read d (b.ptr j).addr = some v) : b.val m j = v := by
  simp only [val, h, Option.getD_some]

/-- An element that reads as `v` reads as its value. -/
theorem read_val_of_read {m : Mem} {b : Buf d} {j : Nat} {v : d.Val}
    (h : m.read d (b.ptr j).addr = some v) : m.read d (b.ptr j).addr = some (b.val m j) := by
  rw [val_of_read h]; exact h

/-- **An element below `len` of a valid buffer reads as its value.** -/
theorem read_val (b : Buf d) {m : Mem} (hv : b.Valid m) {j : Nat} (hj : j < b.len) :
    m.read d (b.ptr j).addr = some (b.val m j) := by
  obtain ⟨v, h⟩ := b.read_some hv hj
  exact read_val_of_read h

/-! ### Elements at an `Int` index

A pointer computed by the kernel is `b.ptr i` with `i : Int`; these are `Buf.read_some`,
`Buf.aligned`, `Buf.writable`, `Buf.span_sub_elems` at an index `0 ≤ i < len`. -/

/-- An element at an `Int` index `0 ≤ i < len` of a valid buffer can be written. -/
theorem writable_int (b : Buf d) {m : Mem} (hv : b.Valid m) {i : Int} (h0 : 0 ≤ i)
    (hi : i < (b.len : Int)) : m.Writable d (b.ptr i).addr := by
  have h := b.writable hv (i := i.toNat) (by omega)
  rwa [Int.toNat_of_nonneg h0] at h

/-- An element at an `Int` index `0 ≤ i < len` of a valid buffer can be read. -/
theorem read_some_int (b : Buf d) {m : Mem} (hv : b.Valid m) {i : Int} (h0 : 0 ≤ i)
    (hi : i < (b.len : Int)) : ∃ v, m.read d (b.ptr i).addr = some v :=
  Mem.read_some_of_writable (b.writable_int hv h0 hi)

/-- An element at an `Int` index `0 ≤ i < len` of a valid buffer is an aligned access. -/
theorem aligned_int (b : Buf d) {m : Mem} (hv : b.Valid m) {i : Int} (h0 : 0 ≤ i)
    (hi : i < (b.len : Int)) : Mem.Aligned d (b.ptr i).addr :=
  (b.writable_int hv h0 hi).1

/-- The bytes of the element at an `Int` index `i ≥ 0` with `i.toNat ∈ S` lie in `b.elems S`. -/
theorem span_sub_elems_int (b : Buf d) {S : Set Nat} {i : Int} (h0 : 0 ≤ i) (hS : i.toNat ∈ S) :
    Mem.span d (b.ptr i).addr ⊆ b.elems S := by
  have h := b.span_sub_elems hS
  rwa [Int.toNat_of_nonneg h0] at h

/-- The element at an `Int` index `0 ≤ i < len` of a valid buffer reads as its value
`b.val m i.toNat`. -/
theorem read_val_int (b : Buf d) {m : Mem} (hv : b.Valid m) {i : Int} (h0 : 0 ≤ i)
    (hi : i < (b.len : Int)) : m.read d (b.ptr i).addr = some (b.val m i.toNat) := by
  have h := b.read_val hv (j := i.toNat) (by omega)
  rwa [Int.toNat_of_nonneg h0] at h

/-! ### The length of a valid buffer -/

/-- A valid buffer's bytes fit below `2^64`: `len * bytes ≤ 2^64`. -/
theorem Valid.len_mul_le {b : Buf d} {m : Mem} (hv : b.Valid m) : b.len * d.bytes ≤ 2 ^ 64 := by
  have h1 := hv.2.1
  have h0 := hv.1
  have : ((b.len * d.bytes : Nat) : Int) ≤ 2 ^ 64 := by push_cast; omega
  exact_mod_cast this

/-- A valid buffer has at most `2^64 / bytes` elements. -/
theorem Valid.len_le {b : Buf d} {m : Mem} (hv : b.Valid m) : b.len ≤ 2 ^ 64 / d.bytes :=
  (Nat.le_div_iff_mul_le d.bytes_pos).mpr hv.len_mul_le

/-- A valid buffer of a 2-byte dtype (`bfloat16`, `float16`, `int16`) has at most `2^63`
elements (`hv.len_le_of_bytes2 rfl`). -/
theorem Valid.len_le_of_bytes2 {b : Buf d} {m : Mem} (hv : b.Valid m) (h : d.bytes = 2) :
    b.len ≤ 2 ^ 63 := by
  have := hv.len_mul_le; rw [h] at this; omega

/-- A valid buffer of a 4-byte dtype (`float32`, `int32`) has at most `2^62` elements
(`hv.len_le_of_bytes4 rfl`). -/
theorem Valid.len_le_of_bytes4 {b : Buf d} {m : Mem} (hv : b.Valid m) (h : d.bytes = 4) :
    b.len ≤ 2 ^ 62 := by
  have := hv.len_mul_le; rw [h] at this; omega

/-- A valid buffer of an 8-byte dtype (`float64`, `int64`) has at most `2^61` elements
(`hv.len_le_of_bytes8 rfl`). -/
theorem Valid.len_le_of_bytes8 {b : Buf d} {m : Mem} (hv : b.Valid m) (h : d.bytes = 8) :
    b.len ≤ 2 ^ 61 := by
  have := hv.len_mul_le; rw [h] at this; omega

/-- **A buffer in a memory where every byte is present** is valid when it is aligned and inside
`[0, 2^64)` (a counterexample's memory, such as `testMem`). -/
theorem valid_of_present (b : Buf d) {m : Mem} (h0 : 0 ≤ b.base)
    (h1 : b.base + b.len * d.bytes ≤ 2 ^ 64) (h2 : b.base % d.bytes = 0) (hm : ∀ x, m x ≠ none) :
    b.Valid m :=
  ⟨h0, h1, h2, fun x _ => hm x⟩

/-! ### `Int`-valued readers

The value of an integer element as an `Int`, `0` where the read fails (for specifications and
invariants about integer inputs: `b.rd32 m i`, `b.rd64 m i`, `b.rdt64 m i`). -/

/-- The `int32` value memory `m` holds at element `i` of `b`, as an `Int` (`0` when the read
fails). -/
def rd32 (b : Buf .i32) (m : Mem) (i : Int) : Int :=
  match m.read .i32 (b.ptr i).addr with | some v => v.toInt | none => 0

/-- The `int64` value memory `m` holds at element `i` of `b`, as an `Int` (`0` when the read
fails). -/
def rd64 (b : Buf .i64) (m : Mem) (i : Int) : Int :=
  match m.read .i64 (b.ptr i).addr with | some v => v.toInt | none => 0

/-- The `int32` truncation (two's complement, what storing an `int64` into an `int32` pointer
gives) of the `int64` value memory `m` holds at element `i` of `b`. -/
def rdt64 (b : Buf .i64) (m : Mem) (i : Int) : Int := Int.bmod (b.rd64 m i) (2 ^ 32)

/-- An `int32` element that reads as `v` has `rd32` value `v.toInt`. -/
theorem rd32_of_read {b : Buf .i32} {m : Mem} {i : Int} {v : I32}
    (h : m.read .i32 (b.ptr i).addr = some v) : b.rd32 m i = v.toInt := by
  simp only [rd32, h]

/-- An `int64` element that reads as `v` has `rd64` value `v.toInt`. -/
theorem rd64_of_read {b : Buf .i64} {m : Mem} {i : Int} {v : I64}
    (h : m.read .i64 (b.ptr i).addr = some v) : b.rd64 m i = v.toInt := by
  simp only [rd64, h]

/-- An `int64` element that reads as `v` has `rdt64` value `v.toInt` truncated to `int32`. -/
theorem rdt64_of_read {b : Buf .i64} {m : Mem} {i : Int} {v : I64}
    (h : m.read .i64 (b.ptr i).addr = some v) : b.rdt64 m i = Int.bmod v.toInt (2 ^ 32) := by
  simp only [rdt64, rd64_of_read h]

/-- `rd32` of an element below `len` of a valid buffer is the value of `b.val`. -/
theorem rd32_eq_val {b : Buf .i32} {m : Mem} (hv : b.Valid m) {i : Nat} (hi : i < b.len) :
    b.rd32 m i = (b.val m i).toInt := rd32_of_read (b.read_val hv hi)

/-- `rd64` of an element below `len` of a valid buffer is the value of `b.val`. -/
theorem rd64_eq_val {b : Buf .i64} {m : Mem} (hv : b.Valid m) {i : Nat} (hi : i < b.len) :
    b.rd64 m i = (b.val m i).toInt := rd64_of_read (b.read_val hv hi)

/-- `rd32` is in the `int32` range. -/
theorem rd32_bounds (b : Buf .i32) (m : Mem) (i : Int) :
    -(2 ^ 31 : Int) ≤ b.rd32 m i ∧ b.rd32 m i < 2 ^ 31 := by
  unfold rd32
  split
  · rename_i v _
    have := IntV.sfits_toInt v
    simp only [IntV.SFits] at this
    norm_num at this
    exact this
  · norm_num

/-- `rd64` is in the `int64` range. -/
theorem rd64_bounds (b : Buf .i64) (m : Mem) (i : Int) :
    -(2 ^ 63 : Int) ≤ b.rd64 m i ∧ b.rd64 m i < 2 ^ 63 := by
  unfold rd64
  split
  · rename_i v _
    have := IntV.sfits_toInt v
    simp only [IntV.SFits] at this
    norm_num at this
    exact this
  · norm_num

/-- Validity needs only the buffer's bytes to stay present: it survives stores and atomics
(`writeAll_present`, `Mem.write_present`). -/
theorem valid_of_agree {b : Buf d} {m m' : Mem} (hv : b.Valid m)
    (h : ∀ x ∈ b.bytes, m' x ≠ none) : b.Valid m' := ⟨hv.1, hv.2.1, hv.2.2.1, h⟩

/-- **The bytes of an access to buffer elements** are those of the elements its enabled lanes
address. Use it to state a load's or store's footprint as `b.elems (img g en)`. -/
theorem Addrs.accBytes {b : Buf d} {addrs : Idx s → Option Int} {g : Idx s → Nat}
    {en : Idx s → Bool} (h : b.Addrs addrs g en) : TVA.accBytes d addrs = b.elems (img g en) := by
  ext x
  constructor
  · rintro ⟨i, a, ha, hx⟩
    rw [h i] at ha
    split_ifs at ha with he
    · cases ha; exact ⟨_, ⟨i, he, rfl⟩, hx⟩
  · rintro ⟨_, ⟨i, he, rfl⟩, hx⟩
    exact ⟨i, _, by rw [h i, ite_eq_left he], hx⟩

/-- **Lanes on distinct elements touch distinct bytes**, when no two enabled lanes address the
same element. -/
theorem Addrs.distinct {b : Buf d} {addrs : Idx s → Option Int} {g : Idx s → Nat}
    {en : Idx s → Bool} (h : b.Addrs addrs g en)
    (hinj : ∀ i j, en i = true → en j = true → g i = g j → i = j) : DistinctLanes d addrs := by
  intro i j a a' hne ha ha'
  rw [h i] at ha; rw [h j] at ha'
  split_ifs at ha ha' with hi hj
  cases ha; cases ha'
  exact b.span_disjoint (fun e => hne (hinj i j hi hj (by exact_mod_cast e)))

/-- An enabled lane of `b.Addrs` addresses element `g i`. -/
theorem Addrs.some {b : Buf d} {addrs : Idx s → Option Int} {g : Idx s → Nat}
    {en : Idx s → Bool} (h : b.Addrs addrs g en) {i : Idx s} (he : en i = true) :
    addrs i = some (b.ptr (g i : Int)).addr := by
  rw [h i, ite_eq_left he]

end Buf

/-- Two pointers with the same address are equal. -/
theorem Ptr.ext_addr {d : DType} {p q : Ptr d} (h : p.addr = q.addr) : p = q := by
  cases p; cases q; cases h; rfl

/-- An enabled lane's address is its pointer's. -/
theorem tl.addrs_some {d : DType} {s : Shape} {ptrs : Tensor s (Ptr d)}
    {mask : Option (Tensor s Bool)} {i : Idx s} {a : Int}
    (h : tl.addrs ptrs mask i = some a) : a = (ptrs.get i).addr := by
  unfold tl.addrs at h
  cases mask with
  | none => simp only [Option.some.injEq] at h; exact h.symm
  | some mk =>
    by_cases hm : mk.get i = true
    · simp only [hm, ite_true, Option.some.injEq] at h; exact h.symm
    · simp [hm] at h


/-- **Lane `i` of `b.ptr j + offs`** (a buffer pointer plus an offset tensor, any shape and
index) is element `j + x` of `b`, `x` the value of `offs[i]`. -/
theorem Tensor.get_ptrAdd_buf {d : DType} (b : Buf d) (j : Int) {s : Shape} {sg : Bool} {w : Nat}
    (offs : Tensor s (IntV sg w)) (i : Idx s) {x : Int} (h : (offs.get i).toInt = x) :
    (b.ptr j + offs).get i = b.ptr (j + x) := by
  rw [Tensor.get_ptrAdd, h, Buf.ptr_offset]

/-- **Lane `i` of `b.ptr 0 + offs`** (the kernel argument plus an offset tensor, any shape and
index) is element `x` of `b`, `x` the value of `offs[i]`. -/
theorem Tensor.get_ptrAdd_zero {d : DType} (b : Buf d) {s : Shape} {sg : Bool} {w : Nat}
    (offs : Tensor s (IntV sg w)) (i : Idx s) {x : Int} (h : (offs.get i).toInt = x) :
    (b.ptr 0 + offs).get i = b.ptr x := by
  rw [Tensor.get_ptrAdd_buf b 0 offs i h, zero_add]

end TVA
