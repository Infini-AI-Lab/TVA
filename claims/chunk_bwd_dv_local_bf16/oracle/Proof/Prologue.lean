import Proof.Consts
import TVA.Proof
import Proof.Tail
import Proof.Post

/-!
# The prologue: the chunk, the sequence's start and length, the value head

The first lines of the body (99–106) compute four `int64` scalars from the program ids and, on a
variable-length launch, four entries of the two tables. The lemmas here are the rules the walk of
each signature's generated body uses (`Proof.SafeProg`): the table entries read and converted.
-/

namespace Claims.ChunkBwdDvLocal

open TVA

/-! ## Reading one table entry -/

/-- A pointer advanced by an integer of value `i` is the buffer's element `i`. -/
theorem addr_ptr_add {d : DType} (b : Buf d) {sg : Bool} {w : Nat} {k : IntV sg w} {i : Int}
    (h : k.toInt = i) : (b.ptr 0 + k).addr = (b.ptr i).addr := by
  rw [Ptr.add_int, h]
  simp [Ptr.offset, Buf.ptr]

/-- A pointer advanced by two integers whose values sum to `i` is the buffer's element `i`. -/
theorem addr_ptr_add2 {d : DType} (b : Buf d) {sg : Bool} {w : Nat} {k : IntV sg w}
    {sg' : Bool} {w' : Nat} {k' : IntV sg' w'} {i : Int} (h : k.toInt + k'.toInt = i) :
    ((b.ptr 0 + k) + k').addr = (b.ptr i).addr := by
  rw [Ptr.add_int, Ptr.add_int, Ptr.offset_offset, h]
  simp [Ptr.offset, Buf.ptr]

/-- A scalar load of an `int32`/`int64` table entry, converted to `int64`, is safe; the rest sees
the entry's value. -/
theorem load_conv_i64 {dt : DType} (hh : dt = .i32 ∨ dt = .i64)
    {init : Mem} {b : Buf dt} {v : Nat → dt.Val} {n : Nat}
    (hH : init.read dt (b.ptr (n : Int)).addr = some (v n))
    {E : Env} {R W : Set Int} {α : Type} {Q : α → Mem → Prop}
    {p : Ptr dt} (hp : p.addr = (b.ptr n).addr) (hR : Mem.span dt p.addr ⊆ R)
    {rest : Tensor [] I64 → Prog α}
    (hrest : ∀ a : Tensor [] I64, a.item.toInt = idx_tInt (v n) → Safe E R W Q init (rest a)) :
    Safe E R W Q init (tl.load1 p >>= fun x => tl.convert dt .i64 (Tensor.scalar x) >>= rest) := by
  rcases hh with h | h
  · subst h
    have hv0 : init.read .i32 p.addr = some (v n) := by rw [hp]; exact hH
    refine safe_load1 (v0 := v n) hv0 hR ?_
    refine safe_convert (d := .i32) (d' := .i64) ?_ ?_
    · intro j
      exact ⟨IntV.ofInt ((v n).toInt), rfl⟩
    · intro r hr
      refine hrest r ?_
      have h1 : r.item = IntV.ofInt ((v n).toInt) := hr ()
      rw [h1]
      refine (IntV.toInt_ofInt (by norm_num) ?_).trans ?_
      · have hs := IntV.sfits_toInt (v n)
        simp only [IntV.SFits] at hs ⊢
        omega
      · rfl
  · subst h
    have hv0 : init.read .i64 p.addr = some (v n) := by rw [hp]; exact hH
    refine safe_load1 (v0 := v n) hv0 hR ?_
    refine safe_convert (d := .i64) (d' := .i64) ?_ ?_
    · intro j
      exact ⟨IntV.ofInt ((v n).toInt), rfl⟩
    · intro r hr
      refine hrest r ?_
      have h1 : r.item = IntV.ofInt ((v n).toInt) := hr ()
      rw [h1]
      refine (IntV.toInt_ofInt (by norm_num) ?_).trans ?_
      · have hs := IntV.sfits_toInt (v n)
        simp only [IntV.SFits] at hs ⊢
        omega
      · rfl

/-- The same converted to `int32`, when the entry fits in `int32`. -/
theorem load_conv_i32 {dt : DType} (hh : dt = .i32 ∨ dt = .i64)
    {init : Mem} {b : Buf dt} {v : Nat → dt.Val} {n : Nat}
    (hH : init.read dt (b.ptr (n : Int)).addr = some (v n))
    {E : Env} {R W : Set Int} {α : Type} {Q : α → Mem → Prop}
    {p : Ptr dt} (hp : p.addr = (b.ptr n).addr) (hR : Mem.span dt p.addr ⊆ R)
    (hz : IntV.SFits 32 (idx_tInt (v n)))
    {rest : Tensor [] I32 → Prog α}
    (hrest : ∀ a : Tensor [] I32, a.item.toInt = idx_tInt (v n) → Safe E R W Q init (rest a)) :
    Safe E R W Q init (tl.load1 p >>= fun x => tl.convert dt .i32 (Tensor.scalar x) >>= rest) := by
  rcases hh with h | h
  · subst h
    have hv0 : init.read .i32 p.addr = some (v n) := by rw [hp]; exact hH
    refine safe_load1 (v0 := v n) hv0 hR ?_
    refine safe_convert (d := .i32) (d' := .i32) ?_ ?_
    · intro j
      exact ⟨IntV.ofInt ((v n).toInt), rfl⟩
    · intro r hr
      refine hrest r ?_
      have h1 : r.item = IntV.ofInt ((v n).toInt) := hr ()
      rw [h1]
      refine (IntV.toInt_ofInt (by norm_num) ?_).trans ?_
      · exact hz
      · rfl
  · subst h
    have hv0 : init.read .i64 p.addr = some (v n) := by rw [hp]; exact hH
    refine safe_load1 (v0 := v n) hv0 hR ?_
    refine safe_convert (d := .i64) (d' := .i32) ?_ ?_
    · intro j
      exact ⟨IntV.ofInt ((v n).toInt), rfl⟩
    · intro r hr
      refine hrest r ?_
      have h1 : r.item = IntV.ofInt ((v n).toInt) := hr ()
      rw [h1]
      refine (IntV.toInt_ofInt (by norm_num) ?_).trans ?_
      · exact hz
      · rfl

/-! ## The table entries are in the read footprint -/

/-- An entry of `chunk_indices` (row `i0`, entry `i1`) is in the read footprint (variable length). -/
theorem span_ci_sub_R {d : Inst} (hv : d.varlen = true) {r bh i0 i1 : Nat} (h0 : i0 < d.NT)
    (h1 : i1 < 2) :
    Mem.span d.idx_t (d.chunk_indices.ptr (chunk_indicesIdx d i0 i1 : Int)).addr ⊆ R d r bh := by
  intro x hx
  unfold R
  simp only [hv, ite_true, Set.mem_union]
  exact Or.inr (Or.inr ⟨_, ⟨i0, i1, h0, h1, rfl⟩, hx⟩)

/-- An entry of `cu_seqlens` (entry `i0 < N + 1`) is in the read footprint (variable length). -/
theorem span_cu_sub_R {d : Inst} (hv : d.varlen = true) {r bh i0 : Nat} (h0 : i0 < d.N + 1) :
    Mem.span d.idx_t (d.cu_seqlens.ptr (cu_seqlensIdx d i0 : Int)).addr ⊆ R d r bh := by
  intro x hx
  unfold R
  simp only [hv, ite_true, Set.mem_union]
  exact Or.inr (Or.inl ⟨_, ⟨i0, h0, rfl⟩, hx⟩)

/-- On a variable-length launch, program `(r, bh)`'s first token is `cu_seqlens[n]`. -/
theorem baseOf_true' {d : Inst} {V : Vv d} (h : d.varlen = true) (r bh : Nat) :
    baseOf d V r bh = (cu d V.cu (nOf d V r bh)).toNat := by
  simp [baseOf, lo_true h]

/-- The `chunk_indices` entry at a pointer advanced by `k` is in the read footprint. -/
theorem span_ci_add {d : Inst} (hv : d.varlen = true) {r bh : Nat} {sg : Bool} {w : Nat}
    {k : IntV sg w} {i0 i1 : Nat} (hk : k.toInt = (chunk_indicesIdx d i0 i1 : Int)) (h0 : i0 < d.NT)
    (h1 : i1 < 2) :
    Mem.span d.idx_t (d.chunk_indices.ptr 0 + k).addr ⊆ R d r bh := by
  rw [addr_ptr_add d.chunk_indices hk]; exact span_ci_sub_R hv h0 h1

/-- The `chunk_indices` entry at a pointer advanced by `k` and `k'` is in the read footprint. -/
theorem span_ci_add2 {d : Inst} (hv : d.varlen = true) {r bh : Nat} {sg sg' : Bool} {w w' : Nat}
    {k : IntV sg w} {k' : IntV sg' w'} {i0 i1 : Nat}
    (hk : k.toInt + k'.toInt = (chunk_indicesIdx d i0 i1 : Int)) (h0 : i0 < d.NT) (h1 : i1 < 2) :
    Mem.span d.idx_t ((d.chunk_indices.ptr 0 + k) + k').addr ⊆ R d r bh := by
  rw [addr_ptr_add2 d.chunk_indices hk]; exact span_ci_sub_R hv h0 h1

/-- The `cu_seqlens` entry at a pointer advanced by `k` is in the read footprint. -/
theorem span_cu_add {d : Inst} (hv : d.varlen = true) {r bh : Nat} {sg : Bool} {w : Nat}
    {k : IntV sg w} {i : Nat} (hk : k.toInt = (cu_seqlensIdx d i : Int)) (hi : i < d.N + 1) :
    Mem.span d.idx_t (d.cu_seqlens.ptr 0 + k).addr ⊆ R d r bh := by
  rw [addr_ptr_add d.cu_seqlens hk]; exact span_cu_sub_R hv hi

/-- The `cu_seqlens` entry at a pointer advanced by `k` and `k'` is in the read footprint. -/
theorem span_cu_add2 {d : Inst} (hv : d.varlen = true) {r bh : Nat} {sg sg' : Bool} {w w' : Nat}
    {k : IntV sg w} {k' : IntV sg' w'} {i : Nat} (hk : k.toInt + k'.toInt = (cu_seqlensIdx d i : Int))
    (hi : i < d.N + 1) : Mem.span d.idx_t ((d.cu_seqlens.ptr 0 + k) + k').addr ⊆ R d r bh := by
  rw [addr_ptr_add2 d.cu_seqlens hk]; exact span_cu_sub_R hv hi

/-! ## The prologue -/

/-- `tl.convert .i32 .i64` of the scalar `n < 2^31`: the rest sees an `int64` of value `n`. -/
theorem safe_conv_nat {E : Env} {R W : Set Int} {α : Type} {Q : α → Mem → Prop} {m : Mem}
    {n : Nat} (hn : n < 2 ^ 31) {k : Tensor [] I64 → Prog α}
    (hk : ∀ r : Tensor [] I64, r.item.toInt = (n : Int) → Safe E R W Q m (k r)) :
    Safe E R W Q m (tl.convert .i32 .i64 (Tensor.scalar (IntV.ofNat n : I32)) >>= k) := by
  refine safe_convert (d := .i32) (d' := .i64) ?_ ?_
  · intro j
    exact ⟨IntV.ofInt ((IntV.ofNat n : I32).toInt), rfl⟩
  · intro r hr
    refine hk r ?_
    have h1 : r.item = IntV.ofInt ((IntV.ofNat n : I32).toInt) := hr ()
    rw [h1]
    refine (IntV.toInt_ofInt (by norm_num) ?_).trans ?_
    · have hs := IntV.sfits_toInt (IntV.ofNat n : I32)
      simp only [IntV.SFits] at hs ⊢
      omega
    · exact IntV.I32.toInt_ofNat hn

end Claims.ChunkBwdDvLocal
