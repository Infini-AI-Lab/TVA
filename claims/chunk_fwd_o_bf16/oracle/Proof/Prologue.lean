import Proof.Consts
import TVA.Proof
import Proof.Defs
import Proof.Peel

/-!
# Reading the tables' entries

The prologue of a variable-length launch reads two entries of `chunk_indices` and two of
`cu_seqlens`, each converted to `int32` / `int64`. `load_conv_i32`, `load_conv_i64`: the load of one
entry (an `int32` or `int64` table) and its conversion, as the generated code has them.
-/

namespace Claims.ChunkFwdO

open TVA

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
    (hrest : ∀ a : Tensor [] I64, a.item.toInt = idxDInt (v n) → Safe E R W Q init (rest a)) :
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
    (hz : IntV.SFits 32 (idxDInt (v n)))
    {rest : Tensor [] I32 → Prog α}
    (hrest : ∀ a : Tensor [] I32, a.item.toInt = idxDInt (v n) → Safe E R W Q init (rest a)) :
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

/-- The `chunk_indices` entry at a pointer advanced by `k` is in the read footprint. -/
theorem span_ci_add {d : Inst} (hv : d.varlen = true) {sg : Bool} {w : Nat} {k : IntV sg w}
    {i0 i1 : Nat} (hk : k.toInt = (ciIdx d i0 i1 : Int)) (h0 : i0 < d.NT) (h1 : i1 < 2) :
    Mem.span d.idxD (d.ci.ptr 0 + k).addr ⊆ Rs d := by
  rw [addr_ptr_add d.ci hk]
  exact (d.ci.span_sub_elems (S := ciElems d) ⟨i0, i1, h0, h1, rfl⟩).trans
    (fun x hx => Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨hv, Or.inr hx⟩))))))

/-- The `chunk_indices` entry at a pointer advanced by `k` and `k'` is in the read footprint. -/
theorem span_ci_add2 {d : Inst} (hv : d.varlen = true) {sg sg' : Bool} {w w' : Nat}
    {k : IntV sg w} {k' : IntV sg' w'} {i0 i1 : Nat}
    (hk : k.toInt + k'.toInt = (ciIdx d i0 i1 : Int)) (h0 : i0 < d.NT) (h1 : i1 < 2) :
    Mem.span d.idxD ((d.ci.ptr 0 + k) + k').addr ⊆ Rs d := by
  rw [addr_ptr_add2 d.ci hk]
  exact (d.ci.span_sub_elems (S := ciElems d) ⟨i0, i1, h0, h1, rfl⟩).trans
    (fun x hx => Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨hv, Or.inr hx⟩))))))

/-- The `cu_seqlens` entry at a pointer advanced by `k` is in the read footprint. -/
theorem span_cu_add {d : Inst} (hv : d.varlen = true) {sg : Bool} {w : Nat} {k : IntV sg w}
    {i : Nat} (hk : k.toInt = (cuIdx d i : Int)) (hi : i < d.N + 1) :
    Mem.span d.idxD (d.cu.ptr 0 + k).addr ⊆ Rs d := by
  rw [addr_ptr_add d.cu hk]
  exact (d.cu.span_sub_elems (S := cuElems d) ⟨i, hi, rfl⟩).trans
    (fun x hx => Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨hv, Or.inl hx⟩))))))

/-- The `cu_seqlens` entry at a pointer advanced by `k` and `k'` is in the read footprint. -/
theorem span_cu_add2 {d : Inst} (hv : d.varlen = true) {sg sg' : Bool} {w w' : Nat}
    {k : IntV sg w} {k' : IntV sg' w'} {i : Nat} (hk : k.toInt + k'.toInt = (cuIdx d i : Int))
    (hi : i < d.N + 1) : Mem.span d.idxD ((d.cu.ptr 0 + k) + k').addr ⊆ Rs d := by
  rw [addr_ptr_add2 d.cu hk]
  exact (d.cu.span_sub_elems (S := cuElems d) ⟨i, hi, rfl⟩).trans
    (fun x hx => Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨hv, Or.inl hx⟩))))))

end Claims.ChunkFwdO
