import Claim
import TVA.Proof
import Proof.Inv
import Proof.Vals

/-!
# Reading the inputs

The inputs' bytes are untouched while a program runs (`Rin`), so a load returns what the initial
memory holds; and under `Vals` what it holds is a finite value of the claim's reference.
-/
namespace Claims.SsdStatePassing

open TVA Classical

/-- Elements of `states` lie in `Rin`. -/
theorem sub_Rin_states {d : Inst} {S : Set Nat} (h : S ⊆ statesElems d) :
    d.states.elems S ⊆ Rin d := fun _ hx =>
  Or.inl (Or.inl (Or.inl (Or.inl (d.states.elems_mono h hx))))

/-- Elements of `dA_cumsum` lie in `Rin`. -/
theorem sub_Rin_dA {d : Inst} {S : Set Nat} (h : S ⊆ dAElems d) :
    d.dA.elems S ⊆ Rin d := fun _ hx =>
  Or.inl (Or.inl (Or.inl (Or.inr (d.dA.elems_mono h hx))))

/-- Elements of `initial_states` lie in `Rin` (when it is passed). -/
theorem sub_Rin_initst {d : Inst} (hi : d.hasInit = true) {S : Set Nat} (h : S ⊆ initstElems d) :
    d.initst.elems S ⊆ Rin d := fun _ hx =>
  Or.inl (Or.inl (Or.inr ⟨hi, d.initst.elems_mono h hx⟩))

/-- Elements of `seq_idx` lie in `Rin`. -/
theorem sub_Rin_seqIdx {d : Inst} {S : Set Nat} (h : S ⊆ seq_idxElems d) :
    d.seq_idx.elems S ⊆ Rin d := fun _ hx =>
  Or.inl (Or.inr (d.seq_idx.elems_mono h hx))

/-- Elements of `chunk_offsets` lie in `Rin` (when it is passed). -/
theorem sub_Rin_chunkOffs {d : Inst} (hi : d.hasInit = true) {S : Set Nat}
    (h : S ⊆ chunk_offsetsElems d) : d.chunk_offsets.elems S ⊆ Rin d := fun _ hx =>
  Or.inr ⟨hi, d.chunk_offsets.elems_mono h hx⟩

/-- The bytes of an element of `states` lie in `Rin`. -/
theorem span_Rin_states {d : Inst} {j : Nat} (hj : j ∈ statesElems d) :
    Mem.span .f32 (d.states.ptr (j : Int)).addr ⊆ Rin d := fun _ hx =>
  sub_Rin_states (S := {j}) (fun _ hj' => hj' ▸ hj) (d.states.span_sub_elems (S := {j}) (Set.mem_singleton j) hx)

/-- The bytes of an element of `dA_cumsum` lie in `Rin`. -/
theorem span_Rin_dA {d : Inst} {j : Nat} (hj : j ∈ dAElems d) :
    Mem.span .f32 (d.dA.ptr (j : Int)).addr ⊆ Rin d := fun _ hx =>
  sub_Rin_dA (S := {j}) (fun _ hj' => hj' ▸ hj) (d.dA.span_sub_elems (S := {j}) (Set.mem_singleton j) hx)

/-- The bytes of an element of `seq_idx` lie in `Rin`. -/
theorem span_Rin_seqIdx {d : Inst} {j : Nat} (hj : j ∈ seq_idxElems d) :
    Mem.span .i32 (d.seq_idx.ptr (j : Int)).addr ⊆ Rin d := fun _ hx =>
  sub_Rin_seqIdx (S := {j}) (fun _ hj' => hj' ▸ hj) (d.seq_idx.span_sub_elems (S := {j}) (Set.mem_singleton j) hx)

/-- The bytes of an element of `initial_states` lie in `Rin`. -/
theorem span_Rin_initst {d : Inst} (hi : d.hasInit = true) {j : Nat} (hj : j ∈ initstElems d) :
    Mem.span .f32 (d.initst.ptr (j : Int)).addr ⊆ Rin d := fun _ hx =>
  sub_Rin_initst hi (S := {j}) (fun _ hj' => hj' ▸ hj) (d.initst.span_sub_elems (S := {j}) (Set.mem_singleton j) hx)

/-- The bytes of an element of `chunk_offsets` lie in `Rin`. -/
theorem span_Rin_chunkOffs {d : Inst} (hi : d.hasInit = true) {j : Nat} (hj : j ∈ chunk_offsetsElems d) :
    Mem.span .i32 (d.chunk_offsets.ptr (j : Int)).addr ⊆ Rin d := fun _ hx =>
  sub_Rin_chunkOffs hi (S := {j}) (fun _ hj' => hj' ▸ hj)
    (d.chunk_offsets.span_sub_elems (S := {j}) (Set.mem_singleton j) hx)

/-- A read of an input element in the running memory is the read in the initial memory. -/
theorem read_agree {d : Inst} {m₁ init : Mem} (hagree : ∀ x ∈ Rin d, m₁ x = init x) {dt : DType}
    {a : Int} (hsub : Mem.span dt a ⊆ Rin d) : m₁.read dt a = init.read dt a :=
  Mem.read_congr fun x hx => hagree x (hsub hx)

/-- An element of `states` is a finite `float32` with the reference's value `newV`. -/
theorem states_read {m₀ : Mem} {d : Inst} (hV : VV m₀ d) {c h m : Nat} (hc : c < d.nchunks)
    (hh : h < d.nheads) (hm : m < d.dim) {v : F32}
    (hr : m₀.read .f32 (d.states.ptr (stIdx d c h m : Int)).addr = some v) :
    v.isFinite = true ∧ v.toReal = newV d (vS m₀ d) c h m := by
  have e : vS m₀ d c h m = v := Buf.val_of_read hr
  have hf := hV.1.1.1 c hc h hh m hm
  rw [e] at hf
  exact ⟨hf, by unfold newV; rw [e]⟩

/-- An element of `initial_states` is a finite `float32` with the reference's value `startV`. -/
theorem init_read {m₀ : Mem} {d : Inst} (hV : VV m₀ d) (hinit : d.hasInit = true) {r h m : Nat}
    (hr : r < d.nreq) (hh : h < d.nheads) (hm : m < d.dim) {v : F32}
    (hrd : m₀.read .f32 (d.initst.ptr (inIdx d r h m : Int)).addr = some v) :
    v.isFinite = true ∧ v.toReal = startV d (vI m₀ d) r h m := by
  have e : vI m₀ d r h m = v := Buf.val_of_read hrd
  have hf := hV.1.1.2 hinit r hr h hh m hm
  rw [e] at hf
  exact ⟨hf, by unfold startV; rw [ite_eq_left hinit, e]⟩

/-- An element of `dA_cumsum` lies inside it. -/
theorem dAIdx_lt {d : Inst} {h c p : Nat} (hh : h < d.nheads) (hc : c < d.nchunks) (hp : p < d.chunk) :
    dAIdx d h c p < d.nheads * (d.nchunks * d.chunk) := by
  unfold dAIdx
  have h1 : (h + 1) * (d.nchunks * d.chunk) ≤ d.nheads * (d.nchunks * d.chunk) :=
    Nat.mul_le_mul_right _ hh
  have h2 : (c + 1) * d.chunk ≤ d.nchunks * d.chunk := Nat.mul_le_mul_right _ hc
  rw [Nat.succ_mul] at h1 h2
  omega

/-- An element of `initial_states` lies inside it. -/
theorem inIdx_lt {d : Inst} {r h m : Nat} (hr : r < d.nreq) (hh : h < d.nheads) (hm : m < d.dim) :
    inIdx d r h m < d.nreq * (d.nheads * d.dim) := by
  unfold inIdx
  have h1 : (h + 1) * d.dim ≤ d.nheads * d.dim := Nat.mul_le_mul_right _ hh
  have h2 : (r + 1) * (d.nheads * d.dim) ≤ d.nreq * (d.nheads * d.dim) := Nat.mul_le_mul_right _ hr
  rw [Nat.succ_mul] at h1 h2
  omega

end Claims.SsdStatePassing
