import Claim
import TVA.Proof
import Proof.Defs

/-!
# Footprints of the elements the program touches

The generated claim states its conditions on the view elements (`outputElems d`, `prefix_outputElems d`, ...)
and not on whole buffers. This module puts what a program of `(t, h)` touches inside those element sets (a row
of `output`, an element of `output_lse`, ...), turns the claim's per-element disjointness into disjointness of
the program's footprints, and shows that a store keeps every buffer valid (a store never removes a byte).
-/

namespace Claims.MergeAttnStates

open TVA

/-! ## A store keeps the bytes present -/

/-- If `n` bytes read back, each is present. -/
theorem readBytes_present (m : Mem) : ∀ (n : Nat) (a : Int) (bs : List Bytes.Byte), m.readBytes a n = some bs →
    ∀ x : Int, a ≤ x → x < a + n → m x ≠ none := by
  intro n
  induction n with
  | zero => intro a bs _ x h1 h2; omega
  | succ n ih =>
    intro a bs h x h1 h2
    simp only [Mem.readBytes] at h
    cases hma : m a with
    | none => simp [hma] at h
    | some b =>
      cases hr : m.readBytes (a + 1) n with
      | none => simp [hma, hr] at h
      | some bs' =>
        by_cases hxa : x = a
        · subst hxa; simp [hma]
        · exact ih (a + 1) bs' hr x (by omega) (by push_cast at h2 ⊢; omega)

/-- The bytes of an element that reads back are present. -/
theorem present_of_read {m : Mem} {d : DType} {a : Int} {v : d.Val} (h : m.read d a = some v) :
    ∀ x ∈ Mem.span d a, m x ≠ none := by
  intro x hx
  unfold Mem.read at h
  split_ifs at h with hal
  obtain ⟨bs, hbs, _⟩ := Option.map_eq_some_iff.mp h
  exact readBytes_present m d.bytes a bs hbs x hx.1 hx.2

/-- **A scalar store keeps every valid buffer valid**: the stored element reads back, and everything
outside it is as before. -/
theorem valid_after_store1 {d d' : DType} {b : Buf d} {m m' : Mem} {p : Ptr d'} {v : d'.Val}
    (hv : b.Valid m) (hread : m'.read d' p.addr = some v)
    (hfr : ∀ x, x ∉ Mem.span d' p.addr → m' x = m x) : b.Valid m' := by
  refine Buf.valid_of_agree hv fun x hx => ?_
  by_cases hs : x ∈ Mem.span d' p.addr
  · exact present_of_read hread x hs
  · rw [hfr x hs]; exact hv.2.2.2 x hx

/-! ## Rows and elements lie in the claim's element sets -/

theorem poIdx_mem_row (d : Inst) (t h j : Nat) (hj : j < d.head_size) :
    poIdx d t h j ∈ row d (poIdx d t h 0) := by
  simp only [row, poIdx, Set.mem_ofPred_eq]; omega

theorem soIdx_mem_row (d : Inst) (t h j : Nat) (hj : j < d.head_size) :
    soIdx d t h j ∈ row d (soIdx d t h 0) := by
  simp only [row, soIdx, Set.mem_ofPred_eq]; omega

/-- A row of `output` is a set of elements of the tensor `output`. -/
theorem row_o_sub (d : Inst) {t h : Nat} (ht : t < d.T) (hh : h < d.H) :
    d.output.elems (row d (oIdx d t h 0)) ⊆ d.output.elems (outputElems d) := by
  refine Buf.elems_mono _ (fun e he => ?_)
  obtain ⟨h1, h2⟩ := he
  exact ⟨t, h, e - oIdx d t h 0, ht, hh, by omega, by simp only [outputIdx, oIdx] at h1 ⊢; omega⟩

/-- A row of `prefix_output` (merged token) is a set of elements of the tensor `prefix_output`. -/
theorem row_p_sub (d : Inst) {t h : Nat} (ht : t < d.ptwc) (hh : h < d.H) :
    d.prefix_output.elems (row d (poIdx d t h 0)) ⊆ d.prefix_output.elems (prefix_outputElems d) := by
  refine Buf.elems_mono _ (fun e he => ?_)
  obtain ⟨h1, h2⟩ := he
  exact ⟨t, h, e - poIdx d t h 0, ht, hh, by omega, by simp only [prefix_outputIdx, poIdx] at h1 ⊢; omega⟩

/-- A row of `suffix_output` is a set of elements of the tensor `suffix_output`. -/
theorem row_s_sub (d : Inst) {t h : Nat} (ht : t < d.T) (hh : h < d.H) :
    d.suffix_output.elems (row d (soIdx d t h 0)) ⊆ d.suffix_output.elems (suffix_outputElems d) := by
  refine Buf.elems_mono _ (fun e he => ?_)
  obtain ⟨h1, h2⟩ := he
  exact ⟨t, h, e - soIdx d t h 0, ht, hh, by omega, by simp only [suffix_outputIdx, soIdx] at h1 ⊢; omega⟩

/-- An `output_lse` element is an element of the tensor `output_lse`. -/
theorem span_ol_sub (d : Inst) {t h : Nat} (ht : t < d.T) (hh : h < d.H) :
    Mem.span .f32 (d.output_lse.ptr (olIdx d t h : Int)).addr ⊆ d.output_lse.elems (output_lseElems d) :=
  d.output_lse.span_sub_elems (j := olIdx d t h) ⟨h, t, hh, ht, rfl⟩

/-- A `prefix_lse` element (merged token) is an element of the tensor `prefix_lse`. -/
theorem span_pl_sub (d : Inst) {t h : Nat} (ht : t < d.ptwc) (hh : h < d.H) :
    Mem.span .f32 (d.prefix_lse.ptr (plIdx d t h : Int)).addr ⊆ d.prefix_lse.elems (prefix_lseElems d) :=
  d.prefix_lse.span_sub_elems (j := plIdx d t h) ⟨h, t, hh, ht, rfl⟩

/-- A `suffix_lse` element is an element of the tensor `suffix_lse`. -/
theorem span_sl_sub (d : Inst) {t h : Nat} (ht : t < d.T) (hh : h < d.H) :
    Mem.span .f32 (d.suffix_lse.ptr (slIdx d t h : Int)).addr ⊆ d.suffix_lse.elems (suffix_lseElems d) :=
  d.suffix_lse.span_sub_elems (j := slIdx d t h) ⟨h, t, hh, ht, rfl⟩

/-! ## Disjointness of the program's own footprints -/

/-- The `output_lse` element of `(t, h)` is disjoint from the `output` row of `(t', h')`. -/
theorem disj_ol_o {d : Inst} (hd : d.ok) (ho : d.outLse = true) {t h t' h' : Nat}
    (ht : t < d.T) (hh : h < d.H) (ht' : t' < d.T) (hh' : h' < d.H) :
    Disjoint (Mem.span .f32 (d.output_lse.ptr (olIdx d t h : Int)).addr)
      (d.output.elems (row d (oIdx d t' h' 0))) :=
  ((hd.output_output_lse_disj ho).symm).mono (span_ol_sub d ht hh) (row_o_sub d ht' hh')

/-- The `output_lse` element of `(t, h)` is disjoint from the `prefix_output` row of `(t', h')`. -/
theorem disj_ol_p {d : Inst} (hd : d.ok) (ho : d.outLse = true) {t h t' h' : Nat}
    (ht : t < d.T) (hh : h < d.H) (ht' : t' < d.ptwc) (hh' : h' < d.H) :
    Disjoint (Mem.span .f32 (d.output_lse.ptr (olIdx d t h : Int)).addr)
      (d.prefix_output.elems (row d (poIdx d t' h' 0))) :=
  (hd.output_lse_prefix_output_disj ho).mono (span_ol_sub d ht hh) (row_p_sub d ht' hh')

/-- The `output_lse` element of `(t, h)` is disjoint from the `suffix_output` row of `(t', h')`. -/
theorem disj_ol_s {d : Inst} (hd : d.ok) (ho : d.outLse = true) {t h t' h' : Nat}
    (ht : t < d.T) (hh : h < d.H) (ht' : t' < d.T) (hh' : h' < d.H) :
    Disjoint (Mem.span .f32 (d.output_lse.ptr (olIdx d t h : Int)).addr)
      (d.suffix_output.elems (row d (soIdx d t' h' 0))) :=
  (hd.output_lse_suffix_output_disj ho).mono (span_ol_sub d ht hh) (row_s_sub d ht' hh')

end Claims.MergeAttnStates
