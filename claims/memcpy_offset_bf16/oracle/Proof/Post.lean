import Proof.Walk

/-!
# `memcpy_offset_bf16`: footprints and the specification

The programs' destination sets are disjoint (distinct blocks), lie in `dst`'s view, and no read
footprint meets a write footprint (the generated `*_disj`). Every element `(r, c)` of a copied row
is the flat element `j = r · cs + c < N` of program `j / 8192`, whose `Q` gives it.
-/

namespace Claims.MemcpyOffset

open TVA Block

/-- `j < s · cs` splits into a row below `s` and a column below `cs`. -/
theorem split_j {s cs j : Nat} (h : j < s * cs) :
    j / cs < s ∧ j % cs < cs ∧ j = j / cs * cs + j % cs := by
  have hcs : 0 < cs := by
    rcases Nat.eq_zero_or_pos cs with h0 | h0
    · subst h0; simp at h
    · exact h0
  refine ⟨(Nat.div_lt_iff_lt_mul hcs).mpr h, Nat.mod_lt _ hcs, ?_⟩
  rw [Nat.mul_comm]; exact (Nat.div_add_mod j cs).symm

/-- A row below `s` and a column below `cs` give an element below `s · cs`. -/
theorem join_j {s cs r c : Nat} (hr : r < s) (hc : c < cs) : r * cs + c < s * cs := by
  have := Nat.mul_le_mul_right cs (Nat.succ_le_of_lt hr)
  rw [Nat.succ_mul] at this
  omega

theorem dstSet_sub {d : Inst} {init : Mem} (hv : Vals d init) (p : Nat) : dstSet d init p ⊆ dstElems d := by
  rintro _ ⟨j, hj, rfl⟩
  obtain ⟨i0, i1, h0, h1, he⟩ := rowcol (bounds hv hj.2.2).2.1
  exact ⟨i0, i1, h0, h1, he⟩

theorem srcSet_sub {d : Inst} {init : Mem} (hv : Vals d init) (p : Nat) : srcSet d init p ⊆ srcElems d := by
  rintro _ ⟨j, hj, rfl⟩
  obtain ⟨i0, i1, h0, h1, he⟩ := rowcol (bounds hv hj.2.2).1
  exact ⟨i0, i1, h0, h1, he⟩

/-- No program writes what any program reads. -/
theorem W_R {d : Inst} (hd : d.ok) {init : Mem} (hv : Vals d init) (p q : Nat) :
    Disjoint (W d init p) (R d init q) := by
  have hW : W d init p ⊆ d.dst.elems (dstElems d) := d.dst.elems_mono (dstSet_sub hv p)
  refine Disjoint.union_right (Disjoint.union_right ?_ ?_) ?_
  · exact hd.dst_offset_disj.mono hW (d.offset.elems_mono fun _ h => show _ ∈ offsetElems d from ⟨0, by norm_num, h⟩)
  · exact hd.dst_sz_disj.mono hW (d.sz.elems_mono fun _ h => show _ ∈ szElems d from ⟨0, by norm_num, h⟩)
  · exact hd.dst_src_disj.mono hW (d.src.elems_mono (srcSet_sub hv q))

/-- Distinct programs write distinct elements. -/
theorem W_W {d : Inst} {init : Mem} {p q : Nat} (hpq : p ≠ q) :
    Disjoint (W d init p) (W d init q) := by
  refine d.dst.elems_disjoint (Set.disjoint_left.mpr ?_)
  rintro _ ⟨j, hj, rfl⟩ ⟨j', hj', he⟩
  have : j = j' := Nat.add_left_cancel he
  subst this
  exact hpq (tile_unique hj hj')

/-- The elements a program writes are elements the claim lets the launch write. -/
theorem dstSet_writes {d : Inst} {init : Mem} (hv : Vals d init) (p : Nat) :
    dstSet d init p ⊆ dstWrites d (fun i => Buf.val init d.sz i) (fun i => Buf.val init d.offset i) := by
  rintro _ ⟨j, hj, rfl⟩
  have hjN : j < N d init := hj.2.2
  have hs0 : 0 < szV d init := by
    by_contra h
    have : (szV d init).toNat = 0 := by omega
    simp only [N, this, Nat.zero_mul] at hjN
    omega
  have es : szV d init = (szV d init).toNat := by omega
  obtain ⟨hr, hc, hjeq⟩ := split_j (show j < (szV d init).toNat * d.chunk_size from hjN)
  have hrz : ((j / d.chunk_size : Nat) : ℤ) < sdtInt (Buf.val init d.sz 0) := by
    show _ < szV d init
    omega
  cases hm : d.offset_src
  · obtain ⟨-, h2⟩ := hv.fit_dst hs0 hm
    right
    refine ⟨j / d.chunk_size, j % d.chunk_size, by omega, hc, ⟨by simp [hm], hrz⟩, ?_⟩
    simp only [dso, hm, Bool.false_eq_true, ↓reduceIte, O, dstIdx]
    show (offV d init).toNat * d.chunk_size + j = ((offV d init).toNat + j / d.chunk_size) * d.chunk_size + j % d.chunk_size
    rw [Nat.add_mul]; omega
  · obtain ⟨-, h2⟩ := hv.fit_src hs0 hm
    left
    refine ⟨j / d.chunk_size, j % d.chunk_size, by omega, hc, ⟨hm, hrz⟩, ?_⟩
    simp only [dso, hm, ↓reduceIte, Nat.zero_add, dstIdx]
    exact hjeq

/-- `dst` is still valid at the end: each of its bytes is unchanged or written by a program. -/
theorem dst_valid_fin {d : Inst} {init fin : Mem} (hvd : d.dst.Valid init)
    (hloc : ∀ i : Fin (launch d).size, ∃ m, Q d init i m ∧ ∀ x ∈ R d init i ∪ W d init i, fin x = m x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ W d init i) → fin x = init x) :
    d.dst.Valid fin := by
  refine Buf.valid_of_agree hvd fun x hx => ?_
  have h0 := hvd.2.2.2 x hx
  by_cases hw : ∃ i : Fin (launch d).size, x ∈ W d init i
  · obtain ⟨i, hi⟩ := hw
    obtain ⟨m, ⟨-, hpres⟩, hag⟩ := hloc i
    rw [hag x (Or.inr hi)]
    exact hpres x h0
  · rw [hfr x fun i hi => hw ⟨i, hi⟩]
    exact h0

end Claims.MemcpyOffset
