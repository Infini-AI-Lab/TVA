import Proof.Cfg
import TVA.Proof
import Proof.Loops

/-!
# The body after `m_t`: lines 103–133

What the walk of the tail needs: the `u` and `w` elements of a chunk are in their buffers and
disjoint, and the cells after the `u` loop are all the cells of `u`.
-/

namespace Claims.RecomputeWU

open TVA

/-- The elements of `u` of a chunk are in the buffer. -/
theorem UE_lt {d : Inst} (hd : d.ok) {s0 len it h : Nat} (hs : s0 + len ≤ nTok d) (hh : h < d.HV) :
    ∀ x ∈ UE d s0 len it h, x < d.u.len := by
  rintro x ⟨r, c, hr, hrow, hc, rfl⟩
  exact lt_of_lt_of_le (idx_lt (n := nTok d) (by omega) hh hc) hd.u_len

/-- The elements of `w` of a chunk are in the buffer. -/
theorem WE_lt {d : Inst} (hd : d.ok) {s0 len it h : Nat} (hs : s0 + len ≤ nTok d) (hh : h < d.HV) :
    ∀ x ∈ WE d s0 len it h, x < d.w.len := by
  rintro x ⟨r, c, hr, hrow, hc, rfl⟩
  exact lt_of_lt_of_le (idx_lt (n := nTok d) (by omega) hh hc) hd.w_len

/-- The `u` and `w` elements of one chunk are disjoint bytes. -/
theorem UE_WE_disjoint {d : Inst} (hd : d.ok) {s0 len it h : Nat} (hs : s0 + len ≤ nTok d)
    (hh : h < d.HV) : Disjoint (d.u.elems (UE d s0 len it h)) (d.w.elems (WE d s0 len it h)) :=
  d.u.elems_disjoint_of d.w hd.w_u.symm (UE_lt hd hs hh) (WE_lt hd hs hh)

/-- The cells after the `u` loop are all the cells of `u`. -/
theorem UInv_full {d : Inst} {init : Mem} {s0 len it h : Nat} {m : Mem}
    (hI : UInv d init s0 len it h ((d.V + 63) / 64) m) : UFull d init s0 len it h m := by
  intro i hi c hc
  refine hI.2.2 i hi c (lt_min hc ?_)
  omega

end Claims.RecomputeWU
