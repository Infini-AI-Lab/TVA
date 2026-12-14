import Proof.Bounds

/-!
# The loads stay outside `out`

The read footprint `R d` is the complement of the elements of `out` the launch covers. A tile or a
vector of an input whose elements lie in the input's tensor is inside it (`elems_R`, with the
generated `out_*_disj`): these are the tiles the walk loads.
-/

namespace Claims.SsdChunkScan.Pf

open TVA

theorem elem_R {d : Inst} {α : DType} {b : Buf α} {E : Set Nat} {j : Nat} (hj : j ∈ E)
    (h : Disjoint (d.out.elems (outElems d)) (b.elems E)) : b.elems {j} ⊆ R d :=
  elems_R (fun x hx => by rw [Set.mem_singleton_iff.mp hx]; exact hj) h

theorem tile_cb_R {d : Inst} (hd : d.ok) {c g : Nat} (hc : c < d.nc) (hg : g < d.ngroups) {BM BN : Nat}
    (ρ : Fin BM → Nat) (κ : Fin BN → Nat) :
    d.cb.tileAt (cbIdx d c g 0 0) d.chunk 1 ρ κ d.chunk d.chunk ⊆ R d := by
  refine elems_R (b := d.cb) (E := cbElems d) ?_ hd.out_cb_disj
  rintro x ⟨i, j, hi, hj, hx⟩
  refine ⟨c, g, ρ i, κ j, hc, hg, hi, hj, ?_⟩
  rw [hx]; unfold cbIdx _root_.Claims.SsdChunkScan.cbIdx; ring

theorem tile_x_R {d : Inst} (hd : d.ok) {t0 h M N : Nat} (hM : t0 + M ≤ d.seqlen) (hh : h < d.nheads)
    (hN : N ≤ d.headdim) {BM BN : Nat} (ρ : Fin BM → Nat) (κ : Fin BN → Nat) :
    d.x.tileAt (xIdx d t0 h 0) d.xT 1 ρ κ M N ⊆ R d := by
  refine elems_R (b := d.x) (E := xElems d) ?_ hd.out_x_disj
  rintro x ⟨i, j, hi, hj, hx⟩
  refine ⟨t0 + ρ i, h, κ j, by omega, hh, by omega, ?_⟩
  rw [hx]; unfold xIdx; ring

theorem tile_C_R {d : Inst} (hd : d.ok) {t0 g M N : Nat} (hM : t0 + M ≤ d.seqlen) (hg : g < d.ngroups)
    (hN : N ≤ d.dstate) {BM BN : Nat} (ρ : Fin BM → Nat) (κ : Fin BN → Nat) :
    d.C.tileAt (t0 * d.cT + g * d.dstate) d.cT 1 ρ κ M N ⊆ R d := by
  refine elems_R (b := d.C) (E := CElems d) ?_ hd.out_C_disj
  rintro x ⟨i, j, hi, hj, hx⟩
  refine ⟨t0 + ρ i, g, κ j, by omega, hg, by omega, ?_⟩
  rw [hx]; unfold CIdx; ring

/-- The `[dstate, headdim]` tile of the state the kernel reads. -/
theorem tile_st_R {d : Inst} (hd : d.ok) (u : Bool) (hu : u = true → d.hasInit = true) {c r h : Nat}
    (hc : u = false → c < d.nc) (hr : u = true → r < d.nreq) (hh : h < d.nheads) {BM BN : Nat}
    (ρ : Fin BM → Nat) (κ : Fin BN → Nat) :
    (stBuf d u).tileAt (stBase d u c r h) 1 d.dstate ρ κ d.dstate d.headdim ⊆ R d := by
  refine stBuf_R hd u hu ?_
  rintro x ⟨i, j, hi, hj, hx⟩
  cases u
  · refine ⟨c, h, κ j, ρ i, hc rfl, hh, hj, hi, ?_⟩
    rw [hx]; simp only [stBase, Bool.false_eq_true, ite_false]
    unfold statesIdx PN; ring
  · refine ⟨r, h, κ j, ρ i, hr rfl, hh, hj, hi, ?_⟩
    rw [hx]; simp only [stBase, ite_true]
    unfold initstIdx PN; ring

end Claims.SsdChunkScan.Pf
