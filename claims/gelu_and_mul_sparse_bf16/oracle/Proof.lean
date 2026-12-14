import Claim
import TVA.Proof
import Proof.Walk

/-!
# `gelu_and_mul_sparse_bf16`: the proof

The model (`_gelu_and_mul_sparse_kernel`), the conditions (`Pre`) and the specification (`Post`)
are in `Claim.lean`. The route is `correct_of_safe`: one program (one row) of the grid at a time.

1. Footprints (`Proof.Geom`): program `t` reads row `t` of `x` (its `gate` and `up`, `R`) and
   writes row `t` of `output` (`W`); rows of distinct programs are disjoint, and `output` shares
   no byte with `x` (`hdisj`, `hRW`). The index arithmetic (`int64` row offsets, `int32` lanes),
   the mask and the pointer equalities give the `Buf.Addrs` facts of the three accesses.
2. The row's statistics (`Proof.Row*`, `Proof.Stats`): the sum along a tree of depth
   `log₂ BLOCK_SIZE` and the division by `d` (the mean), the centered lanes, the fusable sum of
   their squares and the division (the variance), `tl.sqrt`, and the `bfloat16` roundings of
   the mean, the standard deviation, its product with the multiplier and the cutoff: the
   kernel's cutoff is within `7/8·cutTol − 2^-131` of `cRef` (`stats_chain`). The variance stays
   in `tl.sqrt`'s domain because the row is not nearly constant (`RowOk`).
3. One lane (`Proof.LaneS`, `Proof.LaneG`, `Proof.LaneG2`, `Proof.LaneO`, `Proof.LaneAll`): the
   kernel's sparse gate against `max (g − cutoff) 0`; the GELU through `tl.sigmoid` (`tl.exp`
   and the division) against `geluRef` (`Proof.Gelu`: `geluRef x = x·σ(2k(x + a x³))`, which is
   `2`-Lipschitz on `[0, ∞)`); the product with `up` and the roundings; then from the kernel's
   cutoff to the exact one (`lane_comb`), and the exact zero below the band (`lane_ok`).
4. The walk (`Proof.Walk`, `safe_program`): each program is `Safe`, one `tl.*` operation at a
   time, and leaves row `t` of `output` as `Post` asks (`Qp`).
5. `main`: the launch is valid, the footprints are disjoint, and `correct_of_safe` composes the
   programs; a byte outside `output`'s written elements is in no program's footprint.
-/

namespace Claims.GeluAndMulSparse

open TVA

/-- The programs' results, together with the untouched bytes, give `Post`: the final values of
`output` are read from `fin`, each within the tolerances. -/
theorem hpost {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {fin : Mem}
    (hloc : ∀ i : Fin (launch d).size,
      ∃ m, Qp d hpre i.val m ∧ ∀ x ∈ R d i ∪ W d i, fin x = m x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ W d i) → fin x = init x) :
    Post d init fin := by
  -- row `t`'s element `j` as `fin` holds it
  have hrow : ∀ t, t < d.T → ∀ j, j < d.d → ∃ c : BF16,
      fin.read .bf16 (d.out.ptr (oidx d t j : Int)).addr = some c ∧
      c.isFinite = true ∧ |c.toReal - yRef d (xf hpre) t j| ≤ yTol d (xf hpre) t j ∧
      (gv d (xf hpre) t j ≤ cutRef d (xf hpre) t - cutTol d (xf hpre) t → c.toReal = 0) := by
    intro t ht j hj
    have ht' : t < (launch d).size := by rw [launch_size]; exact ht
    obtain ⟨m, hQ, hagree⟩ := hloc ⟨t, ht'⟩
    obtain ⟨c, hc, hrest⟩ := hQ j hj
    refine ⟨c, ?_, hrest⟩
    rw [Mem.read_congr (m₂ := m) (fun x hx => hagree x (Or.inr (span_out_W hd ht' hj hx)))]
    exact hc
  let ov : Nat → Nat → BF16 := fun t j =>
    (fin.read .bf16 (d.out.ptr (outIdx d t j)).addr).getD (FloatV.ofPat 0)
  have hov : ∀ t, t < d.T → ∀ j, j < d.d →
      fin.read .bf16 (d.out.ptr (outIdx d t j)).addr = some (ov t j) ∧
      (ov t j).isFinite = true ∧
      |(ov t j).toReal - yRef d (xf hpre) t j| ≤ yTol d (xf hpre) t j ∧
      (gv d (xf hpre) t j ≤ cutRef d (xf hpre) t - cutTol d (xf hpre) t → (ov t j).toReal = 0) := by
    intro t ht j hj
    obtain ⟨c, hc, h1, h2, h3⟩ := hrow t ht j hj
    have hc' : fin.read .bf16 (d.out.ptr (outIdx d t j)).addr = some c := hc
    have h : ov t j = c := by
      show (fin.read .bf16 (d.out.ptr (outIdx d t j)).addr).getD _ = c
      rw [hc']; rfl
    rw [h]; exact ⟨hc', h1, h2, h3⟩
  have hass := assumes hpre
  refine ⟨xf hpre, ov, fun i0 i1 h0 h1 => xf_read hpre h0 h1, fun t j ht hj => (hov t ht j hj).1,
    ⟨fun t ht j hj => ⟨⟨(hov t ht j hj).2.1, ok_yRef hass hd.m_le.1 ht hj, ok_yTol hass hd.m_le.1 ht hj,
      (hov t ht j hj).2.2.1⟩, fun hp => ⟨(hov t ht j hj).2.1, (hov t ht j hj).2.2.2 hp.2.2.2⟩⟩⟩,
    fun z hz => hfr z (not_mem_W hz)⟩

/-- **The claim.** -/
theorem main : claim.Holds := by
  intro P hP d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  refine correct_of_safe (R d) (W d) (fun i m => Qp d hpre i.val m) (launch_valid hd)
    (fun i => safe_program hd hpre hP i) (fun i j hij => hdisj hd i j hij) (fun i => hRW hd i)
    (fun fin hloc hfr => hpost hd hpre hloc hfr)

end Claims.GeluAndMulSparse
