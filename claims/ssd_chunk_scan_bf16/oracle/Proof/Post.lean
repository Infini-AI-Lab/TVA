import Proof.Footprint

/-!
# The programs' results give `Post`

Every element of `out` below `seqlen·nheads·headdim` is in the tile of the program that owns it,
and no other byte is written.
-/

namespace Claims.SsdChunkScan.Pf

open TVA

/-- Every tile element is an element of `out`'s tensor. -/
theorem W_sub {d : Inst} (hd : d.ok) {i : Nat} (hi : i < gx d * d.nmeta * d.nheads) :
    W d i ⊆ d.out.elems (outElems d) := by
  obtain ⟨hk, hh, hpm, hpn, -⟩ := decode_lt hd hi
  refine d.out.elems_mono ?_
  intro x hx
  obtain ⟨ii, jj, h1, h2, hri, hcj, hxe⟩ := tile_elem hx
  have hrow : lo d (kOf d i) ≤ rowOf d (kOf d i) (pmOf d i) ii ∧
      rowOf d (kOf d i) (pmOf d i) ii < lend d (kOf d i) := ⟨by unfold rowOf; omega, hri⟩
  have hT := (tok_of_row hd hk hrow).1
  unfold ColOk at hcj
  refine ⟨tokOf d (kOf d i) (pmOf d i) ii, hOf d i, colOf (pnOf d i) jj, hT, hh, hcj, ?_⟩
  rw [hxe]

/-- The element `(t, h, p)` of `out` lies in the tile of the program that owns it, with the tile
coordinates of its row and column. -/
theorem owner {d : Inst} (hd : d.ok) {t : Nat} (p : Nat) (ht : t < d.seqlen) (hp : p < d.headdim) :
    ∃ k pm pn ii jj : Nat, k < d.nmeta ∧ pm < nmt d ∧ pn < npn d ∧ ii < BM ∧ jj < BN ∧
      RowOk d k pm ii ∧ ColOk d pn jj ∧ tokOf d k pm ii = t ∧ colOf pn jj = p := by
  obtain ⟨k, hk, hc, hlo, hl⟩ := cover hd ht
  have hcs := cs_pos hd
  have hlc : lc d k = t / d.chunk := hc
  refine ⟨k, (t % d.chunk - lo d k) / BM, p / BN, (t % d.chunk - lo d k) % BM, p % BN, hk, ?_, ?_,
    Nat.mod_lt _ (by norm_num [BM]), Nat.mod_lt _ (by norm_num [BN]), ?_, ?_, ?_, ?_⟩
  · unfold nmt
    have := lend_le hd hk
    have := Nat.mod_lt t hcs
    simp only [BM]; clear hlc hc; generalize t % d.chunk = r at *; omega
  · unfold npn; simp only [BN]; omega
  · unfold RowOk rowOf; simp only [BM]; omega
  · unfold ColOk colOf; simp only [BN]; omega
  · unfold tokOf rowOf
    have h1 := Nat.div_add_mod t d.chunk
    rw [Nat.mul_comm] at h1
    simp only [BM]; rw [hlc]
    generalize t / d.chunk * d.chunk = q at *
    generalize t % d.chunk = r at *
    omega
  · unfold colOf; simp only [BN]; omega

end Claims.SsdChunkScan.Pf
