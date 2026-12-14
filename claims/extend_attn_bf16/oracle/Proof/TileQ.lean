import Proof.Spec
import Proof.Lanes
import Proof.Facts

/-!
# The load of `q`

The `q` tile (lines 238-246): the pointers, the mask and the extent of the load, and the tile it
hands over (`QFacts`).
-/

namespace Claims.ExtendAttn

open TVA

/-- The offsets `offs_q` of the `q` load (lines 238-243), as the model builds them from `Sc`. -/
def offsQ (d : Inst) (s : Sc d) : Tensor [d.BM, d.BD] (QI d.cm) :=
  (s.cur_seq_extend_start_idx + (toQv d.cm (Tensor.scalar (s.cur_block_m * (IntV.ofNat d.BM : I32)))).item +
        toQv d.cm ((tl.arange 0 d.BM : Tensor [d.BM] I32).col d.BD)) *
      (toQv d.cm (Tensor.scalar (IntV.ofNat d.sqt : I32))).item +
    (toQv d.cm (Tensor.scalar (s.cur_head * (IntV.ofNat d.sqh : I32)))).item +
    toQv d.cm ((tl.arange 0 d.BD : Tensor [d.BD] I32).row d.BM)

/-- **The pointer lane of the `q` offsets**: on an enabled lane `(r, c)` (row inside the request's
new tokens, `c < D`) the offset `offs_q` has the natural value of the element
`[qs + m*BM + r, h, c]` of `q_extend`, with no wrap in `qo_indptr`'s type. -/
theorem offsQ_lane {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {i : Nat}
    (hi : i < (launch d).size) {s : Sc d} (hs : ScOk d init i s) (r : Fin d.BM) (c : Fin d.BD)
    (hr : validRow d init i r) (hc : c.val < d.D) :
    ((offsQ d s).get2 r c).toInt =
      ((qIdx d (qsOf d init (bOf d i) + (mOf d i * d.BM + r)) (hOf d i) c : Nat) : Int) := by
  obtain ⟨hb, hh, hm⟩ := prog_range hi
  have hnb := hd.nb_lt
  have hbm := bm_le hd
  have hbd := hd.bd_le
  obtain ⟨hsqt, hsqh, -⟩ := hd.strides_lt
  obtain ⟨hq1, -, -, -, -, -⟩ := hd.heads_i32
  obtain ⟨hT, -, -, -⟩ := req_sizes hpre hb
  have hTle := hd.T_le
  have hr' : mOf d i * d.BM + r < extOf d init (bOf d i) := hr
  have hTpos : 0 < d.T := by omega
  have hBM : (IntV.ofNat d.BM : I32).toInt = d.BM := IntV.I32.toInt_ofNat (by omega)
  have hmb : mOf d i * d.BM ≤ 2 ^ 16 * 128 := Nat.mul_le_mul (by omega) hbm
  have h1 : (s.cur_block_m * (IntV.ofNat d.BM : I32)).toInt = ((mOf d i * d.BM : Nat) : Int) :=
    IntV.mul_ofNat hs.blk (by omega)
  have hH : (s.cur_head * (IntV.ofNat d.sqh : I32)).toInt = ((hOf d i * d.sqh : Nat) : Int) :=
    IntV.I32.mul_nat hs.head (IntV.I32.toInt_ofNat hsqh) (by
      have : hOf d i * d.sqh ≤ (d.H - 1) * d.sqh := Nat.mul_le_mul_right _ (by omega)
      omega)
  have hx : ((tl.arange 0 d.BM : Tensor [d.BM] I32).get1 r).toInt = (r : Nat) :=
    IntV.I32.toInt_tl_arange (n := d.BM) (by omega) r
  have hy : ((tl.arange 0 d.BD : Tensor [d.BD] I32).get1 c).toInt = (c : Nat) :=
    IntV.I32.toInt_tl_arange (n := d.BD) (by omega) c
  have hfit := idx_fits hd (t := qsOf d init (bOf d i) + (mOf d i * d.BM + r)) (g := hOf d i)
    (e := c) (T' := d.T) (G := d.H) (s0 := d.sqt) (s1 := d.sqh) (by omega) hh hc hTle
    (by have := hd.H_lt; omega) hsqt hsqh (fun hcm => by
      have := (hd.cm_i32 hcm hTpos).1; omega)
  have hA : (qsOf d init (bOf d i) + mOf d i * d.BM + r) < 2 ^ (qoW d.cm - 1) :=
    lt_pow_qoW d.cm (by omega)
  have hpP : (castQ d.cm (s.cur_block_m * (IntV.ofNat d.BM : I32))).toInt = ((mOf d i * d.BM : Nat) : Int) := by
    rw [castQ_toInt, h1]
  have key := qoff_val d.cm (a := s.cur_seq_extend_start_idx)
    (p := castQ d.cm (s.cur_block_m * (IntV.ofNat d.BM : I32)))
    (x := (tl.arange 0 d.BM : Tensor [d.BM] I32).get1 r) (s0 := (IntV.ofNat d.sqt : I32))
    (c := s.cur_head * (IntV.ofNat d.sqh : I32)) (y := (tl.arange 0 d.BD : Tensor [d.BD] I32).get1 c)
    hs.qs hpP hx (IntV.I32.toInt_ofNat hsqt) hH hy
    hA
    (by
      have e : (qsOf d init (bOf d i) + mOf d i * d.BM + r) * d.sqt + hOf d i * d.sqh + c =
          (qsOf d init (bOf d i) + (mOf d i * d.BM + r)) * d.sqt + hOf d i * d.sqh + c := by ring
      rw [e]; exact hfit)
  have e : (offsQ d s).get2 r c =
      (s.cur_seq_extend_start_idx + (toQv d.cm (Tensor.scalar (s.cur_block_m * (IntV.ofNat d.BM : I32)))).item +
        (toQv d.cm ((tl.arange 0 d.BM : Tensor [d.BM] I32).col d.BD)).get2 r c) *
      (toQv d.cm (Tensor.scalar (IntV.ofNat d.sqt : I32))).item +
      (toQv d.cm (Tensor.scalar (s.cur_head * (IntV.ofNat d.sqh : I32)))).item +
      (toQv d.cm ((tl.arange 0 d.BD : Tensor [d.BD] I32).row d.BM)).get2 r c := rfl
  rw [e, toQv_scalar_item, toQv_scalar_item, toQv_scalar_item, toQv_col_get, toQv_row_get]
  rw [key]
  simp only [qIdx]
  push_cast
  ring_nf

end Claims.ExtendAttn
