import Proof.Spec
import Proof.Lanes
import Proof.RowFacts
import Proof.RowOut

/-!
# The epilogue

After the last trip each valid row's state is a `RowFl` of all its keys. The epilogue divides by
`deno` (or `1.0` when it is `0`), converts to `bfloat16` and stores the tile: `Q` holds
(`row_output`).
-/

namespace Claims.ExtendAttn

open TVA

private theorem epi_divmod_inj {n t t' r r' : Nat} (hr : r < n) (hr' : r' < n)
    (h : t * n + r = t' * n + r') : t = t' ∧ r = r' := by
  have h1 : (t * n + r) / n = t := by
    rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hr]; rfl
  have h2 : (t' * n + r') / n = t' := by
    rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hr']; rfl
  have ht : t = t' := by rw [← h1, ← h2, h]
  subst ht
  exact ⟨rfl, by omega⟩

/-- `o`'s elements are distinct. -/
theorem epi_oIdx_inj {d : Inst} (hd : d.ok) {t t' h h' e e' : Nat} (ht : t < d.T)
    (ht' : t' < d.T) (hh : h < d.H) (hh' : h' < d.H) (he : e < d.D) (he' : e' < d.D)
    (heq : oIdx d t h e = oIdx d t' h' e') : t = t' ∧ h = h' ∧ e = e' := by
  simp only [oIdx] at heq
  rcases hd.o_layout with ⟨h1, h2⟩ | ⟨h1, h2⟩
  · have hs : h * d.soh + e < d.sot := by
      have : (h + 1) * d.soh ≤ d.H * d.soh := Nat.mul_le_mul_right _ hh
      rw [Nat.add_mul] at this
      omega
    have hs' : h' * d.soh + e' < d.sot := by
      have : (h' + 1) * d.soh ≤ d.H * d.soh := Nat.mul_le_mul_right _ hh'
      rw [Nat.add_mul] at this
      omega
    obtain ⟨rfl, hr⟩ := epi_divmod_inj (t := t) (t' := t') hs hs' (by linarith)
    obtain ⟨rfl, rfl⟩ := epi_divmod_inj (n := d.soh) (t := h) (t' := h') (he.trans_le h1)
      (he'.trans_le h1) hr
    exact ⟨rfl, rfl, rfl⟩
  · have hs : t * d.sot + e < d.soh := by
      have : (t + 1) * d.sot ≤ d.T * d.sot := Nat.mul_le_mul_right _ ht
      rw [Nat.add_mul] at this
      omega
    have hs' : t' * d.sot + e' < d.soh := by
      have : (t' + 1) * d.sot ≤ d.T * d.sot := Nat.mul_le_mul_right _ ht'
      rw [Nat.add_mul] at this
      omega
    obtain ⟨rfl, hr⟩ := epi_divmod_inj (t := h) (t' := h') hs hs' (by linarith)
    obtain ⟨rfl, rfl⟩ := epi_divmod_inj (n := d.sot) (t := t) (t' := t') (he.trans_le h1)
      (he'.trans_le h1) hr
    exact ⟨rfl, rfl, rfl⟩

set_option maxHeartbeats 1600000 in
/-- **One stored element is within the tolerance.** -/
theorem epi_out {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (hpre : Pre d init) {i : Nat} (hi : i < (launch d).size)
    {es K : Nat} {acc : Tensor [d.BM, d.BD] F32} {deno e_max : Tensor [d.BM] F32}
    (hE : LoopInvE d init i es K (acc, deno, e_max) init)
    (hcov : blockEnd d init i ≤ es + BN * K) (hKT : K ≤ (blockEnd d init i + BN - 1) / BN)
    (r : Fin d.BM) (e : Fin d.BD) (hv : validRow d init i r) (he : (e : Nat) < d.D)
    {o : F32} {c : BF16}
    (hdiv : P.div .binary32 (acc.get2 r e)
      (if FloatV.eq (deno.get1 r) zf32 = true then one32 else deno.get1 r) o)
    (hcvt : FloatV.NaNEq (FloatV.cvtWith .rn o) c) :
    c.isFinite = true ∧
      |c.toReal - attnRef d init (bOf d i) (hOf d i) (mOf d i * d.BM + r) e| ≤
        tolRel d.BD (tripsPre d init (bOf d i)) (tripsExt d init (bOf d i) (mOf d i * d.BM + r))
            (Xrow d init (bOf d i) (hOf d i) (mOf d i * d.BM + r)) *
          attnAbs d init (bOf d i) (hOf d i) (mOf d i * d.BM + r) e +
        tolAbs (vSum d init (bOf d i) (hOf d i) (mOf d i * d.BM + r) e) := by
  obtain ⟨hX0, hX, hKne, hcard, -, -, hT, hTe⟩ := row_facts hd hpre hi hv
  have hrow0 := hE.2 r hv
  rw [seen_end hd hpre hi hv r.isLt hcov] at hrow0
  have hBM : 0 < d.BM := r.pos
  have hTe_eq : tripsExt d init (bOf d i) (mOf d i * d.BM + r) =
      (blockEnd d init i + BN - 1) / BN := by
    unfold tripsExt blockEnd
    have : (mOf d i * d.BM + r) / d.BM = mOf d i := by
      rw [Nat.mul_comm, Nat.mul_add_div hBM, Nat.div_eq_of_lt r.isLt]; rfl
    rw [this]
  have hbd := hd.bd_le
  have hBD' : (d.BD : ℝ) ≤ 256 := by exact_mod_cast hbd
  have hd0 : 0 ≤ dlt d.BD (rowX d init i r) := by unfold dlt; have := hX0; positivity
  have hd1 : dlt d.BD (rowX d init i r) ≤ 1 / 2 := by
    unfold dlt
    have h1 : ((d.BD : ℝ) + 8) * (1 / 2 ^ 22) * rowX d init i r ≤ (256 + 8) * (1 / 2 ^ 22) * 2 ^ 12 := by
      apply mul_le_mul (mul_le_mul_of_nonneg_right (by linarith) (by norm_num)) hX hX0 (by norm_num)
    norm_num at h1 ⊢
    linarith
  have hKR : (K : ℝ) ≤ (tripsExt d init (bOf d i) (mOf d i * d.BM + r) : ℕ) := by
    exact_mod_cast hTe_eq ▸ hKT
  have hγ : g2 + tripsPre d init (bOf d i) * g1p + K * g1e ≤
      g2 + tripsPre d init (bOf d i) * g1p +
        tripsExt d init (bOf d i) (mOf d i * d.BM + r) * g1e := by
    have : (0 : ℝ) ≤ g1e := by unfold g1e; norm_num
    nlinarith
  have hrow := RowFl.mono (t' := tripsPre d init (bOf d i) + tripsExt d init (bOf d i) (mOf d i * d.BM + r))
    (γ' := g2 + tripsPre d init (bOf d i) * g1p +
        tripsExt d init (bOf d i) (mOf d i * d.BM + r) * g1e)
    (by norm_num at hX ⊢; linarith) (by exact hcard) (by omega) (by unfold tmax; omega) hγ hrow0
  have hγ0 : 0 ≤ g2 + tripsPre d init (bOf d i) * g1p +
        tripsExt d init (bOf d i) (mOf d i * d.BM + r) * g1e := by
    unfold g2 g1p g1e; positivity
  have key := row_output hP hbd hX0 hX hTe hT hKne hcard hγ0 le_rfl hrow he hdiv hcvt
  have e1 : attnRef d init (bOf d i) (hOf d i) (mOf d i * d.BM + r) e =
      wref (keys d init (bOf d i) (mOf d i * d.BM + r))
        (rowSc d init (bOf d i) (hOf d i) (mOf d i * d.BM + r))
        (rowVc d init (bOf d i) (hOf d i) e) := rfl
  have e2 : attnAbs d init (bOf d i) (hOf d i) (mOf d i * d.BM + r) e =
      wabs (keys d init (bOf d i) (mOf d i * d.BM + r))
        (rowSc d init (bOf d i) (hOf d i) (mOf d i * d.BM + r))
        (rowVc d init (bOf d i) (hOf d i) e) := rfl
  have e3 : vSum d init (bOf d i) (hOf d i) (mOf d i * d.BM + r) e =
      ∑ j ∈ keys d init (bOf d i) (mOf d i * d.BM + r), |rowVc d init (bOf d i) (hOf d i) e j| :=
    rfl
  have e4 : Xrow d init (bOf d i) (hOf d i) (mOf d i * d.BM + r) = rowX d init i r := rfl
  rw [e1, e2, e3, e4]
  exact key

/-- The offsets `offs_o` of the `o` store, as the model builds them from `Sc`. -/
def offsO (d : Inst) (s : Sc d) : Tensor [d.BM, d.BD] (QI d.cm) :=
  (s.cur_seq_extend_start_idx + (toQv d.cm (Tensor.scalar (s.cur_block_m * (IntV.ofNat d.BM : I32)))).item +
        toQv d.cm ((tl.arange 0 d.BM : Tensor [d.BM] I32).col d.BD)) *
      (toQv d.cm (Tensor.scalar (IntV.ofNat d.sot : I32))).item +
    (toQv d.cm (Tensor.scalar (s.cur_head * (IntV.ofNat d.soh : I32)))).item +
    toQv d.cm ((tl.arange 0 d.BD : Tensor [d.BD] I32).row d.BM)

/-- The pointer lane of the `o` offsets: on an enabled lane the offset is the natural index of
`o_extend[qs + m*BM + r, h, e]`, with no wrap in `qo_indptr`'s type. -/
theorem offsO_lane {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {i : Nat}
    (hi : i < (launch d).size) {s : Sc d} (hs : ScOk d init i s) (r : Fin d.BM) (e : Fin d.BD)
    (hv : validRow d init i r) (he : e.val < d.D) :
    ((offsO d s).get2 r e).toInt =
      ((oIdx d (qsOf d init (bOf d i) + (mOf d i * d.BM + r)) (hOf d i) e : Nat) : Int) := by
  obtain ⟨hb, hh, hmN⟩ := prog_range hi
  have hbm := bm_le hd
  have hnb := hd.nb_lt
  have hH := hd.H_lt
  have hsz := req_sizes hpre hb
  obtain ⟨hs1, hs2, hs3, hs4, hs5, hs6, hs7, hs8, -⟩ := hd.strides_lt
  have hTpos : 0 < d.T := by unfold validRow at hv; omega
  have hmB : mOf d i * d.BM < 2 ^ 16 * 128 := by
    have := Nat.mul_le_mul (le_of_lt (lt_of_lt_of_le hmN (le_of_lt hnb) : mOf d i < 2 ^ 16)) hbm
    omega
  have hrB : (r : Nat) < 128 := by omega
  have hBM : (IntV.ofNat d.BM : I32).toInt = d.BM := IntV.I32.toInt_ofNat (by omega)
  have h1 : (s.cur_block_m * (IntV.ofNat d.BM : I32)).toInt = ((mOf d i * d.BM : Nat) : Int) :=
    IntV.mul_ofNat hs.blk (by omega)
  have hP' : (castQ d.cm (s.cur_block_m * IntV.ofNat d.BM)).toInt = ((mOf d i * d.BM : Nat) : Int) := by
    rw [castQ_toInt]; exact h1
  have hX : ((tl.arange 0 d.BM : Tensor [d.BM] I32).get1 r).toInt = ((r : Nat) : Int) :=
    IntV.I32.toInt_tl_arange (n := d.BM) (by omega) r
  have hS0 : (IntV.ofNat d.sot : I32).toInt = ((d.sot : Nat) : Int) :=
    IntV.toInt_ofNat (by simpa using hs7)
  have hC : (s.cur_head * IntV.ofNat d.soh).toInt = ((hOf d i * d.soh : Nat) : Int) := by
    refine IntV.mul_ofNat hs.head ?_
    have := hd.heads_i32.2.2.2.1
    have h2 : hOf d i * d.soh ≤ (d.H - 1) * d.soh := Nat.mul_le_mul_right _ (by omega)
    simpa using lt_of_le_of_lt h2 this
  have hY : ((tl.arange 0 d.BD : Tensor [d.BD] I32).get1 e).toInt = ((e : Nat) : Int) :=
    IntV.I32.toInt_tl_arange (n := d.BD) (by have := hd.bd_le; omega) e
  have ht : qsOf d init (bOf d i) + mOf d i * d.BM + r < d.T := by unfold validRow at hv; omega
  have h1' : qsOf d init (bOf d i) + mOf d i * d.BM + r < 2 ^ (qoW d.cm - 1) :=
    lt_pow_qoW _ (lt_of_lt_of_le ht (le_trans hd.T_le (by norm_num)))
  have h2 := idx_fits hd (t := qsOf d init (bOf d i) + mOf d i * d.BM + r) (g := hOf d i)
    (e := e) (T' := d.T) (G := d.H) (s0 := d.sot) (s1 := d.soh) ht hh he hd.T_le hH.le hs7 hs8
    (fun hcm => (hd.cm_i32 hcm hTpos).2.2.2)
  have key := qoff_val d.cm hs.qs hP' hX hS0 hC hY h1' h2
  have e0 : (offsO d s).get2 r e =
      (s.cur_seq_extend_start_idx + (toQv d.cm (Tensor.scalar (s.cur_block_m * (IntV.ofNat d.BM : I32)))).item +
        (toQv d.cm ((tl.arange 0 d.BM : Tensor [d.BM] I32).col d.BD)).get2 r e) *
      (toQv d.cm (Tensor.scalar (IntV.ofNat d.sot : I32))).item +
      (toQv d.cm (Tensor.scalar (s.cur_head * (IntV.ofNat d.soh : I32)))).item +
      (toQv d.cm ((tl.arange 0 d.BD : Tensor [d.BD] I32).row d.BM)).get2 r e := rfl
  rw [e0, toQv_scalar_item, toQv_scalar_item, toQv_scalar_item, toQv_col_get, toQv_row_get]
  rw [key]
  simp only [oIdx]
  congr 1
  ring

end Claims.ExtendAttn
