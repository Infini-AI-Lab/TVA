import Proof.Post
import Proof.PreFacts

/-!
# From the tiles to the generated `Post`

`post_of_tiles`: the tiles' results (`Qt`: every element of `out` holds a `bfloat16` value, within
`tol` of `yRef` when the values are covered) give the generated `Post`, whose value functions are
the initial memory's reads.
-/

namespace Claims.SsdChunkScan.Pf

open TVA

/-! ## The value functions of the initial memory -/

noncomputable def f32At (m : Mem) (b : Buf .f32) (i : Nat) : F32 := (m.read .f32 (b.ptr (i : Int)).addr).getD default
noncomputable def bf16At (m : Mem) (b : Buf .bf16) (i : Nat) : BF16 := (m.read .bf16 (b.ptr (i : Int)).addr).getD default

theorem read_f32At {b : Buf .f32} {m : Mem} (hv : b.Valid m) {i : Nat} (hi : i < b.len) :
    m.read .f32 (b.ptr (i : Int)).addr = some (f32At m b i) := by
  obtain ⟨v, hv'⟩ := b.read_some hv hi
  unfold f32At; rw [hv']; rfl

theorem read_bf16At {b : Buf .bf16} {m : Mem} (hv : b.Valid m) {i : Nat} (hi : i < b.len) :
    m.read .bf16 (b.ptr (i : Int)).addr = some (bf16At m b i) := by
  obtain ⟨v, hv'⟩ := b.read_some hv hi
  unfold bf16At; rw [hv']; rfl

theorem valF_at {b : Buf .f32} {m : Mem} (hv : b.Valid m) {i : Nat} (hi : i < b.len) :
    ((valF m b i : ℚ) : ℝ) = (f32At m b i).toReal := by
  unfold valF; rw [read_f32At hv hi]; rfl

theorem valB_at {b : Buf .bf16} {m : Mem} (hv : b.Valid m) {i : Nat} (hi : i < b.len) :
    ((valB m b i : ℚ) : ℝ) = (bf16At m b i).toReal := by
  unfold valB rdB; rw [read_bf16At hv hi]; rfl

end Claims.SsdChunkScan.Pf

namespace Claims.SsdChunkScan

open TVA

/-! ## The generated defs on the initial memory's value functions -/

/-- What the bridge needs of the inputs: the buffers are valid. -/
structure InOk (d : Inst) (m : Mem) : Prop where
  hd : d.ok
  hvcb : d.cb.Valid m
  hvx : d.x.Valid m
  hvdt : d.dt.Valid m
  hvdA : d.dA.Valid m
  hvC : d.C.Valid m
  hvst : d.states.Valid m
  hvD : d.D.Valid m
  hvin : d.hasInit = true → d.initst.Valid m

noncomputable def cbV (d : Inst) (m : Mem) (c g i j : Nat) : F32 := Pf.f32At m d.cb (cbIdx d c g i j)
noncomputable def xV (d : Inst) (m : Mem) (s h p : Nat) : BF16 := Pf.bf16At m d.x (xIdx d s h p)
noncomputable def dtV (d : Inst) (m : Mem) (h c i : Nat) : F32 := Pf.f32At m d.dt (dtIdx d h c i)
noncomputable def dAV (d : Inst) (m : Mem) (h c i : Nat) : F32 := Pf.f32At m d.dA (dAIdx d h c i)
noncomputable def CV (d : Inst) (m : Mem) (t g n : Nat) : BF16 := Pf.bf16At m d.C (CIdx d t g n)
noncomputable def stV (d : Inst) (m : Mem) (c h p n : Nat) : F32 := Pf.f32At m d.states (statesIdx d c h p n)
noncomputable def DV (d : Inst) (m : Mem) (h : Nat) : BF16 := Pf.bf16At m d.D (DIdx d h)
noncomputable def inV (d : Inst) (m : Mem) (r h p n : Nat) : F32 := Pf.f32At m d.initst (initstIdx d r h p n)

theorem chk_lt {d : Inst} (hd : d.ok) {t : Nat} (ht : t < d.seqlen) : chk d t < d.nc := by
  have hcs := Pf.geom_cs_pos hd
  refine (Pf.geom_lt_nc hd hcs).2 ?_
  unfold chk; have := Nat.div_mul_le_self t d.chunk; omega

theorem xv_br {d : Inst} {m : Mem} (I : InOk d m) {s h p : Nat} (hs : s < d.seqlen) (hh : h < d.nheads)
    (hp : p < d.headdim) : Pf.xv m d s h p = xv d (xV d m) s h p := by
  unfold Pf.xv xv xV; exact Pf.valB_at I.hvx (I.hd.x_fits s h p hs hh hp)

theorem Cv_br {d : Inst} {m : Mem} (I : InOk d m) {t g n : Nat} (ht : t < d.seqlen) (hg : g < d.ngroups)
    (hn : n < d.dstate) : Pf.Cv m d t g n = Cv d (CV d m) t g n := by
  unfold Pf.Cv Cv CV; rw [Pf.cIdx_gen]; exact Pf.valB_at I.hvC (I.hd.C_fits t g n ht hg hn)

theorem dAv_br {d : Inst} {m : Mem} (I : InOk d m) {h c i : Nat} (hh : h < d.nheads) (hc : c < d.nc)
    (hi : i < d.chunk) : Pf.dAv m d h c i = dAv d (dAV d m) h c i := by
  unfold Pf.dAv dAv dAV; exact Pf.valF_at I.hvdA (I.hd.dA_fits h c i hh hc hi)

theorem dtv_br {d : Inst} {m : Mem} (I : InOk d m) {h c i : Nat} (hh : h < d.nheads) (hc : c < d.nc)
    (hi : i < d.chunk) : Pf.dtv m d h c i = dtv d (dtV d m) h c i := by
  unfold Pf.dtv dtv dtV; exact Pf.valF_at I.hvdt (I.hd.dt_fits h c i hh hc hi)

theorem Dv_br {d : Inst} {m : Mem} (I : InOk d m) {h : Nat} (hh : h < d.nheads) :
    Pf.Dv m d h = Dv d (DV d m) h := by
  unfold Pf.Dv Dv DV; exact Pf.valB_at I.hvD (I.hd.D_fits h hh)

theorem cbv_br {d : Inst} {m : Mem} (I : InOk d m) {c g i j : Nat} (hc : c < d.nc) (hg : g < d.ngroups)
    (hi : i < d.chunk) (hj : j < d.chunk) : Pf.cbv m d c g i j = cbv d (cbV d m) c g i j := by
  unfold Pf.cbv cbv cbV; rw [Pf.cbIdx_gen]; exact Pf.valF_at I.hvcb (I.hd.cb_fits c g i j hc hg hi hj)

theorem fromInit_iff (d : Inst) (t : Nat) : Pf.fromInit d t = true ↔ fromInit d t := by
  simp [Pf.fromInit, fromInit]

theorem gated_iff (d : Inst) (t : Nat) : Pf.gated d t = true ↔ gated d t := by
  simp [Pf.gated, gated, ← fromInit_iff]

theorem Sv_br {d : Inst} {m : Mem} (I : InOk d m) {t h p n : Nat} (ht : t < d.seqlen) (hh : h < d.nheads)
    (hp : p < d.headdim) (hn : n < d.dstate) : Pf.Sv m d t h p n = Sv d (stV d m) (inV d m) t h p n := by
  have hd := I.hd
  unfold Pf.Sv Sv
  by_cases hf : fromInit d t
  · have hf' : Pf.fromInit d t = true := (fromInit_iff d t).2 hf
    rw [if_pos hf', if_pos hf]
    by_cases hI : d.hasInit = true
    · have h1 : (if d.hasInit then (1 : ℝ) else 0) = 1 := by simp [hI]
      simp only [hI, if_true]
      rw [Pf.inIdx_gen]
      exact Pf.valF_at (I.hvin hI) (hd.initst_fits hI _ h p n (Pf.reqOf_spec hd ht).1 hh hp hn)
    · simp [hI]
  · have hf' : ¬ Pf.fromInit d t = true := fun h' => hf ((fromInit_iff d t).1 h')
    rw [if_neg hf', if_neg hf, Pf.stIdx_gen]
    exact Pf.valF_at I.hvst (hd.states_fits _ h p n (chk_lt hd ht) hh hp hn)

theorem SvL_br {d : Inst} {m : Mem} (I : InOk d m) {t h p n : Nat} (ht : t < d.seqlen) (hh : h < d.nheads)
    (hp : p < d.headdim) (hn : n < d.dstate) : Pf.SvL m d t h p n = SvL d (stV d m) (inV d m) t h p n := by
  have hd := I.hd
  unfold Pf.SvL SvL
  by_cases hg : gated d t
  · rw [if_pos ((gated_iff d t).2 hg), if_pos hg, Pf.stIdx_gen]
    exact Pf.valF_at I.hvst (hd.states_fits _ h p n (chk_lt hd ht) hh hp hn)
  · rw [if_neg (fun h' => hg ((gated_iff d t).1 h')), if_neg hg]
    exact Sv_br I ht hh hp hn

theorem tmod_lt (d : Inst) (hd : d.ok) (t : Nat) : t % d.chunk < d.chunk := Nat.mod_lt _ (Pf.geom_cs_pos hd)

theorem sidx {d : Inst} (hd : d.ok) {t s : Nat} (hs1 : chk d t * d.chunk ≤ s) (hs2 : s ≤ t) :
    s - chk d t * d.chunk < d.chunk ∧ Int.toNat ((s : ℤ) - ((chk d t * d.chunk : ℕ) : ℤ)) = s - chk d t * d.chunk := by
  have hcs := Pf.geom_cs_pos hd
  have h1 := Nat.div_add_mod t d.chunk
  have h2 := Nat.mod_lt t hcs
  unfold chk at *
  rw [Nat.mul_comm] at h1
  constructor <;> omega

theorem lTok_ge_chk {d : Inst} (t : Nat) : chk d t * d.chunk ≤ lTok d t := by
  unfold lTok; exact le_max_left _ _

theorem lOff_eq {d : Inst} (hd : d.ok) {t : Nat} (ht : t < d.seqlen) : Pf.lOff d t = lOff d t := by
  have := Pf.lTok_le hd ht
  have := lTok_ge_chk (d := d) t
  unfold Pf.lOff lOff; omega

theorem dSt_br {d : Inst} {m : Mem} (I : InOk d m) {t h : Nat} (ht : t < d.seqlen) (hh : h < d.nheads) :
    Pf.dSt m d t h = dSt d (dAV d m) t h := by
  have hd := I.hd
  unfold Pf.dSt dSt
  rw [dAv_br I hh (chk_lt hd ht) (tmod_lt d hd t), lOff_eq hd ht]
  by_cases h0 : 0 < lOff d t
  · rw [if_pos h0, if_pos h0]
    have hlt : lOff d t < d.chunk := by
      have := Pf.lTok_le hd ht
      have h1 := Nat.div_add_mod t d.chunk
      have h2 := Nat.mod_lt t (Pf.geom_cs_pos hd)
      unfold lOff chk at *; rw [Nat.mul_comm] at h1; omega
    have e : Int.toNat ((lOff d t : ℤ) - 1) = lOff d t - 1 := by omega
    rw [e, dAv_br I hh (chk_lt hd ht) (by omega)]
  · rw [if_neg h0, if_neg h0]

theorem dS_br {d : Inst} {m : Mem} (I : InOk d m) {t h s : Nat} (ht : t < d.seqlen) (hh : h < d.nheads)
    (hs1 : chk d t * d.chunk ≤ s) (hs2 : s ≤ t) : Pf.dS m d t h s = dS d (dAV d m) t h s := by
  have hd := I.hd
  obtain ⟨hlt, he⟩ := sidx hd hs1 hs2
  unfold Pf.dS dS
  rw [dAv_br I hh (chk_lt hd ht) (tmod_lt d hd t), he, dAv_br I hh (chk_lt hd ht) hlt]

theorem cbTS_br {d : Inst} {m : Mem} (I : InOk d m) {t h s : Nat} (ht : t < d.seqlen) (hh : h < d.nheads)
    (hs1 : chk d t * d.chunk ≤ s) (hs2 : s ≤ t) : Pf.cbTS m d t h s = cbTS d (cbV d m) t h s := by
  have hd := I.hd
  obtain ⟨hlt, he⟩ := sidx hd hs1 hs2
  unfold Pf.cbTS cbTS
  rw [he, cbv_br I (chk_lt hd ht) (Pf.grp_lt hd hh) (tmod_lt d hd t) hlt]
  rfl

theorem dtS_br {d : Inst} {m : Mem} (I : InOk d m) {t h s : Nat} (ht : t < d.seqlen) (hh : h < d.nheads)
    (hs1 : chk d t * d.chunk ≤ s) (hs2 : s ≤ t) : Pf.dtS m d t h s = dtS d (dtV d m) t h s := by
  have hd := I.hd
  obtain ⟨hlt, he⟩ := sidx hd hs1 hs2
  unfold Pf.dtS dtS
  rw [he, dtv_br I hh (chk_lt hd ht) hlt]

theorem sig_br {d : Inst} {m : Mem} (I : InOk d m) {t h p : Nat} (ht : t < d.seqlen) (hh : h < d.nheads)
    (hp : p < d.headdim) : Pf.sig m d t h p = sig d (CV d m) (stV d m) (inV d m) t h p := by
  unfold Pf.sig sig
  refine Finset.sum_congr rfl (fun n hn => ?_)
  have hn' : n < d.dstate := Finset.mem_range.1 hn
  rw [Cv_br I ht (Pf.grp_lt I.hd hh) hn', Sv_br I ht hh hp hn']
  rfl

theorem wTS_br {d : Inst} {m : Mem} (I : InOk d m) {t h s : Nat} (ht : t < d.seqlen) (hh : h < d.nheads)
    (hs1 : chk d t * d.chunk ≤ s) (hs2 : s ≤ t) :
    Pf.wTS m d t h s = wTS d (cbV d m) (dtV d m) (dAV d m) t h s := by
  unfold Pf.wTS wTS
  rw [cbTS_br I ht hh hs1 hs2, dS_br I ht hh hs1 hs2, dtS_br I ht hh hs1 hs2]

theorem yRef_br {d : Inst} {m : Mem} (I : InOk d m) {t h p : Nat} (ht : t < d.seqlen) (hh : h < d.nheads)
    (hp : p < d.headdim) :
    Pf.yRef m d t h p = yRef d (cbV d m) (xV d m) (dtV d m) (dAV d m) (CV d m) (stV d m) (DV d m) (inV d m) t h p := by
  unfold Pf.yRef yRef
  rw [dSt_br I ht hh, sig_br I ht hh hp, Dv_br I hh, xv_br I ht hh hp]
  have : ∑ s ∈ Pf.toks d t, Pf.wTS m d t h s * Pf.xv m d s h p =
      ∑ s ∈ Finset.Ico (lTok d t) (t + 1), wTS d (cbV d m) (dtV d m) (dAV d m) t h s * xv d (xV d m) s h p := by
    unfold Pf.toks
    refine Finset.sum_congr rfl (fun s hs => ?_)
    rw [Finset.mem_Ico] at hs
    have := lTok_ge_chk (d := d) t
    rw [wTS_br I ht hh (by omega) (by omega), xv_br I (by omega) hh hp]
  rw [this]

theorem dErrSt_br {d : Inst} {m : Mem} (I : InOk d m) {t h : Nat} (ht : t < d.seqlen) (hh : h < d.nheads) :
    Pf.dErrSt m d t h = dErrSt d (dAV d m) t h := by
  unfold Pf.dErrSt dErrSt; rw [lOff_eq I.hd ht, dSt_br I ht hh]; rfl

theorem dErrS_br {d : Inst} {m : Mem} (I : InOk d m) {t h s : Nat} (ht : t < d.seqlen) (hh : h < d.nheads)
    (hs1 : chk d t * d.chunk ≤ s) (hs2 : s ≤ t) : Pf.dErrS m d t h s = dErrS d (dAV d m) t h s := by
  unfold Pf.dErrS dErrS; rw [dS_br I ht hh hs1 hs2]; rfl

theorem mSig_br {d : Inst} {m : Mem} (I : InOk d m) {t h p : Nat} (ht : t < d.seqlen) (hh : h < d.nheads)
    (hp : p < d.headdim) : Pf.mSig m d t h p = mSig d (CV d m) (stV d m) (inV d m) t h p := by
  unfold Pf.mSig mSig
  refine Finset.sum_congr rfl (fun n hn => ?_)
  have hn' : n < d.dstate := Finset.mem_range.1 hn
  rw [Cv_br I ht (Pf.grp_lt I.hd hh) hn', Sv_br I ht hh hp hn']; rfl

theorem cSum_br {d : Inst} {m : Mem} (I : InOk d m) {t h : Nat} (ht : t < d.seqlen) (hh : h < d.nheads) :
    Pf.cSum m d t h = cSum d (CV d m) t h := by
  unfold Pf.cSum cSum
  refine Finset.sum_congr rfl (fun n hn => ?_)
  rw [Cv_br I ht (Pf.grp_lt I.hd hh) (Finset.mem_range.1 hn)]; rfl

theorem lSig_br {d : Inst} {m : Mem} (I : InOk d m) {t h p : Nat} (ht : t < d.seqlen) (hh : h < d.nheads)
    (hp : p < d.headdim) : Pf.lSig m d t h p = lSig d (CV d m) (stV d m) (inV d m) t h p := by
  unfold Pf.lSig lSig
  refine Finset.sum_congr rfl (fun n hn => ?_)
  have hn' : n < d.dstate := Finset.mem_range.1 hn
  rw [Cv_br I ht (Pf.grp_lt I.hd hh) hn', Sv_br I ht hh hp hn']; rfl

theorem lSigL_br {d : Inst} {m : Mem} (I : InOk d m) {t h p : Nat} (ht : t < d.seqlen) (hh : h < d.nheads)
    (hp : p < d.headdim) : Pf.lSigL m d t h p = lSigL d (CV d m) (stV d m) (inV d m) t h p := by
  unfold Pf.lSigL lSigL
  refine Finset.sum_congr rfl (fun n hn => ?_)
  have hn' : n < d.dstate := Finset.mem_range.1 hn
  rw [Cv_br I ht (Pf.grp_lt I.hd hh) hn', SvL_br I ht hh hp hn']; rfl

theorem eSig_br {d : Inst} {m : Mem} (I : InOk d m) {t h p : Nat} (ht : t < d.seqlen) (hh : h < d.nheads)
    (hp : p < d.headdim) : Pf.eSig m d t h p = eSig d (CV d m) (stV d m) (inV d m) t h p := by
  unfold Pf.eSig eSig
  rw [mSig_br I ht hh hp, cSum_br I ht hh, lSig_br I ht hh hp]; rfl

theorem eSt_br {d : Inst} {m : Mem} (I : InOk d m) {t h : Nat} (ht : t < d.seqlen) (hh : h < d.nheads) :
    Pf.eSt m d t h = eSt d (dAV d m) t h := by
  unfold Pf.eSt eSt; rw [dSt_br I ht hh, dErrSt_br I ht hh]; rfl

theorem hSt_br {d : Inst} {m : Mem} (I : InOk d m) {t h : Nat} (ht : t < d.seqlen) (hh : h < d.nheads) :
    Pf.hSt m d t h = hSt d (dAV d m) t h := by
  unfold Pf.hSt hSt; rw [dSt_br I ht hh, dErrSt_br I ht hh]; rfl

theorem aSig_br {d : Inst} {m : Mem} (I : InOk d m) {t h p : Nat} (ht : t < d.seqlen) (hh : h < d.nheads)
    (hp : p < d.headdim) :
    Pf.aSig m d t h p = aSig d (dAV d m) (CV d m) (stV d m) (inV d m) t h p := by
  unfold Pf.aSig aSig
  rw [mSig_br I ht hh hp, eSig_br I ht hh hp, hSt_br I ht hh]; rfl

theorem wMag_br {d : Inst} {m : Mem} (I : InOk d m) {t h s : Nat} (ht : t < d.seqlen) (hh : h < d.nheads)
    (hs1 : chk d t * d.chunk ≤ s) (hs2 : s ≤ t) :
    Pf.wMag m d t h s = wMag d (cbV d m) (dtV d m) (dAV d m) t h s := by
  unfold Pf.wMag wMag
  rw [cbTS_br I ht hh hs1 hs2, dS_br I ht hh hs1 hs2, dErrS_br I ht hh hs1 hs2, dtS_br I ht hh hs1 hs2]; rfl

theorem wAbs_br {d : Inst} {m : Mem} (I : InOk d m) {t h s : Nat} (ht : t < d.seqlen) (hh : h < d.nheads)
    (hs1 : chk d t * d.chunk ≤ s) (hs2 : s ≤ t) : Pf.wAbs m d t h s = wAbs d (dtV d m) t h s := by
  unfold Pf.wAbs wAbs; rw [dtS_br I ht hh hs1 hs2]

theorem wHat_br {d : Inst} {m : Mem} (I : InOk d m) {t h s : Nat} (ht : t < d.seqlen) (hh : h < d.nheads)
    (hs1 : chk d t * d.chunk ≤ s) (hs2 : s ≤ t) :
    Pf.wHat m d t h s = wHat d (cbV d m) (dtV d m) (dAV d m) t h s := by
  unfold Pf.wHat wHat; rw [wMag_br I ht hh hs1 hs2, wAbs_br I ht hh hs1 hs2]; rfl

theorem mW_br {d : Inst} {m : Mem} (I : InOk d m) {t h p : Nat} (ht : t < d.seqlen) (hh : h < d.nheads)
    (hp : p < d.headdim) :
    Pf.mW m d t h p = mW d (cbV d m) (xV d m) (dtV d m) (dAV d m) t h p := by
  unfold Pf.mW mW Pf.toks
  refine Finset.sum_congr rfl (fun s hs => ?_)
  rw [Finset.mem_Ico] at hs
  have := lTok_ge_chk (d := d) t
  rw [wHat_br I ht hh (by omega) (by omega), xv_br I (by omega) hh hp]

theorem lW_br {d : Inst} {m : Mem} (I : InOk d m) {t h p : Nat} (ht : t < d.seqlen) (hh : h < d.nheads)
    (hp : p < d.headdim) :
    Pf.lW m d t h p = lW d (cbV d m) (xV d m) (dtV d m) (dAV d m) t h p := by
  unfold Pf.lW lW Pf.toks
  refine Finset.sum_congr rfl (fun s hs => ?_)
  rw [Finset.mem_Ico] at hs
  have := lTok_ge_chk (d := d) t
  rw [wHat_br I ht hh (by omega) (by omega), xv_br I (by omega) hh hp]; rfl

theorem nIt_eq (d : Inst) : Pf.nIt d = nIt d := rfl

theorem errDot_br {d : Inst} {m : Mem} (I : InOk d m) {t h p : Nat} (ht : t < d.seqlen) (hh : h < d.nheads)
    (hp : p < d.headdim) :
    Pf.errDot m d t h p = errDot d (cbV d m) (xV d m) (dtV d m) (dAV d m) (CV d m) (stV d m) (inV d m) t h p := by
  unfold Pf.errDot errDot
  rw [aSig_br I ht hh hp, lW_br I ht hh hp, nIt_eq]; push_cast; rfl

theorem aAcc_br {d : Inst} {m : Mem} (I : InOk d m) {t h p : Nat} (ht : t < d.seqlen) (hh : h < d.nheads)
    (hp : p < d.headdim) :
    Pf.aAcc m d t h p = aAcc d (cbV d m) (xV d m) (dtV d m) (dAV d m) (CV d m) (stV d m) (inV d m) t h p := by
  unfold Pf.aAcc aAcc
  rw [aSig_br I ht hh hp, mW_br I ht hh hp, errDot_br I ht hh hp]

theorem mag_br {d : Inst} {m : Mem} (I : InOk d m) {t h p : Nat} (ht : t < d.seqlen) (hh : h < d.nheads)
    (hp : p < d.headdim) :
    Pf.mag m d t h p = mag d (cbV d m) (xV d m) (dtV d m) (dAV d m) (CV d m) (stV d m) (DV d m) (inV d m) t h p := by
  unfold Pf.mag mag
  rw [yRef_br I ht hh hp, hSt_br I ht hh, lSig_br I ht hh hp, lW_br I ht hh hp]

theorem expErr_br {d : Inst} {m : Mem} (I : InOk d m) {t h p : Nat} (ht : t < d.seqlen) (hh : h < d.nheads)
    (hp : p < d.headdim) :
    Pf.expErr m d t h p = expErr d (cbV d m) (xV d m) (dtV d m) (dAV d m) (CV d m) (stV d m) (inV d m) t h p := by
  unfold Pf.expErr expErr Pf.toks
  rw [mSig_br I ht hh hp, eSt_br I ht hh]
  congr 1
  refine Finset.sum_congr rfl (fun s hs => ?_)
  rw [Finset.mem_Ico] at hs
  have := lTok_ge_chk (d := d) t
  rw [cbTS_br I ht hh (by omega) (by omega), dtS_br I ht hh (by omega) (by omega),
    dS_br I ht hh (by omega) (by omega), dErrS_br I ht hh (by omega) (by omega),
    wAbs_br I ht hh (by omega) (by omega), xv_br I (by omega) hh hp]; rfl

theorem tol_br {d : Inst} {m : Mem} (I : InOk d m) {t h p : Nat} (ht : t < d.seqlen) (hh : h < d.nheads)
    (hp : p < d.headdim) :
    Pf.tol m d t h p = tol d (cbV d m) (xV d m) (dtV d m) (dAV d m) (CV d m) (stV d m) (DV d m) (inV d m) t h p := by
  unfold Pf.tol tol
  rw [mag_br I ht hh hp, expErr_br I ht hh hp, hSt_br I ht hh, nIt_eq]; push_cast; rfl

theorem kLo_le {d : Inst} (t : Nat) : kLo d t ≤ lTok d t := by
  unfold kLo; split_ifs
  · exact le_rfl
  · exact lTok_ge_chk t

/-- The finiteness the reference and the tolerance read follows from `vals`. -/
theorem oks_of_vals {d : Inst} (hd : d.ok) {cb : Nat → Nat → Nat → Nat → F32} {x : Nat → Nat → Nat → BF16}
    {dt dA : Nat → Nat → Nat → F32} {C : Nat → Nat → Nat → BF16}
    {states : Nat → Nat → Nat → Nat → F32} {D : Nat → BF16} {initst : Nat → Nat → Nat → Nat → F32}
    (hv : vals d cb x dt dA C states D initst) {t h p : Nat} (ht : t < d.seqlen) (hh : h < d.nheads)
    (hp : p < d.headdim) :
    yRef_ok d cb x dt dA C states D initst t h p ∧ tol_ok d cb x dt dA C states D initst t h p := by
  unfold vals at hv
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨hC, hx⟩, hD⟩, hst⟩, hin⟩, hdt⟩, hdA⟩, hcb⟩, hlast⟩ := hv
  obtain ⟨⟨⟨⟨⟨⟨hd1, hd2⟩, hS⟩, hL⟩, hH⟩, hA⟩, hAcc⟩ := hlast t ht h hh p hp
  have hsok : ∀ s, lTok d t ≤ s → s < t + 1 → cbTS_ok d cb t h s ∧ dS_ok d dA t h s ∧ dtS_ok d dt t h s ∧
      dErrS_ok d dA t h s := by
    intro s hs1 hs2
    obtain ⟨⟨⟨hdS, -⟩, hcbS, hdS', hdE, -⟩, hwM, -⟩ := hS s ((kLo_le t).trans hs1) hs2
    obtain ⟨-, -, -, hdtS⟩ := hwM
    exact ⟨hcbS, hdS', hdtS, hdE⟩
  have hxs : ∀ s, lTok d t ≤ s → s < t + 1 → xv_ok d x s h p := fun s hs1 hs2 =>
    hx s (by omega) h hh p hp
  have hDv : Dv_ok d D h := hD h hh
  have hxt : xv_ok d x t h p := hx t ht h hh p hp
  have hy : yRef_ok d cb x dt dA C states D initst t h p := by
    refine ⟨hd1, hH.2.1, fun s hs1 hs2 => ?_, hDv, hxt⟩
    obtain ⟨a, b, c, -⟩ := hsok s hs1 hs2
    exact ⟨⟨a, b, c⟩, hxs s hs1 hs2⟩
  refine ⟨hy, ?_⟩
  refine ⟨⟨hy, hH.1, hH.2.1, hA.2.1⟩, ⟨hH.2.1, ⟨hd1, fun _ => hd1⟩, fun s hs1 hs2 => ?_⟩, hH.1⟩
  obtain ⟨a, b, c, e⟩ := hsok s hs1 hs2
  exact ⟨a, c, b, e, c, hxs s hs1 hs2⟩

theorem two120 : ((2 ^ 120 : ℕ) : ℝ) = (2 : ℝ) ^ 120 := by norm_num

theorem ratle {v : F32} (h : |v.toReal| ≤ ((2 ^ 120 : ℕ) : ℝ)) : |v.toRat| ≤ 2 ^ 120 := by
  rw [FloatV.toReal_eq] at h; exact_mod_cast h

theorem Vals_of_vals {d : Inst} {m : Mem} (I : InOk d m)
    (hv : vals d (cbV d m) (xV d m) (dtV d m) (dAV d m) (CV d m) (stV d m) (DV d m) (inV d m)) :
    Pf.Vals m d := by
  have hd := I.hd
  unfold vals at hv
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨hC, hx⟩, hD⟩, hst⟩, hin⟩, hdt⟩, hdA⟩, hcb⟩, hlast⟩ := hv
  unfold Pf.Vals
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro t g n ht hg hn
    refine ⟨CV d m t g n, ?_, hC t ht g hg n hn⟩
    unfold Pf.rdB; rw [Pf.cIdx_gen]; exact Pf.read_bf16At I.hvC (hd.C_fits t g n ht hg hn)
  · intro t h p ht hh hp
    exact ⟨xV d m t h p, Pf.read_bf16At I.hvx (hd.x_fits t h p ht hh hp), hx t ht h hh p hp⟩
  · intro h hh
    exact ⟨DV d m h, Pf.read_bf16At I.hvD (hd.D_fits h hh), hD h hh⟩
  · intro c h p n hc hh hp hn
    obtain ⟨hf, -, hb⟩ := hst c hc h hh p hp n hn
    exact ⟨stV d m c h p n, by rw [Pf.stIdx_gen]; exact Pf.read_f32At I.hvst (hd.states_fits c h p n hc hh hp hn),
      hf, ratle hb⟩
  · intro hI r h p n hr hh hp hn
    obtain ⟨hf, -, hb⟩ := hin hI r hr h hh p hp n hn
    exact ⟨inV d m r h p n, by rw [Pf.inIdx_gen]; exact Pf.read_f32At (I.hvin hI) (hd.initst_fits hI r h p n hr hh hp hn),
      hf, ratle hb⟩
  · intro h c i hh hc hi
    exact ⟨dtV d m h c i, Pf.read_f32At I.hvdt (hd.dt_fits h c i hh hc hi), hdt h hh c hc i hi⟩
  · intro h c i hh hc hi
    obtain ⟨hf, -, hb⟩ := hdA h hh c hc i hi
    refine ⟨dAV d m h c i, Pf.read_f32At I.hvdA (hd.dA_fits h c i hh hc hi), hf, ?_⟩
    rw [FloatV.toReal_eq] at hb; exact_mod_cast hb
  · intro t g s ht hg hs
    unfold Pf.toks at hs
    rw [Finset.mem_Ico] at hs
    have h1 := lTok_ge_chk (d := d) t
    obtain ⟨hlt, he⟩ := sidx hd (by omega) (show s ≤ t by omega)
    refine ⟨cbV d m (chk d t) g (t % d.chunk) (s - chk d t * d.chunk), ?_, ?_⟩
    · rw [Pf.cbIdx_gen]
      exact Pf.read_f32At I.hvcb (hd.cb_fits _ g _ _ (chk_lt hd ht) hg (tmod_lt d hd t) hlt)
    · have := hcb t ht g hg s hs.1 hs.2
      rw [he] at this; exact this
  · intro t h p ht hh hp
    obtain ⟨⟨⟨⟨⟨⟨hd1, hd2⟩, hS⟩, hL⟩, hH⟩, hA⟩, hAcc⟩ := hlast t ht h hh p hp
    have hkr : ∀ s ∈ Pf.kToks d t, kLo d t ≤ s ∧ s < t + 1 := by
      intro s hs
      unfold Pf.kToks Pf.toks at hs
      unfold kLo
      by_cases hI : d.hasInit = true
      · simp only [hI, if_true] at hs ⊢; exact Finset.mem_Ico.1 hs
      · simp only [hI, if_false] at hs ⊢; exact Finset.mem_Ico.1 hs
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
    · rw [dSt_br I ht hh]; exact hd2
    · intro s hs
      obtain ⟨hk1, hk2⟩ := hkr s hs
      have hck : chk d t * d.chunk ≤ s := by
        unfold kLo at hk1; split_ifs at hk1
        · exact (lTok_ge_chk t).trans hk1
        · exact hk1
      obtain ⟨⟨⟨-, hdS⟩, -, -, -, hcbE⟩, -, hwM⟩ := hS s hk1 hk2
      rw [dS_br I ht hh hck (by omega), cbTS_br I ht hh hck (by omega), dErrS_br I ht hh hck (by omega),
        wMag_br I ht hh hck (by omega), ← two120]
      exact ⟨hdS, hcbE, hwM⟩
    · rw [lSigL_br I ht hh hp, ← two120]; exact hL.2
    · rw [hSt_br I ht hh, mSig_br I ht hh hp, eSig_br I ht hh hp, ← two120]; exact hH.2.2.2
    · rw [aSig_br I ht hh hp, lW_br I ht hh hp, ← two120]; exact hA.2.2
    · rw [aAcc_br I ht hh hp, xv_br I ht hh hp, Dv_br I hh, ← two120]; exact hAcc.2.2.2

noncomputable def outV (d : Inst) (fin : Mem) (t h p : Nat) : BF16 := Pf.bf16At fin d.out (outIdx d t h p)

/-- **The tiles' results give `Post`**: the value functions are the initial memory's reads (and the
final memory's, for `out`). -/
theorem post_of_tiles {d : Inst} (hd : d.ok) {init fin : Mem} (hpre : Pre d init)
    (hout : ∀ t h p, t < d.seqlen → h < d.nheads → p < d.headdim → ∃ v : BF16,
      Pf.rdB fin d.out (outIdx d t h p) = some v ∧
      (Pf.Vals init d → v.isFinite = true ∧ |v.toReal - Pf.yRef init d t h p| ≤ Pf.tol init d t h p))
    (hfr : ∀ z, z ∉ d.out.elems (outElems d) → fin z = init z) : Post d init fin := by
  obtain ⟨hvcb, hvx, hvdt, hvdA, hvseq, hvC, hvst, hvD, hvin, hvci, hvco, hvout, -⟩ := hpre
  have I : InOk d init := ⟨hd, hvcb, hvx, hvdt, hvdA, hvC, hvst, hvD, hvin⟩
  have hov : ∀ t h p, t < d.seqlen → h < d.nheads → p < d.headdim →
      fin.read .bf16 (d.out.ptr (outIdx d t h p)).addr = some (outV d fin t h p) := by
    intro t h p ht hh hp
    obtain ⟨v, hv, -⟩ := hout t h p ht hh hp
    unfold Pf.rdB at hv
    unfold outV Pf.bf16At; rw [hv]; rfl
  refine ⟨cbV d init, xV d init, dtV d init, dAV d init, CV d init, stV d init, DV d init, inV d init,
    outV d fin, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ⟨?_⟩, hfr⟩
  · intro i0 i1 i2 i3 h0 h1 h2 h3; exact Pf.read_f32At hvcb (hd.cb_fits i0 i1 i2 i3 h0 h1 h2 h3)
  · intro i0 i1 i2 h0 h1 h2; exact Pf.read_bf16At hvx (hd.x_fits i0 i1 i2 h0 h1 h2)
  · intro i0 i1 i2 h0 h1 h2; exact Pf.read_f32At hvdt (hd.dt_fits i0 i1 i2 h0 h1 h2)
  · intro i0 i1 i2 h0 h1 h2; exact Pf.read_f32At hvdA (hd.dA_fits i0 i1 i2 h0 h1 h2)
  · intro i0 i1 i2 h0 h1 h2; exact Pf.read_bf16At hvC (hd.C_fits i0 i1 i2 h0 h1 h2)
  · intro i0 i1 i2 i3 h0 h1 h2 h3; exact Pf.read_f32At hvst (hd.states_fits i0 i1 i2 i3 h0 h1 h2 h3)
  · intro i0 h0; exact Pf.read_bf16At hvD (hd.D_fits i0 h0)
  · intro hI i0 i1 i2 i3 h0 h1 h2 h3
    exact Pf.read_f32At (hvin hI) (hd.initst_fits hI i0 i1 i2 i3 h0 h1 h2 h3)
  · exact hov
  · intro t ht h hh p hp hvals
    obtain ⟨v, hv, himp⟩ := hout t h p ht hh hp
    have hv' : outV d fin t h p = v := by
      unfold Pf.rdB at hv; unfold outV Pf.bf16At; rw [hv]; rfl
    obtain ⟨hfin, hbd⟩ := himp (Vals_of_vals I hvals)
    obtain ⟨hy, htol⟩ := oks_of_vals hd hvals ht hh hp
    rw [hv']
    refine ⟨hfin, hfin, hy, htol, ?_⟩
    rw [← yRef_br I ht hh hp, ← tol_br I ht hh hp]; exact hbd

end Claims.SsdChunkScan
