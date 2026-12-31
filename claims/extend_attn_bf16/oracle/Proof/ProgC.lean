import Proof.Program

/-!
# The walk of the translated kernel: extend signature (`int64` `qo_indptr`, no custom mask)

The model's body unfolded (`gen_fwd_kernel_i32_some` / `gen_fwd_kernel_i64_none`) and walked step by step: the scalar loads
and the early exit, the mask data, the load of `q`, the cached-part loop (`loopP_core`), the new-token
loop (`loopE_core`) and the epilogue. Each loop's trip is the generated `gen_..._L268` / `gen_..._L459`.
-/

namespace Claims.ExtendAttn

open TVA


set_option maxHeartbeats 16000000 in
/-- **One program** of the launch, at the extend signature (`int64` `qo_indptr`, no custom mask): safe from `init`: it reads inputs only, writes its tile of
`o_extend`, and ends with `Q`. -/
theorem safe_program_C {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (pu : PreU d init) {i : Nat} (hi : i < (launch d).size) (hc : d.cm = false) :
    Safe ((launch d).env P) (Rf d) (Wf pu i) (fun _ m => Q pu i m) init
      ((model d).body ((launch d).ctx i)) := by
  rcases d with ⟨cm, qo_t, sw, batch, T, S, NI, NM, NW, H, HKV, D, BD, BM, maxExt, sm, kvg, sqt, sqh, skt, skh, svt, svh, sot, soh, sbkt, sbkh, sbvt, sbvh, q, k, v, o, kb, vb, qo, kvp, kvi, wko, mip, cmask⟩
  cases cm
  · have hqo_t : qo_t = DType.i64 := hd.qo_cm.2 (by simp)
    subst hqo_t
    revert hd pu hi hc
    set d : Inst := ⟨false, DType.i64, sw, batch, T, S, NI, NM, NW, H, HKV, D, BD, BM, maxExt, sm, kvg, sqt, sqh, skt, skh, svt, svh, sot, soh, sbkt, sbkh, sbvt, sbvh, q, k, v, o, kb, vb, qo, kvp, kvi, wko, mip, cmask⟩ with hdd
    intro hd pu hi hc
    change Safe _ _ _ _ _ ((Translated.Claims.ExtendAttn.gen_fwd_kernel_i64_none _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _).body _)
    dsimp only [Translated.Claims.ExtendAttn.gen_fwd_kernel_i64_none]
    try simp only [reduceCtorEq, ite_true, ite_false, Bool.false_eq_true, eq_self_iff_true, bind_assoc]

    obtain ⟨hb, hh, hmb⟩ := prog_range hi
    obtain ⟨⟨h0, h01, h1T, h1m, hk0', hk01, hkNI, hsum⟩, -⟩ := req_facts pu hb
    have hsz := req_sizes pu hb
    have hHpos : 0 < d.H := by
      have : i < d.batch * d.H * nBlocks d := hi
      rcases Nat.eq_zero_or_pos d.H with h | h
      · rw [h] at this; simp at this
      · exact h
    have hkvgpos : 0 < d.kv_group_num := by
      rw [hd.kv_group]; exact Nat.div_pos (Nat.le_of_dvd hHpos (Nat.dvd_of_mod_eq_zero hd.kv_dvd)) hd.kv_pos
    have hkvglt : d.kv_group_num < 2 ^ 31 := hd.kv_group_num_int32
    have hbat := hd.batch_le
    have hHl := hd.H_lt
    have hnb := hd.nb_lt
    have e0 : tl.program_id ((launch d).ctx i) 0 = IntV.ofNat (bOf d i) := rfl
    have e1 : tl.program_id ((launch d).ctx i) 1 = IntV.ofNat (hOf d i) := rfl
    have e2 : tl.program_id ((launch d).ctx i) 2 = IntV.ofNat (mOf d i) := rfl
    have t0 : (IntV.ofNat (bOf d i) : I32).toInt = bOf d i := IntV.I32.toInt_ofNat (by omega)
    have t1 : (IntV.ofNat (hOf d i) : I32).toInt = hOf d i := IntV.I32.toInt_ofNat (by omega)
    have t2 : (IntV.ofNat (mOf d i) : I32).toInt = mOf d i := IntV.I32.toInt_ofNat (by omega)
    try simp only [e0, e1, e2]
    have t_one : (IntV.ofInt 1 : I32).toInt = 1 := IntV.toInt_ofInt_one (by norm_num)
    have eExt := pu.ext_cast h01
    have ePre := pu.pre_cast hk01
    have eQs := pu.qs_cast h0
    have eKs := pu.ks_cast hk0'
    refine safe_idiv1 (x := IntV.ofNat (hOf d i)) (y := IntV.ofNat d.kv_group_num)
      (by rw [t1]; positivity) (by rw [IntV.I32.toInt_ofNat hkvglt]; exact_mod_cast hkvgpos) fun r hr => ?_
    refine pre_load1 d.qo t0 (V := qoElems d) (by have := hd.qo_len; omega) ⟨bOf d i, by omega, rfl⟩ pu.vqo
      (rf_qo d) fun v0 hv0 => ?_
    have hv0e : v0 = pu.qo (bOf d i) := Option.some.inj (hv0.symm.trans (pu.rqo (bOf d i) (by omega)))
    have hv0' : v0.toInt = pu.valQo (bOf d i) := by rw [hv0e] <;> rfl
    refine pre_load1' d.qo (V := qoElems d) (n' := 1) t0 (by simpa using t_one)
      (by have := hd.qo_len; omega) ⟨bOf d i + 1, by omega, rfl⟩ pu.vqo (rf_qo d) fun v1 hv1 => ?_
    have hv1e : v1 = pu.qo (bOf d i + 1) := Option.some.inj (hv1.symm.trans (pu.rqo (bOf d i + 1) (by omega)))
    have hv1' : v1.toInt = pu.valQo (bOf d i + 1) := by rw [hv1e] <;> rfl
    refine pre_load1 d.kvp t0 (V := kvpElems d) (by have := hd.kvp_len; omega) ⟨bOf d i, by omega, rfl⟩ pu.vkvp
      (rf_kvp d) fun w0 hw0 => ?_
    have hw0e : w0 = pu.kvp (bOf d i) := Option.some.inj (hw0.symm.trans (pu.rkvp (bOf d i) (by omega)))
    have hw0' : w0.toInt = pu.val32 (bOf d i) := by rw [hw0e] <;> rfl
    refine pre_load1' d.kvp (V := kvpElems d) (n' := 1) t0 (by simpa using t_one)
      (by have := hd.kvp_len; omega) ⟨bOf d i + 1, by omega, rfl⟩ pu.vkvp (rf_kvp d) fun w1 hw1 => ?_
    have hw1e : w1 = pu.kvp (bOf d i + 1) := Option.some.inj (hw1.symm.trans (pu.rkvp (bOf d i + 1) (by omega)))
    have hw1' : w1.toInt = pu.val32 (bOf d i + 1) := by rw [hw1e] <;> rfl
    refine safe_conv64.2 ?_
    refine safe_conv64.2 ?_
    have hext : (v1 - v0).toInt = (pu.valQo (bOf d i + 1) - pu.valQo (bOf d i)) := by rw [pre_sub (by omega) (by omega), hv0', hv1']
    have hpr : (w1 - w0).toInt = (pu.val32 (bOf d i + 1) - pu.val32 (bOf d i)) := by
      rw [pre_sub (by omega) (by omega), hw0', hw1']
    have hbm : d.BM ≤ 128 := bm_le hd
    have hBM : (IntV.ofNat d.BM : I32).toInt = d.BM := IntV.I32.toInt_ofNat (by omega)
    have hblk : (IntV.ofNat (mOf d i) * IntV.ofNat d.BM : I32).toInt = ((mOf d i * d.BM : Nat) : Int) :=
      IntV.mul_nat t2 hBM (by
        have : mOf d i * d.BM ≤ 2 ^ 16 * 128 := Nat.mul_le_mul (by omega) hbm
        omega)
    have hsfit : IntV.SFits 64 (((pu.valQo (bOf d i + 1) - pu.valQo (bOf d i))) + ((pu.val32 (bOf d i + 1) - pu.val32 (bOf d i)))) := by
      have h31 : ((2 ^ 18 : Nat) : Int) < 2 ^ (64 - 1) := by norm_num
      have hp : (0 : Int) < 2 ^ (64 - 1) := by positivity
      push_cast at h31
      exact ⟨by omega, by omega⟩
    have hlen : ((IntV.cast (w1 - w0) : I64) + (v1 - v0)).toInt =
        (pu.pre (bOf d i) : Int) + pu.ext (bOf d i) := by
      rw [IntV.toInt_add (x := (pu.val32 (bOf d i + 1) - pu.val32 (bOf d i))) (y := (pu.valQo (bOf d i + 1) - pu.valQo (bOf d i))) ((IntV.toInt_cast (w1 - w0) (by decide)).trans hpr) hext
        (by simpa [add_comm] using hsfit)]
      omega
    by_cases hlt : mOf d i * d.BM < pu.ext (bOf d i)
    swap
    · have hT : IntV.le (v1 - v0) (((Tensor.scalar (IntV.ofNat (mOf d i) * IntV.ofNat d.BM : I32)).castInt : Tensor [] I64).item) = true := le_true_of (by
        have e2 : (((Tensor.scalar (IntV.ofNat (mOf d i) * IntV.ofNat d.BM : I32)).castInt : Tensor [] I64).item).toInt = ((mOf d i * d.BM : Nat) : Int) := by have h : (IntV.cast (IntV.ofNat (mOf d i) * IntV.ofNat d.BM : I32) : I64).toInt = (IntV.ofNat (mOf d i) * IntV.ofNat d.BM : I32).toInt := IntV.toInt_cast _ (by decide); rw [hblk] at h; exact h
        omega)
      simp only [hT, ↓reduceIte]
      refine safe_ret ?_
      intro r e hr he hlt'
      omega
    have hF : IntV.le (v1 - v0) (((Tensor.scalar (IntV.ofNat (mOf d i) * IntV.ofNat d.BM : I32)).castInt : Tensor [] I64).item) = false := le_false_of (by
      have e2 : (((Tensor.scalar (IntV.ofNat (mOf d i) * IntV.ofNat d.BM : I32)).castInt : Tensor [] I64).item).toInt = ((mOf d i * d.BM : Nat) : Int) := by have h : (IntV.cast (IntV.ofNat (mOf d i) * IntV.ofNat d.BM : I32) : I64).toInt = (IntV.ofNat (mOf d i) * IntV.ofNat d.BM : I32).toInt := IntV.toInt_cast _ (by decide); rw [hblk] at h; exact h
      omega)
    simp only [hF, Bool.false_eq_true, ↓reduceIte]
    set s : Sc d := ⟨IntV.ofNat (bOf d i), IntV.ofNat (hOf d i), IntV.ofNat (mOf d i), r.item, v0, v1 - v0, w0, w1 - w0,
      (IntV.cast (w1 - w0) : I64) + (v1 - v0)⟩ with hsdef
    have hs : ScOk pu i s := by
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · exact t0
      · exact t1
      · exact t2
      · show (r.item).toInt = _
        rw [hr, t1]
        simp only [kvh]
        have : ((d.kv_group_num : Nat) : Int) = (IntV.ofNat d.kv_group_num : I32).toInt := (IntV.I32.toInt_ofNat hkvglt).symm
        rw [← this]; push_cast; rfl
      · show v0.toInt = _; omega
      · show (v1 - v0).toInt = _; rw [hext]; omega
      · show w0.toInt = _; omega
      · show (w1 - w0).toInt = _; rw [hpr]; omega
      · exact hlen


    obtain ⟨hT, -, -, -⟩ := req_sizes pu hb
    have hbd := hd.bd_le
    refine safe_conv64.2 ?_
    refine safe_conv64.2 ?_
    refine safe_conv64.2 ?_
    refine safe_conv64.2 ?_
    refine safe_conv64.2 ?_
    refine safe_conv64.2 ?_
    refine convert_zero_safe fun z hz => ?_
    refine safe_load_en d.q (en := fun l : Idx [d.BM, d.BD] => decide (validRow pu i l.1 ∧ l.2.1.val < d.D))
      (g := fun l : Idx [d.BM, d.BD] => qIdx d (pu.qs (bOf d i) + (mOf d i * d.BM + l.1)) (hOf d i) l.2.1)
      (V := qElems d) ?_ ?_ ?_ ?_ pu.vq (rf_q d) ?_
    · intro l
      obtain ⟨r, c, ⟨⟩⟩ := l
      show ((maskM d s).get1 r && (maskD d).get1 c) = _
      have hmd : (maskD d).get1 c = decide (c.val < d.D) := by
        show IntV.lt ((tl.arange 0 d.BD : Tensor [d.BD] I32).get1 c) (IntV.ofNat d.D : I32) = _
        rw [IntV.lt_eq, IntV.I32.toInt_tl_arange (n := d.BD) (by omega) c,
          IntV.I32.toInt_ofNat (by have := hd.D_le; omega)]
        simp only [Nat.cast_lt]
      rw [maskM_lane hd pu hi hs r, hmd]
      simp only [Bool.decide_and]
    · intro l hl
      obtain ⟨r, c, ⟨⟩⟩ := l
      simp only [decide_eq_true_eq] at hl
      exact Tensor.get_ptrAdd_zero d.q (offsQ d s) (r, c, ()) (offsQ_lane hd pu hi hs r c hl.1 hl.2)
    · intro l hl
      obtain ⟨r, c, ⟨⟩⟩ := l
      simp only [decide_eq_true_eq] at hl
      have hr : mOf d i * d.BM + r < pu.ext (bOf d i) := hl.1
      have hTpos : 0 < d.T := by omega
      have hql := hd.q_len hTpos hHpos
      have h1 : (pu.qs (bOf d i) + (mOf d i * d.BM + r)) ≤ d.T - 1 := by omega
      have h2 : hOf d i ≤ d.H - 1 := by omega
      have h3 := Nat.mul_le_mul_right d.sqt h1
      have h4 := Nat.mul_le_mul_right d.sqh h2
      have h5 := hl.2
      simp only [qIdx]
      omega
    · intro l hl
      obtain ⟨r, c, ⟨⟩⟩ := l
      simp only [decide_eq_true_eq] at hl
      have hr : mOf d i * d.BM + r < pu.ext (bOf d i) := hl.1
      exact ⟨pu.qs (bOf d i) + (mOf d i * d.BM + r), hOf d i, c, by omega, hh, hl.2, rfl⟩
    intro q hv1 hv2
    have hq : QFacts pu i q := by
      intro r c
      by_cases hl : validRow pu i r ∧ c.val < d.D
      · have hr : mOf d i * d.BM + r < pu.ext (bOf d i) := hl.1
        have hv := hv1 (r, c, ()) (by simpa using hl)
        have hfin := vals_q' pu hb hr hh hl.2
        have hxr := pu.rq (pu.qs (bOf d i) + (mOf d i * d.BM + r)) (hOf d i) c (by omega) hh hl.2
        have hv' : q.get2 r c = pu.q (pu.qs (bOf d i) + (mOf d i * d.BM + r)) (hOf d i) c :=
          Option.some.inj (hv.symm.trans hxr)
        simp only [hl, and_self, ↓reduceIte, hv']
        exact val?_of_finite hfin
      · have hv := hv2 (r, c, ()) (by simpa using hl) z rfl
        have : q.get2 r c = FloatV.ofPat 0 := by
          show q.get (r, c, ()) = _
          rw [hv]; exact hz _
        simp only [hl, ↓reduceIte, this]
        exact DType.val?_zero_bf16

    refine safe_sub (fun e_max he => ?_)
    have hr0 : ∀ j, e_max.get j = FloatV.negInf := by
      intro j
      have h := he j
      have e : FloatV.sub (FloatV.ofPat 0 : F32) (FloatV.litF32 (FloatV.ofPat 0x7FF0000000000000)) = FloatV.negInf := by decide
      rw [tl.zeros_get_f32] at h
      simp only [Tensor.get_full] at h
      rw [e] at h
      rcases h with h | ⟨h, -⟩
      · exact h.symm
      · exact absurd h (by decide)
    refine loopP_core hP hd pu hi hs hr0 (fun n hn sn hsn st m hI => ?_) (fun st hI => ?_)
    · exact pref_trip_gen hP hd pu hi hs hlt hq hn hsn hI
    obtain ⟨acc, deno, e_max⟩ := st
    dsimp only

    have hcbe := cbe_val hd pu hi hs
    refine safe_conv64.2 ?_
    by_cases hsw : 0 < d.sw
    · simp only [hsw, ite_true, bind_assoc, pure_bind]
      have hB : (IntV.ofNat d.BM : I32).toInt = d.BM := IntV.I32.toInt_ofNat (by omega)
      have hsw31 : d.sw ≤ 2 ^ 18 := hd.sw_le
      have hS : (IntV.ofNat d.sw : I32).toInt = d.sw := IntV.I32.toInt_ofNat (by omega)
      have hmb' : mOf d i * d.BM ≤ 2 ^ 16 * 128 := Nat.mul_le_mul (by omega) hbm
      have h1 : (s.cur_block_m * IntV.ofNat d.BM : I32).toInt = ((mOf d i * d.BM : Nat) : Int) :=
        IntV.mul_ofNat hs.blk (by omega)
      have h2 : (s.cur_block_m * IntV.ofNat d.BM - IntV.ofNat d.sw : I32).toInt =
          ((mOf d i * d.BM : Nat) : Int) - d.sw :=
        IntV.toInt_sub h1 hS (IntV.I32.sfits (by omega) (by omega))
      have h0 : (IntV.ofInt 0 : I32).toInt = 0 := IntV.toInt_ofInt_zero
      have hmax : (IntV.max (s.cur_block_m * IntV.ofNat d.BM - IntV.ofNat d.sw : I32)
          (IntV.ofInt 0)).toInt = (((mOf d i * d.BM - d.sw : Nat)) : Int) := by
        rw [IntV.toInt_max, h2, h0]; omega
      simp only [show ∀ a b : I32, (tl.imaximum (Tensor.scalar a) (Tensor.scalar b)).item =
        IntV.max a b from fun _ _ => rfl]
      have h64 : (IntV.ofInt 64 : I32).toInt = BN := IntV.I32.toInt_ofInt (by norm_num)
      refine safe_idiv1 (by rw [hmax]; positivity) (by rw [h64]; norm_num [BN]) fun r hr => ?_
      try simp only [pure_bind, bind_assoc]
      refine safe_conv64.2 ?_
      have hes : (r.item * IntV.ofInt 64 : I32).toInt = (extStart d i : Int) := by
        have := IntV.I32.mul_nat (a := r.item) (b := IntV.ofInt 64)
          (x := (mOf d i * d.BM - d.sw) / BN) (y := BN) (by rw [hr, hmax, h64]; norm_cast) h64
          (by unfold BN; omega)
        rw [this]; unfold extStart; simp only [hsw, ite_true, bind_assoc, pure_bind]
      refine loopE_core hP hd pu hi hlt (?_) hcbe hI (fun n hn sn hsn st m hI' => ?_) (fun st K hcov hKT hE => ?_)
      · show (toQv d.cm (Tensor.scalar (r.item * IntV.ofInt 64))).item.toInt = _
        rw [toQv_scalar_item, castQ_toInt, hes]
      · exact ext_trip_genC hP hd pu hi hs hq hn hcbe hsn hI'
      · 
          obtain ⟨acc, deno, e_max⟩ := st
          dsimp only
          obtain ⟨hb, hh, hmN⟩ := prog_range hi
          have hbm := bm_le hd
          have hnb := hd.nb_lt
          have hH := hd.H_lt
          have hsz := req_sizes pu hb
          obtain ⟨hs1, hs2, hs3, hs4, hs5, hs6, hs7, hs8, -⟩ := hd.strides_lt
          refine safe_conv64.2 ?_
          refine safe_conv64.2 ?_
          refine safe_conv64.2 ?_
          refine safe_conv64.2 ?_
          refine safe_conv64.2 ?_
          refine safe_div (fun _ => hP.divTotal _ _ _) fun o ho => ?_
          refine safe_cvt ⟨Format.binary32_std, Format.bfloat16_std, Or.inl rfl⟩ fun o16 hcv => ?_
          refine safe_last ?_
          refine safe_store_en d.o
            (fun ix : Idx [d.BM, d.BD] => decide (validRow pu i ix.1 ∧ ix.2.1.val < d.D))
            (fun ix => oIdx d (pu.qs (bOf d i) + (mOf d i * d.BM + ix.1)) (hOf d i) ix.2.1)
            ?hm ?hp ?hin ?hinj pu.vo ?hW ?hk
          case hm =>
            rintro ⟨r, e, ⟨⟩⟩
            have h1 := maskM_lane hd pu hi hs r
            change ((maskM d s).get1 r && IntV.lt ((tl.arange 0 d.BD).get1 e) (IntV.ofNat d.D)) = _
            have hD : d.D < 2 ^ 31 := by have := hd.D_le; have := hd.bd_le; omega
            rw [h1, IntV.lt_eq, IntV.I32.toInt_tl_arange (by have := hd.bd_le; omega),
              IntV.I32.toInt_ofNat (by simpa using hD)]
            simp
          case hp =>
            rintro ⟨r, e, ⟨⟩⟩ hen
            simp only [decide_eq_true_eq] at hen
            exact Tensor.get_ptrAdd_zero d.o (offsO d s) (r, e, ()) (offsO_lane hd pu hi hs r e hen.1 hen.2)
          case hin =>
            rintro ⟨r, e, ⟨⟩⟩ hen
            simp only [decide_eq_true_eq] at hen
            obtain ⟨hv, he⟩ := hen
            have hTpos : 0 < d.T := by unfold validRow at hv; omega
            have hl := hd.o_len hTpos (by omega)
            have ht : pu.qs (bOf d i) + (mOf d i * d.BM + r) ≤ d.T - 1 := by unfold validRow at hv; omega
            have h1 : (pu.qs (bOf d i) + (mOf d i * d.BM + r)) * d.sot ≤ (d.T - 1) * d.sot :=
              Nat.mul_le_mul_right _ ht
            have h2 : hOf d i * d.soh ≤ (d.H - 1) * d.soh := Nat.mul_le_mul_right _ (by omega)
            simp only [oIdx]
            omega
          case hinj =>
            rintro ⟨r, e, ⟨⟩⟩ ⟨r', e', ⟨⟩⟩ hen hen' hg
            simp only [decide_eq_true_eq] at hen hen'
            obtain ⟨hv, he⟩ := hen
            obtain ⟨hv', he'⟩ := hen'
            have ht : pu.qs (bOf d i) + (mOf d i * d.BM + r) < d.T := by unfold validRow at hv; omega
            have ht' : pu.qs (bOf d i) + (mOf d i * d.BM + r') < d.T := by unfold validRow at hv'; omega
            obtain ⟨h1, -, h3⟩ := epi_oIdx_inj hd ht ht' hh hh he he' hg
            have hr : (r : Nat) = r' := by omega
            have hr2 : r = r' := Fin.ext hr
            have he2 : e = e' := Fin.ext h3
            subst hr2; subst he2; rfl
          case hW =>
            refine d.o.elems_mono ?_
            rintro x ⟨⟨r, e, ⟨⟩⟩, hen, rfl⟩
            simp only [decide_eq_true_eq] at hen
            exact ⟨r, e, r.isLt, hen.2, hen.1, rfl⟩
          case hk =>
            intro m' hrd _ _
            refine safe_ret ?_
            intro r e hr he hv
            have heB : e < d.BD := lt_of_lt_of_le he hd.D_le
            have hdiv : ((launch d).env P).P.div .binary32 (acc.get2 ⟨r, hr⟩ ⟨e, heB⟩)
                (if FloatV.eq (deno.get1 ⟨r, hr⟩) zf32 = true then one32 else deno.get1 ⟨r, hr⟩)
                (o.get (⟨r, hr⟩, ⟨e, heB⟩, ())) := ho (⟨r, hr⟩, ⟨e, heB⟩, ())
            obtain ⟨hfin, hbound⟩ := epi_out hP hd pu hi hE hcov hKT ⟨r, hr⟩ ⟨e, heB⟩ hv he hdiv
              (hcv (⟨r, hr⟩, ⟨e, heB⟩, ()))
            exact ⟨o16.get (⟨r, hr⟩, ⟨e, heB⟩, ()),
              hrd (⟨r, hr⟩, ⟨e, heB⟩, ()) (by simp [hv, he]), hfin, hbound⟩
    · simp only [hsw, ite_false, bind_assoc, pure_bind]
      try simp only [pure_bind, bind_assoc]
      refine safe_conv64.2 ?_
      refine loopE_core hP hd pu hi hlt (?_) hcbe hI (fun n hn sn hsn st m hI' => ?_) (fun st K hcov hKT hE => ?_)
      · show (toQv d.cm (Tensor.scalar (IntV.ofInt 0 : I32))).item.toInt = _
        rw [toQv_scalar_item, castQ_toInt, IntV.toInt_ofInt_zero]; unfold extStart; simp [hsw]
      · exact ext_trip_genC hP hd pu hi hs hq hn hcbe hsn hI'
      · 
          obtain ⟨acc, deno, e_max⟩ := st
          dsimp only
          obtain ⟨hb, hh, hmN⟩ := prog_range hi
          have hbm := bm_le hd
          have hnb := hd.nb_lt
          have hH := hd.H_lt
          have hsz := req_sizes pu hb
          obtain ⟨hs1, hs2, hs3, hs4, hs5, hs6, hs7, hs8, -⟩ := hd.strides_lt
          refine safe_conv64.2 ?_
          refine safe_conv64.2 ?_
          refine safe_conv64.2 ?_
          refine safe_conv64.2 ?_
          refine safe_conv64.2 ?_
          refine safe_div (fun _ => hP.divTotal _ _ _) fun o ho => ?_
          refine safe_cvt ⟨Format.binary32_std, Format.bfloat16_std, Or.inl rfl⟩ fun o16 hcv => ?_
          refine safe_last ?_
          refine safe_store_en d.o
            (fun ix : Idx [d.BM, d.BD] => decide (validRow pu i ix.1 ∧ ix.2.1.val < d.D))
            (fun ix => oIdx d (pu.qs (bOf d i) + (mOf d i * d.BM + ix.1)) (hOf d i) ix.2.1)
            ?hm ?hp ?hin ?hinj pu.vo ?hW ?hk
          case hm =>
            rintro ⟨r, e, ⟨⟩⟩
            have h1 := maskM_lane hd pu hi hs r
            change ((maskM d s).get1 r && IntV.lt ((tl.arange 0 d.BD).get1 e) (IntV.ofNat d.D)) = _
            have hD : d.D < 2 ^ 31 := by have := hd.D_le; have := hd.bd_le; omega
            rw [h1, IntV.lt_eq, IntV.I32.toInt_tl_arange (by have := hd.bd_le; omega),
              IntV.I32.toInt_ofNat (by simpa using hD)]
            simp
          case hp =>
            rintro ⟨r, e, ⟨⟩⟩ hen
            simp only [decide_eq_true_eq] at hen
            exact Tensor.get_ptrAdd_zero d.o (offsO d s) (r, e, ()) (offsO_lane hd pu hi hs r e hen.1 hen.2)
          case hin =>
            rintro ⟨r, e, ⟨⟩⟩ hen
            simp only [decide_eq_true_eq] at hen
            obtain ⟨hv, he⟩ := hen
            have hTpos : 0 < d.T := by unfold validRow at hv; omega
            have hl := hd.o_len hTpos (by omega)
            have ht : pu.qs (bOf d i) + (mOf d i * d.BM + r) ≤ d.T - 1 := by unfold validRow at hv; omega
            have h1 : (pu.qs (bOf d i) + (mOf d i * d.BM + r)) * d.sot ≤ (d.T - 1) * d.sot :=
              Nat.mul_le_mul_right _ ht
            have h2 : hOf d i * d.soh ≤ (d.H - 1) * d.soh := Nat.mul_le_mul_right _ (by omega)
            simp only [oIdx]
            omega
          case hinj =>
            rintro ⟨r, e, ⟨⟩⟩ ⟨r', e', ⟨⟩⟩ hen hen' hg
            simp only [decide_eq_true_eq] at hen hen'
            obtain ⟨hv, he⟩ := hen
            obtain ⟨hv', he'⟩ := hen'
            have ht : pu.qs (bOf d i) + (mOf d i * d.BM + r) < d.T := by unfold validRow at hv; omega
            have ht' : pu.qs (bOf d i) + (mOf d i * d.BM + r') < d.T := by unfold validRow at hv'; omega
            obtain ⟨h1, -, h3⟩ := epi_oIdx_inj hd ht ht' hh hh he he' hg
            have hr : (r : Nat) = r' := by omega
            have hr2 : r = r' := Fin.ext hr
            have he2 : e = e' := Fin.ext h3
            subst hr2; subst he2; rfl
          case hW =>
            refine d.o.elems_mono ?_
            rintro x ⟨⟨r, e, ⟨⟩⟩, hen, rfl⟩
            simp only [decide_eq_true_eq] at hen
            exact ⟨r, e, r.isLt, hen.2, hen.1, rfl⟩
          case hk =>
            intro m' hrd _ _
            refine safe_ret ?_
            intro r e hr he hv
            have heB : e < d.BD := lt_of_lt_of_le he hd.D_le
            have hdiv : ((launch d).env P).P.div .binary32 (acc.get2 ⟨r, hr⟩ ⟨e, heB⟩)
                (if FloatV.eq (deno.get1 ⟨r, hr⟩) zf32 = true then one32 else deno.get1 ⟨r, hr⟩)
                (o.get (⟨r, hr⟩, ⟨e, heB⟩, ())) := ho (⟨r, hr⟩, ⟨e, heB⟩, ())
            obtain ⟨hfin, hbound⟩ := epi_out hP hd pu hi hE hcov hKT ⟨r, hr⟩ ⟨e, heB⟩ hv he hdiv
              (hcv (⟨r, hr⟩, ⟨e, heB⟩, ()))
            exact ⟨o16.get (⟨r, hr⟩, ⟨e, heB⟩, ()),
              hrd (⟨r, hr⟩, ⟨e, heB⟩, ()) (by simp [hv, he]), hfin, hbound⟩

  · exact absurd hc (by simp)

end Claims.ExtendAttn
