import Proof.Program

/-!
# The walk of the translated kernel: extend signature (`int64` `qo_indptr`, no custom mask)

The model's body unfolded (`gen_fwd_kernel_qo_i32` / `_i64`) and walked step by step: the scalar loads
and the early exit, the mask data, the load of `q`, the cached-part loop (`loopP_core`), the new-token
loop (`loopE_core`) and the epilogue. Each loop's trip is the generated `gen_..._L268` / `gen_..._L459`.
-/

namespace Claims.ExtendAttn

open TVA


set_option maxHeartbeats 16000000 in
/-- **One program** of the launch, at the extend signature (`int64` `qo_indptr`, no custom mask): safe from `init`: it reads inputs only, writes its tile of
`o_extend`, and ends with `Q`. -/
theorem safe_program_C {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (hpre : Pre d init) {i : Nat} (hi : i < (launch d).size) (hc : d.cm = false) :
    Safe ((launch d).env P) (Rf d) (Wf d init i) (fun _ m => Q d init i m) init
      ((model d).body ((launch d).ctx i)) := by
  rcases d with ⟨cm, sw, batch, T, S, NI, NM, H, HKV, D, BD, BM, maxExt, sm, sqt, sqh, skt, skh, svt, svh, sot, soh, sbkt, sbkh, sbvt, sbvh, q, k, v, o, kb, vb, qo, kvp, kvi, cmask, mip, wko⟩
  cases cm
  · set d : Inst := ⟨false, sw, batch, T, S, NI, NM, H, HKV, D, BD, BM, maxExt, sm, sqt, sqh, skt, skh, svt, svh, sot, soh, sbkt, sbkh, sbvt, sbvh, q, k, v, o, kb, vb, qo, kvp, kvi, cmask, mip, wko⟩ with hdd
    change Safe _ _ _ _ _ ((Translated.Claims.ExtendAttn.gen_fwd_kernel_qo_i64 false d.sw _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _).body _)
    dsimp only [Translated.Claims.ExtendAttn.gen_fwd_kernel_qo_i64]
    simp only [reduceCtorEq, ite_true, ite_false, Bool.false_eq_true, eq_self_iff_true]

    obtain ⟨hb, hh, hmb⟩ := prog_range hi
    obtain ⟨-, -, -, -, -, -, hqo, hkvp, -, -, hreq, -⟩ := id hpre
    obtain ⟨q0, q1, k0, k1, hq0, hq1, hk0, hk1, h0, h01, h1T, h1m, hk0', hk01, hkNI, hsum, -⟩ :=
      hreq _ hb
    have hsz := req_sizes hpre hb
    have hHpos : 0 < d.H := by
      have : i < d.batch * d.H * nBlocks d := hi
      rcases Nat.eq_zero_or_pos d.H with h | h
      · rw [h] at this; simp at this
      · exact h
    have hkvgpos : 0 < kvg d := Nat.div_pos (Nat.le_of_dvd hHpos hd.kv_dvd) hd.kv_pos
    have hkvglt : kvg d < 2 ^ 31 := lt_of_le_of_lt (Nat.div_le_self _ _) (by have := hd.H_lt; omega)
    have hbat := hd.batch_le
    have hHl := hd.H_lt
    have hnb := hd.nb_lt
    have e0 : tl.program_id ((launch d).ctx i) 0 = IntV.ofNat (bOf d i) := rfl
    have e1 : tl.program_id ((launch d).ctx i) 1 = IntV.ofNat (hOf d i) := rfl
    have e2 : tl.program_id ((launch d).ctx i) 2 = IntV.ofNat (mOf d i) := rfl
    have t0 : (IntV.ofNat (bOf d i) : I32).toInt = bOf d i := pre_toInt_i32 (by omega)
    have t1 : (IntV.ofNat (hOf d i) : I32).toInt = hOf d i := pre_toInt_i32 (by omega)
    have t2 : (IntV.ofNat (mOf d i) : I32).toInt = mOf d i := pre_toInt_i32 (by omega)
    simp only [e0, e1, e2]
    have t_one : (IntV.ofInt 1 : I32).toInt = 1 := IntV.toInt_ofInt_one (by norm_num)
    have hqv0 : valQo d init (bOf d i) = q0 := by simp [valQo, hq0]
    have hqv1 : valQo d init (bOf d i + 1) = q1 := by simp [valQo, hq1]
    have fv0 : val32 init d.kvp (bOf d i) = k0.toInt := by unfold val32; rw [hk0]
    have fv1 : val32 init d.kvp (bOf d i + 1) = k1.toInt := by unfold val32; rw [hk1]
    have eExt : (extOf d init (bOf d i) : Int) = q1 - q0 := by
      unfold extOf; rw [hqv0, hqv1]; omega
    have ePre : (preOf d init (bOf d i) : Int) = k1.toInt - k0.toInt := by
      unfold preOf; rw [fv0, fv1]; omega
    have eQs : (qsOf d init (bOf d i) : Int) = q0 := by unfold qsOf; rw [hqv0]; omega
    have eKs : (ksOf d init (bOf d i) : Int) = k0.toInt := by unfold ksOf; rw [fv0]; omega
    refine safe_idiv1 (x := IntV.ofNat (hOf d i)) (y := IntV.ofNat (kvg d))
      (by rw [t1]; positivity) (by rw [pre_toInt_i32 hkvglt]; exact_mod_cast hkvgpos) fun r hr => ?_
    refine pre_safe_loadQo d.cm (n := bOf d i) (pre_ptr1 d.qo t0) (by have := hd.qo_len; omega) hqo
      (rf_qo d) fun v0q hv0 => ?_
    have hv0q : v0q.toInt = q0 := by have := hv0.symm.trans hq0; simpa using this
    obtain ⟨v0, hv0e⟩ : ∃ v0 : I64, v0 = v0q := ⟨v0q, rfl⟩
    subst hv0e
    have hv0' : v0.toInt = q0 := hv0q
    refine pre_safe_loadQo d.cm (n := bOf d i + 1) (pre_ptr2 d.qo t0 (n' := 1) (by simpa using t_one)) (by have := hd.qo_len; omega)
      hqo (rf_qo d) fun v1q hv1 => ?_
    have hv1q : v1q.toInt = q1 := by have := hv1.symm.trans hq1; simpa using this
    obtain ⟨v1, hv1e⟩ : ∃ v1 : I64, v1 = v1q := ⟨v1q, rfl⟩
    subst hv1e
    have hv1' : v1.toInt = q1 := hv1q
    refine pre_load1 d.kvp t0 (by have := hd.kvp_len; omega) hkvp (rf_kvp d) fun w0 hw0 => ?_
    have hw0' : w0 = k0 := by rw [hk0] at hw0; exact (Option.some.inj hw0).symm
    subst hw0'
    refine pre_load1' d.kvp (n' := 1) t0 (by simpa using t_one) (by have := hd.kvp_len; omega) hkvp (rf_kvp d) fun w1 hw1 => ?_
    have hw1' : w1 = k1 := by rw [hk1] at hw1; exact (Option.some.inj hw1).symm
    subst hw1'
    refine safe_conv64.2 ?_
    refine safe_conv64.2 ?_
    have hext : (v1 - v0).toInt = q1 - q0 := by rw [pre_sub (by omega) (by omega), hv0', hv1']
    have hpr : (w1 - w0).toInt = w1.toInt - w0.toInt := pre_sub hk0' hk01
    have hbm : d.BM ≤ 128 := bm_le hd
    have hBM : (IntV.ofNat d.BM : I32).toInt = d.BM := pre_toInt_i32 (by omega)
    have hblk : (IntV.ofNat (mOf d i) * IntV.ofNat d.BM : I32).toInt = ((mOf d i * d.BM : Nat) : Int) :=
      IntV.mul_nat t2 hBM (by
        have : mOf d i * d.BM ≤ 2 ^ 16 * 128 := Nat.mul_le_mul (by omega) hbm
        omega)
    have hsfit : IntV.SFits 64 ((q1 - q0) + (w1.toInt - w0.toInt)) := by
      have h31 : ((2 ^ 18 : Nat) : Int) < 2 ^ (64 - 1) := by norm_num
      have hp : (0 : Int) < 2 ^ (64 - 1) := by positivity
      push_cast at h31
      exact ⟨by omega, by omega⟩
    have hlen : ((IntV.cast (w1 - w0) : I64) + (v1 - v0)).toInt =
        (preOf d init (bOf d i) : Int) + extOf d init (bOf d i) := by
      rw [IntV.toInt_add (x := w1.toInt - w0.toInt) (y := q1 - q0) ((IntV.toInt_cast (w1 - w0) (by decide)).trans hpr) hext
        (by simpa [add_comm] using hsfit)]
      omega
    by_cases hlt : mOf d i * d.BM < extOf d init (bOf d i)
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
    have hs : ScOk d init i s := by
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · exact t0
      · exact t1
      · exact t2
      · show (r.item).toInt = _
        rw [hr, t1]
        simp only [kvh]
        have : ((kvg d : Nat) : Int) = (IntV.ofNat (kvg d) : I32).toInt := (pre_toInt_i32 hkvglt).symm
        rw [← this]; push_cast; rfl
      · show v0.toInt = _; omega
      · show (v1 - v0).toInt = _; rw [hext]; omega
      · show w0.toInt = _; omega
      · show (w1 - w0).toInt = _; rw [hpr]; omega
      · exact hlen

    have hcmok : CmOk d init i none := Or.inl ⟨hc, rfl⟩

    obtain ⟨hqv, -, -, -, -, -, -, -, -, -, -, -, hvals⟩ := id hpre
    obtain ⟨hT, -, -, -⟩ := req_sizes hpre hb
    have hbd := hd.bd_le
    refine safe_conv64.2 ?_
    refine safe_conv64.2 ?_
    refine safe_conv64.2 ?_
    refine safe_conv64.2 ?_
    refine safe_conv64.2 ?_
    refine safe_conv64.2 ?_
    refine convert_zero_safe fun z hz => ?_
    refine safe_load_en d.q (en := fun l : Idx [d.BM, d.BD] => decide (validRow d init i l.1 ∧ l.2.1.val < d.D))
      (g := fun l : Idx [d.BM, d.BD] => qIdx d (qsOf d init (bOf d i) + (mOf d i * d.BM + l.1)) (hOf d i) l.2.1)
      ?_ ?_ ?_ hqv (by intro x hx; simp only [Rf, Set.mem_union]; tauto) ?_
    · intro l
      obtain ⟨r, c, ⟨⟩⟩ := l
      show ((maskM d s).get1 r && (maskD d).get1 c) = _
      have hmd : (maskD d).get1 c = decide (c.val < d.D) := by
        show IntV.lt ((tl.arange 0 d.BD : Tensor [d.BD] I32).get1 c) (IntV.ofNat d.D : I32) = _
        rw [IntV.lt_eq, IntV.I32.toInt_tl_arange (n := d.BD) (by omega) c,
          IntV.I32.toInt_ofNat (by have := hd.D_le; omega)]
        simp only [Nat.cast_lt]
      rw [maskM_lane hd hi hs r, hmd]
      simp only [Bool.decide_and]
    · intro l hl
      obtain ⟨r, c, ⟨⟩⟩ := l
      simp only [decide_eq_true_eq] at hl
      exact ptr0_add d.q (offsQ d s) (r, c, ()) (offsQ_lane hd hpre hi hs r c hl.1 hl.2)
    · intro l hl
      obtain ⟨r, c, ⟨⟩⟩ := l
      simp only [decide_eq_true_eq] at hl
      have hr : mOf d i * d.BM + r < extOf d init (bOf d i) := hl.1
      have hTpos : 0 < d.T := by omega
      have hql := hd.q_len hTpos
      have h1 : (qsOf d init (bOf d i) + (mOf d i * d.BM + r)) ≤ d.T - 1 := by omega
      have h2 : hOf d i ≤ d.H - 1 := by omega
      have h3 := Nat.mul_le_mul_right d.sqt h1
      have h4 := Nat.mul_le_mul_right d.sqh h2
      have h5 := hl.2
      simp only [qIdx]
      omega
    intro q hv1 hv2
    have hq : QFacts d init i q := by
      intro r c
      by_cases hl : validRow d init i r ∧ c.val < d.D
      · have hr : mOf d i * d.BM + r < extOf d init (bOf d i) := hl.1
        have hv := hv1 (r, c, ()) (by simpa using hl)
        obtain ⟨hq, -⟩ := hvals (bOf d i) hb
        obtain ⟨x, hx, hfin⟩ := hq (mOf d i * d.BM + r) (hOf d i) c hr hh hl.2
        have hv' : q.get2 r c = x := by
          have : some (q.get (r, c, ())) = some x := by
            rw [← hv]; exact hx
          exact Option.some.inj this |>.symm ▸ rfl
        simp only [hl, and_self, ↓reduceIte, hv']
        refine DType.val?_bf16.mpr ⟨hfin, ?_⟩
        simp only [qv, valB, hx]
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
    refine loopP_core hP hd hpre hi hs hr0 (fun n hn sn hsn st m hI => ?_) (fun st hI => ?_)
    · exact pref_trip_gen hP hd hpre hi hs hlt hq hn hsn hI
    obtain ⟨acc, deno, e_max⟩ := st
    dsimp only

    have hcbe := cbe_val hd hi hs
    refine safe_conv64.2 ?_
    by_cases hsw : 0 < d.sw
    · simp only [hsw, ite_true]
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
      have h64 : (IntV.ofNat BN : I32).toInt = BN := IntV.I32.toInt_ofNat (by norm_num [BN])
      refine safe_idiv1 (by rw [hmax]; positivity) (by rw [h64]; norm_num [BN]) fun r hr => ?_
      try simp only [pure_bind]
      refine safe_conv64.2 ?_
      have hes : (r.item * IntV.ofNat BN : I32).toInt = (extStart d i : Int) := by
        have := IntV.I32.mul_nat (a := r.item) (b := IntV.ofNat BN)
          (x := (mOf d i * d.BM - d.sw) / BN) (y := BN) (by rw [hr, hmax, h64]; norm_cast) h64
          (by simp only [BN]; omega)
        rw [this]; unfold extStart; simp only [hsw, ite_true]
      refine loopE_core hP hd hpre hi hlt (?_) hcbe hI (fun n hn sn hsn st m hI' => ?_) (fun st K hcov hKT hE => ?_)
      · show (toQv d.cm (Tensor.scalar (r.item * IntV.ofNat BN))).item.toInt = _
        rw [toQv_scalar_item, castQ_toInt, hes]
      · 
          have bridge : ∀ (cbe sn : I64) (st : LoopSt d),
              Translated.Claims.ExtendAttn.gen_fwd_kernel_qo_i64_L459_3 d.sw (d.k.ptr 0) (d.v.ptr 0)
                (FloatV.hostF32 d.sm_scale) (IntV.ofNat d.skt) (IntV.ofNat d.skh) (IntV.ofNat d.svt) (IntV.ofNat d.svh)
                d.BD d.BD d.BM BN s.cur_block_m s.cur_kv_head s.cur_seq_extend_start_idx
                (tl.arange 0 d.BD) (tl.arange 0 d.BD) (tl.arange 0 d.BM) (maskM d s) (maskD d)
                (maskD d) q (tl.arange 0 BN) cbe sn st =
              extBody d s none (maskM d s) q cbe sn st := by
            intro cbe sn st
            unfold Translated.Claims.ExtendAttn.gen_fwd_kernel_qo_i64_L459_3 extBody
            by_cases hsw' : 0 < d.sw
            · have hsk : (d.cm || decide (0 < d.sw)) = true := by simp [hc, hsw']
              simp only [hsw', hsk, ite_true, pure_bind, bind_assoc]
              rfl
            · have hsk : ¬ (d.cm || decide (0 < d.sw)) = true := by simp [hc, hsw']
              simp only [hsw', hsk, ite_false, pure_bind, bind_assoc]
              rfl
          have hI'' := hI'
          have key := ext_trip_safe hP hd hpre hi hs hlt hcmok hq hn hcbe hsn hI''
          exact Eq.mp (congrArg (Safe _ _ _ _ _) (bridge _ _ _).symm) key
      · 
          obtain ⟨acc, deno, e_max⟩ := st
          dsimp only
          obtain ⟨hb, hh, hmN⟩ := prog_range hi
          have hbm := bm_le hd
          have hnb := hd.nb_lt
          have hH := hd.H_lt
          have hsz := req_sizes hpre hb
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
            (fun ix : Idx [d.BM, d.BD] => decide (validRow d init i ix.1 ∧ ix.2.1.val < d.D))
            (fun ix => oIdx d (qsOf d init (bOf d i) + (mOf d i * d.BM + ix.1)) (hOf d i) ix.2.1)
            ?hm ?hp ?hin ?hinj hpre.2.2.2.1 ?hW ?hk
          case hm =>
            rintro ⟨r, e, ⟨⟩⟩
            have h1 := maskM_lane hd hi hs r
            change ((maskM d s).get1 r && IntV.lt ((tl.arange 0 d.BD).get1 e) (IntV.ofNat d.D)) = _
            have hD : d.D < 2 ^ 31 := by have := hd.D_le; have := hd.bd_le; omega
            rw [h1, IntV.lt_eq, IntV.I32.toInt_tl_arange (by have := hd.bd_le; omega),
              IntV.I32.toInt_ofNat (by simpa using hD)]
            simp
          case hp =>
            rintro ⟨r, e, ⟨⟩⟩ hen
            simp only [decide_eq_true_eq] at hen
            exact ptr0_add d.o (offsO d s) (r, e, ()) (offsO_lane hd hpre hi hs r e hen.1 hen.2)
          case hin =>
            rintro ⟨r, e, ⟨⟩⟩ hen
            simp only [decide_eq_true_eq] at hen
            obtain ⟨hv, he⟩ := hen
            have hTpos : 0 < d.T := by unfold validRow at hv; omega
            have hl := hd.o_len hTpos
            have ht : qsOf d init (bOf d i) + (mOf d i * d.BM + r) ≤ d.T - 1 := by unfold validRow at hv; omega
            have h1 : (qsOf d init (bOf d i) + (mOf d i * d.BM + r)) * d.sot ≤ (d.T - 1) * d.sot :=
              Nat.mul_le_mul_right _ ht
            have h2 : hOf d i * d.soh ≤ (d.H - 1) * d.soh := Nat.mul_le_mul_right _ (by omega)
            simp only [oIdx]
            omega
          case hinj =>
            rintro ⟨r, e, ⟨⟩⟩ ⟨r', e', ⟨⟩⟩ hen hen' hg
            simp only [decide_eq_true_eq] at hen hen'
            obtain ⟨hv, he⟩ := hen
            obtain ⟨hv', he'⟩ := hen'
            have ht : qsOf d init (bOf d i) + (mOf d i * d.BM + r) < d.T := by unfold validRow at hv; omega
            have ht' : qsOf d init (bOf d i) + (mOf d i * d.BM + r') < d.T := by unfold validRow at hv'; omega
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
            obtain ⟨hfin, hbound⟩ := epi_out hP hd hpre hi hE hcov hKT ⟨r, hr⟩ ⟨e, heB⟩ hv he hdiv
              (hcv (⟨r, hr⟩, ⟨e, heB⟩, ()))
            exact ⟨o16.get (⟨r, hr⟩, ⟨e, heB⟩, ()),
              hrd (⟨r, hr⟩, ⟨e, heB⟩, ()) (by simp [hv, he]), hfin, hbound⟩
    · simp only [hsw, ite_false]
      try simp only [pure_bind]
      refine safe_conv64.2 ?_
      refine loopE_core hP hd hpre hi hlt (?_) hcbe hI (fun n hn sn hsn st m hI' => ?_) (fun st K hcov hKT hE => ?_)
      · show (toQv d.cm (Tensor.scalar (IntV.ofInt 0 : I32))).item.toInt = _
        rw [toQv_scalar_item, castQ_toInt, IntV.toInt_ofInt_zero]; unfold extStart; simp [hsw]
      · 
          have bridge : ∀ (cbe sn : I64) (st : LoopSt d),
              Translated.Claims.ExtendAttn.gen_fwd_kernel_qo_i64_L459_3 d.sw (d.k.ptr 0) (d.v.ptr 0)
                (FloatV.hostF32 d.sm_scale) (IntV.ofNat d.skt) (IntV.ofNat d.skh) (IntV.ofNat d.svt) (IntV.ofNat d.svh)
                d.BD d.BD d.BM BN s.cur_block_m s.cur_kv_head s.cur_seq_extend_start_idx
                (tl.arange 0 d.BD) (tl.arange 0 d.BD) (tl.arange 0 d.BM) (maskM d s) (maskD d)
                (maskD d) q (tl.arange 0 BN) cbe sn st =
              extBody d s none (maskM d s) q cbe sn st := by
            intro cbe sn st
            unfold Translated.Claims.ExtendAttn.gen_fwd_kernel_qo_i64_L459_3 extBody
            by_cases hsw' : 0 < d.sw
            · have hsk : (d.cm || decide (0 < d.sw)) = true := by simp [hc, hsw']
              simp only [hsw', hsk, ite_true, pure_bind, bind_assoc]
              rfl
            · have hsk : ¬ (d.cm || decide (0 < d.sw)) = true := by simp [hc, hsw']
              simp only [hsw', hsk, ite_false, pure_bind, bind_assoc]
              rfl
          have hI'' := hI'
          have key := ext_trip_safe hP hd hpre hi hs hlt hcmok hq hn hcbe hsn hI''
          exact Eq.mp (congrArg (Safe _ _ _ _ _) (bridge _ _ _).symm) key
      · 
          obtain ⟨acc, deno, e_max⟩ := st
          dsimp only
          obtain ⟨hb, hh, hmN⟩ := prog_range hi
          have hbm := bm_le hd
          have hnb := hd.nb_lt
          have hH := hd.H_lt
          have hsz := req_sizes hpre hb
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
            (fun ix : Idx [d.BM, d.BD] => decide (validRow d init i ix.1 ∧ ix.2.1.val < d.D))
            (fun ix => oIdx d (qsOf d init (bOf d i) + (mOf d i * d.BM + ix.1)) (hOf d i) ix.2.1)
            ?hm ?hp ?hin ?hinj hpre.2.2.2.1 ?hW ?hk
          case hm =>
            rintro ⟨r, e, ⟨⟩⟩
            have h1 := maskM_lane hd hi hs r
            change ((maskM d s).get1 r && IntV.lt ((tl.arange 0 d.BD).get1 e) (IntV.ofNat d.D)) = _
            have hD : d.D < 2 ^ 31 := by have := hd.D_le; have := hd.bd_le; omega
            rw [h1, IntV.lt_eq, IntV.I32.toInt_tl_arange (by have := hd.bd_le; omega),
              IntV.I32.toInt_ofNat (by simpa using hD)]
            simp
          case hp =>
            rintro ⟨r, e, ⟨⟩⟩ hen
            simp only [decide_eq_true_eq] at hen
            exact ptr0_add d.o (offsO d s) (r, e, ()) (offsO_lane hd hpre hi hs r e hen.1 hen.2)
          case hin =>
            rintro ⟨r, e, ⟨⟩⟩ hen
            simp only [decide_eq_true_eq] at hen
            obtain ⟨hv, he⟩ := hen
            have hTpos : 0 < d.T := by unfold validRow at hv; omega
            have hl := hd.o_len hTpos
            have ht : qsOf d init (bOf d i) + (mOf d i * d.BM + r) ≤ d.T - 1 := by unfold validRow at hv; omega
            have h1 : (qsOf d init (bOf d i) + (mOf d i * d.BM + r)) * d.sot ≤ (d.T - 1) * d.sot :=
              Nat.mul_le_mul_right _ ht
            have h2 : hOf d i * d.soh ≤ (d.H - 1) * d.soh := Nat.mul_le_mul_right _ (by omega)
            simp only [oIdx]
            omega
          case hinj =>
            rintro ⟨r, e, ⟨⟩⟩ ⟨r', e', ⟨⟩⟩ hen hen' hg
            simp only [decide_eq_true_eq] at hen hen'
            obtain ⟨hv, he⟩ := hen
            obtain ⟨hv', he'⟩ := hen'
            have ht : qsOf d init (bOf d i) + (mOf d i * d.BM + r) < d.T := by unfold validRow at hv; omega
            have ht' : qsOf d init (bOf d i) + (mOf d i * d.BM + r') < d.T := by unfold validRow at hv'; omega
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
            obtain ⟨hfin, hbound⟩ := epi_out hP hd hpre hi hE hcov hKT ⟨r, hr⟩ ⟨e, heB⟩ hv he hdiv
              (hcv (⟨r, hr⟩, ⟨e, heB⟩, ()))
            exact ⟨o16.get (⟨r, hr⟩, ⟨e, heB⟩, ()),
              hrd (⟨r, hr⟩, ⟨e, heB⟩, ()) (by simp [hv, he]), hfin, hbound⟩

  · exact absurd hc (by simp)

end Claims.ExtendAttn
