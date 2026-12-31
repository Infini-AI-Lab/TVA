import Proof.PrefTiles
import Proof.PrefGlue
import Proof.RowFacts
import Proof.Load
import Proof.Lanes

/-!
# One trip of the cached-part loop

`pref_trip_gen` walks the generated body `gen_fwd_kernel_i64_none_L268` for one trip: the tile skip, the loads of the slots, `k` and
`v`, the score `tl.dot`, the online-softmax update and the second `tl.dot`; the collected
relations (`PrefData`) carry the invariant (`pref_trip`).
-/

namespace Claims.ExtendAttn

open TVA

theorem pref_not_not_true {b : Bool} (h : ¬ (!b) = true) : b = true := by simpa using h

set_option maxHeartbeats 8000000 in
/-- **One cached-part trip** of the translated kernel (`int64` signature, `SLIDING_WINDOW_SIZE` a runtime
compile-time constant) keeps the invariant and writes nothing. The walk runs on the generated text
`gen_fwd_kernel_i64_none_L268`. -/
theorem pref_trip_gen {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (pu : PreU d init) {i : Nat} (hi : i < (launch d).size) {s : Sc d} (hs : ScOk pu i s)
    (_hm : mOf d i * d.BM < pu.ext (bOf d i)) {q : Tensor [d.BM, d.BD] BF16}
    (hq : QFacts pu i q) {n : Nat} (hn : n < pu.tpre (bOf d i)) {sn : I32}
    (hsn : sn.toInt = ((BN * n : Nat) : Int)) {st : LoopSt d} {m : Mem}
    (hI : LoopInvP pu i n st m) :
    Safe ((launch d).env P) (Rf d) ∅ (fun st' m' => LoopInvP pu i (n + 1) st' m') m
      (Translated.Claims.ExtendAttn.gen_fwd_kernel_i64_none_L268 (d.kb.ptr 0) (d.vb.ptr 0) (d.kvi.ptr 0)
        (FloatV.hostF32 d.sm_scale) (FloatV.hostF32 one64) (FloatV.hostF32 one64) (IntV.ofNat d.sbkt)
        (IntV.ofNat d.sbkh) (IntV.ofNat d.sbvt) (IntV.ofNat d.sbvh) d.sw d.BD d.BD d.BM s.cur_block_m
        s.cur_kv_head s.cur_seq_kv_start_idx s.cur_seq_len_prefix (tl.arange 0 d.BD) (tl.arange 0 d.BD)
        (tl.arange 0 d.BM) (maskM d s) ((tl.arange 0 d.BD).ltS (IntV.ofNat d.D))
        ((tl.arange 0 d.BD).ltS (IntV.ofNat d.D)) q (tl.arange 0 BN) sn st) := by
  obtain ⟨hm0, hI2⟩ := hI
  have hm0' := hm0.symm
  subst hm0'
  have hIfull : LoopInvP pu i n st init := ⟨rfl, hI2⟩
  obtain ⟨acc, deno, e_max⟩ := st
  unfold Translated.Claims.ExtendAttn.gen_fwd_kernel_i64_none_L268
  by_cases hsw : 0 < d.sw
  on_goal 1 =>
    simp only [hsw, ite_true, pure_bind, bind_assoc]
    refine safe_convB.2 ?_
    try dsimp only
    split
    swap
    · rename_i hc
      have hsk : PrefSkip d s sn := by
        refine ⟨hsw, ?_⟩
        simp only [finalMaskP, hsw, ite_true]
        exact pref_not_not_true hc
      exact safe_ret (pref_skip_inv hd pu hi hs hn hsn hsk hIfull)
    simp only [bind_assoc, pure_bind]
  on_goal 2 =>
    simp only [hsw, ite_false, pure_bind, bind_assoc]
    try simp only [Bool.not_false, ite_true, bind_assoc, pure_bind]
  all_goals
    refine safe_conv64.2 ?_
    have hb := (prog_range hi).1
    obtain ⟨-, -, hrs3, -⟩ := req_sizes pu hb
    refine safe_load_en d.kvi (fun c : Idx [BN] => decide (BN * n + c.1.val < pu.pre (bOf d i)))
      (fun c : Idx [BN] => pu.ks (bOf d i) + (BN * n + c.1.val)) (V := kviElems d) ?_ ?_ ?_ ?_ pu.vkvi
      (rf_kvi d) fun kvloc hk1 hk2 => ?_
    · rintro ⟨c, ⟨⟩⟩; exact maskNP_lane hd pu hi hs hn hsn c
    · rintro ⟨c, ⟨⟩⟩ _; exact kvi_ptr_lane pu hs hsn c
    · rintro ⟨c, ⟨⟩⟩ hc
      have := hd.kvi_len
      simp only [decide_eq_true_eq] at hc
      dsimp only; omega
    · rintro ⟨c, ⟨⟩⟩ hc
      simp only [decide_eq_true_eq] at hc
      exact ⟨_, by dsimp only; omega, rfl⟩
    have hKV := kvloc_facts pu hi hk1 hk2
    refine safe_conv64.2 ?_
    refine safe_conv64.2 ?_
    refine safe_conv64.2 ?_
    refine convert_zero_safe fun ok hok => ?_
    refine safe_load_en d.kb
      (fun x : Idx [d.BD, BN] => decide (BN * n + x.2.1.val < pu.pre (bOf d i) ∧ x.1.val < d.D))
      (fun x : Idx [d.BD, BN] => kbIdx d (pu.slot (bOf d i) (BN * n + x.2.1.val)) (kvh d (hOf d i)) x.1.val)
      (V := kbElems d) ?_ ?_ ?_ ?_ pu.vkb (rf_kb d) fun k hkk1 hkk2 => ?_
    · rintro ⟨e, c, ⟨⟩⟩
      show ((maskNP d s sn).get1 c && ((tl.arange 0 d.BD : Tensor [d.BD] I32).ltS (IntV.ofNat d.D : I32)).get1 e) = _
      rw [maskNP_lane hd pu hi hs hn hsn c, maskD_lane' hd e]
      simp
    · rintro ⟨e, c, ⟨⟩⟩ hen
      simp only [decide_eq_true_eq] at hen
      have hsl := hKV c
      simp only [hen.1, ite_true] at hsl
      obtain ⟨sl, -, -, hlt, hel⟩ := slot_read pu hb hen.1
      have hS : pu.slot (bOf d i) (BN * n + c.val) < d.S := by omega
      refine Tensor.get_ptrAdd_zero d.kb _ _ ?_
      have := gather_lane_toInt hd pu hi hs (kv := kvloc.get1 c) hsl hS (st := d.sbkt) (sh := d.sbkh)
        (len := d.kb.len) hd.strides_lt.2.2.2.2.2.2.2.2.1 hd.strides_lt.2.2.2.2.2.2.2.2.2.1
        hd.heads_nat.2.2.2.2.1 (hd.kb_len (by omega)) (pu.vkb.len_le_of_bytes2 rfl)
        (ev := (tl.arange 0 d.BD : Tensor [d.BD] I32).get1 e) hen.2
        (IntV.I32.toInt_tl_arange (n := d.BD) (by have := hd.bd_le; omega) e)
      exact this
    · rintro ⟨e, c, ⟨⟩⟩ hen
      simp only [decide_eq_true_eq] at hen
      have hsl := hKV c
      simp only [hen.1, ite_true] at hsl
      obtain ⟨sl, -, -, hlt, hel⟩ := slot_read pu hb hen.1
      have hS : pu.slot (bOf d i) (BN * n + c.val) < d.S := by omega
      exact gather_idx_lt hS (kvh_lt' hd (prog_range hi).2.1) hen.2 (hd.kb_len (by omega))
    · rintro ⟨e, c, ⟨⟩⟩ hen
      simp only [decide_eq_true_eq] at hen
      have hS := slot_lt pu hb hen.1
      exact ⟨_, _, _, hS, kvh_lt' hd (prog_range hi).2.1, hen.2, rfl⟩
    have hKF := kFacts_of_load hd pu hi hkk1 hkk2 hok
    have hQ16 := hq
    refine safe_dot (hP.dotTotal _ _ _ _) fun qk0 hqk0 => ?_
    refine safe_mul fun ss hss => ?_
    refine safe_mul fun qk1 hqk1 => ?_
    refine safe_max1 (by decide) true fun row_max hrm => ?_
    refine safe_maximum fun n_e_max hnm => ?_
    refine safe_sub fun x1 hx1 => ?_
    refine safe_math (fun _ => hP.mathTotal _ _ _) fun re hre => ?_
    refine safe_sub fun x2 hx2 => ?_
    refine safe_math (fun _ => hP.mathTotal _ _ _) fun p hp => ?_
    refine safe_sum1 (by decide) fun sm hsm => ?_
    refine safe_mul_add fun deno' hden => ?_
    refine safe_conv64.2 ?_
    refine safe_conv64.2 ?_
    refine safe_conv64.2 ?_
    refine convert_zero_safe fun okv hokv => ?_
    refine safe_load_en d.vb
      (fun x : Idx [BN, d.BD] => decide (BN * n + x.1.val < pu.pre (bOf d i) ∧ x.2.1.val < d.D))
      (fun x : Idx [BN, d.BD] => vbIdx d (pu.slot (bOf d i) (BN * n + x.1.val)) (kvh d (hOf d i)) x.2.1.val)
      (V := vbElems d) ?_ ?_ ?_ ?_ pu.vvb (rf_vb d) fun v hvv1 hvv2 => ?_
    · rintro ⟨c, e, ⟨⟩⟩
      show ((maskNP d s sn).get1 c && ((tl.arange 0 d.BD : Tensor [d.BD] I32).ltS (IntV.ofNat d.D : I32)).get1 e) = _
      rw [maskNP_lane hd pu hi hs hn hsn c, maskD_lane' hd e]
      simp
    · rintro ⟨c, e, ⟨⟩⟩ hen
      simp only [decide_eq_true_eq] at hen
      have hsl := hKV c
      simp only [hen.1, ite_true] at hsl
      obtain ⟨sl, -, -, hlt, hel⟩ := slot_read pu hb hen.1
      have hS : pu.slot (bOf d i) (BN * n + c.val) < d.S := by omega
      refine Tensor.get_ptrAdd_zero d.vb _ _ ?_
      have := gather_lane_toInt hd pu hi hs (kv := kvloc.get1 c) hsl hS (st := d.sbvt) (sh := d.sbvh)
        (len := d.vb.len) hd.strides_lt.2.2.2.2.2.2.2.2.2.2.1 hd.strides_lt.2.2.2.2.2.2.2.2.2.2.2
        hd.heads_nat.2.2.2.2.2 (hd.vb_len (by omega)) (pu.vvb.len_le_of_bytes2 rfl)
        (ev := (tl.arange 0 d.BD : Tensor [d.BD] I32).get1 e) hen.2
        (IntV.I32.toInt_tl_arange (n := d.BD) (by have := hd.bd_le; omega) e)
      exact this
    · rintro ⟨c, e, ⟨⟩⟩ hen
      simp only [decide_eq_true_eq] at hen
      have hsl := hKV c
      simp only [hen.1, ite_true] at hsl
      obtain ⟨sl, -, -, hlt, hel⟩ := slot_read pu hb hen.1
      have hS : pu.slot (bOf d i) (BN * n + c.val) < d.S := by omega
      exact gather_idx_lt hS (kvh_lt' hd (prog_range hi).2.1) hen.2 (hd.vb_len (by omega))
    · rintro ⟨c, e, ⟨⟩⟩ hen
      simp only [decide_eq_true_eq] at hen
      have hS := slot_lt pu hb hen.1
      exact ⟨_, _, _, hS, kvh_lt' hd (prog_range hi).2.1, hen.2, rfl⟩
    have hVF := vFacts_of_load hd pu hi hvv1 hvv2 hokv
    refine safe_cvt ⟨Format.binary32_std, Format.bfloat16_std, Or.inl rfl⟩ fun p16 hp16 => ?_
    refine safe_dot (hP.dotTotal _ _ _ _) fun dotv hdotv => ?_
    refine safe_mul fun a1 ha1 => ?_
    refine safe_mul fun a2 ha2 => ?_
    refine safe_addc fun acc' hadd => ?_
    let R : PrefData P true d.BM d.BD (FloatV.hostF32 d.sm_scale) :=
      { q16 := q, k := k, v := v, FM := _, acc := acc, deno := deno,
        e_max := e_max, ss := ss.item, qk0 := qk0, qk1 := qk1, row_max := row_max,
        n_e_max := n_e_max, x1 := x1, re := re, x2 := x2, p := p, sm := sm, deno' := deno',
        p16 := p16, dotv := dotv, a1 := a1, a2 := a2, acc' := acc',
        hss := hss (), hdot1 := hqk0, hmul1 := hqk1, hmax := hrm, hnm := hnm, hsub1 := hx1,
        hexp1 := hre, hsub2 := hx2, hexp2 := hp, hsum := hsm, hden := hden, hcvt := hp16,
        hdot2 := hdotv, hmul2 := ha1, hmul3 := ha2, hadd := hadd }
    have hFM : ∀ (r : Fin d.BM) (c : Fin BN),
        R.FM.get2 r c = (decide (validRow pu i r) && vP pu i r n c) := by
      intro r c
      have h := finalMaskP_lane hd pu hi hs hn hsn r c
      first
        | (simp only [finalMaskP, hsw] at h; exact h)
        | (simp only [finalMaskP, hsw, ite_false] at h; exact h)
    have key := pref_trip hP hd pu hi hn rfl R hQ16 hKF hVF hFM hI2
    exact safe_ret ⟨rfl, key⟩


/-- The same trip at the signature with a window and the custom mask (`gen_fwd_kernel_i32_some_L268` is
the `int64` signature's body with a window). -/
theorem pref_trip_genA {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (pu : PreU d init) {i : Nat} (hi : i < (launch d).size) {s : Sc d} (hs : ScOk pu i s)
    (hm : mOf d i * d.BM < pu.ext (bOf d i)) {q : Tensor [d.BM, d.BD] BF16}
    (hq : QFacts pu i q) {n : Nat} (hn : n < pu.tpre (bOf d i)) {sn : I32}
    (hsn : sn.toInt = ((BN * n : Nat) : Int)) {st : LoopSt d} {m : Mem}
    (hI : LoopInvP pu i n st m) (hsw : 0 < d.sw) :
    Safe ((launch d).env P) (Rf d) ∅ (fun st' m' => LoopInvP pu i (n + 1) st' m') m
      (Translated.Claims.ExtendAttn.gen_fwd_kernel_i32_some_L268 (d.kb.ptr 0) (d.vb.ptr 0) (d.kvi.ptr 0)
        (FloatV.hostF32 d.sm_scale) (FloatV.hostF32 one64) (FloatV.hostF32 one64) (IntV.ofNat d.sbkt)
        (IntV.ofNat d.sbkh) (IntV.ofNat d.sbvt) (IntV.ofNat d.sbvh) d.sw d.BD d.BD d.BM s.cur_block_m
        s.cur_kv_head s.cur_seq_kv_start_idx s.cur_seq_len_prefix (tl.arange 0 d.BD) (tl.arange 0 d.BD)
        (tl.arange 0 d.BM) (maskM d s) ((tl.arange 0 d.BD).ltS (IntV.ofNat d.D))
        ((tl.arange 0 d.BD).ltS (IntV.ofNat d.D)) q (tl.arange 0 BN) sn st) := by
  have e : Translated.Claims.ExtendAttn.gen_fwd_kernel_i32_some_L268 (d.kb.ptr 0) (d.vb.ptr 0) (d.kvi.ptr 0)
        (FloatV.hostF32 d.sm_scale) (FloatV.hostF32 one64) (FloatV.hostF32 one64) (IntV.ofNat d.sbkt)
        (IntV.ofNat d.sbkh) (IntV.ofNat d.sbvt) (IntV.ofNat d.sbvh) d.sw d.BD d.BD d.BM s.cur_block_m
        s.cur_kv_head s.cur_seq_kv_start_idx s.cur_seq_len_prefix (tl.arange 0 d.BD) (tl.arange 0 d.BD)
        (tl.arange 0 d.BM) (maskM d s) ((tl.arange 0 d.BD).ltS (IntV.ofNat d.D))
        ((tl.arange 0 d.BD).ltS (IntV.ofNat d.D)) q (tl.arange 0 BN) sn st =
      Translated.Claims.ExtendAttn.gen_fwd_kernel_i64_none_L268 (d.kb.ptr 0) (d.vb.ptr 0) (d.kvi.ptr 0)
        (FloatV.hostF32 d.sm_scale) (FloatV.hostF32 one64) (FloatV.hostF32 one64) (IntV.ofNat d.sbkt)
        (IntV.ofNat d.sbkh) (IntV.ofNat d.sbvt) (IntV.ofNat d.sbvh) d.sw d.BD d.BD d.BM s.cur_block_m
        s.cur_kv_head s.cur_seq_kv_start_idx s.cur_seq_len_prefix (tl.arange 0 d.BD) (tl.arange 0 d.BD)
        (tl.arange 0 d.BM) (maskM d s) ((tl.arange 0 d.BD).ltS (IntV.ofNat d.D))
        ((tl.arange 0 d.BD).ltS (IntV.ofNat d.D)) q (tl.arange 0 BN) sn st := by
    unfold Translated.Claims.ExtendAttn.gen_fwd_kernel_i32_some_L268
      Translated.Claims.ExtendAttn.gen_fwd_kernel_i64_none_L268
    simp only [hsw, ite_true, pure_bind, bind_assoc]
  rw [e]
  exact pref_trip_gen hP hd pu hi hs hm hq hn hsn hI

/-- The same trip at the signature without a window (`gen_fwd_kernel_i32_some_L268_2` is the `int64`
signature's body without a window). -/
theorem pref_trip_genB {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (pu : PreU d init) {i : Nat} (hi : i < (launch d).size) {s : Sc d} (hs : ScOk pu i s)
    (hm : mOf d i * d.BM < pu.ext (bOf d i)) {q : Tensor [d.BM, d.BD] BF16}
    (hq : QFacts pu i q) {n : Nat} (hn : n < pu.tpre (bOf d i)) {sn : I32}
    (hsn : sn.toInt = ((BN * n : Nat) : Int)) {st : LoopSt d} {m : Mem}
    (hI : LoopInvP pu i n st m) (hsw : ¬ 0 < d.sw) :
    Safe ((launch d).env P) (Rf d) ∅ (fun st' m' => LoopInvP pu i (n + 1) st' m') m
      (Translated.Claims.ExtendAttn.gen_fwd_kernel_i32_some_L268_2 (d.kb.ptr 0) (d.vb.ptr 0) (d.kvi.ptr 0)
        (FloatV.hostF32 d.sm_scale) (FloatV.hostF32 one64) (FloatV.hostF32 one64) (IntV.ofNat d.sbkt)
        (IntV.ofNat d.sbkh) (IntV.ofNat d.sbvt) (IntV.ofNat d.sbvh) d.BD d.BD d.BM
        s.cur_kv_head s.cur_seq_kv_start_idx s.cur_seq_len_prefix (tl.arange 0 d.BD) (tl.arange 0 d.BD)
        (maskM d s) ((tl.arange 0 d.BD).ltS (IntV.ofNat d.D))
        ((tl.arange 0 d.BD).ltS (IntV.ofNat d.D)) q (tl.arange 0 BN) sn st) := by
  have e : Translated.Claims.ExtendAttn.gen_fwd_kernel_i32_some_L268_2 (d.kb.ptr 0) (d.vb.ptr 0) (d.kvi.ptr 0)
        (FloatV.hostF32 d.sm_scale) (FloatV.hostF32 one64) (FloatV.hostF32 one64) (IntV.ofNat d.sbkt)
        (IntV.ofNat d.sbkh) (IntV.ofNat d.sbvt) (IntV.ofNat d.sbvh) d.BD d.BD d.BM
        s.cur_kv_head s.cur_seq_kv_start_idx s.cur_seq_len_prefix (tl.arange 0 d.BD) (tl.arange 0 d.BD)
        (maskM d s) ((tl.arange 0 d.BD).ltS (IntV.ofNat d.D))
        ((tl.arange 0 d.BD).ltS (IntV.ofNat d.D)) q (tl.arange 0 BN) sn st =
      Translated.Claims.ExtendAttn.gen_fwd_kernel_i64_none_L268 (d.kb.ptr 0) (d.vb.ptr 0) (d.kvi.ptr 0)
        (FloatV.hostF32 d.sm_scale) (FloatV.hostF32 one64) (FloatV.hostF32 one64) (IntV.ofNat d.sbkt)
        (IntV.ofNat d.sbkh) (IntV.ofNat d.sbvt) (IntV.ofNat d.sbvh) d.sw d.BD d.BD d.BM s.cur_block_m
        s.cur_kv_head s.cur_seq_kv_start_idx s.cur_seq_len_prefix (tl.arange 0 d.BD) (tl.arange 0 d.BD)
        (tl.arange 0 d.BM) (maskM d s) ((tl.arange 0 d.BD).ltS (IntV.ofNat d.D))
        ((tl.arange 0 d.BD).ltS (IntV.ofNat d.D)) q (tl.arange 0 BN) sn st := by
    unfold Translated.Claims.ExtendAttn.gen_fwd_kernel_i32_some_L268_2
      Translated.Claims.ExtendAttn.gen_fwd_kernel_i64_none_L268
    simp only [hsw, ite_false, pure_bind, bind_assoc]
  rw [e]
  exact pref_trip_gen hP hd pu hi hs hm hq hn hsn hI

end Claims.ExtendAttn
