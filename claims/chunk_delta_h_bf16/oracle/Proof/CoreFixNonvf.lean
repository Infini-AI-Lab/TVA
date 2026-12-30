import Proof.Body

/-!
# `chunk_delta_h_bf16`: one program (fixed length, `[K, V]` layout)

The generated kernel's program after `program_id` decodes its sequence, value head and block of value
columns, reads or computes its sequence's bounds, and runs the state blocks, the main loop and the
final stores. Walked straight from the generated text (the signatures' `gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_*`).
-/

namespace Claims.ChunkDeltaH.P

open TVA

open Translated.Claims.ChunkDeltaH in
set_option maxHeartbeats 16000000 in
theorem safe_core_fix_nonvf {d : Inst} (hd : d.ok) {E : Env} (_hP : Device E.P) {init : Mem}
    (hpre : Pre d init) (hvf : d.vf = false) (hfix : d.varlen = false)
    (hT1G : d.useG = true → TripFixNonvfG d E init) (hT1N : d.useG = false → TripFixNonvfN d E init)
    (D : DType) (hD : D = .i32 ∨ D = .i64) (cuB : Buf D)
    {i : Nat} (hi : i < gridN d) (c : Ctx) (hc : c.pid 0 = i) :
    Safe E (Rset d) (W d i) (fun _ m => Q d init i m) init
      ((chunk_gated_delta_rule_fwd_kernel_h_blockdim64 (dt_cuD := D) (d.k.ptr 0) (d.u.ptr 0) (d.w.ptr 0) (d.vn.ptr 0)
        (if d.useG then some (d.g.ptr 0) else none) (d.h.ptr 0) (if d.useH0 then some (d.hin.ptr 0) else none)
        (if d.storeHt then some (d.ht.ptr 0) else none) (if d.varlen then some (cuB.ptr 0) else none)
        (if d.varlen then some (d.co.ptr 0) else none) (IntV.ofNat d.T)
        d.H d.HV d.K d.V d.useG d.useH0 d.storeHt d.vf d.varlen).body c) := by
  obtain ⟨hn, hhv, hjv, -⟩ := decode hd hi
  all_goals cases hG : d.useG <;> cases hU : d.useH0 <;> cases hS : d.storeHt
  on_goal 1 => (refine safe_of_kernel_eq (k' := gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_none_none_none_none_no_vf (d.k.ptr 0) (d.u.ptr 0) (d.w.ptr 0) (d.vn.ptr 0) (d.h.ptr 0) (IntV.ofNat d.T) d.H d.HV d.K d.V) (by rcases hD with rfl | rfl <;> (rw [hvf, hfix]; rfl)) ?_; simp (config := {zeta := false}) only [gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_none_none_none_none_no_vf])
  on_goal 2 => (refine safe_of_kernel_eq (k' := gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_none_none_some_none_no_vf (d.k.ptr 0) (d.u.ptr 0) (d.w.ptr 0) (d.vn.ptr 0) (d.h.ptr 0) (d.ht.ptr 0) (IntV.ofNat d.T) d.H d.HV d.K d.V) (by rcases hD with rfl | rfl <;> (rw [hvf, hfix]; rfl)) ?_; simp (config := {zeta := false}) only [gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_none_none_some_none_no_vf])
  on_goal 3 => (refine safe_of_kernel_eq (k' := gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_none_some_none_none_no_vf (d.k.ptr 0) (d.u.ptr 0) (d.w.ptr 0) (d.vn.ptr 0) (d.h.ptr 0) (d.hin.ptr 0) (IntV.ofNat d.T) d.H d.HV d.K d.V) (by rcases hD with rfl | rfl <;> (rw [hvf, hfix]; rfl)) ?_; simp (config := {zeta := false}) only [gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_none_some_none_none_no_vf])
  on_goal 4 => (refine safe_of_kernel_eq (k' := gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_none_some_some_none_no_vf (d.k.ptr 0) (d.u.ptr 0) (d.w.ptr 0) (d.vn.ptr 0) (d.h.ptr 0) (d.hin.ptr 0) (d.ht.ptr 0) (IntV.ofNat d.T) d.H d.HV d.K d.V) (by rcases hD with rfl | rfl <;> (rw [hvf, hfix]; rfl)) ?_; simp (config := {zeta := false}) only [gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_none_some_some_none_no_vf])
  on_goal 5 => (refine safe_of_kernel_eq (k' := gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_some_none_none_none_no_vf (d.k.ptr 0) (d.u.ptr 0) (d.w.ptr 0) (d.vn.ptr 0) (d.g.ptr 0) (d.h.ptr 0) (IntV.ofNat d.T) d.H d.HV d.K d.V) (by rcases hD with rfl | rfl <;> (rw [hvf, hfix]; rfl)) ?_; simp (config := {zeta := false}) only [gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_some_none_none_none_no_vf])
  on_goal 6 => (refine safe_of_kernel_eq (k' := gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_some_none_some_none_no_vf (d.k.ptr 0) (d.u.ptr 0) (d.w.ptr 0) (d.vn.ptr 0) (d.g.ptr 0) (d.h.ptr 0) (d.ht.ptr 0) (IntV.ofNat d.T) d.H d.HV d.K d.V) (by rcases hD with rfl | rfl <;> (rw [hvf, hfix]; rfl)) ?_; simp (config := {zeta := false}) only [gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_some_none_some_none_no_vf])
  on_goal 7 => (refine safe_of_kernel_eq (k' := gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_some_some_none_none_no_vf (d.k.ptr 0) (d.u.ptr 0) (d.w.ptr 0) (d.vn.ptr 0) (d.g.ptr 0) (d.h.ptr 0) (d.hin.ptr 0) (IntV.ofNat d.T) d.H d.HV d.K d.V) (by rcases hD with rfl | rfl <;> (rw [hvf, hfix]; rfl)) ?_; simp (config := {zeta := false}) only [gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_some_some_none_none_no_vf])
  on_goal 8 => (refine safe_of_kernel_eq (k' := gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_some_some_some_none_no_vf (d.k.ptr 0) (d.u.ptr 0) (d.w.ptr 0) (d.vn.ptr 0) (d.g.ptr 0) (d.h.ptr 0) (d.hin.ptr 0) (d.ht.ptr 0) (IntV.ofNat d.T) d.H d.HV d.K d.V) (by rcases hD with rfl | rfl <;> (rw [hvf, hfix]; rfl)) ?_; simp (config := {zeta := false}) only [gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_some_some_some_none_no_vf])
  all_goals
    have hNVp : 0 < NV d := by have := hd.V_pos; unfold NV BV; omega
    have hHVp := hd.HV_pos
    have hgrid := hd.grid_lt
    have hNVb : NV d < 2 ^ 16 := by have := hd.V_lt; unfold NV BV; omega
    have hNV32 : (IntV.ofNat ((d.V + 31) / 32) : I32).toInt = (NV d : Int) := by
      have e : (d.V + 31) / 32 = NV d := by unfold NV BV; omega
      rw [e]
      exact IntV.I32.toInt_ofNat (by omega)
    have hHVi : (IntV.ofNat d.HV : I64).toInt = (d.HV : Int) := IntV.I64.toInt_ofNat (by have := hd.HV_lt; omega)
    refine safe_convert (fun _ => ConvRel.exists_i32_i64 _) fun r0 hr0 => ?_
    have hpid : r0.item.toInt = (i : Int) := by
      refine (ConvRel.toInt_i32_i64 (hr0 ())).trans ?_
      show (tl.program_id c 0).toInt = _
      rw [tl.program_id, hc]
      exact IntV.I32.toInt_ofNat (by omega)
    refine safe_convert (fun _ => ConvRel.exists_i32_i64 _) fun c1 hc1 => ?_
    have hNVc1 : c1.item.toInt = (NV d : Int) := (ConvRel.toInt_i32_i64 (hc1 ())).trans hNV32
    refine safe_irem1 (by rw [hpid]; positivity) (by rw [hNVc1]; exact_mod_cast hNVp) fun r1 hr1 => ?_
    refine safe_convert (fun _ => ConvRel.exists_i32_i64 _) fun c2 hc2 => ?_
    have hNVc2 : c2.item.toInt = (NV d : Int) := (ConvRel.toInt_i32_i64 (hc2 ())).trans hNV32
    refine safe_idiv1 (by rw [hpid]; positivity) (by rw [hNVc2]; exact_mod_cast hNVp) fun r2 hr2 => ?_
    have hnh0 : 0 ≤ r2.item.toInt := by rw [hr2, hpid, hNVc2]; positivity
    refine safe_idiv1 hnh0 (by rw [hHVi]; exact_mod_cast hHVp) fun r3 hr3 => ?_
    refine safe_irem1 hnh0 (by rw [hHVi]; exact_mod_cast hHVp) fun r4 hr4 => ?_
    have hiv : r1.item.toInt = (jvOf d i : Int) := by rw [hr1, hpid, hNVc1]; rfl
    have hinh : r2.item.toInt = ((i / NV d : Nat) : Int) := by rw [hr2, hpid, hNVc2]; rfl
    have hin : r3.item.toInt = (nOf d i : Int) := by rw [hr3, hr2, hpid, hNVc2, hHVi]; rfl
    have hih : r4.item.toInt = (hvOf d i : Int) := by rw [hr4, hr2, hpid, hNVc2, hHVi]; rfl
    have hinh' : r2.item.toInt = ((nOf d i * d.HV + hvOf d i : Nat) : Int) := by
      rw [hinh]; congr 1
      unfold nOf hvOf
      have := Nat.div_add_mod (i / NV d) d.HV
      rw [mul_comm]; exact this.symm
    have hT31 := hd.T_lt
    have hT22 := hd.T_ctx
    have hBT31 : (BT - 1) < 2 ^ 31 := by unfold BT; norm_num
    refine safe_convert (fun _ => ConvRel.exists_i32_i64 _) fun rT hrT => ?_
    refine safe_convert (fun _ => ConvRel.exists_i32_i64 _) fun rT2 hrT2 => ?_
    refine safe_convert (fun _ => ConvRel.exists_i32_i64 _) fun rT3 hrT3 => ?_
    have hT64 : rT.item.toInt = (d.T : Int) :=
      (ConvRel.toInt_i32_i64 (hrT ())).trans (IntV.I32.toInt_ofNat (by omega))
    have hTi : (IntV.ofNat d.T : I32).toInt = (d.T : Int) := IntV.I32.toInt_ofNat (by omega)
    have hBTi : (IntV.ofInt 64 : I32).toInt = (BT : Int) := by
      unfold BT; simpa using IntV.I32.toInt_ofInt (x := 64) ⟨by norm_num, by norm_num⟩
    have hB1 : (IntV.ofInt 63 : I32).toInt = ((BT - 1 : Nat) : Int) := by
      unfold BT; simpa using IntV.I32.toInt_ofInt (x := 63) ⟨by norm_num, by norm_num⟩
    have hsum : ((IntV.ofNat d.T : I32) + IntV.ofInt 63).toInt = ((d.T + (BT - 1) : Nat) : Int) :=
      IntV.add_nat hTi hB1 (by unfold BT at *; omega)
    refine safe_idiv1 (w := 32) (by rw [hsum]; positivity) (by rw [hBTi]; unfold BT; norm_num) fun rN hrN => ?_
    have hNT : rN.item.toInt = (nch d (nOf d i) : Int) := by
      rw [hrN, hsum, hBTi]
      have hl : lenOf d (nOf d i) = d.T := by simp [lenOf, hfix]
      unfold nch; rw [hl]
      have e : d.T + (BT - 1) = d.T + BT - 1 := by unfold BT; omega
      rw [e]; exact (Int.natCast_div _ _).symm
    refine safe_convert (fun _ => ConvRel.exists_i32_i64 _) fun rB hrB => ?_
    have hNT64 : rB.item.toInt = (nch d (nOf d i) : Int) := (ConvRel.toInt_i32_i64 (hrB ())).trans hNT
    have hbosv : bosOf d (nOf d i) = nOf d i * d.T := by simp [bosOf, rowOf, startOf, hfix]
    have hcbv : cbase d (nOf d i) = nOf d i * nch d (nOf d i) := by
      rw [cbase_fixed hd hfix (by omega), nch_fixed hfix]
    have hnN : nOf d i ≤ 8192 := by have := hd.N_batch.1; omega
    have hbosl : (r3.item * rT.item).toInt = (bosOf d (nOf d i) : Int) := by
      rw [hbosv]
      exact IntV.mul_nat hin hT64 (by
        have : nOf d i * d.T ≤ 8192 * 2 ^ 22 := Nat.mul_le_mul hnN hT22
        exact lt_of_le_of_lt this (by norm_num))
    have hlT : lenOf d (nOf d i) = d.T := by simp [lenOf, hfix]
    have hnchb : nch d (nOf d i) ≤ 2 ^ 16 := by
      simp only [nch, BT]; rw [hlT]; omega
    have hbohv : (r3.item * rB.item).toInt = (cbase d (nOf d i) : Int) := by
      rw [hcbv]
      exact IntV.mul_nat hin hNT64 (by
        have : nOf d i * nch d (nOf d i) ≤ 8192 * 2 ^ 16 := Nat.mul_le_mul hnN hnchb
        exact lt_of_le_of_lt this (by norm_num))
    have hTl : (IntV.ofNat d.T : I32).toInt = (d.T : Int) := hTi
    generalize rN.item = NT at hNT ⊢
    generalize r3.item * rT.item = bos at hbosl ⊢
    generalize r3.item * rB.item = boh at hbohv ⊢
    generalize r1.item = i_v at hiv ⊢
    generalize r2.item = i_nh at hinh' ⊢
    generalize r4.item = i_h at hih ⊢
    have hinh := hinh'
    have hboh := hbohv
    have hbos := hbosl
  all_goals
    obtain ⟨hvk0, hvw0, hvu0, hvg0, hvh0, hvvn0, hvh00, hvht0, -⟩ := hpre
    have hHle : d.H ≤ d.HV := Nat.le_of_dvd hd.HV_pos hd.H_dvd'
    have hHp := hd.H_pos
    refine safe_idiv1 (x := i_h) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega) ?_ fun kr hkr => ?_
    · rw [IntV.I64.toInt_ofNat (by have := hd.HV_lt; have := Nat.div_le_self d.HV d.H; omega)]
      exact_mod_cast Nat.div_pos hHle hHp
    have hkr' : kr.item.toInt = (kHead d (hvOf d i) : Int) := by
      rw [hkr, hih, IntV.I64.toInt_ofNat (by have := hd.HV_lt; have := Nat.div_le_self d.HV d.H; omega)]
      unfold kHead; push_cast; rfl
    have hhtp : d.storeHt = true → (d.ht.ptr 0 + i_nh * (IntV.ofNat d.K : I64) * (IntV.ofNat d.V : I64)) =
        d.ht.ptr ((((nOf d i) * d.HV + (hvOf d i)) * d.K * d.V : Nat) : Int) := fun hst =>
      ptr_off d.ht rfl (nv_ptr hd hn hhv hinh (hlen_ht hd hst hn hhv) (len_le_f32 (hvht0 hst)))
    have hh0p : d.useH0 = true → (d.hin.ptr 0 + i_nh * (IntV.ofNat d.K : I64) * (IntV.ofNat d.V : I64)) =
        d.hin.ptr ((((nOf d i) * d.HV + (hvOf d i)) * d.K * d.V : Nat) : Int) := fun hU =>
      ptr_off d.hin rfl (nv_ptr hd hn hhv hinh (hlen_h0 hd hU hn hhv) (len_le_f32 (hvh00 hU)))
    have hvt : d.storeHt = true → d.ht.Valid init := hvht0
  · refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun ot hot0 => ?_
    refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun vv hvv => ?_
    have hV64 : vv.item.toInt = (d.V : Int) :=
      (ConvRel.toInt_i32_i64 (hvv ())).trans (IntV.I32.toInt_ofNat (by have := hd.V_lt; omega))
    have hL := lanes_of hd hjv hiv (ot_laneV hot0) hV64
    have hLM : LanesM d (jvOf d i) _ _ _ _ _ _ := ⟨hL.ov, hL.mv, hL.mk1, hL.mk2, hL.mk3, hL.mk4⟩
    refine safe_loop_fix hd hn hfix hNT (I := fun t st m => Inv8 d init (nOf d i) (hvOf d i) (jvOf d i) t st m) (Wt := Wt d (nOf d i) (hvOf d i) (jvOf d i)) (Wk := Wend d (nOf d i) (hvOf d i) (jvOf d i))
      (Qf := fun (_ : Unit) m => QCol d init (nOf d i) (hvOf d i) (jvOf d i) m) _ ?_ ?_ ?_ ?_ ?_
    · exact fun t u htu hu => Wt_disjoint hd hn hhv (Nat.ne_of_lt htu) (by omega) hu
    · exact Wend_disjoint_iterW hd hn hhv
    · exact ⟨init_nonvf hd hn hhv (Or.inl ⟨hU, rfl, rfl, rfl, rfl⟩), hL.ok1, hL.ok2, hL.ok3, hL.ok4⟩
    · intro t ht i_t hit st m1 hI
      obtain ⟨hpk, hpw, hpu, hpvn, hph⟩ := ptr_facts hd hn hhv (by omega) hbos hboh hih hkr'
        (len_le_bf16 hvk0) (len_le_bf16 hvw0) (len_le_bf16 hvu0) (len_le_bf16 hvvn0) (len_le_bf16 hvh0)
      exact hT1N hG hfix (nOf d i) (hvOf d i) (jvOf d i) hn hhv hjv _ _ _ _ _ _ bos i_h _ _ _ _ _ _ _ hpk hpw hpu hpvn hph rfl hbos hih hTl
        hLM t ht i_t hit st m1 hI
    · intro st m1 hinv
      rcases st with ⟨b1, b2, b3, b4, o1, o2, o3, o4⟩
      obtain ⟨hinv4, hok⟩ := hinv
      dsimp only at hok
      have hL' := Lanes.of_M hLM hok
      refine safe_of_eq ?_ (safe_final_nonvf hd hvf hn hhv (hp := d.ht.ptr 0) (fun h => absurd h (by simp [hS])) hL' hvt hinv4)
      simp only [hS, Bool.false_eq_true, ite_false]
  · refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun ot hot0 => ?_
    refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun vv hvv => ?_
    have hV64 : vv.item.toInt = (d.V : Int) :=
      (ConvRel.toInt_i32_i64 (hvv ())).trans (IntV.I32.toInt_ofNat (by have := hd.V_lt; omega))
    have hL := lanes_of hd hjv hiv (ot_laneV hot0) hV64
    have hLM : LanesM d (jvOf d i) _ _ _ _ _ _ := ⟨hL.ov, hL.mv, hL.mk1, hL.mk2, hL.mk3, hL.mk4⟩
    refine safe_loop_fix hd hn hfix hNT (I := fun t st m => Inv8 d init (nOf d i) (hvOf d i) (jvOf d i) t st m) (Wt := Wt d (nOf d i) (hvOf d i) (jvOf d i)) (Wk := Wend d (nOf d i) (hvOf d i) (jvOf d i))
      (Qf := fun (_ : Unit) m => QCol d init (nOf d i) (hvOf d i) (jvOf d i) m) _ ?_ ?_ ?_ ?_ ?_
    · exact fun t u htu hu => Wt_disjoint hd hn hhv (Nat.ne_of_lt htu) (by omega) hu
    · exact Wend_disjoint_iterW hd hn hhv
    · exact ⟨init_nonvf hd hn hhv (Or.inl ⟨hU, rfl, rfl, rfl, rfl⟩), hL.ok1, hL.ok2, hL.ok3, hL.ok4⟩
    · intro t ht i_t hit st m1 hI
      obtain ⟨hpk, hpw, hpu, hpvn, hph⟩ := ptr_facts hd hn hhv (by omega) hbos hboh hih hkr'
        (len_le_bf16 hvk0) (len_le_bf16 hvw0) (len_le_bf16 hvu0) (len_le_bf16 hvvn0) (len_le_bf16 hvh0)
      exact hT1N hG hfix (nOf d i) (hvOf d i) (jvOf d i) hn hhv hjv _ _ _ _ _ _ bos i_h _ _ _ _ _ _ _ hpk hpw hpu hpvn hph rfl hbos hih hTl
        hLM t ht i_t hit st m1 hI
    · intro st m1 hinv
      rcases st with ⟨b1, b2, b3, b4, o1, o2, o3, o4⟩
      obtain ⟨hinv4, hok⟩ := hinv
      dsimp only at hok
      have hL' := Lanes.of_M hLM hok
      refine safe_of_eq ?_ (safe_final_nonvf hd hvf hn hhv hhtp hL' hvt hinv4)
      simp only [hS, ite_true]
      have hc : (¬ 64 < d.K ∧ ¬128 < d.K ∧ ¬192 < d.K) ∨ (64 < d.K ∧ ¬128 < d.K ∧ ¬192 < d.K) ∨
          (64 < d.K ∧ 128 < d.K ∧ ¬192 < d.K) ∨ (64 < d.K ∧ 128 < d.K ∧ 192 < d.K) := by omega
      rcases hc with ⟨h1, h2, h3⟩ | ⟨h1, h2, h3⟩ | ⟨h1, h2, h3⟩ | ⟨h1, h2, h3⟩ <;>
        simp only [h1, h2, h3, ite_true, ite_false, ite_true, ite_false, pure_bind, bind_assoc] <;> rfl
  · refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun ot hot0 => ?_
    refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun vv hvv => ?_
    have hV64 : vv.item.toInt = (d.V : Int) :=
      (ConvRel.toInt_i32_i64 (hvv ())).trans (IntV.I32.toInt_ofNat (by have := hd.V_lt; omega))
    have hL := lanes_of hd hjv hiv (ot_laneV hot0) hV64
    have hLM : LanesM d (jvOf d i) _ _ _ _ _ _ := ⟨hL.ov, hL.mv, hL.mk1, hL.mk2, hL.mk3, hL.mk4⟩
    have hRh0 : d.hin.elems (Claims.ChunkDeltaH.hinElems d) ⊆ Rset d :=
              elems_sub_Rset (hd.h_hin_disj hU) (hd.vn_hin_disj hU) (fun hst => hd.ht_hin_disj hst hU)
    have hlen0 := hlen_h0 hd hU hn hhv
    have hv0 := hvh00 hU
    refine safe_h0blk hd (fun _ _ => rfl) hRh0 hv0 hvf hn hhv (by omega) (hh0p hU) hL.ok1 hL.mk1 hL.ov hL.mv
      hlen0 _ ?_
    intro r1 hr1
    refine safe_h0blk_opt hd (fun _ _ => rfl) hRh0 hv0 hvf hn hhv (by omega) (hh0p hU) hL.ok2 hL.mk2 hL.ov hL.mv
      hlen0 _ ?_
    intro r2 hr2
    refine safe_h0blk_opt hd (fun _ _ => rfl) hRh0 hv0 hvf hn hhv (by omega) (hh0p hU) hL.ok3 hL.mk3 hL.ov hL.mv
      hlen0 _ ?_
    intro r3 hr3
    refine safe_h0blk_opt hd (fun _ _ => rfl) hRh0 hv0 hvf hn hhv (by omega) (hh0p hU) hL.ok4 hL.mk4 hL.ov hL.mv
      hlen0 _ ?_
    intro r4 hr4
    refine safe_loop_fix hd hn hfix hNT (I := fun t st m => Inv8 d init (nOf d i) (hvOf d i) (jvOf d i) t st m) (Wt := Wt d (nOf d i) (hvOf d i) (jvOf d i)) (Wk := Wend d (nOf d i) (hvOf d i) (jvOf d i))
      (Qf := fun (_ : Unit) m => QCol d init (nOf d i) (hvOf d i) (jvOf d i) m) _ ?_ ?_ ?_ ?_ ?_
    · exact fun t u htu hu => Wt_disjoint hd hn hhv (Nat.ne_of_lt htu) (by omega) hu
    · exact Wend_disjoint_iterW hd hn hhv
    · exact ⟨init_nonvf hd hn hhv (Or.inr ⟨hU, hr1, hr2, hr3, hr4⟩), hL.ok1, hL.ok2, hL.ok3, hL.ok4⟩
    · intro t ht i_t hit st m1 hI
      obtain ⟨hpk, hpw, hpu, hpvn, hph⟩ := ptr_facts hd hn hhv (by omega) hbos hboh hih hkr'
        (len_le_bf16 hvk0) (len_le_bf16 hvw0) (len_le_bf16 hvu0) (len_le_bf16 hvvn0) (len_le_bf16 hvh0)
      exact hT1N hG hfix (nOf d i) (hvOf d i) (jvOf d i) hn hhv hjv _ _ _ _ _ _ bos i_h _ _ _ _ _ _ _ hpk hpw hpu hpvn hph rfl hbos hih hTl
        hLM t ht i_t hit st m1 hI
    · intro st m1 hinv
      rcases st with ⟨b1, b2, b3, b4, o1, o2, o3, o4⟩
      obtain ⟨hinv4, hok⟩ := hinv
      dsimp only at hok
      have hL' := Lanes.of_M hLM hok
      refine safe_of_eq ?_ (safe_final_nonvf hd hvf hn hhv (hp := d.ht.ptr 0) (fun h => absurd h (by simp [hS])) hL' hvt hinv4)
      simp only [hS, Bool.false_eq_true, ite_false]


  · refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun ot hot0 => ?_
    refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun vv hvv => ?_
    have hV64 : vv.item.toInt = (d.V : Int) :=
      (ConvRel.toInt_i32_i64 (hvv ())).trans (IntV.I32.toInt_ofNat (by have := hd.V_lt; omega))
    have hL := lanes_of hd hjv hiv (ot_laneV hot0) hV64
    have hLM : LanesM d (jvOf d i) _ _ _ _ _ _ := ⟨hL.ov, hL.mv, hL.mk1, hL.mk2, hL.mk3, hL.mk4⟩
    have hRh0 : d.hin.elems (Claims.ChunkDeltaH.hinElems d) ⊆ Rset d :=
              elems_sub_Rset (hd.h_hin_disj hU) (hd.vn_hin_disj hU) (fun hst => hd.ht_hin_disj hst hU)
    have hlen0 := hlen_h0 hd hU hn hhv
    have hv0 := hvh00 hU
    refine safe_h0blk hd (fun _ _ => rfl) hRh0 hv0 hvf hn hhv (by omega) (hh0p hU) hL.ok1 hL.mk1 hL.ov hL.mv
      hlen0 _ ?_
    intro r1 hr1
    refine safe_h0blk_opt hd (fun _ _ => rfl) hRh0 hv0 hvf hn hhv (by omega) (hh0p hU) hL.ok2 hL.mk2 hL.ov hL.mv
      hlen0 _ ?_
    intro r2 hr2
    refine safe_h0blk_opt hd (fun _ _ => rfl) hRh0 hv0 hvf hn hhv (by omega) (hh0p hU) hL.ok3 hL.mk3 hL.ov hL.mv
      hlen0 _ ?_
    intro r3 hr3
    refine safe_h0blk_opt hd (fun _ _ => rfl) hRh0 hv0 hvf hn hhv (by omega) (hh0p hU) hL.ok4 hL.mk4 hL.ov hL.mv
      hlen0 _ ?_
    intro r4 hr4
    refine safe_loop_fix hd hn hfix hNT (I := fun t st m => Inv8 d init (nOf d i) (hvOf d i) (jvOf d i) t st m) (Wt := Wt d (nOf d i) (hvOf d i) (jvOf d i)) (Wk := Wend d (nOf d i) (hvOf d i) (jvOf d i))
      (Qf := fun (_ : Unit) m => QCol d init (nOf d i) (hvOf d i) (jvOf d i) m) _ ?_ ?_ ?_ ?_ ?_
    · exact fun t u htu hu => Wt_disjoint hd hn hhv (Nat.ne_of_lt htu) (by omega) hu
    · exact Wend_disjoint_iterW hd hn hhv
    · exact ⟨init_nonvf hd hn hhv (Or.inr ⟨hU, hr1, hr2, hr3, hr4⟩), hL.ok1, hL.ok2, hL.ok3, hL.ok4⟩
    · intro t ht i_t hit st m1 hI
      obtain ⟨hpk, hpw, hpu, hpvn, hph⟩ := ptr_facts hd hn hhv (by omega) hbos hboh hih hkr'
        (len_le_bf16 hvk0) (len_le_bf16 hvw0) (len_le_bf16 hvu0) (len_le_bf16 hvvn0) (len_le_bf16 hvh0)
      exact hT1N hG hfix (nOf d i) (hvOf d i) (jvOf d i) hn hhv hjv _ _ _ _ _ _ bos i_h _ _ _ _ _ _ _ hpk hpw hpu hpvn hph rfl hbos hih hTl
        hLM t ht i_t hit st m1 hI
    · intro st m1 hinv
      rcases st with ⟨b1, b2, b3, b4, o1, o2, o3, o4⟩
      obtain ⟨hinv4, hok⟩ := hinv
      dsimp only at hok
      have hL' := Lanes.of_M hLM hok
      refine safe_of_eq ?_ (safe_final_nonvf hd hvf hn hhv hhtp hL' hvt hinv4)
      simp only [hS, ite_true]
      have hc : (¬ 64 < d.K ∧ ¬128 < d.K ∧ ¬192 < d.K) ∨ (64 < d.K ∧ ¬128 < d.K ∧ ¬192 < d.K) ∨
          (64 < d.K ∧ 128 < d.K ∧ ¬192 < d.K) ∨ (64 < d.K ∧ 128 < d.K ∧ 192 < d.K) := by omega
      rcases hc with ⟨h1, h2, h3⟩ | ⟨h1, h2, h3⟩ | ⟨h1, h2, h3⟩ | ⟨h1, h2, h3⟩ <;>
        simp only [h1, h2, h3, ite_true, ite_false, ite_true, ite_false, pure_bind, bind_assoc] <;> rfl
  · refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun ot hot0 => ?_
    refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun vv hvv => ?_
    have hV64 : vv.item.toInt = (d.V : Int) :=
      (ConvRel.toInt_i32_i64 (hvv ())).trans (IntV.I32.toInt_ofNat (by have := hd.V_lt; omega))
    have hL := lanes_of hd hjv hiv (ot_laneV hot0) hV64
    have hLM : LanesM d (jvOf d i) _ _ _ _ _ _ := ⟨hL.ov, hL.mv, hL.mk1, hL.mk2, hL.mk3, hL.mk4⟩
    refine safe_loop_fix hd hn hfix hNT (I := fun t st m => Inv8 d init (nOf d i) (hvOf d i) (jvOf d i) t st m) (Wt := Wt d (nOf d i) (hvOf d i) (jvOf d i)) (Wk := Wend d (nOf d i) (hvOf d i) (jvOf d i))
      (Qf := fun (_ : Unit) m => QCol d init (nOf d i) (hvOf d i) (jvOf d i) m) _ ?_ ?_ ?_ ?_ ?_
    · exact fun t u htu hu => Wt_disjoint hd hn hhv (Nat.ne_of_lt htu) (by omega) hu
    · exact Wend_disjoint_iterW hd hn hhv
    · exact ⟨init_nonvf hd hn hhv (Or.inl ⟨hU, rfl, rfl, rfl, rfl⟩), hL.ok1, hL.ok2, hL.ok3, hL.ok4⟩
    · intro t ht i_t hit st m1 hI
      obtain ⟨hpk, hpw, hpu, hpvn, hph⟩ := ptr_facts hd hn hhv (by omega) hbos hboh hih hkr'
        (len_le_bf16 hvk0) (len_le_bf16 hvw0) (len_le_bf16 hvu0) (len_le_bf16 hvvn0) (len_le_bf16 hvh0)
      exact hT1G hG hfix (nOf d i) (hvOf d i) (jvOf d i) hn hhv hjv _ _ _ _ _ _ bos i_h _ _ _ _ _ _ _ hpk hpw hpu hpvn hph rfl hbos hih hTl
        hLM t ht i_t hit st m1 hI
    · intro st m1 hinv
      rcases st with ⟨b1, b2, b3, b4, o1, o2, o3, o4⟩
      obtain ⟨hinv4, hok⟩ := hinv
      dsimp only at hok
      have hL' := Lanes.of_M hLM hok
      refine safe_of_eq ?_ (safe_final_nonvf hd hvf hn hhv (hp := d.ht.ptr 0) (fun h => absurd h (by simp [hS])) hL' hvt hinv4)
      simp only [hS, Bool.false_eq_true, ite_false]
  · refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun ot hot0 => ?_
    refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun vv hvv => ?_
    have hV64 : vv.item.toInt = (d.V : Int) :=
      (ConvRel.toInt_i32_i64 (hvv ())).trans (IntV.I32.toInt_ofNat (by have := hd.V_lt; omega))
    have hL := lanes_of hd hjv hiv (ot_laneV hot0) hV64
    have hLM : LanesM d (jvOf d i) _ _ _ _ _ _ := ⟨hL.ov, hL.mv, hL.mk1, hL.mk2, hL.mk3, hL.mk4⟩
    refine safe_loop_fix hd hn hfix hNT (I := fun t st m => Inv8 d init (nOf d i) (hvOf d i) (jvOf d i) t st m) (Wt := Wt d (nOf d i) (hvOf d i) (jvOf d i)) (Wk := Wend d (nOf d i) (hvOf d i) (jvOf d i))
      (Qf := fun (_ : Unit) m => QCol d init (nOf d i) (hvOf d i) (jvOf d i) m) _ ?_ ?_ ?_ ?_ ?_
    · exact fun t u htu hu => Wt_disjoint hd hn hhv (Nat.ne_of_lt htu) (by omega) hu
    · exact Wend_disjoint_iterW hd hn hhv
    · exact ⟨init_nonvf hd hn hhv (Or.inl ⟨hU, rfl, rfl, rfl, rfl⟩), hL.ok1, hL.ok2, hL.ok3, hL.ok4⟩
    · intro t ht i_t hit st m1 hI
      obtain ⟨hpk, hpw, hpu, hpvn, hph⟩ := ptr_facts hd hn hhv (by omega) hbos hboh hih hkr'
        (len_le_bf16 hvk0) (len_le_bf16 hvw0) (len_le_bf16 hvu0) (len_le_bf16 hvvn0) (len_le_bf16 hvh0)
      exact hT1G hG hfix (nOf d i) (hvOf d i) (jvOf d i) hn hhv hjv _ _ _ _ _ _ bos i_h _ _ _ _ _ _ _ hpk hpw hpu hpvn hph rfl hbos hih hTl
        hLM t ht i_t hit st m1 hI
    · intro st m1 hinv
      rcases st with ⟨b1, b2, b3, b4, o1, o2, o3, o4⟩
      obtain ⟨hinv4, hok⟩ := hinv
      dsimp only at hok
      have hL' := Lanes.of_M hLM hok
      refine safe_of_eq ?_ (safe_final_nonvf hd hvf hn hhv hhtp hL' hvt hinv4)
      simp only [hS, ite_true]
      have hc : (¬ 64 < d.K ∧ ¬128 < d.K ∧ ¬192 < d.K) ∨ (64 < d.K ∧ ¬128 < d.K ∧ ¬192 < d.K) ∨
          (64 < d.K ∧ 128 < d.K ∧ ¬192 < d.K) ∨ (64 < d.K ∧ 128 < d.K ∧ 192 < d.K) := by omega
      rcases hc with ⟨h1, h2, h3⟩ | ⟨h1, h2, h3⟩ | ⟨h1, h2, h3⟩ | ⟨h1, h2, h3⟩ <;>
        simp only [h1, h2, h3, ite_true, ite_false, ite_true, ite_false, pure_bind, bind_assoc] <;> rfl
  · refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun ot hot0 => ?_
    refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun vv hvv => ?_
    have hV64 : vv.item.toInt = (d.V : Int) :=
      (ConvRel.toInt_i32_i64 (hvv ())).trans (IntV.I32.toInt_ofNat (by have := hd.V_lt; omega))
    have hL := lanes_of hd hjv hiv (ot_laneV hot0) hV64
    have hLM : LanesM d (jvOf d i) _ _ _ _ _ _ := ⟨hL.ov, hL.mv, hL.mk1, hL.mk2, hL.mk3, hL.mk4⟩
    have hRh0 : d.hin.elems (Claims.ChunkDeltaH.hinElems d) ⊆ Rset d :=
              elems_sub_Rset (hd.h_hin_disj hU) (hd.vn_hin_disj hU) (fun hst => hd.ht_hin_disj hst hU)
    have hlen0 := hlen_h0 hd hU hn hhv
    have hv0 := hvh00 hU
    refine safe_h0blk hd (fun _ _ => rfl) hRh0 hv0 hvf hn hhv (by omega) (hh0p hU) hL.ok1 hL.mk1 hL.ov hL.mv
      hlen0 _ ?_
    intro r1 hr1
    refine safe_h0blk_opt hd (fun _ _ => rfl) hRh0 hv0 hvf hn hhv (by omega) (hh0p hU) hL.ok2 hL.mk2 hL.ov hL.mv
      hlen0 _ ?_
    intro r2 hr2
    refine safe_h0blk_opt hd (fun _ _ => rfl) hRh0 hv0 hvf hn hhv (by omega) (hh0p hU) hL.ok3 hL.mk3 hL.ov hL.mv
      hlen0 _ ?_
    intro r3 hr3
    refine safe_h0blk_opt hd (fun _ _ => rfl) hRh0 hv0 hvf hn hhv (by omega) (hh0p hU) hL.ok4 hL.mk4 hL.ov hL.mv
      hlen0 _ ?_
    intro r4 hr4
    refine safe_loop_fix hd hn hfix hNT (I := fun t st m => Inv8 d init (nOf d i) (hvOf d i) (jvOf d i) t st m) (Wt := Wt d (nOf d i) (hvOf d i) (jvOf d i)) (Wk := Wend d (nOf d i) (hvOf d i) (jvOf d i))
      (Qf := fun (_ : Unit) m => QCol d init (nOf d i) (hvOf d i) (jvOf d i) m) _ ?_ ?_ ?_ ?_ ?_
    · exact fun t u htu hu => Wt_disjoint hd hn hhv (Nat.ne_of_lt htu) (by omega) hu
    · exact Wend_disjoint_iterW hd hn hhv
    · exact ⟨init_nonvf hd hn hhv (Or.inr ⟨hU, hr1, hr2, hr3, hr4⟩), hL.ok1, hL.ok2, hL.ok3, hL.ok4⟩
    · intro t ht i_t hit st m1 hI
      obtain ⟨hpk, hpw, hpu, hpvn, hph⟩ := ptr_facts hd hn hhv (by omega) hbos hboh hih hkr'
        (len_le_bf16 hvk0) (len_le_bf16 hvw0) (len_le_bf16 hvu0) (len_le_bf16 hvvn0) (len_le_bf16 hvh0)
      exact hT1G hG hfix (nOf d i) (hvOf d i) (jvOf d i) hn hhv hjv _ _ _ _ _ _ bos i_h _ _ _ _ _ _ _ hpk hpw hpu hpvn hph rfl hbos hih hTl
        hLM t ht i_t hit st m1 hI
    · intro st m1 hinv
      rcases st with ⟨b1, b2, b3, b4, o1, o2, o3, o4⟩
      obtain ⟨hinv4, hok⟩ := hinv
      dsimp only at hok
      have hL' := Lanes.of_M hLM hok
      refine safe_of_eq ?_ (safe_final_nonvf hd hvf hn hhv (hp := d.ht.ptr 0) (fun h => absurd h (by simp [hS])) hL' hvt hinv4)
      simp only [hS, Bool.false_eq_true, ite_false]


  · refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun ot hot0 => ?_
    refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun vv hvv => ?_
    have hV64 : vv.item.toInt = (d.V : Int) :=
      (ConvRel.toInt_i32_i64 (hvv ())).trans (IntV.I32.toInt_ofNat (by have := hd.V_lt; omega))
    have hL := lanes_of hd hjv hiv (ot_laneV hot0) hV64
    have hLM : LanesM d (jvOf d i) _ _ _ _ _ _ := ⟨hL.ov, hL.mv, hL.mk1, hL.mk2, hL.mk3, hL.mk4⟩
    have hRh0 : d.hin.elems (Claims.ChunkDeltaH.hinElems d) ⊆ Rset d :=
              elems_sub_Rset (hd.h_hin_disj hU) (hd.vn_hin_disj hU) (fun hst => hd.ht_hin_disj hst hU)
    have hlen0 := hlen_h0 hd hU hn hhv
    have hv0 := hvh00 hU
    refine safe_h0blk hd (fun _ _ => rfl) hRh0 hv0 hvf hn hhv (by omega) (hh0p hU) hL.ok1 hL.mk1 hL.ov hL.mv
      hlen0 _ ?_
    intro r1 hr1
    refine safe_h0blk_opt hd (fun _ _ => rfl) hRh0 hv0 hvf hn hhv (by omega) (hh0p hU) hL.ok2 hL.mk2 hL.ov hL.mv
      hlen0 _ ?_
    intro r2 hr2
    refine safe_h0blk_opt hd (fun _ _ => rfl) hRh0 hv0 hvf hn hhv (by omega) (hh0p hU) hL.ok3 hL.mk3 hL.ov hL.mv
      hlen0 _ ?_
    intro r3 hr3
    refine safe_h0blk_opt hd (fun _ _ => rfl) hRh0 hv0 hvf hn hhv (by omega) (hh0p hU) hL.ok4 hL.mk4 hL.ov hL.mv
      hlen0 _ ?_
    intro r4 hr4
    refine safe_loop_fix hd hn hfix hNT (I := fun t st m => Inv8 d init (nOf d i) (hvOf d i) (jvOf d i) t st m) (Wt := Wt d (nOf d i) (hvOf d i) (jvOf d i)) (Wk := Wend d (nOf d i) (hvOf d i) (jvOf d i))
      (Qf := fun (_ : Unit) m => QCol d init (nOf d i) (hvOf d i) (jvOf d i) m) _ ?_ ?_ ?_ ?_ ?_
    · exact fun t u htu hu => Wt_disjoint hd hn hhv (Nat.ne_of_lt htu) (by omega) hu
    · exact Wend_disjoint_iterW hd hn hhv
    · exact ⟨init_nonvf hd hn hhv (Or.inr ⟨hU, hr1, hr2, hr3, hr4⟩), hL.ok1, hL.ok2, hL.ok3, hL.ok4⟩
    · intro t ht i_t hit st m1 hI
      obtain ⟨hpk, hpw, hpu, hpvn, hph⟩ := ptr_facts hd hn hhv (by omega) hbos hboh hih hkr'
        (len_le_bf16 hvk0) (len_le_bf16 hvw0) (len_le_bf16 hvu0) (len_le_bf16 hvvn0) (len_le_bf16 hvh0)
      exact hT1G hG hfix (nOf d i) (hvOf d i) (jvOf d i) hn hhv hjv _ _ _ _ _ _ bos i_h _ _ _ _ _ _ _ hpk hpw hpu hpvn hph rfl hbos hih hTl
        hLM t ht i_t hit st m1 hI
    · intro st m1 hinv
      rcases st with ⟨b1, b2, b3, b4, o1, o2, o3, o4⟩
      obtain ⟨hinv4, hok⟩ := hinv
      dsimp only at hok
      have hL' := Lanes.of_M hLM hok
      refine safe_of_eq ?_ (safe_final_nonvf hd hvf hn hhv hhtp hL' hvt hinv4)
      simp only [hS, ite_true]
      have hc : (¬ 64 < d.K ∧ ¬128 < d.K ∧ ¬192 < d.K) ∨ (64 < d.K ∧ ¬128 < d.K ∧ ¬192 < d.K) ∨
          (64 < d.K ∧ 128 < d.K ∧ ¬192 < d.K) ∨ (64 < d.K ∧ 128 < d.K ∧ 192 < d.K) := by omega
      rcases hc with ⟨h1, h2, h3⟩ | ⟨h1, h2, h3⟩ | ⟨h1, h2, h3⟩ | ⟨h1, h2, h3⟩ <;>
        simp only [h1, h2, h3, ite_true, ite_false, ite_true, ite_false, pure_bind, bind_assoc] <;> rfl

end Claims.ChunkDeltaH.P
