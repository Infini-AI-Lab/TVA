import Proof.Body

/-!
# `chunk_delta_h_bf16`: one program (variable length, `[K, V]` layout)

The generated kernel's program after `program_id` decodes its sequence, value head and block of value
columns, reads or computes its sequence's bounds, and runs the state blocks, the main loop and the
final stores. Walked straight from the generated text (the signatures' `gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_*`).
-/

namespace Claims.ChunkDeltaH.P

open TVA

open Translated.Claims.ChunkDeltaH in
set_option maxHeartbeats 16000000 in
theorem safe_core_var_nonvf {d : Inst} (hd : d.ok) {E : Env} (_hP : Device E.P) {init : Mem}
    (hpre : Pre d init) (hvf : d.vf = false) (hvar : d.varlen = true)
    (hT1G : d.useG = true → TripVarNonvfG d E init) (hT1N : d.useG = false → TripVarNonvfN d E init)
    (D : DType) (hD : D = .i32 ∨ D = .i64) (cuB : Buf D) (cuV : Nat → D.Val)
    (hvcu : cuB.Valid init)
    (hcuH : ∀ j, j ≤ d.N → init.read D (cuB.ptr (j : Int)).addr = some (cuV j)) (hcu_len : d.N + 1 ≤ cuB.len)
    (hcuRs : ∀ j : Nat, j ≤ d.N → Mem.span D (cuB.ptr (j : Int)).addr ⊆ Rset d) (hentry : ∀ j, j ≤ d.N → entryInt D (cuV j) = (cuAt d j : Int))
    (co : Nat → I64) (hvco : d.co.Valid init)
    (hcoR : ∀ j, j ≤ d.N → init.read .i64 (d.co.ptr (j : Int)).addr = some (co j))
    (hcoV : ∀ j, j ≤ d.N → (co j).toInt = (cbase d j : Int))
    (hcoRs : ∀ j : Nat, j ≤ d.N → Mem.span .i64 (d.co.ptr (j : Int)).addr ⊆ Rset d)
    {i : Nat} (hi : i < gridN d) (c : Ctx) (hc : c.pid 0 = i) :
    Safe E (Rset d) (W d i) (fun _ m => Q d init i m) init
      ((chunk_gated_delta_rule_fwd_kernel_h_blockdim64 (dt_cuD := D) (d.k.ptr 0) (d.u.ptr 0) (d.w.ptr 0) (d.vn.ptr 0)
        (if d.useG then some (d.g.ptr 0) else none) (d.h.ptr 0) (if d.useH0 then some (d.hin.ptr 0) else none)
        (if d.storeHt then some (d.ht.ptr 0) else none) (if d.varlen then some (cuB.ptr 0) else none)
        (if d.varlen then some (d.co.ptr 0) else none) (IntV.ofNat d.T)
        d.H d.HV d.K d.V d.useG d.useH0 d.storeHt d.vf d.varlen).body c) := by
  obtain ⟨hn, hhv, hjv, -⟩ := decode hd hi
  rcases hD with rfl | rfl
  · all_goals cases hG : d.useG <;> cases hU : d.useH0 <;> cases hS : d.storeHt
    on_goal 1 => (refine safe_of_kernel_eq (k' := gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_none_none_none_i32_some_no_vf (d.k.ptr 0) (d.u.ptr 0) (d.w.ptr 0) (d.vn.ptr 0) (d.h.ptr 0) (cuB.ptr 0) (d.co.ptr 0) (IntV.ofNat d.T) d.H d.HV d.K d.V) (by rw [hvf, hvar]; rfl) ?_; simp (config := {zeta := false}) only [gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_none_none_none_i32_some_no_vf])
    on_goal 2 => (refine safe_of_kernel_eq (k' := gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_none_none_some_i32_some_no_vf (d.k.ptr 0) (d.u.ptr 0) (d.w.ptr 0) (d.vn.ptr 0) (d.h.ptr 0) (d.ht.ptr 0) (cuB.ptr 0) (d.co.ptr 0) (IntV.ofNat d.T) d.H d.HV d.K d.V) (by rw [hvf, hvar]; rfl) ?_; simp (config := {zeta := false}) only [gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_none_none_some_i32_some_no_vf])
    on_goal 3 => (refine safe_of_kernel_eq (k' := gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_none_some_none_i32_some_no_vf (d.k.ptr 0) (d.u.ptr 0) (d.w.ptr 0) (d.vn.ptr 0) (d.h.ptr 0) (d.hin.ptr 0) (cuB.ptr 0) (d.co.ptr 0) (IntV.ofNat d.T) d.H d.HV d.K d.V) (by rw [hvf, hvar]; rfl) ?_; simp (config := {zeta := false}) only [gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_none_some_none_i32_some_no_vf])
    on_goal 4 => (refine safe_of_kernel_eq (k' := gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_none_some_some_i32_some_no_vf (d.k.ptr 0) (d.u.ptr 0) (d.w.ptr 0) (d.vn.ptr 0) (d.h.ptr 0) (d.hin.ptr 0) (d.ht.ptr 0) (cuB.ptr 0) (d.co.ptr 0) (IntV.ofNat d.T) d.H d.HV d.K d.V) (by rw [hvf, hvar]; rfl) ?_; simp (config := {zeta := false}) only [gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_none_some_some_i32_some_no_vf])
    on_goal 5 => (refine safe_of_kernel_eq (k' := gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_some_none_none_i32_some_no_vf (d.k.ptr 0) (d.u.ptr 0) (d.w.ptr 0) (d.vn.ptr 0) (d.g.ptr 0) (d.h.ptr 0) (cuB.ptr 0) (d.co.ptr 0) (IntV.ofNat d.T) d.H d.HV d.K d.V) (by rw [hvf, hvar]; rfl) ?_; simp (config := {zeta := false}) only [gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_some_none_none_i32_some_no_vf])
    on_goal 6 => (refine safe_of_kernel_eq (k' := gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_some_none_some_i32_some_no_vf (d.k.ptr 0) (d.u.ptr 0) (d.w.ptr 0) (d.vn.ptr 0) (d.g.ptr 0) (d.h.ptr 0) (d.ht.ptr 0) (cuB.ptr 0) (d.co.ptr 0) (IntV.ofNat d.T) d.H d.HV d.K d.V) (by rw [hvf, hvar]; rfl) ?_; simp (config := {zeta := false}) only [gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_some_none_some_i32_some_no_vf])
    on_goal 7 => (refine safe_of_kernel_eq (k' := gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_some_some_none_i32_some_no_vf (d.k.ptr 0) (d.u.ptr 0) (d.w.ptr 0) (d.vn.ptr 0) (d.g.ptr 0) (d.h.ptr 0) (d.hin.ptr 0) (cuB.ptr 0) (d.co.ptr 0) (IntV.ofNat d.T) d.H d.HV d.K d.V) (by rw [hvf, hvar]; rfl) ?_; simp (config := {zeta := false}) only [gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_some_some_none_i32_some_no_vf])
    on_goal 8 => (refine safe_of_kernel_eq (k' := gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_some_some_some_i32_some_no_vf (d.k.ptr 0) (d.u.ptr 0) (d.w.ptr 0) (d.vn.ptr 0) (d.g.ptr 0) (d.h.ptr 0) (d.hin.ptr 0) (d.ht.ptr 0) (cuB.ptr 0) (d.co.ptr 0) (IntV.ofNat d.T) d.H d.HV d.K d.V) (by rw [hvf, hvar]; rfl) ?_; simp (config := {zeta := false}) only [gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_some_some_some_i32_some_no_vf])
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
      have hco_len := hd.co_len hvar
    all_goals
      have hP1 : cuB.ptr 0 + r3.item = cuB.ptr ((nOf d i : Nat) : Int) := ptr_off cuB rfl hin
      have hP2 : cuB.ptr 0 + r3.item + (IntV.ofInt 1 : I32) = cuB.ptr ((nOf d i + 1 : Nat) : Int) := by
        show (cuB.ptr 0 + r3.item).offset _ = _
        rw [hP1, IntV.toInt_ofInt_one (by norm_num), Buf.ptr_offset]; push_cast; rfl
      have hP3 : d.co.ptr 0 + r3.item = d.co.ptr ((nOf d i : Nat) : Int) := ptr_off d.co rfl hin
      dsimp only
      rw [hP2, hP1, hP3]
      refine safe_load1_buf cuB (i := nOf d i) (by omega) hvcu
        (fun x hx => hcuRs _ (by omega) hx) fun v1 hv1 => ?_
      have hv1' : v1 = cuV (nOf d i) := by
        have := hcuH (nOf d i) (by omega)
        rw [hv1] at this; exact Option.some.inj this
      refine safe_convert (fun _ => (conv_cu .i32 (Or.inl rfl)).1 _) fun r5 hr5 => ?_
      have h5 : r5.item.toInt = entryInt .i32 v1 := (conv_cu .i32 (Or.inl rfl)).2 _ _ (hr5 ())
      refine safe_load1_buf cuB (i := nOf d i + 1) (by omega) hvcu
        (fun x hx => hcuRs _ (by omega) hx) fun v2 hv2 => ?_
      have hv2' : v2 = cuV (nOf d i + 1) := by
        have := hcuH (nOf d i + 1) (by omega)
        rw [hv2] at this; exact Option.some.inj this
      refine safe_convert (fun _ => (conv_cu .i32 (Or.inl rfl)).1 _) fun r6 hr6 => ?_
      have h6 : r6.item.toInt = entryInt .i32 v2 := (conv_cu .i32 (Or.inl rfl)).2 _ _ (hr6 ())
      have hbos : r5.item.toInt = (cuAt d (nOf d i) : Int) := by
        rw [hv1'] at h5; exact h5.trans (hentry _ (by omega))
      have heos : r6.item.toInt = (cuAt d (nOf d i + 1) : Int) := by
        rw [hv2'] at h6; exact h6.trans (hentry _ (by omega))
      generalize r5.item = bosV at hbos ⊢
      generalize r6.item = eosV at heos ⊢
      have hmono := cuAt_mono hd hvar (m := nOf d i) (n := nOf d i + 1) (by omega) (by omega)
      have hend := cuAt_mono hd hvar (m := nOf d i + 1) (n := d.N) (by omega) le_rfl
      have hNe := cuAt_N hd hvar
      have hT22 := hd.T_ctx
      have hlenv : lenOf d (nOf d i) = cuAt d (nOf d i + 1) - cuAt d (nOf d i) := by simp [lenOf, hvar]
      have hTv : (eosV - bosV).toInt = (lenOf d (nOf d i) : Int) := by
        rw [hlenv]
        exact IntV.sub_nat heos hbos hmono (by omega)
      have hbosv : bosOf d (nOf d i) = cuAt d (nOf d i) := by simp [bosOf, rowOf, startOf, hvar]
      have hBTi : (IntV.ofInt 64 : I64).toInt = (BT : Int) := by
        unfold BT; simpa using IntV.I64.toInt_ofInt (x := 64) ⟨by norm_num, by norm_num⟩
      have hB1 : (IntV.ofInt 63 : I64).toInt = ((BT - 1 : Nat) : Int) := by
        unfold BT; simpa using IntV.I64.toInt_ofInt (x := 63) ⟨by norm_num, by norm_num⟩
      have hsum : (eosV - bosV + IntV.ofInt 63 : I64).toInt = ((lenOf d (nOf d i) + (BT - 1) : Nat) : Int) :=
        IntV.add_nat hTv hB1 (by unfold BT; omega)
      refine safe_idiv1 (by rw [hsum]; positivity) (by rw [hBTi]; unfold BT; norm_num) fun rN hrN => ?_
      have hNT : rN.item.toInt = (nch d (nOf d i) : Int) := by
        rw [hrN, hsum, hBTi]
        have e : lenOf d (nOf d i) + (BT - 1) = lenOf d (nOf d i) + BT - 1 := by unfold BT; omega
        unfold nch; rw [e]; exact (Int.natCast_div _ _).symm
      refine safe_load1_buf d.co (i := nOf d i) (by omega) hvco
        (fun x hx => hcoRs _ (by omega) hx) fun boh hboh0 => ?_
      have hboh' : boh = co (nOf d i) := by
        have := hcoR (nOf d i) (by omega)
        rw [hboh0] at this; exact Option.some.inj this
      have hcb := cbase_le hd hvar (n := nOf d i) (by omega)
      have hcuT : cuAt d (nOf d i) ≤ d.T := by
        have := cuAt_mono hd hvar (m := nOf d i) (n := d.N) (by omega) le_rfl
        omega
      have hNb := hd.N_batch.1
      have hbohv : boh.toInt = (cbase d (nOf d i) : Int) := by
        rw [hboh']; exact hcoV _ (by omega)
      have hbosl : bosV.toInt = (bosOf d (nOf d i) : Int) := by rw [hbosv]; exact hbos
      have hTl : (eosV - bosV).toInt = (lenOf d (nOf d i) : Int) := hTv
      generalize eosV - bosV = T at hTl ⊢
      generalize rN.item = NT at hNT ⊢
      generalize bosV = bos at hbosl ⊢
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
      refine safe_loop_var hd hn hNT (I := fun t st m => Inv8 d init (nOf d i) (hvOf d i) (jvOf d i) t st m) (Wt := Wt d (nOf d i) (hvOf d i) (jvOf d i)) (Wk := Wend d (nOf d i) (hvOf d i) (jvOf d i))
        (Qf := fun (_ : Unit) m => QCol d init (nOf d i) (hvOf d i) (jvOf d i) m) _ ?_ ?_ ?_ ?_ ?_
      · exact fun t u htu hu => Wt_disjoint hd hn hhv (Nat.ne_of_lt htu) (by omega) hu
      · exact Wend_disjoint_iterW hd hn hhv
      · exact ⟨init_nonvf hd hn hhv (Or.inl ⟨hU, rfl, rfl, rfl, rfl⟩), hL.ok1, hL.ok2, hL.ok3, hL.ok4⟩
      · intro t ht i_t hit st m1 hI
        obtain ⟨hpk, hpw, hpu, hpvn, hph⟩ := ptr_facts hd hn hhv (by omega) hbos hboh hih hkr'
          (len_le_bf16 hvk0) (len_le_bf16 hvw0) (len_le_bf16 hvu0) (len_le_bf16 hvvn0) (len_le_bf16 hvh0)
        exact hT1N hG (nOf d i) (hvOf d i) (jvOf d i) hn hhv hjv _ _ _ _ _ _ bos i_h T _ _ _ _ _ _ hpk hpw hpu hpvn hph rfl hbos hih hTl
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
      refine safe_loop_var hd hn hNT (I := fun t st m => Inv8 d init (nOf d i) (hvOf d i) (jvOf d i) t st m) (Wt := Wt d (nOf d i) (hvOf d i) (jvOf d i)) (Wk := Wend d (nOf d i) (hvOf d i) (jvOf d i))
        (Qf := fun (_ : Unit) m => QCol d init (nOf d i) (hvOf d i) (jvOf d i) m) _ ?_ ?_ ?_ ?_ ?_
      · exact fun t u htu hu => Wt_disjoint hd hn hhv (Nat.ne_of_lt htu) (by omega) hu
      · exact Wend_disjoint_iterW hd hn hhv
      · exact ⟨init_nonvf hd hn hhv (Or.inl ⟨hU, rfl, rfl, rfl, rfl⟩), hL.ok1, hL.ok2, hL.ok3, hL.ok4⟩
      · intro t ht i_t hit st m1 hI
        obtain ⟨hpk, hpw, hpu, hpvn, hph⟩ := ptr_facts hd hn hhv (by omega) hbos hboh hih hkr'
          (len_le_bf16 hvk0) (len_le_bf16 hvw0) (len_le_bf16 hvu0) (len_le_bf16 hvvn0) (len_le_bf16 hvh0)
        exact hT1N hG (nOf d i) (hvOf d i) (jvOf d i) hn hhv hjv _ _ _ _ _ _ bos i_h T _ _ _ _ _ _ hpk hpw hpu hpvn hph rfl hbos hih hTl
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
      refine safe_loop_var hd hn hNT (I := fun t st m => Inv8 d init (nOf d i) (hvOf d i) (jvOf d i) t st m) (Wt := Wt d (nOf d i) (hvOf d i) (jvOf d i)) (Wk := Wend d (nOf d i) (hvOf d i) (jvOf d i))
        (Qf := fun (_ : Unit) m => QCol d init (nOf d i) (hvOf d i) (jvOf d i) m) _ ?_ ?_ ?_ ?_ ?_
      · exact fun t u htu hu => Wt_disjoint hd hn hhv (Nat.ne_of_lt htu) (by omega) hu
      · exact Wend_disjoint_iterW hd hn hhv
      · exact ⟨init_nonvf hd hn hhv (Or.inr ⟨hU, hr1, hr2, hr3, hr4⟩), hL.ok1, hL.ok2, hL.ok3, hL.ok4⟩
      · intro t ht i_t hit st m1 hI
        obtain ⟨hpk, hpw, hpu, hpvn, hph⟩ := ptr_facts hd hn hhv (by omega) hbos hboh hih hkr'
          (len_le_bf16 hvk0) (len_le_bf16 hvw0) (len_le_bf16 hvu0) (len_le_bf16 hvvn0) (len_le_bf16 hvh0)
        exact hT1N hG (nOf d i) (hvOf d i) (jvOf d i) hn hhv hjv _ _ _ _ _ _ bos i_h T _ _ _ _ _ _ hpk hpw hpu hpvn hph rfl hbos hih hTl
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
      refine safe_loop_var hd hn hNT (I := fun t st m => Inv8 d init (nOf d i) (hvOf d i) (jvOf d i) t st m) (Wt := Wt d (nOf d i) (hvOf d i) (jvOf d i)) (Wk := Wend d (nOf d i) (hvOf d i) (jvOf d i))
        (Qf := fun (_ : Unit) m => QCol d init (nOf d i) (hvOf d i) (jvOf d i) m) _ ?_ ?_ ?_ ?_ ?_
      · exact fun t u htu hu => Wt_disjoint hd hn hhv (Nat.ne_of_lt htu) (by omega) hu
      · exact Wend_disjoint_iterW hd hn hhv
      · exact ⟨init_nonvf hd hn hhv (Or.inr ⟨hU, hr1, hr2, hr3, hr4⟩), hL.ok1, hL.ok2, hL.ok3, hL.ok4⟩
      · intro t ht i_t hit st m1 hI
        obtain ⟨hpk, hpw, hpu, hpvn, hph⟩ := ptr_facts hd hn hhv (by omega) hbos hboh hih hkr'
          (len_le_bf16 hvk0) (len_le_bf16 hvw0) (len_le_bf16 hvu0) (len_le_bf16 hvvn0) (len_le_bf16 hvh0)
        exact hT1N hG (nOf d i) (hvOf d i) (jvOf d i) hn hhv hjv _ _ _ _ _ _ bos i_h T _ _ _ _ _ _ hpk hpw hpu hpvn hph rfl hbos hih hTl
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
      refine safe_loop_var hd hn hNT (I := fun t st m => Inv8 d init (nOf d i) (hvOf d i) (jvOf d i) t st m) (Wt := Wt d (nOf d i) (hvOf d i) (jvOf d i)) (Wk := Wend d (nOf d i) (hvOf d i) (jvOf d i))
        (Qf := fun (_ : Unit) m => QCol d init (nOf d i) (hvOf d i) (jvOf d i) m) _ ?_ ?_ ?_ ?_ ?_
      · exact fun t u htu hu => Wt_disjoint hd hn hhv (Nat.ne_of_lt htu) (by omega) hu
      · exact Wend_disjoint_iterW hd hn hhv
      · exact ⟨init_nonvf hd hn hhv (Or.inl ⟨hU, rfl, rfl, rfl, rfl⟩), hL.ok1, hL.ok2, hL.ok3, hL.ok4⟩
      · intro t ht i_t hit st m1 hI
        obtain ⟨hpk, hpw, hpu, hpvn, hph⟩ := ptr_facts hd hn hhv (by omega) hbos hboh hih hkr'
          (len_le_bf16 hvk0) (len_le_bf16 hvw0) (len_le_bf16 hvu0) (len_le_bf16 hvvn0) (len_le_bf16 hvh0)
        exact hT1G hG (nOf d i) (hvOf d i) (jvOf d i) hn hhv hjv _ _ _ _ _ _ bos i_h T _ _ _ _ _ _ hpk hpw hpu hpvn hph rfl hbos hih hTl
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
      refine safe_loop_var hd hn hNT (I := fun t st m => Inv8 d init (nOf d i) (hvOf d i) (jvOf d i) t st m) (Wt := Wt d (nOf d i) (hvOf d i) (jvOf d i)) (Wk := Wend d (nOf d i) (hvOf d i) (jvOf d i))
        (Qf := fun (_ : Unit) m => QCol d init (nOf d i) (hvOf d i) (jvOf d i) m) _ ?_ ?_ ?_ ?_ ?_
      · exact fun t u htu hu => Wt_disjoint hd hn hhv (Nat.ne_of_lt htu) (by omega) hu
      · exact Wend_disjoint_iterW hd hn hhv
      · exact ⟨init_nonvf hd hn hhv (Or.inl ⟨hU, rfl, rfl, rfl, rfl⟩), hL.ok1, hL.ok2, hL.ok3, hL.ok4⟩
      · intro t ht i_t hit st m1 hI
        obtain ⟨hpk, hpw, hpu, hpvn, hph⟩ := ptr_facts hd hn hhv (by omega) hbos hboh hih hkr'
          (len_le_bf16 hvk0) (len_le_bf16 hvw0) (len_le_bf16 hvu0) (len_le_bf16 hvvn0) (len_le_bf16 hvh0)
        exact hT1G hG (nOf d i) (hvOf d i) (jvOf d i) hn hhv hjv _ _ _ _ _ _ bos i_h T _ _ _ _ _ _ hpk hpw hpu hpvn hph rfl hbos hih hTl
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
      refine safe_loop_var hd hn hNT (I := fun t st m => Inv8 d init (nOf d i) (hvOf d i) (jvOf d i) t st m) (Wt := Wt d (nOf d i) (hvOf d i) (jvOf d i)) (Wk := Wend d (nOf d i) (hvOf d i) (jvOf d i))
        (Qf := fun (_ : Unit) m => QCol d init (nOf d i) (hvOf d i) (jvOf d i) m) _ ?_ ?_ ?_ ?_ ?_
      · exact fun t u htu hu => Wt_disjoint hd hn hhv (Nat.ne_of_lt htu) (by omega) hu
      · exact Wend_disjoint_iterW hd hn hhv
      · exact ⟨init_nonvf hd hn hhv (Or.inr ⟨hU, hr1, hr2, hr3, hr4⟩), hL.ok1, hL.ok2, hL.ok3, hL.ok4⟩
      · intro t ht i_t hit st m1 hI
        obtain ⟨hpk, hpw, hpu, hpvn, hph⟩ := ptr_facts hd hn hhv (by omega) hbos hboh hih hkr'
          (len_le_bf16 hvk0) (len_le_bf16 hvw0) (len_le_bf16 hvu0) (len_le_bf16 hvvn0) (len_le_bf16 hvh0)
        exact hT1G hG (nOf d i) (hvOf d i) (jvOf d i) hn hhv hjv _ _ _ _ _ _ bos i_h T _ _ _ _ _ _ hpk hpw hpu hpvn hph rfl hbos hih hTl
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
      refine safe_loop_var hd hn hNT (I := fun t st m => Inv8 d init (nOf d i) (hvOf d i) (jvOf d i) t st m) (Wt := Wt d (nOf d i) (hvOf d i) (jvOf d i)) (Wk := Wend d (nOf d i) (hvOf d i) (jvOf d i))
        (Qf := fun (_ : Unit) m => QCol d init (nOf d i) (hvOf d i) (jvOf d i) m) _ ?_ ?_ ?_ ?_ ?_
      · exact fun t u htu hu => Wt_disjoint hd hn hhv (Nat.ne_of_lt htu) (by omega) hu
      · exact Wend_disjoint_iterW hd hn hhv
      · exact ⟨init_nonvf hd hn hhv (Or.inr ⟨hU, hr1, hr2, hr3, hr4⟩), hL.ok1, hL.ok2, hL.ok3, hL.ok4⟩
      · intro t ht i_t hit st m1 hI
        obtain ⟨hpk, hpw, hpu, hpvn, hph⟩ := ptr_facts hd hn hhv (by omega) hbos hboh hih hkr'
          (len_le_bf16 hvk0) (len_le_bf16 hvw0) (len_le_bf16 hvu0) (len_le_bf16 hvvn0) (len_le_bf16 hvh0)
        exact hT1G hG (nOf d i) (hvOf d i) (jvOf d i) hn hhv hjv _ _ _ _ _ _ bos i_h T _ _ _ _ _ _ hpk hpw hpu hpvn hph rfl hbos hih hTl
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

  · all_goals cases hG : d.useG <;> cases hU : d.useH0 <;> cases hS : d.storeHt
    on_goal 1 => (refine safe_of_kernel_eq (k' := gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_none_none_none_i64_some_no_vf (d.k.ptr 0) (d.u.ptr 0) (d.w.ptr 0) (d.vn.ptr 0) (d.h.ptr 0) (cuB.ptr 0) (d.co.ptr 0) (IntV.ofNat d.T) d.H d.HV d.K d.V) (by rw [hvf, hvar]; rfl) ?_; simp (config := {zeta := false}) only [gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_none_none_none_i64_some_no_vf])
    on_goal 2 => (refine safe_of_kernel_eq (k' := gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_none_none_some_i64_some_no_vf (d.k.ptr 0) (d.u.ptr 0) (d.w.ptr 0) (d.vn.ptr 0) (d.h.ptr 0) (d.ht.ptr 0) (cuB.ptr 0) (d.co.ptr 0) (IntV.ofNat d.T) d.H d.HV d.K d.V) (by rw [hvf, hvar]; rfl) ?_; simp (config := {zeta := false}) only [gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_none_none_some_i64_some_no_vf])
    on_goal 3 => (refine safe_of_kernel_eq (k' := gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_none_some_none_i64_some_no_vf (d.k.ptr 0) (d.u.ptr 0) (d.w.ptr 0) (d.vn.ptr 0) (d.h.ptr 0) (d.hin.ptr 0) (cuB.ptr 0) (d.co.ptr 0) (IntV.ofNat d.T) d.H d.HV d.K d.V) (by rw [hvf, hvar]; rfl) ?_; simp (config := {zeta := false}) only [gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_none_some_none_i64_some_no_vf])
    on_goal 4 => (refine safe_of_kernel_eq (k' := gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_none_some_some_i64_some_no_vf (d.k.ptr 0) (d.u.ptr 0) (d.w.ptr 0) (d.vn.ptr 0) (d.h.ptr 0) (d.hin.ptr 0) (d.ht.ptr 0) (cuB.ptr 0) (d.co.ptr 0) (IntV.ofNat d.T) d.H d.HV d.K d.V) (by rw [hvf, hvar]; rfl) ?_; simp (config := {zeta := false}) only [gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_none_some_some_i64_some_no_vf])
    on_goal 5 => (refine safe_of_kernel_eq (k' := gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_some_none_none_i64_some_no_vf (d.k.ptr 0) (d.u.ptr 0) (d.w.ptr 0) (d.vn.ptr 0) (d.g.ptr 0) (d.h.ptr 0) (cuB.ptr 0) (d.co.ptr 0) (IntV.ofNat d.T) d.H d.HV d.K d.V) (by rw [hvf, hvar]; rfl) ?_; simp (config := {zeta := false}) only [gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_some_none_none_i64_some_no_vf])
    on_goal 6 => (refine safe_of_kernel_eq (k' := gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_some_none_some_i64_some_no_vf (d.k.ptr 0) (d.u.ptr 0) (d.w.ptr 0) (d.vn.ptr 0) (d.g.ptr 0) (d.h.ptr 0) (d.ht.ptr 0) (cuB.ptr 0) (d.co.ptr 0) (IntV.ofNat d.T) d.H d.HV d.K d.V) (by rw [hvf, hvar]; rfl) ?_; simp (config := {zeta := false}) only [gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_some_none_some_i64_some_no_vf])
    on_goal 7 => (refine safe_of_kernel_eq (k' := gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_some_some_none_i64_some_no_vf (d.k.ptr 0) (d.u.ptr 0) (d.w.ptr 0) (d.vn.ptr 0) (d.g.ptr 0) (d.h.ptr 0) (d.hin.ptr 0) (cuB.ptr 0) (d.co.ptr 0) (IntV.ofNat d.T) d.H d.HV d.K d.V) (by rw [hvf, hvar]; rfl) ?_; simp (config := {zeta := false}) only [gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_some_some_none_i64_some_no_vf])
    on_goal 8 => (refine safe_of_kernel_eq (k' := gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_some_some_some_i64_some_no_vf (d.k.ptr 0) (d.u.ptr 0) (d.w.ptr 0) (d.vn.ptr 0) (d.g.ptr 0) (d.h.ptr 0) (d.hin.ptr 0) (d.ht.ptr 0) (cuB.ptr 0) (d.co.ptr 0) (IntV.ofNat d.T) d.H d.HV d.K d.V) (by rw [hvf, hvar]; rfl) ?_; simp (config := {zeta := false}) only [gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_some_some_some_i64_some_no_vf])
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
      have hco_len := hd.co_len hvar
    all_goals
      have hP1 : cuB.ptr 0 + r3.item = cuB.ptr ((nOf d i : Nat) : Int) := ptr_off cuB rfl hin
      have hP2 : cuB.ptr 0 + r3.item + (IntV.ofInt 1 : I32) = cuB.ptr ((nOf d i + 1 : Nat) : Int) := by
        show (cuB.ptr 0 + r3.item).offset _ = _
        rw [hP1, IntV.toInt_ofInt_one (by norm_num), Buf.ptr_offset]; push_cast; rfl
      have hP3 : d.co.ptr 0 + r3.item = d.co.ptr ((nOf d i : Nat) : Int) := ptr_off d.co rfl hin
      dsimp only
      rw [hP2, hP1, hP3]
      refine safe_load1_buf cuB (i := nOf d i) (by omega) hvcu
        (fun x hx => hcuRs _ (by omega) hx) fun v1 hv1 => ?_
      have hv1' : v1 = cuV (nOf d i) := by
        have := hcuH (nOf d i) (by omega)
        rw [hv1] at this; exact Option.some.inj this
      refine safe_load1_buf cuB (i := nOf d i + 1) (by omega) hvcu
        (fun x hx => hcuRs _ (by omega) hx) fun v2 hv2 => ?_
      have hv2' : v2 = cuV (nOf d i + 1) := by
        have := hcuH (nOf d i + 1) (by omega)
        rw [hv2] at this; exact Option.some.inj this
      have hbos : v1.toInt = (cuAt d (nOf d i) : Int) := by
        rw [hv1']; exact hentry _ (by omega)
      have heos : v2.toInt = (cuAt d (nOf d i + 1) : Int) := by
        rw [hv2']; exact hentry _ (by omega)
      generalize v1 = bosV at hbos ⊢
      generalize v2 = eosV at heos ⊢
      have hmono := cuAt_mono hd hvar (m := nOf d i) (n := nOf d i + 1) (by omega) (by omega)
      have hend := cuAt_mono hd hvar (m := nOf d i + 1) (n := d.N) (by omega) le_rfl
      have hNe := cuAt_N hd hvar
      have hT22 := hd.T_ctx
      have hlenv : lenOf d (nOf d i) = cuAt d (nOf d i + 1) - cuAt d (nOf d i) := by simp [lenOf, hvar]
      have hTv : (eosV - bosV).toInt = (lenOf d (nOf d i) : Int) := by
        rw [hlenv]
        exact IntV.sub_nat heos hbos hmono (by omega)
      have hbosv : bosOf d (nOf d i) = cuAt d (nOf d i) := by simp [bosOf, rowOf, startOf, hvar]
      have hBTi : (IntV.ofInt 64 : I64).toInt = (BT : Int) := by
        unfold BT; simpa using IntV.I64.toInt_ofInt (x := 64) ⟨by norm_num, by norm_num⟩
      have hB1 : (IntV.ofInt 63 : I64).toInt = ((BT - 1 : Nat) : Int) := by
        unfold BT; simpa using IntV.I64.toInt_ofInt (x := 63) ⟨by norm_num, by norm_num⟩
      have hsum : (eosV - bosV + IntV.ofInt 63 : I64).toInt = ((lenOf d (nOf d i) + (BT - 1) : Nat) : Int) :=
        IntV.add_nat hTv hB1 (by unfold BT; omega)
      refine safe_idiv1 (by rw [hsum]; positivity) (by rw [hBTi]; unfold BT; norm_num) fun rN hrN => ?_
      have hNT : rN.item.toInt = (nch d (nOf d i) : Int) := by
        rw [hrN, hsum, hBTi]
        have e : lenOf d (nOf d i) + (BT - 1) = lenOf d (nOf d i) + BT - 1 := by unfold BT; omega
        unfold nch; rw [e]; exact (Int.natCast_div _ _).symm
      refine safe_load1_buf d.co (i := nOf d i) (by omega) hvco
        (fun x hx => hcoRs _ (by omega) hx) fun boh hboh0 => ?_
      have hboh' : boh = co (nOf d i) := by
        have := hcoR (nOf d i) (by omega)
        rw [hboh0] at this; exact Option.some.inj this
      have hcb := cbase_le hd hvar (n := nOf d i) (by omega)
      have hcuT : cuAt d (nOf d i) ≤ d.T := by
        have := cuAt_mono hd hvar (m := nOf d i) (n := d.N) (by omega) le_rfl
        omega
      have hNb := hd.N_batch.1
      have hbohv : boh.toInt = (cbase d (nOf d i) : Int) := by
        rw [hboh']; exact hcoV _ (by omega)
      have hbosl : bosV.toInt = (bosOf d (nOf d i) : Int) := by rw [hbosv]; exact hbos
      have hTl : (eosV - bosV).toInt = (lenOf d (nOf d i) : Int) := hTv
      generalize eosV - bosV = T at hTl ⊢
      generalize rN.item = NT at hNT ⊢
      generalize bosV = bos at hbosl ⊢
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
      refine safe_loop_var hd hn hNT (I := fun t st m => Inv8 d init (nOf d i) (hvOf d i) (jvOf d i) t st m) (Wt := Wt d (nOf d i) (hvOf d i) (jvOf d i)) (Wk := Wend d (nOf d i) (hvOf d i) (jvOf d i))
        (Qf := fun (_ : Unit) m => QCol d init (nOf d i) (hvOf d i) (jvOf d i) m) _ ?_ ?_ ?_ ?_ ?_
      · exact fun t u htu hu => Wt_disjoint hd hn hhv (Nat.ne_of_lt htu) (by omega) hu
      · exact Wend_disjoint_iterW hd hn hhv
      · exact ⟨init_nonvf hd hn hhv (Or.inl ⟨hU, rfl, rfl, rfl, rfl⟩), hL.ok1, hL.ok2, hL.ok3, hL.ok4⟩
      · intro t ht i_t hit st m1 hI
        obtain ⟨hpk, hpw, hpu, hpvn, hph⟩ := ptr_facts hd hn hhv (by omega) hbos hboh hih hkr'
          (len_le_bf16 hvk0) (len_le_bf16 hvw0) (len_le_bf16 hvu0) (len_le_bf16 hvvn0) (len_le_bf16 hvh0)
        exact hT1N hG (nOf d i) (hvOf d i) (jvOf d i) hn hhv hjv _ _ _ _ _ _ bos i_h T _ _ _ _ _ _ hpk hpw hpu hpvn hph rfl hbos hih hTl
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
      refine safe_loop_var hd hn hNT (I := fun t st m => Inv8 d init (nOf d i) (hvOf d i) (jvOf d i) t st m) (Wt := Wt d (nOf d i) (hvOf d i) (jvOf d i)) (Wk := Wend d (nOf d i) (hvOf d i) (jvOf d i))
        (Qf := fun (_ : Unit) m => QCol d init (nOf d i) (hvOf d i) (jvOf d i) m) _ ?_ ?_ ?_ ?_ ?_
      · exact fun t u htu hu => Wt_disjoint hd hn hhv (Nat.ne_of_lt htu) (by omega) hu
      · exact Wend_disjoint_iterW hd hn hhv
      · exact ⟨init_nonvf hd hn hhv (Or.inl ⟨hU, rfl, rfl, rfl, rfl⟩), hL.ok1, hL.ok2, hL.ok3, hL.ok4⟩
      · intro t ht i_t hit st m1 hI
        obtain ⟨hpk, hpw, hpu, hpvn, hph⟩ := ptr_facts hd hn hhv (by omega) hbos hboh hih hkr'
          (len_le_bf16 hvk0) (len_le_bf16 hvw0) (len_le_bf16 hvu0) (len_le_bf16 hvvn0) (len_le_bf16 hvh0)
        exact hT1N hG (nOf d i) (hvOf d i) (jvOf d i) hn hhv hjv _ _ _ _ _ _ bos i_h T _ _ _ _ _ _ hpk hpw hpu hpvn hph rfl hbos hih hTl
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
      refine safe_loop_var hd hn hNT (I := fun t st m => Inv8 d init (nOf d i) (hvOf d i) (jvOf d i) t st m) (Wt := Wt d (nOf d i) (hvOf d i) (jvOf d i)) (Wk := Wend d (nOf d i) (hvOf d i) (jvOf d i))
        (Qf := fun (_ : Unit) m => QCol d init (nOf d i) (hvOf d i) (jvOf d i) m) _ ?_ ?_ ?_ ?_ ?_
      · exact fun t u htu hu => Wt_disjoint hd hn hhv (Nat.ne_of_lt htu) (by omega) hu
      · exact Wend_disjoint_iterW hd hn hhv
      · exact ⟨init_nonvf hd hn hhv (Or.inr ⟨hU, hr1, hr2, hr3, hr4⟩), hL.ok1, hL.ok2, hL.ok3, hL.ok4⟩
      · intro t ht i_t hit st m1 hI
        obtain ⟨hpk, hpw, hpu, hpvn, hph⟩ := ptr_facts hd hn hhv (by omega) hbos hboh hih hkr'
          (len_le_bf16 hvk0) (len_le_bf16 hvw0) (len_le_bf16 hvu0) (len_le_bf16 hvvn0) (len_le_bf16 hvh0)
        exact hT1N hG (nOf d i) (hvOf d i) (jvOf d i) hn hhv hjv _ _ _ _ _ _ bos i_h T _ _ _ _ _ _ hpk hpw hpu hpvn hph rfl hbos hih hTl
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
      refine safe_loop_var hd hn hNT (I := fun t st m => Inv8 d init (nOf d i) (hvOf d i) (jvOf d i) t st m) (Wt := Wt d (nOf d i) (hvOf d i) (jvOf d i)) (Wk := Wend d (nOf d i) (hvOf d i) (jvOf d i))
        (Qf := fun (_ : Unit) m => QCol d init (nOf d i) (hvOf d i) (jvOf d i) m) _ ?_ ?_ ?_ ?_ ?_
      · exact fun t u htu hu => Wt_disjoint hd hn hhv (Nat.ne_of_lt htu) (by omega) hu
      · exact Wend_disjoint_iterW hd hn hhv
      · exact ⟨init_nonvf hd hn hhv (Or.inr ⟨hU, hr1, hr2, hr3, hr4⟩), hL.ok1, hL.ok2, hL.ok3, hL.ok4⟩
      · intro t ht i_t hit st m1 hI
        obtain ⟨hpk, hpw, hpu, hpvn, hph⟩ := ptr_facts hd hn hhv (by omega) hbos hboh hih hkr'
          (len_le_bf16 hvk0) (len_le_bf16 hvw0) (len_le_bf16 hvu0) (len_le_bf16 hvvn0) (len_le_bf16 hvh0)
        exact hT1N hG (nOf d i) (hvOf d i) (jvOf d i) hn hhv hjv _ _ _ _ _ _ bos i_h T _ _ _ _ _ _ hpk hpw hpu hpvn hph rfl hbos hih hTl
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
      refine safe_loop_var hd hn hNT (I := fun t st m => Inv8 d init (nOf d i) (hvOf d i) (jvOf d i) t st m) (Wt := Wt d (nOf d i) (hvOf d i) (jvOf d i)) (Wk := Wend d (nOf d i) (hvOf d i) (jvOf d i))
        (Qf := fun (_ : Unit) m => QCol d init (nOf d i) (hvOf d i) (jvOf d i) m) _ ?_ ?_ ?_ ?_ ?_
      · exact fun t u htu hu => Wt_disjoint hd hn hhv (Nat.ne_of_lt htu) (by omega) hu
      · exact Wend_disjoint_iterW hd hn hhv
      · exact ⟨init_nonvf hd hn hhv (Or.inl ⟨hU, rfl, rfl, rfl, rfl⟩), hL.ok1, hL.ok2, hL.ok3, hL.ok4⟩
      · intro t ht i_t hit st m1 hI
        obtain ⟨hpk, hpw, hpu, hpvn, hph⟩ := ptr_facts hd hn hhv (by omega) hbos hboh hih hkr'
          (len_le_bf16 hvk0) (len_le_bf16 hvw0) (len_le_bf16 hvu0) (len_le_bf16 hvvn0) (len_le_bf16 hvh0)
        exact hT1G hG (nOf d i) (hvOf d i) (jvOf d i) hn hhv hjv _ _ _ _ _ _ bos i_h T _ _ _ _ _ _ hpk hpw hpu hpvn hph rfl hbos hih hTl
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
      refine safe_loop_var hd hn hNT (I := fun t st m => Inv8 d init (nOf d i) (hvOf d i) (jvOf d i) t st m) (Wt := Wt d (nOf d i) (hvOf d i) (jvOf d i)) (Wk := Wend d (nOf d i) (hvOf d i) (jvOf d i))
        (Qf := fun (_ : Unit) m => QCol d init (nOf d i) (hvOf d i) (jvOf d i) m) _ ?_ ?_ ?_ ?_ ?_
      · exact fun t u htu hu => Wt_disjoint hd hn hhv (Nat.ne_of_lt htu) (by omega) hu
      · exact Wend_disjoint_iterW hd hn hhv
      · exact ⟨init_nonvf hd hn hhv (Or.inl ⟨hU, rfl, rfl, rfl, rfl⟩), hL.ok1, hL.ok2, hL.ok3, hL.ok4⟩
      · intro t ht i_t hit st m1 hI
        obtain ⟨hpk, hpw, hpu, hpvn, hph⟩ := ptr_facts hd hn hhv (by omega) hbos hboh hih hkr'
          (len_le_bf16 hvk0) (len_le_bf16 hvw0) (len_le_bf16 hvu0) (len_le_bf16 hvvn0) (len_le_bf16 hvh0)
        exact hT1G hG (nOf d i) (hvOf d i) (jvOf d i) hn hhv hjv _ _ _ _ _ _ bos i_h T _ _ _ _ _ _ hpk hpw hpu hpvn hph rfl hbos hih hTl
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
      refine safe_loop_var hd hn hNT (I := fun t st m => Inv8 d init (nOf d i) (hvOf d i) (jvOf d i) t st m) (Wt := Wt d (nOf d i) (hvOf d i) (jvOf d i)) (Wk := Wend d (nOf d i) (hvOf d i) (jvOf d i))
        (Qf := fun (_ : Unit) m => QCol d init (nOf d i) (hvOf d i) (jvOf d i) m) _ ?_ ?_ ?_ ?_ ?_
      · exact fun t u htu hu => Wt_disjoint hd hn hhv (Nat.ne_of_lt htu) (by omega) hu
      · exact Wend_disjoint_iterW hd hn hhv
      · exact ⟨init_nonvf hd hn hhv (Or.inr ⟨hU, hr1, hr2, hr3, hr4⟩), hL.ok1, hL.ok2, hL.ok3, hL.ok4⟩
      · intro t ht i_t hit st m1 hI
        obtain ⟨hpk, hpw, hpu, hpvn, hph⟩ := ptr_facts hd hn hhv (by omega) hbos hboh hih hkr'
          (len_le_bf16 hvk0) (len_le_bf16 hvw0) (len_le_bf16 hvu0) (len_le_bf16 hvvn0) (len_le_bf16 hvh0)
        exact hT1G hG (nOf d i) (hvOf d i) (jvOf d i) hn hhv hjv _ _ _ _ _ _ bos i_h T _ _ _ _ _ _ hpk hpw hpu hpvn hph rfl hbos hih hTl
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
      refine safe_loop_var hd hn hNT (I := fun t st m => Inv8 d init (nOf d i) (hvOf d i) (jvOf d i) t st m) (Wt := Wt d (nOf d i) (hvOf d i) (jvOf d i)) (Wk := Wend d (nOf d i) (hvOf d i) (jvOf d i))
        (Qf := fun (_ : Unit) m => QCol d init (nOf d i) (hvOf d i) (jvOf d i) m) _ ?_ ?_ ?_ ?_ ?_
      · exact fun t u htu hu => Wt_disjoint hd hn hhv (Nat.ne_of_lt htu) (by omega) hu
      · exact Wend_disjoint_iterW hd hn hhv
      · exact ⟨init_nonvf hd hn hhv (Or.inr ⟨hU, hr1, hr2, hr3, hr4⟩), hL.ok1, hL.ok2, hL.ok3, hL.ok4⟩
      · intro t ht i_t hit st m1 hI
        obtain ⟨hpk, hpw, hpu, hpvn, hph⟩ := ptr_facts hd hn hhv (by omega) hbos hboh hih hkr'
          (len_le_bf16 hvk0) (len_le_bf16 hvw0) (len_le_bf16 hvu0) (len_le_bf16 hvvn0) (len_le_bf16 hvh0)
        exact hT1G hG (nOf d i) (hvOf d i) (jvOf d i) hn hhv hjv _ _ _ _ _ _ bos i_h T _ _ _ _ _ _ hpk hpw hpu hpvn hph rfl hbos hih hTl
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
