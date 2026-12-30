import Proof.Consts
import TVA.Proof
import Proof.Walk
import Proof.Prologue
import Proof.ConvIdx
import Proof.Foot
import Proof.Epi
import Proof.Gate
import Proof.LoopSafe
import Proof.Trip
import Proof.Post

/-!
# One program of the launch

The model's body is the generated code of the signature the instance selects (`gen_<sig>`: with
`g`, with `g_gamma` or with neither gate (a launch with both has no signature: `one_gate`), with
`STATE_V_FIRST` or not, on a fixed-length batch or with `int32` / `int64` tables). Each
signature's body is walked here, statement by statement, with the proof kit's rules: the program
ids and the prologue's scalars, the five base pointers, the offsets, the loop over `K` (the
generated `gen_<sig>_L135`, whose text is the same for the signatures with the same
`STATE_V_FIRST`, so one lemma, `trip_svf` / `trip_nosvf`, serves all), the gate block, and the
epilogue. `SafeProg.lean` is written by a script (`gen_safeprog.py`) from the shared walk.
-/

namespace Claims.ChunkFwdO

open TVA

theorem model_some_none_none_svf {d : Inst} (hG : d.useG = true) (hGm : d.useGamma = false)
    (hvv : d.varlen = false) (hsv : d.svf = true) :
    model d = Translated.Claims.ChunkFwdO.gen_chunk_fwd_kernel_o_some_none_none_svf
      (d.q.ptr 0) (d.k.ptr 0) (d.v.ptr 0) (d.h.ptr 0) (d.g.ptr 0) (d.o.ptr 0) (FloatV.hostF32 d.scale) (IntV.ofNat d.T) d.H d.HV d.K d.V d.bk d.bk := by
  obtain ⟨vl, ug, ugm, sv, B, T, H, HV, K, Vd, bk, sc, idt, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ := d
  dsimp only at hG hGm hvv hsv
  subst hG hGm hvv hsv
  cases idt <;> rfl

theorem model_some_none_none_no_svf {d : Inst} (hG : d.useG = true) (hGm : d.useGamma = false)
    (hvv : d.varlen = false) (hsv : d.svf = false) :
    model d = Translated.Claims.ChunkFwdO.gen_chunk_fwd_kernel_o_some_none_none_no_svf
      (d.q.ptr 0) (d.k.ptr 0) (d.v.ptr 0) (d.h.ptr 0) (d.g.ptr 0) (d.o.ptr 0) (FloatV.hostF32 d.scale) (IntV.ofNat d.T) d.H d.HV d.K d.V d.bk d.bk := by
  obtain ⟨vl, ug, ugm, sv, B, T, H, HV, K, Vd, bk, sc, idt, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ := d
  dsimp only at hG hGm hvv hsv
  subst hG hGm hvv hsv
  cases idt <;> rfl

theorem model_none_some_none_svf {d : Inst} (hG : d.useG = false) (hGm : d.useGamma = true)
    (hvv : d.varlen = false) (hsv : d.svf = true) :
    model d = Translated.Claims.ChunkFwdO.gen_chunk_fwd_kernel_o_none_some_none_svf
      (d.q.ptr 0) (d.k.ptr 0) (d.v.ptr 0) (d.h.ptr 0) (d.gg.ptr 0) (d.o.ptr 0) (FloatV.hostF32 d.scale) (IntV.ofNat d.T) d.H d.HV d.K d.V d.bk d.bk := by
  obtain ⟨vl, ug, ugm, sv, B, T, H, HV, K, Vd, bk, sc, idt, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ := d
  dsimp only at hG hGm hvv hsv
  subst hG hGm hvv hsv
  cases idt <;> rfl

theorem model_none_some_none_no_svf {d : Inst} (hG : d.useG = false) (hGm : d.useGamma = true)
    (hvv : d.varlen = false) (hsv : d.svf = false) :
    model d = Translated.Claims.ChunkFwdO.gen_chunk_fwd_kernel_o_none_some_none_no_svf
      (d.q.ptr 0) (d.k.ptr 0) (d.v.ptr 0) (d.h.ptr 0) (d.gg.ptr 0) (d.o.ptr 0) (FloatV.hostF32 d.scale) (IntV.ofNat d.T) d.H d.HV d.K d.V d.bk d.bk := by
  obtain ⟨vl, ug, ugm, sv, B, T, H, HV, K, Vd, bk, sc, idt, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ := d
  dsimp only at hG hGm hvv hsv
  subst hG hGm hvv hsv
  cases idt <;> rfl

theorem model_none_none_none_svf {d : Inst} (hG : d.useG = false) (hGm : d.useGamma = false)
    (hvv : d.varlen = false) (hsv : d.svf = true) :
    model d = Translated.Claims.ChunkFwdO.gen_chunk_fwd_kernel_o_none_none_none_svf
      (d.q.ptr 0) (d.k.ptr 0) (d.v.ptr 0) (d.h.ptr 0) (d.o.ptr 0) (FloatV.hostF32 d.scale) (IntV.ofNat d.T) d.H d.HV d.K d.V d.bk d.bk := by
  obtain ⟨vl, ug, ugm, sv, B, T, H, HV, K, Vd, bk, sc, idt, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ := d
  dsimp only at hG hGm hvv hsv
  subst hG hGm hvv hsv
  cases idt <;> rfl

theorem model_none_none_none_no_svf {d : Inst} (hG : d.useG = false) (hGm : d.useGamma = false)
    (hvv : d.varlen = false) (hsv : d.svf = false) :
    model d = Translated.Claims.ChunkFwdO.gen_chunk_fwd_kernel_o_none_none_none_no_svf
      (d.q.ptr 0) (d.k.ptr 0) (d.v.ptr 0) (d.h.ptr 0) (d.o.ptr 0) (FloatV.hostF32 d.scale) (IntV.ofNat d.T) d.H d.HV d.K d.V d.bk d.bk := by
  obtain ⟨vl, ug, ugm, sv, B, T, H, HV, K, Vd, bk, sc, idt, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ := d
  dsimp only at hG hGm hvv hsv
  subst hG hGm hvv hsv
  cases idt <;> rfl

set_option maxHeartbeats 4000000 in
/-- **The `some_none_none_svf` signature's body is safe.** -/
theorem safe_some_none_none_svf {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {i : Nat}
    (hi : i < grid0 d * (d.B * d.HV)) (hvv : d.varlen = false) (hG : d.useG = true) (hGm : d.useGamma = false) (hsv : d.svf = true) :
    ∀ V : Vv d, Pre d V.m0 → Safe ((launch d).env P) (Rs d) (Wg d (geoOf V i))
      (fun _ m' => Qg V (geoOf V i) (geoOf V i).itg m') V.m0
      ((model d).body ((launch d).ctx i)) := by
  intro V hpre
  rw [model_some_none_none_svf hG hGm hvv hsv]
  simp only [Translated.Claims.ChunkFwdO.gen_chunk_fwd_kernel_o_some_none_none_svf, Prog.bind_eq, tl.program_id, launch_pid0, launch_pid1]
  have hbk := bk_pos hd
  have hX := nVB_pos hd
  have hXeq := nVB_eq d hbk
  have hgrid := hd.grid0_lt
  have hp0lt : pid0 d i < grid0 d := by
    unfold pid0; exact Nat.mod_lt _ (by
      rcases Nat.eq_zero_or_pos (grid0 d) with h | h
      · rw [h] at hi; simp at hi
      · exact h)
  have hp1lt : pid1 d i < d.B * d.HV := Nat.mod_lt _ (Nat.mul_pos hd.B_pos hd.HV_pos)
  have hp0_31 : pid0 d i < 2 ^ 31 := lt_trans hp0lt hgrid
  have hp1_31 : pid1 d i < 2 ^ 31 := by
    have := hd.grid1_lt; have : pid1 d i < 2 ^ 16 := lt_trans hp1lt this
    omega
  have hHV31 : d.HV < 2 ^ 31 := by have := HV_lt16 hd; omega
  have hXlt : (d.V + (d.bk - 1)) / d.bk < 2 ^ 31 := by
    have : nVB d ≤ grid0 d := by
      rw [grid0_eq]
      refine Nat.le_mul_of_pos_right _ ?_
      rcases Nat.eq_zero_or_pos (nCh d) with h | h
      · have := hp0lt; rw [grid0_eq, h] at this; simp at this
      · exact h
    rw [← hXeq]; omega
  rw [← hXeq]
  have hT22 := hd.T_le
  have hB13 := hd.B_le
  have hT31 : d.T < 2 ^ 31 := hd.T_int32
  have hib : pid1 d i / d.HV < d.B := (Nat.div_lt_iff_lt_mul hd.HV_pos).mpr hp1lt
  have hBT64 : BT = 64 := rfl
  have hY : (d.T + (BT - 1)) / BT ≤ 2 ^ 16 := by rw [hBT64]; omega
  have hNT : NTpad d = (d.T + (BT - 1)) / BT := by
    unfold NTpad
    have : d.T + BT - 1 = d.T + (BT - 1) := by simp [BT]
    rw [this]
  have hHVpos := hd.HV_pos
  have hHV63 : d.HV < 2 ^ 63 := lt_trans hHV31 (by norm_num)
  have hHVv : (IntV.ofNat d.HV : I64).toInt = (d.HV : Int) := IntV.I64.toInt_ofNat hHV63
  have hXv : (IntV.ofNat (nVB d) : I64).toInt = (nVB d : Int) :=
    IntV.I64.toInt_ofNat (by rw [hXeq]; omega)
  -- line 99: the program ids
  refine safe_conv_nat hp0_31 fun r1 hr1 => ?_
  refine safe_irem1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r2 hr2 => ?_
  have hv2 : r2.item.toInt = ((pid0 d i % nVB d : Nat) : Int) := by
    rw [hr2, hr1, hXv]; exact (Int.natCast_emod _ _).symm
  refine safe_idiv1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r3 hr3 => ?_
  have hv3 : r3.item.toInt = ((pid0 d i / nVB d : Nat) : Int) := by
    rw [hr3, hr1, hXv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_nat hp1_31 fun r4 hr4 => ?_
  refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r5 hr5 => ?_
  have hv5 : r5.item.toInt = ((pid1 d i / d.HV : Nat) : Int) := by
    rw [hr5, hr4, hHVv]; exact (Int.natCast_ediv _ _).symm
  refine safe_irem1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r6 hr6 => ?_
  have hv6 : r6.item.toInt = ((pid1 d i % d.HV : Nat) : Int) := by
    rw [hr6, hr4, hHVv]; exact (Int.natCast_emod _ _).symm
  have hcN : pid0 d i / nVB d < NTpad d := (Nat.div_lt_iff_lt_mul hX).mpr (by
    have := hp0lt; rw [grid0_eq] at this
    simpa [nCh, hvv, Nat.mul_comm] using this)
  have hg := geoOf_ok hd V hi
  have hgeo : geoOf V i = Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV)
      (pid1 d i / d.HV * NTpad d + pid0 d i / nVB d) (pid0 d i / nVB d)
      (pid1 d i / d.HV * d.T) d.T := by simp [geoOf, hvv]
  rw [hgeo] at hg
  rw [hgeo]
  set g : Geo := Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV)
      (pid1 d i / d.HV * NTpad d + pid0 d i / nVB d) (pid0 d i / nVB d)
      (pid1 d i / d.HV * d.T) d.T with hgdef
  -- line 117: `NT = tl.cdiv(T, BT)`
  have hTv : (IntV.ofNat d.T : I32).toInt = (d.T : Int) := IntV.I32.toInt_ofNat hT31
  have h63 : (IntV.ofInt 63 : I32).toInt = ((63 : Nat) : Int) := by decide
  have h64 : (IntV.ofInt 64 : I32).toInt = ((64 : Nat) : Int) := by decide
  have hsum63 : (IntV.ofNat d.T + IntV.ofInt 63 : I32).toInt = ((d.T + 63 : Nat) : Int) :=
    IntV.I32.add_nat hTv h63 (by omega)
  refine safe_idiv1 (x := (IntV.ofNat d.T + IntV.ofInt 63 : I32)) (y := (IntV.ofInt 64 : I32))
    (by rw [hsum63]; omega) (by rw [h64]; norm_num) fun r7 hr7 => ?_
  have hv7 : r7.item.toInt = ((NTpad d : Nat) : Int) := by
    rw [hr7, hsum63, h64, hNT]
    simp only [BT]
    rw [← Int.natCast_ediv]
  refine safe_conv_item fun r8 hr8 => ?_
  have hv8 : r8.item.toInt = ((NTpad d : Nat) : Int) := by rw [hr8, hv7]
  refine safe_conv_nat hT31 fun r9 hr9 => ?_
  refine safe_conv_nat hT31 fun r10 hr10 => ?_
  refine safe_conv_nat hT31 fun r11 hr11 => ?_
  have hbT : (r5.item * r9.item).toInt = ((pid1 d i / d.HV * d.T : Nat) : Int) := by
    refine IntV.mul_nat hv5 hr9 ?_
    have : pid1 d i / d.HV * d.T ≤ 8192 * 2 ^ 22 := Nat.mul_le_mul (by omega) (by omega)
    omega
  have hiT : (r5.item * r8.item).toInt = ((pid1 d i / d.HV * NTpad d : Nat) : Int) := by
    refine IntV.mul_nat hv5 hv8 ?_
    have : pid1 d i / d.HV * NTpad d ≤ 8192 * 2 ^ 16 := by
      rw [hNT]; exact Nat.mul_le_mul (by omega) hY
    omega
  have hitg : (r5.item * r8.item + r3.item).toInt =
      ((pid1 d i / d.HV * NTpad d + pid0 d i / nVB d : Nat) : Int) := by
    refine IntV.add_nat hiT hv3 ?_
    have h1 : pid1 d i / d.HV * NTpad d ≤ 8192 * 2 ^ 16 := by
      rw [hNT]; exact Nat.mul_le_mul (by omega) hY
    have h2 : pid0 d i / nVB d < NTpad d := hcN
    rw [hNT] at h2
    have := Nat.div_le_self (pid0 d i) (nVB d)
    omega
  have hbos : (r5.item * r9.item).toInt = (g.bos : Int) := hbT
  have hiv : r2.item.toInt = (g.iv : Int) := hv2
  have hih : r6.item.toInt = (g.ih : Int) := hv6
  have hit : r3.item.toInt = (g.it : Int) := hv3
  have hitg' : (r5.item * r8.item + r3.item).toInt = (g.itg : Int) := hitg
  -- lines 123–127: the head's base pointers
  have hqh := qh_lt hd hg.ih_lt
  have hdv : 0 < d.HV / d.H := by
    obtain ⟨c0, hc0⟩ := hd.hv_dvd'
    have := hd.H_pos
    have : d.HV / d.H = c0 := by rw [hc0]; exact Nat.mul_div_cancel_left c0 this
    rw [this]
    rcases Nat.eq_zero_or_pos c0 with h | h
    · have := hd.HV_pos; rw [hc0, h] at this; simp at this
    · exact h
  have hdv63 : d.HV / d.H < 2 ^ 63 := lt_of_le_of_lt (Nat.div_le_self _ _) (by omega)
  have hdvv : (IntV.ofNat (d.HV / d.H) : I64).toInt = ((d.HV / d.H : Nat) : Int) :=
    IntV.I64.toInt_ofNat hdv63
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r12 hr12 => ?_
  have hv12 : r12.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr12, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r13 hr13 => ?_
  have hv13 : r13.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr13, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_i64_self ?_
  simp only [Tensor.item, Tensor.scalar]
  refine safe_conv_arange64 (by norm_num [BT]) fun xr hxr => ?_
  refine safe_conv_nat hT31 fun r16 hr16 => ?_
  refine safe_conv_arange64 (by have := bk_le hd; show d.bk ≤ 2 ^ 31; omega) fun xv hxv => ?_
  have hTn : r16.item.toInt = (g.Tn : Int) := hr16
  have hqp := Buf.ptr_zero_add_int d.q (q_off hd hg hbos hv12)
  have hkp := Buf.ptr_zero_add_int d.k (q_off hd hg hbos hv13)
  have hvp := Buf.ptr_zero_add_int d.v (v_off hd hg hbos hih)
  have hop := Buf.ptr_zero_add_int d.o (v_off hd hg hbos hih)
  have hhp := Buf.ptr_zero_add_int d.h (h_off hd hpre hg hitg' hih)
  have hotl := ot_lanes hd hg hit hxr
  have hmtl := mt_lanes hg hTn hotl
  have hovl := ov_lanes hd hg hiv hxv
  have hl := TailLanes.mk hqp hkp hvp hop hhp hotl hmtl hovl
  -- the loop over `K`
  refine loop_safe hd (fun t ht i_k hik bo bA hO hA => trip_svf hP hd hpre hg hl ht hik hO hA hsv) ?_
  intro st hO hA
  -- lines 160–165: the `g` gate
  refine safe_load_g hd hpre hg hG hl rfl hih hbos fun bg hbg => ?_
  refine safe_conv_f32_self ?_
  refine safe_math (fun i => hP.mathTotal .exp2 .binary32 _) fun Gh hGh => ?_
  refine safe_mul fun bo' hbo' => ?_
  refine safe_sub fun dd hdd => ?_
  refine safe_conv_f32_self ?_
  refine safe_math (fun i => hP.mathTotal .exp2 .binary32 _) fun Wh hWh => ?_
  refine safe_mul fun bA' hbA' => ?_
  obtain ⟨hOG, hAG⟩ := gateG_post hP hd hg hG hO hA hbg (fun i => hGh (i, ()))
    (fun i c => hbo' (i, c, ())) (fun i i' => hdd (i, i', ())) (fun i i' => hWh (i, i', ()))
    (fun i i' => hbA' (i, i', ()))
  -- lines 171–181: the epilogue
  have hV31 : d.V < 2 ^ 31 := by have := hd.V_le; omega
  have hstd32 : Format.Std .binary32 := Or.inr (Or.inr (Or.inl rfl))
  have hstdbf : Format.Std .bfloat16 := Or.inr (Or.inl rfl)
  refine safe_conv_V hV31 ?_
  refine safe_load_v hd hpre hg hl rfl fun bv hbv => ?_
  refine safe_mul fun x1 hx1 => ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun a16 ha16 => ?_
  refine safe_dot (hP.dotTotal cfgBF16 _ _ _) fun Dt hDt => ?_
  refine safe_mul fun x2 hx2 => ?_
  refine safe_addc fun xs hxs => ?_
  refine safe_conv_V hV31 ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun o16 ho16 => ?_
  exact safe_store_o hP hd hpre hg hl rfl hOG hAG hbv (fun i c => hx1 (i, c, ()))
    (fun i k => ha16 (i, k, ())) hDt (fun i c => hx2 (i, c, ())) (fun i c => hxs (i, c, ()))
    (fun i c => ho16 (i, c, ()))


set_option maxHeartbeats 4000000 in
/-- **The `some_none_i32_svf` signature's body is safe.** -/
theorem safe_some_none_i32_svf {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {i : Nat}
    (hi : i < grid0 d * (d.B * d.HV)) (hI : d.idxD = .i32) (hvv : d.varlen = true) (hG : d.useG = true) (hGm : d.useGamma = false) (hsv : d.svf = true) :
    ∀ V : Vv d, Pre d V.m0 → Safe ((launch d).env P) (Rs d) (Wg d (geoOf V i))
      (fun _ m' => Qg V (geoOf V i) (geoOf V i).itg m') V.m0
      ((model d).body ((launch d).ctx i)) := by
  obtain ⟨vl, ug, ugm, sv, B, T, H, HV, K, Vd, bk, sc, idt, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ := d
  dsimp only at hI hG hGm hvv hsv
  subst hI hG hGm hvv hsv
  simp only [model, Translated.Claims.ChunkFwdO.chunk_fwd_kernel_o,
    Translated.Claims.ChunkFwdO.gen_chunk_fwd_kernel_o_some_none_i32_svf, Prog.bind_eq, Bool.false_eq_true, ↓reduceIte]
  set d : Inst := ⟨true, true, false, true, B, T, H, HV, K, Vd, bk, sc, .i32, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ with hdd
  have hvv : d.varlen = true := rfl
  have hG : d.useG = true := rfl
  have hGm : d.useGamma = false := rfl
  have hsv : d.svf = true := rfl
  intro V hpre
  change Vv d at V
  change Pre d V.m0 at hpre
  simp only [tl.program_id, launch_pid0, launch_pid1]
  have hbk := bk_pos hd
  have hX := nVB_pos hd
  have hXeq := nVB_eq d hbk
  have hgrid := hd.grid0_lt
  have hp0lt : pid0 d i < grid0 d := by
    unfold pid0; exact Nat.mod_lt _ (by
      rcases Nat.eq_zero_or_pos (grid0 d) with h | h
      · rw [h] at hi; simp at hi
      · exact h)
  have hp1lt : pid1 d i < d.B * d.HV := Nat.mod_lt _ (Nat.mul_pos hd.B_pos hd.HV_pos)
  have hp0_31 : pid0 d i < 2 ^ 31 := lt_trans hp0lt hgrid
  have hp1_31 : pid1 d i < 2 ^ 31 := by
    have := hd.grid1_lt; have : pid1 d i < 2 ^ 16 := lt_trans hp1lt this
    omega
  have hHV31 : d.HV < 2 ^ 31 := by have := HV_lt16 hd; omega
  have hXlt : (d.V + (d.bk - 1)) / d.bk < 2 ^ 31 := by
    have : nVB d ≤ grid0 d := by
      rw [grid0_eq]
      refine Nat.le_mul_of_pos_right _ ?_
      rcases Nat.eq_zero_or_pos (nCh d) with h | h
      · have := hp0lt; rw [grid0_eq, h] at this; simp at this
      · exact h
    rw [← hXeq]; omega
  rw [← hXeq]
  have hT22 := hd.T_le
  have hB13 := hd.B_le
  have hT31 : d.T < 2 ^ 31 := hd.T_int32
  have hib : pid1 d i / d.HV < d.B := (Nat.div_lt_iff_lt_mul hd.HV_pos).mpr hp1lt
  have hBT64 : BT = 64 := rfl
  have hY : (d.T + (BT - 1)) / BT ≤ 2 ^ 16 := by rw [hBT64]; omega
  have hNT : NTpad d = (d.T + (BT - 1)) / BT := by
    unfold NTpad
    have : d.T + BT - 1 = d.T + (BT - 1) := by simp [BT]
    rw [this]
  have hHVpos := hd.HV_pos
  have hHV63 : d.HV < 2 ^ 63 := lt_trans hHV31 (by norm_num)
  have hHVv : (IntV.ofNat d.HV : I64).toInt = (d.HV : Int) := IntV.I64.toInt_ofNat hHV63
  have hXv : (IntV.ofNat (nVB d) : I64).toInt = (nVB d : Int) :=
    IntV.I64.toInt_ofNat (by rw [hXeq]; omega)
  -- line 99: the program ids
  refine safe_conv_nat hp0_31 fun r1 hr1 => ?_
  refine safe_irem1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r2 hr2 => ?_
  have hv2 : r2.item.toInt = ((pid0 d i % nVB d : Nat) : Int) := by
    rw [hr2, hr1, hXv]; exact (Int.natCast_emod _ _).symm
  refine safe_idiv1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r3 hr3 => ?_
  have hv3 : r3.item.toInt = ((pid0 d i / nVB d : Nat) : Int) := by
    rw [hr3, hr1, hXv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_nat hp1_31 fun r4 hr4 => ?_
  refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r5 hr5 => ?_
  have hv5 : r5.item.toInt = ((pid1 d i / d.HV : Nat) : Int) := by
    rw [hr5, hr4, hHVv]; exact (Int.natCast_ediv _ _).symm
  refine safe_irem1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r6 hr6 => ?_
  have hv6 : r6.item.toInt = ((pid1 d i % d.HV : Nat) : Int) := by
    rw [hr6, hr4, hHVv]; exact (Int.natCast_emod _ _).symm
  have hcNT : pid0 d i / nVB d < d.NT := by
    have := hp0lt; rw [grid0_eq] at this
    exact (Nat.div_lt_iff_lt_mul hX).mpr (by simpa [nCh, hvv, Nat.mul_comm] using this)
  obtain ⟨hs0, hsN, hk0, hkl⟩ := V.tab_rows hvv hcNT
  have hN := hd.N_lt hvv
  have hB1 := hd.varlen_B hvv
  have hcibd := hd.ci_len hvv
  have hcubd := hd.cu_len hvv
  set c := pid0 d i / nVB d with hc
  have hcuN : ∀ a, a ≤ d.N → 0 ≤ V.cuAt a ∧ V.cuAt a ≤ d.T := fun a ha =>
    ⟨(V.tab0 hvv).trans (cu_mono V hvv (Nat.zero_le a) ha),
      (cu_mono V hvv ha le_rfl).trans (V.tab_top hvv)⟩
  have hseq : seqOf V c < d.N := by unfold seqOf; omega
  have hgeo : geoOf V i = Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV) c (V.chkAt c).toNat
      (V.cuAt (seqOf V c)).toNat (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat := by
    simp [geoOf, hvv, hc]
  have hg := geoOf_ok hd V hi
  rw [hgeo] at hg
  rw [hgeo]
  set g : Geo := Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV) c (V.chkAt c).toNat
      (V.cuAt (seqOf V c)).toNat (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat with hgdef
  have h2v : (IntV.ofInt 2 : I64).toInt = ((2 : Nat) : Int) := by decide
  have h1v : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := by decide
  have hc2 : (r3.item * (IntV.ofInt 2 : I64)).toInt = ((c * 2 : Nat) : Int) := by
    refine IntV.mul_nat hv3 h2v ?_
    have := hp0_31; have := Nat.div_le_self (pid0 d i) (nVB d); omega
  have hk1 : (r3.item * (IntV.ofInt 2 : I64)).toInt = (ciIdx d c 0 : Int) := by
    rw [hc2]; unfold ciIdx; push_cast; ring
  have hk2 : (r3.item * (IntV.ofInt 2 : I64)).toInt + (IntV.ofInt 1 : I32).toInt =
      (ciIdx d c 1 : Int) := by
    rw [hc2, h1v]; unfold ciIdx; push_cast; ring
  have hz1 : IntV.SFits 32 (idxDInt (V.ci c 0)) := by
    show IntV.SFits 32 (V.seqAt c)
    have hN31 : ((d.N : Nat) : Int) < 2 ^ 31 := by exact_mod_cast hN
    simp only [IntV.SFits]
    omega
  -- lines 114–115: the chunk's sequence and chunk number
  refine load_conv_i32 (dt := d.idxD) (b := d.ci) (v := fun _ => V.ci c 0) (n := ciIdx d c 0)
    hd.idxD_dtype (V.hci hvv c 0 hcNT (by norm_num)) ?_ ?_ hz1 fun y8 hy8 => ?_
  · exact addr_ptr_add d.ci hk1
  · exact span_ci_add hvv hk1 hcNT (by norm_num)
  have hn1 : y8.item.toInt = ((seqOf V c : Nat) : Int) := by
    rw [hy8]; show V.seqAt c = _; unfold seqOf; exact (Int.toNat_of_nonneg hs0).symm
  refine load_conv_i64 (dt := d.idxD) (b := d.ci) (v := fun _ => V.ci c 1) (n := ciIdx d c 1)
    hd.idxD_dtype (V.hci hvv c 1 hcNT (by norm_num)) ?_ ?_ fun y10 hy10 => ?_
  · exact addr_ptr_add2 d.ci hk2
  · exact span_ci_add2 hvv hk2 hcNT (by norm_num)
  have hy10v : y10.item.toInt = ((V.chkAt c).toNat : Int) := by
    rw [hy10]; show V.chkAt c = _; exact (Int.toNat_of_nonneg hk0).symm
  -- lines 116–117: the sequence's start and end
  have hk3 : y8.item.toInt = (cuIdx d (seqOf V c) : Int) := hn1
  have hk4 : y8.item.toInt + (IntV.ofInt 1 : I32).toInt = (cuIdx d (seqOf V c + 1) : Int) := by
    rw [hn1, h1v]; unfold cuIdx; push_cast; ring
  refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := fun _ => V.cu (seqOf V c))
    (n := cuIdx d (seqOf V c)) hd.idxD_dtype (V.hcu hvv (seqOf V c) (by omega)) ?_ ?_
    fun y12 hy12 => ?_
  · exact addr_ptr_add d.cu hk3
  · exact span_cu_add hvv hk3 (by omega)
  refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := fun _ => V.cu (seqOf V c + 1))
    (n := cuIdx d (seqOf V c + 1)) hd.idxD_dtype (V.hcu hvv (seqOf V c + 1) (by omega)) ?_ ?_
    fun y14 hy14 => ?_
  · exact addr_ptr_add2 d.cu hk4
  · exact span_cu_add2 hvv hk4 (by omega)
  obtain ⟨hl0, hlT⟩ := hcuN (seqOf V c) (by omega)
  obtain ⟨hh0, hhT⟩ := hcuN (seqOf V c + 1) (by omega)
  have hmono' := cu_mono V hvv (show seqOf V c ≤ seqOf V c + 1 by omega) (by omega)
  have hbs : y12.item.toInt = ((V.cuAt (seqOf V c)).toNat : Int) := by
    rw [hy12]; show V.cuAt (seqOf V c) = _; exact (Int.toNat_of_nonneg hl0).symm
  have hes : y14.item.toInt = ((V.cuAt (seqOf V c + 1)).toNat : Int) := by
    rw [hy14]; show V.cuAt (seqOf V c + 1) = _; exact (Int.toNat_of_nonneg hh0).symm
  have hTn : (y14.item - y12.item).toInt = (g.Tn : Int) := by
    have hTT := hd.T_le
    rw [IntV.sub_nat hes hbs (by omega) (by omega)]
    show (((V.cuAt (seqOf V c + 1)).toNat - (V.cuAt (seqOf V c)).toNat : Nat) : Int) =
      ((V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat : Int)
    omega
  -- line 118: `NT = tl.cdiv(T, BT)`, unused on this path
  have hT63 : IntV.ofInt 63 = (IntV.ofInt ((63 : Nat) : Int) : I64) := rfl
  have h63v : (IntV.ofInt 63 : I64).toInt = ((63 : Nat) : Int) := by decide
  have h64v : (IntV.ofInt 64 : I64).toInt = ((64 : Nat) : Int) := by decide
  have hTT := hd.T_le
  have hsum63 : (y14.item - y12.item + (IntV.ofInt 63 : I64)).toInt = ((g.Tn + 63 : Nat) : Int) := by
    refine IntV.add_nat hTn h63v ?_
    have : g.Tn ≤ d.T := by
      show (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat ≤ d.T
      omega
    omega
  refine safe_idiv1 (x := (y14.item - y12.item + (IntV.ofInt 63 : I64))) (y := (IntV.ofInt 64 : I64))
    (by rw [hsum63]; omega) (by rw [h64v]; norm_num) fun r15 hr15 => ?_
  have hbos : y12.item.toInt = (g.bos : Int) := hbs
  have hiv : r2.item.toInt = (g.iv : Int) := hv2
  have hih : r6.item.toInt = (g.ih : Int) := hv6
  have hit : y10.item.toInt = (g.it : Int) := hy10v
  have hitg' : r3.item.toInt = (g.itg : Int) := hv3
  -- lines 123–127: the head's base pointers
  have hqh := qh_lt hd hg.ih_lt
  have hdv : 0 < d.HV / d.H := by
    obtain ⟨c0, hc0⟩ := hd.hv_dvd'
    have := hd.H_pos
    have : d.HV / d.H = c0 := by rw [hc0]; exact Nat.mul_div_cancel_left c0 this
    rw [this]
    rcases Nat.eq_zero_or_pos c0 with h | h
    · have := hd.HV_pos; rw [hc0, h] at this; simp at this
    · exact h
  have hdv63 : d.HV / d.H < 2 ^ 63 := lt_of_le_of_lt (Nat.div_le_self _ _) (by omega)
  have hdvv : (IntV.ofNat (d.HV / d.H) : I64).toInt = ((d.HV / d.H : Nat) : Int) :=
    IntV.I64.toInt_ofNat hdv63
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r12 hr12 => ?_
  have hv12 : r12.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr12, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r13 hr13 => ?_
  have hv13 : r13.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr13, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_i64_self ?_
  simp only [Tensor.item, Tensor.scalar]
  refine safe_conv_arange64 (by norm_num [BT]) fun xr hxr => ?_
  refine safe_conv_arange64 (by have := bk_le hd; show d.bk ≤ 2 ^ 31; omega) fun xv hxv => ?_
  have hqp := Buf.ptr_zero_add_int d.q (q_off hd hg hbos hv12)
  have hkp := Buf.ptr_zero_add_int d.k (q_off hd hg hbos hv13)
  have hvp := Buf.ptr_zero_add_int d.v (v_off hd hg hbos hih)
  have hop := Buf.ptr_zero_add_int d.o (v_off hd hg hbos hih)
  have hhp := Buf.ptr_zero_add_int d.h (h_off hd hpre hg hitg' hih)
  have hotl := ot_lanes hd hg hit hxr
  have hmtl := mt_lanes hg hTn hotl
  have hovl := ov_lanes hd hg hiv hxv
  have hl := TailLanes.mk hqp hkp hvp hop hhp hotl hmtl hovl
  -- the loop over `K`
  refine loop_safe hd (fun t ht i_k hik bo bA hO hA => trip_svf hP hd hpre hg hl ht hik hO hA hsv) ?_
  intro st hO hA
  -- lines 160–165: the `g` gate
  refine safe_load_g hd hpre hg hG hl rfl hih hbos fun bg hbg => ?_
  refine safe_conv_f32_self ?_
  refine safe_math (fun i => hP.mathTotal .exp2 .binary32 _) fun Gh hGh => ?_
  refine safe_mul fun bo' hbo' => ?_
  refine safe_sub fun dd hdd => ?_
  refine safe_conv_f32_self ?_
  refine safe_math (fun i => hP.mathTotal .exp2 .binary32 _) fun Wh hWh => ?_
  refine safe_mul fun bA' hbA' => ?_
  obtain ⟨hOG, hAG⟩ := gateG_post hP hd hg hG hO hA hbg (fun i => hGh (i, ()))
    (fun i c => hbo' (i, c, ())) (fun i i' => hdd (i, i', ())) (fun i i' => hWh (i, i', ()))
    (fun i i' => hbA' (i, i', ()))
  -- lines 171–181: the epilogue
  have hV31 : d.V < 2 ^ 31 := by have := hd.V_le; omega
  have hstd32 : Format.Std .binary32 := Or.inr (Or.inr (Or.inl rfl))
  have hstdbf : Format.Std .bfloat16 := Or.inr (Or.inl rfl)
  refine safe_conv_V hV31 ?_
  refine safe_load_v hd hpre hg hl rfl fun bv hbv => ?_
  refine safe_mul fun x1 hx1 => ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun a16 ha16 => ?_
  refine safe_dot (hP.dotTotal cfgBF16 _ _ _) fun Dt hDt => ?_
  refine safe_mul fun x2 hx2 => ?_
  refine safe_addc fun xs hxs => ?_
  refine safe_conv_V hV31 ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun o16 ho16 => ?_
  exact safe_store_o hP hd hpre hg hl rfl hOG hAG hbv (fun i c => hx1 (i, c, ()))
    (fun i k => ha16 (i, k, ())) hDt (fun i c => hx2 (i, c, ())) (fun i c => hxs (i, c, ()))
    (fun i c => ho16 (i, c, ()))


set_option maxHeartbeats 4000000 in
/-- **The `some_none_i64_svf` signature's body is safe.** -/
theorem safe_some_none_i64_svf {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {i : Nat}
    (hi : i < grid0 d * (d.B * d.HV)) (hI : d.idxD = .i64) (hvv : d.varlen = true) (hG : d.useG = true) (hGm : d.useGamma = false) (hsv : d.svf = true) :
    ∀ V : Vv d, Pre d V.m0 → Safe ((launch d).env P) (Rs d) (Wg d (geoOf V i))
      (fun _ m' => Qg V (geoOf V i) (geoOf V i).itg m') V.m0
      ((model d).body ((launch d).ctx i)) := by
  obtain ⟨vl, ug, ugm, sv, B, T, H, HV, K, Vd, bk, sc, idt, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ := d
  dsimp only at hI hG hGm hvv hsv
  subst hI hG hGm hvv hsv
  simp only [model, Translated.Claims.ChunkFwdO.chunk_fwd_kernel_o,
    Translated.Claims.ChunkFwdO.gen_chunk_fwd_kernel_o_some_none_i64_svf, Prog.bind_eq, Bool.false_eq_true, ↓reduceIte]
  set d : Inst := ⟨true, true, false, true, B, T, H, HV, K, Vd, bk, sc, .i64, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ with hdd
  have hvv : d.varlen = true := rfl
  have hG : d.useG = true := rfl
  have hGm : d.useGamma = false := rfl
  have hsv : d.svf = true := rfl
  intro V hpre
  change Vv d at V
  change Pre d V.m0 at hpre
  simp only [tl.program_id, launch_pid0, launch_pid1]
  have hbk := bk_pos hd
  have hX := nVB_pos hd
  have hXeq := nVB_eq d hbk
  have hgrid := hd.grid0_lt
  have hp0lt : pid0 d i < grid0 d := by
    unfold pid0; exact Nat.mod_lt _ (by
      rcases Nat.eq_zero_or_pos (grid0 d) with h | h
      · rw [h] at hi; simp at hi
      · exact h)
  have hp1lt : pid1 d i < d.B * d.HV := Nat.mod_lt _ (Nat.mul_pos hd.B_pos hd.HV_pos)
  have hp0_31 : pid0 d i < 2 ^ 31 := lt_trans hp0lt hgrid
  have hp1_31 : pid1 d i < 2 ^ 31 := by
    have := hd.grid1_lt; have : pid1 d i < 2 ^ 16 := lt_trans hp1lt this
    omega
  have hHV31 : d.HV < 2 ^ 31 := by have := HV_lt16 hd; omega
  have hXlt : (d.V + (d.bk - 1)) / d.bk < 2 ^ 31 := by
    have : nVB d ≤ grid0 d := by
      rw [grid0_eq]
      refine Nat.le_mul_of_pos_right _ ?_
      rcases Nat.eq_zero_or_pos (nCh d) with h | h
      · have := hp0lt; rw [grid0_eq, h] at this; simp at this
      · exact h
    rw [← hXeq]; omega
  rw [← hXeq]
  have hT22 := hd.T_le
  have hB13 := hd.B_le
  have hT31 : d.T < 2 ^ 31 := hd.T_int32
  have hib : pid1 d i / d.HV < d.B := (Nat.div_lt_iff_lt_mul hd.HV_pos).mpr hp1lt
  have hBT64 : BT = 64 := rfl
  have hY : (d.T + (BT - 1)) / BT ≤ 2 ^ 16 := by rw [hBT64]; omega
  have hNT : NTpad d = (d.T + (BT - 1)) / BT := by
    unfold NTpad
    have : d.T + BT - 1 = d.T + (BT - 1) := by simp [BT]
    rw [this]
  have hHVpos := hd.HV_pos
  have hHV63 : d.HV < 2 ^ 63 := lt_trans hHV31 (by norm_num)
  have hHVv : (IntV.ofNat d.HV : I64).toInt = (d.HV : Int) := IntV.I64.toInt_ofNat hHV63
  have hXv : (IntV.ofNat (nVB d) : I64).toInt = (nVB d : Int) :=
    IntV.I64.toInt_ofNat (by rw [hXeq]; omega)
  -- line 99: the program ids
  refine safe_conv_nat hp0_31 fun r1 hr1 => ?_
  refine safe_irem1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r2 hr2 => ?_
  have hv2 : r2.item.toInt = ((pid0 d i % nVB d : Nat) : Int) := by
    rw [hr2, hr1, hXv]; exact (Int.natCast_emod _ _).symm
  refine safe_idiv1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r3 hr3 => ?_
  have hv3 : r3.item.toInt = ((pid0 d i / nVB d : Nat) : Int) := by
    rw [hr3, hr1, hXv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_nat hp1_31 fun r4 hr4 => ?_
  refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r5 hr5 => ?_
  have hv5 : r5.item.toInt = ((pid1 d i / d.HV : Nat) : Int) := by
    rw [hr5, hr4, hHVv]; exact (Int.natCast_ediv _ _).symm
  refine safe_irem1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r6 hr6 => ?_
  have hv6 : r6.item.toInt = ((pid1 d i % d.HV : Nat) : Int) := by
    rw [hr6, hr4, hHVv]; exact (Int.natCast_emod _ _).symm
  have hcNT : pid0 d i / nVB d < d.NT := by
    have := hp0lt; rw [grid0_eq] at this
    exact (Nat.div_lt_iff_lt_mul hX).mpr (by simpa [nCh, hvv, Nat.mul_comm] using this)
  obtain ⟨hs0, hsN, hk0, hkl⟩ := V.tab_rows hvv hcNT
  have hN := hd.N_lt hvv
  have hB1 := hd.varlen_B hvv
  have hcibd := hd.ci_len hvv
  have hcubd := hd.cu_len hvv
  set c := pid0 d i / nVB d with hc
  have hcuN : ∀ a, a ≤ d.N → 0 ≤ V.cuAt a ∧ V.cuAt a ≤ d.T := fun a ha =>
    ⟨(V.tab0 hvv).trans (cu_mono V hvv (Nat.zero_le a) ha),
      (cu_mono V hvv ha le_rfl).trans (V.tab_top hvv)⟩
  have hseq : seqOf V c < d.N := by unfold seqOf; omega
  have hgeo : geoOf V i = Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV) c (V.chkAt c).toNat
      (V.cuAt (seqOf V c)).toNat (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat := by
    simp [geoOf, hvv, hc]
  have hg := geoOf_ok hd V hi
  rw [hgeo] at hg
  rw [hgeo]
  set g : Geo := Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV) c (V.chkAt c).toNat
      (V.cuAt (seqOf V c)).toNat (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat with hgdef
  have h2v : (IntV.ofInt 2 : I64).toInt = ((2 : Nat) : Int) := by decide
  have h1v : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := by decide
  have hc2 : (r3.item * (IntV.ofInt 2 : I64)).toInt = ((c * 2 : Nat) : Int) := by
    refine IntV.mul_nat hv3 h2v ?_
    have := hp0_31; have := Nat.div_le_self (pid0 d i) (nVB d); omega
  have hk1 : (r3.item * (IntV.ofInt 2 : I64)).toInt = (ciIdx d c 0 : Int) := by
    rw [hc2]; unfold ciIdx; push_cast; ring
  have hk2 : (r3.item * (IntV.ofInt 2 : I64)).toInt + (IntV.ofInt 1 : I32).toInt =
      (ciIdx d c 1 : Int) := by
    rw [hc2, h1v]; unfold ciIdx; push_cast; ring
  have hz1 : IntV.SFits 32 (idxDInt (V.ci c 0)) := by
    show IntV.SFits 32 (V.seqAt c)
    have hN31 : ((d.N : Nat) : Int) < 2 ^ 31 := by exact_mod_cast hN
    simp only [IntV.SFits]
    omega
  -- lines 114–115: the chunk's sequence and chunk number
  refine load_conv_i32 (dt := d.idxD) (b := d.ci) (v := fun _ => V.ci c 0) (n := ciIdx d c 0)
    hd.idxD_dtype (V.hci hvv c 0 hcNT (by norm_num)) ?_ ?_ hz1 fun y8 hy8 => ?_
  · exact addr_ptr_add d.ci hk1
  · exact span_ci_add hvv hk1 hcNT (by norm_num)
  have hn1 : y8.item.toInt = ((seqOf V c : Nat) : Int) := by
    rw [hy8]; show V.seqAt c = _; unfold seqOf; exact (Int.toNat_of_nonneg hs0).symm
  refine load_conv_i64 (dt := d.idxD) (b := d.ci) (v := fun _ => V.ci c 1) (n := ciIdx d c 1)
    hd.idxD_dtype (V.hci hvv c 1 hcNT (by norm_num)) ?_ ?_ fun y10 hy10 => ?_
  · exact addr_ptr_add2 d.ci hk2
  · exact span_ci_add2 hvv hk2 hcNT (by norm_num)
  have hy10v : y10.item.toInt = ((V.chkAt c).toNat : Int) := by
    rw [hy10]; show V.chkAt c = _; exact (Int.toNat_of_nonneg hk0).symm
  -- lines 116–117: the sequence's start and end
  have hk3 : y8.item.toInt = (cuIdx d (seqOf V c) : Int) := hn1
  have hk4 : y8.item.toInt + (IntV.ofInt 1 : I32).toInt = (cuIdx d (seqOf V c + 1) : Int) := by
    rw [hn1, h1v]; unfold cuIdx; push_cast; ring
  refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := fun _ => V.cu (seqOf V c))
    (n := cuIdx d (seqOf V c)) hd.idxD_dtype (V.hcu hvv (seqOf V c) (by omega)) ?_ ?_
    fun y12 hy12 => ?_
  · exact addr_ptr_add d.cu hk3
  · exact span_cu_add hvv hk3 (by omega)
  refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := fun _ => V.cu (seqOf V c + 1))
    (n := cuIdx d (seqOf V c + 1)) hd.idxD_dtype (V.hcu hvv (seqOf V c + 1) (by omega)) ?_ ?_
    fun y14 hy14 => ?_
  · exact addr_ptr_add2 d.cu hk4
  · exact span_cu_add2 hvv hk4 (by omega)
  obtain ⟨hl0, hlT⟩ := hcuN (seqOf V c) (by omega)
  obtain ⟨hh0, hhT⟩ := hcuN (seqOf V c + 1) (by omega)
  have hmono' := cu_mono V hvv (show seqOf V c ≤ seqOf V c + 1 by omega) (by omega)
  have hbs : y12.item.toInt = ((V.cuAt (seqOf V c)).toNat : Int) := by
    rw [hy12]; show V.cuAt (seqOf V c) = _; exact (Int.toNat_of_nonneg hl0).symm
  have hes : y14.item.toInt = ((V.cuAt (seqOf V c + 1)).toNat : Int) := by
    rw [hy14]; show V.cuAt (seqOf V c + 1) = _; exact (Int.toNat_of_nonneg hh0).symm
  have hTn : (y14.item - y12.item).toInt = (g.Tn : Int) := by
    have hTT := hd.T_le
    rw [IntV.sub_nat hes hbs (by omega) (by omega)]
    show (((V.cuAt (seqOf V c + 1)).toNat - (V.cuAt (seqOf V c)).toNat : Nat) : Int) =
      ((V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat : Int)
    omega
  -- line 118: `NT = tl.cdiv(T, BT)`, unused on this path
  have hT63 : IntV.ofInt 63 = (IntV.ofInt ((63 : Nat) : Int) : I64) := rfl
  have h63v : (IntV.ofInt 63 : I64).toInt = ((63 : Nat) : Int) := by decide
  have h64v : (IntV.ofInt 64 : I64).toInt = ((64 : Nat) : Int) := by decide
  have hTT := hd.T_le
  have hsum63 : (y14.item - y12.item + (IntV.ofInt 63 : I64)).toInt = ((g.Tn + 63 : Nat) : Int) := by
    refine IntV.add_nat hTn h63v ?_
    have : g.Tn ≤ d.T := by
      show (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat ≤ d.T
      omega
    omega
  refine safe_idiv1 (x := (y14.item - y12.item + (IntV.ofInt 63 : I64))) (y := (IntV.ofInt 64 : I64))
    (by rw [hsum63]; omega) (by rw [h64v]; norm_num) fun r15 hr15 => ?_
  have hbos : y12.item.toInt = (g.bos : Int) := hbs
  have hiv : r2.item.toInt = (g.iv : Int) := hv2
  have hih : r6.item.toInt = (g.ih : Int) := hv6
  have hit : y10.item.toInt = (g.it : Int) := hy10v
  have hitg' : r3.item.toInt = (g.itg : Int) := hv3
  -- lines 123–127: the head's base pointers
  have hqh := qh_lt hd hg.ih_lt
  have hdv : 0 < d.HV / d.H := by
    obtain ⟨c0, hc0⟩ := hd.hv_dvd'
    have := hd.H_pos
    have : d.HV / d.H = c0 := by rw [hc0]; exact Nat.mul_div_cancel_left c0 this
    rw [this]
    rcases Nat.eq_zero_or_pos c0 with h | h
    · have := hd.HV_pos; rw [hc0, h] at this; simp at this
    · exact h
  have hdv63 : d.HV / d.H < 2 ^ 63 := lt_of_le_of_lt (Nat.div_le_self _ _) (by omega)
  have hdvv : (IntV.ofNat (d.HV / d.H) : I64).toInt = ((d.HV / d.H : Nat) : Int) :=
    IntV.I64.toInt_ofNat hdv63
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r12 hr12 => ?_
  have hv12 : r12.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr12, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r13 hr13 => ?_
  have hv13 : r13.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr13, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_i64_self ?_
  simp only [Tensor.item, Tensor.scalar]
  refine safe_conv_arange64 (by norm_num [BT]) fun xr hxr => ?_
  refine safe_conv_arange64 (by have := bk_le hd; show d.bk ≤ 2 ^ 31; omega) fun xv hxv => ?_
  have hqp := Buf.ptr_zero_add_int d.q (q_off hd hg hbos hv12)
  have hkp := Buf.ptr_zero_add_int d.k (q_off hd hg hbos hv13)
  have hvp := Buf.ptr_zero_add_int d.v (v_off hd hg hbos hih)
  have hop := Buf.ptr_zero_add_int d.o (v_off hd hg hbos hih)
  have hhp := Buf.ptr_zero_add_int d.h (h_off hd hpre hg hitg' hih)
  have hotl := ot_lanes hd hg hit hxr
  have hmtl := mt_lanes hg hTn hotl
  have hovl := ov_lanes hd hg hiv hxv
  have hl := TailLanes.mk hqp hkp hvp hop hhp hotl hmtl hovl
  -- the loop over `K`
  refine loop_safe hd (fun t ht i_k hik bo bA hO hA => trip_svf hP hd hpre hg hl ht hik hO hA hsv) ?_
  intro st hO hA
  -- lines 160–165: the `g` gate
  refine safe_load_g hd hpre hg hG hl rfl hih hbos fun bg hbg => ?_
  refine safe_conv_f32_self ?_
  refine safe_math (fun i => hP.mathTotal .exp2 .binary32 _) fun Gh hGh => ?_
  refine safe_mul fun bo' hbo' => ?_
  refine safe_sub fun dd hdd => ?_
  refine safe_conv_f32_self ?_
  refine safe_math (fun i => hP.mathTotal .exp2 .binary32 _) fun Wh hWh => ?_
  refine safe_mul fun bA' hbA' => ?_
  obtain ⟨hOG, hAG⟩ := gateG_post hP hd hg hG hO hA hbg (fun i => hGh (i, ()))
    (fun i c => hbo' (i, c, ())) (fun i i' => hdd (i, i', ())) (fun i i' => hWh (i, i', ()))
    (fun i i' => hbA' (i, i', ()))
  -- lines 171–181: the epilogue
  have hV31 : d.V < 2 ^ 31 := by have := hd.V_le; omega
  have hstd32 : Format.Std .binary32 := Or.inr (Or.inr (Or.inl rfl))
  have hstdbf : Format.Std .bfloat16 := Or.inr (Or.inl rfl)
  refine safe_conv_V hV31 ?_
  refine safe_load_v hd hpre hg hl rfl fun bv hbv => ?_
  refine safe_mul fun x1 hx1 => ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun a16 ha16 => ?_
  refine safe_dot (hP.dotTotal cfgBF16 _ _ _) fun Dt hDt => ?_
  refine safe_mul fun x2 hx2 => ?_
  refine safe_addc fun xs hxs => ?_
  refine safe_conv_V hV31 ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun o16 ho16 => ?_
  exact safe_store_o hP hd hpre hg hl rfl hOG hAG hbv (fun i c => hx1 (i, c, ()))
    (fun i k => ha16 (i, k, ())) hDt (fun i c => hx2 (i, c, ())) (fun i c => hxs (i, c, ()))
    (fun i c => ho16 (i, c, ()))


set_option maxHeartbeats 4000000 in
/-- **The `some_none_none_no_svf` signature's body is safe.** -/
theorem safe_some_none_none_no_svf {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {i : Nat}
    (hi : i < grid0 d * (d.B * d.HV)) (hvv : d.varlen = false) (hG : d.useG = true) (hGm : d.useGamma = false) (hsv : d.svf = false) :
    ∀ V : Vv d, Pre d V.m0 → Safe ((launch d).env P) (Rs d) (Wg d (geoOf V i))
      (fun _ m' => Qg V (geoOf V i) (geoOf V i).itg m') V.m0
      ((model d).body ((launch d).ctx i)) := by
  intro V hpre
  rw [model_some_none_none_no_svf hG hGm hvv hsv]
  simp only [Translated.Claims.ChunkFwdO.gen_chunk_fwd_kernel_o_some_none_none_no_svf, Prog.bind_eq, tl.program_id, launch_pid0, launch_pid1]
  have hbk := bk_pos hd
  have hX := nVB_pos hd
  have hXeq := nVB_eq d hbk
  have hgrid := hd.grid0_lt
  have hp0lt : pid0 d i < grid0 d := by
    unfold pid0; exact Nat.mod_lt _ (by
      rcases Nat.eq_zero_or_pos (grid0 d) with h | h
      · rw [h] at hi; simp at hi
      · exact h)
  have hp1lt : pid1 d i < d.B * d.HV := Nat.mod_lt _ (Nat.mul_pos hd.B_pos hd.HV_pos)
  have hp0_31 : pid0 d i < 2 ^ 31 := lt_trans hp0lt hgrid
  have hp1_31 : pid1 d i < 2 ^ 31 := by
    have := hd.grid1_lt; have : pid1 d i < 2 ^ 16 := lt_trans hp1lt this
    omega
  have hHV31 : d.HV < 2 ^ 31 := by have := HV_lt16 hd; omega
  have hXlt : (d.V + (d.bk - 1)) / d.bk < 2 ^ 31 := by
    have : nVB d ≤ grid0 d := by
      rw [grid0_eq]
      refine Nat.le_mul_of_pos_right _ ?_
      rcases Nat.eq_zero_or_pos (nCh d) with h | h
      · have := hp0lt; rw [grid0_eq, h] at this; simp at this
      · exact h
    rw [← hXeq]; omega
  rw [← hXeq]
  have hT22 := hd.T_le
  have hB13 := hd.B_le
  have hT31 : d.T < 2 ^ 31 := hd.T_int32
  have hib : pid1 d i / d.HV < d.B := (Nat.div_lt_iff_lt_mul hd.HV_pos).mpr hp1lt
  have hBT64 : BT = 64 := rfl
  have hY : (d.T + (BT - 1)) / BT ≤ 2 ^ 16 := by rw [hBT64]; omega
  have hNT : NTpad d = (d.T + (BT - 1)) / BT := by
    unfold NTpad
    have : d.T + BT - 1 = d.T + (BT - 1) := by simp [BT]
    rw [this]
  have hHVpos := hd.HV_pos
  have hHV63 : d.HV < 2 ^ 63 := lt_trans hHV31 (by norm_num)
  have hHVv : (IntV.ofNat d.HV : I64).toInt = (d.HV : Int) := IntV.I64.toInt_ofNat hHV63
  have hXv : (IntV.ofNat (nVB d) : I64).toInt = (nVB d : Int) :=
    IntV.I64.toInt_ofNat (by rw [hXeq]; omega)
  -- line 99: the program ids
  refine safe_conv_nat hp0_31 fun r1 hr1 => ?_
  refine safe_irem1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r2 hr2 => ?_
  have hv2 : r2.item.toInt = ((pid0 d i % nVB d : Nat) : Int) := by
    rw [hr2, hr1, hXv]; exact (Int.natCast_emod _ _).symm
  refine safe_idiv1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r3 hr3 => ?_
  have hv3 : r3.item.toInt = ((pid0 d i / nVB d : Nat) : Int) := by
    rw [hr3, hr1, hXv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_nat hp1_31 fun r4 hr4 => ?_
  refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r5 hr5 => ?_
  have hv5 : r5.item.toInt = ((pid1 d i / d.HV : Nat) : Int) := by
    rw [hr5, hr4, hHVv]; exact (Int.natCast_ediv _ _).symm
  refine safe_irem1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r6 hr6 => ?_
  have hv6 : r6.item.toInt = ((pid1 d i % d.HV : Nat) : Int) := by
    rw [hr6, hr4, hHVv]; exact (Int.natCast_emod _ _).symm
  have hcN : pid0 d i / nVB d < NTpad d := (Nat.div_lt_iff_lt_mul hX).mpr (by
    have := hp0lt; rw [grid0_eq] at this
    simpa [nCh, hvv, Nat.mul_comm] using this)
  have hg := geoOf_ok hd V hi
  have hgeo : geoOf V i = Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV)
      (pid1 d i / d.HV * NTpad d + pid0 d i / nVB d) (pid0 d i / nVB d)
      (pid1 d i / d.HV * d.T) d.T := by simp [geoOf, hvv]
  rw [hgeo] at hg
  rw [hgeo]
  set g : Geo := Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV)
      (pid1 d i / d.HV * NTpad d + pid0 d i / nVB d) (pid0 d i / nVB d)
      (pid1 d i / d.HV * d.T) d.T with hgdef
  -- line 117: `NT = tl.cdiv(T, BT)`
  have hTv : (IntV.ofNat d.T : I32).toInt = (d.T : Int) := IntV.I32.toInt_ofNat hT31
  have h63 : (IntV.ofInt 63 : I32).toInt = ((63 : Nat) : Int) := by decide
  have h64 : (IntV.ofInt 64 : I32).toInt = ((64 : Nat) : Int) := by decide
  have hsum63 : (IntV.ofNat d.T + IntV.ofInt 63 : I32).toInt = ((d.T + 63 : Nat) : Int) :=
    IntV.I32.add_nat hTv h63 (by omega)
  refine safe_idiv1 (x := (IntV.ofNat d.T + IntV.ofInt 63 : I32)) (y := (IntV.ofInt 64 : I32))
    (by rw [hsum63]; omega) (by rw [h64]; norm_num) fun r7 hr7 => ?_
  have hv7 : r7.item.toInt = ((NTpad d : Nat) : Int) := by
    rw [hr7, hsum63, h64, hNT]
    simp only [BT]
    rw [← Int.natCast_ediv]
  refine safe_conv_item fun r8 hr8 => ?_
  have hv8 : r8.item.toInt = ((NTpad d : Nat) : Int) := by rw [hr8, hv7]
  refine safe_conv_nat hT31 fun r9 hr9 => ?_
  refine safe_conv_nat hT31 fun r10 hr10 => ?_
  refine safe_conv_nat hT31 fun r11 hr11 => ?_
  have hbT : (r5.item * r9.item).toInt = ((pid1 d i / d.HV * d.T : Nat) : Int) := by
    refine IntV.mul_nat hv5 hr9 ?_
    have : pid1 d i / d.HV * d.T ≤ 8192 * 2 ^ 22 := Nat.mul_le_mul (by omega) (by omega)
    omega
  have hiT : (r5.item * r8.item).toInt = ((pid1 d i / d.HV * NTpad d : Nat) : Int) := by
    refine IntV.mul_nat hv5 hv8 ?_
    have : pid1 d i / d.HV * NTpad d ≤ 8192 * 2 ^ 16 := by
      rw [hNT]; exact Nat.mul_le_mul (by omega) hY
    omega
  have hitg : (r5.item * r8.item + r3.item).toInt =
      ((pid1 d i / d.HV * NTpad d + pid0 d i / nVB d : Nat) : Int) := by
    refine IntV.add_nat hiT hv3 ?_
    have h1 : pid1 d i / d.HV * NTpad d ≤ 8192 * 2 ^ 16 := by
      rw [hNT]; exact Nat.mul_le_mul (by omega) hY
    have h2 : pid0 d i / nVB d < NTpad d := hcN
    rw [hNT] at h2
    have := Nat.div_le_self (pid0 d i) (nVB d)
    omega
  have hbos : (r5.item * r9.item).toInt = (g.bos : Int) := hbT
  have hiv : r2.item.toInt = (g.iv : Int) := hv2
  have hih : r6.item.toInt = (g.ih : Int) := hv6
  have hit : r3.item.toInt = (g.it : Int) := hv3
  have hitg' : (r5.item * r8.item + r3.item).toInt = (g.itg : Int) := hitg
  -- lines 123–127: the head's base pointers
  have hqh := qh_lt hd hg.ih_lt
  have hdv : 0 < d.HV / d.H := by
    obtain ⟨c0, hc0⟩ := hd.hv_dvd'
    have := hd.H_pos
    have : d.HV / d.H = c0 := by rw [hc0]; exact Nat.mul_div_cancel_left c0 this
    rw [this]
    rcases Nat.eq_zero_or_pos c0 with h | h
    · have := hd.HV_pos; rw [hc0, h] at this; simp at this
    · exact h
  have hdv63 : d.HV / d.H < 2 ^ 63 := lt_of_le_of_lt (Nat.div_le_self _ _) (by omega)
  have hdvv : (IntV.ofNat (d.HV / d.H) : I64).toInt = ((d.HV / d.H : Nat) : Int) :=
    IntV.I64.toInt_ofNat hdv63
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r12 hr12 => ?_
  have hv12 : r12.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr12, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r13 hr13 => ?_
  have hv13 : r13.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr13, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_i64_self ?_
  simp only [Tensor.item, Tensor.scalar]
  refine safe_conv_arange64 (by norm_num [BT]) fun xr hxr => ?_
  refine safe_conv_nat hT31 fun r16 hr16 => ?_
  refine safe_conv_arange64 (by have := bk_le hd; show d.bk ≤ 2 ^ 31; omega) fun xv hxv => ?_
  have hTn : r16.item.toInt = (g.Tn : Int) := hr16
  have hqp := Buf.ptr_zero_add_int d.q (q_off hd hg hbos hv12)
  have hkp := Buf.ptr_zero_add_int d.k (q_off hd hg hbos hv13)
  have hvp := Buf.ptr_zero_add_int d.v (v_off hd hg hbos hih)
  have hop := Buf.ptr_zero_add_int d.o (v_off hd hg hbos hih)
  have hhp := Buf.ptr_zero_add_int d.h (h_off hd hpre hg hitg' hih)
  have hotl := ot_lanes hd hg hit hxr
  have hmtl := mt_lanes hg hTn hotl
  have hovl := ov_lanes hd hg hiv hxv
  have hl := TailLanes.mk hqp hkp hvp hop hhp hotl hmtl hovl
  -- the loop over `K`
  refine loop_safe hd (fun t ht i_k hik bo bA hO hA => trip_nosvf hP hd hpre hg hl ht hik hO hA hsv) ?_
  intro st hO hA
  -- lines 160–165: the `g` gate
  refine safe_load_g hd hpre hg hG hl rfl hih hbos fun bg hbg => ?_
  refine safe_conv_f32_self ?_
  refine safe_math (fun i => hP.mathTotal .exp2 .binary32 _) fun Gh hGh => ?_
  refine safe_mul fun bo' hbo' => ?_
  refine safe_sub fun dd hdd => ?_
  refine safe_conv_f32_self ?_
  refine safe_math (fun i => hP.mathTotal .exp2 .binary32 _) fun Wh hWh => ?_
  refine safe_mul fun bA' hbA' => ?_
  obtain ⟨hOG, hAG⟩ := gateG_post hP hd hg hG hO hA hbg (fun i => hGh (i, ()))
    (fun i c => hbo' (i, c, ())) (fun i i' => hdd (i, i', ())) (fun i i' => hWh (i, i', ()))
    (fun i i' => hbA' (i, i', ()))
  -- lines 171–181: the epilogue
  have hV31 : d.V < 2 ^ 31 := by have := hd.V_le; omega
  have hstd32 : Format.Std .binary32 := Or.inr (Or.inr (Or.inl rfl))
  have hstdbf : Format.Std .bfloat16 := Or.inr (Or.inl rfl)
  refine safe_conv_V hV31 ?_
  refine safe_load_v hd hpre hg hl rfl fun bv hbv => ?_
  refine safe_mul fun x1 hx1 => ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun a16 ha16 => ?_
  refine safe_dot (hP.dotTotal cfgBF16 _ _ _) fun Dt hDt => ?_
  refine safe_mul fun x2 hx2 => ?_
  refine safe_addc fun xs hxs => ?_
  refine safe_conv_V hV31 ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun o16 ho16 => ?_
  exact safe_store_o hP hd hpre hg hl rfl hOG hAG hbv (fun i c => hx1 (i, c, ()))
    (fun i k => ha16 (i, k, ())) hDt (fun i c => hx2 (i, c, ())) (fun i c => hxs (i, c, ()))
    (fun i c => ho16 (i, c, ()))


set_option maxHeartbeats 4000000 in
/-- **The `some_none_i32_no_svf` signature's body is safe.** -/
theorem safe_some_none_i32_no_svf {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {i : Nat}
    (hi : i < grid0 d * (d.B * d.HV)) (hI : d.idxD = .i32) (hvv : d.varlen = true) (hG : d.useG = true) (hGm : d.useGamma = false) (hsv : d.svf = false) :
    ∀ V : Vv d, Pre d V.m0 → Safe ((launch d).env P) (Rs d) (Wg d (geoOf V i))
      (fun _ m' => Qg V (geoOf V i) (geoOf V i).itg m') V.m0
      ((model d).body ((launch d).ctx i)) := by
  obtain ⟨vl, ug, ugm, sv, B, T, H, HV, K, Vd, bk, sc, idt, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ := d
  dsimp only at hI hG hGm hvv hsv
  subst hI hG hGm hvv hsv
  simp only [model, Translated.Claims.ChunkFwdO.chunk_fwd_kernel_o,
    Translated.Claims.ChunkFwdO.gen_chunk_fwd_kernel_o_some_none_i32_no_svf, Prog.bind_eq, Bool.false_eq_true, ↓reduceIte]
  set d : Inst := ⟨true, true, false, false, B, T, H, HV, K, Vd, bk, sc, .i32, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ with hdd
  have hvv : d.varlen = true := rfl
  have hG : d.useG = true := rfl
  have hGm : d.useGamma = false := rfl
  have hsv : d.svf = false := rfl
  intro V hpre
  change Vv d at V
  change Pre d V.m0 at hpre
  simp only [tl.program_id, launch_pid0, launch_pid1]
  have hbk := bk_pos hd
  have hX := nVB_pos hd
  have hXeq := nVB_eq d hbk
  have hgrid := hd.grid0_lt
  have hp0lt : pid0 d i < grid0 d := by
    unfold pid0; exact Nat.mod_lt _ (by
      rcases Nat.eq_zero_or_pos (grid0 d) with h | h
      · rw [h] at hi; simp at hi
      · exact h)
  have hp1lt : pid1 d i < d.B * d.HV := Nat.mod_lt _ (Nat.mul_pos hd.B_pos hd.HV_pos)
  have hp0_31 : pid0 d i < 2 ^ 31 := lt_trans hp0lt hgrid
  have hp1_31 : pid1 d i < 2 ^ 31 := by
    have := hd.grid1_lt; have : pid1 d i < 2 ^ 16 := lt_trans hp1lt this
    omega
  have hHV31 : d.HV < 2 ^ 31 := by have := HV_lt16 hd; omega
  have hXlt : (d.V + (d.bk - 1)) / d.bk < 2 ^ 31 := by
    have : nVB d ≤ grid0 d := by
      rw [grid0_eq]
      refine Nat.le_mul_of_pos_right _ ?_
      rcases Nat.eq_zero_or_pos (nCh d) with h | h
      · have := hp0lt; rw [grid0_eq, h] at this; simp at this
      · exact h
    rw [← hXeq]; omega
  rw [← hXeq]
  have hT22 := hd.T_le
  have hB13 := hd.B_le
  have hT31 : d.T < 2 ^ 31 := hd.T_int32
  have hib : pid1 d i / d.HV < d.B := (Nat.div_lt_iff_lt_mul hd.HV_pos).mpr hp1lt
  have hBT64 : BT = 64 := rfl
  have hY : (d.T + (BT - 1)) / BT ≤ 2 ^ 16 := by rw [hBT64]; omega
  have hNT : NTpad d = (d.T + (BT - 1)) / BT := by
    unfold NTpad
    have : d.T + BT - 1 = d.T + (BT - 1) := by simp [BT]
    rw [this]
  have hHVpos := hd.HV_pos
  have hHV63 : d.HV < 2 ^ 63 := lt_trans hHV31 (by norm_num)
  have hHVv : (IntV.ofNat d.HV : I64).toInt = (d.HV : Int) := IntV.I64.toInt_ofNat hHV63
  have hXv : (IntV.ofNat (nVB d) : I64).toInt = (nVB d : Int) :=
    IntV.I64.toInt_ofNat (by rw [hXeq]; omega)
  -- line 99: the program ids
  refine safe_conv_nat hp0_31 fun r1 hr1 => ?_
  refine safe_irem1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r2 hr2 => ?_
  have hv2 : r2.item.toInt = ((pid0 d i % nVB d : Nat) : Int) := by
    rw [hr2, hr1, hXv]; exact (Int.natCast_emod _ _).symm
  refine safe_idiv1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r3 hr3 => ?_
  have hv3 : r3.item.toInt = ((pid0 d i / nVB d : Nat) : Int) := by
    rw [hr3, hr1, hXv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_nat hp1_31 fun r4 hr4 => ?_
  refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r5 hr5 => ?_
  have hv5 : r5.item.toInt = ((pid1 d i / d.HV : Nat) : Int) := by
    rw [hr5, hr4, hHVv]; exact (Int.natCast_ediv _ _).symm
  refine safe_irem1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r6 hr6 => ?_
  have hv6 : r6.item.toInt = ((pid1 d i % d.HV : Nat) : Int) := by
    rw [hr6, hr4, hHVv]; exact (Int.natCast_emod _ _).symm
  have hcNT : pid0 d i / nVB d < d.NT := by
    have := hp0lt; rw [grid0_eq] at this
    exact (Nat.div_lt_iff_lt_mul hX).mpr (by simpa [nCh, hvv, Nat.mul_comm] using this)
  obtain ⟨hs0, hsN, hk0, hkl⟩ := V.tab_rows hvv hcNT
  have hN := hd.N_lt hvv
  have hB1 := hd.varlen_B hvv
  have hcibd := hd.ci_len hvv
  have hcubd := hd.cu_len hvv
  set c := pid0 d i / nVB d with hc
  have hcuN : ∀ a, a ≤ d.N → 0 ≤ V.cuAt a ∧ V.cuAt a ≤ d.T := fun a ha =>
    ⟨(V.tab0 hvv).trans (cu_mono V hvv (Nat.zero_le a) ha),
      (cu_mono V hvv ha le_rfl).trans (V.tab_top hvv)⟩
  have hseq : seqOf V c < d.N := by unfold seqOf; omega
  have hgeo : geoOf V i = Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV) c (V.chkAt c).toNat
      (V.cuAt (seqOf V c)).toNat (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat := by
    simp [geoOf, hvv, hc]
  have hg := geoOf_ok hd V hi
  rw [hgeo] at hg
  rw [hgeo]
  set g : Geo := Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV) c (V.chkAt c).toNat
      (V.cuAt (seqOf V c)).toNat (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat with hgdef
  have h2v : (IntV.ofInt 2 : I64).toInt = ((2 : Nat) : Int) := by decide
  have h1v : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := by decide
  have hc2 : (r3.item * (IntV.ofInt 2 : I64)).toInt = ((c * 2 : Nat) : Int) := by
    refine IntV.mul_nat hv3 h2v ?_
    have := hp0_31; have := Nat.div_le_self (pid0 d i) (nVB d); omega
  have hk1 : (r3.item * (IntV.ofInt 2 : I64)).toInt = (ciIdx d c 0 : Int) := by
    rw [hc2]; unfold ciIdx; push_cast; ring
  have hk2 : (r3.item * (IntV.ofInt 2 : I64)).toInt + (IntV.ofInt 1 : I32).toInt =
      (ciIdx d c 1 : Int) := by
    rw [hc2, h1v]; unfold ciIdx; push_cast; ring
  have hz1 : IntV.SFits 32 (idxDInt (V.ci c 0)) := by
    show IntV.SFits 32 (V.seqAt c)
    have hN31 : ((d.N : Nat) : Int) < 2 ^ 31 := by exact_mod_cast hN
    simp only [IntV.SFits]
    omega
  -- lines 114–115: the chunk's sequence and chunk number
  refine load_conv_i32 (dt := d.idxD) (b := d.ci) (v := fun _ => V.ci c 0) (n := ciIdx d c 0)
    hd.idxD_dtype (V.hci hvv c 0 hcNT (by norm_num)) ?_ ?_ hz1 fun y8 hy8 => ?_
  · exact addr_ptr_add d.ci hk1
  · exact span_ci_add hvv hk1 hcNT (by norm_num)
  have hn1 : y8.item.toInt = ((seqOf V c : Nat) : Int) := by
    rw [hy8]; show V.seqAt c = _; unfold seqOf; exact (Int.toNat_of_nonneg hs0).symm
  refine load_conv_i64 (dt := d.idxD) (b := d.ci) (v := fun _ => V.ci c 1) (n := ciIdx d c 1)
    hd.idxD_dtype (V.hci hvv c 1 hcNT (by norm_num)) ?_ ?_ fun y10 hy10 => ?_
  · exact addr_ptr_add2 d.ci hk2
  · exact span_ci_add2 hvv hk2 hcNT (by norm_num)
  have hy10v : y10.item.toInt = ((V.chkAt c).toNat : Int) := by
    rw [hy10]; show V.chkAt c = _; exact (Int.toNat_of_nonneg hk0).symm
  -- lines 116–117: the sequence's start and end
  have hk3 : y8.item.toInt = (cuIdx d (seqOf V c) : Int) := hn1
  have hk4 : y8.item.toInt + (IntV.ofInt 1 : I32).toInt = (cuIdx d (seqOf V c + 1) : Int) := by
    rw [hn1, h1v]; unfold cuIdx; push_cast; ring
  refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := fun _ => V.cu (seqOf V c))
    (n := cuIdx d (seqOf V c)) hd.idxD_dtype (V.hcu hvv (seqOf V c) (by omega)) ?_ ?_
    fun y12 hy12 => ?_
  · exact addr_ptr_add d.cu hk3
  · exact span_cu_add hvv hk3 (by omega)
  refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := fun _ => V.cu (seqOf V c + 1))
    (n := cuIdx d (seqOf V c + 1)) hd.idxD_dtype (V.hcu hvv (seqOf V c + 1) (by omega)) ?_ ?_
    fun y14 hy14 => ?_
  · exact addr_ptr_add2 d.cu hk4
  · exact span_cu_add2 hvv hk4 (by omega)
  obtain ⟨hl0, hlT⟩ := hcuN (seqOf V c) (by omega)
  obtain ⟨hh0, hhT⟩ := hcuN (seqOf V c + 1) (by omega)
  have hmono' := cu_mono V hvv (show seqOf V c ≤ seqOf V c + 1 by omega) (by omega)
  have hbs : y12.item.toInt = ((V.cuAt (seqOf V c)).toNat : Int) := by
    rw [hy12]; show V.cuAt (seqOf V c) = _; exact (Int.toNat_of_nonneg hl0).symm
  have hes : y14.item.toInt = ((V.cuAt (seqOf V c + 1)).toNat : Int) := by
    rw [hy14]; show V.cuAt (seqOf V c + 1) = _; exact (Int.toNat_of_nonneg hh0).symm
  have hTn : (y14.item - y12.item).toInt = (g.Tn : Int) := by
    have hTT := hd.T_le
    rw [IntV.sub_nat hes hbs (by omega) (by omega)]
    show (((V.cuAt (seqOf V c + 1)).toNat - (V.cuAt (seqOf V c)).toNat : Nat) : Int) =
      ((V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat : Int)
    omega
  -- line 118: `NT = tl.cdiv(T, BT)`, unused on this path
  have hT63 : IntV.ofInt 63 = (IntV.ofInt ((63 : Nat) : Int) : I64) := rfl
  have h63v : (IntV.ofInt 63 : I64).toInt = ((63 : Nat) : Int) := by decide
  have h64v : (IntV.ofInt 64 : I64).toInt = ((64 : Nat) : Int) := by decide
  have hTT := hd.T_le
  have hsum63 : (y14.item - y12.item + (IntV.ofInt 63 : I64)).toInt = ((g.Tn + 63 : Nat) : Int) := by
    refine IntV.add_nat hTn h63v ?_
    have : g.Tn ≤ d.T := by
      show (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat ≤ d.T
      omega
    omega
  refine safe_idiv1 (x := (y14.item - y12.item + (IntV.ofInt 63 : I64))) (y := (IntV.ofInt 64 : I64))
    (by rw [hsum63]; omega) (by rw [h64v]; norm_num) fun r15 hr15 => ?_
  have hbos : y12.item.toInt = (g.bos : Int) := hbs
  have hiv : r2.item.toInt = (g.iv : Int) := hv2
  have hih : r6.item.toInt = (g.ih : Int) := hv6
  have hit : y10.item.toInt = (g.it : Int) := hy10v
  have hitg' : r3.item.toInt = (g.itg : Int) := hv3
  -- lines 123–127: the head's base pointers
  have hqh := qh_lt hd hg.ih_lt
  have hdv : 0 < d.HV / d.H := by
    obtain ⟨c0, hc0⟩ := hd.hv_dvd'
    have := hd.H_pos
    have : d.HV / d.H = c0 := by rw [hc0]; exact Nat.mul_div_cancel_left c0 this
    rw [this]
    rcases Nat.eq_zero_or_pos c0 with h | h
    · have := hd.HV_pos; rw [hc0, h] at this; simp at this
    · exact h
  have hdv63 : d.HV / d.H < 2 ^ 63 := lt_of_le_of_lt (Nat.div_le_self _ _) (by omega)
  have hdvv : (IntV.ofNat (d.HV / d.H) : I64).toInt = ((d.HV / d.H : Nat) : Int) :=
    IntV.I64.toInt_ofNat hdv63
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r12 hr12 => ?_
  have hv12 : r12.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr12, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r13 hr13 => ?_
  have hv13 : r13.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr13, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_i64_self ?_
  simp only [Tensor.item, Tensor.scalar]
  refine safe_conv_arange64 (by norm_num [BT]) fun xr hxr => ?_
  refine safe_conv_arange64 (by have := bk_le hd; show d.bk ≤ 2 ^ 31; omega) fun xv hxv => ?_
  have hqp := Buf.ptr_zero_add_int d.q (q_off hd hg hbos hv12)
  have hkp := Buf.ptr_zero_add_int d.k (q_off hd hg hbos hv13)
  have hvp := Buf.ptr_zero_add_int d.v (v_off hd hg hbos hih)
  have hop := Buf.ptr_zero_add_int d.o (v_off hd hg hbos hih)
  have hhp := Buf.ptr_zero_add_int d.h (h_off hd hpre hg hitg' hih)
  have hotl := ot_lanes hd hg hit hxr
  have hmtl := mt_lanes hg hTn hotl
  have hovl := ov_lanes hd hg hiv hxv
  have hl := TailLanes.mk hqp hkp hvp hop hhp hotl hmtl hovl
  -- the loop over `K`
  refine loop_safe hd (fun t ht i_k hik bo bA hO hA => trip_nosvf hP hd hpre hg hl ht hik hO hA hsv) ?_
  intro st hO hA
  -- lines 160–165: the `g` gate
  refine safe_load_g hd hpre hg hG hl rfl hih hbos fun bg hbg => ?_
  refine safe_conv_f32_self ?_
  refine safe_math (fun i => hP.mathTotal .exp2 .binary32 _) fun Gh hGh => ?_
  refine safe_mul fun bo' hbo' => ?_
  refine safe_sub fun dd hdd => ?_
  refine safe_conv_f32_self ?_
  refine safe_math (fun i => hP.mathTotal .exp2 .binary32 _) fun Wh hWh => ?_
  refine safe_mul fun bA' hbA' => ?_
  obtain ⟨hOG, hAG⟩ := gateG_post hP hd hg hG hO hA hbg (fun i => hGh (i, ()))
    (fun i c => hbo' (i, c, ())) (fun i i' => hdd (i, i', ())) (fun i i' => hWh (i, i', ()))
    (fun i i' => hbA' (i, i', ()))
  -- lines 171–181: the epilogue
  have hV31 : d.V < 2 ^ 31 := by have := hd.V_le; omega
  have hstd32 : Format.Std .binary32 := Or.inr (Or.inr (Or.inl rfl))
  have hstdbf : Format.Std .bfloat16 := Or.inr (Or.inl rfl)
  refine safe_conv_V hV31 ?_
  refine safe_load_v hd hpre hg hl rfl fun bv hbv => ?_
  refine safe_mul fun x1 hx1 => ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun a16 ha16 => ?_
  refine safe_dot (hP.dotTotal cfgBF16 _ _ _) fun Dt hDt => ?_
  refine safe_mul fun x2 hx2 => ?_
  refine safe_addc fun xs hxs => ?_
  refine safe_conv_V hV31 ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun o16 ho16 => ?_
  exact safe_store_o hP hd hpre hg hl rfl hOG hAG hbv (fun i c => hx1 (i, c, ()))
    (fun i k => ha16 (i, k, ())) hDt (fun i c => hx2 (i, c, ())) (fun i c => hxs (i, c, ()))
    (fun i c => ho16 (i, c, ()))


set_option maxHeartbeats 4000000 in
/-- **The `some_none_i64_no_svf` signature's body is safe.** -/
theorem safe_some_none_i64_no_svf {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {i : Nat}
    (hi : i < grid0 d * (d.B * d.HV)) (hI : d.idxD = .i64) (hvv : d.varlen = true) (hG : d.useG = true) (hGm : d.useGamma = false) (hsv : d.svf = false) :
    ∀ V : Vv d, Pre d V.m0 → Safe ((launch d).env P) (Rs d) (Wg d (geoOf V i))
      (fun _ m' => Qg V (geoOf V i) (geoOf V i).itg m') V.m0
      ((model d).body ((launch d).ctx i)) := by
  obtain ⟨vl, ug, ugm, sv, B, T, H, HV, K, Vd, bk, sc, idt, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ := d
  dsimp only at hI hG hGm hvv hsv
  subst hI hG hGm hvv hsv
  simp only [model, Translated.Claims.ChunkFwdO.chunk_fwd_kernel_o,
    Translated.Claims.ChunkFwdO.gen_chunk_fwd_kernel_o_some_none_i64_no_svf, Prog.bind_eq, Bool.false_eq_true, ↓reduceIte]
  set d : Inst := ⟨true, true, false, false, B, T, H, HV, K, Vd, bk, sc, .i64, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ with hdd
  have hvv : d.varlen = true := rfl
  have hG : d.useG = true := rfl
  have hGm : d.useGamma = false := rfl
  have hsv : d.svf = false := rfl
  intro V hpre
  change Vv d at V
  change Pre d V.m0 at hpre
  simp only [tl.program_id, launch_pid0, launch_pid1]
  have hbk := bk_pos hd
  have hX := nVB_pos hd
  have hXeq := nVB_eq d hbk
  have hgrid := hd.grid0_lt
  have hp0lt : pid0 d i < grid0 d := by
    unfold pid0; exact Nat.mod_lt _ (by
      rcases Nat.eq_zero_or_pos (grid0 d) with h | h
      · rw [h] at hi; simp at hi
      · exact h)
  have hp1lt : pid1 d i < d.B * d.HV := Nat.mod_lt _ (Nat.mul_pos hd.B_pos hd.HV_pos)
  have hp0_31 : pid0 d i < 2 ^ 31 := lt_trans hp0lt hgrid
  have hp1_31 : pid1 d i < 2 ^ 31 := by
    have := hd.grid1_lt; have : pid1 d i < 2 ^ 16 := lt_trans hp1lt this
    omega
  have hHV31 : d.HV < 2 ^ 31 := by have := HV_lt16 hd; omega
  have hXlt : (d.V + (d.bk - 1)) / d.bk < 2 ^ 31 := by
    have : nVB d ≤ grid0 d := by
      rw [grid0_eq]
      refine Nat.le_mul_of_pos_right _ ?_
      rcases Nat.eq_zero_or_pos (nCh d) with h | h
      · have := hp0lt; rw [grid0_eq, h] at this; simp at this
      · exact h
    rw [← hXeq]; omega
  rw [← hXeq]
  have hT22 := hd.T_le
  have hB13 := hd.B_le
  have hT31 : d.T < 2 ^ 31 := hd.T_int32
  have hib : pid1 d i / d.HV < d.B := (Nat.div_lt_iff_lt_mul hd.HV_pos).mpr hp1lt
  have hBT64 : BT = 64 := rfl
  have hY : (d.T + (BT - 1)) / BT ≤ 2 ^ 16 := by rw [hBT64]; omega
  have hNT : NTpad d = (d.T + (BT - 1)) / BT := by
    unfold NTpad
    have : d.T + BT - 1 = d.T + (BT - 1) := by simp [BT]
    rw [this]
  have hHVpos := hd.HV_pos
  have hHV63 : d.HV < 2 ^ 63 := lt_trans hHV31 (by norm_num)
  have hHVv : (IntV.ofNat d.HV : I64).toInt = (d.HV : Int) := IntV.I64.toInt_ofNat hHV63
  have hXv : (IntV.ofNat (nVB d) : I64).toInt = (nVB d : Int) :=
    IntV.I64.toInt_ofNat (by rw [hXeq]; omega)
  -- line 99: the program ids
  refine safe_conv_nat hp0_31 fun r1 hr1 => ?_
  refine safe_irem1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r2 hr2 => ?_
  have hv2 : r2.item.toInt = ((pid0 d i % nVB d : Nat) : Int) := by
    rw [hr2, hr1, hXv]; exact (Int.natCast_emod _ _).symm
  refine safe_idiv1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r3 hr3 => ?_
  have hv3 : r3.item.toInt = ((pid0 d i / nVB d : Nat) : Int) := by
    rw [hr3, hr1, hXv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_nat hp1_31 fun r4 hr4 => ?_
  refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r5 hr5 => ?_
  have hv5 : r5.item.toInt = ((pid1 d i / d.HV : Nat) : Int) := by
    rw [hr5, hr4, hHVv]; exact (Int.natCast_ediv _ _).symm
  refine safe_irem1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r6 hr6 => ?_
  have hv6 : r6.item.toInt = ((pid1 d i % d.HV : Nat) : Int) := by
    rw [hr6, hr4, hHVv]; exact (Int.natCast_emod _ _).symm
  have hcNT : pid0 d i / nVB d < d.NT := by
    have := hp0lt; rw [grid0_eq] at this
    exact (Nat.div_lt_iff_lt_mul hX).mpr (by simpa [nCh, hvv, Nat.mul_comm] using this)
  obtain ⟨hs0, hsN, hk0, hkl⟩ := V.tab_rows hvv hcNT
  have hN := hd.N_lt hvv
  have hB1 := hd.varlen_B hvv
  have hcibd := hd.ci_len hvv
  have hcubd := hd.cu_len hvv
  set c := pid0 d i / nVB d with hc
  have hcuN : ∀ a, a ≤ d.N → 0 ≤ V.cuAt a ∧ V.cuAt a ≤ d.T := fun a ha =>
    ⟨(V.tab0 hvv).trans (cu_mono V hvv (Nat.zero_le a) ha),
      (cu_mono V hvv ha le_rfl).trans (V.tab_top hvv)⟩
  have hseq : seqOf V c < d.N := by unfold seqOf; omega
  have hgeo : geoOf V i = Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV) c (V.chkAt c).toNat
      (V.cuAt (seqOf V c)).toNat (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat := by
    simp [geoOf, hvv, hc]
  have hg := geoOf_ok hd V hi
  rw [hgeo] at hg
  rw [hgeo]
  set g : Geo := Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV) c (V.chkAt c).toNat
      (V.cuAt (seqOf V c)).toNat (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat with hgdef
  have h2v : (IntV.ofInt 2 : I64).toInt = ((2 : Nat) : Int) := by decide
  have h1v : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := by decide
  have hc2 : (r3.item * (IntV.ofInt 2 : I64)).toInt = ((c * 2 : Nat) : Int) := by
    refine IntV.mul_nat hv3 h2v ?_
    have := hp0_31; have := Nat.div_le_self (pid0 d i) (nVB d); omega
  have hk1 : (r3.item * (IntV.ofInt 2 : I64)).toInt = (ciIdx d c 0 : Int) := by
    rw [hc2]; unfold ciIdx; push_cast; ring
  have hk2 : (r3.item * (IntV.ofInt 2 : I64)).toInt + (IntV.ofInt 1 : I32).toInt =
      (ciIdx d c 1 : Int) := by
    rw [hc2, h1v]; unfold ciIdx; push_cast; ring
  have hz1 : IntV.SFits 32 (idxDInt (V.ci c 0)) := by
    show IntV.SFits 32 (V.seqAt c)
    have hN31 : ((d.N : Nat) : Int) < 2 ^ 31 := by exact_mod_cast hN
    simp only [IntV.SFits]
    omega
  -- lines 114–115: the chunk's sequence and chunk number
  refine load_conv_i32 (dt := d.idxD) (b := d.ci) (v := fun _ => V.ci c 0) (n := ciIdx d c 0)
    hd.idxD_dtype (V.hci hvv c 0 hcNT (by norm_num)) ?_ ?_ hz1 fun y8 hy8 => ?_
  · exact addr_ptr_add d.ci hk1
  · exact span_ci_add hvv hk1 hcNT (by norm_num)
  have hn1 : y8.item.toInt = ((seqOf V c : Nat) : Int) := by
    rw [hy8]; show V.seqAt c = _; unfold seqOf; exact (Int.toNat_of_nonneg hs0).symm
  refine load_conv_i64 (dt := d.idxD) (b := d.ci) (v := fun _ => V.ci c 1) (n := ciIdx d c 1)
    hd.idxD_dtype (V.hci hvv c 1 hcNT (by norm_num)) ?_ ?_ fun y10 hy10 => ?_
  · exact addr_ptr_add2 d.ci hk2
  · exact span_ci_add2 hvv hk2 hcNT (by norm_num)
  have hy10v : y10.item.toInt = ((V.chkAt c).toNat : Int) := by
    rw [hy10]; show V.chkAt c = _; exact (Int.toNat_of_nonneg hk0).symm
  -- lines 116–117: the sequence's start and end
  have hk3 : y8.item.toInt = (cuIdx d (seqOf V c) : Int) := hn1
  have hk4 : y8.item.toInt + (IntV.ofInt 1 : I32).toInt = (cuIdx d (seqOf V c + 1) : Int) := by
    rw [hn1, h1v]; unfold cuIdx; push_cast; ring
  refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := fun _ => V.cu (seqOf V c))
    (n := cuIdx d (seqOf V c)) hd.idxD_dtype (V.hcu hvv (seqOf V c) (by omega)) ?_ ?_
    fun y12 hy12 => ?_
  · exact addr_ptr_add d.cu hk3
  · exact span_cu_add hvv hk3 (by omega)
  refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := fun _ => V.cu (seqOf V c + 1))
    (n := cuIdx d (seqOf V c + 1)) hd.idxD_dtype (V.hcu hvv (seqOf V c + 1) (by omega)) ?_ ?_
    fun y14 hy14 => ?_
  · exact addr_ptr_add2 d.cu hk4
  · exact span_cu_add2 hvv hk4 (by omega)
  obtain ⟨hl0, hlT⟩ := hcuN (seqOf V c) (by omega)
  obtain ⟨hh0, hhT⟩ := hcuN (seqOf V c + 1) (by omega)
  have hmono' := cu_mono V hvv (show seqOf V c ≤ seqOf V c + 1 by omega) (by omega)
  have hbs : y12.item.toInt = ((V.cuAt (seqOf V c)).toNat : Int) := by
    rw [hy12]; show V.cuAt (seqOf V c) = _; exact (Int.toNat_of_nonneg hl0).symm
  have hes : y14.item.toInt = ((V.cuAt (seqOf V c + 1)).toNat : Int) := by
    rw [hy14]; show V.cuAt (seqOf V c + 1) = _; exact (Int.toNat_of_nonneg hh0).symm
  have hTn : (y14.item - y12.item).toInt = (g.Tn : Int) := by
    have hTT := hd.T_le
    rw [IntV.sub_nat hes hbs (by omega) (by omega)]
    show (((V.cuAt (seqOf V c + 1)).toNat - (V.cuAt (seqOf V c)).toNat : Nat) : Int) =
      ((V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat : Int)
    omega
  -- line 118: `NT = tl.cdiv(T, BT)`, unused on this path
  have hT63 : IntV.ofInt 63 = (IntV.ofInt ((63 : Nat) : Int) : I64) := rfl
  have h63v : (IntV.ofInt 63 : I64).toInt = ((63 : Nat) : Int) := by decide
  have h64v : (IntV.ofInt 64 : I64).toInt = ((64 : Nat) : Int) := by decide
  have hTT := hd.T_le
  have hsum63 : (y14.item - y12.item + (IntV.ofInt 63 : I64)).toInt = ((g.Tn + 63 : Nat) : Int) := by
    refine IntV.add_nat hTn h63v ?_
    have : g.Tn ≤ d.T := by
      show (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat ≤ d.T
      omega
    omega
  refine safe_idiv1 (x := (y14.item - y12.item + (IntV.ofInt 63 : I64))) (y := (IntV.ofInt 64 : I64))
    (by rw [hsum63]; omega) (by rw [h64v]; norm_num) fun r15 hr15 => ?_
  have hbos : y12.item.toInt = (g.bos : Int) := hbs
  have hiv : r2.item.toInt = (g.iv : Int) := hv2
  have hih : r6.item.toInt = (g.ih : Int) := hv6
  have hit : y10.item.toInt = (g.it : Int) := hy10v
  have hitg' : r3.item.toInt = (g.itg : Int) := hv3
  -- lines 123–127: the head's base pointers
  have hqh := qh_lt hd hg.ih_lt
  have hdv : 0 < d.HV / d.H := by
    obtain ⟨c0, hc0⟩ := hd.hv_dvd'
    have := hd.H_pos
    have : d.HV / d.H = c0 := by rw [hc0]; exact Nat.mul_div_cancel_left c0 this
    rw [this]
    rcases Nat.eq_zero_or_pos c0 with h | h
    · have := hd.HV_pos; rw [hc0, h] at this; simp at this
    · exact h
  have hdv63 : d.HV / d.H < 2 ^ 63 := lt_of_le_of_lt (Nat.div_le_self _ _) (by omega)
  have hdvv : (IntV.ofNat (d.HV / d.H) : I64).toInt = ((d.HV / d.H : Nat) : Int) :=
    IntV.I64.toInt_ofNat hdv63
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r12 hr12 => ?_
  have hv12 : r12.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr12, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r13 hr13 => ?_
  have hv13 : r13.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr13, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_i64_self ?_
  simp only [Tensor.item, Tensor.scalar]
  refine safe_conv_arange64 (by norm_num [BT]) fun xr hxr => ?_
  refine safe_conv_arange64 (by have := bk_le hd; show d.bk ≤ 2 ^ 31; omega) fun xv hxv => ?_
  have hqp := Buf.ptr_zero_add_int d.q (q_off hd hg hbos hv12)
  have hkp := Buf.ptr_zero_add_int d.k (q_off hd hg hbos hv13)
  have hvp := Buf.ptr_zero_add_int d.v (v_off hd hg hbos hih)
  have hop := Buf.ptr_zero_add_int d.o (v_off hd hg hbos hih)
  have hhp := Buf.ptr_zero_add_int d.h (h_off hd hpre hg hitg' hih)
  have hotl := ot_lanes hd hg hit hxr
  have hmtl := mt_lanes hg hTn hotl
  have hovl := ov_lanes hd hg hiv hxv
  have hl := TailLanes.mk hqp hkp hvp hop hhp hotl hmtl hovl
  -- the loop over `K`
  refine loop_safe hd (fun t ht i_k hik bo bA hO hA => trip_nosvf hP hd hpre hg hl ht hik hO hA hsv) ?_
  intro st hO hA
  -- lines 160–165: the `g` gate
  refine safe_load_g hd hpre hg hG hl rfl hih hbos fun bg hbg => ?_
  refine safe_conv_f32_self ?_
  refine safe_math (fun i => hP.mathTotal .exp2 .binary32 _) fun Gh hGh => ?_
  refine safe_mul fun bo' hbo' => ?_
  refine safe_sub fun dd hdd => ?_
  refine safe_conv_f32_self ?_
  refine safe_math (fun i => hP.mathTotal .exp2 .binary32 _) fun Wh hWh => ?_
  refine safe_mul fun bA' hbA' => ?_
  obtain ⟨hOG, hAG⟩ := gateG_post hP hd hg hG hO hA hbg (fun i => hGh (i, ()))
    (fun i c => hbo' (i, c, ())) (fun i i' => hdd (i, i', ())) (fun i i' => hWh (i, i', ()))
    (fun i i' => hbA' (i, i', ()))
  -- lines 171–181: the epilogue
  have hV31 : d.V < 2 ^ 31 := by have := hd.V_le; omega
  have hstd32 : Format.Std .binary32 := Or.inr (Or.inr (Or.inl rfl))
  have hstdbf : Format.Std .bfloat16 := Or.inr (Or.inl rfl)
  refine safe_conv_V hV31 ?_
  refine safe_load_v hd hpre hg hl rfl fun bv hbv => ?_
  refine safe_mul fun x1 hx1 => ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun a16 ha16 => ?_
  refine safe_dot (hP.dotTotal cfgBF16 _ _ _) fun Dt hDt => ?_
  refine safe_mul fun x2 hx2 => ?_
  refine safe_addc fun xs hxs => ?_
  refine safe_conv_V hV31 ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun o16 ho16 => ?_
  exact safe_store_o hP hd hpre hg hl rfl hOG hAG hbv (fun i c => hx1 (i, c, ()))
    (fun i k => ha16 (i, k, ())) hDt (fun i c => hx2 (i, c, ())) (fun i c => hxs (i, c, ()))
    (fun i c => ho16 (i, c, ()))


set_option maxHeartbeats 4000000 in
/-- **The `none_some_none_svf` signature's body is safe.** -/
theorem safe_none_some_none_svf {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {i : Nat}
    (hi : i < grid0 d * (d.B * d.HV)) (hvv : d.varlen = false) (hG : d.useG = false) (hGm : d.useGamma = true) (hsv : d.svf = true) :
    ∀ V : Vv d, Pre d V.m0 → Safe ((launch d).env P) (Rs d) (Wg d (geoOf V i))
      (fun _ m' => Qg V (geoOf V i) (geoOf V i).itg m') V.m0
      ((model d).body ((launch d).ctx i)) := by
  intro V hpre
  rw [model_none_some_none_svf hG hGm hvv hsv]
  simp only [Translated.Claims.ChunkFwdO.gen_chunk_fwd_kernel_o_none_some_none_svf, Prog.bind_eq, tl.program_id, launch_pid0, launch_pid1]
  have hbk := bk_pos hd
  have hX := nVB_pos hd
  have hXeq := nVB_eq d hbk
  have hgrid := hd.grid0_lt
  have hp0lt : pid0 d i < grid0 d := by
    unfold pid0; exact Nat.mod_lt _ (by
      rcases Nat.eq_zero_or_pos (grid0 d) with h | h
      · rw [h] at hi; simp at hi
      · exact h)
  have hp1lt : pid1 d i < d.B * d.HV := Nat.mod_lt _ (Nat.mul_pos hd.B_pos hd.HV_pos)
  have hp0_31 : pid0 d i < 2 ^ 31 := lt_trans hp0lt hgrid
  have hp1_31 : pid1 d i < 2 ^ 31 := by
    have := hd.grid1_lt; have : pid1 d i < 2 ^ 16 := lt_trans hp1lt this
    omega
  have hHV31 : d.HV < 2 ^ 31 := by have := HV_lt16 hd; omega
  have hXlt : (d.V + (d.bk - 1)) / d.bk < 2 ^ 31 := by
    have : nVB d ≤ grid0 d := by
      rw [grid0_eq]
      refine Nat.le_mul_of_pos_right _ ?_
      rcases Nat.eq_zero_or_pos (nCh d) with h | h
      · have := hp0lt; rw [grid0_eq, h] at this; simp at this
      · exact h
    rw [← hXeq]; omega
  rw [← hXeq]
  have hT22 := hd.T_le
  have hB13 := hd.B_le
  have hT31 : d.T < 2 ^ 31 := hd.T_int32
  have hib : pid1 d i / d.HV < d.B := (Nat.div_lt_iff_lt_mul hd.HV_pos).mpr hp1lt
  have hBT64 : BT = 64 := rfl
  have hY : (d.T + (BT - 1)) / BT ≤ 2 ^ 16 := by rw [hBT64]; omega
  have hNT : NTpad d = (d.T + (BT - 1)) / BT := by
    unfold NTpad
    have : d.T + BT - 1 = d.T + (BT - 1) := by simp [BT]
    rw [this]
  have hHVpos := hd.HV_pos
  have hHV63 : d.HV < 2 ^ 63 := lt_trans hHV31 (by norm_num)
  have hHVv : (IntV.ofNat d.HV : I64).toInt = (d.HV : Int) := IntV.I64.toInt_ofNat hHV63
  have hXv : (IntV.ofNat (nVB d) : I64).toInt = (nVB d : Int) :=
    IntV.I64.toInt_ofNat (by rw [hXeq]; omega)
  -- line 99: the program ids
  refine safe_conv_nat hp0_31 fun r1 hr1 => ?_
  refine safe_irem1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r2 hr2 => ?_
  have hv2 : r2.item.toInt = ((pid0 d i % nVB d : Nat) : Int) := by
    rw [hr2, hr1, hXv]; exact (Int.natCast_emod _ _).symm
  refine safe_idiv1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r3 hr3 => ?_
  have hv3 : r3.item.toInt = ((pid0 d i / nVB d : Nat) : Int) := by
    rw [hr3, hr1, hXv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_nat hp1_31 fun r4 hr4 => ?_
  refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r5 hr5 => ?_
  have hv5 : r5.item.toInt = ((pid1 d i / d.HV : Nat) : Int) := by
    rw [hr5, hr4, hHVv]; exact (Int.natCast_ediv _ _).symm
  refine safe_irem1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r6 hr6 => ?_
  have hv6 : r6.item.toInt = ((pid1 d i % d.HV : Nat) : Int) := by
    rw [hr6, hr4, hHVv]; exact (Int.natCast_emod _ _).symm
  have hcN : pid0 d i / nVB d < NTpad d := (Nat.div_lt_iff_lt_mul hX).mpr (by
    have := hp0lt; rw [grid0_eq] at this
    simpa [nCh, hvv, Nat.mul_comm] using this)
  have hg := geoOf_ok hd V hi
  have hgeo : geoOf V i = Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV)
      (pid1 d i / d.HV * NTpad d + pid0 d i / nVB d) (pid0 d i / nVB d)
      (pid1 d i / d.HV * d.T) d.T := by simp [geoOf, hvv]
  rw [hgeo] at hg
  rw [hgeo]
  set g : Geo := Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV)
      (pid1 d i / d.HV * NTpad d + pid0 d i / nVB d) (pid0 d i / nVB d)
      (pid1 d i / d.HV * d.T) d.T with hgdef
  -- line 117: `NT = tl.cdiv(T, BT)`
  have hTv : (IntV.ofNat d.T : I32).toInt = (d.T : Int) := IntV.I32.toInt_ofNat hT31
  have h63 : (IntV.ofInt 63 : I32).toInt = ((63 : Nat) : Int) := by decide
  have h64 : (IntV.ofInt 64 : I32).toInt = ((64 : Nat) : Int) := by decide
  have hsum63 : (IntV.ofNat d.T + IntV.ofInt 63 : I32).toInt = ((d.T + 63 : Nat) : Int) :=
    IntV.I32.add_nat hTv h63 (by omega)
  refine safe_idiv1 (x := (IntV.ofNat d.T + IntV.ofInt 63 : I32)) (y := (IntV.ofInt 64 : I32))
    (by rw [hsum63]; omega) (by rw [h64]; norm_num) fun r7 hr7 => ?_
  have hv7 : r7.item.toInt = ((NTpad d : Nat) : Int) := by
    rw [hr7, hsum63, h64, hNT]
    simp only [BT]
    rw [← Int.natCast_ediv]
  refine safe_conv_item fun r8 hr8 => ?_
  have hv8 : r8.item.toInt = ((NTpad d : Nat) : Int) := by rw [hr8, hv7]
  refine safe_conv_nat hT31 fun r9 hr9 => ?_
  refine safe_conv_nat hT31 fun r10 hr10 => ?_
  refine safe_conv_nat hT31 fun r11 hr11 => ?_
  have hbT : (r5.item * r9.item).toInt = ((pid1 d i / d.HV * d.T : Nat) : Int) := by
    refine IntV.mul_nat hv5 hr9 ?_
    have : pid1 d i / d.HV * d.T ≤ 8192 * 2 ^ 22 := Nat.mul_le_mul (by omega) (by omega)
    omega
  have hiT : (r5.item * r8.item).toInt = ((pid1 d i / d.HV * NTpad d : Nat) : Int) := by
    refine IntV.mul_nat hv5 hv8 ?_
    have : pid1 d i / d.HV * NTpad d ≤ 8192 * 2 ^ 16 := by
      rw [hNT]; exact Nat.mul_le_mul (by omega) hY
    omega
  have hitg : (r5.item * r8.item + r3.item).toInt =
      ((pid1 d i / d.HV * NTpad d + pid0 d i / nVB d : Nat) : Int) := by
    refine IntV.add_nat hiT hv3 ?_
    have h1 : pid1 d i / d.HV * NTpad d ≤ 8192 * 2 ^ 16 := by
      rw [hNT]; exact Nat.mul_le_mul (by omega) hY
    have h2 : pid0 d i / nVB d < NTpad d := hcN
    rw [hNT] at h2
    have := Nat.div_le_self (pid0 d i) (nVB d)
    omega
  have hbos : (r5.item * r9.item).toInt = (g.bos : Int) := hbT
  have hiv : r2.item.toInt = (g.iv : Int) := hv2
  have hih : r6.item.toInt = (g.ih : Int) := hv6
  have hit : r3.item.toInt = (g.it : Int) := hv3
  have hitg' : (r5.item * r8.item + r3.item).toInt = (g.itg : Int) := hitg
  -- lines 123–127: the head's base pointers
  have hqh := qh_lt hd hg.ih_lt
  have hdv : 0 < d.HV / d.H := by
    obtain ⟨c0, hc0⟩ := hd.hv_dvd'
    have := hd.H_pos
    have : d.HV / d.H = c0 := by rw [hc0]; exact Nat.mul_div_cancel_left c0 this
    rw [this]
    rcases Nat.eq_zero_or_pos c0 with h | h
    · have := hd.HV_pos; rw [hc0, h] at this; simp at this
    · exact h
  have hdv63 : d.HV / d.H < 2 ^ 63 := lt_of_le_of_lt (Nat.div_le_self _ _) (by omega)
  have hdvv : (IntV.ofNat (d.HV / d.H) : I64).toInt = ((d.HV / d.H : Nat) : Int) :=
    IntV.I64.toInt_ofNat hdv63
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r12 hr12 => ?_
  have hv12 : r12.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr12, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r13 hr13 => ?_
  have hv13 : r13.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr13, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_i64_self ?_
  simp only [Tensor.item, Tensor.scalar]
  refine safe_conv_arange64 (by norm_num [BT]) fun xr hxr => ?_
  refine safe_conv_nat hT31 fun r16 hr16 => ?_
  refine safe_conv_arange64 (by have := bk_le hd; show d.bk ≤ 2 ^ 31; omega) fun xv hxv => ?_
  have hTn : r16.item.toInt = (g.Tn : Int) := hr16
  have hqp := Buf.ptr_zero_add_int d.q (q_off hd hg hbos hv12)
  have hkp := Buf.ptr_zero_add_int d.k (q_off hd hg hbos hv13)
  have hvp := Buf.ptr_zero_add_int d.v (v_off hd hg hbos hih)
  have hop := Buf.ptr_zero_add_int d.o (v_off hd hg hbos hih)
  have hhp := Buf.ptr_zero_add_int d.h (h_off hd hpre hg hitg' hih)
  have hotl := ot_lanes hd hg hit hxr
  have hmtl := mt_lanes hg hTn hotl
  have hovl := ov_lanes hd hg hiv hxv
  have hl := TailLanes.mk hqp hkp hvp hop hhp hotl hmtl hovl
  -- the loop over `K`
  refine loop_safe hd (fun t ht i_k hik bo bA hO hA => trip_svf hP hd hpre hg hl ht hik hO hA hsv) ?_
  intro st hO hA
  -- lines 166–170: the `g_gamma` gate
  refine safe_load_gamma hd hpre hg hGm hih rfl ?_
  refine safe_gamma_idx fun nf hnf => ?_
  refine safe_mul fun bg hbg => ?_
  refine safe_conv_f32_self ?_
  refine safe_math (fun i => hP.mathTotal .exp2 .binary32 _) fun Gh hGh => ?_
  refine safe_mul fun bo' hbo' => ?_
  refine safe_subc fun dd hdd => ?_
  refine safe_conv_f32_self ?_
  refine safe_math (fun i => hP.mathTotal .exp2 .binary32 _) fun Wh hWh => ?_
  refine safe_mul fun bA' hbA' => ?_
  obtain ⟨hOG, hAG⟩ := gateGamma_post hP hd hg hGm hO hA hnf (fun i => hbg (i, ()))
    (fun i => hGh (i, ())) (fun i c => hbo' (i, c, ())) (fun i i' => hdd (i, i', ()))
    (fun i i' => hWh (i, i', ())) (fun i i' => hbA' (i, i', ()))
  -- lines 171–181: the epilogue
  have hV31 : d.V < 2 ^ 31 := by have := hd.V_le; omega
  have hstd32 : Format.Std .binary32 := Or.inr (Or.inr (Or.inl rfl))
  have hstdbf : Format.Std .bfloat16 := Or.inr (Or.inl rfl)
  refine safe_conv_V hV31 ?_
  refine safe_load_v hd hpre hg hl rfl fun bv hbv => ?_
  refine safe_mul fun x1 hx1 => ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun a16 ha16 => ?_
  refine safe_dot (hP.dotTotal cfgBF16 _ _ _) fun Dt hDt => ?_
  refine safe_mul fun x2 hx2 => ?_
  refine safe_addc fun xs hxs => ?_
  refine safe_conv_V hV31 ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun o16 ho16 => ?_
  exact safe_store_o hP hd hpre hg hl rfl hOG hAG hbv (fun i c => hx1 (i, c, ()))
    (fun i k => ha16 (i, k, ())) hDt (fun i c => hx2 (i, c, ())) (fun i c => hxs (i, c, ()))
    (fun i c => ho16 (i, c, ()))


set_option maxHeartbeats 4000000 in
/-- **The `none_some_i32_svf` signature's body is safe.** -/
theorem safe_none_some_i32_svf {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {i : Nat}
    (hi : i < grid0 d * (d.B * d.HV)) (hI : d.idxD = .i32) (hvv : d.varlen = true) (hG : d.useG = false) (hGm : d.useGamma = true) (hsv : d.svf = true) :
    ∀ V : Vv d, Pre d V.m0 → Safe ((launch d).env P) (Rs d) (Wg d (geoOf V i))
      (fun _ m' => Qg V (geoOf V i) (geoOf V i).itg m') V.m0
      ((model d).body ((launch d).ctx i)) := by
  obtain ⟨vl, ug, ugm, sv, B, T, H, HV, K, Vd, bk, sc, idt, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ := d
  dsimp only at hI hG hGm hvv hsv
  subst hI hG hGm hvv hsv
  simp only [model, Translated.Claims.ChunkFwdO.chunk_fwd_kernel_o,
    Translated.Claims.ChunkFwdO.gen_chunk_fwd_kernel_o_none_some_i32_svf, Prog.bind_eq, Bool.false_eq_true, ↓reduceIte]
  set d : Inst := ⟨true, false, true, true, B, T, H, HV, K, Vd, bk, sc, .i32, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ with hdd
  have hvv : d.varlen = true := rfl
  have hG : d.useG = false := rfl
  have hGm : d.useGamma = true := rfl
  have hsv : d.svf = true := rfl
  intro V hpre
  change Vv d at V
  change Pre d V.m0 at hpre
  simp only [tl.program_id, launch_pid0, launch_pid1]
  have hbk := bk_pos hd
  have hX := nVB_pos hd
  have hXeq := nVB_eq d hbk
  have hgrid := hd.grid0_lt
  have hp0lt : pid0 d i < grid0 d := by
    unfold pid0; exact Nat.mod_lt _ (by
      rcases Nat.eq_zero_or_pos (grid0 d) with h | h
      · rw [h] at hi; simp at hi
      · exact h)
  have hp1lt : pid1 d i < d.B * d.HV := Nat.mod_lt _ (Nat.mul_pos hd.B_pos hd.HV_pos)
  have hp0_31 : pid0 d i < 2 ^ 31 := lt_trans hp0lt hgrid
  have hp1_31 : pid1 d i < 2 ^ 31 := by
    have := hd.grid1_lt; have : pid1 d i < 2 ^ 16 := lt_trans hp1lt this
    omega
  have hHV31 : d.HV < 2 ^ 31 := by have := HV_lt16 hd; omega
  have hXlt : (d.V + (d.bk - 1)) / d.bk < 2 ^ 31 := by
    have : nVB d ≤ grid0 d := by
      rw [grid0_eq]
      refine Nat.le_mul_of_pos_right _ ?_
      rcases Nat.eq_zero_or_pos (nCh d) with h | h
      · have := hp0lt; rw [grid0_eq, h] at this; simp at this
      · exact h
    rw [← hXeq]; omega
  rw [← hXeq]
  have hT22 := hd.T_le
  have hB13 := hd.B_le
  have hT31 : d.T < 2 ^ 31 := hd.T_int32
  have hib : pid1 d i / d.HV < d.B := (Nat.div_lt_iff_lt_mul hd.HV_pos).mpr hp1lt
  have hBT64 : BT = 64 := rfl
  have hY : (d.T + (BT - 1)) / BT ≤ 2 ^ 16 := by rw [hBT64]; omega
  have hNT : NTpad d = (d.T + (BT - 1)) / BT := by
    unfold NTpad
    have : d.T + BT - 1 = d.T + (BT - 1) := by simp [BT]
    rw [this]
  have hHVpos := hd.HV_pos
  have hHV63 : d.HV < 2 ^ 63 := lt_trans hHV31 (by norm_num)
  have hHVv : (IntV.ofNat d.HV : I64).toInt = (d.HV : Int) := IntV.I64.toInt_ofNat hHV63
  have hXv : (IntV.ofNat (nVB d) : I64).toInt = (nVB d : Int) :=
    IntV.I64.toInt_ofNat (by rw [hXeq]; omega)
  -- line 99: the program ids
  refine safe_conv_nat hp0_31 fun r1 hr1 => ?_
  refine safe_irem1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r2 hr2 => ?_
  have hv2 : r2.item.toInt = ((pid0 d i % nVB d : Nat) : Int) := by
    rw [hr2, hr1, hXv]; exact (Int.natCast_emod _ _).symm
  refine safe_idiv1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r3 hr3 => ?_
  have hv3 : r3.item.toInt = ((pid0 d i / nVB d : Nat) : Int) := by
    rw [hr3, hr1, hXv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_nat hp1_31 fun r4 hr4 => ?_
  refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r5 hr5 => ?_
  have hv5 : r5.item.toInt = ((pid1 d i / d.HV : Nat) : Int) := by
    rw [hr5, hr4, hHVv]; exact (Int.natCast_ediv _ _).symm
  refine safe_irem1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r6 hr6 => ?_
  have hv6 : r6.item.toInt = ((pid1 d i % d.HV : Nat) : Int) := by
    rw [hr6, hr4, hHVv]; exact (Int.natCast_emod _ _).symm
  have hcNT : pid0 d i / nVB d < d.NT := by
    have := hp0lt; rw [grid0_eq] at this
    exact (Nat.div_lt_iff_lt_mul hX).mpr (by simpa [nCh, hvv, Nat.mul_comm] using this)
  obtain ⟨hs0, hsN, hk0, hkl⟩ := V.tab_rows hvv hcNT
  have hN := hd.N_lt hvv
  have hB1 := hd.varlen_B hvv
  have hcibd := hd.ci_len hvv
  have hcubd := hd.cu_len hvv
  set c := pid0 d i / nVB d with hc
  have hcuN : ∀ a, a ≤ d.N → 0 ≤ V.cuAt a ∧ V.cuAt a ≤ d.T := fun a ha =>
    ⟨(V.tab0 hvv).trans (cu_mono V hvv (Nat.zero_le a) ha),
      (cu_mono V hvv ha le_rfl).trans (V.tab_top hvv)⟩
  have hseq : seqOf V c < d.N := by unfold seqOf; omega
  have hgeo : geoOf V i = Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV) c (V.chkAt c).toNat
      (V.cuAt (seqOf V c)).toNat (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat := by
    simp [geoOf, hvv, hc]
  have hg := geoOf_ok hd V hi
  rw [hgeo] at hg
  rw [hgeo]
  set g : Geo := Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV) c (V.chkAt c).toNat
      (V.cuAt (seqOf V c)).toNat (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat with hgdef
  have h2v : (IntV.ofInt 2 : I64).toInt = ((2 : Nat) : Int) := by decide
  have h1v : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := by decide
  have hc2 : (r3.item * (IntV.ofInt 2 : I64)).toInt = ((c * 2 : Nat) : Int) := by
    refine IntV.mul_nat hv3 h2v ?_
    have := hp0_31; have := Nat.div_le_self (pid0 d i) (nVB d); omega
  have hk1 : (r3.item * (IntV.ofInt 2 : I64)).toInt = (ciIdx d c 0 : Int) := by
    rw [hc2]; unfold ciIdx; push_cast; ring
  have hk2 : (r3.item * (IntV.ofInt 2 : I64)).toInt + (IntV.ofInt 1 : I32).toInt =
      (ciIdx d c 1 : Int) := by
    rw [hc2, h1v]; unfold ciIdx; push_cast; ring
  have hz1 : IntV.SFits 32 (idxDInt (V.ci c 0)) := by
    show IntV.SFits 32 (V.seqAt c)
    have hN31 : ((d.N : Nat) : Int) < 2 ^ 31 := by exact_mod_cast hN
    simp only [IntV.SFits]
    omega
  -- lines 114–115: the chunk's sequence and chunk number
  refine load_conv_i32 (dt := d.idxD) (b := d.ci) (v := fun _ => V.ci c 0) (n := ciIdx d c 0)
    hd.idxD_dtype (V.hci hvv c 0 hcNT (by norm_num)) ?_ ?_ hz1 fun y8 hy8 => ?_
  · exact addr_ptr_add d.ci hk1
  · exact span_ci_add hvv hk1 hcNT (by norm_num)
  have hn1 : y8.item.toInt = ((seqOf V c : Nat) : Int) := by
    rw [hy8]; show V.seqAt c = _; unfold seqOf; exact (Int.toNat_of_nonneg hs0).symm
  refine load_conv_i64 (dt := d.idxD) (b := d.ci) (v := fun _ => V.ci c 1) (n := ciIdx d c 1)
    hd.idxD_dtype (V.hci hvv c 1 hcNT (by norm_num)) ?_ ?_ fun y10 hy10 => ?_
  · exact addr_ptr_add2 d.ci hk2
  · exact span_ci_add2 hvv hk2 hcNT (by norm_num)
  have hy10v : y10.item.toInt = ((V.chkAt c).toNat : Int) := by
    rw [hy10]; show V.chkAt c = _; exact (Int.toNat_of_nonneg hk0).symm
  -- lines 116–117: the sequence's start and end
  have hk3 : y8.item.toInt = (cuIdx d (seqOf V c) : Int) := hn1
  have hk4 : y8.item.toInt + (IntV.ofInt 1 : I32).toInt = (cuIdx d (seqOf V c + 1) : Int) := by
    rw [hn1, h1v]; unfold cuIdx; push_cast; ring
  refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := fun _ => V.cu (seqOf V c))
    (n := cuIdx d (seqOf V c)) hd.idxD_dtype (V.hcu hvv (seqOf V c) (by omega)) ?_ ?_
    fun y12 hy12 => ?_
  · exact addr_ptr_add d.cu hk3
  · exact span_cu_add hvv hk3 (by omega)
  refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := fun _ => V.cu (seqOf V c + 1))
    (n := cuIdx d (seqOf V c + 1)) hd.idxD_dtype (V.hcu hvv (seqOf V c + 1) (by omega)) ?_ ?_
    fun y14 hy14 => ?_
  · exact addr_ptr_add2 d.cu hk4
  · exact span_cu_add2 hvv hk4 (by omega)
  obtain ⟨hl0, hlT⟩ := hcuN (seqOf V c) (by omega)
  obtain ⟨hh0, hhT⟩ := hcuN (seqOf V c + 1) (by omega)
  have hmono' := cu_mono V hvv (show seqOf V c ≤ seqOf V c + 1 by omega) (by omega)
  have hbs : y12.item.toInt = ((V.cuAt (seqOf V c)).toNat : Int) := by
    rw [hy12]; show V.cuAt (seqOf V c) = _; exact (Int.toNat_of_nonneg hl0).symm
  have hes : y14.item.toInt = ((V.cuAt (seqOf V c + 1)).toNat : Int) := by
    rw [hy14]; show V.cuAt (seqOf V c + 1) = _; exact (Int.toNat_of_nonneg hh0).symm
  have hTn : (y14.item - y12.item).toInt = (g.Tn : Int) := by
    have hTT := hd.T_le
    rw [IntV.sub_nat hes hbs (by omega) (by omega)]
    show (((V.cuAt (seqOf V c + 1)).toNat - (V.cuAt (seqOf V c)).toNat : Nat) : Int) =
      ((V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat : Int)
    omega
  -- line 118: `NT = tl.cdiv(T, BT)`, unused on this path
  have hT63 : IntV.ofInt 63 = (IntV.ofInt ((63 : Nat) : Int) : I64) := rfl
  have h63v : (IntV.ofInt 63 : I64).toInt = ((63 : Nat) : Int) := by decide
  have h64v : (IntV.ofInt 64 : I64).toInt = ((64 : Nat) : Int) := by decide
  have hTT := hd.T_le
  have hsum63 : (y14.item - y12.item + (IntV.ofInt 63 : I64)).toInt = ((g.Tn + 63 : Nat) : Int) := by
    refine IntV.add_nat hTn h63v ?_
    have : g.Tn ≤ d.T := by
      show (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat ≤ d.T
      omega
    omega
  refine safe_idiv1 (x := (y14.item - y12.item + (IntV.ofInt 63 : I64))) (y := (IntV.ofInt 64 : I64))
    (by rw [hsum63]; omega) (by rw [h64v]; norm_num) fun r15 hr15 => ?_
  have hbos : y12.item.toInt = (g.bos : Int) := hbs
  have hiv : r2.item.toInt = (g.iv : Int) := hv2
  have hih : r6.item.toInt = (g.ih : Int) := hv6
  have hit : y10.item.toInt = (g.it : Int) := hy10v
  have hitg' : r3.item.toInt = (g.itg : Int) := hv3
  -- lines 123–127: the head's base pointers
  have hqh := qh_lt hd hg.ih_lt
  have hdv : 0 < d.HV / d.H := by
    obtain ⟨c0, hc0⟩ := hd.hv_dvd'
    have := hd.H_pos
    have : d.HV / d.H = c0 := by rw [hc0]; exact Nat.mul_div_cancel_left c0 this
    rw [this]
    rcases Nat.eq_zero_or_pos c0 with h | h
    · have := hd.HV_pos; rw [hc0, h] at this; simp at this
    · exact h
  have hdv63 : d.HV / d.H < 2 ^ 63 := lt_of_le_of_lt (Nat.div_le_self _ _) (by omega)
  have hdvv : (IntV.ofNat (d.HV / d.H) : I64).toInt = ((d.HV / d.H : Nat) : Int) :=
    IntV.I64.toInt_ofNat hdv63
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r12 hr12 => ?_
  have hv12 : r12.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr12, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r13 hr13 => ?_
  have hv13 : r13.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr13, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_i64_self ?_
  simp only [Tensor.item, Tensor.scalar]
  refine safe_conv_arange64 (by norm_num [BT]) fun xr hxr => ?_
  refine safe_conv_arange64 (by have := bk_le hd; show d.bk ≤ 2 ^ 31; omega) fun xv hxv => ?_
  have hqp := Buf.ptr_zero_add_int d.q (q_off hd hg hbos hv12)
  have hkp := Buf.ptr_zero_add_int d.k (q_off hd hg hbos hv13)
  have hvp := Buf.ptr_zero_add_int d.v (v_off hd hg hbos hih)
  have hop := Buf.ptr_zero_add_int d.o (v_off hd hg hbos hih)
  have hhp := Buf.ptr_zero_add_int d.h (h_off hd hpre hg hitg' hih)
  have hotl := ot_lanes hd hg hit hxr
  have hmtl := mt_lanes hg hTn hotl
  have hovl := ov_lanes hd hg hiv hxv
  have hl := TailLanes.mk hqp hkp hvp hop hhp hotl hmtl hovl
  -- the loop over `K`
  refine loop_safe hd (fun t ht i_k hik bo bA hO hA => trip_svf hP hd hpre hg hl ht hik hO hA hsv) ?_
  intro st hO hA
  -- lines 166–170: the `g_gamma` gate
  refine safe_load_gamma hd hpre hg hGm hih rfl ?_
  refine safe_gamma_idx fun nf hnf => ?_
  refine safe_mul fun bg hbg => ?_
  refine safe_conv_f32_self ?_
  refine safe_math (fun i => hP.mathTotal .exp2 .binary32 _) fun Gh hGh => ?_
  refine safe_mul fun bo' hbo' => ?_
  refine safe_subc fun dd hdd => ?_
  refine safe_conv_f32_self ?_
  refine safe_math (fun i => hP.mathTotal .exp2 .binary32 _) fun Wh hWh => ?_
  refine safe_mul fun bA' hbA' => ?_
  obtain ⟨hOG, hAG⟩ := gateGamma_post hP hd hg hGm hO hA hnf (fun i => hbg (i, ()))
    (fun i => hGh (i, ())) (fun i c => hbo' (i, c, ())) (fun i i' => hdd (i, i', ()))
    (fun i i' => hWh (i, i', ())) (fun i i' => hbA' (i, i', ()))
  -- lines 171–181: the epilogue
  have hV31 : d.V < 2 ^ 31 := by have := hd.V_le; omega
  have hstd32 : Format.Std .binary32 := Or.inr (Or.inr (Or.inl rfl))
  have hstdbf : Format.Std .bfloat16 := Or.inr (Or.inl rfl)
  refine safe_conv_V hV31 ?_
  refine safe_load_v hd hpre hg hl rfl fun bv hbv => ?_
  refine safe_mul fun x1 hx1 => ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun a16 ha16 => ?_
  refine safe_dot (hP.dotTotal cfgBF16 _ _ _) fun Dt hDt => ?_
  refine safe_mul fun x2 hx2 => ?_
  refine safe_addc fun xs hxs => ?_
  refine safe_conv_V hV31 ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun o16 ho16 => ?_
  exact safe_store_o hP hd hpre hg hl rfl hOG hAG hbv (fun i c => hx1 (i, c, ()))
    (fun i k => ha16 (i, k, ())) hDt (fun i c => hx2 (i, c, ())) (fun i c => hxs (i, c, ()))
    (fun i c => ho16 (i, c, ()))


set_option maxHeartbeats 4000000 in
/-- **The `none_some_i64_svf` signature's body is safe.** -/
theorem safe_none_some_i64_svf {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {i : Nat}
    (hi : i < grid0 d * (d.B * d.HV)) (hI : d.idxD = .i64) (hvv : d.varlen = true) (hG : d.useG = false) (hGm : d.useGamma = true) (hsv : d.svf = true) :
    ∀ V : Vv d, Pre d V.m0 → Safe ((launch d).env P) (Rs d) (Wg d (geoOf V i))
      (fun _ m' => Qg V (geoOf V i) (geoOf V i).itg m') V.m0
      ((model d).body ((launch d).ctx i)) := by
  obtain ⟨vl, ug, ugm, sv, B, T, H, HV, K, Vd, bk, sc, idt, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ := d
  dsimp only at hI hG hGm hvv hsv
  subst hI hG hGm hvv hsv
  simp only [model, Translated.Claims.ChunkFwdO.chunk_fwd_kernel_o,
    Translated.Claims.ChunkFwdO.gen_chunk_fwd_kernel_o_none_some_i64_svf, Prog.bind_eq, Bool.false_eq_true, ↓reduceIte]
  set d : Inst := ⟨true, false, true, true, B, T, H, HV, K, Vd, bk, sc, .i64, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ with hdd
  have hvv : d.varlen = true := rfl
  have hG : d.useG = false := rfl
  have hGm : d.useGamma = true := rfl
  have hsv : d.svf = true := rfl
  intro V hpre
  change Vv d at V
  change Pre d V.m0 at hpre
  simp only [tl.program_id, launch_pid0, launch_pid1]
  have hbk := bk_pos hd
  have hX := nVB_pos hd
  have hXeq := nVB_eq d hbk
  have hgrid := hd.grid0_lt
  have hp0lt : pid0 d i < grid0 d := by
    unfold pid0; exact Nat.mod_lt _ (by
      rcases Nat.eq_zero_or_pos (grid0 d) with h | h
      · rw [h] at hi; simp at hi
      · exact h)
  have hp1lt : pid1 d i < d.B * d.HV := Nat.mod_lt _ (Nat.mul_pos hd.B_pos hd.HV_pos)
  have hp0_31 : pid0 d i < 2 ^ 31 := lt_trans hp0lt hgrid
  have hp1_31 : pid1 d i < 2 ^ 31 := by
    have := hd.grid1_lt; have : pid1 d i < 2 ^ 16 := lt_trans hp1lt this
    omega
  have hHV31 : d.HV < 2 ^ 31 := by have := HV_lt16 hd; omega
  have hXlt : (d.V + (d.bk - 1)) / d.bk < 2 ^ 31 := by
    have : nVB d ≤ grid0 d := by
      rw [grid0_eq]
      refine Nat.le_mul_of_pos_right _ ?_
      rcases Nat.eq_zero_or_pos (nCh d) with h | h
      · have := hp0lt; rw [grid0_eq, h] at this; simp at this
      · exact h
    rw [← hXeq]; omega
  rw [← hXeq]
  have hT22 := hd.T_le
  have hB13 := hd.B_le
  have hT31 : d.T < 2 ^ 31 := hd.T_int32
  have hib : pid1 d i / d.HV < d.B := (Nat.div_lt_iff_lt_mul hd.HV_pos).mpr hp1lt
  have hBT64 : BT = 64 := rfl
  have hY : (d.T + (BT - 1)) / BT ≤ 2 ^ 16 := by rw [hBT64]; omega
  have hNT : NTpad d = (d.T + (BT - 1)) / BT := by
    unfold NTpad
    have : d.T + BT - 1 = d.T + (BT - 1) := by simp [BT]
    rw [this]
  have hHVpos := hd.HV_pos
  have hHV63 : d.HV < 2 ^ 63 := lt_trans hHV31 (by norm_num)
  have hHVv : (IntV.ofNat d.HV : I64).toInt = (d.HV : Int) := IntV.I64.toInt_ofNat hHV63
  have hXv : (IntV.ofNat (nVB d) : I64).toInt = (nVB d : Int) :=
    IntV.I64.toInt_ofNat (by rw [hXeq]; omega)
  -- line 99: the program ids
  refine safe_conv_nat hp0_31 fun r1 hr1 => ?_
  refine safe_irem1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r2 hr2 => ?_
  have hv2 : r2.item.toInt = ((pid0 d i % nVB d : Nat) : Int) := by
    rw [hr2, hr1, hXv]; exact (Int.natCast_emod _ _).symm
  refine safe_idiv1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r3 hr3 => ?_
  have hv3 : r3.item.toInt = ((pid0 d i / nVB d : Nat) : Int) := by
    rw [hr3, hr1, hXv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_nat hp1_31 fun r4 hr4 => ?_
  refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r5 hr5 => ?_
  have hv5 : r5.item.toInt = ((pid1 d i / d.HV : Nat) : Int) := by
    rw [hr5, hr4, hHVv]; exact (Int.natCast_ediv _ _).symm
  refine safe_irem1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r6 hr6 => ?_
  have hv6 : r6.item.toInt = ((pid1 d i % d.HV : Nat) : Int) := by
    rw [hr6, hr4, hHVv]; exact (Int.natCast_emod _ _).symm
  have hcNT : pid0 d i / nVB d < d.NT := by
    have := hp0lt; rw [grid0_eq] at this
    exact (Nat.div_lt_iff_lt_mul hX).mpr (by simpa [nCh, hvv, Nat.mul_comm] using this)
  obtain ⟨hs0, hsN, hk0, hkl⟩ := V.tab_rows hvv hcNT
  have hN := hd.N_lt hvv
  have hB1 := hd.varlen_B hvv
  have hcibd := hd.ci_len hvv
  have hcubd := hd.cu_len hvv
  set c := pid0 d i / nVB d with hc
  have hcuN : ∀ a, a ≤ d.N → 0 ≤ V.cuAt a ∧ V.cuAt a ≤ d.T := fun a ha =>
    ⟨(V.tab0 hvv).trans (cu_mono V hvv (Nat.zero_le a) ha),
      (cu_mono V hvv ha le_rfl).trans (V.tab_top hvv)⟩
  have hseq : seqOf V c < d.N := by unfold seqOf; omega
  have hgeo : geoOf V i = Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV) c (V.chkAt c).toNat
      (V.cuAt (seqOf V c)).toNat (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat := by
    simp [geoOf, hvv, hc]
  have hg := geoOf_ok hd V hi
  rw [hgeo] at hg
  rw [hgeo]
  set g : Geo := Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV) c (V.chkAt c).toNat
      (V.cuAt (seqOf V c)).toNat (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat with hgdef
  have h2v : (IntV.ofInt 2 : I64).toInt = ((2 : Nat) : Int) := by decide
  have h1v : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := by decide
  have hc2 : (r3.item * (IntV.ofInt 2 : I64)).toInt = ((c * 2 : Nat) : Int) := by
    refine IntV.mul_nat hv3 h2v ?_
    have := hp0_31; have := Nat.div_le_self (pid0 d i) (nVB d); omega
  have hk1 : (r3.item * (IntV.ofInt 2 : I64)).toInt = (ciIdx d c 0 : Int) := by
    rw [hc2]; unfold ciIdx; push_cast; ring
  have hk2 : (r3.item * (IntV.ofInt 2 : I64)).toInt + (IntV.ofInt 1 : I32).toInt =
      (ciIdx d c 1 : Int) := by
    rw [hc2, h1v]; unfold ciIdx; push_cast; ring
  have hz1 : IntV.SFits 32 (idxDInt (V.ci c 0)) := by
    show IntV.SFits 32 (V.seqAt c)
    have hN31 : ((d.N : Nat) : Int) < 2 ^ 31 := by exact_mod_cast hN
    simp only [IntV.SFits]
    omega
  -- lines 114–115: the chunk's sequence and chunk number
  refine load_conv_i32 (dt := d.idxD) (b := d.ci) (v := fun _ => V.ci c 0) (n := ciIdx d c 0)
    hd.idxD_dtype (V.hci hvv c 0 hcNT (by norm_num)) ?_ ?_ hz1 fun y8 hy8 => ?_
  · exact addr_ptr_add d.ci hk1
  · exact span_ci_add hvv hk1 hcNT (by norm_num)
  have hn1 : y8.item.toInt = ((seqOf V c : Nat) : Int) := by
    rw [hy8]; show V.seqAt c = _; unfold seqOf; exact (Int.toNat_of_nonneg hs0).symm
  refine load_conv_i64 (dt := d.idxD) (b := d.ci) (v := fun _ => V.ci c 1) (n := ciIdx d c 1)
    hd.idxD_dtype (V.hci hvv c 1 hcNT (by norm_num)) ?_ ?_ fun y10 hy10 => ?_
  · exact addr_ptr_add2 d.ci hk2
  · exact span_ci_add2 hvv hk2 hcNT (by norm_num)
  have hy10v : y10.item.toInt = ((V.chkAt c).toNat : Int) := by
    rw [hy10]; show V.chkAt c = _; exact (Int.toNat_of_nonneg hk0).symm
  -- lines 116–117: the sequence's start and end
  have hk3 : y8.item.toInt = (cuIdx d (seqOf V c) : Int) := hn1
  have hk4 : y8.item.toInt + (IntV.ofInt 1 : I32).toInt = (cuIdx d (seqOf V c + 1) : Int) := by
    rw [hn1, h1v]; unfold cuIdx; push_cast; ring
  refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := fun _ => V.cu (seqOf V c))
    (n := cuIdx d (seqOf V c)) hd.idxD_dtype (V.hcu hvv (seqOf V c) (by omega)) ?_ ?_
    fun y12 hy12 => ?_
  · exact addr_ptr_add d.cu hk3
  · exact span_cu_add hvv hk3 (by omega)
  refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := fun _ => V.cu (seqOf V c + 1))
    (n := cuIdx d (seqOf V c + 1)) hd.idxD_dtype (V.hcu hvv (seqOf V c + 1) (by omega)) ?_ ?_
    fun y14 hy14 => ?_
  · exact addr_ptr_add2 d.cu hk4
  · exact span_cu_add2 hvv hk4 (by omega)
  obtain ⟨hl0, hlT⟩ := hcuN (seqOf V c) (by omega)
  obtain ⟨hh0, hhT⟩ := hcuN (seqOf V c + 1) (by omega)
  have hmono' := cu_mono V hvv (show seqOf V c ≤ seqOf V c + 1 by omega) (by omega)
  have hbs : y12.item.toInt = ((V.cuAt (seqOf V c)).toNat : Int) := by
    rw [hy12]; show V.cuAt (seqOf V c) = _; exact (Int.toNat_of_nonneg hl0).symm
  have hes : y14.item.toInt = ((V.cuAt (seqOf V c + 1)).toNat : Int) := by
    rw [hy14]; show V.cuAt (seqOf V c + 1) = _; exact (Int.toNat_of_nonneg hh0).symm
  have hTn : (y14.item - y12.item).toInt = (g.Tn : Int) := by
    have hTT := hd.T_le
    rw [IntV.sub_nat hes hbs (by omega) (by omega)]
    show (((V.cuAt (seqOf V c + 1)).toNat - (V.cuAt (seqOf V c)).toNat : Nat) : Int) =
      ((V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat : Int)
    omega
  -- line 118: `NT = tl.cdiv(T, BT)`, unused on this path
  have hT63 : IntV.ofInt 63 = (IntV.ofInt ((63 : Nat) : Int) : I64) := rfl
  have h63v : (IntV.ofInt 63 : I64).toInt = ((63 : Nat) : Int) := by decide
  have h64v : (IntV.ofInt 64 : I64).toInt = ((64 : Nat) : Int) := by decide
  have hTT := hd.T_le
  have hsum63 : (y14.item - y12.item + (IntV.ofInt 63 : I64)).toInt = ((g.Tn + 63 : Nat) : Int) := by
    refine IntV.add_nat hTn h63v ?_
    have : g.Tn ≤ d.T := by
      show (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat ≤ d.T
      omega
    omega
  refine safe_idiv1 (x := (y14.item - y12.item + (IntV.ofInt 63 : I64))) (y := (IntV.ofInt 64 : I64))
    (by rw [hsum63]; omega) (by rw [h64v]; norm_num) fun r15 hr15 => ?_
  have hbos : y12.item.toInt = (g.bos : Int) := hbs
  have hiv : r2.item.toInt = (g.iv : Int) := hv2
  have hih : r6.item.toInt = (g.ih : Int) := hv6
  have hit : y10.item.toInt = (g.it : Int) := hy10v
  have hitg' : r3.item.toInt = (g.itg : Int) := hv3
  -- lines 123–127: the head's base pointers
  have hqh := qh_lt hd hg.ih_lt
  have hdv : 0 < d.HV / d.H := by
    obtain ⟨c0, hc0⟩ := hd.hv_dvd'
    have := hd.H_pos
    have : d.HV / d.H = c0 := by rw [hc0]; exact Nat.mul_div_cancel_left c0 this
    rw [this]
    rcases Nat.eq_zero_or_pos c0 with h | h
    · have := hd.HV_pos; rw [hc0, h] at this; simp at this
    · exact h
  have hdv63 : d.HV / d.H < 2 ^ 63 := lt_of_le_of_lt (Nat.div_le_self _ _) (by omega)
  have hdvv : (IntV.ofNat (d.HV / d.H) : I64).toInt = ((d.HV / d.H : Nat) : Int) :=
    IntV.I64.toInt_ofNat hdv63
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r12 hr12 => ?_
  have hv12 : r12.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr12, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r13 hr13 => ?_
  have hv13 : r13.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr13, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_i64_self ?_
  simp only [Tensor.item, Tensor.scalar]
  refine safe_conv_arange64 (by norm_num [BT]) fun xr hxr => ?_
  refine safe_conv_arange64 (by have := bk_le hd; show d.bk ≤ 2 ^ 31; omega) fun xv hxv => ?_
  have hqp := Buf.ptr_zero_add_int d.q (q_off hd hg hbos hv12)
  have hkp := Buf.ptr_zero_add_int d.k (q_off hd hg hbos hv13)
  have hvp := Buf.ptr_zero_add_int d.v (v_off hd hg hbos hih)
  have hop := Buf.ptr_zero_add_int d.o (v_off hd hg hbos hih)
  have hhp := Buf.ptr_zero_add_int d.h (h_off hd hpre hg hitg' hih)
  have hotl := ot_lanes hd hg hit hxr
  have hmtl := mt_lanes hg hTn hotl
  have hovl := ov_lanes hd hg hiv hxv
  have hl := TailLanes.mk hqp hkp hvp hop hhp hotl hmtl hovl
  -- the loop over `K`
  refine loop_safe hd (fun t ht i_k hik bo bA hO hA => trip_svf hP hd hpre hg hl ht hik hO hA hsv) ?_
  intro st hO hA
  -- lines 166–170: the `g_gamma` gate
  refine safe_load_gamma hd hpre hg hGm hih rfl ?_
  refine safe_gamma_idx fun nf hnf => ?_
  refine safe_mul fun bg hbg => ?_
  refine safe_conv_f32_self ?_
  refine safe_math (fun i => hP.mathTotal .exp2 .binary32 _) fun Gh hGh => ?_
  refine safe_mul fun bo' hbo' => ?_
  refine safe_subc fun dd hdd => ?_
  refine safe_conv_f32_self ?_
  refine safe_math (fun i => hP.mathTotal .exp2 .binary32 _) fun Wh hWh => ?_
  refine safe_mul fun bA' hbA' => ?_
  obtain ⟨hOG, hAG⟩ := gateGamma_post hP hd hg hGm hO hA hnf (fun i => hbg (i, ()))
    (fun i => hGh (i, ())) (fun i c => hbo' (i, c, ())) (fun i i' => hdd (i, i', ()))
    (fun i i' => hWh (i, i', ())) (fun i i' => hbA' (i, i', ()))
  -- lines 171–181: the epilogue
  have hV31 : d.V < 2 ^ 31 := by have := hd.V_le; omega
  have hstd32 : Format.Std .binary32 := Or.inr (Or.inr (Or.inl rfl))
  have hstdbf : Format.Std .bfloat16 := Or.inr (Or.inl rfl)
  refine safe_conv_V hV31 ?_
  refine safe_load_v hd hpre hg hl rfl fun bv hbv => ?_
  refine safe_mul fun x1 hx1 => ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun a16 ha16 => ?_
  refine safe_dot (hP.dotTotal cfgBF16 _ _ _) fun Dt hDt => ?_
  refine safe_mul fun x2 hx2 => ?_
  refine safe_addc fun xs hxs => ?_
  refine safe_conv_V hV31 ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun o16 ho16 => ?_
  exact safe_store_o hP hd hpre hg hl rfl hOG hAG hbv (fun i c => hx1 (i, c, ()))
    (fun i k => ha16 (i, k, ())) hDt (fun i c => hx2 (i, c, ())) (fun i c => hxs (i, c, ()))
    (fun i c => ho16 (i, c, ()))


set_option maxHeartbeats 4000000 in
/-- **The `none_some_none_no_svf` signature's body is safe.** -/
theorem safe_none_some_none_no_svf {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {i : Nat}
    (hi : i < grid0 d * (d.B * d.HV)) (hvv : d.varlen = false) (hG : d.useG = false) (hGm : d.useGamma = true) (hsv : d.svf = false) :
    ∀ V : Vv d, Pre d V.m0 → Safe ((launch d).env P) (Rs d) (Wg d (geoOf V i))
      (fun _ m' => Qg V (geoOf V i) (geoOf V i).itg m') V.m0
      ((model d).body ((launch d).ctx i)) := by
  intro V hpre
  rw [model_none_some_none_no_svf hG hGm hvv hsv]
  simp only [Translated.Claims.ChunkFwdO.gen_chunk_fwd_kernel_o_none_some_none_no_svf, Prog.bind_eq, tl.program_id, launch_pid0, launch_pid1]
  have hbk := bk_pos hd
  have hX := nVB_pos hd
  have hXeq := nVB_eq d hbk
  have hgrid := hd.grid0_lt
  have hp0lt : pid0 d i < grid0 d := by
    unfold pid0; exact Nat.mod_lt _ (by
      rcases Nat.eq_zero_or_pos (grid0 d) with h | h
      · rw [h] at hi; simp at hi
      · exact h)
  have hp1lt : pid1 d i < d.B * d.HV := Nat.mod_lt _ (Nat.mul_pos hd.B_pos hd.HV_pos)
  have hp0_31 : pid0 d i < 2 ^ 31 := lt_trans hp0lt hgrid
  have hp1_31 : pid1 d i < 2 ^ 31 := by
    have := hd.grid1_lt; have : pid1 d i < 2 ^ 16 := lt_trans hp1lt this
    omega
  have hHV31 : d.HV < 2 ^ 31 := by have := HV_lt16 hd; omega
  have hXlt : (d.V + (d.bk - 1)) / d.bk < 2 ^ 31 := by
    have : nVB d ≤ grid0 d := by
      rw [grid0_eq]
      refine Nat.le_mul_of_pos_right _ ?_
      rcases Nat.eq_zero_or_pos (nCh d) with h | h
      · have := hp0lt; rw [grid0_eq, h] at this; simp at this
      · exact h
    rw [← hXeq]; omega
  rw [← hXeq]
  have hT22 := hd.T_le
  have hB13 := hd.B_le
  have hT31 : d.T < 2 ^ 31 := hd.T_int32
  have hib : pid1 d i / d.HV < d.B := (Nat.div_lt_iff_lt_mul hd.HV_pos).mpr hp1lt
  have hBT64 : BT = 64 := rfl
  have hY : (d.T + (BT - 1)) / BT ≤ 2 ^ 16 := by rw [hBT64]; omega
  have hNT : NTpad d = (d.T + (BT - 1)) / BT := by
    unfold NTpad
    have : d.T + BT - 1 = d.T + (BT - 1) := by simp [BT]
    rw [this]
  have hHVpos := hd.HV_pos
  have hHV63 : d.HV < 2 ^ 63 := lt_trans hHV31 (by norm_num)
  have hHVv : (IntV.ofNat d.HV : I64).toInt = (d.HV : Int) := IntV.I64.toInt_ofNat hHV63
  have hXv : (IntV.ofNat (nVB d) : I64).toInt = (nVB d : Int) :=
    IntV.I64.toInt_ofNat (by rw [hXeq]; omega)
  -- line 99: the program ids
  refine safe_conv_nat hp0_31 fun r1 hr1 => ?_
  refine safe_irem1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r2 hr2 => ?_
  have hv2 : r2.item.toInt = ((pid0 d i % nVB d : Nat) : Int) := by
    rw [hr2, hr1, hXv]; exact (Int.natCast_emod _ _).symm
  refine safe_idiv1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r3 hr3 => ?_
  have hv3 : r3.item.toInt = ((pid0 d i / nVB d : Nat) : Int) := by
    rw [hr3, hr1, hXv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_nat hp1_31 fun r4 hr4 => ?_
  refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r5 hr5 => ?_
  have hv5 : r5.item.toInt = ((pid1 d i / d.HV : Nat) : Int) := by
    rw [hr5, hr4, hHVv]; exact (Int.natCast_ediv _ _).symm
  refine safe_irem1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r6 hr6 => ?_
  have hv6 : r6.item.toInt = ((pid1 d i % d.HV : Nat) : Int) := by
    rw [hr6, hr4, hHVv]; exact (Int.natCast_emod _ _).symm
  have hcN : pid0 d i / nVB d < NTpad d := (Nat.div_lt_iff_lt_mul hX).mpr (by
    have := hp0lt; rw [grid0_eq] at this
    simpa [nCh, hvv, Nat.mul_comm] using this)
  have hg := geoOf_ok hd V hi
  have hgeo : geoOf V i = Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV)
      (pid1 d i / d.HV * NTpad d + pid0 d i / nVB d) (pid0 d i / nVB d)
      (pid1 d i / d.HV * d.T) d.T := by simp [geoOf, hvv]
  rw [hgeo] at hg
  rw [hgeo]
  set g : Geo := Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV)
      (pid1 d i / d.HV * NTpad d + pid0 d i / nVB d) (pid0 d i / nVB d)
      (pid1 d i / d.HV * d.T) d.T with hgdef
  -- line 117: `NT = tl.cdiv(T, BT)`
  have hTv : (IntV.ofNat d.T : I32).toInt = (d.T : Int) := IntV.I32.toInt_ofNat hT31
  have h63 : (IntV.ofInt 63 : I32).toInt = ((63 : Nat) : Int) := by decide
  have h64 : (IntV.ofInt 64 : I32).toInt = ((64 : Nat) : Int) := by decide
  have hsum63 : (IntV.ofNat d.T + IntV.ofInt 63 : I32).toInt = ((d.T + 63 : Nat) : Int) :=
    IntV.I32.add_nat hTv h63 (by omega)
  refine safe_idiv1 (x := (IntV.ofNat d.T + IntV.ofInt 63 : I32)) (y := (IntV.ofInt 64 : I32))
    (by rw [hsum63]; omega) (by rw [h64]; norm_num) fun r7 hr7 => ?_
  have hv7 : r7.item.toInt = ((NTpad d : Nat) : Int) := by
    rw [hr7, hsum63, h64, hNT]
    simp only [BT]
    rw [← Int.natCast_ediv]
  refine safe_conv_item fun r8 hr8 => ?_
  have hv8 : r8.item.toInt = ((NTpad d : Nat) : Int) := by rw [hr8, hv7]
  refine safe_conv_nat hT31 fun r9 hr9 => ?_
  refine safe_conv_nat hT31 fun r10 hr10 => ?_
  refine safe_conv_nat hT31 fun r11 hr11 => ?_
  have hbT : (r5.item * r9.item).toInt = ((pid1 d i / d.HV * d.T : Nat) : Int) := by
    refine IntV.mul_nat hv5 hr9 ?_
    have : pid1 d i / d.HV * d.T ≤ 8192 * 2 ^ 22 := Nat.mul_le_mul (by omega) (by omega)
    omega
  have hiT : (r5.item * r8.item).toInt = ((pid1 d i / d.HV * NTpad d : Nat) : Int) := by
    refine IntV.mul_nat hv5 hv8 ?_
    have : pid1 d i / d.HV * NTpad d ≤ 8192 * 2 ^ 16 := by
      rw [hNT]; exact Nat.mul_le_mul (by omega) hY
    omega
  have hitg : (r5.item * r8.item + r3.item).toInt =
      ((pid1 d i / d.HV * NTpad d + pid0 d i / nVB d : Nat) : Int) := by
    refine IntV.add_nat hiT hv3 ?_
    have h1 : pid1 d i / d.HV * NTpad d ≤ 8192 * 2 ^ 16 := by
      rw [hNT]; exact Nat.mul_le_mul (by omega) hY
    have h2 : pid0 d i / nVB d < NTpad d := hcN
    rw [hNT] at h2
    have := Nat.div_le_self (pid0 d i) (nVB d)
    omega
  have hbos : (r5.item * r9.item).toInt = (g.bos : Int) := hbT
  have hiv : r2.item.toInt = (g.iv : Int) := hv2
  have hih : r6.item.toInt = (g.ih : Int) := hv6
  have hit : r3.item.toInt = (g.it : Int) := hv3
  have hitg' : (r5.item * r8.item + r3.item).toInt = (g.itg : Int) := hitg
  -- lines 123–127: the head's base pointers
  have hqh := qh_lt hd hg.ih_lt
  have hdv : 0 < d.HV / d.H := by
    obtain ⟨c0, hc0⟩ := hd.hv_dvd'
    have := hd.H_pos
    have : d.HV / d.H = c0 := by rw [hc0]; exact Nat.mul_div_cancel_left c0 this
    rw [this]
    rcases Nat.eq_zero_or_pos c0 with h | h
    · have := hd.HV_pos; rw [hc0, h] at this; simp at this
    · exact h
  have hdv63 : d.HV / d.H < 2 ^ 63 := lt_of_le_of_lt (Nat.div_le_self _ _) (by omega)
  have hdvv : (IntV.ofNat (d.HV / d.H) : I64).toInt = ((d.HV / d.H : Nat) : Int) :=
    IntV.I64.toInt_ofNat hdv63
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r12 hr12 => ?_
  have hv12 : r12.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr12, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r13 hr13 => ?_
  have hv13 : r13.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr13, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_i64_self ?_
  simp only [Tensor.item, Tensor.scalar]
  refine safe_conv_arange64 (by norm_num [BT]) fun xr hxr => ?_
  refine safe_conv_nat hT31 fun r16 hr16 => ?_
  refine safe_conv_arange64 (by have := bk_le hd; show d.bk ≤ 2 ^ 31; omega) fun xv hxv => ?_
  have hTn : r16.item.toInt = (g.Tn : Int) := hr16
  have hqp := Buf.ptr_zero_add_int d.q (q_off hd hg hbos hv12)
  have hkp := Buf.ptr_zero_add_int d.k (q_off hd hg hbos hv13)
  have hvp := Buf.ptr_zero_add_int d.v (v_off hd hg hbos hih)
  have hop := Buf.ptr_zero_add_int d.o (v_off hd hg hbos hih)
  have hhp := Buf.ptr_zero_add_int d.h (h_off hd hpre hg hitg' hih)
  have hotl := ot_lanes hd hg hit hxr
  have hmtl := mt_lanes hg hTn hotl
  have hovl := ov_lanes hd hg hiv hxv
  have hl := TailLanes.mk hqp hkp hvp hop hhp hotl hmtl hovl
  -- the loop over `K`
  refine loop_safe hd (fun t ht i_k hik bo bA hO hA => trip_nosvf hP hd hpre hg hl ht hik hO hA hsv) ?_
  intro st hO hA
  -- lines 166–170: the `g_gamma` gate
  refine safe_load_gamma hd hpre hg hGm hih rfl ?_
  refine safe_gamma_idx fun nf hnf => ?_
  refine safe_mul fun bg hbg => ?_
  refine safe_conv_f32_self ?_
  refine safe_math (fun i => hP.mathTotal .exp2 .binary32 _) fun Gh hGh => ?_
  refine safe_mul fun bo' hbo' => ?_
  refine safe_subc fun dd hdd => ?_
  refine safe_conv_f32_self ?_
  refine safe_math (fun i => hP.mathTotal .exp2 .binary32 _) fun Wh hWh => ?_
  refine safe_mul fun bA' hbA' => ?_
  obtain ⟨hOG, hAG⟩ := gateGamma_post hP hd hg hGm hO hA hnf (fun i => hbg (i, ()))
    (fun i => hGh (i, ())) (fun i c => hbo' (i, c, ())) (fun i i' => hdd (i, i', ()))
    (fun i i' => hWh (i, i', ())) (fun i i' => hbA' (i, i', ()))
  -- lines 171–181: the epilogue
  have hV31 : d.V < 2 ^ 31 := by have := hd.V_le; omega
  have hstd32 : Format.Std .binary32 := Or.inr (Or.inr (Or.inl rfl))
  have hstdbf : Format.Std .bfloat16 := Or.inr (Or.inl rfl)
  refine safe_conv_V hV31 ?_
  refine safe_load_v hd hpre hg hl rfl fun bv hbv => ?_
  refine safe_mul fun x1 hx1 => ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun a16 ha16 => ?_
  refine safe_dot (hP.dotTotal cfgBF16 _ _ _) fun Dt hDt => ?_
  refine safe_mul fun x2 hx2 => ?_
  refine safe_addc fun xs hxs => ?_
  refine safe_conv_V hV31 ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun o16 ho16 => ?_
  exact safe_store_o hP hd hpre hg hl rfl hOG hAG hbv (fun i c => hx1 (i, c, ()))
    (fun i k => ha16 (i, k, ())) hDt (fun i c => hx2 (i, c, ())) (fun i c => hxs (i, c, ()))
    (fun i c => ho16 (i, c, ()))


set_option maxHeartbeats 4000000 in
/-- **The `none_some_i32_no_svf` signature's body is safe.** -/
theorem safe_none_some_i32_no_svf {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {i : Nat}
    (hi : i < grid0 d * (d.B * d.HV)) (hI : d.idxD = .i32) (hvv : d.varlen = true) (hG : d.useG = false) (hGm : d.useGamma = true) (hsv : d.svf = false) :
    ∀ V : Vv d, Pre d V.m0 → Safe ((launch d).env P) (Rs d) (Wg d (geoOf V i))
      (fun _ m' => Qg V (geoOf V i) (geoOf V i).itg m') V.m0
      ((model d).body ((launch d).ctx i)) := by
  obtain ⟨vl, ug, ugm, sv, B, T, H, HV, K, Vd, bk, sc, idt, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ := d
  dsimp only at hI hG hGm hvv hsv
  subst hI hG hGm hvv hsv
  simp only [model, Translated.Claims.ChunkFwdO.chunk_fwd_kernel_o,
    Translated.Claims.ChunkFwdO.gen_chunk_fwd_kernel_o_none_some_i32_no_svf, Prog.bind_eq, Bool.false_eq_true, ↓reduceIte]
  set d : Inst := ⟨true, false, true, false, B, T, H, HV, K, Vd, bk, sc, .i32, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ with hdd
  have hvv : d.varlen = true := rfl
  have hG : d.useG = false := rfl
  have hGm : d.useGamma = true := rfl
  have hsv : d.svf = false := rfl
  intro V hpre
  change Vv d at V
  change Pre d V.m0 at hpre
  simp only [tl.program_id, launch_pid0, launch_pid1]
  have hbk := bk_pos hd
  have hX := nVB_pos hd
  have hXeq := nVB_eq d hbk
  have hgrid := hd.grid0_lt
  have hp0lt : pid0 d i < grid0 d := by
    unfold pid0; exact Nat.mod_lt _ (by
      rcases Nat.eq_zero_or_pos (grid0 d) with h | h
      · rw [h] at hi; simp at hi
      · exact h)
  have hp1lt : pid1 d i < d.B * d.HV := Nat.mod_lt _ (Nat.mul_pos hd.B_pos hd.HV_pos)
  have hp0_31 : pid0 d i < 2 ^ 31 := lt_trans hp0lt hgrid
  have hp1_31 : pid1 d i < 2 ^ 31 := by
    have := hd.grid1_lt; have : pid1 d i < 2 ^ 16 := lt_trans hp1lt this
    omega
  have hHV31 : d.HV < 2 ^ 31 := by have := HV_lt16 hd; omega
  have hXlt : (d.V + (d.bk - 1)) / d.bk < 2 ^ 31 := by
    have : nVB d ≤ grid0 d := by
      rw [grid0_eq]
      refine Nat.le_mul_of_pos_right _ ?_
      rcases Nat.eq_zero_or_pos (nCh d) with h | h
      · have := hp0lt; rw [grid0_eq, h] at this; simp at this
      · exact h
    rw [← hXeq]; omega
  rw [← hXeq]
  have hT22 := hd.T_le
  have hB13 := hd.B_le
  have hT31 : d.T < 2 ^ 31 := hd.T_int32
  have hib : pid1 d i / d.HV < d.B := (Nat.div_lt_iff_lt_mul hd.HV_pos).mpr hp1lt
  have hBT64 : BT = 64 := rfl
  have hY : (d.T + (BT - 1)) / BT ≤ 2 ^ 16 := by rw [hBT64]; omega
  have hNT : NTpad d = (d.T + (BT - 1)) / BT := by
    unfold NTpad
    have : d.T + BT - 1 = d.T + (BT - 1) := by simp [BT]
    rw [this]
  have hHVpos := hd.HV_pos
  have hHV63 : d.HV < 2 ^ 63 := lt_trans hHV31 (by norm_num)
  have hHVv : (IntV.ofNat d.HV : I64).toInt = (d.HV : Int) := IntV.I64.toInt_ofNat hHV63
  have hXv : (IntV.ofNat (nVB d) : I64).toInt = (nVB d : Int) :=
    IntV.I64.toInt_ofNat (by rw [hXeq]; omega)
  -- line 99: the program ids
  refine safe_conv_nat hp0_31 fun r1 hr1 => ?_
  refine safe_irem1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r2 hr2 => ?_
  have hv2 : r2.item.toInt = ((pid0 d i % nVB d : Nat) : Int) := by
    rw [hr2, hr1, hXv]; exact (Int.natCast_emod _ _).symm
  refine safe_idiv1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r3 hr3 => ?_
  have hv3 : r3.item.toInt = ((pid0 d i / nVB d : Nat) : Int) := by
    rw [hr3, hr1, hXv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_nat hp1_31 fun r4 hr4 => ?_
  refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r5 hr5 => ?_
  have hv5 : r5.item.toInt = ((pid1 d i / d.HV : Nat) : Int) := by
    rw [hr5, hr4, hHVv]; exact (Int.natCast_ediv _ _).symm
  refine safe_irem1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r6 hr6 => ?_
  have hv6 : r6.item.toInt = ((pid1 d i % d.HV : Nat) : Int) := by
    rw [hr6, hr4, hHVv]; exact (Int.natCast_emod _ _).symm
  have hcNT : pid0 d i / nVB d < d.NT := by
    have := hp0lt; rw [grid0_eq] at this
    exact (Nat.div_lt_iff_lt_mul hX).mpr (by simpa [nCh, hvv, Nat.mul_comm] using this)
  obtain ⟨hs0, hsN, hk0, hkl⟩ := V.tab_rows hvv hcNT
  have hN := hd.N_lt hvv
  have hB1 := hd.varlen_B hvv
  have hcibd := hd.ci_len hvv
  have hcubd := hd.cu_len hvv
  set c := pid0 d i / nVB d with hc
  have hcuN : ∀ a, a ≤ d.N → 0 ≤ V.cuAt a ∧ V.cuAt a ≤ d.T := fun a ha =>
    ⟨(V.tab0 hvv).trans (cu_mono V hvv (Nat.zero_le a) ha),
      (cu_mono V hvv ha le_rfl).trans (V.tab_top hvv)⟩
  have hseq : seqOf V c < d.N := by unfold seqOf; omega
  have hgeo : geoOf V i = Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV) c (V.chkAt c).toNat
      (V.cuAt (seqOf V c)).toNat (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat := by
    simp [geoOf, hvv, hc]
  have hg := geoOf_ok hd V hi
  rw [hgeo] at hg
  rw [hgeo]
  set g : Geo := Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV) c (V.chkAt c).toNat
      (V.cuAt (seqOf V c)).toNat (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat with hgdef
  have h2v : (IntV.ofInt 2 : I64).toInt = ((2 : Nat) : Int) := by decide
  have h1v : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := by decide
  have hc2 : (r3.item * (IntV.ofInt 2 : I64)).toInt = ((c * 2 : Nat) : Int) := by
    refine IntV.mul_nat hv3 h2v ?_
    have := hp0_31; have := Nat.div_le_self (pid0 d i) (nVB d); omega
  have hk1 : (r3.item * (IntV.ofInt 2 : I64)).toInt = (ciIdx d c 0 : Int) := by
    rw [hc2]; unfold ciIdx; push_cast; ring
  have hk2 : (r3.item * (IntV.ofInt 2 : I64)).toInt + (IntV.ofInt 1 : I32).toInt =
      (ciIdx d c 1 : Int) := by
    rw [hc2, h1v]; unfold ciIdx; push_cast; ring
  have hz1 : IntV.SFits 32 (idxDInt (V.ci c 0)) := by
    show IntV.SFits 32 (V.seqAt c)
    have hN31 : ((d.N : Nat) : Int) < 2 ^ 31 := by exact_mod_cast hN
    simp only [IntV.SFits]
    omega
  -- lines 114–115: the chunk's sequence and chunk number
  refine load_conv_i32 (dt := d.idxD) (b := d.ci) (v := fun _ => V.ci c 0) (n := ciIdx d c 0)
    hd.idxD_dtype (V.hci hvv c 0 hcNT (by norm_num)) ?_ ?_ hz1 fun y8 hy8 => ?_
  · exact addr_ptr_add d.ci hk1
  · exact span_ci_add hvv hk1 hcNT (by norm_num)
  have hn1 : y8.item.toInt = ((seqOf V c : Nat) : Int) := by
    rw [hy8]; show V.seqAt c = _; unfold seqOf; exact (Int.toNat_of_nonneg hs0).symm
  refine load_conv_i64 (dt := d.idxD) (b := d.ci) (v := fun _ => V.ci c 1) (n := ciIdx d c 1)
    hd.idxD_dtype (V.hci hvv c 1 hcNT (by norm_num)) ?_ ?_ fun y10 hy10 => ?_
  · exact addr_ptr_add2 d.ci hk2
  · exact span_ci_add2 hvv hk2 hcNT (by norm_num)
  have hy10v : y10.item.toInt = ((V.chkAt c).toNat : Int) := by
    rw [hy10]; show V.chkAt c = _; exact (Int.toNat_of_nonneg hk0).symm
  -- lines 116–117: the sequence's start and end
  have hk3 : y8.item.toInt = (cuIdx d (seqOf V c) : Int) := hn1
  have hk4 : y8.item.toInt + (IntV.ofInt 1 : I32).toInt = (cuIdx d (seqOf V c + 1) : Int) := by
    rw [hn1, h1v]; unfold cuIdx; push_cast; ring
  refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := fun _ => V.cu (seqOf V c))
    (n := cuIdx d (seqOf V c)) hd.idxD_dtype (V.hcu hvv (seqOf V c) (by omega)) ?_ ?_
    fun y12 hy12 => ?_
  · exact addr_ptr_add d.cu hk3
  · exact span_cu_add hvv hk3 (by omega)
  refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := fun _ => V.cu (seqOf V c + 1))
    (n := cuIdx d (seqOf V c + 1)) hd.idxD_dtype (V.hcu hvv (seqOf V c + 1) (by omega)) ?_ ?_
    fun y14 hy14 => ?_
  · exact addr_ptr_add2 d.cu hk4
  · exact span_cu_add2 hvv hk4 (by omega)
  obtain ⟨hl0, hlT⟩ := hcuN (seqOf V c) (by omega)
  obtain ⟨hh0, hhT⟩ := hcuN (seqOf V c + 1) (by omega)
  have hmono' := cu_mono V hvv (show seqOf V c ≤ seqOf V c + 1 by omega) (by omega)
  have hbs : y12.item.toInt = ((V.cuAt (seqOf V c)).toNat : Int) := by
    rw [hy12]; show V.cuAt (seqOf V c) = _; exact (Int.toNat_of_nonneg hl0).symm
  have hes : y14.item.toInt = ((V.cuAt (seqOf V c + 1)).toNat : Int) := by
    rw [hy14]; show V.cuAt (seqOf V c + 1) = _; exact (Int.toNat_of_nonneg hh0).symm
  have hTn : (y14.item - y12.item).toInt = (g.Tn : Int) := by
    have hTT := hd.T_le
    rw [IntV.sub_nat hes hbs (by omega) (by omega)]
    show (((V.cuAt (seqOf V c + 1)).toNat - (V.cuAt (seqOf V c)).toNat : Nat) : Int) =
      ((V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat : Int)
    omega
  -- line 118: `NT = tl.cdiv(T, BT)`, unused on this path
  have hT63 : IntV.ofInt 63 = (IntV.ofInt ((63 : Nat) : Int) : I64) := rfl
  have h63v : (IntV.ofInt 63 : I64).toInt = ((63 : Nat) : Int) := by decide
  have h64v : (IntV.ofInt 64 : I64).toInt = ((64 : Nat) : Int) := by decide
  have hTT := hd.T_le
  have hsum63 : (y14.item - y12.item + (IntV.ofInt 63 : I64)).toInt = ((g.Tn + 63 : Nat) : Int) := by
    refine IntV.add_nat hTn h63v ?_
    have : g.Tn ≤ d.T := by
      show (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat ≤ d.T
      omega
    omega
  refine safe_idiv1 (x := (y14.item - y12.item + (IntV.ofInt 63 : I64))) (y := (IntV.ofInt 64 : I64))
    (by rw [hsum63]; omega) (by rw [h64v]; norm_num) fun r15 hr15 => ?_
  have hbos : y12.item.toInt = (g.bos : Int) := hbs
  have hiv : r2.item.toInt = (g.iv : Int) := hv2
  have hih : r6.item.toInt = (g.ih : Int) := hv6
  have hit : y10.item.toInt = (g.it : Int) := hy10v
  have hitg' : r3.item.toInt = (g.itg : Int) := hv3
  -- lines 123–127: the head's base pointers
  have hqh := qh_lt hd hg.ih_lt
  have hdv : 0 < d.HV / d.H := by
    obtain ⟨c0, hc0⟩ := hd.hv_dvd'
    have := hd.H_pos
    have : d.HV / d.H = c0 := by rw [hc0]; exact Nat.mul_div_cancel_left c0 this
    rw [this]
    rcases Nat.eq_zero_or_pos c0 with h | h
    · have := hd.HV_pos; rw [hc0, h] at this; simp at this
    · exact h
  have hdv63 : d.HV / d.H < 2 ^ 63 := lt_of_le_of_lt (Nat.div_le_self _ _) (by omega)
  have hdvv : (IntV.ofNat (d.HV / d.H) : I64).toInt = ((d.HV / d.H : Nat) : Int) :=
    IntV.I64.toInt_ofNat hdv63
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r12 hr12 => ?_
  have hv12 : r12.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr12, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r13 hr13 => ?_
  have hv13 : r13.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr13, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_i64_self ?_
  simp only [Tensor.item, Tensor.scalar]
  refine safe_conv_arange64 (by norm_num [BT]) fun xr hxr => ?_
  refine safe_conv_arange64 (by have := bk_le hd; show d.bk ≤ 2 ^ 31; omega) fun xv hxv => ?_
  have hqp := Buf.ptr_zero_add_int d.q (q_off hd hg hbos hv12)
  have hkp := Buf.ptr_zero_add_int d.k (q_off hd hg hbos hv13)
  have hvp := Buf.ptr_zero_add_int d.v (v_off hd hg hbos hih)
  have hop := Buf.ptr_zero_add_int d.o (v_off hd hg hbos hih)
  have hhp := Buf.ptr_zero_add_int d.h (h_off hd hpre hg hitg' hih)
  have hotl := ot_lanes hd hg hit hxr
  have hmtl := mt_lanes hg hTn hotl
  have hovl := ov_lanes hd hg hiv hxv
  have hl := TailLanes.mk hqp hkp hvp hop hhp hotl hmtl hovl
  -- the loop over `K`
  refine loop_safe hd (fun t ht i_k hik bo bA hO hA => trip_nosvf hP hd hpre hg hl ht hik hO hA hsv) ?_
  intro st hO hA
  -- lines 166–170: the `g_gamma` gate
  refine safe_load_gamma hd hpre hg hGm hih rfl ?_
  refine safe_gamma_idx fun nf hnf => ?_
  refine safe_mul fun bg hbg => ?_
  refine safe_conv_f32_self ?_
  refine safe_math (fun i => hP.mathTotal .exp2 .binary32 _) fun Gh hGh => ?_
  refine safe_mul fun bo' hbo' => ?_
  refine safe_subc fun dd hdd => ?_
  refine safe_conv_f32_self ?_
  refine safe_math (fun i => hP.mathTotal .exp2 .binary32 _) fun Wh hWh => ?_
  refine safe_mul fun bA' hbA' => ?_
  obtain ⟨hOG, hAG⟩ := gateGamma_post hP hd hg hGm hO hA hnf (fun i => hbg (i, ()))
    (fun i => hGh (i, ())) (fun i c => hbo' (i, c, ())) (fun i i' => hdd (i, i', ()))
    (fun i i' => hWh (i, i', ())) (fun i i' => hbA' (i, i', ()))
  -- lines 171–181: the epilogue
  have hV31 : d.V < 2 ^ 31 := by have := hd.V_le; omega
  have hstd32 : Format.Std .binary32 := Or.inr (Or.inr (Or.inl rfl))
  have hstdbf : Format.Std .bfloat16 := Or.inr (Or.inl rfl)
  refine safe_conv_V hV31 ?_
  refine safe_load_v hd hpre hg hl rfl fun bv hbv => ?_
  refine safe_mul fun x1 hx1 => ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun a16 ha16 => ?_
  refine safe_dot (hP.dotTotal cfgBF16 _ _ _) fun Dt hDt => ?_
  refine safe_mul fun x2 hx2 => ?_
  refine safe_addc fun xs hxs => ?_
  refine safe_conv_V hV31 ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun o16 ho16 => ?_
  exact safe_store_o hP hd hpre hg hl rfl hOG hAG hbv (fun i c => hx1 (i, c, ()))
    (fun i k => ha16 (i, k, ())) hDt (fun i c => hx2 (i, c, ())) (fun i c => hxs (i, c, ()))
    (fun i c => ho16 (i, c, ()))


set_option maxHeartbeats 4000000 in
/-- **The `none_some_i64_no_svf` signature's body is safe.** -/
theorem safe_none_some_i64_no_svf {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {i : Nat}
    (hi : i < grid0 d * (d.B * d.HV)) (hI : d.idxD = .i64) (hvv : d.varlen = true) (hG : d.useG = false) (hGm : d.useGamma = true) (hsv : d.svf = false) :
    ∀ V : Vv d, Pre d V.m0 → Safe ((launch d).env P) (Rs d) (Wg d (geoOf V i))
      (fun _ m' => Qg V (geoOf V i) (geoOf V i).itg m') V.m0
      ((model d).body ((launch d).ctx i)) := by
  obtain ⟨vl, ug, ugm, sv, B, T, H, HV, K, Vd, bk, sc, idt, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ := d
  dsimp only at hI hG hGm hvv hsv
  subst hI hG hGm hvv hsv
  simp only [model, Translated.Claims.ChunkFwdO.chunk_fwd_kernel_o,
    Translated.Claims.ChunkFwdO.gen_chunk_fwd_kernel_o_none_some_i64_no_svf, Prog.bind_eq, Bool.false_eq_true, ↓reduceIte]
  set d : Inst := ⟨true, false, true, false, B, T, H, HV, K, Vd, bk, sc, .i64, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ with hdd
  have hvv : d.varlen = true := rfl
  have hG : d.useG = false := rfl
  have hGm : d.useGamma = true := rfl
  have hsv : d.svf = false := rfl
  intro V hpre
  change Vv d at V
  change Pre d V.m0 at hpre
  simp only [tl.program_id, launch_pid0, launch_pid1]
  have hbk := bk_pos hd
  have hX := nVB_pos hd
  have hXeq := nVB_eq d hbk
  have hgrid := hd.grid0_lt
  have hp0lt : pid0 d i < grid0 d := by
    unfold pid0; exact Nat.mod_lt _ (by
      rcases Nat.eq_zero_or_pos (grid0 d) with h | h
      · rw [h] at hi; simp at hi
      · exact h)
  have hp1lt : pid1 d i < d.B * d.HV := Nat.mod_lt _ (Nat.mul_pos hd.B_pos hd.HV_pos)
  have hp0_31 : pid0 d i < 2 ^ 31 := lt_trans hp0lt hgrid
  have hp1_31 : pid1 d i < 2 ^ 31 := by
    have := hd.grid1_lt; have : pid1 d i < 2 ^ 16 := lt_trans hp1lt this
    omega
  have hHV31 : d.HV < 2 ^ 31 := by have := HV_lt16 hd; omega
  have hXlt : (d.V + (d.bk - 1)) / d.bk < 2 ^ 31 := by
    have : nVB d ≤ grid0 d := by
      rw [grid0_eq]
      refine Nat.le_mul_of_pos_right _ ?_
      rcases Nat.eq_zero_or_pos (nCh d) with h | h
      · have := hp0lt; rw [grid0_eq, h] at this; simp at this
      · exact h
    rw [← hXeq]; omega
  rw [← hXeq]
  have hT22 := hd.T_le
  have hB13 := hd.B_le
  have hT31 : d.T < 2 ^ 31 := hd.T_int32
  have hib : pid1 d i / d.HV < d.B := (Nat.div_lt_iff_lt_mul hd.HV_pos).mpr hp1lt
  have hBT64 : BT = 64 := rfl
  have hY : (d.T + (BT - 1)) / BT ≤ 2 ^ 16 := by rw [hBT64]; omega
  have hNT : NTpad d = (d.T + (BT - 1)) / BT := by
    unfold NTpad
    have : d.T + BT - 1 = d.T + (BT - 1) := by simp [BT]
    rw [this]
  have hHVpos := hd.HV_pos
  have hHV63 : d.HV < 2 ^ 63 := lt_trans hHV31 (by norm_num)
  have hHVv : (IntV.ofNat d.HV : I64).toInt = (d.HV : Int) := IntV.I64.toInt_ofNat hHV63
  have hXv : (IntV.ofNat (nVB d) : I64).toInt = (nVB d : Int) :=
    IntV.I64.toInt_ofNat (by rw [hXeq]; omega)
  -- line 99: the program ids
  refine safe_conv_nat hp0_31 fun r1 hr1 => ?_
  refine safe_irem1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r2 hr2 => ?_
  have hv2 : r2.item.toInt = ((pid0 d i % nVB d : Nat) : Int) := by
    rw [hr2, hr1, hXv]; exact (Int.natCast_emod _ _).symm
  refine safe_idiv1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r3 hr3 => ?_
  have hv3 : r3.item.toInt = ((pid0 d i / nVB d : Nat) : Int) := by
    rw [hr3, hr1, hXv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_nat hp1_31 fun r4 hr4 => ?_
  refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r5 hr5 => ?_
  have hv5 : r5.item.toInt = ((pid1 d i / d.HV : Nat) : Int) := by
    rw [hr5, hr4, hHVv]; exact (Int.natCast_ediv _ _).symm
  refine safe_irem1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r6 hr6 => ?_
  have hv6 : r6.item.toInt = ((pid1 d i % d.HV : Nat) : Int) := by
    rw [hr6, hr4, hHVv]; exact (Int.natCast_emod _ _).symm
  have hcNT : pid0 d i / nVB d < d.NT := by
    have := hp0lt; rw [grid0_eq] at this
    exact (Nat.div_lt_iff_lt_mul hX).mpr (by simpa [nCh, hvv, Nat.mul_comm] using this)
  obtain ⟨hs0, hsN, hk0, hkl⟩ := V.tab_rows hvv hcNT
  have hN := hd.N_lt hvv
  have hB1 := hd.varlen_B hvv
  have hcibd := hd.ci_len hvv
  have hcubd := hd.cu_len hvv
  set c := pid0 d i / nVB d with hc
  have hcuN : ∀ a, a ≤ d.N → 0 ≤ V.cuAt a ∧ V.cuAt a ≤ d.T := fun a ha =>
    ⟨(V.tab0 hvv).trans (cu_mono V hvv (Nat.zero_le a) ha),
      (cu_mono V hvv ha le_rfl).trans (V.tab_top hvv)⟩
  have hseq : seqOf V c < d.N := by unfold seqOf; omega
  have hgeo : geoOf V i = Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV) c (V.chkAt c).toNat
      (V.cuAt (seqOf V c)).toNat (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat := by
    simp [geoOf, hvv, hc]
  have hg := geoOf_ok hd V hi
  rw [hgeo] at hg
  rw [hgeo]
  set g : Geo := Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV) c (V.chkAt c).toNat
      (V.cuAt (seqOf V c)).toNat (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat with hgdef
  have h2v : (IntV.ofInt 2 : I64).toInt = ((2 : Nat) : Int) := by decide
  have h1v : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := by decide
  have hc2 : (r3.item * (IntV.ofInt 2 : I64)).toInt = ((c * 2 : Nat) : Int) := by
    refine IntV.mul_nat hv3 h2v ?_
    have := hp0_31; have := Nat.div_le_self (pid0 d i) (nVB d); omega
  have hk1 : (r3.item * (IntV.ofInt 2 : I64)).toInt = (ciIdx d c 0 : Int) := by
    rw [hc2]; unfold ciIdx; push_cast; ring
  have hk2 : (r3.item * (IntV.ofInt 2 : I64)).toInt + (IntV.ofInt 1 : I32).toInt =
      (ciIdx d c 1 : Int) := by
    rw [hc2, h1v]; unfold ciIdx; push_cast; ring
  have hz1 : IntV.SFits 32 (idxDInt (V.ci c 0)) := by
    show IntV.SFits 32 (V.seqAt c)
    have hN31 : ((d.N : Nat) : Int) < 2 ^ 31 := by exact_mod_cast hN
    simp only [IntV.SFits]
    omega
  -- lines 114–115: the chunk's sequence and chunk number
  refine load_conv_i32 (dt := d.idxD) (b := d.ci) (v := fun _ => V.ci c 0) (n := ciIdx d c 0)
    hd.idxD_dtype (V.hci hvv c 0 hcNT (by norm_num)) ?_ ?_ hz1 fun y8 hy8 => ?_
  · exact addr_ptr_add d.ci hk1
  · exact span_ci_add hvv hk1 hcNT (by norm_num)
  have hn1 : y8.item.toInt = ((seqOf V c : Nat) : Int) := by
    rw [hy8]; show V.seqAt c = _; unfold seqOf; exact (Int.toNat_of_nonneg hs0).symm
  refine load_conv_i64 (dt := d.idxD) (b := d.ci) (v := fun _ => V.ci c 1) (n := ciIdx d c 1)
    hd.idxD_dtype (V.hci hvv c 1 hcNT (by norm_num)) ?_ ?_ fun y10 hy10 => ?_
  · exact addr_ptr_add2 d.ci hk2
  · exact span_ci_add2 hvv hk2 hcNT (by norm_num)
  have hy10v : y10.item.toInt = ((V.chkAt c).toNat : Int) := by
    rw [hy10]; show V.chkAt c = _; exact (Int.toNat_of_nonneg hk0).symm
  -- lines 116–117: the sequence's start and end
  have hk3 : y8.item.toInt = (cuIdx d (seqOf V c) : Int) := hn1
  have hk4 : y8.item.toInt + (IntV.ofInt 1 : I32).toInt = (cuIdx d (seqOf V c + 1) : Int) := by
    rw [hn1, h1v]; unfold cuIdx; push_cast; ring
  refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := fun _ => V.cu (seqOf V c))
    (n := cuIdx d (seqOf V c)) hd.idxD_dtype (V.hcu hvv (seqOf V c) (by omega)) ?_ ?_
    fun y12 hy12 => ?_
  · exact addr_ptr_add d.cu hk3
  · exact span_cu_add hvv hk3 (by omega)
  refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := fun _ => V.cu (seqOf V c + 1))
    (n := cuIdx d (seqOf V c + 1)) hd.idxD_dtype (V.hcu hvv (seqOf V c + 1) (by omega)) ?_ ?_
    fun y14 hy14 => ?_
  · exact addr_ptr_add2 d.cu hk4
  · exact span_cu_add2 hvv hk4 (by omega)
  obtain ⟨hl0, hlT⟩ := hcuN (seqOf V c) (by omega)
  obtain ⟨hh0, hhT⟩ := hcuN (seqOf V c + 1) (by omega)
  have hmono' := cu_mono V hvv (show seqOf V c ≤ seqOf V c + 1 by omega) (by omega)
  have hbs : y12.item.toInt = ((V.cuAt (seqOf V c)).toNat : Int) := by
    rw [hy12]; show V.cuAt (seqOf V c) = _; exact (Int.toNat_of_nonneg hl0).symm
  have hes : y14.item.toInt = ((V.cuAt (seqOf V c + 1)).toNat : Int) := by
    rw [hy14]; show V.cuAt (seqOf V c + 1) = _; exact (Int.toNat_of_nonneg hh0).symm
  have hTn : (y14.item - y12.item).toInt = (g.Tn : Int) := by
    have hTT := hd.T_le
    rw [IntV.sub_nat hes hbs (by omega) (by omega)]
    show (((V.cuAt (seqOf V c + 1)).toNat - (V.cuAt (seqOf V c)).toNat : Nat) : Int) =
      ((V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat : Int)
    omega
  -- line 118: `NT = tl.cdiv(T, BT)`, unused on this path
  have hT63 : IntV.ofInt 63 = (IntV.ofInt ((63 : Nat) : Int) : I64) := rfl
  have h63v : (IntV.ofInt 63 : I64).toInt = ((63 : Nat) : Int) := by decide
  have h64v : (IntV.ofInt 64 : I64).toInt = ((64 : Nat) : Int) := by decide
  have hTT := hd.T_le
  have hsum63 : (y14.item - y12.item + (IntV.ofInt 63 : I64)).toInt = ((g.Tn + 63 : Nat) : Int) := by
    refine IntV.add_nat hTn h63v ?_
    have : g.Tn ≤ d.T := by
      show (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat ≤ d.T
      omega
    omega
  refine safe_idiv1 (x := (y14.item - y12.item + (IntV.ofInt 63 : I64))) (y := (IntV.ofInt 64 : I64))
    (by rw [hsum63]; omega) (by rw [h64v]; norm_num) fun r15 hr15 => ?_
  have hbos : y12.item.toInt = (g.bos : Int) := hbs
  have hiv : r2.item.toInt = (g.iv : Int) := hv2
  have hih : r6.item.toInt = (g.ih : Int) := hv6
  have hit : y10.item.toInt = (g.it : Int) := hy10v
  have hitg' : r3.item.toInt = (g.itg : Int) := hv3
  -- lines 123–127: the head's base pointers
  have hqh := qh_lt hd hg.ih_lt
  have hdv : 0 < d.HV / d.H := by
    obtain ⟨c0, hc0⟩ := hd.hv_dvd'
    have := hd.H_pos
    have : d.HV / d.H = c0 := by rw [hc0]; exact Nat.mul_div_cancel_left c0 this
    rw [this]
    rcases Nat.eq_zero_or_pos c0 with h | h
    · have := hd.HV_pos; rw [hc0, h] at this; simp at this
    · exact h
  have hdv63 : d.HV / d.H < 2 ^ 63 := lt_of_le_of_lt (Nat.div_le_self _ _) (by omega)
  have hdvv : (IntV.ofNat (d.HV / d.H) : I64).toInt = ((d.HV / d.H : Nat) : Int) :=
    IntV.I64.toInt_ofNat hdv63
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r12 hr12 => ?_
  have hv12 : r12.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr12, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r13 hr13 => ?_
  have hv13 : r13.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr13, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_i64_self ?_
  simp only [Tensor.item, Tensor.scalar]
  refine safe_conv_arange64 (by norm_num [BT]) fun xr hxr => ?_
  refine safe_conv_arange64 (by have := bk_le hd; show d.bk ≤ 2 ^ 31; omega) fun xv hxv => ?_
  have hqp := Buf.ptr_zero_add_int d.q (q_off hd hg hbos hv12)
  have hkp := Buf.ptr_zero_add_int d.k (q_off hd hg hbos hv13)
  have hvp := Buf.ptr_zero_add_int d.v (v_off hd hg hbos hih)
  have hop := Buf.ptr_zero_add_int d.o (v_off hd hg hbos hih)
  have hhp := Buf.ptr_zero_add_int d.h (h_off hd hpre hg hitg' hih)
  have hotl := ot_lanes hd hg hit hxr
  have hmtl := mt_lanes hg hTn hotl
  have hovl := ov_lanes hd hg hiv hxv
  have hl := TailLanes.mk hqp hkp hvp hop hhp hotl hmtl hovl
  -- the loop over `K`
  refine loop_safe hd (fun t ht i_k hik bo bA hO hA => trip_nosvf hP hd hpre hg hl ht hik hO hA hsv) ?_
  intro st hO hA
  -- lines 166–170: the `g_gamma` gate
  refine safe_load_gamma hd hpre hg hGm hih rfl ?_
  refine safe_gamma_idx fun nf hnf => ?_
  refine safe_mul fun bg hbg => ?_
  refine safe_conv_f32_self ?_
  refine safe_math (fun i => hP.mathTotal .exp2 .binary32 _) fun Gh hGh => ?_
  refine safe_mul fun bo' hbo' => ?_
  refine safe_subc fun dd hdd => ?_
  refine safe_conv_f32_self ?_
  refine safe_math (fun i => hP.mathTotal .exp2 .binary32 _) fun Wh hWh => ?_
  refine safe_mul fun bA' hbA' => ?_
  obtain ⟨hOG, hAG⟩ := gateGamma_post hP hd hg hGm hO hA hnf (fun i => hbg (i, ()))
    (fun i => hGh (i, ())) (fun i c => hbo' (i, c, ())) (fun i i' => hdd (i, i', ()))
    (fun i i' => hWh (i, i', ())) (fun i i' => hbA' (i, i', ()))
  -- lines 171–181: the epilogue
  have hV31 : d.V < 2 ^ 31 := by have := hd.V_le; omega
  have hstd32 : Format.Std .binary32 := Or.inr (Or.inr (Or.inl rfl))
  have hstdbf : Format.Std .bfloat16 := Or.inr (Or.inl rfl)
  refine safe_conv_V hV31 ?_
  refine safe_load_v hd hpre hg hl rfl fun bv hbv => ?_
  refine safe_mul fun x1 hx1 => ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun a16 ha16 => ?_
  refine safe_dot (hP.dotTotal cfgBF16 _ _ _) fun Dt hDt => ?_
  refine safe_mul fun x2 hx2 => ?_
  refine safe_addc fun xs hxs => ?_
  refine safe_conv_V hV31 ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun o16 ho16 => ?_
  exact safe_store_o hP hd hpre hg hl rfl hOG hAG hbv (fun i c => hx1 (i, c, ()))
    (fun i k => ha16 (i, k, ())) hDt (fun i c => hx2 (i, c, ())) (fun i c => hxs (i, c, ()))
    (fun i c => ho16 (i, c, ()))


set_option maxHeartbeats 4000000 in
/-- **The `none_none_none_svf` signature's body is safe.** -/
theorem safe_none_none_none_svf {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {i : Nat}
    (hi : i < grid0 d * (d.B * d.HV)) (hvv : d.varlen = false) (hG : d.useG = false) (hGm : d.useGamma = false) (hsv : d.svf = true) :
    ∀ V : Vv d, Pre d V.m0 → Safe ((launch d).env P) (Rs d) (Wg d (geoOf V i))
      (fun _ m' => Qg V (geoOf V i) (geoOf V i).itg m') V.m0
      ((model d).body ((launch d).ctx i)) := by
  intro V hpre
  rw [model_none_none_none_svf hG hGm hvv hsv]
  simp only [Translated.Claims.ChunkFwdO.gen_chunk_fwd_kernel_o_none_none_none_svf, Prog.bind_eq, tl.program_id, launch_pid0, launch_pid1]
  have hbk := bk_pos hd
  have hX := nVB_pos hd
  have hXeq := nVB_eq d hbk
  have hgrid := hd.grid0_lt
  have hp0lt : pid0 d i < grid0 d := by
    unfold pid0; exact Nat.mod_lt _ (by
      rcases Nat.eq_zero_or_pos (grid0 d) with h | h
      · rw [h] at hi; simp at hi
      · exact h)
  have hp1lt : pid1 d i < d.B * d.HV := Nat.mod_lt _ (Nat.mul_pos hd.B_pos hd.HV_pos)
  have hp0_31 : pid0 d i < 2 ^ 31 := lt_trans hp0lt hgrid
  have hp1_31 : pid1 d i < 2 ^ 31 := by
    have := hd.grid1_lt; have : pid1 d i < 2 ^ 16 := lt_trans hp1lt this
    omega
  have hHV31 : d.HV < 2 ^ 31 := by have := HV_lt16 hd; omega
  have hXlt : (d.V + (d.bk - 1)) / d.bk < 2 ^ 31 := by
    have : nVB d ≤ grid0 d := by
      rw [grid0_eq]
      refine Nat.le_mul_of_pos_right _ ?_
      rcases Nat.eq_zero_or_pos (nCh d) with h | h
      · have := hp0lt; rw [grid0_eq, h] at this; simp at this
      · exact h
    rw [← hXeq]; omega
  rw [← hXeq]
  have hT22 := hd.T_le
  have hB13 := hd.B_le
  have hT31 : d.T < 2 ^ 31 := hd.T_int32
  have hib : pid1 d i / d.HV < d.B := (Nat.div_lt_iff_lt_mul hd.HV_pos).mpr hp1lt
  have hBT64 : BT = 64 := rfl
  have hY : (d.T + (BT - 1)) / BT ≤ 2 ^ 16 := by rw [hBT64]; omega
  have hNT : NTpad d = (d.T + (BT - 1)) / BT := by
    unfold NTpad
    have : d.T + BT - 1 = d.T + (BT - 1) := by simp [BT]
    rw [this]
  have hHVpos := hd.HV_pos
  have hHV63 : d.HV < 2 ^ 63 := lt_trans hHV31 (by norm_num)
  have hHVv : (IntV.ofNat d.HV : I64).toInt = (d.HV : Int) := IntV.I64.toInt_ofNat hHV63
  have hXv : (IntV.ofNat (nVB d) : I64).toInt = (nVB d : Int) :=
    IntV.I64.toInt_ofNat (by rw [hXeq]; omega)
  -- line 99: the program ids
  refine safe_conv_nat hp0_31 fun r1 hr1 => ?_
  refine safe_irem1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r2 hr2 => ?_
  have hv2 : r2.item.toInt = ((pid0 d i % nVB d : Nat) : Int) := by
    rw [hr2, hr1, hXv]; exact (Int.natCast_emod _ _).symm
  refine safe_idiv1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r3 hr3 => ?_
  have hv3 : r3.item.toInt = ((pid0 d i / nVB d : Nat) : Int) := by
    rw [hr3, hr1, hXv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_nat hp1_31 fun r4 hr4 => ?_
  refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r5 hr5 => ?_
  have hv5 : r5.item.toInt = ((pid1 d i / d.HV : Nat) : Int) := by
    rw [hr5, hr4, hHVv]; exact (Int.natCast_ediv _ _).symm
  refine safe_irem1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r6 hr6 => ?_
  have hv6 : r6.item.toInt = ((pid1 d i % d.HV : Nat) : Int) := by
    rw [hr6, hr4, hHVv]; exact (Int.natCast_emod _ _).symm
  have hcN : pid0 d i / nVB d < NTpad d := (Nat.div_lt_iff_lt_mul hX).mpr (by
    have := hp0lt; rw [grid0_eq] at this
    simpa [nCh, hvv, Nat.mul_comm] using this)
  have hg := geoOf_ok hd V hi
  have hgeo : geoOf V i = Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV)
      (pid1 d i / d.HV * NTpad d + pid0 d i / nVB d) (pid0 d i / nVB d)
      (pid1 d i / d.HV * d.T) d.T := by simp [geoOf, hvv]
  rw [hgeo] at hg
  rw [hgeo]
  set g : Geo := Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV)
      (pid1 d i / d.HV * NTpad d + pid0 d i / nVB d) (pid0 d i / nVB d)
      (pid1 d i / d.HV * d.T) d.T with hgdef
  -- line 117: `NT = tl.cdiv(T, BT)`
  have hTv : (IntV.ofNat d.T : I32).toInt = (d.T : Int) := IntV.I32.toInt_ofNat hT31
  have h63 : (IntV.ofInt 63 : I32).toInt = ((63 : Nat) : Int) := by decide
  have h64 : (IntV.ofInt 64 : I32).toInt = ((64 : Nat) : Int) := by decide
  have hsum63 : (IntV.ofNat d.T + IntV.ofInt 63 : I32).toInt = ((d.T + 63 : Nat) : Int) :=
    IntV.I32.add_nat hTv h63 (by omega)
  refine safe_idiv1 (x := (IntV.ofNat d.T + IntV.ofInt 63 : I32)) (y := (IntV.ofInt 64 : I32))
    (by rw [hsum63]; omega) (by rw [h64]; norm_num) fun r7 hr7 => ?_
  have hv7 : r7.item.toInt = ((NTpad d : Nat) : Int) := by
    rw [hr7, hsum63, h64, hNT]
    simp only [BT]
    rw [← Int.natCast_ediv]
  refine safe_conv_item fun r8 hr8 => ?_
  have hv8 : r8.item.toInt = ((NTpad d : Nat) : Int) := by rw [hr8, hv7]
  refine safe_conv_nat hT31 fun r9 hr9 => ?_
  refine safe_conv_nat hT31 fun r10 hr10 => ?_
  refine safe_conv_nat hT31 fun r11 hr11 => ?_
  have hbT : (r5.item * r9.item).toInt = ((pid1 d i / d.HV * d.T : Nat) : Int) := by
    refine IntV.mul_nat hv5 hr9 ?_
    have : pid1 d i / d.HV * d.T ≤ 8192 * 2 ^ 22 := Nat.mul_le_mul (by omega) (by omega)
    omega
  have hiT : (r5.item * r8.item).toInt = ((pid1 d i / d.HV * NTpad d : Nat) : Int) := by
    refine IntV.mul_nat hv5 hv8 ?_
    have : pid1 d i / d.HV * NTpad d ≤ 8192 * 2 ^ 16 := by
      rw [hNT]; exact Nat.mul_le_mul (by omega) hY
    omega
  have hitg : (r5.item * r8.item + r3.item).toInt =
      ((pid1 d i / d.HV * NTpad d + pid0 d i / nVB d : Nat) : Int) := by
    refine IntV.add_nat hiT hv3 ?_
    have h1 : pid1 d i / d.HV * NTpad d ≤ 8192 * 2 ^ 16 := by
      rw [hNT]; exact Nat.mul_le_mul (by omega) hY
    have h2 : pid0 d i / nVB d < NTpad d := hcN
    rw [hNT] at h2
    have := Nat.div_le_self (pid0 d i) (nVB d)
    omega
  have hbos : (r5.item * r9.item).toInt = (g.bos : Int) := hbT
  have hiv : r2.item.toInt = (g.iv : Int) := hv2
  have hih : r6.item.toInt = (g.ih : Int) := hv6
  have hit : r3.item.toInt = (g.it : Int) := hv3
  have hitg' : (r5.item * r8.item + r3.item).toInt = (g.itg : Int) := hitg
  -- lines 123–127: the head's base pointers
  have hqh := qh_lt hd hg.ih_lt
  have hdv : 0 < d.HV / d.H := by
    obtain ⟨c0, hc0⟩ := hd.hv_dvd'
    have := hd.H_pos
    have : d.HV / d.H = c0 := by rw [hc0]; exact Nat.mul_div_cancel_left c0 this
    rw [this]
    rcases Nat.eq_zero_or_pos c0 with h | h
    · have := hd.HV_pos; rw [hc0, h] at this; simp at this
    · exact h
  have hdv63 : d.HV / d.H < 2 ^ 63 := lt_of_le_of_lt (Nat.div_le_self _ _) (by omega)
  have hdvv : (IntV.ofNat (d.HV / d.H) : I64).toInt = ((d.HV / d.H : Nat) : Int) :=
    IntV.I64.toInt_ofNat hdv63
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r12 hr12 => ?_
  have hv12 : r12.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr12, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r13 hr13 => ?_
  have hv13 : r13.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr13, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_i64_self ?_
  simp only [Tensor.item, Tensor.scalar]
  refine safe_conv_arange64 (by norm_num [BT]) fun xr hxr => ?_
  refine safe_conv_nat hT31 fun r16 hr16 => ?_
  refine safe_conv_arange64 (by have := bk_le hd; show d.bk ≤ 2 ^ 31; omega) fun xv hxv => ?_
  have hTn : r16.item.toInt = (g.Tn : Int) := hr16
  have hqp := Buf.ptr_zero_add_int d.q (q_off hd hg hbos hv12)
  have hkp := Buf.ptr_zero_add_int d.k (q_off hd hg hbos hv13)
  have hvp := Buf.ptr_zero_add_int d.v (v_off hd hg hbos hih)
  have hop := Buf.ptr_zero_add_int d.o (v_off hd hg hbos hih)
  have hhp := Buf.ptr_zero_add_int d.h (h_off hd hpre hg hitg' hih)
  have hotl := ot_lanes hd hg hit hxr
  have hmtl := mt_lanes hg hTn hotl
  have hovl := ov_lanes hd hg hiv hxv
  have hl := TailLanes.mk hqp hkp hvp hop hhp hotl hmtl hovl
  -- the loop over `K`
  refine loop_safe hd (fun t ht i_k hik bo bA hO hA => trip_svf hP hd hpre hg hl ht hik hO hA hsv) ?_
  intro st hO hA
  obtain ⟨hOG, hAG⟩ := gateNone_post hd hg hG hGm hO hA
  -- lines 171–181: the epilogue
  have hV31 : d.V < 2 ^ 31 := by have := hd.V_le; omega
  have hstd32 : Format.Std .binary32 := Or.inr (Or.inr (Or.inl rfl))
  have hstdbf : Format.Std .bfloat16 := Or.inr (Or.inl rfl)
  refine safe_conv_V hV31 ?_
  refine safe_load_v hd hpre hg hl rfl fun bv hbv => ?_
  refine safe_mul fun x1 hx1 => ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun a16 ha16 => ?_
  refine safe_dot (hP.dotTotal cfgBF16 _ _ _) fun Dt hDt => ?_
  refine safe_mul fun x2 hx2 => ?_
  refine safe_addc fun xs hxs => ?_
  refine safe_conv_V hV31 ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun o16 ho16 => ?_
  exact safe_store_o hP hd hpre hg hl rfl hOG hAG hbv (fun i c => hx1 (i, c, ()))
    (fun i k => ha16 (i, k, ())) hDt (fun i c => hx2 (i, c, ())) (fun i c => hxs (i, c, ()))
    (fun i c => ho16 (i, c, ()))


set_option maxHeartbeats 4000000 in
/-- **The `none_none_i32_svf` signature's body is safe.** -/
theorem safe_none_none_i32_svf {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {i : Nat}
    (hi : i < grid0 d * (d.B * d.HV)) (hI : d.idxD = .i32) (hvv : d.varlen = true) (hG : d.useG = false) (hGm : d.useGamma = false) (hsv : d.svf = true) :
    ∀ V : Vv d, Pre d V.m0 → Safe ((launch d).env P) (Rs d) (Wg d (geoOf V i))
      (fun _ m' => Qg V (geoOf V i) (geoOf V i).itg m') V.m0
      ((model d).body ((launch d).ctx i)) := by
  obtain ⟨vl, ug, ugm, sv, B, T, H, HV, K, Vd, bk, sc, idt, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ := d
  dsimp only at hI hG hGm hvv hsv
  subst hI hG hGm hvv hsv
  simp only [model, Translated.Claims.ChunkFwdO.chunk_fwd_kernel_o,
    Translated.Claims.ChunkFwdO.gen_chunk_fwd_kernel_o_none_none_i32_svf, Prog.bind_eq, Bool.false_eq_true, ↓reduceIte]
  set d : Inst := ⟨true, false, false, true, B, T, H, HV, K, Vd, bk, sc, .i32, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ with hdd
  have hvv : d.varlen = true := rfl
  have hG : d.useG = false := rfl
  have hGm : d.useGamma = false := rfl
  have hsv : d.svf = true := rfl
  intro V hpre
  change Vv d at V
  change Pre d V.m0 at hpre
  simp only [tl.program_id, launch_pid0, launch_pid1]
  have hbk := bk_pos hd
  have hX := nVB_pos hd
  have hXeq := nVB_eq d hbk
  have hgrid := hd.grid0_lt
  have hp0lt : pid0 d i < grid0 d := by
    unfold pid0; exact Nat.mod_lt _ (by
      rcases Nat.eq_zero_or_pos (grid0 d) with h | h
      · rw [h] at hi; simp at hi
      · exact h)
  have hp1lt : pid1 d i < d.B * d.HV := Nat.mod_lt _ (Nat.mul_pos hd.B_pos hd.HV_pos)
  have hp0_31 : pid0 d i < 2 ^ 31 := lt_trans hp0lt hgrid
  have hp1_31 : pid1 d i < 2 ^ 31 := by
    have := hd.grid1_lt; have : pid1 d i < 2 ^ 16 := lt_trans hp1lt this
    omega
  have hHV31 : d.HV < 2 ^ 31 := by have := HV_lt16 hd; omega
  have hXlt : (d.V + (d.bk - 1)) / d.bk < 2 ^ 31 := by
    have : nVB d ≤ grid0 d := by
      rw [grid0_eq]
      refine Nat.le_mul_of_pos_right _ ?_
      rcases Nat.eq_zero_or_pos (nCh d) with h | h
      · have := hp0lt; rw [grid0_eq, h] at this; simp at this
      · exact h
    rw [← hXeq]; omega
  rw [← hXeq]
  have hT22 := hd.T_le
  have hB13 := hd.B_le
  have hT31 : d.T < 2 ^ 31 := hd.T_int32
  have hib : pid1 d i / d.HV < d.B := (Nat.div_lt_iff_lt_mul hd.HV_pos).mpr hp1lt
  have hBT64 : BT = 64 := rfl
  have hY : (d.T + (BT - 1)) / BT ≤ 2 ^ 16 := by rw [hBT64]; omega
  have hNT : NTpad d = (d.T + (BT - 1)) / BT := by
    unfold NTpad
    have : d.T + BT - 1 = d.T + (BT - 1) := by simp [BT]
    rw [this]
  have hHVpos := hd.HV_pos
  have hHV63 : d.HV < 2 ^ 63 := lt_trans hHV31 (by norm_num)
  have hHVv : (IntV.ofNat d.HV : I64).toInt = (d.HV : Int) := IntV.I64.toInt_ofNat hHV63
  have hXv : (IntV.ofNat (nVB d) : I64).toInt = (nVB d : Int) :=
    IntV.I64.toInt_ofNat (by rw [hXeq]; omega)
  -- line 99: the program ids
  refine safe_conv_nat hp0_31 fun r1 hr1 => ?_
  refine safe_irem1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r2 hr2 => ?_
  have hv2 : r2.item.toInt = ((pid0 d i % nVB d : Nat) : Int) := by
    rw [hr2, hr1, hXv]; exact (Int.natCast_emod _ _).symm
  refine safe_idiv1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r3 hr3 => ?_
  have hv3 : r3.item.toInt = ((pid0 d i / nVB d : Nat) : Int) := by
    rw [hr3, hr1, hXv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_nat hp1_31 fun r4 hr4 => ?_
  refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r5 hr5 => ?_
  have hv5 : r5.item.toInt = ((pid1 d i / d.HV : Nat) : Int) := by
    rw [hr5, hr4, hHVv]; exact (Int.natCast_ediv _ _).symm
  refine safe_irem1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r6 hr6 => ?_
  have hv6 : r6.item.toInt = ((pid1 d i % d.HV : Nat) : Int) := by
    rw [hr6, hr4, hHVv]; exact (Int.natCast_emod _ _).symm
  have hcNT : pid0 d i / nVB d < d.NT := by
    have := hp0lt; rw [grid0_eq] at this
    exact (Nat.div_lt_iff_lt_mul hX).mpr (by simpa [nCh, hvv, Nat.mul_comm] using this)
  obtain ⟨hs0, hsN, hk0, hkl⟩ := V.tab_rows hvv hcNT
  have hN := hd.N_lt hvv
  have hB1 := hd.varlen_B hvv
  have hcibd := hd.ci_len hvv
  have hcubd := hd.cu_len hvv
  set c := pid0 d i / nVB d with hc
  have hcuN : ∀ a, a ≤ d.N → 0 ≤ V.cuAt a ∧ V.cuAt a ≤ d.T := fun a ha =>
    ⟨(V.tab0 hvv).trans (cu_mono V hvv (Nat.zero_le a) ha),
      (cu_mono V hvv ha le_rfl).trans (V.tab_top hvv)⟩
  have hseq : seqOf V c < d.N := by unfold seqOf; omega
  have hgeo : geoOf V i = Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV) c (V.chkAt c).toNat
      (V.cuAt (seqOf V c)).toNat (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat := by
    simp [geoOf, hvv, hc]
  have hg := geoOf_ok hd V hi
  rw [hgeo] at hg
  rw [hgeo]
  set g : Geo := Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV) c (V.chkAt c).toNat
      (V.cuAt (seqOf V c)).toNat (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat with hgdef
  have h2v : (IntV.ofInt 2 : I64).toInt = ((2 : Nat) : Int) := by decide
  have h1v : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := by decide
  have hc2 : (r3.item * (IntV.ofInt 2 : I64)).toInt = ((c * 2 : Nat) : Int) := by
    refine IntV.mul_nat hv3 h2v ?_
    have := hp0_31; have := Nat.div_le_self (pid0 d i) (nVB d); omega
  have hk1 : (r3.item * (IntV.ofInt 2 : I64)).toInt = (ciIdx d c 0 : Int) := by
    rw [hc2]; unfold ciIdx; push_cast; ring
  have hk2 : (r3.item * (IntV.ofInt 2 : I64)).toInt + (IntV.ofInt 1 : I32).toInt =
      (ciIdx d c 1 : Int) := by
    rw [hc2, h1v]; unfold ciIdx; push_cast; ring
  have hz1 : IntV.SFits 32 (idxDInt (V.ci c 0)) := by
    show IntV.SFits 32 (V.seqAt c)
    have hN31 : ((d.N : Nat) : Int) < 2 ^ 31 := by exact_mod_cast hN
    simp only [IntV.SFits]
    omega
  -- lines 114–115: the chunk's sequence and chunk number
  refine load_conv_i32 (dt := d.idxD) (b := d.ci) (v := fun _ => V.ci c 0) (n := ciIdx d c 0)
    hd.idxD_dtype (V.hci hvv c 0 hcNT (by norm_num)) ?_ ?_ hz1 fun y8 hy8 => ?_
  · exact addr_ptr_add d.ci hk1
  · exact span_ci_add hvv hk1 hcNT (by norm_num)
  have hn1 : y8.item.toInt = ((seqOf V c : Nat) : Int) := by
    rw [hy8]; show V.seqAt c = _; unfold seqOf; exact (Int.toNat_of_nonneg hs0).symm
  refine load_conv_i64 (dt := d.idxD) (b := d.ci) (v := fun _ => V.ci c 1) (n := ciIdx d c 1)
    hd.idxD_dtype (V.hci hvv c 1 hcNT (by norm_num)) ?_ ?_ fun y10 hy10 => ?_
  · exact addr_ptr_add2 d.ci hk2
  · exact span_ci_add2 hvv hk2 hcNT (by norm_num)
  have hy10v : y10.item.toInt = ((V.chkAt c).toNat : Int) := by
    rw [hy10]; show V.chkAt c = _; exact (Int.toNat_of_nonneg hk0).symm
  -- lines 116–117: the sequence's start and end
  have hk3 : y8.item.toInt = (cuIdx d (seqOf V c) : Int) := hn1
  have hk4 : y8.item.toInt + (IntV.ofInt 1 : I32).toInt = (cuIdx d (seqOf V c + 1) : Int) := by
    rw [hn1, h1v]; unfold cuIdx; push_cast; ring
  refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := fun _ => V.cu (seqOf V c))
    (n := cuIdx d (seqOf V c)) hd.idxD_dtype (V.hcu hvv (seqOf V c) (by omega)) ?_ ?_
    fun y12 hy12 => ?_
  · exact addr_ptr_add d.cu hk3
  · exact span_cu_add hvv hk3 (by omega)
  refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := fun _ => V.cu (seqOf V c + 1))
    (n := cuIdx d (seqOf V c + 1)) hd.idxD_dtype (V.hcu hvv (seqOf V c + 1) (by omega)) ?_ ?_
    fun y14 hy14 => ?_
  · exact addr_ptr_add2 d.cu hk4
  · exact span_cu_add2 hvv hk4 (by omega)
  obtain ⟨hl0, hlT⟩ := hcuN (seqOf V c) (by omega)
  obtain ⟨hh0, hhT⟩ := hcuN (seqOf V c + 1) (by omega)
  have hmono' := cu_mono V hvv (show seqOf V c ≤ seqOf V c + 1 by omega) (by omega)
  have hbs : y12.item.toInt = ((V.cuAt (seqOf V c)).toNat : Int) := by
    rw [hy12]; show V.cuAt (seqOf V c) = _; exact (Int.toNat_of_nonneg hl0).symm
  have hes : y14.item.toInt = ((V.cuAt (seqOf V c + 1)).toNat : Int) := by
    rw [hy14]; show V.cuAt (seqOf V c + 1) = _; exact (Int.toNat_of_nonneg hh0).symm
  have hTn : (y14.item - y12.item).toInt = (g.Tn : Int) := by
    have hTT := hd.T_le
    rw [IntV.sub_nat hes hbs (by omega) (by omega)]
    show (((V.cuAt (seqOf V c + 1)).toNat - (V.cuAt (seqOf V c)).toNat : Nat) : Int) =
      ((V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat : Int)
    omega
  -- line 118: `NT = tl.cdiv(T, BT)`, unused on this path
  have hT63 : IntV.ofInt 63 = (IntV.ofInt ((63 : Nat) : Int) : I64) := rfl
  have h63v : (IntV.ofInt 63 : I64).toInt = ((63 : Nat) : Int) := by decide
  have h64v : (IntV.ofInt 64 : I64).toInt = ((64 : Nat) : Int) := by decide
  have hTT := hd.T_le
  have hsum63 : (y14.item - y12.item + (IntV.ofInt 63 : I64)).toInt = ((g.Tn + 63 : Nat) : Int) := by
    refine IntV.add_nat hTn h63v ?_
    have : g.Tn ≤ d.T := by
      show (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat ≤ d.T
      omega
    omega
  refine safe_idiv1 (x := (y14.item - y12.item + (IntV.ofInt 63 : I64))) (y := (IntV.ofInt 64 : I64))
    (by rw [hsum63]; omega) (by rw [h64v]; norm_num) fun r15 hr15 => ?_
  have hbos : y12.item.toInt = (g.bos : Int) := hbs
  have hiv : r2.item.toInt = (g.iv : Int) := hv2
  have hih : r6.item.toInt = (g.ih : Int) := hv6
  have hit : y10.item.toInt = (g.it : Int) := hy10v
  have hitg' : r3.item.toInt = (g.itg : Int) := hv3
  -- lines 123–127: the head's base pointers
  have hqh := qh_lt hd hg.ih_lt
  have hdv : 0 < d.HV / d.H := by
    obtain ⟨c0, hc0⟩ := hd.hv_dvd'
    have := hd.H_pos
    have : d.HV / d.H = c0 := by rw [hc0]; exact Nat.mul_div_cancel_left c0 this
    rw [this]
    rcases Nat.eq_zero_or_pos c0 with h | h
    · have := hd.HV_pos; rw [hc0, h] at this; simp at this
    · exact h
  have hdv63 : d.HV / d.H < 2 ^ 63 := lt_of_le_of_lt (Nat.div_le_self _ _) (by omega)
  have hdvv : (IntV.ofNat (d.HV / d.H) : I64).toInt = ((d.HV / d.H : Nat) : Int) :=
    IntV.I64.toInt_ofNat hdv63
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r12 hr12 => ?_
  have hv12 : r12.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr12, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r13 hr13 => ?_
  have hv13 : r13.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr13, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_i64_self ?_
  simp only [Tensor.item, Tensor.scalar]
  refine safe_conv_arange64 (by norm_num [BT]) fun xr hxr => ?_
  refine safe_conv_arange64 (by have := bk_le hd; show d.bk ≤ 2 ^ 31; omega) fun xv hxv => ?_
  have hqp := Buf.ptr_zero_add_int d.q (q_off hd hg hbos hv12)
  have hkp := Buf.ptr_zero_add_int d.k (q_off hd hg hbos hv13)
  have hvp := Buf.ptr_zero_add_int d.v (v_off hd hg hbos hih)
  have hop := Buf.ptr_zero_add_int d.o (v_off hd hg hbos hih)
  have hhp := Buf.ptr_zero_add_int d.h (h_off hd hpre hg hitg' hih)
  have hotl := ot_lanes hd hg hit hxr
  have hmtl := mt_lanes hg hTn hotl
  have hovl := ov_lanes hd hg hiv hxv
  have hl := TailLanes.mk hqp hkp hvp hop hhp hotl hmtl hovl
  -- the loop over `K`
  refine loop_safe hd (fun t ht i_k hik bo bA hO hA => trip_svf hP hd hpre hg hl ht hik hO hA hsv) ?_
  intro st hO hA
  obtain ⟨hOG, hAG⟩ := gateNone_post hd hg hG hGm hO hA
  -- lines 171–181: the epilogue
  have hV31 : d.V < 2 ^ 31 := by have := hd.V_le; omega
  have hstd32 : Format.Std .binary32 := Or.inr (Or.inr (Or.inl rfl))
  have hstdbf : Format.Std .bfloat16 := Or.inr (Or.inl rfl)
  refine safe_conv_V hV31 ?_
  refine safe_load_v hd hpre hg hl rfl fun bv hbv => ?_
  refine safe_mul fun x1 hx1 => ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun a16 ha16 => ?_
  refine safe_dot (hP.dotTotal cfgBF16 _ _ _) fun Dt hDt => ?_
  refine safe_mul fun x2 hx2 => ?_
  refine safe_addc fun xs hxs => ?_
  refine safe_conv_V hV31 ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun o16 ho16 => ?_
  exact safe_store_o hP hd hpre hg hl rfl hOG hAG hbv (fun i c => hx1 (i, c, ()))
    (fun i k => ha16 (i, k, ())) hDt (fun i c => hx2 (i, c, ())) (fun i c => hxs (i, c, ()))
    (fun i c => ho16 (i, c, ()))


set_option maxHeartbeats 4000000 in
/-- **The `none_none_i64_svf` signature's body is safe.** -/
theorem safe_none_none_i64_svf {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {i : Nat}
    (hi : i < grid0 d * (d.B * d.HV)) (hI : d.idxD = .i64) (hvv : d.varlen = true) (hG : d.useG = false) (hGm : d.useGamma = false) (hsv : d.svf = true) :
    ∀ V : Vv d, Pre d V.m0 → Safe ((launch d).env P) (Rs d) (Wg d (geoOf V i))
      (fun _ m' => Qg V (geoOf V i) (geoOf V i).itg m') V.m0
      ((model d).body ((launch d).ctx i)) := by
  obtain ⟨vl, ug, ugm, sv, B, T, H, HV, K, Vd, bk, sc, idt, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ := d
  dsimp only at hI hG hGm hvv hsv
  subst hI hG hGm hvv hsv
  simp only [model, Translated.Claims.ChunkFwdO.chunk_fwd_kernel_o,
    Translated.Claims.ChunkFwdO.gen_chunk_fwd_kernel_o_none_none_i64_svf, Prog.bind_eq, Bool.false_eq_true, ↓reduceIte]
  set d : Inst := ⟨true, false, false, true, B, T, H, HV, K, Vd, bk, sc, .i64, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ with hdd
  have hvv : d.varlen = true := rfl
  have hG : d.useG = false := rfl
  have hGm : d.useGamma = false := rfl
  have hsv : d.svf = true := rfl
  intro V hpre
  change Vv d at V
  change Pre d V.m0 at hpre
  simp only [tl.program_id, launch_pid0, launch_pid1]
  have hbk := bk_pos hd
  have hX := nVB_pos hd
  have hXeq := nVB_eq d hbk
  have hgrid := hd.grid0_lt
  have hp0lt : pid0 d i < grid0 d := by
    unfold pid0; exact Nat.mod_lt _ (by
      rcases Nat.eq_zero_or_pos (grid0 d) with h | h
      · rw [h] at hi; simp at hi
      · exact h)
  have hp1lt : pid1 d i < d.B * d.HV := Nat.mod_lt _ (Nat.mul_pos hd.B_pos hd.HV_pos)
  have hp0_31 : pid0 d i < 2 ^ 31 := lt_trans hp0lt hgrid
  have hp1_31 : pid1 d i < 2 ^ 31 := by
    have := hd.grid1_lt; have : pid1 d i < 2 ^ 16 := lt_trans hp1lt this
    omega
  have hHV31 : d.HV < 2 ^ 31 := by have := HV_lt16 hd; omega
  have hXlt : (d.V + (d.bk - 1)) / d.bk < 2 ^ 31 := by
    have : nVB d ≤ grid0 d := by
      rw [grid0_eq]
      refine Nat.le_mul_of_pos_right _ ?_
      rcases Nat.eq_zero_or_pos (nCh d) with h | h
      · have := hp0lt; rw [grid0_eq, h] at this; simp at this
      · exact h
    rw [← hXeq]; omega
  rw [← hXeq]
  have hT22 := hd.T_le
  have hB13 := hd.B_le
  have hT31 : d.T < 2 ^ 31 := hd.T_int32
  have hib : pid1 d i / d.HV < d.B := (Nat.div_lt_iff_lt_mul hd.HV_pos).mpr hp1lt
  have hBT64 : BT = 64 := rfl
  have hY : (d.T + (BT - 1)) / BT ≤ 2 ^ 16 := by rw [hBT64]; omega
  have hNT : NTpad d = (d.T + (BT - 1)) / BT := by
    unfold NTpad
    have : d.T + BT - 1 = d.T + (BT - 1) := by simp [BT]
    rw [this]
  have hHVpos := hd.HV_pos
  have hHV63 : d.HV < 2 ^ 63 := lt_trans hHV31 (by norm_num)
  have hHVv : (IntV.ofNat d.HV : I64).toInt = (d.HV : Int) := IntV.I64.toInt_ofNat hHV63
  have hXv : (IntV.ofNat (nVB d) : I64).toInt = (nVB d : Int) :=
    IntV.I64.toInt_ofNat (by rw [hXeq]; omega)
  -- line 99: the program ids
  refine safe_conv_nat hp0_31 fun r1 hr1 => ?_
  refine safe_irem1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r2 hr2 => ?_
  have hv2 : r2.item.toInt = ((pid0 d i % nVB d : Nat) : Int) := by
    rw [hr2, hr1, hXv]; exact (Int.natCast_emod _ _).symm
  refine safe_idiv1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r3 hr3 => ?_
  have hv3 : r3.item.toInt = ((pid0 d i / nVB d : Nat) : Int) := by
    rw [hr3, hr1, hXv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_nat hp1_31 fun r4 hr4 => ?_
  refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r5 hr5 => ?_
  have hv5 : r5.item.toInt = ((pid1 d i / d.HV : Nat) : Int) := by
    rw [hr5, hr4, hHVv]; exact (Int.natCast_ediv _ _).symm
  refine safe_irem1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r6 hr6 => ?_
  have hv6 : r6.item.toInt = ((pid1 d i % d.HV : Nat) : Int) := by
    rw [hr6, hr4, hHVv]; exact (Int.natCast_emod _ _).symm
  have hcNT : pid0 d i / nVB d < d.NT := by
    have := hp0lt; rw [grid0_eq] at this
    exact (Nat.div_lt_iff_lt_mul hX).mpr (by simpa [nCh, hvv, Nat.mul_comm] using this)
  obtain ⟨hs0, hsN, hk0, hkl⟩ := V.tab_rows hvv hcNT
  have hN := hd.N_lt hvv
  have hB1 := hd.varlen_B hvv
  have hcibd := hd.ci_len hvv
  have hcubd := hd.cu_len hvv
  set c := pid0 d i / nVB d with hc
  have hcuN : ∀ a, a ≤ d.N → 0 ≤ V.cuAt a ∧ V.cuAt a ≤ d.T := fun a ha =>
    ⟨(V.tab0 hvv).trans (cu_mono V hvv (Nat.zero_le a) ha),
      (cu_mono V hvv ha le_rfl).trans (V.tab_top hvv)⟩
  have hseq : seqOf V c < d.N := by unfold seqOf; omega
  have hgeo : geoOf V i = Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV) c (V.chkAt c).toNat
      (V.cuAt (seqOf V c)).toNat (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat := by
    simp [geoOf, hvv, hc]
  have hg := geoOf_ok hd V hi
  rw [hgeo] at hg
  rw [hgeo]
  set g : Geo := Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV) c (V.chkAt c).toNat
      (V.cuAt (seqOf V c)).toNat (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat with hgdef
  have h2v : (IntV.ofInt 2 : I64).toInt = ((2 : Nat) : Int) := by decide
  have h1v : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := by decide
  have hc2 : (r3.item * (IntV.ofInt 2 : I64)).toInt = ((c * 2 : Nat) : Int) := by
    refine IntV.mul_nat hv3 h2v ?_
    have := hp0_31; have := Nat.div_le_self (pid0 d i) (nVB d); omega
  have hk1 : (r3.item * (IntV.ofInt 2 : I64)).toInt = (ciIdx d c 0 : Int) := by
    rw [hc2]; unfold ciIdx; push_cast; ring
  have hk2 : (r3.item * (IntV.ofInt 2 : I64)).toInt + (IntV.ofInt 1 : I32).toInt =
      (ciIdx d c 1 : Int) := by
    rw [hc2, h1v]; unfold ciIdx; push_cast; ring
  have hz1 : IntV.SFits 32 (idxDInt (V.ci c 0)) := by
    show IntV.SFits 32 (V.seqAt c)
    have hN31 : ((d.N : Nat) : Int) < 2 ^ 31 := by exact_mod_cast hN
    simp only [IntV.SFits]
    omega
  -- lines 114–115: the chunk's sequence and chunk number
  refine load_conv_i32 (dt := d.idxD) (b := d.ci) (v := fun _ => V.ci c 0) (n := ciIdx d c 0)
    hd.idxD_dtype (V.hci hvv c 0 hcNT (by norm_num)) ?_ ?_ hz1 fun y8 hy8 => ?_
  · exact addr_ptr_add d.ci hk1
  · exact span_ci_add hvv hk1 hcNT (by norm_num)
  have hn1 : y8.item.toInt = ((seqOf V c : Nat) : Int) := by
    rw [hy8]; show V.seqAt c = _; unfold seqOf; exact (Int.toNat_of_nonneg hs0).symm
  refine load_conv_i64 (dt := d.idxD) (b := d.ci) (v := fun _ => V.ci c 1) (n := ciIdx d c 1)
    hd.idxD_dtype (V.hci hvv c 1 hcNT (by norm_num)) ?_ ?_ fun y10 hy10 => ?_
  · exact addr_ptr_add2 d.ci hk2
  · exact span_ci_add2 hvv hk2 hcNT (by norm_num)
  have hy10v : y10.item.toInt = ((V.chkAt c).toNat : Int) := by
    rw [hy10]; show V.chkAt c = _; exact (Int.toNat_of_nonneg hk0).symm
  -- lines 116–117: the sequence's start and end
  have hk3 : y8.item.toInt = (cuIdx d (seqOf V c) : Int) := hn1
  have hk4 : y8.item.toInt + (IntV.ofInt 1 : I32).toInt = (cuIdx d (seqOf V c + 1) : Int) := by
    rw [hn1, h1v]; unfold cuIdx; push_cast; ring
  refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := fun _ => V.cu (seqOf V c))
    (n := cuIdx d (seqOf V c)) hd.idxD_dtype (V.hcu hvv (seqOf V c) (by omega)) ?_ ?_
    fun y12 hy12 => ?_
  · exact addr_ptr_add d.cu hk3
  · exact span_cu_add hvv hk3 (by omega)
  refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := fun _ => V.cu (seqOf V c + 1))
    (n := cuIdx d (seqOf V c + 1)) hd.idxD_dtype (V.hcu hvv (seqOf V c + 1) (by omega)) ?_ ?_
    fun y14 hy14 => ?_
  · exact addr_ptr_add2 d.cu hk4
  · exact span_cu_add2 hvv hk4 (by omega)
  obtain ⟨hl0, hlT⟩ := hcuN (seqOf V c) (by omega)
  obtain ⟨hh0, hhT⟩ := hcuN (seqOf V c + 1) (by omega)
  have hmono' := cu_mono V hvv (show seqOf V c ≤ seqOf V c + 1 by omega) (by omega)
  have hbs : y12.item.toInt = ((V.cuAt (seqOf V c)).toNat : Int) := by
    rw [hy12]; show V.cuAt (seqOf V c) = _; exact (Int.toNat_of_nonneg hl0).symm
  have hes : y14.item.toInt = ((V.cuAt (seqOf V c + 1)).toNat : Int) := by
    rw [hy14]; show V.cuAt (seqOf V c + 1) = _; exact (Int.toNat_of_nonneg hh0).symm
  have hTn : (y14.item - y12.item).toInt = (g.Tn : Int) := by
    have hTT := hd.T_le
    rw [IntV.sub_nat hes hbs (by omega) (by omega)]
    show (((V.cuAt (seqOf V c + 1)).toNat - (V.cuAt (seqOf V c)).toNat : Nat) : Int) =
      ((V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat : Int)
    omega
  -- line 118: `NT = tl.cdiv(T, BT)`, unused on this path
  have hT63 : IntV.ofInt 63 = (IntV.ofInt ((63 : Nat) : Int) : I64) := rfl
  have h63v : (IntV.ofInt 63 : I64).toInt = ((63 : Nat) : Int) := by decide
  have h64v : (IntV.ofInt 64 : I64).toInt = ((64 : Nat) : Int) := by decide
  have hTT := hd.T_le
  have hsum63 : (y14.item - y12.item + (IntV.ofInt 63 : I64)).toInt = ((g.Tn + 63 : Nat) : Int) := by
    refine IntV.add_nat hTn h63v ?_
    have : g.Tn ≤ d.T := by
      show (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat ≤ d.T
      omega
    omega
  refine safe_idiv1 (x := (y14.item - y12.item + (IntV.ofInt 63 : I64))) (y := (IntV.ofInt 64 : I64))
    (by rw [hsum63]; omega) (by rw [h64v]; norm_num) fun r15 hr15 => ?_
  have hbos : y12.item.toInt = (g.bos : Int) := hbs
  have hiv : r2.item.toInt = (g.iv : Int) := hv2
  have hih : r6.item.toInt = (g.ih : Int) := hv6
  have hit : y10.item.toInt = (g.it : Int) := hy10v
  have hitg' : r3.item.toInt = (g.itg : Int) := hv3
  -- lines 123–127: the head's base pointers
  have hqh := qh_lt hd hg.ih_lt
  have hdv : 0 < d.HV / d.H := by
    obtain ⟨c0, hc0⟩ := hd.hv_dvd'
    have := hd.H_pos
    have : d.HV / d.H = c0 := by rw [hc0]; exact Nat.mul_div_cancel_left c0 this
    rw [this]
    rcases Nat.eq_zero_or_pos c0 with h | h
    · have := hd.HV_pos; rw [hc0, h] at this; simp at this
    · exact h
  have hdv63 : d.HV / d.H < 2 ^ 63 := lt_of_le_of_lt (Nat.div_le_self _ _) (by omega)
  have hdvv : (IntV.ofNat (d.HV / d.H) : I64).toInt = ((d.HV / d.H : Nat) : Int) :=
    IntV.I64.toInt_ofNat hdv63
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r12 hr12 => ?_
  have hv12 : r12.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr12, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r13 hr13 => ?_
  have hv13 : r13.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr13, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_i64_self ?_
  simp only [Tensor.item, Tensor.scalar]
  refine safe_conv_arange64 (by norm_num [BT]) fun xr hxr => ?_
  refine safe_conv_arange64 (by have := bk_le hd; show d.bk ≤ 2 ^ 31; omega) fun xv hxv => ?_
  have hqp := Buf.ptr_zero_add_int d.q (q_off hd hg hbos hv12)
  have hkp := Buf.ptr_zero_add_int d.k (q_off hd hg hbos hv13)
  have hvp := Buf.ptr_zero_add_int d.v (v_off hd hg hbos hih)
  have hop := Buf.ptr_zero_add_int d.o (v_off hd hg hbos hih)
  have hhp := Buf.ptr_zero_add_int d.h (h_off hd hpre hg hitg' hih)
  have hotl := ot_lanes hd hg hit hxr
  have hmtl := mt_lanes hg hTn hotl
  have hovl := ov_lanes hd hg hiv hxv
  have hl := TailLanes.mk hqp hkp hvp hop hhp hotl hmtl hovl
  -- the loop over `K`
  refine loop_safe hd (fun t ht i_k hik bo bA hO hA => trip_svf hP hd hpre hg hl ht hik hO hA hsv) ?_
  intro st hO hA
  obtain ⟨hOG, hAG⟩ := gateNone_post hd hg hG hGm hO hA
  -- lines 171–181: the epilogue
  have hV31 : d.V < 2 ^ 31 := by have := hd.V_le; omega
  have hstd32 : Format.Std .binary32 := Or.inr (Or.inr (Or.inl rfl))
  have hstdbf : Format.Std .bfloat16 := Or.inr (Or.inl rfl)
  refine safe_conv_V hV31 ?_
  refine safe_load_v hd hpre hg hl rfl fun bv hbv => ?_
  refine safe_mul fun x1 hx1 => ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun a16 ha16 => ?_
  refine safe_dot (hP.dotTotal cfgBF16 _ _ _) fun Dt hDt => ?_
  refine safe_mul fun x2 hx2 => ?_
  refine safe_addc fun xs hxs => ?_
  refine safe_conv_V hV31 ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun o16 ho16 => ?_
  exact safe_store_o hP hd hpre hg hl rfl hOG hAG hbv (fun i c => hx1 (i, c, ()))
    (fun i k => ha16 (i, k, ())) hDt (fun i c => hx2 (i, c, ())) (fun i c => hxs (i, c, ()))
    (fun i c => ho16 (i, c, ()))


set_option maxHeartbeats 4000000 in
/-- **The `none_none_none_no_svf` signature's body is safe.** -/
theorem safe_none_none_none_no_svf {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {i : Nat}
    (hi : i < grid0 d * (d.B * d.HV)) (hvv : d.varlen = false) (hG : d.useG = false) (hGm : d.useGamma = false) (hsv : d.svf = false) :
    ∀ V : Vv d, Pre d V.m0 → Safe ((launch d).env P) (Rs d) (Wg d (geoOf V i))
      (fun _ m' => Qg V (geoOf V i) (geoOf V i).itg m') V.m0
      ((model d).body ((launch d).ctx i)) := by
  intro V hpre
  rw [model_none_none_none_no_svf hG hGm hvv hsv]
  simp only [Translated.Claims.ChunkFwdO.gen_chunk_fwd_kernel_o_none_none_none_no_svf, Prog.bind_eq, tl.program_id, launch_pid0, launch_pid1]
  have hbk := bk_pos hd
  have hX := nVB_pos hd
  have hXeq := nVB_eq d hbk
  have hgrid := hd.grid0_lt
  have hp0lt : pid0 d i < grid0 d := by
    unfold pid0; exact Nat.mod_lt _ (by
      rcases Nat.eq_zero_or_pos (grid0 d) with h | h
      · rw [h] at hi; simp at hi
      · exact h)
  have hp1lt : pid1 d i < d.B * d.HV := Nat.mod_lt _ (Nat.mul_pos hd.B_pos hd.HV_pos)
  have hp0_31 : pid0 d i < 2 ^ 31 := lt_trans hp0lt hgrid
  have hp1_31 : pid1 d i < 2 ^ 31 := by
    have := hd.grid1_lt; have : pid1 d i < 2 ^ 16 := lt_trans hp1lt this
    omega
  have hHV31 : d.HV < 2 ^ 31 := by have := HV_lt16 hd; omega
  have hXlt : (d.V + (d.bk - 1)) / d.bk < 2 ^ 31 := by
    have : nVB d ≤ grid0 d := by
      rw [grid0_eq]
      refine Nat.le_mul_of_pos_right _ ?_
      rcases Nat.eq_zero_or_pos (nCh d) with h | h
      · have := hp0lt; rw [grid0_eq, h] at this; simp at this
      · exact h
    rw [← hXeq]; omega
  rw [← hXeq]
  have hT22 := hd.T_le
  have hB13 := hd.B_le
  have hT31 : d.T < 2 ^ 31 := hd.T_int32
  have hib : pid1 d i / d.HV < d.B := (Nat.div_lt_iff_lt_mul hd.HV_pos).mpr hp1lt
  have hBT64 : BT = 64 := rfl
  have hY : (d.T + (BT - 1)) / BT ≤ 2 ^ 16 := by rw [hBT64]; omega
  have hNT : NTpad d = (d.T + (BT - 1)) / BT := by
    unfold NTpad
    have : d.T + BT - 1 = d.T + (BT - 1) := by simp [BT]
    rw [this]
  have hHVpos := hd.HV_pos
  have hHV63 : d.HV < 2 ^ 63 := lt_trans hHV31 (by norm_num)
  have hHVv : (IntV.ofNat d.HV : I64).toInt = (d.HV : Int) := IntV.I64.toInt_ofNat hHV63
  have hXv : (IntV.ofNat (nVB d) : I64).toInt = (nVB d : Int) :=
    IntV.I64.toInt_ofNat (by rw [hXeq]; omega)
  -- line 99: the program ids
  refine safe_conv_nat hp0_31 fun r1 hr1 => ?_
  refine safe_irem1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r2 hr2 => ?_
  have hv2 : r2.item.toInt = ((pid0 d i % nVB d : Nat) : Int) := by
    rw [hr2, hr1, hXv]; exact (Int.natCast_emod _ _).symm
  refine safe_idiv1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r3 hr3 => ?_
  have hv3 : r3.item.toInt = ((pid0 d i / nVB d : Nat) : Int) := by
    rw [hr3, hr1, hXv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_nat hp1_31 fun r4 hr4 => ?_
  refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r5 hr5 => ?_
  have hv5 : r5.item.toInt = ((pid1 d i / d.HV : Nat) : Int) := by
    rw [hr5, hr4, hHVv]; exact (Int.natCast_ediv _ _).symm
  refine safe_irem1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r6 hr6 => ?_
  have hv6 : r6.item.toInt = ((pid1 d i % d.HV : Nat) : Int) := by
    rw [hr6, hr4, hHVv]; exact (Int.natCast_emod _ _).symm
  have hcN : pid0 d i / nVB d < NTpad d := (Nat.div_lt_iff_lt_mul hX).mpr (by
    have := hp0lt; rw [grid0_eq] at this
    simpa [nCh, hvv, Nat.mul_comm] using this)
  have hg := geoOf_ok hd V hi
  have hgeo : geoOf V i = Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV)
      (pid1 d i / d.HV * NTpad d + pid0 d i / nVB d) (pid0 d i / nVB d)
      (pid1 d i / d.HV * d.T) d.T := by simp [geoOf, hvv]
  rw [hgeo] at hg
  rw [hgeo]
  set g : Geo := Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV)
      (pid1 d i / d.HV * NTpad d + pid0 d i / nVB d) (pid0 d i / nVB d)
      (pid1 d i / d.HV * d.T) d.T with hgdef
  -- line 117: `NT = tl.cdiv(T, BT)`
  have hTv : (IntV.ofNat d.T : I32).toInt = (d.T : Int) := IntV.I32.toInt_ofNat hT31
  have h63 : (IntV.ofInt 63 : I32).toInt = ((63 : Nat) : Int) := by decide
  have h64 : (IntV.ofInt 64 : I32).toInt = ((64 : Nat) : Int) := by decide
  have hsum63 : (IntV.ofNat d.T + IntV.ofInt 63 : I32).toInt = ((d.T + 63 : Nat) : Int) :=
    IntV.I32.add_nat hTv h63 (by omega)
  refine safe_idiv1 (x := (IntV.ofNat d.T + IntV.ofInt 63 : I32)) (y := (IntV.ofInt 64 : I32))
    (by rw [hsum63]; omega) (by rw [h64]; norm_num) fun r7 hr7 => ?_
  have hv7 : r7.item.toInt = ((NTpad d : Nat) : Int) := by
    rw [hr7, hsum63, h64, hNT]
    simp only [BT]
    rw [← Int.natCast_ediv]
  refine safe_conv_item fun r8 hr8 => ?_
  have hv8 : r8.item.toInt = ((NTpad d : Nat) : Int) := by rw [hr8, hv7]
  refine safe_conv_nat hT31 fun r9 hr9 => ?_
  refine safe_conv_nat hT31 fun r10 hr10 => ?_
  refine safe_conv_nat hT31 fun r11 hr11 => ?_
  have hbT : (r5.item * r9.item).toInt = ((pid1 d i / d.HV * d.T : Nat) : Int) := by
    refine IntV.mul_nat hv5 hr9 ?_
    have : pid1 d i / d.HV * d.T ≤ 8192 * 2 ^ 22 := Nat.mul_le_mul (by omega) (by omega)
    omega
  have hiT : (r5.item * r8.item).toInt = ((pid1 d i / d.HV * NTpad d : Nat) : Int) := by
    refine IntV.mul_nat hv5 hv8 ?_
    have : pid1 d i / d.HV * NTpad d ≤ 8192 * 2 ^ 16 := by
      rw [hNT]; exact Nat.mul_le_mul (by omega) hY
    omega
  have hitg : (r5.item * r8.item + r3.item).toInt =
      ((pid1 d i / d.HV * NTpad d + pid0 d i / nVB d : Nat) : Int) := by
    refine IntV.add_nat hiT hv3 ?_
    have h1 : pid1 d i / d.HV * NTpad d ≤ 8192 * 2 ^ 16 := by
      rw [hNT]; exact Nat.mul_le_mul (by omega) hY
    have h2 : pid0 d i / nVB d < NTpad d := hcN
    rw [hNT] at h2
    have := Nat.div_le_self (pid0 d i) (nVB d)
    omega
  have hbos : (r5.item * r9.item).toInt = (g.bos : Int) := hbT
  have hiv : r2.item.toInt = (g.iv : Int) := hv2
  have hih : r6.item.toInt = (g.ih : Int) := hv6
  have hit : r3.item.toInt = (g.it : Int) := hv3
  have hitg' : (r5.item * r8.item + r3.item).toInt = (g.itg : Int) := hitg
  -- lines 123–127: the head's base pointers
  have hqh := qh_lt hd hg.ih_lt
  have hdv : 0 < d.HV / d.H := by
    obtain ⟨c0, hc0⟩ := hd.hv_dvd'
    have := hd.H_pos
    have : d.HV / d.H = c0 := by rw [hc0]; exact Nat.mul_div_cancel_left c0 this
    rw [this]
    rcases Nat.eq_zero_or_pos c0 with h | h
    · have := hd.HV_pos; rw [hc0, h] at this; simp at this
    · exact h
  have hdv63 : d.HV / d.H < 2 ^ 63 := lt_of_le_of_lt (Nat.div_le_self _ _) (by omega)
  have hdvv : (IntV.ofNat (d.HV / d.H) : I64).toInt = ((d.HV / d.H : Nat) : Int) :=
    IntV.I64.toInt_ofNat hdv63
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r12 hr12 => ?_
  have hv12 : r12.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr12, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r13 hr13 => ?_
  have hv13 : r13.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr13, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_i64_self ?_
  simp only [Tensor.item, Tensor.scalar]
  refine safe_conv_arange64 (by norm_num [BT]) fun xr hxr => ?_
  refine safe_conv_nat hT31 fun r16 hr16 => ?_
  refine safe_conv_arange64 (by have := bk_le hd; show d.bk ≤ 2 ^ 31; omega) fun xv hxv => ?_
  have hTn : r16.item.toInt = (g.Tn : Int) := hr16
  have hqp := Buf.ptr_zero_add_int d.q (q_off hd hg hbos hv12)
  have hkp := Buf.ptr_zero_add_int d.k (q_off hd hg hbos hv13)
  have hvp := Buf.ptr_zero_add_int d.v (v_off hd hg hbos hih)
  have hop := Buf.ptr_zero_add_int d.o (v_off hd hg hbos hih)
  have hhp := Buf.ptr_zero_add_int d.h (h_off hd hpre hg hitg' hih)
  have hotl := ot_lanes hd hg hit hxr
  have hmtl := mt_lanes hg hTn hotl
  have hovl := ov_lanes hd hg hiv hxv
  have hl := TailLanes.mk hqp hkp hvp hop hhp hotl hmtl hovl
  -- the loop over `K`
  refine loop_safe hd (fun t ht i_k hik bo bA hO hA => trip_nosvf hP hd hpre hg hl ht hik hO hA hsv) ?_
  intro st hO hA
  obtain ⟨hOG, hAG⟩ := gateNone_post hd hg hG hGm hO hA
  -- lines 171–181: the epilogue
  have hV31 : d.V < 2 ^ 31 := by have := hd.V_le; omega
  have hstd32 : Format.Std .binary32 := Or.inr (Or.inr (Or.inl rfl))
  have hstdbf : Format.Std .bfloat16 := Or.inr (Or.inl rfl)
  refine safe_conv_V hV31 ?_
  refine safe_load_v hd hpre hg hl rfl fun bv hbv => ?_
  refine safe_mul fun x1 hx1 => ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun a16 ha16 => ?_
  refine safe_dot (hP.dotTotal cfgBF16 _ _ _) fun Dt hDt => ?_
  refine safe_mul fun x2 hx2 => ?_
  refine safe_addc fun xs hxs => ?_
  refine safe_conv_V hV31 ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun o16 ho16 => ?_
  exact safe_store_o hP hd hpre hg hl rfl hOG hAG hbv (fun i c => hx1 (i, c, ()))
    (fun i k => ha16 (i, k, ())) hDt (fun i c => hx2 (i, c, ())) (fun i c => hxs (i, c, ()))
    (fun i c => ho16 (i, c, ()))


set_option maxHeartbeats 4000000 in
/-- **The `none_none_i32_no_svf` signature's body is safe.** -/
theorem safe_none_none_i32_no_svf {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {i : Nat}
    (hi : i < grid0 d * (d.B * d.HV)) (hI : d.idxD = .i32) (hvv : d.varlen = true) (hG : d.useG = false) (hGm : d.useGamma = false) (hsv : d.svf = false) :
    ∀ V : Vv d, Pre d V.m0 → Safe ((launch d).env P) (Rs d) (Wg d (geoOf V i))
      (fun _ m' => Qg V (geoOf V i) (geoOf V i).itg m') V.m0
      ((model d).body ((launch d).ctx i)) := by
  obtain ⟨vl, ug, ugm, sv, B, T, H, HV, K, Vd, bk, sc, idt, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ := d
  dsimp only at hI hG hGm hvv hsv
  subst hI hG hGm hvv hsv
  simp only [model, Translated.Claims.ChunkFwdO.chunk_fwd_kernel_o,
    Translated.Claims.ChunkFwdO.gen_chunk_fwd_kernel_o_none_none_i32_no_svf, Prog.bind_eq, Bool.false_eq_true, ↓reduceIte]
  set d : Inst := ⟨true, false, false, false, B, T, H, HV, K, Vd, bk, sc, .i32, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ with hdd
  have hvv : d.varlen = true := rfl
  have hG : d.useG = false := rfl
  have hGm : d.useGamma = false := rfl
  have hsv : d.svf = false := rfl
  intro V hpre
  change Vv d at V
  change Pre d V.m0 at hpre
  simp only [tl.program_id, launch_pid0, launch_pid1]
  have hbk := bk_pos hd
  have hX := nVB_pos hd
  have hXeq := nVB_eq d hbk
  have hgrid := hd.grid0_lt
  have hp0lt : pid0 d i < grid0 d := by
    unfold pid0; exact Nat.mod_lt _ (by
      rcases Nat.eq_zero_or_pos (grid0 d) with h | h
      · rw [h] at hi; simp at hi
      · exact h)
  have hp1lt : pid1 d i < d.B * d.HV := Nat.mod_lt _ (Nat.mul_pos hd.B_pos hd.HV_pos)
  have hp0_31 : pid0 d i < 2 ^ 31 := lt_trans hp0lt hgrid
  have hp1_31 : pid1 d i < 2 ^ 31 := by
    have := hd.grid1_lt; have : pid1 d i < 2 ^ 16 := lt_trans hp1lt this
    omega
  have hHV31 : d.HV < 2 ^ 31 := by have := HV_lt16 hd; omega
  have hXlt : (d.V + (d.bk - 1)) / d.bk < 2 ^ 31 := by
    have : nVB d ≤ grid0 d := by
      rw [grid0_eq]
      refine Nat.le_mul_of_pos_right _ ?_
      rcases Nat.eq_zero_or_pos (nCh d) with h | h
      · have := hp0lt; rw [grid0_eq, h] at this; simp at this
      · exact h
    rw [← hXeq]; omega
  rw [← hXeq]
  have hT22 := hd.T_le
  have hB13 := hd.B_le
  have hT31 : d.T < 2 ^ 31 := hd.T_int32
  have hib : pid1 d i / d.HV < d.B := (Nat.div_lt_iff_lt_mul hd.HV_pos).mpr hp1lt
  have hBT64 : BT = 64 := rfl
  have hY : (d.T + (BT - 1)) / BT ≤ 2 ^ 16 := by rw [hBT64]; omega
  have hNT : NTpad d = (d.T + (BT - 1)) / BT := by
    unfold NTpad
    have : d.T + BT - 1 = d.T + (BT - 1) := by simp [BT]
    rw [this]
  have hHVpos := hd.HV_pos
  have hHV63 : d.HV < 2 ^ 63 := lt_trans hHV31 (by norm_num)
  have hHVv : (IntV.ofNat d.HV : I64).toInt = (d.HV : Int) := IntV.I64.toInt_ofNat hHV63
  have hXv : (IntV.ofNat (nVB d) : I64).toInt = (nVB d : Int) :=
    IntV.I64.toInt_ofNat (by rw [hXeq]; omega)
  -- line 99: the program ids
  refine safe_conv_nat hp0_31 fun r1 hr1 => ?_
  refine safe_irem1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r2 hr2 => ?_
  have hv2 : r2.item.toInt = ((pid0 d i % nVB d : Nat) : Int) := by
    rw [hr2, hr1, hXv]; exact (Int.natCast_emod _ _).symm
  refine safe_idiv1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r3 hr3 => ?_
  have hv3 : r3.item.toInt = ((pid0 d i / nVB d : Nat) : Int) := by
    rw [hr3, hr1, hXv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_nat hp1_31 fun r4 hr4 => ?_
  refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r5 hr5 => ?_
  have hv5 : r5.item.toInt = ((pid1 d i / d.HV : Nat) : Int) := by
    rw [hr5, hr4, hHVv]; exact (Int.natCast_ediv _ _).symm
  refine safe_irem1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r6 hr6 => ?_
  have hv6 : r6.item.toInt = ((pid1 d i % d.HV : Nat) : Int) := by
    rw [hr6, hr4, hHVv]; exact (Int.natCast_emod _ _).symm
  have hcNT : pid0 d i / nVB d < d.NT := by
    have := hp0lt; rw [grid0_eq] at this
    exact (Nat.div_lt_iff_lt_mul hX).mpr (by simpa [nCh, hvv, Nat.mul_comm] using this)
  obtain ⟨hs0, hsN, hk0, hkl⟩ := V.tab_rows hvv hcNT
  have hN := hd.N_lt hvv
  have hB1 := hd.varlen_B hvv
  have hcibd := hd.ci_len hvv
  have hcubd := hd.cu_len hvv
  set c := pid0 d i / nVB d with hc
  have hcuN : ∀ a, a ≤ d.N → 0 ≤ V.cuAt a ∧ V.cuAt a ≤ d.T := fun a ha =>
    ⟨(V.tab0 hvv).trans (cu_mono V hvv (Nat.zero_le a) ha),
      (cu_mono V hvv ha le_rfl).trans (V.tab_top hvv)⟩
  have hseq : seqOf V c < d.N := by unfold seqOf; omega
  have hgeo : geoOf V i = Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV) c (V.chkAt c).toNat
      (V.cuAt (seqOf V c)).toNat (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat := by
    simp [geoOf, hvv, hc]
  have hg := geoOf_ok hd V hi
  rw [hgeo] at hg
  rw [hgeo]
  set g : Geo := Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV) c (V.chkAt c).toNat
      (V.cuAt (seqOf V c)).toNat (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat with hgdef
  have h2v : (IntV.ofInt 2 : I64).toInt = ((2 : Nat) : Int) := by decide
  have h1v : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := by decide
  have hc2 : (r3.item * (IntV.ofInt 2 : I64)).toInt = ((c * 2 : Nat) : Int) := by
    refine IntV.mul_nat hv3 h2v ?_
    have := hp0_31; have := Nat.div_le_self (pid0 d i) (nVB d); omega
  have hk1 : (r3.item * (IntV.ofInt 2 : I64)).toInt = (ciIdx d c 0 : Int) := by
    rw [hc2]; unfold ciIdx; push_cast; ring
  have hk2 : (r3.item * (IntV.ofInt 2 : I64)).toInt + (IntV.ofInt 1 : I32).toInt =
      (ciIdx d c 1 : Int) := by
    rw [hc2, h1v]; unfold ciIdx; push_cast; ring
  have hz1 : IntV.SFits 32 (idxDInt (V.ci c 0)) := by
    show IntV.SFits 32 (V.seqAt c)
    have hN31 : ((d.N : Nat) : Int) < 2 ^ 31 := by exact_mod_cast hN
    simp only [IntV.SFits]
    omega
  -- lines 114–115: the chunk's sequence and chunk number
  refine load_conv_i32 (dt := d.idxD) (b := d.ci) (v := fun _ => V.ci c 0) (n := ciIdx d c 0)
    hd.idxD_dtype (V.hci hvv c 0 hcNT (by norm_num)) ?_ ?_ hz1 fun y8 hy8 => ?_
  · exact addr_ptr_add d.ci hk1
  · exact span_ci_add hvv hk1 hcNT (by norm_num)
  have hn1 : y8.item.toInt = ((seqOf V c : Nat) : Int) := by
    rw [hy8]; show V.seqAt c = _; unfold seqOf; exact (Int.toNat_of_nonneg hs0).symm
  refine load_conv_i64 (dt := d.idxD) (b := d.ci) (v := fun _ => V.ci c 1) (n := ciIdx d c 1)
    hd.idxD_dtype (V.hci hvv c 1 hcNT (by norm_num)) ?_ ?_ fun y10 hy10 => ?_
  · exact addr_ptr_add2 d.ci hk2
  · exact span_ci_add2 hvv hk2 hcNT (by norm_num)
  have hy10v : y10.item.toInt = ((V.chkAt c).toNat : Int) := by
    rw [hy10]; show V.chkAt c = _; exact (Int.toNat_of_nonneg hk0).symm
  -- lines 116–117: the sequence's start and end
  have hk3 : y8.item.toInt = (cuIdx d (seqOf V c) : Int) := hn1
  have hk4 : y8.item.toInt + (IntV.ofInt 1 : I32).toInt = (cuIdx d (seqOf V c + 1) : Int) := by
    rw [hn1, h1v]; unfold cuIdx; push_cast; ring
  refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := fun _ => V.cu (seqOf V c))
    (n := cuIdx d (seqOf V c)) hd.idxD_dtype (V.hcu hvv (seqOf V c) (by omega)) ?_ ?_
    fun y12 hy12 => ?_
  · exact addr_ptr_add d.cu hk3
  · exact span_cu_add hvv hk3 (by omega)
  refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := fun _ => V.cu (seqOf V c + 1))
    (n := cuIdx d (seqOf V c + 1)) hd.idxD_dtype (V.hcu hvv (seqOf V c + 1) (by omega)) ?_ ?_
    fun y14 hy14 => ?_
  · exact addr_ptr_add2 d.cu hk4
  · exact span_cu_add2 hvv hk4 (by omega)
  obtain ⟨hl0, hlT⟩ := hcuN (seqOf V c) (by omega)
  obtain ⟨hh0, hhT⟩ := hcuN (seqOf V c + 1) (by omega)
  have hmono' := cu_mono V hvv (show seqOf V c ≤ seqOf V c + 1 by omega) (by omega)
  have hbs : y12.item.toInt = ((V.cuAt (seqOf V c)).toNat : Int) := by
    rw [hy12]; show V.cuAt (seqOf V c) = _; exact (Int.toNat_of_nonneg hl0).symm
  have hes : y14.item.toInt = ((V.cuAt (seqOf V c + 1)).toNat : Int) := by
    rw [hy14]; show V.cuAt (seqOf V c + 1) = _; exact (Int.toNat_of_nonneg hh0).symm
  have hTn : (y14.item - y12.item).toInt = (g.Tn : Int) := by
    have hTT := hd.T_le
    rw [IntV.sub_nat hes hbs (by omega) (by omega)]
    show (((V.cuAt (seqOf V c + 1)).toNat - (V.cuAt (seqOf V c)).toNat : Nat) : Int) =
      ((V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat : Int)
    omega
  -- line 118: `NT = tl.cdiv(T, BT)`, unused on this path
  have hT63 : IntV.ofInt 63 = (IntV.ofInt ((63 : Nat) : Int) : I64) := rfl
  have h63v : (IntV.ofInt 63 : I64).toInt = ((63 : Nat) : Int) := by decide
  have h64v : (IntV.ofInt 64 : I64).toInt = ((64 : Nat) : Int) := by decide
  have hTT := hd.T_le
  have hsum63 : (y14.item - y12.item + (IntV.ofInt 63 : I64)).toInt = ((g.Tn + 63 : Nat) : Int) := by
    refine IntV.add_nat hTn h63v ?_
    have : g.Tn ≤ d.T := by
      show (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat ≤ d.T
      omega
    omega
  refine safe_idiv1 (x := (y14.item - y12.item + (IntV.ofInt 63 : I64))) (y := (IntV.ofInt 64 : I64))
    (by rw [hsum63]; omega) (by rw [h64v]; norm_num) fun r15 hr15 => ?_
  have hbos : y12.item.toInt = (g.bos : Int) := hbs
  have hiv : r2.item.toInt = (g.iv : Int) := hv2
  have hih : r6.item.toInt = (g.ih : Int) := hv6
  have hit : y10.item.toInt = (g.it : Int) := hy10v
  have hitg' : r3.item.toInt = (g.itg : Int) := hv3
  -- lines 123–127: the head's base pointers
  have hqh := qh_lt hd hg.ih_lt
  have hdv : 0 < d.HV / d.H := by
    obtain ⟨c0, hc0⟩ := hd.hv_dvd'
    have := hd.H_pos
    have : d.HV / d.H = c0 := by rw [hc0]; exact Nat.mul_div_cancel_left c0 this
    rw [this]
    rcases Nat.eq_zero_or_pos c0 with h | h
    · have := hd.HV_pos; rw [hc0, h] at this; simp at this
    · exact h
  have hdv63 : d.HV / d.H < 2 ^ 63 := lt_of_le_of_lt (Nat.div_le_self _ _) (by omega)
  have hdvv : (IntV.ofNat (d.HV / d.H) : I64).toInt = ((d.HV / d.H : Nat) : Int) :=
    IntV.I64.toInt_ofNat hdv63
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r12 hr12 => ?_
  have hv12 : r12.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr12, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r13 hr13 => ?_
  have hv13 : r13.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr13, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_i64_self ?_
  simp only [Tensor.item, Tensor.scalar]
  refine safe_conv_arange64 (by norm_num [BT]) fun xr hxr => ?_
  refine safe_conv_arange64 (by have := bk_le hd; show d.bk ≤ 2 ^ 31; omega) fun xv hxv => ?_
  have hqp := Buf.ptr_zero_add_int d.q (q_off hd hg hbos hv12)
  have hkp := Buf.ptr_zero_add_int d.k (q_off hd hg hbos hv13)
  have hvp := Buf.ptr_zero_add_int d.v (v_off hd hg hbos hih)
  have hop := Buf.ptr_zero_add_int d.o (v_off hd hg hbos hih)
  have hhp := Buf.ptr_zero_add_int d.h (h_off hd hpre hg hitg' hih)
  have hotl := ot_lanes hd hg hit hxr
  have hmtl := mt_lanes hg hTn hotl
  have hovl := ov_lanes hd hg hiv hxv
  have hl := TailLanes.mk hqp hkp hvp hop hhp hotl hmtl hovl
  -- the loop over `K`
  refine loop_safe hd (fun t ht i_k hik bo bA hO hA => trip_nosvf hP hd hpre hg hl ht hik hO hA hsv) ?_
  intro st hO hA
  obtain ⟨hOG, hAG⟩ := gateNone_post hd hg hG hGm hO hA
  -- lines 171–181: the epilogue
  have hV31 : d.V < 2 ^ 31 := by have := hd.V_le; omega
  have hstd32 : Format.Std .binary32 := Or.inr (Or.inr (Or.inl rfl))
  have hstdbf : Format.Std .bfloat16 := Or.inr (Or.inl rfl)
  refine safe_conv_V hV31 ?_
  refine safe_load_v hd hpre hg hl rfl fun bv hbv => ?_
  refine safe_mul fun x1 hx1 => ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun a16 ha16 => ?_
  refine safe_dot (hP.dotTotal cfgBF16 _ _ _) fun Dt hDt => ?_
  refine safe_mul fun x2 hx2 => ?_
  refine safe_addc fun xs hxs => ?_
  refine safe_conv_V hV31 ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun o16 ho16 => ?_
  exact safe_store_o hP hd hpre hg hl rfl hOG hAG hbv (fun i c => hx1 (i, c, ()))
    (fun i k => ha16 (i, k, ())) hDt (fun i c => hx2 (i, c, ())) (fun i c => hxs (i, c, ()))
    (fun i c => ho16 (i, c, ()))


set_option maxHeartbeats 4000000 in
/-- **The `none_none_i64_no_svf` signature's body is safe.** -/
theorem safe_none_none_i64_no_svf {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {i : Nat}
    (hi : i < grid0 d * (d.B * d.HV)) (hI : d.idxD = .i64) (hvv : d.varlen = true) (hG : d.useG = false) (hGm : d.useGamma = false) (hsv : d.svf = false) :
    ∀ V : Vv d, Pre d V.m0 → Safe ((launch d).env P) (Rs d) (Wg d (geoOf V i))
      (fun _ m' => Qg V (geoOf V i) (geoOf V i).itg m') V.m0
      ((model d).body ((launch d).ctx i)) := by
  obtain ⟨vl, ug, ugm, sv, B, T, H, HV, K, Vd, bk, sc, idt, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ := d
  dsimp only at hI hG hGm hvv hsv
  subst hI hG hGm hvv hsv
  simp only [model, Translated.Claims.ChunkFwdO.chunk_fwd_kernel_o,
    Translated.Claims.ChunkFwdO.gen_chunk_fwd_kernel_o_none_none_i64_no_svf, Prog.bind_eq, Bool.false_eq_true, ↓reduceIte]
  set d : Inst := ⟨true, false, false, false, B, T, H, HV, K, Vd, bk, sc, .i64, N, NT, bq, bk', bv, bh, bg, bgg, bo, bcu, bci⟩ with hdd
  have hvv : d.varlen = true := rfl
  have hG : d.useG = false := rfl
  have hGm : d.useGamma = false := rfl
  have hsv : d.svf = false := rfl
  intro V hpre
  change Vv d at V
  change Pre d V.m0 at hpre
  simp only [tl.program_id, launch_pid0, launch_pid1]
  have hbk := bk_pos hd
  have hX := nVB_pos hd
  have hXeq := nVB_eq d hbk
  have hgrid := hd.grid0_lt
  have hp0lt : pid0 d i < grid0 d := by
    unfold pid0; exact Nat.mod_lt _ (by
      rcases Nat.eq_zero_or_pos (grid0 d) with h | h
      · rw [h] at hi; simp at hi
      · exact h)
  have hp1lt : pid1 d i < d.B * d.HV := Nat.mod_lt _ (Nat.mul_pos hd.B_pos hd.HV_pos)
  have hp0_31 : pid0 d i < 2 ^ 31 := lt_trans hp0lt hgrid
  have hp1_31 : pid1 d i < 2 ^ 31 := by
    have := hd.grid1_lt; have : pid1 d i < 2 ^ 16 := lt_trans hp1lt this
    omega
  have hHV31 : d.HV < 2 ^ 31 := by have := HV_lt16 hd; omega
  have hXlt : (d.V + (d.bk - 1)) / d.bk < 2 ^ 31 := by
    have : nVB d ≤ grid0 d := by
      rw [grid0_eq]
      refine Nat.le_mul_of_pos_right _ ?_
      rcases Nat.eq_zero_or_pos (nCh d) with h | h
      · have := hp0lt; rw [grid0_eq, h] at this; simp at this
      · exact h
    rw [← hXeq]; omega
  rw [← hXeq]
  have hT22 := hd.T_le
  have hB13 := hd.B_le
  have hT31 : d.T < 2 ^ 31 := hd.T_int32
  have hib : pid1 d i / d.HV < d.B := (Nat.div_lt_iff_lt_mul hd.HV_pos).mpr hp1lt
  have hBT64 : BT = 64 := rfl
  have hY : (d.T + (BT - 1)) / BT ≤ 2 ^ 16 := by rw [hBT64]; omega
  have hNT : NTpad d = (d.T + (BT - 1)) / BT := by
    unfold NTpad
    have : d.T + BT - 1 = d.T + (BT - 1) := by simp [BT]
    rw [this]
  have hHVpos := hd.HV_pos
  have hHV63 : d.HV < 2 ^ 63 := lt_trans hHV31 (by norm_num)
  have hHVv : (IntV.ofNat d.HV : I64).toInt = (d.HV : Int) := IntV.I64.toInt_ofNat hHV63
  have hXv : (IntV.ofNat (nVB d) : I64).toInt = (nVB d : Int) :=
    IntV.I64.toInt_ofNat (by rw [hXeq]; omega)
  -- line 99: the program ids
  refine safe_conv_nat hp0_31 fun r1 hr1 => ?_
  refine safe_irem1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r2 hr2 => ?_
  have hv2 : r2.item.toInt = ((pid0 d i % nVB d : Nat) : Int) := by
    rw [hr2, hr1, hXv]; exact (Int.natCast_emod _ _).symm
  refine safe_idiv1 (x := r1.item) (y := (IntV.ofNat (nVB d) : I64)) (by rw [hr1]; omega)
    (by rw [hXv]; exact_mod_cast hX) fun r3 hr3 => ?_
  have hv3 : r3.item.toInt = ((pid0 d i / nVB d : Nat) : Int) := by
    rw [hr3, hr1, hXv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_nat hp1_31 fun r4 hr4 => ?_
  refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r5 hr5 => ?_
  have hv5 : r5.item.toInt = ((pid1 d i / d.HV : Nat) : Int) := by
    rw [hr5, hr4, hHVv]; exact (Int.natCast_ediv _ _).symm
  refine safe_irem1 (x := r4.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hr4]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r6 hr6 => ?_
  have hv6 : r6.item.toInt = ((pid1 d i % d.HV : Nat) : Int) := by
    rw [hr6, hr4, hHVv]; exact (Int.natCast_emod _ _).symm
  have hcNT : pid0 d i / nVB d < d.NT := by
    have := hp0lt; rw [grid0_eq] at this
    exact (Nat.div_lt_iff_lt_mul hX).mpr (by simpa [nCh, hvv, Nat.mul_comm] using this)
  obtain ⟨hs0, hsN, hk0, hkl⟩ := V.tab_rows hvv hcNT
  have hN := hd.N_lt hvv
  have hB1 := hd.varlen_B hvv
  have hcibd := hd.ci_len hvv
  have hcubd := hd.cu_len hvv
  set c := pid0 d i / nVB d with hc
  have hcuN : ∀ a, a ≤ d.N → 0 ≤ V.cuAt a ∧ V.cuAt a ≤ d.T := fun a ha =>
    ⟨(V.tab0 hvv).trans (cu_mono V hvv (Nat.zero_le a) ha),
      (cu_mono V hvv ha le_rfl).trans (V.tab_top hvv)⟩
  have hseq : seqOf V c < d.N := by unfold seqOf; omega
  have hgeo : geoOf V i = Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV) c (V.chkAt c).toNat
      (V.cuAt (seqOf V c)).toNat (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat := by
    simp [geoOf, hvv, hc]
  have hg := geoOf_ok hd V hi
  rw [hgeo] at hg
  rw [hgeo]
  set g : Geo := Geo.mk (pid0 d i % nVB d) (pid1 d i % d.HV) c (V.chkAt c).toNat
      (V.cuAt (seqOf V c)).toNat (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat with hgdef
  have h2v : (IntV.ofInt 2 : I64).toInt = ((2 : Nat) : Int) := by decide
  have h1v : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := by decide
  have hc2 : (r3.item * (IntV.ofInt 2 : I64)).toInt = ((c * 2 : Nat) : Int) := by
    refine IntV.mul_nat hv3 h2v ?_
    have := hp0_31; have := Nat.div_le_self (pid0 d i) (nVB d); omega
  have hk1 : (r3.item * (IntV.ofInt 2 : I64)).toInt = (ciIdx d c 0 : Int) := by
    rw [hc2]; unfold ciIdx; push_cast; ring
  have hk2 : (r3.item * (IntV.ofInt 2 : I64)).toInt + (IntV.ofInt 1 : I32).toInt =
      (ciIdx d c 1 : Int) := by
    rw [hc2, h1v]; unfold ciIdx; push_cast; ring
  have hz1 : IntV.SFits 32 (idxDInt (V.ci c 0)) := by
    show IntV.SFits 32 (V.seqAt c)
    have hN31 : ((d.N : Nat) : Int) < 2 ^ 31 := by exact_mod_cast hN
    simp only [IntV.SFits]
    omega
  -- lines 114–115: the chunk's sequence and chunk number
  refine load_conv_i32 (dt := d.idxD) (b := d.ci) (v := fun _ => V.ci c 0) (n := ciIdx d c 0)
    hd.idxD_dtype (V.hci hvv c 0 hcNT (by norm_num)) ?_ ?_ hz1 fun y8 hy8 => ?_
  · exact addr_ptr_add d.ci hk1
  · exact span_ci_add hvv hk1 hcNT (by norm_num)
  have hn1 : y8.item.toInt = ((seqOf V c : Nat) : Int) := by
    rw [hy8]; show V.seqAt c = _; unfold seqOf; exact (Int.toNat_of_nonneg hs0).symm
  refine load_conv_i64 (dt := d.idxD) (b := d.ci) (v := fun _ => V.ci c 1) (n := ciIdx d c 1)
    hd.idxD_dtype (V.hci hvv c 1 hcNT (by norm_num)) ?_ ?_ fun y10 hy10 => ?_
  · exact addr_ptr_add2 d.ci hk2
  · exact span_ci_add2 hvv hk2 hcNT (by norm_num)
  have hy10v : y10.item.toInt = ((V.chkAt c).toNat : Int) := by
    rw [hy10]; show V.chkAt c = _; exact (Int.toNat_of_nonneg hk0).symm
  -- lines 116–117: the sequence's start and end
  have hk3 : y8.item.toInt = (cuIdx d (seqOf V c) : Int) := hn1
  have hk4 : y8.item.toInt + (IntV.ofInt 1 : I32).toInt = (cuIdx d (seqOf V c + 1) : Int) := by
    rw [hn1, h1v]; unfold cuIdx; push_cast; ring
  refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := fun _ => V.cu (seqOf V c))
    (n := cuIdx d (seqOf V c)) hd.idxD_dtype (V.hcu hvv (seqOf V c) (by omega)) ?_ ?_
    fun y12 hy12 => ?_
  · exact addr_ptr_add d.cu hk3
  · exact span_cu_add hvv hk3 (by omega)
  refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := fun _ => V.cu (seqOf V c + 1))
    (n := cuIdx d (seqOf V c + 1)) hd.idxD_dtype (V.hcu hvv (seqOf V c + 1) (by omega)) ?_ ?_
    fun y14 hy14 => ?_
  · exact addr_ptr_add2 d.cu hk4
  · exact span_cu_add2 hvv hk4 (by omega)
  obtain ⟨hl0, hlT⟩ := hcuN (seqOf V c) (by omega)
  obtain ⟨hh0, hhT⟩ := hcuN (seqOf V c + 1) (by omega)
  have hmono' := cu_mono V hvv (show seqOf V c ≤ seqOf V c + 1 by omega) (by omega)
  have hbs : y12.item.toInt = ((V.cuAt (seqOf V c)).toNat : Int) := by
    rw [hy12]; show V.cuAt (seqOf V c) = _; exact (Int.toNat_of_nonneg hl0).symm
  have hes : y14.item.toInt = ((V.cuAt (seqOf V c + 1)).toNat : Int) := by
    rw [hy14]; show V.cuAt (seqOf V c + 1) = _; exact (Int.toNat_of_nonneg hh0).symm
  have hTn : (y14.item - y12.item).toInt = (g.Tn : Int) := by
    have hTT := hd.T_le
    rw [IntV.sub_nat hes hbs (by omega) (by omega)]
    show (((V.cuAt (seqOf V c + 1)).toNat - (V.cuAt (seqOf V c)).toNat : Nat) : Int) =
      ((V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat : Int)
    omega
  -- line 118: `NT = tl.cdiv(T, BT)`, unused on this path
  have hT63 : IntV.ofInt 63 = (IntV.ofInt ((63 : Nat) : Int) : I64) := rfl
  have h63v : (IntV.ofInt 63 : I64).toInt = ((63 : Nat) : Int) := by decide
  have h64v : (IntV.ofInt 64 : I64).toInt = ((64 : Nat) : Int) := by decide
  have hTT := hd.T_le
  have hsum63 : (y14.item - y12.item + (IntV.ofInt 63 : I64)).toInt = ((g.Tn + 63 : Nat) : Int) := by
    refine IntV.add_nat hTn h63v ?_
    have : g.Tn ≤ d.T := by
      show (V.cuAt (seqOf V c + 1) - V.cuAt (seqOf V c)).toNat ≤ d.T
      omega
    omega
  refine safe_idiv1 (x := (y14.item - y12.item + (IntV.ofInt 63 : I64))) (y := (IntV.ofInt 64 : I64))
    (by rw [hsum63]; omega) (by rw [h64v]; norm_num) fun r15 hr15 => ?_
  have hbos : y12.item.toInt = (g.bos : Int) := hbs
  have hiv : r2.item.toInt = (g.iv : Int) := hv2
  have hih : r6.item.toInt = (g.ih : Int) := hv6
  have hit : y10.item.toInt = (g.it : Int) := hy10v
  have hitg' : r3.item.toInt = (g.itg : Int) := hv3
  -- lines 123–127: the head's base pointers
  have hqh := qh_lt hd hg.ih_lt
  have hdv : 0 < d.HV / d.H := by
    obtain ⟨c0, hc0⟩ := hd.hv_dvd'
    have := hd.H_pos
    have : d.HV / d.H = c0 := by rw [hc0]; exact Nat.mul_div_cancel_left c0 this
    rw [this]
    rcases Nat.eq_zero_or_pos c0 with h | h
    · have := hd.HV_pos; rw [hc0, h] at this; simp at this
    · exact h
  have hdv63 : d.HV / d.H < 2 ^ 63 := lt_of_le_of_lt (Nat.div_le_self _ _) (by omega)
  have hdvv : (IntV.ofNat (d.HV / d.H) : I64).toInt = ((d.HV / d.H : Nat) : Int) :=
    IntV.I64.toInt_ofNat hdv63
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r12 hr12 => ?_
  have hv12 : r12.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr12, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_idiv1 (x := r6.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [hih]; omega)
    (by rw [hdvv]; exact_mod_cast hdv) fun r13 hr13 => ?_
  have hv13 : r13.item.toInt = ((qh d g.ih : Nat) : Int) := by
    rw [hr13, hih, hdvv]; exact (Int.natCast_ediv _ _).symm
  refine safe_conv_i64_self ?_
  simp only [Tensor.item, Tensor.scalar]
  refine safe_conv_arange64 (by norm_num [BT]) fun xr hxr => ?_
  refine safe_conv_arange64 (by have := bk_le hd; show d.bk ≤ 2 ^ 31; omega) fun xv hxv => ?_
  have hqp := Buf.ptr_zero_add_int d.q (q_off hd hg hbos hv12)
  have hkp := Buf.ptr_zero_add_int d.k (q_off hd hg hbos hv13)
  have hvp := Buf.ptr_zero_add_int d.v (v_off hd hg hbos hih)
  have hop := Buf.ptr_zero_add_int d.o (v_off hd hg hbos hih)
  have hhp := Buf.ptr_zero_add_int d.h (h_off hd hpre hg hitg' hih)
  have hotl := ot_lanes hd hg hit hxr
  have hmtl := mt_lanes hg hTn hotl
  have hovl := ov_lanes hd hg hiv hxv
  have hl := TailLanes.mk hqp hkp hvp hop hhp hotl hmtl hovl
  -- the loop over `K`
  refine loop_safe hd (fun t ht i_k hik bo bA hO hA => trip_nosvf hP hd hpre hg hl ht hik hO hA hsv) ?_
  intro st hO hA
  obtain ⟨hOG, hAG⟩ := gateNone_post hd hg hG hGm hO hA
  -- lines 171–181: the epilogue
  have hV31 : d.V < 2 ^ 31 := by have := hd.V_le; omega
  have hstd32 : Format.Std .binary32 := Or.inr (Or.inr (Or.inl rfl))
  have hstdbf : Format.Std .bfloat16 := Or.inr (Or.inl rfl)
  refine safe_conv_V hV31 ?_
  refine safe_load_v hd hpre hg hl rfl fun bv hbv => ?_
  refine safe_mul fun x1 hx1 => ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun a16 ha16 => ?_
  refine safe_dot (hP.dotTotal cfgBF16 _ _ _) fun Dt hDt => ?_
  refine safe_mul fun x2 hx2 => ?_
  refine safe_addc fun xs hxs => ?_
  refine safe_conv_V hV31 ?_
  refine safe_cvt ⟨hstd32, hstdbf, Or.inl rfl⟩ fun o16 ho16 => ?_
  exact safe_store_o hP hd hpre hg hl rfl hOG hAG hbv (fun i c => hx1 (i, c, ()))
    (fun i k => ha16 (i, k, ())) hDt (fun i c => hx2 (i, c, ())) (fun i c => hxs (i, c, ()))
    (fun i c => ho16 (i, c, ()))


/-- **One program of the launch is safe**: the instance selects one of the signatures
(`one_gate` rules out `g` and `g_gamma` together), and its walk applies. -/
theorem safe_program {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {i : Nat}
    (hi : i < grid0 d * (d.B * d.HV)) (V : Vv d) (hpre : Pre d V.m0) :
    Safe ((launch d).env P) (Rs d) (Wg d (geoOf V i))
      (fun _ m' => Qg V (geoOf V i) (geoOf V i).itg m') V.m0
      ((model d).body ((launch d).ctx i)) := by
  have h1 := hd.one_gate
  have hI := hd.idxD_dtype
  cases hv : d.varlen <;> cases hG : d.useG <;> cases hGm : d.useGamma <;> cases hs : d.svf
  · exact safe_none_none_none_no_svf hP hd hi hv hG hGm hs V hpre
  · exact safe_none_none_none_svf hP hd hi hv hG hGm hs V hpre
  · exact safe_none_some_none_no_svf hP hd hi hv hG hGm hs V hpre
  · exact safe_none_some_none_svf hP hd hi hv hG hGm hs V hpre
  · exact safe_some_none_none_no_svf hP hd hi hv hG hGm hs V hpre
  · exact safe_some_none_none_svf hP hd hi hv hG hGm hs V hpre
  · exact absurd ⟨hG, hGm⟩ h1
  · exact absurd ⟨hG, hGm⟩ h1
  · rcases hI with h | h
    · exact safe_none_none_i32_no_svf hP hd hi h hv hG hGm hs V hpre
    · exact safe_none_none_i64_no_svf hP hd hi h hv hG hGm hs V hpre
  · rcases hI with h | h
    · exact safe_none_none_i32_svf hP hd hi h hv hG hGm hs V hpre
    · exact safe_none_none_i64_svf hP hd hi h hv hG hGm hs V hpre
  · rcases hI with h | h
    · exact safe_none_some_i32_no_svf hP hd hi h hv hG hGm hs V hpre
    · exact safe_none_some_i64_no_svf hP hd hi h hv hG hGm hs V hpre
  · rcases hI with h | h
    · exact safe_none_some_i32_svf hP hd hi h hv hG hGm hs V hpre
    · exact safe_none_some_i64_svf hP hd hi h hv hG hGm hs V hpre
  · rcases hI with h | h
    · exact safe_some_none_i32_no_svf hP hd hi h hv hG hGm hs V hpre
    · exact safe_some_none_i64_no_svf hP hd hi h hv hG hGm hs V hpre
  · rcases hI with h | h
    · exact safe_some_none_i32_svf hP hd hi h hv hG hGm hs V hpre
    · exact safe_some_none_i64_svf hP hd hi h hv hG hGm hs V hpre
  · exact absurd ⟨hG, hGm⟩ h1
  · exact absurd ⟨hG, hGm⟩ h1

end Claims.ChunkFwdO
