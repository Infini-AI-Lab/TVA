import Proof.Consts
import TVA.Proof
import Proof.Prologue
import Proof.SafeTail
import Proof.KLoop
import Proof.Epi
import Proof.VLoop

/-!
# One program of the launch

The model's body is the generated code of the signature the instance selects (`gen_<sig>`, six
of them: with or without a gate, with a variable-length table of `int32` or `int64`, or fixed
length). Each signature's body is walked here, statement by statement, with the proof kit's
rules: the prologue (the program ids, the table entries, the sequence's start and length), the
head's base pointers, the gate block, the `K` loop (`safe_kloop`, over the generated
`gen_<sig>_L128`), the matrix's epilogue and the `V` loop (`safe_vloop`, over `gen_<sig>_L142`).
The six walks are the same up to the prologue (table dtype, variable or fixed length) and the
gate. `safe_program` picks the signature.
-/

namespace Claims.ChunkBwdDvLocal

open TVA

/-- **The `g_i32` signature's body is safe.** -/
theorem safe_g_i32 {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (hpre : Pre d init) {r bh : Nat} (hr : r < nChunks d) (hbh : bh < nRows d) {c : Ctx}
    (hc0 : c.pid 0 = r) (hc1 : c.pid 1 = bh)
    (hI : d.idxD = .i32) (hGu : d.useG = true) (hvv : d.varlen = true) :
    Safe ((launch d).env P) (R d r bh) (W d r bh) (fun _ m => Q d init r bh m) init
      ((model d).body c) := by
  obtain ⟨vl, ug, B, T, H, HV, K, V, BT, BK, BV, sc, q, k, dO, dv, g, idxD, N, cu, cuV, NT, ci, ciV⟩ := d
  dsimp only at hI hGu hvv
  subst hI hGu hvv
  simp only [model, Translated.Claims.ChunkBwdDvLocal.chunk_bwd_kernel_dv_local,
    Translated.Claims.ChunkBwdDvLocal.gen_chunk_bwd_kernel_dv_local_g_i32, Prog.bind_eq]
  set d : Inst := ⟨true, true, B, T, H, HV, K, V, BT, BK, BV, sc, q, k, dO, dv, g, .i32, N, cu, cuV, NT, ci, ciV⟩ with hdd
  have hGu : d.useG = true := rfl
  have hT : d.varlen = true → TablesOk d := tables_of_pre hpre
  have hciH : d.varlen = true → d.ci.Holds init d.ciVal := fun hv => (hpre.2.2.2.2.2.1 hv).2.2.2.1
  have hcuH : d.varlen = true → d.cu.Holds init d.cuVal := fun hv => (hpre.2.2.2.2.2.1 hv).2.2.1
  have hr31 : r < 2 ^ 31 := lt_trans hr hd.grid0_lt
  have hbh31 : bh < 2 ^ 31 := lt_trans hbh (lt_trans hd.grid1_lt (by norm_num))
  have hHV31 : d.HV < 2 ^ 31 := by
    have := hd.hvv_lt
    have h1 : d.HV ≤ d.HV * d.V := Nat.le_mul_of_pos_right _ hd.V_pos
    omega
  have hHVpos := hd.HV_pos
  have hHV63 : d.HV < 2 ^ 63 := lt_trans hHV31 (by norm_num)
  have hpid0 : tl.program_id c 0 = (IntV.ofNat r : I32) := by simp only [tl.program_id, hc0]
  have hpid1 : tl.program_id c 1 = (IntV.ofNat bh : I32) := by simp only [tl.program_id, hc1]
  rw [hpid0, hpid1]
  -- lines 99: the program ids
  refine safe_conv_nat hr31 fun r1 hv1 => ?_
  refine safe_conv_nat hbh31 fun r2 hv2 => ?_
  have hHVv : (IntV.ofNat d.HV : I64).toInt = (d.HV : Int) := IntV.I64.toInt_ofNat hHV63
  -- line 100: `i_b = i_bh // HV`, `i_h = i_bh % HV`
  refine safe_idiv1 (x := r2.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hv2]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r3 hr3 => ?_
  have hv3 : r3.item.toInt = (bOf d bh : Int) := by
    rw [hr3, hv2, hHVv]; unfold bOf; rw [Int.natCast_div]
  refine safe_irem1 (x := r2.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hv2]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r4 hr4 => ?_
  have hv4 : r4.item.toInt = (hvOf d bh : Int) := by
    rw [hr4, hv2, hHVv]; unfold hvOf; rw [Int.natCast_mod]
  have hvv : d.varlen = true := rfl
  have hrNT : r < d.NT := row_lt_NT hvv hr
  obtain ⟨hseq0, hseqN, hchk0, hchklt⟩ := (hT hvv).2.2.2.1 r hrNT
  have hsN : (seqAt d r).toNat < d.N := by omega
  have hsN1 : (seqAt d r).toNat + 1 ≤ d.N := by omega
  have hNlt := hd.N_lt hvv
  have hcilen := hd.ci_len hvv
  have hculen := hd.cu_len hvv
  have hz1 : IntV.SFits 32 (entryInt d.idxD (d.ciVal (2 * r))) := by
    show IntV.SFits 32 (seqAt d r)
    have hN31 : ((d.N : Nat) : Int) < 2 ^ 31 := by exact_mod_cast hNlt
    simp only [IntV.SFits]
    omega
  have hk1 : (r1.item * (IntV.ofInt 2 : I64)).toInt = ((2 * r : Nat) : Int) := by
    have h2 : (IntV.ofInt 2 : I64).toInt = ((2 : Nat) : Int) := by decide
    have hm := IntV.I64.mul_nat (x := r) (y := 2) hv1 h2 (by omega)
    simpa [Nat.mul_comm] using hm
  have hk2 : (r1.item * (IntV.ofInt 2 : I64)).toInt + (IntV.ofInt 1 : I32).toInt
      = ((2 * r + 1 : Nat) : Int) := by
    rw [hk1, show (IntV.ofInt 1 : IntV true 32).toInt = 1 by decide]
    push_cast
    ring
  refine load_conv_i32 (dt := d.idxD) (b := d.ci) (v := d.ciVal) (n := 2 * r)
    (hd.idx_ok hvv) (hciH hvv) ?_ ?_ ?_ ?_ ?_
  · omega
  · exact addr_ptr_add d.ci hk1
  · exact span_ci_add hvv hk1 (by omega)
  · exact hz1
  · intro a1 ha1
    have hn1 : a1.item.toInt = (((seqAt d r).toNat : Nat) : Int) := by
      rw [ha1, Int.toNat_of_nonneg hseq0]
      rfl
    refine load_conv_i64 (dt := d.idxD) (b := d.ci) (v := d.ciVal)
      (n := 2 * r + 1) (hd.idx_ok hvv) (hciH hvv) ?_ ?_ ?_ ?_
    · omega
    · exact addr_ptr_add2 d.ci hk2
    · exact span_ci_add2 hvv hk2 (by omega)
    · intro t2 ht2
      have hchk : t2.item.toInt = (chkOf d r bh : Int) := by
        rw [ht2, chkOf_true hvv, Int.toNat_of_nonneg hchk0]
        rfl
      refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := d.cuVal)
        (n := (seqAt d r).toNat) (hd.idx_ok hvv) (hcuH hvv) ?_ ?_ ?_ ?_
      · omega
      · exact addr_ptr_add d.cu hn1
      · exact span_cu_add hvv hn1 (by omega)
      · intro b3 hb3
        have hbs : b3.item.toInt = (baseOf d r bh : Int) := by
          rw [hb3, baseOf_true' hvv, nOf_true hvv, Int.toNat_of_nonneg
            (cuAt_nonneg (hT hvv) (le_of_lt hsN))]
          rfl
        refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := d.cuVal)
          (n := (seqAt d r).toNat + 1) (hd.idx_ok hvv) (hcuH hvv) ?_ ?_ ?_ ?_
        · omega
        · refine addr_ptr_add2 d.cu ?_
          rw [hn1, show (IntV.ofInt 1 : IntV true 32).toInt = 1 by decide]
          push_cast
          ring
        · refine span_cu_add2 (i := (seqAt d r).toNat + 1) hvv ?_ (by omega)
          rw [hn1, show (IntV.ofInt 1 : IntV true 32).toInt = 1 by decide]
          push_cast
          ring
        · intro e4 he4
          have hes : e4.item.toInt = (((cuAt d ((seqAt d r).toNat + 1)).toNat : Nat) : Int) := by
            rw [he4, Int.toNat_of_nonneg (cuAt_nonneg (hT hvv) (by omega))]
            rfl
          have hlen : (e4.item - b3.item).toInt = (lenOf d r bh : Int) := by
            have hq : cuAt d ((seqAt d r).toNat + 1) ≤ d.T :=
              le_trans (cuAt_mono_le (hT hvv) hsN1 le_rfl) (hT hvv).2.2.1
            rw [IntV.I64.sub_nat (x := (cuAt d ((seqAt d r).toNat + 1)).toNat)
              (y := (cuAt d ((seqAt d r).toNat)).toNat) hes
              (by rw [hb3, Int.toNat_of_nonneg (cuAt_nonneg (hT hvv) (le_of_lt hsN))]; rfl)
              (by
                have := cuAt_step (hT hvv) hsN
                exact Int.toNat_le_toNat this)
              (by have := hd.T_lt; omega)]
            congr 1 <;> rw [lenOf, hi_true hvv, lo_true hvv, nOf_true hvv]
          have h1 : (t2.item).toInt = (chkOf d r bh : Int) := hchk
          have h2 : (b3.item).toInt = (baseOf d r bh : Int) := hbs
          have h4 : (r4.item).toInt = (hvOf d bh : Int) := hv4
          obtain ⟨hqo, hoo⟩ := offs_lt hd hT hpre hr hbh
          have hHVp := hd.HV_pos
          have hH := hd.H_pos
          have hdiv : 0 < d.HV / d.H := by
            obtain ⟨m, hm⟩ := hd.hv_dvd
            rw [hm, Nat.mul_div_cancel_left m hH]
            rcases Nat.eq_zero_or_pos m with h | h
            · rw [h] at hm; omega
            · exact h
          have hdiv63 : d.HV / d.H < 2 ^ 63 := by
            have := hd.hvv_lt
            have h' : d.HV ≤ d.HV * d.V := Nat.le_mul_of_pos_right _ hd.V_pos
            have : d.HV / d.H ≤ d.HV := Nat.div_le_self _ _
            omega
          -- line 108: `i_h // (HV // H)`, for `q` and for `k`
          refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [h4]; omega)
            (by rw [IntV.I64.toInt_ofNat hdiv63]; exact_mod_cast hdiv) fun X hX => ?_
          refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [h4]; omega)
            (by rw [IntV.I64.toInt_ofNat hdiv63]; exact_mod_cast hdiv) fun Y hY => ?_
          have hkv : (hk d (hvOf d bh) : Int) = (r4.item).toInt / (IntV.ofNat (d.HV / d.H) : I64).toInt := by
            rw [h4, IntV.I64.toInt_ofNat hdiv63]; unfold hk; rw [Int.natCast_div]
          have hHV63 : d.HV < 2 ^ 63 := by
            have := hd.hvv_lt
            have h' : d.HV ≤ d.HV * d.V := Nat.le_mul_of_pos_right _ hd.V_pos
            omega
          have hH63 : d.H < 2 ^ 63 := lt_of_le_of_lt (Nat.le_of_dvd hHVp hd.hv_dvd) hHV63
          have hK63 : d.K < 2 ^ 63 := by have := hd.K_le; omega
          have hV63 : d.V < 2 ^ 63 := by have := hd.V_le; omega
          have hqp := qptr_eq (d := d) (r := r) (bh := bh) (d.q) hqo h2 (by rw [hX]; exact hkv.symm) hd.K_pos hH63 hK63
          have hkp := qptr_eq (d := d) (r := r) (bh := bh) (d.k) hqo h2 (by rw [hY]; exact hkv.symm) hd.K_pos hH63 hK63
          have hdop := optr_eq (d := d) (r := r) (bh := bh) (d.dO) hoo h2 h4 hd.V_pos hHV63 hV63
          have hdvp := optr_eq (d := d) (r := r) (bh := bh) (d.dv) hoo h2 h4 hd.V_pos hHV63 hV63
          have hgp := gptr_eq (d := d) (r := r) (bh := bh) (d.g) hoo h2 h4 hd.V_pos hHV63
          have hBT63 : d.BT < 2 ^ 63 := by rcases hd.bt_ok with h | h | h <;> omega
          have hBT31 : d.BT ≤ 2 ^ 31 := by rcases hd.bt_ok with h | h | h <;> omega
          have hstart := chunk_start_lt hd hT hr bh
          have hlen_le : lenOf d r bh ≤ d.B * d.T := by
            have := last_tok_lt hd hT hr hbh; omega
          have hBT22 : d.B * d.T ≤ 2 ^ 35 := by
            have h1 := hd.T_ctx; have h2 := hd.B_le
            calc d.B * d.T ≤ 2 ^ 13 * 2 ^ 22 := Nat.mul_le_mul (by omega) h1
              _ = 2 ^ 35 := by norm_num
          -- line 111: the token offsets `o_t`
          refine safe_convert (d := .i32) (d' := .i64) (fun idx => ⟨_, ConvRel.iff_cast_i32_i64.mpr rfl⟩) ?_
          intro x hx

          have hot : ∀ l : Fin d.BT, (((bc (t2.item * (IntV.ofNat d.BT : I64)) : Tensor [d.BT] I64) + x).get1 l).toInt =
              ((chkOf d r bh * d.BT + l : Nat) : Int) := by
            intro l
            have hxl := Tile2.arange64_toInt hx hBT31 l
            have hm1 : (t2.item * (IntV.ofNat d.BT : I64)).toInt = ((chkOf d r bh * d.BT : Nat) : Int) :=
              IntV.I64.mul_nat h1 (IntV.I64.toInt_ofNat hBT63) (by omega)
            show ((t2.item * (IntV.ofNat d.BT : I64)) + x.get1 l).toInt = _
            exact IntV.I64.add_nat hm1 hxl (by have := l.isLt; omega)
          have hTl : (e4.item - b3.item).toInt = (lenOf d r bh : Int) := hlen
          have S := Setup.mk hqp hkp hdop hdvp hgp hot hTl
          have hV : ValsOk d init := hpre.2.2.2.2.2.2
          -- line 122: the gate block
          refine safe_gload hd hpre hr hbh S rfl rfl rfl hGu fun b_g hG => ?_
          -- lines 127-136: the `K` loop
          refine safe_kloop hP hd hpre hr hbh S rfl rfl rfl rfl fun b_A hK => ?_
          -- lines 137-140: the gate, the causal mask, the rounding
          refine safe_sub fun s hs => ?_
          refine safe_conv_f32_self ?_
          refine safe_math (fn := MathFn.exp2) (fun i => hP.mathTotal _ _ _) fun w hw => ?_
          refine safe_mul fun m' hm' => ?_
          refine safe_cvt ⟨Format.binary32_std, Format.bfloat16_std, Or.inl rfl⟩ fun A hA => ?_
          have hAok : AOk d init r bh A :=
            AOk_of_where (fun a b => hA (a, b, ())) (fun a b => epi_mask S.ot (mt_get S) a b) rfl
              (fun a b hae hbe hab hA' => by
                obtain ⟨hAf, hAh⟩ := hK a b hae hbe hab
                obtain ⟨hgy, hgyv⟩ := hG hGu a hae
                obtain ⟨hgx, hgxv⟩ := hG hGu b hbe
                exact epi_entry_gate hP hd hV hT hr hbh hbe hab hGu hAf hAh hgx hgxv hgy hgyv
                  (hs (a, b, ())) (hw (a, b, ())) (hm' (a, b, ())) hA')
          -- lines 142-149: the `V` loop
          exact safe_vloop hP hd hpre hr hbh S hAok rfl rfl rfl


/-- **The `g_i64` signature's body is safe.** -/
theorem safe_g_i64 {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (hpre : Pre d init) {r bh : Nat} (hr : r < nChunks d) (hbh : bh < nRows d) {c : Ctx}
    (hc0 : c.pid 0 = r) (hc1 : c.pid 1 = bh)
    (hI : d.idxD = .i64) (hGu : d.useG = true) (hvv : d.varlen = true) :
    Safe ((launch d).env P) (R d r bh) (W d r bh) (fun _ m => Q d init r bh m) init
      ((model d).body c) := by
  obtain ⟨vl, ug, B, T, H, HV, K, V, BT, BK, BV, sc, q, k, dO, dv, g, idxD, N, cu, cuV, NT, ci, ciV⟩ := d
  dsimp only at hI hGu hvv
  subst hI hGu hvv
  simp only [model, Translated.Claims.ChunkBwdDvLocal.chunk_bwd_kernel_dv_local,
    Translated.Claims.ChunkBwdDvLocal.gen_chunk_bwd_kernel_dv_local_g_i64, Prog.bind_eq]
  set d : Inst := ⟨true, true, B, T, H, HV, K, V, BT, BK, BV, sc, q, k, dO, dv, g, .i64, N, cu, cuV, NT, ci, ciV⟩ with hdd
  have hGu : d.useG = true := rfl
  have hT : d.varlen = true → TablesOk d := tables_of_pre hpre
  have hciH : d.varlen = true → d.ci.Holds init d.ciVal := fun hv => (hpre.2.2.2.2.2.1 hv).2.2.2.1
  have hcuH : d.varlen = true → d.cu.Holds init d.cuVal := fun hv => (hpre.2.2.2.2.2.1 hv).2.2.1
  have hr31 : r < 2 ^ 31 := lt_trans hr hd.grid0_lt
  have hbh31 : bh < 2 ^ 31 := lt_trans hbh (lt_trans hd.grid1_lt (by norm_num))
  have hHV31 : d.HV < 2 ^ 31 := by
    have := hd.hvv_lt
    have h1 : d.HV ≤ d.HV * d.V := Nat.le_mul_of_pos_right _ hd.V_pos
    omega
  have hHVpos := hd.HV_pos
  have hHV63 : d.HV < 2 ^ 63 := lt_trans hHV31 (by norm_num)
  have hpid0 : tl.program_id c 0 = (IntV.ofNat r : I32) := by simp only [tl.program_id, hc0]
  have hpid1 : tl.program_id c 1 = (IntV.ofNat bh : I32) := by simp only [tl.program_id, hc1]
  rw [hpid0, hpid1]
  -- lines 99: the program ids
  refine safe_conv_nat hr31 fun r1 hv1 => ?_
  refine safe_conv_nat hbh31 fun r2 hv2 => ?_
  have hHVv : (IntV.ofNat d.HV : I64).toInt = (d.HV : Int) := IntV.I64.toInt_ofNat hHV63
  -- line 100: `i_b = i_bh // HV`, `i_h = i_bh % HV`
  refine safe_idiv1 (x := r2.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hv2]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r3 hr3 => ?_
  have hv3 : r3.item.toInt = (bOf d bh : Int) := by
    rw [hr3, hv2, hHVv]; unfold bOf; rw [Int.natCast_div]
  refine safe_irem1 (x := r2.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hv2]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r4 hr4 => ?_
  have hv4 : r4.item.toInt = (hvOf d bh : Int) := by
    rw [hr4, hv2, hHVv]; unfold hvOf; rw [Int.natCast_mod]
  have hvv : d.varlen = true := rfl
  have hrNT : r < d.NT := row_lt_NT hvv hr
  obtain ⟨hseq0, hseqN, hchk0, hchklt⟩ := (hT hvv).2.2.2.1 r hrNT
  have hsN : (seqAt d r).toNat < d.N := by omega
  have hsN1 : (seqAt d r).toNat + 1 ≤ d.N := by omega
  have hNlt := hd.N_lt hvv
  have hcilen := hd.ci_len hvv
  have hculen := hd.cu_len hvv
  have hz1 : IntV.SFits 32 (entryInt d.idxD (d.ciVal (2 * r))) := by
    show IntV.SFits 32 (seqAt d r)
    have hN31 : ((d.N : Nat) : Int) < 2 ^ 31 := by exact_mod_cast hNlt
    simp only [IntV.SFits]
    omega
  have hk1 : (r1.item * (IntV.ofInt 2 : I64)).toInt = ((2 * r : Nat) : Int) := by
    have h2 : (IntV.ofInt 2 : I64).toInt = ((2 : Nat) : Int) := by decide
    have hm := IntV.I64.mul_nat (x := r) (y := 2) hv1 h2 (by omega)
    simpa [Nat.mul_comm] using hm
  have hk2 : (r1.item * (IntV.ofInt 2 : I64)).toInt + (IntV.ofInt 1 : I32).toInt
      = ((2 * r + 1 : Nat) : Int) := by
    rw [hk1, show (IntV.ofInt 1 : IntV true 32).toInt = 1 by decide]
    push_cast
    ring
  refine load_conv_i32 (dt := d.idxD) (b := d.ci) (v := d.ciVal) (n := 2 * r)
    (hd.idx_ok hvv) (hciH hvv) ?_ ?_ ?_ ?_ ?_
  · omega
  · exact addr_ptr_add d.ci hk1
  · exact span_ci_add hvv hk1 (by omega)
  · exact hz1
  · intro a1 ha1
    have hn1 : a1.item.toInt = (((seqAt d r).toNat : Nat) : Int) := by
      rw [ha1, Int.toNat_of_nonneg hseq0]
      rfl
    refine load_conv_i64 (dt := d.idxD) (b := d.ci) (v := d.ciVal)
      (n := 2 * r + 1) (hd.idx_ok hvv) (hciH hvv) ?_ ?_ ?_ ?_
    · omega
    · exact addr_ptr_add2 d.ci hk2
    · exact span_ci_add2 hvv hk2 (by omega)
    · intro t2 ht2
      have hchk : t2.item.toInt = (chkOf d r bh : Int) := by
        rw [ht2, chkOf_true hvv, Int.toNat_of_nonneg hchk0]
        rfl
      refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := d.cuVal)
        (n := (seqAt d r).toNat) (hd.idx_ok hvv) (hcuH hvv) ?_ ?_ ?_ ?_
      · omega
      · exact addr_ptr_add d.cu hn1
      · exact span_cu_add hvv hn1 (by omega)
      · intro b3 hb3
        have hbs : b3.item.toInt = (baseOf d r bh : Int) := by
          rw [hb3, baseOf_true' hvv, nOf_true hvv, Int.toNat_of_nonneg
            (cuAt_nonneg (hT hvv) (le_of_lt hsN))]
          rfl
        refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := d.cuVal)
          (n := (seqAt d r).toNat + 1) (hd.idx_ok hvv) (hcuH hvv) ?_ ?_ ?_ ?_
        · omega
        · refine addr_ptr_add2 d.cu ?_
          rw [hn1, show (IntV.ofInt 1 : IntV true 32).toInt = 1 by decide]
          push_cast
          ring
        · refine span_cu_add2 (i := (seqAt d r).toNat + 1) hvv ?_ (by omega)
          rw [hn1, show (IntV.ofInt 1 : IntV true 32).toInt = 1 by decide]
          push_cast
          ring
        · intro e4 he4
          have hes : e4.item.toInt = (((cuAt d ((seqAt d r).toNat + 1)).toNat : Nat) : Int) := by
            rw [he4, Int.toNat_of_nonneg (cuAt_nonneg (hT hvv) (by omega))]
            rfl
          have hlen : (e4.item - b3.item).toInt = (lenOf d r bh : Int) := by
            have hq : cuAt d ((seqAt d r).toNat + 1) ≤ d.T :=
              le_trans (cuAt_mono_le (hT hvv) hsN1 le_rfl) (hT hvv).2.2.1
            rw [IntV.I64.sub_nat (x := (cuAt d ((seqAt d r).toNat + 1)).toNat)
              (y := (cuAt d ((seqAt d r).toNat)).toNat) hes
              (by rw [hb3, Int.toNat_of_nonneg (cuAt_nonneg (hT hvv) (le_of_lt hsN))]; rfl)
              (by
                have := cuAt_step (hT hvv) hsN
                exact Int.toNat_le_toNat this)
              (by have := hd.T_lt; omega)]
            congr 1 <;> rw [lenOf, hi_true hvv, lo_true hvv, nOf_true hvv]
          have h1 : (t2.item).toInt = (chkOf d r bh : Int) := hchk
          have h2 : (b3.item).toInt = (baseOf d r bh : Int) := hbs
          have h4 : (r4.item).toInt = (hvOf d bh : Int) := hv4
          obtain ⟨hqo, hoo⟩ := offs_lt hd hT hpre hr hbh
          have hHVp := hd.HV_pos
          have hH := hd.H_pos
          have hdiv : 0 < d.HV / d.H := by
            obtain ⟨m, hm⟩ := hd.hv_dvd
            rw [hm, Nat.mul_div_cancel_left m hH]
            rcases Nat.eq_zero_or_pos m with h | h
            · rw [h] at hm; omega
            · exact h
          have hdiv63 : d.HV / d.H < 2 ^ 63 := by
            have := hd.hvv_lt
            have h' : d.HV ≤ d.HV * d.V := Nat.le_mul_of_pos_right _ hd.V_pos
            have : d.HV / d.H ≤ d.HV := Nat.div_le_self _ _
            omega
          -- line 108: `i_h // (HV // H)`, for `q` and for `k`
          refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [h4]; omega)
            (by rw [IntV.I64.toInt_ofNat hdiv63]; exact_mod_cast hdiv) fun X hX => ?_
          refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [h4]; omega)
            (by rw [IntV.I64.toInt_ofNat hdiv63]; exact_mod_cast hdiv) fun Y hY => ?_
          have hkv : (hk d (hvOf d bh) : Int) = (r4.item).toInt / (IntV.ofNat (d.HV / d.H) : I64).toInt := by
            rw [h4, IntV.I64.toInt_ofNat hdiv63]; unfold hk; rw [Int.natCast_div]
          have hHV63 : d.HV < 2 ^ 63 := by
            have := hd.hvv_lt
            have h' : d.HV ≤ d.HV * d.V := Nat.le_mul_of_pos_right _ hd.V_pos
            omega
          have hH63 : d.H < 2 ^ 63 := lt_of_le_of_lt (Nat.le_of_dvd hHVp hd.hv_dvd) hHV63
          have hK63 : d.K < 2 ^ 63 := by have := hd.K_le; omega
          have hV63 : d.V < 2 ^ 63 := by have := hd.V_le; omega
          have hqp := qptr_eq (d := d) (r := r) (bh := bh) (d.q) hqo h2 (by rw [hX]; exact hkv.symm) hd.K_pos hH63 hK63
          have hkp := qptr_eq (d := d) (r := r) (bh := bh) (d.k) hqo h2 (by rw [hY]; exact hkv.symm) hd.K_pos hH63 hK63
          have hdop := optr_eq (d := d) (r := r) (bh := bh) (d.dO) hoo h2 h4 hd.V_pos hHV63 hV63
          have hdvp := optr_eq (d := d) (r := r) (bh := bh) (d.dv) hoo h2 h4 hd.V_pos hHV63 hV63
          have hgp := gptr_eq (d := d) (r := r) (bh := bh) (d.g) hoo h2 h4 hd.V_pos hHV63
          have hBT63 : d.BT < 2 ^ 63 := by rcases hd.bt_ok with h | h | h <;> omega
          have hBT31 : d.BT ≤ 2 ^ 31 := by rcases hd.bt_ok with h | h | h <;> omega
          have hstart := chunk_start_lt hd hT hr bh
          have hlen_le : lenOf d r bh ≤ d.B * d.T := by
            have := last_tok_lt hd hT hr hbh; omega
          have hBT22 : d.B * d.T ≤ 2 ^ 35 := by
            have h1 := hd.T_ctx; have h2 := hd.B_le
            calc d.B * d.T ≤ 2 ^ 13 * 2 ^ 22 := Nat.mul_le_mul (by omega) h1
              _ = 2 ^ 35 := by norm_num
          -- line 111: the token offsets `o_t`
          refine safe_convert (d := .i32) (d' := .i64) (fun idx => ⟨_, ConvRel.iff_cast_i32_i64.mpr rfl⟩) ?_
          intro x hx

          have hot : ∀ l : Fin d.BT, (((bc (t2.item * (IntV.ofNat d.BT : I64)) : Tensor [d.BT] I64) + x).get1 l).toInt =
              ((chkOf d r bh * d.BT + l : Nat) : Int) := by
            intro l
            have hxl := Tile2.arange64_toInt hx hBT31 l
            have hm1 : (t2.item * (IntV.ofNat d.BT : I64)).toInt = ((chkOf d r bh * d.BT : Nat) : Int) :=
              IntV.I64.mul_nat h1 (IntV.I64.toInt_ofNat hBT63) (by omega)
            show ((t2.item * (IntV.ofNat d.BT : I64)) + x.get1 l).toInt = _
            exact IntV.I64.add_nat hm1 hxl (by have := l.isLt; omega)
          have hTl : (e4.item - b3.item).toInt = (lenOf d r bh : Int) := hlen
          have S := Setup.mk hqp hkp hdop hdvp hgp hot hTl
          have hV : ValsOk d init := hpre.2.2.2.2.2.2
          -- line 122: the gate block
          refine safe_gload hd hpre hr hbh S rfl rfl rfl hGu fun b_g hG => ?_
          -- lines 127-136: the `K` loop
          refine safe_kloop hP hd hpre hr hbh S rfl rfl rfl rfl fun b_A hK => ?_
          -- lines 137-140: the gate, the causal mask, the rounding
          refine safe_sub fun s hs => ?_
          refine safe_conv_f32_self ?_
          refine safe_math (fn := MathFn.exp2) (fun i => hP.mathTotal _ _ _) fun w hw => ?_
          refine safe_mul fun m' hm' => ?_
          refine safe_cvt ⟨Format.binary32_std, Format.bfloat16_std, Or.inl rfl⟩ fun A hA => ?_
          have hAok : AOk d init r bh A :=
            AOk_of_where (fun a b => hA (a, b, ())) (fun a b => epi_mask S.ot (mt_get S) a b) rfl
              (fun a b hae hbe hab hA' => by
                obtain ⟨hAf, hAh⟩ := hK a b hae hbe hab
                obtain ⟨hgy, hgyv⟩ := hG hGu a hae
                obtain ⟨hgx, hgxv⟩ := hG hGu b hbe
                exact epi_entry_gate hP hd hV hT hr hbh hbe hab hGu hAf hAh hgx hgxv hgy hgyv
                  (hs (a, b, ())) (hw (a, b, ())) (hm' (a, b, ())) hA')
          -- lines 142-149: the `V` loop
          exact safe_vloop hP hd hpre hr hbh S hAok rfl rfl rfl


/-- **The `g_fixed` signature's body is safe.** -/
theorem safe_g_fixed {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (hpre : Pre d init) {r bh : Nat} (hr : r < nChunks d) (hbh : bh < nRows d) {c : Ctx}
    (hc0 : c.pid 0 = r) (hc1 : c.pid 1 = bh)
    (hI : d.idxD = .i32) (hGu : d.useG = true) (hvv : d.varlen = false) :
    Safe ((launch d).env P) (R d r bh) (W d r bh) (fun _ m => Q d init r bh m) init
      ((model d).body c) := by
  obtain ⟨vl, ug, B, T, H, HV, K, V, BT, BK, BV, sc, q, k, dO, dv, g, idxD, N, cu, cuV, NT, ci, ciV⟩ := d
  dsimp only at hI hGu hvv
  subst hI hGu hvv
  simp only [model, Translated.Claims.ChunkBwdDvLocal.chunk_bwd_kernel_dv_local,
    Translated.Claims.ChunkBwdDvLocal.gen_chunk_bwd_kernel_dv_local_g_fixed, Prog.bind_eq]
  set d : Inst := ⟨false, true, B, T, H, HV, K, V, BT, BK, BV, sc, q, k, dO, dv, g, .i32, N, cu, cuV, NT, ci, ciV⟩ with hdd
  have hGu : d.useG = true := rfl
  have hT : d.varlen = true → TablesOk d := tables_of_pre hpre
  have hciH : d.varlen = true → d.ci.Holds init d.ciVal := fun hv => (hpre.2.2.2.2.2.1 hv).2.2.2.1
  have hcuH : d.varlen = true → d.cu.Holds init d.cuVal := fun hv => (hpre.2.2.2.2.2.1 hv).2.2.1
  have hr31 : r < 2 ^ 31 := lt_trans hr hd.grid0_lt
  have hbh31 : bh < 2 ^ 31 := lt_trans hbh (lt_trans hd.grid1_lt (by norm_num))
  have hHV31 : d.HV < 2 ^ 31 := by
    have := hd.hvv_lt
    have h1 : d.HV ≤ d.HV * d.V := Nat.le_mul_of_pos_right _ hd.V_pos
    omega
  have hHVpos := hd.HV_pos
  have hHV63 : d.HV < 2 ^ 63 := lt_trans hHV31 (by norm_num)
  have hpid0 : tl.program_id c 0 = (IntV.ofNat r : I32) := by simp only [tl.program_id, hc0]
  have hpid1 : tl.program_id c 1 = (IntV.ofNat bh : I32) := by simp only [tl.program_id, hc1]
  rw [hpid0, hpid1]
  -- lines 99: the program ids
  refine safe_conv_nat hr31 fun r1 hv1 => ?_
  refine safe_conv_nat hbh31 fun r2 hv2 => ?_
  have hHVv : (IntV.ofNat d.HV : I64).toInt = (d.HV : Int) := IntV.I64.toInt_ofNat hHV63
  -- line 100: `i_b = i_bh // HV`, `i_h = i_bh % HV`
  refine safe_idiv1 (x := r2.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hv2]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r3 hr3 => ?_
  have hv3 : r3.item.toInt = (bOf d bh : Int) := by
    rw [hr3, hv2, hHVv]; unfold bOf; rw [Int.natCast_div]
  refine safe_irem1 (x := r2.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hv2]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r4 hr4 => ?_
  have hv4 : r4.item.toInt = (hvOf d bh : Int) := by
    rw [hr4, hv2, hHVv]; unfold hvOf; rw [Int.natCast_mod]
  have hvf : d.varlen = false := rfl
  refine safe_conv_nat hd.T_lt fun t64 hT64 => ?_
  refine safe_conv_nat hd.T_lt fun t64b hT64b => ?_
  refine safe_conv_nat hd.T_lt fun t64c hT64c => ?_
  have hchk : r1.item.toInt = (chkOf d r bh : Int) := by
    rw [chkOf_false hvf]
    exact hv1
  have hbo := bOf_lt hd hbh
  have hbs : (r3.item * t64.item).toInt = (baseOf d r bh : Int) := by
    have hm := IntV.I64.mul_nat (x := bOf d bh) (y := d.T) hv3 hT64 (by
      have h2 : d.T ≤ 2 ^ 22 := hd.T_ctx
      have h3 : d.B ≤ 8192 := hd.B_le
      have h4 : bOf d bh * d.T ≤ d.B * 2 ^ 22 := Nat.mul_le_mul hbo.le h2
      have h5 : d.B * 2 ^ 22 ≤ 8192 * 2 ^ 22 := Nat.mul_le_mul_right _ h3
      omega)
    rw [hm]
    unfold baseOf
    rw [nOf_false hvf, lo_false hvf]
  have h1 : (r1.item).toInt = (chkOf d r bh : Int) := hchk
  have h2 : ((r3.item * t64.item)).toInt = (baseOf d r bh : Int) := hbs
  have h4 : (r4.item).toInt = (hvOf d bh : Int) := hv4
  obtain ⟨hqo, hoo⟩ := offs_lt hd hT hpre hr hbh
  have hHVp := hd.HV_pos
  have hH := hd.H_pos
  have hdiv : 0 < d.HV / d.H := by
    obtain ⟨m, hm⟩ := hd.hv_dvd
    rw [hm, Nat.mul_div_cancel_left m hH]
    rcases Nat.eq_zero_or_pos m with h | h
    · rw [h] at hm; omega
    · exact h
  have hdiv63 : d.HV / d.H < 2 ^ 63 := by
    have := hd.hvv_lt
    have h' : d.HV ≤ d.HV * d.V := Nat.le_mul_of_pos_right _ hd.V_pos
    have : d.HV / d.H ≤ d.HV := Nat.div_le_self _ _
    omega
  -- line 108: `i_h // (HV // H)`, for `q` and for `k`
  refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [h4]; omega)
    (by rw [IntV.I64.toInt_ofNat hdiv63]; exact_mod_cast hdiv) fun X hX => ?_
  refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [h4]; omega)
    (by rw [IntV.I64.toInt_ofNat hdiv63]; exact_mod_cast hdiv) fun Y hY => ?_
  have hkv : (hk d (hvOf d bh) : Int) = (r4.item).toInt / (IntV.ofNat (d.HV / d.H) : I64).toInt := by
    rw [h4, IntV.I64.toInt_ofNat hdiv63]; unfold hk; rw [Int.natCast_div]
  have hHV63 : d.HV < 2 ^ 63 := by
    have := hd.hvv_lt
    have h' : d.HV ≤ d.HV * d.V := Nat.le_mul_of_pos_right _ hd.V_pos
    omega
  have hH63 : d.H < 2 ^ 63 := lt_of_le_of_lt (Nat.le_of_dvd hHVp hd.hv_dvd) hHV63
  have hK63 : d.K < 2 ^ 63 := by have := hd.K_le; omega
  have hV63 : d.V < 2 ^ 63 := by have := hd.V_le; omega
  have hqp := qptr_eq (d := d) (r := r) (bh := bh) (d.q) hqo h2 (by rw [hX]; exact hkv.symm) hd.K_pos hH63 hK63
  have hkp := qptr_eq (d := d) (r := r) (bh := bh) (d.k) hqo h2 (by rw [hY]; exact hkv.symm) hd.K_pos hH63 hK63
  have hdop := optr_eq (d := d) (r := r) (bh := bh) (d.dO) hoo h2 h4 hd.V_pos hHV63 hV63
  have hdvp := optr_eq (d := d) (r := r) (bh := bh) (d.dv) hoo h2 h4 hd.V_pos hHV63 hV63
  have hgp := gptr_eq (d := d) (r := r) (bh := bh) (d.g) hoo h2 h4 hd.V_pos hHV63
  have hBT63 : d.BT < 2 ^ 63 := by rcases hd.bt_ok with h | h | h <;> omega
  have hBT31 : d.BT ≤ 2 ^ 31 := by rcases hd.bt_ok with h | h | h <;> omega
  have hstart := chunk_start_lt hd hT hr bh
  have hlen_le : lenOf d r bh ≤ d.B * d.T := by
    have := last_tok_lt hd hT hr hbh; omega
  have hBT22 : d.B * d.T ≤ 2 ^ 35 := by
    have h1 := hd.T_ctx; have h2 := hd.B_le
    calc d.B * d.T ≤ 2 ^ 13 * 2 ^ 22 := Nat.mul_le_mul (by omega) h1
      _ = 2 ^ 35 := by norm_num
  -- line 111: the token offsets `o_t`
  refine safe_convert (d := .i32) (d' := .i64) (fun idx => ⟨_, ConvRel.iff_cast_i32_i64.mpr rfl⟩) ?_
  intro x hx
  refine safe_conv_nat hd.T_lt fun t ht => ?_
  have hot : ∀ l : Fin d.BT, (((bc (r1.item * (IntV.ofNat d.BT : I64)) : Tensor [d.BT] I64) + x).get1 l).toInt =
      ((chkOf d r bh * d.BT + l : Nat) : Int) := by
    intro l
    have hxl := Tile2.arange64_toInt hx hBT31 l
    have hm1 : (r1.item * (IntV.ofNat d.BT : I64)).toInt = ((chkOf d r bh * d.BT : Nat) : Int) :=
      IntV.I64.mul_nat h1 (IntV.I64.toInt_ofNat hBT63) (by omega)
    show ((r1.item * (IntV.ofNat d.BT : I64)) + x.get1 l).toInt = _
    exact IntV.I64.add_nat hm1 hxl (by have := l.isLt; omega)
  have hTl : t.item.toInt = (lenOf d r bh : Int) := by
    rw [ht]
    simp only [lenOf, hi_false hvf, lo_false hvf, nOf_false hvf]
    congr 1
    omega
  have S := Setup.mk hqp hkp hdop hdvp hgp hot hTl
  have hV : ValsOk d init := hpre.2.2.2.2.2.2
  -- line 122: the gate block
  refine safe_gload hd hpre hr hbh S rfl rfl rfl hGu fun b_g hG => ?_
  -- lines 127-136: the `K` loop
  refine safe_kloop hP hd hpre hr hbh S rfl rfl rfl rfl fun b_A hK => ?_
  -- lines 137-140: the gate, the causal mask, the rounding
  refine safe_sub fun s hs => ?_
  refine safe_conv_f32_self ?_
  refine safe_math (fn := MathFn.exp2) (fun i => hP.mathTotal _ _ _) fun w hw => ?_
  refine safe_mul fun m' hm' => ?_
  refine safe_cvt ⟨Format.binary32_std, Format.bfloat16_std, Or.inl rfl⟩ fun A hA => ?_
  have hAok : AOk d init r bh A :=
    AOk_of_where (fun a b => hA (a, b, ())) (fun a b => epi_mask S.ot (mt_get S) a b) rfl
      (fun a b hae hbe hab hA' => by
        obtain ⟨hAf, hAh⟩ := hK a b hae hbe hab
        obtain ⟨hgy, hgyv⟩ := hG hGu a hae
        obtain ⟨hgx, hgxv⟩ := hG hGu b hbe
        exact epi_entry_gate hP hd hV hT hr hbh hbe hab hGu hAf hAh hgx hgxv hgy hgyv
          (hs (a, b, ())) (hw (a, b, ())) (hm' (a, b, ())) hA')
  -- lines 142-149: the `V` loop
  exact safe_vloop hP hd hpre hr hbh S hAok rfl rfl rfl


/-- **The `nog_i32` signature's body is safe.** -/
theorem safe_nog_i32 {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (hpre : Pre d init) {r bh : Nat} (hr : r < nChunks d) (hbh : bh < nRows d) {c : Ctx}
    (hc0 : c.pid 0 = r) (hc1 : c.pid 1 = bh)
    (hI : d.idxD = .i32) (hGu : d.useG = false) (hvv : d.varlen = true) :
    Safe ((launch d).env P) (R d r bh) (W d r bh) (fun _ m => Q d init r bh m) init
      ((model d).body c) := by
  obtain ⟨vl, ug, B, T, H, HV, K, V, BT, BK, BV, sc, q, k, dO, dv, g, idxD, N, cu, cuV, NT, ci, ciV⟩ := d
  dsimp only at hI hGu hvv
  subst hI hGu hvv
  simp only [model, Translated.Claims.ChunkBwdDvLocal.chunk_bwd_kernel_dv_local,
    Translated.Claims.ChunkBwdDvLocal.gen_chunk_bwd_kernel_dv_local_nog_i32, Prog.bind_eq]
  set d : Inst := ⟨true, false, B, T, H, HV, K, V, BT, BK, BV, sc, q, k, dO, dv, g, .i32, N, cu, cuV, NT, ci, ciV⟩ with hdd
  have hGu : d.useG = false := rfl
  have hT : d.varlen = true → TablesOk d := tables_of_pre hpre
  have hciH : d.varlen = true → d.ci.Holds init d.ciVal := fun hv => (hpre.2.2.2.2.2.1 hv).2.2.2.1
  have hcuH : d.varlen = true → d.cu.Holds init d.cuVal := fun hv => (hpre.2.2.2.2.2.1 hv).2.2.1
  have hr31 : r < 2 ^ 31 := lt_trans hr hd.grid0_lt
  have hbh31 : bh < 2 ^ 31 := lt_trans hbh (lt_trans hd.grid1_lt (by norm_num))
  have hHV31 : d.HV < 2 ^ 31 := by
    have := hd.hvv_lt
    have h1 : d.HV ≤ d.HV * d.V := Nat.le_mul_of_pos_right _ hd.V_pos
    omega
  have hHVpos := hd.HV_pos
  have hHV63 : d.HV < 2 ^ 63 := lt_trans hHV31 (by norm_num)
  have hpid0 : tl.program_id c 0 = (IntV.ofNat r : I32) := by simp only [tl.program_id, hc0]
  have hpid1 : tl.program_id c 1 = (IntV.ofNat bh : I32) := by simp only [tl.program_id, hc1]
  rw [hpid0, hpid1]
  -- lines 99: the program ids
  refine safe_conv_nat hr31 fun r1 hv1 => ?_
  refine safe_conv_nat hbh31 fun r2 hv2 => ?_
  have hHVv : (IntV.ofNat d.HV : I64).toInt = (d.HV : Int) := IntV.I64.toInt_ofNat hHV63
  -- line 100: `i_b = i_bh // HV`, `i_h = i_bh % HV`
  refine safe_idiv1 (x := r2.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hv2]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r3 hr3 => ?_
  have hv3 : r3.item.toInt = (bOf d bh : Int) := by
    rw [hr3, hv2, hHVv]; unfold bOf; rw [Int.natCast_div]
  refine safe_irem1 (x := r2.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hv2]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r4 hr4 => ?_
  have hv4 : r4.item.toInt = (hvOf d bh : Int) := by
    rw [hr4, hv2, hHVv]; unfold hvOf; rw [Int.natCast_mod]
  have hvv : d.varlen = true := rfl
  have hrNT : r < d.NT := row_lt_NT hvv hr
  obtain ⟨hseq0, hseqN, hchk0, hchklt⟩ := (hT hvv).2.2.2.1 r hrNT
  have hsN : (seqAt d r).toNat < d.N := by omega
  have hsN1 : (seqAt d r).toNat + 1 ≤ d.N := by omega
  have hNlt := hd.N_lt hvv
  have hcilen := hd.ci_len hvv
  have hculen := hd.cu_len hvv
  have hz1 : IntV.SFits 32 (entryInt d.idxD (d.ciVal (2 * r))) := by
    show IntV.SFits 32 (seqAt d r)
    have hN31 : ((d.N : Nat) : Int) < 2 ^ 31 := by exact_mod_cast hNlt
    simp only [IntV.SFits]
    omega
  have hk1 : (r1.item * (IntV.ofInt 2 : I64)).toInt = ((2 * r : Nat) : Int) := by
    have h2 : (IntV.ofInt 2 : I64).toInt = ((2 : Nat) : Int) := by decide
    have hm := IntV.I64.mul_nat (x := r) (y := 2) hv1 h2 (by omega)
    simpa [Nat.mul_comm] using hm
  have hk2 : (r1.item * (IntV.ofInt 2 : I64)).toInt + (IntV.ofInt 1 : I32).toInt
      = ((2 * r + 1 : Nat) : Int) := by
    rw [hk1, show (IntV.ofInt 1 : IntV true 32).toInt = 1 by decide]
    push_cast
    ring
  refine load_conv_i32 (dt := d.idxD) (b := d.ci) (v := d.ciVal) (n := 2 * r)
    (hd.idx_ok hvv) (hciH hvv) ?_ ?_ ?_ ?_ ?_
  · omega
  · exact addr_ptr_add d.ci hk1
  · exact span_ci_add hvv hk1 (by omega)
  · exact hz1
  · intro a1 ha1
    have hn1 : a1.item.toInt = (((seqAt d r).toNat : Nat) : Int) := by
      rw [ha1, Int.toNat_of_nonneg hseq0]
      rfl
    refine load_conv_i64 (dt := d.idxD) (b := d.ci) (v := d.ciVal)
      (n := 2 * r + 1) (hd.idx_ok hvv) (hciH hvv) ?_ ?_ ?_ ?_
    · omega
    · exact addr_ptr_add2 d.ci hk2
    · exact span_ci_add2 hvv hk2 (by omega)
    · intro t2 ht2
      have hchk : t2.item.toInt = (chkOf d r bh : Int) := by
        rw [ht2, chkOf_true hvv, Int.toNat_of_nonneg hchk0]
        rfl
      refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := d.cuVal)
        (n := (seqAt d r).toNat) (hd.idx_ok hvv) (hcuH hvv) ?_ ?_ ?_ ?_
      · omega
      · exact addr_ptr_add d.cu hn1
      · exact span_cu_add hvv hn1 (by omega)
      · intro b3 hb3
        have hbs : b3.item.toInt = (baseOf d r bh : Int) := by
          rw [hb3, baseOf_true' hvv, nOf_true hvv, Int.toNat_of_nonneg
            (cuAt_nonneg (hT hvv) (le_of_lt hsN))]
          rfl
        refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := d.cuVal)
          (n := (seqAt d r).toNat + 1) (hd.idx_ok hvv) (hcuH hvv) ?_ ?_ ?_ ?_
        · omega
        · refine addr_ptr_add2 d.cu ?_
          rw [hn1, show (IntV.ofInt 1 : IntV true 32).toInt = 1 by decide]
          push_cast
          ring
        · refine span_cu_add2 (i := (seqAt d r).toNat + 1) hvv ?_ (by omega)
          rw [hn1, show (IntV.ofInt 1 : IntV true 32).toInt = 1 by decide]
          push_cast
          ring
        · intro e4 he4
          have hes : e4.item.toInt = (((cuAt d ((seqAt d r).toNat + 1)).toNat : Nat) : Int) := by
            rw [he4, Int.toNat_of_nonneg (cuAt_nonneg (hT hvv) (by omega))]
            rfl
          have hlen : (e4.item - b3.item).toInt = (lenOf d r bh : Int) := by
            have hq : cuAt d ((seqAt d r).toNat + 1) ≤ d.T :=
              le_trans (cuAt_mono_le (hT hvv) hsN1 le_rfl) (hT hvv).2.2.1
            rw [IntV.I64.sub_nat (x := (cuAt d ((seqAt d r).toNat + 1)).toNat)
              (y := (cuAt d ((seqAt d r).toNat)).toNat) hes
              (by rw [hb3, Int.toNat_of_nonneg (cuAt_nonneg (hT hvv) (le_of_lt hsN))]; rfl)
              (by
                have := cuAt_step (hT hvv) hsN
                exact Int.toNat_le_toNat this)
              (by have := hd.T_lt; omega)]
            congr 1 <;> rw [lenOf, hi_true hvv, lo_true hvv, nOf_true hvv]
          have h1 : (t2.item).toInt = (chkOf d r bh : Int) := hchk
          have h2 : (b3.item).toInt = (baseOf d r bh : Int) := hbs
          have h4 : (r4.item).toInt = (hvOf d bh : Int) := hv4
          obtain ⟨hqo, hoo⟩ := offs_lt hd hT hpre hr hbh
          have hHVp := hd.HV_pos
          have hH := hd.H_pos
          have hdiv : 0 < d.HV / d.H := by
            obtain ⟨m, hm⟩ := hd.hv_dvd
            rw [hm, Nat.mul_div_cancel_left m hH]
            rcases Nat.eq_zero_or_pos m with h | h
            · rw [h] at hm; omega
            · exact h
          have hdiv63 : d.HV / d.H < 2 ^ 63 := by
            have := hd.hvv_lt
            have h' : d.HV ≤ d.HV * d.V := Nat.le_mul_of_pos_right _ hd.V_pos
            have : d.HV / d.H ≤ d.HV := Nat.div_le_self _ _
            omega
          -- line 108: `i_h // (HV // H)`, for `q` and for `k`
          refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [h4]; omega)
            (by rw [IntV.I64.toInt_ofNat hdiv63]; exact_mod_cast hdiv) fun X hX => ?_
          refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [h4]; omega)
            (by rw [IntV.I64.toInt_ofNat hdiv63]; exact_mod_cast hdiv) fun Y hY => ?_
          have hkv : (hk d (hvOf d bh) : Int) = (r4.item).toInt / (IntV.ofNat (d.HV / d.H) : I64).toInt := by
            rw [h4, IntV.I64.toInt_ofNat hdiv63]; unfold hk; rw [Int.natCast_div]
          have hHV63 : d.HV < 2 ^ 63 := by
            have := hd.hvv_lt
            have h' : d.HV ≤ d.HV * d.V := Nat.le_mul_of_pos_right _ hd.V_pos
            omega
          have hH63 : d.H < 2 ^ 63 := lt_of_le_of_lt (Nat.le_of_dvd hHVp hd.hv_dvd) hHV63
          have hK63 : d.K < 2 ^ 63 := by have := hd.K_le; omega
          have hV63 : d.V < 2 ^ 63 := by have := hd.V_le; omega
          have hqp := qptr_eq (d := d) (r := r) (bh := bh) (d.q) hqo h2 (by rw [hX]; exact hkv.symm) hd.K_pos hH63 hK63
          have hkp := qptr_eq (d := d) (r := r) (bh := bh) (d.k) hqo h2 (by rw [hY]; exact hkv.symm) hd.K_pos hH63 hK63
          have hdop := optr_eq (d := d) (r := r) (bh := bh) (d.dO) hoo h2 h4 hd.V_pos hHV63 hV63
          have hdvp := optr_eq (d := d) (r := r) (bh := bh) (d.dv) hoo h2 h4 hd.V_pos hHV63 hV63

          have hBT63 : d.BT < 2 ^ 63 := by rcases hd.bt_ok with h | h | h <;> omega
          have hBT31 : d.BT ≤ 2 ^ 31 := by rcases hd.bt_ok with h | h | h <;> omega
          have hstart := chunk_start_lt hd hT hr bh
          have hlen_le : lenOf d r bh ≤ d.B * d.T := by
            have := last_tok_lt hd hT hr hbh; omega
          have hBT22 : d.B * d.T ≤ 2 ^ 35 := by
            have h1 := hd.T_ctx; have h2 := hd.B_le
            calc d.B * d.T ≤ 2 ^ 13 * 2 ^ 22 := Nat.mul_le_mul (by omega) h1
              _ = 2 ^ 35 := by norm_num
          -- line 111: the token offsets `o_t`
          refine safe_convert (d := .i32) (d' := .i64) (fun idx => ⟨_, ConvRel.iff_cast_i32_i64.mpr rfl⟩) ?_
          intro x hx

          have hot : ∀ l : Fin d.BT, (((bc (t2.item * (IntV.ofNat d.BT : I64)) : Tensor [d.BT] I64) + x).get1 l).toInt =
              ((chkOf d r bh * d.BT + l : Nat) : Int) := by
            intro l
            have hxl := Tile2.arange64_toInt hx hBT31 l
            have hm1 : (t2.item * (IntV.ofNat d.BT : I64)).toInt = ((chkOf d r bh * d.BT : Nat) : Int) :=
              IntV.I64.mul_nat h1 (IntV.I64.toInt_ofNat hBT63) (by omega)
            show ((t2.item * (IntV.ofNat d.BT : I64)) + x.get1 l).toInt = _
            exact IntV.I64.add_nat hm1 hxl (by have := l.isLt; omega)
          have hTl : (e4.item - b3.item).toInt = (lenOf d r bh : Int) := hlen
          have S := Setup.mk hqp hkp hdop hdvp (gb := d.g.ptr (gOff d r bh : Int)) rfl hot hTl
          have hV : ValsOk d init := hpre.2.2.2.2.2.2
          have hGn : d.useG = false := hGu
          -- lines 127-136: the `K` loop
          refine safe_kloop hP hd hpre hr hbh S rfl rfl rfl rfl fun b_A hK => ?_
          -- lines 137-140: the causal mask, the rounding
          refine safe_cvt ⟨Format.binary32_std, Format.bfloat16_std, Or.inl rfl⟩ fun A hA => ?_
          have hAok : AOk d init r bh A :=
            AOk_of_where (fun a b => hA (a, b, ())) (fun a b => epi_mask S.ot (mt_get S) a b) rfl
              (fun a b hae hbe hab hA' => by
                obtain ⟨hAf, hAh⟩ := hK a b hae hbe hab
                exact epi_entry_nogate hd hV hT hr hbh hbe hab hGn hAf hAh hA')
          -- lines 142-149: the `V` loop
          exact safe_vloop hP hd hpre hr hbh S hAok rfl rfl rfl


/-- **The `nog_i64` signature's body is safe.** -/
theorem safe_nog_i64 {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (hpre : Pre d init) {r bh : Nat} (hr : r < nChunks d) (hbh : bh < nRows d) {c : Ctx}
    (hc0 : c.pid 0 = r) (hc1 : c.pid 1 = bh)
    (hI : d.idxD = .i64) (hGu : d.useG = false) (hvv : d.varlen = true) :
    Safe ((launch d).env P) (R d r bh) (W d r bh) (fun _ m => Q d init r bh m) init
      ((model d).body c) := by
  obtain ⟨vl, ug, B, T, H, HV, K, V, BT, BK, BV, sc, q, k, dO, dv, g, idxD, N, cu, cuV, NT, ci, ciV⟩ := d
  dsimp only at hI hGu hvv
  subst hI hGu hvv
  simp only [model, Translated.Claims.ChunkBwdDvLocal.chunk_bwd_kernel_dv_local,
    Translated.Claims.ChunkBwdDvLocal.gen_chunk_bwd_kernel_dv_local_nog_i64, Prog.bind_eq]
  set d : Inst := ⟨true, false, B, T, H, HV, K, V, BT, BK, BV, sc, q, k, dO, dv, g, .i64, N, cu, cuV, NT, ci, ciV⟩ with hdd
  have hGu : d.useG = false := rfl
  have hT : d.varlen = true → TablesOk d := tables_of_pre hpre
  have hciH : d.varlen = true → d.ci.Holds init d.ciVal := fun hv => (hpre.2.2.2.2.2.1 hv).2.2.2.1
  have hcuH : d.varlen = true → d.cu.Holds init d.cuVal := fun hv => (hpre.2.2.2.2.2.1 hv).2.2.1
  have hr31 : r < 2 ^ 31 := lt_trans hr hd.grid0_lt
  have hbh31 : bh < 2 ^ 31 := lt_trans hbh (lt_trans hd.grid1_lt (by norm_num))
  have hHV31 : d.HV < 2 ^ 31 := by
    have := hd.hvv_lt
    have h1 : d.HV ≤ d.HV * d.V := Nat.le_mul_of_pos_right _ hd.V_pos
    omega
  have hHVpos := hd.HV_pos
  have hHV63 : d.HV < 2 ^ 63 := lt_trans hHV31 (by norm_num)
  have hpid0 : tl.program_id c 0 = (IntV.ofNat r : I32) := by simp only [tl.program_id, hc0]
  have hpid1 : tl.program_id c 1 = (IntV.ofNat bh : I32) := by simp only [tl.program_id, hc1]
  rw [hpid0, hpid1]
  -- lines 99: the program ids
  refine safe_conv_nat hr31 fun r1 hv1 => ?_
  refine safe_conv_nat hbh31 fun r2 hv2 => ?_
  have hHVv : (IntV.ofNat d.HV : I64).toInt = (d.HV : Int) := IntV.I64.toInt_ofNat hHV63
  -- line 100: `i_b = i_bh // HV`, `i_h = i_bh % HV`
  refine safe_idiv1 (x := r2.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hv2]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r3 hr3 => ?_
  have hv3 : r3.item.toInt = (bOf d bh : Int) := by
    rw [hr3, hv2, hHVv]; unfold bOf; rw [Int.natCast_div]
  refine safe_irem1 (x := r2.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hv2]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r4 hr4 => ?_
  have hv4 : r4.item.toInt = (hvOf d bh : Int) := by
    rw [hr4, hv2, hHVv]; unfold hvOf; rw [Int.natCast_mod]
  have hvv : d.varlen = true := rfl
  have hrNT : r < d.NT := row_lt_NT hvv hr
  obtain ⟨hseq0, hseqN, hchk0, hchklt⟩ := (hT hvv).2.2.2.1 r hrNT
  have hsN : (seqAt d r).toNat < d.N := by omega
  have hsN1 : (seqAt d r).toNat + 1 ≤ d.N := by omega
  have hNlt := hd.N_lt hvv
  have hcilen := hd.ci_len hvv
  have hculen := hd.cu_len hvv
  have hz1 : IntV.SFits 32 (entryInt d.idxD (d.ciVal (2 * r))) := by
    show IntV.SFits 32 (seqAt d r)
    have hN31 : ((d.N : Nat) : Int) < 2 ^ 31 := by exact_mod_cast hNlt
    simp only [IntV.SFits]
    omega
  have hk1 : (r1.item * (IntV.ofInt 2 : I64)).toInt = ((2 * r : Nat) : Int) := by
    have h2 : (IntV.ofInt 2 : I64).toInt = ((2 : Nat) : Int) := by decide
    have hm := IntV.I64.mul_nat (x := r) (y := 2) hv1 h2 (by omega)
    simpa [Nat.mul_comm] using hm
  have hk2 : (r1.item * (IntV.ofInt 2 : I64)).toInt + (IntV.ofInt 1 : I32).toInt
      = ((2 * r + 1 : Nat) : Int) := by
    rw [hk1, show (IntV.ofInt 1 : IntV true 32).toInt = 1 by decide]
    push_cast
    ring
  refine load_conv_i32 (dt := d.idxD) (b := d.ci) (v := d.ciVal) (n := 2 * r)
    (hd.idx_ok hvv) (hciH hvv) ?_ ?_ ?_ ?_ ?_
  · omega
  · exact addr_ptr_add d.ci hk1
  · exact span_ci_add hvv hk1 (by omega)
  · exact hz1
  · intro a1 ha1
    have hn1 : a1.item.toInt = (((seqAt d r).toNat : Nat) : Int) := by
      rw [ha1, Int.toNat_of_nonneg hseq0]
      rfl
    refine load_conv_i64 (dt := d.idxD) (b := d.ci) (v := d.ciVal)
      (n := 2 * r + 1) (hd.idx_ok hvv) (hciH hvv) ?_ ?_ ?_ ?_
    · omega
    · exact addr_ptr_add2 d.ci hk2
    · exact span_ci_add2 hvv hk2 (by omega)
    · intro t2 ht2
      have hchk : t2.item.toInt = (chkOf d r bh : Int) := by
        rw [ht2, chkOf_true hvv, Int.toNat_of_nonneg hchk0]
        rfl
      refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := d.cuVal)
        (n := (seqAt d r).toNat) (hd.idx_ok hvv) (hcuH hvv) ?_ ?_ ?_ ?_
      · omega
      · exact addr_ptr_add d.cu hn1
      · exact span_cu_add hvv hn1 (by omega)
      · intro b3 hb3
        have hbs : b3.item.toInt = (baseOf d r bh : Int) := by
          rw [hb3, baseOf_true' hvv, nOf_true hvv, Int.toNat_of_nonneg
            (cuAt_nonneg (hT hvv) (le_of_lt hsN))]
          rfl
        refine load_conv_i64 (dt := d.idxD) (b := d.cu) (v := d.cuVal)
          (n := (seqAt d r).toNat + 1) (hd.idx_ok hvv) (hcuH hvv) ?_ ?_ ?_ ?_
        · omega
        · refine addr_ptr_add2 d.cu ?_
          rw [hn1, show (IntV.ofInt 1 : IntV true 32).toInt = 1 by decide]
          push_cast
          ring
        · refine span_cu_add2 (i := (seqAt d r).toNat + 1) hvv ?_ (by omega)
          rw [hn1, show (IntV.ofInt 1 : IntV true 32).toInt = 1 by decide]
          push_cast
          ring
        · intro e4 he4
          have hes : e4.item.toInt = (((cuAt d ((seqAt d r).toNat + 1)).toNat : Nat) : Int) := by
            rw [he4, Int.toNat_of_nonneg (cuAt_nonneg (hT hvv) (by omega))]
            rfl
          have hlen : (e4.item - b3.item).toInt = (lenOf d r bh : Int) := by
            have hq : cuAt d ((seqAt d r).toNat + 1) ≤ d.T :=
              le_trans (cuAt_mono_le (hT hvv) hsN1 le_rfl) (hT hvv).2.2.1
            rw [IntV.I64.sub_nat (x := (cuAt d ((seqAt d r).toNat + 1)).toNat)
              (y := (cuAt d ((seqAt d r).toNat)).toNat) hes
              (by rw [hb3, Int.toNat_of_nonneg (cuAt_nonneg (hT hvv) (le_of_lt hsN))]; rfl)
              (by
                have := cuAt_step (hT hvv) hsN
                exact Int.toNat_le_toNat this)
              (by have := hd.T_lt; omega)]
            congr 1 <;> rw [lenOf, hi_true hvv, lo_true hvv, nOf_true hvv]
          have h1 : (t2.item).toInt = (chkOf d r bh : Int) := hchk
          have h2 : (b3.item).toInt = (baseOf d r bh : Int) := hbs
          have h4 : (r4.item).toInt = (hvOf d bh : Int) := hv4
          obtain ⟨hqo, hoo⟩ := offs_lt hd hT hpre hr hbh
          have hHVp := hd.HV_pos
          have hH := hd.H_pos
          have hdiv : 0 < d.HV / d.H := by
            obtain ⟨m, hm⟩ := hd.hv_dvd
            rw [hm, Nat.mul_div_cancel_left m hH]
            rcases Nat.eq_zero_or_pos m with h | h
            · rw [h] at hm; omega
            · exact h
          have hdiv63 : d.HV / d.H < 2 ^ 63 := by
            have := hd.hvv_lt
            have h' : d.HV ≤ d.HV * d.V := Nat.le_mul_of_pos_right _ hd.V_pos
            have : d.HV / d.H ≤ d.HV := Nat.div_le_self _ _
            omega
          -- line 108: `i_h // (HV // H)`, for `q` and for `k`
          refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [h4]; omega)
            (by rw [IntV.I64.toInt_ofNat hdiv63]; exact_mod_cast hdiv) fun X hX => ?_
          refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [h4]; omega)
            (by rw [IntV.I64.toInt_ofNat hdiv63]; exact_mod_cast hdiv) fun Y hY => ?_
          have hkv : (hk d (hvOf d bh) : Int) = (r4.item).toInt / (IntV.ofNat (d.HV / d.H) : I64).toInt := by
            rw [h4, IntV.I64.toInt_ofNat hdiv63]; unfold hk; rw [Int.natCast_div]
          have hHV63 : d.HV < 2 ^ 63 := by
            have := hd.hvv_lt
            have h' : d.HV ≤ d.HV * d.V := Nat.le_mul_of_pos_right _ hd.V_pos
            omega
          have hH63 : d.H < 2 ^ 63 := lt_of_le_of_lt (Nat.le_of_dvd hHVp hd.hv_dvd) hHV63
          have hK63 : d.K < 2 ^ 63 := by have := hd.K_le; omega
          have hV63 : d.V < 2 ^ 63 := by have := hd.V_le; omega
          have hqp := qptr_eq (d := d) (r := r) (bh := bh) (d.q) hqo h2 (by rw [hX]; exact hkv.symm) hd.K_pos hH63 hK63
          have hkp := qptr_eq (d := d) (r := r) (bh := bh) (d.k) hqo h2 (by rw [hY]; exact hkv.symm) hd.K_pos hH63 hK63
          have hdop := optr_eq (d := d) (r := r) (bh := bh) (d.dO) hoo h2 h4 hd.V_pos hHV63 hV63
          have hdvp := optr_eq (d := d) (r := r) (bh := bh) (d.dv) hoo h2 h4 hd.V_pos hHV63 hV63

          have hBT63 : d.BT < 2 ^ 63 := by rcases hd.bt_ok with h | h | h <;> omega
          have hBT31 : d.BT ≤ 2 ^ 31 := by rcases hd.bt_ok with h | h | h <;> omega
          have hstart := chunk_start_lt hd hT hr bh
          have hlen_le : lenOf d r bh ≤ d.B * d.T := by
            have := last_tok_lt hd hT hr hbh; omega
          have hBT22 : d.B * d.T ≤ 2 ^ 35 := by
            have h1 := hd.T_ctx; have h2 := hd.B_le
            calc d.B * d.T ≤ 2 ^ 13 * 2 ^ 22 := Nat.mul_le_mul (by omega) h1
              _ = 2 ^ 35 := by norm_num
          -- line 111: the token offsets `o_t`
          refine safe_convert (d := .i32) (d' := .i64) (fun idx => ⟨_, ConvRel.iff_cast_i32_i64.mpr rfl⟩) ?_
          intro x hx

          have hot : ∀ l : Fin d.BT, (((bc (t2.item * (IntV.ofNat d.BT : I64)) : Tensor [d.BT] I64) + x).get1 l).toInt =
              ((chkOf d r bh * d.BT + l : Nat) : Int) := by
            intro l
            have hxl := Tile2.arange64_toInt hx hBT31 l
            have hm1 : (t2.item * (IntV.ofNat d.BT : I64)).toInt = ((chkOf d r bh * d.BT : Nat) : Int) :=
              IntV.I64.mul_nat h1 (IntV.I64.toInt_ofNat hBT63) (by omega)
            show ((t2.item * (IntV.ofNat d.BT : I64)) + x.get1 l).toInt = _
            exact IntV.I64.add_nat hm1 hxl (by have := l.isLt; omega)
          have hTl : (e4.item - b3.item).toInt = (lenOf d r bh : Int) := hlen
          have S := Setup.mk hqp hkp hdop hdvp (gb := d.g.ptr (gOff d r bh : Int)) rfl hot hTl
          have hV : ValsOk d init := hpre.2.2.2.2.2.2
          have hGn : d.useG = false := hGu
          -- lines 127-136: the `K` loop
          refine safe_kloop hP hd hpre hr hbh S rfl rfl rfl rfl fun b_A hK => ?_
          -- lines 137-140: the causal mask, the rounding
          refine safe_cvt ⟨Format.binary32_std, Format.bfloat16_std, Or.inl rfl⟩ fun A hA => ?_
          have hAok : AOk d init r bh A :=
            AOk_of_where (fun a b => hA (a, b, ())) (fun a b => epi_mask S.ot (mt_get S) a b) rfl
              (fun a b hae hbe hab hA' => by
                obtain ⟨hAf, hAh⟩ := hK a b hae hbe hab
                exact epi_entry_nogate hd hV hT hr hbh hbe hab hGn hAf hAh hA')
          -- lines 142-149: the `V` loop
          exact safe_vloop hP hd hpre hr hbh S hAok rfl rfl rfl


/-- **The `nog_fixed` signature's body is safe.** -/
theorem safe_nog_fixed {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (hpre : Pre d init) {r bh : Nat} (hr : r < nChunks d) (hbh : bh < nRows d) {c : Ctx}
    (hc0 : c.pid 0 = r) (hc1 : c.pid 1 = bh)
    (hI : d.idxD = .i32) (hGu : d.useG = false) (hvv : d.varlen = false) :
    Safe ((launch d).env P) (R d r bh) (W d r bh) (fun _ m => Q d init r bh m) init
      ((model d).body c) := by
  obtain ⟨vl, ug, B, T, H, HV, K, V, BT, BK, BV, sc, q, k, dO, dv, g, idxD, N, cu, cuV, NT, ci, ciV⟩ := d
  dsimp only at hI hGu hvv
  subst hI hGu hvv
  simp only [model, Translated.Claims.ChunkBwdDvLocal.chunk_bwd_kernel_dv_local,
    Translated.Claims.ChunkBwdDvLocal.gen_chunk_bwd_kernel_dv_local_nog_fixed, Prog.bind_eq]
  set d : Inst := ⟨false, false, B, T, H, HV, K, V, BT, BK, BV, sc, q, k, dO, dv, g, .i32, N, cu, cuV, NT, ci, ciV⟩ with hdd
  have hGu : d.useG = false := rfl
  have hT : d.varlen = true → TablesOk d := tables_of_pre hpre
  have hciH : d.varlen = true → d.ci.Holds init d.ciVal := fun hv => (hpre.2.2.2.2.2.1 hv).2.2.2.1
  have hcuH : d.varlen = true → d.cu.Holds init d.cuVal := fun hv => (hpre.2.2.2.2.2.1 hv).2.2.1
  have hr31 : r < 2 ^ 31 := lt_trans hr hd.grid0_lt
  have hbh31 : bh < 2 ^ 31 := lt_trans hbh (lt_trans hd.grid1_lt (by norm_num))
  have hHV31 : d.HV < 2 ^ 31 := by
    have := hd.hvv_lt
    have h1 : d.HV ≤ d.HV * d.V := Nat.le_mul_of_pos_right _ hd.V_pos
    omega
  have hHVpos := hd.HV_pos
  have hHV63 : d.HV < 2 ^ 63 := lt_trans hHV31 (by norm_num)
  have hpid0 : tl.program_id c 0 = (IntV.ofNat r : I32) := by simp only [tl.program_id, hc0]
  have hpid1 : tl.program_id c 1 = (IntV.ofNat bh : I32) := by simp only [tl.program_id, hc1]
  rw [hpid0, hpid1]
  -- lines 99: the program ids
  refine safe_conv_nat hr31 fun r1 hv1 => ?_
  refine safe_conv_nat hbh31 fun r2 hv2 => ?_
  have hHVv : (IntV.ofNat d.HV : I64).toInt = (d.HV : Int) := IntV.I64.toInt_ofNat hHV63
  -- line 100: `i_b = i_bh // HV`, `i_h = i_bh % HV`
  refine safe_idiv1 (x := r2.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hv2]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r3 hr3 => ?_
  have hv3 : r3.item.toInt = (bOf d bh : Int) := by
    rw [hr3, hv2, hHVv]; unfold bOf; rw [Int.natCast_div]
  refine safe_irem1 (x := r2.item) (y := (IntV.ofNat d.HV : I64)) (by rw [hv2]; omega)
    (by rw [hHVv]; exact_mod_cast hHVpos) fun r4 hr4 => ?_
  have hv4 : r4.item.toInt = (hvOf d bh : Int) := by
    rw [hr4, hv2, hHVv]; unfold hvOf; rw [Int.natCast_mod]
  have hvf : d.varlen = false := rfl
  refine safe_conv_nat hd.T_lt fun t64 hT64 => ?_
  refine safe_conv_nat hd.T_lt fun t64b hT64b => ?_
  refine safe_conv_nat hd.T_lt fun t64c hT64c => ?_
  have hchk : r1.item.toInt = (chkOf d r bh : Int) := by
    rw [chkOf_false hvf]
    exact hv1
  have hbo := bOf_lt hd hbh
  have hbs : (r3.item * t64.item).toInt = (baseOf d r bh : Int) := by
    have hm := IntV.I64.mul_nat (x := bOf d bh) (y := d.T) hv3 hT64 (by
      have h2 : d.T ≤ 2 ^ 22 := hd.T_ctx
      have h3 : d.B ≤ 8192 := hd.B_le
      have h4 : bOf d bh * d.T ≤ d.B * 2 ^ 22 := Nat.mul_le_mul hbo.le h2
      have h5 : d.B * 2 ^ 22 ≤ 8192 * 2 ^ 22 := Nat.mul_le_mul_right _ h3
      omega)
    rw [hm]
    unfold baseOf
    rw [nOf_false hvf, lo_false hvf]
  have h1 : (r1.item).toInt = (chkOf d r bh : Int) := hchk
  have h2 : ((r3.item * t64.item)).toInt = (baseOf d r bh : Int) := hbs
  have h4 : (r4.item).toInt = (hvOf d bh : Int) := hv4
  obtain ⟨hqo, hoo⟩ := offs_lt hd hT hpre hr hbh
  have hHVp := hd.HV_pos
  have hH := hd.H_pos
  have hdiv : 0 < d.HV / d.H := by
    obtain ⟨m, hm⟩ := hd.hv_dvd
    rw [hm, Nat.mul_div_cancel_left m hH]
    rcases Nat.eq_zero_or_pos m with h | h
    · rw [h] at hm; omega
    · exact h
  have hdiv63 : d.HV / d.H < 2 ^ 63 := by
    have := hd.hvv_lt
    have h' : d.HV ≤ d.HV * d.V := Nat.le_mul_of_pos_right _ hd.V_pos
    have : d.HV / d.H ≤ d.HV := Nat.div_le_self _ _
    omega
  -- line 108: `i_h // (HV // H)`, for `q` and for `k`
  refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [h4]; omega)
    (by rw [IntV.I64.toInt_ofNat hdiv63]; exact_mod_cast hdiv) fun X hX => ?_
  refine safe_idiv1 (x := r4.item) (y := (IntV.ofNat (d.HV / d.H) : I64)) (by rw [h4]; omega)
    (by rw [IntV.I64.toInt_ofNat hdiv63]; exact_mod_cast hdiv) fun Y hY => ?_
  have hkv : (hk d (hvOf d bh) : Int) = (r4.item).toInt / (IntV.ofNat (d.HV / d.H) : I64).toInt := by
    rw [h4, IntV.I64.toInt_ofNat hdiv63]; unfold hk; rw [Int.natCast_div]
  have hHV63 : d.HV < 2 ^ 63 := by
    have := hd.hvv_lt
    have h' : d.HV ≤ d.HV * d.V := Nat.le_mul_of_pos_right _ hd.V_pos
    omega
  have hH63 : d.H < 2 ^ 63 := lt_of_le_of_lt (Nat.le_of_dvd hHVp hd.hv_dvd) hHV63
  have hK63 : d.K < 2 ^ 63 := by have := hd.K_le; omega
  have hV63 : d.V < 2 ^ 63 := by have := hd.V_le; omega
  have hqp := qptr_eq (d := d) (r := r) (bh := bh) (d.q) hqo h2 (by rw [hX]; exact hkv.symm) hd.K_pos hH63 hK63
  have hkp := qptr_eq (d := d) (r := r) (bh := bh) (d.k) hqo h2 (by rw [hY]; exact hkv.symm) hd.K_pos hH63 hK63
  have hdop := optr_eq (d := d) (r := r) (bh := bh) (d.dO) hoo h2 h4 hd.V_pos hHV63 hV63
  have hdvp := optr_eq (d := d) (r := r) (bh := bh) (d.dv) hoo h2 h4 hd.V_pos hHV63 hV63

  have hBT63 : d.BT < 2 ^ 63 := by rcases hd.bt_ok with h | h | h <;> omega
  have hBT31 : d.BT ≤ 2 ^ 31 := by rcases hd.bt_ok with h | h | h <;> omega
  have hstart := chunk_start_lt hd hT hr bh
  have hlen_le : lenOf d r bh ≤ d.B * d.T := by
    have := last_tok_lt hd hT hr hbh; omega
  have hBT22 : d.B * d.T ≤ 2 ^ 35 := by
    have h1 := hd.T_ctx; have h2 := hd.B_le
    calc d.B * d.T ≤ 2 ^ 13 * 2 ^ 22 := Nat.mul_le_mul (by omega) h1
      _ = 2 ^ 35 := by norm_num
  -- line 111: the token offsets `o_t`
  refine safe_convert (d := .i32) (d' := .i64) (fun idx => ⟨_, ConvRel.iff_cast_i32_i64.mpr rfl⟩) ?_
  intro x hx
  refine safe_conv_nat hd.T_lt fun t ht => ?_
  have hot : ∀ l : Fin d.BT, (((bc (r1.item * (IntV.ofNat d.BT : I64)) : Tensor [d.BT] I64) + x).get1 l).toInt =
      ((chkOf d r bh * d.BT + l : Nat) : Int) := by
    intro l
    have hxl := Tile2.arange64_toInt hx hBT31 l
    have hm1 : (r1.item * (IntV.ofNat d.BT : I64)).toInt = ((chkOf d r bh * d.BT : Nat) : Int) :=
      IntV.I64.mul_nat h1 (IntV.I64.toInt_ofNat hBT63) (by omega)
    show ((r1.item * (IntV.ofNat d.BT : I64)) + x.get1 l).toInt = _
    exact IntV.I64.add_nat hm1 hxl (by have := l.isLt; omega)
  have hTl : t.item.toInt = (lenOf d r bh : Int) := by
    rw [ht]
    simp only [lenOf, hi_false hvf, lo_false hvf, nOf_false hvf]
    congr 1
    omega
  have S := Setup.mk hqp hkp hdop hdvp (gb := d.g.ptr (gOff d r bh : Int)) rfl hot hTl
  have hV : ValsOk d init := hpre.2.2.2.2.2.2
  have hGn : d.useG = false := hGu
  -- lines 127-136: the `K` loop
  refine safe_kloop hP hd hpre hr hbh S rfl rfl rfl rfl fun b_A hK => ?_
  -- lines 137-140: the causal mask, the rounding
  refine safe_cvt ⟨Format.binary32_std, Format.bfloat16_std, Or.inl rfl⟩ fun A hA => ?_
  have hAok : AOk d init r bh A :=
    AOk_of_where (fun a b => hA (a, b, ())) (fun a b => epi_mask S.ot (mt_get S) a b) rfl
      (fun a b hae hbe hab hA' => by
        obtain ⟨hAf, hAh⟩ := hK a b hae hbe hab
        exact epi_entry_nogate hd hV hT hr hbh hbe hab hGn hAf hAh hA')
  -- lines 142-149: the `V` loop
  exact safe_vloop hP hd hpre hr hbh S hAok rfl rfl rfl


/-- **One program** of the launch is safe: it reads within `R`, writes within `W`, and ends with
`Q`. The instance selects one of the six signatures (`idx_of`: the tables' dtype, `int32` on a
fixed-length launch). -/
theorem safe_program {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (hpre : Pre d init) {r bh : Nat} (hr : r < nChunks d) (hbh : bh < nRows d) {c : Ctx}
    (hc0 : c.pid 0 = r) (hc1 : c.pid 1 = bh) :
    Safe ((launch d).env P) (R d r bh) (W d r bh) (fun _ m => Q d init r bh m) init
      ((model d).body c) := by
  have hI := idx_of hd
  cases hG : d.useG <;> cases hv : d.varlen
  · exact safe_nog_fixed hP hd hpre hr hbh hc0 hc1 (hI.1 hv) hG hv
  · rcases hI.2 with h | h
    · exact safe_nog_i32 hP hd hpre hr hbh hc0 hc1 h hG hv
    · exact safe_nog_i64 hP hd hpre hr hbh hc0 hc1 h hG hv
  · exact safe_g_fixed hP hd hpre hr hbh hc0 hc1 (hI.1 hv) hG hv
  · rcases hI.2 with h | h
    · exact safe_g_i32 hP hd hpre hr hbh hc0 hc1 h hG hv
    · exact safe_g_i64 hP hd hpre hr hbh hc0 hc1 h hG hv

end Claims.ChunkBwdDvLocal
