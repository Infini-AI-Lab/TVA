import Proof.Decode
import Proof.PtrLemmas
import Proof.LoadLemmas
import Proof.Reads
import Proof.Loop

/-!
# One program of the launch

The model's body is the generated code of the signature the instance selects
(`gen__chunk_scan_fwd_kernel_{none,some}_{16,32,64,128}`: without or with initial states, and the
block size `BLOCK_SIZE_DSTATE`). Each signature's body is walked here, statement by statement, with
the proof kit's rules: the program ids and the set-up (`pid_c`, the metadata loads, the pointers,
`chunk_size_limit`, `seq_idx`, the scale), the state term, the loop over `K` (the generated
`gen_<sig>_L397`, whose text is the same for the four block sizes, so one lemma per variant,
`loop_none` / `loop_some`, serves all) and the epilogue. `SafeProg.lean` is written by
`gen_safeprog.py` from the variant's tactic script (`walk/*.txt`).
-/

namespace Claims.SsdChunkScan.Pf

open TVA

set_option maxHeartbeats 16000000 in
/-- **The signature `gen__chunk_scan_fwd_kernel_none_16`**: one program is safe on its tile. -/
theorem safe_none_16 {E : Env} {d : Inst} {init : Mem} (hd : d.ok) (hpre : Pre d init) (dev : Dev E)
    (hN : d.hasInit = false) (hb : d.BSD = 16) {i k pm pn h : Nat} (hi : i < gx d * d.nmeta * d.nheads)
    (hkd : kOf d i = k) (hpmd : pmOf d i = pm) (hpnd : pnOf d i = pn) (hhd : hOf d i = h) :
    Safe E (R d) (Wt d k pm pn h) (fun _ m => Qt d init k pm pn h m) init
      ((model d).body ((launch d).ctx i)) := by
  obtain ⟨hk, hh, hpm, hpn, ha⟩ := decode_lt hd hi
  rw [hkd] at hk; rw [hhd] at hh; rw [hpmd] at hpm; rw [hpnd] at hpn
  have S : Std d init E k pm pn h := std_of_pre hd hpre dev hk hpm hpn hh
  have Sf := S
  have pid1 : tl.program_id ((launch d).ctx i) 1 = IntV.ofNat k := by rw [pid1_eq, hkd]
  have pid2 : tl.program_id ((launch d).ctx i) 2 = IntV.ofNat h := by rw [pid2_eq, hhd]
  obtain ⟨-, hvcb, hvx, hvdt, hvdA, hvseq, hvC, hvst, hvD, hvin, hvci, hvco, hvout, hmeta, hcb0, -, -, -, -, -⟩ := Sf
  simp only [model, hN, Bool.false_eq_true, ite_false, ite_true,
    Translated.Claims.SsdChunkScan._chunk_scan_fwd_kernel]
  simp only [hb, Translated.Claims.SsdChunkScan.gen__chunk_scan_fwd_kernel_none_16, ofInt1_I64, ofInt64_I32, ofInt63_I32, ofInt64_I64, ofInt32_I64]
  have hk31 : k < 2 ^ 31 := by have := hd.nmeta_lt; omega
  have hh31 : h < 2 ^ 31 := by have := hd.grid_z; omega
  have hcs := cs_pos hd
  have hcs14 := hd.cs_le
  have hcs31 : d.chunk < 2 ^ 31 := by have := hd.cs_le; omega
  have hnpn := npn_pos hd
  have hlc : lc d (k) = k := lc_noinit hN _
  have hlo : lo d (k) = 0 := lo_noinit hN _
  -- `pid_c = pid_bc // 1`
  have hpbc : (IntV.cast (tl.program_id ((launch d).ctx i) 1) : I64).toInt = (k : Int) := by
    rw [pid1]; exact cast_val (IntV.I32.toInt_ofNat hk31)
  have hone64 : (IntV.ofNat 1 : I64).toInt = 1 := by simp
  refine safe_idiv1 (by rw [hpbc]; positivity) (by rw [hone64]; norm_num) (fun r1 h1 => ?_)
  have hpc : r1.item.toInt = (k : Int) := by rw [h1, hpbc, hone64]; simp
  -- `num_pid_n = (hdim + 63) // 64`
  have hP31 := P_small hd
  have hnum : (IntV.ofNat d.headdim + (IntV.ofNat (BN - 1) : I32)).toInt = ((d.headdim + (BN - 1) : Nat) : Int) :=
    IntV.add_nat (IntV.I32.toInt_ofNat (by omega)) (IntV.I32.toInt_ofNat (by norm_num [BN]))
      (by simp only [BN]; omega)
  have hcsv : (IntV.ofNat d.chunk : I32).toInt = (d.chunk : Int) := IntV.I32.toInt_ofNat hcs31
  have hbn : (IntV.ofNat BN : I32).toInt = (BN : Int) := IntV.I32.toInt_ofNat (by norm_num [BN])
  refine safe_idiv1 (by rw [hnum]; positivity) (by rw [hbn]; norm_num [BN]) (fun r2 h2 => ?_)
  have hnp : r2.item.toInt = (npn d : Int) := by
    rw [h2, hnum, hbn]; unfold npn; simp only [BN]; omega
  -- `pid_m`, `pid_n`
  have hp0 : (tl.program_id ((launch d).ctx i) 0).toInt = ((i % gx d : Nat) : Int) := by
    rw [pid0_eq]; exact IntV.I32.toInt_ofNat (by have := hd.grid_lt; have := Nat.mod_le i (gx d); omega)
  refine safe_idiv1 (by rw [hp0]; positivity) (by rw [hnp]; exact_mod_cast hnpn) (fun r3 h3 => ?_)
  have hpmv : r3.item.toInt = (pm : Int) := by rw [h3, hp0, hnp, ← hpmd]; unfold pmOf; exact (Int.natCast_ediv _ _).symm
  refine safe_irem1 (by rw [hp0]; positivity) (by rw [hnp]; exact_mod_cast hnpn) (fun r4 h4 => ?_)
  have hpnv : r4.item.toInt = (pn : Int) := by rw [h4, hp0, hnp, ← hpnd]; unfold pnOf; exact (Int.natCast_emod _ _).symm
  -- the group of the head, twice
  have hph : (tl.program_id ((launch d).ctx i) 2).toInt = (h : Int) := by
    rw [pid2]; exact IntV.I32.toInt_ofNat hh31
  have hrat : ratio d < 2 ^ 31 := by
    have := hd.grid_z; unfold ratio; have := Nat.div_le_self d.nheads d.ngroups; omega
  have hratv : (IntV.ofNat (ratio d) : I32).toInt = (ratio d : Int) := IntV.I32.toInt_ofNat hrat
  have hratp := ratio_pos hd
  refine safe_idiv1 (by rw [hph]; positivity) (by rw [hratv]; exact_mod_cast hratp) (fun r5 h5 => ?_)
  have hg5 : r5.item.toInt = (grp d (h) : Int) := by
    rw [h5, hph, hratv]; exact (Int.natCast_ediv _ _).symm
  refine safe_idiv1 (by rw [hph]; positivity) (by rw [hratv]; exact_mod_cast hratp) (fun r6 h6 => ?_)
  have hg6 : r6.item.toInt = (grp d (h) : Int) := by
    rw [h6, hph, hratv]; exact (Int.natCast_ediv _ _).symm
  -- `pid_b = pid_bc - pid_c · 1 = 0`
  have hone64n : (IntV.ofNat 1 : I64).toInt = ((1 : Nat) : Int) := IntV.toInt_ofNat (by norm_num)
  have hpb : (IntV.cast (tl.program_id ((launch d).ctx i) 1) - r1.item * (IntV.ofNat 1 : I64)).toInt
      = 0 := by
    have h := mul64 hpc hone64n (by omega : k * 1 < 2 ^ 62)
    have := IntV.toInt_sub hpbc h (by simp only [IntV.SFits]; push_cast; constructor <;> omega)
    rw [this]; push_cast; ring
  -- `seq_idx_prev`
  have hT31 : d.seqlen < 2 ^ 31 := by have := hd.T_ctx; omega
  have hkcs : k * d.chunk < d.seqlen := noinit_start_lt hd hN hk
  have hsip : d.seq_idx.ptr 0 + ((IntV.cast (tl.program_id ((launch d).ctx i) 1) - r1.item * IntV.ofNat 1) *
      (IntV.ofNat d.seqlen : I32).cast + r1.item * (IntV.ofNat d.chunk : I32).cast *
        (IntV.ofNat 1 : I64)) = d.seq_idx.ptr ((k * d.chunk * 1 : Nat) : Int) :=
    ptr_c1 d.seq_idx hpb hpc hT31 hcs31 (by omega)
  have hneg : (-(IntV.ofInt 1 : I32)).toInt = -1 := by decide
  refine safe_load_scalar d.seq_idx (idx := k * d.chunk - 1) ?_ ?_ hvseq
    (fun _ => elem_R (E := seq_idxElems d) ⟨k * d.chunk - 1, by omega, rfl⟩ hd.out_seq_idx_disj)
    (fun v hv1 hv2 => ?_)
  · intro hmk
    rw [IntV.le_eq, cast_val (IntV.toInt_ofInt_one (w := 32) (by norm_num)), hpc, decide_eq_true_eq] at hmk
    have hk1 : 1 ≤ k * d.chunk := by
      have : 1 ≤ k := by exact_mod_cast hmk
      exact Nat.mul_pos this hcs
    show (_ : Ptr .i32).offset _ = _
    rw [hsip, Buf.ptr_offset, hneg]
    congr 1
    push_cast [Nat.cast_sub hk1]; ring
  · intro hmk
    have := (seq_len hd)
    omega
  have hprev : v.item = (IntV.ofNat (prevReq d (k)) : I32) := by
    by_cases hle : IntV.le (IntV.cast (IntV.ofInt 1 : I32) : I64) r1.item = true
    · have h1 := hv1 hle
      have hle' := hle
      rw [IntV.le_eq, cast_val (IntV.toInt_ofInt_one (w := 32) (by norm_num)), hpc, decide_eq_true_eq] at hle'
      have hk1 : 1 ≤ k := by exact_mod_cast hle'
      have hk2 : 1 ≤ k * d.chunk := Nat.mul_pos hk1 hcs
      have := hmeta.1 (k * d.chunk - 1) (by omega)
      rw [h1] at this
      rw [Option.some.inj this]
      unfold prevReq; rw [ite_eq_left hk1]
    · have h2 := hv2 (by simpa using hle)
      have hk0 : k = 0 := by
        rw [IntV.le_eq, cast_val (IntV.toInt_ofInt_one (w := 32) (by norm_num)), hpc] at hle
        simp at hle; omega
      rw [h2]; unfold prevReq; rw [hk0]; rfl
  -- the rows of the tile
  have hco0 : (IntV.ofInt 0 : I32).toInt = 0 := IntV.toInt_ofInt_zero
  have hpmB : BM * pm < d.chunk := by unfold nmt at hpm; simp only [BM] at *; omega
  have hbm : (r3.item * (IntV.ofNat BM : I32) + IntV.ofInt 0).toInt = ((pm * BM + 0 : Nat) : Int) := by
    have h1 : (r3.item * (IntV.ofNat BM : I32)).toInt = ((pm * BM : Nat) : Int) :=
      IntV.mul_nat hpmv (IntV.I32.toInt_ofNat (by norm_num [BM])) (by simp only [BM] at *; omega)
    exact IntV.add_nat h1 (by simpa using hco0) (by simp only [BM] at *; omega)
  have hom : ∀ ii : Fin BM, ((bc (r3.item * (IntV.ofNat BM : I32) + IntV.ofInt 0) +
      tl.arange 0 BM : Tensor [BM] I32).get1 ii).toInt = (rowOf d k pm ii : Int) := fun ii => by
    have := IntV.I32.toInt_sadd_arange (n := BM) hbm (by simp only [BM] at *; omega) ii
    refine this.trans ?_; unfold rowOf; rw [hlo]; push_cast; ring
  -- the pointers and the `dA_cumsum` of the tile's rows
  have hHnc : d.nheads * (d.nc * d.chunk) < 2 ^ 31 := hd.dt_i32
  have hnccs : d.nc * d.chunk < 2 ^ 31 := by
    have : d.nc * d.chunk ≤ d.nheads * (d.nc * d.chunk) := Nat.le_mul_of_pos_left _ hd.nheads_pos
    omega
  have hphv : (tl.program_id ((launch d).ctx i) 2).toInt = (h : Int) := by
    rw [pid2]; exact IntV.I32.toInt_ofNat hh31
  have hh_nc : h * (d.nc * d.chunk) < 2 ^ 31 := by
    have : h * (d.nc * d.chunk) ≤ d.nheads * (d.nc * d.chunk) := Nat.mul_le_mul_right _ hh.le
    omega
  have hdAp : d.dA.ptr 0 + ((IntV.cast (tl.program_id ((launch d).ctx i) 1) - r1.item * IntV.ofNat 1) *
      (IntV.ofNat (d.nheads * (d.nc * d.chunk)) : I32).cast + r1.item * (IntV.ofNat d.chunk : I32).cast +
        IntV.cast (tl.program_id ((launch d).ctx i) 2 * (IntV.ofNat (d.nc * d.chunk) : I32))) =
      d.dA.ptr (dtIdx d h k 0 : Int) := by
    have := ptr_a d.dA hpb hpc hphv hHnc hcs31 hnccs hh_nc (by have := noinit_start_lt hd hN hk; omega)
    rw [this]; congr 1; unfold dtIdx; push_cast; ring
  have hrowlt : ∀ l : Fin BM, rowOf d k pm l < 2 ^ 31 := fun l => by
    have := rowOf_lt hd hk hpm l.isLt; have := hd.cs_le; omega
  refine safe_load_vec d.dA (g := fun l : Fin BM => dtIdx d h k 0 + rowOf d k pm l)
    (en := fun l : Fin BM => decide (rowOf d k pm l < d.chunk)) ?_ ?_ ?_ hvdA
    (fun l hl => elem_R (E := dAElems d) ⟨h, k, rowOf d k pm l, hh,
      by have := lc_lt hd hk; rwa [hlc] at this, by simpa using hl,
      by unfold dAIdx dtIdx; ring⟩ hd.out_dA_disj) (fun dAm hd1 hd2 => ?_)
  · intro l
    rw [Tensor.get1_lt, Tensor.get1_full, IntV.lt_eq, hom l, hcsv]
    simp
  · intro l hl
    exact ptr_vec_lane d.dA hdAp hom hrowlt l
  · intro l hl
    have hl' : rowOf d k pm l < d.chunk := by simpa using hl
    have := dtIdx_lt hd hk hh (u := rowOf d k pm l) hl'
    rw [hlc] at this
    have e : dtIdx d h k 0 + rowOf d k pm l = dtIdx d h k (rowOf d k pm l) := by unfold dtIdx; ring
    show dtIdx d h k 0 + rowOf d k pm l < d.dA.len
    rw [e]; exact lt_of_lt_of_le this (dA_len hd)
  have hdAm : ∀ ii : Fin BM, RowOk d k pm ii → ∃ v : F32,
      init.read .f32 (d.dA.ptr (dtIdx d h (lc d k) (rowOf d k pm ii) : Int)).addr = some v ∧
        dAm.get1 ii = v := by
    intro ii hri
    have hl : rowOf d k pm ii < d.chunk := by have := lend_le hd hk; unfold RowOk at hri; omega
    have e : dtIdx d h k 0 + rowOf d k pm ii = dtIdx d h k (rowOf d k pm ii) := by unfold dtIdx; ring
    refine ⟨dAm.get1 ii, ?_, rfl⟩
    have := hd1 ii (by simpa using hl)
    rw [hlc, ← e]; exact this
  -- `chunk_size_limit` and `seq_idx_m`
  have hlimv : ((tl.iminimum (Tensor.scalar (IntV.ofNat d.chunk : I32).cast)
      (Tensor.scalar ((IntV.ofNat d.seqlen : I32).cast - r1.item * (IntV.ofNat d.chunk : I32).cast))).item
      ).toInt = (lend d k : Int) := by
    have h1 : (r1.item * (IntV.ofNat d.chunk : I32).cast).toInt = ((k * d.chunk : Nat) : Int) :=
      mul64 hpc (cast_ofNat hcs31) (by have := hd.T_ctx; omega)
    have h2 : ((IntV.ofNat d.seqlen : I32).cast - r1.item * (IntV.ofNat d.chunk : I32).cast).toInt =
        ((d.seqlen - k * d.chunk : Nat) : Int) :=
      IntV.sub_nat (cast_ofNat hT31) h1 (by omega) (by omega)
    have e : ∀ a b : I64, (tl.iminimum (Tensor.scalar a) (Tensor.scalar b)).item = IntV.min a b :=
      fun _ _ => rfl
    rw [e, IntV.toInt_min, cast_ofNat hcs31, h2, lend_noinit hN]
    push_cast; rfl
  refine safe_load_vec d.seq_idx (g := fun l : Fin BM => k * d.chunk * 1 + rowOf d k pm l)
    (en := fun l : Fin BM => decide (rowOf d k pm l < lend d k)) ?_ ?_ ?_ hvseq
    (fun l hl => elem_R (E := seq_idxElems d) ⟨k * d.chunk * 1 + rowOf d k pm l, by
      have hl' : rowOf d k pm l < lend d k := by simpa using hl
      have := lend_le hd hk
      rw [hlc] at this
      omega, rfl⟩ hd.out_seq_idx_disj) (fun sm hs1 hs2 => ?_)
  · intro l
    rw [Tensor.get1_lt, Tensor.get1_full, IntV.lt_eq, Tensor.get1_castInt, hlimv, cast_val (hom l)]
    simp
  · intro l hl
    exact ptr_vec_lane d.seq_idx hsip hom hrowlt l
  · intro l hl
    have hl' : rowOf d k pm l < lend d k := by simpa using hl
    have := lend_le hd hk
    rw [hlc] at this
    have := (seq_len hd)
    show k * d.chunk * 1 + rowOf d k pm l < d.seq_idx.len
    omega
  have hsm : ∀ ii : Fin BM, RowOk d k pm ii →
      sm.get1 ii = (IntV.ofNat (reqOf d (tokOf d k pm ii)) : I32) := by
    intro ii hri
    have h1 := hs1 ii (decide_eq_true hri)
    have := lend_le hd hk
    rw [hlc] at this
    have hT := (tok_of_row hd hk ⟨by unfold rowOf; omega, hri⟩).1
    have h2 := hmeta.1 (tokOf d k pm ii) hT
    have e : k * d.chunk * 1 + rowOf d k pm ii = tokOf d k pm ii := by unfold tokOf; rw [hlc]; ring
    rw [e] at h1
    rw [h1] at h2
    exact Option.some.inj h2
  refine safe_math (fun i => dev.expTotal _) (fun ex hex => ?_)
  -- sizes used by the pointer evaluations
  have hpnB : BN * pn < d.headdim + 64 := by unfold npn at hpn; simp only [BN] at *; omega
  have hnc1 := nc_pos hd
  have hTcT : d.seqlen * d.cT < 2 ^ 31 := hd.c_arg
  have hT1 := T_pos hd
  have hcT31 : d.cT < 2 ^ 31 := by
    have : d.cT ≤ d.seqlen * d.cT := Nat.le_mul_of_pos_left _ hT1
    omega
  have hgN : grp d h * d.dstate < 2 ^ 31 := by
    have h1 : (grp d h) * d.dstate ≤ d.ngroups * d.dstate := Nat.mul_le_mul_right _ (grp_lt hd hh).le
    have := hd.cT_ge; omega
  have hN31 : d.dstate < 2 ^ 31 := by have := hd.N_le; have := hd.bsd_le; omega
  have hkcs' : k * d.chunk ≤ d.seqlen := hkcs.le
  have hkcsT : k * d.chunk * d.cT < 2 ^ 31 := by
    have : k * d.chunk * d.cT ≤ d.seqlen * d.cT := Nat.mul_le_mul_right _ hkcs'
    omega
  have hPN31 : PN d < 2 ^ 31 := by
    unfold PN
    have h1 : d.headdim * d.dstate ≤ d.nc * (d.nheads * (d.headdim * d.dstate)) := by
      calc d.headdim * d.dstate = 1 * (d.headdim * d.dstate) := (Nat.one_mul _).symm
        _ ≤ (d.nc * d.nheads) * (d.headdim * d.dstate) := Nat.mul_le_mul_right _ (Nat.mul_pos hnc1 hd.nheads_pos)
        _ = _ := by ring
    have := (st_i32_PN hd); unfold PN at this; omega
  have hHPN : d.nheads * PN d < 2 ^ 31 := by
    have : d.nheads * PN d ≤ d.nc * (d.nheads * PN d) := Nat.le_mul_of_pos_left _ hnc1
    have := (st_i32_PN hd); omega
  have hkHPN : k * (d.nheads * PN d) < 2 ^ 31 := by
    have h1 : k * (d.nheads * PN d) ≤ d.nc * (d.nheads * PN d) := Nat.mul_le_mul_right _ (by
      have := lc_lt hd hk; rw [hlc] at this; omega)
    have := (st_i32_PN hd); omega
  have hhPN : h * PN d < 2 ^ 31 := by
    have h1 : h * PN d ≤ d.nheads * PN d := Nat.mul_le_mul_right _ hh.le
    omega
  -- names for the tile's row and column index vectors
  generalize (bc (r3.item * (IntV.ofNat BM : I32) + IntV.ofInt 0) + tl.arange 0 BM : Tensor [BM] I32) = offs_m at hom ⊢
  have hon : ∀ jj : Fin BN, (((bc (r4.item * (IntV.ofNat BN : I32)) : Tensor [BN] I32) + tl.arange 0 BN :
      Tensor [BN] I32).get1 jj).toInt = (colOf pn jj : Int) := by
    have hbn' : (r4.item * (IntV.ofNat BN : I32)).toInt = ((pn * BN : Nat) : Int) :=
      IntV.mul_nat hpnv (IntV.I32.toInt_ofNat (by norm_num [BN])) (by simp only [BN] at *; omega)
    intro jj
    have := IntV.I32.toInt_sadd_arange (n := BN) hbn' (by simp only [BN] at *; omega) jj
    refine this.trans ?_; unfold colOf; push_cast; ring
  generalize ((bc (r4.item * (IntV.ofNat BN : I32)) : Tensor [BN] I32) + tl.arange 0 BN : Tensor [BN] I32) = offs_n at hon ⊢
  -- phase A: the state term `acc₀` (lines 330-361)
  have homw : ∀ ii : Fin BM, ((widenN offs_m).get1 ii).toInt = (rowOf d k pm ii : Int) :=
    fun ii => (widenN_toInt offs_m ii).trans (hom ii)
  have hlend := lend_le hd hk
  have hg := grp_lt hd hh
  have hcT : (IntV.ofNat d.cT : I32).toInt = (d.cT : Int) := IntV.I32.toInt_ofNat hcT31
  have hone : (IntV.ofNat 1 : I32).toInt = ((1 : Nat) : Int) := IntV.I32.toInt_ofNat (by norm_num)
  have hNv : (IntV.ofNat d.dstate : I32).toInt = (d.dstate : Int) := IntV.I32.toInt_ofNat hN31
  have hkd' : ∀ n : Fin 16, ((tl.arange 0 16 : Tensor [16] I32).get1 n).toInt = (n.val : Int) :=
    fun n => IntV.I32.toInt_tl_arange (n := 16) (by have := hd.bsd_le; omega) n
  have hCfit : (lend d k - 1) * d.cT + (d.dstate - 1) * 1 < 2 ^ (32 - 1) := by
    have h1 : (lend d k - 1) * d.cT ≤ (2 * d.chunk + 64) * d.cT :=
      Nat.mul_le_mul_right _ (by omega)
    have := hd.c_off; have := hd.N_le; omega
  have hClen : lend d k = 0 ∨ d.dstate = 0 ∨
      lc d k * d.chunk * d.cT + grp d h * d.dstate + (lend d k - 1) * d.cT + (d.dstate - 1) * 1 < d.C.len := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · exact Or.inl h0
    refine Or.inr (Or.inr ?_)
    have e1 : (lc d k * d.chunk + (lend d k - 1)) * d.cT ≤ (d.seqlen - 1) * d.cT :=
      Nat.mul_le_mul_right _ (by omega)
    have e1' : (lc d k * d.chunk + (lend d k - 1)) * d.cT =
        lc d k * d.chunk * d.cT + (lend d k - 1) * d.cT := Nat.add_mul _ _ _
    have e2 : (grp d h + 1) * d.dstate ≤ d.ngroups * d.dstate := grp_mul_le hd hh d.dstate
    have e2' : (grp d h + 1) * d.dstate = grp d h * d.dstate + d.dstate := by rw [Nat.add_mul, Nat.one_mul]
    have := (C_len hd)
    have := hd.dstate_pos
    omega
  -- the `[BSD, BN]` tile of the state
  have hdsv : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := by decide
  have hP31' : d.headdim < 2 ^ 31 := P_lt31 hd
  have hPv : (IntV.ofNat d.headdim : I32).toInt = (d.headdim : Int) := IntV.I32.toInt_ofNat hP31'
  have hSfit0 : (d.dstate - 1) * 1 < 2 ^ (32 - 1) := by omega
  have hSfit1 : (d.headdim - 1) * d.dstate < 2 ^ (32 - 1) := by
    have : (d.headdim - 1) * d.dstate ≤ d.headdim * d.dstate := Nat.mul_le_mul_right _ (by omega)
    have hPN31' : d.headdim * d.dstate < 2 ^ 31 := by unfold PN at hPN31; exact hPN31
    omega
  have hSfit : (d.dstate - 1) * 1 + (d.headdim - 1) * d.dstate < 2 ^ (32 - 1) := by
    have : (d.headdim - 1) * d.dstate + d.dstate ≤ d.headdim * d.dstate := by
      have := hd.headdim_pos
      exact le_of_eq (by rw [← Nat.succ_mul]; congr 1; omega)
    have hPN31' : d.headdim * d.dstate < 2 ^ 31 := by unfold PN at hPN31; exact hPN31
    have := hd.dstate_pos
    omega
  have hSlen : d.dstate = 0 ∨ d.headdim = 0 ∨ stBase d false (lc d k) 0 h + (d.dstate - 1) * 1 +
      (d.headdim - 1) * d.dstate < (stBuf d false).len :=
    Or.inr (Or.inr (st_len hd hh (fun _ => lc_lt hd hk) (fun h' => absurd h' (by simp))))
  have hu : ∀ ii : Fin BM, RowOk d k pm ii → (d.hasInit && fromInit d (tokOf d k pm ii)) = false := by
    intro ii _; simp [hN]
  refine safe_convert (fun _ => exists_conv_f32_bf16 _ _) (fun z hz => ?_)
  have hz0 : ∀ i j, z.get2 i j = FloatV.ofPat 0 := fun i j =>
    convRel_zf32 (by have := hz (i, j, ()); simp only [tl.full] at this; exact this)
  refine safe_load_tileAt d.C (e := lc d k * d.chunk * d.cT + grp d h * d.dstate) (s0 := d.cT) (s1 := 1)
    (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun n : Fin 16 => n.val) (M := lend d k)
    (N := d.dstate) ?_ ?_ ?_ hvC ?_ fun vC hv1 hv2 => ?_
  · refine Tile2.ptr_lane_on (d := .bf16) d.C ?_ (ρ := fun i : Fin BM => rowOf d k pm i)
      (κ := fun n : Fin 16 => n.val) hom hkd' hcT hone hCfit
    rw [hlc]
    exact (ptr_b d.C hpb hpc hg6 hTcT hcs31 hcT31 hN31 hgN (by omega) hkcsT)
  · exact maskAt_gen homw hkd' hlimv hNv
  · exact hClen
  · exact tile_C_R hd hlend.2 hg le_rfl _ _
  refine safe_load_tileAt (stBuf d false) (e := stBase d false (lc d k) 0 h) (s0 := 1) (s1 := d.dstate)
    (ρ := fun n : Fin 16 => n.val) (κ := fun jj : Fin BN => colOf pn jj) (M := d.dstate)
    (N := d.headdim) ?_ ?_ ?_ (stBuf_valid hvst hvin false (fun h' => absurd h' (by simp))) ?_
    fun vS hS1 hS2 => ?_
  · refine Tile2.ptr_lane_sum_swap_of_on (stBuf d false) ?_
      (fun i j hi => Tile2.colMul_toInt_on hkd' hdsv hSfit0 i j hi)
      (fun i j hj => Tile2.rowMul_toInt_on hon hNv hSfit1 i j hj) hSfit
    simp only [stBuf, stBase, Bool.false_eq_true, ite_false]
    rw [hlc]
    exact ptr_s d.states hpb hpc hphv (by have := hd.st_i32; have := st_i32_PN hd; omega) hHPN hPN31 hhPN hkHPN
  · exact maskAt_gen hkd' hon hNv hPv
  · exact hSlen
  · exact tile_st_R hd false (fun h' => absurd h' (by simp))
      (fun _ => lc_lt hd hk) (fun h' => absurd h' (by simp)) hh _ _
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun b1 hb1 => ?_)
  refine safe_dot (dev.dotTotal _ _ _) (fun rr hrr => ?_)
  refine safe_mul (fun acc hacc => ?_)
  have hA : APost d init k pm pn h acc := by
    intro hV ii jj hri hcj
    have hrow : lo d k ≤ rowOf d k pm ii ∧ rowOf d k pm ii < lend d k := ⟨by unfold rowOf; omega, hri⟩
    obtain ⟨ht, hchk, -, -⟩ := tok_of_row hd hk hrow
    have ht' : tokOf d k pm ii < d.seqlen := ht
    have hchk' : chk d (tokOf d k pm ii) = lc d k := hchk
    have hrow' : rowOf d k pm ii < lend d k := hri
    refine accA_fact (P := E.P) dev.dotAcc hd hV ht' hh hcj (hbs := hb) ?hsc hrr ?_ ?_ (hacc (ii, jj, ()))
    · -- the scale of the state term
      have hT' : tokOf d k pm ii < d.seqlen := ht
      have hmod' : tokOf d k pm ii % d.chunk = rowOf d k pm ii := by
        have := (tok_of_row hd hk hrow).2.2.1; exact this
      have hchk'' : chk d (tokOf d k pm ii) = k := by rw [hchk', hlc]
      obtain ⟨a, hra, hav⟩ := hdAm ii hri
      have hcond : (sm.eq (bc v.item)).get1 ii =
          decide (reqOf d (tokOf d k pm ii) = prevReq d k) := by
        show IntV.eq (sm.get1 ii) v.item = _
        rw [IntV.eq_eq, hsm ii hri, hprev, IntV.I32.toInt_ofNat (reqOf_lt hd _),
          IntV.I32.toInt_ofNat (by unfold prevReq; split_ifs; exact reqOf_lt hd _; norm_num)]
        simp
      refine scale_noinit (P := E.P) dev.expAcc hd hV hN hT' hh (p := 0) hd.headdim_pos
        (a := a) (e0 := ex.get1 ii) ?_ ?_ ?_
      · rw [hchk'', hmod']; rw [hlc] at hra; exact hra
      · have := hex (ii, ()); rw [← hav]; exact this
      · show (if (sm.eq (bc v.item)).get (ii, ()) = true then ex.get (ii, ()) else
          (bc zf32 : Tensor [BM] F32).get (ii, ())) = _
        have hc2 : (sm.eq (bc v.item)).get (ii, ()) = decide (reqOf d (tokOf d k pm ii) = prevReq d k) :=
          hcond
        rw [hc2]
        have hf := fromInit_noinit hd hT'
        rw [hchk''] at hf
        by_cases hq : reqOf d (tokOf d k pm ii) = prevReq d k
        · have : ¬ fromInit d (tokOf d k pm ii) = true := fun h' => (hf.mp h') hq.symm
          simp [hq, this]
          rfl
        · have : fromInit d (tokOf d k pm ii) = true := hf.mpr (fun h' => hq h'.symm)
          simp [hq, this]
          rfl
    · intro n
      have e : cIdx d (tokOf d k pm ii) (grp d h) n =
          lc d k * d.chunk * d.cT + grp d h * d.dstate + rowOf d k pm ii * d.cT + n * 1 := by
        unfold cIdx tokOf; ring
      refine ⟨fun hn => ?_, fun hn => ?_⟩
      · rw [e]; exact hv1 ii n hrow' hn
      · exact (hv2 ii n (by omega) z rfl).trans (hz0 ii n)
    · intro n
      refine ⟨vS.get2 n jj, ?_, fun hn => ?_, fun hn => ?_⟩
      · exact hb1 (n, jj, ())
      · have e : stSrc d (tokOf d k pm ii) h (colOf pn jj) n =
            (stBuf d false).ptr ((stBase d false (lc d k) 0 h + n * 1 + colOf pn jj * d.dstate : Nat) : Int) := by
          unfold stSrc
          rw [hu ii hri, hchk']
          simp only [stBase, Bool.false_eq_true, ite_false]; congr 2; ring
        rw [e]; exact hS1 n jj hn hcj
      · exact hS2 n jj (by omega) (bc zf32) rfl
  -- phase B: the loop over the chunk's tokens (line 397)
  have hlo0n : (IntV.ofInt 0 : I32).toInt = 0 := IntV.toInt_ofInt_zero
  have hcoK : (IntV.ofInt 0 : I32).toInt = (lo d k : Int) := by rw [hlo]; exact hlo0n
  have hone' : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := by decide
  have hcsw : ((IntV.cast (IntV.ofNat d.chunk : I32) : IntV true 64)).toInt = (d.chunk : Int) := by
    rw [IntV.toInt_cast _ (by norm_num)]; exact IntV.I32.toInt_ofNat hcs31
  have hok : ∀ l : Fin BK, ((tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32).get1 l).toInt =
      ((lo d k + l : Nat) : Int) := fun l => by
    have h1 := IntV.I32.toInt_tl_arange (n := BK) (by norm_num [BK]) l
    have h2 := l.isLt
    show ((tl.arange 0 BK).get1 l + (IntV.ofInt 0 : I32)).toInt = _
    rw [show lo d k + (l : Nat) = (l : Nat) + lo d k by ring]
    exact IntV.add_nat h1 hcoK (by have h3 := l.isLt; rw [hlo]; simp only [BK] at h3 ⊢; omega)
  refine loop_none S ?C ?hhi ?hst0 (hkont := fun t hB => ?_)
  rotate_right
  have hlend := lend_le hd hk
  have hcsp := cs_pos hd
  have hcs14 := hd.cs_le
  have hlo' := lo_lt hd hk
  have hP256 := P_small hd
  have hw : 32 ≤ 64 := by norm_num
  have hpow : 2 ^ 31 ≤ 2 ^ (64 - 1) := Nat.pow_le_pow_right (by norm_num) (by omega)
  have hpmB : BM * pm < d.chunk := by
    unfold nmt at hpm; simp only [BM] at *; omega
  have hpnB : BN * pn < d.headdim + 64 := by
    unfold npn at hpn; simp only [BN] at *; omega
  have hone : (IntV.ofNat 1 : I32).toInt = ((1 : Nat) : Int) := IntV.I32.toInt_ofNat (by norm_num)
  have hoo := hom
  have hnn := hon
  -- `D[h]`
  have hhD : h < d.D.len := lt_of_lt_of_le hh (D_len hd)
  have hDp : d.D.ptr 0 + (tl.program_id ((launch d).ctx i) 2) * (IntV.ofInt 1 : I32) = d.D.ptr (h : Int) := by
    have : ((tl.program_id ((launch d).ctx i) 2) * (IntV.ofInt 1 : I32)).toInt = ((h * 1 : Nat) : Int) :=
      IntV.mul_nat hphv (by decide) (show h * 1 < 2 ^ (32 - 1) by have := hd.grid_z; omega)
    show (d.D.ptr 0).offset _ = _
    rw [Buf.ptr_offset, this]; congr 1; push_cast; ring
  obtain ⟨D0, hD0⟩ := d.D.read_some hvD hhD
  refine safe_load1 (p := d.D.ptr 0 + (tl.program_id ((launch d).ctx i) 2) * (IntV.ofInt 1 : I32)) (v0 := D0)
    (by rw [hDp]; exact hD0)
    (by rw [hDp]; exact ((d.D.span_sub_elems (S := DElems d) (j := h) ⟨h, hh, rfl⟩).trans
      (elems_R (b := d.D) (S := DElems d) (E := DElems d) (subset_refl _) hd.out_D_disj))) ?_
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun Dc hDc => ?_)
  -- the residual `x` tile
  refine safe_convert (fun _ => exists_conv_f32_bf16 _ _) (fun z hz => ?_)
  have hz0 : ∀ i j, z.get2 i j = FloatV.ofPat 0 := fun i j =>
    convRel_zf32 (by have := hz (i, j, ()); simp only [tl.full] at this; exact this)
  have hxTv : (IntV.ofNat d.xT : I32).toInt = (d.xT : Int) := by
    refine IntV.I32.toInt_ofNat ?_
    have := hd.x_off; have : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
    omega
  have hPv : (IntV.ofNat d.headdim : I32).toInt = (d.headdim : Int) := IntV.I32.toInt_ofNat (by omega)
  have hxfit : (lend d k - 1) * d.xT + (d.headdim - 1) * 1 < 2 ^ (32 - 1) := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · rw [h0]; simp only [Nat.zero_sub, Nat.zero_mul]; omega
    have h1 : lend d k * d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.mul_le_mul_right _ (by omega)
    have e : (lend d k - 1) * d.xT + d.xT = lend d k * d.xT := by
      rw [← Nat.succ_mul]; congr 1; omega
    have := hd.x_off; have := hd.xT_ge
    have h3 : d.headdim ≤ d.nheads * d.headdim := Nat.le_mul_of_pos_left _ hd.nheads_pos
    have := hd.headdim_pos
    omega
  have hxlen : lend d k = 0 ∨ d.headdim = 0 ∨
      xIdx d (lc d k * d.chunk) h 0 + (lend d k - 1) * d.xT + (d.headdim - 1) * 1 < d.x.len := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · exact Or.inl h0
    · exact Or.inr (Or.inr (x_tile_len hd hk hh h0))
  refine safe_load_tileAt d.x (e := xIdx d (lc d k * d.chunk) h 0) (s0 := d.xT) (s1 := 1)
    (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
    (M := lend d k) (N := d.headdim) ?_ ?_ ?_ hvx ?_ fun xr0 hx1 hx2 => ?_
  · refine Tile2.ptr_lane_on (d := .bf16) d.x ?_ (rows := offs_m) (cols := offs_n)
      (a0 := (IntV.ofNat d.xT : I32)) (a1 := (IntV.ofNat 1 : I32))
      (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
      (M := lend d k) (N := d.headdim) hom hon hxTv hone hxfit
    have hxT31 : d.seqlen * d.xT < 2 ^ 31 := hd.x_arg
    have hxT : d.xT < 2 ^ 31 := by
      have : d.xT ≤ d.seqlen * d.xT := Nat.le_mul_of_pos_left _ (T_pos hd)
      omega
    have hhP : h * d.headdim < 2 ^ 31 := by
      have := hd.xT_ge; have : h * d.headdim ≤ d.nheads * d.headdim := Nat.mul_le_mul_right _ hh.le
      have := hd.x_off
      have : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
      omega
    have hkx : k * d.chunk * d.xT < 2 ^ 31 := by
      have : k * d.chunk * d.xT ≤ d.seqlen * d.xT := Nat.mul_le_mul_right _ hkcs.le
      omega
    rw [ptr_b d.x hpb hpc hphv hxT31 hcs31 hxT (P_lt31 hd) hhP (by omega) hkx]
    congr 1; unfold xIdx; rw [hlc]; push_cast; ring
  · exact maskAt_gen (fun ii => (widenN_toInt offs_m ii).trans (hom ii)) hon hlimv hPv
  · exact hxlen
  · exact tile_x_R hd hlend.2 hh le_rfl _ _
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun xr hxr => ?_)
  refine safe_mul (fun xDm hxDm => ?_)
  refine safe_addc (fun accF hma => ?_)
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun out16 ho => ?_)
  refine safe_last ?_
  have hHP31 : d.nheads * d.headdim < 2 ^ 31 := by
    have := hd.out_off
    have : d.nheads * d.headdim ≤ (2 * d.chunk + 64) * (d.nheads * d.headdim) := Nat.le_mul_of_pos_left _ (by omega)
    omega
  have hHPv : (IntV.ofNat (d.nheads * d.headdim) : I32).toInt = ((d.nheads * d.headdim : Nat) : Int) :=
    IntV.I32.toInt_ofNat hHP31
  have hPHP : d.headdim ≤ d.nheads * d.headdim := Nat.le_mul_of_pos_left _ hd.nheads_pos
  have hofit0 : (lend d k - 1) * (d.nheads * d.headdim) + (d.headdim - 1) * 1 < 2 ^ (32 - 1) := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · rw [h0]; simp only [Nat.zero_sub, Nat.zero_mul]; omega
    have h1 : lend d k * (d.nheads * d.headdim) ≤ (2 * d.chunk + 64) * (d.nheads * d.headdim) :=
      Nat.mul_le_mul_right _ (by omega)
    have e : (lend d k - 1) * (d.nheads * d.headdim) + d.nheads * d.headdim = lend d k * (d.nheads * d.headdim) := by
      rw [← Nat.succ_mul]; congr 1; omega
    have := hd.out_off; have := hd.headdim_pos
    omega
  have hofit1 : (lend d k - 1) * (d.nheads * d.headdim) < 2 ^ (32 - 1) := by omega
  have hofit2 : (d.headdim - 1) * 1 < 2 ^ (32 - 1) := by omega
  have houtlen : lend d k = 0 ∨ d.headdim = 0 ∨ lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim +
      (lend d k - 1) * (d.nheads * d.headdim) + (d.headdim - 1) * 1 < d.out.len := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · exact Or.inl h0
    refine Or.inr (Or.inr ?_)
    have e1 : (lc d k * d.chunk + (lend d k - 1)) * (d.nheads * d.headdim) ≤ (d.seqlen - 1) * (d.nheads * d.headdim) := 
      Nat.mul_le_mul_right _ (by omega)
    have e1' : (lc d k * d.chunk + (lend d k - 1)) * (d.nheads * d.headdim) =
        lc d k * d.chunk * (d.nheads * d.headdim) + (lend d k - 1) * (d.nheads * d.headdim) := Nat.add_mul _ _ _
    have e2 : (h + 1) * d.headdim ≤ d.nheads * d.headdim := Nat.mul_le_mul_right _ hh
    have e2' : (h + 1) * d.headdim = h * d.headdim + d.headdim := by rw [Nat.add_mul, Nat.one_mul]
    have e3 : (d.seqlen - 1) * (d.nheads * d.headdim) + d.nheads * d.headdim = d.seqlen * (d.nheads * d.headdim) := by
      rw [← Nat.succ_mul]; congr 1; have := T_pos hd; omega
    have := (out_len hd); have := hd.headdim_pos
    omega
  refine safe_store_tileAt d.out (e := lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim) (s0 := d.nheads * d.headdim)
    (s1 := 1) (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
    (M := lend d k) (N := d.headdim) ?_ ?_ ?_ ?_ ?_ ?_ hvout (subset_refl _) fun m' hread hframe hpres => ?_
  · refine Tile2.ptr_lane_sum_of_on (d := .bf16) d.out ?_
      (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
      (M := lend d k) (N := d.headdim) (s0 := d.nheads * d.headdim) (s1 := 1)
      (fun i j hi => Tile2.mulCol_toInt_on hoo hHPv hofit1 i j hi)
      (fun i j hj => Tile2.rowMul_toInt_on hnn hone hofit2 i j hj) hofit0
    have hout31 : d.seqlen * (d.nheads * d.headdim) < 2 ^ 31 := hd.out_arg
    have hHP : d.nheads * d.headdim < 2 ^ 31 := by
      have : d.nheads * d.headdim ≤ d.seqlen * (d.nheads * d.headdim) := Nat.le_mul_of_pos_left _ (T_pos hd)
      omega
    have hhP : h * d.headdim < 2 ^ 31 := by
      have : h * d.headdim ≤ d.nheads * d.headdim := Nat.mul_le_mul_right _ hh.le
      omega
    have hko : k * d.chunk * (d.nheads * d.headdim) < 2 ^ 31 := by
      have : k * d.chunk * (d.nheads * d.headdim) ≤ d.seqlen * (d.nheads * d.headdim) :=
        Nat.mul_le_mul_right _ hkcs.le
      omega
    rw [ptr_b d.out hpb hpc hphv hout31 hcs31 hHP (P_lt31 hd) hhP (by omega) hko]
    congr 1; rw [hlc]
  · exact maskAt_gen (fun ii => (widenN_toInt offs_m ii).trans (hom ii)) hnn hlimv hPv
  · exact houtlen
  · exact Tile2.inj_rowMajor (by norm_num) (by omega)
  · intro i i' _ _ h'; exact Fin.ext (by unfold rowOf at h'; omega)
  · intro j j' _ _ h'; exact Fin.ext (by unfold colOf at h'; omega)
  refine safe_ret ?_
  intro ii jj hii hjj hri hcj
  have hrow : lo d k ≤ rowOf d k pm ii ∧ rowOf d k pm ii < lend d k :=
    ⟨by unfold rowOf; omega, hri⟩
  have ht' : tokOf d k pm ii < d.seqlen := (tok_of_row hd hk hrow).1
  have hidx : lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim + rowOf d k pm ii * (d.nheads * d.headdim) +
      colOf pn jj * 1 = outIdx d (tokOf d k pm ii) h (colOf pn jj) := by
    unfold outIdx tokOf; ring
  refine ⟨out16.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩, ?_, fun hV => ?_⟩
  · unfold rdB
    rw [← hidx]
    exact hread ⟨ii, hii⟩ ⟨jj, hjj⟩ hri hcj
  · have hx0 : init.read .bf16 (d.x.ptr (xIdx d (tokOf d k pm ii) h (colOf pn jj) : Int)).addr =
        some (xr0.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) := by
      have e : xIdx d (lc d k * d.chunk) h 0 + rowOf d k pm ii * d.xT + colOf pn jj * 1 =
          xIdx d (tokOf d k pm ii) h (colOf pn jj) := by unfold xIdx tokOf; ring
      rw [← e]; exact hx1 ⟨ii, hii⟩ ⟨jj, hjj⟩ hri hcj
    refine final_fact hd hV ht' hh hcj (acc := t.1.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) (D := Dc.item)
      (xr := xr.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) (r := accF.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩)
      (hB hV ⟨ii, hii⟩ ⟨jj, hjj⟩ hri hcj) hD0 (hDc ()) hx0 (hxr (⟨ii, hii⟩, ⟨jj, hjj⟩, ()))
      (m := xDm.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) (hxDm (⟨ii, hii⟩, ⟨jj, hjj⟩, ()))
      (hma (⟨ii, hii⟩, ⟨jj, hjj⟩, ())) (ho (⟨ii, hii⟩, ⟨jj, hjj⟩, ()))

  case C => exact ⟨by norm_num, hom, hon, hok, widenN_toInt, hcsw, hlimv, hdAm⟩
  case hhi =>
    have h1 : (r3.item + IntV.ofInt 1).toInt = ((pm + 1 : Nat) : Int) :=
      IntV.add_nat hpmv (by simpa using IntV.toInt_ofInt_one (w := 32) (by norm_num))
        (by simp only [BM] at *; omega)
    have h2 := IntV.mul_nat h1 (IntV.I32.toInt_ofNat (n := BM) (by norm_num [BM]))
      (show (pm + 1) * BM < 2 ^ (32 - 1) by simp only [BM] at *; omega)
    have hkm : (IntV.cast ((r3.item + IntV.ofInt 1) * (IntV.ofNat BM : I32)) : I64).toInt =
        ((BM * (pm + 1) : Nat) : Int) := by
      rw [cast_val h2]; push_cast; ring
    have e : ∀ a b : I64, (tl.iminimum (Tensor.scalar a) (Tensor.scalar b)).item = IntV.min a b :=
      fun _ _ => rfl
    rw [e, IntV.toInt_min, hkm, hlimv]; push_cast; rfl
  case hst0 =>
    have hcsv' : (IntV.ofNat d.chunk : I32).toInt = (d.chunk : Int) := hcsv
    have hxTv : (IntV.ofNat d.xT : I32).toInt = (d.xT : Int) := by
      refine IntV.I32.toInt_ofNat ?_
      have := hd.x_off; have : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
      omega
    have hok' : ∀ l : Fin BK, ((tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32).get1 l).toInt =
        ((lo d k + BK * 0 + l : Nat) : Int) := fun l => by simpa using hok l
    have hlt1 : ∀ l : Fin BK, (lo d k + l) * 1 < 2 ^ (32 - 1) := by
      intro l; have := l.isLt; have := hlo; simp only [BK] at *; omega
    have hm : ∀ l : Fin BK, (((tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32) *
        (bc (IntV.ofInt 1 : I32) : Tensor [BK] I32)).get (l, ())).toInt = (((lo d k + l) * 1 : Nat) : Int) := fun l => by
      have := Tensor.get1_muls (tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32) (IntV.ofInt 1 : I32) l
      rw [show ((tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32) *
          (bc (IntV.ofInt 1 : I32) : Tensor [BK] I32)).get (l, ()) =
        ((tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32).get1 l) * (IntV.ofInt 1 : I32) from rfl]
      exact IntV.mul_nat (hok l) hone' (hlt1 l)
    have hkc : k * d.chunk < 2 ^ 31 := by omega
    refine ⟨rfl, ?_, ?_, ?_, ?_, ?_⟩
    · intro ii l hrow
      refine Tile2.ptr_lane_on (d := .f32) d.cb ?_ (rows := offs_m)
        (cols := (tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32))
        (a0 := (IntV.ofNat d.chunk : I32)) (a1 := (IntV.ofNat 1 : I32))
        (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun l : Fin BK => lo d k + BK * 0 + l)
        (M := d.chunk) (N := lo d k + BK) hom hok' hcsv' hone
        (by have : (d.chunk - 1) * d.chunk ≤ 2 ^ 14 * 2 ^ 14 := Nat.mul_le_mul (by omega) hcs14
            simp only [BK] at *; omega) ii l hrow (by simp only [BK]; omega)
      have hcbA : d.nc * (d.ngroups * (d.chunk * d.chunk)) < 2 ^ 31 := hd.cb_i32
      have hGcs : d.ngroups * (d.chunk * d.chunk) < 2 ^ 31 := by
        have : d.ngroups * (d.chunk * d.chunk) ≤ d.nc * (d.ngroups * (d.chunk * d.chunk)) := Nat.le_mul_of_pos_left _ hnc1
        omega
      have hcs2 : d.chunk * d.chunk < 2 ^ 31 := by
        have : d.chunk * d.chunk ≤ d.ngroups * (d.chunk * d.chunk) := Nat.le_mul_of_pos_left _ hd.groups_pos
        omega
      have hgc : grp d h * (d.chunk * d.chunk) < 2 ^ 31 := by
        have : grp d h * (d.chunk * d.chunk) ≤ d.ngroups * (d.chunk * d.chunk) :=
          Nat.mul_le_mul_right _ (grp_lt hd hh).le
        omega
      have hkc' : k * (d.ngroups * (d.chunk * d.chunk)) < 2 ^ 31 := by
        have : k * (d.ngroups * (d.chunk * d.chunk)) ≤ d.nc * (d.ngroups * (d.chunk * d.chunk)) :=
          Nat.mul_le_mul_right _ (by have := lc_lt hd hk; rw [hlc] at this; omega)
        omega
      rw [ptr_a d.cb hpb hpc hg5 hcbA hGcs hcs2 hgc hkc']
      congr 1; unfold cbIdx; rw [hlc]; push_cast; ring
    · intro l jj hj
      refine Tile2.ptr_lane_on (d := .bf16) d.x ?_
        (rows := (tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32)) (cols := offs_n)
        (a0 := (IntV.ofNat d.xT : I32)) (a1 := (IntV.ofNat 1 : I32))
        (ρ := fun l : Fin BK => lo d k + BK * 0 + l) (κ := fun jj : Fin BN => colOf pn jj)
        (M := lo d k + BK) (N := d.headdim) hok' hon hxTv hone ?_ l jj (by simp only [BK]; omega) hj
      · have hxT31 : d.seqlen * d.xT < 2 ^ 31 := hd.x_arg
        have hxT : d.xT < 2 ^ 31 := by
          have : d.xT ≤ d.seqlen * d.xT := Nat.le_mul_of_pos_left _ hT1
          omega
        have hhP : h * d.headdim < 2 ^ 31 := by
          have := hd.xT_ge; have : h * d.headdim ≤ d.nheads * d.headdim := Nat.mul_le_mul_right _ hh.le
          have := hd.x_off
          have : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
          omega
        have hkx : k * d.chunk * d.xT < 2 ^ 31 := by
          have : k * d.chunk * d.xT ≤ d.seqlen * d.xT := Nat.mul_le_mul_right _ hkcs'
          omega
        rw [ptr_b d.x hpb hpc hphv hxT31 hcs31 hxT (P_lt31 hd) hhP (by omega) hkx]
        congr 1; unfold xIdx; rw [hlc]; push_cast; ring
      · have h1 : (lo d k + BK) * d.xT ≤ (2 * d.chunk + 64) * d.xT :=
          Nat.mul_le_mul_right _ (by simp only [BK]; omega)
        have e : (lo d k + BK - 1) * d.xT + d.xT = (lo d k + BK) * d.xT := by
          rw [← Nat.succ_mul]; congr 1
        have := hd.x_off
        have h3 : d.headdim ≤ d.nheads * d.headdim := Nat.le_mul_of_pos_left _ hd.nheads_pos
        have := hd.xT_ge
        have := hd.headdim_pos
        omega
    · intro l
      show Ptr.offset _ _ = _
      rw [ptr_a d.dt hpb hpc hphv hHnc hcs31 hnccs hh_nc hkc, Buf.ptr_offset, hm l]
      congr 1; unfold dtIdx; rw [hlc]; push_cast; ring
    · intro l
      show Ptr.offset _ _ = _
      rw [ptr_a d.dA hpb hpc hphv hHnc hcs31 hnccs hh_nc hkc, Buf.ptr_offset, hm l]
      congr 1; unfold dtIdx; rw [hlc]; push_cast; ring
    · intro hV ii jj hri hcj
      obtain ⟨hfin, h1, h2⟩ := hA hV ii jj hri hcj
      exact loop_init (lTok_tile hd hk hri) hfin h1 h2

set_option maxHeartbeats 16000000 in
/-- **The signature `gen__chunk_scan_fwd_kernel_none_32`**: one program is safe on its tile. -/
theorem safe_none_32 {E : Env} {d : Inst} {init : Mem} (hd : d.ok) (hpre : Pre d init) (dev : Dev E)
    (hN : d.hasInit = false) (hb : d.BSD = 32) {i k pm pn h : Nat} (hi : i < gx d * d.nmeta * d.nheads)
    (hkd : kOf d i = k) (hpmd : pmOf d i = pm) (hpnd : pnOf d i = pn) (hhd : hOf d i = h) :
    Safe E (R d) (Wt d k pm pn h) (fun _ m => Qt d init k pm pn h m) init
      ((model d).body ((launch d).ctx i)) := by
  obtain ⟨hk, hh, hpm, hpn, ha⟩ := decode_lt hd hi
  rw [hkd] at hk; rw [hhd] at hh; rw [hpmd] at hpm; rw [hpnd] at hpn
  have S : Std d init E k pm pn h := std_of_pre hd hpre dev hk hpm hpn hh
  have Sf := S
  have pid1 : tl.program_id ((launch d).ctx i) 1 = IntV.ofNat k := by rw [pid1_eq, hkd]
  have pid2 : tl.program_id ((launch d).ctx i) 2 = IntV.ofNat h := by rw [pid2_eq, hhd]
  obtain ⟨-, hvcb, hvx, hvdt, hvdA, hvseq, hvC, hvst, hvD, hvin, hvci, hvco, hvout, hmeta, hcb0, -, -, -, -, -⟩ := Sf
  simp only [model, hN, Bool.false_eq_true, ite_false, ite_true,
    Translated.Claims.SsdChunkScan._chunk_scan_fwd_kernel]
  simp only [hb, Translated.Claims.SsdChunkScan.gen__chunk_scan_fwd_kernel_none_32, ofInt1_I64, ofInt64_I32, ofInt63_I32, ofInt64_I64, ofInt32_I64]
  have hk31 : k < 2 ^ 31 := by have := hd.nmeta_lt; omega
  have hh31 : h < 2 ^ 31 := by have := hd.grid_z; omega
  have hcs := cs_pos hd
  have hcs14 := hd.cs_le
  have hcs31 : d.chunk < 2 ^ 31 := by have := hd.cs_le; omega
  have hnpn := npn_pos hd
  have hlc : lc d (k) = k := lc_noinit hN _
  have hlo : lo d (k) = 0 := lo_noinit hN _
  -- `pid_c = pid_bc // 1`
  have hpbc : (IntV.cast (tl.program_id ((launch d).ctx i) 1) : I64).toInt = (k : Int) := by
    rw [pid1]; exact cast_val (IntV.I32.toInt_ofNat hk31)
  have hone64 : (IntV.ofNat 1 : I64).toInt = 1 := by simp
  refine safe_idiv1 (by rw [hpbc]; positivity) (by rw [hone64]; norm_num) (fun r1 h1 => ?_)
  have hpc : r1.item.toInt = (k : Int) := by rw [h1, hpbc, hone64]; simp
  -- `num_pid_n = (hdim + 63) // 64`
  have hP31 := P_small hd
  have hnum : (IntV.ofNat d.headdim + (IntV.ofNat (BN - 1) : I32)).toInt = ((d.headdim + (BN - 1) : Nat) : Int) :=
    IntV.add_nat (IntV.I32.toInt_ofNat (by omega)) (IntV.I32.toInt_ofNat (by norm_num [BN]))
      (by simp only [BN]; omega)
  have hcsv : (IntV.ofNat d.chunk : I32).toInt = (d.chunk : Int) := IntV.I32.toInt_ofNat hcs31
  have hbn : (IntV.ofNat BN : I32).toInt = (BN : Int) := IntV.I32.toInt_ofNat (by norm_num [BN])
  refine safe_idiv1 (by rw [hnum]; positivity) (by rw [hbn]; norm_num [BN]) (fun r2 h2 => ?_)
  have hnp : r2.item.toInt = (npn d : Int) := by
    rw [h2, hnum, hbn]; unfold npn; simp only [BN]; omega
  -- `pid_m`, `pid_n`
  have hp0 : (tl.program_id ((launch d).ctx i) 0).toInt = ((i % gx d : Nat) : Int) := by
    rw [pid0_eq]; exact IntV.I32.toInt_ofNat (by have := hd.grid_lt; have := Nat.mod_le i (gx d); omega)
  refine safe_idiv1 (by rw [hp0]; positivity) (by rw [hnp]; exact_mod_cast hnpn) (fun r3 h3 => ?_)
  have hpmv : r3.item.toInt = (pm : Int) := by rw [h3, hp0, hnp, ← hpmd]; unfold pmOf; exact (Int.natCast_ediv _ _).symm
  refine safe_irem1 (by rw [hp0]; positivity) (by rw [hnp]; exact_mod_cast hnpn) (fun r4 h4 => ?_)
  have hpnv : r4.item.toInt = (pn : Int) := by rw [h4, hp0, hnp, ← hpnd]; unfold pnOf; exact (Int.natCast_emod _ _).symm
  -- the group of the head, twice
  have hph : (tl.program_id ((launch d).ctx i) 2).toInt = (h : Int) := by
    rw [pid2]; exact IntV.I32.toInt_ofNat hh31
  have hrat : ratio d < 2 ^ 31 := by
    have := hd.grid_z; unfold ratio; have := Nat.div_le_self d.nheads d.ngroups; omega
  have hratv : (IntV.ofNat (ratio d) : I32).toInt = (ratio d : Int) := IntV.I32.toInt_ofNat hrat
  have hratp := ratio_pos hd
  refine safe_idiv1 (by rw [hph]; positivity) (by rw [hratv]; exact_mod_cast hratp) (fun r5 h5 => ?_)
  have hg5 : r5.item.toInt = (grp d (h) : Int) := by
    rw [h5, hph, hratv]; exact (Int.natCast_ediv _ _).symm
  refine safe_idiv1 (by rw [hph]; positivity) (by rw [hratv]; exact_mod_cast hratp) (fun r6 h6 => ?_)
  have hg6 : r6.item.toInt = (grp d (h) : Int) := by
    rw [h6, hph, hratv]; exact (Int.natCast_ediv _ _).symm
  -- `pid_b = pid_bc - pid_c · 1 = 0`
  have hone64n : (IntV.ofNat 1 : I64).toInt = ((1 : Nat) : Int) := IntV.toInt_ofNat (by norm_num)
  have hpb : (IntV.cast (tl.program_id ((launch d).ctx i) 1) - r1.item * (IntV.ofNat 1 : I64)).toInt
      = 0 := by
    have h := mul64 hpc hone64n (by omega : k * 1 < 2 ^ 62)
    have := IntV.toInt_sub hpbc h (by simp only [IntV.SFits]; push_cast; constructor <;> omega)
    rw [this]; push_cast; ring
  -- `seq_idx_prev`
  have hT31 : d.seqlen < 2 ^ 31 := by have := hd.T_ctx; omega
  have hkcs : k * d.chunk < d.seqlen := noinit_start_lt hd hN hk
  have hsip : d.seq_idx.ptr 0 + ((IntV.cast (tl.program_id ((launch d).ctx i) 1) - r1.item * IntV.ofNat 1) *
      (IntV.ofNat d.seqlen : I32).cast + r1.item * (IntV.ofNat d.chunk : I32).cast *
        (IntV.ofNat 1 : I64)) = d.seq_idx.ptr ((k * d.chunk * 1 : Nat) : Int) :=
    ptr_c1 d.seq_idx hpb hpc hT31 hcs31 (by omega)
  have hneg : (-(IntV.ofInt 1 : I32)).toInt = -1 := by decide
  refine safe_load_scalar d.seq_idx (idx := k * d.chunk - 1) ?_ ?_ hvseq
    (fun _ => elem_R (E := seq_idxElems d) ⟨k * d.chunk - 1, by omega, rfl⟩ hd.out_seq_idx_disj)
    (fun v hv1 hv2 => ?_)
  · intro hmk
    rw [IntV.le_eq, cast_val (IntV.toInt_ofInt_one (w := 32) (by norm_num)), hpc, decide_eq_true_eq] at hmk
    have hk1 : 1 ≤ k * d.chunk := by
      have : 1 ≤ k := by exact_mod_cast hmk
      exact Nat.mul_pos this hcs
    show (_ : Ptr .i32).offset _ = _
    rw [hsip, Buf.ptr_offset, hneg]
    congr 1
    push_cast [Nat.cast_sub hk1]; ring
  · intro hmk
    have := (seq_len hd)
    omega
  have hprev : v.item = (IntV.ofNat (prevReq d (k)) : I32) := by
    by_cases hle : IntV.le (IntV.cast (IntV.ofInt 1 : I32) : I64) r1.item = true
    · have h1 := hv1 hle
      have hle' := hle
      rw [IntV.le_eq, cast_val (IntV.toInt_ofInt_one (w := 32) (by norm_num)), hpc, decide_eq_true_eq] at hle'
      have hk1 : 1 ≤ k := by exact_mod_cast hle'
      have hk2 : 1 ≤ k * d.chunk := Nat.mul_pos hk1 hcs
      have := hmeta.1 (k * d.chunk - 1) (by omega)
      rw [h1] at this
      rw [Option.some.inj this]
      unfold prevReq; rw [ite_eq_left hk1]
    · have h2 := hv2 (by simpa using hle)
      have hk0 : k = 0 := by
        rw [IntV.le_eq, cast_val (IntV.toInt_ofInt_one (w := 32) (by norm_num)), hpc] at hle
        simp at hle; omega
      rw [h2]; unfold prevReq; rw [hk0]; rfl
  -- the rows of the tile
  have hco0 : (IntV.ofInt 0 : I32).toInt = 0 := IntV.toInt_ofInt_zero
  have hpmB : BM * pm < d.chunk := by unfold nmt at hpm; simp only [BM] at *; omega
  have hbm : (r3.item * (IntV.ofNat BM : I32) + IntV.ofInt 0).toInt = ((pm * BM + 0 : Nat) : Int) := by
    have h1 : (r3.item * (IntV.ofNat BM : I32)).toInt = ((pm * BM : Nat) : Int) :=
      IntV.mul_nat hpmv (IntV.I32.toInt_ofNat (by norm_num [BM])) (by simp only [BM] at *; omega)
    exact IntV.add_nat h1 (by simpa using hco0) (by simp only [BM] at *; omega)
  have hom : ∀ ii : Fin BM, ((bc (r3.item * (IntV.ofNat BM : I32) + IntV.ofInt 0) +
      tl.arange 0 BM : Tensor [BM] I32).get1 ii).toInt = (rowOf d k pm ii : Int) := fun ii => by
    have := IntV.I32.toInt_sadd_arange (n := BM) hbm (by simp only [BM] at *; omega) ii
    refine this.trans ?_; unfold rowOf; rw [hlo]; push_cast; ring
  -- the pointers and the `dA_cumsum` of the tile's rows
  have hHnc : d.nheads * (d.nc * d.chunk) < 2 ^ 31 := hd.dt_i32
  have hnccs : d.nc * d.chunk < 2 ^ 31 := by
    have : d.nc * d.chunk ≤ d.nheads * (d.nc * d.chunk) := Nat.le_mul_of_pos_left _ hd.nheads_pos
    omega
  have hphv : (tl.program_id ((launch d).ctx i) 2).toInt = (h : Int) := by
    rw [pid2]; exact IntV.I32.toInt_ofNat hh31
  have hh_nc : h * (d.nc * d.chunk) < 2 ^ 31 := by
    have : h * (d.nc * d.chunk) ≤ d.nheads * (d.nc * d.chunk) := Nat.mul_le_mul_right _ hh.le
    omega
  have hdAp : d.dA.ptr 0 + ((IntV.cast (tl.program_id ((launch d).ctx i) 1) - r1.item * IntV.ofNat 1) *
      (IntV.ofNat (d.nheads * (d.nc * d.chunk)) : I32).cast + r1.item * (IntV.ofNat d.chunk : I32).cast +
        IntV.cast (tl.program_id ((launch d).ctx i) 2 * (IntV.ofNat (d.nc * d.chunk) : I32))) =
      d.dA.ptr (dtIdx d h k 0 : Int) := by
    have := ptr_a d.dA hpb hpc hphv hHnc hcs31 hnccs hh_nc (by have := noinit_start_lt hd hN hk; omega)
    rw [this]; congr 1; unfold dtIdx; push_cast; ring
  have hrowlt : ∀ l : Fin BM, rowOf d k pm l < 2 ^ 31 := fun l => by
    have := rowOf_lt hd hk hpm l.isLt; have := hd.cs_le; omega
  refine safe_load_vec d.dA (g := fun l : Fin BM => dtIdx d h k 0 + rowOf d k pm l)
    (en := fun l : Fin BM => decide (rowOf d k pm l < d.chunk)) ?_ ?_ ?_ hvdA
    (fun l hl => elem_R (E := dAElems d) ⟨h, k, rowOf d k pm l, hh,
      by have := lc_lt hd hk; rwa [hlc] at this, by simpa using hl,
      by unfold dAIdx dtIdx; ring⟩ hd.out_dA_disj) (fun dAm hd1 hd2 => ?_)
  · intro l
    rw [Tensor.get1_lt, Tensor.get1_full, IntV.lt_eq, hom l, hcsv]
    simp
  · intro l hl
    exact ptr_vec_lane d.dA hdAp hom hrowlt l
  · intro l hl
    have hl' : rowOf d k pm l < d.chunk := by simpa using hl
    have := dtIdx_lt hd hk hh (u := rowOf d k pm l) hl'
    rw [hlc] at this
    have e : dtIdx d h k 0 + rowOf d k pm l = dtIdx d h k (rowOf d k pm l) := by unfold dtIdx; ring
    show dtIdx d h k 0 + rowOf d k pm l < d.dA.len
    rw [e]; exact lt_of_lt_of_le this (dA_len hd)
  have hdAm : ∀ ii : Fin BM, RowOk d k pm ii → ∃ v : F32,
      init.read .f32 (d.dA.ptr (dtIdx d h (lc d k) (rowOf d k pm ii) : Int)).addr = some v ∧
        dAm.get1 ii = v := by
    intro ii hri
    have hl : rowOf d k pm ii < d.chunk := by have := lend_le hd hk; unfold RowOk at hri; omega
    have e : dtIdx d h k 0 + rowOf d k pm ii = dtIdx d h k (rowOf d k pm ii) := by unfold dtIdx; ring
    refine ⟨dAm.get1 ii, ?_, rfl⟩
    have := hd1 ii (by simpa using hl)
    rw [hlc, ← e]; exact this
  -- `chunk_size_limit` and `seq_idx_m`
  have hlimv : ((tl.iminimum (Tensor.scalar (IntV.ofNat d.chunk : I32).cast)
      (Tensor.scalar ((IntV.ofNat d.seqlen : I32).cast - r1.item * (IntV.ofNat d.chunk : I32).cast))).item
      ).toInt = (lend d k : Int) := by
    have h1 : (r1.item * (IntV.ofNat d.chunk : I32).cast).toInt = ((k * d.chunk : Nat) : Int) :=
      mul64 hpc (cast_ofNat hcs31) (by have := hd.T_ctx; omega)
    have h2 : ((IntV.ofNat d.seqlen : I32).cast - r1.item * (IntV.ofNat d.chunk : I32).cast).toInt =
        ((d.seqlen - k * d.chunk : Nat) : Int) :=
      IntV.sub_nat (cast_ofNat hT31) h1 (by omega) (by omega)
    have e : ∀ a b : I64, (tl.iminimum (Tensor.scalar a) (Tensor.scalar b)).item = IntV.min a b :=
      fun _ _ => rfl
    rw [e, IntV.toInt_min, cast_ofNat hcs31, h2, lend_noinit hN]
    push_cast; rfl
  refine safe_load_vec d.seq_idx (g := fun l : Fin BM => k * d.chunk * 1 + rowOf d k pm l)
    (en := fun l : Fin BM => decide (rowOf d k pm l < lend d k)) ?_ ?_ ?_ hvseq
    (fun l hl => elem_R (E := seq_idxElems d) ⟨k * d.chunk * 1 + rowOf d k pm l, by
      have hl' : rowOf d k pm l < lend d k := by simpa using hl
      have := lend_le hd hk
      rw [hlc] at this
      omega, rfl⟩ hd.out_seq_idx_disj) (fun sm hs1 hs2 => ?_)
  · intro l
    rw [Tensor.get1_lt, Tensor.get1_full, IntV.lt_eq, Tensor.get1_castInt, hlimv, cast_val (hom l)]
    simp
  · intro l hl
    exact ptr_vec_lane d.seq_idx hsip hom hrowlt l
  · intro l hl
    have hl' : rowOf d k pm l < lend d k := by simpa using hl
    have := lend_le hd hk
    rw [hlc] at this
    have := (seq_len hd)
    show k * d.chunk * 1 + rowOf d k pm l < d.seq_idx.len
    omega
  have hsm : ∀ ii : Fin BM, RowOk d k pm ii →
      sm.get1 ii = (IntV.ofNat (reqOf d (tokOf d k pm ii)) : I32) := by
    intro ii hri
    have h1 := hs1 ii (decide_eq_true hri)
    have := lend_le hd hk
    rw [hlc] at this
    have hT := (tok_of_row hd hk ⟨by unfold rowOf; omega, hri⟩).1
    have h2 := hmeta.1 (tokOf d k pm ii) hT
    have e : k * d.chunk * 1 + rowOf d k pm ii = tokOf d k pm ii := by unfold tokOf; rw [hlc]; ring
    rw [e] at h1
    rw [h1] at h2
    exact Option.some.inj h2
  refine safe_math (fun i => dev.expTotal _) (fun ex hex => ?_)
  -- sizes used by the pointer evaluations
  have hpnB : BN * pn < d.headdim + 64 := by unfold npn at hpn; simp only [BN] at *; omega
  have hnc1 := nc_pos hd
  have hTcT : d.seqlen * d.cT < 2 ^ 31 := hd.c_arg
  have hT1 := T_pos hd
  have hcT31 : d.cT < 2 ^ 31 := by
    have : d.cT ≤ d.seqlen * d.cT := Nat.le_mul_of_pos_left _ hT1
    omega
  have hgN : grp d h * d.dstate < 2 ^ 31 := by
    have h1 : (grp d h) * d.dstate ≤ d.ngroups * d.dstate := Nat.mul_le_mul_right _ (grp_lt hd hh).le
    have := hd.cT_ge; omega
  have hN31 : d.dstate < 2 ^ 31 := by have := hd.N_le; have := hd.bsd_le; omega
  have hkcs' : k * d.chunk ≤ d.seqlen := hkcs.le
  have hkcsT : k * d.chunk * d.cT < 2 ^ 31 := by
    have : k * d.chunk * d.cT ≤ d.seqlen * d.cT := Nat.mul_le_mul_right _ hkcs'
    omega
  have hPN31 : PN d < 2 ^ 31 := by
    unfold PN
    have h1 : d.headdim * d.dstate ≤ d.nc * (d.nheads * (d.headdim * d.dstate)) := by
      calc d.headdim * d.dstate = 1 * (d.headdim * d.dstate) := (Nat.one_mul _).symm
        _ ≤ (d.nc * d.nheads) * (d.headdim * d.dstate) := Nat.mul_le_mul_right _ (Nat.mul_pos hnc1 hd.nheads_pos)
        _ = _ := by ring
    have := (st_i32_PN hd); unfold PN at this; omega
  have hHPN : d.nheads * PN d < 2 ^ 31 := by
    have : d.nheads * PN d ≤ d.nc * (d.nheads * PN d) := Nat.le_mul_of_pos_left _ hnc1
    have := (st_i32_PN hd); omega
  have hkHPN : k * (d.nheads * PN d) < 2 ^ 31 := by
    have h1 : k * (d.nheads * PN d) ≤ d.nc * (d.nheads * PN d) := Nat.mul_le_mul_right _ (by
      have := lc_lt hd hk; rw [hlc] at this; omega)
    have := (st_i32_PN hd); omega
  have hhPN : h * PN d < 2 ^ 31 := by
    have h1 : h * PN d ≤ d.nheads * PN d := Nat.mul_le_mul_right _ hh.le
    omega
  -- names for the tile's row and column index vectors
  generalize (bc (r3.item * (IntV.ofNat BM : I32) + IntV.ofInt 0) + tl.arange 0 BM : Tensor [BM] I32) = offs_m at hom ⊢
  have hon : ∀ jj : Fin BN, (((bc (r4.item * (IntV.ofNat BN : I32)) : Tensor [BN] I32) + tl.arange 0 BN :
      Tensor [BN] I32).get1 jj).toInt = (colOf pn jj : Int) := by
    have hbn' : (r4.item * (IntV.ofNat BN : I32)).toInt = ((pn * BN : Nat) : Int) :=
      IntV.mul_nat hpnv (IntV.I32.toInt_ofNat (by norm_num [BN])) (by simp only [BN] at *; omega)
    intro jj
    have := IntV.I32.toInt_sadd_arange (n := BN) hbn' (by simp only [BN] at *; omega) jj
    refine this.trans ?_; unfold colOf; push_cast; ring
  generalize ((bc (r4.item * (IntV.ofNat BN : I32)) : Tensor [BN] I32) + tl.arange 0 BN : Tensor [BN] I32) = offs_n at hon ⊢
  -- phase A: the state term `acc₀` (lines 330-361)
  have homw : ∀ ii : Fin BM, ((widenN offs_m).get1 ii).toInt = (rowOf d k pm ii : Int) :=
    fun ii => (widenN_toInt offs_m ii).trans (hom ii)
  have hlend := lend_le hd hk
  have hg := grp_lt hd hh
  have hcT : (IntV.ofNat d.cT : I32).toInt = (d.cT : Int) := IntV.I32.toInt_ofNat hcT31
  have hone : (IntV.ofNat 1 : I32).toInt = ((1 : Nat) : Int) := IntV.I32.toInt_ofNat (by norm_num)
  have hNv : (IntV.ofNat d.dstate : I32).toInt = (d.dstate : Int) := IntV.I32.toInt_ofNat hN31
  have hkd' : ∀ n : Fin 32, ((tl.arange 0 32 : Tensor [32] I32).get1 n).toInt = (n.val : Int) :=
    fun n => IntV.I32.toInt_tl_arange (n := 32) (by have := hd.bsd_le; omega) n
  have hCfit : (lend d k - 1) * d.cT + (d.dstate - 1) * 1 < 2 ^ (32 - 1) := by
    have h1 : (lend d k - 1) * d.cT ≤ (2 * d.chunk + 64) * d.cT :=
      Nat.mul_le_mul_right _ (by omega)
    have := hd.c_off; have := hd.N_le; omega
  have hClen : lend d k = 0 ∨ d.dstate = 0 ∨
      lc d k * d.chunk * d.cT + grp d h * d.dstate + (lend d k - 1) * d.cT + (d.dstate - 1) * 1 < d.C.len := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · exact Or.inl h0
    refine Or.inr (Or.inr ?_)
    have e1 : (lc d k * d.chunk + (lend d k - 1)) * d.cT ≤ (d.seqlen - 1) * d.cT :=
      Nat.mul_le_mul_right _ (by omega)
    have e1' : (lc d k * d.chunk + (lend d k - 1)) * d.cT =
        lc d k * d.chunk * d.cT + (lend d k - 1) * d.cT := Nat.add_mul _ _ _
    have e2 : (grp d h + 1) * d.dstate ≤ d.ngroups * d.dstate := grp_mul_le hd hh d.dstate
    have e2' : (grp d h + 1) * d.dstate = grp d h * d.dstate + d.dstate := by rw [Nat.add_mul, Nat.one_mul]
    have := (C_len hd)
    have := hd.dstate_pos
    omega
  -- the `[BSD, BN]` tile of the state
  have hdsv : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := by decide
  have hP31' : d.headdim < 2 ^ 31 := P_lt31 hd
  have hPv : (IntV.ofNat d.headdim : I32).toInt = (d.headdim : Int) := IntV.I32.toInt_ofNat hP31'
  have hSfit0 : (d.dstate - 1) * 1 < 2 ^ (32 - 1) := by omega
  have hSfit1 : (d.headdim - 1) * d.dstate < 2 ^ (32 - 1) := by
    have : (d.headdim - 1) * d.dstate ≤ d.headdim * d.dstate := Nat.mul_le_mul_right _ (by omega)
    have hPN31' : d.headdim * d.dstate < 2 ^ 31 := by unfold PN at hPN31; exact hPN31
    omega
  have hSfit : (d.dstate - 1) * 1 + (d.headdim - 1) * d.dstate < 2 ^ (32 - 1) := by
    have : (d.headdim - 1) * d.dstate + d.dstate ≤ d.headdim * d.dstate := by
      have := hd.headdim_pos
      exact le_of_eq (by rw [← Nat.succ_mul]; congr 1; omega)
    have hPN31' : d.headdim * d.dstate < 2 ^ 31 := by unfold PN at hPN31; exact hPN31
    have := hd.dstate_pos
    omega
  have hSlen : d.dstate = 0 ∨ d.headdim = 0 ∨ stBase d false (lc d k) 0 h + (d.dstate - 1) * 1 +
      (d.headdim - 1) * d.dstate < (stBuf d false).len :=
    Or.inr (Or.inr (st_len hd hh (fun _ => lc_lt hd hk) (fun h' => absurd h' (by simp))))
  have hu : ∀ ii : Fin BM, RowOk d k pm ii → (d.hasInit && fromInit d (tokOf d k pm ii)) = false := by
    intro ii _; simp [hN]
  refine safe_convert (fun _ => exists_conv_f32_bf16 _ _) (fun z hz => ?_)
  have hz0 : ∀ i j, z.get2 i j = FloatV.ofPat 0 := fun i j =>
    convRel_zf32 (by have := hz (i, j, ()); simp only [tl.full] at this; exact this)
  refine safe_load_tileAt d.C (e := lc d k * d.chunk * d.cT + grp d h * d.dstate) (s0 := d.cT) (s1 := 1)
    (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun n : Fin 32 => n.val) (M := lend d k)
    (N := d.dstate) ?_ ?_ ?_ hvC ?_ fun vC hv1 hv2 => ?_
  · refine Tile2.ptr_lane_on (d := .bf16) d.C ?_ (ρ := fun i : Fin BM => rowOf d k pm i)
      (κ := fun n : Fin 32 => n.val) hom hkd' hcT hone hCfit
    rw [hlc]
    exact (ptr_b d.C hpb hpc hg6 hTcT hcs31 hcT31 hN31 hgN (by omega) hkcsT)
  · exact maskAt_gen homw hkd' hlimv hNv
  · exact hClen
  · exact tile_C_R hd hlend.2 hg le_rfl _ _
  refine safe_load_tileAt (stBuf d false) (e := stBase d false (lc d k) 0 h) (s0 := 1) (s1 := d.dstate)
    (ρ := fun n : Fin 32 => n.val) (κ := fun jj : Fin BN => colOf pn jj) (M := d.dstate)
    (N := d.headdim) ?_ ?_ ?_ (stBuf_valid hvst hvin false (fun h' => absurd h' (by simp))) ?_
    fun vS hS1 hS2 => ?_
  · refine Tile2.ptr_lane_sum_swap_of_on (stBuf d false) ?_
      (fun i j hi => Tile2.colMul_toInt_on hkd' hdsv hSfit0 i j hi)
      (fun i j hj => Tile2.rowMul_toInt_on hon hNv hSfit1 i j hj) hSfit
    simp only [stBuf, stBase, Bool.false_eq_true, ite_false]
    rw [hlc]
    exact ptr_s d.states hpb hpc hphv (by have := hd.st_i32; have := st_i32_PN hd; omega) hHPN hPN31 hhPN hkHPN
  · exact maskAt_gen hkd' hon hNv hPv
  · exact hSlen
  · exact tile_st_R hd false (fun h' => absurd h' (by simp))
      (fun _ => lc_lt hd hk) (fun h' => absurd h' (by simp)) hh _ _
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun b1 hb1 => ?_)
  refine safe_dot (dev.dotTotal _ _ _) (fun rr hrr => ?_)
  refine safe_mul (fun acc hacc => ?_)
  have hA : APost d init k pm pn h acc := by
    intro hV ii jj hri hcj
    have hrow : lo d k ≤ rowOf d k pm ii ∧ rowOf d k pm ii < lend d k := ⟨by unfold rowOf; omega, hri⟩
    obtain ⟨ht, hchk, -, -⟩ := tok_of_row hd hk hrow
    have ht' : tokOf d k pm ii < d.seqlen := ht
    have hchk' : chk d (tokOf d k pm ii) = lc d k := hchk
    have hrow' : rowOf d k pm ii < lend d k := hri
    refine accA_fact (P := E.P) dev.dotAcc hd hV ht' hh hcj (hbs := hb) ?hsc hrr ?_ ?_ (hacc (ii, jj, ()))
    · -- the scale of the state term
      have hT' : tokOf d k pm ii < d.seqlen := ht
      have hmod' : tokOf d k pm ii % d.chunk = rowOf d k pm ii := by
        have := (tok_of_row hd hk hrow).2.2.1; exact this
      have hchk'' : chk d (tokOf d k pm ii) = k := by rw [hchk', hlc]
      obtain ⟨a, hra, hav⟩ := hdAm ii hri
      have hcond : (sm.eq (bc v.item)).get1 ii =
          decide (reqOf d (tokOf d k pm ii) = prevReq d k) := by
        show IntV.eq (sm.get1 ii) v.item = _
        rw [IntV.eq_eq, hsm ii hri, hprev, IntV.I32.toInt_ofNat (reqOf_lt hd _),
          IntV.I32.toInt_ofNat (by unfold prevReq; split_ifs; exact reqOf_lt hd _; norm_num)]
        simp
      refine scale_noinit (P := E.P) dev.expAcc hd hV hN hT' hh (p := 0) hd.headdim_pos
        (a := a) (e0 := ex.get1 ii) ?_ ?_ ?_
      · rw [hchk'', hmod']; rw [hlc] at hra; exact hra
      · have := hex (ii, ()); rw [← hav]; exact this
      · show (if (sm.eq (bc v.item)).get (ii, ()) = true then ex.get (ii, ()) else
          (bc zf32 : Tensor [BM] F32).get (ii, ())) = _
        have hc2 : (sm.eq (bc v.item)).get (ii, ()) = decide (reqOf d (tokOf d k pm ii) = prevReq d k) :=
          hcond
        rw [hc2]
        have hf := fromInit_noinit hd hT'
        rw [hchk''] at hf
        by_cases hq : reqOf d (tokOf d k pm ii) = prevReq d k
        · have : ¬ fromInit d (tokOf d k pm ii) = true := fun h' => (hf.mp h') hq.symm
          simp [hq, this]
          rfl
        · have : fromInit d (tokOf d k pm ii) = true := hf.mpr (fun h' => hq h'.symm)
          simp [hq, this]
          rfl
    · intro n
      have e : cIdx d (tokOf d k pm ii) (grp d h) n =
          lc d k * d.chunk * d.cT + grp d h * d.dstate + rowOf d k pm ii * d.cT + n * 1 := by
        unfold cIdx tokOf; ring
      refine ⟨fun hn => ?_, fun hn => ?_⟩
      · rw [e]; exact hv1 ii n hrow' hn
      · exact (hv2 ii n (by omega) z rfl).trans (hz0 ii n)
    · intro n
      refine ⟨vS.get2 n jj, ?_, fun hn => ?_, fun hn => ?_⟩
      · exact hb1 (n, jj, ())
      · have e : stSrc d (tokOf d k pm ii) h (colOf pn jj) n =
            (stBuf d false).ptr ((stBase d false (lc d k) 0 h + n * 1 + colOf pn jj * d.dstate : Nat) : Int) := by
          unfold stSrc
          rw [hu ii hri, hchk']
          simp only [stBase, Bool.false_eq_true, ite_false]; congr 2; ring
        rw [e]; exact hS1 n jj hn hcj
      · exact hS2 n jj (by omega) (bc zf32) rfl
  -- phase B: the loop over the chunk's tokens (line 397)
  have hlo0n : (IntV.ofInt 0 : I32).toInt = 0 := IntV.toInt_ofInt_zero
  have hcoK : (IntV.ofInt 0 : I32).toInt = (lo d k : Int) := by rw [hlo]; exact hlo0n
  have hone' : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := by decide
  have hcsw : ((IntV.cast (IntV.ofNat d.chunk : I32) : IntV true 64)).toInt = (d.chunk : Int) := by
    rw [IntV.toInt_cast _ (by norm_num)]; exact IntV.I32.toInt_ofNat hcs31
  have hok : ∀ l : Fin BK, ((tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32).get1 l).toInt =
      ((lo d k + l : Nat) : Int) := fun l => by
    have h1 := IntV.I32.toInt_tl_arange (n := BK) (by norm_num [BK]) l
    have h2 := l.isLt
    show ((tl.arange 0 BK).get1 l + (IntV.ofInt 0 : I32)).toInt = _
    rw [show lo d k + (l : Nat) = (l : Nat) + lo d k by ring]
    exact IntV.add_nat h1 hcoK (by have h3 := l.isLt; rw [hlo]; simp only [BK] at h3 ⊢; omega)
  refine loop_none S ?C ?hhi ?hst0 (hkont := fun t hB => ?_)
  rotate_right
  have hlend := lend_le hd hk
  have hcsp := cs_pos hd
  have hcs14 := hd.cs_le
  have hlo' := lo_lt hd hk
  have hP256 := P_small hd
  have hw : 32 ≤ 64 := by norm_num
  have hpow : 2 ^ 31 ≤ 2 ^ (64 - 1) := Nat.pow_le_pow_right (by norm_num) (by omega)
  have hpmB : BM * pm < d.chunk := by
    unfold nmt at hpm; simp only [BM] at *; omega
  have hpnB : BN * pn < d.headdim + 64 := by
    unfold npn at hpn; simp only [BN] at *; omega
  have hone : (IntV.ofNat 1 : I32).toInt = ((1 : Nat) : Int) := IntV.I32.toInt_ofNat (by norm_num)
  have hoo := hom
  have hnn := hon
  -- `D[h]`
  have hhD : h < d.D.len := lt_of_lt_of_le hh (D_len hd)
  have hDp : d.D.ptr 0 + (tl.program_id ((launch d).ctx i) 2) * (IntV.ofInt 1 : I32) = d.D.ptr (h : Int) := by
    have : ((tl.program_id ((launch d).ctx i) 2) * (IntV.ofInt 1 : I32)).toInt = ((h * 1 : Nat) : Int) :=
      IntV.mul_nat hphv (by decide) (show h * 1 < 2 ^ (32 - 1) by have := hd.grid_z; omega)
    show (d.D.ptr 0).offset _ = _
    rw [Buf.ptr_offset, this]; congr 1; push_cast; ring
  obtain ⟨D0, hD0⟩ := d.D.read_some hvD hhD
  refine safe_load1 (p := d.D.ptr 0 + (tl.program_id ((launch d).ctx i) 2) * (IntV.ofInt 1 : I32)) (v0 := D0)
    (by rw [hDp]; exact hD0)
    (by rw [hDp]; exact ((d.D.span_sub_elems (S := DElems d) (j := h) ⟨h, hh, rfl⟩).trans
      (elems_R (b := d.D) (S := DElems d) (E := DElems d) (subset_refl _) hd.out_D_disj))) ?_
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun Dc hDc => ?_)
  -- the residual `x` tile
  refine safe_convert (fun _ => exists_conv_f32_bf16 _ _) (fun z hz => ?_)
  have hz0 : ∀ i j, z.get2 i j = FloatV.ofPat 0 := fun i j =>
    convRel_zf32 (by have := hz (i, j, ()); simp only [tl.full] at this; exact this)
  have hxTv : (IntV.ofNat d.xT : I32).toInt = (d.xT : Int) := by
    refine IntV.I32.toInt_ofNat ?_
    have := hd.x_off; have : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
    omega
  have hPv : (IntV.ofNat d.headdim : I32).toInt = (d.headdim : Int) := IntV.I32.toInt_ofNat (by omega)
  have hxfit : (lend d k - 1) * d.xT + (d.headdim - 1) * 1 < 2 ^ (32 - 1) := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · rw [h0]; simp only [Nat.zero_sub, Nat.zero_mul]; omega
    have h1 : lend d k * d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.mul_le_mul_right _ (by omega)
    have e : (lend d k - 1) * d.xT + d.xT = lend d k * d.xT := by
      rw [← Nat.succ_mul]; congr 1; omega
    have := hd.x_off; have := hd.xT_ge
    have h3 : d.headdim ≤ d.nheads * d.headdim := Nat.le_mul_of_pos_left _ hd.nheads_pos
    have := hd.headdim_pos
    omega
  have hxlen : lend d k = 0 ∨ d.headdim = 0 ∨
      xIdx d (lc d k * d.chunk) h 0 + (lend d k - 1) * d.xT + (d.headdim - 1) * 1 < d.x.len := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · exact Or.inl h0
    · exact Or.inr (Or.inr (x_tile_len hd hk hh h0))
  refine safe_load_tileAt d.x (e := xIdx d (lc d k * d.chunk) h 0) (s0 := d.xT) (s1 := 1)
    (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
    (M := lend d k) (N := d.headdim) ?_ ?_ ?_ hvx ?_ fun xr0 hx1 hx2 => ?_
  · refine Tile2.ptr_lane_on (d := .bf16) d.x ?_ (rows := offs_m) (cols := offs_n)
      (a0 := (IntV.ofNat d.xT : I32)) (a1 := (IntV.ofNat 1 : I32))
      (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
      (M := lend d k) (N := d.headdim) hom hon hxTv hone hxfit
    have hxT31 : d.seqlen * d.xT < 2 ^ 31 := hd.x_arg
    have hxT : d.xT < 2 ^ 31 := by
      have : d.xT ≤ d.seqlen * d.xT := Nat.le_mul_of_pos_left _ (T_pos hd)
      omega
    have hhP : h * d.headdim < 2 ^ 31 := by
      have := hd.xT_ge; have : h * d.headdim ≤ d.nheads * d.headdim := Nat.mul_le_mul_right _ hh.le
      have := hd.x_off
      have : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
      omega
    have hkx : k * d.chunk * d.xT < 2 ^ 31 := by
      have : k * d.chunk * d.xT ≤ d.seqlen * d.xT := Nat.mul_le_mul_right _ hkcs.le
      omega
    rw [ptr_b d.x hpb hpc hphv hxT31 hcs31 hxT (P_lt31 hd) hhP (by omega) hkx]
    congr 1; unfold xIdx; rw [hlc]; push_cast; ring
  · exact maskAt_gen (fun ii => (widenN_toInt offs_m ii).trans (hom ii)) hon hlimv hPv
  · exact hxlen
  · exact tile_x_R hd hlend.2 hh le_rfl _ _
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun xr hxr => ?_)
  refine safe_mul (fun xDm hxDm => ?_)
  refine safe_addc (fun accF hma => ?_)
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun out16 ho => ?_)
  refine safe_last ?_
  have hHP31 : d.nheads * d.headdim < 2 ^ 31 := by
    have := hd.out_off
    have : d.nheads * d.headdim ≤ (2 * d.chunk + 64) * (d.nheads * d.headdim) := Nat.le_mul_of_pos_left _ (by omega)
    omega
  have hHPv : (IntV.ofNat (d.nheads * d.headdim) : I32).toInt = ((d.nheads * d.headdim : Nat) : Int) :=
    IntV.I32.toInt_ofNat hHP31
  have hPHP : d.headdim ≤ d.nheads * d.headdim := Nat.le_mul_of_pos_left _ hd.nheads_pos
  have hofit0 : (lend d k - 1) * (d.nheads * d.headdim) + (d.headdim - 1) * 1 < 2 ^ (32 - 1) := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · rw [h0]; simp only [Nat.zero_sub, Nat.zero_mul]; omega
    have h1 : lend d k * (d.nheads * d.headdim) ≤ (2 * d.chunk + 64) * (d.nheads * d.headdim) :=
      Nat.mul_le_mul_right _ (by omega)
    have e : (lend d k - 1) * (d.nheads * d.headdim) + d.nheads * d.headdim = lend d k * (d.nheads * d.headdim) := by
      rw [← Nat.succ_mul]; congr 1; omega
    have := hd.out_off; have := hd.headdim_pos
    omega
  have hofit1 : (lend d k - 1) * (d.nheads * d.headdim) < 2 ^ (32 - 1) := by omega
  have hofit2 : (d.headdim - 1) * 1 < 2 ^ (32 - 1) := by omega
  have houtlen : lend d k = 0 ∨ d.headdim = 0 ∨ lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim +
      (lend d k - 1) * (d.nheads * d.headdim) + (d.headdim - 1) * 1 < d.out.len := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · exact Or.inl h0
    refine Or.inr (Or.inr ?_)
    have e1 : (lc d k * d.chunk + (lend d k - 1)) * (d.nheads * d.headdim) ≤ (d.seqlen - 1) * (d.nheads * d.headdim) := 
      Nat.mul_le_mul_right _ (by omega)
    have e1' : (lc d k * d.chunk + (lend d k - 1)) * (d.nheads * d.headdim) =
        lc d k * d.chunk * (d.nheads * d.headdim) + (lend d k - 1) * (d.nheads * d.headdim) := Nat.add_mul _ _ _
    have e2 : (h + 1) * d.headdim ≤ d.nheads * d.headdim := Nat.mul_le_mul_right _ hh
    have e2' : (h + 1) * d.headdim = h * d.headdim + d.headdim := by rw [Nat.add_mul, Nat.one_mul]
    have e3 : (d.seqlen - 1) * (d.nheads * d.headdim) + d.nheads * d.headdim = d.seqlen * (d.nheads * d.headdim) := by
      rw [← Nat.succ_mul]; congr 1; have := T_pos hd; omega
    have := (out_len hd); have := hd.headdim_pos
    omega
  refine safe_store_tileAt d.out (e := lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim) (s0 := d.nheads * d.headdim)
    (s1 := 1) (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
    (M := lend d k) (N := d.headdim) ?_ ?_ ?_ ?_ ?_ ?_ hvout (subset_refl _) fun m' hread hframe hpres => ?_
  · refine Tile2.ptr_lane_sum_of_on (d := .bf16) d.out ?_
      (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
      (M := lend d k) (N := d.headdim) (s0 := d.nheads * d.headdim) (s1 := 1)
      (fun i j hi => Tile2.mulCol_toInt_on hoo hHPv hofit1 i j hi)
      (fun i j hj => Tile2.rowMul_toInt_on hnn hone hofit2 i j hj) hofit0
    have hout31 : d.seqlen * (d.nheads * d.headdim) < 2 ^ 31 := hd.out_arg
    have hHP : d.nheads * d.headdim < 2 ^ 31 := by
      have : d.nheads * d.headdim ≤ d.seqlen * (d.nheads * d.headdim) := Nat.le_mul_of_pos_left _ (T_pos hd)
      omega
    have hhP : h * d.headdim < 2 ^ 31 := by
      have : h * d.headdim ≤ d.nheads * d.headdim := Nat.mul_le_mul_right _ hh.le
      omega
    have hko : k * d.chunk * (d.nheads * d.headdim) < 2 ^ 31 := by
      have : k * d.chunk * (d.nheads * d.headdim) ≤ d.seqlen * (d.nheads * d.headdim) :=
        Nat.mul_le_mul_right _ hkcs.le
      omega
    rw [ptr_b d.out hpb hpc hphv hout31 hcs31 hHP (P_lt31 hd) hhP (by omega) hko]
    congr 1; rw [hlc]
  · exact maskAt_gen (fun ii => (widenN_toInt offs_m ii).trans (hom ii)) hnn hlimv hPv
  · exact houtlen
  · exact Tile2.inj_rowMajor (by norm_num) (by omega)
  · intro i i' _ _ h'; exact Fin.ext (by unfold rowOf at h'; omega)
  · intro j j' _ _ h'; exact Fin.ext (by unfold colOf at h'; omega)
  refine safe_ret ?_
  intro ii jj hii hjj hri hcj
  have hrow : lo d k ≤ rowOf d k pm ii ∧ rowOf d k pm ii < lend d k :=
    ⟨by unfold rowOf; omega, hri⟩
  have ht' : tokOf d k pm ii < d.seqlen := (tok_of_row hd hk hrow).1
  have hidx : lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim + rowOf d k pm ii * (d.nheads * d.headdim) +
      colOf pn jj * 1 = outIdx d (tokOf d k pm ii) h (colOf pn jj) := by
    unfold outIdx tokOf; ring
  refine ⟨out16.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩, ?_, fun hV => ?_⟩
  · unfold rdB
    rw [← hidx]
    exact hread ⟨ii, hii⟩ ⟨jj, hjj⟩ hri hcj
  · have hx0 : init.read .bf16 (d.x.ptr (xIdx d (tokOf d k pm ii) h (colOf pn jj) : Int)).addr =
        some (xr0.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) := by
      have e : xIdx d (lc d k * d.chunk) h 0 + rowOf d k pm ii * d.xT + colOf pn jj * 1 =
          xIdx d (tokOf d k pm ii) h (colOf pn jj) := by unfold xIdx tokOf; ring
      rw [← e]; exact hx1 ⟨ii, hii⟩ ⟨jj, hjj⟩ hri hcj
    refine final_fact hd hV ht' hh hcj (acc := t.1.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) (D := Dc.item)
      (xr := xr.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) (r := accF.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩)
      (hB hV ⟨ii, hii⟩ ⟨jj, hjj⟩ hri hcj) hD0 (hDc ()) hx0 (hxr (⟨ii, hii⟩, ⟨jj, hjj⟩, ()))
      (m := xDm.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) (hxDm (⟨ii, hii⟩, ⟨jj, hjj⟩, ()))
      (hma (⟨ii, hii⟩, ⟨jj, hjj⟩, ())) (ho (⟨ii, hii⟩, ⟨jj, hjj⟩, ()))

  case C => exact ⟨by norm_num, hom, hon, hok, widenN_toInt, hcsw, hlimv, hdAm⟩
  case hhi =>
    have h1 : (r3.item + IntV.ofInt 1).toInt = ((pm + 1 : Nat) : Int) :=
      IntV.add_nat hpmv (by simpa using IntV.toInt_ofInt_one (w := 32) (by norm_num))
        (by simp only [BM] at *; omega)
    have h2 := IntV.mul_nat h1 (IntV.I32.toInt_ofNat (n := BM) (by norm_num [BM]))
      (show (pm + 1) * BM < 2 ^ (32 - 1) by simp only [BM] at *; omega)
    have hkm : (IntV.cast ((r3.item + IntV.ofInt 1) * (IntV.ofNat BM : I32)) : I64).toInt =
        ((BM * (pm + 1) : Nat) : Int) := by
      rw [cast_val h2]; push_cast; ring
    have e : ∀ a b : I64, (tl.iminimum (Tensor.scalar a) (Tensor.scalar b)).item = IntV.min a b :=
      fun _ _ => rfl
    rw [e, IntV.toInt_min, hkm, hlimv]; push_cast; rfl
  case hst0 =>
    have hcsv' : (IntV.ofNat d.chunk : I32).toInt = (d.chunk : Int) := hcsv
    have hxTv : (IntV.ofNat d.xT : I32).toInt = (d.xT : Int) := by
      refine IntV.I32.toInt_ofNat ?_
      have := hd.x_off; have : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
      omega
    have hok' : ∀ l : Fin BK, ((tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32).get1 l).toInt =
        ((lo d k + BK * 0 + l : Nat) : Int) := fun l => by simpa using hok l
    have hlt1 : ∀ l : Fin BK, (lo d k + l) * 1 < 2 ^ (32 - 1) := by
      intro l; have := l.isLt; have := hlo; simp only [BK] at *; omega
    have hm : ∀ l : Fin BK, (((tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32) *
        (bc (IntV.ofInt 1 : I32) : Tensor [BK] I32)).get (l, ())).toInt = (((lo d k + l) * 1 : Nat) : Int) := fun l => by
      have := Tensor.get1_muls (tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32) (IntV.ofInt 1 : I32) l
      rw [show ((tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32) *
          (bc (IntV.ofInt 1 : I32) : Tensor [BK] I32)).get (l, ()) =
        ((tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32).get1 l) * (IntV.ofInt 1 : I32) from rfl]
      exact IntV.mul_nat (hok l) hone' (hlt1 l)
    have hkc : k * d.chunk < 2 ^ 31 := by omega
    refine ⟨rfl, ?_, ?_, ?_, ?_, ?_⟩
    · intro ii l hrow
      refine Tile2.ptr_lane_on (d := .f32) d.cb ?_ (rows := offs_m)
        (cols := (tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32))
        (a0 := (IntV.ofNat d.chunk : I32)) (a1 := (IntV.ofNat 1 : I32))
        (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun l : Fin BK => lo d k + BK * 0 + l)
        (M := d.chunk) (N := lo d k + BK) hom hok' hcsv' hone
        (by have : (d.chunk - 1) * d.chunk ≤ 2 ^ 14 * 2 ^ 14 := Nat.mul_le_mul (by omega) hcs14
            simp only [BK] at *; omega) ii l hrow (by simp only [BK]; omega)
      have hcbA : d.nc * (d.ngroups * (d.chunk * d.chunk)) < 2 ^ 31 := hd.cb_i32
      have hGcs : d.ngroups * (d.chunk * d.chunk) < 2 ^ 31 := by
        have : d.ngroups * (d.chunk * d.chunk) ≤ d.nc * (d.ngroups * (d.chunk * d.chunk)) := Nat.le_mul_of_pos_left _ hnc1
        omega
      have hcs2 : d.chunk * d.chunk < 2 ^ 31 := by
        have : d.chunk * d.chunk ≤ d.ngroups * (d.chunk * d.chunk) := Nat.le_mul_of_pos_left _ hd.groups_pos
        omega
      have hgc : grp d h * (d.chunk * d.chunk) < 2 ^ 31 := by
        have : grp d h * (d.chunk * d.chunk) ≤ d.ngroups * (d.chunk * d.chunk) :=
          Nat.mul_le_mul_right _ (grp_lt hd hh).le
        omega
      have hkc' : k * (d.ngroups * (d.chunk * d.chunk)) < 2 ^ 31 := by
        have : k * (d.ngroups * (d.chunk * d.chunk)) ≤ d.nc * (d.ngroups * (d.chunk * d.chunk)) :=
          Nat.mul_le_mul_right _ (by have := lc_lt hd hk; rw [hlc] at this; omega)
        omega
      rw [ptr_a d.cb hpb hpc hg5 hcbA hGcs hcs2 hgc hkc']
      congr 1; unfold cbIdx; rw [hlc]; push_cast; ring
    · intro l jj hj
      refine Tile2.ptr_lane_on (d := .bf16) d.x ?_
        (rows := (tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32)) (cols := offs_n)
        (a0 := (IntV.ofNat d.xT : I32)) (a1 := (IntV.ofNat 1 : I32))
        (ρ := fun l : Fin BK => lo d k + BK * 0 + l) (κ := fun jj : Fin BN => colOf pn jj)
        (M := lo d k + BK) (N := d.headdim) hok' hon hxTv hone ?_ l jj (by simp only [BK]; omega) hj
      · have hxT31 : d.seqlen * d.xT < 2 ^ 31 := hd.x_arg
        have hxT : d.xT < 2 ^ 31 := by
          have : d.xT ≤ d.seqlen * d.xT := Nat.le_mul_of_pos_left _ hT1
          omega
        have hhP : h * d.headdim < 2 ^ 31 := by
          have := hd.xT_ge; have : h * d.headdim ≤ d.nheads * d.headdim := Nat.mul_le_mul_right _ hh.le
          have := hd.x_off
          have : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
          omega
        have hkx : k * d.chunk * d.xT < 2 ^ 31 := by
          have : k * d.chunk * d.xT ≤ d.seqlen * d.xT := Nat.mul_le_mul_right _ hkcs'
          omega
        rw [ptr_b d.x hpb hpc hphv hxT31 hcs31 hxT (P_lt31 hd) hhP (by omega) hkx]
        congr 1; unfold xIdx; rw [hlc]; push_cast; ring
      · have h1 : (lo d k + BK) * d.xT ≤ (2 * d.chunk + 64) * d.xT :=
          Nat.mul_le_mul_right _ (by simp only [BK]; omega)
        have e : (lo d k + BK - 1) * d.xT + d.xT = (lo d k + BK) * d.xT := by
          rw [← Nat.succ_mul]; congr 1
        have := hd.x_off
        have h3 : d.headdim ≤ d.nheads * d.headdim := Nat.le_mul_of_pos_left _ hd.nheads_pos
        have := hd.xT_ge
        have := hd.headdim_pos
        omega
    · intro l
      show Ptr.offset _ _ = _
      rw [ptr_a d.dt hpb hpc hphv hHnc hcs31 hnccs hh_nc hkc, Buf.ptr_offset, hm l]
      congr 1; unfold dtIdx; rw [hlc]; push_cast; ring
    · intro l
      show Ptr.offset _ _ = _
      rw [ptr_a d.dA hpb hpc hphv hHnc hcs31 hnccs hh_nc hkc, Buf.ptr_offset, hm l]
      congr 1; unfold dtIdx; rw [hlc]; push_cast; ring
    · intro hV ii jj hri hcj
      obtain ⟨hfin, h1, h2⟩ := hA hV ii jj hri hcj
      exact loop_init (lTok_tile hd hk hri) hfin h1 h2

set_option maxHeartbeats 16000000 in
/-- **The signature `gen__chunk_scan_fwd_kernel_none_64`**: one program is safe on its tile. -/
theorem safe_none_64 {E : Env} {d : Inst} {init : Mem} (hd : d.ok) (hpre : Pre d init) (dev : Dev E)
    (hN : d.hasInit = false) (hb : d.BSD = 64) {i k pm pn h : Nat} (hi : i < gx d * d.nmeta * d.nheads)
    (hkd : kOf d i = k) (hpmd : pmOf d i = pm) (hpnd : pnOf d i = pn) (hhd : hOf d i = h) :
    Safe E (R d) (Wt d k pm pn h) (fun _ m => Qt d init k pm pn h m) init
      ((model d).body ((launch d).ctx i)) := by
  obtain ⟨hk, hh, hpm, hpn, ha⟩ := decode_lt hd hi
  rw [hkd] at hk; rw [hhd] at hh; rw [hpmd] at hpm; rw [hpnd] at hpn
  have S : Std d init E k pm pn h := std_of_pre hd hpre dev hk hpm hpn hh
  have Sf := S
  have pid1 : tl.program_id ((launch d).ctx i) 1 = IntV.ofNat k := by rw [pid1_eq, hkd]
  have pid2 : tl.program_id ((launch d).ctx i) 2 = IntV.ofNat h := by rw [pid2_eq, hhd]
  obtain ⟨-, hvcb, hvx, hvdt, hvdA, hvseq, hvC, hvst, hvD, hvin, hvci, hvco, hvout, hmeta, hcb0, -, -, -, -, -⟩ := Sf
  simp only [model, hN, Bool.false_eq_true, ite_false, ite_true,
    Translated.Claims.SsdChunkScan._chunk_scan_fwd_kernel]
  simp only [hb, Translated.Claims.SsdChunkScan.gen__chunk_scan_fwd_kernel_none_64, ofInt1_I64, ofInt64_I32, ofInt63_I32, ofInt64_I64, ofInt32_I64]
  have hk31 : k < 2 ^ 31 := by have := hd.nmeta_lt; omega
  have hh31 : h < 2 ^ 31 := by have := hd.grid_z; omega
  have hcs := cs_pos hd
  have hcs14 := hd.cs_le
  have hcs31 : d.chunk < 2 ^ 31 := by have := hd.cs_le; omega
  have hnpn := npn_pos hd
  have hlc : lc d (k) = k := lc_noinit hN _
  have hlo : lo d (k) = 0 := lo_noinit hN _
  -- `pid_c = pid_bc // 1`
  have hpbc : (IntV.cast (tl.program_id ((launch d).ctx i) 1) : I64).toInt = (k : Int) := by
    rw [pid1]; exact cast_val (IntV.I32.toInt_ofNat hk31)
  have hone64 : (IntV.ofNat 1 : I64).toInt = 1 := by simp
  refine safe_idiv1 (by rw [hpbc]; positivity) (by rw [hone64]; norm_num) (fun r1 h1 => ?_)
  have hpc : r1.item.toInt = (k : Int) := by rw [h1, hpbc, hone64]; simp
  -- `num_pid_n = (hdim + 63) // 64`
  have hP31 := P_small hd
  have hnum : (IntV.ofNat d.headdim + (IntV.ofNat (BN - 1) : I32)).toInt = ((d.headdim + (BN - 1) : Nat) : Int) :=
    IntV.add_nat (IntV.I32.toInt_ofNat (by omega)) (IntV.I32.toInt_ofNat (by norm_num [BN]))
      (by simp only [BN]; omega)
  have hcsv : (IntV.ofNat d.chunk : I32).toInt = (d.chunk : Int) := IntV.I32.toInt_ofNat hcs31
  have hbn : (IntV.ofNat BN : I32).toInt = (BN : Int) := IntV.I32.toInt_ofNat (by norm_num [BN])
  refine safe_idiv1 (by rw [hnum]; positivity) (by rw [hbn]; norm_num [BN]) (fun r2 h2 => ?_)
  have hnp : r2.item.toInt = (npn d : Int) := by
    rw [h2, hnum, hbn]; unfold npn; simp only [BN]; omega
  -- `pid_m`, `pid_n`
  have hp0 : (tl.program_id ((launch d).ctx i) 0).toInt = ((i % gx d : Nat) : Int) := by
    rw [pid0_eq]; exact IntV.I32.toInt_ofNat (by have := hd.grid_lt; have := Nat.mod_le i (gx d); omega)
  refine safe_idiv1 (by rw [hp0]; positivity) (by rw [hnp]; exact_mod_cast hnpn) (fun r3 h3 => ?_)
  have hpmv : r3.item.toInt = (pm : Int) := by rw [h3, hp0, hnp, ← hpmd]; unfold pmOf; exact (Int.natCast_ediv _ _).symm
  refine safe_irem1 (by rw [hp0]; positivity) (by rw [hnp]; exact_mod_cast hnpn) (fun r4 h4 => ?_)
  have hpnv : r4.item.toInt = (pn : Int) := by rw [h4, hp0, hnp, ← hpnd]; unfold pnOf; exact (Int.natCast_emod _ _).symm
  -- the group of the head, twice
  have hph : (tl.program_id ((launch d).ctx i) 2).toInt = (h : Int) := by
    rw [pid2]; exact IntV.I32.toInt_ofNat hh31
  have hrat : ratio d < 2 ^ 31 := by
    have := hd.grid_z; unfold ratio; have := Nat.div_le_self d.nheads d.ngroups; omega
  have hratv : (IntV.ofNat (ratio d) : I32).toInt = (ratio d : Int) := IntV.I32.toInt_ofNat hrat
  have hratp := ratio_pos hd
  refine safe_idiv1 (by rw [hph]; positivity) (by rw [hratv]; exact_mod_cast hratp) (fun r5 h5 => ?_)
  have hg5 : r5.item.toInt = (grp d (h) : Int) := by
    rw [h5, hph, hratv]; exact (Int.natCast_ediv _ _).symm
  refine safe_idiv1 (by rw [hph]; positivity) (by rw [hratv]; exact_mod_cast hratp) (fun r6 h6 => ?_)
  have hg6 : r6.item.toInt = (grp d (h) : Int) := by
    rw [h6, hph, hratv]; exact (Int.natCast_ediv _ _).symm
  -- `pid_b = pid_bc - pid_c · 1 = 0`
  have hone64n : (IntV.ofNat 1 : I64).toInt = ((1 : Nat) : Int) := IntV.toInt_ofNat (by norm_num)
  have hpb : (IntV.cast (tl.program_id ((launch d).ctx i) 1) - r1.item * (IntV.ofNat 1 : I64)).toInt
      = 0 := by
    have h := mul64 hpc hone64n (by omega : k * 1 < 2 ^ 62)
    have := IntV.toInt_sub hpbc h (by simp only [IntV.SFits]; push_cast; constructor <;> omega)
    rw [this]; push_cast; ring
  -- `seq_idx_prev`
  have hT31 : d.seqlen < 2 ^ 31 := by have := hd.T_ctx; omega
  have hkcs : k * d.chunk < d.seqlen := noinit_start_lt hd hN hk
  have hsip : d.seq_idx.ptr 0 + ((IntV.cast (tl.program_id ((launch d).ctx i) 1) - r1.item * IntV.ofNat 1) *
      (IntV.ofNat d.seqlen : I32).cast + r1.item * (IntV.ofNat d.chunk : I32).cast *
        (IntV.ofNat 1 : I64)) = d.seq_idx.ptr ((k * d.chunk * 1 : Nat) : Int) :=
    ptr_c1 d.seq_idx hpb hpc hT31 hcs31 (by omega)
  have hneg : (-(IntV.ofInt 1 : I32)).toInt = -1 := by decide
  refine safe_load_scalar d.seq_idx (idx := k * d.chunk - 1) ?_ ?_ hvseq
    (fun _ => elem_R (E := seq_idxElems d) ⟨k * d.chunk - 1, by omega, rfl⟩ hd.out_seq_idx_disj)
    (fun v hv1 hv2 => ?_)
  · intro hmk
    rw [IntV.le_eq, cast_val (IntV.toInt_ofInt_one (w := 32) (by norm_num)), hpc, decide_eq_true_eq] at hmk
    have hk1 : 1 ≤ k * d.chunk := by
      have : 1 ≤ k := by exact_mod_cast hmk
      exact Nat.mul_pos this hcs
    show (_ : Ptr .i32).offset _ = _
    rw [hsip, Buf.ptr_offset, hneg]
    congr 1
    push_cast [Nat.cast_sub hk1]; ring
  · intro hmk
    have := (seq_len hd)
    omega
  have hprev : v.item = (IntV.ofNat (prevReq d (k)) : I32) := by
    by_cases hle : IntV.le (IntV.cast (IntV.ofInt 1 : I32) : I64) r1.item = true
    · have h1 := hv1 hle
      have hle' := hle
      rw [IntV.le_eq, cast_val (IntV.toInt_ofInt_one (w := 32) (by norm_num)), hpc, decide_eq_true_eq] at hle'
      have hk1 : 1 ≤ k := by exact_mod_cast hle'
      have hk2 : 1 ≤ k * d.chunk := Nat.mul_pos hk1 hcs
      have := hmeta.1 (k * d.chunk - 1) (by omega)
      rw [h1] at this
      rw [Option.some.inj this]
      unfold prevReq; rw [ite_eq_left hk1]
    · have h2 := hv2 (by simpa using hle)
      have hk0 : k = 0 := by
        rw [IntV.le_eq, cast_val (IntV.toInt_ofInt_one (w := 32) (by norm_num)), hpc] at hle
        simp at hle; omega
      rw [h2]; unfold prevReq; rw [hk0]; rfl
  -- the rows of the tile
  have hco0 : (IntV.ofInt 0 : I32).toInt = 0 := IntV.toInt_ofInt_zero
  have hpmB : BM * pm < d.chunk := by unfold nmt at hpm; simp only [BM] at *; omega
  have hbm : (r3.item * (IntV.ofNat BM : I32) + IntV.ofInt 0).toInt = ((pm * BM + 0 : Nat) : Int) := by
    have h1 : (r3.item * (IntV.ofNat BM : I32)).toInt = ((pm * BM : Nat) : Int) :=
      IntV.mul_nat hpmv (IntV.I32.toInt_ofNat (by norm_num [BM])) (by simp only [BM] at *; omega)
    exact IntV.add_nat h1 (by simpa using hco0) (by simp only [BM] at *; omega)
  have hom : ∀ ii : Fin BM, ((bc (r3.item * (IntV.ofNat BM : I32) + IntV.ofInt 0) +
      tl.arange 0 BM : Tensor [BM] I32).get1 ii).toInt = (rowOf d k pm ii : Int) := fun ii => by
    have := IntV.I32.toInt_sadd_arange (n := BM) hbm (by simp only [BM] at *; omega) ii
    refine this.trans ?_; unfold rowOf; rw [hlo]; push_cast; ring
  -- the pointers and the `dA_cumsum` of the tile's rows
  have hHnc : d.nheads * (d.nc * d.chunk) < 2 ^ 31 := hd.dt_i32
  have hnccs : d.nc * d.chunk < 2 ^ 31 := by
    have : d.nc * d.chunk ≤ d.nheads * (d.nc * d.chunk) := Nat.le_mul_of_pos_left _ hd.nheads_pos
    omega
  have hphv : (tl.program_id ((launch d).ctx i) 2).toInt = (h : Int) := by
    rw [pid2]; exact IntV.I32.toInt_ofNat hh31
  have hh_nc : h * (d.nc * d.chunk) < 2 ^ 31 := by
    have : h * (d.nc * d.chunk) ≤ d.nheads * (d.nc * d.chunk) := Nat.mul_le_mul_right _ hh.le
    omega
  have hdAp : d.dA.ptr 0 + ((IntV.cast (tl.program_id ((launch d).ctx i) 1) - r1.item * IntV.ofNat 1) *
      (IntV.ofNat (d.nheads * (d.nc * d.chunk)) : I32).cast + r1.item * (IntV.ofNat d.chunk : I32).cast +
        IntV.cast (tl.program_id ((launch d).ctx i) 2 * (IntV.ofNat (d.nc * d.chunk) : I32))) =
      d.dA.ptr (dtIdx d h k 0 : Int) := by
    have := ptr_a d.dA hpb hpc hphv hHnc hcs31 hnccs hh_nc (by have := noinit_start_lt hd hN hk; omega)
    rw [this]; congr 1; unfold dtIdx; push_cast; ring
  have hrowlt : ∀ l : Fin BM, rowOf d k pm l < 2 ^ 31 := fun l => by
    have := rowOf_lt hd hk hpm l.isLt; have := hd.cs_le; omega
  refine safe_load_vec d.dA (g := fun l : Fin BM => dtIdx d h k 0 + rowOf d k pm l)
    (en := fun l : Fin BM => decide (rowOf d k pm l < d.chunk)) ?_ ?_ ?_ hvdA
    (fun l hl => elem_R (E := dAElems d) ⟨h, k, rowOf d k pm l, hh,
      by have := lc_lt hd hk; rwa [hlc] at this, by simpa using hl,
      by unfold dAIdx dtIdx; ring⟩ hd.out_dA_disj) (fun dAm hd1 hd2 => ?_)
  · intro l
    rw [Tensor.get1_lt, Tensor.get1_full, IntV.lt_eq, hom l, hcsv]
    simp
  · intro l hl
    exact ptr_vec_lane d.dA hdAp hom hrowlt l
  · intro l hl
    have hl' : rowOf d k pm l < d.chunk := by simpa using hl
    have := dtIdx_lt hd hk hh (u := rowOf d k pm l) hl'
    rw [hlc] at this
    have e : dtIdx d h k 0 + rowOf d k pm l = dtIdx d h k (rowOf d k pm l) := by unfold dtIdx; ring
    show dtIdx d h k 0 + rowOf d k pm l < d.dA.len
    rw [e]; exact lt_of_lt_of_le this (dA_len hd)
  have hdAm : ∀ ii : Fin BM, RowOk d k pm ii → ∃ v : F32,
      init.read .f32 (d.dA.ptr (dtIdx d h (lc d k) (rowOf d k pm ii) : Int)).addr = some v ∧
        dAm.get1 ii = v := by
    intro ii hri
    have hl : rowOf d k pm ii < d.chunk := by have := lend_le hd hk; unfold RowOk at hri; omega
    have e : dtIdx d h k 0 + rowOf d k pm ii = dtIdx d h k (rowOf d k pm ii) := by unfold dtIdx; ring
    refine ⟨dAm.get1 ii, ?_, rfl⟩
    have := hd1 ii (by simpa using hl)
    rw [hlc, ← e]; exact this
  -- `chunk_size_limit` and `seq_idx_m`
  have hlimv : ((tl.iminimum (Tensor.scalar (IntV.ofNat d.chunk : I32).cast)
      (Tensor.scalar ((IntV.ofNat d.seqlen : I32).cast - r1.item * (IntV.ofNat d.chunk : I32).cast))).item
      ).toInt = (lend d k : Int) := by
    have h1 : (r1.item * (IntV.ofNat d.chunk : I32).cast).toInt = ((k * d.chunk : Nat) : Int) :=
      mul64 hpc (cast_ofNat hcs31) (by have := hd.T_ctx; omega)
    have h2 : ((IntV.ofNat d.seqlen : I32).cast - r1.item * (IntV.ofNat d.chunk : I32).cast).toInt =
        ((d.seqlen - k * d.chunk : Nat) : Int) :=
      IntV.sub_nat (cast_ofNat hT31) h1 (by omega) (by omega)
    have e : ∀ a b : I64, (tl.iminimum (Tensor.scalar a) (Tensor.scalar b)).item = IntV.min a b :=
      fun _ _ => rfl
    rw [e, IntV.toInt_min, cast_ofNat hcs31, h2, lend_noinit hN]
    push_cast; rfl
  refine safe_load_vec d.seq_idx (g := fun l : Fin BM => k * d.chunk * 1 + rowOf d k pm l)
    (en := fun l : Fin BM => decide (rowOf d k pm l < lend d k)) ?_ ?_ ?_ hvseq
    (fun l hl => elem_R (E := seq_idxElems d) ⟨k * d.chunk * 1 + rowOf d k pm l, by
      have hl' : rowOf d k pm l < lend d k := by simpa using hl
      have := lend_le hd hk
      rw [hlc] at this
      omega, rfl⟩ hd.out_seq_idx_disj) (fun sm hs1 hs2 => ?_)
  · intro l
    rw [Tensor.get1_lt, Tensor.get1_full, IntV.lt_eq, Tensor.get1_castInt, hlimv, cast_val (hom l)]
    simp
  · intro l hl
    exact ptr_vec_lane d.seq_idx hsip hom hrowlt l
  · intro l hl
    have hl' : rowOf d k pm l < lend d k := by simpa using hl
    have := lend_le hd hk
    rw [hlc] at this
    have := (seq_len hd)
    show k * d.chunk * 1 + rowOf d k pm l < d.seq_idx.len
    omega
  have hsm : ∀ ii : Fin BM, RowOk d k pm ii →
      sm.get1 ii = (IntV.ofNat (reqOf d (tokOf d k pm ii)) : I32) := by
    intro ii hri
    have h1 := hs1 ii (decide_eq_true hri)
    have := lend_le hd hk
    rw [hlc] at this
    have hT := (tok_of_row hd hk ⟨by unfold rowOf; omega, hri⟩).1
    have h2 := hmeta.1 (tokOf d k pm ii) hT
    have e : k * d.chunk * 1 + rowOf d k pm ii = tokOf d k pm ii := by unfold tokOf; rw [hlc]; ring
    rw [e] at h1
    rw [h1] at h2
    exact Option.some.inj h2
  refine safe_math (fun i => dev.expTotal _) (fun ex hex => ?_)
  -- sizes used by the pointer evaluations
  have hpnB : BN * pn < d.headdim + 64 := by unfold npn at hpn; simp only [BN] at *; omega
  have hnc1 := nc_pos hd
  have hTcT : d.seqlen * d.cT < 2 ^ 31 := hd.c_arg
  have hT1 := T_pos hd
  have hcT31 : d.cT < 2 ^ 31 := by
    have : d.cT ≤ d.seqlen * d.cT := Nat.le_mul_of_pos_left _ hT1
    omega
  have hgN : grp d h * d.dstate < 2 ^ 31 := by
    have h1 : (grp d h) * d.dstate ≤ d.ngroups * d.dstate := Nat.mul_le_mul_right _ (grp_lt hd hh).le
    have := hd.cT_ge; omega
  have hN31 : d.dstate < 2 ^ 31 := by have := hd.N_le; have := hd.bsd_le; omega
  have hkcs' : k * d.chunk ≤ d.seqlen := hkcs.le
  have hkcsT : k * d.chunk * d.cT < 2 ^ 31 := by
    have : k * d.chunk * d.cT ≤ d.seqlen * d.cT := Nat.mul_le_mul_right _ hkcs'
    omega
  have hPN31 : PN d < 2 ^ 31 := by
    unfold PN
    have h1 : d.headdim * d.dstate ≤ d.nc * (d.nheads * (d.headdim * d.dstate)) := by
      calc d.headdim * d.dstate = 1 * (d.headdim * d.dstate) := (Nat.one_mul _).symm
        _ ≤ (d.nc * d.nheads) * (d.headdim * d.dstate) := Nat.mul_le_mul_right _ (Nat.mul_pos hnc1 hd.nheads_pos)
        _ = _ := by ring
    have := (st_i32_PN hd); unfold PN at this; omega
  have hHPN : d.nheads * PN d < 2 ^ 31 := by
    have : d.nheads * PN d ≤ d.nc * (d.nheads * PN d) := Nat.le_mul_of_pos_left _ hnc1
    have := (st_i32_PN hd); omega
  have hkHPN : k * (d.nheads * PN d) < 2 ^ 31 := by
    have h1 : k * (d.nheads * PN d) ≤ d.nc * (d.nheads * PN d) := Nat.mul_le_mul_right _ (by
      have := lc_lt hd hk; rw [hlc] at this; omega)
    have := (st_i32_PN hd); omega
  have hhPN : h * PN d < 2 ^ 31 := by
    have h1 : h * PN d ≤ d.nheads * PN d := Nat.mul_le_mul_right _ hh.le
    omega
  -- names for the tile's row and column index vectors
  generalize (bc (r3.item * (IntV.ofNat BM : I32) + IntV.ofInt 0) + tl.arange 0 BM : Tensor [BM] I32) = offs_m at hom ⊢
  have hon : ∀ jj : Fin BN, (((bc (r4.item * (IntV.ofNat BN : I32)) : Tensor [BN] I32) + tl.arange 0 BN :
      Tensor [BN] I32).get1 jj).toInt = (colOf pn jj : Int) := by
    have hbn' : (r4.item * (IntV.ofNat BN : I32)).toInt = ((pn * BN : Nat) : Int) :=
      IntV.mul_nat hpnv (IntV.I32.toInt_ofNat (by norm_num [BN])) (by simp only [BN] at *; omega)
    intro jj
    have := IntV.I32.toInt_sadd_arange (n := BN) hbn' (by simp only [BN] at *; omega) jj
    refine this.trans ?_; unfold colOf; push_cast; ring
  generalize ((bc (r4.item * (IntV.ofNat BN : I32)) : Tensor [BN] I32) + tl.arange 0 BN : Tensor [BN] I32) = offs_n at hon ⊢
  -- phase A: the state term `acc₀` (lines 330-361)
  have homw : ∀ ii : Fin BM, ((widenN offs_m).get1 ii).toInt = (rowOf d k pm ii : Int) :=
    fun ii => (widenN_toInt offs_m ii).trans (hom ii)
  have hlend := lend_le hd hk
  have hg := grp_lt hd hh
  have hcT : (IntV.ofNat d.cT : I32).toInt = (d.cT : Int) := IntV.I32.toInt_ofNat hcT31
  have hone : (IntV.ofNat 1 : I32).toInt = ((1 : Nat) : Int) := IntV.I32.toInt_ofNat (by norm_num)
  have hNv : (IntV.ofNat d.dstate : I32).toInt = (d.dstate : Int) := IntV.I32.toInt_ofNat hN31
  have hkd' : ∀ n : Fin 64, ((tl.arange 0 64 : Tensor [64] I32).get1 n).toInt = (n.val : Int) :=
    fun n => IntV.I32.toInt_tl_arange (n := 64) (by have := hd.bsd_le; omega) n
  have hCfit : (lend d k - 1) * d.cT + (d.dstate - 1) * 1 < 2 ^ (32 - 1) := by
    have h1 : (lend d k - 1) * d.cT ≤ (2 * d.chunk + 64) * d.cT :=
      Nat.mul_le_mul_right _ (by omega)
    have := hd.c_off; have := hd.N_le; omega
  have hClen : lend d k = 0 ∨ d.dstate = 0 ∨
      lc d k * d.chunk * d.cT + grp d h * d.dstate + (lend d k - 1) * d.cT + (d.dstate - 1) * 1 < d.C.len := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · exact Or.inl h0
    refine Or.inr (Or.inr ?_)
    have e1 : (lc d k * d.chunk + (lend d k - 1)) * d.cT ≤ (d.seqlen - 1) * d.cT :=
      Nat.mul_le_mul_right _ (by omega)
    have e1' : (lc d k * d.chunk + (lend d k - 1)) * d.cT =
        lc d k * d.chunk * d.cT + (lend d k - 1) * d.cT := Nat.add_mul _ _ _
    have e2 : (grp d h + 1) * d.dstate ≤ d.ngroups * d.dstate := grp_mul_le hd hh d.dstate
    have e2' : (grp d h + 1) * d.dstate = grp d h * d.dstate + d.dstate := by rw [Nat.add_mul, Nat.one_mul]
    have := (C_len hd)
    have := hd.dstate_pos
    omega
  -- the `[BSD, BN]` tile of the state
  have hdsv : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := by decide
  have hP31' : d.headdim < 2 ^ 31 := P_lt31 hd
  have hPv : (IntV.ofNat d.headdim : I32).toInt = (d.headdim : Int) := IntV.I32.toInt_ofNat hP31'
  have hSfit0 : (d.dstate - 1) * 1 < 2 ^ (32 - 1) := by omega
  have hSfit1 : (d.headdim - 1) * d.dstate < 2 ^ (32 - 1) := by
    have : (d.headdim - 1) * d.dstate ≤ d.headdim * d.dstate := Nat.mul_le_mul_right _ (by omega)
    have hPN31' : d.headdim * d.dstate < 2 ^ 31 := by unfold PN at hPN31; exact hPN31
    omega
  have hSfit : (d.dstate - 1) * 1 + (d.headdim - 1) * d.dstate < 2 ^ (32 - 1) := by
    have : (d.headdim - 1) * d.dstate + d.dstate ≤ d.headdim * d.dstate := by
      have := hd.headdim_pos
      exact le_of_eq (by rw [← Nat.succ_mul]; congr 1; omega)
    have hPN31' : d.headdim * d.dstate < 2 ^ 31 := by unfold PN at hPN31; exact hPN31
    have := hd.dstate_pos
    omega
  have hSlen : d.dstate = 0 ∨ d.headdim = 0 ∨ stBase d false (lc d k) 0 h + (d.dstate - 1) * 1 +
      (d.headdim - 1) * d.dstate < (stBuf d false).len :=
    Or.inr (Or.inr (st_len hd hh (fun _ => lc_lt hd hk) (fun h' => absurd h' (by simp))))
  have hu : ∀ ii : Fin BM, RowOk d k pm ii → (d.hasInit && fromInit d (tokOf d k pm ii)) = false := by
    intro ii _; simp [hN]
  refine safe_convert (fun _ => exists_conv_f32_bf16 _ _) (fun z hz => ?_)
  have hz0 : ∀ i j, z.get2 i j = FloatV.ofPat 0 := fun i j =>
    convRel_zf32 (by have := hz (i, j, ()); simp only [tl.full] at this; exact this)
  refine safe_load_tileAt d.C (e := lc d k * d.chunk * d.cT + grp d h * d.dstate) (s0 := d.cT) (s1 := 1)
    (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun n : Fin 64 => n.val) (M := lend d k)
    (N := d.dstate) ?_ ?_ ?_ hvC ?_ fun vC hv1 hv2 => ?_
  · refine Tile2.ptr_lane_on (d := .bf16) d.C ?_ (ρ := fun i : Fin BM => rowOf d k pm i)
      (κ := fun n : Fin 64 => n.val) hom hkd' hcT hone hCfit
    rw [hlc]
    exact (ptr_b d.C hpb hpc hg6 hTcT hcs31 hcT31 hN31 hgN (by omega) hkcsT)
  · exact maskAt_gen homw hkd' hlimv hNv
  · exact hClen
  · exact tile_C_R hd hlend.2 hg le_rfl _ _
  refine safe_load_tileAt (stBuf d false) (e := stBase d false (lc d k) 0 h) (s0 := 1) (s1 := d.dstate)
    (ρ := fun n : Fin 64 => n.val) (κ := fun jj : Fin BN => colOf pn jj) (M := d.dstate)
    (N := d.headdim) ?_ ?_ ?_ (stBuf_valid hvst hvin false (fun h' => absurd h' (by simp))) ?_
    fun vS hS1 hS2 => ?_
  · refine Tile2.ptr_lane_sum_swap_of_on (stBuf d false) ?_
      (fun i j hi => Tile2.colMul_toInt_on hkd' hdsv hSfit0 i j hi)
      (fun i j hj => Tile2.rowMul_toInt_on hon hNv hSfit1 i j hj) hSfit
    simp only [stBuf, stBase, Bool.false_eq_true, ite_false]
    rw [hlc]
    exact ptr_s d.states hpb hpc hphv (by have := hd.st_i32; have := st_i32_PN hd; omega) hHPN hPN31 hhPN hkHPN
  · exact maskAt_gen hkd' hon hNv hPv
  · exact hSlen
  · exact tile_st_R hd false (fun h' => absurd h' (by simp))
      (fun _ => lc_lt hd hk) (fun h' => absurd h' (by simp)) hh _ _
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun b1 hb1 => ?_)
  refine safe_dot (dev.dotTotal _ _ _) (fun rr hrr => ?_)
  refine safe_mul (fun acc hacc => ?_)
  have hA : APost d init k pm pn h acc := by
    intro hV ii jj hri hcj
    have hrow : lo d k ≤ rowOf d k pm ii ∧ rowOf d k pm ii < lend d k := ⟨by unfold rowOf; omega, hri⟩
    obtain ⟨ht, hchk, -, -⟩ := tok_of_row hd hk hrow
    have ht' : tokOf d k pm ii < d.seqlen := ht
    have hchk' : chk d (tokOf d k pm ii) = lc d k := hchk
    have hrow' : rowOf d k pm ii < lend d k := hri
    refine accA_fact (P := E.P) dev.dotAcc hd hV ht' hh hcj (hbs := hb) ?hsc hrr ?_ ?_ (hacc (ii, jj, ()))
    · -- the scale of the state term
      have hT' : tokOf d k pm ii < d.seqlen := ht
      have hmod' : tokOf d k pm ii % d.chunk = rowOf d k pm ii := by
        have := (tok_of_row hd hk hrow).2.2.1; exact this
      have hchk'' : chk d (tokOf d k pm ii) = k := by rw [hchk', hlc]
      obtain ⟨a, hra, hav⟩ := hdAm ii hri
      have hcond : (sm.eq (bc v.item)).get1 ii =
          decide (reqOf d (tokOf d k pm ii) = prevReq d k) := by
        show IntV.eq (sm.get1 ii) v.item = _
        rw [IntV.eq_eq, hsm ii hri, hprev, IntV.I32.toInt_ofNat (reqOf_lt hd _),
          IntV.I32.toInt_ofNat (by unfold prevReq; split_ifs; exact reqOf_lt hd _; norm_num)]
        simp
      refine scale_noinit (P := E.P) dev.expAcc hd hV hN hT' hh (p := 0) hd.headdim_pos
        (a := a) (e0 := ex.get1 ii) ?_ ?_ ?_
      · rw [hchk'', hmod']; rw [hlc] at hra; exact hra
      · have := hex (ii, ()); rw [← hav]; exact this
      · show (if (sm.eq (bc v.item)).get (ii, ()) = true then ex.get (ii, ()) else
          (bc zf32 : Tensor [BM] F32).get (ii, ())) = _
        have hc2 : (sm.eq (bc v.item)).get (ii, ()) = decide (reqOf d (tokOf d k pm ii) = prevReq d k) :=
          hcond
        rw [hc2]
        have hf := fromInit_noinit hd hT'
        rw [hchk''] at hf
        by_cases hq : reqOf d (tokOf d k pm ii) = prevReq d k
        · have : ¬ fromInit d (tokOf d k pm ii) = true := fun h' => (hf.mp h') hq.symm
          simp [hq, this]
          rfl
        · have : fromInit d (tokOf d k pm ii) = true := hf.mpr (fun h' => hq h'.symm)
          simp [hq, this]
          rfl
    · intro n
      have e : cIdx d (tokOf d k pm ii) (grp d h) n =
          lc d k * d.chunk * d.cT + grp d h * d.dstate + rowOf d k pm ii * d.cT + n * 1 := by
        unfold cIdx tokOf; ring
      refine ⟨fun hn => ?_, fun hn => ?_⟩
      · rw [e]; exact hv1 ii n hrow' hn
      · exact (hv2 ii n (by omega) z rfl).trans (hz0 ii n)
    · intro n
      refine ⟨vS.get2 n jj, ?_, fun hn => ?_, fun hn => ?_⟩
      · exact hb1 (n, jj, ())
      · have e : stSrc d (tokOf d k pm ii) h (colOf pn jj) n =
            (stBuf d false).ptr ((stBase d false (lc d k) 0 h + n * 1 + colOf pn jj * d.dstate : Nat) : Int) := by
          unfold stSrc
          rw [hu ii hri, hchk']
          simp only [stBase, Bool.false_eq_true, ite_false]; congr 2; ring
        rw [e]; exact hS1 n jj hn hcj
      · exact hS2 n jj (by omega) (bc zf32) rfl
  -- phase B: the loop over the chunk's tokens (line 397)
  have hlo0n : (IntV.ofInt 0 : I32).toInt = 0 := IntV.toInt_ofInt_zero
  have hcoK : (IntV.ofInt 0 : I32).toInt = (lo d k : Int) := by rw [hlo]; exact hlo0n
  have hone' : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := by decide
  have hcsw : ((IntV.cast (IntV.ofNat d.chunk : I32) : IntV true 64)).toInt = (d.chunk : Int) := by
    rw [IntV.toInt_cast _ (by norm_num)]; exact IntV.I32.toInt_ofNat hcs31
  have hok : ∀ l : Fin BK, ((tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32).get1 l).toInt =
      ((lo d k + l : Nat) : Int) := fun l => by
    have h1 := IntV.I32.toInt_tl_arange (n := BK) (by norm_num [BK]) l
    have h2 := l.isLt
    show ((tl.arange 0 BK).get1 l + (IntV.ofInt 0 : I32)).toInt = _
    rw [show lo d k + (l : Nat) = (l : Nat) + lo d k by ring]
    exact IntV.add_nat h1 hcoK (by have h3 := l.isLt; rw [hlo]; simp only [BK] at h3 ⊢; omega)
  refine loop_none S ?C ?hhi ?hst0 (hkont := fun t hB => ?_)
  rotate_right
  have hlend := lend_le hd hk
  have hcsp := cs_pos hd
  have hcs14 := hd.cs_le
  have hlo' := lo_lt hd hk
  have hP256 := P_small hd
  have hw : 32 ≤ 64 := by norm_num
  have hpow : 2 ^ 31 ≤ 2 ^ (64 - 1) := Nat.pow_le_pow_right (by norm_num) (by omega)
  have hpmB : BM * pm < d.chunk := by
    unfold nmt at hpm; simp only [BM] at *; omega
  have hpnB : BN * pn < d.headdim + 64 := by
    unfold npn at hpn; simp only [BN] at *; omega
  have hone : (IntV.ofNat 1 : I32).toInt = ((1 : Nat) : Int) := IntV.I32.toInt_ofNat (by norm_num)
  have hoo := hom
  have hnn := hon
  -- `D[h]`
  have hhD : h < d.D.len := lt_of_lt_of_le hh (D_len hd)
  have hDp : d.D.ptr 0 + (tl.program_id ((launch d).ctx i) 2) * (IntV.ofInt 1 : I32) = d.D.ptr (h : Int) := by
    have : ((tl.program_id ((launch d).ctx i) 2) * (IntV.ofInt 1 : I32)).toInt = ((h * 1 : Nat) : Int) :=
      IntV.mul_nat hphv (by decide) (show h * 1 < 2 ^ (32 - 1) by have := hd.grid_z; omega)
    show (d.D.ptr 0).offset _ = _
    rw [Buf.ptr_offset, this]; congr 1; push_cast; ring
  obtain ⟨D0, hD0⟩ := d.D.read_some hvD hhD
  refine safe_load1 (p := d.D.ptr 0 + (tl.program_id ((launch d).ctx i) 2) * (IntV.ofInt 1 : I32)) (v0 := D0)
    (by rw [hDp]; exact hD0)
    (by rw [hDp]; exact ((d.D.span_sub_elems (S := DElems d) (j := h) ⟨h, hh, rfl⟩).trans
      (elems_R (b := d.D) (S := DElems d) (E := DElems d) (subset_refl _) hd.out_D_disj))) ?_
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun Dc hDc => ?_)
  -- the residual `x` tile
  refine safe_convert (fun _ => exists_conv_f32_bf16 _ _) (fun z hz => ?_)
  have hz0 : ∀ i j, z.get2 i j = FloatV.ofPat 0 := fun i j =>
    convRel_zf32 (by have := hz (i, j, ()); simp only [tl.full] at this; exact this)
  have hxTv : (IntV.ofNat d.xT : I32).toInt = (d.xT : Int) := by
    refine IntV.I32.toInt_ofNat ?_
    have := hd.x_off; have : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
    omega
  have hPv : (IntV.ofNat d.headdim : I32).toInt = (d.headdim : Int) := IntV.I32.toInt_ofNat (by omega)
  have hxfit : (lend d k - 1) * d.xT + (d.headdim - 1) * 1 < 2 ^ (32 - 1) := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · rw [h0]; simp only [Nat.zero_sub, Nat.zero_mul]; omega
    have h1 : lend d k * d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.mul_le_mul_right _ (by omega)
    have e : (lend d k - 1) * d.xT + d.xT = lend d k * d.xT := by
      rw [← Nat.succ_mul]; congr 1; omega
    have := hd.x_off; have := hd.xT_ge
    have h3 : d.headdim ≤ d.nheads * d.headdim := Nat.le_mul_of_pos_left _ hd.nheads_pos
    have := hd.headdim_pos
    omega
  have hxlen : lend d k = 0 ∨ d.headdim = 0 ∨
      xIdx d (lc d k * d.chunk) h 0 + (lend d k - 1) * d.xT + (d.headdim - 1) * 1 < d.x.len := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · exact Or.inl h0
    · exact Or.inr (Or.inr (x_tile_len hd hk hh h0))
  refine safe_load_tileAt d.x (e := xIdx d (lc d k * d.chunk) h 0) (s0 := d.xT) (s1 := 1)
    (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
    (M := lend d k) (N := d.headdim) ?_ ?_ ?_ hvx ?_ fun xr0 hx1 hx2 => ?_
  · refine Tile2.ptr_lane_on (d := .bf16) d.x ?_ (rows := offs_m) (cols := offs_n)
      (a0 := (IntV.ofNat d.xT : I32)) (a1 := (IntV.ofNat 1 : I32))
      (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
      (M := lend d k) (N := d.headdim) hom hon hxTv hone hxfit
    have hxT31 : d.seqlen * d.xT < 2 ^ 31 := hd.x_arg
    have hxT : d.xT < 2 ^ 31 := by
      have : d.xT ≤ d.seqlen * d.xT := Nat.le_mul_of_pos_left _ (T_pos hd)
      omega
    have hhP : h * d.headdim < 2 ^ 31 := by
      have := hd.xT_ge; have : h * d.headdim ≤ d.nheads * d.headdim := Nat.mul_le_mul_right _ hh.le
      have := hd.x_off
      have : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
      omega
    have hkx : k * d.chunk * d.xT < 2 ^ 31 := by
      have : k * d.chunk * d.xT ≤ d.seqlen * d.xT := Nat.mul_le_mul_right _ hkcs.le
      omega
    rw [ptr_b d.x hpb hpc hphv hxT31 hcs31 hxT (P_lt31 hd) hhP (by omega) hkx]
    congr 1; unfold xIdx; rw [hlc]; push_cast; ring
  · exact maskAt_gen (fun ii => (widenN_toInt offs_m ii).trans (hom ii)) hon hlimv hPv
  · exact hxlen
  · exact tile_x_R hd hlend.2 hh le_rfl _ _
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun xr hxr => ?_)
  refine safe_mul (fun xDm hxDm => ?_)
  refine safe_addc (fun accF hma => ?_)
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun out16 ho => ?_)
  refine safe_last ?_
  have hHP31 : d.nheads * d.headdim < 2 ^ 31 := by
    have := hd.out_off
    have : d.nheads * d.headdim ≤ (2 * d.chunk + 64) * (d.nheads * d.headdim) := Nat.le_mul_of_pos_left _ (by omega)
    omega
  have hHPv : (IntV.ofNat (d.nheads * d.headdim) : I32).toInt = ((d.nheads * d.headdim : Nat) : Int) :=
    IntV.I32.toInt_ofNat hHP31
  have hPHP : d.headdim ≤ d.nheads * d.headdim := Nat.le_mul_of_pos_left _ hd.nheads_pos
  have hofit0 : (lend d k - 1) * (d.nheads * d.headdim) + (d.headdim - 1) * 1 < 2 ^ (32 - 1) := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · rw [h0]; simp only [Nat.zero_sub, Nat.zero_mul]; omega
    have h1 : lend d k * (d.nheads * d.headdim) ≤ (2 * d.chunk + 64) * (d.nheads * d.headdim) :=
      Nat.mul_le_mul_right _ (by omega)
    have e : (lend d k - 1) * (d.nheads * d.headdim) + d.nheads * d.headdim = lend d k * (d.nheads * d.headdim) := by
      rw [← Nat.succ_mul]; congr 1; omega
    have := hd.out_off; have := hd.headdim_pos
    omega
  have hofit1 : (lend d k - 1) * (d.nheads * d.headdim) < 2 ^ (32 - 1) := by omega
  have hofit2 : (d.headdim - 1) * 1 < 2 ^ (32 - 1) := by omega
  have houtlen : lend d k = 0 ∨ d.headdim = 0 ∨ lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim +
      (lend d k - 1) * (d.nheads * d.headdim) + (d.headdim - 1) * 1 < d.out.len := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · exact Or.inl h0
    refine Or.inr (Or.inr ?_)
    have e1 : (lc d k * d.chunk + (lend d k - 1)) * (d.nheads * d.headdim) ≤ (d.seqlen - 1) * (d.nheads * d.headdim) := 
      Nat.mul_le_mul_right _ (by omega)
    have e1' : (lc d k * d.chunk + (lend d k - 1)) * (d.nheads * d.headdim) =
        lc d k * d.chunk * (d.nheads * d.headdim) + (lend d k - 1) * (d.nheads * d.headdim) := Nat.add_mul _ _ _
    have e2 : (h + 1) * d.headdim ≤ d.nheads * d.headdim := Nat.mul_le_mul_right _ hh
    have e2' : (h + 1) * d.headdim = h * d.headdim + d.headdim := by rw [Nat.add_mul, Nat.one_mul]
    have e3 : (d.seqlen - 1) * (d.nheads * d.headdim) + d.nheads * d.headdim = d.seqlen * (d.nheads * d.headdim) := by
      rw [← Nat.succ_mul]; congr 1; have := T_pos hd; omega
    have := (out_len hd); have := hd.headdim_pos
    omega
  refine safe_store_tileAt d.out (e := lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim) (s0 := d.nheads * d.headdim)
    (s1 := 1) (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
    (M := lend d k) (N := d.headdim) ?_ ?_ ?_ ?_ ?_ ?_ hvout (subset_refl _) fun m' hread hframe hpres => ?_
  · refine Tile2.ptr_lane_sum_of_on (d := .bf16) d.out ?_
      (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
      (M := lend d k) (N := d.headdim) (s0 := d.nheads * d.headdim) (s1 := 1)
      (fun i j hi => Tile2.mulCol_toInt_on hoo hHPv hofit1 i j hi)
      (fun i j hj => Tile2.rowMul_toInt_on hnn hone hofit2 i j hj) hofit0
    have hout31 : d.seqlen * (d.nheads * d.headdim) < 2 ^ 31 := hd.out_arg
    have hHP : d.nheads * d.headdim < 2 ^ 31 := by
      have : d.nheads * d.headdim ≤ d.seqlen * (d.nheads * d.headdim) := Nat.le_mul_of_pos_left _ (T_pos hd)
      omega
    have hhP : h * d.headdim < 2 ^ 31 := by
      have : h * d.headdim ≤ d.nheads * d.headdim := Nat.mul_le_mul_right _ hh.le
      omega
    have hko : k * d.chunk * (d.nheads * d.headdim) < 2 ^ 31 := by
      have : k * d.chunk * (d.nheads * d.headdim) ≤ d.seqlen * (d.nheads * d.headdim) :=
        Nat.mul_le_mul_right _ hkcs.le
      omega
    rw [ptr_b d.out hpb hpc hphv hout31 hcs31 hHP (P_lt31 hd) hhP (by omega) hko]
    congr 1; rw [hlc]
  · exact maskAt_gen (fun ii => (widenN_toInt offs_m ii).trans (hom ii)) hnn hlimv hPv
  · exact houtlen
  · exact Tile2.inj_rowMajor (by norm_num) (by omega)
  · intro i i' _ _ h'; exact Fin.ext (by unfold rowOf at h'; omega)
  · intro j j' _ _ h'; exact Fin.ext (by unfold colOf at h'; omega)
  refine safe_ret ?_
  intro ii jj hii hjj hri hcj
  have hrow : lo d k ≤ rowOf d k pm ii ∧ rowOf d k pm ii < lend d k :=
    ⟨by unfold rowOf; omega, hri⟩
  have ht' : tokOf d k pm ii < d.seqlen := (tok_of_row hd hk hrow).1
  have hidx : lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim + rowOf d k pm ii * (d.nheads * d.headdim) +
      colOf pn jj * 1 = outIdx d (tokOf d k pm ii) h (colOf pn jj) := by
    unfold outIdx tokOf; ring
  refine ⟨out16.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩, ?_, fun hV => ?_⟩
  · unfold rdB
    rw [← hidx]
    exact hread ⟨ii, hii⟩ ⟨jj, hjj⟩ hri hcj
  · have hx0 : init.read .bf16 (d.x.ptr (xIdx d (tokOf d k pm ii) h (colOf pn jj) : Int)).addr =
        some (xr0.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) := by
      have e : xIdx d (lc d k * d.chunk) h 0 + rowOf d k pm ii * d.xT + colOf pn jj * 1 =
          xIdx d (tokOf d k pm ii) h (colOf pn jj) := by unfold xIdx tokOf; ring
      rw [← e]; exact hx1 ⟨ii, hii⟩ ⟨jj, hjj⟩ hri hcj
    refine final_fact hd hV ht' hh hcj (acc := t.1.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) (D := Dc.item)
      (xr := xr.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) (r := accF.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩)
      (hB hV ⟨ii, hii⟩ ⟨jj, hjj⟩ hri hcj) hD0 (hDc ()) hx0 (hxr (⟨ii, hii⟩, ⟨jj, hjj⟩, ()))
      (m := xDm.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) (hxDm (⟨ii, hii⟩, ⟨jj, hjj⟩, ()))
      (hma (⟨ii, hii⟩, ⟨jj, hjj⟩, ())) (ho (⟨ii, hii⟩, ⟨jj, hjj⟩, ()))

  case C => exact ⟨by norm_num, hom, hon, hok, widenN_toInt, hcsw, hlimv, hdAm⟩
  case hhi =>
    have h1 : (r3.item + IntV.ofInt 1).toInt = ((pm + 1 : Nat) : Int) :=
      IntV.add_nat hpmv (by simpa using IntV.toInt_ofInt_one (w := 32) (by norm_num))
        (by simp only [BM] at *; omega)
    have h2 := IntV.mul_nat h1 (IntV.I32.toInt_ofNat (n := BM) (by norm_num [BM]))
      (show (pm + 1) * BM < 2 ^ (32 - 1) by simp only [BM] at *; omega)
    have hkm : (IntV.cast ((r3.item + IntV.ofInt 1) * (IntV.ofNat BM : I32)) : I64).toInt =
        ((BM * (pm + 1) : Nat) : Int) := by
      rw [cast_val h2]; push_cast; ring
    have e : ∀ a b : I64, (tl.iminimum (Tensor.scalar a) (Tensor.scalar b)).item = IntV.min a b :=
      fun _ _ => rfl
    rw [e, IntV.toInt_min, hkm, hlimv]; push_cast; rfl
  case hst0 =>
    have hcsv' : (IntV.ofNat d.chunk : I32).toInt = (d.chunk : Int) := hcsv
    have hxTv : (IntV.ofNat d.xT : I32).toInt = (d.xT : Int) := by
      refine IntV.I32.toInt_ofNat ?_
      have := hd.x_off; have : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
      omega
    have hok' : ∀ l : Fin BK, ((tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32).get1 l).toInt =
        ((lo d k + BK * 0 + l : Nat) : Int) := fun l => by simpa using hok l
    have hlt1 : ∀ l : Fin BK, (lo d k + l) * 1 < 2 ^ (32 - 1) := by
      intro l; have := l.isLt; have := hlo; simp only [BK] at *; omega
    have hm : ∀ l : Fin BK, (((tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32) *
        (bc (IntV.ofInt 1 : I32) : Tensor [BK] I32)).get (l, ())).toInt = (((lo d k + l) * 1 : Nat) : Int) := fun l => by
      have := Tensor.get1_muls (tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32) (IntV.ofInt 1 : I32) l
      rw [show ((tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32) *
          (bc (IntV.ofInt 1 : I32) : Tensor [BK] I32)).get (l, ()) =
        ((tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32).get1 l) * (IntV.ofInt 1 : I32) from rfl]
      exact IntV.mul_nat (hok l) hone' (hlt1 l)
    have hkc : k * d.chunk < 2 ^ 31 := by omega
    refine ⟨rfl, ?_, ?_, ?_, ?_, ?_⟩
    · intro ii l hrow
      refine Tile2.ptr_lane_on (d := .f32) d.cb ?_ (rows := offs_m)
        (cols := (tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32))
        (a0 := (IntV.ofNat d.chunk : I32)) (a1 := (IntV.ofNat 1 : I32))
        (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun l : Fin BK => lo d k + BK * 0 + l)
        (M := d.chunk) (N := lo d k + BK) hom hok' hcsv' hone
        (by have : (d.chunk - 1) * d.chunk ≤ 2 ^ 14 * 2 ^ 14 := Nat.mul_le_mul (by omega) hcs14
            simp only [BK] at *; omega) ii l hrow (by simp only [BK]; omega)
      have hcbA : d.nc * (d.ngroups * (d.chunk * d.chunk)) < 2 ^ 31 := hd.cb_i32
      have hGcs : d.ngroups * (d.chunk * d.chunk) < 2 ^ 31 := by
        have : d.ngroups * (d.chunk * d.chunk) ≤ d.nc * (d.ngroups * (d.chunk * d.chunk)) := Nat.le_mul_of_pos_left _ hnc1
        omega
      have hcs2 : d.chunk * d.chunk < 2 ^ 31 := by
        have : d.chunk * d.chunk ≤ d.ngroups * (d.chunk * d.chunk) := Nat.le_mul_of_pos_left _ hd.groups_pos
        omega
      have hgc : grp d h * (d.chunk * d.chunk) < 2 ^ 31 := by
        have : grp d h * (d.chunk * d.chunk) ≤ d.ngroups * (d.chunk * d.chunk) :=
          Nat.mul_le_mul_right _ (grp_lt hd hh).le
        omega
      have hkc' : k * (d.ngroups * (d.chunk * d.chunk)) < 2 ^ 31 := by
        have : k * (d.ngroups * (d.chunk * d.chunk)) ≤ d.nc * (d.ngroups * (d.chunk * d.chunk)) :=
          Nat.mul_le_mul_right _ (by have := lc_lt hd hk; rw [hlc] at this; omega)
        omega
      rw [ptr_a d.cb hpb hpc hg5 hcbA hGcs hcs2 hgc hkc']
      congr 1; unfold cbIdx; rw [hlc]; push_cast; ring
    · intro l jj hj
      refine Tile2.ptr_lane_on (d := .bf16) d.x ?_
        (rows := (tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32)) (cols := offs_n)
        (a0 := (IntV.ofNat d.xT : I32)) (a1 := (IntV.ofNat 1 : I32))
        (ρ := fun l : Fin BK => lo d k + BK * 0 + l) (κ := fun jj : Fin BN => colOf pn jj)
        (M := lo d k + BK) (N := d.headdim) hok' hon hxTv hone ?_ l jj (by simp only [BK]; omega) hj
      · have hxT31 : d.seqlen * d.xT < 2 ^ 31 := hd.x_arg
        have hxT : d.xT < 2 ^ 31 := by
          have : d.xT ≤ d.seqlen * d.xT := Nat.le_mul_of_pos_left _ hT1
          omega
        have hhP : h * d.headdim < 2 ^ 31 := by
          have := hd.xT_ge; have : h * d.headdim ≤ d.nheads * d.headdim := Nat.mul_le_mul_right _ hh.le
          have := hd.x_off
          have : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
          omega
        have hkx : k * d.chunk * d.xT < 2 ^ 31 := by
          have : k * d.chunk * d.xT ≤ d.seqlen * d.xT := Nat.mul_le_mul_right _ hkcs'
          omega
        rw [ptr_b d.x hpb hpc hphv hxT31 hcs31 hxT (P_lt31 hd) hhP (by omega) hkx]
        congr 1; unfold xIdx; rw [hlc]; push_cast; ring
      · have h1 : (lo d k + BK) * d.xT ≤ (2 * d.chunk + 64) * d.xT :=
          Nat.mul_le_mul_right _ (by simp only [BK]; omega)
        have e : (lo d k + BK - 1) * d.xT + d.xT = (lo d k + BK) * d.xT := by
          rw [← Nat.succ_mul]; congr 1
        have := hd.x_off
        have h3 : d.headdim ≤ d.nheads * d.headdim := Nat.le_mul_of_pos_left _ hd.nheads_pos
        have := hd.xT_ge
        have := hd.headdim_pos
        omega
    · intro l
      show Ptr.offset _ _ = _
      rw [ptr_a d.dt hpb hpc hphv hHnc hcs31 hnccs hh_nc hkc, Buf.ptr_offset, hm l]
      congr 1; unfold dtIdx; rw [hlc]; push_cast; ring
    · intro l
      show Ptr.offset _ _ = _
      rw [ptr_a d.dA hpb hpc hphv hHnc hcs31 hnccs hh_nc hkc, Buf.ptr_offset, hm l]
      congr 1; unfold dtIdx; rw [hlc]; push_cast; ring
    · intro hV ii jj hri hcj
      obtain ⟨hfin, h1, h2⟩ := hA hV ii jj hri hcj
      exact loop_init (lTok_tile hd hk hri) hfin h1 h2

set_option maxHeartbeats 16000000 in
/-- **The signature `gen__chunk_scan_fwd_kernel_none_128`**: one program is safe on its tile. -/
theorem safe_none_128 {E : Env} {d : Inst} {init : Mem} (hd : d.ok) (hpre : Pre d init) (dev : Dev E)
    (hN : d.hasInit = false) (hb : d.BSD = 128) {i k pm pn h : Nat} (hi : i < gx d * d.nmeta * d.nheads)
    (hkd : kOf d i = k) (hpmd : pmOf d i = pm) (hpnd : pnOf d i = pn) (hhd : hOf d i = h) :
    Safe E (R d) (Wt d k pm pn h) (fun _ m => Qt d init k pm pn h m) init
      ((model d).body ((launch d).ctx i)) := by
  obtain ⟨hk, hh, hpm, hpn, ha⟩ := decode_lt hd hi
  rw [hkd] at hk; rw [hhd] at hh; rw [hpmd] at hpm; rw [hpnd] at hpn
  have S : Std d init E k pm pn h := std_of_pre hd hpre dev hk hpm hpn hh
  have Sf := S
  have pid1 : tl.program_id ((launch d).ctx i) 1 = IntV.ofNat k := by rw [pid1_eq, hkd]
  have pid2 : tl.program_id ((launch d).ctx i) 2 = IntV.ofNat h := by rw [pid2_eq, hhd]
  obtain ⟨-, hvcb, hvx, hvdt, hvdA, hvseq, hvC, hvst, hvD, hvin, hvci, hvco, hvout, hmeta, hcb0, -, -, -, -, -⟩ := Sf
  simp only [model, hN, Bool.false_eq_true, ite_false, ite_true,
    Translated.Claims.SsdChunkScan._chunk_scan_fwd_kernel]
  simp only [hb, Translated.Claims.SsdChunkScan.gen__chunk_scan_fwd_kernel_none_128, ofInt1_I64, ofInt64_I32, ofInt63_I32, ofInt64_I64, ofInt32_I64]
  have hk31 : k < 2 ^ 31 := by have := hd.nmeta_lt; omega
  have hh31 : h < 2 ^ 31 := by have := hd.grid_z; omega
  have hcs := cs_pos hd
  have hcs14 := hd.cs_le
  have hcs31 : d.chunk < 2 ^ 31 := by have := hd.cs_le; omega
  have hnpn := npn_pos hd
  have hlc : lc d (k) = k := lc_noinit hN _
  have hlo : lo d (k) = 0 := lo_noinit hN _
  -- `pid_c = pid_bc // 1`
  have hpbc : (IntV.cast (tl.program_id ((launch d).ctx i) 1) : I64).toInt = (k : Int) := by
    rw [pid1]; exact cast_val (IntV.I32.toInt_ofNat hk31)
  have hone64 : (IntV.ofNat 1 : I64).toInt = 1 := by simp
  refine safe_idiv1 (by rw [hpbc]; positivity) (by rw [hone64]; norm_num) (fun r1 h1 => ?_)
  have hpc : r1.item.toInt = (k : Int) := by rw [h1, hpbc, hone64]; simp
  -- `num_pid_n = (hdim + 63) // 64`
  have hP31 := P_small hd
  have hnum : (IntV.ofNat d.headdim + (IntV.ofNat (BN - 1) : I32)).toInt = ((d.headdim + (BN - 1) : Nat) : Int) :=
    IntV.add_nat (IntV.I32.toInt_ofNat (by omega)) (IntV.I32.toInt_ofNat (by norm_num [BN]))
      (by simp only [BN]; omega)
  have hcsv : (IntV.ofNat d.chunk : I32).toInt = (d.chunk : Int) := IntV.I32.toInt_ofNat hcs31
  have hbn : (IntV.ofNat BN : I32).toInt = (BN : Int) := IntV.I32.toInt_ofNat (by norm_num [BN])
  refine safe_idiv1 (by rw [hnum]; positivity) (by rw [hbn]; norm_num [BN]) (fun r2 h2 => ?_)
  have hnp : r2.item.toInt = (npn d : Int) := by
    rw [h2, hnum, hbn]; unfold npn; simp only [BN]; omega
  -- `pid_m`, `pid_n`
  have hp0 : (tl.program_id ((launch d).ctx i) 0).toInt = ((i % gx d : Nat) : Int) := by
    rw [pid0_eq]; exact IntV.I32.toInt_ofNat (by have := hd.grid_lt; have := Nat.mod_le i (gx d); omega)
  refine safe_idiv1 (by rw [hp0]; positivity) (by rw [hnp]; exact_mod_cast hnpn) (fun r3 h3 => ?_)
  have hpmv : r3.item.toInt = (pm : Int) := by rw [h3, hp0, hnp, ← hpmd]; unfold pmOf; exact (Int.natCast_ediv _ _).symm
  refine safe_irem1 (by rw [hp0]; positivity) (by rw [hnp]; exact_mod_cast hnpn) (fun r4 h4 => ?_)
  have hpnv : r4.item.toInt = (pn : Int) := by rw [h4, hp0, hnp, ← hpnd]; unfold pnOf; exact (Int.natCast_emod _ _).symm
  -- the group of the head, twice
  have hph : (tl.program_id ((launch d).ctx i) 2).toInt = (h : Int) := by
    rw [pid2]; exact IntV.I32.toInt_ofNat hh31
  have hrat : ratio d < 2 ^ 31 := by
    have := hd.grid_z; unfold ratio; have := Nat.div_le_self d.nheads d.ngroups; omega
  have hratv : (IntV.ofNat (ratio d) : I32).toInt = (ratio d : Int) := IntV.I32.toInt_ofNat hrat
  have hratp := ratio_pos hd
  refine safe_idiv1 (by rw [hph]; positivity) (by rw [hratv]; exact_mod_cast hratp) (fun r5 h5 => ?_)
  have hg5 : r5.item.toInt = (grp d (h) : Int) := by
    rw [h5, hph, hratv]; exact (Int.natCast_ediv _ _).symm
  refine safe_idiv1 (by rw [hph]; positivity) (by rw [hratv]; exact_mod_cast hratp) (fun r6 h6 => ?_)
  have hg6 : r6.item.toInt = (grp d (h) : Int) := by
    rw [h6, hph, hratv]; exact (Int.natCast_ediv _ _).symm
  -- `pid_b = pid_bc - pid_c · 1 = 0`
  have hone64n : (IntV.ofNat 1 : I64).toInt = ((1 : Nat) : Int) := IntV.toInt_ofNat (by norm_num)
  have hpb : (IntV.cast (tl.program_id ((launch d).ctx i) 1) - r1.item * (IntV.ofNat 1 : I64)).toInt
      = 0 := by
    have h := mul64 hpc hone64n (by omega : k * 1 < 2 ^ 62)
    have := IntV.toInt_sub hpbc h (by simp only [IntV.SFits]; push_cast; constructor <;> omega)
    rw [this]; push_cast; ring
  -- `seq_idx_prev`
  have hT31 : d.seqlen < 2 ^ 31 := by have := hd.T_ctx; omega
  have hkcs : k * d.chunk < d.seqlen := noinit_start_lt hd hN hk
  have hsip : d.seq_idx.ptr 0 + ((IntV.cast (tl.program_id ((launch d).ctx i) 1) - r1.item * IntV.ofNat 1) *
      (IntV.ofNat d.seqlen : I32).cast + r1.item * (IntV.ofNat d.chunk : I32).cast *
        (IntV.ofNat 1 : I64)) = d.seq_idx.ptr ((k * d.chunk * 1 : Nat) : Int) :=
    ptr_c1 d.seq_idx hpb hpc hT31 hcs31 (by omega)
  have hneg : (-(IntV.ofInt 1 : I32)).toInt = -1 := by decide
  refine safe_load_scalar d.seq_idx (idx := k * d.chunk - 1) ?_ ?_ hvseq
    (fun _ => elem_R (E := seq_idxElems d) ⟨k * d.chunk - 1, by omega, rfl⟩ hd.out_seq_idx_disj)
    (fun v hv1 hv2 => ?_)
  · intro hmk
    rw [IntV.le_eq, cast_val (IntV.toInt_ofInt_one (w := 32) (by norm_num)), hpc, decide_eq_true_eq] at hmk
    have hk1 : 1 ≤ k * d.chunk := by
      have : 1 ≤ k := by exact_mod_cast hmk
      exact Nat.mul_pos this hcs
    show (_ : Ptr .i32).offset _ = _
    rw [hsip, Buf.ptr_offset, hneg]
    congr 1
    push_cast [Nat.cast_sub hk1]; ring
  · intro hmk
    have := (seq_len hd)
    omega
  have hprev : v.item = (IntV.ofNat (prevReq d (k)) : I32) := by
    by_cases hle : IntV.le (IntV.cast (IntV.ofInt 1 : I32) : I64) r1.item = true
    · have h1 := hv1 hle
      have hle' := hle
      rw [IntV.le_eq, cast_val (IntV.toInt_ofInt_one (w := 32) (by norm_num)), hpc, decide_eq_true_eq] at hle'
      have hk1 : 1 ≤ k := by exact_mod_cast hle'
      have hk2 : 1 ≤ k * d.chunk := Nat.mul_pos hk1 hcs
      have := hmeta.1 (k * d.chunk - 1) (by omega)
      rw [h1] at this
      rw [Option.some.inj this]
      unfold prevReq; rw [ite_eq_left hk1]
    · have h2 := hv2 (by simpa using hle)
      have hk0 : k = 0 := by
        rw [IntV.le_eq, cast_val (IntV.toInt_ofInt_one (w := 32) (by norm_num)), hpc] at hle
        simp at hle; omega
      rw [h2]; unfold prevReq; rw [hk0]; rfl
  -- the rows of the tile
  have hco0 : (IntV.ofInt 0 : I32).toInt = 0 := IntV.toInt_ofInt_zero
  have hpmB : BM * pm < d.chunk := by unfold nmt at hpm; simp only [BM] at *; omega
  have hbm : (r3.item * (IntV.ofNat BM : I32) + IntV.ofInt 0).toInt = ((pm * BM + 0 : Nat) : Int) := by
    have h1 : (r3.item * (IntV.ofNat BM : I32)).toInt = ((pm * BM : Nat) : Int) :=
      IntV.mul_nat hpmv (IntV.I32.toInt_ofNat (by norm_num [BM])) (by simp only [BM] at *; omega)
    exact IntV.add_nat h1 (by simpa using hco0) (by simp only [BM] at *; omega)
  have hom : ∀ ii : Fin BM, ((bc (r3.item * (IntV.ofNat BM : I32) + IntV.ofInt 0) +
      tl.arange 0 BM : Tensor [BM] I32).get1 ii).toInt = (rowOf d k pm ii : Int) := fun ii => by
    have := IntV.I32.toInt_sadd_arange (n := BM) hbm (by simp only [BM] at *; omega) ii
    refine this.trans ?_; unfold rowOf; rw [hlo]; push_cast; ring
  -- the pointers and the `dA_cumsum` of the tile's rows
  have hHnc : d.nheads * (d.nc * d.chunk) < 2 ^ 31 := hd.dt_i32
  have hnccs : d.nc * d.chunk < 2 ^ 31 := by
    have : d.nc * d.chunk ≤ d.nheads * (d.nc * d.chunk) := Nat.le_mul_of_pos_left _ hd.nheads_pos
    omega
  have hphv : (tl.program_id ((launch d).ctx i) 2).toInt = (h : Int) := by
    rw [pid2]; exact IntV.I32.toInt_ofNat hh31
  have hh_nc : h * (d.nc * d.chunk) < 2 ^ 31 := by
    have : h * (d.nc * d.chunk) ≤ d.nheads * (d.nc * d.chunk) := Nat.mul_le_mul_right _ hh.le
    omega
  have hdAp : d.dA.ptr 0 + ((IntV.cast (tl.program_id ((launch d).ctx i) 1) - r1.item * IntV.ofNat 1) *
      (IntV.ofNat (d.nheads * (d.nc * d.chunk)) : I32).cast + r1.item * (IntV.ofNat d.chunk : I32).cast +
        IntV.cast (tl.program_id ((launch d).ctx i) 2 * (IntV.ofNat (d.nc * d.chunk) : I32))) =
      d.dA.ptr (dtIdx d h k 0 : Int) := by
    have := ptr_a d.dA hpb hpc hphv hHnc hcs31 hnccs hh_nc (by have := noinit_start_lt hd hN hk; omega)
    rw [this]; congr 1; unfold dtIdx; push_cast; ring
  have hrowlt : ∀ l : Fin BM, rowOf d k pm l < 2 ^ 31 := fun l => by
    have := rowOf_lt hd hk hpm l.isLt; have := hd.cs_le; omega
  refine safe_load_vec d.dA (g := fun l : Fin BM => dtIdx d h k 0 + rowOf d k pm l)
    (en := fun l : Fin BM => decide (rowOf d k pm l < d.chunk)) ?_ ?_ ?_ hvdA
    (fun l hl => elem_R (E := dAElems d) ⟨h, k, rowOf d k pm l, hh,
      by have := lc_lt hd hk; rwa [hlc] at this, by simpa using hl,
      by unfold dAIdx dtIdx; ring⟩ hd.out_dA_disj) (fun dAm hd1 hd2 => ?_)
  · intro l
    rw [Tensor.get1_lt, Tensor.get1_full, IntV.lt_eq, hom l, hcsv]
    simp
  · intro l hl
    exact ptr_vec_lane d.dA hdAp hom hrowlt l
  · intro l hl
    have hl' : rowOf d k pm l < d.chunk := by simpa using hl
    have := dtIdx_lt hd hk hh (u := rowOf d k pm l) hl'
    rw [hlc] at this
    have e : dtIdx d h k 0 + rowOf d k pm l = dtIdx d h k (rowOf d k pm l) := by unfold dtIdx; ring
    show dtIdx d h k 0 + rowOf d k pm l < d.dA.len
    rw [e]; exact lt_of_lt_of_le this (dA_len hd)
  have hdAm : ∀ ii : Fin BM, RowOk d k pm ii → ∃ v : F32,
      init.read .f32 (d.dA.ptr (dtIdx d h (lc d k) (rowOf d k pm ii) : Int)).addr = some v ∧
        dAm.get1 ii = v := by
    intro ii hri
    have hl : rowOf d k pm ii < d.chunk := by have := lend_le hd hk; unfold RowOk at hri; omega
    have e : dtIdx d h k 0 + rowOf d k pm ii = dtIdx d h k (rowOf d k pm ii) := by unfold dtIdx; ring
    refine ⟨dAm.get1 ii, ?_, rfl⟩
    have := hd1 ii (by simpa using hl)
    rw [hlc, ← e]; exact this
  -- `chunk_size_limit` and `seq_idx_m`
  have hlimv : ((tl.iminimum (Tensor.scalar (IntV.ofNat d.chunk : I32).cast)
      (Tensor.scalar ((IntV.ofNat d.seqlen : I32).cast - r1.item * (IntV.ofNat d.chunk : I32).cast))).item
      ).toInt = (lend d k : Int) := by
    have h1 : (r1.item * (IntV.ofNat d.chunk : I32).cast).toInt = ((k * d.chunk : Nat) : Int) :=
      mul64 hpc (cast_ofNat hcs31) (by have := hd.T_ctx; omega)
    have h2 : ((IntV.ofNat d.seqlen : I32).cast - r1.item * (IntV.ofNat d.chunk : I32).cast).toInt =
        ((d.seqlen - k * d.chunk : Nat) : Int) :=
      IntV.sub_nat (cast_ofNat hT31) h1 (by omega) (by omega)
    have e : ∀ a b : I64, (tl.iminimum (Tensor.scalar a) (Tensor.scalar b)).item = IntV.min a b :=
      fun _ _ => rfl
    rw [e, IntV.toInt_min, cast_ofNat hcs31, h2, lend_noinit hN]
    push_cast; rfl
  refine safe_load_vec d.seq_idx (g := fun l : Fin BM => k * d.chunk * 1 + rowOf d k pm l)
    (en := fun l : Fin BM => decide (rowOf d k pm l < lend d k)) ?_ ?_ ?_ hvseq
    (fun l hl => elem_R (E := seq_idxElems d) ⟨k * d.chunk * 1 + rowOf d k pm l, by
      have hl' : rowOf d k pm l < lend d k := by simpa using hl
      have := lend_le hd hk
      rw [hlc] at this
      omega, rfl⟩ hd.out_seq_idx_disj) (fun sm hs1 hs2 => ?_)
  · intro l
    rw [Tensor.get1_lt, Tensor.get1_full, IntV.lt_eq, Tensor.get1_castInt, hlimv, cast_val (hom l)]
    simp
  · intro l hl
    exact ptr_vec_lane d.seq_idx hsip hom hrowlt l
  · intro l hl
    have hl' : rowOf d k pm l < lend d k := by simpa using hl
    have := lend_le hd hk
    rw [hlc] at this
    have := (seq_len hd)
    show k * d.chunk * 1 + rowOf d k pm l < d.seq_idx.len
    omega
  have hsm : ∀ ii : Fin BM, RowOk d k pm ii →
      sm.get1 ii = (IntV.ofNat (reqOf d (tokOf d k pm ii)) : I32) := by
    intro ii hri
    have h1 := hs1 ii (decide_eq_true hri)
    have := lend_le hd hk
    rw [hlc] at this
    have hT := (tok_of_row hd hk ⟨by unfold rowOf; omega, hri⟩).1
    have h2 := hmeta.1 (tokOf d k pm ii) hT
    have e : k * d.chunk * 1 + rowOf d k pm ii = tokOf d k pm ii := by unfold tokOf; rw [hlc]; ring
    rw [e] at h1
    rw [h1] at h2
    exact Option.some.inj h2
  refine safe_math (fun i => dev.expTotal _) (fun ex hex => ?_)
  -- sizes used by the pointer evaluations
  have hpnB : BN * pn < d.headdim + 64 := by unfold npn at hpn; simp only [BN] at *; omega
  have hnc1 := nc_pos hd
  have hTcT : d.seqlen * d.cT < 2 ^ 31 := hd.c_arg
  have hT1 := T_pos hd
  have hcT31 : d.cT < 2 ^ 31 := by
    have : d.cT ≤ d.seqlen * d.cT := Nat.le_mul_of_pos_left _ hT1
    omega
  have hgN : grp d h * d.dstate < 2 ^ 31 := by
    have h1 : (grp d h) * d.dstate ≤ d.ngroups * d.dstate := Nat.mul_le_mul_right _ (grp_lt hd hh).le
    have := hd.cT_ge; omega
  have hN31 : d.dstate < 2 ^ 31 := by have := hd.N_le; have := hd.bsd_le; omega
  have hkcs' : k * d.chunk ≤ d.seqlen := hkcs.le
  have hkcsT : k * d.chunk * d.cT < 2 ^ 31 := by
    have : k * d.chunk * d.cT ≤ d.seqlen * d.cT := Nat.mul_le_mul_right _ hkcs'
    omega
  have hPN31 : PN d < 2 ^ 31 := by
    unfold PN
    have h1 : d.headdim * d.dstate ≤ d.nc * (d.nheads * (d.headdim * d.dstate)) := by
      calc d.headdim * d.dstate = 1 * (d.headdim * d.dstate) := (Nat.one_mul _).symm
        _ ≤ (d.nc * d.nheads) * (d.headdim * d.dstate) := Nat.mul_le_mul_right _ (Nat.mul_pos hnc1 hd.nheads_pos)
        _ = _ := by ring
    have := (st_i32_PN hd); unfold PN at this; omega
  have hHPN : d.nheads * PN d < 2 ^ 31 := by
    have : d.nheads * PN d ≤ d.nc * (d.nheads * PN d) := Nat.le_mul_of_pos_left _ hnc1
    have := (st_i32_PN hd); omega
  have hkHPN : k * (d.nheads * PN d) < 2 ^ 31 := by
    have h1 : k * (d.nheads * PN d) ≤ d.nc * (d.nheads * PN d) := Nat.mul_le_mul_right _ (by
      have := lc_lt hd hk; rw [hlc] at this; omega)
    have := (st_i32_PN hd); omega
  have hhPN : h * PN d < 2 ^ 31 := by
    have h1 : h * PN d ≤ d.nheads * PN d := Nat.mul_le_mul_right _ hh.le
    omega
  -- names for the tile's row and column index vectors
  generalize (bc (r3.item * (IntV.ofNat BM : I32) + IntV.ofInt 0) + tl.arange 0 BM : Tensor [BM] I32) = offs_m at hom ⊢
  have hon : ∀ jj : Fin BN, (((bc (r4.item * (IntV.ofNat BN : I32)) : Tensor [BN] I32) + tl.arange 0 BN :
      Tensor [BN] I32).get1 jj).toInt = (colOf pn jj : Int) := by
    have hbn' : (r4.item * (IntV.ofNat BN : I32)).toInt = ((pn * BN : Nat) : Int) :=
      IntV.mul_nat hpnv (IntV.I32.toInt_ofNat (by norm_num [BN])) (by simp only [BN] at *; omega)
    intro jj
    have := IntV.I32.toInt_sadd_arange (n := BN) hbn' (by simp only [BN] at *; omega) jj
    refine this.trans ?_; unfold colOf; push_cast; ring
  generalize ((bc (r4.item * (IntV.ofNat BN : I32)) : Tensor [BN] I32) + tl.arange 0 BN : Tensor [BN] I32) = offs_n at hon ⊢
  -- phase A: the state term `acc₀` (lines 330-361)
  have homw : ∀ ii : Fin BM, ((widenN offs_m).get1 ii).toInt = (rowOf d k pm ii : Int) :=
    fun ii => (widenN_toInt offs_m ii).trans (hom ii)
  have hlend := lend_le hd hk
  have hg := grp_lt hd hh
  have hcT : (IntV.ofNat d.cT : I32).toInt = (d.cT : Int) := IntV.I32.toInt_ofNat hcT31
  have hone : (IntV.ofNat 1 : I32).toInt = ((1 : Nat) : Int) := IntV.I32.toInt_ofNat (by norm_num)
  have hNv : (IntV.ofNat d.dstate : I32).toInt = (d.dstate : Int) := IntV.I32.toInt_ofNat hN31
  have hkd' : ∀ n : Fin 128, ((tl.arange 0 128 : Tensor [128] I32).get1 n).toInt = (n.val : Int) :=
    fun n => IntV.I32.toInt_tl_arange (n := 128) (by have := hd.bsd_le; omega) n
  have hCfit : (lend d k - 1) * d.cT + (d.dstate - 1) * 1 < 2 ^ (32 - 1) := by
    have h1 : (lend d k - 1) * d.cT ≤ (2 * d.chunk + 64) * d.cT :=
      Nat.mul_le_mul_right _ (by omega)
    have := hd.c_off; have := hd.N_le; omega
  have hClen : lend d k = 0 ∨ d.dstate = 0 ∨
      lc d k * d.chunk * d.cT + grp d h * d.dstate + (lend d k - 1) * d.cT + (d.dstate - 1) * 1 < d.C.len := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · exact Or.inl h0
    refine Or.inr (Or.inr ?_)
    have e1 : (lc d k * d.chunk + (lend d k - 1)) * d.cT ≤ (d.seqlen - 1) * d.cT :=
      Nat.mul_le_mul_right _ (by omega)
    have e1' : (lc d k * d.chunk + (lend d k - 1)) * d.cT =
        lc d k * d.chunk * d.cT + (lend d k - 1) * d.cT := Nat.add_mul _ _ _
    have e2 : (grp d h + 1) * d.dstate ≤ d.ngroups * d.dstate := grp_mul_le hd hh d.dstate
    have e2' : (grp d h + 1) * d.dstate = grp d h * d.dstate + d.dstate := by rw [Nat.add_mul, Nat.one_mul]
    have := (C_len hd)
    have := hd.dstate_pos
    omega
  -- the `[BSD, BN]` tile of the state
  have hdsv : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := by decide
  have hP31' : d.headdim < 2 ^ 31 := P_lt31 hd
  have hPv : (IntV.ofNat d.headdim : I32).toInt = (d.headdim : Int) := IntV.I32.toInt_ofNat hP31'
  have hSfit0 : (d.dstate - 1) * 1 < 2 ^ (32 - 1) := by omega
  have hSfit1 : (d.headdim - 1) * d.dstate < 2 ^ (32 - 1) := by
    have : (d.headdim - 1) * d.dstate ≤ d.headdim * d.dstate := Nat.mul_le_mul_right _ (by omega)
    have hPN31' : d.headdim * d.dstate < 2 ^ 31 := by unfold PN at hPN31; exact hPN31
    omega
  have hSfit : (d.dstate - 1) * 1 + (d.headdim - 1) * d.dstate < 2 ^ (32 - 1) := by
    have : (d.headdim - 1) * d.dstate + d.dstate ≤ d.headdim * d.dstate := by
      have := hd.headdim_pos
      exact le_of_eq (by rw [← Nat.succ_mul]; congr 1; omega)
    have hPN31' : d.headdim * d.dstate < 2 ^ 31 := by unfold PN at hPN31; exact hPN31
    have := hd.dstate_pos
    omega
  have hSlen : d.dstate = 0 ∨ d.headdim = 0 ∨ stBase d false (lc d k) 0 h + (d.dstate - 1) * 1 +
      (d.headdim - 1) * d.dstate < (stBuf d false).len :=
    Or.inr (Or.inr (st_len hd hh (fun _ => lc_lt hd hk) (fun h' => absurd h' (by simp))))
  have hu : ∀ ii : Fin BM, RowOk d k pm ii → (d.hasInit && fromInit d (tokOf d k pm ii)) = false := by
    intro ii _; simp [hN]
  refine safe_convert (fun _ => exists_conv_f32_bf16 _ _) (fun z hz => ?_)
  have hz0 : ∀ i j, z.get2 i j = FloatV.ofPat 0 := fun i j =>
    convRel_zf32 (by have := hz (i, j, ()); simp only [tl.full] at this; exact this)
  refine safe_load_tileAt d.C (e := lc d k * d.chunk * d.cT + grp d h * d.dstate) (s0 := d.cT) (s1 := 1)
    (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun n : Fin 128 => n.val) (M := lend d k)
    (N := d.dstate) ?_ ?_ ?_ hvC ?_ fun vC hv1 hv2 => ?_
  · refine Tile2.ptr_lane_on (d := .bf16) d.C ?_ (ρ := fun i : Fin BM => rowOf d k pm i)
      (κ := fun n : Fin 128 => n.val) hom hkd' hcT hone hCfit
    rw [hlc]
    exact (ptr_b d.C hpb hpc hg6 hTcT hcs31 hcT31 hN31 hgN (by omega) hkcsT)
  · exact maskAt_gen homw hkd' hlimv hNv
  · exact hClen
  · exact tile_C_R hd hlend.2 hg le_rfl _ _
  refine safe_load_tileAt (stBuf d false) (e := stBase d false (lc d k) 0 h) (s0 := 1) (s1 := d.dstate)
    (ρ := fun n : Fin 128 => n.val) (κ := fun jj : Fin BN => colOf pn jj) (M := d.dstate)
    (N := d.headdim) ?_ ?_ ?_ (stBuf_valid hvst hvin false (fun h' => absurd h' (by simp))) ?_
    fun vS hS1 hS2 => ?_
  · refine Tile2.ptr_lane_sum_swap_of_on (stBuf d false) ?_
      (fun i j hi => Tile2.colMul_toInt_on hkd' hdsv hSfit0 i j hi)
      (fun i j hj => Tile2.rowMul_toInt_on hon hNv hSfit1 i j hj) hSfit
    simp only [stBuf, stBase, Bool.false_eq_true, ite_false]
    rw [hlc]
    exact ptr_s d.states hpb hpc hphv (by have := hd.st_i32; have := st_i32_PN hd; omega) hHPN hPN31 hhPN hkHPN
  · exact maskAt_gen hkd' hon hNv hPv
  · exact hSlen
  · exact tile_st_R hd false (fun h' => absurd h' (by simp))
      (fun _ => lc_lt hd hk) (fun h' => absurd h' (by simp)) hh _ _
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun b1 hb1 => ?_)
  refine safe_dot (dev.dotTotal _ _ _) (fun rr hrr => ?_)
  refine safe_mul (fun acc hacc => ?_)
  have hA : APost d init k pm pn h acc := by
    intro hV ii jj hri hcj
    have hrow : lo d k ≤ rowOf d k pm ii ∧ rowOf d k pm ii < lend d k := ⟨by unfold rowOf; omega, hri⟩
    obtain ⟨ht, hchk, -, -⟩ := tok_of_row hd hk hrow
    have ht' : tokOf d k pm ii < d.seqlen := ht
    have hchk' : chk d (tokOf d k pm ii) = lc d k := hchk
    have hrow' : rowOf d k pm ii < lend d k := hri
    refine accA_fact (P := E.P) dev.dotAcc hd hV ht' hh hcj (hbs := hb) ?hsc hrr ?_ ?_ (hacc (ii, jj, ()))
    · -- the scale of the state term
      have hT' : tokOf d k pm ii < d.seqlen := ht
      have hmod' : tokOf d k pm ii % d.chunk = rowOf d k pm ii := by
        have := (tok_of_row hd hk hrow).2.2.1; exact this
      have hchk'' : chk d (tokOf d k pm ii) = k := by rw [hchk', hlc]
      obtain ⟨a, hra, hav⟩ := hdAm ii hri
      have hcond : (sm.eq (bc v.item)).get1 ii =
          decide (reqOf d (tokOf d k pm ii) = prevReq d k) := by
        show IntV.eq (sm.get1 ii) v.item = _
        rw [IntV.eq_eq, hsm ii hri, hprev, IntV.I32.toInt_ofNat (reqOf_lt hd _),
          IntV.I32.toInt_ofNat (by unfold prevReq; split_ifs; exact reqOf_lt hd _; norm_num)]
        simp
      refine scale_noinit (P := E.P) dev.expAcc hd hV hN hT' hh (p := 0) hd.headdim_pos
        (a := a) (e0 := ex.get1 ii) ?_ ?_ ?_
      · rw [hchk'', hmod']; rw [hlc] at hra; exact hra
      · have := hex (ii, ()); rw [← hav]; exact this
      · show (if (sm.eq (bc v.item)).get (ii, ()) = true then ex.get (ii, ()) else
          (bc zf32 : Tensor [BM] F32).get (ii, ())) = _
        have hc2 : (sm.eq (bc v.item)).get (ii, ()) = decide (reqOf d (tokOf d k pm ii) = prevReq d k) :=
          hcond
        rw [hc2]
        have hf := fromInit_noinit hd hT'
        rw [hchk''] at hf
        by_cases hq : reqOf d (tokOf d k pm ii) = prevReq d k
        · have : ¬ fromInit d (tokOf d k pm ii) = true := fun h' => (hf.mp h') hq.symm
          simp [hq, this]
          rfl
        · have : fromInit d (tokOf d k pm ii) = true := hf.mpr (fun h' => hq h'.symm)
          simp [hq, this]
          rfl
    · intro n
      have e : cIdx d (tokOf d k pm ii) (grp d h) n =
          lc d k * d.chunk * d.cT + grp d h * d.dstate + rowOf d k pm ii * d.cT + n * 1 := by
        unfold cIdx tokOf; ring
      refine ⟨fun hn => ?_, fun hn => ?_⟩
      · rw [e]; exact hv1 ii n hrow' hn
      · exact (hv2 ii n (by omega) z rfl).trans (hz0 ii n)
    · intro n
      refine ⟨vS.get2 n jj, ?_, fun hn => ?_, fun hn => ?_⟩
      · exact hb1 (n, jj, ())
      · have e : stSrc d (tokOf d k pm ii) h (colOf pn jj) n =
            (stBuf d false).ptr ((stBase d false (lc d k) 0 h + n * 1 + colOf pn jj * d.dstate : Nat) : Int) := by
          unfold stSrc
          rw [hu ii hri, hchk']
          simp only [stBase, Bool.false_eq_true, ite_false]; congr 2; ring
        rw [e]; exact hS1 n jj hn hcj
      · exact hS2 n jj (by omega) (bc zf32) rfl
  -- phase B: the loop over the chunk's tokens (line 397)
  have hlo0n : (IntV.ofInt 0 : I32).toInt = 0 := IntV.toInt_ofInt_zero
  have hcoK : (IntV.ofInt 0 : I32).toInt = (lo d k : Int) := by rw [hlo]; exact hlo0n
  have hone' : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := by decide
  have hcsw : ((IntV.cast (IntV.ofNat d.chunk : I32) : IntV true 64)).toInt = (d.chunk : Int) := by
    rw [IntV.toInt_cast _ (by norm_num)]; exact IntV.I32.toInt_ofNat hcs31
  have hok : ∀ l : Fin BK, ((tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32).get1 l).toInt =
      ((lo d k + l : Nat) : Int) := fun l => by
    have h1 := IntV.I32.toInt_tl_arange (n := BK) (by norm_num [BK]) l
    have h2 := l.isLt
    show ((tl.arange 0 BK).get1 l + (IntV.ofInt 0 : I32)).toInt = _
    rw [show lo d k + (l : Nat) = (l : Nat) + lo d k by ring]
    exact IntV.add_nat h1 hcoK (by have h3 := l.isLt; rw [hlo]; simp only [BK] at h3 ⊢; omega)
  refine loop_none S ?C ?hhi ?hst0 (hkont := fun t hB => ?_)
  rotate_right
  have hlend := lend_le hd hk
  have hcsp := cs_pos hd
  have hcs14 := hd.cs_le
  have hlo' := lo_lt hd hk
  have hP256 := P_small hd
  have hw : 32 ≤ 64 := by norm_num
  have hpow : 2 ^ 31 ≤ 2 ^ (64 - 1) := Nat.pow_le_pow_right (by norm_num) (by omega)
  have hpmB : BM * pm < d.chunk := by
    unfold nmt at hpm; simp only [BM] at *; omega
  have hpnB : BN * pn < d.headdim + 64 := by
    unfold npn at hpn; simp only [BN] at *; omega
  have hone : (IntV.ofNat 1 : I32).toInt = ((1 : Nat) : Int) := IntV.I32.toInt_ofNat (by norm_num)
  have hoo := hom
  have hnn := hon
  -- `D[h]`
  have hhD : h < d.D.len := lt_of_lt_of_le hh (D_len hd)
  have hDp : d.D.ptr 0 + (tl.program_id ((launch d).ctx i) 2) * (IntV.ofInt 1 : I32) = d.D.ptr (h : Int) := by
    have : ((tl.program_id ((launch d).ctx i) 2) * (IntV.ofInt 1 : I32)).toInt = ((h * 1 : Nat) : Int) :=
      IntV.mul_nat hphv (by decide) (show h * 1 < 2 ^ (32 - 1) by have := hd.grid_z; omega)
    show (d.D.ptr 0).offset _ = _
    rw [Buf.ptr_offset, this]; congr 1; push_cast; ring
  obtain ⟨D0, hD0⟩ := d.D.read_some hvD hhD
  refine safe_load1 (p := d.D.ptr 0 + (tl.program_id ((launch d).ctx i) 2) * (IntV.ofInt 1 : I32)) (v0 := D0)
    (by rw [hDp]; exact hD0)
    (by rw [hDp]; exact ((d.D.span_sub_elems (S := DElems d) (j := h) ⟨h, hh, rfl⟩).trans
      (elems_R (b := d.D) (S := DElems d) (E := DElems d) (subset_refl _) hd.out_D_disj))) ?_
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun Dc hDc => ?_)
  -- the residual `x` tile
  refine safe_convert (fun _ => exists_conv_f32_bf16 _ _) (fun z hz => ?_)
  have hz0 : ∀ i j, z.get2 i j = FloatV.ofPat 0 := fun i j =>
    convRel_zf32 (by have := hz (i, j, ()); simp only [tl.full] at this; exact this)
  have hxTv : (IntV.ofNat d.xT : I32).toInt = (d.xT : Int) := by
    refine IntV.I32.toInt_ofNat ?_
    have := hd.x_off; have : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
    omega
  have hPv : (IntV.ofNat d.headdim : I32).toInt = (d.headdim : Int) := IntV.I32.toInt_ofNat (by omega)
  have hxfit : (lend d k - 1) * d.xT + (d.headdim - 1) * 1 < 2 ^ (32 - 1) := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · rw [h0]; simp only [Nat.zero_sub, Nat.zero_mul]; omega
    have h1 : lend d k * d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.mul_le_mul_right _ (by omega)
    have e : (lend d k - 1) * d.xT + d.xT = lend d k * d.xT := by
      rw [← Nat.succ_mul]; congr 1; omega
    have := hd.x_off; have := hd.xT_ge
    have h3 : d.headdim ≤ d.nheads * d.headdim := Nat.le_mul_of_pos_left _ hd.nheads_pos
    have := hd.headdim_pos
    omega
  have hxlen : lend d k = 0 ∨ d.headdim = 0 ∨
      xIdx d (lc d k * d.chunk) h 0 + (lend d k - 1) * d.xT + (d.headdim - 1) * 1 < d.x.len := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · exact Or.inl h0
    · exact Or.inr (Or.inr (x_tile_len hd hk hh h0))
  refine safe_load_tileAt d.x (e := xIdx d (lc d k * d.chunk) h 0) (s0 := d.xT) (s1 := 1)
    (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
    (M := lend d k) (N := d.headdim) ?_ ?_ ?_ hvx ?_ fun xr0 hx1 hx2 => ?_
  · refine Tile2.ptr_lane_on (d := .bf16) d.x ?_ (rows := offs_m) (cols := offs_n)
      (a0 := (IntV.ofNat d.xT : I32)) (a1 := (IntV.ofNat 1 : I32))
      (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
      (M := lend d k) (N := d.headdim) hom hon hxTv hone hxfit
    have hxT31 : d.seqlen * d.xT < 2 ^ 31 := hd.x_arg
    have hxT : d.xT < 2 ^ 31 := by
      have : d.xT ≤ d.seqlen * d.xT := Nat.le_mul_of_pos_left _ (T_pos hd)
      omega
    have hhP : h * d.headdim < 2 ^ 31 := by
      have := hd.xT_ge; have : h * d.headdim ≤ d.nheads * d.headdim := Nat.mul_le_mul_right _ hh.le
      have := hd.x_off
      have : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
      omega
    have hkx : k * d.chunk * d.xT < 2 ^ 31 := by
      have : k * d.chunk * d.xT ≤ d.seqlen * d.xT := Nat.mul_le_mul_right _ hkcs.le
      omega
    rw [ptr_b d.x hpb hpc hphv hxT31 hcs31 hxT (P_lt31 hd) hhP (by omega) hkx]
    congr 1; unfold xIdx; rw [hlc]; push_cast; ring
  · exact maskAt_gen (fun ii => (widenN_toInt offs_m ii).trans (hom ii)) hon hlimv hPv
  · exact hxlen
  · exact tile_x_R hd hlend.2 hh le_rfl _ _
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun xr hxr => ?_)
  refine safe_mul (fun xDm hxDm => ?_)
  refine safe_addc (fun accF hma => ?_)
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun out16 ho => ?_)
  refine safe_last ?_
  have hHP31 : d.nheads * d.headdim < 2 ^ 31 := by
    have := hd.out_off
    have : d.nheads * d.headdim ≤ (2 * d.chunk + 64) * (d.nheads * d.headdim) := Nat.le_mul_of_pos_left _ (by omega)
    omega
  have hHPv : (IntV.ofNat (d.nheads * d.headdim) : I32).toInt = ((d.nheads * d.headdim : Nat) : Int) :=
    IntV.I32.toInt_ofNat hHP31
  have hPHP : d.headdim ≤ d.nheads * d.headdim := Nat.le_mul_of_pos_left _ hd.nheads_pos
  have hofit0 : (lend d k - 1) * (d.nheads * d.headdim) + (d.headdim - 1) * 1 < 2 ^ (32 - 1) := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · rw [h0]; simp only [Nat.zero_sub, Nat.zero_mul]; omega
    have h1 : lend d k * (d.nheads * d.headdim) ≤ (2 * d.chunk + 64) * (d.nheads * d.headdim) :=
      Nat.mul_le_mul_right _ (by omega)
    have e : (lend d k - 1) * (d.nheads * d.headdim) + d.nheads * d.headdim = lend d k * (d.nheads * d.headdim) := by
      rw [← Nat.succ_mul]; congr 1; omega
    have := hd.out_off; have := hd.headdim_pos
    omega
  have hofit1 : (lend d k - 1) * (d.nheads * d.headdim) < 2 ^ (32 - 1) := by omega
  have hofit2 : (d.headdim - 1) * 1 < 2 ^ (32 - 1) := by omega
  have houtlen : lend d k = 0 ∨ d.headdim = 0 ∨ lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim +
      (lend d k - 1) * (d.nheads * d.headdim) + (d.headdim - 1) * 1 < d.out.len := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · exact Or.inl h0
    refine Or.inr (Or.inr ?_)
    have e1 : (lc d k * d.chunk + (lend d k - 1)) * (d.nheads * d.headdim) ≤ (d.seqlen - 1) * (d.nheads * d.headdim) := 
      Nat.mul_le_mul_right _ (by omega)
    have e1' : (lc d k * d.chunk + (lend d k - 1)) * (d.nheads * d.headdim) =
        lc d k * d.chunk * (d.nheads * d.headdim) + (lend d k - 1) * (d.nheads * d.headdim) := Nat.add_mul _ _ _
    have e2 : (h + 1) * d.headdim ≤ d.nheads * d.headdim := Nat.mul_le_mul_right _ hh
    have e2' : (h + 1) * d.headdim = h * d.headdim + d.headdim := by rw [Nat.add_mul, Nat.one_mul]
    have e3 : (d.seqlen - 1) * (d.nheads * d.headdim) + d.nheads * d.headdim = d.seqlen * (d.nheads * d.headdim) := by
      rw [← Nat.succ_mul]; congr 1; have := T_pos hd; omega
    have := (out_len hd); have := hd.headdim_pos
    omega
  refine safe_store_tileAt d.out (e := lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim) (s0 := d.nheads * d.headdim)
    (s1 := 1) (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
    (M := lend d k) (N := d.headdim) ?_ ?_ ?_ ?_ ?_ ?_ hvout (subset_refl _) fun m' hread hframe hpres => ?_
  · refine Tile2.ptr_lane_sum_of_on (d := .bf16) d.out ?_
      (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
      (M := lend d k) (N := d.headdim) (s0 := d.nheads * d.headdim) (s1 := 1)
      (fun i j hi => Tile2.mulCol_toInt_on hoo hHPv hofit1 i j hi)
      (fun i j hj => Tile2.rowMul_toInt_on hnn hone hofit2 i j hj) hofit0
    have hout31 : d.seqlen * (d.nheads * d.headdim) < 2 ^ 31 := hd.out_arg
    have hHP : d.nheads * d.headdim < 2 ^ 31 := by
      have : d.nheads * d.headdim ≤ d.seqlen * (d.nheads * d.headdim) := Nat.le_mul_of_pos_left _ (T_pos hd)
      omega
    have hhP : h * d.headdim < 2 ^ 31 := by
      have : h * d.headdim ≤ d.nheads * d.headdim := Nat.mul_le_mul_right _ hh.le
      omega
    have hko : k * d.chunk * (d.nheads * d.headdim) < 2 ^ 31 := by
      have : k * d.chunk * (d.nheads * d.headdim) ≤ d.seqlen * (d.nheads * d.headdim) :=
        Nat.mul_le_mul_right _ hkcs.le
      omega
    rw [ptr_b d.out hpb hpc hphv hout31 hcs31 hHP (P_lt31 hd) hhP (by omega) hko]
    congr 1; rw [hlc]
  · exact maskAt_gen (fun ii => (widenN_toInt offs_m ii).trans (hom ii)) hnn hlimv hPv
  · exact houtlen
  · exact Tile2.inj_rowMajor (by norm_num) (by omega)
  · intro i i' _ _ h'; exact Fin.ext (by unfold rowOf at h'; omega)
  · intro j j' _ _ h'; exact Fin.ext (by unfold colOf at h'; omega)
  refine safe_ret ?_
  intro ii jj hii hjj hri hcj
  have hrow : lo d k ≤ rowOf d k pm ii ∧ rowOf d k pm ii < lend d k :=
    ⟨by unfold rowOf; omega, hri⟩
  have ht' : tokOf d k pm ii < d.seqlen := (tok_of_row hd hk hrow).1
  have hidx : lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim + rowOf d k pm ii * (d.nheads * d.headdim) +
      colOf pn jj * 1 = outIdx d (tokOf d k pm ii) h (colOf pn jj) := by
    unfold outIdx tokOf; ring
  refine ⟨out16.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩, ?_, fun hV => ?_⟩
  · unfold rdB
    rw [← hidx]
    exact hread ⟨ii, hii⟩ ⟨jj, hjj⟩ hri hcj
  · have hx0 : init.read .bf16 (d.x.ptr (xIdx d (tokOf d k pm ii) h (colOf pn jj) : Int)).addr =
        some (xr0.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) := by
      have e : xIdx d (lc d k * d.chunk) h 0 + rowOf d k pm ii * d.xT + colOf pn jj * 1 =
          xIdx d (tokOf d k pm ii) h (colOf pn jj) := by unfold xIdx tokOf; ring
      rw [← e]; exact hx1 ⟨ii, hii⟩ ⟨jj, hjj⟩ hri hcj
    refine final_fact hd hV ht' hh hcj (acc := t.1.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) (D := Dc.item)
      (xr := xr.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) (r := accF.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩)
      (hB hV ⟨ii, hii⟩ ⟨jj, hjj⟩ hri hcj) hD0 (hDc ()) hx0 (hxr (⟨ii, hii⟩, ⟨jj, hjj⟩, ()))
      (m := xDm.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) (hxDm (⟨ii, hii⟩, ⟨jj, hjj⟩, ()))
      (hma (⟨ii, hii⟩, ⟨jj, hjj⟩, ())) (ho (⟨ii, hii⟩, ⟨jj, hjj⟩, ()))

  case C => exact ⟨by norm_num, hom, hon, hok, widenN_toInt, hcsw, hlimv, hdAm⟩
  case hhi =>
    have h1 : (r3.item + IntV.ofInt 1).toInt = ((pm + 1 : Nat) : Int) :=
      IntV.add_nat hpmv (by simpa using IntV.toInt_ofInt_one (w := 32) (by norm_num))
        (by simp only [BM] at *; omega)
    have h2 := IntV.mul_nat h1 (IntV.I32.toInt_ofNat (n := BM) (by norm_num [BM]))
      (show (pm + 1) * BM < 2 ^ (32 - 1) by simp only [BM] at *; omega)
    have hkm : (IntV.cast ((r3.item + IntV.ofInt 1) * (IntV.ofNat BM : I32)) : I64).toInt =
        ((BM * (pm + 1) : Nat) : Int) := by
      rw [cast_val h2]; push_cast; ring
    have e : ∀ a b : I64, (tl.iminimum (Tensor.scalar a) (Tensor.scalar b)).item = IntV.min a b :=
      fun _ _ => rfl
    rw [e, IntV.toInt_min, hkm, hlimv]; push_cast; rfl
  case hst0 =>
    have hcsv' : (IntV.ofNat d.chunk : I32).toInt = (d.chunk : Int) := hcsv
    have hxTv : (IntV.ofNat d.xT : I32).toInt = (d.xT : Int) := by
      refine IntV.I32.toInt_ofNat ?_
      have := hd.x_off; have : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
      omega
    have hok' : ∀ l : Fin BK, ((tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32).get1 l).toInt =
        ((lo d k + BK * 0 + l : Nat) : Int) := fun l => by simpa using hok l
    have hlt1 : ∀ l : Fin BK, (lo d k + l) * 1 < 2 ^ (32 - 1) := by
      intro l; have := l.isLt; have := hlo; simp only [BK] at *; omega
    have hm : ∀ l : Fin BK, (((tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32) *
        (bc (IntV.ofInt 1 : I32) : Tensor [BK] I32)).get (l, ())).toInt = (((lo d k + l) * 1 : Nat) : Int) := fun l => by
      have := Tensor.get1_muls (tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32) (IntV.ofInt 1 : I32) l
      rw [show ((tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32) *
          (bc (IntV.ofInt 1 : I32) : Tensor [BK] I32)).get (l, ()) =
        ((tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32).get1 l) * (IntV.ofInt 1 : I32) from rfl]
      exact IntV.mul_nat (hok l) hone' (hlt1 l)
    have hkc : k * d.chunk < 2 ^ 31 := by omega
    refine ⟨rfl, ?_, ?_, ?_, ?_, ?_⟩
    · intro ii l hrow
      refine Tile2.ptr_lane_on (d := .f32) d.cb ?_ (rows := offs_m)
        (cols := (tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32))
        (a0 := (IntV.ofNat d.chunk : I32)) (a1 := (IntV.ofNat 1 : I32))
        (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun l : Fin BK => lo d k + BK * 0 + l)
        (M := d.chunk) (N := lo d k + BK) hom hok' hcsv' hone
        (by have : (d.chunk - 1) * d.chunk ≤ 2 ^ 14 * 2 ^ 14 := Nat.mul_le_mul (by omega) hcs14
            simp only [BK] at *; omega) ii l hrow (by simp only [BK]; omega)
      have hcbA : d.nc * (d.ngroups * (d.chunk * d.chunk)) < 2 ^ 31 := hd.cb_i32
      have hGcs : d.ngroups * (d.chunk * d.chunk) < 2 ^ 31 := by
        have : d.ngroups * (d.chunk * d.chunk) ≤ d.nc * (d.ngroups * (d.chunk * d.chunk)) := Nat.le_mul_of_pos_left _ hnc1
        omega
      have hcs2 : d.chunk * d.chunk < 2 ^ 31 := by
        have : d.chunk * d.chunk ≤ d.ngroups * (d.chunk * d.chunk) := Nat.le_mul_of_pos_left _ hd.groups_pos
        omega
      have hgc : grp d h * (d.chunk * d.chunk) < 2 ^ 31 := by
        have : grp d h * (d.chunk * d.chunk) ≤ d.ngroups * (d.chunk * d.chunk) :=
          Nat.mul_le_mul_right _ (grp_lt hd hh).le
        omega
      have hkc' : k * (d.ngroups * (d.chunk * d.chunk)) < 2 ^ 31 := by
        have : k * (d.ngroups * (d.chunk * d.chunk)) ≤ d.nc * (d.ngroups * (d.chunk * d.chunk)) :=
          Nat.mul_le_mul_right _ (by have := lc_lt hd hk; rw [hlc] at this; omega)
        omega
      rw [ptr_a d.cb hpb hpc hg5 hcbA hGcs hcs2 hgc hkc']
      congr 1; unfold cbIdx; rw [hlc]; push_cast; ring
    · intro l jj hj
      refine Tile2.ptr_lane_on (d := .bf16) d.x ?_
        (rows := (tl.arange 0 BK + (bc (IntV.ofInt 0 : I32) : Tensor [BK] I32) : Tensor [BK] I32)) (cols := offs_n)
        (a0 := (IntV.ofNat d.xT : I32)) (a1 := (IntV.ofNat 1 : I32))
        (ρ := fun l : Fin BK => lo d k + BK * 0 + l) (κ := fun jj : Fin BN => colOf pn jj)
        (M := lo d k + BK) (N := d.headdim) hok' hon hxTv hone ?_ l jj (by simp only [BK]; omega) hj
      · have hxT31 : d.seqlen * d.xT < 2 ^ 31 := hd.x_arg
        have hxT : d.xT < 2 ^ 31 := by
          have : d.xT ≤ d.seqlen * d.xT := Nat.le_mul_of_pos_left _ hT1
          omega
        have hhP : h * d.headdim < 2 ^ 31 := by
          have := hd.xT_ge; have : h * d.headdim ≤ d.nheads * d.headdim := Nat.mul_le_mul_right _ hh.le
          have := hd.x_off
          have : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
          omega
        have hkx : k * d.chunk * d.xT < 2 ^ 31 := by
          have : k * d.chunk * d.xT ≤ d.seqlen * d.xT := Nat.mul_le_mul_right _ hkcs'
          omega
        rw [ptr_b d.x hpb hpc hphv hxT31 hcs31 hxT (P_lt31 hd) hhP (by omega) hkx]
        congr 1; unfold xIdx; rw [hlc]; push_cast; ring
      · have h1 : (lo d k + BK) * d.xT ≤ (2 * d.chunk + 64) * d.xT :=
          Nat.mul_le_mul_right _ (by simp only [BK]; omega)
        have e : (lo d k + BK - 1) * d.xT + d.xT = (lo d k + BK) * d.xT := by
          rw [← Nat.succ_mul]; congr 1
        have := hd.x_off
        have h3 : d.headdim ≤ d.nheads * d.headdim := Nat.le_mul_of_pos_left _ hd.nheads_pos
        have := hd.xT_ge
        have := hd.headdim_pos
        omega
    · intro l
      show Ptr.offset _ _ = _
      rw [ptr_a d.dt hpb hpc hphv hHnc hcs31 hnccs hh_nc hkc, Buf.ptr_offset, hm l]
      congr 1; unfold dtIdx; rw [hlc]; push_cast; ring
    · intro l
      show Ptr.offset _ _ = _
      rw [ptr_a d.dA hpb hpc hphv hHnc hcs31 hnccs hh_nc hkc, Buf.ptr_offset, hm l]
      congr 1; unfold dtIdx; rw [hlc]; push_cast; ring
    · intro hV ii jj hri hcj
      obtain ⟨hfin, h1, h2⟩ := hA hV ii jj hri hcj
      exact loop_init (lTok_tile hd hk hri) hfin h1 h2

set_option maxHeartbeats 16000000 in
/-- **The signature `gen__chunk_scan_fwd_kernel_some_16`**: one program is safe on its tile. -/
theorem safe_some_16 {E : Env} {d : Inst} {init : Mem} (hd : d.ok) (hpre : Pre d init) (dev : Dev E)
    (hN : d.hasInit = true) (hb : d.BSD = 16) {i k pm pn h : Nat} (hi : i < gx d * d.nmeta * d.nheads)
    (hkd : kOf d i = k) (hpmd : pmOf d i = pm) (hpnd : pnOf d i = pn) (hhd : hOf d i = h) :
    Safe E (R d) (Wt d k pm pn h) (fun _ m => Qt d init k pm pn h m) init
      ((model d).body ((launch d).ctx i)) := by
  obtain ⟨hk, hh, hpm, hpn, ha⟩ := decode_lt hd hi
  rw [hkd] at hk; rw [hhd] at hh; rw [hpmd] at hpm; rw [hpnd] at hpn
  have S : Std d init E k pm pn h := std_of_pre hd hpre dev hk hpm hpn hh
  have Sf := S
  have pid1 : tl.program_id ((launch d).ctx i) 1 = IntV.ofNat k := by rw [pid1_eq, hkd]
  have pid2 : tl.program_id ((launch d).ctx i) 2 = IntV.ofNat h := by rw [pid2_eq, hhd]
  obtain ⟨-, hvcb, hvx, hvdt, hvdA, hvseq, hvC, hvst, hvD, hvin, hvci, hvco, hvout, hmeta, hcb0, -, -, -, -, -⟩ := Sf
  simp only [model, hN, Bool.false_eq_true, ite_false, ite_true,
    Translated.Claims.SsdChunkScan._chunk_scan_fwd_kernel]
  simp only [hb, Translated.Claims.SsdChunkScan.gen__chunk_scan_fwd_kernel_some_16, ofInt64_I32, ofInt63_I32, ofInt64_I64, ofInt32_I64]
  have hk31 : k < 2 ^ 31 := by have := hd.nmeta_lt; omega
  have hh31 : h < 2 ^ 31 := by have := hd.grid_z; omega
  have hcs := cs_pos hd
  have hcs31 : d.chunk < 2 ^ 31 := by have := hd.cs_le; omega
  have hcs14 := hd.cs_le
  have hnpn := npn_pos hd
  have hhi : lc d k = hostIdx d k := by simp [lc, hN]
  have hlo' : lo d k = hostOff d k := by simp [lo, hN]
  -- `pid_c = pid_bc // 1`
  have hpbc : (IntV.cast (tl.program_id ((launch d).ctx i) 1) : I64).toInt = (k : Int) := by
    rw [pid1]; exact cast_val (IntV.I32.toInt_ofNat hk31)
  have hone64 : (IntV.ofInt 1 : I64).toInt = 1 := by
    rw [ofInt1_I64]; simp
  refine safe_idiv1 (by rw [hpbc]; positivity) (by rw [hone64]; norm_num) (fun r1 h1 => ?_)
  have hpc : r1.item.toInt = (k : Int) := by rw [h1, hpbc, hone64]; simp
  have hone64n : (IntV.ofInt 1 : I64).toInt = ((1 : Nat) : Int) := by
    rw [ofInt1_I64]; exact IntV.toInt_ofNat (by norm_num)
  have hpb : (IntV.cast (tl.program_id ((launch d).ctx i) 1) - r1.item * (IntV.ofInt 1 : I64)).toInt
      = 0 := by
    have h := mul64 hpc hone64n (by omega : k * 1 < 2 ^ 62)
    have := IntV.toInt_sub hpbc h (by simp only [IntV.SFits]; push_cast; constructor <;> omega)
    rw [this]; push_cast; ring
  -- the metadata of the logical chunk
  have hneg1 : (IntV.cast (IntV.ofInt (-1) : I32) : I64).toInt = -1 := toInt_cast_neg1
  have hmk1 : IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) r1.item = true := by
    rw [IntV.lt_eq, hneg1, hpc, decide_eq_true_eq]; omega
  refine safe_load_scalar d.chunk_indices (idx := k) (mk := IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) r1.item)
    (fun _ => Buf.ptr_zero_add_int d.chunk_indices hpc) (fun _ => by have := idx_len hd hN; omega) (hvci hN)
    (fun _ => elem_R (E := chunk_indicesElems d) ⟨k, hk, rfl⟩ (hd.out_chunk_indices_disj hN))
    (fun vci hci1 hci2 => ?_)
  have hci : vci.item = (IntV.ofNat (lc d k) : I32) := by
    have := hmeta.2.1 hN k hk
    rw [hci1 hmk1] at this
    rw [hhi]; exact Option.some.inj this
  refine safe_load_scalar d.chunk_offsets (idx := k) (mk := IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) r1.item)
    (fun _ => Buf.ptr_zero_add_int d.chunk_offsets hpc) (fun _ => by have := offs_len hd hN; omega) (hvco hN)
    (fun _ => elem_R (E := chunk_offsetsElems d) ⟨k, hk, rfl⟩ (hd.out_chunk_offsets_disj hN))
    (fun vco hco1 hco2 => ?_)
  have hco' : vco.item = (IntV.ofNat (lo d k) : I32) := by
    have := hmeta.2.2 hN k hk
    rw [hco1 hmk1] at this
    rw [hlo']; exact Option.some.inj this
  -- `num_pid_n`, `pid_m`, `pid_n`
  have hP31 := P_small hd
  have hnum : (IntV.ofNat d.headdim + (IntV.ofNat (BN - 1) : I32)).toInt = ((d.headdim + (BN - 1) : Nat) : Int) :=
    IntV.add_nat (IntV.I32.toInt_ofNat (by omega)) (IntV.I32.toInt_ofNat (by norm_num [BN]))
      (by simp only [BN]; omega)
  have hbn : (IntV.ofNat BN : I32).toInt = (BN : Int) := IntV.I32.toInt_ofNat (by norm_num [BN])
  refine safe_idiv1 (by rw [hnum]; positivity) (by rw [hbn]; norm_num [BN]) (fun r2 h2 => ?_)
  have hnp : r2.item.toInt = (npn d : Int) := by
    rw [h2, hnum, hbn]; unfold npn; simp only [BN]; omega
  have hp0 : (tl.program_id ((launch d).ctx i) 0).toInt = ((i % gx d : Nat) : Int) := by
    rw [pid0_eq]; exact IntV.I32.toInt_ofNat (by have := hd.grid_lt; have := Nat.mod_le i (gx d); omega)
  refine safe_idiv1 (by rw [hp0]; positivity) (by rw [hnp]; exact_mod_cast hnpn) (fun r3 h3 => ?_)
  have hpmv : r3.item.toInt = (pm : Int) := by
    rw [h3, hp0, hnp, ← hpmd]; unfold pmOf; exact (Int.natCast_ediv _ _).symm
  refine safe_irem1 (by rw [hp0]; positivity) (by rw [hnp]; exact_mod_cast hnpn) (fun r4 h4 => ?_)
  have hpnv : r4.item.toInt = (pn : Int) := by
    rw [h4, hp0, hnp, ← hpnd]; unfold pnOf; exact (Int.natCast_emod _ _).symm
  -- the group of the head, twice
  have hph : (tl.program_id ((launch d).ctx i) 2).toInt = (h : Int) := by
    rw [pid2]; exact IntV.I32.toInt_ofNat hh31
  have hrat : ratio d < 2 ^ 31 := by
    have := hd.grid_z; unfold ratio; have := Nat.div_le_self d.nheads d.ngroups; omega
  have hratv : (IntV.ofNat (ratio d) : I32).toInt = (ratio d : Int) := IntV.I32.toInt_ofNat hrat
  have hratp := ratio_pos hd
  refine safe_idiv1 (by rw [hph]; positivity) (by rw [hratv]; exact_mod_cast hratp) (fun r5 h5 => ?_)
  have hg5 : r5.item.toInt = (grp d h : Int) := by
    rw [h5, hph, hratv]; exact (Int.natCast_ediv _ _).symm
  refine safe_idiv1 (by rw [hph]; positivity) (by rw [hratv]; exact_mod_cast hratp) (fun r6 h6 => ?_)
  have hg6 : r6.item.toInt = (grp d h : Int) := by
    rw [h6, hph, hratv]; exact (Int.natCast_ediv _ _).symm
  -- name the scalars
  generalize (IntV.cast (tl.program_id ((launch d).ctx i) 1) - r1.item * (IntV.ofInt 1 : I64)) = pb at hpb ⊢
  generalize r1.item = pc at hpc ⊢
  generalize vci.item = ci at hci ⊢
  generalize vco.item = co at hco' ⊢
  generalize r3.item = pmv at hpmv ⊢
  generalize r4.item = pnv at hpnv ⊢
  generalize r5.item = gcb at hg5 ⊢
  generalize r6.item = gC at hg6 ⊢
  generalize tl.program_id ((launch d).ctx i) 2 = phv at hph ⊢
  -- sizes
  have hlend := lend_le hd hk
  have hlc31 := meta_lt hd hk
  have hlcs := lc_start_lt hd hk
  have hT31 : d.seqlen < 2 ^ 31 := by have := hd.T_ctx; omega
  have hcit : ci.toInt = (lc d k : Int) := by rw [hci]; exact IntV.I32.toInt_ofNat hlc31.1
  have hcsv : (IntV.ofNat d.chunk : I32).toInt = (d.chunk : Int) := IntV.I32.toInt_ofNat hcs31
  have hTv : (IntV.ofNat d.seqlen : I32).toInt = (d.seqlen : Int) := IntV.I32.toInt_ofNat hT31
  have hcics : (ci * (IntV.ofNat d.chunk : I32)).toInt = ((lc d k * d.chunk : Nat) : Int) :=
    IntV.mul_nat hcit hcsv (show lc d k * d.chunk < 2 ^ (32 - 1) by omega)
  have hlimv : ((tl.iminimum (Tensor.scalar (IntV.ofNat d.chunk : I32))
      (Tensor.scalar ((IntV.ofNat d.seqlen : I32) - ci * (IntV.ofNat d.chunk : I32)))).item).toInt =
      (lm d k : Int) := by
    have h2 : ((IntV.ofNat d.seqlen : I32) - ci * (IntV.ofNat d.chunk : I32)).toInt =
        ((d.seqlen - lc d k * d.chunk : Nat) : Int) :=
      IntV.sub_nat (x := d.seqlen) hTv hcics (by omega) (by omega)
    have e : ∀ a b : I32, (tl.iminimum (Tensor.scalar a) (Tensor.scalar b)).item = IntV.min a b :=
      fun _ _ => rfl
    rw [e, IntV.toInt_min, hcsv, h2]
    unfold lm; push_cast; rfl
  -- the pointers
  have hnc1 := nc_pos hd
  have hT1 := T_pos hd
  have hnc : lc d k < d.nc := lc_lt hd hk
  have hlcs' : lc d k * d.chunk ≤ d.seqlen := hlcs.le
  have hcT31 : d.cT < 2 ^ 31 := by
    have : d.cT ≤ d.seqlen * d.cT := Nat.le_mul_of_pos_left _ hT1
    have := hd.c_arg; omega
  have hgN : grp d h * d.dstate < 2 ^ 31 := by
    have h1 : (grp d h) * d.dstate ≤ d.ngroups * d.dstate := Nat.mul_le_mul_right _ (grp_lt hd hh).le
    have := hd.cT_ge; omega
  have hN31 : d.dstate < 2 ^ 31 := by have := hd.N_le; have := hd.bsd_le; omega
  have hHnc : d.nheads * (d.nc * d.chunk) < 2 ^ 31 := hd.dt_i32
  have hnccs : d.nc * d.chunk < 2 ^ 31 := by
    have : d.nc * d.chunk ≤ d.nheads * (d.nc * d.chunk) := Nat.le_mul_of_pos_left _ hd.nheads_pos
    omega
  have hh_nc : h * (d.nc * d.chunk) < 2 ^ 31 := by
    have : h * (d.nc * d.chunk) ≤ d.nheads * (d.nc * d.chunk) := Nat.mul_le_mul_right _ hh.le
    omega
  have hlc_cs : lc d k * d.chunk < 2 ^ 31 := by omega
  have hCP : d.C.ptr 0 + (pb * (IntV.ofNat (d.seqlen * d.cT) : I32).cast +
      IntV.cast (ci * (IntV.ofNat d.chunk : I32) * (IntV.ofNat d.cT : I32)) +
      IntV.cast (gC * (IntV.ofNat d.dstate : I32))) =
      d.C.ptr ((lc d k * d.chunk * d.cT + grp d h * d.dstate : Nat) : Int) :=
    ptr_b' d.C hpb hcit hg6 hd.c_arg hcs31 hcT31 hN31 hgN hlc_cs
      (by have : lc d k * d.chunk * d.cT ≤ d.seqlen * d.cT := Nat.mul_le_mul_right _ hlcs'
          have := hd.c_arg; omega)
  have hHPN : d.nheads * PN d < 2 ^ 31 := by
    have : d.nheads * PN d ≤ d.nc * (d.nheads * PN d) := Nat.le_mul_of_pos_left _ hnc1
    have := (st_i32_PN hd); omega
  have hPN31 : PN d < 2 ^ 31 := by
    have : PN d ≤ d.nheads * PN d := Nat.le_mul_of_pos_left _ hd.nheads_pos
    omega
  have hhPN : h * PN d < 2 ^ 31 := by
    have h1 : h * PN d ≤ d.nheads * PN d := Nat.mul_le_mul_right _ hh.le
    omega
  have hkHPN : lc d k * (d.nheads * PN d) < 2 ^ 31 := by
    have h1 : lc d k * (d.nheads * PN d) ≤ d.nc * (d.nheads * PN d) := Nat.mul_le_mul_right _ hnc.le
    have := (st_i32_PN hd); omega
  have hSP : d.states.ptr 0 + pb * (IntV.ofNat (d.nc * (d.nheads * PN d)) : I32).cast +
      ci * (IntV.ofNat (d.nheads * PN d) : I32) + phv * (IntV.ofNat (PN d) : I32) =
      d.states.ptr ((lc d k * (d.nheads * PN d) + h * PN d : Nat) : Int) :=
    ptr_s' d.states hpb hcit hph (by have := (st_i32_PN hd); omega) hHPN hPN31 hhPN hkHPN
  have hcbA : d.nc * (d.ngroups * (d.chunk * d.chunk)) < 2 ^ 31 := hd.cb_i32
  have hGcs : d.ngroups * (d.chunk * d.chunk) < 2 ^ 31 := by
    have : d.ngroups * (d.chunk * d.chunk) ≤ d.nc * (d.ngroups * (d.chunk * d.chunk)) := Nat.le_mul_of_pos_left _ hnc1
    omega
  have hcs2 : d.chunk * d.chunk < 2 ^ 31 := by
    have : d.chunk * d.chunk ≤ d.ngroups * (d.chunk * d.chunk) := Nat.le_mul_of_pos_left _ hd.groups_pos
    omega
  have hgc : grp d h * (d.chunk * d.chunk) < 2 ^ 31 := by
    have : grp d h * (d.chunk * d.chunk) ≤ d.ngroups * (d.chunk * d.chunk) :=
      Nat.mul_le_mul_right _ (grp_lt hd hh).le
    omega
  have hkc : lc d k * (d.ngroups * (d.chunk * d.chunk)) < 2 ^ 31 := by
    have : lc d k * (d.ngroups * (d.chunk * d.chunk)) ≤ d.nc * (d.ngroups * (d.chunk * d.chunk)) :=
      Nat.mul_le_mul_right _ hnc.le
    omega
  have hCBP : d.cb.ptr 0 + (pb * (IntV.ofNat (d.nc * (d.ngroups * (d.chunk * d.chunk))) : I32).cast +
      IntV.cast (ci * (IntV.ofNat (d.ngroups * (d.chunk * d.chunk)) : I32)) +
      IntV.cast (gcb * (IntV.ofNat (d.chunk * d.chunk) : I32))) =
      d.cb.ptr (cbIdx d (lc d k) (grp d h) 0 0 : Int) := by
    rw [ptr_a' d.cb hpb hcit hg5 hcbA hGcs hcs2 hgc hkc]
    congr 1; unfold cbIdx; push_cast; ring
  have hxT31 : d.seqlen * d.xT < 2 ^ 31 := hd.x_arg
  have hxT : d.xT < 2 ^ 31 := by
    have : d.xT ≤ d.seqlen * d.xT := Nat.le_mul_of_pos_left _ hT1
    omega
  have hhP : h * d.headdim < 2 ^ 31 := by
    have := hd.xT_ge; have : h * d.headdim ≤ d.nheads * d.headdim := Nat.mul_le_mul_right _ hh.le
    have := hd.x_off
    have : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
    omega
  have hXP : d.x.ptr 0 + (pb * (IntV.ofNat (d.seqlen * d.xT) : I32).cast +
      IntV.cast (ci * (IntV.ofNat d.chunk : I32) * (IntV.ofNat d.xT : I32)) +
      IntV.cast (phv * (IntV.ofNat d.headdim : I32))) =
      d.x.ptr (xIdx d (lc d k * d.chunk) h 0 : Int) := by
    rw [ptr_b' d.x hpb hcit hph hxT31 hcs31 hxT (P_lt31 hd) hhP hlc_cs
      (by have : lc d k * d.chunk * d.xT ≤ d.seqlen * d.xT := Nat.mul_le_mul_right _ hlcs'; omega)]
    congr 1
  have hDTP : d.dt.ptr 0 + (pb * (IntV.ofNat (d.nheads * (d.nc * d.chunk)) : I32).cast +
      IntV.cast (ci * (IntV.ofNat d.chunk : I32)) +
      IntV.cast (phv * (IntV.ofNat (d.nc * d.chunk) : I32))) =
      d.dt.ptr (dtIdx d h (lc d k) 0 : Int) := by
    rw [ptr_a' d.dt hpb hcit hph hHnc hcs31 hnccs hh_nc hlc_cs]
    congr 1; unfold dtIdx; push_cast; ring
  have hDAP : d.dA.ptr 0 + (pb * (IntV.ofNat (d.nheads * (d.nc * d.chunk)) : I32).cast +
      IntV.cast (ci * (IntV.ofNat d.chunk : I32)) +
      IntV.cast (phv * (IntV.ofNat (d.nc * d.chunk) : I32))) =
      d.dA.ptr (dtIdx d h (lc d k) 0 : Int) := by
    rw [ptr_a' d.dA hpb hcit hph hHnc hcs31 hnccs hh_nc hlc_cs]
    congr 1; unfold dtIdx; push_cast; ring
  have hout31 : d.seqlen * (d.nheads * d.headdim) < 2 ^ 31 := hd.out_arg
  have hHP : d.nheads * d.headdim < 2 ^ 31 := by
    have : d.nheads * d.headdim ≤ d.seqlen * (d.nheads * d.headdim) := Nat.le_mul_of_pos_left _ hT1
    omega
  have hhP' : h * d.headdim < 2 ^ 31 := hhP
  have hOP : d.out.ptr 0 + (pb * (IntV.ofNat (d.seqlen * (d.nheads * d.headdim)) : I32).cast +
      IntV.cast (ci * (IntV.ofNat d.chunk : I32) * (IntV.ofNat (d.nheads * d.headdim) : I32)) +
      IntV.cast (phv * (IntV.ofNat d.headdim : I32))) =
      d.out.ptr ((lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim : Nat) : Int) :=
    ptr_b' d.out hpb hcit hph hout31 hcs31 hHP (P_lt31 hd) hhP' hlc_cs
      (by have : lc d k * d.chunk * (d.nheads * d.headdim) ≤ d.seqlen * (d.nheads * d.headdim) := Nat.mul_le_mul_right _ hlcs'
          omega)
  -- `seq_idx_prev`
  have hsip : d.seq_idx.ptr 0 + (pb * (IntV.ofNat d.seqlen : I32).cast +
      IntV.cast (ci * (IntV.ofNat d.chunk : I32) * (IntV.ofInt 1 : I32))) =
      d.seq_idx.ptr ((lc d k * d.chunk * 1 : Nat) : Int) := by
    rw [ofInt1_I32]
    exact ptr_c' d.seq_idx hpb hcit hT31 hcs31 (by norm_num) hlc_cs (by omega)
  have hneg : (-(IntV.ofInt 1 : I32)).toInt = -1 := by decide
  have hone32 : (IntV.ofInt 1 : I32).toInt = 1 := IntV.toInt_ofInt_one (by norm_num)
  have hle1 : IntV.le (IntV.ofInt 1 : I32) ci = decide (1 ≤ lc d k) := by
    rw [IntV.le_eq, hone32, hcit]; simp
  refine safe_load_scalar d.seq_idx (idx := lc d k * d.chunk - 1) (mk := IntV.le (IntV.ofInt 1 : I32) ci)
    ?_ ?_ hvseq
    (fun _ => elem_R (E := seq_idxElems d) ⟨lc d k * d.chunk - 1, by omega, rfl⟩ hd.out_seq_idx_disj)
    (fun vsp hsp1 hsp2 => ?_)
  · intro hmk
    rw [hle1] at hmk
    have hk1 : 1 ≤ lc d k * d.chunk := Nat.mul_pos (of_decide_eq_true hmk) hcs
    show (_ : Ptr .i32).offset _ = _
    rw [hsip, Buf.ptr_offset, hneg]
    congr 1
    push_cast [Nat.cast_sub hk1]; ring
  · intro hmk
    have := (seq_len hd)
    omega
  have hprev : vsp.item = (IntV.ofNat (prevReq d (lc d k)) : I32) := by
    by_cases hle : IntV.le (IntV.ofInt 1 : I32) ci = true
    · have h1 := hsp1 hle
      rw [hle1] at hle
      have hk1 : 1 ≤ lc d k := of_decide_eq_true hle
      have hk2 : 1 ≤ lc d k * d.chunk := Nat.mul_pos hk1 hcs
      have := hmeta.1 (lc d k * d.chunk - 1) (by omega)
      rw [h1] at this
      rw [Option.some.inj this]
      unfold prevReq; rw [ite_eq_left hk1]
    · have h2 := hsp2 (by simpa using hle)
      have hk0 : lc d k = 0 := by
        rw [hle1] at hle; simp at hle; omega
      rw [h2]; unfold prevReq; rw [hk0]; rfl
  generalize vsp.item = sp at hprev ⊢
  generalize (tl.iminimum (Tensor.scalar (IntV.ofNat d.chunk : I32))
    (Tensor.scalar ((IntV.ofNat d.seqlen : I32) - ci * (IntV.ofNat d.chunk : I32)))).item = lim at hlimv ⊢
  -- the first runtime `if`
  have hlo31 : lo d k < 2 ^ 31 := hlc31.2
  have hpmB : BM * pm < d.chunk := by unfold nmt at hpm; simp only [BM] at *; omega
  have hlolt := lo_lt hd hk
  have hmc : (pmv * (IntV.ofNat BM : I32) + co).toInt = ((pm * BM + lo d k : Nat) : Int) := by
    have h1 : (pmv * (IntV.ofNat BM : I32)).toInt = ((pm * BM : Nat) : Int) :=
      IntV.mul_nat hpmv (IntV.I32.toInt_ofNat (by norm_num [BM]))
        (show pm * BM < 2 ^ (32 - 1) by simp only [BM] at *; omega)
    have hcov : co.toInt = (lo d k : Int) := by rw [hco']; exact IntV.I32.toInt_ofNat hlo31
    exact IntV.add_nat h1 hcov (show pm * BM + lo d k < 2 ^ (32 - 1) by simp only [BM] at *; omega)
  have hcond1 : IntV.lt (pmv * (IntV.ofNat BM : I32) + co) lim = decide (pm * BM + lo d k < lm d k) := by
    rw [IntV.lt_eq, hmc, hlimv]; simp only [decide_eq_decide]; push_cast; try simp only [BM]; omega
  have hom : ∀ ii : Fin BM, ((bc (pmv * (IntV.ofNat BM : I32) + co) + tl.arange 0 BM : Tensor [BM] I32).get1 ii).toInt
      = (rowOf d k pm ii : Int) := fun ii => by
    have := IntV.I32.toInt_sadd_arange (n := BM) hmc (by simp only [BM] at *; omega) ii
    refine this.trans ?_; unfold rowOf; push_cast; ring
  have hd2 := fun (ii : Nat) (hri : RowOk d k pm ii) => (show rowOf d k pm ii < lm d k by
    unfold RowOk at hri; have : lend d k ≤ lm d k := by unfold lend; split_ifs <;> simp
    omega)
  -- the first runtime `if`: a block that leaves the state buffer's pointer, then the rest of the body
  try dsimp only
  refine Safe.bind_ro (Safe.mono (Q := (fun (a : Ptr .f32 × I32 × I32) (m : Mem) => m = init ∧ ∃ (u : Bool) (r : Nat),
      (u = true → d.hasInit = true ∧ r < d.nreq) ∧
      a.1 = (stBuf d u).ptr (stBase d u (lc d k) r h : Nat) ∧
      (∀ ii, RowOk d k pm ii → (d.hasInit && fromInit d (tokOf d k pm ii)) = u) ∧
      (u = true → ∀ ii, RowOk d k pm ii → reqOf d (tokOf d k pm ii) = r) ∧
      a.2.1 = IntV.ofNat d.dstate ∧ a.2.2 = IntV.ofNat 1)) ?_ (fun a m hq => ?_) (subset_refl _))
  · by_cases hc1 : IntV.lt (pmv * (IntV.ofNat BM : I32) + co) lim = true
    · rw [ite_eq_left hc1]
      try simp only [Prog.pure_eq, Prog.bind_eq, Prog.bind_assoc, Prog.ret_bind]
      rw [hcond1] at hc1
      have hlt1 : pm * BM + lo d k < lm d k := of_decide_eq_true hc1
      have hlmT : lm d k ≤ d.seqlen - lc d k * d.chunk := by unfold lm; exact min_le_right _ _
      have hT0 : lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1 < d.seqlen := by omega
      have hmc1 : ((pmv * (IntV.ofNat BM : I32) + co) * (IntV.ofInt 1 : I32)).toInt =
          (((pm * BM + lo d k) * 1 : Nat) : Int) := by
        rw [ofInt1_I32]
        exact IntV.mul_nat hmc (IntV.I32.toInt_ofNat (by norm_num))
          (show (pm * BM + lo d k) * 1 < 2 ^ (32 - 1) by simp only [BM] at *; omega)
      have hseqm : d.seq_idx.ptr 0 + (pb * (IntV.ofNat d.seqlen : I32).cast +
          IntV.cast (ci * (IntV.ofNat d.chunk : I32) * (IntV.ofInt 1 : I32))) +
          (pmv * (IntV.ofNat BM : I32) + co) * (IntV.ofInt 1 : I32) =
          d.seq_idx.ptr ((lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1 : Nat) : Int) := by
        show (_ : Ptr .i32).offset _ = _
        rw [hsip, Buf.ptr_offset, hmc1]
        congr 1
      have hidx : lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1 < d.seq_idx.len :=
        lt_of_lt_of_le hT0 (seq_len hd)
      obtain ⟨vm, hvm⟩ := d.seq_idx.read_some hvseq hidx
      refine safe_load1 (v0 := vm) ?_ ?_ ?_
      · rw [hseqm]; exact hvm
      · rw [hseqm]; exact ((d.seq_idx.span_sub_elems (S := seq_idxElems d)
          (j := lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1) ⟨_, by omega, rfl⟩).trans
          (elems_R (b := d.seq_idx) (S := seq_idxElems d) (E := seq_idxElems d) (subset_refl _) hd.out_seq_idx_disj))
      have hvmv : vm = (IntV.ofNat (reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1)) : I32) := by
        have := hmeta.1 _ hT0
        rw [hvm] at this
        exact Option.some.inj this
      have hcov : co.toInt = (lo d k : Int) := by rw [hco']; exact IntV.I32.toInt_ofNat hlo31
      have hreq31 := reqOf_lt hd (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1)
      have hcoeq : IntV.eq co (IntV.ofInt 0 : I32) = decide (lo d k = 0) := by
        rw [IntV.eq_eq, hcov, IntV.toInt_ofInt_zero]; simp
      have hltc : IntV.lt (IntV.ofInt 0 : I32) co = decide (0 < lo d k) := by
        rw [IntV.lt_eq, hcov, IntV.toInt_ofInt_zero]; simp
      have hspv : IntV.eq sp vm = decide (prevReq d (lc d k) =
          reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1)) := by
        rw [IntV.eq_eq, hprev, hvmv, IntV.I32.toInt_ofNat (prevReq_lt hd _),
          IntV.I32.toInt_ofNat hreq31]; simp
      have hrw : ∀ ii, RowOk d k pm ii →
          lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1 = lc d k * d.chunk + rowOf d k pm 0 := by
        intro ii hri; unfold rowOf; ring
      have hreqs : ∀ ii, RowOk d k pm ii →
          reqOf d (tokOf d k pm ii) = reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1) := by
        intro ii hri
        have hrow : lo d k ≤ rowOf d k pm ii ∧ rowOf d k pm ii < lend d k :=
          ⟨by unfold rowOf; omega, hri⟩
        have hrow0 : lo d k ≤ rowOf d k pm 0 ∧ rowOf d k pm 0 < lend d k :=
          ⟨by unfold rowOf; omega, by unfold RowOk at hri; unfold rowOf at *; omega⟩
        rw [hrw ii hri]
        exact req_same hd hN hk hrow hrow0
      have hcnd : (IntV.eq co (IntV.ofInt 0 : I32) && !IntV.eq sp vm ||
          IntV.lt (IntV.ofInt 0 : I32) co) = true ↔
          (0 < lo d k ∨ prevReq d (lc d k) ≠
            reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1)) := by
        rw [hcoeq, hspv, hltc]
        by_cases h0 : 0 < lo d k
        · simp [h0]
        · have : lo d k = 0 := by omega
          simp [this]
      have hfi : ∀ ii, RowOk d k pm ii → (fromInit d (tokOf d k pm ii) = true ↔
          (0 < lo d k ∨ prevReq d (lc d k) ≠
            reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1))) := by
        intro ii hri
        have hrow : lo d k ≤ rowOf d k pm ii ∧ rowOf d k pm ii < lend d k :=
          ⟨by unfold rowOf; omega, hri⟩
        have := fromInit_init hd hN hk hrow
        rw [← hreqs ii hri]
        exact this
      by_cases hc2 : (IntV.eq co (IntV.ofInt 0 : I32) && !IntV.eq sp vm ||
          IntV.lt (IntV.ofInt 0 : I32) co) = true
      · rw [ite_eq_left hc2]
        try simp only [Prog.pure_eq, Prog.bind_eq, Prog.bind_assoc, Prog.ret_bind]
        have hrlt : reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1) < d.nreq :=
          (reqOf_spec hd hT0).1
        refine safe_ret ⟨rfl, true, reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1),
          fun _ => ⟨hN, hrlt⟩, ?_, ?_, ?_, rfl, rfl⟩
        · show d.initst.ptr 0 + vm * (IntV.ofNat (d.nheads * PN d) : I32) + phv * (IntV.ofNat (PN d) : I32) = _
          have hvmt : vm.toInt = (reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1) : Int) := by
            rw [hvmv]; exact IntV.I32.toInt_ofNat hreq31
          have hr1 : reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1) * (d.nheads * PN d) < 2 ^ 31 := by
            have h1 : reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1) ≤ d.nreq - 1 := by omega
            have h2 := (init_i32_PN hd hN)
            have := Nat.mul_le_mul_right (d.nheads * PN d) h1
            omega
          exact ptr_i d.initst hvmt hph hHPN hPN31 hr1 hhPN
        · intro ii hri
          have := (hfi ii hri).mpr (hcnd.mp hc2)
          simp [hN, this]
        · intro _ ii hri; exact hreqs ii hri
      · rw [ite_eq_right hc2]
        try simp only [Prog.pure_eq, Prog.bind_eq, Prog.bind_assoc, Prog.ret_bind]
        refine safe_ret ⟨rfl, false, 0, fun h' => absurd h' (by simp), ?_, ?_,
          fun h' => absurd h' (by simp), rfl, rfl⟩
        · simp only [stBuf, stBase, Bool.false_eq_true, ite_false]; exact hSP
        · intro ii hri
          have : ¬ fromInit d (tokOf d k pm ii) = true := fun h' => hc2 (hcnd.mpr ((hfi ii hri).mp h'))
          simp [this]
    · rw [ite_eq_right hc1]
      try simp only [Prog.pure_eq, Prog.bind_eq, Prog.bind_assoc, Prog.ret_bind]
      have hnone : ∀ ii, RowOk d k pm ii → False := by
        intro ii hri
        apply hc1
        rw [hcond1]
        have h1 : lo d k + 64 * pm + ii < lm d k := by
          have := hd2 ii hri; unfold rowOf at this; simpa [BM] using this
        exact decide_eq_true (by simp only [BM]; omega)
      refine safe_ret ⟨rfl, false, 0, fun h' => absurd h' (by simp), ?_,
        fun ii hri => (hnone ii hri).elim, fun h' => absurd h' (by simp), rfl, rfl⟩
      · simp only [stBuf, stBase, Bool.false_eq_true, ite_false]; exact hSP


  obtain ⟨pp, hdimS, dstS⟩ := a
  obtain ⟨hmi, u, r, hui, hS, hu, hr, hhd, hds⟩ := hq
  subst m
  try dsimp only at hS hhd hds ⊢
  have hcs31 : d.chunk < 2 ^ 31 := by have := hd.cs_le; omega
  have hcsv : (IntV.ofNat d.chunk : I32).toInt = (d.chunk : Int) := IntV.I32.toInt_ofNat hcs31
  have hlc31 := meta_lt hd hk
  have hlend := lend_le hd hk
  have hlo := lo_lt hd hk
  -- the columns
  have hP256 := P_small hd
  have hpnB : BN * pn < d.headdim + 64 := by unfold npn at hpn; simp only [BN] at *; omega
  have hbn : (pnv * (IntV.ofNat BN : I32)).toInt = ((pn * BN : Nat) : Int) :=
    IntV.mul_nat hpnv (IntV.I32.toInt_ofNat (by norm_num [BN])) (by simp only [BN] at *; omega)
  have hon : ∀ jj : Fin BN, ((bc (pnv * (IntV.ofNat BN : I32)) + tl.arange 0 BN : Tensor [BN] I32).get1 jj).toInt
      = (colOf pn jj : Int) := fun jj => by
    have := IntV.I32.toInt_sadd_arange (n := BN) hbn (by simp only [BN] at *; omega) jj
    refine this.trans ?_; unfold colOf; push_cast; ring
  -- `dA_cs_m`
  have hrowlt : ∀ l : Fin BM, rowOf d k pm l < 2 ^ 31 := fun l => by
    have := rowOf_lt hd hk hpm l.isLt; have := hd.cs_le; omega
  refine safe_load_vec d.dA (g := fun l : Fin BM => dtIdx d h (lc d k) 0 + rowOf d k pm l)
    (en := fun l : Fin BM => decide (rowOf d k pm l < d.chunk)) ?_ ?_ ?_ hvdA
    (fun l hl => elem_R (E := dAElems d) ⟨h, lc d k, rowOf d k pm l, hh, hnc, by simpa using hl,
      by unfold dAIdx dtIdx; ring⟩ hd.out_dA_disj) (fun dAm hd1 hd2 => ?_)
  · intro l
    rw [Tensor.get1_lt, Tensor.get1_full, IntV.lt_eq, hom l, hcsv]
    simp
  · intro l hl
    exact ptr_vec_lane d.dA hDAP hom hrowlt l
  · intro l hl
    have hl' : rowOf d k pm l < d.chunk := by simpa using hl
    have := dtIdx_lt hd hk hh (u := rowOf d k pm l) hl'
    have e : dtIdx d h (lc d k) 0 + rowOf d k pm l = dtIdx d h (lc d k) (rowOf d k pm l) := by
      unfold dtIdx; ring
    show dtIdx d h (lc d k) 0 + rowOf d k pm l < d.dA.len
    rw [e]; exact lt_of_lt_of_le this (dA_len hd)
  have hdAm : ∀ ii : Fin BM, RowOk d k pm ii → ∃ v : F32,
      init.read .f32 (d.dA.ptr (dtIdx d h (lc d k) (rowOf d k pm ii) : Int)).addr = some v ∧
        dAm.get1 ii = v := by
    intro ii hri
    have hl : rowOf d k pm ii < d.chunk := by unfold RowOk at hri; omega
    have e : dtIdx d h (lc d k) 0 + rowOf d k pm ii = dtIdx d h (lc d k) (rowOf d k pm ii) := by
      unfold dtIdx; ring
    refine ⟨dAm.get1 ii, ?_, rfl⟩
    have := hd1 ii (by simpa using hl)
    rw [← e]; exact this
  -- `c_idx_n`
  have hone64 : (IntV.ofInt 1 : I64).toInt = ((1 : Nat) : Int) := by
    simpa using IntV.toInt_ofInt_one (w := 64) (by norm_num)
  have hk1 : (pc + (IntV.ofInt 1 : I64)).toInt = ((k + 1 : Nat) : Int) :=
    IntV.add_nat hpc hone64 (by have := hd.nmeta_lt; show k + 1 < 2 ^ (64 - 1); omega)
  have hnm : (IntV.cast (IntV.ofNat d.nmeta : I32) : I64).toInt = (d.nmeta : Int) :=
    cast_ofNat (by have := hd.nmeta_lt; omega)
  have hmk : (IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pc &&
      IntV.lt (pc + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)) =
      decide (k + 1 < d.nmeta) := by
    rw [IntV.lt_eq, IntV.lt_eq, toInt_cast_neg1, hpc, hk1, hnm]
    have : (-1 : Int) < (k : Int) := by omega
    simp [this]
    omega
  refine safe_load_scalar d.chunk_indices (idx := k + 1) (mk := IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pc &&
      IntV.lt (pc + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)) ?_ ?_ (hvci hN)
    (fun hmk' => elem_R (E := chunk_indicesElems d) ⟨k + 1, by
      rw [hmk] at hmk'; have := of_decide_eq_true hmk'; omega, rfl⟩ (hd.out_chunk_indices_disj hN))
    (fun v hv1 hv2 => ?_)
  · intro hmk'
    exact Buf.ptr_zero_add_int d.chunk_indices hk1
  · intro hmk'
    rw [hmk] at hmk'
    have := idx_len hd hN
    have := of_decide_eq_true hmk'
    omega
  have hhi : lc d k = hostIdx d k := by simp [lc, hN]
  have hlo' : lo d k = hostOff d k := by simp [lo, hN]
  have hcn : v.item = if k + 1 < d.nmeta then (IntV.ofNat (hostIdx d (k + 1)) : I32)
      else IntV.ofInt (-1) := by
    by_cases hlt : k + 1 < d.nmeta
    · rw [ite_eq_left hlt]
      have hm : (IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pc &&
          IntV.lt (pc + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)) = true := by
        rw [hmk]; simpa using hlt
      have h1 := hv1 hm
      have h2 := hmeta.2.1 hN (k + 1) hlt
      rw [h1] at h2
      exact Option.some.inj h2
    · rw [ite_eq_right hlt]
      have hm : (IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pc &&
          IntV.lt (pc + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)) = false := by
        rw [hmk]; simpa using hlt
      exact hv2 hm
  subst hci hco'
  have hlcv : (IntV.ofNat (lc d k) : I32).toInt = (lc d k : Int) := IntV.I32.toInt_ofNat hlc31.1
  have hlov : (IntV.ofNat (lo d k) : I32).toInt = (lo d k : Int) := IntV.I32.toInt_ofNat hlc31.2
  have hceq : IntV.eq (IntV.ofNat (lc d k) : I32) v.item =
      decide (k + 1 < d.nmeta ∧ hostIdx d (k + 1) = hostIdx d k) := by
    rw [IntV.eq_eq, hcn, hlcv]
    by_cases hlt : k + 1 < d.nmeta
    · have hm := meta_lt hd hlt
      rw [ite_eq_left hlt, IntV.I32.toInt_ofNat (by simpa [lc, hN] using hm.1)]
      simp only [hlt, true_and, decide_eq_decide]; rw [hhi]; omega
    · rw [ite_eq_right hlt, IntV.toInt_ofInt_neg_one (by norm_num)]
      simp only [hlt, false_and, decide_false, decide_eq_false_iff_not]; omega
  have hlt0 : IntV.lt (IntV.ofInt 0 : I32) (IntV.ofNat (lo d k)) = decide (0 < lo d k) := by
    rw [IntV.lt_eq, IntV.toInt_ofInt_zero, hlov]; simp

  try dsimp only
  refine Safe.bind_ro (Safe.mono (Q := (fun (a : I32 × F32) (m : Mem) => m = init ∧ a.1.toInt = (lend d k : Int) ∧
      ((0 < lo d k ∧ ∃ b : F32, init.read .f32
        (d.dA.ptr (dtIdx d h (lc d k) (lo d k - 1) : Int)).addr = some b ∧ a.2 = b) ∨
       (lo d k = 0 ∧ a.2 = zf32)))) ?_ (fun a m hq => ?_) (subset_refl _))
  · try dsimp only
    by_cases hc : (IntV.eq (IntV.ofNat (lc d k) : I32) v.item || IntV.lt (IntV.ofInt 0 : I32)
        (IntV.ofNat (lo d k))) = true
    · rw [ite_eq_left hc]
      refine safe_load_scalar d.chunk_offsets (idx := k + 1) (mk := IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pc &&
        IntV.lt (pc + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)) ?_ ?_ (hvco hN)
        (fun hmk' => elem_R (E := chunk_offsetsElems d) ⟨k + 1, by
          rw [hmk] at hmk'; have := of_decide_eq_true hmk'; omega, rfl⟩ (hd.out_chunk_offsets_disj hN))
        (fun v2 hv1' hv2' => ?_)
      · intro _; exact Buf.ptr_zero_add_int d.chunk_offsets hk1
      · intro hmk'
        rw [hmk] at hmk'
        have := offs_len hd hN
        have := of_decide_eq_true hmk'
        omega
      have hcoffn : v2.item = if k + 1 < d.nmeta then (IntV.ofNat (hostOff d (k + 1)) : I32)
          else IntV.ofNat d.chunk := by
        by_cases hlt : k + 1 < d.nmeta
        · rw [ite_eq_left hlt]
          have hm : (IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pc &&
              IntV.lt (pc + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)) =
              true := by rw [hmk]; simpa using hlt
          have h2 := hmeta.2.2 hN (k + 1) hlt
          rw [hv1' hm] at h2
          exact Option.some.inj h2
        · rw [ite_eq_right hlt]
          have hm : (IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pc &&
              IntV.lt (pc + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)) =
              false := by rw [hmk]; simpa using hlt
          exact hv2' hm
      -- the decay boundary
      have hone32 : (IntV.ofInt 1 : I32).toInt = 1 := IntV.toInt_ofInt_one (by norm_num)
      have hco1 : ((IntV.ofNat (lo d k) : I32) - IntV.ofInt 1).toInt = (lo d k : Int) - 1 :=
        IntV.toInt_sub hlov hone32 (by
          simp only [IntV.SFits]; have := hlc31.2; constructor <;> omega)
      have hmkb : (IntV.lt (IntV.ofInt (-1) : I32) ((IntV.ofNat (lo d k) : I32) - IntV.ofInt 1) &&
          IntV.lt (IntV.ofNat (lo d k) : I32) (IntV.ofNat d.chunk)) = decide (0 < lo d k) := by
        rw [IntV.lt_eq, IntV.lt_eq, IntV.toInt_ofInt_neg_one (by norm_num), hco1, hlov, hcsv]
        have := lo_lt hd hk
        by_cases h0 : 0 < lo d k
        · simp [h0, this]
        · have : lo d k = 0 := by omega
          simp [this]
      have eite : ∀ (c : Bool) (a b : I32),
          (if c = true then (Prog.ret a : Prog I32) else Prog.ret b) = Prog.ret (if c = true then a else b) :=
        fun c a b => by split <;> rfl
      simp only [Prog.pure_eq, Prog.bind_eq, eite, Prog.ret_bind, Prog.bind_assoc]
      refine safe_load_scalar d.dA (idx := dtIdx d h (lc d k) (lo d k - 1))
        (mk := IntV.lt (IntV.ofInt (-1) : I32) ((IntV.ofNat (lo d k) : I32) - IntV.ofInt 1) &&
          IntV.lt (IntV.ofNat (lo d k) : I32) (IntV.ofNat d.chunk)) ?_ ?_ hvdA
        (fun hm => elem_R (E := dAElems d) ⟨h, lc d k, lo d k - 1, hh, hnc, by
          have := lo_lt hd hk; omega, rfl⟩ hd.out_dA_disj) (fun vb hb1 hb2 => ?_)
      · intro hm
        rw [hmkb] at hm
        have h0 : 0 < lo d k := of_decide_eq_true hm
        show Ptr.offset (_ : Ptr .f32) _ = _
        have h1 : (((IntV.ofNat (lo d k) : I32) - IntV.ofInt 1) * (IntV.ofInt 1 : I32)).toInt =
            ((lo d k - 1 : Nat) : Int) := by
          have := IntV.mul_nat (a := ((IntV.ofNat (lo d k) : I32) - IntV.ofInt 1)) (b := (IntV.ofInt 1 : I32))
            (x := lo d k - 1) (y := 1) (by rw [hco1]; push_cast [Nat.cast_sub h0]; ring)
            (by decide) (show (lo d k - 1) * 1 < 2 ^ (32 - 1) by omega)
          rw [this]; simp
        rw [hDAP, Buf.ptr_offset, h1]
        congr 1
      · intro hm
        rw [hmkb] at hm
        have h0 : 0 < lo d k := of_decide_eq_true hm
        have := dtIdx_lt hd hk hh (u := lo d k - 1) (by have := lo_lt hd hk; omega)
        exact lt_of_lt_of_le this (dA_len hd)
      have hbd : ((0 < lo d k ∧ ∃ b : F32, init.read .f32
          (d.dA.ptr (dtIdx d h (lc d k) (lo d k - 1) : Int)).addr = some b ∧ vb.item = b) ∨
          (lo d k = 0 ∧ vb.item = zf32)) := by
        by_cases h0 : 0 < lo d k
        · have hm : (IntV.lt (IntV.ofInt (-1) : I32) ((IntV.ofNat (lo d k) : I32) - IntV.ofInt 1) &&
              IntV.lt (IntV.ofNat (lo d k) : I32) (IntV.ofNat d.chunk)) = true := by
            rw [hmkb]; simpa using h0
          exact Or.inl ⟨h0, vb.item, hb1 hm, rfl⟩
        · have hm : (IntV.lt (IntV.ofInt (-1) : I32) ((IntV.ofNat (lo d k) : I32) - IntV.ofInt 1) &&
              IntV.lt (IntV.ofNat (lo d k) : I32) (IntV.ofNat d.chunk)) = false := by
            rw [hmkb]; simpa using h0
          exact Or.inr ⟨by omega, hb2 hm⟩
      refine safe_ret ⟨rfl, ?_, hbd⟩
      try dsimp only
      have hlt' := lend_eq_init hd hN hk
      have e32 : ∀ a b : I32, (tl.iminimum (Tensor.scalar a) (Tensor.scalar b)).item = IntV.min a b :=
        fun _ _ => rfl
      by_cases hq : (IntV.ofNat (lc d k) : I32).eq v.item = true
      · rw [ite_eq_left hq]
        rw [hceq] at hq
        have hq' := of_decide_eq_true hq
        have hoff : v2.item = IntV.ofNat (hostOff d (k + 1)) := by rw [hcoffn, ite_eq_left hq'.1]
        have hoffv : (IntV.ofNat (hostOff d (k + 1)) : I32).toInt = (hostOff d (k + 1) : Int) :=
          IntV.I32.toInt_ofNat (by have := (meta_lt hd hq'.1).2; simpa [lo, hN] using this)
        rw [e32, IntV.toInt_min, hoff, hoffv, hlimv, hlt'.1 hq']
        push_cast; rfl
      · rw [ite_eq_right hq]
        rw [hceq] at hq
        rw [hlimv, (hlt'.2 (by simpa using hq))]
    · rw [ite_eq_right hc]
      have hc' : ¬ ((k + 1 < d.nmeta ∧ hostIdx d (k + 1) = hostIdx d k) ∨ 0 < lo d k) := by
        intro h'
        apply hc
        rw [Bool.or_eq_true, hceq, hlt0]
        simpa using h'
      push Not at hc'
      have hlend : lend d k = lm d k := by
        unfold lend; rw [ite_eq_right]; intro hh'; exact (hc'.1 hh'.2.1 hh'.2.2) |>.elim
      have hlo0 : lo d k = 0 := by omega
      refine safe_ret ⟨rfl, ?_, Or.inr ⟨hlo0, rfl⟩⟩
      try dsimp only
      rw [hlend]; exact hlimv
  obtain ⟨lim', boundary⟩ := a
  obtain ⟨hmi, hlimF, hbd⟩ := hq
  subst m
  try dsimp only at hlimF hbd ⊢
  refine safe_sub (fun xt hxt => ?_)
  refine safe_math (fun i => dev.expTotal _) (fun ex hex => ?_)
  have hcs31 : d.chunk < 2 ^ 31 := by have := hd.cs_le; omega
  have hpmB : BM * pm < d.chunk := by unfold nmt at hpm; simp only [BM] at *; have := cs_pos hd; omega
  generalize (bc (pmv * (IntV.ofNat BM : I32) + (IntV.ofNat (lo d k) : I32)) + tl.arange 0 BM : Tensor [BM] I32) = offs_m at hom ⊢
  generalize ((bc (pnv * (IntV.ofNat BN : I32)) : Tensor [BN] I32) + tl.arange 0 BN : Tensor [BN] I32) = offs_n at hon ⊢
  have homw : ∀ ii : Fin BM, ((widenI offs_m).get1 ii).toInt = (rowOf d k pm ii : Int) :=
    fun ii => (widenI_toInt offs_m ii).trans (hom ii)
  have hlend := lend_le hd hk
  have hcsp := cs_pos hd
  have hg := grp_lt hd hh
  have hN31 : d.dstate < 2 ^ 31 := by have := hd.N_le; have := hd.bsd_le; omega
  have hcT31 : d.cT < 2 ^ 31 := by
    have := hd.c_off; nlinarith [hd.cT_ge, hd.dstate_pos, hd.groups_pos, Nat.zero_le 16]
  have hcT : (IntV.ofNat d.cT : I32).toInt = (d.cT : Int) := IntV.I32.toInt_ofNat hcT31
  have hone : (IntV.ofNat 1 : I32).toInt = ((1 : Nat) : Int) := IntV.I32.toInt_ofNat (by norm_num)
  have hNv : (IntV.ofNat d.dstate : I32).toInt = (d.dstate : Int) := IntV.I32.toInt_ofNat hN31
  have hkd : ∀ n : Fin 16, ((tl.arange 0 16 : Tensor [16] I32).get1 n).toInt = (n.val : Int) :=
    fun n => IntV.I32.toInt_tl_arange (n := 16) (by have := hd.bsd_le; omega) n
  -- the `[BM, BSD]` tile of `C`
  have hCfit : (lend d k - 1) * d.cT + (d.dstate - 1) * 1 < 2 ^ (32 - 1) := by
    have h1 : (lend d k - 1) * d.cT ≤ (2 * d.chunk + 64) * d.cT :=
      Nat.mul_le_mul_right _ (by omega)
    have := hd.c_off; have := hd.N_le; omega
  have hCp := Tile2.ptr_lane_on (d := .bf16) d.C hCP (rows := offs_m) (cols := tl.arange 0 16)
    (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun n : Fin 16 => n.val) hom hkd hcT hone hCfit
  have hClen : lend d k = 0 ∨ d.dstate = 0 ∨
      lc d k * d.chunk * d.cT + grp d h * d.dstate + (lend d k - 1) * d.cT + (d.dstate - 1) * 1 < d.C.len := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · exact Or.inl h0
    refine Or.inr (Or.inr ?_)
    have e1 : (lc d k * d.chunk + (lend d k - 1)) * d.cT ≤ (d.seqlen - 1) * d.cT :=
      Nat.mul_le_mul_right _ (by omega)
    have e1' : (lc d k * d.chunk + (lend d k - 1)) * d.cT =
        lc d k * d.chunk * d.cT + (lend d k - 1) * d.cT := Nat.add_mul _ _ _
    have e2 : (grp d h + 1) * d.dstate ≤ d.ngroups * d.dstate := grp_mul_le hd hh d.dstate
    have e2' : (grp d h + 1) * d.dstate = grp d h * d.dstate + d.dstate := by rw [Nat.add_mul, Nat.one_mul]
    have := (C_len hd)
    have := hd.dstate_pos
    omega
  -- the `[BSD, BN]` tile of the state
  have hdsv : dstS.toInt = ((1 : Nat) : Int) := by rw [hds]; exact hone
  have hdhv : hdimS.toInt = (d.dstate : Int) := by rw [hhd]; exact hNv
  have hP31 : d.headdim < 2 ^ 31 := P_lt31 hd
  have hPv : (IntV.ofNat d.headdim : I32).toInt = (d.headdim : Int) := IntV.I32.toInt_ofNat hP31
  have hPN31 : d.headdim * d.dstate < 2 ^ 31 := by
    have h1 := (st_i32_PN hd)
    have h2 : d.headdim * d.dstate ≤ d.nc * (d.nheads * PN d) := by
      have h3 : 1 ≤ d.nc * d.nheads := Nat.mul_pos (nc_pos hd) hd.nheads_pos
      calc d.headdim * d.dstate = 1 * (d.headdim * d.dstate) := (Nat.one_mul _).symm
        _ ≤ (d.nc * d.nheads) * (d.headdim * d.dstate) := Nat.mul_le_mul_right _ h3
        _ = d.nc * (d.nheads * PN d) := by unfold PN; ring
    omega
  have hSfit0 : (d.dstate - 1) * 1 < 2 ^ (32 - 1) := by omega
  have hSfit1 : (d.headdim - 1) * d.dstate < 2 ^ (32 - 1) := by
    have : (d.headdim - 1) * d.dstate ≤ d.headdim * d.dstate := Nat.mul_le_mul_right _ (by omega)
    omega
  have hSfit : (d.dstate - 1) * 1 + (d.headdim - 1) * d.dstate < 2 ^ (32 - 1) := by
    have : (d.headdim - 1) * d.dstate + d.dstate ≤ d.headdim * d.dstate := by
      have := hd.headdim_pos
      exact le_of_eq (by rw [← Nat.succ_mul]; congr 1; omega)
    have := hd.dstate_pos
    omega
  have huc : u = false → lc d k < d.nc := fun _ => lc_lt hd hk
  have hSlen : d.dstate = 0 ∨ d.headdim = 0 ∨ stBase d u (lc d k) r h + (d.dstate - 1) * 1 + (d.headdim - 1) * d.dstate <
      (stBuf d u).len := Or.inr (Or.inr (st_len hd hh huc hui))
  refine safe_convert (fun _ => exists_conv_f32_bf16 _ _) (fun z hz => ?_)
  have hz0 : ∀ i j, z.get2 i j = FloatV.ofPat 0 := fun i j =>
    convRel_zf32 (by have := hz (i, j, ()); simp only [tl.full] at this; exact this)
  refine safe_load_tileAt d.C (e := lc d k * d.chunk * d.cT + grp d h * d.dstate) (s0 := d.cT) (s1 := 1)
    (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun n : Fin 16 => n.val) (M := lend d k)
    (N := d.dstate) ?_ ?_ ?_ hvC ?_ fun vC hv1 hv2 => ?_
  · exact hCp
  · exact maskAt_gen homw hkd hlimF hNv
  · exact hClen
  · exact tile_C_R hd hlend.2 hg le_rfl _ _
  refine safe_load_tileAt (stBuf d u) (e := stBase d u (lc d k) r h) (s0 := 1) (s1 := d.dstate)
    (ρ := fun n : Fin 16 => n.val) (κ := fun jj : Fin BN => colOf pn jj) (M := d.dstate)
    (N := d.headdim) ?_ ?_ ?_ (stBuf_valid hvst hvin u (fun h' => (hui h').1)) ?_ fun vS hS1 hS2 => ?_
  · exact Tile2.ptr_lane_sum_swap_of_on (stBuf d u) hS
      (fun i j hi => Tile2.colMul_toInt_on hkd hdsv hSfit0 i j hi)
      (fun i j hj => Tile2.rowMul_toInt_on hon hdhv hSfit1 i j hj) hSfit
  · exact maskAt_gen hkd hon hNv hPv
  · exact hSlen
  · exact tile_st_R hd u (fun h' => (hui h').1) huc (fun h' => (hui h').2) hh _ _
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun b1 hb1 => ?_)
  refine safe_dot (dev.dotTotal _ _ _) (fun rr hrr => ?_)
  refine safe_mul (fun acc hacc => ?_)
  have hA : APost d init k pm pn h acc := by
    intro hV ii jj hri hcj
    have hrow : lo d k ≤ rowOf d k pm ii ∧ rowOf d k pm ii < lend d k := ⟨by unfold rowOf; omega, hri⟩
    obtain ⟨ht, hchk, -, -⟩ := tok_of_row hd hk hrow
    have ht' : tokOf d k pm ii < d.seqlen := ht
    have hchk' : chk d (tokOf d k pm ii) = lc d k := hchk
    have hrow' : rowOf d k pm ii < lend d k := hri
    refine accA_fact (P := E.P) dev.dotAcc hd hV ht' hh hcj (hbs := hb) ?hsc hrr ?_ ?_ (hacc (ii, jj, ()))
    · -- the scale of the state term
      obtain ⟨hT, hchk2, hmod, hlOff⟩ := tok_of_row hd hk hrow
      replace hlOff := hlOff hN
      have hT' : tokOf d k pm ii < d.seqlen := hT
      have hmod' : tokOf d k pm ii % d.chunk = rowOf d k pm ii := hmod
      have hlOff' : lOff d (tokOf d k pm ii) = lo d k := hlOff
      obtain ⟨a, hra, hav⟩ := hdAm ii hri
      refine scale_init (P := E.P) dev.expAcc hd hV hN hT' hh (p := 0) hd.headdim_pos (a := a)
        (b := boundary) (xt := xt.get1 ii) ?_ ?_ ?_ ?_
      · rw [hchk', hmod']; exact hra
      · rw [hlOff', hchk']
        rcases hbd with ⟨h0, b, hrb, hbb⟩ | ⟨h0, hbb⟩
        · exact Or.inl ⟨h0, by rw [hbb]; exact hrb⟩
        · exact Or.inr ⟨h0, hbb⟩
      · have h1 := hxt (ii, ())
        have e1 : dAm.get (ii, ()) = a := hav
        rw [e1] at h1
        exact h1
      · exact hex (ii, ())
    · intro n
      have e : cIdx d (tokOf d k pm ii) (grp d h) n =
          lc d k * d.chunk * d.cT + grp d h * d.dstate + rowOf d k pm ii * d.cT + n * 1 := by
        unfold cIdx tokOf; ring
      refine ⟨fun hn => ?_, fun hn => ?_⟩
      · rw [e]; exact hv1 ii n hrow' hn
      · exact (hv2 ii n (by omega) z rfl).trans (hz0 ii n)
    · intro n
      refine ⟨vS.get2 n jj, ?_, fun hn => ?_, fun hn => ?_⟩
      · exact hb1 (n, jj, ())
      · have e : stSrc d (tokOf d k pm ii) h (colOf pn jj) n =
            (stBuf d u).ptr ((stBase d u (lc d k) r h + n * 1 + colOf pn jj * d.dstate : Nat) : Int) := by
          unfold stSrc
          rw [hu ii hri, hchk']
          cases u
          · simp only [stBase, Bool.false_eq_true, ite_false]; congr 2; ring
          · rw [hr rfl ii hri]; congr 2; ring
        rw [e]; exact hS1 n jj hn hcj
      · exact hS2 n jj (by omega) (bc zf32) rfl

  -- phase B: the loop over the chunk's tokens (line 397)
  have hone' : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := by decide
  have hcsw : (IntV.ofNat d.chunk : I32).toInt = (d.chunk : Int) := hcsv
  have hok : ∀ l : Fin BK, ((tl.arange 0 BK + (bc (IntV.ofNat (lo d k) : I32) : Tensor [BK] I32) : Tensor [BK] I32).get1 l).toInt =
      ((lo d k + l : Nat) : Int) := fun l => by
    have h1 := IntV.I32.toInt_tl_arange (n := BK) (by norm_num [BK]) l
    have h2 := l.isLt
    show ((tl.arange 0 BK).get1 l + (IntV.ofNat (lo d k) : I32)).toInt = _
    rw [show lo d k + (l : Nat) = (l : Nat) + lo d k by ring]
    exact IntV.add_nat h1 hlov (by have := lo_lt hd hk; have := hd.cs_le; simp only [BK] at *; omega)
  refine loop_some S ?C ?hhi ?hst0 (hkont := fun t hB => ?_)
  rotate_right
  have hlend := lend_le hd hk
  have hcsp := cs_pos hd
  have hcs14 := hd.cs_le
  have hlo' := lo_lt hd hk
  have hP256 := P_small hd
  have hw : 32 ≤ 32 := by norm_num
  have hpow : 2 ^ 31 ≤ 2 ^ (32 - 1) := Nat.pow_le_pow_right (by norm_num) (by omega)
  have hpmB : BM * pm < d.chunk := by
    unfold nmt at hpm; simp only [BM] at *; omega
  have hpnB : BN * pn < d.headdim + 64 := by
    unfold npn at hpn; simp only [BN] at *; omega
  have hone : (IntV.ofNat 1 : I32).toInt = ((1 : Nat) : Int) := IntV.I32.toInt_ofNat (by norm_num)
  have hoo := hom
  have hnn := hon
  -- `D[h]`
  have hhD : h < d.D.len := lt_of_lt_of_le hh (D_len hd)
  have hDp : d.D.ptr 0 + phv * (IntV.ofInt 1 : I32) = d.D.ptr (h : Int) := by
    have : (phv * (IntV.ofInt 1 : I32)).toInt = ((h * 1 : Nat) : Int) :=
      IntV.mul_nat hph (by decide) (show h * 1 < 2 ^ (32 - 1) by have := hd.grid_z; omega)
    show (d.D.ptr 0).offset _ = _
    rw [Buf.ptr_offset, this]; congr 1; push_cast; ring
  obtain ⟨D0, hD0⟩ := d.D.read_some hvD hhD
  refine safe_load1 (p := d.D.ptr 0 + phv * (IntV.ofInt 1 : I32)) (v0 := D0)
    (by rw [hDp]; exact hD0)
    (by rw [hDp]; exact ((d.D.span_sub_elems (S := DElems d) (j := h) ⟨h, hh, rfl⟩).trans
      (elems_R (b := d.D) (S := DElems d) (E := DElems d) (subset_refl _) hd.out_D_disj))) ?_
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun Dc hDc => ?_)
  -- the residual `x` tile
  refine safe_convert (fun _ => exists_conv_f32_bf16 _ _) (fun z hz => ?_)
  have hz0 : ∀ i j, z.get2 i j = FloatV.ofPat 0 := fun i j =>
    convRel_zf32 (by have := hz (i, j, ()); simp only [tl.full] at this; exact this)
  have hxTv : (IntV.ofNat d.xT : I32).toInt = (d.xT : Int) := by
    refine IntV.I32.toInt_ofNat ?_
    have := hd.x_off; have : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
    omega
  have hPv : (IntV.ofNat d.headdim : I32).toInt = (d.headdim : Int) := IntV.I32.toInt_ofNat (by omega)
  have hxfit : (lend d k - 1) * d.xT + (d.headdim - 1) * 1 < 2 ^ (32 - 1) := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · rw [h0]; simp only [Nat.zero_sub, Nat.zero_mul]; omega
    have h1 : lend d k * d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.mul_le_mul_right _ (by omega)
    have e : (lend d k - 1) * d.xT + d.xT = lend d k * d.xT := by
      rw [← Nat.succ_mul]; congr 1; omega
    have := hd.x_off; have := hd.xT_ge
    have h3 : d.headdim ≤ d.nheads * d.headdim := Nat.le_mul_of_pos_left _ hd.nheads_pos
    have := hd.headdim_pos
    omega
  have hxlen : lend d k = 0 ∨ d.headdim = 0 ∨
      xIdx d (lc d k * d.chunk) h 0 + (lend d k - 1) * d.xT + (d.headdim - 1) * 1 < d.x.len := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · exact Or.inl h0
    · exact Or.inr (Or.inr (x_tile_len hd hk hh h0))
  refine safe_load_tileAt d.x (e := xIdx d (lc d k * d.chunk) h 0) (s0 := d.xT) (s1 := 1)
    (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
    (M := lend d k) (N := d.headdim) ?_ ?_ ?_ hvx ?_ fun xr0 hx1 hx2 => ?_
  · exact Tile2.ptr_lane_on (d := .bf16) d.x hXP (rows := offs_m) (cols := offs_n)
      (a0 := (IntV.ofNat d.xT : I32)) (a1 := (IntV.ofNat 1 : I32))
      (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
      (M := lend d k) (N := d.headdim) hom hon hxTv hone hxfit
  · exact maskAt_gen (fun ii => (widenI_toInt offs_m ii).trans (hom ii)) hon hlimF hPv
  · exact hxlen
  · exact tile_x_R hd hlend.2 hh le_rfl _ _
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun xr hxr => ?_)
  refine safe_mul (fun xDm hxDm => ?_)
  refine safe_addc (fun accF hma => ?_)
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun out16 ho => ?_)
  refine safe_last ?_
  have hHP31 : d.nheads * d.headdim < 2 ^ 31 := by
    have := hd.out_off
    have : d.nheads * d.headdim ≤ (2 * d.chunk + 64) * (d.nheads * d.headdim) := Nat.le_mul_of_pos_left _ (by omega)
    omega
  have hHPv : (IntV.ofNat (d.nheads * d.headdim) : I32).toInt = ((d.nheads * d.headdim : Nat) : Int) :=
    IntV.I32.toInt_ofNat hHP31
  have hPHP : d.headdim ≤ d.nheads * d.headdim := Nat.le_mul_of_pos_left _ hd.nheads_pos
  have hofit0 : (lend d k - 1) * (d.nheads * d.headdim) + (d.headdim - 1) * 1 < 2 ^ (32 - 1) := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · rw [h0]; simp only [Nat.zero_sub, Nat.zero_mul]; omega
    have h1 : lend d k * (d.nheads * d.headdim) ≤ (2 * d.chunk + 64) * (d.nheads * d.headdim) :=
      Nat.mul_le_mul_right _ (by omega)
    have e : (lend d k - 1) * (d.nheads * d.headdim) + d.nheads * d.headdim = lend d k * (d.nheads * d.headdim) := by
      rw [← Nat.succ_mul]; congr 1; omega
    have := hd.out_off; have := hd.headdim_pos
    omega
  have hofit1 : (lend d k - 1) * (d.nheads * d.headdim) < 2 ^ (32 - 1) := by omega
  have hofit2 : (d.headdim - 1) * 1 < 2 ^ (32 - 1) := by omega
  have houtlen : lend d k = 0 ∨ d.headdim = 0 ∨ lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim +
      (lend d k - 1) * (d.nheads * d.headdim) + (d.headdim - 1) * 1 < d.out.len := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · exact Or.inl h0
    refine Or.inr (Or.inr ?_)
    have e1 : (lc d k * d.chunk + (lend d k - 1)) * (d.nheads * d.headdim) ≤ (d.seqlen - 1) * (d.nheads * d.headdim) := 
      Nat.mul_le_mul_right _ (by omega)
    have e1' : (lc d k * d.chunk + (lend d k - 1)) * (d.nheads * d.headdim) =
        lc d k * d.chunk * (d.nheads * d.headdim) + (lend d k - 1) * (d.nheads * d.headdim) := Nat.add_mul _ _ _
    have e2 : (h + 1) * d.headdim ≤ d.nheads * d.headdim := Nat.mul_le_mul_right _ hh
    have e2' : (h + 1) * d.headdim = h * d.headdim + d.headdim := by rw [Nat.add_mul, Nat.one_mul]
    have e3 : (d.seqlen - 1) * (d.nheads * d.headdim) + d.nheads * d.headdim = d.seqlen * (d.nheads * d.headdim) := by
      rw [← Nat.succ_mul]; congr 1; have := T_pos hd; omega
    have := (out_len hd); have := hd.headdim_pos
    omega
  refine safe_store_tileAt d.out (e := lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim) (s0 := d.nheads * d.headdim)
    (s1 := 1) (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
    (M := lend d k) (N := d.headdim) ?_ ?_ ?_ ?_ ?_ ?_ hvout (subset_refl _) fun m' hread hframe hpres => ?_
  · exact Tile2.ptr_lane_sum_of_on (d := .bf16) d.out hOP
      (x := (IntV.ofNat (d.nheads * d.headdim) : I32) * offs_m.col BN)
      (y := offs_n.row BM * (IntV.ofNat 1 : I32))
      (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
      (M := lend d k) (N := d.headdim) (s0 := d.nheads * d.headdim) (s1 := 1)
      (fun i j hi => Tile2.mulCol_toInt_on hoo hHPv hofit1 i j hi)
      (fun i j hj => Tile2.rowMul_toInt_on hnn hone hofit2 i j hj) hofit0
  · exact maskAt_gen (fun ii => (widenI_toInt offs_m ii).trans (hom ii)) hnn hlimF hPv
  · exact houtlen
  · exact Tile2.inj_rowMajor (by norm_num) (by omega)
  · intro i i' _ _ h'; exact Fin.ext (by unfold rowOf at h'; omega)
  · intro j j' _ _ h'; exact Fin.ext (by unfold colOf at h'; omega)
  refine safe_ret ?_
  intro ii jj hii hjj hri hcj
  have hrow : lo d k ≤ rowOf d k pm ii ∧ rowOf d k pm ii < lend d k :=
    ⟨by unfold rowOf; omega, hri⟩
  have ht' : tokOf d k pm ii < d.seqlen := (tok_of_row hd hk hrow).1
  have hidx : lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim + rowOf d k pm ii * (d.nheads * d.headdim) +
      colOf pn jj * 1 = outIdx d (tokOf d k pm ii) h (colOf pn jj) := by
    unfold outIdx tokOf; ring
  refine ⟨out16.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩, ?_, fun hV => ?_⟩
  · unfold rdB
    rw [← hidx]
    exact hread ⟨ii, hii⟩ ⟨jj, hjj⟩ hri hcj
  · have hx0 : init.read .bf16 (d.x.ptr (xIdx d (tokOf d k pm ii) h (colOf pn jj) : Int)).addr =
        some (xr0.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) := by
      have e : xIdx d (lc d k * d.chunk) h 0 + rowOf d k pm ii * d.xT + colOf pn jj * 1 =
          xIdx d (tokOf d k pm ii) h (colOf pn jj) := by unfold xIdx tokOf; ring
      rw [← e]; exact hx1 ⟨ii, hii⟩ ⟨jj, hjj⟩ hri hcj
    refine final_fact hd hV ht' hh hcj (acc := t.1.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) (D := Dc.item)
      (xr := xr.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) (r := accF.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩)
      (hB hV ⟨ii, hii⟩ ⟨jj, hjj⟩ hri hcj) hD0 (hDc ()) hx0 (hxr (⟨ii, hii⟩, ⟨jj, hjj⟩, ()))
      (m := xDm.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) (hxDm (⟨ii, hii⟩, ⟨jj, hjj⟩, ()))
      (hma (⟨ii, hii⟩, ⟨jj, hjj⟩, ())) (ho (⟨ii, hii⟩, ⟨jj, hjj⟩, ()))

  case C => exact ⟨by norm_num, hom, hon, hok, widenI_toInt, hcsw, hlimF, hdAm⟩
  case hhi =>
    have h1 : (pmv + IntV.ofInt 1).toInt = ((pm + 1 : Nat) : Int) :=
      IntV.add_nat hpmv (by simpa using IntV.toInt_ofInt_one (w := 32) (by norm_num))
        (by simp only [BM] at *; omega)
    have h2 := IntV.mul_nat h1 (IntV.I32.toInt_ofNat (n := BM) (by norm_num [BM]))
      (show (pm + 1) * BM < 2 ^ (32 - 1) by have := hd.cs_le; simp only [BM] at *; omega)
    have hkm : ((pmv + IntV.ofInt 1) * (IntV.ofNat BM : I32)).toInt = ((BM * (pm + 1) : Nat) : Int) := by
      rw [h2, Nat.mul_comm]
    have e : ∀ a b : I32, (tl.iminimum (Tensor.scalar a) (Tensor.scalar b)).item = IntV.min a b :=
      fun _ _ => rfl
    rw [e, IntV.toInt_min, hkm, hlimF]; push_cast; rfl
  case hst0 =>
    have hxTv : (IntV.ofNat d.xT : I32).toInt = (d.xT : Int) := by
      refine IntV.I32.toInt_ofNat ?_
      have := hd.x_off; have : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
      omega
    have hok' : ∀ l : Fin BK, ((tl.arange 0 BK + (bc (IntV.ofNat (lo d k) : I32) : Tensor [BK] I32) : Tensor [BK] I32).get1 l).toInt =
        ((lo d k + BK * 0 + l : Nat) : Int) := fun l => by simpa using hok l
    have hlt1 : ∀ l : Fin BK, (lo d k + l) * 1 < 2 ^ (32 - 1) := by
      intro l; have := l.isLt; have := lo_lt hd hk; have := hd.cs_le; simp only [BK] at *; omega
    have hm : ∀ l : Fin BK, (((tl.arange 0 BK + (bc (IntV.ofNat (lo d k) : I32) : Tensor [BK] I32) : Tensor [BK] I32) *
        (bc (IntV.ofInt 1 : I32) : Tensor [BK] I32)).get (l, ())).toInt = (((lo d k + l) * 1 : Nat) : Int) := fun l => by
      rw [show ((tl.arange 0 BK + (bc (IntV.ofNat (lo d k) : I32) : Tensor [BK] I32) : Tensor [BK] I32) *
          (bc (IntV.ofInt 1 : I32) : Tensor [BK] I32)).get (l, ()) =
        ((tl.arange 0 BK + (bc (IntV.ofNat (lo d k) : I32) : Tensor [BK] I32) : Tensor [BK] I32).get1 l) * (IntV.ofInt 1 : I32) from rfl]
      exact IntV.mul_nat (hok l) hone' (hlt1 l)
    refine ⟨rfl, ?_, ?_, ?_, ?_, ?_⟩
    · intro ii l hrow
      exact Tile2.ptr_lane_on (d := .f32) d.cb hCBP (rows := offs_m)
        (cols := (tl.arange 0 BK + (bc (IntV.ofNat (lo d k) : I32) : Tensor [BK] I32) : Tensor [BK] I32))
        (a0 := (IntV.ofNat d.chunk : I32)) (a1 := (IntV.ofNat 1 : I32))
        (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun l : Fin BK => lo d k + BK * 0 + l)
        (M := d.chunk) (N := lo d k + BK) hom hok' hcsv hone
        (by have : (d.chunk - 1) * d.chunk ≤ 2 ^ 14 * 2 ^ 14 := Nat.mul_le_mul (by omega) hcs14
            simp only [BK] at *; omega) ii l hrow (by simp only [BK]; omega)
    · intro l jj hj
      exact Tile2.ptr_lane_on (d := .bf16) d.x hXP
        (rows := (tl.arange 0 BK + (bc (IntV.ofNat (lo d k) : I32) : Tensor [BK] I32) : Tensor [BK] I32)) (cols := offs_n)
        (a0 := (IntV.ofNat d.xT : I32)) (a1 := (IntV.ofNat 1 : I32))
        (ρ := fun l : Fin BK => lo d k + BK * 0 + l) (κ := fun jj : Fin BN => colOf pn jj)
        (M := lo d k + BK) (N := d.headdim) hok' hon hxTv hone
        (by have h1 : (lo d k + BK) * d.xT ≤ (2 * d.chunk + 64) * d.xT :=
              Nat.mul_le_mul_right _ (by simp only [BK]; omega)
            have e : (lo d k + BK - 1) * d.xT + d.xT = (lo d k + BK) * d.xT := by
              rw [← Nat.succ_mul]; congr 1
            have := hd.x_off
            have h3 : d.headdim ≤ d.nheads * d.headdim := Nat.le_mul_of_pos_left _ hd.nheads_pos
            have := hd.xT_ge
            have := hd.headdim_pos
            omega) l jj (by simp only [BK]; omega) hj
    · intro l
      show Ptr.offset _ _ = _
      rw [hDTP, Buf.ptr_offset, hm l]; congr 1; push_cast; ring
    · intro l
      show Ptr.offset _ _ = _
      rw [hDAP, Buf.ptr_offset, hm l]; congr 1; push_cast; ring
    · intro hV ii jj hri hcj
      obtain ⟨hfin, h1, h2⟩ := hA hV ii jj hri hcj
      exact loop_init (lTok_tile hd hk hri) hfin h1 h2

set_option maxHeartbeats 16000000 in
/-- **The signature `gen__chunk_scan_fwd_kernel_some_32`**: one program is safe on its tile. -/
theorem safe_some_32 {E : Env} {d : Inst} {init : Mem} (hd : d.ok) (hpre : Pre d init) (dev : Dev E)
    (hN : d.hasInit = true) (hb : d.BSD = 32) {i k pm pn h : Nat} (hi : i < gx d * d.nmeta * d.nheads)
    (hkd : kOf d i = k) (hpmd : pmOf d i = pm) (hpnd : pnOf d i = pn) (hhd : hOf d i = h) :
    Safe E (R d) (Wt d k pm pn h) (fun _ m => Qt d init k pm pn h m) init
      ((model d).body ((launch d).ctx i)) := by
  obtain ⟨hk, hh, hpm, hpn, ha⟩ := decode_lt hd hi
  rw [hkd] at hk; rw [hhd] at hh; rw [hpmd] at hpm; rw [hpnd] at hpn
  have S : Std d init E k pm pn h := std_of_pre hd hpre dev hk hpm hpn hh
  have Sf := S
  have pid1 : tl.program_id ((launch d).ctx i) 1 = IntV.ofNat k := by rw [pid1_eq, hkd]
  have pid2 : tl.program_id ((launch d).ctx i) 2 = IntV.ofNat h := by rw [pid2_eq, hhd]
  obtain ⟨-, hvcb, hvx, hvdt, hvdA, hvseq, hvC, hvst, hvD, hvin, hvci, hvco, hvout, hmeta, hcb0, -, -, -, -, -⟩ := Sf
  simp only [model, hN, Bool.false_eq_true, ite_false, ite_true,
    Translated.Claims.SsdChunkScan._chunk_scan_fwd_kernel]
  simp only [hb, Translated.Claims.SsdChunkScan.gen__chunk_scan_fwd_kernel_some_32, ofInt64_I32, ofInt63_I32, ofInt64_I64, ofInt32_I64]
  have hk31 : k < 2 ^ 31 := by have := hd.nmeta_lt; omega
  have hh31 : h < 2 ^ 31 := by have := hd.grid_z; omega
  have hcs := cs_pos hd
  have hcs31 : d.chunk < 2 ^ 31 := by have := hd.cs_le; omega
  have hcs14 := hd.cs_le
  have hnpn := npn_pos hd
  have hhi : lc d k = hostIdx d k := by simp [lc, hN]
  have hlo' : lo d k = hostOff d k := by simp [lo, hN]
  -- `pid_c = pid_bc // 1`
  have hpbc : (IntV.cast (tl.program_id ((launch d).ctx i) 1) : I64).toInt = (k : Int) := by
    rw [pid1]; exact cast_val (IntV.I32.toInt_ofNat hk31)
  have hone64 : (IntV.ofInt 1 : I64).toInt = 1 := by
    rw [ofInt1_I64]; simp
  refine safe_idiv1 (by rw [hpbc]; positivity) (by rw [hone64]; norm_num) (fun r1 h1 => ?_)
  have hpc : r1.item.toInt = (k : Int) := by rw [h1, hpbc, hone64]; simp
  have hone64n : (IntV.ofInt 1 : I64).toInt = ((1 : Nat) : Int) := by
    rw [ofInt1_I64]; exact IntV.toInt_ofNat (by norm_num)
  have hpb : (IntV.cast (tl.program_id ((launch d).ctx i) 1) - r1.item * (IntV.ofInt 1 : I64)).toInt
      = 0 := by
    have h := mul64 hpc hone64n (by omega : k * 1 < 2 ^ 62)
    have := IntV.toInt_sub hpbc h (by simp only [IntV.SFits]; push_cast; constructor <;> omega)
    rw [this]; push_cast; ring
  -- the metadata of the logical chunk
  have hneg1 : (IntV.cast (IntV.ofInt (-1) : I32) : I64).toInt = -1 := toInt_cast_neg1
  have hmk1 : IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) r1.item = true := by
    rw [IntV.lt_eq, hneg1, hpc, decide_eq_true_eq]; omega
  refine safe_load_scalar d.chunk_indices (idx := k) (mk := IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) r1.item)
    (fun _ => Buf.ptr_zero_add_int d.chunk_indices hpc) (fun _ => by have := idx_len hd hN; omega) (hvci hN)
    (fun _ => elem_R (E := chunk_indicesElems d) ⟨k, hk, rfl⟩ (hd.out_chunk_indices_disj hN))
    (fun vci hci1 hci2 => ?_)
  have hci : vci.item = (IntV.ofNat (lc d k) : I32) := by
    have := hmeta.2.1 hN k hk
    rw [hci1 hmk1] at this
    rw [hhi]; exact Option.some.inj this
  refine safe_load_scalar d.chunk_offsets (idx := k) (mk := IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) r1.item)
    (fun _ => Buf.ptr_zero_add_int d.chunk_offsets hpc) (fun _ => by have := offs_len hd hN; omega) (hvco hN)
    (fun _ => elem_R (E := chunk_offsetsElems d) ⟨k, hk, rfl⟩ (hd.out_chunk_offsets_disj hN))
    (fun vco hco1 hco2 => ?_)
  have hco' : vco.item = (IntV.ofNat (lo d k) : I32) := by
    have := hmeta.2.2 hN k hk
    rw [hco1 hmk1] at this
    rw [hlo']; exact Option.some.inj this
  -- `num_pid_n`, `pid_m`, `pid_n`
  have hP31 := P_small hd
  have hnum : (IntV.ofNat d.headdim + (IntV.ofNat (BN - 1) : I32)).toInt = ((d.headdim + (BN - 1) : Nat) : Int) :=
    IntV.add_nat (IntV.I32.toInt_ofNat (by omega)) (IntV.I32.toInt_ofNat (by norm_num [BN]))
      (by simp only [BN]; omega)
  have hbn : (IntV.ofNat BN : I32).toInt = (BN : Int) := IntV.I32.toInt_ofNat (by norm_num [BN])
  refine safe_idiv1 (by rw [hnum]; positivity) (by rw [hbn]; norm_num [BN]) (fun r2 h2 => ?_)
  have hnp : r2.item.toInt = (npn d : Int) := by
    rw [h2, hnum, hbn]; unfold npn; simp only [BN]; omega
  have hp0 : (tl.program_id ((launch d).ctx i) 0).toInt = ((i % gx d : Nat) : Int) := by
    rw [pid0_eq]; exact IntV.I32.toInt_ofNat (by have := hd.grid_lt; have := Nat.mod_le i (gx d); omega)
  refine safe_idiv1 (by rw [hp0]; positivity) (by rw [hnp]; exact_mod_cast hnpn) (fun r3 h3 => ?_)
  have hpmv : r3.item.toInt = (pm : Int) := by
    rw [h3, hp0, hnp, ← hpmd]; unfold pmOf; exact (Int.natCast_ediv _ _).symm
  refine safe_irem1 (by rw [hp0]; positivity) (by rw [hnp]; exact_mod_cast hnpn) (fun r4 h4 => ?_)
  have hpnv : r4.item.toInt = (pn : Int) := by
    rw [h4, hp0, hnp, ← hpnd]; unfold pnOf; exact (Int.natCast_emod _ _).symm
  -- the group of the head, twice
  have hph : (tl.program_id ((launch d).ctx i) 2).toInt = (h : Int) := by
    rw [pid2]; exact IntV.I32.toInt_ofNat hh31
  have hrat : ratio d < 2 ^ 31 := by
    have := hd.grid_z; unfold ratio; have := Nat.div_le_self d.nheads d.ngroups; omega
  have hratv : (IntV.ofNat (ratio d) : I32).toInt = (ratio d : Int) := IntV.I32.toInt_ofNat hrat
  have hratp := ratio_pos hd
  refine safe_idiv1 (by rw [hph]; positivity) (by rw [hratv]; exact_mod_cast hratp) (fun r5 h5 => ?_)
  have hg5 : r5.item.toInt = (grp d h : Int) := by
    rw [h5, hph, hratv]; exact (Int.natCast_ediv _ _).symm
  refine safe_idiv1 (by rw [hph]; positivity) (by rw [hratv]; exact_mod_cast hratp) (fun r6 h6 => ?_)
  have hg6 : r6.item.toInt = (grp d h : Int) := by
    rw [h6, hph, hratv]; exact (Int.natCast_ediv _ _).symm
  -- name the scalars
  generalize (IntV.cast (tl.program_id ((launch d).ctx i) 1) - r1.item * (IntV.ofInt 1 : I64)) = pb at hpb ⊢
  generalize r1.item = pc at hpc ⊢
  generalize vci.item = ci at hci ⊢
  generalize vco.item = co at hco' ⊢
  generalize r3.item = pmv at hpmv ⊢
  generalize r4.item = pnv at hpnv ⊢
  generalize r5.item = gcb at hg5 ⊢
  generalize r6.item = gC at hg6 ⊢
  generalize tl.program_id ((launch d).ctx i) 2 = phv at hph ⊢
  -- sizes
  have hlend := lend_le hd hk
  have hlc31 := meta_lt hd hk
  have hlcs := lc_start_lt hd hk
  have hT31 : d.seqlen < 2 ^ 31 := by have := hd.T_ctx; omega
  have hcit : ci.toInt = (lc d k : Int) := by rw [hci]; exact IntV.I32.toInt_ofNat hlc31.1
  have hcsv : (IntV.ofNat d.chunk : I32).toInt = (d.chunk : Int) := IntV.I32.toInt_ofNat hcs31
  have hTv : (IntV.ofNat d.seqlen : I32).toInt = (d.seqlen : Int) := IntV.I32.toInt_ofNat hT31
  have hcics : (ci * (IntV.ofNat d.chunk : I32)).toInt = ((lc d k * d.chunk : Nat) : Int) :=
    IntV.mul_nat hcit hcsv (show lc d k * d.chunk < 2 ^ (32 - 1) by omega)
  have hlimv : ((tl.iminimum (Tensor.scalar (IntV.ofNat d.chunk : I32))
      (Tensor.scalar ((IntV.ofNat d.seqlen : I32) - ci * (IntV.ofNat d.chunk : I32)))).item).toInt =
      (lm d k : Int) := by
    have h2 : ((IntV.ofNat d.seqlen : I32) - ci * (IntV.ofNat d.chunk : I32)).toInt =
        ((d.seqlen - lc d k * d.chunk : Nat) : Int) :=
      IntV.sub_nat (x := d.seqlen) hTv hcics (by omega) (by omega)
    have e : ∀ a b : I32, (tl.iminimum (Tensor.scalar a) (Tensor.scalar b)).item = IntV.min a b :=
      fun _ _ => rfl
    rw [e, IntV.toInt_min, hcsv, h2]
    unfold lm; push_cast; rfl
  -- the pointers
  have hnc1 := nc_pos hd
  have hT1 := T_pos hd
  have hnc : lc d k < d.nc := lc_lt hd hk
  have hlcs' : lc d k * d.chunk ≤ d.seqlen := hlcs.le
  have hcT31 : d.cT < 2 ^ 31 := by
    have : d.cT ≤ d.seqlen * d.cT := Nat.le_mul_of_pos_left _ hT1
    have := hd.c_arg; omega
  have hgN : grp d h * d.dstate < 2 ^ 31 := by
    have h1 : (grp d h) * d.dstate ≤ d.ngroups * d.dstate := Nat.mul_le_mul_right _ (grp_lt hd hh).le
    have := hd.cT_ge; omega
  have hN31 : d.dstate < 2 ^ 31 := by have := hd.N_le; have := hd.bsd_le; omega
  have hHnc : d.nheads * (d.nc * d.chunk) < 2 ^ 31 := hd.dt_i32
  have hnccs : d.nc * d.chunk < 2 ^ 31 := by
    have : d.nc * d.chunk ≤ d.nheads * (d.nc * d.chunk) := Nat.le_mul_of_pos_left _ hd.nheads_pos
    omega
  have hh_nc : h * (d.nc * d.chunk) < 2 ^ 31 := by
    have : h * (d.nc * d.chunk) ≤ d.nheads * (d.nc * d.chunk) := Nat.mul_le_mul_right _ hh.le
    omega
  have hlc_cs : lc d k * d.chunk < 2 ^ 31 := by omega
  have hCP : d.C.ptr 0 + (pb * (IntV.ofNat (d.seqlen * d.cT) : I32).cast +
      IntV.cast (ci * (IntV.ofNat d.chunk : I32) * (IntV.ofNat d.cT : I32)) +
      IntV.cast (gC * (IntV.ofNat d.dstate : I32))) =
      d.C.ptr ((lc d k * d.chunk * d.cT + grp d h * d.dstate : Nat) : Int) :=
    ptr_b' d.C hpb hcit hg6 hd.c_arg hcs31 hcT31 hN31 hgN hlc_cs
      (by have : lc d k * d.chunk * d.cT ≤ d.seqlen * d.cT := Nat.mul_le_mul_right _ hlcs'
          have := hd.c_arg; omega)
  have hHPN : d.nheads * PN d < 2 ^ 31 := by
    have : d.nheads * PN d ≤ d.nc * (d.nheads * PN d) := Nat.le_mul_of_pos_left _ hnc1
    have := (st_i32_PN hd); omega
  have hPN31 : PN d < 2 ^ 31 := by
    have : PN d ≤ d.nheads * PN d := Nat.le_mul_of_pos_left _ hd.nheads_pos
    omega
  have hhPN : h * PN d < 2 ^ 31 := by
    have h1 : h * PN d ≤ d.nheads * PN d := Nat.mul_le_mul_right _ hh.le
    omega
  have hkHPN : lc d k * (d.nheads * PN d) < 2 ^ 31 := by
    have h1 : lc d k * (d.nheads * PN d) ≤ d.nc * (d.nheads * PN d) := Nat.mul_le_mul_right _ hnc.le
    have := (st_i32_PN hd); omega
  have hSP : d.states.ptr 0 + pb * (IntV.ofNat (d.nc * (d.nheads * PN d)) : I32).cast +
      ci * (IntV.ofNat (d.nheads * PN d) : I32) + phv * (IntV.ofNat (PN d) : I32) =
      d.states.ptr ((lc d k * (d.nheads * PN d) + h * PN d : Nat) : Int) :=
    ptr_s' d.states hpb hcit hph (by have := (st_i32_PN hd); omega) hHPN hPN31 hhPN hkHPN
  have hcbA : d.nc * (d.ngroups * (d.chunk * d.chunk)) < 2 ^ 31 := hd.cb_i32
  have hGcs : d.ngroups * (d.chunk * d.chunk) < 2 ^ 31 := by
    have : d.ngroups * (d.chunk * d.chunk) ≤ d.nc * (d.ngroups * (d.chunk * d.chunk)) := Nat.le_mul_of_pos_left _ hnc1
    omega
  have hcs2 : d.chunk * d.chunk < 2 ^ 31 := by
    have : d.chunk * d.chunk ≤ d.ngroups * (d.chunk * d.chunk) := Nat.le_mul_of_pos_left _ hd.groups_pos
    omega
  have hgc : grp d h * (d.chunk * d.chunk) < 2 ^ 31 := by
    have : grp d h * (d.chunk * d.chunk) ≤ d.ngroups * (d.chunk * d.chunk) :=
      Nat.mul_le_mul_right _ (grp_lt hd hh).le
    omega
  have hkc : lc d k * (d.ngroups * (d.chunk * d.chunk)) < 2 ^ 31 := by
    have : lc d k * (d.ngroups * (d.chunk * d.chunk)) ≤ d.nc * (d.ngroups * (d.chunk * d.chunk)) :=
      Nat.mul_le_mul_right _ hnc.le
    omega
  have hCBP : d.cb.ptr 0 + (pb * (IntV.ofNat (d.nc * (d.ngroups * (d.chunk * d.chunk))) : I32).cast +
      IntV.cast (ci * (IntV.ofNat (d.ngroups * (d.chunk * d.chunk)) : I32)) +
      IntV.cast (gcb * (IntV.ofNat (d.chunk * d.chunk) : I32))) =
      d.cb.ptr (cbIdx d (lc d k) (grp d h) 0 0 : Int) := by
    rw [ptr_a' d.cb hpb hcit hg5 hcbA hGcs hcs2 hgc hkc]
    congr 1; unfold cbIdx; push_cast; ring
  have hxT31 : d.seqlen * d.xT < 2 ^ 31 := hd.x_arg
  have hxT : d.xT < 2 ^ 31 := by
    have : d.xT ≤ d.seqlen * d.xT := Nat.le_mul_of_pos_left _ hT1
    omega
  have hhP : h * d.headdim < 2 ^ 31 := by
    have := hd.xT_ge; have : h * d.headdim ≤ d.nheads * d.headdim := Nat.mul_le_mul_right _ hh.le
    have := hd.x_off
    have : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
    omega
  have hXP : d.x.ptr 0 + (pb * (IntV.ofNat (d.seqlen * d.xT) : I32).cast +
      IntV.cast (ci * (IntV.ofNat d.chunk : I32) * (IntV.ofNat d.xT : I32)) +
      IntV.cast (phv * (IntV.ofNat d.headdim : I32))) =
      d.x.ptr (xIdx d (lc d k * d.chunk) h 0 : Int) := by
    rw [ptr_b' d.x hpb hcit hph hxT31 hcs31 hxT (P_lt31 hd) hhP hlc_cs
      (by have : lc d k * d.chunk * d.xT ≤ d.seqlen * d.xT := Nat.mul_le_mul_right _ hlcs'; omega)]
    congr 1
  have hDTP : d.dt.ptr 0 + (pb * (IntV.ofNat (d.nheads * (d.nc * d.chunk)) : I32).cast +
      IntV.cast (ci * (IntV.ofNat d.chunk : I32)) +
      IntV.cast (phv * (IntV.ofNat (d.nc * d.chunk) : I32))) =
      d.dt.ptr (dtIdx d h (lc d k) 0 : Int) := by
    rw [ptr_a' d.dt hpb hcit hph hHnc hcs31 hnccs hh_nc hlc_cs]
    congr 1; unfold dtIdx; push_cast; ring
  have hDAP : d.dA.ptr 0 + (pb * (IntV.ofNat (d.nheads * (d.nc * d.chunk)) : I32).cast +
      IntV.cast (ci * (IntV.ofNat d.chunk : I32)) +
      IntV.cast (phv * (IntV.ofNat (d.nc * d.chunk) : I32))) =
      d.dA.ptr (dtIdx d h (lc d k) 0 : Int) := by
    rw [ptr_a' d.dA hpb hcit hph hHnc hcs31 hnccs hh_nc hlc_cs]
    congr 1; unfold dtIdx; push_cast; ring
  have hout31 : d.seqlen * (d.nheads * d.headdim) < 2 ^ 31 := hd.out_arg
  have hHP : d.nheads * d.headdim < 2 ^ 31 := by
    have : d.nheads * d.headdim ≤ d.seqlen * (d.nheads * d.headdim) := Nat.le_mul_of_pos_left _ hT1
    omega
  have hhP' : h * d.headdim < 2 ^ 31 := hhP
  have hOP : d.out.ptr 0 + (pb * (IntV.ofNat (d.seqlen * (d.nheads * d.headdim)) : I32).cast +
      IntV.cast (ci * (IntV.ofNat d.chunk : I32) * (IntV.ofNat (d.nheads * d.headdim) : I32)) +
      IntV.cast (phv * (IntV.ofNat d.headdim : I32))) =
      d.out.ptr ((lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim : Nat) : Int) :=
    ptr_b' d.out hpb hcit hph hout31 hcs31 hHP (P_lt31 hd) hhP' hlc_cs
      (by have : lc d k * d.chunk * (d.nheads * d.headdim) ≤ d.seqlen * (d.nheads * d.headdim) := Nat.mul_le_mul_right _ hlcs'
          omega)
  -- `seq_idx_prev`
  have hsip : d.seq_idx.ptr 0 + (pb * (IntV.ofNat d.seqlen : I32).cast +
      IntV.cast (ci * (IntV.ofNat d.chunk : I32) * (IntV.ofInt 1 : I32))) =
      d.seq_idx.ptr ((lc d k * d.chunk * 1 : Nat) : Int) := by
    rw [ofInt1_I32]
    exact ptr_c' d.seq_idx hpb hcit hT31 hcs31 (by norm_num) hlc_cs (by omega)
  have hneg : (-(IntV.ofInt 1 : I32)).toInt = -1 := by decide
  have hone32 : (IntV.ofInt 1 : I32).toInt = 1 := IntV.toInt_ofInt_one (by norm_num)
  have hle1 : IntV.le (IntV.ofInt 1 : I32) ci = decide (1 ≤ lc d k) := by
    rw [IntV.le_eq, hone32, hcit]; simp
  refine safe_load_scalar d.seq_idx (idx := lc d k * d.chunk - 1) (mk := IntV.le (IntV.ofInt 1 : I32) ci)
    ?_ ?_ hvseq
    (fun _ => elem_R (E := seq_idxElems d) ⟨lc d k * d.chunk - 1, by omega, rfl⟩ hd.out_seq_idx_disj)
    (fun vsp hsp1 hsp2 => ?_)
  · intro hmk
    rw [hle1] at hmk
    have hk1 : 1 ≤ lc d k * d.chunk := Nat.mul_pos (of_decide_eq_true hmk) hcs
    show (_ : Ptr .i32).offset _ = _
    rw [hsip, Buf.ptr_offset, hneg]
    congr 1
    push_cast [Nat.cast_sub hk1]; ring
  · intro hmk
    have := (seq_len hd)
    omega
  have hprev : vsp.item = (IntV.ofNat (prevReq d (lc d k)) : I32) := by
    by_cases hle : IntV.le (IntV.ofInt 1 : I32) ci = true
    · have h1 := hsp1 hle
      rw [hle1] at hle
      have hk1 : 1 ≤ lc d k := of_decide_eq_true hle
      have hk2 : 1 ≤ lc d k * d.chunk := Nat.mul_pos hk1 hcs
      have := hmeta.1 (lc d k * d.chunk - 1) (by omega)
      rw [h1] at this
      rw [Option.some.inj this]
      unfold prevReq; rw [ite_eq_left hk1]
    · have h2 := hsp2 (by simpa using hle)
      have hk0 : lc d k = 0 := by
        rw [hle1] at hle; simp at hle; omega
      rw [h2]; unfold prevReq; rw [hk0]; rfl
  generalize vsp.item = sp at hprev ⊢
  generalize (tl.iminimum (Tensor.scalar (IntV.ofNat d.chunk : I32))
    (Tensor.scalar ((IntV.ofNat d.seqlen : I32) - ci * (IntV.ofNat d.chunk : I32)))).item = lim at hlimv ⊢
  -- the first runtime `if`
  have hlo31 : lo d k < 2 ^ 31 := hlc31.2
  have hpmB : BM * pm < d.chunk := by unfold nmt at hpm; simp only [BM] at *; omega
  have hlolt := lo_lt hd hk
  have hmc : (pmv * (IntV.ofNat BM : I32) + co).toInt = ((pm * BM + lo d k : Nat) : Int) := by
    have h1 : (pmv * (IntV.ofNat BM : I32)).toInt = ((pm * BM : Nat) : Int) :=
      IntV.mul_nat hpmv (IntV.I32.toInt_ofNat (by norm_num [BM]))
        (show pm * BM < 2 ^ (32 - 1) by simp only [BM] at *; omega)
    have hcov : co.toInt = (lo d k : Int) := by rw [hco']; exact IntV.I32.toInt_ofNat hlo31
    exact IntV.add_nat h1 hcov (show pm * BM + lo d k < 2 ^ (32 - 1) by simp only [BM] at *; omega)
  have hcond1 : IntV.lt (pmv * (IntV.ofNat BM : I32) + co) lim = decide (pm * BM + lo d k < lm d k) := by
    rw [IntV.lt_eq, hmc, hlimv]; simp only [decide_eq_decide]; push_cast; try simp only [BM]; omega
  have hom : ∀ ii : Fin BM, ((bc (pmv * (IntV.ofNat BM : I32) + co) + tl.arange 0 BM : Tensor [BM] I32).get1 ii).toInt
      = (rowOf d k pm ii : Int) := fun ii => by
    have := IntV.I32.toInt_sadd_arange (n := BM) hmc (by simp only [BM] at *; omega) ii
    refine this.trans ?_; unfold rowOf; push_cast; ring
  have hd2 := fun (ii : Nat) (hri : RowOk d k pm ii) => (show rowOf d k pm ii < lm d k by
    unfold RowOk at hri; have : lend d k ≤ lm d k := by unfold lend; split_ifs <;> simp
    omega)
  -- the first runtime `if`: a block that leaves the state buffer's pointer, then the rest of the body
  try dsimp only
  refine Safe.bind_ro (Safe.mono (Q := (fun (a : Ptr .f32 × I32 × I32) (m : Mem) => m = init ∧ ∃ (u : Bool) (r : Nat),
      (u = true → d.hasInit = true ∧ r < d.nreq) ∧
      a.1 = (stBuf d u).ptr (stBase d u (lc d k) r h : Nat) ∧
      (∀ ii, RowOk d k pm ii → (d.hasInit && fromInit d (tokOf d k pm ii)) = u) ∧
      (u = true → ∀ ii, RowOk d k pm ii → reqOf d (tokOf d k pm ii) = r) ∧
      a.2.1 = IntV.ofNat d.dstate ∧ a.2.2 = IntV.ofNat 1)) ?_ (fun a m hq => ?_) (subset_refl _))
  · by_cases hc1 : IntV.lt (pmv * (IntV.ofNat BM : I32) + co) lim = true
    · rw [ite_eq_left hc1]
      try simp only [Prog.pure_eq, Prog.bind_eq, Prog.bind_assoc, Prog.ret_bind]
      rw [hcond1] at hc1
      have hlt1 : pm * BM + lo d k < lm d k := of_decide_eq_true hc1
      have hlmT : lm d k ≤ d.seqlen - lc d k * d.chunk := by unfold lm; exact min_le_right _ _
      have hT0 : lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1 < d.seqlen := by omega
      have hmc1 : ((pmv * (IntV.ofNat BM : I32) + co) * (IntV.ofInt 1 : I32)).toInt =
          (((pm * BM + lo d k) * 1 : Nat) : Int) := by
        rw [ofInt1_I32]
        exact IntV.mul_nat hmc (IntV.I32.toInt_ofNat (by norm_num))
          (show (pm * BM + lo d k) * 1 < 2 ^ (32 - 1) by simp only [BM] at *; omega)
      have hseqm : d.seq_idx.ptr 0 + (pb * (IntV.ofNat d.seqlen : I32).cast +
          IntV.cast (ci * (IntV.ofNat d.chunk : I32) * (IntV.ofInt 1 : I32))) +
          (pmv * (IntV.ofNat BM : I32) + co) * (IntV.ofInt 1 : I32) =
          d.seq_idx.ptr ((lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1 : Nat) : Int) := by
        show (_ : Ptr .i32).offset _ = _
        rw [hsip, Buf.ptr_offset, hmc1]
        congr 1
      have hidx : lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1 < d.seq_idx.len :=
        lt_of_lt_of_le hT0 (seq_len hd)
      obtain ⟨vm, hvm⟩ := d.seq_idx.read_some hvseq hidx
      refine safe_load1 (v0 := vm) ?_ ?_ ?_
      · rw [hseqm]; exact hvm
      · rw [hseqm]; exact ((d.seq_idx.span_sub_elems (S := seq_idxElems d)
          (j := lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1) ⟨_, by omega, rfl⟩).trans
          (elems_R (b := d.seq_idx) (S := seq_idxElems d) (E := seq_idxElems d) (subset_refl _) hd.out_seq_idx_disj))
      have hvmv : vm = (IntV.ofNat (reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1)) : I32) := by
        have := hmeta.1 _ hT0
        rw [hvm] at this
        exact Option.some.inj this
      have hcov : co.toInt = (lo d k : Int) := by rw [hco']; exact IntV.I32.toInt_ofNat hlo31
      have hreq31 := reqOf_lt hd (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1)
      have hcoeq : IntV.eq co (IntV.ofInt 0 : I32) = decide (lo d k = 0) := by
        rw [IntV.eq_eq, hcov, IntV.toInt_ofInt_zero]; simp
      have hltc : IntV.lt (IntV.ofInt 0 : I32) co = decide (0 < lo d k) := by
        rw [IntV.lt_eq, hcov, IntV.toInt_ofInt_zero]; simp
      have hspv : IntV.eq sp vm = decide (prevReq d (lc d k) =
          reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1)) := by
        rw [IntV.eq_eq, hprev, hvmv, IntV.I32.toInt_ofNat (prevReq_lt hd _),
          IntV.I32.toInt_ofNat hreq31]; simp
      have hrw : ∀ ii, RowOk d k pm ii →
          lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1 = lc d k * d.chunk + rowOf d k pm 0 := by
        intro ii hri; unfold rowOf; ring
      have hreqs : ∀ ii, RowOk d k pm ii →
          reqOf d (tokOf d k pm ii) = reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1) := by
        intro ii hri
        have hrow : lo d k ≤ rowOf d k pm ii ∧ rowOf d k pm ii < lend d k :=
          ⟨by unfold rowOf; omega, hri⟩
        have hrow0 : lo d k ≤ rowOf d k pm 0 ∧ rowOf d k pm 0 < lend d k :=
          ⟨by unfold rowOf; omega, by unfold RowOk at hri; unfold rowOf at *; omega⟩
        rw [hrw ii hri]
        exact req_same hd hN hk hrow hrow0
      have hcnd : (IntV.eq co (IntV.ofInt 0 : I32) && !IntV.eq sp vm ||
          IntV.lt (IntV.ofInt 0 : I32) co) = true ↔
          (0 < lo d k ∨ prevReq d (lc d k) ≠
            reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1)) := by
        rw [hcoeq, hspv, hltc]
        by_cases h0 : 0 < lo d k
        · simp [h0]
        · have : lo d k = 0 := by omega
          simp [this]
      have hfi : ∀ ii, RowOk d k pm ii → (fromInit d (tokOf d k pm ii) = true ↔
          (0 < lo d k ∨ prevReq d (lc d k) ≠
            reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1))) := by
        intro ii hri
        have hrow : lo d k ≤ rowOf d k pm ii ∧ rowOf d k pm ii < lend d k :=
          ⟨by unfold rowOf; omega, hri⟩
        have := fromInit_init hd hN hk hrow
        rw [← hreqs ii hri]
        exact this
      by_cases hc2 : (IntV.eq co (IntV.ofInt 0 : I32) && !IntV.eq sp vm ||
          IntV.lt (IntV.ofInt 0 : I32) co) = true
      · rw [ite_eq_left hc2]
        try simp only [Prog.pure_eq, Prog.bind_eq, Prog.bind_assoc, Prog.ret_bind]
        have hrlt : reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1) < d.nreq :=
          (reqOf_spec hd hT0).1
        refine safe_ret ⟨rfl, true, reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1),
          fun _ => ⟨hN, hrlt⟩, ?_, ?_, ?_, rfl, rfl⟩
        · show d.initst.ptr 0 + vm * (IntV.ofNat (d.nheads * PN d) : I32) + phv * (IntV.ofNat (PN d) : I32) = _
          have hvmt : vm.toInt = (reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1) : Int) := by
            rw [hvmv]; exact IntV.I32.toInt_ofNat hreq31
          have hr1 : reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1) * (d.nheads * PN d) < 2 ^ 31 := by
            have h1 : reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1) ≤ d.nreq - 1 := by omega
            have h2 := (init_i32_PN hd hN)
            have := Nat.mul_le_mul_right (d.nheads * PN d) h1
            omega
          exact ptr_i d.initst hvmt hph hHPN hPN31 hr1 hhPN
        · intro ii hri
          have := (hfi ii hri).mpr (hcnd.mp hc2)
          simp [hN, this]
        · intro _ ii hri; exact hreqs ii hri
      · rw [ite_eq_right hc2]
        try simp only [Prog.pure_eq, Prog.bind_eq, Prog.bind_assoc, Prog.ret_bind]
        refine safe_ret ⟨rfl, false, 0, fun h' => absurd h' (by simp), ?_, ?_,
          fun h' => absurd h' (by simp), rfl, rfl⟩
        · simp only [stBuf, stBase, Bool.false_eq_true, ite_false]; exact hSP
        · intro ii hri
          have : ¬ fromInit d (tokOf d k pm ii) = true := fun h' => hc2 (hcnd.mpr ((hfi ii hri).mp h'))
          simp [this]
    · rw [ite_eq_right hc1]
      try simp only [Prog.pure_eq, Prog.bind_eq, Prog.bind_assoc, Prog.ret_bind]
      have hnone : ∀ ii, RowOk d k pm ii → False := by
        intro ii hri
        apply hc1
        rw [hcond1]
        have h1 : lo d k + 64 * pm + ii < lm d k := by
          have := hd2 ii hri; unfold rowOf at this; simpa [BM] using this
        exact decide_eq_true (by simp only [BM]; omega)
      refine safe_ret ⟨rfl, false, 0, fun h' => absurd h' (by simp), ?_,
        fun ii hri => (hnone ii hri).elim, fun h' => absurd h' (by simp), rfl, rfl⟩
      · simp only [stBuf, stBase, Bool.false_eq_true, ite_false]; exact hSP


  obtain ⟨pp, hdimS, dstS⟩ := a
  obtain ⟨hmi, u, r, hui, hS, hu, hr, hhd, hds⟩ := hq
  subst m
  try dsimp only at hS hhd hds ⊢
  have hcs31 : d.chunk < 2 ^ 31 := by have := hd.cs_le; omega
  have hcsv : (IntV.ofNat d.chunk : I32).toInt = (d.chunk : Int) := IntV.I32.toInt_ofNat hcs31
  have hlc31 := meta_lt hd hk
  have hlend := lend_le hd hk
  have hlo := lo_lt hd hk
  -- the columns
  have hP256 := P_small hd
  have hpnB : BN * pn < d.headdim + 64 := by unfold npn at hpn; simp only [BN] at *; omega
  have hbn : (pnv * (IntV.ofNat BN : I32)).toInt = ((pn * BN : Nat) : Int) :=
    IntV.mul_nat hpnv (IntV.I32.toInt_ofNat (by norm_num [BN])) (by simp only [BN] at *; omega)
  have hon : ∀ jj : Fin BN, ((bc (pnv * (IntV.ofNat BN : I32)) + tl.arange 0 BN : Tensor [BN] I32).get1 jj).toInt
      = (colOf pn jj : Int) := fun jj => by
    have := IntV.I32.toInt_sadd_arange (n := BN) hbn (by simp only [BN] at *; omega) jj
    refine this.trans ?_; unfold colOf; push_cast; ring
  -- `dA_cs_m`
  have hrowlt : ∀ l : Fin BM, rowOf d k pm l < 2 ^ 31 := fun l => by
    have := rowOf_lt hd hk hpm l.isLt; have := hd.cs_le; omega
  refine safe_load_vec d.dA (g := fun l : Fin BM => dtIdx d h (lc d k) 0 + rowOf d k pm l)
    (en := fun l : Fin BM => decide (rowOf d k pm l < d.chunk)) ?_ ?_ ?_ hvdA
    (fun l hl => elem_R (E := dAElems d) ⟨h, lc d k, rowOf d k pm l, hh, hnc, by simpa using hl,
      by unfold dAIdx dtIdx; ring⟩ hd.out_dA_disj) (fun dAm hd1 hd2 => ?_)
  · intro l
    rw [Tensor.get1_lt, Tensor.get1_full, IntV.lt_eq, hom l, hcsv]
    simp
  · intro l hl
    exact ptr_vec_lane d.dA hDAP hom hrowlt l
  · intro l hl
    have hl' : rowOf d k pm l < d.chunk := by simpa using hl
    have := dtIdx_lt hd hk hh (u := rowOf d k pm l) hl'
    have e : dtIdx d h (lc d k) 0 + rowOf d k pm l = dtIdx d h (lc d k) (rowOf d k pm l) := by
      unfold dtIdx; ring
    show dtIdx d h (lc d k) 0 + rowOf d k pm l < d.dA.len
    rw [e]; exact lt_of_lt_of_le this (dA_len hd)
  have hdAm : ∀ ii : Fin BM, RowOk d k pm ii → ∃ v : F32,
      init.read .f32 (d.dA.ptr (dtIdx d h (lc d k) (rowOf d k pm ii) : Int)).addr = some v ∧
        dAm.get1 ii = v := by
    intro ii hri
    have hl : rowOf d k pm ii < d.chunk := by unfold RowOk at hri; omega
    have e : dtIdx d h (lc d k) 0 + rowOf d k pm ii = dtIdx d h (lc d k) (rowOf d k pm ii) := by
      unfold dtIdx; ring
    refine ⟨dAm.get1 ii, ?_, rfl⟩
    have := hd1 ii (by simpa using hl)
    rw [← e]; exact this
  -- `c_idx_n`
  have hone64 : (IntV.ofInt 1 : I64).toInt = ((1 : Nat) : Int) := by
    simpa using IntV.toInt_ofInt_one (w := 64) (by norm_num)
  have hk1 : (pc + (IntV.ofInt 1 : I64)).toInt = ((k + 1 : Nat) : Int) :=
    IntV.add_nat hpc hone64 (by have := hd.nmeta_lt; show k + 1 < 2 ^ (64 - 1); omega)
  have hnm : (IntV.cast (IntV.ofNat d.nmeta : I32) : I64).toInt = (d.nmeta : Int) :=
    cast_ofNat (by have := hd.nmeta_lt; omega)
  have hmk : (IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pc &&
      IntV.lt (pc + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)) =
      decide (k + 1 < d.nmeta) := by
    rw [IntV.lt_eq, IntV.lt_eq, toInt_cast_neg1, hpc, hk1, hnm]
    have : (-1 : Int) < (k : Int) := by omega
    simp [this]
    omega
  refine safe_load_scalar d.chunk_indices (idx := k + 1) (mk := IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pc &&
      IntV.lt (pc + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)) ?_ ?_ (hvci hN)
    (fun hmk' => elem_R (E := chunk_indicesElems d) ⟨k + 1, by
      rw [hmk] at hmk'; have := of_decide_eq_true hmk'; omega, rfl⟩ (hd.out_chunk_indices_disj hN))
    (fun v hv1 hv2 => ?_)
  · intro hmk'
    exact Buf.ptr_zero_add_int d.chunk_indices hk1
  · intro hmk'
    rw [hmk] at hmk'
    have := idx_len hd hN
    have := of_decide_eq_true hmk'
    omega
  have hhi : lc d k = hostIdx d k := by simp [lc, hN]
  have hlo' : lo d k = hostOff d k := by simp [lo, hN]
  have hcn : v.item = if k + 1 < d.nmeta then (IntV.ofNat (hostIdx d (k + 1)) : I32)
      else IntV.ofInt (-1) := by
    by_cases hlt : k + 1 < d.nmeta
    · rw [ite_eq_left hlt]
      have hm : (IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pc &&
          IntV.lt (pc + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)) = true := by
        rw [hmk]; simpa using hlt
      have h1 := hv1 hm
      have h2 := hmeta.2.1 hN (k + 1) hlt
      rw [h1] at h2
      exact Option.some.inj h2
    · rw [ite_eq_right hlt]
      have hm : (IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pc &&
          IntV.lt (pc + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)) = false := by
        rw [hmk]; simpa using hlt
      exact hv2 hm
  subst hci hco'
  have hlcv : (IntV.ofNat (lc d k) : I32).toInt = (lc d k : Int) := IntV.I32.toInt_ofNat hlc31.1
  have hlov : (IntV.ofNat (lo d k) : I32).toInt = (lo d k : Int) := IntV.I32.toInt_ofNat hlc31.2
  have hceq : IntV.eq (IntV.ofNat (lc d k) : I32) v.item =
      decide (k + 1 < d.nmeta ∧ hostIdx d (k + 1) = hostIdx d k) := by
    rw [IntV.eq_eq, hcn, hlcv]
    by_cases hlt : k + 1 < d.nmeta
    · have hm := meta_lt hd hlt
      rw [ite_eq_left hlt, IntV.I32.toInt_ofNat (by simpa [lc, hN] using hm.1)]
      simp only [hlt, true_and, decide_eq_decide]; rw [hhi]; omega
    · rw [ite_eq_right hlt, IntV.toInt_ofInt_neg_one (by norm_num)]
      simp only [hlt, false_and, decide_false, decide_eq_false_iff_not]; omega
  have hlt0 : IntV.lt (IntV.ofInt 0 : I32) (IntV.ofNat (lo d k)) = decide (0 < lo d k) := by
    rw [IntV.lt_eq, IntV.toInt_ofInt_zero, hlov]; simp

  try dsimp only
  refine Safe.bind_ro (Safe.mono (Q := (fun (a : I32 × F32) (m : Mem) => m = init ∧ a.1.toInt = (lend d k : Int) ∧
      ((0 < lo d k ∧ ∃ b : F32, init.read .f32
        (d.dA.ptr (dtIdx d h (lc d k) (lo d k - 1) : Int)).addr = some b ∧ a.2 = b) ∨
       (lo d k = 0 ∧ a.2 = zf32)))) ?_ (fun a m hq => ?_) (subset_refl _))
  · try dsimp only
    by_cases hc : (IntV.eq (IntV.ofNat (lc d k) : I32) v.item || IntV.lt (IntV.ofInt 0 : I32)
        (IntV.ofNat (lo d k))) = true
    · rw [ite_eq_left hc]
      refine safe_load_scalar d.chunk_offsets (idx := k + 1) (mk := IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pc &&
        IntV.lt (pc + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)) ?_ ?_ (hvco hN)
        (fun hmk' => elem_R (E := chunk_offsetsElems d) ⟨k + 1, by
          rw [hmk] at hmk'; have := of_decide_eq_true hmk'; omega, rfl⟩ (hd.out_chunk_offsets_disj hN))
        (fun v2 hv1' hv2' => ?_)
      · intro _; exact Buf.ptr_zero_add_int d.chunk_offsets hk1
      · intro hmk'
        rw [hmk] at hmk'
        have := offs_len hd hN
        have := of_decide_eq_true hmk'
        omega
      have hcoffn : v2.item = if k + 1 < d.nmeta then (IntV.ofNat (hostOff d (k + 1)) : I32)
          else IntV.ofNat d.chunk := by
        by_cases hlt : k + 1 < d.nmeta
        · rw [ite_eq_left hlt]
          have hm : (IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pc &&
              IntV.lt (pc + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)) =
              true := by rw [hmk]; simpa using hlt
          have h2 := hmeta.2.2 hN (k + 1) hlt
          rw [hv1' hm] at h2
          exact Option.some.inj h2
        · rw [ite_eq_right hlt]
          have hm : (IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pc &&
              IntV.lt (pc + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)) =
              false := by rw [hmk]; simpa using hlt
          exact hv2' hm
      -- the decay boundary
      have hone32 : (IntV.ofInt 1 : I32).toInt = 1 := IntV.toInt_ofInt_one (by norm_num)
      have hco1 : ((IntV.ofNat (lo d k) : I32) - IntV.ofInt 1).toInt = (lo d k : Int) - 1 :=
        IntV.toInt_sub hlov hone32 (by
          simp only [IntV.SFits]; have := hlc31.2; constructor <;> omega)
      have hmkb : (IntV.lt (IntV.ofInt (-1) : I32) ((IntV.ofNat (lo d k) : I32) - IntV.ofInt 1) &&
          IntV.lt (IntV.ofNat (lo d k) : I32) (IntV.ofNat d.chunk)) = decide (0 < lo d k) := by
        rw [IntV.lt_eq, IntV.lt_eq, IntV.toInt_ofInt_neg_one (by norm_num), hco1, hlov, hcsv]
        have := lo_lt hd hk
        by_cases h0 : 0 < lo d k
        · simp [h0, this]
        · have : lo d k = 0 := by omega
          simp [this]
      have eite : ∀ (c : Bool) (a b : I32),
          (if c = true then (Prog.ret a : Prog I32) else Prog.ret b) = Prog.ret (if c = true then a else b) :=
        fun c a b => by split <;> rfl
      simp only [Prog.pure_eq, Prog.bind_eq, eite, Prog.ret_bind, Prog.bind_assoc]
      refine safe_load_scalar d.dA (idx := dtIdx d h (lc d k) (lo d k - 1))
        (mk := IntV.lt (IntV.ofInt (-1) : I32) ((IntV.ofNat (lo d k) : I32) - IntV.ofInt 1) &&
          IntV.lt (IntV.ofNat (lo d k) : I32) (IntV.ofNat d.chunk)) ?_ ?_ hvdA
        (fun hm => elem_R (E := dAElems d) ⟨h, lc d k, lo d k - 1, hh, hnc, by
          have := lo_lt hd hk; omega, rfl⟩ hd.out_dA_disj) (fun vb hb1 hb2 => ?_)
      · intro hm
        rw [hmkb] at hm
        have h0 : 0 < lo d k := of_decide_eq_true hm
        show Ptr.offset (_ : Ptr .f32) _ = _
        have h1 : (((IntV.ofNat (lo d k) : I32) - IntV.ofInt 1) * (IntV.ofInt 1 : I32)).toInt =
            ((lo d k - 1 : Nat) : Int) := by
          have := IntV.mul_nat (a := ((IntV.ofNat (lo d k) : I32) - IntV.ofInt 1)) (b := (IntV.ofInt 1 : I32))
            (x := lo d k - 1) (y := 1) (by rw [hco1]; push_cast [Nat.cast_sub h0]; ring)
            (by decide) (show (lo d k - 1) * 1 < 2 ^ (32 - 1) by omega)
          rw [this]; simp
        rw [hDAP, Buf.ptr_offset, h1]
        congr 1
      · intro hm
        rw [hmkb] at hm
        have h0 : 0 < lo d k := of_decide_eq_true hm
        have := dtIdx_lt hd hk hh (u := lo d k - 1) (by have := lo_lt hd hk; omega)
        exact lt_of_lt_of_le this (dA_len hd)
      have hbd : ((0 < lo d k ∧ ∃ b : F32, init.read .f32
          (d.dA.ptr (dtIdx d h (lc d k) (lo d k - 1) : Int)).addr = some b ∧ vb.item = b) ∨
          (lo d k = 0 ∧ vb.item = zf32)) := by
        by_cases h0 : 0 < lo d k
        · have hm : (IntV.lt (IntV.ofInt (-1) : I32) ((IntV.ofNat (lo d k) : I32) - IntV.ofInt 1) &&
              IntV.lt (IntV.ofNat (lo d k) : I32) (IntV.ofNat d.chunk)) = true := by
            rw [hmkb]; simpa using h0
          exact Or.inl ⟨h0, vb.item, hb1 hm, rfl⟩
        · have hm : (IntV.lt (IntV.ofInt (-1) : I32) ((IntV.ofNat (lo d k) : I32) - IntV.ofInt 1) &&
              IntV.lt (IntV.ofNat (lo d k) : I32) (IntV.ofNat d.chunk)) = false := by
            rw [hmkb]; simpa using h0
          exact Or.inr ⟨by omega, hb2 hm⟩
      refine safe_ret ⟨rfl, ?_, hbd⟩
      try dsimp only
      have hlt' := lend_eq_init hd hN hk
      have e32 : ∀ a b : I32, (tl.iminimum (Tensor.scalar a) (Tensor.scalar b)).item = IntV.min a b :=
        fun _ _ => rfl
      by_cases hq : (IntV.ofNat (lc d k) : I32).eq v.item = true
      · rw [ite_eq_left hq]
        rw [hceq] at hq
        have hq' := of_decide_eq_true hq
        have hoff : v2.item = IntV.ofNat (hostOff d (k + 1)) := by rw [hcoffn, ite_eq_left hq'.1]
        have hoffv : (IntV.ofNat (hostOff d (k + 1)) : I32).toInt = (hostOff d (k + 1) : Int) :=
          IntV.I32.toInt_ofNat (by have := (meta_lt hd hq'.1).2; simpa [lo, hN] using this)
        rw [e32, IntV.toInt_min, hoff, hoffv, hlimv, hlt'.1 hq']
        push_cast; rfl
      · rw [ite_eq_right hq]
        rw [hceq] at hq
        rw [hlimv, (hlt'.2 (by simpa using hq))]
    · rw [ite_eq_right hc]
      have hc' : ¬ ((k + 1 < d.nmeta ∧ hostIdx d (k + 1) = hostIdx d k) ∨ 0 < lo d k) := by
        intro h'
        apply hc
        rw [Bool.or_eq_true, hceq, hlt0]
        simpa using h'
      push Not at hc'
      have hlend : lend d k = lm d k := by
        unfold lend; rw [ite_eq_right]; intro hh'; exact (hc'.1 hh'.2.1 hh'.2.2) |>.elim
      have hlo0 : lo d k = 0 := by omega
      refine safe_ret ⟨rfl, ?_, Or.inr ⟨hlo0, rfl⟩⟩
      try dsimp only
      rw [hlend]; exact hlimv
  obtain ⟨lim', boundary⟩ := a
  obtain ⟨hmi, hlimF, hbd⟩ := hq
  subst m
  try dsimp only at hlimF hbd ⊢
  refine safe_sub (fun xt hxt => ?_)
  refine safe_math (fun i => dev.expTotal _) (fun ex hex => ?_)
  have hcs31 : d.chunk < 2 ^ 31 := by have := hd.cs_le; omega
  have hpmB : BM * pm < d.chunk := by unfold nmt at hpm; simp only [BM] at *; have := cs_pos hd; omega
  generalize (bc (pmv * (IntV.ofNat BM : I32) + (IntV.ofNat (lo d k) : I32)) + tl.arange 0 BM : Tensor [BM] I32) = offs_m at hom ⊢
  generalize ((bc (pnv * (IntV.ofNat BN : I32)) : Tensor [BN] I32) + tl.arange 0 BN : Tensor [BN] I32) = offs_n at hon ⊢
  have homw : ∀ ii : Fin BM, ((widenI offs_m).get1 ii).toInt = (rowOf d k pm ii : Int) :=
    fun ii => (widenI_toInt offs_m ii).trans (hom ii)
  have hlend := lend_le hd hk
  have hcsp := cs_pos hd
  have hg := grp_lt hd hh
  have hN31 : d.dstate < 2 ^ 31 := by have := hd.N_le; have := hd.bsd_le; omega
  have hcT31 : d.cT < 2 ^ 31 := by
    have := hd.c_off; nlinarith [hd.cT_ge, hd.dstate_pos, hd.groups_pos, Nat.zero_le 32]
  have hcT : (IntV.ofNat d.cT : I32).toInt = (d.cT : Int) := IntV.I32.toInt_ofNat hcT31
  have hone : (IntV.ofNat 1 : I32).toInt = ((1 : Nat) : Int) := IntV.I32.toInt_ofNat (by norm_num)
  have hNv : (IntV.ofNat d.dstate : I32).toInt = (d.dstate : Int) := IntV.I32.toInt_ofNat hN31
  have hkd : ∀ n : Fin 32, ((tl.arange 0 32 : Tensor [32] I32).get1 n).toInt = (n.val : Int) :=
    fun n => IntV.I32.toInt_tl_arange (n := 32) (by have := hd.bsd_le; omega) n
  -- the `[BM, BSD]` tile of `C`
  have hCfit : (lend d k - 1) * d.cT + (d.dstate - 1) * 1 < 2 ^ (32 - 1) := by
    have h1 : (lend d k - 1) * d.cT ≤ (2 * d.chunk + 64) * d.cT :=
      Nat.mul_le_mul_right _ (by omega)
    have := hd.c_off; have := hd.N_le; omega
  have hCp := Tile2.ptr_lane_on (d := .bf16) d.C hCP (rows := offs_m) (cols := tl.arange 0 32)
    (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun n : Fin 32 => n.val) hom hkd hcT hone hCfit
  have hClen : lend d k = 0 ∨ d.dstate = 0 ∨
      lc d k * d.chunk * d.cT + grp d h * d.dstate + (lend d k - 1) * d.cT + (d.dstate - 1) * 1 < d.C.len := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · exact Or.inl h0
    refine Or.inr (Or.inr ?_)
    have e1 : (lc d k * d.chunk + (lend d k - 1)) * d.cT ≤ (d.seqlen - 1) * d.cT :=
      Nat.mul_le_mul_right _ (by omega)
    have e1' : (lc d k * d.chunk + (lend d k - 1)) * d.cT =
        lc d k * d.chunk * d.cT + (lend d k - 1) * d.cT := Nat.add_mul _ _ _
    have e2 : (grp d h + 1) * d.dstate ≤ d.ngroups * d.dstate := grp_mul_le hd hh d.dstate
    have e2' : (grp d h + 1) * d.dstate = grp d h * d.dstate + d.dstate := by rw [Nat.add_mul, Nat.one_mul]
    have := (C_len hd)
    have := hd.dstate_pos
    omega
  -- the `[BSD, BN]` tile of the state
  have hdsv : dstS.toInt = ((1 : Nat) : Int) := by rw [hds]; exact hone
  have hdhv : hdimS.toInt = (d.dstate : Int) := by rw [hhd]; exact hNv
  have hP31 : d.headdim < 2 ^ 31 := P_lt31 hd
  have hPv : (IntV.ofNat d.headdim : I32).toInt = (d.headdim : Int) := IntV.I32.toInt_ofNat hP31
  have hPN31 : d.headdim * d.dstate < 2 ^ 31 := by
    have h1 := (st_i32_PN hd)
    have h2 : d.headdim * d.dstate ≤ d.nc * (d.nheads * PN d) := by
      have h3 : 1 ≤ d.nc * d.nheads := Nat.mul_pos (nc_pos hd) hd.nheads_pos
      calc d.headdim * d.dstate = 1 * (d.headdim * d.dstate) := (Nat.one_mul _).symm
        _ ≤ (d.nc * d.nheads) * (d.headdim * d.dstate) := Nat.mul_le_mul_right _ h3
        _ = d.nc * (d.nheads * PN d) := by unfold PN; ring
    omega
  have hSfit0 : (d.dstate - 1) * 1 < 2 ^ (32 - 1) := by omega
  have hSfit1 : (d.headdim - 1) * d.dstate < 2 ^ (32 - 1) := by
    have : (d.headdim - 1) * d.dstate ≤ d.headdim * d.dstate := Nat.mul_le_mul_right _ (by omega)
    omega
  have hSfit : (d.dstate - 1) * 1 + (d.headdim - 1) * d.dstate < 2 ^ (32 - 1) := by
    have : (d.headdim - 1) * d.dstate + d.dstate ≤ d.headdim * d.dstate := by
      have := hd.headdim_pos
      exact le_of_eq (by rw [← Nat.succ_mul]; congr 1; omega)
    have := hd.dstate_pos
    omega
  have huc : u = false → lc d k < d.nc := fun _ => lc_lt hd hk
  have hSlen : d.dstate = 0 ∨ d.headdim = 0 ∨ stBase d u (lc d k) r h + (d.dstate - 1) * 1 + (d.headdim - 1) * d.dstate <
      (stBuf d u).len := Or.inr (Or.inr (st_len hd hh huc hui))
  refine safe_convert (fun _ => exists_conv_f32_bf16 _ _) (fun z hz => ?_)
  have hz0 : ∀ i j, z.get2 i j = FloatV.ofPat 0 := fun i j =>
    convRel_zf32 (by have := hz (i, j, ()); simp only [tl.full] at this; exact this)
  refine safe_load_tileAt d.C (e := lc d k * d.chunk * d.cT + grp d h * d.dstate) (s0 := d.cT) (s1 := 1)
    (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun n : Fin 32 => n.val) (M := lend d k)
    (N := d.dstate) ?_ ?_ ?_ hvC ?_ fun vC hv1 hv2 => ?_
  · exact hCp
  · exact maskAt_gen homw hkd hlimF hNv
  · exact hClen
  · exact tile_C_R hd hlend.2 hg le_rfl _ _
  refine safe_load_tileAt (stBuf d u) (e := stBase d u (lc d k) r h) (s0 := 1) (s1 := d.dstate)
    (ρ := fun n : Fin 32 => n.val) (κ := fun jj : Fin BN => colOf pn jj) (M := d.dstate)
    (N := d.headdim) ?_ ?_ ?_ (stBuf_valid hvst hvin u (fun h' => (hui h').1)) ?_ fun vS hS1 hS2 => ?_
  · exact Tile2.ptr_lane_sum_swap_of_on (stBuf d u) hS
      (fun i j hi => Tile2.colMul_toInt_on hkd hdsv hSfit0 i j hi)
      (fun i j hj => Tile2.rowMul_toInt_on hon hdhv hSfit1 i j hj) hSfit
  · exact maskAt_gen hkd hon hNv hPv
  · exact hSlen
  · exact tile_st_R hd u (fun h' => (hui h').1) huc (fun h' => (hui h').2) hh _ _
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun b1 hb1 => ?_)
  refine safe_dot (dev.dotTotal _ _ _) (fun rr hrr => ?_)
  refine safe_mul (fun acc hacc => ?_)
  have hA : APost d init k pm pn h acc := by
    intro hV ii jj hri hcj
    have hrow : lo d k ≤ rowOf d k pm ii ∧ rowOf d k pm ii < lend d k := ⟨by unfold rowOf; omega, hri⟩
    obtain ⟨ht, hchk, -, -⟩ := tok_of_row hd hk hrow
    have ht' : tokOf d k pm ii < d.seqlen := ht
    have hchk' : chk d (tokOf d k pm ii) = lc d k := hchk
    have hrow' : rowOf d k pm ii < lend d k := hri
    refine accA_fact (P := E.P) dev.dotAcc hd hV ht' hh hcj (hbs := hb) ?hsc hrr ?_ ?_ (hacc (ii, jj, ()))
    · -- the scale of the state term
      obtain ⟨hT, hchk2, hmod, hlOff⟩ := tok_of_row hd hk hrow
      replace hlOff := hlOff hN
      have hT' : tokOf d k pm ii < d.seqlen := hT
      have hmod' : tokOf d k pm ii % d.chunk = rowOf d k pm ii := hmod
      have hlOff' : lOff d (tokOf d k pm ii) = lo d k := hlOff
      obtain ⟨a, hra, hav⟩ := hdAm ii hri
      refine scale_init (P := E.P) dev.expAcc hd hV hN hT' hh (p := 0) hd.headdim_pos (a := a)
        (b := boundary) (xt := xt.get1 ii) ?_ ?_ ?_ ?_
      · rw [hchk', hmod']; exact hra
      · rw [hlOff', hchk']
        rcases hbd with ⟨h0, b, hrb, hbb⟩ | ⟨h0, hbb⟩
        · exact Or.inl ⟨h0, by rw [hbb]; exact hrb⟩
        · exact Or.inr ⟨h0, hbb⟩
      · have h1 := hxt (ii, ())
        have e1 : dAm.get (ii, ()) = a := hav
        rw [e1] at h1
        exact h1
      · exact hex (ii, ())
    · intro n
      have e : cIdx d (tokOf d k pm ii) (grp d h) n =
          lc d k * d.chunk * d.cT + grp d h * d.dstate + rowOf d k pm ii * d.cT + n * 1 := by
        unfold cIdx tokOf; ring
      refine ⟨fun hn => ?_, fun hn => ?_⟩
      · rw [e]; exact hv1 ii n hrow' hn
      · exact (hv2 ii n (by omega) z rfl).trans (hz0 ii n)
    · intro n
      refine ⟨vS.get2 n jj, ?_, fun hn => ?_, fun hn => ?_⟩
      · exact hb1 (n, jj, ())
      · have e : stSrc d (tokOf d k pm ii) h (colOf pn jj) n =
            (stBuf d u).ptr ((stBase d u (lc d k) r h + n * 1 + colOf pn jj * d.dstate : Nat) : Int) := by
          unfold stSrc
          rw [hu ii hri, hchk']
          cases u
          · simp only [stBase, Bool.false_eq_true, ite_false]; congr 2; ring
          · rw [hr rfl ii hri]; congr 2; ring
        rw [e]; exact hS1 n jj hn hcj
      · exact hS2 n jj (by omega) (bc zf32) rfl

  -- phase B: the loop over the chunk's tokens (line 397)
  have hone' : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := by decide
  have hcsw : (IntV.ofNat d.chunk : I32).toInt = (d.chunk : Int) := hcsv
  have hok : ∀ l : Fin BK, ((tl.arange 0 BK + (bc (IntV.ofNat (lo d k) : I32) : Tensor [BK] I32) : Tensor [BK] I32).get1 l).toInt =
      ((lo d k + l : Nat) : Int) := fun l => by
    have h1 := IntV.I32.toInt_tl_arange (n := BK) (by norm_num [BK]) l
    have h2 := l.isLt
    show ((tl.arange 0 BK).get1 l + (IntV.ofNat (lo d k) : I32)).toInt = _
    rw [show lo d k + (l : Nat) = (l : Nat) + lo d k by ring]
    exact IntV.add_nat h1 hlov (by have := lo_lt hd hk; have := hd.cs_le; simp only [BK] at *; omega)
  refine loop_some S ?C ?hhi ?hst0 (hkont := fun t hB => ?_)
  rotate_right
  have hlend := lend_le hd hk
  have hcsp := cs_pos hd
  have hcs14 := hd.cs_le
  have hlo' := lo_lt hd hk
  have hP256 := P_small hd
  have hw : 32 ≤ 32 := by norm_num
  have hpow : 2 ^ 31 ≤ 2 ^ (32 - 1) := Nat.pow_le_pow_right (by norm_num) (by omega)
  have hpmB : BM * pm < d.chunk := by
    unfold nmt at hpm; simp only [BM] at *; omega
  have hpnB : BN * pn < d.headdim + 64 := by
    unfold npn at hpn; simp only [BN] at *; omega
  have hone : (IntV.ofNat 1 : I32).toInt = ((1 : Nat) : Int) := IntV.I32.toInt_ofNat (by norm_num)
  have hoo := hom
  have hnn := hon
  -- `D[h]`
  have hhD : h < d.D.len := lt_of_lt_of_le hh (D_len hd)
  have hDp : d.D.ptr 0 + phv * (IntV.ofInt 1 : I32) = d.D.ptr (h : Int) := by
    have : (phv * (IntV.ofInt 1 : I32)).toInt = ((h * 1 : Nat) : Int) :=
      IntV.mul_nat hph (by decide) (show h * 1 < 2 ^ (32 - 1) by have := hd.grid_z; omega)
    show (d.D.ptr 0).offset _ = _
    rw [Buf.ptr_offset, this]; congr 1; push_cast; ring
  obtain ⟨D0, hD0⟩ := d.D.read_some hvD hhD
  refine safe_load1 (p := d.D.ptr 0 + phv * (IntV.ofInt 1 : I32)) (v0 := D0)
    (by rw [hDp]; exact hD0)
    (by rw [hDp]; exact ((d.D.span_sub_elems (S := DElems d) (j := h) ⟨h, hh, rfl⟩).trans
      (elems_R (b := d.D) (S := DElems d) (E := DElems d) (subset_refl _) hd.out_D_disj))) ?_
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun Dc hDc => ?_)
  -- the residual `x` tile
  refine safe_convert (fun _ => exists_conv_f32_bf16 _ _) (fun z hz => ?_)
  have hz0 : ∀ i j, z.get2 i j = FloatV.ofPat 0 := fun i j =>
    convRel_zf32 (by have := hz (i, j, ()); simp only [tl.full] at this; exact this)
  have hxTv : (IntV.ofNat d.xT : I32).toInt = (d.xT : Int) := by
    refine IntV.I32.toInt_ofNat ?_
    have := hd.x_off; have : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
    omega
  have hPv : (IntV.ofNat d.headdim : I32).toInt = (d.headdim : Int) := IntV.I32.toInt_ofNat (by omega)
  have hxfit : (lend d k - 1) * d.xT + (d.headdim - 1) * 1 < 2 ^ (32 - 1) := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · rw [h0]; simp only [Nat.zero_sub, Nat.zero_mul]; omega
    have h1 : lend d k * d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.mul_le_mul_right _ (by omega)
    have e : (lend d k - 1) * d.xT + d.xT = lend d k * d.xT := by
      rw [← Nat.succ_mul]; congr 1; omega
    have := hd.x_off; have := hd.xT_ge
    have h3 : d.headdim ≤ d.nheads * d.headdim := Nat.le_mul_of_pos_left _ hd.nheads_pos
    have := hd.headdim_pos
    omega
  have hxlen : lend d k = 0 ∨ d.headdim = 0 ∨
      xIdx d (lc d k * d.chunk) h 0 + (lend d k - 1) * d.xT + (d.headdim - 1) * 1 < d.x.len := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · exact Or.inl h0
    · exact Or.inr (Or.inr (x_tile_len hd hk hh h0))
  refine safe_load_tileAt d.x (e := xIdx d (lc d k * d.chunk) h 0) (s0 := d.xT) (s1 := 1)
    (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
    (M := lend d k) (N := d.headdim) ?_ ?_ ?_ hvx ?_ fun xr0 hx1 hx2 => ?_
  · exact Tile2.ptr_lane_on (d := .bf16) d.x hXP (rows := offs_m) (cols := offs_n)
      (a0 := (IntV.ofNat d.xT : I32)) (a1 := (IntV.ofNat 1 : I32))
      (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
      (M := lend d k) (N := d.headdim) hom hon hxTv hone hxfit
  · exact maskAt_gen (fun ii => (widenI_toInt offs_m ii).trans (hom ii)) hon hlimF hPv
  · exact hxlen
  · exact tile_x_R hd hlend.2 hh le_rfl _ _
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun xr hxr => ?_)
  refine safe_mul (fun xDm hxDm => ?_)
  refine safe_addc (fun accF hma => ?_)
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun out16 ho => ?_)
  refine safe_last ?_
  have hHP31 : d.nheads * d.headdim < 2 ^ 31 := by
    have := hd.out_off
    have : d.nheads * d.headdim ≤ (2 * d.chunk + 64) * (d.nheads * d.headdim) := Nat.le_mul_of_pos_left _ (by omega)
    omega
  have hHPv : (IntV.ofNat (d.nheads * d.headdim) : I32).toInt = ((d.nheads * d.headdim : Nat) : Int) :=
    IntV.I32.toInt_ofNat hHP31
  have hPHP : d.headdim ≤ d.nheads * d.headdim := Nat.le_mul_of_pos_left _ hd.nheads_pos
  have hofit0 : (lend d k - 1) * (d.nheads * d.headdim) + (d.headdim - 1) * 1 < 2 ^ (32 - 1) := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · rw [h0]; simp only [Nat.zero_sub, Nat.zero_mul]; omega
    have h1 : lend d k * (d.nheads * d.headdim) ≤ (2 * d.chunk + 64) * (d.nheads * d.headdim) :=
      Nat.mul_le_mul_right _ (by omega)
    have e : (lend d k - 1) * (d.nheads * d.headdim) + d.nheads * d.headdim = lend d k * (d.nheads * d.headdim) := by
      rw [← Nat.succ_mul]; congr 1; omega
    have := hd.out_off; have := hd.headdim_pos
    omega
  have hofit1 : (lend d k - 1) * (d.nheads * d.headdim) < 2 ^ (32 - 1) := by omega
  have hofit2 : (d.headdim - 1) * 1 < 2 ^ (32 - 1) := by omega
  have houtlen : lend d k = 0 ∨ d.headdim = 0 ∨ lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim +
      (lend d k - 1) * (d.nheads * d.headdim) + (d.headdim - 1) * 1 < d.out.len := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · exact Or.inl h0
    refine Or.inr (Or.inr ?_)
    have e1 : (lc d k * d.chunk + (lend d k - 1)) * (d.nheads * d.headdim) ≤ (d.seqlen - 1) * (d.nheads * d.headdim) := 
      Nat.mul_le_mul_right _ (by omega)
    have e1' : (lc d k * d.chunk + (lend d k - 1)) * (d.nheads * d.headdim) =
        lc d k * d.chunk * (d.nheads * d.headdim) + (lend d k - 1) * (d.nheads * d.headdim) := Nat.add_mul _ _ _
    have e2 : (h + 1) * d.headdim ≤ d.nheads * d.headdim := Nat.mul_le_mul_right _ hh
    have e2' : (h + 1) * d.headdim = h * d.headdim + d.headdim := by rw [Nat.add_mul, Nat.one_mul]
    have e3 : (d.seqlen - 1) * (d.nheads * d.headdim) + d.nheads * d.headdim = d.seqlen * (d.nheads * d.headdim) := by
      rw [← Nat.succ_mul]; congr 1; have := T_pos hd; omega
    have := (out_len hd); have := hd.headdim_pos
    omega
  refine safe_store_tileAt d.out (e := lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim) (s0 := d.nheads * d.headdim)
    (s1 := 1) (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
    (M := lend d k) (N := d.headdim) ?_ ?_ ?_ ?_ ?_ ?_ hvout (subset_refl _) fun m' hread hframe hpres => ?_
  · exact Tile2.ptr_lane_sum_of_on (d := .bf16) d.out hOP
      (x := (IntV.ofNat (d.nheads * d.headdim) : I32) * offs_m.col BN)
      (y := offs_n.row BM * (IntV.ofNat 1 : I32))
      (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
      (M := lend d k) (N := d.headdim) (s0 := d.nheads * d.headdim) (s1 := 1)
      (fun i j hi => Tile2.mulCol_toInt_on hoo hHPv hofit1 i j hi)
      (fun i j hj => Tile2.rowMul_toInt_on hnn hone hofit2 i j hj) hofit0
  · exact maskAt_gen (fun ii => (widenI_toInt offs_m ii).trans (hom ii)) hnn hlimF hPv
  · exact houtlen
  · exact Tile2.inj_rowMajor (by norm_num) (by omega)
  · intro i i' _ _ h'; exact Fin.ext (by unfold rowOf at h'; omega)
  · intro j j' _ _ h'; exact Fin.ext (by unfold colOf at h'; omega)
  refine safe_ret ?_
  intro ii jj hii hjj hri hcj
  have hrow : lo d k ≤ rowOf d k pm ii ∧ rowOf d k pm ii < lend d k :=
    ⟨by unfold rowOf; omega, hri⟩
  have ht' : tokOf d k pm ii < d.seqlen := (tok_of_row hd hk hrow).1
  have hidx : lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim + rowOf d k pm ii * (d.nheads * d.headdim) +
      colOf pn jj * 1 = outIdx d (tokOf d k pm ii) h (colOf pn jj) := by
    unfold outIdx tokOf; ring
  refine ⟨out16.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩, ?_, fun hV => ?_⟩
  · unfold rdB
    rw [← hidx]
    exact hread ⟨ii, hii⟩ ⟨jj, hjj⟩ hri hcj
  · have hx0 : init.read .bf16 (d.x.ptr (xIdx d (tokOf d k pm ii) h (colOf pn jj) : Int)).addr =
        some (xr0.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) := by
      have e : xIdx d (lc d k * d.chunk) h 0 + rowOf d k pm ii * d.xT + colOf pn jj * 1 =
          xIdx d (tokOf d k pm ii) h (colOf pn jj) := by unfold xIdx tokOf; ring
      rw [← e]; exact hx1 ⟨ii, hii⟩ ⟨jj, hjj⟩ hri hcj
    refine final_fact hd hV ht' hh hcj (acc := t.1.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) (D := Dc.item)
      (xr := xr.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) (r := accF.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩)
      (hB hV ⟨ii, hii⟩ ⟨jj, hjj⟩ hri hcj) hD0 (hDc ()) hx0 (hxr (⟨ii, hii⟩, ⟨jj, hjj⟩, ()))
      (m := xDm.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) (hxDm (⟨ii, hii⟩, ⟨jj, hjj⟩, ()))
      (hma (⟨ii, hii⟩, ⟨jj, hjj⟩, ())) (ho (⟨ii, hii⟩, ⟨jj, hjj⟩, ()))

  case C => exact ⟨by norm_num, hom, hon, hok, widenI_toInt, hcsw, hlimF, hdAm⟩
  case hhi =>
    have h1 : (pmv + IntV.ofInt 1).toInt = ((pm + 1 : Nat) : Int) :=
      IntV.add_nat hpmv (by simpa using IntV.toInt_ofInt_one (w := 32) (by norm_num))
        (by simp only [BM] at *; omega)
    have h2 := IntV.mul_nat h1 (IntV.I32.toInt_ofNat (n := BM) (by norm_num [BM]))
      (show (pm + 1) * BM < 2 ^ (32 - 1) by have := hd.cs_le; simp only [BM] at *; omega)
    have hkm : ((pmv + IntV.ofInt 1) * (IntV.ofNat BM : I32)).toInt = ((BM * (pm + 1) : Nat) : Int) := by
      rw [h2, Nat.mul_comm]
    have e : ∀ a b : I32, (tl.iminimum (Tensor.scalar a) (Tensor.scalar b)).item = IntV.min a b :=
      fun _ _ => rfl
    rw [e, IntV.toInt_min, hkm, hlimF]; push_cast; rfl
  case hst0 =>
    have hxTv : (IntV.ofNat d.xT : I32).toInt = (d.xT : Int) := by
      refine IntV.I32.toInt_ofNat ?_
      have := hd.x_off; have : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
      omega
    have hok' : ∀ l : Fin BK, ((tl.arange 0 BK + (bc (IntV.ofNat (lo d k) : I32) : Tensor [BK] I32) : Tensor [BK] I32).get1 l).toInt =
        ((lo d k + BK * 0 + l : Nat) : Int) := fun l => by simpa using hok l
    have hlt1 : ∀ l : Fin BK, (lo d k + l) * 1 < 2 ^ (32 - 1) := by
      intro l; have := l.isLt; have := lo_lt hd hk; have := hd.cs_le; simp only [BK] at *; omega
    have hm : ∀ l : Fin BK, (((tl.arange 0 BK + (bc (IntV.ofNat (lo d k) : I32) : Tensor [BK] I32) : Tensor [BK] I32) *
        (bc (IntV.ofInt 1 : I32) : Tensor [BK] I32)).get (l, ())).toInt = (((lo d k + l) * 1 : Nat) : Int) := fun l => by
      rw [show ((tl.arange 0 BK + (bc (IntV.ofNat (lo d k) : I32) : Tensor [BK] I32) : Tensor [BK] I32) *
          (bc (IntV.ofInt 1 : I32) : Tensor [BK] I32)).get (l, ()) =
        ((tl.arange 0 BK + (bc (IntV.ofNat (lo d k) : I32) : Tensor [BK] I32) : Tensor [BK] I32).get1 l) * (IntV.ofInt 1 : I32) from rfl]
      exact IntV.mul_nat (hok l) hone' (hlt1 l)
    refine ⟨rfl, ?_, ?_, ?_, ?_, ?_⟩
    · intro ii l hrow
      exact Tile2.ptr_lane_on (d := .f32) d.cb hCBP (rows := offs_m)
        (cols := (tl.arange 0 BK + (bc (IntV.ofNat (lo d k) : I32) : Tensor [BK] I32) : Tensor [BK] I32))
        (a0 := (IntV.ofNat d.chunk : I32)) (a1 := (IntV.ofNat 1 : I32))
        (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun l : Fin BK => lo d k + BK * 0 + l)
        (M := d.chunk) (N := lo d k + BK) hom hok' hcsv hone
        (by have : (d.chunk - 1) * d.chunk ≤ 2 ^ 14 * 2 ^ 14 := Nat.mul_le_mul (by omega) hcs14
            simp only [BK] at *; omega) ii l hrow (by simp only [BK]; omega)
    · intro l jj hj
      exact Tile2.ptr_lane_on (d := .bf16) d.x hXP
        (rows := (tl.arange 0 BK + (bc (IntV.ofNat (lo d k) : I32) : Tensor [BK] I32) : Tensor [BK] I32)) (cols := offs_n)
        (a0 := (IntV.ofNat d.xT : I32)) (a1 := (IntV.ofNat 1 : I32))
        (ρ := fun l : Fin BK => lo d k + BK * 0 + l) (κ := fun jj : Fin BN => colOf pn jj)
        (M := lo d k + BK) (N := d.headdim) hok' hon hxTv hone
        (by have h1 : (lo d k + BK) * d.xT ≤ (2 * d.chunk + 64) * d.xT :=
              Nat.mul_le_mul_right _ (by simp only [BK]; omega)
            have e : (lo d k + BK - 1) * d.xT + d.xT = (lo d k + BK) * d.xT := by
              rw [← Nat.succ_mul]; congr 1
            have := hd.x_off
            have h3 : d.headdim ≤ d.nheads * d.headdim := Nat.le_mul_of_pos_left _ hd.nheads_pos
            have := hd.xT_ge
            have := hd.headdim_pos
            omega) l jj (by simp only [BK]; omega) hj
    · intro l
      show Ptr.offset _ _ = _
      rw [hDTP, Buf.ptr_offset, hm l]; congr 1; push_cast; ring
    · intro l
      show Ptr.offset _ _ = _
      rw [hDAP, Buf.ptr_offset, hm l]; congr 1; push_cast; ring
    · intro hV ii jj hri hcj
      obtain ⟨hfin, h1, h2⟩ := hA hV ii jj hri hcj
      exact loop_init (lTok_tile hd hk hri) hfin h1 h2

set_option maxHeartbeats 16000000 in
/-- **The signature `gen__chunk_scan_fwd_kernel_some_64`**: one program is safe on its tile. -/
theorem safe_some_64 {E : Env} {d : Inst} {init : Mem} (hd : d.ok) (hpre : Pre d init) (dev : Dev E)
    (hN : d.hasInit = true) (hb : d.BSD = 64) {i k pm pn h : Nat} (hi : i < gx d * d.nmeta * d.nheads)
    (hkd : kOf d i = k) (hpmd : pmOf d i = pm) (hpnd : pnOf d i = pn) (hhd : hOf d i = h) :
    Safe E (R d) (Wt d k pm pn h) (fun _ m => Qt d init k pm pn h m) init
      ((model d).body ((launch d).ctx i)) := by
  obtain ⟨hk, hh, hpm, hpn, ha⟩ := decode_lt hd hi
  rw [hkd] at hk; rw [hhd] at hh; rw [hpmd] at hpm; rw [hpnd] at hpn
  have S : Std d init E k pm pn h := std_of_pre hd hpre dev hk hpm hpn hh
  have Sf := S
  have pid1 : tl.program_id ((launch d).ctx i) 1 = IntV.ofNat k := by rw [pid1_eq, hkd]
  have pid2 : tl.program_id ((launch d).ctx i) 2 = IntV.ofNat h := by rw [pid2_eq, hhd]
  obtain ⟨-, hvcb, hvx, hvdt, hvdA, hvseq, hvC, hvst, hvD, hvin, hvci, hvco, hvout, hmeta, hcb0, -, -, -, -, -⟩ := Sf
  simp only [model, hN, Bool.false_eq_true, ite_false, ite_true,
    Translated.Claims.SsdChunkScan._chunk_scan_fwd_kernel]
  simp only [hb, Translated.Claims.SsdChunkScan.gen__chunk_scan_fwd_kernel_some_64, ofInt64_I32, ofInt63_I32, ofInt64_I64, ofInt32_I64]
  have hk31 : k < 2 ^ 31 := by have := hd.nmeta_lt; omega
  have hh31 : h < 2 ^ 31 := by have := hd.grid_z; omega
  have hcs := cs_pos hd
  have hcs31 : d.chunk < 2 ^ 31 := by have := hd.cs_le; omega
  have hcs14 := hd.cs_le
  have hnpn := npn_pos hd
  have hhi : lc d k = hostIdx d k := by simp [lc, hN]
  have hlo' : lo d k = hostOff d k := by simp [lo, hN]
  -- `pid_c = pid_bc // 1`
  have hpbc : (IntV.cast (tl.program_id ((launch d).ctx i) 1) : I64).toInt = (k : Int) := by
    rw [pid1]; exact cast_val (IntV.I32.toInt_ofNat hk31)
  have hone64 : (IntV.ofInt 1 : I64).toInt = 1 := by
    rw [ofInt1_I64]; simp
  refine safe_idiv1 (by rw [hpbc]; positivity) (by rw [hone64]; norm_num) (fun r1 h1 => ?_)
  have hpc : r1.item.toInt = (k : Int) := by rw [h1, hpbc, hone64]; simp
  have hone64n : (IntV.ofInt 1 : I64).toInt = ((1 : Nat) : Int) := by
    rw [ofInt1_I64]; exact IntV.toInt_ofNat (by norm_num)
  have hpb : (IntV.cast (tl.program_id ((launch d).ctx i) 1) - r1.item * (IntV.ofInt 1 : I64)).toInt
      = 0 := by
    have h := mul64 hpc hone64n (by omega : k * 1 < 2 ^ 62)
    have := IntV.toInt_sub hpbc h (by simp only [IntV.SFits]; push_cast; constructor <;> omega)
    rw [this]; push_cast; ring
  -- the metadata of the logical chunk
  have hneg1 : (IntV.cast (IntV.ofInt (-1) : I32) : I64).toInt = -1 := toInt_cast_neg1
  have hmk1 : IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) r1.item = true := by
    rw [IntV.lt_eq, hneg1, hpc, decide_eq_true_eq]; omega
  refine safe_load_scalar d.chunk_indices (idx := k) (mk := IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) r1.item)
    (fun _ => Buf.ptr_zero_add_int d.chunk_indices hpc) (fun _ => by have := idx_len hd hN; omega) (hvci hN)
    (fun _ => elem_R (E := chunk_indicesElems d) ⟨k, hk, rfl⟩ (hd.out_chunk_indices_disj hN))
    (fun vci hci1 hci2 => ?_)
  have hci : vci.item = (IntV.ofNat (lc d k) : I32) := by
    have := hmeta.2.1 hN k hk
    rw [hci1 hmk1] at this
    rw [hhi]; exact Option.some.inj this
  refine safe_load_scalar d.chunk_offsets (idx := k) (mk := IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) r1.item)
    (fun _ => Buf.ptr_zero_add_int d.chunk_offsets hpc) (fun _ => by have := offs_len hd hN; omega) (hvco hN)
    (fun _ => elem_R (E := chunk_offsetsElems d) ⟨k, hk, rfl⟩ (hd.out_chunk_offsets_disj hN))
    (fun vco hco1 hco2 => ?_)
  have hco' : vco.item = (IntV.ofNat (lo d k) : I32) := by
    have := hmeta.2.2 hN k hk
    rw [hco1 hmk1] at this
    rw [hlo']; exact Option.some.inj this
  -- `num_pid_n`, `pid_m`, `pid_n`
  have hP31 := P_small hd
  have hnum : (IntV.ofNat d.headdim + (IntV.ofNat (BN - 1) : I32)).toInt = ((d.headdim + (BN - 1) : Nat) : Int) :=
    IntV.add_nat (IntV.I32.toInt_ofNat (by omega)) (IntV.I32.toInt_ofNat (by norm_num [BN]))
      (by simp only [BN]; omega)
  have hbn : (IntV.ofNat BN : I32).toInt = (BN : Int) := IntV.I32.toInt_ofNat (by norm_num [BN])
  refine safe_idiv1 (by rw [hnum]; positivity) (by rw [hbn]; norm_num [BN]) (fun r2 h2 => ?_)
  have hnp : r2.item.toInt = (npn d : Int) := by
    rw [h2, hnum, hbn]; unfold npn; simp only [BN]; omega
  have hp0 : (tl.program_id ((launch d).ctx i) 0).toInt = ((i % gx d : Nat) : Int) := by
    rw [pid0_eq]; exact IntV.I32.toInt_ofNat (by have := hd.grid_lt; have := Nat.mod_le i (gx d); omega)
  refine safe_idiv1 (by rw [hp0]; positivity) (by rw [hnp]; exact_mod_cast hnpn) (fun r3 h3 => ?_)
  have hpmv : r3.item.toInt = (pm : Int) := by
    rw [h3, hp0, hnp, ← hpmd]; unfold pmOf; exact (Int.natCast_ediv _ _).symm
  refine safe_irem1 (by rw [hp0]; positivity) (by rw [hnp]; exact_mod_cast hnpn) (fun r4 h4 => ?_)
  have hpnv : r4.item.toInt = (pn : Int) := by
    rw [h4, hp0, hnp, ← hpnd]; unfold pnOf; exact (Int.natCast_emod _ _).symm
  -- the group of the head, twice
  have hph : (tl.program_id ((launch d).ctx i) 2).toInt = (h : Int) := by
    rw [pid2]; exact IntV.I32.toInt_ofNat hh31
  have hrat : ratio d < 2 ^ 31 := by
    have := hd.grid_z; unfold ratio; have := Nat.div_le_self d.nheads d.ngroups; omega
  have hratv : (IntV.ofNat (ratio d) : I32).toInt = (ratio d : Int) := IntV.I32.toInt_ofNat hrat
  have hratp := ratio_pos hd
  refine safe_idiv1 (by rw [hph]; positivity) (by rw [hratv]; exact_mod_cast hratp) (fun r5 h5 => ?_)
  have hg5 : r5.item.toInt = (grp d h : Int) := by
    rw [h5, hph, hratv]; exact (Int.natCast_ediv _ _).symm
  refine safe_idiv1 (by rw [hph]; positivity) (by rw [hratv]; exact_mod_cast hratp) (fun r6 h6 => ?_)
  have hg6 : r6.item.toInt = (grp d h : Int) := by
    rw [h6, hph, hratv]; exact (Int.natCast_ediv _ _).symm
  -- name the scalars
  generalize (IntV.cast (tl.program_id ((launch d).ctx i) 1) - r1.item * (IntV.ofInt 1 : I64)) = pb at hpb ⊢
  generalize r1.item = pc at hpc ⊢
  generalize vci.item = ci at hci ⊢
  generalize vco.item = co at hco' ⊢
  generalize r3.item = pmv at hpmv ⊢
  generalize r4.item = pnv at hpnv ⊢
  generalize r5.item = gcb at hg5 ⊢
  generalize r6.item = gC at hg6 ⊢
  generalize tl.program_id ((launch d).ctx i) 2 = phv at hph ⊢
  -- sizes
  have hlend := lend_le hd hk
  have hlc31 := meta_lt hd hk
  have hlcs := lc_start_lt hd hk
  have hT31 : d.seqlen < 2 ^ 31 := by have := hd.T_ctx; omega
  have hcit : ci.toInt = (lc d k : Int) := by rw [hci]; exact IntV.I32.toInt_ofNat hlc31.1
  have hcsv : (IntV.ofNat d.chunk : I32).toInt = (d.chunk : Int) := IntV.I32.toInt_ofNat hcs31
  have hTv : (IntV.ofNat d.seqlen : I32).toInt = (d.seqlen : Int) := IntV.I32.toInt_ofNat hT31
  have hcics : (ci * (IntV.ofNat d.chunk : I32)).toInt = ((lc d k * d.chunk : Nat) : Int) :=
    IntV.mul_nat hcit hcsv (show lc d k * d.chunk < 2 ^ (32 - 1) by omega)
  have hlimv : ((tl.iminimum (Tensor.scalar (IntV.ofNat d.chunk : I32))
      (Tensor.scalar ((IntV.ofNat d.seqlen : I32) - ci * (IntV.ofNat d.chunk : I32)))).item).toInt =
      (lm d k : Int) := by
    have h2 : ((IntV.ofNat d.seqlen : I32) - ci * (IntV.ofNat d.chunk : I32)).toInt =
        ((d.seqlen - lc d k * d.chunk : Nat) : Int) :=
      IntV.sub_nat (x := d.seqlen) hTv hcics (by omega) (by omega)
    have e : ∀ a b : I32, (tl.iminimum (Tensor.scalar a) (Tensor.scalar b)).item = IntV.min a b :=
      fun _ _ => rfl
    rw [e, IntV.toInt_min, hcsv, h2]
    unfold lm; push_cast; rfl
  -- the pointers
  have hnc1 := nc_pos hd
  have hT1 := T_pos hd
  have hnc : lc d k < d.nc := lc_lt hd hk
  have hlcs' : lc d k * d.chunk ≤ d.seqlen := hlcs.le
  have hcT31 : d.cT < 2 ^ 31 := by
    have : d.cT ≤ d.seqlen * d.cT := Nat.le_mul_of_pos_left _ hT1
    have := hd.c_arg; omega
  have hgN : grp d h * d.dstate < 2 ^ 31 := by
    have h1 : (grp d h) * d.dstate ≤ d.ngroups * d.dstate := Nat.mul_le_mul_right _ (grp_lt hd hh).le
    have := hd.cT_ge; omega
  have hN31 : d.dstate < 2 ^ 31 := by have := hd.N_le; have := hd.bsd_le; omega
  have hHnc : d.nheads * (d.nc * d.chunk) < 2 ^ 31 := hd.dt_i32
  have hnccs : d.nc * d.chunk < 2 ^ 31 := by
    have : d.nc * d.chunk ≤ d.nheads * (d.nc * d.chunk) := Nat.le_mul_of_pos_left _ hd.nheads_pos
    omega
  have hh_nc : h * (d.nc * d.chunk) < 2 ^ 31 := by
    have : h * (d.nc * d.chunk) ≤ d.nheads * (d.nc * d.chunk) := Nat.mul_le_mul_right _ hh.le
    omega
  have hlc_cs : lc d k * d.chunk < 2 ^ 31 := by omega
  have hCP : d.C.ptr 0 + (pb * (IntV.ofNat (d.seqlen * d.cT) : I32).cast +
      IntV.cast (ci * (IntV.ofNat d.chunk : I32) * (IntV.ofNat d.cT : I32)) +
      IntV.cast (gC * (IntV.ofNat d.dstate : I32))) =
      d.C.ptr ((lc d k * d.chunk * d.cT + grp d h * d.dstate : Nat) : Int) :=
    ptr_b' d.C hpb hcit hg6 hd.c_arg hcs31 hcT31 hN31 hgN hlc_cs
      (by have : lc d k * d.chunk * d.cT ≤ d.seqlen * d.cT := Nat.mul_le_mul_right _ hlcs'
          have := hd.c_arg; omega)
  have hHPN : d.nheads * PN d < 2 ^ 31 := by
    have : d.nheads * PN d ≤ d.nc * (d.nheads * PN d) := Nat.le_mul_of_pos_left _ hnc1
    have := (st_i32_PN hd); omega
  have hPN31 : PN d < 2 ^ 31 := by
    have : PN d ≤ d.nheads * PN d := Nat.le_mul_of_pos_left _ hd.nheads_pos
    omega
  have hhPN : h * PN d < 2 ^ 31 := by
    have h1 : h * PN d ≤ d.nheads * PN d := Nat.mul_le_mul_right _ hh.le
    omega
  have hkHPN : lc d k * (d.nheads * PN d) < 2 ^ 31 := by
    have h1 : lc d k * (d.nheads * PN d) ≤ d.nc * (d.nheads * PN d) := Nat.mul_le_mul_right _ hnc.le
    have := (st_i32_PN hd); omega
  have hSP : d.states.ptr 0 + pb * (IntV.ofNat (d.nc * (d.nheads * PN d)) : I32).cast +
      ci * (IntV.ofNat (d.nheads * PN d) : I32) + phv * (IntV.ofNat (PN d) : I32) =
      d.states.ptr ((lc d k * (d.nheads * PN d) + h * PN d : Nat) : Int) :=
    ptr_s' d.states hpb hcit hph (by have := (st_i32_PN hd); omega) hHPN hPN31 hhPN hkHPN
  have hcbA : d.nc * (d.ngroups * (d.chunk * d.chunk)) < 2 ^ 31 := hd.cb_i32
  have hGcs : d.ngroups * (d.chunk * d.chunk) < 2 ^ 31 := by
    have : d.ngroups * (d.chunk * d.chunk) ≤ d.nc * (d.ngroups * (d.chunk * d.chunk)) := Nat.le_mul_of_pos_left _ hnc1
    omega
  have hcs2 : d.chunk * d.chunk < 2 ^ 31 := by
    have : d.chunk * d.chunk ≤ d.ngroups * (d.chunk * d.chunk) := Nat.le_mul_of_pos_left _ hd.groups_pos
    omega
  have hgc : grp d h * (d.chunk * d.chunk) < 2 ^ 31 := by
    have : grp d h * (d.chunk * d.chunk) ≤ d.ngroups * (d.chunk * d.chunk) :=
      Nat.mul_le_mul_right _ (grp_lt hd hh).le
    omega
  have hkc : lc d k * (d.ngroups * (d.chunk * d.chunk)) < 2 ^ 31 := by
    have : lc d k * (d.ngroups * (d.chunk * d.chunk)) ≤ d.nc * (d.ngroups * (d.chunk * d.chunk)) :=
      Nat.mul_le_mul_right _ hnc.le
    omega
  have hCBP : d.cb.ptr 0 + (pb * (IntV.ofNat (d.nc * (d.ngroups * (d.chunk * d.chunk))) : I32).cast +
      IntV.cast (ci * (IntV.ofNat (d.ngroups * (d.chunk * d.chunk)) : I32)) +
      IntV.cast (gcb * (IntV.ofNat (d.chunk * d.chunk) : I32))) =
      d.cb.ptr (cbIdx d (lc d k) (grp d h) 0 0 : Int) := by
    rw [ptr_a' d.cb hpb hcit hg5 hcbA hGcs hcs2 hgc hkc]
    congr 1; unfold cbIdx; push_cast; ring
  have hxT31 : d.seqlen * d.xT < 2 ^ 31 := hd.x_arg
  have hxT : d.xT < 2 ^ 31 := by
    have : d.xT ≤ d.seqlen * d.xT := Nat.le_mul_of_pos_left _ hT1
    omega
  have hhP : h * d.headdim < 2 ^ 31 := by
    have := hd.xT_ge; have : h * d.headdim ≤ d.nheads * d.headdim := Nat.mul_le_mul_right _ hh.le
    have := hd.x_off
    have : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
    omega
  have hXP : d.x.ptr 0 + (pb * (IntV.ofNat (d.seqlen * d.xT) : I32).cast +
      IntV.cast (ci * (IntV.ofNat d.chunk : I32) * (IntV.ofNat d.xT : I32)) +
      IntV.cast (phv * (IntV.ofNat d.headdim : I32))) =
      d.x.ptr (xIdx d (lc d k * d.chunk) h 0 : Int) := by
    rw [ptr_b' d.x hpb hcit hph hxT31 hcs31 hxT (P_lt31 hd) hhP hlc_cs
      (by have : lc d k * d.chunk * d.xT ≤ d.seqlen * d.xT := Nat.mul_le_mul_right _ hlcs'; omega)]
    congr 1
  have hDTP : d.dt.ptr 0 + (pb * (IntV.ofNat (d.nheads * (d.nc * d.chunk)) : I32).cast +
      IntV.cast (ci * (IntV.ofNat d.chunk : I32)) +
      IntV.cast (phv * (IntV.ofNat (d.nc * d.chunk) : I32))) =
      d.dt.ptr (dtIdx d h (lc d k) 0 : Int) := by
    rw [ptr_a' d.dt hpb hcit hph hHnc hcs31 hnccs hh_nc hlc_cs]
    congr 1; unfold dtIdx; push_cast; ring
  have hDAP : d.dA.ptr 0 + (pb * (IntV.ofNat (d.nheads * (d.nc * d.chunk)) : I32).cast +
      IntV.cast (ci * (IntV.ofNat d.chunk : I32)) +
      IntV.cast (phv * (IntV.ofNat (d.nc * d.chunk) : I32))) =
      d.dA.ptr (dtIdx d h (lc d k) 0 : Int) := by
    rw [ptr_a' d.dA hpb hcit hph hHnc hcs31 hnccs hh_nc hlc_cs]
    congr 1; unfold dtIdx; push_cast; ring
  have hout31 : d.seqlen * (d.nheads * d.headdim) < 2 ^ 31 := hd.out_arg
  have hHP : d.nheads * d.headdim < 2 ^ 31 := by
    have : d.nheads * d.headdim ≤ d.seqlen * (d.nheads * d.headdim) := Nat.le_mul_of_pos_left _ hT1
    omega
  have hhP' : h * d.headdim < 2 ^ 31 := hhP
  have hOP : d.out.ptr 0 + (pb * (IntV.ofNat (d.seqlen * (d.nheads * d.headdim)) : I32).cast +
      IntV.cast (ci * (IntV.ofNat d.chunk : I32) * (IntV.ofNat (d.nheads * d.headdim) : I32)) +
      IntV.cast (phv * (IntV.ofNat d.headdim : I32))) =
      d.out.ptr ((lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim : Nat) : Int) :=
    ptr_b' d.out hpb hcit hph hout31 hcs31 hHP (P_lt31 hd) hhP' hlc_cs
      (by have : lc d k * d.chunk * (d.nheads * d.headdim) ≤ d.seqlen * (d.nheads * d.headdim) := Nat.mul_le_mul_right _ hlcs'
          omega)
  -- `seq_idx_prev`
  have hsip : d.seq_idx.ptr 0 + (pb * (IntV.ofNat d.seqlen : I32).cast +
      IntV.cast (ci * (IntV.ofNat d.chunk : I32) * (IntV.ofInt 1 : I32))) =
      d.seq_idx.ptr ((lc d k * d.chunk * 1 : Nat) : Int) := by
    rw [ofInt1_I32]
    exact ptr_c' d.seq_idx hpb hcit hT31 hcs31 (by norm_num) hlc_cs (by omega)
  have hneg : (-(IntV.ofInt 1 : I32)).toInt = -1 := by decide
  have hone32 : (IntV.ofInt 1 : I32).toInt = 1 := IntV.toInt_ofInt_one (by norm_num)
  have hle1 : IntV.le (IntV.ofInt 1 : I32) ci = decide (1 ≤ lc d k) := by
    rw [IntV.le_eq, hone32, hcit]; simp
  refine safe_load_scalar d.seq_idx (idx := lc d k * d.chunk - 1) (mk := IntV.le (IntV.ofInt 1 : I32) ci)
    ?_ ?_ hvseq
    (fun _ => elem_R (E := seq_idxElems d) ⟨lc d k * d.chunk - 1, by omega, rfl⟩ hd.out_seq_idx_disj)
    (fun vsp hsp1 hsp2 => ?_)
  · intro hmk
    rw [hle1] at hmk
    have hk1 : 1 ≤ lc d k * d.chunk := Nat.mul_pos (of_decide_eq_true hmk) hcs
    show (_ : Ptr .i32).offset _ = _
    rw [hsip, Buf.ptr_offset, hneg]
    congr 1
    push_cast [Nat.cast_sub hk1]; ring
  · intro hmk
    have := (seq_len hd)
    omega
  have hprev : vsp.item = (IntV.ofNat (prevReq d (lc d k)) : I32) := by
    by_cases hle : IntV.le (IntV.ofInt 1 : I32) ci = true
    · have h1 := hsp1 hle
      rw [hle1] at hle
      have hk1 : 1 ≤ lc d k := of_decide_eq_true hle
      have hk2 : 1 ≤ lc d k * d.chunk := Nat.mul_pos hk1 hcs
      have := hmeta.1 (lc d k * d.chunk - 1) (by omega)
      rw [h1] at this
      rw [Option.some.inj this]
      unfold prevReq; rw [ite_eq_left hk1]
    · have h2 := hsp2 (by simpa using hle)
      have hk0 : lc d k = 0 := by
        rw [hle1] at hle; simp at hle; omega
      rw [h2]; unfold prevReq; rw [hk0]; rfl
  generalize vsp.item = sp at hprev ⊢
  generalize (tl.iminimum (Tensor.scalar (IntV.ofNat d.chunk : I32))
    (Tensor.scalar ((IntV.ofNat d.seqlen : I32) - ci * (IntV.ofNat d.chunk : I32)))).item = lim at hlimv ⊢
  -- the first runtime `if`
  have hlo31 : lo d k < 2 ^ 31 := hlc31.2
  have hpmB : BM * pm < d.chunk := by unfold nmt at hpm; simp only [BM] at *; omega
  have hlolt := lo_lt hd hk
  have hmc : (pmv * (IntV.ofNat BM : I32) + co).toInt = ((pm * BM + lo d k : Nat) : Int) := by
    have h1 : (pmv * (IntV.ofNat BM : I32)).toInt = ((pm * BM : Nat) : Int) :=
      IntV.mul_nat hpmv (IntV.I32.toInt_ofNat (by norm_num [BM]))
        (show pm * BM < 2 ^ (32 - 1) by simp only [BM] at *; omega)
    have hcov : co.toInt = (lo d k : Int) := by rw [hco']; exact IntV.I32.toInt_ofNat hlo31
    exact IntV.add_nat h1 hcov (show pm * BM + lo d k < 2 ^ (32 - 1) by simp only [BM] at *; omega)
  have hcond1 : IntV.lt (pmv * (IntV.ofNat BM : I32) + co) lim = decide (pm * BM + lo d k < lm d k) := by
    rw [IntV.lt_eq, hmc, hlimv]; simp only [decide_eq_decide]; push_cast; try simp only [BM]; omega
  have hom : ∀ ii : Fin BM, ((bc (pmv * (IntV.ofNat BM : I32) + co) + tl.arange 0 BM : Tensor [BM] I32).get1 ii).toInt
      = (rowOf d k pm ii : Int) := fun ii => by
    have := IntV.I32.toInt_sadd_arange (n := BM) hmc (by simp only [BM] at *; omega) ii
    refine this.trans ?_; unfold rowOf; push_cast; ring
  have hd2 := fun (ii : Nat) (hri : RowOk d k pm ii) => (show rowOf d k pm ii < lm d k by
    unfold RowOk at hri; have : lend d k ≤ lm d k := by unfold lend; split_ifs <;> simp
    omega)
  -- the first runtime `if`: a block that leaves the state buffer's pointer, then the rest of the body
  try dsimp only
  refine Safe.bind_ro (Safe.mono (Q := (fun (a : Ptr .f32 × I32 × I32) (m : Mem) => m = init ∧ ∃ (u : Bool) (r : Nat),
      (u = true → d.hasInit = true ∧ r < d.nreq) ∧
      a.1 = (stBuf d u).ptr (stBase d u (lc d k) r h : Nat) ∧
      (∀ ii, RowOk d k pm ii → (d.hasInit && fromInit d (tokOf d k pm ii)) = u) ∧
      (u = true → ∀ ii, RowOk d k pm ii → reqOf d (tokOf d k pm ii) = r) ∧
      a.2.1 = IntV.ofNat d.dstate ∧ a.2.2 = IntV.ofNat 1)) ?_ (fun a m hq => ?_) (subset_refl _))
  · by_cases hc1 : IntV.lt (pmv * (IntV.ofNat BM : I32) + co) lim = true
    · rw [ite_eq_left hc1]
      try simp only [Prog.pure_eq, Prog.bind_eq, Prog.bind_assoc, Prog.ret_bind]
      rw [hcond1] at hc1
      have hlt1 : pm * BM + lo d k < lm d k := of_decide_eq_true hc1
      have hlmT : lm d k ≤ d.seqlen - lc d k * d.chunk := by unfold lm; exact min_le_right _ _
      have hT0 : lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1 < d.seqlen := by omega
      have hmc1 : ((pmv * (IntV.ofNat BM : I32) + co) * (IntV.ofInt 1 : I32)).toInt =
          (((pm * BM + lo d k) * 1 : Nat) : Int) := by
        rw [ofInt1_I32]
        exact IntV.mul_nat hmc (IntV.I32.toInt_ofNat (by norm_num))
          (show (pm * BM + lo d k) * 1 < 2 ^ (32 - 1) by simp only [BM] at *; omega)
      have hseqm : d.seq_idx.ptr 0 + (pb * (IntV.ofNat d.seqlen : I32).cast +
          IntV.cast (ci * (IntV.ofNat d.chunk : I32) * (IntV.ofInt 1 : I32))) +
          (pmv * (IntV.ofNat BM : I32) + co) * (IntV.ofInt 1 : I32) =
          d.seq_idx.ptr ((lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1 : Nat) : Int) := by
        show (_ : Ptr .i32).offset _ = _
        rw [hsip, Buf.ptr_offset, hmc1]
        congr 1
      have hidx : lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1 < d.seq_idx.len :=
        lt_of_lt_of_le hT0 (seq_len hd)
      obtain ⟨vm, hvm⟩ := d.seq_idx.read_some hvseq hidx
      refine safe_load1 (v0 := vm) ?_ ?_ ?_
      · rw [hseqm]; exact hvm
      · rw [hseqm]; exact ((d.seq_idx.span_sub_elems (S := seq_idxElems d)
          (j := lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1) ⟨_, by omega, rfl⟩).trans
          (elems_R (b := d.seq_idx) (S := seq_idxElems d) (E := seq_idxElems d) (subset_refl _) hd.out_seq_idx_disj))
      have hvmv : vm = (IntV.ofNat (reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1)) : I32) := by
        have := hmeta.1 _ hT0
        rw [hvm] at this
        exact Option.some.inj this
      have hcov : co.toInt = (lo d k : Int) := by rw [hco']; exact IntV.I32.toInt_ofNat hlo31
      have hreq31 := reqOf_lt hd (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1)
      have hcoeq : IntV.eq co (IntV.ofInt 0 : I32) = decide (lo d k = 0) := by
        rw [IntV.eq_eq, hcov, IntV.toInt_ofInt_zero]; simp
      have hltc : IntV.lt (IntV.ofInt 0 : I32) co = decide (0 < lo d k) := by
        rw [IntV.lt_eq, hcov, IntV.toInt_ofInt_zero]; simp
      have hspv : IntV.eq sp vm = decide (prevReq d (lc d k) =
          reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1)) := by
        rw [IntV.eq_eq, hprev, hvmv, IntV.I32.toInt_ofNat (prevReq_lt hd _),
          IntV.I32.toInt_ofNat hreq31]; simp
      have hrw : ∀ ii, RowOk d k pm ii →
          lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1 = lc d k * d.chunk + rowOf d k pm 0 := by
        intro ii hri; unfold rowOf; ring
      have hreqs : ∀ ii, RowOk d k pm ii →
          reqOf d (tokOf d k pm ii) = reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1) := by
        intro ii hri
        have hrow : lo d k ≤ rowOf d k pm ii ∧ rowOf d k pm ii < lend d k :=
          ⟨by unfold rowOf; omega, hri⟩
        have hrow0 : lo d k ≤ rowOf d k pm 0 ∧ rowOf d k pm 0 < lend d k :=
          ⟨by unfold rowOf; omega, by unfold RowOk at hri; unfold rowOf at *; omega⟩
        rw [hrw ii hri]
        exact req_same hd hN hk hrow hrow0
      have hcnd : (IntV.eq co (IntV.ofInt 0 : I32) && !IntV.eq sp vm ||
          IntV.lt (IntV.ofInt 0 : I32) co) = true ↔
          (0 < lo d k ∨ prevReq d (lc d k) ≠
            reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1)) := by
        rw [hcoeq, hspv, hltc]
        by_cases h0 : 0 < lo d k
        · simp [h0]
        · have : lo d k = 0 := by omega
          simp [this]
      have hfi : ∀ ii, RowOk d k pm ii → (fromInit d (tokOf d k pm ii) = true ↔
          (0 < lo d k ∨ prevReq d (lc d k) ≠
            reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1))) := by
        intro ii hri
        have hrow : lo d k ≤ rowOf d k pm ii ∧ rowOf d k pm ii < lend d k :=
          ⟨by unfold rowOf; omega, hri⟩
        have := fromInit_init hd hN hk hrow
        rw [← hreqs ii hri]
        exact this
      by_cases hc2 : (IntV.eq co (IntV.ofInt 0 : I32) && !IntV.eq sp vm ||
          IntV.lt (IntV.ofInt 0 : I32) co) = true
      · rw [ite_eq_left hc2]
        try simp only [Prog.pure_eq, Prog.bind_eq, Prog.bind_assoc, Prog.ret_bind]
        have hrlt : reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1) < d.nreq :=
          (reqOf_spec hd hT0).1
        refine safe_ret ⟨rfl, true, reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1),
          fun _ => ⟨hN, hrlt⟩, ?_, ?_, ?_, rfl, rfl⟩
        · show d.initst.ptr 0 + vm * (IntV.ofNat (d.nheads * PN d) : I32) + phv * (IntV.ofNat (PN d) : I32) = _
          have hvmt : vm.toInt = (reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1) : Int) := by
            rw [hvmv]; exact IntV.I32.toInt_ofNat hreq31
          have hr1 : reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1) * (d.nheads * PN d) < 2 ^ 31 := by
            have h1 : reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1) ≤ d.nreq - 1 := by omega
            have h2 := (init_i32_PN hd hN)
            have := Nat.mul_le_mul_right (d.nheads * PN d) h1
            omega
          exact ptr_i d.initst hvmt hph hHPN hPN31 hr1 hhPN
        · intro ii hri
          have := (hfi ii hri).mpr (hcnd.mp hc2)
          simp [hN, this]
        · intro _ ii hri; exact hreqs ii hri
      · rw [ite_eq_right hc2]
        try simp only [Prog.pure_eq, Prog.bind_eq, Prog.bind_assoc, Prog.ret_bind]
        refine safe_ret ⟨rfl, false, 0, fun h' => absurd h' (by simp), ?_, ?_,
          fun h' => absurd h' (by simp), rfl, rfl⟩
        · simp only [stBuf, stBase, Bool.false_eq_true, ite_false]; exact hSP
        · intro ii hri
          have : ¬ fromInit d (tokOf d k pm ii) = true := fun h' => hc2 (hcnd.mpr ((hfi ii hri).mp h'))
          simp [this]
    · rw [ite_eq_right hc1]
      try simp only [Prog.pure_eq, Prog.bind_eq, Prog.bind_assoc, Prog.ret_bind]
      have hnone : ∀ ii, RowOk d k pm ii → False := by
        intro ii hri
        apply hc1
        rw [hcond1]
        have h1 : lo d k + 64 * pm + ii < lm d k := by
          have := hd2 ii hri; unfold rowOf at this; simpa [BM] using this
        exact decide_eq_true (by simp only [BM]; omega)
      refine safe_ret ⟨rfl, false, 0, fun h' => absurd h' (by simp), ?_,
        fun ii hri => (hnone ii hri).elim, fun h' => absurd h' (by simp), rfl, rfl⟩
      · simp only [stBuf, stBase, Bool.false_eq_true, ite_false]; exact hSP


  obtain ⟨pp, hdimS, dstS⟩ := a
  obtain ⟨hmi, u, r, hui, hS, hu, hr, hhd, hds⟩ := hq
  subst m
  try dsimp only at hS hhd hds ⊢
  have hcs31 : d.chunk < 2 ^ 31 := by have := hd.cs_le; omega
  have hcsv : (IntV.ofNat d.chunk : I32).toInt = (d.chunk : Int) := IntV.I32.toInt_ofNat hcs31
  have hlc31 := meta_lt hd hk
  have hlend := lend_le hd hk
  have hlo := lo_lt hd hk
  -- the columns
  have hP256 := P_small hd
  have hpnB : BN * pn < d.headdim + 64 := by unfold npn at hpn; simp only [BN] at *; omega
  have hbn : (pnv * (IntV.ofNat BN : I32)).toInt = ((pn * BN : Nat) : Int) :=
    IntV.mul_nat hpnv (IntV.I32.toInt_ofNat (by norm_num [BN])) (by simp only [BN] at *; omega)
  have hon : ∀ jj : Fin BN, ((bc (pnv * (IntV.ofNat BN : I32)) + tl.arange 0 BN : Tensor [BN] I32).get1 jj).toInt
      = (colOf pn jj : Int) := fun jj => by
    have := IntV.I32.toInt_sadd_arange (n := BN) hbn (by simp only [BN] at *; omega) jj
    refine this.trans ?_; unfold colOf; push_cast; ring
  -- `dA_cs_m`
  have hrowlt : ∀ l : Fin BM, rowOf d k pm l < 2 ^ 31 := fun l => by
    have := rowOf_lt hd hk hpm l.isLt; have := hd.cs_le; omega
  refine safe_load_vec d.dA (g := fun l : Fin BM => dtIdx d h (lc d k) 0 + rowOf d k pm l)
    (en := fun l : Fin BM => decide (rowOf d k pm l < d.chunk)) ?_ ?_ ?_ hvdA
    (fun l hl => elem_R (E := dAElems d) ⟨h, lc d k, rowOf d k pm l, hh, hnc, by simpa using hl,
      by unfold dAIdx dtIdx; ring⟩ hd.out_dA_disj) (fun dAm hd1 hd2 => ?_)
  · intro l
    rw [Tensor.get1_lt, Tensor.get1_full, IntV.lt_eq, hom l, hcsv]
    simp
  · intro l hl
    exact ptr_vec_lane d.dA hDAP hom hrowlt l
  · intro l hl
    have hl' : rowOf d k pm l < d.chunk := by simpa using hl
    have := dtIdx_lt hd hk hh (u := rowOf d k pm l) hl'
    have e : dtIdx d h (lc d k) 0 + rowOf d k pm l = dtIdx d h (lc d k) (rowOf d k pm l) := by
      unfold dtIdx; ring
    show dtIdx d h (lc d k) 0 + rowOf d k pm l < d.dA.len
    rw [e]; exact lt_of_lt_of_le this (dA_len hd)
  have hdAm : ∀ ii : Fin BM, RowOk d k pm ii → ∃ v : F32,
      init.read .f32 (d.dA.ptr (dtIdx d h (lc d k) (rowOf d k pm ii) : Int)).addr = some v ∧
        dAm.get1 ii = v := by
    intro ii hri
    have hl : rowOf d k pm ii < d.chunk := by unfold RowOk at hri; omega
    have e : dtIdx d h (lc d k) 0 + rowOf d k pm ii = dtIdx d h (lc d k) (rowOf d k pm ii) := by
      unfold dtIdx; ring
    refine ⟨dAm.get1 ii, ?_, rfl⟩
    have := hd1 ii (by simpa using hl)
    rw [← e]; exact this
  -- `c_idx_n`
  have hone64 : (IntV.ofInt 1 : I64).toInt = ((1 : Nat) : Int) := by
    simpa using IntV.toInt_ofInt_one (w := 64) (by norm_num)
  have hk1 : (pc + (IntV.ofInt 1 : I64)).toInt = ((k + 1 : Nat) : Int) :=
    IntV.add_nat hpc hone64 (by have := hd.nmeta_lt; show k + 1 < 2 ^ (64 - 1); omega)
  have hnm : (IntV.cast (IntV.ofNat d.nmeta : I32) : I64).toInt = (d.nmeta : Int) :=
    cast_ofNat (by have := hd.nmeta_lt; omega)
  have hmk : (IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pc &&
      IntV.lt (pc + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)) =
      decide (k + 1 < d.nmeta) := by
    rw [IntV.lt_eq, IntV.lt_eq, toInt_cast_neg1, hpc, hk1, hnm]
    have : (-1 : Int) < (k : Int) := by omega
    simp [this]
    omega
  refine safe_load_scalar d.chunk_indices (idx := k + 1) (mk := IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pc &&
      IntV.lt (pc + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)) ?_ ?_ (hvci hN)
    (fun hmk' => elem_R (E := chunk_indicesElems d) ⟨k + 1, by
      rw [hmk] at hmk'; have := of_decide_eq_true hmk'; omega, rfl⟩ (hd.out_chunk_indices_disj hN))
    (fun v hv1 hv2 => ?_)
  · intro hmk'
    exact Buf.ptr_zero_add_int d.chunk_indices hk1
  · intro hmk'
    rw [hmk] at hmk'
    have := idx_len hd hN
    have := of_decide_eq_true hmk'
    omega
  have hhi : lc d k = hostIdx d k := by simp [lc, hN]
  have hlo' : lo d k = hostOff d k := by simp [lo, hN]
  have hcn : v.item = if k + 1 < d.nmeta then (IntV.ofNat (hostIdx d (k + 1)) : I32)
      else IntV.ofInt (-1) := by
    by_cases hlt : k + 1 < d.nmeta
    · rw [ite_eq_left hlt]
      have hm : (IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pc &&
          IntV.lt (pc + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)) = true := by
        rw [hmk]; simpa using hlt
      have h1 := hv1 hm
      have h2 := hmeta.2.1 hN (k + 1) hlt
      rw [h1] at h2
      exact Option.some.inj h2
    · rw [ite_eq_right hlt]
      have hm : (IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pc &&
          IntV.lt (pc + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)) = false := by
        rw [hmk]; simpa using hlt
      exact hv2 hm
  subst hci hco'
  have hlcv : (IntV.ofNat (lc d k) : I32).toInt = (lc d k : Int) := IntV.I32.toInt_ofNat hlc31.1
  have hlov : (IntV.ofNat (lo d k) : I32).toInt = (lo d k : Int) := IntV.I32.toInt_ofNat hlc31.2
  have hceq : IntV.eq (IntV.ofNat (lc d k) : I32) v.item =
      decide (k + 1 < d.nmeta ∧ hostIdx d (k + 1) = hostIdx d k) := by
    rw [IntV.eq_eq, hcn, hlcv]
    by_cases hlt : k + 1 < d.nmeta
    · have hm := meta_lt hd hlt
      rw [ite_eq_left hlt, IntV.I32.toInt_ofNat (by simpa [lc, hN] using hm.1)]
      simp only [hlt, true_and, decide_eq_decide]; rw [hhi]; omega
    · rw [ite_eq_right hlt, IntV.toInt_ofInt_neg_one (by norm_num)]
      simp only [hlt, false_and, decide_false, decide_eq_false_iff_not]; omega
  have hlt0 : IntV.lt (IntV.ofInt 0 : I32) (IntV.ofNat (lo d k)) = decide (0 < lo d k) := by
    rw [IntV.lt_eq, IntV.toInt_ofInt_zero, hlov]; simp

  try dsimp only
  refine Safe.bind_ro (Safe.mono (Q := (fun (a : I32 × F32) (m : Mem) => m = init ∧ a.1.toInt = (lend d k : Int) ∧
      ((0 < lo d k ∧ ∃ b : F32, init.read .f32
        (d.dA.ptr (dtIdx d h (lc d k) (lo d k - 1) : Int)).addr = some b ∧ a.2 = b) ∨
       (lo d k = 0 ∧ a.2 = zf32)))) ?_ (fun a m hq => ?_) (subset_refl _))
  · try dsimp only
    by_cases hc : (IntV.eq (IntV.ofNat (lc d k) : I32) v.item || IntV.lt (IntV.ofInt 0 : I32)
        (IntV.ofNat (lo d k))) = true
    · rw [ite_eq_left hc]
      refine safe_load_scalar d.chunk_offsets (idx := k + 1) (mk := IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pc &&
        IntV.lt (pc + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)) ?_ ?_ (hvco hN)
        (fun hmk' => elem_R (E := chunk_offsetsElems d) ⟨k + 1, by
          rw [hmk] at hmk'; have := of_decide_eq_true hmk'; omega, rfl⟩ (hd.out_chunk_offsets_disj hN))
        (fun v2 hv1' hv2' => ?_)
      · intro _; exact Buf.ptr_zero_add_int d.chunk_offsets hk1
      · intro hmk'
        rw [hmk] at hmk'
        have := offs_len hd hN
        have := of_decide_eq_true hmk'
        omega
      have hcoffn : v2.item = if k + 1 < d.nmeta then (IntV.ofNat (hostOff d (k + 1)) : I32)
          else IntV.ofNat d.chunk := by
        by_cases hlt : k + 1 < d.nmeta
        · rw [ite_eq_left hlt]
          have hm : (IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pc &&
              IntV.lt (pc + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)) =
              true := by rw [hmk]; simpa using hlt
          have h2 := hmeta.2.2 hN (k + 1) hlt
          rw [hv1' hm] at h2
          exact Option.some.inj h2
        · rw [ite_eq_right hlt]
          have hm : (IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pc &&
              IntV.lt (pc + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)) =
              false := by rw [hmk]; simpa using hlt
          exact hv2' hm
      -- the decay boundary
      have hone32 : (IntV.ofInt 1 : I32).toInt = 1 := IntV.toInt_ofInt_one (by norm_num)
      have hco1 : ((IntV.ofNat (lo d k) : I32) - IntV.ofInt 1).toInt = (lo d k : Int) - 1 :=
        IntV.toInt_sub hlov hone32 (by
          simp only [IntV.SFits]; have := hlc31.2; constructor <;> omega)
      have hmkb : (IntV.lt (IntV.ofInt (-1) : I32) ((IntV.ofNat (lo d k) : I32) - IntV.ofInt 1) &&
          IntV.lt (IntV.ofNat (lo d k) : I32) (IntV.ofNat d.chunk)) = decide (0 < lo d k) := by
        rw [IntV.lt_eq, IntV.lt_eq, IntV.toInt_ofInt_neg_one (by norm_num), hco1, hlov, hcsv]
        have := lo_lt hd hk
        by_cases h0 : 0 < lo d k
        · simp [h0, this]
        · have : lo d k = 0 := by omega
          simp [this]
      have eite : ∀ (c : Bool) (a b : I32),
          (if c = true then (Prog.ret a : Prog I32) else Prog.ret b) = Prog.ret (if c = true then a else b) :=
        fun c a b => by split <;> rfl
      simp only [Prog.pure_eq, Prog.bind_eq, eite, Prog.ret_bind, Prog.bind_assoc]
      refine safe_load_scalar d.dA (idx := dtIdx d h (lc d k) (lo d k - 1))
        (mk := IntV.lt (IntV.ofInt (-1) : I32) ((IntV.ofNat (lo d k) : I32) - IntV.ofInt 1) &&
          IntV.lt (IntV.ofNat (lo d k) : I32) (IntV.ofNat d.chunk)) ?_ ?_ hvdA
        (fun hm => elem_R (E := dAElems d) ⟨h, lc d k, lo d k - 1, hh, hnc, by
          have := lo_lt hd hk; omega, rfl⟩ hd.out_dA_disj) (fun vb hb1 hb2 => ?_)
      · intro hm
        rw [hmkb] at hm
        have h0 : 0 < lo d k := of_decide_eq_true hm
        show Ptr.offset (_ : Ptr .f32) _ = _
        have h1 : (((IntV.ofNat (lo d k) : I32) - IntV.ofInt 1) * (IntV.ofInt 1 : I32)).toInt =
            ((lo d k - 1 : Nat) : Int) := by
          have := IntV.mul_nat (a := ((IntV.ofNat (lo d k) : I32) - IntV.ofInt 1)) (b := (IntV.ofInt 1 : I32))
            (x := lo d k - 1) (y := 1) (by rw [hco1]; push_cast [Nat.cast_sub h0]; ring)
            (by decide) (show (lo d k - 1) * 1 < 2 ^ (32 - 1) by omega)
          rw [this]; simp
        rw [hDAP, Buf.ptr_offset, h1]
        congr 1
      · intro hm
        rw [hmkb] at hm
        have h0 : 0 < lo d k := of_decide_eq_true hm
        have := dtIdx_lt hd hk hh (u := lo d k - 1) (by have := lo_lt hd hk; omega)
        exact lt_of_lt_of_le this (dA_len hd)
      have hbd : ((0 < lo d k ∧ ∃ b : F32, init.read .f32
          (d.dA.ptr (dtIdx d h (lc d k) (lo d k - 1) : Int)).addr = some b ∧ vb.item = b) ∨
          (lo d k = 0 ∧ vb.item = zf32)) := by
        by_cases h0 : 0 < lo d k
        · have hm : (IntV.lt (IntV.ofInt (-1) : I32) ((IntV.ofNat (lo d k) : I32) - IntV.ofInt 1) &&
              IntV.lt (IntV.ofNat (lo d k) : I32) (IntV.ofNat d.chunk)) = true := by
            rw [hmkb]; simpa using h0
          exact Or.inl ⟨h0, vb.item, hb1 hm, rfl⟩
        · have hm : (IntV.lt (IntV.ofInt (-1) : I32) ((IntV.ofNat (lo d k) : I32) - IntV.ofInt 1) &&
              IntV.lt (IntV.ofNat (lo d k) : I32) (IntV.ofNat d.chunk)) = false := by
            rw [hmkb]; simpa using h0
          exact Or.inr ⟨by omega, hb2 hm⟩
      refine safe_ret ⟨rfl, ?_, hbd⟩
      try dsimp only
      have hlt' := lend_eq_init hd hN hk
      have e32 : ∀ a b : I32, (tl.iminimum (Tensor.scalar a) (Tensor.scalar b)).item = IntV.min a b :=
        fun _ _ => rfl
      by_cases hq : (IntV.ofNat (lc d k) : I32).eq v.item = true
      · rw [ite_eq_left hq]
        rw [hceq] at hq
        have hq' := of_decide_eq_true hq
        have hoff : v2.item = IntV.ofNat (hostOff d (k + 1)) := by rw [hcoffn, ite_eq_left hq'.1]
        have hoffv : (IntV.ofNat (hostOff d (k + 1)) : I32).toInt = (hostOff d (k + 1) : Int) :=
          IntV.I32.toInt_ofNat (by have := (meta_lt hd hq'.1).2; simpa [lo, hN] using this)
        rw [e32, IntV.toInt_min, hoff, hoffv, hlimv, hlt'.1 hq']
        push_cast; rfl
      · rw [ite_eq_right hq]
        rw [hceq] at hq
        rw [hlimv, (hlt'.2 (by simpa using hq))]
    · rw [ite_eq_right hc]
      have hc' : ¬ ((k + 1 < d.nmeta ∧ hostIdx d (k + 1) = hostIdx d k) ∨ 0 < lo d k) := by
        intro h'
        apply hc
        rw [Bool.or_eq_true, hceq, hlt0]
        simpa using h'
      push Not at hc'
      have hlend : lend d k = lm d k := by
        unfold lend; rw [ite_eq_right]; intro hh'; exact (hc'.1 hh'.2.1 hh'.2.2) |>.elim
      have hlo0 : lo d k = 0 := by omega
      refine safe_ret ⟨rfl, ?_, Or.inr ⟨hlo0, rfl⟩⟩
      try dsimp only
      rw [hlend]; exact hlimv
  obtain ⟨lim', boundary⟩ := a
  obtain ⟨hmi, hlimF, hbd⟩ := hq
  subst m
  try dsimp only at hlimF hbd ⊢
  refine safe_sub (fun xt hxt => ?_)
  refine safe_math (fun i => dev.expTotal _) (fun ex hex => ?_)
  have hcs31 : d.chunk < 2 ^ 31 := by have := hd.cs_le; omega
  have hpmB : BM * pm < d.chunk := by unfold nmt at hpm; simp only [BM] at *; have := cs_pos hd; omega
  generalize (bc (pmv * (IntV.ofNat BM : I32) + (IntV.ofNat (lo d k) : I32)) + tl.arange 0 BM : Tensor [BM] I32) = offs_m at hom ⊢
  generalize ((bc (pnv * (IntV.ofNat BN : I32)) : Tensor [BN] I32) + tl.arange 0 BN : Tensor [BN] I32) = offs_n at hon ⊢
  have homw : ∀ ii : Fin BM, ((widenI offs_m).get1 ii).toInt = (rowOf d k pm ii : Int) :=
    fun ii => (widenI_toInt offs_m ii).trans (hom ii)
  have hlend := lend_le hd hk
  have hcsp := cs_pos hd
  have hg := grp_lt hd hh
  have hN31 : d.dstate < 2 ^ 31 := by have := hd.N_le; have := hd.bsd_le; omega
  have hcT31 : d.cT < 2 ^ 31 := by
    have := hd.c_off; nlinarith [hd.cT_ge, hd.dstate_pos, hd.groups_pos, Nat.zero_le 64]
  have hcT : (IntV.ofNat d.cT : I32).toInt = (d.cT : Int) := IntV.I32.toInt_ofNat hcT31
  have hone : (IntV.ofNat 1 : I32).toInt = ((1 : Nat) : Int) := IntV.I32.toInt_ofNat (by norm_num)
  have hNv : (IntV.ofNat d.dstate : I32).toInt = (d.dstate : Int) := IntV.I32.toInt_ofNat hN31
  have hkd : ∀ n : Fin 64, ((tl.arange 0 64 : Tensor [64] I32).get1 n).toInt = (n.val : Int) :=
    fun n => IntV.I32.toInt_tl_arange (n := 64) (by have := hd.bsd_le; omega) n
  -- the `[BM, BSD]` tile of `C`
  have hCfit : (lend d k - 1) * d.cT + (d.dstate - 1) * 1 < 2 ^ (32 - 1) := by
    have h1 : (lend d k - 1) * d.cT ≤ (2 * d.chunk + 64) * d.cT :=
      Nat.mul_le_mul_right _ (by omega)
    have := hd.c_off; have := hd.N_le; omega
  have hCp := Tile2.ptr_lane_on (d := .bf16) d.C hCP (rows := offs_m) (cols := tl.arange 0 64)
    (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun n : Fin 64 => n.val) hom hkd hcT hone hCfit
  have hClen : lend d k = 0 ∨ d.dstate = 0 ∨
      lc d k * d.chunk * d.cT + grp d h * d.dstate + (lend d k - 1) * d.cT + (d.dstate - 1) * 1 < d.C.len := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · exact Or.inl h0
    refine Or.inr (Or.inr ?_)
    have e1 : (lc d k * d.chunk + (lend d k - 1)) * d.cT ≤ (d.seqlen - 1) * d.cT :=
      Nat.mul_le_mul_right _ (by omega)
    have e1' : (lc d k * d.chunk + (lend d k - 1)) * d.cT =
        lc d k * d.chunk * d.cT + (lend d k - 1) * d.cT := Nat.add_mul _ _ _
    have e2 : (grp d h + 1) * d.dstate ≤ d.ngroups * d.dstate := grp_mul_le hd hh d.dstate
    have e2' : (grp d h + 1) * d.dstate = grp d h * d.dstate + d.dstate := by rw [Nat.add_mul, Nat.one_mul]
    have := (C_len hd)
    have := hd.dstate_pos
    omega
  -- the `[BSD, BN]` tile of the state
  have hdsv : dstS.toInt = ((1 : Nat) : Int) := by rw [hds]; exact hone
  have hdhv : hdimS.toInt = (d.dstate : Int) := by rw [hhd]; exact hNv
  have hP31 : d.headdim < 2 ^ 31 := P_lt31 hd
  have hPv : (IntV.ofNat d.headdim : I32).toInt = (d.headdim : Int) := IntV.I32.toInt_ofNat hP31
  have hPN31 : d.headdim * d.dstate < 2 ^ 31 := by
    have h1 := (st_i32_PN hd)
    have h2 : d.headdim * d.dstate ≤ d.nc * (d.nheads * PN d) := by
      have h3 : 1 ≤ d.nc * d.nheads := Nat.mul_pos (nc_pos hd) hd.nheads_pos
      calc d.headdim * d.dstate = 1 * (d.headdim * d.dstate) := (Nat.one_mul _).symm
        _ ≤ (d.nc * d.nheads) * (d.headdim * d.dstate) := Nat.mul_le_mul_right _ h3
        _ = d.nc * (d.nheads * PN d) := by unfold PN; ring
    omega
  have hSfit0 : (d.dstate - 1) * 1 < 2 ^ (32 - 1) := by omega
  have hSfit1 : (d.headdim - 1) * d.dstate < 2 ^ (32 - 1) := by
    have : (d.headdim - 1) * d.dstate ≤ d.headdim * d.dstate := Nat.mul_le_mul_right _ (by omega)
    omega
  have hSfit : (d.dstate - 1) * 1 + (d.headdim - 1) * d.dstate < 2 ^ (32 - 1) := by
    have : (d.headdim - 1) * d.dstate + d.dstate ≤ d.headdim * d.dstate := by
      have := hd.headdim_pos
      exact le_of_eq (by rw [← Nat.succ_mul]; congr 1; omega)
    have := hd.dstate_pos
    omega
  have huc : u = false → lc d k < d.nc := fun _ => lc_lt hd hk
  have hSlen : d.dstate = 0 ∨ d.headdim = 0 ∨ stBase d u (lc d k) r h + (d.dstate - 1) * 1 + (d.headdim - 1) * d.dstate <
      (stBuf d u).len := Or.inr (Or.inr (st_len hd hh huc hui))
  refine safe_convert (fun _ => exists_conv_f32_bf16 _ _) (fun z hz => ?_)
  have hz0 : ∀ i j, z.get2 i j = FloatV.ofPat 0 := fun i j =>
    convRel_zf32 (by have := hz (i, j, ()); simp only [tl.full] at this; exact this)
  refine safe_load_tileAt d.C (e := lc d k * d.chunk * d.cT + grp d h * d.dstate) (s0 := d.cT) (s1 := 1)
    (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun n : Fin 64 => n.val) (M := lend d k)
    (N := d.dstate) ?_ ?_ ?_ hvC ?_ fun vC hv1 hv2 => ?_
  · exact hCp
  · exact maskAt_gen homw hkd hlimF hNv
  · exact hClen
  · exact tile_C_R hd hlend.2 hg le_rfl _ _
  refine safe_load_tileAt (stBuf d u) (e := stBase d u (lc d k) r h) (s0 := 1) (s1 := d.dstate)
    (ρ := fun n : Fin 64 => n.val) (κ := fun jj : Fin BN => colOf pn jj) (M := d.dstate)
    (N := d.headdim) ?_ ?_ ?_ (stBuf_valid hvst hvin u (fun h' => (hui h').1)) ?_ fun vS hS1 hS2 => ?_
  · exact Tile2.ptr_lane_sum_swap_of_on (stBuf d u) hS
      (fun i j hi => Tile2.colMul_toInt_on hkd hdsv hSfit0 i j hi)
      (fun i j hj => Tile2.rowMul_toInt_on hon hdhv hSfit1 i j hj) hSfit
  · exact maskAt_gen hkd hon hNv hPv
  · exact hSlen
  · exact tile_st_R hd u (fun h' => (hui h').1) huc (fun h' => (hui h').2) hh _ _
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun b1 hb1 => ?_)
  refine safe_dot (dev.dotTotal _ _ _) (fun rr hrr => ?_)
  refine safe_mul (fun acc hacc => ?_)
  have hA : APost d init k pm pn h acc := by
    intro hV ii jj hri hcj
    have hrow : lo d k ≤ rowOf d k pm ii ∧ rowOf d k pm ii < lend d k := ⟨by unfold rowOf; omega, hri⟩
    obtain ⟨ht, hchk, -, -⟩ := tok_of_row hd hk hrow
    have ht' : tokOf d k pm ii < d.seqlen := ht
    have hchk' : chk d (tokOf d k pm ii) = lc d k := hchk
    have hrow' : rowOf d k pm ii < lend d k := hri
    refine accA_fact (P := E.P) dev.dotAcc hd hV ht' hh hcj (hbs := hb) ?hsc hrr ?_ ?_ (hacc (ii, jj, ()))
    · -- the scale of the state term
      obtain ⟨hT, hchk2, hmod, hlOff⟩ := tok_of_row hd hk hrow
      replace hlOff := hlOff hN
      have hT' : tokOf d k pm ii < d.seqlen := hT
      have hmod' : tokOf d k pm ii % d.chunk = rowOf d k pm ii := hmod
      have hlOff' : lOff d (tokOf d k pm ii) = lo d k := hlOff
      obtain ⟨a, hra, hav⟩ := hdAm ii hri
      refine scale_init (P := E.P) dev.expAcc hd hV hN hT' hh (p := 0) hd.headdim_pos (a := a)
        (b := boundary) (xt := xt.get1 ii) ?_ ?_ ?_ ?_
      · rw [hchk', hmod']; exact hra
      · rw [hlOff', hchk']
        rcases hbd with ⟨h0, b, hrb, hbb⟩ | ⟨h0, hbb⟩
        · exact Or.inl ⟨h0, by rw [hbb]; exact hrb⟩
        · exact Or.inr ⟨h0, hbb⟩
      · have h1 := hxt (ii, ())
        have e1 : dAm.get (ii, ()) = a := hav
        rw [e1] at h1
        exact h1
      · exact hex (ii, ())
    · intro n
      have e : cIdx d (tokOf d k pm ii) (grp d h) n =
          lc d k * d.chunk * d.cT + grp d h * d.dstate + rowOf d k pm ii * d.cT + n * 1 := by
        unfold cIdx tokOf; ring
      refine ⟨fun hn => ?_, fun hn => ?_⟩
      · rw [e]; exact hv1 ii n hrow' hn
      · exact (hv2 ii n (by omega) z rfl).trans (hz0 ii n)
    · intro n
      refine ⟨vS.get2 n jj, ?_, fun hn => ?_, fun hn => ?_⟩
      · exact hb1 (n, jj, ())
      · have e : stSrc d (tokOf d k pm ii) h (colOf pn jj) n =
            (stBuf d u).ptr ((stBase d u (lc d k) r h + n * 1 + colOf pn jj * d.dstate : Nat) : Int) := by
          unfold stSrc
          rw [hu ii hri, hchk']
          cases u
          · simp only [stBase, Bool.false_eq_true, ite_false]; congr 2; ring
          · rw [hr rfl ii hri]; congr 2; ring
        rw [e]; exact hS1 n jj hn hcj
      · exact hS2 n jj (by omega) (bc zf32) rfl

  -- phase B: the loop over the chunk's tokens (line 397)
  have hone' : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := by decide
  have hcsw : (IntV.ofNat d.chunk : I32).toInt = (d.chunk : Int) := hcsv
  have hok : ∀ l : Fin BK, ((tl.arange 0 BK + (bc (IntV.ofNat (lo d k) : I32) : Tensor [BK] I32) : Tensor [BK] I32).get1 l).toInt =
      ((lo d k + l : Nat) : Int) := fun l => by
    have h1 := IntV.I32.toInt_tl_arange (n := BK) (by norm_num [BK]) l
    have h2 := l.isLt
    show ((tl.arange 0 BK).get1 l + (IntV.ofNat (lo d k) : I32)).toInt = _
    rw [show lo d k + (l : Nat) = (l : Nat) + lo d k by ring]
    exact IntV.add_nat h1 hlov (by have := lo_lt hd hk; have := hd.cs_le; simp only [BK] at *; omega)
  refine loop_some S ?C ?hhi ?hst0 (hkont := fun t hB => ?_)
  rotate_right
  have hlend := lend_le hd hk
  have hcsp := cs_pos hd
  have hcs14 := hd.cs_le
  have hlo' := lo_lt hd hk
  have hP256 := P_small hd
  have hw : 32 ≤ 32 := by norm_num
  have hpow : 2 ^ 31 ≤ 2 ^ (32 - 1) := Nat.pow_le_pow_right (by norm_num) (by omega)
  have hpmB : BM * pm < d.chunk := by
    unfold nmt at hpm; simp only [BM] at *; omega
  have hpnB : BN * pn < d.headdim + 64 := by
    unfold npn at hpn; simp only [BN] at *; omega
  have hone : (IntV.ofNat 1 : I32).toInt = ((1 : Nat) : Int) := IntV.I32.toInt_ofNat (by norm_num)
  have hoo := hom
  have hnn := hon
  -- `D[h]`
  have hhD : h < d.D.len := lt_of_lt_of_le hh (D_len hd)
  have hDp : d.D.ptr 0 + phv * (IntV.ofInt 1 : I32) = d.D.ptr (h : Int) := by
    have : (phv * (IntV.ofInt 1 : I32)).toInt = ((h * 1 : Nat) : Int) :=
      IntV.mul_nat hph (by decide) (show h * 1 < 2 ^ (32 - 1) by have := hd.grid_z; omega)
    show (d.D.ptr 0).offset _ = _
    rw [Buf.ptr_offset, this]; congr 1; push_cast; ring
  obtain ⟨D0, hD0⟩ := d.D.read_some hvD hhD
  refine safe_load1 (p := d.D.ptr 0 + phv * (IntV.ofInt 1 : I32)) (v0 := D0)
    (by rw [hDp]; exact hD0)
    (by rw [hDp]; exact ((d.D.span_sub_elems (S := DElems d) (j := h) ⟨h, hh, rfl⟩).trans
      (elems_R (b := d.D) (S := DElems d) (E := DElems d) (subset_refl _) hd.out_D_disj))) ?_
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun Dc hDc => ?_)
  -- the residual `x` tile
  refine safe_convert (fun _ => exists_conv_f32_bf16 _ _) (fun z hz => ?_)
  have hz0 : ∀ i j, z.get2 i j = FloatV.ofPat 0 := fun i j =>
    convRel_zf32 (by have := hz (i, j, ()); simp only [tl.full] at this; exact this)
  have hxTv : (IntV.ofNat d.xT : I32).toInt = (d.xT : Int) := by
    refine IntV.I32.toInt_ofNat ?_
    have := hd.x_off; have : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
    omega
  have hPv : (IntV.ofNat d.headdim : I32).toInt = (d.headdim : Int) := IntV.I32.toInt_ofNat (by omega)
  have hxfit : (lend d k - 1) * d.xT + (d.headdim - 1) * 1 < 2 ^ (32 - 1) := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · rw [h0]; simp only [Nat.zero_sub, Nat.zero_mul]; omega
    have h1 : lend d k * d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.mul_le_mul_right _ (by omega)
    have e : (lend d k - 1) * d.xT + d.xT = lend d k * d.xT := by
      rw [← Nat.succ_mul]; congr 1; omega
    have := hd.x_off; have := hd.xT_ge
    have h3 : d.headdim ≤ d.nheads * d.headdim := Nat.le_mul_of_pos_left _ hd.nheads_pos
    have := hd.headdim_pos
    omega
  have hxlen : lend d k = 0 ∨ d.headdim = 0 ∨
      xIdx d (lc d k * d.chunk) h 0 + (lend d k - 1) * d.xT + (d.headdim - 1) * 1 < d.x.len := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · exact Or.inl h0
    · exact Or.inr (Or.inr (x_tile_len hd hk hh h0))
  refine safe_load_tileAt d.x (e := xIdx d (lc d k * d.chunk) h 0) (s0 := d.xT) (s1 := 1)
    (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
    (M := lend d k) (N := d.headdim) ?_ ?_ ?_ hvx ?_ fun xr0 hx1 hx2 => ?_
  · exact Tile2.ptr_lane_on (d := .bf16) d.x hXP (rows := offs_m) (cols := offs_n)
      (a0 := (IntV.ofNat d.xT : I32)) (a1 := (IntV.ofNat 1 : I32))
      (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
      (M := lend d k) (N := d.headdim) hom hon hxTv hone hxfit
  · exact maskAt_gen (fun ii => (widenI_toInt offs_m ii).trans (hom ii)) hon hlimF hPv
  · exact hxlen
  · exact tile_x_R hd hlend.2 hh le_rfl _ _
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun xr hxr => ?_)
  refine safe_mul (fun xDm hxDm => ?_)
  refine safe_addc (fun accF hma => ?_)
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun out16 ho => ?_)
  refine safe_last ?_
  have hHP31 : d.nheads * d.headdim < 2 ^ 31 := by
    have := hd.out_off
    have : d.nheads * d.headdim ≤ (2 * d.chunk + 64) * (d.nheads * d.headdim) := Nat.le_mul_of_pos_left _ (by omega)
    omega
  have hHPv : (IntV.ofNat (d.nheads * d.headdim) : I32).toInt = ((d.nheads * d.headdim : Nat) : Int) :=
    IntV.I32.toInt_ofNat hHP31
  have hPHP : d.headdim ≤ d.nheads * d.headdim := Nat.le_mul_of_pos_left _ hd.nheads_pos
  have hofit0 : (lend d k - 1) * (d.nheads * d.headdim) + (d.headdim - 1) * 1 < 2 ^ (32 - 1) := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · rw [h0]; simp only [Nat.zero_sub, Nat.zero_mul]; omega
    have h1 : lend d k * (d.nheads * d.headdim) ≤ (2 * d.chunk + 64) * (d.nheads * d.headdim) :=
      Nat.mul_le_mul_right _ (by omega)
    have e : (lend d k - 1) * (d.nheads * d.headdim) + d.nheads * d.headdim = lend d k * (d.nheads * d.headdim) := by
      rw [← Nat.succ_mul]; congr 1; omega
    have := hd.out_off; have := hd.headdim_pos
    omega
  have hofit1 : (lend d k - 1) * (d.nheads * d.headdim) < 2 ^ (32 - 1) := by omega
  have hofit2 : (d.headdim - 1) * 1 < 2 ^ (32 - 1) := by omega
  have houtlen : lend d k = 0 ∨ d.headdim = 0 ∨ lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim +
      (lend d k - 1) * (d.nheads * d.headdim) + (d.headdim - 1) * 1 < d.out.len := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · exact Or.inl h0
    refine Or.inr (Or.inr ?_)
    have e1 : (lc d k * d.chunk + (lend d k - 1)) * (d.nheads * d.headdim) ≤ (d.seqlen - 1) * (d.nheads * d.headdim) := 
      Nat.mul_le_mul_right _ (by omega)
    have e1' : (lc d k * d.chunk + (lend d k - 1)) * (d.nheads * d.headdim) =
        lc d k * d.chunk * (d.nheads * d.headdim) + (lend d k - 1) * (d.nheads * d.headdim) := Nat.add_mul _ _ _
    have e2 : (h + 1) * d.headdim ≤ d.nheads * d.headdim := Nat.mul_le_mul_right _ hh
    have e2' : (h + 1) * d.headdim = h * d.headdim + d.headdim := by rw [Nat.add_mul, Nat.one_mul]
    have e3 : (d.seqlen - 1) * (d.nheads * d.headdim) + d.nheads * d.headdim = d.seqlen * (d.nheads * d.headdim) := by
      rw [← Nat.succ_mul]; congr 1; have := T_pos hd; omega
    have := (out_len hd); have := hd.headdim_pos
    omega
  refine safe_store_tileAt d.out (e := lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim) (s0 := d.nheads * d.headdim)
    (s1 := 1) (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
    (M := lend d k) (N := d.headdim) ?_ ?_ ?_ ?_ ?_ ?_ hvout (subset_refl _) fun m' hread hframe hpres => ?_
  · exact Tile2.ptr_lane_sum_of_on (d := .bf16) d.out hOP
      (x := (IntV.ofNat (d.nheads * d.headdim) : I32) * offs_m.col BN)
      (y := offs_n.row BM * (IntV.ofNat 1 : I32))
      (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
      (M := lend d k) (N := d.headdim) (s0 := d.nheads * d.headdim) (s1 := 1)
      (fun i j hi => Tile2.mulCol_toInt_on hoo hHPv hofit1 i j hi)
      (fun i j hj => Tile2.rowMul_toInt_on hnn hone hofit2 i j hj) hofit0
  · exact maskAt_gen (fun ii => (widenI_toInt offs_m ii).trans (hom ii)) hnn hlimF hPv
  · exact houtlen
  · exact Tile2.inj_rowMajor (by norm_num) (by omega)
  · intro i i' _ _ h'; exact Fin.ext (by unfold rowOf at h'; omega)
  · intro j j' _ _ h'; exact Fin.ext (by unfold colOf at h'; omega)
  refine safe_ret ?_
  intro ii jj hii hjj hri hcj
  have hrow : lo d k ≤ rowOf d k pm ii ∧ rowOf d k pm ii < lend d k :=
    ⟨by unfold rowOf; omega, hri⟩
  have ht' : tokOf d k pm ii < d.seqlen := (tok_of_row hd hk hrow).1
  have hidx : lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim + rowOf d k pm ii * (d.nheads * d.headdim) +
      colOf pn jj * 1 = outIdx d (tokOf d k pm ii) h (colOf pn jj) := by
    unfold outIdx tokOf; ring
  refine ⟨out16.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩, ?_, fun hV => ?_⟩
  · unfold rdB
    rw [← hidx]
    exact hread ⟨ii, hii⟩ ⟨jj, hjj⟩ hri hcj
  · have hx0 : init.read .bf16 (d.x.ptr (xIdx d (tokOf d k pm ii) h (colOf pn jj) : Int)).addr =
        some (xr0.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) := by
      have e : xIdx d (lc d k * d.chunk) h 0 + rowOf d k pm ii * d.xT + colOf pn jj * 1 =
          xIdx d (tokOf d k pm ii) h (colOf pn jj) := by unfold xIdx tokOf; ring
      rw [← e]; exact hx1 ⟨ii, hii⟩ ⟨jj, hjj⟩ hri hcj
    refine final_fact hd hV ht' hh hcj (acc := t.1.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) (D := Dc.item)
      (xr := xr.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) (r := accF.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩)
      (hB hV ⟨ii, hii⟩ ⟨jj, hjj⟩ hri hcj) hD0 (hDc ()) hx0 (hxr (⟨ii, hii⟩, ⟨jj, hjj⟩, ()))
      (m := xDm.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) (hxDm (⟨ii, hii⟩, ⟨jj, hjj⟩, ()))
      (hma (⟨ii, hii⟩, ⟨jj, hjj⟩, ())) (ho (⟨ii, hii⟩, ⟨jj, hjj⟩, ()))

  case C => exact ⟨by norm_num, hom, hon, hok, widenI_toInt, hcsw, hlimF, hdAm⟩
  case hhi =>
    have h1 : (pmv + IntV.ofInt 1).toInt = ((pm + 1 : Nat) : Int) :=
      IntV.add_nat hpmv (by simpa using IntV.toInt_ofInt_one (w := 32) (by norm_num))
        (by simp only [BM] at *; omega)
    have h2 := IntV.mul_nat h1 (IntV.I32.toInt_ofNat (n := BM) (by norm_num [BM]))
      (show (pm + 1) * BM < 2 ^ (32 - 1) by have := hd.cs_le; simp only [BM] at *; omega)
    have hkm : ((pmv + IntV.ofInt 1) * (IntV.ofNat BM : I32)).toInt = ((BM * (pm + 1) : Nat) : Int) := by
      rw [h2, Nat.mul_comm]
    have e : ∀ a b : I32, (tl.iminimum (Tensor.scalar a) (Tensor.scalar b)).item = IntV.min a b :=
      fun _ _ => rfl
    rw [e, IntV.toInt_min, hkm, hlimF]; push_cast; rfl
  case hst0 =>
    have hxTv : (IntV.ofNat d.xT : I32).toInt = (d.xT : Int) := by
      refine IntV.I32.toInt_ofNat ?_
      have := hd.x_off; have : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
      omega
    have hok' : ∀ l : Fin BK, ((tl.arange 0 BK + (bc (IntV.ofNat (lo d k) : I32) : Tensor [BK] I32) : Tensor [BK] I32).get1 l).toInt =
        ((lo d k + BK * 0 + l : Nat) : Int) := fun l => by simpa using hok l
    have hlt1 : ∀ l : Fin BK, (lo d k + l) * 1 < 2 ^ (32 - 1) := by
      intro l; have := l.isLt; have := lo_lt hd hk; have := hd.cs_le; simp only [BK] at *; omega
    have hm : ∀ l : Fin BK, (((tl.arange 0 BK + (bc (IntV.ofNat (lo d k) : I32) : Tensor [BK] I32) : Tensor [BK] I32) *
        (bc (IntV.ofInt 1 : I32) : Tensor [BK] I32)).get (l, ())).toInt = (((lo d k + l) * 1 : Nat) : Int) := fun l => by
      rw [show ((tl.arange 0 BK + (bc (IntV.ofNat (lo d k) : I32) : Tensor [BK] I32) : Tensor [BK] I32) *
          (bc (IntV.ofInt 1 : I32) : Tensor [BK] I32)).get (l, ()) =
        ((tl.arange 0 BK + (bc (IntV.ofNat (lo d k) : I32) : Tensor [BK] I32) : Tensor [BK] I32).get1 l) * (IntV.ofInt 1 : I32) from rfl]
      exact IntV.mul_nat (hok l) hone' (hlt1 l)
    refine ⟨rfl, ?_, ?_, ?_, ?_, ?_⟩
    · intro ii l hrow
      exact Tile2.ptr_lane_on (d := .f32) d.cb hCBP (rows := offs_m)
        (cols := (tl.arange 0 BK + (bc (IntV.ofNat (lo d k) : I32) : Tensor [BK] I32) : Tensor [BK] I32))
        (a0 := (IntV.ofNat d.chunk : I32)) (a1 := (IntV.ofNat 1 : I32))
        (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun l : Fin BK => lo d k + BK * 0 + l)
        (M := d.chunk) (N := lo d k + BK) hom hok' hcsv hone
        (by have : (d.chunk - 1) * d.chunk ≤ 2 ^ 14 * 2 ^ 14 := Nat.mul_le_mul (by omega) hcs14
            simp only [BK] at *; omega) ii l hrow (by simp only [BK]; omega)
    · intro l jj hj
      exact Tile2.ptr_lane_on (d := .bf16) d.x hXP
        (rows := (tl.arange 0 BK + (bc (IntV.ofNat (lo d k) : I32) : Tensor [BK] I32) : Tensor [BK] I32)) (cols := offs_n)
        (a0 := (IntV.ofNat d.xT : I32)) (a1 := (IntV.ofNat 1 : I32))
        (ρ := fun l : Fin BK => lo d k + BK * 0 + l) (κ := fun jj : Fin BN => colOf pn jj)
        (M := lo d k + BK) (N := d.headdim) hok' hon hxTv hone
        (by have h1 : (lo d k + BK) * d.xT ≤ (2 * d.chunk + 64) * d.xT :=
              Nat.mul_le_mul_right _ (by simp only [BK]; omega)
            have e : (lo d k + BK - 1) * d.xT + d.xT = (lo d k + BK) * d.xT := by
              rw [← Nat.succ_mul]; congr 1
            have := hd.x_off
            have h3 : d.headdim ≤ d.nheads * d.headdim := Nat.le_mul_of_pos_left _ hd.nheads_pos
            have := hd.xT_ge
            have := hd.headdim_pos
            omega) l jj (by simp only [BK]; omega) hj
    · intro l
      show Ptr.offset _ _ = _
      rw [hDTP, Buf.ptr_offset, hm l]; congr 1; push_cast; ring
    · intro l
      show Ptr.offset _ _ = _
      rw [hDAP, Buf.ptr_offset, hm l]; congr 1; push_cast; ring
    · intro hV ii jj hri hcj
      obtain ⟨hfin, h1, h2⟩ := hA hV ii jj hri hcj
      exact loop_init (lTok_tile hd hk hri) hfin h1 h2

set_option maxHeartbeats 16000000 in
/-- **The signature `gen__chunk_scan_fwd_kernel_some_128`**: one program is safe on its tile. -/
theorem safe_some_128 {E : Env} {d : Inst} {init : Mem} (hd : d.ok) (hpre : Pre d init) (dev : Dev E)
    (hN : d.hasInit = true) (hb : d.BSD = 128) {i k pm pn h : Nat} (hi : i < gx d * d.nmeta * d.nheads)
    (hkd : kOf d i = k) (hpmd : pmOf d i = pm) (hpnd : pnOf d i = pn) (hhd : hOf d i = h) :
    Safe E (R d) (Wt d k pm pn h) (fun _ m => Qt d init k pm pn h m) init
      ((model d).body ((launch d).ctx i)) := by
  obtain ⟨hk, hh, hpm, hpn, ha⟩ := decode_lt hd hi
  rw [hkd] at hk; rw [hhd] at hh; rw [hpmd] at hpm; rw [hpnd] at hpn
  have S : Std d init E k pm pn h := std_of_pre hd hpre dev hk hpm hpn hh
  have Sf := S
  have pid1 : tl.program_id ((launch d).ctx i) 1 = IntV.ofNat k := by rw [pid1_eq, hkd]
  have pid2 : tl.program_id ((launch d).ctx i) 2 = IntV.ofNat h := by rw [pid2_eq, hhd]
  obtain ⟨-, hvcb, hvx, hvdt, hvdA, hvseq, hvC, hvst, hvD, hvin, hvci, hvco, hvout, hmeta, hcb0, -, -, -, -, -⟩ := Sf
  simp only [model, hN, Bool.false_eq_true, ite_false, ite_true,
    Translated.Claims.SsdChunkScan._chunk_scan_fwd_kernel]
  simp only [hb, Translated.Claims.SsdChunkScan.gen__chunk_scan_fwd_kernel_some_128, ofInt64_I32, ofInt63_I32, ofInt64_I64, ofInt32_I64]
  have hk31 : k < 2 ^ 31 := by have := hd.nmeta_lt; omega
  have hh31 : h < 2 ^ 31 := by have := hd.grid_z; omega
  have hcs := cs_pos hd
  have hcs31 : d.chunk < 2 ^ 31 := by have := hd.cs_le; omega
  have hcs14 := hd.cs_le
  have hnpn := npn_pos hd
  have hhi : lc d k = hostIdx d k := by simp [lc, hN]
  have hlo' : lo d k = hostOff d k := by simp [lo, hN]
  -- `pid_c = pid_bc // 1`
  have hpbc : (IntV.cast (tl.program_id ((launch d).ctx i) 1) : I64).toInt = (k : Int) := by
    rw [pid1]; exact cast_val (IntV.I32.toInt_ofNat hk31)
  have hone64 : (IntV.ofInt 1 : I64).toInt = 1 := by
    rw [ofInt1_I64]; simp
  refine safe_idiv1 (by rw [hpbc]; positivity) (by rw [hone64]; norm_num) (fun r1 h1 => ?_)
  have hpc : r1.item.toInt = (k : Int) := by rw [h1, hpbc, hone64]; simp
  have hone64n : (IntV.ofInt 1 : I64).toInt = ((1 : Nat) : Int) := by
    rw [ofInt1_I64]; exact IntV.toInt_ofNat (by norm_num)
  have hpb : (IntV.cast (tl.program_id ((launch d).ctx i) 1) - r1.item * (IntV.ofInt 1 : I64)).toInt
      = 0 := by
    have h := mul64 hpc hone64n (by omega : k * 1 < 2 ^ 62)
    have := IntV.toInt_sub hpbc h (by simp only [IntV.SFits]; push_cast; constructor <;> omega)
    rw [this]; push_cast; ring
  -- the metadata of the logical chunk
  have hneg1 : (IntV.cast (IntV.ofInt (-1) : I32) : I64).toInt = -1 := toInt_cast_neg1
  have hmk1 : IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) r1.item = true := by
    rw [IntV.lt_eq, hneg1, hpc, decide_eq_true_eq]; omega
  refine safe_load_scalar d.chunk_indices (idx := k) (mk := IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) r1.item)
    (fun _ => Buf.ptr_zero_add_int d.chunk_indices hpc) (fun _ => by have := idx_len hd hN; omega) (hvci hN)
    (fun _ => elem_R (E := chunk_indicesElems d) ⟨k, hk, rfl⟩ (hd.out_chunk_indices_disj hN))
    (fun vci hci1 hci2 => ?_)
  have hci : vci.item = (IntV.ofNat (lc d k) : I32) := by
    have := hmeta.2.1 hN k hk
    rw [hci1 hmk1] at this
    rw [hhi]; exact Option.some.inj this
  refine safe_load_scalar d.chunk_offsets (idx := k) (mk := IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) r1.item)
    (fun _ => Buf.ptr_zero_add_int d.chunk_offsets hpc) (fun _ => by have := offs_len hd hN; omega) (hvco hN)
    (fun _ => elem_R (E := chunk_offsetsElems d) ⟨k, hk, rfl⟩ (hd.out_chunk_offsets_disj hN))
    (fun vco hco1 hco2 => ?_)
  have hco' : vco.item = (IntV.ofNat (lo d k) : I32) := by
    have := hmeta.2.2 hN k hk
    rw [hco1 hmk1] at this
    rw [hlo']; exact Option.some.inj this
  -- `num_pid_n`, `pid_m`, `pid_n`
  have hP31 := P_small hd
  have hnum : (IntV.ofNat d.headdim + (IntV.ofNat (BN - 1) : I32)).toInt = ((d.headdim + (BN - 1) : Nat) : Int) :=
    IntV.add_nat (IntV.I32.toInt_ofNat (by omega)) (IntV.I32.toInt_ofNat (by norm_num [BN]))
      (by simp only [BN]; omega)
  have hbn : (IntV.ofNat BN : I32).toInt = (BN : Int) := IntV.I32.toInt_ofNat (by norm_num [BN])
  refine safe_idiv1 (by rw [hnum]; positivity) (by rw [hbn]; norm_num [BN]) (fun r2 h2 => ?_)
  have hnp : r2.item.toInt = (npn d : Int) := by
    rw [h2, hnum, hbn]; unfold npn; simp only [BN]; omega
  have hp0 : (tl.program_id ((launch d).ctx i) 0).toInt = ((i % gx d : Nat) : Int) := by
    rw [pid0_eq]; exact IntV.I32.toInt_ofNat (by have := hd.grid_lt; have := Nat.mod_le i (gx d); omega)
  refine safe_idiv1 (by rw [hp0]; positivity) (by rw [hnp]; exact_mod_cast hnpn) (fun r3 h3 => ?_)
  have hpmv : r3.item.toInt = (pm : Int) := by
    rw [h3, hp0, hnp, ← hpmd]; unfold pmOf; exact (Int.natCast_ediv _ _).symm
  refine safe_irem1 (by rw [hp0]; positivity) (by rw [hnp]; exact_mod_cast hnpn) (fun r4 h4 => ?_)
  have hpnv : r4.item.toInt = (pn : Int) := by
    rw [h4, hp0, hnp, ← hpnd]; unfold pnOf; exact (Int.natCast_emod _ _).symm
  -- the group of the head, twice
  have hph : (tl.program_id ((launch d).ctx i) 2).toInt = (h : Int) := by
    rw [pid2]; exact IntV.I32.toInt_ofNat hh31
  have hrat : ratio d < 2 ^ 31 := by
    have := hd.grid_z; unfold ratio; have := Nat.div_le_self d.nheads d.ngroups; omega
  have hratv : (IntV.ofNat (ratio d) : I32).toInt = (ratio d : Int) := IntV.I32.toInt_ofNat hrat
  have hratp := ratio_pos hd
  refine safe_idiv1 (by rw [hph]; positivity) (by rw [hratv]; exact_mod_cast hratp) (fun r5 h5 => ?_)
  have hg5 : r5.item.toInt = (grp d h : Int) := by
    rw [h5, hph, hratv]; exact (Int.natCast_ediv _ _).symm
  refine safe_idiv1 (by rw [hph]; positivity) (by rw [hratv]; exact_mod_cast hratp) (fun r6 h6 => ?_)
  have hg6 : r6.item.toInt = (grp d h : Int) := by
    rw [h6, hph, hratv]; exact (Int.natCast_ediv _ _).symm
  -- name the scalars
  generalize (IntV.cast (tl.program_id ((launch d).ctx i) 1) - r1.item * (IntV.ofInt 1 : I64)) = pb at hpb ⊢
  generalize r1.item = pc at hpc ⊢
  generalize vci.item = ci at hci ⊢
  generalize vco.item = co at hco' ⊢
  generalize r3.item = pmv at hpmv ⊢
  generalize r4.item = pnv at hpnv ⊢
  generalize r5.item = gcb at hg5 ⊢
  generalize r6.item = gC at hg6 ⊢
  generalize tl.program_id ((launch d).ctx i) 2 = phv at hph ⊢
  -- sizes
  have hlend := lend_le hd hk
  have hlc31 := meta_lt hd hk
  have hlcs := lc_start_lt hd hk
  have hT31 : d.seqlen < 2 ^ 31 := by have := hd.T_ctx; omega
  have hcit : ci.toInt = (lc d k : Int) := by rw [hci]; exact IntV.I32.toInt_ofNat hlc31.1
  have hcsv : (IntV.ofNat d.chunk : I32).toInt = (d.chunk : Int) := IntV.I32.toInt_ofNat hcs31
  have hTv : (IntV.ofNat d.seqlen : I32).toInt = (d.seqlen : Int) := IntV.I32.toInt_ofNat hT31
  have hcics : (ci * (IntV.ofNat d.chunk : I32)).toInt = ((lc d k * d.chunk : Nat) : Int) :=
    IntV.mul_nat hcit hcsv (show lc d k * d.chunk < 2 ^ (32 - 1) by omega)
  have hlimv : ((tl.iminimum (Tensor.scalar (IntV.ofNat d.chunk : I32))
      (Tensor.scalar ((IntV.ofNat d.seqlen : I32) - ci * (IntV.ofNat d.chunk : I32)))).item).toInt =
      (lm d k : Int) := by
    have h2 : ((IntV.ofNat d.seqlen : I32) - ci * (IntV.ofNat d.chunk : I32)).toInt =
        ((d.seqlen - lc d k * d.chunk : Nat) : Int) :=
      IntV.sub_nat (x := d.seqlen) hTv hcics (by omega) (by omega)
    have e : ∀ a b : I32, (tl.iminimum (Tensor.scalar a) (Tensor.scalar b)).item = IntV.min a b :=
      fun _ _ => rfl
    rw [e, IntV.toInt_min, hcsv, h2]
    unfold lm; push_cast; rfl
  -- the pointers
  have hnc1 := nc_pos hd
  have hT1 := T_pos hd
  have hnc : lc d k < d.nc := lc_lt hd hk
  have hlcs' : lc d k * d.chunk ≤ d.seqlen := hlcs.le
  have hcT31 : d.cT < 2 ^ 31 := by
    have : d.cT ≤ d.seqlen * d.cT := Nat.le_mul_of_pos_left _ hT1
    have := hd.c_arg; omega
  have hgN : grp d h * d.dstate < 2 ^ 31 := by
    have h1 : (grp d h) * d.dstate ≤ d.ngroups * d.dstate := Nat.mul_le_mul_right _ (grp_lt hd hh).le
    have := hd.cT_ge; omega
  have hN31 : d.dstate < 2 ^ 31 := by have := hd.N_le; have := hd.bsd_le; omega
  have hHnc : d.nheads * (d.nc * d.chunk) < 2 ^ 31 := hd.dt_i32
  have hnccs : d.nc * d.chunk < 2 ^ 31 := by
    have : d.nc * d.chunk ≤ d.nheads * (d.nc * d.chunk) := Nat.le_mul_of_pos_left _ hd.nheads_pos
    omega
  have hh_nc : h * (d.nc * d.chunk) < 2 ^ 31 := by
    have : h * (d.nc * d.chunk) ≤ d.nheads * (d.nc * d.chunk) := Nat.mul_le_mul_right _ hh.le
    omega
  have hlc_cs : lc d k * d.chunk < 2 ^ 31 := by omega
  have hCP : d.C.ptr 0 + (pb * (IntV.ofNat (d.seqlen * d.cT) : I32).cast +
      IntV.cast (ci * (IntV.ofNat d.chunk : I32) * (IntV.ofNat d.cT : I32)) +
      IntV.cast (gC * (IntV.ofNat d.dstate : I32))) =
      d.C.ptr ((lc d k * d.chunk * d.cT + grp d h * d.dstate : Nat) : Int) :=
    ptr_b' d.C hpb hcit hg6 hd.c_arg hcs31 hcT31 hN31 hgN hlc_cs
      (by have : lc d k * d.chunk * d.cT ≤ d.seqlen * d.cT := Nat.mul_le_mul_right _ hlcs'
          have := hd.c_arg; omega)
  have hHPN : d.nheads * PN d < 2 ^ 31 := by
    have : d.nheads * PN d ≤ d.nc * (d.nheads * PN d) := Nat.le_mul_of_pos_left _ hnc1
    have := (st_i32_PN hd); omega
  have hPN31 : PN d < 2 ^ 31 := by
    have : PN d ≤ d.nheads * PN d := Nat.le_mul_of_pos_left _ hd.nheads_pos
    omega
  have hhPN : h * PN d < 2 ^ 31 := by
    have h1 : h * PN d ≤ d.nheads * PN d := Nat.mul_le_mul_right _ hh.le
    omega
  have hkHPN : lc d k * (d.nheads * PN d) < 2 ^ 31 := by
    have h1 : lc d k * (d.nheads * PN d) ≤ d.nc * (d.nheads * PN d) := Nat.mul_le_mul_right _ hnc.le
    have := (st_i32_PN hd); omega
  have hSP : d.states.ptr 0 + pb * (IntV.ofNat (d.nc * (d.nheads * PN d)) : I32).cast +
      ci * (IntV.ofNat (d.nheads * PN d) : I32) + phv * (IntV.ofNat (PN d) : I32) =
      d.states.ptr ((lc d k * (d.nheads * PN d) + h * PN d : Nat) : Int) :=
    ptr_s' d.states hpb hcit hph (by have := (st_i32_PN hd); omega) hHPN hPN31 hhPN hkHPN
  have hcbA : d.nc * (d.ngroups * (d.chunk * d.chunk)) < 2 ^ 31 := hd.cb_i32
  have hGcs : d.ngroups * (d.chunk * d.chunk) < 2 ^ 31 := by
    have : d.ngroups * (d.chunk * d.chunk) ≤ d.nc * (d.ngroups * (d.chunk * d.chunk)) := Nat.le_mul_of_pos_left _ hnc1
    omega
  have hcs2 : d.chunk * d.chunk < 2 ^ 31 := by
    have : d.chunk * d.chunk ≤ d.ngroups * (d.chunk * d.chunk) := Nat.le_mul_of_pos_left _ hd.groups_pos
    omega
  have hgc : grp d h * (d.chunk * d.chunk) < 2 ^ 31 := by
    have : grp d h * (d.chunk * d.chunk) ≤ d.ngroups * (d.chunk * d.chunk) :=
      Nat.mul_le_mul_right _ (grp_lt hd hh).le
    omega
  have hkc : lc d k * (d.ngroups * (d.chunk * d.chunk)) < 2 ^ 31 := by
    have : lc d k * (d.ngroups * (d.chunk * d.chunk)) ≤ d.nc * (d.ngroups * (d.chunk * d.chunk)) :=
      Nat.mul_le_mul_right _ hnc.le
    omega
  have hCBP : d.cb.ptr 0 + (pb * (IntV.ofNat (d.nc * (d.ngroups * (d.chunk * d.chunk))) : I32).cast +
      IntV.cast (ci * (IntV.ofNat (d.ngroups * (d.chunk * d.chunk)) : I32)) +
      IntV.cast (gcb * (IntV.ofNat (d.chunk * d.chunk) : I32))) =
      d.cb.ptr (cbIdx d (lc d k) (grp d h) 0 0 : Int) := by
    rw [ptr_a' d.cb hpb hcit hg5 hcbA hGcs hcs2 hgc hkc]
    congr 1; unfold cbIdx; push_cast; ring
  have hxT31 : d.seqlen * d.xT < 2 ^ 31 := hd.x_arg
  have hxT : d.xT < 2 ^ 31 := by
    have : d.xT ≤ d.seqlen * d.xT := Nat.le_mul_of_pos_left _ hT1
    omega
  have hhP : h * d.headdim < 2 ^ 31 := by
    have := hd.xT_ge; have : h * d.headdim ≤ d.nheads * d.headdim := Nat.mul_le_mul_right _ hh.le
    have := hd.x_off
    have : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
    omega
  have hXP : d.x.ptr 0 + (pb * (IntV.ofNat (d.seqlen * d.xT) : I32).cast +
      IntV.cast (ci * (IntV.ofNat d.chunk : I32) * (IntV.ofNat d.xT : I32)) +
      IntV.cast (phv * (IntV.ofNat d.headdim : I32))) =
      d.x.ptr (xIdx d (lc d k * d.chunk) h 0 : Int) := by
    rw [ptr_b' d.x hpb hcit hph hxT31 hcs31 hxT (P_lt31 hd) hhP hlc_cs
      (by have : lc d k * d.chunk * d.xT ≤ d.seqlen * d.xT := Nat.mul_le_mul_right _ hlcs'; omega)]
    congr 1
  have hDTP : d.dt.ptr 0 + (pb * (IntV.ofNat (d.nheads * (d.nc * d.chunk)) : I32).cast +
      IntV.cast (ci * (IntV.ofNat d.chunk : I32)) +
      IntV.cast (phv * (IntV.ofNat (d.nc * d.chunk) : I32))) =
      d.dt.ptr (dtIdx d h (lc d k) 0 : Int) := by
    rw [ptr_a' d.dt hpb hcit hph hHnc hcs31 hnccs hh_nc hlc_cs]
    congr 1; unfold dtIdx; push_cast; ring
  have hDAP : d.dA.ptr 0 + (pb * (IntV.ofNat (d.nheads * (d.nc * d.chunk)) : I32).cast +
      IntV.cast (ci * (IntV.ofNat d.chunk : I32)) +
      IntV.cast (phv * (IntV.ofNat (d.nc * d.chunk) : I32))) =
      d.dA.ptr (dtIdx d h (lc d k) 0 : Int) := by
    rw [ptr_a' d.dA hpb hcit hph hHnc hcs31 hnccs hh_nc hlc_cs]
    congr 1; unfold dtIdx; push_cast; ring
  have hout31 : d.seqlen * (d.nheads * d.headdim) < 2 ^ 31 := hd.out_arg
  have hHP : d.nheads * d.headdim < 2 ^ 31 := by
    have : d.nheads * d.headdim ≤ d.seqlen * (d.nheads * d.headdim) := Nat.le_mul_of_pos_left _ hT1
    omega
  have hhP' : h * d.headdim < 2 ^ 31 := hhP
  have hOP : d.out.ptr 0 + (pb * (IntV.ofNat (d.seqlen * (d.nheads * d.headdim)) : I32).cast +
      IntV.cast (ci * (IntV.ofNat d.chunk : I32) * (IntV.ofNat (d.nheads * d.headdim) : I32)) +
      IntV.cast (phv * (IntV.ofNat d.headdim : I32))) =
      d.out.ptr ((lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim : Nat) : Int) :=
    ptr_b' d.out hpb hcit hph hout31 hcs31 hHP (P_lt31 hd) hhP' hlc_cs
      (by have : lc d k * d.chunk * (d.nheads * d.headdim) ≤ d.seqlen * (d.nheads * d.headdim) := Nat.mul_le_mul_right _ hlcs'
          omega)
  -- `seq_idx_prev`
  have hsip : d.seq_idx.ptr 0 + (pb * (IntV.ofNat d.seqlen : I32).cast +
      IntV.cast (ci * (IntV.ofNat d.chunk : I32) * (IntV.ofInt 1 : I32))) =
      d.seq_idx.ptr ((lc d k * d.chunk * 1 : Nat) : Int) := by
    rw [ofInt1_I32]
    exact ptr_c' d.seq_idx hpb hcit hT31 hcs31 (by norm_num) hlc_cs (by omega)
  have hneg : (-(IntV.ofInt 1 : I32)).toInt = -1 := by decide
  have hone32 : (IntV.ofInt 1 : I32).toInt = 1 := IntV.toInt_ofInt_one (by norm_num)
  have hle1 : IntV.le (IntV.ofInt 1 : I32) ci = decide (1 ≤ lc d k) := by
    rw [IntV.le_eq, hone32, hcit]; simp
  refine safe_load_scalar d.seq_idx (idx := lc d k * d.chunk - 1) (mk := IntV.le (IntV.ofInt 1 : I32) ci)
    ?_ ?_ hvseq
    (fun _ => elem_R (E := seq_idxElems d) ⟨lc d k * d.chunk - 1, by omega, rfl⟩ hd.out_seq_idx_disj)
    (fun vsp hsp1 hsp2 => ?_)
  · intro hmk
    rw [hle1] at hmk
    have hk1 : 1 ≤ lc d k * d.chunk := Nat.mul_pos (of_decide_eq_true hmk) hcs
    show (_ : Ptr .i32).offset _ = _
    rw [hsip, Buf.ptr_offset, hneg]
    congr 1
    push_cast [Nat.cast_sub hk1]; ring
  · intro hmk
    have := (seq_len hd)
    omega
  have hprev : vsp.item = (IntV.ofNat (prevReq d (lc d k)) : I32) := by
    by_cases hle : IntV.le (IntV.ofInt 1 : I32) ci = true
    · have h1 := hsp1 hle
      rw [hle1] at hle
      have hk1 : 1 ≤ lc d k := of_decide_eq_true hle
      have hk2 : 1 ≤ lc d k * d.chunk := Nat.mul_pos hk1 hcs
      have := hmeta.1 (lc d k * d.chunk - 1) (by omega)
      rw [h1] at this
      rw [Option.some.inj this]
      unfold prevReq; rw [ite_eq_left hk1]
    · have h2 := hsp2 (by simpa using hle)
      have hk0 : lc d k = 0 := by
        rw [hle1] at hle; simp at hle; omega
      rw [h2]; unfold prevReq; rw [hk0]; rfl
  generalize vsp.item = sp at hprev ⊢
  generalize (tl.iminimum (Tensor.scalar (IntV.ofNat d.chunk : I32))
    (Tensor.scalar ((IntV.ofNat d.seqlen : I32) - ci * (IntV.ofNat d.chunk : I32)))).item = lim at hlimv ⊢
  -- the first runtime `if`
  have hlo31 : lo d k < 2 ^ 31 := hlc31.2
  have hpmB : BM * pm < d.chunk := by unfold nmt at hpm; simp only [BM] at *; omega
  have hlolt := lo_lt hd hk
  have hmc : (pmv * (IntV.ofNat BM : I32) + co).toInt = ((pm * BM + lo d k : Nat) : Int) := by
    have h1 : (pmv * (IntV.ofNat BM : I32)).toInt = ((pm * BM : Nat) : Int) :=
      IntV.mul_nat hpmv (IntV.I32.toInt_ofNat (by norm_num [BM]))
        (show pm * BM < 2 ^ (32 - 1) by simp only [BM] at *; omega)
    have hcov : co.toInt = (lo d k : Int) := by rw [hco']; exact IntV.I32.toInt_ofNat hlo31
    exact IntV.add_nat h1 hcov (show pm * BM + lo d k < 2 ^ (32 - 1) by simp only [BM] at *; omega)
  have hcond1 : IntV.lt (pmv * (IntV.ofNat BM : I32) + co) lim = decide (pm * BM + lo d k < lm d k) := by
    rw [IntV.lt_eq, hmc, hlimv]; simp only [decide_eq_decide]; push_cast; try simp only [BM]; omega
  have hom : ∀ ii : Fin BM, ((bc (pmv * (IntV.ofNat BM : I32) + co) + tl.arange 0 BM : Tensor [BM] I32).get1 ii).toInt
      = (rowOf d k pm ii : Int) := fun ii => by
    have := IntV.I32.toInt_sadd_arange (n := BM) hmc (by simp only [BM] at *; omega) ii
    refine this.trans ?_; unfold rowOf; push_cast; ring
  have hd2 := fun (ii : Nat) (hri : RowOk d k pm ii) => (show rowOf d k pm ii < lm d k by
    unfold RowOk at hri; have : lend d k ≤ lm d k := by unfold lend; split_ifs <;> simp
    omega)
  -- the first runtime `if`: a block that leaves the state buffer's pointer, then the rest of the body
  try dsimp only
  refine Safe.bind_ro (Safe.mono (Q := (fun (a : Ptr .f32 × I32 × I32) (m : Mem) => m = init ∧ ∃ (u : Bool) (r : Nat),
      (u = true → d.hasInit = true ∧ r < d.nreq) ∧
      a.1 = (stBuf d u).ptr (stBase d u (lc d k) r h : Nat) ∧
      (∀ ii, RowOk d k pm ii → (d.hasInit && fromInit d (tokOf d k pm ii)) = u) ∧
      (u = true → ∀ ii, RowOk d k pm ii → reqOf d (tokOf d k pm ii) = r) ∧
      a.2.1 = IntV.ofNat d.dstate ∧ a.2.2 = IntV.ofNat 1)) ?_ (fun a m hq => ?_) (subset_refl _))
  · by_cases hc1 : IntV.lt (pmv * (IntV.ofNat BM : I32) + co) lim = true
    · rw [ite_eq_left hc1]
      try simp only [Prog.pure_eq, Prog.bind_eq, Prog.bind_assoc, Prog.ret_bind]
      rw [hcond1] at hc1
      have hlt1 : pm * BM + lo d k < lm d k := of_decide_eq_true hc1
      have hlmT : lm d k ≤ d.seqlen - lc d k * d.chunk := by unfold lm; exact min_le_right _ _
      have hT0 : lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1 < d.seqlen := by omega
      have hmc1 : ((pmv * (IntV.ofNat BM : I32) + co) * (IntV.ofInt 1 : I32)).toInt =
          (((pm * BM + lo d k) * 1 : Nat) : Int) := by
        rw [ofInt1_I32]
        exact IntV.mul_nat hmc (IntV.I32.toInt_ofNat (by norm_num))
          (show (pm * BM + lo d k) * 1 < 2 ^ (32 - 1) by simp only [BM] at *; omega)
      have hseqm : d.seq_idx.ptr 0 + (pb * (IntV.ofNat d.seqlen : I32).cast +
          IntV.cast (ci * (IntV.ofNat d.chunk : I32) * (IntV.ofInt 1 : I32))) +
          (pmv * (IntV.ofNat BM : I32) + co) * (IntV.ofInt 1 : I32) =
          d.seq_idx.ptr ((lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1 : Nat) : Int) := by
        show (_ : Ptr .i32).offset _ = _
        rw [hsip, Buf.ptr_offset, hmc1]
        congr 1
      have hidx : lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1 < d.seq_idx.len :=
        lt_of_lt_of_le hT0 (seq_len hd)
      obtain ⟨vm, hvm⟩ := d.seq_idx.read_some hvseq hidx
      refine safe_load1 (v0 := vm) ?_ ?_ ?_
      · rw [hseqm]; exact hvm
      · rw [hseqm]; exact ((d.seq_idx.span_sub_elems (S := seq_idxElems d)
          (j := lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1) ⟨_, by omega, rfl⟩).trans
          (elems_R (b := d.seq_idx) (S := seq_idxElems d) (E := seq_idxElems d) (subset_refl _) hd.out_seq_idx_disj))
      have hvmv : vm = (IntV.ofNat (reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1)) : I32) := by
        have := hmeta.1 _ hT0
        rw [hvm] at this
        exact Option.some.inj this
      have hcov : co.toInt = (lo d k : Int) := by rw [hco']; exact IntV.I32.toInt_ofNat hlo31
      have hreq31 := reqOf_lt hd (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1)
      have hcoeq : IntV.eq co (IntV.ofInt 0 : I32) = decide (lo d k = 0) := by
        rw [IntV.eq_eq, hcov, IntV.toInt_ofInt_zero]; simp
      have hltc : IntV.lt (IntV.ofInt 0 : I32) co = decide (0 < lo d k) := by
        rw [IntV.lt_eq, hcov, IntV.toInt_ofInt_zero]; simp
      have hspv : IntV.eq sp vm = decide (prevReq d (lc d k) =
          reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1)) := by
        rw [IntV.eq_eq, hprev, hvmv, IntV.I32.toInt_ofNat (prevReq_lt hd _),
          IntV.I32.toInt_ofNat hreq31]; simp
      have hrw : ∀ ii, RowOk d k pm ii →
          lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1 = lc d k * d.chunk + rowOf d k pm 0 := by
        intro ii hri; unfold rowOf; ring
      have hreqs : ∀ ii, RowOk d k pm ii →
          reqOf d (tokOf d k pm ii) = reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1) := by
        intro ii hri
        have hrow : lo d k ≤ rowOf d k pm ii ∧ rowOf d k pm ii < lend d k :=
          ⟨by unfold rowOf; omega, hri⟩
        have hrow0 : lo d k ≤ rowOf d k pm 0 ∧ rowOf d k pm 0 < lend d k :=
          ⟨by unfold rowOf; omega, by unfold RowOk at hri; unfold rowOf at *; omega⟩
        rw [hrw ii hri]
        exact req_same hd hN hk hrow hrow0
      have hcnd : (IntV.eq co (IntV.ofInt 0 : I32) && !IntV.eq sp vm ||
          IntV.lt (IntV.ofInt 0 : I32) co) = true ↔
          (0 < lo d k ∨ prevReq d (lc d k) ≠
            reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1)) := by
        rw [hcoeq, hspv, hltc]
        by_cases h0 : 0 < lo d k
        · simp [h0]
        · have : lo d k = 0 := by omega
          simp [this]
      have hfi : ∀ ii, RowOk d k pm ii → (fromInit d (tokOf d k pm ii) = true ↔
          (0 < lo d k ∨ prevReq d (lc d k) ≠
            reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1))) := by
        intro ii hri
        have hrow : lo d k ≤ rowOf d k pm ii ∧ rowOf d k pm ii < lend d k :=
          ⟨by unfold rowOf; omega, hri⟩
        have := fromInit_init hd hN hk hrow
        rw [← hreqs ii hri]
        exact this
      by_cases hc2 : (IntV.eq co (IntV.ofInt 0 : I32) && !IntV.eq sp vm ||
          IntV.lt (IntV.ofInt 0 : I32) co) = true
      · rw [ite_eq_left hc2]
        try simp only [Prog.pure_eq, Prog.bind_eq, Prog.bind_assoc, Prog.ret_bind]
        have hrlt : reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1) < d.nreq :=
          (reqOf_spec hd hT0).1
        refine safe_ret ⟨rfl, true, reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1),
          fun _ => ⟨hN, hrlt⟩, ?_, ?_, ?_, rfl, rfl⟩
        · show d.initst.ptr 0 + vm * (IntV.ofNat (d.nheads * PN d) : I32) + phv * (IntV.ofNat (PN d) : I32) = _
          have hvmt : vm.toInt = (reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1) : Int) := by
            rw [hvmv]; exact IntV.I32.toInt_ofNat hreq31
          have hr1 : reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1) * (d.nheads * PN d) < 2 ^ 31 := by
            have h1 : reqOf d (lc d k * d.chunk * 1 + (pm * BM + lo d k) * 1) ≤ d.nreq - 1 := by omega
            have h2 := (init_i32_PN hd hN)
            have := Nat.mul_le_mul_right (d.nheads * PN d) h1
            omega
          exact ptr_i d.initst hvmt hph hHPN hPN31 hr1 hhPN
        · intro ii hri
          have := (hfi ii hri).mpr (hcnd.mp hc2)
          simp [hN, this]
        · intro _ ii hri; exact hreqs ii hri
      · rw [ite_eq_right hc2]
        try simp only [Prog.pure_eq, Prog.bind_eq, Prog.bind_assoc, Prog.ret_bind]
        refine safe_ret ⟨rfl, false, 0, fun h' => absurd h' (by simp), ?_, ?_,
          fun h' => absurd h' (by simp), rfl, rfl⟩
        · simp only [stBuf, stBase, Bool.false_eq_true, ite_false]; exact hSP
        · intro ii hri
          have : ¬ fromInit d (tokOf d k pm ii) = true := fun h' => hc2 (hcnd.mpr ((hfi ii hri).mp h'))
          simp [this]
    · rw [ite_eq_right hc1]
      try simp only [Prog.pure_eq, Prog.bind_eq, Prog.bind_assoc, Prog.ret_bind]
      have hnone : ∀ ii, RowOk d k pm ii → False := by
        intro ii hri
        apply hc1
        rw [hcond1]
        have h1 : lo d k + 64 * pm + ii < lm d k := by
          have := hd2 ii hri; unfold rowOf at this; simpa [BM] using this
        exact decide_eq_true (by simp only [BM]; omega)
      refine safe_ret ⟨rfl, false, 0, fun h' => absurd h' (by simp), ?_,
        fun ii hri => (hnone ii hri).elim, fun h' => absurd h' (by simp), rfl, rfl⟩
      · simp only [stBuf, stBase, Bool.false_eq_true, ite_false]; exact hSP


  obtain ⟨pp, hdimS, dstS⟩ := a
  obtain ⟨hmi, u, r, hui, hS, hu, hr, hhd, hds⟩ := hq
  subst m
  try dsimp only at hS hhd hds ⊢
  have hcs31 : d.chunk < 2 ^ 31 := by have := hd.cs_le; omega
  have hcsv : (IntV.ofNat d.chunk : I32).toInt = (d.chunk : Int) := IntV.I32.toInt_ofNat hcs31
  have hlc31 := meta_lt hd hk
  have hlend := lend_le hd hk
  have hlo := lo_lt hd hk
  -- the columns
  have hP256 := P_small hd
  have hpnB : BN * pn < d.headdim + 64 := by unfold npn at hpn; simp only [BN] at *; omega
  have hbn : (pnv * (IntV.ofNat BN : I32)).toInt = ((pn * BN : Nat) : Int) :=
    IntV.mul_nat hpnv (IntV.I32.toInt_ofNat (by norm_num [BN])) (by simp only [BN] at *; omega)
  have hon : ∀ jj : Fin BN, ((bc (pnv * (IntV.ofNat BN : I32)) + tl.arange 0 BN : Tensor [BN] I32).get1 jj).toInt
      = (colOf pn jj : Int) := fun jj => by
    have := IntV.I32.toInt_sadd_arange (n := BN) hbn (by simp only [BN] at *; omega) jj
    refine this.trans ?_; unfold colOf; push_cast; ring
  -- `dA_cs_m`
  have hrowlt : ∀ l : Fin BM, rowOf d k pm l < 2 ^ 31 := fun l => by
    have := rowOf_lt hd hk hpm l.isLt; have := hd.cs_le; omega
  refine safe_load_vec d.dA (g := fun l : Fin BM => dtIdx d h (lc d k) 0 + rowOf d k pm l)
    (en := fun l : Fin BM => decide (rowOf d k pm l < d.chunk)) ?_ ?_ ?_ hvdA
    (fun l hl => elem_R (E := dAElems d) ⟨h, lc d k, rowOf d k pm l, hh, hnc, by simpa using hl,
      by unfold dAIdx dtIdx; ring⟩ hd.out_dA_disj) (fun dAm hd1 hd2 => ?_)
  · intro l
    rw [Tensor.get1_lt, Tensor.get1_full, IntV.lt_eq, hom l, hcsv]
    simp
  · intro l hl
    exact ptr_vec_lane d.dA hDAP hom hrowlt l
  · intro l hl
    have hl' : rowOf d k pm l < d.chunk := by simpa using hl
    have := dtIdx_lt hd hk hh (u := rowOf d k pm l) hl'
    have e : dtIdx d h (lc d k) 0 + rowOf d k pm l = dtIdx d h (lc d k) (rowOf d k pm l) := by
      unfold dtIdx; ring
    show dtIdx d h (lc d k) 0 + rowOf d k pm l < d.dA.len
    rw [e]; exact lt_of_lt_of_le this (dA_len hd)
  have hdAm : ∀ ii : Fin BM, RowOk d k pm ii → ∃ v : F32,
      init.read .f32 (d.dA.ptr (dtIdx d h (lc d k) (rowOf d k pm ii) : Int)).addr = some v ∧
        dAm.get1 ii = v := by
    intro ii hri
    have hl : rowOf d k pm ii < d.chunk := by unfold RowOk at hri; omega
    have e : dtIdx d h (lc d k) 0 + rowOf d k pm ii = dtIdx d h (lc d k) (rowOf d k pm ii) := by
      unfold dtIdx; ring
    refine ⟨dAm.get1 ii, ?_, rfl⟩
    have := hd1 ii (by simpa using hl)
    rw [← e]; exact this
  -- `c_idx_n`
  have hone64 : (IntV.ofInt 1 : I64).toInt = ((1 : Nat) : Int) := by
    simpa using IntV.toInt_ofInt_one (w := 64) (by norm_num)
  have hk1 : (pc + (IntV.ofInt 1 : I64)).toInt = ((k + 1 : Nat) : Int) :=
    IntV.add_nat hpc hone64 (by have := hd.nmeta_lt; show k + 1 < 2 ^ (64 - 1); omega)
  have hnm : (IntV.cast (IntV.ofNat d.nmeta : I32) : I64).toInt = (d.nmeta : Int) :=
    cast_ofNat (by have := hd.nmeta_lt; omega)
  have hmk : (IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pc &&
      IntV.lt (pc + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)) =
      decide (k + 1 < d.nmeta) := by
    rw [IntV.lt_eq, IntV.lt_eq, toInt_cast_neg1, hpc, hk1, hnm]
    have : (-1 : Int) < (k : Int) := by omega
    simp [this]
    omega
  refine safe_load_scalar d.chunk_indices (idx := k + 1) (mk := IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pc &&
      IntV.lt (pc + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)) ?_ ?_ (hvci hN)
    (fun hmk' => elem_R (E := chunk_indicesElems d) ⟨k + 1, by
      rw [hmk] at hmk'; have := of_decide_eq_true hmk'; omega, rfl⟩ (hd.out_chunk_indices_disj hN))
    (fun v hv1 hv2 => ?_)
  · intro hmk'
    exact Buf.ptr_zero_add_int d.chunk_indices hk1
  · intro hmk'
    rw [hmk] at hmk'
    have := idx_len hd hN
    have := of_decide_eq_true hmk'
    omega
  have hhi : lc d k = hostIdx d k := by simp [lc, hN]
  have hlo' : lo d k = hostOff d k := by simp [lo, hN]
  have hcn : v.item = if k + 1 < d.nmeta then (IntV.ofNat (hostIdx d (k + 1)) : I32)
      else IntV.ofInt (-1) := by
    by_cases hlt : k + 1 < d.nmeta
    · rw [ite_eq_left hlt]
      have hm : (IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pc &&
          IntV.lt (pc + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)) = true := by
        rw [hmk]; simpa using hlt
      have h1 := hv1 hm
      have h2 := hmeta.2.1 hN (k + 1) hlt
      rw [h1] at h2
      exact Option.some.inj h2
    · rw [ite_eq_right hlt]
      have hm : (IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pc &&
          IntV.lt (pc + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)) = false := by
        rw [hmk]; simpa using hlt
      exact hv2 hm
  subst hci hco'
  have hlcv : (IntV.ofNat (lc d k) : I32).toInt = (lc d k : Int) := IntV.I32.toInt_ofNat hlc31.1
  have hlov : (IntV.ofNat (lo d k) : I32).toInt = (lo d k : Int) := IntV.I32.toInt_ofNat hlc31.2
  have hceq : IntV.eq (IntV.ofNat (lc d k) : I32) v.item =
      decide (k + 1 < d.nmeta ∧ hostIdx d (k + 1) = hostIdx d k) := by
    rw [IntV.eq_eq, hcn, hlcv]
    by_cases hlt : k + 1 < d.nmeta
    · have hm := meta_lt hd hlt
      rw [ite_eq_left hlt, IntV.I32.toInt_ofNat (by simpa [lc, hN] using hm.1)]
      simp only [hlt, true_and, decide_eq_decide]; rw [hhi]; omega
    · rw [ite_eq_right hlt, IntV.toInt_ofInt_neg_one (by norm_num)]
      simp only [hlt, false_and, decide_false, decide_eq_false_iff_not]; omega
  have hlt0 : IntV.lt (IntV.ofInt 0 : I32) (IntV.ofNat (lo d k)) = decide (0 < lo d k) := by
    rw [IntV.lt_eq, IntV.toInt_ofInt_zero, hlov]; simp

  try dsimp only
  refine Safe.bind_ro (Safe.mono (Q := (fun (a : I32 × F32) (m : Mem) => m = init ∧ a.1.toInt = (lend d k : Int) ∧
      ((0 < lo d k ∧ ∃ b : F32, init.read .f32
        (d.dA.ptr (dtIdx d h (lc d k) (lo d k - 1) : Int)).addr = some b ∧ a.2 = b) ∨
       (lo d k = 0 ∧ a.2 = zf32)))) ?_ (fun a m hq => ?_) (subset_refl _))
  · try dsimp only
    by_cases hc : (IntV.eq (IntV.ofNat (lc d k) : I32) v.item || IntV.lt (IntV.ofInt 0 : I32)
        (IntV.ofNat (lo d k))) = true
    · rw [ite_eq_left hc]
      refine safe_load_scalar d.chunk_offsets (idx := k + 1) (mk := IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pc &&
        IntV.lt (pc + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)) ?_ ?_ (hvco hN)
        (fun hmk' => elem_R (E := chunk_offsetsElems d) ⟨k + 1, by
          rw [hmk] at hmk'; have := of_decide_eq_true hmk'; omega, rfl⟩ (hd.out_chunk_offsets_disj hN))
        (fun v2 hv1' hv2' => ?_)
      · intro _; exact Buf.ptr_zero_add_int d.chunk_offsets hk1
      · intro hmk'
        rw [hmk] at hmk'
        have := offs_len hd hN
        have := of_decide_eq_true hmk'
        omega
      have hcoffn : v2.item = if k + 1 < d.nmeta then (IntV.ofNat (hostOff d (k + 1)) : I32)
          else IntV.ofNat d.chunk := by
        by_cases hlt : k + 1 < d.nmeta
        · rw [ite_eq_left hlt]
          have hm : (IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pc &&
              IntV.lt (pc + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)) =
              true := by rw [hmk]; simpa using hlt
          have h2 := hmeta.2.2 hN (k + 1) hlt
          rw [hv1' hm] at h2
          exact Option.some.inj h2
        · rw [ite_eq_right hlt]
          have hm : (IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pc &&
              IntV.lt (pc + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)) =
              false := by rw [hmk]; simpa using hlt
          exact hv2' hm
      -- the decay boundary
      have hone32 : (IntV.ofInt 1 : I32).toInt = 1 := IntV.toInt_ofInt_one (by norm_num)
      have hco1 : ((IntV.ofNat (lo d k) : I32) - IntV.ofInt 1).toInt = (lo d k : Int) - 1 :=
        IntV.toInt_sub hlov hone32 (by
          simp only [IntV.SFits]; have := hlc31.2; constructor <;> omega)
      have hmkb : (IntV.lt (IntV.ofInt (-1) : I32) ((IntV.ofNat (lo d k) : I32) - IntV.ofInt 1) &&
          IntV.lt (IntV.ofNat (lo d k) : I32) (IntV.ofNat d.chunk)) = decide (0 < lo d k) := by
        rw [IntV.lt_eq, IntV.lt_eq, IntV.toInt_ofInt_neg_one (by norm_num), hco1, hlov, hcsv]
        have := lo_lt hd hk
        by_cases h0 : 0 < lo d k
        · simp [h0, this]
        · have : lo d k = 0 := by omega
          simp [this]
      have eite : ∀ (c : Bool) (a b : I32),
          (if c = true then (Prog.ret a : Prog I32) else Prog.ret b) = Prog.ret (if c = true then a else b) :=
        fun c a b => by split <;> rfl
      simp only [Prog.pure_eq, Prog.bind_eq, eite, Prog.ret_bind, Prog.bind_assoc]
      refine safe_load_scalar d.dA (idx := dtIdx d h (lc d k) (lo d k - 1))
        (mk := IntV.lt (IntV.ofInt (-1) : I32) ((IntV.ofNat (lo d k) : I32) - IntV.ofInt 1) &&
          IntV.lt (IntV.ofNat (lo d k) : I32) (IntV.ofNat d.chunk)) ?_ ?_ hvdA
        (fun hm => elem_R (E := dAElems d) ⟨h, lc d k, lo d k - 1, hh, hnc, by
          have := lo_lt hd hk; omega, rfl⟩ hd.out_dA_disj) (fun vb hb1 hb2 => ?_)
      · intro hm
        rw [hmkb] at hm
        have h0 : 0 < lo d k := of_decide_eq_true hm
        show Ptr.offset (_ : Ptr .f32) _ = _
        have h1 : (((IntV.ofNat (lo d k) : I32) - IntV.ofInt 1) * (IntV.ofInt 1 : I32)).toInt =
            ((lo d k - 1 : Nat) : Int) := by
          have := IntV.mul_nat (a := ((IntV.ofNat (lo d k) : I32) - IntV.ofInt 1)) (b := (IntV.ofInt 1 : I32))
            (x := lo d k - 1) (y := 1) (by rw [hco1]; push_cast [Nat.cast_sub h0]; ring)
            (by decide) (show (lo d k - 1) * 1 < 2 ^ (32 - 1) by omega)
          rw [this]; simp
        rw [hDAP, Buf.ptr_offset, h1]
        congr 1
      · intro hm
        rw [hmkb] at hm
        have h0 : 0 < lo d k := of_decide_eq_true hm
        have := dtIdx_lt hd hk hh (u := lo d k - 1) (by have := lo_lt hd hk; omega)
        exact lt_of_lt_of_le this (dA_len hd)
      have hbd : ((0 < lo d k ∧ ∃ b : F32, init.read .f32
          (d.dA.ptr (dtIdx d h (lc d k) (lo d k - 1) : Int)).addr = some b ∧ vb.item = b) ∨
          (lo d k = 0 ∧ vb.item = zf32)) := by
        by_cases h0 : 0 < lo d k
        · have hm : (IntV.lt (IntV.ofInt (-1) : I32) ((IntV.ofNat (lo d k) : I32) - IntV.ofInt 1) &&
              IntV.lt (IntV.ofNat (lo d k) : I32) (IntV.ofNat d.chunk)) = true := by
            rw [hmkb]; simpa using h0
          exact Or.inl ⟨h0, vb.item, hb1 hm, rfl⟩
        · have hm : (IntV.lt (IntV.ofInt (-1) : I32) ((IntV.ofNat (lo d k) : I32) - IntV.ofInt 1) &&
              IntV.lt (IntV.ofNat (lo d k) : I32) (IntV.ofNat d.chunk)) = false := by
            rw [hmkb]; simpa using h0
          exact Or.inr ⟨by omega, hb2 hm⟩
      refine safe_ret ⟨rfl, ?_, hbd⟩
      try dsimp only
      have hlt' := lend_eq_init hd hN hk
      have e32 : ∀ a b : I32, (tl.iminimum (Tensor.scalar a) (Tensor.scalar b)).item = IntV.min a b :=
        fun _ _ => rfl
      by_cases hq : (IntV.ofNat (lc d k) : I32).eq v.item = true
      · rw [ite_eq_left hq]
        rw [hceq] at hq
        have hq' := of_decide_eq_true hq
        have hoff : v2.item = IntV.ofNat (hostOff d (k + 1)) := by rw [hcoffn, ite_eq_left hq'.1]
        have hoffv : (IntV.ofNat (hostOff d (k + 1)) : I32).toInt = (hostOff d (k + 1) : Int) :=
          IntV.I32.toInt_ofNat (by have := (meta_lt hd hq'.1).2; simpa [lo, hN] using this)
        rw [e32, IntV.toInt_min, hoff, hoffv, hlimv, hlt'.1 hq']
        push_cast; rfl
      · rw [ite_eq_right hq]
        rw [hceq] at hq
        rw [hlimv, (hlt'.2 (by simpa using hq))]
    · rw [ite_eq_right hc]
      have hc' : ¬ ((k + 1 < d.nmeta ∧ hostIdx d (k + 1) = hostIdx d k) ∨ 0 < lo d k) := by
        intro h'
        apply hc
        rw [Bool.or_eq_true, hceq, hlt0]
        simpa using h'
      push Not at hc'
      have hlend : lend d k = lm d k := by
        unfold lend; rw [ite_eq_right]; intro hh'; exact (hc'.1 hh'.2.1 hh'.2.2) |>.elim
      have hlo0 : lo d k = 0 := by omega
      refine safe_ret ⟨rfl, ?_, Or.inr ⟨hlo0, rfl⟩⟩
      try dsimp only
      rw [hlend]; exact hlimv
  obtain ⟨lim', boundary⟩ := a
  obtain ⟨hmi, hlimF, hbd⟩ := hq
  subst m
  try dsimp only at hlimF hbd ⊢
  refine safe_sub (fun xt hxt => ?_)
  refine safe_math (fun i => dev.expTotal _) (fun ex hex => ?_)
  have hcs31 : d.chunk < 2 ^ 31 := by have := hd.cs_le; omega
  have hpmB : BM * pm < d.chunk := by unfold nmt at hpm; simp only [BM] at *; have := cs_pos hd; omega
  generalize (bc (pmv * (IntV.ofNat BM : I32) + (IntV.ofNat (lo d k) : I32)) + tl.arange 0 BM : Tensor [BM] I32) = offs_m at hom ⊢
  generalize ((bc (pnv * (IntV.ofNat BN : I32)) : Tensor [BN] I32) + tl.arange 0 BN : Tensor [BN] I32) = offs_n at hon ⊢
  have homw : ∀ ii : Fin BM, ((widenI offs_m).get1 ii).toInt = (rowOf d k pm ii : Int) :=
    fun ii => (widenI_toInt offs_m ii).trans (hom ii)
  have hlend := lend_le hd hk
  have hcsp := cs_pos hd
  have hg := grp_lt hd hh
  have hN31 : d.dstate < 2 ^ 31 := by have := hd.N_le; have := hd.bsd_le; omega
  have hcT31 : d.cT < 2 ^ 31 := by
    have := hd.c_off; nlinarith [hd.cT_ge, hd.dstate_pos, hd.groups_pos, Nat.zero_le 128]
  have hcT : (IntV.ofNat d.cT : I32).toInt = (d.cT : Int) := IntV.I32.toInt_ofNat hcT31
  have hone : (IntV.ofNat 1 : I32).toInt = ((1 : Nat) : Int) := IntV.I32.toInt_ofNat (by norm_num)
  have hNv : (IntV.ofNat d.dstate : I32).toInt = (d.dstate : Int) := IntV.I32.toInt_ofNat hN31
  have hkd : ∀ n : Fin 128, ((tl.arange 0 128 : Tensor [128] I32).get1 n).toInt = (n.val : Int) :=
    fun n => IntV.I32.toInt_tl_arange (n := 128) (by have := hd.bsd_le; omega) n
  -- the `[BM, BSD]` tile of `C`
  have hCfit : (lend d k - 1) * d.cT + (d.dstate - 1) * 1 < 2 ^ (32 - 1) := by
    have h1 : (lend d k - 1) * d.cT ≤ (2 * d.chunk + 64) * d.cT :=
      Nat.mul_le_mul_right _ (by omega)
    have := hd.c_off; have := hd.N_le; omega
  have hCp := Tile2.ptr_lane_on (d := .bf16) d.C hCP (rows := offs_m) (cols := tl.arange 0 128)
    (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun n : Fin 128 => n.val) hom hkd hcT hone hCfit
  have hClen : lend d k = 0 ∨ d.dstate = 0 ∨
      lc d k * d.chunk * d.cT + grp d h * d.dstate + (lend d k - 1) * d.cT + (d.dstate - 1) * 1 < d.C.len := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · exact Or.inl h0
    refine Or.inr (Or.inr ?_)
    have e1 : (lc d k * d.chunk + (lend d k - 1)) * d.cT ≤ (d.seqlen - 1) * d.cT :=
      Nat.mul_le_mul_right _ (by omega)
    have e1' : (lc d k * d.chunk + (lend d k - 1)) * d.cT =
        lc d k * d.chunk * d.cT + (lend d k - 1) * d.cT := Nat.add_mul _ _ _
    have e2 : (grp d h + 1) * d.dstate ≤ d.ngroups * d.dstate := grp_mul_le hd hh d.dstate
    have e2' : (grp d h + 1) * d.dstate = grp d h * d.dstate + d.dstate := by rw [Nat.add_mul, Nat.one_mul]
    have := (C_len hd)
    have := hd.dstate_pos
    omega
  -- the `[BSD, BN]` tile of the state
  have hdsv : dstS.toInt = ((1 : Nat) : Int) := by rw [hds]; exact hone
  have hdhv : hdimS.toInt = (d.dstate : Int) := by rw [hhd]; exact hNv
  have hP31 : d.headdim < 2 ^ 31 := P_lt31 hd
  have hPv : (IntV.ofNat d.headdim : I32).toInt = (d.headdim : Int) := IntV.I32.toInt_ofNat hP31
  have hPN31 : d.headdim * d.dstate < 2 ^ 31 := by
    have h1 := (st_i32_PN hd)
    have h2 : d.headdim * d.dstate ≤ d.nc * (d.nheads * PN d) := by
      have h3 : 1 ≤ d.nc * d.nheads := Nat.mul_pos (nc_pos hd) hd.nheads_pos
      calc d.headdim * d.dstate = 1 * (d.headdim * d.dstate) := (Nat.one_mul _).symm
        _ ≤ (d.nc * d.nheads) * (d.headdim * d.dstate) := Nat.mul_le_mul_right _ h3
        _ = d.nc * (d.nheads * PN d) := by unfold PN; ring
    omega
  have hSfit0 : (d.dstate - 1) * 1 < 2 ^ (32 - 1) := by omega
  have hSfit1 : (d.headdim - 1) * d.dstate < 2 ^ (32 - 1) := by
    have : (d.headdim - 1) * d.dstate ≤ d.headdim * d.dstate := Nat.mul_le_mul_right _ (by omega)
    omega
  have hSfit : (d.dstate - 1) * 1 + (d.headdim - 1) * d.dstate < 2 ^ (32 - 1) := by
    have : (d.headdim - 1) * d.dstate + d.dstate ≤ d.headdim * d.dstate := by
      have := hd.headdim_pos
      exact le_of_eq (by rw [← Nat.succ_mul]; congr 1; omega)
    have := hd.dstate_pos
    omega
  have huc : u = false → lc d k < d.nc := fun _ => lc_lt hd hk
  have hSlen : d.dstate = 0 ∨ d.headdim = 0 ∨ stBase d u (lc d k) r h + (d.dstate - 1) * 1 + (d.headdim - 1) * d.dstate <
      (stBuf d u).len := Or.inr (Or.inr (st_len hd hh huc hui))
  refine safe_convert (fun _ => exists_conv_f32_bf16 _ _) (fun z hz => ?_)
  have hz0 : ∀ i j, z.get2 i j = FloatV.ofPat 0 := fun i j =>
    convRel_zf32 (by have := hz (i, j, ()); simp only [tl.full] at this; exact this)
  refine safe_load_tileAt d.C (e := lc d k * d.chunk * d.cT + grp d h * d.dstate) (s0 := d.cT) (s1 := 1)
    (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun n : Fin 128 => n.val) (M := lend d k)
    (N := d.dstate) ?_ ?_ ?_ hvC ?_ fun vC hv1 hv2 => ?_
  · exact hCp
  · exact maskAt_gen homw hkd hlimF hNv
  · exact hClen
  · exact tile_C_R hd hlend.2 hg le_rfl _ _
  refine safe_load_tileAt (stBuf d u) (e := stBase d u (lc d k) r h) (s0 := 1) (s1 := d.dstate)
    (ρ := fun n : Fin 128 => n.val) (κ := fun jj : Fin BN => colOf pn jj) (M := d.dstate)
    (N := d.headdim) ?_ ?_ ?_ (stBuf_valid hvst hvin u (fun h' => (hui h').1)) ?_ fun vS hS1 hS2 => ?_
  · exact Tile2.ptr_lane_sum_swap_of_on (stBuf d u) hS
      (fun i j hi => Tile2.colMul_toInt_on hkd hdsv hSfit0 i j hi)
      (fun i j hj => Tile2.rowMul_toInt_on hon hdhv hSfit1 i j hj) hSfit
  · exact maskAt_gen hkd hon hNv hPv
  · exact hSlen
  · exact tile_st_R hd u (fun h' => (hui h').1) huc (fun h' => (hui h').2) hh _ _
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun b1 hb1 => ?_)
  refine safe_dot (dev.dotTotal _ _ _) (fun rr hrr => ?_)
  refine safe_mul (fun acc hacc => ?_)
  have hA : APost d init k pm pn h acc := by
    intro hV ii jj hri hcj
    have hrow : lo d k ≤ rowOf d k pm ii ∧ rowOf d k pm ii < lend d k := ⟨by unfold rowOf; omega, hri⟩
    obtain ⟨ht, hchk, -, -⟩ := tok_of_row hd hk hrow
    have ht' : tokOf d k pm ii < d.seqlen := ht
    have hchk' : chk d (tokOf d k pm ii) = lc d k := hchk
    have hrow' : rowOf d k pm ii < lend d k := hri
    refine accA_fact (P := E.P) dev.dotAcc hd hV ht' hh hcj (hbs := hb) ?hsc hrr ?_ ?_ (hacc (ii, jj, ()))
    · -- the scale of the state term
      obtain ⟨hT, hchk2, hmod, hlOff⟩ := tok_of_row hd hk hrow
      replace hlOff := hlOff hN
      have hT' : tokOf d k pm ii < d.seqlen := hT
      have hmod' : tokOf d k pm ii % d.chunk = rowOf d k pm ii := hmod
      have hlOff' : lOff d (tokOf d k pm ii) = lo d k := hlOff
      obtain ⟨a, hra, hav⟩ := hdAm ii hri
      refine scale_init (P := E.P) dev.expAcc hd hV hN hT' hh (p := 0) hd.headdim_pos (a := a)
        (b := boundary) (xt := xt.get1 ii) ?_ ?_ ?_ ?_
      · rw [hchk', hmod']; exact hra
      · rw [hlOff', hchk']
        rcases hbd with ⟨h0, b, hrb, hbb⟩ | ⟨h0, hbb⟩
        · exact Or.inl ⟨h0, by rw [hbb]; exact hrb⟩
        · exact Or.inr ⟨h0, hbb⟩
      · have h1 := hxt (ii, ())
        have e1 : dAm.get (ii, ()) = a := hav
        rw [e1] at h1
        exact h1
      · exact hex (ii, ())
    · intro n
      have e : cIdx d (tokOf d k pm ii) (grp d h) n =
          lc d k * d.chunk * d.cT + grp d h * d.dstate + rowOf d k pm ii * d.cT + n * 1 := by
        unfold cIdx tokOf; ring
      refine ⟨fun hn => ?_, fun hn => ?_⟩
      · rw [e]; exact hv1 ii n hrow' hn
      · exact (hv2 ii n (by omega) z rfl).trans (hz0 ii n)
    · intro n
      refine ⟨vS.get2 n jj, ?_, fun hn => ?_, fun hn => ?_⟩
      · exact hb1 (n, jj, ())
      · have e : stSrc d (tokOf d k pm ii) h (colOf pn jj) n =
            (stBuf d u).ptr ((stBase d u (lc d k) r h + n * 1 + colOf pn jj * d.dstate : Nat) : Int) := by
          unfold stSrc
          rw [hu ii hri, hchk']
          cases u
          · simp only [stBase, Bool.false_eq_true, ite_false]; congr 2; ring
          · rw [hr rfl ii hri]; congr 2; ring
        rw [e]; exact hS1 n jj hn hcj
      · exact hS2 n jj (by omega) (bc zf32) rfl

  -- phase B: the loop over the chunk's tokens (line 397)
  have hone' : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := by decide
  have hcsw : (IntV.ofNat d.chunk : I32).toInt = (d.chunk : Int) := hcsv
  have hok : ∀ l : Fin BK, ((tl.arange 0 BK + (bc (IntV.ofNat (lo d k) : I32) : Tensor [BK] I32) : Tensor [BK] I32).get1 l).toInt =
      ((lo d k + l : Nat) : Int) := fun l => by
    have h1 := IntV.I32.toInt_tl_arange (n := BK) (by norm_num [BK]) l
    have h2 := l.isLt
    show ((tl.arange 0 BK).get1 l + (IntV.ofNat (lo d k) : I32)).toInt = _
    rw [show lo d k + (l : Nat) = (l : Nat) + lo d k by ring]
    exact IntV.add_nat h1 hlov (by have := lo_lt hd hk; have := hd.cs_le; simp only [BK] at *; omega)
  refine loop_some S ?C ?hhi ?hst0 (hkont := fun t hB => ?_)
  rotate_right
  have hlend := lend_le hd hk
  have hcsp := cs_pos hd
  have hcs14 := hd.cs_le
  have hlo' := lo_lt hd hk
  have hP256 := P_small hd
  have hw : 32 ≤ 32 := by norm_num
  have hpow : 2 ^ 31 ≤ 2 ^ (32 - 1) := Nat.pow_le_pow_right (by norm_num) (by omega)
  have hpmB : BM * pm < d.chunk := by
    unfold nmt at hpm; simp only [BM] at *; omega
  have hpnB : BN * pn < d.headdim + 64 := by
    unfold npn at hpn; simp only [BN] at *; omega
  have hone : (IntV.ofNat 1 : I32).toInt = ((1 : Nat) : Int) := IntV.I32.toInt_ofNat (by norm_num)
  have hoo := hom
  have hnn := hon
  -- `D[h]`
  have hhD : h < d.D.len := lt_of_lt_of_le hh (D_len hd)
  have hDp : d.D.ptr 0 + phv * (IntV.ofInt 1 : I32) = d.D.ptr (h : Int) := by
    have : (phv * (IntV.ofInt 1 : I32)).toInt = ((h * 1 : Nat) : Int) :=
      IntV.mul_nat hph (by decide) (show h * 1 < 2 ^ (32 - 1) by have := hd.grid_z; omega)
    show (d.D.ptr 0).offset _ = _
    rw [Buf.ptr_offset, this]; congr 1; push_cast; ring
  obtain ⟨D0, hD0⟩ := d.D.read_some hvD hhD
  refine safe_load1 (p := d.D.ptr 0 + phv * (IntV.ofInt 1 : I32)) (v0 := D0)
    (by rw [hDp]; exact hD0)
    (by rw [hDp]; exact ((d.D.span_sub_elems (S := DElems d) (j := h) ⟨h, hh, rfl⟩).trans
      (elems_R (b := d.D) (S := DElems d) (E := DElems d) (subset_refl _) hd.out_D_disj))) ?_
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun Dc hDc => ?_)
  -- the residual `x` tile
  refine safe_convert (fun _ => exists_conv_f32_bf16 _ _) (fun z hz => ?_)
  have hz0 : ∀ i j, z.get2 i j = FloatV.ofPat 0 := fun i j =>
    convRel_zf32 (by have := hz (i, j, ()); simp only [tl.full] at this; exact this)
  have hxTv : (IntV.ofNat d.xT : I32).toInt = (d.xT : Int) := by
    refine IntV.I32.toInt_ofNat ?_
    have := hd.x_off; have : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
    omega
  have hPv : (IntV.ofNat d.headdim : I32).toInt = (d.headdim : Int) := IntV.I32.toInt_ofNat (by omega)
  have hxfit : (lend d k - 1) * d.xT + (d.headdim - 1) * 1 < 2 ^ (32 - 1) := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · rw [h0]; simp only [Nat.zero_sub, Nat.zero_mul]; omega
    have h1 : lend d k * d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.mul_le_mul_right _ (by omega)
    have e : (lend d k - 1) * d.xT + d.xT = lend d k * d.xT := by
      rw [← Nat.succ_mul]; congr 1; omega
    have := hd.x_off; have := hd.xT_ge
    have h3 : d.headdim ≤ d.nheads * d.headdim := Nat.le_mul_of_pos_left _ hd.nheads_pos
    have := hd.headdim_pos
    omega
  have hxlen : lend d k = 0 ∨ d.headdim = 0 ∨
      xIdx d (lc d k * d.chunk) h 0 + (lend d k - 1) * d.xT + (d.headdim - 1) * 1 < d.x.len := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · exact Or.inl h0
    · exact Or.inr (Or.inr (x_tile_len hd hk hh h0))
  refine safe_load_tileAt d.x (e := xIdx d (lc d k * d.chunk) h 0) (s0 := d.xT) (s1 := 1)
    (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
    (M := lend d k) (N := d.headdim) ?_ ?_ ?_ hvx ?_ fun xr0 hx1 hx2 => ?_
  · exact Tile2.ptr_lane_on (d := .bf16) d.x hXP (rows := offs_m) (cols := offs_n)
      (a0 := (IntV.ofNat d.xT : I32)) (a1 := (IntV.ofNat 1 : I32))
      (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
      (M := lend d k) (N := d.headdim) hom hon hxTv hone hxfit
  · exact maskAt_gen (fun ii => (widenI_toInt offs_m ii).trans (hom ii)) hon hlimF hPv
  · exact hxlen
  · exact tile_x_R hd hlend.2 hh le_rfl _ _
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun xr hxr => ?_)
  refine safe_mul (fun xDm hxDm => ?_)
  refine safe_addc (fun accF hma => ?_)
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun out16 ho => ?_)
  refine safe_last ?_
  have hHP31 : d.nheads * d.headdim < 2 ^ 31 := by
    have := hd.out_off
    have : d.nheads * d.headdim ≤ (2 * d.chunk + 64) * (d.nheads * d.headdim) := Nat.le_mul_of_pos_left _ (by omega)
    omega
  have hHPv : (IntV.ofNat (d.nheads * d.headdim) : I32).toInt = ((d.nheads * d.headdim : Nat) : Int) :=
    IntV.I32.toInt_ofNat hHP31
  have hPHP : d.headdim ≤ d.nheads * d.headdim := Nat.le_mul_of_pos_left _ hd.nheads_pos
  have hofit0 : (lend d k - 1) * (d.nheads * d.headdim) + (d.headdim - 1) * 1 < 2 ^ (32 - 1) := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · rw [h0]; simp only [Nat.zero_sub, Nat.zero_mul]; omega
    have h1 : lend d k * (d.nheads * d.headdim) ≤ (2 * d.chunk + 64) * (d.nheads * d.headdim) :=
      Nat.mul_le_mul_right _ (by omega)
    have e : (lend d k - 1) * (d.nheads * d.headdim) + d.nheads * d.headdim = lend d k * (d.nheads * d.headdim) := by
      rw [← Nat.succ_mul]; congr 1; omega
    have := hd.out_off; have := hd.headdim_pos
    omega
  have hofit1 : (lend d k - 1) * (d.nheads * d.headdim) < 2 ^ (32 - 1) := by omega
  have hofit2 : (d.headdim - 1) * 1 < 2 ^ (32 - 1) := by omega
  have houtlen : lend d k = 0 ∨ d.headdim = 0 ∨ lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim +
      (lend d k - 1) * (d.nheads * d.headdim) + (d.headdim - 1) * 1 < d.out.len := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · exact Or.inl h0
    refine Or.inr (Or.inr ?_)
    have e1 : (lc d k * d.chunk + (lend d k - 1)) * (d.nheads * d.headdim) ≤ (d.seqlen - 1) * (d.nheads * d.headdim) := 
      Nat.mul_le_mul_right _ (by omega)
    have e1' : (lc d k * d.chunk + (lend d k - 1)) * (d.nheads * d.headdim) =
        lc d k * d.chunk * (d.nheads * d.headdim) + (lend d k - 1) * (d.nheads * d.headdim) := Nat.add_mul _ _ _
    have e2 : (h + 1) * d.headdim ≤ d.nheads * d.headdim := Nat.mul_le_mul_right _ hh
    have e2' : (h + 1) * d.headdim = h * d.headdim + d.headdim := by rw [Nat.add_mul, Nat.one_mul]
    have e3 : (d.seqlen - 1) * (d.nheads * d.headdim) + d.nheads * d.headdim = d.seqlen * (d.nheads * d.headdim) := by
      rw [← Nat.succ_mul]; congr 1; have := T_pos hd; omega
    have := (out_len hd); have := hd.headdim_pos
    omega
  refine safe_store_tileAt d.out (e := lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim) (s0 := d.nheads * d.headdim)
    (s1 := 1) (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
    (M := lend d k) (N := d.headdim) ?_ ?_ ?_ ?_ ?_ ?_ hvout (subset_refl _) fun m' hread hframe hpres => ?_
  · exact Tile2.ptr_lane_sum_of_on (d := .bf16) d.out hOP
      (x := (IntV.ofNat (d.nheads * d.headdim) : I32) * offs_m.col BN)
      (y := offs_n.row BM * (IntV.ofNat 1 : I32))
      (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun j : Fin BN => colOf pn j)
      (M := lend d k) (N := d.headdim) (s0 := d.nheads * d.headdim) (s1 := 1)
      (fun i j hi => Tile2.mulCol_toInt_on hoo hHPv hofit1 i j hi)
      (fun i j hj => Tile2.rowMul_toInt_on hnn hone hofit2 i j hj) hofit0
  · exact maskAt_gen (fun ii => (widenI_toInt offs_m ii).trans (hom ii)) hnn hlimF hPv
  · exact houtlen
  · exact Tile2.inj_rowMajor (by norm_num) (by omega)
  · intro i i' _ _ h'; exact Fin.ext (by unfold rowOf at h'; omega)
  · intro j j' _ _ h'; exact Fin.ext (by unfold colOf at h'; omega)
  refine safe_ret ?_
  intro ii jj hii hjj hri hcj
  have hrow : lo d k ≤ rowOf d k pm ii ∧ rowOf d k pm ii < lend d k :=
    ⟨by unfold rowOf; omega, hri⟩
  have ht' : tokOf d k pm ii < d.seqlen := (tok_of_row hd hk hrow).1
  have hidx : lc d k * d.chunk * (d.nheads * d.headdim) + h * d.headdim + rowOf d k pm ii * (d.nheads * d.headdim) +
      colOf pn jj * 1 = outIdx d (tokOf d k pm ii) h (colOf pn jj) := by
    unfold outIdx tokOf; ring
  refine ⟨out16.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩, ?_, fun hV => ?_⟩
  · unfold rdB
    rw [← hidx]
    exact hread ⟨ii, hii⟩ ⟨jj, hjj⟩ hri hcj
  · have hx0 : init.read .bf16 (d.x.ptr (xIdx d (tokOf d k pm ii) h (colOf pn jj) : Int)).addr =
        some (xr0.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) := by
      have e : xIdx d (lc d k * d.chunk) h 0 + rowOf d k pm ii * d.xT + colOf pn jj * 1 =
          xIdx d (tokOf d k pm ii) h (colOf pn jj) := by unfold xIdx tokOf; ring
      rw [← e]; exact hx1 ⟨ii, hii⟩ ⟨jj, hjj⟩ hri hcj
    refine final_fact hd hV ht' hh hcj (acc := t.1.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) (D := Dc.item)
      (xr := xr.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) (r := accF.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩)
      (hB hV ⟨ii, hii⟩ ⟨jj, hjj⟩ hri hcj) hD0 (hDc ()) hx0 (hxr (⟨ii, hii⟩, ⟨jj, hjj⟩, ()))
      (m := xDm.get2 ⟨ii, hii⟩ ⟨jj, hjj⟩) (hxDm (⟨ii, hii⟩, ⟨jj, hjj⟩, ()))
      (hma (⟨ii, hii⟩, ⟨jj, hjj⟩, ())) (ho (⟨ii, hii⟩, ⟨jj, hjj⟩, ()))

  case C => exact ⟨by norm_num, hom, hon, hok, widenI_toInt, hcsw, hlimF, hdAm⟩
  case hhi =>
    have h1 : (pmv + IntV.ofInt 1).toInt = ((pm + 1 : Nat) : Int) :=
      IntV.add_nat hpmv (by simpa using IntV.toInt_ofInt_one (w := 32) (by norm_num))
        (by simp only [BM] at *; omega)
    have h2 := IntV.mul_nat h1 (IntV.I32.toInt_ofNat (n := BM) (by norm_num [BM]))
      (show (pm + 1) * BM < 2 ^ (32 - 1) by have := hd.cs_le; simp only [BM] at *; omega)
    have hkm : ((pmv + IntV.ofInt 1) * (IntV.ofNat BM : I32)).toInt = ((BM * (pm + 1) : Nat) : Int) := by
      rw [h2, Nat.mul_comm]
    have e : ∀ a b : I32, (tl.iminimum (Tensor.scalar a) (Tensor.scalar b)).item = IntV.min a b :=
      fun _ _ => rfl
    rw [e, IntV.toInt_min, hkm, hlimF]; push_cast; rfl
  case hst0 =>
    have hxTv : (IntV.ofNat d.xT : I32).toInt = (d.xT : Int) := by
      refine IntV.I32.toInt_ofNat ?_
      have := hd.x_off; have : d.xT ≤ (2 * d.chunk + 64) * d.xT := Nat.le_mul_of_pos_left _ (by omega)
      omega
    have hok' : ∀ l : Fin BK, ((tl.arange 0 BK + (bc (IntV.ofNat (lo d k) : I32) : Tensor [BK] I32) : Tensor [BK] I32).get1 l).toInt =
        ((lo d k + BK * 0 + l : Nat) : Int) := fun l => by simpa using hok l
    have hlt1 : ∀ l : Fin BK, (lo d k + l) * 1 < 2 ^ (32 - 1) := by
      intro l; have := l.isLt; have := lo_lt hd hk; have := hd.cs_le; simp only [BK] at *; omega
    have hm : ∀ l : Fin BK, (((tl.arange 0 BK + (bc (IntV.ofNat (lo d k) : I32) : Tensor [BK] I32) : Tensor [BK] I32) *
        (bc (IntV.ofInt 1 : I32) : Tensor [BK] I32)).get (l, ())).toInt = (((lo d k + l) * 1 : Nat) : Int) := fun l => by
      rw [show ((tl.arange 0 BK + (bc (IntV.ofNat (lo d k) : I32) : Tensor [BK] I32) : Tensor [BK] I32) *
          (bc (IntV.ofInt 1 : I32) : Tensor [BK] I32)).get (l, ()) =
        ((tl.arange 0 BK + (bc (IntV.ofNat (lo d k) : I32) : Tensor [BK] I32) : Tensor [BK] I32).get1 l) * (IntV.ofInt 1 : I32) from rfl]
      exact IntV.mul_nat (hok l) hone' (hlt1 l)
    refine ⟨rfl, ?_, ?_, ?_, ?_, ?_⟩
    · intro ii l hrow
      exact Tile2.ptr_lane_on (d := .f32) d.cb hCBP (rows := offs_m)
        (cols := (tl.arange 0 BK + (bc (IntV.ofNat (lo d k) : I32) : Tensor [BK] I32) : Tensor [BK] I32))
        (a0 := (IntV.ofNat d.chunk : I32)) (a1 := (IntV.ofNat 1 : I32))
        (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun l : Fin BK => lo d k + BK * 0 + l)
        (M := d.chunk) (N := lo d k + BK) hom hok' hcsv hone
        (by have : (d.chunk - 1) * d.chunk ≤ 2 ^ 14 * 2 ^ 14 := Nat.mul_le_mul (by omega) hcs14
            simp only [BK] at *; omega) ii l hrow (by simp only [BK]; omega)
    · intro l jj hj
      exact Tile2.ptr_lane_on (d := .bf16) d.x hXP
        (rows := (tl.arange 0 BK + (bc (IntV.ofNat (lo d k) : I32) : Tensor [BK] I32) : Tensor [BK] I32)) (cols := offs_n)
        (a0 := (IntV.ofNat d.xT : I32)) (a1 := (IntV.ofNat 1 : I32))
        (ρ := fun l : Fin BK => lo d k + BK * 0 + l) (κ := fun jj : Fin BN => colOf pn jj)
        (M := lo d k + BK) (N := d.headdim) hok' hon hxTv hone
        (by have h1 : (lo d k + BK) * d.xT ≤ (2 * d.chunk + 64) * d.xT :=
              Nat.mul_le_mul_right _ (by simp only [BK]; omega)
            have e : (lo d k + BK - 1) * d.xT + d.xT = (lo d k + BK) * d.xT := by
              rw [← Nat.succ_mul]; congr 1
            have := hd.x_off
            have h3 : d.headdim ≤ d.nheads * d.headdim := Nat.le_mul_of_pos_left _ hd.nheads_pos
            have := hd.xT_ge
            have := hd.headdim_pos
            omega) l jj (by simp only [BK]; omega) hj
    · intro l
      show Ptr.offset _ _ = _
      rw [hDTP, Buf.ptr_offset, hm l]; congr 1; push_cast; ring
    · intro l
      show Ptr.offset _ _ = _
      rw [hDAP, Buf.ptr_offset, hm l]; congr 1; push_cast; ring
    · intro hV ii jj hri hcj
      obtain ⟨hfin, h1, h2⟩ := hA hV ii jj hri hcj
      exact loop_init (lTok_tile hd hk hri) hfin h1 h2

end Claims.SsdChunkScan.Pf
