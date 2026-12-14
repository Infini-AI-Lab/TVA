import Proof.Walk
import Proof.Bounds
import Proof.Lane

/-!
# Phase A: the state term (per variant)

The statements are the segments of the generated body copied verbatim from `Claim.lean`
(`gen_chunk_scan_kernel[_noinit]_bsd<B>`, generic in `BS` where the texts differ only in `B`) by
`seg.py`/`gen_phases.py`; the proof is by the kit's rules.

-/

namespace Claims.SsdChunkScan

open TVA
open Translated.Claims.SsdChunkScan

set_option maxHeartbeats 16000000 in
theorem phaseA_noinit {BS : Nat} {E : Env} {d : Inst} {init : Mem} {k pm pn h : Nat}
    (hBS : d.BSD = BS) (S : Std d init E k pm pn h) {α : Type} {Q : α → Mem → Prop} {Wf : Set Int}
    {C_ptr : Ptr .bf16} {offs_m : Tensor [BM] I32} {stride_C_seqlen : I32} {stride_C_dstate : I32} {prev_states_ptr : Ptr .f32} {offs_n : Tensor [BN] I32} {prev_states_hdim : I32} {prev_states_dstate : I32} {chunk_size_limit : I64} {dstate : I32} {hdim : I32} {scale_m : Tensor [BM] F32}
    (e_stride_C_seqlen : stride_C_seqlen = (IntV.ofNat d.cT) := by rfl) (e_stride_C_dstate : stride_C_dstate = (IntV.ofNat 1) := by rfl) (e_dstate : dstate = (IntV.ofNat d.N) := by rfl) (e_hdim : hdim = (IntV.ofNat d.P) := by rfl)
    {u : Bool} {r : Nat}
    (hui : u = true → d.hasInit = true ∧ r < d.nreq)
    (hC : C_ptr = d.C.ptr ((lc d k * d.cs * d.cT + grp d h * d.N : Nat) : Int))
    (hS : prev_states_ptr = (stBuf d u).ptr (stBase d u (lc d k) r h : Nat))
    (hu : ∀ ii, RowOk d k pm ii → (d.hasInit && fromInit d (tokOf d k pm ii)) = u)
    (hr : u = true → ∀ ii, RowOk d k pm ii → reqOf d (tokOf d k pm ii) = r)
    (hhd : prev_states_hdim = IntV.ofNat d.N) (hds : prev_states_dstate = IntV.ofNat 1)
    (hom : ∀ ii : Fin BM, (offs_m.get1 ii).toInt = (rowOf d k pm ii : Int))
    (hon : ∀ jj : Fin BN, (offs_n.get1 jj).toInt = (colOf pn jj : Int))
    (hlim : chunk_size_limit.toInt = (lend d k : Int))
    (hsc : Vals init d → ∀ ii : Fin BM, RowOk d k pm ii →
      ScaleOK init d (tokOf d k pm ii) h (scale_m.get1 ii))
    {kont : Tensor [BM, BN] F32 → Prog α}
    (hkont : ∀ acc₀, APost d init k pm pn h acc₀ → Safe E (R d) Wf Q init (kont acc₀)) :
    Safe E (R d) Wf Q init (do
      let offs_k_dstate : Tensor [BS] I32 := tl.arange 0 BS
      let C_ptrs : Tensor [BM, BS] (Ptr .bf16) := C_ptr + ((Tensor.bcastCols ((Tensor.unsqueeze1 offs_m) * (bc stride_C_seqlen : Tensor [BM, 1] I32)) BS) + (Tensor.bcastRows ((Tensor.unsqueeze0 offs_k_dstate) * (bc stride_C_dstate : Tensor [1, BS] I32)) BM))
      let prev_states_ptrs : Tensor [BS, BN] (Ptr .f32) := prev_states_ptr + ((Tensor.bcastRows ((Tensor.unsqueeze0 offs_n) * (bc prev_states_hdim : Tensor [1, BN] I32)) BS) + (Tensor.bcastCols ((Tensor.unsqueeze1 offs_k_dstate) * (bc prev_states_dstate : Tensor [BS, 1] I32)) BN))
      let _t39 : Tensor [BM, 1] I64 := (Tensor.castInt (Tensor.unsqueeze1 offs_m) : Tensor [BM, 1] I64)
      let _t40 : Tensor [BM, BS] BF16 ← tl.convert .f32 .bf16 (tl.full [BM, BS] (FloatV.litF32 (FloatV.ofPat 0) : F32))
      let C : Tensor [BM, BS] BF16 ← tl.load C_ptrs (some (Tensor.and (Tensor.bcastCols (Tensor.lt _t39 (bc chunk_size_limit : Tensor [BM, 1] I64)) BS) (Tensor.bcastRows (Tensor.lt (Tensor.unsqueeze0 offs_k_dstate) (bc dstate : Tensor [1, BS] I32)) BM))) (some _t40)
      let prev_states : Tensor [BS, BN] F32 ← tl.load prev_states_ptrs (some (Tensor.and (Tensor.bcastCols (Tensor.lt (Tensor.unsqueeze1 offs_k_dstate) (bc dstate : Tensor [BS, 1] I32)) BN) (Tensor.bcastRows (Tensor.lt (Tensor.unsqueeze0 offs_n) (bc hdim : Tensor [1, BN] I32)) BS))) (some (bc (FloatV.litF32 (FloatV.ofPat 0) : F32) : Tensor [BS, BN] F32))
      let prev_states : Tensor [BS, BN] BF16 ← tl.cvt prev_states
      let _t44 : Tensor [BM, BN] F32 ← tl.dot { a := .bf16, b := .bf16, acc := .f32, precision := .tf32, maxImpreciseAcc := 0 } C prev_states (tl.zeros [BM, BN] .f32)
      let acc : Tensor [BM, BN] F32 ← tl.mul _t44 (Tensor.bcastCols (Tensor.unsqueeze1 scale_m) BN)
      kont acc) := by
  subst e_stride_C_seqlen e_stride_C_dstate e_dstate e_hdim
  obtain ⟨hd, hpre, dev, hk, hpm, hpn, hh⟩ := S
  obtain ⟨hvcb, hvx, hvdt, hvdA, hvseq, hvC, hvst, hvD, hvin, hvci, hvco, hvout, hmeta, hcb0⟩ := hpre
  have hpre : Pre d init := ⟨hvcb, hvx, hvdt, hvdA, hvseq, hvC, hvst, hvD, hvin, hvci, hvco, hvout,
    hmeta, hcb0⟩
  subst hBS
  have homw : ∀ ii : Fin BM, ((widenN offs_m).get1 ii).toInt = (rowOf d k pm ii : Int) :=
    fun ii => (widenN_toInt offs_m ii).trans (hom ii)
  have hlend := lend_le hd hk
  have hcsp := cs_pos hd
  have hg := grp_lt hd hh
  have hN31 : d.N < 2 ^ 31 := by have := hd.N_le; have := hd.bsd_le; omega
  have hcT31 : d.cT < 2 ^ 31 := by
    have := hd.c_off; nlinarith [hd.cT_ge, hd.N_pos, hd.G_pos, Nat.zero_le d.BSD]
  have hcT : (IntV.ofNat d.cT : I32).toInt = (d.cT : Int) := IntV.I32.toInt_ofNat hcT31
  have hone : (IntV.ofNat 1 : I32).toInt = ((1 : Nat) : Int) := IntV.I32.toInt_ofNat (by norm_num)
  have hNv : (IntV.ofNat d.N : I32).toInt = (d.N : Int) := IntV.I32.toInt_ofNat hN31
  have hkd : ∀ n : Fin d.BSD, ((tl.arange 0 d.BSD : Tensor [d.BSD] I32).get1 n).toInt = (n.val : Int) :=
    fun n => IntV.I32.toInt_tl_arange (n := d.BSD) (by have := hd.bsd_le; omega) n
  -- the `[BM, BSD]` tile of `C`
  have hCfit : (lend d k - 1) * d.cT + (d.N - 1) * 1 < 2 ^ (32 - 1) := by
    have h1 : (lend d k - 1) * d.cT ≤ (2 * d.cs + 64) * d.cT :=
      Nat.mul_le_mul_right _ (by omega)
    have := hd.c_off; have := hd.N_le; omega
  have hCp := Tile2.ptr_lane_on (d := .bf16) d.C hC (rows := offs_m) (cols := tl.arange 0 d.BSD)
    (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun n : Fin d.BSD => n.val) hom hkd hcT hone hCfit
  have hClen : lend d k = 0 ∨ d.N = 0 ∨
      lc d k * d.cs * d.cT + grp d h * d.N + (lend d k - 1) * d.cT + (d.N - 1) * 1 < d.C.len := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · exact Or.inl h0
    refine Or.inr (Or.inr ?_)
    have e1 : (lc d k * d.cs + (lend d k - 1)) * d.cT ≤ (d.T - 1) * d.cT :=
      Nat.mul_le_mul_right _ (by omega)
    have e1' : (lc d k * d.cs + (lend d k - 1)) * d.cT =
        lc d k * d.cs * d.cT + (lend d k - 1) * d.cT := Nat.add_mul _ _ _
    have e2 : (grp d h + 1) * d.N ≤ d.G * d.N := grp_mul_le hd hh d.N
    have e2' : (grp d h + 1) * d.N = grp d h * d.N + d.N := by rw [Nat.add_mul, Nat.one_mul]
    have := hd.C_len
    have := hd.N_pos
    omega
  -- the `[BSD, BN]` tile of the state
  have hdsv : prev_states_dstate.toInt = ((1 : Nat) : Int) := by rw [hds]; exact hone
  have hdhv : prev_states_hdim.toInt = (d.N : Int) := by rw [hhd]; exact hNv
  have hP31 : d.P < 2 ^ 31 := P_lt31 hd
  have hPv : (IntV.ofNat d.P : I32).toInt = (d.P : Int) := IntV.I32.toInt_ofNat hP31
  have hPN31 : d.P * d.N < 2 ^ 31 := by
    have h1 := hd.st_i32
    have h2 : d.P * d.N ≤ nc d * (d.H * PN d) := by
      have h3 : 1 ≤ nc d * d.H := Nat.mul_pos (nc_pos hd) hd.H_pos
      calc d.P * d.N = 1 * (d.P * d.N) := (Nat.one_mul _).symm
        _ ≤ (nc d * d.H) * (d.P * d.N) := Nat.mul_le_mul_right _ h3
        _ = nc d * (d.H * PN d) := by unfold PN; ring
    omega
  have hSfit0 : (d.N - 1) * 1 < 2 ^ (32 - 1) := by omega
  have hSfit1 : (d.P - 1) * d.N < 2 ^ (32 - 1) := by
    have : (d.P - 1) * d.N ≤ d.P * d.N := Nat.mul_le_mul_right _ (by omega)
    omega
  have hSfit : (d.N - 1) * 1 + (d.P - 1) * d.N < 2 ^ (32 - 1) := by
    have : (d.P - 1) * d.N + d.N ≤ d.P * d.N := by
      have := hd.P_pos
      exact le_of_eq (by rw [← Nat.succ_mul]; congr 1; omega)
    have := hd.N_pos
    omega
  have huc : u = false → lc d k < nc d := fun _ => lc_lt hd hk
  have hSlen : d.N = 0 ∨ d.P = 0 ∨ stBase d u (lc d k) r h + (d.N - 1) * 1 + (d.P - 1) * d.N <
      (stBuf d u).len := Or.inr (Or.inr (st_len hd hh huc hui))
  refine safe_convert (fun _ => exists_conv_f32_bf16 _ _) (fun z hz => ?_)
  have hz0 : ∀ i j, z.get2 i j = FloatV.ofPat 0 := fun i j =>
    convRel_zf32 (by have := hz (i, j, ()); simp only [tl.full] at this; exact this)
  refine safe_load_tileAt d.C (e := lc d k * d.cs * d.cT + grp d h * d.N) (s0 := d.cT) (s1 := 1)
    (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun n : Fin d.BSD => n.val) (M := lend d k)
    (N := d.N) ?_ ?_ ?_ hvC ?_ fun v hv1 hv2 => ?_
  · exact hCp
  · exact maskAt_gen homw hkd hlim hNv
  · exact hClen
  · exact (Buf.tileAt_sub_bytes d.C hClen).trans (bytes_sub_R hd.disj.2.2.2.2.2.1)
  refine safe_load_tileAt (stBuf d u) (e := stBase d u (lc d k) r h) (s0 := 1) (s1 := d.N)
    (ρ := fun n : Fin d.BSD => n.val) (κ := fun jj : Fin BN => colOf pn jj) (M := d.N)
    (N := d.P) ?_ ?_ ?_ (stBuf_valid hpre u) ?_ fun vS hS1 hS2 => ?_
  · exact Tile2.ptr_lane_sum_swap_of_on (stBuf d u) hS
      (fun i j hi => Tile2.colMul_toInt_on hkd hdsv hSfit0 i j hi)
      (fun i j hj => Tile2.rowMul_toInt_on hon hdhv hSfit1 i j hj) hSfit
  · exact maskAt_gen hkd hon hNv hPv
  · exact hSlen
  · exact (Buf.tileAt_sub_bytes _ hSlen).trans (bytes_sub_R (stBuf_disj hd u))
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun b1 hb1 => ?_)
  refine safe_dot (dev.dotTotal _ _ _) (fun rr hrr => ?_)
  refine safe_mul (fun acc hacc => ?_)
  refine hkont acc ?_
  intro hV ii jj hri hcj
  have hrow : lo d k ≤ rowOf d k pm ii ∧ rowOf d k pm ii < lend d k := ⟨by unfold rowOf; omega, hri⟩
  obtain ⟨ht, hchk, -, -⟩ := tok_of_row hd hk hrow
  have ht' : tokOf d k pm ii < d.T := ht
  have hchk' : chk d (tokOf d k pm ii) = lc d k := hchk
  have hrow' : rowOf d k pm ii < lend d k := hri
  refine accA_fact (P := E.P) dev.dotAcc hd hV ht' hh hcj (hsc hV ii hri) hrr ?_ ?_ ?_
  · intro n
    have e : cIdx d (tokOf d k pm ii) (grp d h) n =
        lc d k * d.cs * d.cT + grp d h * d.N + rowOf d k pm ii * d.cT + n * 1 := by
      unfold cIdx tokOf; ring
    refine ⟨fun hn => ?_, fun hn => ?_⟩
    · rw [e]; exact hv1 ii n hrow' hn
    · exact (hv2 ii n (by omega) z rfl).trans (hz0 ii n)
  · intro n
    refine ⟨vS.get2 n jj, ?_, fun hn => ?_, fun hn => ?_⟩
    · exact hb1 (n, jj, ())
    · have e : stSrc d (tokOf d k pm ii) h (colOf pn jj) n =
          (stBuf d u).ptr ((stBase d u (lc d k) r h + n * 1 + colOf pn jj * d.N : Nat) : Int) := by
        unfold stSrc
        rw [hu ii hri, hchk']
        cases u
        · simp only [stBase, Bool.false_eq_true, ite_false]; congr 2; ring
        · rw [hr rfl ii hri]; congr 2; ring
      rw [e]; exact hS1 n jj hn hcj
    · exact hS2 n jj (by omega) (bc zf32) rfl
  · exact hacc (ii, jj, ())

set_option maxHeartbeats 16000000 in
theorem phaseA_init {BS : Nat} {E : Env} {d : Inst} {init : Mem} {k pm pn h : Nat}
    (hBS : d.BSD = BS) (S : Std d init E k pm pn h) {α : Type} {Q : α → Mem → Prop} {Wf : Set Int}
    {C_ptr : Ptr .bf16} {offs_m : Tensor [BM] I32} {stride_C_seqlen : I32} {stride_C_dstate : I32} {prev_states_ptr : Ptr .f32} {offs_n : Tensor [BN] I32} {prev_states_hdim : I32} {prev_states_dstate : I32} {chunk_size_limit : I32} {dstate : I32} {hdim : I32} {scale_m : Tensor [BM] F32}
    (e_stride_C_seqlen : stride_C_seqlen = (IntV.ofNat d.cT) := by rfl) (e_stride_C_dstate : stride_C_dstate = (IntV.ofNat 1) := by rfl) (e_dstate : dstate = (IntV.ofNat d.N) := by rfl) (e_hdim : hdim = (IntV.ofNat d.P) := by rfl)
    {u : Bool} {r : Nat}
    (hui : u = true → d.hasInit = true ∧ r < d.nreq)
    (hC : C_ptr = d.C.ptr ((lc d k * d.cs * d.cT + grp d h * d.N : Nat) : Int))
    (hS : prev_states_ptr = (stBuf d u).ptr (stBase d u (lc d k) r h : Nat))
    (hu : ∀ ii, RowOk d k pm ii → (d.hasInit && fromInit d (tokOf d k pm ii)) = u)
    (hr : u = true → ∀ ii, RowOk d k pm ii → reqOf d (tokOf d k pm ii) = r)
    (hhd : prev_states_hdim = IntV.ofNat d.N) (hds : prev_states_dstate = IntV.ofNat 1)
    (hom : ∀ ii : Fin BM, (offs_m.get1 ii).toInt = (rowOf d k pm ii : Int))
    (hon : ∀ jj : Fin BN, (offs_n.get1 jj).toInt = (colOf pn jj : Int))
    (hlim : chunk_size_limit.toInt = (lend d k : Int))
    (hsc : Vals init d → ∀ ii : Fin BM, RowOk d k pm ii →
      ScaleOK init d (tokOf d k pm ii) h (scale_m.get1 ii))
    {kont : Tensor [BM, BN] F32 → Prog α}
    (hkont : ∀ acc₀, APost d init k pm pn h acc₀ → Safe E (R d) Wf Q init (kont acc₀)) :
    Safe E (R d) Wf Q init (do
      let offs_k_dstate : Tensor [BS] I32 := tl.arange 0 BS
      let C_ptrs : Tensor [BM, BS] (Ptr .bf16) := C_ptr + ((Tensor.bcastCols ((Tensor.unsqueeze1 offs_m) * (bc stride_C_seqlen : Tensor [BM, 1] I32)) BS) + (Tensor.bcastRows ((Tensor.unsqueeze0 offs_k_dstate) * (bc stride_C_dstate : Tensor [1, BS] I32)) BM))
      let prev_states_ptrs : Tensor [BS, BN] (Ptr .f32) := prev_states_ptr + ((Tensor.bcastRows ((Tensor.unsqueeze0 offs_n) * (bc prev_states_hdim : Tensor [1, BN] I32)) BS) + (Tensor.bcastCols ((Tensor.unsqueeze1 offs_k_dstate) * (bc prev_states_dstate : Tensor [BS, 1] I32)) BN))
      let _t42 : Tensor [BM, BS] BF16 ← tl.convert .f32 .bf16 (tl.full [BM, BS] (FloatV.litF32 (FloatV.ofPat 0) : F32))
      let C : Tensor [BM, BS] BF16 ← tl.load C_ptrs (some (Tensor.and (Tensor.bcastCols (Tensor.lt (Tensor.unsqueeze1 offs_m) (bc chunk_size_limit : Tensor [BM, 1] I32)) BS) (Tensor.bcastRows (Tensor.lt (Tensor.unsqueeze0 offs_k_dstate) (bc dstate : Tensor [1, BS] I32)) BM))) (some _t42)
      let prev_states : Tensor [BS, BN] F32 ← tl.load prev_states_ptrs (some (Tensor.and (Tensor.bcastCols (Tensor.lt (Tensor.unsqueeze1 offs_k_dstate) (bc dstate : Tensor [BS, 1] I32)) BN) (Tensor.bcastRows (Tensor.lt (Tensor.unsqueeze0 offs_n) (bc hdim : Tensor [1, BN] I32)) BS))) (some (bc (FloatV.litF32 (FloatV.ofPat 0) : F32) : Tensor [BS, BN] F32))
      let prev_states : Tensor [BS, BN] BF16 ← tl.cvt prev_states
      let _t46 : Tensor [BM, BN] F32 ← tl.dot { a := .bf16, b := .bf16, acc := .f32, precision := .tf32, maxImpreciseAcc := 0 } C prev_states (tl.zeros [BM, BN] .f32)
      let acc : Tensor [BM, BN] F32 ← tl.mul _t46 (Tensor.bcastCols (Tensor.unsqueeze1 scale_m) BN)
      kont acc) := by
  subst e_stride_C_seqlen e_stride_C_dstate e_dstate e_hdim
  obtain ⟨hd, hpre, dev, hk, hpm, hpn, hh⟩ := S
  obtain ⟨hvcb, hvx, hvdt, hvdA, hvseq, hvC, hvst, hvD, hvin, hvci, hvco, hvout, hmeta, hcb0⟩ := hpre
  have hpre : Pre d init := ⟨hvcb, hvx, hvdt, hvdA, hvseq, hvC, hvst, hvD, hvin, hvci, hvco, hvout,
    hmeta, hcb0⟩
  subst hBS
  have homw : ∀ ii : Fin BM, ((widenI offs_m).get1 ii).toInt = (rowOf d k pm ii : Int) :=
    fun ii => (widenI_toInt offs_m ii).trans (hom ii)
  have hlend := lend_le hd hk
  have hcsp := cs_pos hd
  have hg := grp_lt hd hh
  have hN31 : d.N < 2 ^ 31 := by have := hd.N_le; have := hd.bsd_le; omega
  have hcT31 : d.cT < 2 ^ 31 := by
    have := hd.c_off; nlinarith [hd.cT_ge, hd.N_pos, hd.G_pos, Nat.zero_le d.BSD]
  have hcT : (IntV.ofNat d.cT : I32).toInt = (d.cT : Int) := IntV.I32.toInt_ofNat hcT31
  have hone : (IntV.ofNat 1 : I32).toInt = ((1 : Nat) : Int) := IntV.I32.toInt_ofNat (by norm_num)
  have hNv : (IntV.ofNat d.N : I32).toInt = (d.N : Int) := IntV.I32.toInt_ofNat hN31
  have hkd : ∀ n : Fin d.BSD, ((tl.arange 0 d.BSD : Tensor [d.BSD] I32).get1 n).toInt = (n.val : Int) :=
    fun n => IntV.I32.toInt_tl_arange (n := d.BSD) (by have := hd.bsd_le; omega) n
  -- the `[BM, BSD]` tile of `C`
  have hCfit : (lend d k - 1) * d.cT + (d.N - 1) * 1 < 2 ^ (32 - 1) := by
    have h1 : (lend d k - 1) * d.cT ≤ (2 * d.cs + 64) * d.cT :=
      Nat.mul_le_mul_right _ (by omega)
    have := hd.c_off; have := hd.N_le; omega
  have hCp := Tile2.ptr_lane_on (d := .bf16) d.C hC (rows := offs_m) (cols := tl.arange 0 d.BSD)
    (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun n : Fin d.BSD => n.val) hom hkd hcT hone hCfit
  have hClen : lend d k = 0 ∨ d.N = 0 ∨
      lc d k * d.cs * d.cT + grp d h * d.N + (lend d k - 1) * d.cT + (d.N - 1) * 1 < d.C.len := by
    rcases Nat.eq_zero_or_pos (lend d k) with h0 | h0
    · exact Or.inl h0
    refine Or.inr (Or.inr ?_)
    have e1 : (lc d k * d.cs + (lend d k - 1)) * d.cT ≤ (d.T - 1) * d.cT :=
      Nat.mul_le_mul_right _ (by omega)
    have e1' : (lc d k * d.cs + (lend d k - 1)) * d.cT =
        lc d k * d.cs * d.cT + (lend d k - 1) * d.cT := Nat.add_mul _ _ _
    have e2 : (grp d h + 1) * d.N ≤ d.G * d.N := grp_mul_le hd hh d.N
    have e2' : (grp d h + 1) * d.N = grp d h * d.N + d.N := by rw [Nat.add_mul, Nat.one_mul]
    have := hd.C_len
    have := hd.N_pos
    omega
  -- the `[BSD, BN]` tile of the state
  have hdsv : prev_states_dstate.toInt = ((1 : Nat) : Int) := by rw [hds]; exact hone
  have hdhv : prev_states_hdim.toInt = (d.N : Int) := by rw [hhd]; exact hNv
  have hP31 : d.P < 2 ^ 31 := P_lt31 hd
  have hPv : (IntV.ofNat d.P : I32).toInt = (d.P : Int) := IntV.I32.toInt_ofNat hP31
  have hPN31 : d.P * d.N < 2 ^ 31 := by
    have h1 := hd.st_i32
    have h2 : d.P * d.N ≤ nc d * (d.H * PN d) := by
      have h3 : 1 ≤ nc d * d.H := Nat.mul_pos (nc_pos hd) hd.H_pos
      calc d.P * d.N = 1 * (d.P * d.N) := (Nat.one_mul _).symm
        _ ≤ (nc d * d.H) * (d.P * d.N) := Nat.mul_le_mul_right _ h3
        _ = nc d * (d.H * PN d) := by unfold PN; ring
    omega
  have hSfit0 : (d.N - 1) * 1 < 2 ^ (32 - 1) := by omega
  have hSfit1 : (d.P - 1) * d.N < 2 ^ (32 - 1) := by
    have : (d.P - 1) * d.N ≤ d.P * d.N := Nat.mul_le_mul_right _ (by omega)
    omega
  have hSfit : (d.N - 1) * 1 + (d.P - 1) * d.N < 2 ^ (32 - 1) := by
    have : (d.P - 1) * d.N + d.N ≤ d.P * d.N := by
      have := hd.P_pos
      exact le_of_eq (by rw [← Nat.succ_mul]; congr 1; omega)
    have := hd.N_pos
    omega
  have huc : u = false → lc d k < nc d := fun _ => lc_lt hd hk
  have hSlen : d.N = 0 ∨ d.P = 0 ∨ stBase d u (lc d k) r h + (d.N - 1) * 1 + (d.P - 1) * d.N <
      (stBuf d u).len := Or.inr (Or.inr (st_len hd hh huc hui))
  refine safe_convert (fun _ => exists_conv_f32_bf16 _ _) (fun z hz => ?_)
  have hz0 : ∀ i j, z.get2 i j = FloatV.ofPat 0 := fun i j =>
    convRel_zf32 (by have := hz (i, j, ()); simp only [tl.full] at this; exact this)
  refine safe_load_tileAt d.C (e := lc d k * d.cs * d.cT + grp d h * d.N) (s0 := d.cT) (s1 := 1)
    (ρ := fun i : Fin BM => rowOf d k pm i) (κ := fun n : Fin d.BSD => n.val) (M := lend d k)
    (N := d.N) ?_ ?_ ?_ hvC ?_ fun v hv1 hv2 => ?_
  · exact hCp
  · exact maskAt_gen homw hkd hlim hNv
  · exact hClen
  · exact (Buf.tileAt_sub_bytes d.C hClen).trans (bytes_sub_R hd.disj.2.2.2.2.2.1)
  refine safe_load_tileAt (stBuf d u) (e := stBase d u (lc d k) r h) (s0 := 1) (s1 := d.N)
    (ρ := fun n : Fin d.BSD => n.val) (κ := fun jj : Fin BN => colOf pn jj) (M := d.N)
    (N := d.P) ?_ ?_ ?_ (stBuf_valid hpre u) ?_ fun vS hS1 hS2 => ?_
  · exact Tile2.ptr_lane_sum_swap_of_on (stBuf d u) hS
      (fun i j hi => Tile2.colMul_toInt_on hkd hdsv hSfit0 i j hi)
      (fun i j hj => Tile2.rowMul_toInt_on hon hdhv hSfit1 i j hj) hSfit
  · exact maskAt_gen hkd hon hNv hPv
  · exact hSlen
  · exact (Buf.tileAt_sub_bytes _ hSlen).trans (bytes_sub_R (stBuf_disj hd u))
  refine safe_cvt ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ (fun b1 hb1 => ?_)
  refine safe_dot (dev.dotTotal _ _ _) (fun rr hrr => ?_)
  refine safe_mul (fun acc hacc => ?_)
  refine hkont acc ?_
  intro hV ii jj hri hcj
  have hrow : lo d k ≤ rowOf d k pm ii ∧ rowOf d k pm ii < lend d k := ⟨by unfold rowOf; omega, hri⟩
  obtain ⟨ht, hchk, -, -⟩ := tok_of_row hd hk hrow
  have ht' : tokOf d k pm ii < d.T := ht
  have hchk' : chk d (tokOf d k pm ii) = lc d k := hchk
  have hrow' : rowOf d k pm ii < lend d k := hri
  refine accA_fact (P := E.P) dev.dotAcc hd hV ht' hh hcj (hsc hV ii hri) hrr ?_ ?_ ?_
  · intro n
    have e : cIdx d (tokOf d k pm ii) (grp d h) n =
        lc d k * d.cs * d.cT + grp d h * d.N + rowOf d k pm ii * d.cT + n * 1 := by
      unfold cIdx tokOf; ring
    refine ⟨fun hn => ?_, fun hn => ?_⟩
    · rw [e]; exact hv1 ii n hrow' hn
    · exact (hv2 ii n (by omega) z rfl).trans (hz0 ii n)
  · intro n
    refine ⟨vS.get2 n jj, ?_, fun hn => ?_, fun hn => ?_⟩
    · exact hb1 (n, jj, ())
    · have e : stSrc d (tokOf d k pm ii) h (colOf pn jj) n =
          (stBuf d u).ptr ((stBase d u (lc d k) r h + n * 1 + colOf pn jj * d.N : Nat) : Int) := by
        unfold stSrc
        rw [hu ii hri, hchk']
        cases u
        · simp only [stBase, Bool.false_eq_true, ite_false]; congr 2; ring
        · rw [hr rfl ii hri]; congr 2; ring
      rw [e]; exact hS1 n jj hn hcj
    · exact hS2 n jj (by omega) (bc zf32) rfl
  · exact hacc (ii, jj, ())

end Claims.SsdChunkScan
