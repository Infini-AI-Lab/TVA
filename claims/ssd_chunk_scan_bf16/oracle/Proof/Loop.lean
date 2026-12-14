import Proof.PhaseBStep

/-!
# The loop over the chunk's tokens

The loop of line 397 is `tl.forRange` of the generated trip `gen_<sig>_L397` (the text is the same
for the four block sizes `BLOCK_SIZE_DSTATE`, so the `_16` function stands for all of them by
definitional unfolding). Starting from the pointer tiles of the walk (`BInv` at `0`) it leaves
`BPost`.
-/

namespace Claims.SsdChunkScan.Pf

open TVA
open Translated.Claims.SsdChunkScan


set_option maxHeartbeats 16000000 in
/-- **The loop, none**: from `BInv` at `0`, `tl.forRange` over `[0, hi)` in steps of `32` of the generated
trip leaves `BPost`. -/
theorem loop_none {E : Env} {d : Inst} {init : Mem} {k pm pn h : Nat}
    (S : Std d init E k pm pn h) {α : Type} {Q : α → Mem → Prop} {Wf : Set Int}
    {offs_m : Tensor [BM] I32} {offs_n : Tensor [BN] I32} {offs_k : Tensor [BK] I32}
    {dA_cs_m : Tensor [BM] F32} {limit hi : IntV true 64}
    (C : BCtx d init k pm pn h offs_m offs_n offs_k widenN (IntV.cast (IntV.ofNat d.chunk : I32) : IntV true 64) limit dA_cs_m)
    (hhi : hi.toInt = ((min (BM * (pm + 1)) (lend d k) : Nat) : Int))
    {st0 : LoopSt} (hst0 : BInv d init k pm pn h 0 st0 init)
    {kont : LoopSt → Prog α}
    (hkont : ∀ t, BPost d init k pm pn h t.1 → Safe E (R d) Wf Q init (kont t)) :
    Safe E (R d) Wf Q init
      (tl.forRange (IntV.ofInt 0 : IntV true 64) hi (IntV.ofInt 32 : IntV true 64) st0
        (gen__chunk_scan_fwd_kernel_none_16_L397 (IntV.ofNat d.chunk) (IntV.ofNat d.headdim) (IntV.ofNat d.xT) offs_m limit offs_n dA_cs_m offs_k) >>= kont) := by
  have S' := S
  obtain ⟨hd, hvcb, hvx, hvdt, hvdA, hvseq, hvC, hvst, hvD, hvin, hvci, hvco, hvout, hmeta, hcb0, dev, hk, hpm, hpn, hh⟩ := S
  have hcs31 : d.chunk < 2 ^ 31 := by have := hd.cs_le; omega
  have hlend := lend_le hd hk
  have hcsp := cs_pos hd
  have hcs14 := hd.cs_le
  have hlo := lo_lt hd hk
  have hpow : 2 ^ 31 ≤ 2 ^ (64 - 1) := Nat.pow_le_pow_right (by norm_num) (by omega)
  have hlo0 : (IntV.ofInt 0 : IntV true 64).toInt = 0 := IntV.toInt_ofInt_zero
  have e32 : (IntV.ofInt 32 : IntV true 64) = IntV.ofNat BK := by decide
  rw [e32]
  have hst : (IntV.ofNat BK : IntV true 64).toInt = (BK : Int) :=
    IntV.toInt_ofNat (lt_of_lt_of_le (by norm_num [BK]) hpow)
  have hrange : tl.RangeOk (IntV.ofInt 0 : IntV true 64) hi (IntV.ofNat BK) := by
    have hpowI : (2 : Int) ^ 31 ≤ 2 ^ (64 - 1) := by exact_mod_cast hpow
    unfold tl.RangeOk IntV.maxInt
    simp only [ite_true]
    rw [hhi, hst, hlo0]
    refine ⟨by norm_num [BK], ?_, ?_, ?_⟩ <;> (try simp only [BK]) <;> push_cast <;> omega
  have hnt : tl.tripCount (IntV.ofInt 0 : IntV true 64).toInt hi.toInt
      (IntV.ofNat BK : IntV true 64).toInt = (min (BM * (pm + 1)) (lend d k) + 31) / 32 := by
    rw [hlo0, hhi, hst]; unfold tl.tripCount; simp only [BK]; omega

  refine Safe.mono (safe_forRange hrange (fun n st m => BInv d init k pm pn h n st m)
    (fun _ => (∅ : Set Int)) (Wk := Wf) ?_ ?_ ?_ ?_ ?_) (fun _ _ hq => hq) (by simp)
  · intro _ _ _ _; exact Set.disjoint_empty _
  · simp
  · exact hst0
  · intro n hn st m1 hI
    rw [hnt] at hn
    have hkk : (IntV.ofInt ((IntV.ofInt 0 : IntV true 64).toInt + (n : Int) *
        (IntV.ofNat BK : IntV true 64).toInt) : IntV true 64).toInt = ((BK * n : Nat) : Int) := by
      rw [hlo0, hst]
      have e : (0 : Int) + (n : Int) * (BK : Int) = ((BK * n : Nat) : Int) := by push_cast; ring
      rw [e]
      exact IntV.toInt_ofInt (by omega) (IntV.sfits_natCast (lt_of_lt_of_le
        (by simp only [BK] at *; omega) hpow))
    exact bstep_safe_n S' C (by simp only [BK] at *; omega) hkk hI
  · intro st m1 hI
    obtain ⟨acc, cbp, xp, dtp, dAp⟩ := st
    obtain ⟨rfl, -, -, -, -, hacc⟩ := hI
    refine hkont (acc, cbp, xp, dtp, dAp) ?_
    intro hV ii jj hri hcj
    have ht' : tokOf d k pm ii < d.seqlen := (tok_of_row hd hk ⟨by unfold rowOf; omega, hri⟩).1
    refine loop_final hd hV ht' hh hcj (lTok_tile hd hk hri) ?_ ?_ (hacc hV ii jj hri hcj)
    · rw [hnt]
      unfold nIt
      show _ ≤ (d.chunk + 32 - 1) / 32
      exact Nat.div_le_div_right (by omega)
    · rw [hnt]
      have hri' : lo d k + BM * pm + ii < lend d k := hri
      unfold tokOf rowOf
      have := ii.isLt
      simp only [BK, BM] at *
      omega


set_option maxHeartbeats 16000000 in
/-- **The loop, some**: from `BInv` at `0`, `tl.forRange` over `[0, hi)` in steps of `32` of the generated
trip leaves `BPost`. -/
theorem loop_some {E : Env} {d : Inst} {init : Mem} {k pm pn h : Nat}
    (S : Std d init E k pm pn h) {α : Type} {Q : α → Mem → Prop} {Wf : Set Int}
    {offs_m : Tensor [BM] I32} {offs_n : Tensor [BN] I32} {offs_k : Tensor [BK] I32}
    {dA_cs_m : Tensor [BM] F32} {limit hi : IntV true 32}
    (C : BCtx d init k pm pn h offs_m offs_n offs_k widenI (IntV.ofNat d.chunk : I32) limit dA_cs_m)
    (hhi : hi.toInt = ((min (BM * (pm + 1)) (lend d k) : Nat) : Int))
    {st0 : LoopSt} (hst0 : BInv d init k pm pn h 0 st0 init)
    {kont : LoopSt → Prog α}
    (hkont : ∀ t, BPost d init k pm pn h t.1 → Safe E (R d) Wf Q init (kont t)) :
    Safe E (R d) Wf Q init
      (tl.forRange (IntV.ofInt 0 : IntV true 32) hi (IntV.ofInt 32 : IntV true 32) st0
        (gen__chunk_scan_fwd_kernel_some_16_L397 (IntV.ofNat d.chunk) (IntV.ofNat d.headdim) (IntV.ofNat d.xT) offs_m offs_n dA_cs_m limit offs_k) >>= kont) := by
  have S' := S
  obtain ⟨hd, hvcb, hvx, hvdt, hvdA, hvseq, hvC, hvst, hvD, hvin, hvci, hvco, hvout, hmeta, hcb0, dev, hk, hpm, hpn, hh⟩ := S
  have hcs31 : d.chunk < 2 ^ 31 := by have := hd.cs_le; omega
  have hlend := lend_le hd hk
  have hcsp := cs_pos hd
  have hcs14 := hd.cs_le
  have hlo := lo_lt hd hk
  have hpow : 2 ^ 31 ≤ 2 ^ (32 - 1) := Nat.pow_le_pow_right (by norm_num) (by omega)
  have hlo0 : (IntV.ofInt 0 : IntV true 32).toInt = 0 := IntV.toInt_ofInt_zero
  have e32 : (IntV.ofInt 32 : IntV true 32) = IntV.ofNat BK := by decide
  rw [e32]
  have hst : (IntV.ofNat BK : IntV true 32).toInt = (BK : Int) :=
    IntV.toInt_ofNat (lt_of_lt_of_le (by norm_num [BK]) hpow)
  have hrange : tl.RangeOk (IntV.ofInt 0 : IntV true 32) hi (IntV.ofNat BK) := by
    have hpowI : (2 : Int) ^ 31 ≤ 2 ^ (32 - 1) := by exact_mod_cast hpow
    unfold tl.RangeOk IntV.maxInt
    simp only [ite_true]
    rw [hhi, hst, hlo0]
    refine ⟨by norm_num [BK], ?_, ?_, ?_⟩ <;> (try simp only [BK]) <;> push_cast <;> omega
  have hnt : tl.tripCount (IntV.ofInt 0 : IntV true 32).toInt hi.toInt
      (IntV.ofNat BK : IntV true 32).toInt = (min (BM * (pm + 1)) (lend d k) + 31) / 32 := by
    rw [hlo0, hhi, hst]; unfold tl.tripCount; simp only [BK]; omega

  refine Safe.mono (safe_forRange hrange (fun n st m => BInv d init k pm pn h n st m)
    (fun _ => (∅ : Set Int)) (Wk := Wf) ?_ ?_ ?_ ?_ ?_) (fun _ _ hq => hq) (by simp)
  · intro _ _ _ _; exact Set.disjoint_empty _
  · simp
  · exact hst0
  · intro n hn st m1 hI
    rw [hnt] at hn
    have hkk : (IntV.ofInt ((IntV.ofInt 0 : IntV true 32).toInt + (n : Int) *
        (IntV.ofNat BK : IntV true 32).toInt) : IntV true 32).toInt = ((BK * n : Nat) : Int) := by
      rw [hlo0, hst]
      have e : (0 : Int) + (n : Int) * (BK : Int) = ((BK * n : Nat) : Int) := by push_cast; ring
      rw [e]
      exact IntV.toInt_ofInt (by omega) (IntV.sfits_natCast (lt_of_lt_of_le
        (by simp only [BK] at *; omega) hpow))
    exact bstep_safe_i S' C (by simp only [BK] at *; omega) hkk hI
  · intro st m1 hI
    obtain ⟨acc, cbp, xp, dtp, dAp⟩ := st
    obtain ⟨rfl, -, -, -, -, hacc⟩ := hI
    refine hkont (acc, cbp, xp, dtp, dAp) ?_
    intro hV ii jj hri hcj
    have ht' : tokOf d k pm ii < d.seqlen := (tok_of_row hd hk ⟨by unfold rowOf; omega, hri⟩).1
    refine loop_final hd hV ht' hh hcj (lTok_tile hd hk hri) ?_ ?_ (hacc hV ii jj hri hcj)
    · rw [hnt]
      unfold nIt
      show _ ≤ (d.chunk + 32 - 1) / 32
      exact Nat.div_le_div_right (by omega)
    · rw [hnt]
      have hri' : lo d k + BM * pm + ii < lend d k := hri
      unfold tokOf rowOf
      have := ii.isLt
      simp only [BK, BM] at *
      omega


end Claims.SsdChunkScan.Pf
