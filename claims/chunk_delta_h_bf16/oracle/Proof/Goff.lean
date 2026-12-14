import Proof.TripAux

/-!
# `chunk_delta_h_bf16`: the offset of the gate's `g_last`

The loop body computes `last_idx = min((i_t + 1) · BT, T) - 1` and loads `g` at
`bos · HV + last_idx · HV + i_h` (variable length: in `int64`; fixed length: `last_idx · HV` in `int32`,
converted). Both are the flat index of the chunk's last token.
-/

set_option maxHeartbeats 800000

namespace Claims.ChunkDeltaH.P

open TVA

/-- The number of tokens through the chunk `t` of sequence `n`: `min(64(t+1), len) = 64t + cl`. -/
theorem min_chunk {d : Inst} {n t : Nat} (ht : t < nch d n) :
    min (BT * (t + 1)) (lenOf d n) = BT * t + cl d n t := by
  simp only [cl, BT, nch] at *; omega

/-- **The gate's offset** (variable length, `int64`). -/
theorem goff_var {d : Inst} (hd : d.ok) {n hv t : Nat} (hn : n < d.N) (hhv : hv < d.HV)
    (ht : t < nch d n) {bos i_h T i_t : I64} (hbos : bos.toInt = (bosOf d n : Int))
    (hih : i_h.toInt = (hv : Int)) (hT : T.toInt = (lenOf d n : Int)) (hiT : i_t.toInt = (t : Int)) :
    (bos * (IntV.ofNat d.HV : I64) +
        ((tl.iminimum (Tensor.scalar ((i_t + (IntV.ofInt 1 : I64)) * (IntV.ofNat BT : I64)))
          (Tensor.scalar T)).item - (IntV.ofInt 1 : I64)) * (IntV.ofNat d.HV : I64) + i_h).toInt =
      (gIdx d (rowOf d n) (startOf d n + BT * t + cl d n t - 1) hv : Int) := by
  have hT22 := hd.T_ctx
  have hlen : lenOf d n ≤ d.T := by have := start_add_len_le hd hn; omega
  have hbos35 := bos_bound hd hn
  have hHVl := hd.HV_lt
  have hnch : nch d n ≤ 2 ^ 16 := by simp only [nch, BT]; omega
  have hstp : (IntV.ofInt 1 : I64).toInt = 1 := IntV.toInt_ofInt_one (by norm_num)
  have hcl : 0 < cl d n t := by simp only [cl, BT, nch] at *; omega
  have hchunk := min_chunk (d := d) (n := n) ht
  have hHVi : (IntV.ofNat d.HV : I64).toInt = (d.HV : Int) := IntV.I64.toInt_ofNat (by omega)
  have hBTi : (IntV.ofNat BT : I64).toInt = (BT : Int) := IntV.I64.toInt_ofNat (by unfold BT; norm_num)
  have hi1 : (i_t + IntV.ofInt 1 : I64).toInt =
      ((t + 1 : Nat) : Int) := by
    have := IntV.add_nat (a := i_t)
      (b := (IntV.ofInt 1 : I64)) (x := t) (y := 1) hiT hstp (by omega)
    simpa using this
  have hm1 : ((i_t + IntV.ofInt 1 : I64) *
      IntV.ofNat BT).toInt = (((t + 1) * BT : Nat) : Int) :=
    IntV.mul_nat hi1 hBTi (by unfold BT; omega)
  have hmin : ((tl.iminimum (Tensor.scalar ((i_t +
      IntV.ofInt 1 : I64) * IntV.ofNat BT)) (Tensor.scalar T)).item).toInt = ((BT * t + cl d n t : Nat) : Int) := by
    show (IntV.min _ T).toInt = _
    rw [IntV.toInt_min]
    dsimp only [Tensor.scalar]
    rw [hm1, hT, ← hchunk]
    push_cast
    rw [mul_comm ((t : Int) + 1) (BT : Int)]
  have hlast : (((tl.iminimum (Tensor.scalar ((i_t +
      IntV.ofInt 1 : I64) * IntV.ofNat BT)) (Tensor.scalar T)).item) - IntV.ofInt 1 : I64).toInt =
      ((BT * t + cl d n t - 1 : Nat) : Int) :=
    IntV.sub_nat hmin hstp (by omega) (by simp only [cl, BT] at *; omega)
  have hl2 : ((((tl.iminimum (Tensor.scalar ((i_t +
      IntV.ofInt 1 : I64) * IntV.ofNat BT)) (Tensor.scalar T)).item) - IntV.ofInt 1 : I64) *
      IntV.ofNat d.HV).toInt = (((BT * t + cl d n t - 1) * d.HV : Nat) : Int) :=
    IntV.mul_nat hlast hHVi (by
      have : (BT * t + cl d n t - 1) * d.HV ≤ 2 ^ 22 * 2 ^ 16 :=
        Nat.mul_le_mul (by simp only [cl, BT, nch] at *; omega) hHVl.le
      exact lt_of_le_of_lt this (by norm_num))
  have hb2 : (bos * IntV.ofNat d.HV : I64).toInt = ((bosOf d n * d.HV : Nat) : Int) :=
    IntV.mul_nat hbos hHVi (by
      have : bosOf d n * d.HV ≤ 2 ^ 35 * 2 ^ 16 := Nat.mul_le_mul (by omega) hHVl.le
      exact lt_of_le_of_lt this (by norm_num))
  have hsum := IntV.add_nat hb2 hl2 (by
    have h1 : bosOf d n * d.HV ≤ 2 ^ 35 * 2 ^ 16 := Nat.mul_le_mul (by omega) hHVl.le
    have h2 : (BT * t + cl d n t - 1) * d.HV ≤ 2 ^ 22 * 2 ^ 16 :=
      Nat.mul_le_mul (by simp only [cl, BT, nch] at *; omega) hHVl.le
    calc _ ≤ 2 ^ 35 * 2 ^ 16 + 2 ^ 22 * 2 ^ 16 := by omega
      _ < 2 ^ 63 := by norm_num)
  have htot := IntV.add_nat hsum hih (by
    have h1 : bosOf d n * d.HV ≤ 2 ^ 35 * 2 ^ 16 := Nat.mul_le_mul (by omega) hHVl.le
    have h2 : (BT * t + cl d n t - 1) * d.HV ≤ 2 ^ 22 * 2 ^ 16 :=
      Nat.mul_le_mul (by simp only [cl, BT, nch] at *; omega) hHVl.le
    have h3 : hv < 2 ^ 16 := by omega
    calc _ ≤ 2 ^ 35 * 2 ^ 16 + 2 ^ 22 * 2 ^ 16 + 2 ^ 16 := by omega
      _ < 2 ^ 63 := by norm_num)
  refine htot.trans ?_
  congr 1
  obtain ⟨y, hy⟩ : ∃ y, BT * t + cl d n t = y + 1 := ⟨BT * t + cl d n t - 1, by omega⟩
  simp only [gIdx, bosOf, hy, Nat.add_sub_cancel]
  have : startOf d n + BT * t + cl d n t - 1 = startOf d n + y := by omega
  rw [this]; ring

/-- **The gate's offset** (fixed length: `last_idx · HV` in `int32`, converted to `int64`). -/
theorem goff_fix {d : Inst} (hd : d.ok) {P : Platform} (hfix : d.varlen = false) (hG : d.useG = true)
    {n hv t : Nat} (hn : n < d.N) (hhv : hv < d.HV)
    (ht : t < nch d n) {bos i_h : I64} {T i_t : I32} (hbos : bos.toInt = (bosOf d n : Int))
    (hih : i_h.toInt = (hv : Int)) (hT : T.toInt = (d.T : Int)) (hiT32 : i_t.toInt = (t : Int))
    {r2 : Tensor [] I64}
    (hr2 : ∀ i, ConvRel P .i32 .i64 ((Tensor.scalar
      (((tl.iminimum (Tensor.scalar ((i_t + (IntV.ofInt 1 : I32)) * (IntV.ofNat BT : I32)))
          (Tensor.scalar T)).item - (IntV.ofInt 1 : I32)) * (IntV.ofNat d.HV : I32))).get i) (r2.get i)) :
    (bos * (IntV.ofNat d.HV : I64) + r2.item + i_h).toInt =
      (gIdx d (rowOf d n) (startOf d n + BT * t + cl d n t - 1) hv : Int) := by
  have hT22 := hd.T_ctx
  have hlenT : lenOf d n = d.T := by simp [lenOf, hfix]
  have hbos35 := bos_bound hd hn
  have hHVl := hd.HV_lt
  have hTl := hd.T_lt
  have hnch : nch d n ≤ 2 ^ 16 := by simp only [nch, BT]; omega
  have hstp : (IntV.ofInt 1 : I32).toInt = 1 := IntV.toInt_ofInt_one (by norm_num)
  have hHG := hd.THV_lt hG
  have hcl : 0 < cl d n t := by simp only [cl, BT, nch] at *; omega
  have hchunk := min_chunk (d := d) (n := n) ht
  have hlen_le : BT * t + cl d n t ≤ d.T := by simp only [cl, BT, nch] at *; omega
  have hTHV := hd.THV_lt hG
  have hHVi32 : (IntV.ofNat d.HV : I32).toInt = (d.HV : Int) := IntV.I32.toInt_ofNat (by omega)
  have hHVi : (IntV.ofNat d.HV : I64).toInt = (d.HV : Int) := IntV.I64.toInt_ofNat (by omega)
  have hBTi : (IntV.ofNat BT : I32).toInt = (BT : Int) := IntV.I32.toInt_ofNat (by unfold BT; norm_num)
  have hi1 : (i_t + IntV.ofInt 1 : I32).toInt =
      ((t + 1 : Nat) : Int) := by
    have := IntV.add_nat (a := i_t)
      (b := (IntV.ofInt 1 : I32)) (x := t) (y := 1) hiT32 hstp (by omega)
    simpa using this
  have hm1 : ((i_t + IntV.ofInt 1 : I32) *
      IntV.ofNat BT).toInt = (((t + 1) * BT : Nat) : Int) :=
    IntV.mul_nat hi1 hBTi (by unfold BT; simp only [cl, BT, nch] at *; omega)
  have hmin : ((tl.iminimum (Tensor.scalar ((i_t +
      IntV.ofInt 1 : I32) * IntV.ofNat BT)) (Tensor.scalar T)).item).toInt = ((BT * t + cl d n t : Nat) : Int) := by
    show (IntV.min _ T).toInt = _
    rw [IntV.toInt_min]
    dsimp only [Tensor.scalar]
    rw [hm1, hT, ← hlenT, ← hchunk]
    push_cast
    rw [mul_comm ((t : Int) + 1) (BT : Int)]
  have hlast : (((tl.iminimum (Tensor.scalar ((i_t +
      IntV.ofInt 1 : I32) * IntV.ofNat BT)) (Tensor.scalar T)).item) - IntV.ofInt 1 : I32).toInt =
      ((BT * t + cl d n t - 1 : Nat) : Int) :=
    IntV.sub_nat hmin hstp (by omega) (by simp only [cl, BT] at *; omega)
  have hl2 : ((((tl.iminimum (Tensor.scalar ((i_t +
      IntV.ofInt 1 : I32) * IntV.ofNat BT)) (Tensor.scalar T)).item) - IntV.ofInt 1 : I32) *
      IntV.ofNat d.HV).toInt = (((BT * t + cl d n t - 1) * d.HV : Nat) : Int) :=
    IntV.mul_nat hlast hHVi32 (by
      have : (BT * t + cl d n t - 1) * d.HV ≤ d.T * d.HV := Nat.mul_le_mul (by omega) le_rfl
      omega)
  have hr2' : r2.item.toInt = (((BT * t + cl d n t - 1) * d.HV : Nat) : Int) :=
    (ConvRel.toInt_i32_i64 (hr2 ())).trans hl2
  have hb2 : (bos * IntV.ofNat d.HV : I64).toInt = ((bosOf d n * d.HV : Nat) : Int) :=
    IntV.mul_nat hbos hHVi (by
      have : bosOf d n * d.HV ≤ 2 ^ 35 * 2 ^ 16 := Nat.mul_le_mul (by omega) hHVl.le
      exact lt_of_le_of_lt this (by norm_num))
  have h1 : bosOf d n * d.HV ≤ 2 ^ 35 * 2 ^ 16 := Nat.mul_le_mul (by omega) hHVl.le
  have h2 : (BT * t + cl d n t - 1) * d.HV ≤ 2 ^ 22 * 2 ^ 16 :=
    Nat.mul_le_mul (by simp only [cl, BT, nch] at *; omega) hHVl.le
  have hsum := IntV.add_nat hb2 hr2' (by
    calc _ ≤ 2 ^ 35 * 2 ^ 16 + 2 ^ 22 * 2 ^ 16 := by omega
      _ < 2 ^ 63 := by norm_num)
  have htot := IntV.add_nat hsum hih (by
    have h3 : hv < 2 ^ 16 := by omega
    calc _ ≤ 2 ^ 35 * 2 ^ 16 + 2 ^ 22 * 2 ^ 16 + 2 ^ 16 := by omega
      _ < 2 ^ 63 := by norm_num)
  refine htot.trans ?_
  congr 1
  obtain ⟨y, hy⟩ : ∃ y, BT * t + cl d n t = y + 1 := ⟨BT * t + cl d n t - 1, by omega⟩
  simp only [gIdx, bosOf, hy, Nat.add_sub_cancel]
  have : startOf d n + BT * t + cl d n t - 1 = startOf d n + y := by omega
  rw [this]; ring
end Claims.ChunkDeltaH.P
