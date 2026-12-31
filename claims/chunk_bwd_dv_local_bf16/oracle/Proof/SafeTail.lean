import Proof.Consts
import TVA.Proof
import Proof.Prologue
import Proof.Setup

/-!
# The pointers of the tail

The tail first forms the head's base pointers (two `int64` divisions and products) and the
token offsets `o_t` of the chunk's lanes; `Setup` records their values. These lemmas give the
values of the pointers (`qptr_eq`, `optr_eq`, `gptr_eq`) and their room (`offs_lt`).
-/

namespace Claims.ChunkBwdDvLocal

open TVA

/-- The base offsets are below `2^63`, and so are the strides. -/
theorem offs_lt {d : Inst} (hd : d.ok) (V : Vv d) {init : Mem}
    (hpre : Pre d init) {r bh : Nat} (hr : r < nChunks d) (hbh : bh < nRows d) :
    qOff d V r bh < 2 ^ 63 ∧ oOff d V r bh < 2 ^ 63 := by
  have h1 := qk_tile_lt hd V hr hbh
  have h2 := o_tile_lt hd V hr hbh
  have hq := Buf.Valid.len_mul_le hpre.1
  have hdo := Buf.Valid.len_mul_le hpre.2.2.2.1
  have hqlen := hd.q_len
  have hdlen := hd.dO_len
  simp only [DType.bytes] at hq hdo
  omega

/-- A buffer's pointer advanced by `(bos·H + X)·K` is its element `qOff`. -/
theorem qptr_eq {d : Inst} (V : Vv d) (b : Buf .bf16) {r bh : Nat} {bos X : I64}
    (hq : qOff d V r bh < 2 ^ 63) (h2 : bos.toInt = (baseOf d V r bh : Int))
    (hX : X.toInt = (hk d (hvOf d bh) : Int)) (hK : 0 < d.K) (hH : d.H < 2 ^ 63) (hKK : d.K < 2 ^ 63) :
    b.ptr 0 + (bos * (IntV.ofNat d.H : I64) + X) * (IntV.ofNat d.K : I64) = b.ptr (qOff d V r bh : Int) := by
  have hle : (baseOf d V r bh * d.H + hk d (hvOf d bh)) ≤ qOff d V r bh := by
    unfold qOff; exact Nat.le_mul_of_pos_right _ hK
  have hle2 : baseOf d V r bh * d.H ≤ qOff d V r bh := le_trans (Nat.le_add_right _ _) hle
  have e1 : (bos * (IntV.ofNat d.H : I64)).toInt = ((baseOf d V r bh * d.H : Nat) : Int) :=
    IntV.I64.mul_nat h2 (IntV.I64.toInt_ofNat hH) (by omega)
  have e2 : (bos * (IntV.ofNat d.H : I64) + X).toInt =
      ((baseOf d V r bh * d.H + hk d (hvOf d bh) : Nat) : Int) :=
    IntV.I64.add_nat e1 hX (by omega)
  have e3 : ((bos * (IntV.ofNat d.H : I64) + X) * (IntV.ofNat d.K : I64)).toInt = (qOff d V r bh : Int) :=
    IntV.I64.mul_nat e2 (IntV.I64.toInt_ofNat hKK) (by unfold qOff at hq; exact hq)
  rw [Ptr.add_int, e3, Buf.ptr_offset, zero_add]

/-- A buffer's pointer advanced by `(bos·HV + i_h)·V` is its element `oOff`. -/
theorem optr_eq {d : Inst} (V : Vv d) (b : Buf .bf16) {r bh : Nat} {bos i_h : I64}
    (ho : oOff d V r bh < 2 ^ 63) (h2 : bos.toInt = (baseOf d V r bh : Int))
    (h4 : i_h.toInt = (hvOf d bh : Int)) (hV : 0 < d.V) (hHV : d.HV < 2 ^ 63) (hVV : d.V < 2 ^ 63) :
    b.ptr 0 + (bos * (IntV.ofNat d.HV : I64) + i_h) * (IntV.ofNat d.V : I64) =
      b.ptr (oOff d V r bh : Int) := by
  have hle : (baseOf d V r bh * d.HV + hvOf d bh) ≤ oOff d V r bh := by
    unfold oOff; exact Nat.le_mul_of_pos_right _ hV
  have hle2 : baseOf d V r bh * d.HV ≤ oOff d V r bh := le_trans (Nat.le_add_right _ _) hle
  have e1 : (bos * (IntV.ofNat d.HV : I64)).toInt = ((baseOf d V r bh * d.HV : Nat) : Int) :=
    IntV.I64.mul_nat h2 (IntV.I64.toInt_ofNat hHV) (by omega)
  have e2 : (bos * (IntV.ofNat d.HV : I64) + i_h).toInt =
      ((baseOf d V r bh * d.HV + hvOf d bh : Nat) : Int) :=
    IntV.I64.add_nat e1 h4 (by omega)
  have e3 : ((bos * (IntV.ofNat d.HV : I64) + i_h) * (IntV.ofNat d.V : I64)).toInt =
      (oOff d V r bh : Int) :=
    IntV.I64.mul_nat e2 (IntV.I64.toInt_ofNat hVV) (by unfold oOff at ho; exact ho)
  rw [Ptr.add_int, e3, Buf.ptr_offset, zero_add]

/-- The gate pointer advanced by `bos·HV + i_h` is its element `gOff`. -/
theorem gptr_eq {d : Inst} (V : Vv d) (b : Buf .f32) {r bh : Nat} {bos i_h : I64}
    (ho : oOff d V r bh < 2 ^ 63) (h2 : bos.toInt = (baseOf d V r bh : Int))
    (h4 : i_h.toInt = (hvOf d bh : Int)) (hV : 0 < d.V) (hHV : d.HV < 2 ^ 63) :
    b.ptr 0 + (bos * (IntV.ofNat d.HV : I64) + i_h) = b.ptr (gOff d V r bh : Int) := by
  have hle : (baseOf d V r bh * d.HV + hvOf d bh) ≤ oOff d V r bh := by
    unfold oOff; exact Nat.le_mul_of_pos_right _ hV
  have hle2 : baseOf d V r bh * d.HV ≤ oOff d V r bh := le_trans (Nat.le_add_right _ _) hle
  have e1 : (bos * (IntV.ofNat d.HV : I64)).toInt = ((baseOf d V r bh * d.HV : Nat) : Int) :=
    IntV.I64.mul_nat h2 (IntV.I64.toInt_ofNat hHV) (by omega)
  have e2 : (bos * (IntV.ofNat d.HV : I64) + i_h).toInt =
      ((baseOf d V r bh * d.HV + hvOf d bh : Nat) : Int) :=
    IntV.I64.add_nat e1 h4 (by omega)
  rw [Ptr.add_int, e2, Buf.ptr_offset, zero_add]
  rfl

end Claims.ChunkBwdDvLocal
