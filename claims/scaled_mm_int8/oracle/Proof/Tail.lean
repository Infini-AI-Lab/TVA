import Proof.Setup

/-!
# `scaled_mm_int8`: the epilogue's store

The values of the store's offsets and mask (`t_row_toInt` to `t_cptr_get`), used when the epilogue's
tail is walked in `Proof.Body` (`tail_cov`).
-/

namespace Claims.ScaledMmInt8
open TVA

/-! ### The offsets and the mask of the store -/

/-- The `i`-th row offset, as an integer. -/
theorem t_row_toInt {d : Inst} (hd : d.ok) {p : Nat} (hp : p < grid d)
    (r4 r8 : Tensor [] I64) (r5 : Tensor [d.BM] I64)
    (e4 : r4.item.toInt = ((pm d p * d.BM : Nat) : Int))
    (e5 : ∀ k : Fin d.BM, (r5.get (k, ())).toInt = (k.1 : Int))
    (e8 : r8.item.toInt = (d.stride_cm : Int)) (k : Fin d.BM) :
    ((r8.item * (r4.item + r5)).get (k, ())).toInt
      = (d.stride_cm : Int) * ((pm d p * d.BM + (k.1 : Nat) : Nat) : Int) := by
  have hsum : ((r4.item + r5).get (k, ())).toInt
      = ((pm d p * d.BM + (k.1 : Nat) : Nat) : Int) := by
    rw [show (r4.item + r5).get (k, ()) = r4.item + r5.get (k, ()) from rfl]
    exact IntV.I64.add_nat e4 (e5 k) (by
      have h1 := pmBM_lt31 hd hp
      have h2 := k.2
      have h3 := BM_le256 hd
      omega)
  rw [show (r8.item * (r4.item + r5)).get (k, ()) = r8.item * (r4.item + r5).get (k, ()) from rfl,
    IntV.I64.mul_nat e8 hsum (by
      have h1 := hd.strides.2.2.2.2.1
      have h2 := pmBM_lt31 hd hp
      have h3 := k.2
      have h4 := BM_le256 hd
      have h5 : pm d p * d.BM + (k.1 : Nat) < 2 ^ 31 + 2 ^ 8 := by omega
      calc d.stride_cm * (pm d p * d.BM + (k.1 : Nat))
          ≤ (2 ^ 31 - 1) * (2 ^ 31 + 2 ^ 8 - 1) := Nat.mul_le_mul (by omega) (by omega)
        _ < 2 ^ 63 := by norm_num)]
  push_cast; ring

/-- The `j`-th column offset, as an integer. -/
theorem t_col_toInt {d : Inst} (hd : d.ok) (p : Nat)
    (r6 r9 : Tensor [] I64) (r7 : Tensor [d.BN] I64)
    (e6 : r6.item.toInt = ((pn d p * d.BN : Nat) : Int))
    (e7 : ∀ k : Fin d.BN, (r7.get (k, ())).toInt = (k.1 : Int))
    (e9 : r9.item.toInt = (d.stride_cn : Int)) (k : Fin d.BN) :
    ((r9.item * (r6.item + r7)).get (k, ())).toInt
      = (d.stride_cn : Int) * ((pn d p * d.BN + (k.1 : Nat) : Nat) : Int) := by
  have hsum : ((r6.item + r7).get (k, ())).toInt
      = ((pn d p * d.BN + (k.1 : Nat) : Nat) : Int) := by
    rw [show (r6.item + r7).get (k, ()) = r6.item + r7.get (k, ()) from rfl]
    exact IntV.I64.add_nat e6 (e7 k) (by
      have h1 := pnBN_lt31 hd p
      have h2 := k.2
      have h3 := BN_le256 hd
      omega)
  rw [show (r9.item * (r6.item + r7)).get (k, ()) = r9.item * (r6.item + r7).get (k, ()) from rfl,
    IntV.I64.mul_nat e9 hsum (by
      have h1 := hd.strides.2.2.2.2.2
      have h2 := pnBN_lt31 hd p
      have h3 := k.2
      have h4 := BN_le256 hd
      have h5 : pn d p * d.BN + (k.1 : Nat) < 2 ^ 31 + 2 ^ 8 := by omega
      calc d.stride_cn * (pn d p * d.BN + (k.1 : Nat))
          ≤ (2 ^ 31 - 1) * (2 ^ 31 + 2 ^ 8 - 1) := Nat.mul_le_mul (by omega) (by omega)
        _ < 2 ^ 63 := by norm_num)]
  push_cast; ring

/-- The mask's element at a lane. -/
theorem t_mask_get {d : Inst} (hd : d.ok) {p : Nat} (hp : p < grid d)
    (r4 r6 r10 r11 : Tensor [] I64) (r5 : Tensor [d.BM] I64) (r7 : Tensor [d.BN] I64)
    (e4 : r4.item.toInt = ((pm d p * d.BM : Nat) : Int))
    (e5 : ∀ k : Fin d.BM, (r5.get (k, ())).toInt = (k.1 : Int))
    (e6 : r6.item.toInt = ((pn d p * d.BN : Nat) : Int))
    (e7 : ∀ k : Fin d.BN, (r7.get (k, ())).toInt = (k.1 : Int))
    (e10 : r10.item.toInt = (d.M : Int)) (e11 : r11.item.toInt = (d.N : Int))
    (i : Idx [d.BM, d.BN]) :
    ((((r4.item + r5).col d.BN).ltS r10.item).and
        (((r6.item + r7).row d.BM).ltS r11.item)).get i =
      (decide (pm d p * d.BM + (i.1 : Nat) < d.M) &&
        decide (pn d p * d.BN + (i.2.1 : Nat) < d.N)) := by
  have hsum1 : ((r4.item + r5).get (i.1, ())).toInt
      = ((pm d p * d.BM + (i.1 : Nat) : Nat) : Int) := by
    rw [show (r4.item + r5).get (i.1, ()) = r4.item + r5.get (i.1, ()) from rfl]
    exact IntV.I64.add_nat e4 (e5 i.1) (by
      have h1 := pmBM_lt31 hd hp
      have h2 := i.1.2
      have h3 := BM_le256 hd
      omega)
  have hsum2 : ((r6.item + r7).get (i.2.1, ())).toInt
      = ((pn d p * d.BN + (i.2.1 : Nat) : Nat) : Int) := by
    rw [show (r6.item + r7).get (i.2.1, ()) = r6.item + r7.get (i.2.1, ()) from rfl]
    exact IntV.I64.add_nat e6 (e7 i.2.1) (by
      have h1 := pnBN_lt31 hd p
      have h2 := i.2.1.2
      have h3 := BN_le256 hd
      omega)
  have hA : (((r4.item + r5).col d.BN).ltS r10.item).get i
      = IntV.lt ((r4.item + r5).get (i.1, ())) r10.item := rfl
  have hB : (((r6.item + r7).row d.BM).ltS r11.item).get i
      = IntV.lt ((r6.item + r7).get (i.2.1, ())) r11.item := rfl
  have h1 : IntV.lt ((r4.item + r5).get (i.1, ())) r10.item
      = decide (pm d p * d.BM + (i.1 : Nat) < d.M) := by
    rw [IntV.lt_eq, hsum1, e10]
    simp only [Nat.cast_lt]
  have h2 : IntV.lt ((r6.item + r7).get (i.2.1, ())) r11.item
      = decide (pn d p * d.BN + (i.2.1 : Nat) < d.N) := by
    rw [IntV.lt_eq, hsum2, e11]
    simp only [Nat.cast_lt]
  rw [Tensor.get_and, hA, hB, h1, h2]

/-- The pointer of a lane. -/
theorem t_cptr_get {d : Inst} (hd : d.ok) {p : Nat} (hp : p < grid d)
    (r4 r6 r8 r9 : Tensor [] I64) (r5 : Tensor [d.BM] I64) (r7 : Tensor [d.BN] I64)
    (e4 : r4.item.toInt = ((pm d p * d.BM : Nat) : Int))
    (e5 : ∀ k : Fin d.BM, (r5.get (k, ())).toInt = (k.1 : Int))
    (e6 : r6.item.toInt = ((pn d p * d.BN : Nat) : Int))
    (e7 : ∀ k : Fin d.BN, (r7.get (k, ())).toInt = (k.1 : Int))
    (e8 : r8.item.toInt = (d.stride_cm : Int))
    (e9 : r9.item.toInt = (d.stride_cn : Int))
    (i : Idx [d.BM, d.BN]) :
    (d.c.ptr 0 + (r8.item * (r4.item + r5)).col d.BN +
        (r9.item * (r6.item + r7)).row d.BM).get i =
      d.c.ptr ↑((pm d p * d.BM + (i.1 : Nat)) * d.stride_cm +
        (pn d p * d.BN + (i.2.1 : Nat)) * d.stride_cn) := by
  have hr := t_row_toInt hd hp r4 r8 r5 e4 e5 e8 i.1
  have hc := t_col_toInt hd p r6 r9 r7 e6 e7 e9 i.2.1
  have hcol : ((r8.item * (r4.item + r5)).col d.BN).get i
      = (r8.item * (r4.item + r5)).get (i.1, ()) := rfl
  have hrow : ((r9.item * (r6.item + r7)).row d.BM).get i
      = (r9.item * (r6.item + r7)).get (i.2.1, ()) := rfl
  apply Ptr.eq_of_addr
  simp only [Tensor.get_ptrAdd, Tensor.get_ptrAddT, Ptr.offset_addr, Buf.ptr_addr]
  rw [hcol, hrow, hr, hc]
  simp only [Nat.cast_add, Nat.cast_mul]
  ring

end Claims.ScaledMmInt8
