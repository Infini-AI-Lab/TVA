import Claim
import TVA.Proof
import Proof.Basic

/-!
# The geometry of a program

Bounds of the sequence layout (`lo ≤ hi ≤ B·T` from the generated `Assumes`), of the blocks
(`len ≤ nb·BT < len + BT`), and small facts about `+0` and tensors.
-/

namespace Claims.ChunkGlobalCumsum

open TVA

/-! ## Small facts -/

/-- A rank-0 tensor is the scalar of its item. -/
theorem tensor_scalar_item {α : Type} (r : Tensor [] α) : Tensor.scalar r.item = r := by
  cases r with
  | mk g =>
    have h : (fun _ : Idx [] => g ()) = g := by
      funext i
      exact congrArg g (Subsingleton.elim () i).symm
    simp only [Tensor.scalar, Tensor.item, h]

/-- `+0` holds `0`. -/
theorem ofPat_zero_toRat : (FloatV.ofPat 0 : F32).toRat = 0 := by
  apply FloatV.toRat_of_isZero
  rw [FloatV.pat_ofPat (by decide)]
  exact Format.isZero_zero

/-- `+0` is finite. -/
theorem ofPat_zero_isFinite : (FloatV.ofPat 0 : F32).isFinite = true := by
  rw [FloatV.isFinite_ofPat (by decide)]
  decide

/-- The literal `0` Triton writes is `+0`. -/
theorem litF32_zero : (FloatV.litF32 (FloatV.ofPat 0) : F32) = FloatV.ofPat 0 := by
  have h : (FloatV.ofPat 0 : F64).isZero = true := by decide
  simp only [FloatV.litF32, h, ite_true]

/-- `tl.zeros([], tl.float32)` is `+0`. -/
theorem zeros_item : ((tl.zeros [] .f32).item : F32) = FloatV.ofPat 0 := rfl

/-- A lane of a rank-1 tensor moved along axis `0`. -/
theorem get_set0 {α : Type} {BT : Nat} (x : Tensor [BT] α) {l : Nat} (hl : l < BT) {j : Nat}
    (hj : j < BT) : x.get (Idx.set (⟨l, hl⟩, ()) 0 j) = x.get (⟨j, hj⟩, ()) := by
  simp [Idx.set, hj]

/-! ## The table -/

/-- `cu_seqlens` is nonnegative through `N`. -/
theorem cuAt_nonneg {d : Inst} {C : Nat → d.idx_t.Val} (hA : Assumes d C) (hv : d.varlen = true)
    {n : Nat} (hn : n ≤ d.N) : 0 ≤ cu d C n := by
  obtain ⟨⟨h0, hmono⟩, -⟩ := hA.table hv
  induction n with
  | zero => exact h0
  | succ k ih => exact le_trans (ih (by omega)) (hmono k (by omega))

/-- `cu_seqlens` is nondecreasing up to `N`. -/
theorem cuAt_mono_le {d : Inst} {C : Nat → d.idx_t.Val} (hA : Assumes d C) (hv : d.varlen = true)
    {a b : Nat} (hab : a ≤ b) (hb : b ≤ d.N) : cu d C a ≤ cu d C b := by
  have hmono := ((hA.table hv).1).2
  induction b with
  | zero => simp_all
  | succ k ih =>
    rcases Nat.eq_or_lt_of_le hab with h | h
    · subst h; exact le_rfl
    · exact le_trans (ih (by omega) (by omega)) (hmono k (by omega))

/-- `cu_seqlens[n] ≤ T` through `N`. -/
theorem cuAt_le_T {d : Inst} {C : Nat → d.idx_t.Val} (hA : Assumes d C) (hv : d.varlen = true)
    {n : Nat} (hn : n ≤ d.N) : cu d C n ≤ d.T :=
  le_trans (cuAt_mono_le hA hv hn le_rfl) (hA.table hv).2

/-! ## Program, sequence, head -/

/-- Program `i`'s sequence is a sequence. -/
theorem seqOf_lt {d : Inst} {i : Nat} (hi : i < gridSize d) : seqOf d i < nseq d := by
  unfold seqOf
  unfold gridSize at hi
  exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hi)

/-- Program `i`'s head is a head. -/
theorem headOf_lt {d : Inst} (hd : d.ok) (i : Nat) : headOf d i < d.H :=
  Nat.mod_lt _ hd.H_pos

/-- Program `i` is `seq·H + head`. -/
theorem seq_head {d : Inst} (i : Nat) : seqOf d i * d.H + headOf d i = i := by
  unfold seqOf headOf
  rw [Nat.mul_comm]; exact Nat.div_add_mod i d.H

/-- On a variable-length launch, the sequence's bounds are table entries. -/
theorem lo_true {d : Inst} (C : Nat → d.idx_t.Val) (h : d.varlen = true) (n : Nat) :
    lo d C n = (cu d C n).toNat := by
  simp [lo, h]
theorem hi_true {d : Inst} (C : Nat → d.idx_t.Val) (h : d.varlen = true) (n : Nat) :
    hi d C n = (cu d C (n + 1)).toNat := by
  simp [hi, h]
theorem lo_false {d : Inst} (C : Nat → d.idx_t.Val) (h : d.varlen = false) (n : Nat) :
    lo d C n = n * d.T := by
  simp [lo, h]
theorem hi_false {d : Inst} (C : Nat → d.idx_t.Val) (h : d.varlen = false) (n : Nat) :
    hi d C n = n * d.T + d.T := by
  simp [hi, h]
theorem nSeq_true {d : Inst} (h : d.varlen = true) : nseq d = d.N := by simp [nseq, h]
theorem nSeq_false {d : Inst} (h : d.varlen = false) : nseq d = d.B := by simp [nseq, h]

/-- `lo n ≤ hi n`. -/
theorem lo_le_hi {d : Inst} {C : Nat → d.idx_t.Val} (hA : Assumes d C) {n : Nat}
    (hn : n < nseq d) : lo d C n ≤ hi d C n := by
  cases hvv : d.varlen
  · rw [lo_false C hvv, hi_false C hvv]; omega
  · rw [lo_true C hvv, hi_true C hvv]
    rw [nSeq_true hvv] at hn
    exact Int.toNat_le_toNat (((hA.table hvv).1).2 n hn)

/-- Every sequence ends within the `B·T` positions. -/
theorem hi_le_BT {d : Inst} (hd : d.ok) {C : Nat → d.idx_t.Val} (hA : Assumes d C) {n : Nat}
    (hn : n < nseq d) : hi d C n ≤ d.B * d.T := by
  cases hvv : d.varlen
  · rw [hi_false C hvv]
    rw [nSeq_false hvv] at hn
    calc n * d.T + d.T = (n + 1) * d.T := by ring
      _ ≤ d.B * d.T := Nat.mul_le_mul_right _ hn
  · rw [hi_true C hvv]
    rw [nSeq_true hvv] at hn
    have h1 := cuAt_le_T hA hvv (n := n + 1) (by omega)
    have h2 : (cu d C (n + 1)).toNat ≤ d.T := by omega
    have hb : 1 ≤ d.B := hd.B_pos
    have h5 : d.T ≤ d.B * d.T := by nlinarith
    omega

/-- A sequence is at most `T` long. -/
theorem len_le_T {d : Inst} {C : Nat → d.idx_t.Val} (hA : Assumes d C) {n : Nat}
    (hn : n < nseq d) : hi d C n - lo d C n ≤ d.T := by
  cases hvv : d.varlen
  · rw [hi_false C hvv, lo_false C hvv]; omega
  · rw [hi_true C hvv, lo_true C hvv]
    rw [nSeq_true hvv] at hn
    have h1 := cuAt_le_T hA hvv (n := n + 1) (by omega)
    have h0 := cuAt_nonneg hA hvv (n := n) (by omega)
    omega

/-- `B·T ≤ 2^35`. -/
theorem BT_le {d : Inst} (hd : d.ok) : d.B * d.T ≤ 2 ^ 35 := by
  have h1 := hd.B_le
  have h2 := hd.T_le
  have : d.B * d.T ≤ 8192 * 2 ^ 22 := Nat.mul_le_mul h1 h2
  omega

/-! ## The program's sequence -/

variable {d : Inst} {V : Vals d} {i : Nat}

theorem loOf_le_hiOf (hA : Assumes d V.cu) (hi : i < gridSize d) :
    loOf d V i ≤ hiOf d V i := lo_le_hi hA (seqOf_lt hi)

theorem hiOf_le (hd : d.ok) (hA : Assumes d V.cu) (hi : i < gridSize d) :
    hiOf d V i ≤ d.B * d.T := hi_le_BT hd hA (seqOf_lt hi)

theorem lenOf_le (hA : Assumes d V.cu) (hi : i < gridSize d) :
    lenOf d V i ≤ d.T := len_le_T hA (seqOf_lt hi)

theorem lo_add_len (hA : Assumes d V.cu) (hi : i < gridSize d) :
    loOf d V i + lenOf d V i = hiOf d V i := by
  have := loOf_le_hiOf hA hi
  unfold lenOf; omega

/-- `nb = cdiv(len, BT)`. -/
theorem nbOf_eq (d : Inst) (V : Vals d) (i : Nat) : nbOf d V i = (lenOf d V i + d.BT - 1) / d.BT := by
  unfold nbOf nblk lenOf loOf hiOf
  congr 2
  omega

theorem len_le_nb (hd : d.ok) : lenOf d V i ≤ nbOf d V i * d.BT := by
  have hb := bt_pos hd
  have h1 := Nat.div_add_mod (lenOf d V i + d.BT - 1) d.BT
  have h2 := Nat.mod_lt (lenOf d V i + d.BT - 1) hb
  rw [nbOf_eq, Nat.mul_comm]
  omega

theorem nb_lt_len (hd : d.ok) : nbOf d V i * d.BT < lenOf d V i + d.BT := by
  have hb := bt_pos hd
  rw [nbOf_eq]
  have := Nat.div_mul_le_self (lenOf d V i + d.BT - 1) d.BT
  omega

theorem nb_le_len (hd : d.ok) : nbOf d V i ≤ lenOf d V i := by
  have hb := bt_pos hd
  have h1 := nb_lt_len (V := V) (i := i) hd
  rcases Nat.lt_or_ge (nbOf d V i) (lenOf d V i + 1) with h | h
  · omega
  · have : (lenOf d V i + 1) * d.BT ≤ nbOf d V i * d.BT := Nat.mul_le_mul_right _ h
    have : (lenOf d V i + 1) * d.BT = lenOf d V i * d.BT + d.BT := by ring
    have : lenOf d V i ≤ lenOf d V i * d.BT := Nat.le_mul_of_pos_right _ hb
    omega

/-- The block trip `t < nb` handles is a block. -/
theorem bt_lt (t : Nat) (ht : t < nbOf d V i) : bt d V i t < nbOf d V i := by
  unfold bt; split <;> omega

/-- A block starts inside the sequence. -/
theorem bt_start_lt (hd : d.ok) {t : Nat} (ht : t < nbOf d V i) : bt d V i t * d.BT < lenOf d V i := by
  have h1 := bt_lt t ht
  have h2 := nb_lt_len (V := V) (i := i) hd
  have : (bt d V i t + 1) * d.BT ≤ nbOf d V i * d.BT := Nat.mul_le_mul_right _ h1
  have : (bt d V i t + 1) * d.BT = bt d V i t * d.BT + d.BT := by ring
  omega

end Claims.ChunkGlobalCumsum
