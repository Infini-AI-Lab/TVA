import Proof.Common
import Proof.Basic
import Proof.Meta

/-!
# The table position of the program's tokens

`o_cs`, the table row each of the program's `BT` lanes reads: the token's position, read from the
offset tensor (`offT`) or the one `int` offset, and that it is `posI`.
-/

namespace Claims.RotaryVarlen

open TVA

private theorem exists_convRel_i64 {P : Platform} {dt : DType}
    (hdt : dt = .i32 ∨ dt = .i64) (x : dt.Val) :
    ∃ r : I64, ConvRel P dt .i64 x r := by
  rcases hdt with rfl | rfl
  · exact ⟨IntV.ofInt x.toInt, rfl⟩
  · exact ⟨IntV.ofInt x.toInt, rfl⟩

private theorem convRel_i64_idxVal {P : Platform} {dt : DType}
    (hdt : dt = .i32 ∨ dt = .i64) {x : dt.Val} {r : I64}
    (h : ConvRel P dt .i64 x r) : r.toInt = idxVal dt x := by
  rcases hdt with rfl | rfl
  · have h' : r = IntV.ofInt x.toInt := h
    rw [h']
    show (IntV.ofInt x.toInt : I64).toInt = x.toInt
    exact IntV.toInt_ofInt (w := 64) (by norm_num) (IntV.I64.sfits_of_sfits32 (IntV.sfits_toInt x))
  · have h' : r = IntV.ofInt x.toInt := h
    rw [h']
    show (IntV.ofInt x.toInt : I64).toInt = x.toInt
    exact IntV.toInt_ofInt (w := 64) (by norm_num) (IntV.sfits_toInt x)

/-- The offset a program's sequence has is at least `-2^31` and at most `2^22`. -/
theorem offAt_bounds {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {n : Nat}
    (hn : n < nSeq d) : -(2 ^ 31 : Int) ≤ offAt d init n ∧ offAt d init n ≤ 2 ^ 22 := by
  by_cases ho : d.offT = true
  · obtain ⟨x, cu, offs, cos, sin, ci, hxr, hcur, hoffr, hcosr, hsinr, hA, hlink⟩ :=
      pre_witness hd hpre
    obtain ⟨hlenl, hbosl, hoffl⟩ := hlink n hn
    have hv := hA.offs_vals ho n hn
    rw [← hoffl]
    simp only [offn, ho, ite_true]
    have h1 := hv.1.1
    have h2 := hv.2
    constructor <;> [skip; skip] <;> omega
  · have hoF : d.offT = false := by simpa using ho
    simp only [offAt, hoF, Bool.false_eq_true, ite_false]
    have h1 := hd.off_ctx
    constructor <;> omega

/-- The offsets tensor's element for a program's sequence: present, and its value is `offAt`. -/
theorem offs_read {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (ho : d.offT = true)
    {n : Nat} (hn : n < nSeq d) :
    d.offs.Valid init ∧ ∃ raw : d.offD.Val, init.read d.offD (d.offs.ptr (n : Int)).addr = some raw ∧
      idxVal d.offD raw = offAt d init n := by
  obtain ⟨x, cu, offs, cos, sin, ci, hxr, hcur, hoffr, hcosr, hsinr, hA, hlink⟩ :=
    pre_witness hd hpre
  obtain ⟨-, -, -, -, -, -, hvo, -⟩ := hpre
  obtain ⟨hlenl, hbosl, hoffl⟩ := hlink n hn
  refine ⟨hvo ho, offs n, ?_, ?_⟩
  · exact hoffr ho n (by simpa [nSeq, nseq] using hn)
  · rw [← hoffl]; simp only [offn, ho, ite_true, idxVal_eq_offD]

/-- The `o_cs` lanes: `i_t · BT + lane + r` is the position of the lane, for `r` the sequence's
offset. -/
theorem ocs_lane {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init)
    {i : Nat} (hi : i < (launch d).size) {i_t : I64}
    (hit : i_t.toInt = (chunkI d init i : Int)) {r : I64}
    (hro : r.toInt = offAt d init (seqI d init i)) :
    ∀ l : Fin d.BT, ((((bc (i_t * IntV.ofNat d.BT) : Tensor [d.BT] I64) +
        (Tensor.castInt (tl.arange 0 d.BT) : Tensor [d.BT] I64)) + (bc r : Tensor [d.BT] I64)).get
          (l, ())).toInt = posI d init i l.val := by
  have hnlt : seqI d init i < nSeq d := seqI_lt hd hpre hi
  have hbd := offAt_bounds hd hpre hnlt
  have hv_low := hbd.1
  have hv_ctx := hbd.2
  intro l
  have hl : l.val < d.BT := l.isLt
  have hBTle : d.BT ≤ 2 ^ 20 := bt_le hd
  have hcbt : chunkI d init i * d.BT < 2 ^ 31 := chunkI_mul_BT_lt hd hpre hi
  have hl31 : (l.val : Int) < 2 ^ 31 := by
    have : (l.val : Int) < (d.BT : Int) := by exact_mod_cast hl
    have h2 : (d.BT : Int) ≤ 2 ^ 20 := by exact_mod_cast hBTle
    linarith
  have h1 : IntV.SFits 64 (i_t.toInt * (d.BT : Int)) := by
    rw [hit]
    refine IntV.I64.sfits ?_ ?_
    · nlinarith
    · linarith
  have h2 : IntV.SFits 64 (i_t.toInt * (d.BT : Int) + (0 + (l.val : Int))) := by
    rw [hit]
    refine IntV.I64.sfits ?_ ?_
    · nlinarith
    · push_cast
      nlinarith
  have h3 : IntV.SFits 64 (i_t.toInt * (d.BT : Int) + (0 + (l.val : Int)) + r.toInt) := by
    rw [hit, hro]
    refine IntV.I64.sfits ?_ ?_
    · nlinarith
    · push_cast
      nlinarith
  have hBT63 : (d.BT : Int) < 2 ^ 63 := by
    have h2 : (d.BT : Int) ≤ 2 ^ 20 := by exact_mod_cast hBTle
    linarith
  have hiv : (0 + (l.val : Int)) < 2 ^ 31 := by
    push_cast
    linarith
  have hmain := toInt_split (n := d.BT) (i_t := i_t) (i := (l, ()))
    (off := r) hBT63 hiv h1 h2 h3
  refine hmain.trans ?_
  rw [hro, hit]
  simp only [posI, locI, offI]

  push_cast
  ring

theorem cast32_toInt {raw : I32} {v : Int} (h : raw.toInt = v) : (IntV.cast raw : I64).toInt = v := by
  rw [IntV.toInt_cast (w := 32) (w' := 64) _ (by norm_num), h]

end Claims.RotaryVarlen
