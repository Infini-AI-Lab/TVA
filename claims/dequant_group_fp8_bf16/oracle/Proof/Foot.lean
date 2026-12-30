import Claim
import TVA.Proof

/-!
# `dequant_group_fp8_bf16`: footprints and the per-element post-condition

Program `r` (the row `program_id(0) = r`) reads row `r` of `q` and of `s` and writes row `r` of
`out`. `cols d r a b` are the flat indices of row `r`'s columns `a ≤ c < b` (cut at `HIDDEN`), the
write footprint of the copies of the loop body for those columns; `ElemOK` is what one output
element holds after its copy.
-/

namespace Claims.DequantGroupFp8

open TVA

/-- The flat indices `r·HIDDEN + c` of row `r`'s columns `a ≤ c < b`, `c < HIDDEN`. -/
def cols (d : Inst) (r a b : Nat) : Set Nat :=
  {j | ∃ c, a ≤ c ∧ c < b ∧ c < d.HIDDEN ∧ j = r * d.HIDDEN + c}

/-- The flat indices `r·NGROUPS + g` of row `r`'s scales. -/
def srow (d : Inst) (r : Nat) : Set Nat := {j | ∃ g, g < d.NGROUPS ∧ j = r * d.NGROUPS + g}

/-- Program `r` reads row `r` of `q` and of `s`. -/
def R (d : Inst) (r : Nat) : Set Int := d.q.elems (cols d r 0 d.HIDDEN) ∪ d.s.elems (srow d r)

/-- Program `r` writes row `r` of `out`. -/
def W (d : Inst) (r : Nat) : Set Int := d.out.elems (cols d r 0 d.HIDDEN)

/-- Output element `(r, c)` in memory `m`: the `bfloat16` rounding of the product of the initial
`q[r, c]` (widened) and `s[r, c / 128]`, up to NaN payload, when `q[r, c]` is finite. -/
def ElemOK (d : Inst) (init m : Mem) (r c : Nat) : Prop :=
  ∃ (a : F8E4) (b : F32) (o : BF16),
    init.read .f8e4nv (d.q.ptr (qIdx d r c)).addr = some a ∧
    init.read .f32 (d.s.ptr (sIdx d r (c / 128))).addr = some b ∧
    m.read .bf16 (d.out.ptr (outIdx d r c)).addr = some o ∧
    (a.isFinite = true → FloatV.NaNEq o ((FloatV.mul (a.cvt : F32) b).cvt : BF16))

/-- After program `r`: every element of its row of `out` is `ElemOK`. -/
def Q (d : Inst) (init : Mem) (r : Nat) (m : Mem) : Prop :=
  ∀ c, c < d.HIDDEN → ElemOK d init m r c

/-- The sizes: `HIDDEN = 128·NGROUPS` between `2048` and `8192`. -/
theorem sizes {d : Inst} (hd : d.ok) :
    2048 ≤ d.HIDDEN ∧ d.HIDDEN ≤ 8192 ∧ d.NGROUPS * 128 = d.HIDDEN := by
  refine ⟨?_, ?_, hd.groups⟩ <;> rcases hd.HIDDEN_const with h | h | h | h | h | h | h | h | h <;> omega

/-- Row `r`'s columns lie in `out`'s and `q`'s element sets. -/
theorem cols_sub {d : Inst} {r a b : Nat} (hr : r < d.rows) :
    cols d r a b ⊆ outElems d ∧ cols d r a b ⊆ qElems d := by
  constructor <;> rintro _ ⟨c, -, -, hc, rfl⟩ <;> exact ⟨r, c, hr, hc, rfl⟩

/-- Row `r`'s scales lie in `s`'s element set. -/
theorem srow_sub {d : Inst} {r : Nat} (hr : r < d.rows) : srow d r ⊆ sElems d := by
  rintro _ ⟨g, hg, rfl⟩; exact ⟨r, g, hr, hg, rfl⟩

/-- A program's columns are a part of its row. -/
theorem cols_mono {d : Inst} {r a b a' b' : Nat} (ha : a' ≤ a) (hb : b ≤ b') :
    cols d r a b ⊆ cols d r a' b' := by
  rintro _ ⟨c, h1, h2, h3, rfl⟩; exact ⟨c, by omega, by omega, h3, rfl⟩

/-- Every column range of row `r` is a part of the row. -/
theorem cols_sub_row {d : Inst} {r a b : Nat} : cols d r a b ⊆ cols d r 0 d.HIDDEN := by
  rintro _ ⟨c, -, -, h3, rfl⟩; exact ⟨c, Nat.zero_le _, h3, h3, rfl⟩

/-- Two column ranges that do not overlap give disjoint index sets. -/
theorem cols_disjoint {d : Inst} {r a b a' b' : Nat} (h : b ≤ a') :
    Disjoint (cols d r a b) (cols d r a' b') := by
  rw [Set.disjoint_left]
  rintro _ ⟨c, -, h2, -, rfl⟩ ⟨c', h1', -, -, h⟩
  omega

/-- Two rows give disjoint index sets. -/
theorem cols_disjoint_rows {d : Inst} {r r' a b a' b' : Nat} (h : r ≠ r') :
    Disjoint (cols d r a b) (cols d r' a' b') := by
  rw [Set.disjoint_left]
  rintro _ ⟨c, -, -, hc, rfl⟩ ⟨c', -, -, hc', h'⟩
  apply h
  rcases Nat.lt_trichotomy r r' with hl | he | hg
  · have : (r + 1) * d.HIDDEN ≤ r' * d.HIDDEN := Nat.mul_le_mul_right _ hl
    rw [Nat.succ_mul] at this; omega
  · exact he
  · have : (r' + 1) * d.HIDDEN ≤ r * d.HIDDEN := Nat.mul_le_mul_right _ hg
    rw [Nat.succ_mul] at this; omega

/-- Two rows give disjoint scale index sets. -/
theorem srow_disjoint_rows {d : Inst} {r r' : Nat} (h : r ≠ r') : Disjoint (srow d r) (srow d r') := by
  rw [Set.disjoint_left]
  rintro _ ⟨g, hg, rfl⟩ ⟨g', hg', h'⟩
  apply h
  rcases Nat.lt_trichotomy r r' with hl | he | hgt
  · have : (r + 1) * d.NGROUPS ≤ r' * d.NGROUPS := Nat.mul_le_mul_right _ hl
    rw [Nat.succ_mul] at this; omega
  · exact he
  · have : (r' + 1) * d.NGROUPS ≤ r * d.NGROUPS := Nat.mul_le_mul_right _ hgt
    rw [Nat.succ_mul] at this; omega

/-- What a program writes is disjoint from what any program reads. -/
theorem w_r_disjoint {d : Inst} (hd : d.ok) {r r' : Nat} (hr : r < d.rows) (hr' : r' < d.rows) :
    Disjoint (W d r) (R d r') := by
  refine Disjoint.union_right ?_ ?_
  · exact hd.out_q_disj.mono (d.out.elems_mono (cols_sub hr).1) (d.q.elems_mono (cols_sub hr').2)
  · exact hd.out_s_disj.mono (d.out.elems_mono (cols_sub hr).1) (d.s.elems_mono (srow_sub hr'))

end Claims.DequantGroupFp8
