import Claim
import TVA.Proof

/-!
# The proof of `rejection_expand_f32`

Program `r` of the grid is request `r`. It reads only `cu_num_tokens` and `x` (`R`), writes only
its own positions `start_r … cu[r] - 1` of the output (`W d cu r`, the elements `seg d cu r`),
and leaves there, for the request's value `v`, a value `w` with `Rel1`: the replacement when `v`
equals `replace_from`, else `v` itself (`Q`). The running sums make the segments of different
requests disjoint, so `correct_of_safe` composes the programs:

1. the running sums: `start` is nonnegative, nondecreasing, at most `128 · r`;
2. the segments and footprints, and their disjointness;
3. `safe_replaceVal`: line 126 gives `Rel1` (on `float32` the two `int32` conversions are exact,
   `|z| < 2^24`: `ofRat_int_f32`, `eq_ofRat_iff`);
4. `safe_tail`, `safe_program`: one program, walked line by line;
5. `main`: the values of `Post` are read from the initial and the final memory.
-/

namespace Claims.RejectionExpand

open TVA

/-! ## Integer and pointer helpers -/

theorem i32_zero_toInt : (0 : I32).toInt = 0 := IntV.I32.toInt_ofNat (by norm_num)

theorem i32_one_toInt : (1 : I32).toInt = 1 := IntV.I32.toInt_ofNat (by norm_num)

/-- `b.ptr 0 + r` is element `r` of `b`. -/
theorem buf_ptr_add {d' : DType} (b : Buf d') {r : Nat} (hr : r < 2 ^ 31) :
    b.ptr 0 + (IntV.ofNat r : I32) = b.ptr (r : Int) := by
  rw [Ptr.add_int, IntV.I32.toInt_ofNat hr, Buf.ptr_offset, Int.zero_add]

/-- `b.ptr 0 + r - 1` is element `r - 1` of `b`, for `r > 0`. -/
theorem buf_ptr_sub (b : Buf .i32) {r : Nat} (hr0 : 0 < r) (hr : r < 2 ^ 31) :
    b.ptr 0 + (IntV.ofNat r : I32) - (1 : I32) = b.ptr ((r - 1 : Nat) : Int) := by
  have ho : (1 : I32).toInt = 1 := i32_one_toInt
  rw [Ptr.sub_int_of_signed (p := b.ptr 0 + (IntV.ofNat r : I32)) (k := (1 : I32))
    (by rw [ho]; norm_num), ho,
    Ptr.add_int, IntV.I32.toInt_ofNat hr, Ptr.offset_offset, Buf.ptr_offset]
  congr 1
  omega

/-- Element `i` of a valid buffer can be read. -/
theorem buf_read_some {d' : DType} (b : Buf d') {m : Mem} (hv : b.Valid m) {i : Nat}
    (hi : i < b.len) : ∃ v, m.read d' (b.ptr (i : Int)).addr = some v := b.read_some hv hi

/-! ## Floats: an `int32` below `2^24` is exact in `float32` -/

section Itof
open Format

/-- `2^24` is below `float32`'s largest value. -/
private theorem maxVal32_ge : (2 : ℚ) ^ 24 ≤ Format.binary32.maxVal := by
  have h : Format.binary32.maxVal = (2 ^ 24 - 1) * 2 ^ 104 := by
    rw [Format.maxVal_eq]; unfold Format.topSig Format.topExp Format.bias Format.binary32; norm_num
  rw [h]
  calc (2 : ℚ) ^ 24 ≤ (2 ^ 24 - 1) * 2 := by norm_num
    _ ≤ (2 ^ 24 - 1) * 2 ^ 104 :=
        mul_le_mul_of_nonneg_left (le_self_pow₀ (by norm_num) (by norm_num)) (by norm_num)

/-- An integer of magnitude below `2^24` converts to `float32` exactly. -/
theorem ofRat_int_f32 {z : ℤ} (hz : |z| < 2 ^ 24) :
    (FloatV.ofRat (z : ℚ) : F32).isFinite = true ∧ (FloatV.ofRat (z : ℚ) : F32).toRat = z := by
  have hf := Format.binary32_regular
  have hq : |(z : ℚ)| ≤ Format.binary32.maxVal := by
    have : |(z : ℚ)| < 2 ^ 24 := by exact_mod_cast hz
    exact this.le.trans maxVal32_ge
  unfold FloatV.ofRat
  by_cases h0 : (z : ℚ) = 0
  · obtain ⟨h1, h2, h3⟩ := roundRat_zero_spec (f := Format.binary32) (rnd := .rn) (sat := false) (zs := false) hf
    rw [h0]
    refine ⟨?_, ?_⟩
    · unfold FloatV.isFinite; rw [FloatV.pat_ofPat h1]; exact h2
    · rw [FloatV.toRat_ofPat h1, h3]
  obtain ⟨h1, h2, h3⟩ := roundRat_spec hf .rn false false h0 hq
  refine ⟨?_, ?_⟩
  · unfold FloatV.isFinite; rw [FloatV.pat_ofPat h1]; exact h2
  rw [FloatV.toRat_ofPat h1, h3]
  have ha : 0 < |(z : ℚ)| := abs_pos.mpr h0
  have hlog : Int.log 2 |(z : ℚ)| ≤ 23 := by
    have : |(z : ℚ)| < (2 : ℚ) ^ (24 : ℤ) := by exact_mod_cast hz
    have := log_lt_of_lt ha this
    omega
  have hQ : Format.binary32.qexp |(z : ℚ)| ≤ 0 := by
    rw [qexp_eq ha]
    have : Format.binary32.emin = -126 := by decide
    have hm : (Format.binary32.m : ℤ) = 23 := rfl
    rw [this, hm]; omega
  set Q := Format.binary32.qexp |(z : ℚ)| with hQdef
  have hK : |(z : ℚ)| * (2 : ℚ) ^ (-Q) = ((z.natAbs * 2 ^ (-Q).toNat : ℕ) : ℚ) := by
    push_cast
    rw [← zpow_natCast, Int.toNat_of_nonneg (by omega)]
    congr 1
    rw [Nat.cast_natAbs, Int.cast_abs]
  rw [roundSig_exact .rn hK]
  by_cases hneg : (z : ℚ) < 0
  · rw [ite_eq_left hneg, abs_of_neg hneg]; ring
  · rw [ite_eq_right hneg, abs_of_nonneg (not_lt.mp hneg), one_mul]

end Itof

/-- **The ordered `==` of a `float32` with an exact integer** (below `2^24`): true exactly when the
`float32` is finite and equals the integer (`-0` equals `+0`; a NaN and `±∞` equal nothing). -/
theorem eq_ofRat_iff {z : ℤ} (hz : |z| < 2 ^ 24) (v : F32) :
    FloatV.eq v (FloatV.ofRat (z : ℚ)) = true ↔ v.isFinite = true ∧ v.toReal = (z : ℝ) := by
  obtain ⟨hfin, hval⟩ := ofRat_int_f32 hz
  have hnanz : (FloatV.ofRat (z : ℚ) : F32).isNaN = false := (FloatV.isFinite_iff.mp hfin).1
  have hnanz' : Format.binary32.isNaN (FloatV.ofRat (z : ℚ) : F32).pat = false := hnanz
  unfold FloatV.eq
  by_cases hv : v.isNaN = true
  · have hv' : Format.binary32.isNaN v.pat = true := hv
    have hc : Format.binary32.cmp v.pat (FloatV.ofRat (z : ℚ) : F32).pat = none := by
      unfold Format.cmp; simp [hv']
    have hnf : v.isFinite = false := by
      unfold FloatV.isFinite Format.isFinite; simp [hv']
    rw [hc]
    simp [hnf]
  · have hv' : Format.binary32.isNaN v.pat = false := by
      have : v.isNaN = false := by simpa using hv
      exact this
    have hc := Format.cmp_of_not_nan hv' hnanz'
    rw [hc]
    have hz' : Format.binary32.toRat (FloatV.ofRat (z : ℚ) : F32).pat = z := hval
    by_cases hinf : v.isInf = true
    · have hinf' : Format.binary32.isInf v.pat = true := hinf
      have hnf : v.isFinite = false := by
        unfold FloatV.isFinite Format.isFinite; simp [hinf']
      have hr := Format.toRat_of_isInf Format.binary32_regular hinf'
      have hb : Format.binary32.bias = 127 := by decide
      have hne : Format.binary32.toRat v.pat ≠ (z : ℚ) := by
        rw [hr]
        have h24 : |(z : ℚ)| < 2 ^ 24 := by exact_mod_cast hz
        rw [abs_lt] at h24
        have : (2 : ℚ) ^ (Format.binary32.bias + 1) = 2 ^ 128 := by rw [hb]; norm_num
        rw [this]
        split_ifs <;> intro h <;> nlinarith [h24.1, h24.2]
      simp only [hz', hnf]
      simp only [Bool.false_eq_true, false_and, iff_false]
      intro h
      split_ifs at h with h1 h2 <;> simp_all
    · have hinf' : Format.binary32.isInf v.pat = false := by
        have : v.isInf = false := by simpa using hinf
        exact this
      have hf : v.isFinite = true := by
        unfold FloatV.isFinite Format.isFinite; simp [hv', hinf']
      simp only [hf, true_and, hz']
      rw [show v.toReal = ((v.toRat : ℚ) : ℝ) from rfl]
      constructor
      · intro h
        have : Format.binary32.toRat v.pat = z := by
          simp only [beq_iff_eq, Option.some.injEq] at h
          split_ifs at h with h1 h2 <;> simp_all
        have : v.toRat = (z : ℚ) := this
        rw [this]; norm_cast
      · intro h
        have h' : (v.toRat : ℝ) = ((z : ℚ) : ℝ) := by rw [h]; norm_cast
        have h'' : v.toRat = (z : ℚ) := by exact_mod_cast h'
        have h3 : Format.binary32.toRat v.pat = (z : ℚ) := h''
        simp [h3]

/-! ## `Rel1`: the value a request leaves -/

/-- The value `w` that a request leaves, for its value `v` and the arguments `a`, `b` (`replace_from`,
`replace_to`): `b` when `v` equals `a`, else `v` itself (`b = 0` leaves the all-zero bit pattern). -/
def Rel1 (dt : DType) (a b : ℤ) (v w : dt.Val) : Prop :=
  (dtFin v = true ∧ dtReal v = (a : ℝ) →
      (dtFin w = true ∧ dtReal w = (b : ℝ)) ∧ (b = 0 → dtBits w = 0)) ∧
    (¬(dtFin v = true ∧ dtReal v = (a : ℝ)) → w = v)

/-! ## Line 126 -/

/-- Line 126, `src_val = tl.where(src_val == replace_from, replace_to, src_val)`, for the dtype `d`
of `input_ptr`, on the loaded scalar `src_val` and the `int32` scalars `replace_from`,
`replace_to`.

- `float32`: `src_val == replace_from` computes in `float32` (`BinOp.typing? .eq` of a `float32`
  and an `int32` tensor), so `replace_from` is converted first (`sitofp`, `tl.itof`); the `==` is
  the ordered float comparison (`FloatV.eq`). `tl.where` types its values by `whereTyping?`: an
  `int32` and a `float32` give `float32`, so `replace_to` is converted (`tl.itof`); the selection
  is exact.
- `int32`: the `==` of two `int32` scalars, and `tl.where` of two `int32` scalars, no conversion.

Every other dtype is outside the claim (`Inst.ok`); the model leaves the value as it is there. -/
def replaceVal : (d : DType) → d.Val → I32 → I32 → Prog d.Val
  | .f32, src_val, replace_from, replace_to => do
    let replace_from_f : F32 := (← tl.itof (f := .binary32) (Tensor.scalar replace_from)).item
    let cond := FloatV.eq src_val replace_from_f
    let replace_to_f : F32 := (← tl.itof (f := .binary32) (Tensor.scalar replace_to)).item
    pure (tl.where (Tensor.scalar cond) (Tensor.scalar replace_to_f) (Tensor.scalar src_val)).item
  | .i32, src_val, replace_from, replace_to =>
    pure (tl.where (Tensor.scalar (src_val.eq replace_from)) (Tensor.scalar replace_to)
      (Tensor.scalar src_val)).item
  | _, src_val, _, _ => pure src_val

/-- **Line 126** leaves `Rel1`: on `float32` both `int32` conversions are exact (`|z| < 2^24`),
and the selection is the float comparison's; on `int32` it is the integer comparison. -/
theorem safe_replaceVal {α : Type} {E : Env} {R W : Set Int} {Q : α → Mem → Prop} {m : Mem}
    {dt : DType} (hdt : dt = .f32 ∨ dt = .i32) (v : dt.Val) {a b : Int}
    (ha : -2 ^ 31 ≤ a ∧ a < 2 ^ 31) (hb : -2 ^ 31 ≤ b ∧ b < 2 ^ 31)
    (hxa : dt = .f32 → -((2 ^ 24 : ℕ) : ℤ) < a ∧ a < ((2 ^ 24 : ℕ) : ℤ))
    (hxb : dt = .f32 → -((2 ^ 24 : ℕ) : ℤ) < b ∧ b < ((2 ^ 24 : ℕ) : ℤ))
    {k : dt.Val → Prog α}
    (hk : ∀ w, Rel1 dt a b v w → Safe E R W Q m (k w)) :
    Safe E R W Q m (replaceVal dt v (IntV.ofInt a) (IntV.ofInt b) >>= k) := by
  have hai : (IntV.ofInt a : I32).toInt = a := IntV.I32.toInt_ofInt ⟨by omega, by omega⟩
  have hbi : (IntV.ofInt b : I32).toInt = b := IntV.I32.toInt_ofInt ⟨by omega, by omega⟩
  rcases hdt with rfl | rfl
  · obtain ⟨hxa1, hxa2⟩ := hxa rfl
    obtain ⟨hxb1, hxb2⟩ := hxb rfl
    have haa : |a| < 2 ^ 24 := by rw [abs_lt]; push_cast at hxa1 hxa2; constructor <;> linarith
    have hbb : |b| < 2 ^ 24 := by rw [abs_lt]; push_cast at hxb1 hxb2; constructor <;> linarith
    simp only [replaceVal, Prog.bind_eq, Prog.bind_assoc]
    refine safe_itof (f := .binary32) (by decide) fun t ht => ?_
    simp only [Prog.ret_bind, Prog.pure_eq]
    refine safe_itof (f := .binary32) (by decide) fun t2 ht2 => ?_
    have e1 : t.item = (FloatV.ofRat (a : Rat) : F32) := by
      have h := ht ()
      rw [show ((Tensor.scalar (IntV.ofInt a : I32)).get ()).toInt = a from hai] at h
      exact (tl.itofRel_binary32 (z := a) (by
        rw [abs_lt] at haa ⊢; constructor <;> linarith [haa.1, haa.2])).mp h
    have e2 : t2.item = (FloatV.ofRat (b : Rat) : F32) := by
      have h := ht2 ()
      rw [show ((Tensor.scalar (IntV.ofInt b : I32)).get ()).toInt = b from hbi] at h
      exact (tl.itofRel_binary32 (z := b) (by
        rw [abs_lt] at hbb ⊢; constructor <;> linarith [hbb.1, hbb.2])).mp h
    have e : (tl.where (Tensor.scalar (FloatV.eq v t.item)) (Tensor.scalar t2.item)
        (Tensor.scalar v)).item =
        if FloatV.eq v (FloatV.ofRat (a : Rat) : F32) = true then (FloatV.ofRat (b : Rat) : F32) else v := by
      rw [e1, e2]
      rfl
    rw [e]
    refine hk _ ⟨fun hc => ?_, fun hc => ?_⟩
    · have hc' : FloatV.eq v (FloatV.ofRat (a : Rat) : F32) = true :=
        (eq_ofRat_iff haa v).mpr hc
      rw [if_pos hc']
      obtain ⟨hf, hv⟩ := ofRat_int_f32 hbb
      refine ⟨⟨hf, ?_⟩, fun hb0 => ?_⟩
      · show ((FloatV.ofRat (b : ℚ) : F32).toRat : ℝ) = (b : ℝ)
        rw [hv]; norm_cast
      · subst hb0
        simp only [Int.cast_zero, Rat.cast_zero, FloatV.ofRat_zero]
        show (FloatV.ofPat 0 : F32).bits.toNat = 0
        simp [FloatV.ofPat]
    · have hc' : ¬ FloatV.eq v (FloatV.ofRat (a : Rat) : F32) = true := fun h => hc ((eq_ofRat_iff haa v).mp h)
      rw [if_neg hc']
  · have e : (tl.where (Tensor.scalar (v.eq (IntV.ofInt a : I32))) (Tensor.scalar (IntV.ofInt b : I32))
        (Tensor.scalar v)).item =
        if v.toInt = a then (IntV.ofInt b : I32) else v := by
      show (if v.eq (IntV.ofInt a : I32) then (IntV.ofInt b : I32) else v) = _
      rw [IntV.eq_eq, hai]
      simp only [decide_eq_true_eq]
    show Safe E R W Q m (k (tl.where (Tensor.scalar (v.eq (IntV.ofInt a : I32)))
      (Tensor.scalar (IntV.ofInt b : I32)) (Tensor.scalar v)).item)
    rw [e]
    refine hk _ ⟨fun hc => ?_, fun hc => ?_⟩
    · have hc' : v.toInt = a := by
        have := hc.2
        simp only [dtReal] at this
        exact_mod_cast this
      rw [if_pos hc']
      refine ⟨⟨rfl, ?_⟩, fun hb0 => ?_⟩
      · simp only [dtReal]
        rw [hbi]
      · subst hb0
        simp only [dtBits]
        show (IntV.ofInt (0 : ℤ) : I32).bits.toNat = 0
        simp [IntV.ofInt]
    · have hc' : ¬ v.toInt = a := fun h => hc ⟨rfl, by simp only [dtReal]; rw [h]⟩
      rw [if_neg hc']

/-! ## The running sums -/

section Sums

variable {d : Inst} {cu : Nat → I32}

theorem start_succ (r : Nat) : start d cu (r + 1) = (cu r).toInt := by
  unfold start
  rw [if_neg (Nat.succ_ne_zero r)]
  congr 3
  omega

theorem cu_eq (r : Nat) : (cu r).toInt = start d cu r + count d cu r := by
  simp only [count]; ring

/-- The first position of each request is in `[0, 128 · r]`. -/
theorem start_bound (hass : Assumes d cu) : ∀ r, r ≤ d.B →
    0 ≤ start d cu r ∧ start d cu r ≤ 128 * (r : Int)
  | 0, _ => by simp [start]
  | r + 1, h => by
    obtain ⟨h0, h1⟩ := start_bound hass r (by omega)
    obtain ⟨h2, h3⟩ := hass.counts r (by omega)
    rw [start_succ, cu_eq]
    push_cast
    constructor <;> linarith

/-- `start` is nondecreasing up to `B`. -/
theorem start_mono (hass : Assumes d cu) {a : Nat} : ∀ b, a ≤ b → b ≤ d.B →
    start d cu a ≤ start d cu b
  | 0, hab, _ => by
    have : a = 0 := by omega
    subst this; exact le_refl _
  | b + 1, hab, hb => by
    rcases Nat.eq_or_lt_of_le hab with h | h
    · rw [h]
    · have ih := start_mono hass (a := a) b (by omega) (by omega)
      have hn := (hass.counts b (by omega)).1
      rw [start_succ, cu_eq]
      linarith

/-- The end of request `r < B` is at most the total `cu[B-1]`. -/
theorem cu_le_last (hass : Assumes d cu) (hB : 1 ≤ d.B) {r : Nat} (hr : r < d.B) :
    (cu r).toInt ≤ (cu (Int.toNat ((d.B : ℤ) - 1))).toInt := by
  have h1 : (cu r).toInt = start d cu (r + 1) := (start_succ r).symm
  have hB1 : Int.toNat ((d.B : ℤ) - 1) = d.B - 1 := by omega
  have h2 : (cu (Int.toNat ((d.B : ℤ) - 1))).toInt = start d cu (d.B - 1 + 1) := by
    rw [start_succ, hB1]
  rw [h1, h2]
  exact start_mono hass _ (by omega) (by omega)

theorem cu_bound (hass : Assumes d cu) {r : Nat} (hr : r < d.B) :
    0 ≤ (cu r).toInt ∧ (cu r).toInt ≤ 128 * ((r : Int) + 1) := by
  have h := start_bound hass (r + 1) (by omega)
  rw [start_succ] at h
  push_cast at h
  exact h

end Sums

/-! ## Segments and footprints -/

/-- The output positions of request `r`: `start_r ≤ j < cu[r]`. -/
def seg (d : Inst) (cu : Nat → I32) (r : Nat) : Set Nat :=
  {j | start d cu r ≤ (j : Int) ∧ (j : Int) < (cu r).toInt}

/-- Every program may read `cu_num_tokens` and `x` (the elements of the tensors). -/
def R (d : Inst) : Set Int := d.cu.elems (cuElems d) ∪ d.inp.elems (inpElems d)

/-- Program `r` writes its request's positions of the output. -/
def W (d : Inst) (cu : Nat → I32) (r : Nat) : Set Int := d.out.elems (seg d cu r)

/-- What program `r` leaves: each of its positions holds a value `w` with `Rel1` to `x[r]`. -/
def Q (d : Inst) (cu : Nat → I32) (init : Mem) (r : Nat) (m : Mem) : Prop :=
  ∀ j ∈ seg d cu r, ∃ v w, init.read d.dt (d.inp.ptr (r : Int)).addr = some v ∧
    m.read d.dt (d.out.ptr (j : Int)).addr = some w ∧ Rel1 d.dt d.rf d.rt v w

theorem seg_sub_last {d : Inst} {cu : Nat → I32} (hd : d.ok) (hass : Assumes d cu) {r : Nat}
    (hr : r < d.B) : ∀ j ∈ seg d cu r, j < d.N := by
  intro j hj
  have h1 := cu_le_last hass hd.b_pos hr
  have h2 := hass.total
  have h3 := hj.2
  omega

theorem W_sub_out {d : Inst} {cu : Nat → I32} (hd : d.ok) (hass : Assumes d cu) {r : Nat}
    (hr : r < d.B) : W d cu r ⊆ d.out.elems (outElems d) :=
  d.out.elems_mono fun j hj => ⟨j, seg_sub_last hd hass hr j hj, rfl⟩

theorem seg_disjoint {d : Inst} {cu : Nat → I32} (hass : Assumes d cu) {r r' : Nat}
    (hr : r < d.B) (hr' : r' < d.B) (h : r ≠ r') : Disjoint (seg d cu r) (seg d cu r') := by
  wlog hlt : r < r' generalizing r r'
  · exact (this hr' hr (Ne.symm h) (by omega)).symm
  refine Set.disjoint_left.mpr fun j h1 h2 => ?_
  have hm : (cu r).toInt ≤ start d cu r' := by
    rw [← start_succ]
    exact start_mono hass _ (by omega) (by omega)
  have := h1.2
  have := h2.1
  omega

theorem W_disjoint_R {d : Inst} {cu : Nat → I32} (hd : d.ok) (hass : Assumes d cu) {r : Nat}
    (hr : r < d.B) : Disjoint (W d cu r) (R d) :=
  Disjoint.union_right (hd.out_cu_disj.mono_left (W_sub_out hd hass hr))
    (hd.out_inp_disj.mono_left (W_sub_out hd hass hr))

/-- The positions of `seg` are among the elements the spec says the launch writes. -/
theorem seg_sub_writes {d : Inst} {cu : Nat → I32} (hass : Assumes d cu) {r : Nat}
    (hr : r < d.B) : seg d cu r ⊆ outWrites d cu := by
  intro j hj
  obtain ⟨h0, h1⟩ := start_bound hass r (by omega)
  obtain ⟨h2, h3⟩ := hass.counts r hr
  have hc := cu_eq (d := d) (cu := cu) r
  have hj1 := hj.1
  have hj2 := hj.2
  refine ⟨r, j - (Int.toNat (start d cu r)), hr, by omega, by omega, ?_⟩
  simp only [outIdx]
  omega

/-! ## One program -/

/-- Program `r`'s body after `start_idx`. -/
def tail (d : Inst) (r : Nat) (start_idx : I32) : Prog Unit := do
  let end_idx ← tl.load1 (d := .i32) (d.cu.ptr 0 + (IntV.ofNat r : I32))
  let num_tokens := end_idx - start_idx
  let src_val ← tl.load1 (d.inp.ptr 0 + (IntV.ofNat r : I32))
  let src_val ← replaceVal d.dt src_val (IntV.ofInt d.rf) (IntV.ofInt d.rt)
  let offset := tl.arange 0 128
  tl.store (d.out.ptr 0 + start_idx + offset) (bc src_val) (some (offset.ltS num_tokens))

/-- Program `r` of the launch. -/
def prog (d : Inst) (r : Nat) : Prog Unit := do
  let req_idx := (IntV.ofNat r : I32)
  let start_idx : I32 ←
    if req_idx.eq (0 : I32) then
      pure (tl.zeros [] .i32).item
    else
      tl.load1 (d := .i32) (d.cu.ptr 0 + req_idx - (1 : I32))
  tail d r start_idx

theorem body_eq (d : Inst) (hd : d.ok) (c : Ctx) : (model d).body c = prog d (c.pid 0) := by
  obtain ⟨dt, B, N, rf, rt, out, inp, cu⟩ := d
  have hdt := hd.dt_dtype
  simp only at hdt
  rcases hdt with rfl | rfl <;> rfl

/-- The body after `start_idx`, given its value `start`. -/
theorem safe_tail {d : Inst} {cu : Nat → I32} (hd : d.ok) {init : Mem} (hvo : d.out.Valid init)
    (hass : Assumes d cu)
    (hcu : ∀ i0, i0 < d.B → init.read .i32 (d.cu.ptr (cuIdx d i0)).addr = some (cu i0))
    (hvi : d.inp.Valid init) (E : Env) {r : Nat}
    (hr : r < d.B) {start_idx : I32} (hst : start_idx.toInt = start d cu r) :
    Safe E (R d) (W d cu r) (fun _ m => Q d cu init r m) init (tail d r start_idx) := by
  have hr31 : r < 2 ^ 31 := by have := hd.b_le; omega
  have hve : init.read .i32 (d.cu.ptr (r : Int)).addr = some (cu r) := hcu r hr
  have hil : r < d.inp.len := hd.inp_fits r hr
  obtain ⟨sv, hsv⟩ := buf_read_some d.inp hvi hil
  obtain ⟨hs0, hs1⟩ := start_bound hass r (by omega)
  obtain ⟨hn0, hn1⟩ := hass.counts r hr
  have hcb := cu_bound hass hr
  have hBle := hd.b_le
  have hend : (cu r).toInt = start d cu r + count d cu r := cu_eq r
  have hnum : (cu r - start_idx).toInt = count d cu r := by
    have hfit : IntV.SFits 32 ((cu r).toInt - start_idx.toInt) := by
      simp only [IntV.SFits, hend, hst]
      constructor <;> norm_num <;> linarith
    rw [IntV.toInt_sub rfl rfl hfit, hend, hst]
    ring
  unfold tail
  rw [buf_ptr_add d.cu hr31, buf_ptr_add d.inp hr31]
  refine safe_load1 (d := .i32) hve
    (fun x hx => Or.inl (d.cu.span_sub_elems (S := cuElems d) ⟨r, hr, rfl⟩ hx)) ?_
  refine safe_load1 hsv
    (fun x hx => Or.inr (d.inp.span_sub_elems (S := inpElems d) ⟨r, hr, rfl⟩ hx)) ?_
  refine safe_replaceVal hd.dt_dtype sv hd.rf_sint32 hd.rt_sint32 hd.rf_exact hd.rt_exact
    (fun w hw => ?_)
  refine safe_last ?_
  -- the store: lane `i` is element `start_r + i`, enabled when `i < n_r`
  let s0 : Nat := (start d cu r).toNat
  have hs0' : (s0 : Int) = start d cu r := Int.toNat_of_nonneg hs0
  let g : Idx [128] → Nat := fun i => s0 + i.1.val
  let en : Idx [128] → Bool := fun i => decide ((i.1.val : Int) < count d cu r)
  have hl : ∀ i : Fin 128, ((tl.arange 0 128).get (i, ())).toInt = ((i : Nat) : Int) :=
    fun i => IntV.I32.toInt_tl_arange (n := 128) (by norm_num) i
  have hmask : ∀ i, ((tl.arange 0 128).ltS (cu r - start_idx)).get i = en i := by
    rintro ⟨i, ⟨⟩⟩
    show IntV.lt ((tl.arange 0 128).get (i, ())) (cu r - start_idx) = en (i, ())
    rw [IntV.lt_eq, hnum, hl i]
  have hptr : ∀ i, en i = true →
      (d.out.ptr 0 + start_idx + tl.arange 0 128).get i = d.out.ptr (g i : Int) := by
    rintro ⟨i, ⟨⟩⟩ _
    show (d.out.ptr 0 + start_idx).offset (((tl.arange 0 128).get (i, ())).toInt) = _
    rw [Ptr.add_int, Buf.ptr_offset, Buf.ptr_offset, hl i, hst]
    simp only [g]
    push_cast
    rw [hs0']
    ring_nf
  have hseg : ∀ i, en i = true → g i ∈ seg d cu r := by
    intro i hi
    simp only [en, decide_eq_true_eq] at hi
    refine ⟨?_, ?_⟩
    · simp only [g]; push_cast; rw [hs0']; omega
    · have hc := cu_eq (d := d) (cu := cu) r
      simp only [g]; push_cast; rw [hs0']; omega
  have himg : Buf.img g en ⊆ seg d cu r := by
    rintro _ ⟨i, hi, rfl⟩; exact hseg i hi
  refine safe_store_buf d.out (Buf.addrs_of_get d.out hmask hptr)
    (fun i hi => hd.out_fits _ (seg_sub_last hd hass hr _ (hseg i hi))) ?_ hvo
    (d.out.elems_mono himg)
    fun m' hm' _ _ => safe_ret ?_
  · rintro ⟨i, ⟨⟩⟩ ⟨j, ⟨⟩⟩ _ _ h
    have h2 : s0 + (i : Nat) = s0 + (j : Nat) := h
    exact Prod.ext (Fin.ext (by dsimp only; omega)) rfl
  · intro j hj
    obtain ⟨hj1, hj2⟩ := hj
    have hjs : s0 ≤ j := by omega
    have hjl : j - s0 < 128 := by have hc := cu_eq (d := d) (cu := cu) r; omega
    let i : Idx [128] := (⟨j - s0, hjl⟩, ())
    have hgi : g i = j := by simp only [g, i]; omega
    have hei : en i = true := by
      simp only [en, i, decide_eq_true_eq]
      have hc := cu_eq (d := d) (cu := cu) r
      push_cast [Nat.cast_sub hjs]
      omega
    refine ⟨sv, w, hsv, ?_, hw⟩
    have := hm' i hei
    rw [hgi] at this
    exact this

/-- **One program** of the launch, request `r`, is safe from `init`. -/
theorem safe_program {d : Inst} {cu : Nat → I32} (hd : d.ok) {init : Mem}
    (hvo : d.out.Valid init) (hvi : d.inp.Valid init) (hvc : d.cu.Valid init)
    (hass : Assumes d cu)
    (hcu : ∀ i0, i0 < d.B → init.read .i32 (d.cu.ptr (cuIdx d i0)).addr = some (cu i0))
    (E : Env) {r : Nat} (hr : r < d.B) :
    Safe E (R d) (W d cu r) (fun _ m => Q d cu init r m) init (prog d r) := by
  have hr31 : r < 2 ^ 31 := by have := hd.b_le; omega
  unfold prog
  dsimp only
  split
  case isTrue hcond =>
    have hz : (IntV.ofNat r : I32).toInt = (0 : I32).toInt := by
      rw [IntV.eq_eq] at hcond; exact of_decide_eq_true hcond
    rw [IntV.I32.toInt_ofNat hr31, i32_zero_toInt] at hz
    have hr0 : r = 0 := by omega
    have hst : ((tl.zeros [] .i32).item : I32).toInt = start d cu r := by
      rw [hr0]
      have h0 : ((IntV.ofNat 0 : I32).toInt) = (0 : Int) := IntV.I32.toInt_ofNat (by norm_num)
      have h1 : start d cu 0 = 0 := by simp [start]
      rw [h1]
      simp [tl.zeros, Tensor.full, Tensor.item, DType.ofBits] at h0 ⊢
    exact safe_tail hd hvo hass hcu hvi E hr hst
  case isFalse hne =>
    have hr0 : 0 < r := by
      rcases Nat.eq_zero_or_pos r with h | h
      · subst h; exact absurd rfl hne
      · exact h
    have hrne : r ≠ 0 := by omega
    have h1 : r - 1 < d.B := by omega
    have hv : init.read .i32 (d.cu.ptr ((r - 1 : Nat) : Int)).addr = some (cu (r - 1)) :=
      hcu (r - 1) h1
    have hstart : (cu (r - 1)).toInt = start d cu r := by
      have := start_succ (d := d) (cu := cu) (r - 1)
      rw [show r - 1 + 1 = r by omega] at this
      exact this.symm
    rw [buf_ptr_sub d.cu hr0 hr31]
    exact safe_load1 (d := .i32) hv
      (fun x hx => Or.inl (d.cu.span_sub_elems (S := cuElems d) ⟨r - 1, h1, rfl⟩ hx))
      (safe_tail hd hvo hass hcu hvi E hr hstart)

/-! ## The launch -/

theorem launch_size (d : Inst) : (launch d).size = d.B := Launch.size_grid1 _ _ _

theorem launch_pid (d : Inst) (i : Fin (launch d).size) : ((launch d).ctx i).pid 0 = (i : Nat) := by
  have hi : (i : Nat) < d.B := lt_of_lt_of_eq i.isLt (launch_size d)
  simp [Launch.ctx, launch, Launch.grid1, Nat.mod_eq_of_lt hi]

theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid :=
  Launch.valid_grid1 hd.grid_x hd.blocks

/-- A byte of element `j` of a buffer that lies in the footprint of the elements `S` puts `j`
in `S`. -/
theorem mem_of_span_elems {d' : DType} (b : Buf d') {S : Set Nat} {j : Nat} {z : Int}
    (hz : z ∈ Mem.span d' (b.ptr (j : Int)).addr) (h : z ∈ b.elems S) : j ∈ S := by
  obtain ⟨j', hj', hz'⟩ := h
  by_contra hjS
  have hne : (j : Int) ≠ (j' : Int) := by
    intro h; apply hjS; have : j = j' := by exact_mod_cast h
    rw [this]; exact hj'
  exact Set.disjoint_left.mp (b.span_disjoint hne) hz hz'

/-- **The claim.** Each program is safe on its own segment (`safe_program`); the segments are
disjoint from each other and from the inputs, and together they give `Post`. -/
theorem main : claim.Holds := by
  intro P _ (d : Inst) hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  obtain ⟨hvo, hvi, hvc, cu, hcu, hass⟩ := hpre
  have hlt : ∀ i : Fin (launch d).size, (i : Nat) < d.B := fun i => lt_of_lt_of_eq i.isLt (launch_size d)
  refine correct_of_safe (fun _ => R d) (fun i => W d cu i) (fun i m => Q d cu init i m)
    (launch_valid hd) (fun i => ?_) ?_ ?_ ?_
  · rw [body_eq d hd, launch_pid]
    exact safe_program hd hvo hvi hvc hass hcu _ (hlt i)
  · intro i j hij
    have hij' : (i : Nat) ≠ j := fun h => hij (Fin.ext h)
    exact Disjoint.union_right (W_disjoint_R hd hass (hlt i))
      (d.out.elems_disjoint (seg_disjoint hass (hlt i) (hlt j) hij'))
  · intro i
    exact (W_disjoint_R hd hass (hlt i)).symm
  · intro fin hloc hfr
    -- what each program left, read in the final memory
    have hfinal : ∀ r, r < d.B → ∀ j ∈ seg d cu r, ∃ v w,
        init.read d.dt (d.inp.ptr (r : Int)).addr = some v ∧
        fin.read d.dt (d.out.ptr (j : Int)).addr = some w ∧ Rel1 d.dt d.rf d.rt v w := by
      intro r hr j hjs
      obtain ⟨m, hQ, hagree⟩ := hloc ⟨r, by rw [launch_size]; exact hr⟩
      obtain ⟨v, w, hv, hm, hrel⟩ := hQ j hjs
      refine ⟨v, w, hv, ?_, hrel⟩
      rw [Mem.read_congr fun x hx => hagree x (Or.inr (d.out.span_sub_elems hjs hx))]
      exact hm
    -- the final values of the output: every element `j < N` reads as some value
    have hrd : ∀ j, j < d.N → ∃ w, fin.read d.dt (d.out.ptr (j : Int)).addr = some w := by
      intro j hj
      by_cases hs : ∃ r, ∃ hr : r < d.B, j ∈ seg d cu r
      · obtain ⟨r, hr, hjs⟩ := hs
        obtain ⟨v, w, -, hm, -⟩ := hfinal r hr j hjs
        exact ⟨w, hm⟩
      · push_neg at hs
        obtain ⟨v, hv⟩ := buf_read_some d.out hvo (hd.out_fits j hj)
        refine ⟨v, ?_⟩
        rw [Mem.read_congr fun x hx => hfr x (fun i hzi => hs i (hlt i)
          (mem_of_span_elems d.out hx hzi))]
        exact hv
    choose! ov hov using hrd
    -- the initial values of `x`
    have hrdi : ∀ i, i < d.B → ∃ v, init.read d.dt (d.inp.ptr (i : Int)).addr = some v :=
      fun i hi => buf_read_some d.inp hvi (hd.inp_fits i hi)
    choose! iv hiv using hrdi
    refine ⟨ov, iv, cu, fun i hi => hov i hi, fun i hi => hiv i hi, hcu, ⟨?_⟩, ?_⟩
    · intro r hr j hj1 hj2
      obtain ⟨hs0, -⟩ := start_bound hass r (by omega)
      obtain ⟨hc0, -⟩ := cu_bound hass hr
      have hjs : j ∈ seg d cu r := ⟨by omega, by omega⟩
      obtain ⟨v, w, hv, hm, hrel⟩ := hfinal r hr j hjs
      have hvv : v = iv r := Option.some.inj (hv.symm.trans (hiv r hr))
      have hww : ov j = w := Option.some.inj
        ((hov j (seg_sub_last hd hass hr j hjs)).symm.trans hm)
      subst hvv; rw [hww]
      by_cases h : repl d iv r
      · rw [if_pos h]; exact hrel.1 h
      · rw [if_neg h]; exact hrel.2 h
    · intro z hz
      exact hfr z fun i hzi => hz (d.out.elems_mono (seg_sub_writes hass (hlt i)) hzi)

end Claims.RejectionExpand
