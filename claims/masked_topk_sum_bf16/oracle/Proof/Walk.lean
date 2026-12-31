import Claim
import TVA.Proof
import Proof.Defs
import Proof.Math

/-!
# `masked_topk_sum_bf16`: one program, walked line by line

Program `(t, b)` (`program_id(0) = t`, the token; `program_id(1) = b`, the block of columns
`b·1024 + i`, `i < 1024`) reads the token's `topk` ids and its slots' rows on its columns, and
writes the token's output row on its columns.

* `cols_val`, `kmask_get`: lane `i` is column `b·1024 + i`, enabled below `K`;
* `safe_slotAdd`: the taken branch of a slot (load, widen, add), for each enabled lane the IEEE
  sum of the accumulator and the widened input, up to NaN payload;
* `safe_step32`, `safe_step64`: one copy of the loop body (load the id, compare it with `0`, the
  branch), keeping the invariant `Inv` (each enabled lane of the accumulator is the `fold` of the
  slots so far, up to NaN payload);
* `safe_chain`: the copies, by induction; `safe_tail`: the rounding to `bfloat16` and the store;
* `safe_prog32`, `safe_prog64`: the whole program, at each `topk_ids` dtype.
-/

namespace Claims.MaskedTopkSum

open TVA

set_option maxHeartbeats 1000000

/-! ## Footprints and the program's post-condition -/

/-- The columns of block `b`: `b·1024 ≤ c < b·1024 + 1024`, `c < K`. -/
def colset (d : Inst) (b : Nat) : Set Nat := {c | b * 1024 ≤ c ∧ c < b * 1024 + 1024 ∧ c < d.K}

/-- Input `inp[t, k, c]` in memory `m`. -/
def xv (d : Inst) (m : Mem) (t k c : Nat) : BF16 :=
  (m.read .bf16 (d.inp.ptr (inpIdx d t k c)).addr).getD default

/-- The id `topk_ids[t, k]` in memory `m`, as an integer. -/
def idv (d : Inst) (m : Mem) (t k : Nat) : ℤ :=
  idx_tInt ((m.read d.idx_t (d.ids.ptr (idsIdx d t k)).addr).getD default)

/-- Slot `k` of token `t` is valid (its id is not negative). -/
def vld (d : Inst) (m : Mem) (t k : Nat) : Bool := decide (0 ≤ idv d m t k)

/-- The ids of token `t`. -/
def idsRow (d : Inst) (t : Nat) : Set Nat := {e | ∃ k, k < d.topk ∧ e = idsIdx d t k}

/-- The rows of token `t`'s slots on the columns of block `b`. -/
def inpTile (d : Inst) (t b : Nat) : Set Nat :=
  {e | ∃ k c, k < d.topk ∧ c ∈ colset d b ∧ e = inpIdx d t k c}

/-- Token `t`'s output row on the columns of block `b`. -/
def outTile (d : Inst) (t b : Nat) : Set Nat := {e | ∃ c, c ∈ colset d b ∧ e = outIdx d t c}

/-- Program `(t, b)` reads the token's ids and its slots' rows on its columns. -/
def Rp (d : Inst) (t b : Nat) : Set Int := d.ids.elems (idsRow d t) ∪ d.inp.elems (inpTile d t b)

/-- Program `(t, b)` writes the token's output row on its columns. -/
def Wp (d : Inst) (t b : Nat) : Set Int := d.out.elems (outTile d t b)

/-- The accumulator after the slots `< j`: each enabled lane is the fold, up to NaN payload. -/
def Inv (d : Inst) (v : Nat → Bool) (m : Mem) (t b j : Nat) (acc : Tensor [1024] F32) : Prop :=
  ∀ i : Idx [1024], b * 1024 + i.1.val < d.K →
    FloatV.NaNEq (acc.get i) (fold v (fun k => xv d m t k (b * 1024 + i.1.val)) j)

/-- After program `(t, b)`: each output element of its tile is, up to NaN payload, the `bfloat16`
rounding of the fold over all `topk` slots of the initial inputs. -/
def Qp (d : Inst) (init : Mem) (t b : Nat) (m : Mem) : Prop :=
  ∀ c ∈ colset d b, ∃ o, m.read .bf16 (d.out.ptr (outIdx d t c)).addr = some o ∧
    FloatV.NaNEq o (FloatV.cvt (fold (vld d init t) (fun k => xv d init t k c) d.topk))

/-! ## Lanes -/

/-- Lane `i` of the columns of program `(·, b)` is column `b·1024 + i`. -/
theorem cols_val {c : Ctx} {b : Nat} (hc : c.pid 1 = b) (hb : b < 2 ^ 20) (i : Idx [1024]) :
    ((cols c).get i).toInt = ((b * 1024 + i.1.val : Nat) : Int) := by
  have hpid : (tl.program_id c 1).toInt = (b : Int) := by
    rw [tl.program_id, hc]; exact IntV.I32.toInt_ofNat (by omega)
  have h1024 : (IntV.ofInt 1024 : I32).toInt = ((1024 : Nat) : Int) :=
    IntV.I32.toInt_ofInt ⟨by norm_num, by norm_num⟩
  have hb1 : b * 1024 < 2 ^ 31 := by omega
  have hmul : (tl.program_id c 1 * (IntV.ofInt 1024 : I32)).toInt = ((b * 1024 : Nat) : Int) :=
    IntV.I32.mul_nat (x := b) (y := 1024) hpid h1024 hb1
  have hb2 : b * 1024 + 1024 ≤ 2 ^ 31 := by omega
  rcases i with ⟨i, ⟨⟩⟩
  exact IntV.I32.toInt_sadd_arange (n := 1024) hmul hb2 i

/-- Lane `i` is enabled exactly when its column is below `K`. -/
theorem kmask_get {c : Ctx} {b K : Nat} {Kv : I32} (hc : c.pid 1 = b) (hb : b < 2 ^ 20)
    (hK : Kv.toInt = K) (i : Idx [1024]) :
    (kmask c Kv).get i = decide (b * 1024 + i.1.val < K) := by
  rw [kmask, Tensor.get_lt, show ((bc Kv : Tensor [1024] I32).get i) = Kv from rfl, IntV.lt_eq,
    cols_val hc hb i, hK]
  simp only [Nat.cast_lt]

/-! ## One slot -/

/-- **The taken branch of slot `j`**: each enabled lane gets the IEEE sum of the accumulator and
the widened input `inp[t, j, c]`, up to NaN payload. -/
theorem safe_slotAdd {E : Env} {R W : Set Int} {α : Type} {Q : α → Mem → Prop} {m : Mem}
    {d : Inst} (hd : d.ok) {t b j : Nat} (ht : t < d.M) (hb : b < 2 ^ 20) (hj : j < d.topk)
    {c : Ctx} (hc : c.pid 1 = b) {Kv : I32} (hK : Kv.toInt = d.K) {base : I64}
    (hbase : base.toInt = ((t * d.topk : Nat) : Int))
    (hv : d.inp.Valid m) (hR : d.inp.elems (inpTile d t b) ⊆ R)
    (acc : Tensor [1024] F32) {k : Tensor [1024] F32 → Prog α}
    (hk : ∀ r : Tensor [1024] F32, (∀ i : Idx [1024], b * 1024 + i.1.val < d.K →
        FloatV.NaNEq (FloatV.add (acc.get i) (FloatV.cvt (xv d m t j (b * 1024 + i.1.val)))) (r.get i)) →
      Safe E R W Q m (k r)) :
    Safe E R W Q m (slotAdd (d.inp.ptr 0) Kv base (cols c) (kmask c Kv) j acc >>= k) := by
  have hM := hd.M_ctx
  have hKd := hd.K_dim
  have htk : d.topk ≤ 10 := by rcases hd.topk_const with h | h | h | h | h | h | h <;> omega
  simp only [slotAdd, bind_assoc]
  rw [safe_convert_iff (y := Tensor.scalar (IntV.cast Kv : I64)) (fun _ _ => ConvRel.iff_cast_i32_i64)]
  have hK64 : (Tensor.scalar (IntV.cast Kv : I64)).item.toInt = ((d.K : Nat) : Int) := by
    show (IntV.cast Kv : I64).toInt = _
    rw [IntV.toInt_cast _ (by norm_num), hK]
  have htt : t * d.topk ≤ 2 ^ 22 * 10 := Nat.mul_le_mul (by omega) htk
  have hrow : (base + (IntV.ofInt (j : Int) : I64)).toInt = ((t * d.topk + j : Nat) : Int) :=
    IntV.I64.add_nat hbase (IntV.I64.toInt_ofInt ⟨by omega, by omega⟩) (by omega)
  have hrk : (t * d.topk + j) * d.K ≤ (2 ^ 22 * 10 + 10) * 2 ^ 17 := Nat.mul_le_mul (by omega) hKd
  have hoff : ((base + (IntV.ofInt (j : Int) : I64)) * (Tensor.scalar (IntV.cast Kv : I64)).item).toInt =
      (((t * d.topk + j) * d.K : Nat) : Int) :=
    IntV.I64.mul_nat hrow hK64 (by omega)
  let g : Idx [1024] → Nat := fun i => inpIdx d t j (b * 1024 + i.1.val)
  let en : Idx [1024] → Bool := fun i => decide (b * 1024 + i.1.val < d.K)
  have hptr : ∀ i, ((d.inp.ptr 0 + ((base + (IntV.ofInt (j : Int) : I64)) *
      (Tensor.scalar (IntV.cast Kv : I64)).item)) + cols c).get i = d.inp.ptr (g i : Int) := by
    intro i
    rw [Tensor.get_ptrAdd, Ptr.add_int, Buf.ptr_offset, Buf.ptr_offset, hoff, cols_val hc hb i]
    congr 1
    simp only [g, inpIdx]; push_cast; ring
  have hmask : ∀ i, (kmask c Kv).get i = en i := fun i => kmask_get hc hb hK i
  have hin : ∀ i, en i = true → g i < d.inp.len := fun i hi =>
    hd.inp_fits t j _ ht hj (by simpa [en] using hi)
  have himg : Buf.img g en ⊆ inpTile d t b := by
    rintro _ ⟨i, hi, rfl⟩
    have := i.1.isLt
    exact ⟨j, b * 1024 + i.1.val, hj, ⟨by omega, by omega, by simpa [en] using hi⟩, rfl⟩
  refine safe_load_buf d.inp (Buf.addrs_of_get d.inp hmask fun i _ => hptr i) hin hv
    ((d.inp.elems_mono himg).trans hR) fun x hx _ => ?_
  refine safe_cvt ⟨Format.bfloat16_std, Format.binary32_std, Or.inl rfl⟩ fun x5 hx5 => ?_
  refine safe_add fun r hr => hk r fun i hi => ?_
  have hxv : x.get i = xv d m t j (b * 1024 + i.1.val) := by
    have h := hx i (by simpa [en] using hi)
    simp only [xv, g] at h ⊢
    rw [h]; rfl
  have h1 := hx5 i
  rw [FloatV.cvtWith_rn, hxv] at h1
  exact (FloatV.NaNEq.add_congr (FloatV.NaNEq.refl _) h1).trans (hr i)

/-- The pointer of id `j` of token `t`: element `t·topk + j` of `topk_ids`. -/
theorem ids_ptr_eq {dt : DType} (ids : Buf dt) {d : Inst} {t j : Nat} (hj : j < 2 ^ 20) {base : I64}
    (hbase : base.toInt = ((t * d.topk : Nat) : Int)) :
    (ids.ptr 0 + base) + (IntV.ofInt (j : Int) : I32) = ids.ptr ((idsIdx d t j : Nat) : Int) := by
  rw [Buf.ptr_zero_add_int ids hbase, Buf.ptr_add_int ids (IntV.I32.toInt_ofInt ⟨by omega, by omega⟩)]
  simp only [idsIdx]; push_cast; ring_nf

/-- **One copy of the loop body with `int32` ids** keeps the invariant. -/
theorem safe_step32 {E : Env} {R W : Set Int} {Q : Unit → Mem → Prop} {m : Mem}
    {d : Inst} (hd : d.ok) {t b j : Nat} (ht : t < d.M) (hb : b < 2 ^ 20) (hj : j < d.topk)
    {c : Ctx} (hc : c.pid 1 = b) {Kv : I32} (hK : Kv.toInt = d.K) {base : I64}
    (hbase : base.toInt = ((t * d.topk : Nat) : Int))
    (ids : Buf .i32) (hlen : idsIdx d t j < ids.len) (hvi : ids.Valid m)
    (hRi : ids.elems (idsRow d t) ⊆ R)
    (hv : d.inp.Valid m) (hR : d.inp.elems (inpTile d t b) ⊆ R)
    (v : Nat → Bool)
    (hvv : ∀ w : I32, m.read .i32 (ids.ptr ((idsIdx d t j : Nat) : Int)).addr = some w →
      decide (0 ≤ w.toInt) = v j)
    (acc : Tensor [1024] F32) (hacc : Inv d v m t b j acc) {cont : Tensor [1024] F32 → Prog Unit}
    (hcont : ∀ acc', Inv d v m t b (j + 1) acc' → Safe E R W Q m (cont acc')) :
    Safe E R W Q m (step32 (ids.ptr 0) (d.inp.ptr 0) Kv base (cols c) (kmask c Kv) j acc cont) := by
  have htk : d.topk ≤ 10 := by rcases hd.topk_const with h | h | h | h | h | h | h <;> omega
  simp only [step32]
  rw [ids_ptr_eq ids (by omega) hbase]
  refine safe_load1_buf ids hlen hvi
    (fun z hz => hRi (ids.span_sub_elems (show idsIdx d t j ∈ idsRow d t from ⟨j, hj, rfl⟩) hz))
    fun w hw => ?_
  have hle : IntV.le (IntV.ofInt 0 : I32) w = v j := by
    rw [IntV.le_eq, IntV.toInt_ofInt_zero]; exact hvv w hw
  by_cases hvj : v j = true
  · rw [ite_eq_left (by rw [hle]; exact hvj)]
    refine safe_slotAdd hd ht hb hj hc hK hbase hv hR acc fun r hr => hcont r fun i hi => ?_
    simp only [fold, hvj, ite_true]
    exact (hr i hi).symm.trans (FloatV.NaNEq.add_congr (hacc i hi) (FloatV.NaNEq.refl _))
  · rw [ite_eq_right (by rw [hle]; exact hvj)]
    refine hcont acc fun i hi => ?_
    have hvj' : v j = false := by simpa using hvj
    simp only [fold, hvj', Bool.false_eq_true, ite_false]
    exact hacc i hi

/-- **One copy of the loop body with `int64` ids** keeps the invariant. -/
theorem safe_step64 {E : Env} {R W : Set Int} {Q : Unit → Mem → Prop} {m : Mem}
    {d : Inst} (hd : d.ok) {t b j : Nat} (ht : t < d.M) (hb : b < 2 ^ 20) (hj : j < d.topk)
    {c : Ctx} (hc : c.pid 1 = b) {Kv : I32} (hK : Kv.toInt = d.K) {base : I64}
    (hbase : base.toInt = ((t * d.topk : Nat) : Int))
    (ids : Buf .i64) (hlen : idsIdx d t j < ids.len) (hvi : ids.Valid m)
    (hRi : ids.elems (idsRow d t) ⊆ R)
    (hv : d.inp.Valid m) (hR : d.inp.elems (inpTile d t b) ⊆ R)
    (v : Nat → Bool)
    (hvv : ∀ w : I64, m.read .i64 (ids.ptr ((idsIdx d t j : Nat) : Int)).addr = some w →
      decide (0 ≤ w.toInt) = v j)
    (acc : Tensor [1024] F32) (hacc : Inv d v m t b j acc) {cont : Tensor [1024] F32 → Prog Unit}
    (hcont : ∀ acc', Inv d v m t b (j + 1) acc' → Safe E R W Q m (cont acc')) :
    Safe E R W Q m (step64 (ids.ptr 0) (d.inp.ptr 0) Kv base (cols c) (kmask c Kv) j acc cont) := by
  have htk : d.topk ≤ 10 := by rcases hd.topk_const with h | h | h | h | h | h | h <;> omega
  simp only [step64]
  rw [ids_ptr_eq ids (by omega) hbase]
  refine safe_load1_buf ids hlen hvi
    (fun z hz => hRi (ids.span_sub_elems (show idsIdx d t j ∈ idsRow d t from ⟨j, hj, rfl⟩) hz))
    fun w hw => ?_
  rw [safe_convert_iff (y := Tensor.scalar (IntV.cast (IntV.ofInt 0 : I32) : I64))
    (fun _ _ => ConvRel.iff_cast_i32_i64)]
  have hle : IntV.le (Tensor.scalar (IntV.cast (IntV.ofInt 0 : I32) : I64)).item w = v j := by
    show IntV.le (IntV.cast (IntV.ofInt 0 : I32) : I64) w = v j
    rw [IntV.le_eq, IntV.toInt_cast _ (by norm_num), IntV.toInt_ofInt_zero]; exact hvv w hw
  by_cases hvj : v j = true
  · rw [ite_eq_left (by rw [hle]; exact hvj)]
    refine safe_slotAdd hd ht hb hj hc hK hbase hv hR acc fun r hr => hcont r fun i hi => ?_
    simp only [fold, hvj, ite_true]
    exact (hr i hi).symm.trans (FloatV.NaNEq.add_congr (hacc i hi) (FloatV.NaNEq.refl _))
  · rw [ite_eq_right (by rw [hle]; exact hvj)]
    refine hcont acc fun i hi => ?_
    have hvj' : v j = false := by simpa using hvj
    simp only [fold, hvj', Bool.false_eq_true, ite_false]
    exact hacc i hi

/-- **The copies of the loop body**, by induction: from an accumulator with the invariant at slot
`j`, the copies for `j, …, N - 1` reach `rest` with the invariant at `N`. -/
theorem safe_chain {E : Env} {R W : Set Int} {Q : Unit → Mem → Prop} {m : Mem}
    {I : Nat → Tensor [1024] F32 → Prop} {N : Nat}
    {step : Nat → Tensor [1024] F32 → (Tensor [1024] F32 → Prog Unit) → Prog Unit}
    {rest : Tensor [1024] F32 → Prog Unit}
    (hstep : ∀ j acc cont, j < N → I j acc →
      (∀ acc', I (j + 1) acc' → Safe E R W Q m (cont acc')) → Safe E R W Q m (step j acc cont))
    (hrest : ∀ acc, I N acc → Safe E R W Q m (rest acc)) :
    ∀ n j acc, j + n = N → I j acc → Safe E R W Q m (chain step rest j n acc)
  | 0, j, acc, h, hI => by
    have : j = N := by omega
    subst this
    exact hrest acc hI
  | n + 1, j, acc, h, hI =>
    hstep j acc _ (by omega) hI fun acc' hI' => safe_chain hstep hrest n (j + 1) acc' (by omega) hI'

/-- **The epilogue**: the accumulator rounded to `bfloat16` and stored to the token's output row
on the program's columns, which then satisfy `Qp`. -/
theorem safe_tail {E : Env} {R : Set Int} {d : Inst} (hd : d.ok) {init : Mem} {t b : Nat}
    (ht : t < d.M) (hb : b < 2 ^ 20) {c : Ctx} (hc : c.pid 1 = b) {Kv : I32} (hK : Kv.toInt = d.K)
    {pid : I64} (hpid : pid.toInt = (t : Int)) (hv : d.out.Valid init)
    (acc : Tensor [1024] F32) (hacc : Inv d (vld d init t) init t b d.topk acc) :
    Safe E R (Wp d t b) (fun _ m => Qp d init t b m) init
      (tail (d.out.ptr 0) Kv pid (cols c) (kmask c Kv) acc) := by
  have hM := hd.M_ctx
  have hKd := hd.K_dim
  simp only [tail]
  rw [safe_convert_iff (y := Tensor.scalar (IntV.cast Kv : I64)) (fun _ _ => ConvRel.iff_cast_i32_i64)]
  have hK64 : (Tensor.scalar (IntV.cast Kv : I64)).item.toInt = ((d.K : Nat) : Int) := by
    show (IntV.cast Kv : I64).toInt = _
    rw [IntV.toInt_cast _ (by norm_num), hK]
  have htk : t * d.K ≤ 2 ^ 22 * 2 ^ 17 := Nat.mul_le_mul (by omega) hKd
  have hoff : (pid * (Tensor.scalar (IntV.cast Kv : I64)).item).toInt = ((t * d.K : Nat) : Int) :=
    IntV.I64.mul_nat hpid hK64 (by omega)
  let g : Idx [1024] → Nat := fun i => outIdx d t (b * 1024 + i.1.val)
  let en : Idx [1024] → Bool := fun i => decide (b * 1024 + i.1.val < d.K)
  have hptr : ∀ i, ((d.out.ptr 0 + (pid * (Tensor.scalar (IntV.cast Kv : I64)).item)) + cols c).get i =
      d.out.ptr (g i : Int) := by
    intro i
    rw [Tensor.get_ptrAdd, Ptr.add_int, Buf.ptr_offset, Buf.ptr_offset, hoff, cols_val hc hb i]
    congr 1
    simp only [g, outIdx]; push_cast; ring
  have hmask : ∀ i, (kmask c Kv).get i = en i := fun i => kmask_get hc hb hK i
  have hin : ∀ i, en i = true → g i < d.out.len := fun i hi =>
    hd.out_fits t _ ht (by simpa [en] using hi)
  have himg : Buf.img g en ⊆ outTile d t b := by
    rintro _ ⟨i, hi, rfl⟩
    have := i.1.isLt
    exact ⟨b * 1024 + i.1.val, ⟨by omega, by omega, by simpa [en] using hi⟩, rfl⟩
  refine safe_cvt ⟨Format.binary32_std, Format.bfloat16_std, Or.inl rfl⟩ fun o ho => ?_
  refine safe_last ?_
  refine safe_store_buf d.out (Buf.addrs_of_get d.out hmask fun i _ => hptr i) hin ?_ hv
    (d.out.elems_mono himg) fun m' hm' _ _ => safe_ret ?_
  · intro i j _ _ h
    rcases i with ⟨i, ⟨⟩⟩; rcases j with ⟨j, ⟨⟩⟩
    change t * d.K + (b * 1024 + i.val) = t * d.K + (b * 1024 + j.val) at h
    exact Prod.ext (Fin.ext (show i.val = j.val by omega)) rfl
  · rintro col ⟨h1, h2, h3⟩
    let i : Idx [1024] := (⟨col - b * 1024, by omega⟩, ())
    have hci : b * 1024 + i.1.val = col := by simp only [i]; omega
    have hei : en i = true := by simp only [en, decide_eq_true_eq]; omega
    refine ⟨o.get i, ?_, ?_⟩
    · have := hm' i hei
      simp only [g] at this
      rwa [hci] at this
    · have ha := hacc i (by omega)
      rw [hci] at ha
      exact (ho i).symm.trans (FloatV.NaNEq.cvtWith_congr .rn ha)

/-- The zero accumulator is the empty fold. -/
theorem inv_zero (d : Inst) (v : Nat → Bool) (m : Mem) (t b : Nat) :
    Inv d v m t b 0 (tl.zeros [1024] .f32) := fun _ _ => FloatV.NaNEq.refl _

/-- Program `(t, b)` is in the grid: the bounds the walk needs. -/
structure InGrid (d : Inst) (c : Ctx) (t b : Nat) : Prop where
  pid0 : c.pid 0 = t
  pid1 : c.pid 1 = b
  t_lt : t < d.M
  b_lt : b < (d.K + 1024 - 1) / 1024

theorem InGrid.b_small {d : Inst} (hd : d.ok) {c : Ctx} {t b : Nat} (h : InGrid d c t b) : b < 2 ^ 20 := by
  have := h.b_lt; have := hd.K_dim
  have : (d.K + 1024 - 1) / 1024 ≤ 2 ^ 20 := Nat.div_le_of_le_mul (by omega)
  omega

/-- The widened `program_id(0)`, and `base = pid_m * topk`. -/
theorem pid_vals {d : Inst} (hd : d.ok) {c : Ctx} {t b : Nat} (h : InGrid d c t b) :
    (IntV.cast (tl.program_id c 0) : I64).toInt = (t : Int) ∧
      ((IntV.cast (tl.program_id c 0) : I64) * (IntV.ofInt (d.topk : Int) : I64)).toInt =
        ((t * d.topk : Nat) : Int) := by
  have hM := hd.M_ctx
  have htk : d.topk ≤ 10 := by rcases hd.topk_const with h | h | h | h | h | h | h <;> omega
  have h1 : (IntV.cast (tl.program_id c 0) : I64).toInt = (t : Int) := by
    rw [IntV.toInt_cast _ (by norm_num), tl.program_id, h.pid0]
    exact IntV.I32.toInt_ofNat (by have := h.t_lt; omega)
  refine ⟨h1, IntV.I64.mul_nat h1 (IntV.I64.toInt_ofInt ⟨by omega, by omega⟩) ?_⟩
  have := h.t_lt
  have : t * d.topk ≤ 2 ^ 22 * 10 := Nat.mul_le_mul (by omega) htk
  omega

/-- **One program with `int32` ids.** -/
theorem safe_prog32 {E : Env} {d : Inst} (hd : d.ok) (hdt : d.idx_t = .i32) {init : Mem}
    (hpre : Pre d init) {c : Ctx} {t b : Nat} (hg : InGrid d c t b) :
    Safe E (Rp d t b) (Wp d t b) (fun _ m => Qp d init t b m) init ((model d).body c) := by
  have hb := hg.b_small hd
  obtain ⟨hp1, hp2⟩ := pid_vals hd hg
  have hK : (IntV.ofNat d.K : I32).toInt = d.K := IntV.I32.toInt_ofNat hd.K_int32
  obtain ⟨M, K, topk, idx_t, ids, inp, out⟩ := d
  simp only at hdt
  subst hdt
  obtain ⟨hvi, hvx, hvo⟩ := hpre
  let D : Inst := ⟨M, K, topk, .i32, ids, inp, out⟩
  rw [model, model_body32 topk hd.topk_const]
  simp only [body32]
  rw [safe_convert_iff (y := Tensor.scalar (IntV.cast (tl.program_id c 0) : I64))
    (fun _ _ => ConvRel.iff_cast_i32_i64)]
  refine safe_chain (I := Inv D (vld D init t) init t b) (N := topk) ?_ ?_ topk 0 _ (by omega)
    (inv_zero D _ _ _ _)
  · intro j acc cont hj hI hcont
    refine safe_step32 hd hg.t_lt hb hj hg.pid1 hK hp2 ids (hd.ids_fits t j hg.t_lt hj) hvi
      (fun z hz => Or.inl hz) hvx (fun z hz => Or.inr hz) _ (fun w hw => ?_) acc hI hcont
    have e : idv D init t j = w.toInt := by
      unfold idv; simp only [D]; rw [hw]; rfl
    simp only [vld, e]
  · intro acc hI
    exact safe_tail hd hg.t_lt hb hg.pid1 hK hp1 hvo acc hI

/-- **One program with `int64` ids.** -/
theorem safe_prog64 {E : Env} {d : Inst} (hd : d.ok) (hdt : d.idx_t = .i64) {init : Mem}
    (hpre : Pre d init) {c : Ctx} {t b : Nat} (hg : InGrid d c t b) :
    Safe E (Rp d t b) (Wp d t b) (fun _ m => Qp d init t b m) init ((model d).body c) := by
  have hb := hg.b_small hd
  obtain ⟨hp1, hp2⟩ := pid_vals hd hg
  have hK : (IntV.ofNat d.K : I32).toInt = d.K := IntV.I32.toInt_ofNat hd.K_int32
  obtain ⟨M, K, topk, idx_t, ids, inp, out⟩ := d
  simp only at hdt
  subst hdt
  obtain ⟨hvi, hvx, hvo⟩ := hpre
  let D : Inst := ⟨M, K, topk, .i64, ids, inp, out⟩
  rw [model, model_body64 topk hd.topk_const]
  simp only [body64]
  rw [safe_convert_iff (y := Tensor.scalar (IntV.cast (tl.program_id c 0) : I64))
    (fun _ _ => ConvRel.iff_cast_i32_i64)]
  refine safe_chain (I := Inv D (vld D init t) init t b) (N := topk) ?_ ?_ topk 0 _ (by omega)
    (inv_zero D _ _ _ _)
  · intro j acc cont hj hI hcont
    refine safe_step64 hd hg.t_lt hb hj hg.pid1 hK hp2 ids (hd.ids_fits t j hg.t_lt hj) hvi
      (fun z hz => Or.inl hz) hvx (fun z hz => Or.inr hz) _ (fun w hw => ?_) acc hI hcont
    have e : idv D init t j = w.toInt := by
      unfold idv; simp only [D]; rw [hw]; rfl
    simp only [vld, e]
  · intro acc hI
    exact safe_tail hd hg.t_lt hb hg.pid1 hK hp1 hvo acc hI

end Claims.MaskedTopkSum
