import Claim
import TVA.Proof
import Proof.Lane

/-!
# `sigmoid_gate_mul_bf16`: the `Safe` walk of one program

Program `t` of the grid `(N,)` handles row `t`: it reads `gate[t]` and row `t` of `x`, and writes
row `t` of `out`. Lane `l` of its block `[BLOCK_SIZE]` is column `l`, enabled when `l < D`.

This file gives the grid facts, the index arithmetic (`row * hidden_dim` is an `int32` product,
exact since `t·D ≤ (N - 1)·D < 2^31`: `rows_lt`), the `Buf.Addrs` facts of the row's load and
store, the footprints `R`, `W` and their disjointness, and `safe_program`: the walk of the body,
from the scalar load of the gate through `tl.sigmoid`'s four steps to the store, whose stored
values satisfy `YOk` by `lane`.
-/

namespace Claims.SigmoidGateMul

open TVA

/-! ## The grid -/

/-- The launch has one program per row. -/
theorem launch_size (d : Inst) : (launch d).size = d.N := Launch.size_grid1 _ _ _

/-- Program `i` of the launch has `program_id(0) = i`. -/
theorem launch_pid (d : Inst) (i : Fin (launch d).size) : ((launch d).ctx i).pid 0 = i := by
  have hi : (i : Nat) < d.N := lt_of_lt_of_eq i.isLt (launch_size d)
  simp [Launch.ctx, launch, Launch.grid1, Nat.mod_eq_of_lt hi]

/-- The launch is valid: fewer than `2^31` programs and the block `[BLOCK_SIZE]` a power of two
within `2^20` elements. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid :=
  Launch.valid_grid1 hd.grid_x hd.blocks

/-- A program's index is a row. -/
theorem fin_lt {d : Inst} (i : Fin (launch d).size) : i.val < d.N :=
  lt_of_lt_of_eq i.isLt (launch_size d)

/-! ## Lanes and indices -/

/-- Lane `l` is enabled: its column is below `D`. -/
def en (d : Inst) (l : Idx [d.B]) : Bool := decide (l.1.val < d.D)

/-- The element of row `t` lane `l` touches (in `x` and in `out`). -/
def gR (d : Inst) (t : Nat) (l : Idx [d.B]) : Nat := t * d.D + l.1.val

/-- The lane of column `j`. -/
def lane_of (d : Inst) (j : Nat) (h : j < d.B) : Idx [d.B] := (⟨j, h⟩, ())

theorem lt_of_en {d : Inst} {l : Idx [d.B]} (h : en d l = true) : l.1.val < d.D :=
  of_decide_eq_true h

/-- `BLOCK_SIZE < 2^18`. -/
theorem b_lt18 {d : Inst} (hd : d.ok) : d.B < 2 ^ 18 := by
  have h1 := hd.b_lt; have h2 := hd.d_range.2; omega

/-- `t·D < 2^31` for a row `t < N`: `rows_lt`. -/
theorem row_fit {d : Inst} (hd : d.ok) {t : Nat} (ht : t < d.N) : t * d.D < 2 ^ 31 := by
  have h := hd.rows_lt
  have h1 : ((t * d.D : Nat) : Int) ≤ ((d.N : Int) - 1) * (d.D : Int) := by
    push_cast
    exact mul_le_mul_of_nonneg_right (by omega) (by positivity)
  have : ((t * d.D : Nat) : Int) < ((2 ^ 31 : Nat) : Int) := lt_of_le_of_lt h1 h
  exact_mod_cast this

/-- `b.ptr 0 + r` (an `int32` `r < 2^31`) is element `r` of `b`. -/
theorem buf_ptr_add {d' : DType} (b : Buf d') {r : Nat} (hr : r < 2 ^ 31) :
    b.ptr 0 + (IntV.ofNat r : I32) = b.ptr (r : Int) := by
  rw [Ptr.add_int, IntV.I32.toInt_ofNat hr, Buf.ptr_offset, Int.zero_add]

/-- Lane `l` of `tl.arange(0, BLOCK_SIZE)` has value `l`. -/
theorem arange_get {d : Inst} (hd : d.ok) (l : Idx [d.B]) :
    ((tl.arange 0 d.B).get l).toInt = (l.1.val : Int) := by
  rcases l with ⟨l, ⟨⟩⟩
  exact IntV.I32.toInt_tl_arange (n := d.B) (by have := b_lt18 hd; omega) l

/-- The mask `offs < hidden_dim` is `en`. -/
theorem mask_get {d : Inst} (hd : d.ok) (l : Idx [d.B]) :
    (Tensor.lt (tl.arange 0 d.B) (bc (IntV.ofNat d.D : I32) : Tensor [d.B] I32)).get l = en d l := by
  rw [Tensor.get_lt, Tensor.get_full, IntV.lt_eq, arange_get hd l,
    IntV.I32.toInt_ofNat (lt_of_le_of_lt hd.d_range.2 (by norm_num))]
  simp only [en, Nat.cast_lt]

/-- `row * hidden_dim` in `int32` has its exact value `t·D`. -/
theorem rowD_toInt {d : Inst} (hd : d.ok) {t : Nat} (ht : t < d.N) :
    ((IntV.ofNat t : I32) * (IntV.ofNat d.D : I32)).toInt = ((t * d.D : Nat) : Int) :=
  IntV.mul_nat (IntV.I32.toInt_ofNat (by have := hd.grid_x; omega))
    (IntV.I32.toInt_ofNat (lt_of_le_of_lt hd.d_range.2 (by norm_num))) (row_fit hd ht)

/-- The addresses of the load of row `t` of `x`. -/
theorem addrs_x {d : Inst} (hd : d.ok) {t : Nat} (ht : t < d.N) :
    d.x.Addrs (tl.addrs (d.x.ptr 0 + (IntV.ofNat t : I32) * (IntV.ofNat d.D : I32) + tl.arange 0 d.B)
      (some (Tensor.lt (tl.arange 0 d.B) (bc (IntV.ofNat d.D : I32) : Tensor [d.B] I32))))
      (gR d t) (en d) := by
  refine Buf.addrs_of_get d.x (fun p => mask_get hd p) (fun p _ => ?_)
  rw [Tensor.get_ptrAdd, Ptr.add_int, Buf.ptr_offset, Buf.ptr_offset, rowD_toInt hd ht, arange_get hd p]
  simp only [gR]
  congr 1; push_cast; ring

/-- The addresses of the store of row `t` of `out`. -/
theorem addrs_out {d : Inst} (hd : d.ok) {t : Nat} (ht : t < d.N) :
    d.out.Addrs (tl.addrs (d.out.ptr 0 + (IntV.ofNat t : I32) * (IntV.ofNat d.D : I32) + tl.arange 0 d.B)
      (some (Tensor.lt (tl.arange 0 d.B) (bc (IntV.ofNat d.D : I32) : Tensor [d.B] I32))))
      (gR d t) (en d) := by
  refine Buf.addrs_of_get d.out (fun p => mask_get hd p) (fun p _ => ?_)
  rw [Tensor.get_ptrAdd, Ptr.add_int, Buf.ptr_offset, Buf.ptr_offset, rowD_toInt hd ht, arange_get hd p]
  simp only [gR]
  congr 1; push_cast; ring

/-- The element of an enabled lane is inside `x`. -/
theorem gX_lt {d : Inst} (hd : d.ok) {t : Nat} (ht : t < d.N) :
    ∀ l, en d l = true → gR d t l < d.x.len :=
  fun _l hl => hd.x_fits t _ ht (lt_of_en hl)

/-- The element of an enabled lane is inside `out`. -/
theorem gO_lt {d : Inst} (hd : d.ok) {t : Nat} (ht : t < d.N) :
    ∀ l, en d l = true → gR d t l < d.out.len :=
  fun _l hl => hd.out_fits t _ ht (lt_of_en hl)

/-- Distinct enabled lanes write distinct elements. -/
theorem gR_inj {d : Inst} (t : Nat) :
    ∀ l l', en d l = true → en d l' = true → gR d t l = gR d t l' → l = l' := by
  rintro ⟨l, ⟨⟩⟩ ⟨l', ⟨⟩⟩ _ _ h
  simp only [gR] at h
  have : l = l' := Fin.ext (by omega)
  subst this; rfl

/-! ## Footprints -/

/-- The elements of row `t` (of `x`, or of `out`). -/
def rowE (d : Inst) (t : Nat) : Set Nat := {k | t * d.D ≤ k ∧ k < t * d.D + d.D}

/-- The bytes program `i` reads: `gate[i]` and row `i` of `x`. -/
def R (d : Inst) (i : Fin (launch d).size) : Set Int :=
  d.gate.elems {i.val} ∪ d.x.elems (rowE d i.val)

/-- The bytes program `i` writes: row `i` of `out`. -/
def W (d : Inst) (i : Fin (launch d).size) : Set Int := d.out.elems (rowE d i.val)

/-- The row's load touches row `t`. -/
theorem img_sub (d : Inst) (t : Nat) : Buf.img (gR d t) (en d) ⊆ rowE d t := by
  rintro k ⟨l, hl, rfl⟩
  have := lt_of_en hl
  simp only [rowE, gR, Set.mem_ofPred_eq]; omega

/-- The store writes exactly row `t`. -/
theorem img_eq (d : Inst) (t : Nat) (hd : d.ok) : Buf.img (gR d t) (en d) = rowE d t := by
  ext k
  constructor
  · intro h; exact img_sub d t h
  · rintro ⟨h1, h2⟩
    have hb := hd.d_le_b
    refine ⟨lane_of d (k - t * d.D) (by omega), ?_, ?_⟩
    · exact decide_eq_true (show k - t * d.D < d.D by omega)
    · simp only [gR, lane_of]; omega

/-- Row `t` lies in the elements of `x` (and of `out`). -/
theorem rowE_x {d : Inst} {t : Nat} (ht : t < d.N) : rowE d t ⊆ xElems d := by
  rintro k ⟨h1, h2⟩
  exact ⟨t, k - t * d.D, ht, by omega, by simp only [xIdx]; omega⟩

theorem rowE_out {d : Inst} {t : Nat} (ht : t < d.N) : rowE d t ⊆ outElems d := by
  rintro k ⟨h1, h2⟩
  exact ⟨t, k - t * d.D, ht, by omega, by simp only [outIdx]; omega⟩

theorem gate_sub {d : Inst} {t : Nat} (ht : t < d.N) : ({t} : Set Nat) ⊆ gateElems d := by
  rintro k rfl
  exact ⟨k, ht, rfl⟩

/-- Distinct rows are disjoint. -/
theorem rowE_disjoint {d : Inst} {s t : Nat} (h : s ≠ t) : Disjoint (rowE d s) (rowE d t) := by
  have key : ∀ a b : Nat, a < b → ∀ k, k ∈ rowE d a → k ∉ rowE d b := by
    rintro a b hab k ⟨_, h2⟩ ⟨h3, _⟩
    have := Nat.mul_le_mul_right d.D (Nat.succ_le_of_lt hab)
    rw [Nat.succ_mul] at this; omega
  rw [Set.disjoint_left]
  intro k hs ht
  rcases Nat.lt_or_gt_of_ne h with h' | h'
  · exact key s t h' k hs ht
  · exact key t s h' k ht hs

/-- What program `i` writes is disjoint from what any program `j` reads. -/
theorem hWR {d : Inst} (hd : d.ok) (i j : Fin (launch d).size) : Disjoint (W d i) (R d j) :=
  Disjoint.union_right
    (hd.out_gate_disj.mono (Buf.elems_mono _ (rowE_out (fin_lt i))) (Buf.elems_mono _ (gate_sub (fin_lt j))))
    (hd.out_x_disj.mono (Buf.elems_mono _ (rowE_out (fin_lt i))) (Buf.elems_mono _ (rowE_x (fin_lt j))))

/-- What program `i` writes is disjoint from what any other program `j` reads or writes. -/
theorem hdisj {d : Inst} (hd : d.ok) (i j : Fin (launch d).size) (hij : i ≠ j) :
    Disjoint (W d i) (R d j ∪ W d j) := by
  have hij' : i.val ≠ j.val := fun h => hij (Fin.ext h)
  exact Disjoint.union_right (hWR hd i j) (Buf.elems_disjoint _ (rowE_disjoint hij'))

/-- A program does not read what it writes. -/
theorem hRW {d : Inst} (hd : d.ok) (i : Fin (launch d).size) : Disjoint (R d i) (W d i) :=
  (hWR hd i i).symm

/-- A byte outside the written elements of `out` is in no program's write footprint. -/
theorem not_mem_W {d : Inst} {z : Int} (hz : z ∉ d.out.elems (outElems d)) (i : Fin (launch d).size) :
    z ∉ W d i := fun h => hz (Buf.elems_mono _ (rowE_out (fin_lt i)) h)

/-! ## The walk -/

/-- What program `t` leaves in memory `m`: row `t` of `out` is right for `gate[t]` and row `t`
of `x`, element by element. -/
def Qp (d : Inst) (init : Mem) (t : Nat) (m : Mem) : Prop :=
  ∃ a : BF16, init.read .bf16 (d.gate.ptr (gateIdx d t)).addr = some a ∧
    ∀ j, j < d.D → ∃ b o : BF16, init.read .bf16 (d.x.ptr (xIdx d t j)).addr = some b ∧
      m.read .bf16 (d.out.ptr (outIdx d t j)).addr = some o ∧ YOk d a b o

/-- `bfloat16 → float32` is a conversion Triton compiles. -/
theorem okA : Format.bfloat16.Std ∧ Format.binary32.Std ∧ tl.RoundOk .bfloat16 .binary32 .rn :=
  ⟨Or.inr (Or.inl rfl), Or.inr (Or.inr (Or.inl rfl)), Or.inl rfl⟩

/-- `float32 → bfloat16` (round to nearest even) is a conversion Triton compiles. -/
theorem okB : Format.binary32.Std ∧ Format.bfloat16.Std ∧ tl.RoundOk .binary32 .bfloat16 .rn :=
  ⟨Or.inr (Or.inr (Or.inl rfl)), Or.inr (Or.inl rfl), Or.inl rfl⟩

set_option maxHeartbeats 1000000 in
/-- **The walk of program `i`** (row `t = i`). -/
theorem safe_program {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {P : Platform}
    (hP : Device P) (i : Fin (launch d).size) :
    Safe ((launch d).env P) (R d i) (W d i) (fun _ m => Qp d init i.val m) init
      ((model d).body ((launch d).ctx i)) := by
  obtain ⟨hvo, hvg, hvx, gP, xP, hrg, hrx, hAs⟩ := hpre
  have ht : i.val < d.N := fin_lt i
  have ht31 : i.val < 2 ^ 31 := lt_of_lt_of_le ht hd.grid_x.le
  have hpid : tl.program_id ((launch d).ctx i) 0 = (IntV.ofNat i.val : I32) := by
    simp only [tl.program_id, launch_pid]
  simp only [model, Translated.Claims.SigmoidGateMul._sigmoid_gate_mul_broadcast_kernel,
    Translated.Claims.SigmoidGateMul.gen__sigmoid_gate_mul_broadcast_kernel, tl.sigmoid,
    Prog.bind_eq, Prog.bind_assoc, hpid]
  rw [buf_ptr_add d.gate ht31]
  refine safe_load1_buf d.gate (hd.gate_fits i.val ht) hvg
    (fun z hz => Or.inl (d.gate.span_sub_elems (S := {i.val}) rfl hz)) fun a ha => ?_
  refine safe_cvt okA ?_; intro gfT hgf
  refine safe_neg ?_; intro nxT hnx
  refine safe_math (hex := fun _ => hP.mathTotal _ _ _) ?_; intro exT hex
  refine safe_add ?_; intro denT hden
  refine safe_div (hex := fun _ => hP.divTotal _ _ _) ?_; intro sT hs
  refine safe_load_buf d.x (addrs_x hd ht) (gX_lt hd ht) hvx
    (fun z hz => Or.inr (Buf.elems_mono _ (img_sub d _) hz)) ?_
  intro vx hvx' _
  refine safe_cvt okA ?_; intro xT hxT
  refine safe_mul ?_; intro zT hz
  refine safe_cvt okB ?_; intro oT ho
  refine safe_last ?_
  refine safe_store_buf d.out (addrs_out hd ht) (gO_lt hd ht) (gR_inj _) hvo
    (by rw [img_eq d _ hd]; exact le_rfl) fun m' hm' _ _ => safe_ret ?_
  -- the row's values
  have hga : init.read .bf16 (d.gate.ptr (gateIdx d i.val)).addr = some a := ha
  have haP : a = gP i.val := Option.some.inj (ha.symm.trans (hrg i.val ht))
  refine ⟨a, hga, fun j hj => ?_⟩
  have hb := hd.d_le_b
  let l : Idx [d.B] := lane_of d j (by omega)
  have hel : en d l = true := decide_eq_true hj
  have hgl : gR d i.val l = xIdx d i.val j := rfl
  have hxl := hvx' l hel
  have hol := hm' l hel
  rw [hgl] at hxl
  have hol' : m'.read .bf16 (d.out.ptr (outIdx d i.val j)).addr = some (oT.get l) := hol
  refine ⟨vx.get l, oT.get l, hxl, hol', ?_⟩
  have hxP : vx.get l = xP i.val j := Option.some.inj (hxl.symm.trans (hrx i.val j ht hj))
  have hafin : a.isFinite = true := haP ▸ hAs.inputs.1 i.val ht
  have hbfin : (vx.get l).isFinite = true := hxP ▸ hAs.inputs.2 i.val ht j hj
  have hden' := hden ()
  have hs' := hs ()
  have hz' := hz l
  simp only [Tensor.get_full] at hden' hs' hz'
  exact lane hP.expF32 hP.expF32Overflow hP.divFull hP.divF32InfDivisor d hafin hbfin
    (hgf ()) (hnx ()) (hex ()) hden' hs' (hxT l) hz' (ho l)

end Claims.SigmoidGateMul
