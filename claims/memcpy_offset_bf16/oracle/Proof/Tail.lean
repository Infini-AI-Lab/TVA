import Proof.Defs

/-!
# `memcpy_offset_bf16`: the copy, from the loaded offset and size

Every signature ends the same way once `pid`, `offset = offset[0] · chunk_size` and
`sz = sz[0] · chunk_size` are `int64` values: the block's lanes `start + l`, the mask
`start + l < sz`, a masked load and a masked store. `tail_src` (`offset_src`) and `tail_dst`
(without it) walk that part; the lane facts are shared (`lane_val`, `mask_get`).
-/

namespace Claims.MemcpyOffset

open TVA Block

/-- Lane `l` of `start + tl.arange(0, 8192)` (widened to `int64`) has value `p · 8192 + l`. -/
theorem lane_val {P : Platform} {d : Inst} (hd : d.ok) {p : Nat} (hp : p < G d) {pid : I64}
    (hpid : pid.toInt = p) {t6 : Tensor [8192] I64}
    (ht6 : ∀ i, ConvRel P .i32 .i64 ((tl.arange 0 8192 : Tensor [8192] I32).get i) (t6.get i))
    (i : Idx [8192]) :
    (pid * (IntV.ofInt 8192 : I64) + t6.get i).toInt = ((p * 8192 + i.1.val : Nat) : Int) := by
  have hs := start_le hd hp
  have h8 : (IntV.ofInt 8192 : I64).toInt = ((8192 : Nat) : Int) :=
    IntV.I64.toInt_ofInt ⟨by norm_num, by norm_num⟩
  have hst : (pid * (IntV.ofInt 8192 : I64)).toInt = ((p * 8192 : Nat) : Int) :=
    IntV.I64.mul_nat hpid h8 (by omega)
  have hl : (t6.get i).toInt = ((i.1.val : Nat) : Int) := by
    rw [ConvRel.toInt_i32_i64 (ht6 i)]
    rcases i with ⟨l, ⟨⟩⟩
    exact IntV.I32.toInt_tl_arange (n := 8192) (by norm_num) l
  have := i.1.isLt
  exact IntV.I64.add_nat hst hl (by linarith)

/-- The lanes the mask enables: `p · 8192 + l < N`. -/
def en (d : Inst) (init : Mem) (p : Nat) : Idx [8192] → Bool :=
  fun i => decide (p * 8192 + i.1.val < N d init)

theorem mask_get {P : Platform} {d : Inst} (hd : d.ok) {init : Mem} {p : Nat} (hp : p < G d)
    {pid sz : I64} (hpid : pid.toInt = p) (hsz : sz.toInt = N d init) {t6 : Tensor [8192] I64}
    (ht6 : ∀ i, ConvRel P .i32 .i64 ((tl.arange 0 8192 : Tensor [8192] I32).get i) (t6.get i))
    (i : Idx [8192]) :
    (Tensor.lt ((bc (pid * (IntV.ofInt 8192 : I64)) : Tensor [8192] I64) + t6)
      (bc sz : Tensor [8192] I64)).get i = en d init p i := by
  show IntV.lt (pid * (IntV.ofInt 8192 : I64) + t6.get i) sz = _
  rw [IntV.lt_eq, lane_val hd hp hpid ht6 i, hsz]
  simp only [en, Nat.cast_lt]

theorem en_tile {d : Inst} {init : Mem} {p : Nat} {i : Idx [8192]} (h : en d init p i = true) :
    Tile p 8192 (N d init) (p * 8192 + i.1.val) := by
  simp only [en, decide_eq_true_eq] at h
  exact ⟨Nat.le_add_right _ _, Nat.add_lt_add_left i.1.isLt _, h⟩

/-- Lane `l` of `base + start + tl.arange(0, 8192)` points at element `k + p · 8192 + l` of `b`
when `base` points at element `k`. -/
theorem ptr_lane {b : Buf .bf16} {k : Nat} {q : Ptr .bf16} (hq : q = b.ptr (k : Int)) {p : Nat} {pid : I64}
    (hpid : pid.toInt = p) (hs : p * 8192 < 2 ^ 40) (i : Idx [8192]) :
    ((q + pid * (IntV.ofInt 8192 : I64)) + (tl.arange 0 8192 : Tensor [8192] I32)).get i =
      b.ptr ((k + (p * 8192 + i.1.val) : Nat) : Int) := by
  have h8 : (IntV.ofInt 8192 : I64).toInt = ((8192 : Nat) : Int) :=
    IntV.I64.toInt_ofInt ⟨by norm_num, by norm_num⟩
  have hst : (pid * (IntV.ofInt 8192 : I64)).toInt = ((p * 8192 : Nat) : Int) :=
    IntV.I64.mul_nat hpid h8 (by linarith)
  have hl : ((tl.arange 0 8192 : Tensor [8192] I32).get i).toInt = ((i.1.val : Nat) : Int) := by
    rcases i with ⟨l, ⟨⟩⟩
    exact IntV.I32.toInt_tl_arange (n := 8192) (by norm_num) l
  rw [Tensor.get_ptrAdd, Ptr.add_int, hst, hl, hq, Buf.ptr_offset, Buf.ptr_offset]
  push_cast
  ring_nf

/-- The destination elements of distinct enabled lanes differ. -/
theorem lane_inj {k p : Nat} (i j : Idx [8192]) (h : k + (p * 8192 + i.1.val) = k + (p * 8192 + j.1.val)) :
    i = j := by
  rcases i with ⟨i, ⟨⟩⟩; rcases j with ⟨j, ⟨⟩⟩
  exact Prod.ext (Fin.ext (Nat.add_left_cancel (Nat.add_left_cancel h))) rfl

theorem img_src {d : Inst} {init : Mem} {p : Nat} :
    Buf.img (fun i : Idx [8192] => so d init + (p * 8192 + i.1.val)) (en d init p) ⊆ srcSet d init p := by
  rintro _ ⟨i, hi, rfl⟩
  exact ⟨_, en_tile hi, rfl⟩

theorem img_dst {d : Inst} {init : Mem} {p : Nat} :
    Buf.img (fun i : Idx [8192] => dso d init + (p * 8192 + i.1.val)) (en d init p) ⊆ dstSet d init p := by
  rintro _ ⟨i, hi, rfl⟩
  exact ⟨_, en_tile hi, rfl⟩

/-- An element of the block is a lane of it. -/
theorem tile_lane {p n j : Nat} (h : Tile p 8192 n j) :
    ∃ i : Idx [8192], j = p * 8192 + i.1.val :=
  ⟨(⟨j - p * 8192, by obtain ⟨h1, h2, -⟩ := h; generalize p * 8192 = s at *; omega⟩, ()), by
    obtain ⟨h1, -, -⟩ := h; show j = p * 8192 + (j - p * 8192); generalize p * 8192 = s at *; omega⟩

/-- **The copy with `offset_src`**: lane `l` loads source element `O + p · 8192 + l` and stores it
into destination element `p · 8192 + l`. -/
theorem tail_src {d : Inst} (hd : d.ok) {init : Mem} (hv : Vals d init)
    (hvs : d.src.Valid init) (hvd : d.dst.Valid init) (E : Env) {p : Nat} (hp : p < G d)
    (hm : d.offset_src = true) (pid offset sz : I64) (hpid : pid.toInt = p)
    (hoff : 0 < N d init → offset.toInt = O d init) (hsz : sz.toInt = N d init) :
    Safe E (R d init p) (W d init p) (fun _ m => Q d init p m) init
      (do
        let start_index : I64 := pid * (IntV.ofInt 8192 : I64)
        let offs : Tensor [8192] I32 := tl.arange 0 8192
        let t6 : Tensor [8192] I64 ← tl.convert .i32 .i64 offs
        let mask : Tensor [8192] Bool :=
          Tensor.lt ((bc start_index : Tensor [8192] I64) + t6) (bc sz : Tensor [8192] I64)
        let data : Tensor [8192] BF16 ← tl.load (((d.src.ptr 0 + offset) + start_index) + offs) (some mask)
        tl.store ((d.dst.ptr 0 + start_index) + offs) data (some mask)) := by
  have hs := start_le hd hp
  have hso : so d init = O d init := by simp only [so, hm, ↓reduceIte]
  have hdso : dso d init = 0 := by simp only [dso, hm, ↓reduceIte]
  have hsl := src_len hd
  have hdl := dst_len hd
  refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun t6 ht6 => ?_
  let gs : Idx [8192] → Nat := fun i => so d init + (p * 8192 + i.1.val)
  let gd : Idx [8192] → Nat := fun i => dso d init + (p * 8192 + i.1.val)
  have hbnd : ∀ i, en d init p i = true → gs i < d.src.len ∧ gd i < d.dst.len := by
    intro i hi
    have := bounds hv (en_tile hi).2.2
    exact ⟨lt_of_lt_of_le this.1 hsl, lt_of_lt_of_le this.2.1 hdl⟩
  have hps : ∀ i, en d init p i = true →
      (((d.src.ptr 0 + offset) + pid * (IntV.ofInt 8192 : I64)) + (tl.arange 0 8192 : Tensor [8192] I32)).get i
        = d.src.ptr (gs i : Int) := by
    intro i hi
    have hN : 0 < N d init := Nat.lt_of_le_of_lt (Nat.zero_le _) (en_tile hi).2.2
    refine ptr_lane ?_ hpid hs i
    rw [Ptr.add_int, hoff hN, Buf.ptr_offset, hso]
    simp
  have hpd : ∀ i, en d init p i = true →
      ((d.dst.ptr 0 + pid * (IntV.ofInt 8192 : I64)) + (tl.arange 0 8192 : Tensor [8192] I32)).get i
        = d.dst.ptr (gd i : Int) := by
    intro i _
    refine ptr_lane ?_ hpid hs i
    rw [hdso]; rfl
  have hmask := mask_get hd hp hpid hsz ht6
  refine safe_load_buf d.src (Buf.addrs_of_get d.src hmask hps) (fun i hi => (hbnd i hi).1) hvs
    (fun z hz => Or.inr (d.src.elems_mono img_src hz)) fun v hvl _ => ?_
  refine safe_last ?_
  refine safe_store_buf d.dst (Buf.addrs_of_get d.dst hmask hpd) (fun i hi => (hbnd i hi).2)
    (fun i j _ _ h => lane_inj i j h) hvd (d.dst.elems_mono img_dst) fun m' hm' _ hpres => safe_ret ?_
  refine ⟨fun j hj => ?_, hpres⟩
  obtain ⟨i, rfl⟩ := tile_lane hj
  have hi : en d init p i = true := by simp only [en, decide_eq_true_eq]; exact hj.2.2
  exact ⟨v.get i, hvl i hi, hm' i hi⟩

/-- **The copy without `offset_src`**: lane `l` loads source element `p · 8192 + l` and stores it
into destination element `O + p · 8192 + l`. -/
theorem tail_dst {d : Inst} (hd : d.ok) {init : Mem} (hv : Vals d init)
    (hvs : d.src.Valid init) (hvd : d.dst.Valid init) (E : Env) {p : Nat} (hp : p < G d)
    (hm : d.offset_src = false) (pid offset sz : I64) (hpid : pid.toInt = p)
    (hoff : 0 < N d init → offset.toInt = O d init) (hsz : sz.toInt = N d init) :
    Safe E (R d init p) (W d init p) (fun _ m => Q d init p m) init
      (do
        let start_index : I64 := pid * (IntV.ofInt 8192 : I64)
        let offs : Tensor [8192] I32 := tl.arange 0 8192
        let t6 : Tensor [8192] I64 ← tl.convert .i32 .i64 offs
        let mask : Tensor [8192] Bool :=
          Tensor.lt ((bc start_index : Tensor [8192] I64) + t6) (bc sz : Tensor [8192] I64)
        let data : Tensor [8192] BF16 ← tl.load ((d.src.ptr 0 + start_index) + offs) (some mask)
        tl.store (((d.dst.ptr 0 + offset) + start_index) + offs) data (some mask)) := by
  have hs := start_le hd hp
  have hso : so d init = 0 := by simp only [so, hm, Bool.false_eq_true, ↓reduceIte]
  have hdso : dso d init = O d init := by simp only [dso, hm, Bool.false_eq_true, ↓reduceIte]
  have hsl := src_len hd
  have hdl := dst_len hd
  refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun t6 ht6 => ?_
  let gs : Idx [8192] → Nat := fun i => so d init + (p * 8192 + i.1.val)
  let gd : Idx [8192] → Nat := fun i => dso d init + (p * 8192 + i.1.val)
  have hbnd : ∀ i, en d init p i = true → gs i < d.src.len ∧ gd i < d.dst.len := by
    intro i hi
    have := bounds hv (en_tile hi).2.2
    exact ⟨lt_of_lt_of_le this.1 hsl, lt_of_lt_of_le this.2.1 hdl⟩
  have hps : ∀ i, en d init p i = true →
      ((d.src.ptr 0 + pid * (IntV.ofInt 8192 : I64)) + (tl.arange 0 8192 : Tensor [8192] I32)).get i
        = d.src.ptr (gs i : Int) := by
    intro i _
    refine ptr_lane ?_ hpid hs i
    rw [hso]; rfl
  have hpd : ∀ i, en d init p i = true →
      (((d.dst.ptr 0 + offset) + pid * (IntV.ofInt 8192 : I64)) + (tl.arange 0 8192 : Tensor [8192] I32)).get i
        = d.dst.ptr (gd i : Int) := by
    intro i hi
    have hN : 0 < N d init := Nat.lt_of_le_of_lt (Nat.zero_le _) (en_tile hi).2.2
    refine ptr_lane ?_ hpid hs i
    rw [Ptr.add_int, hoff hN, Buf.ptr_offset, hdso]
    simp
  have hmask := mask_get hd hp hpid hsz ht6
  refine safe_load_buf d.src (Buf.addrs_of_get d.src hmask hps) (fun i hi => (hbnd i hi).1) hvs
    (fun z hz => Or.inr (d.src.elems_mono img_src hz)) fun v hvl _ => ?_
  refine safe_last ?_
  refine safe_store_buf d.dst (Buf.addrs_of_get d.dst hmask hpd) (fun i hi => (hbnd i hi).2)
    (fun i j _ _ h => lane_inj i j h) hvd (d.dst.elems_mono img_dst) fun m' hm' _ hpres => safe_ret ?_
  refine ⟨fun j hj => ?_, hpres⟩
  obtain ⟨i, rfl⟩ := tile_lane hj
  have hi : en d init p i = true := by simp only [en, decide_eq_true_eq]; exact hj.2.2
  exact ⟨v.get i, hvl i hi, hm' i hi⟩

end Claims.MemcpyOffset
