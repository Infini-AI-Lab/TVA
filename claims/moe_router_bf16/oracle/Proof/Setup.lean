import Proof.Defs
import TVA.Proof

/-!
# `moe_router_bf16`: the shared setup

The launch's validity, the programs' read and write footprints (`R`, `W`), what each program
leaves behind (`Q`, the per-token part of `Post`), and how the footprints give `Post`.
-/

namespace Claims.MoeRouter

open TVA

open Block

/-- With the device fact `SumDepth`, a reduction's tree (depth at most `tl.sumBound P n`) has depth
at most `⌈log₂ n⌉`. -/
theorem depth_le_clog {P : Platform} (h : Device.SumDepth P) {n : Nat} {t : Tree}
    (ht : t.depth ≤ tl.sumBound P n) : t.depth ≤ Nat.clog 2 n :=
  ht.trans (max_le (h n) le_rfl)

/-- A store to a scalar pointer is a store of the scalar tensors. -/
theorem store1_eq {d : DType} (p : Ptr d) (v : d.Val) :
    tl.store1 p v = tl.store (Tensor.scalar p) (Tensor.scalar v) none := rfl

/-- The value of a scalar (rank-0) tensor. -/
theorem get_scalar_eq {α : Type} (a : α) (i : Idx []) : (Tensor.scalar a).get i = a := rfl

/-- The elements of a lane map `2 p` are below any `n` above `2 p + 1`. -/
theorem img0_lt {p n : Nat} (hn : 2 * p + 1 < n) :
    ∀ k ∈ Buf.img (fun (_ : Idx []) => 2 * p) (fun _ => true), k < n := by
  rintro k ⟨u, -, rfl⟩
  show 2 * p < n
  omega

/-- The elements of a lane map `2 p + 1` are below any `n` above `2 p + 1`. -/
theorem img1_lt {p n : Nat} (hn : 2 * p + 1 < n) :
    ∀ k ∈ Buf.img (fun (_ : Idx []) => 2 * p + 1) (fun _ => true), k < n := by
  rintro k ⟨u, -, rfl⟩
  show 2 * p + 1 < n
  omega

/-- The grid has one program per token. -/
theorem launch_size (d : Inst) : (launch d).size = d.bs := Launch.size_grid1 _ _ _

/-- A token index is a program index. -/
theorem lt_size {d : Inst} {t : Nat} (ht : t < d.bs) : t < (launch d).size := by
  rw [launch_size]; exact ht

/-- Program `i` of the grid has `program_id(0) = i`. -/
theorem launch_pid (d : Inst) (i : Fin (launch d).size) : ((launch d).ctx i).pid 0 = i := by
  have hi : (i : Nat) < d.bs := lt_of_lt_of_eq i.isLt (launch_size d)
  simp [Launch.ctx, launch, Launch.grid1, Nat.mod_eq_of_lt hi]

/-- The number of tokens fits the grid limit. -/
theorem grid_lt {d : Inst} (hd : d.ok) : d.bs < 2 ^ 31 := hd.grid_x

/-- The launch is valid. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid :=
  Launch.valid_grid1 hd.grid_x hd.blocks

/-! ### Facts from the generated conditions -/

/-- `(bs - 1) * hidden < 2^31`, in `ℕ`. -/
theorem Inst.ok.x_offN {d : Inst} (hd : d.ok) : (d.bs - 1) * d.hidden < 2 ^ 31 := by
  have h := hd.x_off
  have hb := hd.bs_pos
  have e : (((d.bs - 1 : ℕ) : ℤ)) = (d.bs : ℤ) - 1 := by omega
  rw [← e] at h
  exact_mod_cast h

/-- A storage that holds every element of a tensor of `n` elements (as `idx` numbers them) holds `n`. -/
theorem len_of_fits {n len : Nat} (idx : Nat → Nat) (hid : ∀ i, idx i = i) (hn : 0 < n)
    (h : ∀ i, i < n → idx i < len) : n ≤ len := by
  have := h (n - 1) (by omega)
  rw [hid] at this
  omega

/-- `x`'s storage holds `bs * hidden` elements. -/
theorem Inst.ok.x_len {d : Inst} (hd : d.ok) : d.bs * d.hidden ≤ d.x.len := by
  have hb := hd.bs_pos
  have hh := hd.hidden_pos
  have h := hd.x_fits (d.bs - 1) (d.hidden - 1) (by omega) (by omega)
  simp only [xIdx] at h
  have e : d.bs * d.hidden = (d.bs - 1) * d.hidden + d.hidden := by
    have : d.bs = (d.bs - 1) + 1 := by omega
    calc d.bs * d.hidden = ((d.bs - 1) + 1) * d.hidden := by rw [← this]
      _ = _ := by ring
  omega

/-- `w`'s storage holds `8 * hidden` elements. -/
theorem Inst.ok.w_len {d : Inst} (hd : d.ok) : 8 * d.hidden ≤ d.w.len := by
  have hh := hd.hidden_pos
  have h := hd.w_fits 7 (d.hidden - 1) (by omega) (by omega)
  simp only [wIdx] at h
  omega

/-- `outw`'s storage holds `2 * bs` elements. -/
theorem Inst.ok.outw_len {d : Inst} (hd : d.ok) : 2 * d.bs ≤ d.outw.len := by
  have hb := hd.bs_pos
  have h := hd.outw_fits (d.bs - 1) 1 (by omega) (by omega)
  simp only [outwIdx] at h
  omega

/-- `outi`'s storage holds `2 * bs` elements. -/
theorem Inst.ok.outi_len {d : Inst} (hd : d.ok) : 2 * d.bs ≤ d.outi.len := by
  have hb := hd.bs_pos
  have h := hd.outi_fits (d.bs - 1) 1 (by omega) (by omega)
  simp only [outiIdx] at h
  omega

/-- Every element below `2 * bs` of `outw` is an element of the tensor. -/
theorem outw_sub {d : Inst} : ∀ k, k < 2 * d.bs → k ∈ outwElems d := fun k hk =>
  ⟨k / 2, k % 2, by omega, by omega, by simp only [outwIdx]; omega⟩

/-- Every element below `2 * bs` of `outi` is an element of the tensor. -/
theorem outi_sub {d : Inst} : ∀ k, k < 2 * d.bs → k ∈ outiElems d := fun k hk =>
  ⟨k / 2, k % 2, by omega, by omega, by simp only [outiIdx]; omega⟩

/-- Every element below `bs * hidden` of `x` is an element of the tensor. -/
theorem x_sub {d : Inst} (hd : d.ok) : ∀ k, k < d.bs * d.hidden → k ∈ xElems d := fun k hk =>
  have hh := hd.hidden_pos
  ⟨k / d.hidden, k % d.hidden, (Nat.div_lt_iff_lt_mul hh).mpr hk, Nat.mod_lt _ hh,
    by simp only [xIdx]; exact (Nat.div_add_mod' k d.hidden).symm⟩

/-- Every element below `8 * hidden` of `w` is an element of the tensor. -/
theorem w_sub {d : Inst} (hd : d.ok) : ∀ k, k < 8 * d.hidden → k ∈ wElems d := fun k hk =>
  have hh := hd.hidden_pos
  ⟨k / d.hidden, k % d.hidden, (Nat.div_lt_iff_lt_mul hh).mpr (by omega), Nat.mod_lt _ hh,
    by simp only [wIdx]; exact (Nat.div_add_mod' k d.hidden).symm⟩

/-- The outputs share no byte with each other, nor with the inputs, on any elements below the extents. -/
theorem Inst.ok.outw_x_el {d : Inst} (hd : d.ok) {S T : Set Nat} (hS : ∀ k ∈ S, k < 2 * d.bs)
    (hT : ∀ k ∈ T, k < d.bs * d.hidden) : Disjoint (d.outw.elems S) (d.x.elems T) :=
  Disjoint.mono (d.outw.elems_mono fun k hk => outw_sub k (hS k hk))
    (d.x.elems_mono fun k hk => x_sub hd k (hT k hk)) hd.outw_x_disj

theorem Inst.ok.outw_w_el {d : Inst} (hd : d.ok) {S T : Set Nat} (hS : ∀ k ∈ S, k < 2 * d.bs)
    (hT : ∀ k ∈ T, k < 8 * d.hidden) : Disjoint (d.outw.elems S) (d.w.elems T) :=
  Disjoint.mono (d.outw.elems_mono fun k hk => outw_sub k (hS k hk))
    (d.w.elems_mono fun k hk => w_sub hd k (hT k hk)) hd.outw_w_disj

theorem Inst.ok.outi_x_el {d : Inst} (hd : d.ok) {S T : Set Nat} (hS : ∀ k ∈ S, k < 2 * d.bs)
    (hT : ∀ k ∈ T, k < d.bs * d.hidden) : Disjoint (d.outi.elems S) (d.x.elems T) :=
  Disjoint.mono (d.outi.elems_mono fun k hk => outi_sub k (hS k hk))
    (d.x.elems_mono fun k hk => x_sub hd k (hT k hk)) hd.outi_x_disj

theorem Inst.ok.outi_w_el {d : Inst} (hd : d.ok) {S T : Set Nat} (hS : ∀ k ∈ S, k < 2 * d.bs)
    (hT : ∀ k ∈ T, k < 8 * d.hidden) : Disjoint (d.outi.elems S) (d.w.elems T) :=
  Disjoint.mono (d.outi.elems_mono fun k hk => outi_sub k (hS k hk))
    (d.w.elems_mono fun k hk => w_sub hd k (hT k hk)) hd.outi_w_disj

theorem Inst.ok.outw_outi_el {d : Inst} (hd : d.ok) {S T : Set Nat} (hS : ∀ k ∈ S, k < 2 * d.bs)
    (hT : ∀ k ∈ T, k < 2 * d.bs) : Disjoint (d.outw.elems S) (d.outi.elems T) :=
  Disjoint.mono (d.outw.elems_mono fun k hk => outw_sub k (hS k hk))
    (d.outi.elems_mono fun k hk => outi_sub k (hT k hk)) hd.outw_outi_disj

theorem Inst.ok.outi_outw_el {d : Inst} (hd : d.ok) {S T : Set Nat} (hS : ∀ k ∈ S, k < 2 * d.bs)
    (hT : ∀ k ∈ T, k < 2 * d.bs) : Disjoint (d.outi.elems S) (d.outw.elems T) :=
  (hd.outw_outi_el hT hS).symm

/-- Elements `2p` and `2p+1` of a buffer: the two an output element per program holds. -/
def two (p : Nat) : Set Nat := {j | j = 2 * p ∨ j = 2 * p + 1}

/-- The read footprint of program `p`: its row of `x` and all of `w`. -/
def R (d : Inst) (_init : Mem) (p : Fin (launch d).size) : Set Int :=
  d.x.elems {j | p * d.hidden ≤ j ∧ j < p * d.hidden + d.hidden} ∪ d.w.elems {j | j < 8 * d.hidden}

/-- The write footprint of program `p`: elements `2p` and `2p+1` of the two outputs. -/
def W (d : Inst) (_init : Mem) (p : Fin (launch d).size) : Set Int :=
  d.outw.elems (two (p : Nat)) ∪ d.outi.elems (two (p : Nat))

/-- What program `p` leaves behind in memory `m`, for the input values `x` and `w`: reals `C`
(the capped logits it computed) within `capEps` of the exact ones, the two indices, and the four
output elements read back. `Proof.Final` proves it of the walk's end state. -/
def Q (d : Inst) (x : Nat → Nat → BF16) (w : Nat → Nat → F32) (p : Nat) (m : Mem) : Prop :=
  ∃ (C : ℕ → ℝ) (i0 i1 : ℕ),
    (∀ e, e < 8 → |C e - capRef d (mu d x w p e)| ≤ capEps d (absS d x w p e)) ∧
    i0 < 8 ∧ (∀ e, e < 8 → C e ≤ C i0) ∧ (∀ e, e < i0 → C e < C i0) ∧
    i1 < 8 ∧ i1 ≠ i0 ∧ (∀ e, e < 8 → e ≠ i0 → C e ≤ C i1) ∧
    (∀ e, e < i1 → e ≠ i0 → C e < C i1) ∧
    m.read .i32 (d.outi.ptr ((2 * p : Nat) : Int)).addr = some (IntV.ofNat i0) ∧
    m.read .i32 (d.outi.ptr ((2 * p + 1 : Nat) : Int)).addr = some (IntV.ofNat i1) ∧
    ∃ a0 a1 : F32,
      m.read .f32 (d.outw.ptr ((2 * p : Nat) : Int)).addr = some a0 ∧
      m.read .f32 (d.outw.ptr ((2 * p + 1 : Nat) : Int)).addr = some a1 ∧
      a0.isFinite = true ∧ a1.isFinite = true ∧
      |a0.toReal - softRef d C i0 i0| ≤ wRel0 * softRef d C i0 i0 + wFloor ∧
      |a1.toReal - softRef d C i0 i1| ≤ wRel1 * softRef d C i0 i1 + wFloor

/-- `x`'s values `x` are what `init` holds (the reads `Pre` pins them by). -/
abbrev XReads (d : Inst) (init : Mem) (x : Nat → Nat → BF16) : Prop :=
  ∀ i0 i1, i0 < d.bs → i1 < d.hidden →
    init.read .bf16 (d.x.ptr (xIdx d i0 i1)).addr = some (x i0 i1)

/-- `w`'s values `w` are what `init` holds. -/
abbrev WReads (d : Inst) (init : Mem) (w : Nat → Nat → F32) : Prop :=
  ∀ i0 i1, i0 < 8 → i1 < d.hidden →
    init.read .f32 (d.w.ptr (wIdx d i0 i1)).addr = some (w i0 i1)

/-- The pairs `{2p, 2p+1}` of distinct tokens are disjoint in a buffer. -/
theorem two_disjoint {dt : DType} (b : Buf dt) {p q : Nat} (hpq : p ≠ q) :
    Disjoint (b.elems (two p)) (b.elems (two q)) := by
  refine b.elems_disjoint ?_
  rw [Set.disjoint_left]
  intro x hx hy
  simp only [two, Set.mem_ofPred_eq] at hx hy
  rcases hx with rfl | rfl <;> rcases hy with h | h <;> omega

/-- Elements `2p` and `2p+1` are below `n` when `2p+1` is. -/
theorem two_lt {p n : Nat} (h : 2 * p + 1 < n) : ∀ k ∈ two p, k < n := by
  intro k hk
  simp only [two, Set.mem_ofPred_eq] at hk
  rcases hk with rfl | rfl <;> omega

/-- The pair `{2p, 2p+1}` lies inside the buffer. -/
theorem two_len {dt : DType} {b : Buf dt} {p n : Nat} (h : 2 * p + 1 < n) (hn : n ≤ b.len) :
    ∀ k ∈ two p, k < b.len :=
  fun k hk => lt_of_lt_of_le (two_lt h k hk) hn

/-- Token `p`'s row lies inside `x`. -/
theorem x_row_len {d : Inst} (hd : d.ok) (p : Fin (launch d).size) :
    ∀ j ∈ {j | p * d.hidden ≤ j ∧ j < p * d.hidden + d.hidden}, j < d.bs * d.hidden := by
  intro j hj
  have hp : (p : Nat) < d.bs := lt_of_lt_of_eq p.isLt (launch_size d)
  have hm : ((p : Nat) + 1) * d.hidden ≤ d.bs * d.hidden := Nat.mul_le_mul_right _ hp
  have hh := hd.hidden_pos
  simp only [Set.mem_ofPred_eq] at hj
  have e : (p : Nat) * d.hidden + d.hidden = ((p : Nat) + 1) * d.hidden := by ring
  omega

/-- All of `w` lies inside its buffer. -/
theorem w_len_all {d : Inst} : ∀ j ∈ {j | j < 8 * d.hidden}, j < 8 * d.hidden := by
  intro j hj
  simpa only [Set.mem_ofPred_eq] using hj

/-- Programs write disjoint bytes: no program touches another's footprint. -/
theorem hdisj {d : Inst} (hd : d.ok) (init : Mem) (i j : Fin (launch d).size)
    (hij : i ≠ j) : Disjoint (W d init i) (R d init j ∪ W d init j) := by
  have hne : (i : Nat) ≠ (j : Nat) := fun h => hij (Fin.ext h)
  have hi : (i : Nat) < d.bs := lt_of_lt_of_eq i.isLt (launch_size d)
  have hj : (j : Nat) < d.bs := lt_of_lt_of_eq j.isLt (launch_size d)
  have hl : 2 * (i : Nat) + 1 < 2 * d.bs := by omega
  simp only [W, R]
  refine Disjoint.union_left
    (Disjoint.union_right (Disjoint.union_right ?_ ?_) (Disjoint.union_right ?_ ?_))
    (Disjoint.union_right (Disjoint.union_right ?_ ?_) (Disjoint.union_right ?_ ?_))
  · exact hd.outw_x_el (two_lt hl) (x_row_len hd j)
  · exact hd.outw_w_el (two_lt hl) w_len_all
  · exact two_disjoint d.outw hne
  · exact hd.outw_outi_el (two_lt hl) (two_lt (by omega : 2 * (j:Nat) + 1 < 2 * d.bs))
  · exact hd.outi_x_el (two_lt hl) (x_row_len hd j)
  · exact hd.outi_w_el (two_lt hl) w_len_all
  · exact hd.outi_outw_el (two_lt hl) (two_lt (by omega : 2 * (j:Nat) + 1 < 2 * d.bs))
  · exact two_disjoint d.outi hne

/-- No program reads what it writes. -/
theorem hRW {d : Inst} (hd : d.ok) (init : Mem) (i : Fin (launch d).size) :
    Disjoint (R d init i) (W d init i) := by
  have hi : (i : Nat) < d.bs := lt_of_lt_of_eq i.isLt (launch_size d)
  have hl : 2 * (i : Nat) + 1 < 2 * d.bs := by omega
  simp only [W, R]
  refine Disjoint.union_left (Disjoint.union_right ?_ ?_) (Disjoint.union_right ?_ ?_)
  · exact (hd.outw_x_el (two_lt hl) (x_row_len hd i)).symm
  · exact (hd.outi_x_el (two_lt hl) (x_row_len hd i)).symm
  · exact (hd.outw_w_el (two_lt hl) w_len_all).symm
  · exact (hd.outi_w_el (two_lt hl) w_len_all).symm

/-- A read of a span inside the writes is the same read before and after. -/
theorem read_frame {d : Inst} {init : Mem} {p : Fin (launch d).size} {fin m : Mem}
    (hag : ∀ x ∈ R d init p ∪ W d init p, fin x = m x)
    {dt : DType} {a : Int} (hspan : Mem.span dt a ⊆ R d init p ∪ W d init p) :
    fin.read dt a = m.read dt a :=
  Mem.read_congr fun x hx => hag x (hspan hx)

/-- `Q` of a program's local memory is `Q` of the final one, when they agree on its footprint. -/
theorem q_frame {d : Inst} {x : Nat → Nat → BF16} {w : Nat → Nat → F32} {init : Mem}
    (p : Fin (launch d).size) {fin m : Mem}
    (hag : ∀ z ∈ R d init p ∪ W d init p, fin z = m z) (hQ : Q d x w p m) : Q d x w p fin := by
  obtain ⟨C, i0, i1, hcap, hi0, hmax0, hlt0, hi1, hne1, hmax1, hlt1, hr0, hr1, a0, a1,
    ha0, ha1, hf0, hf1, hb0, hb1⟩ := hQ
  have houti : ∀ k, k ∈ two p → Mem.span .i32 (d.outi.ptr (k : Int)).addr ⊆
      R d init p ∪ W d init p := by
    intro k hk z hz
    exact Or.inr (Or.inr (Buf.span_sub_elems d.outi hk hz))
  have houtw : ∀ k, k ∈ two p → Mem.span .f32 (d.outw.ptr (k : Int)).addr ⊆
      R d init p ∪ W d init p := by
    intro k hk z hz
    exact Or.inr (Or.inl (Buf.span_sub_elems d.outw hk hz))
  refine ⟨C, i0, i1, hcap, hi0, hmax0, hlt0, hi1, hne1, hmax1, hlt1, ?_, ?_, a0, a1, ?_, ?_,
    hf0, hf1, hb0, hb1⟩
  · exact (read_frame hag (houti (2 * p) (Or.inl rfl))).trans hr0
  · exact (read_frame hag (houti (2 * p + 1) (Or.inr rfl))).trans hr1
  · exact (read_frame hag (houtw (2 * p) (Or.inl rfl))).trans ha0
  · exact (read_frame hag (houtw (2 * p + 1) (Or.inr rfl))).trans ha1

/-- The elements `outw`'s `2p` and `outi`'s `2p+1` of any program are elements of the tensors. -/
theorem W_sub {d : Inst} (init : Mem) (p : Fin (launch d).size) :
    W d init p ⊆ d.outw.elems (outwElems d) ∪ d.outi.elems (outiElems d) := by
  have hi : (p : Nat) < d.bs := lt_of_lt_of_eq p.isLt (launch_size d)
  have hl : 2 * (p : Nat) + 1 < 2 * d.bs := by omega
  intro z hz
  simp only [W] at hz
  rcases hz with h | h
  · exact Or.inl (d.outw.elems_mono (fun k hk => outw_sub k (two_lt hl k hk)) h)
  · exact Or.inr (d.outi.elems_mono (fun k hk => outi_sub k (two_lt hl k hk)) h)

/-- What the initial memory holds of the inputs (`Pre`'s values) and what it assumes. -/
theorem Assumes.absS_le {d : Inst} {x : Nat → Nat → BF16} {w : Nat → Nat → F32}
    (hA : Assumes d x w) {t e : Nat} (ht : t < d.bs) (he : e < 8) :
    absS d x w t e ≤ (2 : ℝ) ^ 120 := by
  have h := (hA.range t ht e he).1.2
  exact_mod_cast h

theorem Assumes.cap_le {d : Inst} {x : Nat → Nat → BF16} {w : Nat → Nat → F32}
    (hA : Assumes d x w) {t e : Nat} (ht : t < d.bs) (he : e < 8) :
    mu d x w t e + capTol d (mu d x w t e) (absS d x w t e) ≤ 1320 :=
  (hA.range t ht e he).2.2.2

/-- `Post` follows from the programs' results (`Q` for every token, in the final memory). -/
theorem post_of_q {d : Inst} {init fin : Mem} {x : Nat → Nat → BF16}
    {w : Nat → Nat → F32}
    (hxr : ∀ i0 i1, i0 < d.bs → i1 < d.hidden →
      init.read .bf16 (d.x.ptr (xIdx d i0 i1)).addr = some (x i0 i1))
    (hwr : ∀ i0 i1, i0 < 8 → i1 < d.hidden →
      init.read .f32 (d.w.ptr (wIdx d i0 i1)).addr = some (w i0 i1))
    (hA : Assumes d x w)
    (hq : ∀ t, t < d.bs → Q d x w t fin)
    (hfr : ∀ z, (∀ i, z ∉ W d init i) → fin z = init z) : Post d init fin := by
  -- the output values, read back from the final memory
  let outw : Nat → Nat → F32 := fun i0 i1 =>
    (fin.read .f32 (d.outw.ptr (outwIdx d i0 i1)).addr).getD default
  let outi : Nat → Nat → I32 := fun i0 i1 =>
    (fin.read .i32 (d.outi.ptr (outiIdx d i0 i1)).addr).getD default
  have hw0 : ∀ t, outwIdx d t 0 = 2 * t := fun t => by simp only [outwIdx]; omega
  have hw1 : ∀ t, outwIdx d t 1 = 2 * t + 1 := fun t => by simp only [outwIdx]; omega
  have hi0 : ∀ t, outiIdx d t 0 = 2 * t := fun t => by simp only [outiIdx]; omega
  have hi1 : ∀ t, outiIdx d t 1 = 2 * t + 1 := fun t => by simp only [outiIdx]; omega
  refine ⟨x, w, outw, outi, hxr, hwr, ?_, ?_, ⟨?_⟩, ?_⟩
  · intro t k ht hk
    obtain ⟨C, j0, j1, -, -, -, -, -, -, -, -, -, -, a0, a1, ha0, ha1, -⟩ := hq t ht
    interval_cases k
    · rw [hw0]; simp only [outw, hw0, ha0, Option.getD_some]
    · rw [hw1]; simp only [outw, hw1, ha1, Option.getD_some]
  · intro t k ht hk
    obtain ⟨C, j0, j1, -, -, -, -, -, -, -, -, hr0, hr1, -⟩ := hq t ht
    interval_cases k
    · rw [hi0]; simp only [outi, hi0, hr0, Option.getD_some]
    · rw [hi1]; simp only [outi, hi1, hr1, Option.getD_some]
  · intro t ht
    obtain ⟨C, j0, j1, hcap, hj0, hmax0, hlt0, hj1, hne1, hmax1, hlt1, hr0, hr1, a0, a1,
      ha0, ha1, hf0, hf1, hb0, hb1⟩ := hq t ht
    have hmu : ∀ e, e < 8 → mu_ok d x w t e := fun e he h hh => ⟨hA.x_fin t ht h hh, hA.w_fin e he h hh⟩
    have habs : ∀ e, e < 8 → absS_ok d x w t e := fun e he h hh => ⟨hA.x_fin t ht h hh, hA.w_fin e he h hh⟩
    have eo0 : outi t 0 = IntV.ofNat j0 := by simp only [outi, hi0, hr0, Option.getD_some]
    have eo1 : outi t 1 = IntV.ofNat j1 := by simp only [outi, hi1, hr1, Option.getD_some]
    have ew0 : outw t 0 = a0 := by simp only [outw, hw0, ha0, Option.getD_some]
    have ew1 : outw t 1 = a1 := by simp only [outw, hw1, ha1, Option.getD_some]
    have t0 : (IntV.ofNat j0 : I32).toInt = (j0 : ℤ) := IntV.I32.toInt_ofNat (by omega)
    have t1 : (IntV.ofNat j1 : I32).toInt = (j1 : ℤ) := IntV.I32.toInt_ofNat (by omega)
    refine ⟨C, fun e he => ⟨hmu e he, habs e he, hcap e he⟩, j0, hj0, j1, hj1, ?_⟩
    simp only [and_assoc]
    rw [eo0, eo1, ew0, ew1, t0, t1]
    exact ⟨hmax0, hlt0, hne1, hmax1, hlt1, rfl, rfl, hf0, hf1, hf0, hb0, hf1, hb1⟩
  · intro z hz
    refine hfr z fun i hzi => hz ?_
    exact W_sub init i hzi

end Claims.MoeRouter
