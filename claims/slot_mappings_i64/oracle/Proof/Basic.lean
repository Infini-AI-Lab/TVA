import Claim
import TVA.Proof

/-!
# `slot_mappings_i64`: the launch, the footprints, small facts

Program number `i` is `(g, b) = (i % G, i / G)`: group `g`, and request `b < R` or the padding
program `b = R`. Every program reads only elements of the inputs' tensors (`Rall`) and writes the
elements `(g, t)` of its token range `[qsl b, hiB b)` (`Wp`), where they hold `val` (`Qp`).
The values the claim's `Pre` and `Post` speak of are read back from memory (`pickI`, `pickI32`).
-/

namespace Claims.SlotMappings

open TVA

/-! ## The launch -/

theorem launch_size (d : Inst) : (launch d).size = d.G * (d.R + 1) := by
  simp [Launch.size, launch]

theorem launch_pid0 (d : Inst) (i : Nat) : ((launch d).ctx i).pid 0 = i % d.G := by
  simp [Launch.ctx, launch]

theorem launch_pid1 (d : Inst) (i : Nat) : ((launch d).ctx i).pid 1 = i / d.G % (d.R + 1) := by
  simp [Launch.ctx, launch]

theorem launch_grid1 (d : Inst) (i : Nat) : ((launch d).ctx i).grid 1 = d.R + 1 := by
  simp [Launch.ctx, launch]

/-- The launch is valid: the generated `grid_*` and `blocks`. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid := by
  refine ⟨?_, ?_, ?_, ?_, rfl, rfl, rfl, hd.blocks⟩
  · simpa [launch] using hd.grid_x
  · simpa [launch] using hd.grid_y
  · simp [launch]
  · rw [launch_size]; simpa using hd.grid_size

/-- Program `i`'s coordinates: `i % G < G` and `i / G ≤ R`. -/
theorem prog_lt {d : Inst} (hd : d.ok) (i : Fin (launch d).size) :
    (i : Nat) % d.G < d.G ∧ (i : Nat) / d.G < d.R + 1 := by
  have hi : (i : Nat) < d.G * (d.R + 1) := lt_of_lt_of_eq i.isLt (launch_size d)
  have hG := hd.G_pos
  refine ⟨Nat.mod_lt _ (by omega), ?_⟩
  exact Nat.div_lt_of_lt_mul hi

/-! ## Values read from memory -/

/-- The `int64` value element `j` of `b` holds in `m` (`default` when absent). -/
def pickI (m : Mem) (b : Buf .i64) (j : Nat) : I64 := (m.read .i64 (b.ptr (j : Int)).addr).getD default

/-- The `int32` value element `j` of `b` holds in `m` (`default` when absent). -/
def pickI32 (m : Mem) (b : Buf .i32) (j : Nat) : I32 := (m.read .i32 (b.ptr (j : Int)).addr).getD default

theorem read_pick {m : Mem} {b : Buf .i64} {j : Nat} {v : I64}
    (h : m.read .i64 (b.ptr (j : Int)).addr = some v) : pickI m b j = v := by
  unfold pickI; rw [h]; rfl

theorem read_pick32 {m : Mem} {b : Buf .i32} {j : Nat} {v : I32}
    (h : m.read .i32 (b.ptr (j : Int)).addr = some v) : pickI32 m b j = v := by
  unfold pickI32; rw [h]; rfl

theorem init_read_pick {b : Buf .i64} {m : Mem} (hv : b.Valid m) {i : Nat} (hi : i < b.len) :
    m.read .i64 (b.ptr (i : Int)).addr = some (pickI m b i) := by
  obtain ⟨v, h⟩ := b.read_some hv hi
  rw [read_pick h]; exact h

theorem init_read_pick32 {b : Buf .i32} {m : Mem} (hv : b.Valid m) {i : Nat} (hi : i < b.len) :
    m.read .i32 (b.ptr (i : Int)).addr = some (pickI32 m b i) := by
  obtain ⟨v, h⟩ := b.read_some hv hi
  rw [read_pick32 h]; exact h

/-- `idx_mapping[b]`: request `b`'s row of the block tables. -/
def idxF (d : Inst) (m : Mem) : Nat → I64 := pickI m d.idx_mapping
/-- `query_start_loc[b]`. -/
def qslF (d : Inst) (m : Mem) : Nat → I32 := pickI32 m d.query_start_loc
/-- `positions[t]`. -/
def posF (d : Inst) (m : Mem) : Nat → I64 := pickI m d.positions
/-- Group `g`'s block table at `(r, c)`. -/
def btF (d : Inst) (m : Mem) : Nat → Nat → Nat → I32 :=
  fun g r c => pickI32 m (d.bt g) (btIdx d g r c)

def idx (d : Inst) (m : Mem) (b : Nat) : Int := (idxF d m b).toInt
def qsl (d : Inst) (m : Mem) (b : Nat) : Int := (qslF d m b).toInt
def pos (d : Inst) (m : Mem) (t : Nat) : Int := (posF d m t).toInt

/-- The generated `slot` at the values read from `m`. -/
def slotV (d : Inst) (m : Mem) (g b t : Nat) : Int :=
  slot d (idxF d m) (posF d m) (btF d m) g b t

/-- The generated `hasSlot` at the values read from `m`. -/
def hasSlotV (d : Inst) (m : Mem) (g b t : Nat) : Prop :=
  hasSlot d (idxF d m) (posF d m) g b t

/-! ## Footprints -/

/-- The upper end of program `b`'s token range: `query_start_loc[b + 1]` for a request,
`max_num_tokens` for the padding program. -/
def hiB (d : Inst) (m : Mem) (b : Nat) : Int := if b < d.R then qsl d m (b + 1) else d.N

/-- The output elements `(g, t)` for `L ≤ t < H`. -/
def tok (d : Inst) (g : Nat) (L H : Int) : Set Nat :=
  {j | ∃ t : Nat, L ≤ (t : Int) ∧ (t : Int) < H ∧ j = g * d.S + t}

/-- The elements of the inputs' tensors: what every program may read. -/
def Rall (d : Inst) : Set Int :=
  d.idx_mapping.elems (idx_mappingElems d) ∪ d.query_start_loc.elems (query_start_locElems d) ∪
    d.positions.elems (positionsElems d) ∪ d.block_table_ptrs.elems (block_table_ptrsElems d) ∪
    d.block_table_strides.elems (block_table_stridesElems d) ∪ d.block_sizes.elems (block_sizesElems d) ∪
    d.slot_mapping_enabled.elems (slot_mapping_enabledElems d) ∪
    d.dcp_sharded.elems (dcp_shardedElems d) ∪ {z | ∃ g, g < d.G ∧ z ∈ (d.bt g).elems (btElems d g)}

/-- The output's tensor. -/
def outT (d : Inst) : Set Int := d.slot_mappings.elems (slot_mappingsElems d)

theorem rall_idx {d : Inst} {z : Int} (h : z ∈ d.idx_mapping.elems (idx_mappingElems d)) : z ∈ Rall d := by
  simp only [Rall, Set.mem_union, Set.mem_ofPred_eq]; tauto
theorem rall_qsl {d : Inst} {z : Int} (h : z ∈ d.query_start_loc.elems (query_start_locElems d)) : z ∈ Rall d := by
  simp only [Rall, Set.mem_union, Set.mem_ofPred_eq]; tauto
theorem rall_pos {d : Inst} {z : Int} (h : z ∈ d.positions.elems (positionsElems d)) : z ∈ Rall d := by
  simp only [Rall, Set.mem_union, Set.mem_ofPred_eq]; tauto
theorem rall_ptrs {d : Inst} {z : Int} (h : z ∈ d.block_table_ptrs.elems (block_table_ptrsElems d)) : z ∈ Rall d := by
  simp only [Rall, Set.mem_union, Set.mem_ofPred_eq]; tauto
theorem rall_strides {d : Inst} {z : Int} (h : z ∈ d.block_table_strides.elems (block_table_stridesElems d)) : z ∈ Rall d := by
  simp only [Rall, Set.mem_union, Set.mem_ofPred_eq]; tauto
theorem rall_sizes {d : Inst} {z : Int} (h : z ∈ d.block_sizes.elems (block_sizesElems d)) : z ∈ Rall d := by
  simp only [Rall, Set.mem_union, Set.mem_ofPred_eq]; tauto
theorem rall_en {d : Inst} {z : Int} (h : z ∈ d.slot_mapping_enabled.elems (slot_mapping_enabledElems d)) : z ∈ Rall d := by
  simp only [Rall, Set.mem_union, Set.mem_ofPred_eq]; tauto
theorem rall_sh {d : Inst} {z : Int} (h : z ∈ d.dcp_sharded.elems (dcp_shardedElems d)) : z ∈ Rall d := by
  simp only [Rall, Set.mem_union, Set.mem_ofPred_eq]; tauto
theorem rall_bt {d : Inst} {g : Nat} (hg : g < d.G) {z : Int} (h : z ∈ (d.bt g).elems (btElems d g)) :
    z ∈ Rall d := by
  simp only [Rall, Set.mem_union, Set.mem_ofPred_eq]; exact Or.inr ⟨g, hg, h⟩

/-- The write footprint of program `(g, b)`. -/
def Wp (d : Inst) (init : Mem) (g b : Nat) : Set Int :=
  d.slot_mappings.elems (tok d g (qsl d init b) (hiB d init b))

/-- What program `(g, b)` stores at token `t`, as a value. -/
def valI (d : Inst) (init : Mem) (g b t : Nat) : Int :=
  if b < d.R then slotV d init g b t else -1

/-- What program `(g, b)` leaves: each element of its range holds `valI`. -/
def Qp (d : Inst) (init : Mem) (g b : Nat) (m : Mem) : Prop :=
  ∀ t : Nat, qsl d init b ≤ (t : Int) → (t : Int) < hiB d init b →
    ∃ v : I64, m.read .i64 (d.slot_mappings.ptr ((g * d.S + t : Nat) : Int)).addr = some v ∧
      v.toInt = valI d init g b t

/-- The memories a program runs in: the initial memory outside the output's tensor, the output
valid. -/
def Inv (d : Inst) (init : Mem) (m : Mem) : Prop :=
  (∀ z, z ∉ outT d → m z = init z) ∧ d.slot_mappings.Valid m

/-! ## Reading the initial memory -/

theorem outT_sub_bytes {d : Inst} (hd : d.ok) : outT d ⊆ d.slot_mappings.bytes :=
  d.slot_mappings.elems_sub_bytes fun j ⟨i0, i1, h0, h1, he⟩ => by
    rw [he]; exact hd.slot_mappings_fits i0 i1 h0 h1

/-- A read of an element of an input tensor in a memory of `Inv` is the initial one. -/
theorem read_inv {d : Inst} {init m : Mem} (hm : Inv d init m) {dt : DType} {b : Buf dt}
    {S : Set Nat} (hdisj : Disjoint (outT d) (b.elems S)) {j : Nat} (hj : j ∈ S) :
    m.read dt (b.ptr (j : Int)).addr = init.read dt (b.ptr (j : Int)).addr :=
  Mem.read_congr fun x hx => hm.1 x fun hx' =>
    Set.disjoint_left.mp hdisj hx' (b.span_sub_elems hj hx)

/-- `b.ptr 0 + k` is `b.ptr k` for an `int32` scalar `k` of value `x`. -/
theorem ptr_zero_add {dt : DType} (b : Buf dt) {k : I32} {x : Int} (hk : k.toInt = x) :
    (b.ptr 0 + k) = b.ptr x := by
  simp [Buf.ptr, Ptr.offset, hk]

/-! ## `int32` constants -/

theorem toInt_ofNat32 {n : Nat} (h : n < 2 ^ 31) : (IntV.ofNat n : I32).toInt = n :=
  IntV.I32.toInt_ofNat h

theorem toInt_ofNat64 {n : Nat} (h : n < 2 ^ 63) : (IntV.ofNat n : I64).toInt = n :=
  IntV.I64.toInt_ofNat h

theorem toInt_1024 : (IntV.ofInt 1024 : I32).toInt = 1024 := IntV.I32.toInt_ofInt (by norm_num)

/-- `int32` values widened to `int64` keep their value. -/
theorem toInt_cast64 (a : I32) : (IntV.cast a : I64).toInt = a.toInt := IntV.toInt_cast a (by norm_num)

/-! ## The generated conditions as facts about the values read -/

/-- The generated `Assumes`, at the values read from `init` (the claim's functions agree with them
on every index the conditions speak of). -/
theorem unpack {d : Inst} {init : Mem} (hpre : Pre d init) :
    ∃ (str : Nat → I64) (sz : Nat → I32) (en : Nat → Bool) (sh : Nat → Bool),
      (∀ g, g < d.G → init.read .i64 (d.block_table_strides.ptr (g : Int)).addr = some (str g)) ∧
      (∀ g, g < d.G → init.read .i32 (d.block_sizes.ptr (g : Int)).addr = some (sz g)) ∧
      (∀ g, g < d.G → init.read .i1 (d.slot_mapping_enabled.ptr (g : Int)).addr = some (en g)) ∧
      (∀ g, g < d.G → init.read .i1 (d.dcp_sharded.ptr (g : Int)).addr = some (sh g)) ∧
      Assumes d str sz en sh (qslF d init) (idxF d init) (posF d init) (btF d init) := by
  unfold Pre at hpre
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, str, sz, en, sh, qsl', idx', pos', bt', h1, h2, h3, h4, h5, h6, h7, h8, hA⟩ := hpre
  have hq : ∀ i, i < d.R + 1 → qslF d init i = qsl' i := fun i hi => read_pick32 (h5 i hi)
  have hi' : ∀ i, i < d.R → idxF d init i = idx' i := fun i hi => read_pick (h6 i hi)
  have hp : ∀ i, i < d.npos → posF d init i = pos' i := fun i hi => read_pick (h7 i hi)
  have hb : ∀ g r c, g < d.G → r < d.rows → c < d.cols g → btF d init g r c = bt' g r c :=
    fun g r c hg hr hc => read_pick32 (h8 g r c hg hr hc)
  refine ⟨str, sz, en, sh, h1, h2, h3, h4, ?_⟩
  refine ⟨hA.table_ok, ?_, ?_, ?_⟩
  · obtain ⟨⟨⟨a0, a1⟩, a2⟩, a3⟩ := hA.qsl_ok
    simp only [hq 0 (by omega), hq d.R (by omega)]
    refine ⟨⟨⟨a0, fun b hb' => ?_⟩, a2⟩, a3⟩
    rw [hq b (by omega), hq (b + 1) (by omega)]
    exact a1 b hb'
  · intro b hb' g hg h1' h2'
    simp only [hi' b hb', hq b (by omega), hq (b + 1) (by omega)] at h1' h2' ⊢
    exact hA.row_ok b hb' g hg h1' h2'
  · intro g hg b hb' t ht he h1' h2' h3'
    simp only [hi' b hb', hq b (by omega), hq (b + 1) (by omega)] at h1' h2' h3' ⊢
    have hrow := hA.row_ok b hb' g hg h1' (by omega)
    have := hA.tok_ok g hg b hb' t ht he h1' h2' h3'
    simp only [hp t ht]
    refine ⟨this.1, fun hs => ?_⟩
    have hs' : hasSlot d idx' pos' g b t := by
      simpa only [hasSlot, hi' b hb', hp t ht] using hs
    obtain ⟨⟨c1, c2⟩, c3⟩ := this.2 hs'
    have hr0 : (0 : Int) ≤ (idx' b).toInt := h1'
    have hcb : btF d init g (Int.toNat (idx' b).toInt) (Int.toNat (cpPos d g (pos' t).toInt / (d.bsz g : ℤ))) =
        bt' g (Int.toNat (idx' b).toInt) (Int.toNat (cpPos d g (pos' t).toInt / (d.bsz g : ℤ))) := by
      refine hb g _ _ hg (by omega) (by omega)
    rw [hcb]
    exact ⟨⟨c1, c2⟩, c3⟩

theorem qsl_ok' {d : Inst} {init : Mem} (hpre : Pre d init) :
    0 ≤ qsl d init 0 ∧ (∀ b, b < d.R → qsl d init b ≤ qsl d init (b + 1)) ∧
      qsl d init d.R ≤ d.N ∧ qsl d init d.R ≤ d.npos := by
  obtain ⟨_, _, _, _, _, _, _, _, hA⟩ := unpack hpre
  obtain ⟨⟨⟨a0, a1⟩, a2⟩, a3⟩ := hA.qsl_ok
  exact ⟨a0, a1, a2, a3⟩

theorem row_ok' {d : Inst} {init : Mem} (hpre : Pre d init) {b g : Nat} (hb : b < d.R) (hg : g < d.G)
    (h0 : 0 ≤ idx d init b) (h1 : qsl d init b < qsl d init (b + 1)) :
    idx d init b < d.rows ∧ 0 < d.cols g := by
  obtain ⟨_, _, _, _, _, _, _, _, hA⟩ := unpack hpre
  exact hA.row_ok b hb g hg h0 h1

theorem tok_ok' {d : Inst} {init : Mem} (hpre : Pre d init) {g b t : Nat} (hg : g < d.G) (hb : b < d.R)
    (ht : t < d.npos) (he : d.en g = 1) (h0 : 0 ≤ idx d init b) (h1 : qsl d init b ≤ t)
    (h2 : (t : Int) < qsl d init (b + 1)) :
    0 ≤ pos d init t ∧ (hasSlotV d init g b t →
      (cpPos d g (pos d init t) / (d.bsz g : ℤ) < (d.cols g : ℤ) ∧
        -((2 ^ 31 : ℕ) : ℤ) ≤ (btF d init g (Int.toNat (idx d init b)) (Int.toNat (cpPos d g (pos d init t) / (d.bsz g : ℤ)))).toInt * (d.bsz g : ℤ)) ∧
        (btF d init g (Int.toNat (idx d init b)) (Int.toNat (cpPos d g (pos d init t) / (d.bsz g : ℤ)))).toInt * (d.bsz g : ℤ) < ((2 ^ 31 : ℕ) : ℤ)) := by
  obtain ⟨_, _, _, _, _, _, _, _, hA⟩ := unpack hpre
  exact hA.tok_ok g hg b hb t ht he h0 h1 h2

/-- `query_start_loc` is nondecreasing over `[0, R]`. -/
theorem qsl_mono {d : Inst} {init : Mem} (hpre : Pre d init) {a c : Nat} (hac : a ≤ c)
    (hc : c ≤ d.R) : qsl d init a ≤ qsl d init c := by
  induction c, hac using Nat.le_induction with
  | base => exact le_refl _
  | succ c hac ih =>
    exact le_trans (ih (by omega)) ((qsl_ok' hpre).2.1 c (by omega))

/-- Every `query_start_loc` entry of the batch is in `[0, N]`. -/
theorem qsl_range {d : Inst} {init : Mem} (hpre : Pre d init) {b : Nat} (hb : b ≤ d.R) :
    0 ≤ qsl d init b ∧ qsl d init b ≤ d.N :=
  ⟨le_trans (qsl_ok' hpre).1 (qsl_mono hpre (Nat.zero_le b) hb),
    le_trans (qsl_mono hpre hb (le_refl _)) (qsl_ok' hpre).2.2.1⟩

/-- Program `b`'s range lies in `[0, N]`. -/
theorem range_ok {d : Inst} {init : Mem} (hpre : Pre d init) {b : Nat} (hb : b ≤ d.R) :
    0 ≤ qsl d init b ∧ hiB d init b ≤ d.N := by
  refine ⟨(qsl_range hpre hb).1, ?_⟩
  unfold hiB
  split_ifs with h
  · exact (qsl_range hpre (by omega)).2
  · exact le_refl _

/-- An output element of group `g < G` and token `t < N` lies in the output's tensor. -/
theorem out_lt {d : Inst} (hd : d.ok) {g t : Nat} (hg : g < d.G) (ht : t < d.N) :
    g * d.S + t < d.slot_mappings.len := hd.slot_mappings_fits g t hg ht

/-- The elements of `tok d g L H`, `H ≤ N`, lie in the output's tensor. -/
theorem tok_sub {d : Inst} {g : Nat} (hg : g < d.G) {L H : Int} (hH : H ≤ d.N) :
    tok d g L H ⊆ slot_mappingsElems d := by
  rintro j ⟨t, -, ht, rfl⟩
  exact ⟨g, t, hg, by omega, rfl⟩

/-- The elements of `tok d g L H`, `H ≤ N`, lie in the output. -/
theorem tok_lt {d : Inst} (hd : d.ok) {g : Nat} (hg : g < d.G) {L H : Int} (hH : H ≤ d.N) :
    ∀ j ∈ tok d g L H, j < d.slot_mappings.len := by
  rintro j ⟨t, -, ht, rfl⟩
  exact out_lt hd hg (by omega)

end Claims.SlotMappings
