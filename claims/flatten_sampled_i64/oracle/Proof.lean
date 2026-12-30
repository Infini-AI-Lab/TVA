import Claim
import TVA.Proof

/-!
# The proof of `flatten_sampled_i64`

Program `r` of the grid is request `r`. It reads `cu_num_logits[r]`, `num_sampled[r]` and the first
`num_sampled[r]` elements of row `r` of `sampled` (all inside the read footprint `R`, the three input
views), and writes `flat[cu_num_logits[r] + i]` for `i < num_sampled[r]` (its slots, `slots r`), one
element per trip of its loop. The running sums do not decrease and a request has at most as many
sampled tokens as logits rows, so different requests' slots are disjoint, and `correct_of_safe`
composes the programs:

1. the values `cu`, `ns` of `Pre`, and the bounds they give (`cu_mono`, `slot_lo`, `slot_hi`);
2. the footprints and their disjointness;
3. one trip of the loop (`safe_trip`), the loop (`safe_program`);
4. `main`: the slots give `Post`.
-/

namespace Claims.FlattenSampled

open TVA

/-! ## Reading values -/

/-- Element `i` of an `int64` buffer as memory `m` holds it (`0` when absent). -/
def pick (m : Mem) (b : Buf .i64) (i : Nat) : I64 := (m.read .i64 (b.ptr (i : Int)).addr).getD 0

theorem pick_eq {m : Mem} {b : Buf .i64} {i : Nat} {v : I64}
    (h : m.read .i64 (b.ptr (i : Int)).addr = some v) : pick m b i = v := by
  unfold pick; rw [h]; rfl

theorem read_pick {m : Mem} {b : Buf .i64} {i : Nat} {v : I64}
    (h : m.read .i64 (b.ptr (i : Int)).addr = some v) :
    m.read .i64 (b.ptr (i : Int)).addr = some (pick m b i) := by
  rw [pick_eq h]; exact h

/-! ## The running sums -/

section Sums

variable {d : Inst} {cuv nsv : Nat → I32}

theorem cu_mono (hA : Assumes d cuv nsv) :
    ∀ k r, r + k ≤ d.B → cu d cuv r ≤ cu d cuv (r + k)
  | 0, _, _ => le_rfl
  | k + 1, r, h => by
    have h1 := cu_mono hA k r (by omega)
    have h2 := hA.sorted (r + k) (by omega)
    exact le_trans h1 (by simpa [Nat.add_assoc] using h2)

theorem cu_le {hA : Assumes d cuv nsv} {r s : Nat} (hrs : r ≤ s) (hs : s ≤ d.B) :
    cu d cuv r ≤ cu d cuv s := by
  have h := cu_mono hA (s - r) r (by omega)
  rwa [show r + (s - r) = s by omega] at h

theorem cu_nonneg (hA : Assumes d cuv nsv) {r : Nat} (hr : r ≤ d.B) : 0 ≤ cu d cuv r :=
  le_trans hA.first (cu_le (hA := hA) (Nat.zero_le r) hr)

theorem cu_le_L (hA : Assumes d cuv nsv) {r : Nat} (hr : r ≤ d.B) : cu d cuv r ≤ d.L :=
  le_trans (cu_le (hA := hA) hr le_rfl) hA.total

/-- Slot `i` of request `r` is at or after `cu[r]`. -/
theorem slot_lo (hA : Assumes d cuv nsv) {r : Nat} (hr : r < d.B) (i : Nat) :
    0 ≤ cu d cuv r + i := by
  have := cu_nonneg hA (le_of_lt hr); omega

/-- Slot `i < ns r` of request `r` is before `cu[r + 1]`. -/
theorem slot_hi (hA : Assumes d cuv nsv) {r : Nat} (hr : r < d.B) {i : Nat}
    (hi : (i : Int) < ns d nsv r) : cu d cuv r + i < cu d cuv (r + 1) := by
  have := (hA.counts r hr).1; omega

end Sums

/-! ## Footprints -/

/-- Request `r`'s slots: the elements of `flat` program `r` writes. -/
def slots (d : Inst) (cuv nsv : Nat → I32) (r : Nat) : Set Nat :=
  {e | ∃ i, i < d.stride ∧ (i : ℤ) < ns d nsv r ∧ e = Int.toNat (cu d cuv r + (i : ℤ))}

/-- Program `r`'s write footprint. -/
def W (d : Inst) (cuv nsv : Nat → I32) (r : Nat) : Set Int := d.flat.elems (slots d cuv nsv r)

/-- Every program's read footprint: the three input views. -/
def R (d : Inst) : Set Int :=
  d.sampled.elems (sampledElems d) ∪ d.num_sampled.elems (num_sampledElems d) ∪
    d.cu_num_logits.elems (cu_num_logitsElems d)

/-- What one trip `t` of program `r` writes. -/
def Wt (d : Inst) (cuv : Nat → I32) (r t : Nat) : Set Int :=
  Mem.span .i64 (d.flat.ptr (cu d cuv r + (t : Int))).addr

/-- What program `r` leaves: its slots hold row `r` of `sampled`. -/
def Q (d : Inst) (init : Mem) (cuv nsv : Nat → I32) (r : Nat) (m : Mem) : Prop :=
  ∀ i, i < (ns d nsv r).toNat →
    m.read .i64 (d.flat.ptr (cu d cuv r + (i : Int))).addr =
      init.read .i64 (d.sampled.ptr ((r * d.stride + i : Nat) : Int)).addr

section Foot

variable {d : Inst} {cuv nsv : Nat → I32}

theorem slots_sub (hA : Assumes d cuv nsv) {r : Nat} (hr : r < d.B) :
    slots d cuv nsv r ⊆ flatElems d := by
  rintro e ⟨i, -, hi, rfl⟩
  have h1 := slot_lo hA hr i
  have h2 := slot_hi hA hr hi
  have h3 := cu_le_L hA (show r + 1 ≤ d.B by omega)
  have h4 := Int.toNat_of_nonneg h1
  exact ⟨Int.toNat (cu d cuv r + (i : ℤ)), by omega, rfl⟩

theorem slots_disjoint (hA : Assumes d cuv nsv) {r s : Nat} (hr : r < d.B) (hs : s < d.B)
    (hrs : r < s) : Disjoint (slots d cuv nsv r) (slots d cuv nsv s) := by
  refine Set.disjoint_left.mpr ?_
  rintro e ⟨i, -, hi, rfl⟩ ⟨j, -, hj, he⟩
  have h1 := slot_lo hA hr i
  have h2 := slot_hi hA hr hi
  have h3 := slot_lo hA hs j
  have h4 := cu_le (hA := hA) (show r + 1 ≤ s by omega) (le_of_lt hs)
  omega

theorem W_W (hA : Assumes d cuv nsv) {r s : Nat} (hr : r < d.B) (hs : s < d.B) (hrs : r ≠ s) :
    Disjoint (W d cuv nsv r) (W d cuv nsv s) := by
  refine d.flat.elems_disjoint ?_
  rcases Nat.lt_or_gt_of_ne hrs with h | h
  · exact slots_disjoint hA hr hs h
  · exact (slots_disjoint hA hs hr h).symm

theorem W_R (hd : d.ok) (hA : Assumes d cuv nsv) {r : Nat} (hr : r < d.B) :
    Disjoint (W d cuv nsv r) (R d) := by
  have hW : W d cuv nsv r ⊆ d.flat.elems (flatElems d) := d.flat.elems_mono (slots_sub hA hr)
  exact Disjoint.union_right
    (Disjoint.union_right (hd.flat_sampled_disj.mono_left hW) (hd.flat_num_sampled_disj.mono_left hW))
    (hd.flat_cu_num_logits_disj.mono_left hW)

/-- A byte of an element outside `S` is not in `b.elems S`. -/
theorem not_mem_elems {dt : DType} {b : Buf dt} {S : Set Nat} {j : Nat} (hj : j ∉ S) {x : Int}
    (hx : x ∈ Mem.span dt (b.ptr (j : Int)).addr) : x ∉ b.elems S := by
  rintro ⟨j', hj', hx'⟩
  have hne : (j : Int) ≠ (j' : Int) := by
    intro h
    have : j = j' := by exact_mod_cast h
    subst this
    exact hj hj'
  exact Set.disjoint_left.mp (b.span_disjoint hne) hx hx'

end Foot

/-! ## One program -/

theorem i32_ofInt_toInt {x : Int} (h0 : -(2 ^ 31 : Int) ≤ x) (h1 : x < 2 ^ 31) :
    (IntV.ofInt x : I32).toInt = x := IntV.I32.toInt_ofInt ⟨h0, h1⟩

theorem i32_lt (a : I32) : a.toInt < 2 ^ 31 := by
  have h := IntV.sfits_toInt a
  simp only [IntV.SFits] at h
  norm_num at h
  exact h.2

/-- The invariant after `t` trips: slots `i < t` hold row `r`'s tokens, and nothing outside the
first `t` trips' elements changed. -/
def Inv (d : Inst) (init : Mem) (cuv : Nat → I32) (r t : Nat) (m : Mem) : Prop :=
  (∀ i, i < t → m.read .i64 (d.flat.ptr (cu d cuv r + (i : Int))).addr =
      init.read .i64 (d.sampled.ptr ((r * d.stride + i : Nat) : Int)).addr) ∧
    (∀ x, x ∉ iterW (Wt d cuv r) t → m x = init x)

theorem Wt_disjoint (d : Inst) (cuv : Nat → I32) (r : Nat) {t u : Nat} (h : t ≠ u) :
    Disjoint (Wt d cuv r t) (Wt d cuv r u) :=
  d.flat.span_disjoint (by omega)

theorem not_mem_iterW {d : Inst} {cuv : Nat → I32} {r t : Nat} {x : Int}
    (hx : x ∈ Wt d cuv r t) : x ∉ iterW (Wt d cuv r) t := by
  rintro ⟨u, hu, hxu⟩
  exact Set.disjoint_left.mp (Wt_disjoint d cuv r (show u ≠ t by omega)) hxu hx

section Program

variable {d : Inst} (hd : d.ok) {init : Mem} {cuv nsv : Nat → I32}
  (hvf : d.flat.Valid init) (hvs : d.sampled.Valid init) (hA : Assumes d cuv nsv)

include hd hvf hvs hA in
/-- One trip `t < ns r` of program `r`. -/
theorem safe_trip (E : Env) {r : Nat} (hr : r < d.B) {t : Nat}
    (ht : (t : Int) < ns d nsv r) {m₁ : Mem} (hI : Inv d init cuv r t m₁) :
    Safe E (R d) (Wt d cuv r t) (fun _ m₂ => Inv d init cuv r (t + 1) m₂) m₁
      (Translated.Claims.FlattenSampled.gen__flatten_sampled_kernel_L68 (d.flat.ptr 0)
        (d.sampled.ptr 0) (IntV.ofNat d.stride) (IntV.ofNat r) (cuv r)
        (IntV.ofInt ((IntV.ofInt 0 : I32).toInt + (t : Int) * (IntV.ofInt 1 : I32).toInt)) ()) := by
  have hr31 : r < 2 ^ 31 := lt_of_lt_of_le hr (le_trans hd.B_le (by norm_num))
  have hS : (t : Int) < d.stride := lt_of_lt_of_le ht (hA.counts r hr).2
  have hS' : t < d.stride := by exact_mod_cast hS
  have hns := i32_lt (nsv r)
  have hns' : ns d nsv r = (nsv r).toInt := rfl
  have hpos : (IntV.ofInt ((IntV.ofInt 0 : I32).toInt + (t : Int) * (IntV.ofInt 1 : I32).toInt)
      : I32).toInt = t := by
    have h0 : (IntV.ofInt 0 : I32).toInt = 0 := i32_ofInt_toInt (by norm_num) (by norm_num)
    have h1 : (IntV.ofInt 1 : I32).toInt = 1 := i32_ofInt_toInt (by norm_num) (by norm_num)
    rw [h0, h1, i32_ofInt_toInt (by omega) (by omega)]
    ring
  have hrS : r * d.stride < 2 ^ 31 := by
    have h1 := hd.off
    have h2 : ((r : Int)) * d.stride ≤ ((d.B : Int) - 1) * d.stride :=
      Int.mul_le_mul_of_nonneg_right (by omega) (by positivity)
    have h3 : ((r * d.stride : Nat) : Int) < 2 ^ 31 := by push_cast; push_cast at h1; omega
    exact_mod_cast h3
  have hmul : ((IntV.ofNat r : I32) * IntV.ofNat d.stride).toInt = ((r * d.stride : Nat) : Int) :=
    IntV.I32.mul_nat (IntV.I32.toInt_ofNat hr31) (IntV.I32.toInt_ofNat hd.stride_int32) hrS
  -- the element of `sampled` and its value
  have hsi : r * d.stride + t < d.sampled.len := hd.sampled_fits r t hr hS'
  have hsmem : r * d.stride + t ∈ sampledElems d := ⟨r, t, hr, hS', rfl⟩
  obtain ⟨v, hv⟩ := d.sampled.read_some hvs hsi
  -- the element of `flat`
  have hlo := slot_lo hA hr t
  have hhi := slot_hi hA hr ht
  have hL := cu_le_L hA (show r + 1 ≤ d.B by omega)
  set j : Nat := Int.toNat (cu d cuv r + (t : Int)) with hj
  have hjI : ((j : Nat) : Int) = cu d cuv r + t := Int.toNat_of_nonneg hlo
  have hjL : j < d.flat.len := hd.flat_fits j (by omega)
  have hjfl : j ∈ flatElems d := ⟨j, by omega, rfl⟩
  -- the generated trip, with its addresses as buffer elements
  simp only [Translated.Claims.FlattenSampled.gen__flatten_sampled_kernel_L68]
  rw [Ptr.add_int, Ptr.add_int, hmul, hpos, Buf.ptr_offset, Buf.ptr_offset,
    Ptr.add_int, Ptr.add_int, hpos, Buf.ptr_offset, Buf.ptr_offset]
  rw [show (0 : Int) + ((r * d.stride : Nat) : Int) + (t : Int) = ((r * d.stride + t : Nat) : Int) by
    push_cast; ring]
  rw [show (0 : Int) + (cuv r).toInt + (t : Int) = cu d cuv r + (t : Int) by
    simp only [cu]; ring]
  -- the load: `sampled`'s bytes are not written yet
  have hv₁ : m₁.read .i64 (d.sampled.ptr ((r * d.stride + t : Nat) : Int)).addr = some v := by
    rw [← hv]
    refine Mem.read_congr fun x hx => hI.2 x ?_
    rintro ⟨u, hu, hxu⟩
    have hxs : x ∈ d.sampled.elems (sampledElems d) := d.sampled.span_sub_elems hsmem hx
    have hu' : (u : Int) < ns d nsv r := by omega
    have hum : Int.toNat (cu d cuv r + (u : Int)) ∈ flatElems d :=
      slots_sub hA hr ⟨u, by omega, hu', rfl⟩
    have hxf : x ∈ d.flat.elems (flatElems d) := by
      refine d.flat.span_sub_elems hum ?_
      rw [Int.toNat_of_nonneg (slot_lo hA hr u)]
      exact hxu
    exact Set.disjoint_left.mp hd.flat_sampled_disj hxf hxs
  refine safe_load1 hv₁ ?_ ?_
  · intro x hx
    exact Or.inl (Or.inl (d.sampled.span_sub_elems hsmem hx))
  refine safe_last ?_
  -- the store: its element is present and untouched so far
  have hw : m₁.Writable .i64 (d.flat.ptr (cu d cuv r + (t : Int))).addr := by
    refine (Mem.writable_congr fun x hx => (hI.2 x (not_mem_iterW hx)).symm).mp ?_
    rw [← hjI]
    exact d.flat.writable hvf hjL
  refine safe_store1 hw subset_rfl fun m' hm' hfr => safe_ret ?_
  refine ⟨fun i hi => ?_, fun x hx => ?_⟩
  · rcases Nat.lt_succ_iff_lt_or_eq.mp hi with hi | rfl
    · rw [← hI.1 i hi]
      refine Mem.read_congr fun x hx => hfr x ?_
      exact Set.disjoint_left.mp (Wt_disjoint d cuv r (show i ≠ t by omega)) hx
    · rw [hm', hv]
  · have hx1 : x ∉ Mem.span .i64 (d.flat.ptr (cu d cuv r + (t : Int))).addr :=
      fun h => hx ⟨t, by omega, h⟩
    rw [hfr x hx1]
    exact hI.2 x fun ⟨u, hu, hxu⟩ => hx ⟨u, by omega, hxu⟩

theorem launch_size (d : Inst) : (launch d).size = d.B := by
  simp [launch, Launch.size_grid1]

theorem launch_pid (d : Inst) (i : Fin (launch d).size) : ((launch d).ctx i).pid 0 = i := by
  have hi : (i : Nat) < d.B := lt_of_lt_of_eq i.isLt (launch_size d)
  simp [Launch.ctx, launch, Launch.grid1, Nat.mod_eq_of_lt hi]

include hd hvf hvs hA in
/-- **One program**, request `r`: it reads inside `R`, writes its slots and leaves `Q`. -/
theorem safe_program (E : Env)
    (hcu : ∀ i0, i0 < d.B + 1 →
      init.read .i32 (d.cu_num_logits.ptr (cu_num_logitsIdx d i0)).addr = some (cuv i0))
    (hns : ∀ i0, i0 < d.B →
      init.read .i32 (d.num_sampled.ptr (num_sampledIdx d i0)).addr = some (nsv i0))
    {r : Nat} (hr : r < d.B) (c : Ctx) (hc : c.pid 0 = r) :
    Safe E (R d) (W d cuv nsv r) (fun _ m => Q d init cuv nsv r m) init ((model d).body c) := by
  have hr31 : r < 2 ^ 31 := lt_of_lt_of_le hr (le_trans hd.B_le (by norm_num))
  simp only [model, Translated.Claims.FlattenSampled._flatten_sampled_kernel,
    Translated.Claims.FlattenSampled.gen__flatten_sampled_kernel, tl.program_id, hc]
  rw [Ptr.add_int, Ptr.add_int, IntV.I32.toInt_ofNat hr31, Buf.ptr_offset, Buf.ptr_offset,
    Int.zero_add]
  refine safe_load1 (hcu r (by omega)) ?_ ?_
  · intro x hx
    exact Or.inr (d.cu_num_logits.span_sub_elems
      (show r ∈ cu_num_logitsElems d from ⟨r, by omega, rfl⟩) hx)
  refine safe_load1 (hns r hr) ?_ ?_
  · intro x hx
    exact Or.inl (Or.inr (d.num_sampled.span_sub_elems
      (show r ∈ num_sampledElems d from ⟨r, hr, rfl⟩) hx))
  refine safe_last ?_
  have h0 : (IntV.ofInt 0 : I32).toInt = 0 := i32_ofInt_toInt (by norm_num) (by norm_num)
  have h1 : (IntV.ofInt 1 : I32).toInt = 1 := i32_ofInt_toInt (by norm_num) (by norm_num)
  have hns31 := i32_lt (nsv r)
  have hrange : tl.RangeOk (IntV.ofInt 0 : I32) (nsv r) (IntV.ofInt 1 : I32) := by
    refine ⟨?_, ?_, ?_, ?_⟩ <;> simp only [h0, h1, IntV.maxInt] <;> norm_num
    omega
  have htc : tl.tripCount (IntV.ofInt 0 : I32).toInt (nsv r).toInt (IntV.ofInt 1 : I32).toInt =
      (ns d nsv r).toNat := by
    rw [h0, h1]; simp [tl.tripCount, ns]
  refine Safe.mono (safe_forRange (k := pure) (Wk := ∅) hrange
    (fun t _ m => Inv d init cuv r t m) (Wt d cuv r) ?_ ?_ ?_ ?_ ?_) (fun _ _ h => h) ?_
  · intro t u htu _
    exact Wt_disjoint d cuv r (by omega)
  · exact Set.disjoint_empty _
  · exact ⟨fun i hi => absurd hi (Nat.not_lt_zero i), fun x _ => rfl⟩
  · intro t ht _ m₁ hI
    rw [htc] at ht
    exact safe_trip hd hvf hvs hA E hr (by omega) hI
  · intro _ m₁ hI
    refine safe_ret ?_
    intro i hi
    rw [htc] at hI
    exact hI.1 i hi
  · rw [htc]
    rintro x (⟨t, ht, hxt⟩ | hx)
    · have ht' : (t : Int) < ns d nsv r := by omega
      have hS : t < d.stride := by
        have := (hA.counts r hr).2; omega
      refine ⟨Int.toNat (cu d cuv r + (t : Int)), ⟨t, hS, ht', rfl⟩, ?_⟩
      rw [Int.toNat_of_nonneg (slot_lo hA hr t)]
      exact hxt
    · exact hx.elim

end Program

/-! ## The launch -/

/-- **The claim.** -/
theorem main : claim.Holds := by
  intro P _ d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  obtain ⟨hvf, hvs, -, -, cuv, nsv, hcu, hns, hA⟩ := hpre
  have hB : ∀ i : Fin (launch d).size, (i : Nat) < d.B := fun i =>
    lt_of_lt_of_eq i.isLt (launch_size d)
  refine correct_of_safe (fun _ => R d) (fun i => W d cuv nsv i)
    (fun i m => Q d init cuv nsv i m) (Launch.valid_grid1 hd.grid_x hd.blocks)
    (fun i => safe_program hd hvf hvs hA _ hcu hns (hB i) _ (launch_pid d i)) ?_ ?_ ?_
  · intro i j hij
    exact Disjoint.union_right (W_R hd hA (hB i))
      (W_W hA (hB i) (hB j) fun h => hij (Fin.ext h))
  · intro i
    exact (W_R hd hA (hB i)).symm
  intro fin hloc hfr
  have hfin : ∀ r, r < d.B → ∀ i, i < (ns d nsv r).toNat →
      fin.read .i64 (d.flat.ptr (cu d cuv r + (i : Int))).addr =
        init.read .i64 (d.sampled.ptr (sampledIdx d r i)).addr := by
    intro r hr i hi
    obtain ⟨m, hQ, hag⟩ := hloc ⟨r, lt_of_lt_of_eq hr (launch_size d).symm⟩
    refine Eq.trans ?_ (hQ i hi)
    refine Mem.read_congr fun x hx => hag x (Or.inr ?_)
    have hi' : (i : Int) < ns d nsv r := by omega
    have hS : i < d.stride := by
      have := (hA.counts r hr).2; omega
    refine ⟨Int.toNat (cu d cuv r + (i : Int)), ⟨i, hS, hi', rfl⟩, ?_⟩
    rw [Int.toNat_of_nonneg (slot_lo hA hr i)]
    exact hx
  have hsread : ∀ i0 i1, i0 < d.B → i1 < d.stride →
      init.read .i64 (d.sampled.ptr (sampledIdx d i0 i1)).addr =
        some (pick init d.sampled (sampledIdx d i0 i1)) := by
    intro i0 i1 h0 h1
    obtain ⟨v, hv⟩ := d.sampled.read_some hvs (hd.sampled_fits i0 i1 h0 h1)
    exact read_pick hv
  refine ⟨pick fin d.flat, fun i0 i1 => pick init d.sampled (sampledIdx d i0 i1), cuv, nsv,
    fun i0 hi0 => ?_, hsread, hcu, hns, ⟨fun r hr i hi => ?_⟩, fun z hz => ?_⟩
  · -- every element of `flat` is read in `fin`
    by_cases hw : ∃ r, r < d.B ∧ i0 ∈ slots d cuv nsv r
    · obtain ⟨r, hr, i, hS, hi, rfl⟩ := hw
      have hcast := Int.toNat_of_nonneg (slot_lo hA hr i)
      have h := hfin r hr i (by omega)
      rw [← hcast] at h
      rw [hsread r i hr hS] at h
      exact read_pick h
    · simp only [not_exists, not_and] at hw
      obtain ⟨v, hv⟩ := d.flat.read_some hvf (hd.flat_fits i0 hi0)
      have h : fin.read .i64 (d.flat.ptr (i0 : Int)).addr = some v := by
        rw [← hv]
        refine Mem.read_congr fun x hx => hfr x fun i hxi => ?_
        exact not_mem_elems (hw i (hB i)) hx hxi
      exact read_pick h
  · -- the copied tokens
    have hi' : (i : Int) < ns d nsv r := by omega
    have hS : i < d.stride := by
      have := (hA.counts r hr).2; omega
    have h := hfin r hr i hi
    rw [← Int.toNat_of_nonneg (slot_lo hA hr i), hsread r i hr hS] at h
    exact pick_eq h
  · -- the frame
    refine hfr z fun i hzi => hz (d.flat.elems_mono ?_ hzi)
    rintro e ⟨k, hk, hk', rfl⟩
    exact ⟨i, k, hB i, hk, hk', rfl⟩

end Claims.FlattenSampled
