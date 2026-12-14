import Claim
import TVA.Proof

/-!
# `route_histogram_i32`: definitions and the structural facts

The grid, the cells shared through the atomics, the per-program postcondition, and the launch
facts (`Valid`, `debug`, fitting block arithmetic).
-/

namespace Claims.RouteHistogram

open TVA
open TVA.Block

/-- Lane `l` of the mask `pid * BLOCK + arange < num_pairs`, as `Tensor.get` reads it. -/
theorem mask_get {p B n : Nat} (hfit : Fits p B) (hn : n < 2 ^ 31) (l : Fin (B - 0)) :
    (mask p B n).get (l, ()) = decide (p * B + l < n) := Block.mask_lane hfit hn l

/-- Lane `l` of `offs`, as `Tensor.get` reads it. -/
theorem lane_get {p B : Nat} (hfit : Fits p B) (l : Fin (B - 0)) :
    ((offs p B).get (l, ())).toInt = ((p * B + l : Nat) : Int) := Block.lane_toInt hfit l

/-- The number of programs, `cdiv(max(n, 1), BLOCK)`. -/
abbrev grid (d : Inst) : Nat := (max d.n 1 + d.block - 1) / d.block

/-- The cells shared through the atomics: the first `NUM_BUCKETS` elements of `counts`. -/
def cells (d : Inst) : Set (DType × Int) :=
  {c | ∃ b : Nat, b < d.numBuckets ∧ c = (DType.i32, (d.counts.ptr (b : Int)).addr)}

/-- The bytes of the cells are the bytes of the elements of the tensor `counts`. -/
theorem cellBytes_cells (d : Inst) :
    cellBytes (cells d) = d.counts.elems (countsElems d) := by
  ext x
  constructor
  · rintro ⟨c, ⟨b, hb, rfl⟩, hx⟩
    exact ⟨b, ⟨b, hb, rfl⟩, hx⟩
  · rintro ⟨b, ⟨i0, hi0, hb⟩, hx⟩
    have hb' : b = i0 := hb
    subst hb'
    exact ⟨_, ⟨b, hi0, rfl⟩, hx⟩

/-- The bytes the private part of a program may read: the elements of the tensor `token_slots`,
and those of `group_ids` when the kernel has groups. -/
def Rpriv (d : Inst) : Set Int :=
  d.tokenSlots.elems (tokenSlotsElems d) ∪
    (if d.hasGroups = true then d.groupIds.elems (groupIdsElems d) else ∅)

/-- The shared cells are not read privately: `counts` shares no byte with the inputs. -/
theorem disjoint_cellBytes_Rpriv {d : Inst} (hd : d.ok) :
    Disjoint (cellBytes (cells d)) (Rpriv d) := by
  rw [cellBytes_cells]
  refine Set.disjoint_left.mpr ?_
  intro x hx1 hx2
  rcases hx2 with h2 | h2
  · exact Set.disjoint_left.mp hd.counts_tokenSlots_disj hx1 h2
  · by_cases hg : d.hasGroups = true
    · rw [ite_eq_left hg] at h2
      exact Set.disjoint_left.mp (hd.counts_groupIds_disj hg) hx1 h2
    · rw [ite_eq_right hg] at h2
      exact h2

/-! ## The values the buffers hold

The generated `Pre` says only that the storages are valid; the values are what the initial memory
reads there (`pk`, the value an element holds, `default` if its bytes were absent, which `Valid`
excludes). -/

/-- The value an `int32` element holds in `m`. -/
def pk (m : Mem) (b : Buf .i32) (j : Nat) : I32 := (m.read .i32 (b.ptr (j : Int)).addr).getD default

theorem read_pk {b : Buf .i32} {m : Mem} (hv : b.Valid m) {i : Nat} (hi : i < b.len) :
    m.read .i32 (b.ptr (i : Int)).addr = some (pk m b i) := by
  obtain ⟨v, hv'⟩ := b.read_some hv hi
  simp only [pk, hv', Option.getD_some]

/-- The initial values of `token_slots`. -/
def tsV (d : Inst) (init : Mem) : Nat → I32 := pk init d.tokenSlots
/-- The initial values of `group_ids`. -/
def giV (d : Inst) (init : Mem) : Nat → I32 := pk init d.groupIds
/-- The initial values of `counts`. -/
def cntV (d : Inst) (init : Mem) : Nat → I32 := pk init d.counts

/-- The bucket of pair `p` (the spec's `bucket`) at the initial values. -/
abbrev bk (d : Inst) (init : Mem) (p : Nat) : Nat := bucket d (tsV d init) (giV d init) p

/-- The number of pairs `p < n` in bucket `b`. -/
def pairCount (d : Inst) (init : Mem) (b : Nat) : Nat :=
  ((Finset.range d.n).filter (fun p => bk d init p = b)).card

/-- A tensor of the identity view that fits has at most `len` elements. -/
theorem len_of_fits {n len : Nat} (idx : Nat → Nat) (hid : ∀ i, idx i = i)
    (h : ∀ i, i < n → idx i < len) : n ≤ len := by
  rcases Nat.eq_zero_or_pos n with h0 | h0
  · omega
  · have := h (n - 1) (by omega)
    rw [hid] at this
    omega

theorem Inst.ok.tokenSlots_len {d : Inst} (hd : d.ok) :
    (d.n + d.width - 1) / d.width ≤ d.tokenSlots.len :=
  len_of_fits (tokenSlotsIdx d) (fun _ => rfl) hd.tokenSlots_fits

theorem Inst.ok.groupIds_len {d : Inst} (hd : d.ok) (hg : d.hasGroups = true) :
    d.n ≤ d.groupIds.len :=
  len_of_fits (groupIdsIdx d) (fun _ => rfl) (hd.groupIds_fits hg)

theorem Inst.ok.counts_len {d : Inst} (hd : d.ok) : d.numBuckets ≤ d.counts.len :=
  len_of_fits (countsIdx d) (fun _ => rfl) hd.counts_fits

/-- Every shape of the launch is Triton's: in particular `[BLOCK]`. -/
theorem blocks_block {d : Inst} (hd : d.ok) : Shape.TritonOk [d.block] :=
  hd.blocks _ (by unfold blockShapes; split <;> simp)

theorem Inst.ok.block_pow2 {d : Inst} (hd : d.ok) : ∃ e, d.block = 2 ^ e := by
  have := (blocks_block hd).1 d.block (by simp)
  exact this

theorem Inst.ok.block_le {d : Inst} (hd : d.ok) : d.block ≤ 2 ^ 20 := by
  have := (blocks_block hd).2
  simpa using this

/-- The increment an atomic step makes to the `int32` cell at `a`: `new - old` when the step is
on that cell, `0` otherwise. -/
def stepInc (a : Int) (s : AtomicStep) : I32 :=
  if h : s.d = DType.i32 ∧ s.a = a then
    (h.1 ▸ s.new : DType.i32.Val) - (h.1 ▸ s.old : DType.i32.Val)
  else 0

/-- A step on the cell itself increments it by `new - old`. -/
theorem stepInc_self {a : Int} (o n : I32) : stepInc a ⟨DType.i32, a, o, n⟩ = n - o := by
  simp [stepInc]

/-- A step on another cell increments this one by `0`. -/
theorem stepInc_ne {a a' : Int} (o n : I32) (ha : a' ≠ a) : stepInc a ⟨DType.i32, a', o, n⟩ = 0 := by
  simp [stepInc, ha]

/-- The number of program `p`'s lanes that are enabled and in bucket `b`. -/
def progCount (d : Inst) (init : Mem) (p b : Nat) : Nat :=
  ((Finset.range d.block).filter
    (fun l => p * d.block + l < d.n ∧ bk d init (p * d.block + l) = b)).card

/-- What program `p` leaves in the shared cells: every step it logs is on a cell, and the log adds
its own pairs to each bucket. -/
def Qset (d : Inst) (init : Mem) (p : Nat) (log : List AtomicStep) (_m : Mem) : Prop :=
  (∀ s ∈ log, (s.d, s.a) ∈ cells d) ∧
    ∀ b : Nat, b < d.numBuckets →
      (log.map (stepInc (d.counts.ptr (b : Int)).addr)).sum = IntV.ofNat (progCount d init p b)

/-- `Qset` does not depend on the order of the log. -/
theorem Qset_perm (d : Inst) (init : Mem) (p : Nat) :
    PermInv (fun (_ : Unit) (log : List AtomicStep) (m : Mem) => Qset d init p log m) := by
  intro _ l l' m hpl h
  obtain ⟨h1, h2⟩ := h
  refine ⟨fun s hs => h1 s (hpl.mem_iff.mpr hs), fun b hb => ?_⟩
  rw [← h2 b hb]
  exact (List.Perm.sum_eq (hpl.map (stepInc (d.counts.ptr (b : Int)).addr))).symm

/-! ## The launch -/

theorem block_pos {d : Inst} (hd : d.ok) : 0 < d.block := by
  obtain ⟨e, he⟩ := hd.block_pow2
  rw [he]; exact Nat.two_pow_pos e

/-- `max n 1` fits `int32`. -/
theorem n_max_lt {d : Inst} (hd : d.ok) : max d.n 1 < 2 ^ 31 := by
  have := hd.n_int32; omega

/-- The launch has `grid d` programs. -/
theorem launch_size (d : Inst) : (launch d).size = grid d := Launch.size_grid1 _ _ _

/-- Program `i` of the launch has `program_id(0) = i`. -/
theorem launch_pid (d : Inst) (i : Fin (launch d).size) : ((launch d).ctx i).pid 0 = i := by
  have hi : (i : Nat) < grid d := lt_of_lt_of_eq i.isLt (launch_size d)
  simp [Launch.ctx, launch, Launch.grid1, Nat.mod_eq_of_lt hi]

/-- The launch has `debug = false`. -/
theorem launch_debug (d : Inst) : (launch d).debug = false := rfl

/-- The grid fits `int32`. -/
theorem grid_lt {d : Inst} (hd : d.ok) : grid d < 2 ^ 31 := by
  have hB := block_pos hd
  have hn := n_max_lt hd
  show (max d.n 1 + d.block - 1) / d.block < 2 ^ 31
  rw [Nat.div_lt_iff_lt_mul hB]
  have : 2 ^ 31 * 1 ≤ 2 ^ 31 * d.block := Nat.mul_le_mul_left _ hB
  omega

/-- The launch is valid. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid :=
  Launch.valid_grid1 (n := grid d) hd.grid_x hd.blocks

/-- Every program of the grid has `int32` offsets that do not wrap. -/
theorem fits {d : Inst} (hd : d.ok) {p : Nat} (hp : p < grid d) : Fits p d.block := by
  obtain ⟨e, he⟩ := hd.block_pow2
  have he20 : e ≤ 20 := by
    have h := hd.block_le
    rw [he] at h
    exact (Nat.pow_le_pow_iff_right (by norm_num)).mp h
  exact fits_of_grid_pow2 (n := max d.n 1) he (by omega) (n_max_lt hd) hp

/-- Every pair below `n` is in the block of a program of the grid. -/
theorem div_lt_grid {d : Inst} (hd : d.ok) {j : Nat} (hj : j < d.n) : j / d.block < grid d := by
  have hB := block_pos hd
  show j / d.block < (max d.n 1 + d.block - 1) / d.block
  rw [Nat.div_lt_iff_lt_mul hB]
  have h1 := Nat.div_add_mod (max d.n 1 + d.block - 1) d.block
  have h2 := Nat.mod_lt (max d.n 1 + d.block - 1) hB
  have : j < max d.n 1 := by omega
  rw [Nat.mul_comm] at h1
  omega

/-! ## The program -/

/-! ## The kernel's pieces

The proof reads the model's body as these pieces: `route_bucket_ids` (source lines 62-89) and `_add_counts` (lines 92-106), inlined at their one call; `body_eq` is the model's body, which is this program.
-/

/-- `route_bucket_ids` (source lines 62–89), inlined at its one call (lines 127–138), written with
the rest of the kernel as its continuation `k` (the call's result is the argument of
`_add_counts`; a Lean `do` block is flat, as the inlined code is). The pointers are `*i32` (without
groups `group_ids_ptr` is the host's placeholder, `token_slots`, never read). The constexprs are
Lean parameters; `if HAS_GROUPS:` and `if GROUPS_PER_SLOT == 1:` are compile-time conditions,
written as Lean `if`s on the constexprs. -/
def route_bucket_ids_k {B : Nat} {α : Type} (group_ids_ptr token_slots_ptr : Ptr .i32)
    (pair_ids : Tensor [B] I32) (pair_mask : Tensor [B] Bool)
    (GROUPS_PER_SLOT MAX_LORAS WIDTH : Nat) (HAS_GROUPS : Bool)
    (k : Tensor [B] I32 → Prog α) : Prog α := do
  -- line 75: `pair_ids // WIDTH`: the constexpr `WIDTH` built in `int32` (the operator's dtype),
  -- and `//` the truncating `tl.idiv`
  let token_ids ← tl.idiv pair_ids (tl.full [B] (IntV.ofNat WIDTH : I32))
  -- line 76: the masked load; `other=-1` is the `int32` `-1`
  let slots ← tl.load (token_slots_ptr + token_ids) (some pair_mask)
      (some (tl.full [B] (IntV.ofInt (-1) : I32)))
  -- line 77: `(slots >= 0) & (slots < MAX_LORAS)`: signed `int32` comparisons with the
  -- constants, then `&`
  let live := ((tl.full [B] (IntV.ofInt 0 : I32)).le slots).and
    (slots.ltS (IntV.ofNat MAX_LORAS))
  -- line 78: `slots.to(tl.int32)` of an `int32` tensor: nothing (no conversion is emitted)
  let slots : Tensor [B] I32 := slots
  -- lines 79-88: `HAS_GROUPS`, `GROUPS_PER_SLOT == 1` are compile-time conditions, written as Lean
  -- `if`s; `live` and `buckets` leave the branch as a pair (`live` is rebound inside)
  let (live, buckets) : Tensor [B] Bool × Tensor [B] I32 ←
    if HAS_GROUPS = true then do
      -- line 80: the masked load of the pair's group, `other=-1`
      let groups ← tl.load (group_ids_ptr + pair_ids) (some pair_mask)
          (some (tl.full [B] (IntV.ofInt (-1) : I32)))
      -- line 81
      let live := live.and ((tl.full [B] (IntV.ofInt 0 : I32)).le groups)
      let (buckets, live) : Tensor [B] I32 × Tensor [B] Bool ←
        if GROUPS_PER_SLOT = 1 then do
          -- line 83: `buckets = slots`
          let buckets : Tensor [B] I32 := slots
          pure (buckets, live)
        else do
          -- line 85
          let live := live.and (groups.ltS (IntV.ofNat GROUPS_PER_SLOT))
          -- line 86: the wrapping `int32` `*` (the constexpr built in `int32`) and `+`;
          -- `groups.to(tl.int32)` is nothing
          let buckets : Tensor [B] I32 := slots * (IntV.ofNat GROUPS_PER_SLOT : I32) + groups
          pure (buckets, live)
      pure (live, buckets)
    else do
      -- line 88
      let buckets : Tensor [B] I32 := slots
      pure (live, buckets)
  -- line 89
  k (tl.where live buckets (tl.full [B] (IntV.ofInt (-1) : I32)))

/-- `route_bucket_ids` as a program with a result (its continuation is `pure`). -/
def route_bucket_ids {B : Nat} (group_ids_ptr token_slots_ptr : Ptr .i32)
    (pair_ids : Tensor [B] I32) (pair_mask : Tensor [B] Bool)
    (GROUPS_PER_SLOT MAX_LORAS WIDTH : Nat) (HAS_GROUPS : Bool) : Prog (Tensor [B] I32) :=
  route_bucket_ids_k group_ids_ptr token_slots_ptr pair_ids pair_mask GROUPS_PER_SLOT MAX_LORAS
    WIDTH HAS_GROUPS pure

/-- `_add_counts` (source lines 92–106) on the path `BINS == 0` (line 102): the
`if BINS == 0:` (line 101) is a compile-time condition on the constexpr. -/
def add_counts_plain {B : Nat} (counts_ptr : Ptr .i32) (bucket_ids : Tensor [B] I32)
    (mask : Tensor [B] Bool) (NUM_BUCKETS : Nat) : Prog Unit := do
  -- line 100: the constexpr `NUM_BUCKETS - 1` (Python's, an integer difference) built in `int32`;
  -- signed `< 0`
  let buckets := tl.where (bucket_ids.ltS (IntV.ofInt 0 : I32))
    (tl.full [B] (IntV.ofInt ((NUM_BUCKETS : Int) - 1) : I32)) bucket_ids
  -- line 102: one `tl.atomic_add` per enabled lane (the caller's `pair_mask`) of the `int32`
  -- `1` (a constant built in `int32`, broadcast to `[B]`; the pointer's dtype already), with the
  -- defaults `sem="acq_rel"`, `scope="gpu"`; its result is unused
  tl.atomic_add_unused (counts_ptr + buckets) (tl.full [B] (IntV.ofInt 1 : I32)) (some mask)

/-- `_add_counts` (source lines 92–106) on the `tl.histogram` path (lines 104–106), `BINS > 0`. -/
def add_counts_hist {B : Nat} (counts_ptr : Ptr .i32) (bucket_ids : Tensor [B] I32)
    (mask : Tensor [B] Bool) (NUM_BUCKETS BINS : Nat) : Prog Unit := do
  -- line 100, as above
  let buckets := tl.where (bucket_ids.ltS (IntV.ofInt 0 : I32))
    (tl.full [B] (IntV.ofInt ((NUM_BUCKETS : Int) - 1) : I32)) bucket_ids
  -- line 104: a masked-off lane goes to bin `BINS - 1` (Python's integer difference, built in `int32`)
  let mine ← tl.histogram (tl.where mask buckets (tl.full [B] (IntV.ofInt ((BINS : Int) - 1) : I32))) BINS
  -- line 105
  let bins := tl.arange 0 BINS
  -- line 106: `(bins < NUM_BUCKETS) & (mine > 0)` (signed `int32`), one `tl.atomic_add` per
  -- enabled bin with the defaults `sem="acq_rel"`, `scope="gpu"`; its result is unused
  tl.atomic_add_unused (counts_ptr + bins) mine
    (some ((bins.ltS (IntV.ofNat NUM_BUCKETS : I32)).and ((tl.full [BINS] (IntV.ofInt 0 : I32)).lt mine)))

/-- `_add_counts` (source lines 92–106), inlined at its one call: `if BINS == 0:` (line 101) is a
compile-time condition, written as a Lean `if` on the constexpr (the two paths are the defs above). -/
def add_counts {B : Nat} (counts_ptr : Ptr .i32) (bucket_ids : Tensor [B] I32)
    (mask : Tensor [B] Bool) (NUM_BUCKETS BINS : Nat) : Prog Unit :=
  if BINS = 0 then add_counts_plain counts_ptr bucket_ids mask NUM_BUCKETS
  else add_counts_hist counts_ptr bucket_ids mask NUM_BUCKETS BINS

/-- The model writes the rest of the kernel as the continuation of `route_bucket_ids` (the
translation is flat); as a `bind` of `route_bucket_ids` it is the same program. -/
theorem route_bucket_ids_k_eq {B : Nat} {α : Type} (g t : Ptr .i32) (pair_ids : Tensor [B] I32)
    (pair_mask : Tensor [B] Bool) (gps ml w : Nat) (hg : Bool) (k : Tensor [B] I32 → Prog α) :
    route_bucket_ids_k g t pair_ids pair_mask gps ml w hg k =
      (route_bucket_ids g t pair_ids pair_mask gps ml w hg).bind k := by
  have ite_bind : ∀ {β γ : Type} (c : Prop) [Decidable c] (a b : Prog β) (f : β → Prog γ),
      (if c then a else b).bind f = if c then a.bind f else b.bind f := by
    intro β γ c _ a b f
    split <;> rfl
  simp only [route_bucket_ids, route_bucket_ids_k, Prog.bind_eq, Prog.pure_eq, Prog.bind_assoc,
    Prog.ret_bind, ite_bind]

theorem body_eq (d : Inst) (c : Ctx) :
    (model d).body c =
      (do
        let pair_ids := tl.program_id c 0 * (IntV.ofNat d.block : I32) + tl.arange 0 d.block
        let pair_mask := pair_ids.ltS (IntV.ofNat d.n)
        let bucket_ids ← route_bucket_ids (d.groupIds.ptr 0) (d.tokenSlots.ptr 0) pair_ids
          pair_mask d.gps d.maxLoras d.width d.hasGroups
        add_counts (d.counts.ptr 0) bucket_ids pair_mask d.numBuckets d.bins) := by
  have key : (model d).body c =
      (do
        let pair_ids := tl.program_id c 0 * (IntV.ofNat d.block : I32) + tl.arange 0 d.block
        let pair_mask := pair_ids.ltS (IntV.ofNat d.n)
        route_bucket_ids_k (d.groupIds.ptr 0) (d.tokenSlots.ptr 0) pair_ids pair_mask
          d.gps d.maxLoras d.width d.hasGroups
          (fun bucket_ids => add_counts (d.counts.ptr 0) bucket_ids pair_mask d.numBuckets d.bins)) := by
    cases hg : d.hasGroups
    · simp only [model, Translated.Claims.RouteHistogram._route_histogram_kernel, hg,
        Bool.false_eq_true, ↓reduceIte]
      rfl
    · simp only [model, Translated.Claims.RouteHistogram._route_histogram_kernel, hg,
        ↓reduceIte]
      rfl
  rw [key]
  simp only [route_bucket_ids_k_eq]
  rfl

/-- The body of program `i`, with the lanes of the kernel written out. -/
theorem body_pid (d : Inst) (i : Fin (launch d).size) :
    (model d).body ((launch d).ctx i) =
      (do
        let pair_ids := offs (i : Nat) d.block
        let pair_mask := mask (i : Nat) d.block d.n
        let bucket_ids ← route_bucket_ids (d.groupIds.ptr 0) (d.tokenSlots.ptr 0) pair_ids
          pair_mask d.gps d.maxLoras d.width d.hasGroups
        add_counts (d.counts.ptr 0) bucket_ids pair_mask d.numBuckets d.bins) := by
  rw [body_eq]
  simp only [tl.program_id, launch_pid, offs, mask]

end Claims.RouteHistogram
