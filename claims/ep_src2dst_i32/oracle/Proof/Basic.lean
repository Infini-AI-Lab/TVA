import Claim
import TVA.Proof

/-!
# `ep_src2dst_i32`: shared definitions

The launch, the two parts of a program (the search for `first_nonnegative`, then the block), the
footprints of one program and its postcondition.
-/

namespace Claims.EpSrc2Dst

open TVA Block

/-! ## Values read from a memory -/

/-- The signed value of element `i` of an `int32` buffer in `m` (`0` when absent). -/
def val32 (m : Mem) (b : Buf .i32) (i : Nat) : Int :=
  match m.read .i32 (b.ptr (i : Int)).addr with
  | some x => x.toInt
  | none => 0

/-- The signed value of element `i` of an `int64` buffer in `m` (`0` when absent). -/
def val64 (m : Mem) (b : Buf .i64) (i : Nat) : Int :=
  match m.read .i64 (b.ptr (i : Int)).addr with
  | some x => x.toInt
  | none => 0

/-- The sorted id at position `i`, `sorted_topk_ids[i]`. -/
def sid (d : Inst) (m : Mem) (i : Nat) : Int := val32 m d.sorted i

/-- The slot that lands at sorted position `i`, `reorder_ids[i]`. -/
def rid (d : Inst) (m : Mem) (i : Nat) : Int := val64 m d.reorder i

/-- The number of negative ids among the first `n` sorted ids, read from `m`. -/
def nnegM (d : Inst) (m : Mem) : Nat :=
  ((Finset.range d.n).filter (fun j => sid d m j < 0)).card

theorem sid_of_read {d : Inst} {m : Mem} {j : Nat} {v : I32}
    (h : m.read .i32 (d.sorted.ptr (j : Int)).addr = some v) : sid d m j = v.toInt := by
  simp only [sid, val32, h]

theorem rid_of_read {d : Inst} {m : Mem} {j : Nat} {v : I64}
    (h : m.read .i64 (d.reorder.ptr (j : Int)).addr = some v) : rid d m j = v.toInt := by
  simp only [rid, val64, h]

/-! ## What `Inst.ok` gives -/

theorem sorted_len {d : Inst} (hd : d.ok) : d.n ≤ d.sorted.len := by
  rcases Nat.eq_zero_or_pos d.n with h | h
  · omega
  · have := hd.sorted_fits (d.n - 1) (by omega); simp only [sortedIdx] at this; omega

theorem reorder_len {d : Inst} (hd : d.ok) : d.n ≤ d.reorder.len := by
  rcases Nat.eq_zero_or_pos d.n with h | h
  · omega
  · have := hd.reorder_fits (d.n - 1) (by omega); simp only [reorderIdx] at this; omega

theorem m_len {d : Inst} (hd : d.ok) : d.m ≤ d.src2dst.len := by
  rcases Nat.eq_zero_or_pos d.m with h | h
  · omega
  · have := hd.src2dst_fits (d.m - 1) (by omega); simp only [src2dstIdx] at this; omega

theorem sorted_sub {d : Inst} : d.sorted.elems {j | j < d.n} ⊆ d.sorted.elems (sortedElems d) :=
  d.sorted.elems_mono fun j hj => ⟨j, hj, rfl⟩

/-- Facts of `Pre` in the form the walk uses: validity, the negative ids come first, the entries
of `reorder_ids` are in range and distinct (as read from `init`). -/
theorem pf {d : Inst} {init : Mem} (hpre : Pre d init) :
    d.sorted.Valid init ∧ d.reorder.Valid init ∧ d.src2dst.Valid init ∧
    (∀ i j : Nat, i ≤ j → j < d.n → sid d init j < 0 → sid d init i < 0) ∧
    (∀ i : Nat, i < d.n → 0 ≤ rid d init i ∧ rid d init i < (d.m : Int)) ∧
    (∀ i j : Nat, i < d.n → j < d.n → rid d init i = rid d init j → i = j) := by
  obtain ⟨hvs, hvr, hvo, sorted, reorder, hs, hr, ⟨hnf, hrr, hri⟩⟩ := hpre
  have hS : ∀ j, j < d.n → sid d init j = (sorted j).toInt := fun j hj => sid_of_read (hs j hj)
  have hR : ∀ j, j < d.n → rid d init j = (reorder j).toInt := fun j hj => rid_of_read (hr j hj)
  refine ⟨hvs, hvr, hvo, ?_, ?_, ?_⟩
  · intro i j hij hj h
    rw [hS j hj] at h
    rw [hS i (by omega)]
    exact hnf i (by omega) j hj ⟨hij, h⟩
  · intro i hi
    rw [hR i hi]
    exact hrr i hi
  · intro i j hi hj h
    rw [hR i hi, hR j hj] at h
    exact hri i hi j hj (IntV.ext_toInt h)

/-! ## The launch -/

/-- The number of programs, `cdiv(n, 512)`. -/
def G (d : Inst) : Nat := (d.n + 511) / 512

theorem launch_size (d : Inst) : (launch d).size = G d := Launch.size_grid1 _ _ _

/-- Program `i` of the grid has `program_id(0) = i`. -/
theorem launch_pid (d : Inst) (i : Fin (launch d).size) : ((launch d).ctx i).pid 0 = (i : Nat) := by
  have hi : (i : Nat) < G d := lt_of_lt_of_eq i.isLt (launch_size d)
  simp only [Launch.ctx, launch, Launch.grid1]
  exact Nat.mod_eq_of_lt (by simpa [G] using hi)

/-- The launch is valid: fewer than `2^31` programs, block shape `[512]`. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid :=
  Launch.valid_grid1 hd.grid_x hd.blocks

/-- A program of the grid starts below `n`, and its block fits `int32`. -/
theorem prog_bounds {d : Inst} (hd : d.ok) {p : Nat} (hp : p < G d) : p * 512 < d.n ∧ Fits p 512 := by
  have h1 : p * 512 < d.n := by unfold G at hp; omega
  exact ⟨h1, fits_of_grid_pow2 (e := 9) (by norm_num) (by norm_num) hd.n_int32 (by unfold G at hp; omega)⟩

/-! ## The two parts of a program -/

/-- One trip of the binary search: the generated loop body. -/
abbrev searchStep := Translated.Claims.EpSrc2Dst.gen_compute_src2dst_triton_kernel_L44

/-- Lines 42–51 after the load of `sorted_topk_ids[0]` (`s0`): the binary search, or `0`. -/
def searchIte (p : Ptr .i32) (num : I32) (s0 : I32) : Prog I32 :=
  if IntV.lt s0 (IntV.ofInt 0 : I32) then do
      let left : I32 := IntV.ofInt 0
      let right : I32 := num
      let (left, _right) ← tl.whileLoop (left, right) Translated.Claims.EpSrc2Dst.gen_compute_src2dst_triton_kernel_L44_cond
        (searchStep p)
      let first_nonnegative := left
      pure first_nonnegative
    else pure (IntV.ofInt 0)

/-- Lines 53–59, with `first_nonnegative = f`. -/
def restProg (d : Inst) (c : Ctx) (f : I32) : Prog Unit := do
  let pid := tl.program_id c 0
  let dst_id : Tensor [512] I32 := (bc (pid * (IntV.ofInt 512 : I32)) : Tensor [512] I32) + (tl.arange 0 512)
  let mask : Tensor [512] Bool := Tensor.lt dst_id (bc (IntV.ofNat d.n) : Tensor [512] I32)
  let src_id : Tensor [512] I64 ← tl.load (d.reorder.ptr 0 + dst_id) (some mask)
  let packed_id : Tensor [512] I32 := tl.where (Tensor.le (bc f : Tensor [512] I32) dst_id) (dst_id - (bc f : Tensor [512] I32)) (bc (IntV.ofInt (-1) : I32) : Tensor [512] I32)
  tl.store (d.src2dst.ptr 0 + src_id) packed_id (some mask)

/-- The model's body, split in its parts. -/
theorem body_eq (d : Inst) (c : Ctx) : (model d).body c =
    (tl.load1 (d.sorted.ptr 0) >>= fun s0 =>
      searchIte (d.sorted.ptr 0) (IntV.ofNat d.n) s0 >>= restProg d c) := rfl

/-! ## Footprints -/

/-- The search's result `f`: the number `k ≤ n` of the leading negative ids. -/
def Found (d : Inst) (m : Mem) (f : I32) : Prop :=
  ∃ k : Nat, f.toInt = k ∧ k ≤ d.n ∧ ∀ j, j < d.n → (sid d m j < 0 ↔ j < k)

/-- The value `Post` asks at sorted position `j`. -/
def pval (d : Inst) (m : Mem) (j : Nat) : Int :=
  if sid d m j < 0 then -1 else (j : Int) - (nnegM d m : Int)

/-- The elements of `src2dst` program `p` writes. -/
def outE (d : Inst) (init : Mem) (p : Nat) : Set Nat :=
  {k | ∃ j, Tile p 512 d.n j ∧ rid d init j = (k : Int)}

/-- Program `p` reads all `n` sorted ids (the search) and its block of `reorder_ids`. -/
def R (d : Inst) (p : Nat) : Set Int :=
  d.sorted.elems {j | j < d.n} ∪ d.reorder.tile p 512 d.n

/-- Program `p` writes the elements `reorder_ids[j]` of its block. -/
def W (d : Inst) (init : Mem) (p : Nat) : Set Int := d.src2dst.elems (outE d init p)

/-- What program `p` leaves: each element `reorder_ids[j]` of its block holds `pval j`. -/
def Q (d : Inst) (init : Mem) (p : Nat) (m : Mem) : Prop :=
  ∀ j, Tile p 512 d.n j →
    m.read .i32 (d.src2dst.ptr (rid d init j)).addr = some (IntV.ofInt (pval d init j))

/-! ## Reading values -/

/-- The count of negative ids is the prefix length the search finds. -/
theorem nneg_eq {d : Inst} {m : Mem} {k : Nat} (hk : k ≤ d.n)
    (h : ∀ j, j < d.n → (sid d m j < 0 ↔ j < k)) : nnegM d m = k := by
  unfold nnegM
  have : (Finset.range d.n).filter (fun j => sid d m j < 0) = Finset.range k := by
    ext j
    simp only [Finset.mem_filter, Finset.mem_range]
    constructor
    · rintro ⟨hj, hs⟩; exact (h j hj).mp hs
    · intro hj; exact ⟨by omega, (h j (by omega)).mpr hj⟩
  rw [this, Finset.card_range]

end Claims.EpSrc2Dst
