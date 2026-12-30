import Proof.Count

/-!
# `dcp_local_seq_lens_i32`: definitions and facts

Program `p` of the grid `cdiv(max_num_reqs, 128)` serves the entries of its block: it reads the
`seq_lens` elements of its block below `num_reqs` (`Block.Tile p 128 N`) and writes the
`dcp_local_seq_lens` elements of its block below `max_num_reqs` (`Block.Tile p 128 M`). The values
are read from the initial memory (`pick`).
-/

namespace Claims.DcpLocalSeqLens

open TVA Block

/-- The number of programs, `cdiv(max_num_reqs, 128)`. -/
def G (d : Inst) : Nat := (d.M + 128 - 1) / 128

/-- The element `j` of a buffer in memory `m` (a default where it cannot be read). -/
def pick {dt : DType} (m : Mem) (b : Buf dt) (j : Nat) : dt.Val :=
  (m.read dt (b.ptr j).addr).getD default

/-- What `out[j]` must hold: the request's local length below `num_reqs`, `0` above. -/
def val (d : Inst) (m : Mem) (j : Nat) : ℤ :=
  if j < d.N then owned d (pick m d.seq_lens j).toInt else 0

/-- Program `p` reads its block of `seq_lens` (the entries below `num_reqs`). -/
def R (d : Inst) (p : Nat) : Set Int := d.seq_lens.tile p 128 d.N

/-- Program `p` writes its block of `out` (the entries below `max_num_reqs`). -/
def W (d : Inst) (p : Nat) : Set Int := d.out.tile p 128 d.M

/-- After program `p`, each element of its block of `out` holds `val`. -/
def Q (d : Inst) (init : Mem) (p : Nat) (m : Mem) : Prop :=
  ∀ j, Tile p 128 d.M j → ∃ r, m.read .i32 (d.out.ptr j).addr = some r ∧ r.toInt = val d init j

/-! ## Facts -/

theorem pick_eq {dt : DType} {m : Mem} {b : Buf dt} {j : Nat} {v : dt.Val}
    (h : m.read dt (b.ptr j).addr = some v) : pick m b j = v := by
  simp only [pick, h, Option.getD_some]

theorem read_pick {dt : DType} {m : Mem} {b : Buf dt} {j : Nat} {v : dt.Val}
    (h : m.read dt (b.ptr j).addr = some v) : m.read dt (b.ptr j).addr = some (pick m b j) := by
  rw [pick_eq h]; exact h

/-- A storage that holds every element `i < n` (`*_fits`, the index the identity) has at least `n` elements. -/
theorem len_of_fits {n len : Nat} (h : ∀ i, i < n → i < len) : n ≤ len := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · exact Nat.zero_le _
  · have := h (n - 1) (by omega); omega

theorem out_len {d : Inst} (hd : d.ok) : d.M ≤ d.out.len := len_of_fits hd.out_fits
theorem sl_len {d : Inst} (hd : d.ok) : d.N ≤ d.seq_lens.len := len_of_fits hd.seq_lens_fits

/-- The grid's programs have `int32` offsets that do not wrap. -/
theorem fits {d : Inst} (hd : d.ok) {p : Nat} (hp : p < G d) : Fits p 128 :=
  fits_of_grid_pow2 (e := 7) (by norm_num) (by norm_num) hd.M_int32 hp

/-- The generated offsets are the block pattern's. -/
theorem offs_eq (c : Ctx) :
    ((bc (tl.program_id c 0 * (IntV.ofInt 128 : I32)) : Tensor [128] I32) + (tl.arange 0 128) : Tensor [128] I32)
      = Block.offs (c.pid 0) 128 := by
  refine Tensor.ext (funext fun i => ?_)
  rfl

/-- The generated mask is the block pattern's. -/
theorem mask_eq (p n : Nat) :
    Tensor.lt (Block.offs p 128 : Tensor [128] I32) (bc (IntV.ofNat n : I32) : Tensor [128] I32) =
      Block.mask p 128 n := rfl

/-- `a // b` is defined for every `a` when `b > 0` (no division by zero, and `b ≠ -1`). -/
theorem div?_some {a b : I32} (hb : 0 < b.toInt) : ∃ q, a.div? b = some q := by
  have h0 : b.bits ≠ 0 := by intro h; simp [IntV.toInt, h] at hb
  have h1 : b.bits ≠ -1 := by intro h; simp [IntV.toInt, h] at hb
  exact ⟨⟨a.bits.sdiv b.bits⟩, by simp only [IntV.div?, h0, h1, and_false, ↓reduceIte]⟩

/-- `a % b` is defined for every `a` when `b > 0`. -/
theorem rem?_some {a b : I32} (hb : 0 < b.toInt) : ∃ q, a.rem? b = some q := by
  have h0 : b.bits ≠ 0 := by intro h; simp [IntV.toInt, h] at hb
  have h1 : b.bits ≠ -1 := by intro h; simp [IntV.toInt, h] at hb
  exact ⟨⟨a.bits.srem b.bits⟩, by simp only [IntV.rem?, h0, h1, and_false, ↓reduceIte]⟩

/-- An element of a tile is a lane of its block. -/
theorem tile_lane' {p n j : Nat} (h : Tile p 128 n j) : ∃ l : Fin (128 - 0), j = p * 128 + l := by
  obtain ⟨h1, h2, -⟩ := h
  exact ⟨⟨j - p * 128, by omega⟩, by show j = p * 128 + (j - p * 128); omega⟩

end Claims.DcpLocalSeqLens
