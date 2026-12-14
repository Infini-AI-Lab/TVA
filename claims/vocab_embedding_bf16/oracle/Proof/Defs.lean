import Claim
import TVA.Proof

/-!
# `vocab_embedding_bf16`: the objects of the proof

The grid (`prow`, `pcol`), the footprints (`R`, `W`), the per-program result (`Q`), the value
the kernel computes for an id (`laneSel`, `wOff`), and the `int64` expressions of the kernel
(`orgT`, `addT`, `validT`, `localIdT`).
-/

namespace Claims.VocabEmbedding

open TVA

open Block

/-! ## What the proof says about a program

`tokAt`, `outVal` and `Q` are the program's own invariant (the value it leaves); `TokRows` is
the generated assumption about the id the program reads. -/

/-- The grid's `y`: `cdiv(hidden_dim, BLOCK_H)`. -/
def nColBlocks (d : Inst) : Nat := (d.hidden_dim + d.BLOCK_H - 1) / d.BLOCK_H

/-- The id at element `r` of `input_` in memory `m`, if present. -/
def tokAt (d : Inst) (m : Mem) (r : Nat) : Option Int :=
  (m.read d.idx_t (d.input_.ptr (r : Int)).addr).map idx_tInt

/-- What element `col` of the output's row for the id `v` holds: the weight's element at column
`col` of the local row (original range first), as memory holds it at the launch; `+0` otherwise. -/
def outVal (d : Inst) (init : Mem) (v : Int) (col : Nat) (c : BF16) : Prop :=
  if d.org_vocab_start_index ≤ v ∧ v < d.org_vocab_end_index then
    init.read .bf16
        (d.weight.ptr ((v - d.org_vocab_start_index) * (d.weight_stride0 : Int) + (col : Int))).addr =
      some c
  else if d.added_vocab_start_index ≤ v ∧ v < d.added_vocab_end_index then
    init.read .bf16
        (d.weight.ptr ((v - added_offset d) * (d.weight_stride0 : Int) + (col : Int))).addr =
      some c
  else c = (FloatV.ofPat 0 : BF16)

/-- The generated assumption on one id: an id of a range names a local row of the weight. -/
def TokRows (d : Inst) (v : Int) : Prop :=
  (in_org d v → v - d.org_vocab_start_index < (d.weight_rows : ℤ)) ∧
  (in_added d v → 0 ≤ v - added_offset d ∧ v - added_offset d < (d.weight_rows : ℤ))

/-- A local row of the weight (from `0`, below `weight_rows`) keeps its offsets below `2^63`. -/
theorem lt63_of_row {d : Inst} (hd : d.ok) {s : Int} (hs0 : 0 ≤ s) (hs : s < (d.weight_rows : Int)) :
    s * (d.weight_stride0 : Int) + (d.hidden_dim : Int) < 2 ^ 63 := by
  have h := hd.rows_lt
  have hst : (0 : Int) ≤ (d.weight_stride0 : Int) := by positivity
  have h1 : s ≤ (d.weight_rows : Int) - 1 := by omega
  have h2 : s * (d.weight_stride0 : Int) ≤ ((d.weight_rows : Int) - 1) * (d.weight_stride0 : Int) :=
    Int.mul_le_mul_of_nonneg_right h1 hst
  have h3 : ((2 ^ 63 : ℕ) : ℤ) = (2 : Int) ^ 63 := by norm_num
  rw [h3] at h
  linarith

/-- The vocabulary values are in `[0, 2^63)`. -/
theorem org_start_r {d : Inst} (hd : d.ok) : 0 ≤ d.org_vocab_start_index ∧ d.org_vocab_start_index < 2 ^ 63 := by
  have h := hd.vocab_range.1.1.1.1; simpa using h
theorem org_end_r {d : Inst} (hd : d.ok) : 0 ≤ d.org_vocab_end_index ∧ d.org_vocab_end_index < 2 ^ 63 := by
  have h := hd.vocab_range.1.1.1.2; simpa using h
theorem add_start_r {d : Inst} (hd : d.ok) : 0 ≤ d.added_vocab_start_index ∧ d.added_vocab_start_index < 2 ^ 63 := by
  have h := hd.vocab_range.1.2; simpa using h
theorem add_end_r {d : Inst} (hd : d.ok) : 0 ≤ d.added_vocab_end_index ∧ d.added_vocab_end_index < 2 ^ 63 := by
  have h := hd.vocab_range.2; simpa using h
theorem offset_r {d : Inst} (hd : d.ok) : -(2 ^ 63 : Int) ≤ added_offset d ∧ added_offset d < 2 ^ 63 := by
  have h := hd.offset_range; simpa using h

/-- `hidden_dim` is positive. -/
theorem hidden_pos {d : Inst} (hd : d.ok) : 0 < d.hidden_dim := hd.hidden_dim_ok.1.1
/-- `hidden_dim ≤ 2^17`. -/
theorem hidden_le {d : Inst} (hd : d.ok) : d.hidden_dim ≤ 2 ^ 17 := hd.hidden_dim_ok.2

/-- The five `int32` constants (from the translation's range assumptions). -/
theorem translated_ranges {d : Inst} (hd : d.ok) :
    (-(2 ^ 31 : Int) ≤ d.org_vocab_start_index ∧ d.org_vocab_start_index < 2 ^ 31) ∧
    (-(2 ^ 31 : Int) ≤ d.org_vocab_end_index ∧ d.org_vocab_end_index < 2 ^ 31) ∧
    (-(2 ^ 31 : Int) ≤ d.added_vocab_start_index ∧ d.added_vocab_start_index < 2 ^ 31) ∧
    (-(2 ^ 31 : Int) ≤ d.added_vocab_end_index ∧ d.added_vocab_end_index < 2 ^ 31) ∧
    (-(2 ^ 31 : Int) ≤ added_offset d ∧ added_offset d < 2 ^ 31) := by
  have h := hd.translated
  have hdt := hd.idx_t_dtype
  clear hd
  obtain ⟨dt, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14⟩ := d
  simp only at h hdt
  rcases hdt with rfl | rfl <;>
  · simp only [Translated.Claims.VocabEmbedding.vocab_parallel_embedding_kernel_ok,
      Translated.Claims.VocabEmbedding.gen_vocab_parallel_embedding_kernel_i64_ok,
      Translated.Claims.VocabEmbedding.gen_vocab_parallel_embedding_kernel_i32_ok] at h
    exact ⟨h.2.2.2.1, h.2.2.2.2.1, h.2.2.2.2.2.1, h.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.1⟩

/-- The block shape is a power of two. -/
theorem block_pow2 {d : Inst} (hd : d.ok) : ∃ e, d.BLOCK_H = 2 ^ e := by
  have := hd.blocks [d.BLOCK_H] (by simp [blockShapes])
  exact this.1 d.BLOCK_H (by simp)

/-! ## The grid -/

/-- The row of program number `i`. -/
def prow (d : Inst) (i : Nat) : Nat := i % d.n_tokens

/-- The column block of program number `i`. -/
def pcol (d : Inst) (i : Nat) : Nat := i / d.n_tokens % nColBlocks d

/-- The grid has `n_tokens * cdiv(hidden_dim, BLOCK_H)` programs. -/
theorem launch_size (d : Inst) : (launch d).size = d.n_tokens * nColBlocks d := by
  simp [Launch.size, launch, nColBlocks]

/-- `program_id(0)` of program number `i` is its row. -/
theorem launch_pid0 (d : Inst) (i : Fin (launch d).size) :
    ((launch d).ctx i).pid 0 = prow d i := by
  simp only [Launch.ctx, launch, prow, Matrix.cons_val_zero]

/-- `program_id(1)` of program number `i` is its column block. -/
theorem launch_pid1 (d : Inst) (i : Fin (launch d).size) :
    ((launch d).ctx i).pid 1 = pcol d i := by
  simp only [Launch.ctx, launch, pcol, nColBlocks, Matrix.cons_val_one, Matrix.cons_val_zero]

/-- `BLOCK_H` is positive. -/
theorem block_pos {d : Inst} (hd : d.ok) : 0 < d.BLOCK_H := by
  obtain ⟨e, hB⟩ := block_pow2 hd
  rw [hB]; exact Nat.two_pow_pos e

/-- The launch is valid: the grid is within CUDA's limits and the block shape is a power of two. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid := by
  refine ⟨hd.grid_x, hd.grid_y, ?_, ?_, rfl, rfl, rfl, hd.blocks⟩
  · show (1 : Nat) < 2 ^ 16
    norm_num
  · rw [launch_size]; simpa [nColBlocks] using hd.grid_size

/-- Program number `i` is its row and its column block. -/
theorem prow_pcol {d : Inst} (i : Fin (launch d).size) :
    (i : Nat) = prow d i + d.n_tokens * pcol d i := by
  have hsz : (i : Nat) < d.n_tokens * nColBlocks d := by
    rw [← launch_size]; exact i.isLt
  have hn : 0 < d.n_tokens := by
    rcases Nat.eq_zero_or_pos d.n_tokens with h | h
    · rw [h, Nat.zero_mul] at hsz; exact absurd hsz (Nat.not_lt_zero _)
    · exact h
  have hsz' : (i : Nat) < nColBlocks d * d.n_tokens := by rw [Nat.mul_comm]; exact hsz
  have hlt : (i : Nat) / d.n_tokens < nColBlocks d := by
    rw [Nat.div_lt_iff_lt_mul hn]; exact hsz'
  show (i : Nat) = (i : Nat) % d.n_tokens + d.n_tokens * ((i : Nat) / d.n_tokens % nColBlocks d)
  rw [Nat.mod_eq_of_lt hlt]
  exact (Nat.mod_add_div (i : Nat) d.n_tokens).symm

/-- The row of a program of the grid is a token. -/
theorem prow_lt {d : Inst} (i : Fin (launch d).size) : prow d i < d.n_tokens := by
  have hsz : (i : Nat) < d.n_tokens * nColBlocks d := by
    rw [← launch_size]; exact i.isLt
  rcases Nat.eq_zero_or_pos d.n_tokens with h | h
  · rw [h, Nat.zero_mul] at hsz; exact absurd hsz (Nat.not_lt_zero _)
  · simp only [prow]; exact Nat.mod_lt _ h

/-- The column block of a program of the grid is a column block. -/
theorem pcol_lt {d : Inst} (i : Fin (launch d).size) : pcol d i < nColBlocks d := by
  have hsz : (i : Nat) < nColBlocks d * d.n_tokens := by
    rw [Nat.mul_comm, ← launch_size]; exact i.isLt
  have hn : 0 < d.n_tokens := by
    rcases Nat.eq_zero_or_pos d.n_tokens with h | h
    · rw [h, Nat.mul_zero] at hsz; exact absurd hsz (Nat.not_lt_zero _)
    · exact h
  have hb : 0 < nColBlocks d := Nat.pos_of_mul_pos_right (lt_of_le_of_lt (Nat.zero_le _) hsz)
  simp only [pcol]
  exact Nat.mod_lt _ hb

/-- The grid's programs are their (row, column block) pairs. -/
theorem prow_pcol_inj {d : Inst} {i j : Fin (launch d).size}
    (hp : prow d i = prow d j) (hq : pcol d i = pcol d j) : i = j := by
  refine Fin.ext ?_
  rw [prow_pcol i, prow_pcol j, hp, hq]

/-! ## Footprints and the per-program result -/

/-- The output elements of column block `q` of row `p`. -/
def outTile (d : Inst) (p q : Nat) : Set Nat :=
  {j | ∃ col, Tile q d.BLOCK_H d.hidden_dim col ∧ j = p * d.hidden_dim + col}

/-- The read footprint of program `(p, q)`: its token and the weight. -/
def R (d : Inst) (_init : Mem) (p : Nat) : Set Int :=
  d.input_.elems {p} ∪ d.weight.elems (weightElems d)

/-- The write footprint of program `(p, q)`: its tile of the output. -/
def W (d : Inst) (p q : Nat) : Set Int := d.output.elems (outTile d p q)

/-- What program `(p, q)` leaves in its own memory `m`: each of its columns holds `outVal` of
the id at element `p` of `input_`. -/
def Q (d : Inst) (init : Mem) (p q : Nat) (m : Mem) : Prop :=
  ∀ l : Fin (d.BLOCK_H - 0), q * d.BLOCK_H + l.val < d.hidden_dim →
    ∃ v, tokAt d init p = some v ∧
      ∃ c : BF16,
        m.read .bf16
            (d.output.ptr ((p * d.hidden_dim + (q * d.BLOCK_H + l.val) : Nat) : Int)).addr = some c ∧
          outVal d init v (q * d.BLOCK_H + l.val) c

/-- The elements of the tile of row `p` are output elements. -/
theorem outTile_subset_outElems {d : Inst} {p q : Nat} (hp : p < d.n_tokens) :
    outTile d p q ⊆ outputElems d := by
  rintro j ⟨col, ht, rfl⟩
  exact ⟨p, col, hp, ht.2.2, rfl⟩

/-- The elements of the tile of row `p` are elements of the output buffer. -/
theorem outTile_lt {d : Inst} (hd : d.ok) {p q : Nat} (hp : p < d.n_tokens) {j : Nat}
    (hj : j ∈ outTile d p q) : j < d.output.len := by
  obtain ⟨i0, i1, h0, h1, rfl⟩ := outTile_subset_outElems hp hj
  exact hd.output_fits i0 i1 h0 h1

/-- Every element of a tile is a lane of its block. -/
theorem tile_lane {p B n j : Nat} (h : Tile p B n j) : ∃ l : Fin (B - 0), j = p * B + l := by
  obtain ⟨h1, h2, -⟩ := h
  exact ⟨⟨j - p * B, by simp only [Nat.sub_zero]; omega⟩, by simp only; omega⟩

/-- The tile of column block `q` as the image of the block's lanes. -/
theorem img_outTile (d : Inst) (p q : Nat) :
    Buf.img (s := [d.BLOCK_H - 0])
        (fun i => p * d.hidden_dim + (q * d.BLOCK_H + i.1))
        (fun i => decide (q * d.BLOCK_H + i.1 < d.hidden_dim)) =
      outTile d p q := by
  ext j
  simp only [Buf.img, outTile, Set.mem_ofPred_eq]
  constructor
  · rintro ⟨i, hi, rfl⟩
    exact ⟨q * d.BLOCK_H + i.1,
      ⟨Nat.le_add_right _ _, Nat.add_lt_add_left i.1.2 _, by simpa using hi⟩, rfl⟩
  · rintro ⟨col, ⟨h1, h2, h3⟩, rfl⟩
    obtain ⟨l, hl⟩ := tile_lane ⟨h1, h2, h3⟩
    exact ⟨(l, ()), by simpa [← hl] using h3, by simp [← hl]⟩

/-- The token element of row `p` is an element of `input_`. -/
theorem input_elems_sub {d : Inst} {p : Nat} (hp : p < d.n_tokens) :
    d.input_.elems {p} ⊆ d.input_.elems (input_Elems d) :=
  Buf.elems_mono _ (fun j hj => by
    simp only [Set.mem_singleton_iff] at hj
    subst hj
    exact ⟨j, hp, rfl⟩)

/-- Output tiles of distinct (row, column block) pairs are disjoint. -/
theorem tile_disjoint_out {d : Inst} {p p' q q' : Nat} (h : p ≠ p' ∨ q ≠ q') :
    Disjoint (outTile d p q) (outTile d p' q') := by
  refine Set.disjoint_left.mpr fun j hj hj' => ?_
  obtain ⟨col, ht, rfl⟩ := hj
  obtain ⟨col', ht', he⟩ := hj'
  have hc : col < d.hidden_dim := ht.2.2
  have hc' : col' < d.hidden_dim := ht'.2.2
  have hdiv : ∀ (a m : Nat), a < d.hidden_dim →
      (m * d.hidden_dim + a) / d.hidden_dim = m := by
    intro a m ha
    have hh : 0 < d.hidden_dim := by omega
    rw [Nat.mul_comm m d.hidden_dim, Nat.mul_add_div hh, Nat.div_eq_of_lt ha, Nat.add_zero]
  have hp : p = p' := by
    calc p = (p * d.hidden_dim + col) / d.hidden_dim := (hdiv col p hc).symm
      _ = (p' * d.hidden_dim + col') / d.hidden_dim := by rw [he]
      _ = p' := hdiv col' p' hc'
  rcases h with h | h
  · exact h hp
  · have hcol : col = col' := by rw [hp] at he; omega
    have hq : q = q' := by
      have e1 : col / d.BLOCK_H = q :=
        Nat.div_eq_of_lt_le ht.1 (by rw [Nat.succ_mul]; exact ht.2.1)
      have e2 : col' / d.BLOCK_H = q' :=
        Nat.div_eq_of_lt_le ht'.1 (by rw [Nat.succ_mul]; exact ht'.2.1)
      have e3 : col' / d.BLOCK_H = q := by rw [← hcol]; exact e1
      exact e3.symm.trans e2
    exact h hq

/-! ## The value the kernel computes for an id -/

/-- The local row of the id `v`: its row in the original range, else its row in the added range,
else `0` (the kernel's `tl.where` chain). -/
def laneSel (d : Inst) (v : Int) : Int :=
  if d.org_vocab_start_index ≤ v ∧ v < d.org_vocab_end_index then v - d.org_vocab_start_index
  else if d.added_vocab_start_index ≤ v ∧ v < d.added_vocab_end_index then v - added_offset d
  else 0

/-- The weight element read for the id `v` at column `col`. -/
def wOff (d : Inst) (v : Int) (col : Nat) : Int :=
  laneSel d v * (d.weight_stride0 : Int) + (col : Int)

/-- An id in the original range selects row `v - org_vocab_start_index`. -/
theorem laneSel_of_org {d : Inst} {v : Int}
    (h : d.org_vocab_start_index ≤ v ∧ v < d.org_vocab_end_index) :
    laneSel d v = v - d.org_vocab_start_index := by
  simp only [laneSel]
  rw [ite_eq_left h]

/-- An id in the added range only selects row `v - added_offset`. -/
theorem laneSel_of_add {d : Inst} {v : Int}
    (h : d.added_vocab_start_index ≤ v ∧ v < d.added_vocab_end_index)
    (h' : ¬ (d.org_vocab_start_index ≤ v ∧ v < d.org_vocab_end_index)) :
    laneSel d v = v - added_offset d := by
  simp only [laneSel]
  rw [ite_eq_right h', ite_eq_left h]

/-- An id in neither range selects row `0`. -/
theorem laneSel_of_none {d : Inst} {v : Int}
    (h : ¬ (d.org_vocab_start_index ≤ v ∧ v < d.org_vocab_end_index))
    (h' : ¬ (d.added_vocab_start_index ≤ v ∧ v < d.added_vocab_end_index)) :
    laneSel d v = 0 := by
  simp only [laneSel]
  rw [ite_eq_right h, ite_eq_right h']

/-- The weight element column `col` is where `outVal` reads it. -/
theorem outVal_at {d : Inst} {init : Mem} {v : Int} {col : Nat} {c : BF16}
    (h : d.org_vocab_start_index ≤ v ∧ v < d.org_vocab_end_index ∨
      d.added_vocab_start_index ≤ v ∧ v < d.added_vocab_end_index) :
    outVal d init v col c ↔
      init.read .bf16 (d.weight.ptr (wOff d v col)).addr = some c := by
  rcases h with h | h
  · rw [outVal, ite_eq_left h, wOff, laneSel_of_org h]
  · by_cases h' : d.org_vocab_start_index ≤ v ∧ v < d.org_vocab_end_index
    · rw [outVal, ite_eq_left h', wOff, laneSel_of_org h']
    · rw [outVal, ite_eq_right h', ite_eq_left h, wOff, laneSel_of_add h h']

/-! ## The `int64` expressions of the kernel -/

/-- The original range mask (a scalar: the kernel's `int1` value of the `int64` comparisons). -/
def orgT (d : Inst) (c : I64) : Tensor [] Bool :=
  Tensor.scalar ((IntV.le (IntV.ofInt d.org_vocab_start_index : I64) c) &&
    (IntV.lt c (IntV.ofInt d.org_vocab_end_index : I64)))

/-- The added range mask. -/
def addT (d : Inst) (c : I64) : Tensor [] Bool :=
  Tensor.scalar ((IntV.le (IntV.ofInt d.added_vocab_start_index : I64) c) &&
    (IntV.lt c (IntV.ofInt d.added_vocab_end_index : I64)))

/-- The mask of the ids the kernel looks up. -/
def validT (d : Inst) (c : I64) : Tensor [] Bool :=
  Tensor.scalar ((orgT d c).item || (addT d c).item)

/-- The local row the kernel computes for the id `c`. -/
def localIdT (d : Inst) (c : I64) : Tensor [] I64 :=
  Tensor.scalar
    (if (validT d c).item then
      (if (orgT d c).item then c - (IntV.ofInt d.org_vocab_start_index : I64)
       else c - (IntV.ofInt (added_offset d) : I64))
     else (IntV.ofInt 0 : I64))

end Claims.VocabEmbedding
