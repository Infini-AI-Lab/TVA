import Claim
import TVA.Proof

/-!
# `fused_embed_norm_bf16`: the grid, the footprints and the per-program result

Program `p < T` of the grid handles token `p`: it reads `ids[p]`, the token's row of `table`
(any element of the table, `tableElems`) and the first `H` elements of `w`, writes row `p` of `out`
and row `p` of `normed`, and leaves there the values `Post` asks for (`RowDone`). This file states
the footprints (`R`, `W`) and the per-program result (`Q`), proves the grid facts, that distinct
programs write disjoint bytes and that no program reads what it writes (`hdisj`, `hRW`), and that the
per-program results give `Post` (`hpost`).
-/

namespace Claims.FusedEmbedNorm

open TVA

/-! ## The grid and the launch -/

/-- The launch has one program per token. -/
theorem launch_size (d : Inst) : (launch d).size = d.T := Launch.size_grid1 _ _ _

/-- Program `i` of the launch has `program_id(0) = i`. -/
theorem launch_pid (d : Inst) (i : Fin (launch d).size) : ((launch d).ctx i).pid 0 = i := by
  have hi : (i : Nat) < d.T := lt_of_lt_of_eq i.isLt (launch_size d)
  simp [Launch.ctx, launch, Launch.grid1, Nat.mod_eq_of_lt hi]

/-- The launch is valid: fewer than `2^31` programs, and the block shape `[BLOCK]` is a power of
two within `2^20` elements. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid :=
  Launch.valid_grid1 hd.grid_x hd.blocks

/-- `BLOCK ≤ 2^17`: `BLOCK < 2·H ≤ 2^18` and a power of two. -/
theorem block_le {d : Inst} (hd : d.ok) : d.BLOCK ≤ 131072 := by
  obtain ⟨e, he⟩ := hd.block_pow2
  have h1 : d.BLOCK < 262144 := by have := hd.block_range.2; have := hd.h_range.2; omega
  rw [he] at h1 ⊢
  have he18 : e < 18 := by
    by_contra hc
    have : 2 ^ 18 ≤ 2 ^ e := Nat.pow_le_pow_right (by norm_num) (by omega)
    omega
  have : 2 ^ e ≤ 2 ^ 17 := Nat.pow_le_pow_right (by norm_num) (by omega)
  simpa using this

/-- `⌈log₂ BLOCK⌉ ≤ 17`. -/
theorem clog_block {d : Inst} (hd : d.ok) : Nat.clog 2 d.BLOCK ≤ 17 := by
  have h := block_le hd
  calc Nat.clog 2 d.BLOCK ≤ Nat.clog 2 (2 ^ 17) := Nat.clog_mono_right 2 (by simpa using h)
    _ = 17 := Nat.clog_pow 2 17 (by norm_num)

/-! ## Rows and footprints -/

/-- The elements of `out`'s storage in row `p`. -/
def rowO (d : Inst) (p : Nat) : Set Nat := {k | ∃ j, j < d.H ∧ k = outIdx d p j}

/-- The elements of `normed`'s storage in row `p`. -/
def rowN (d : Inst) (p : Nat) : Set Nat := {k | ∃ j, j < d.H ∧ k = normedIdx d p j}

theorem rowO_subset {d : Inst} {p : Nat} (hp : p < d.T) : rowO d p ⊆ outElems d :=
  fun _ ⟨j, hj, hk⟩ => ⟨p, j, hp, hj, hk⟩

theorem rowN_subset {d : Inst} {p : Nat} (hp : p < d.T) : rowN d p ⊆ normedElems d :=
  fun _ ⟨j, hj, hk⟩ => ⟨p, j, hp, hj, hk⟩

theorem ids_subset {d : Inst} {p : Nat} (hp : p < d.T) : ({p} : Set Nat) ⊆ idsElems d := by
  intro k hk
  rw [Set.mem_singleton_iff] at hk
  exact ⟨p, hp, by rw [hk]; rfl⟩

/-- Two elements `p·H + j`, `q·H + j'` with `j, j' < H` are equal only for `p = q`. -/
theorem row_eq {H p q j j' : Nat} (hj : j < H) (hj' : j' < H) (h : p * H + j = q * H + j') :
    p = q := by
  have hH : 0 < H := by omega
  have e1 : (p * H + j) / H = p := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hH, Nat.div_eq_of_lt hj, Nat.zero_add]
  have e2 : (q * H + j') / H = q := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hH, Nat.div_eq_of_lt hj', Nat.zero_add]
  rw [← e1, ← e2, h]

/-- Rows of `out` of distinct programs are disjoint. -/
theorem rowO_disjoint {d : Inst} {p q : Nat} (hpq : p ≠ q) : Disjoint (rowO d p) (rowO d q) := by
  rw [Set.disjoint_left]
  rintro k ⟨j, hj, rfl⟩ ⟨j', hj', he⟩
  exact hpq (row_eq hj hj' he)

/-- Rows of `normed` of distinct programs are disjoint. -/
theorem rowN_disjoint {d : Inst} {p q : Nat} (hpq : p ≠ q) : Disjoint (rowN d p) (rowN d q) := by
  rw [Set.disjoint_left]
  rintro k ⟨j, hj, rfl⟩ ⟨j', hj', he⟩
  exact hpq (row_eq hj hj' he)

/-- The program of a launch index is a token below `T`. -/
theorem idx_lt {d : Inst} (i : Fin (launch d).size) : i.val < d.T :=
  lt_of_lt_of_eq i.isLt (launch_size d)

/-- The bytes program `p` reads: `ids[p]`, the table and the first `H` elements of `w`. -/
def R (d : Inst) (_ : Mem) (p : Fin (launch d).size) : Set Int :=
  d.ids.elems {p.val} ∪ d.table.elems (tableElems d) ∪ d.w.elems (wElems d)

/-- The bytes program `p` writes: its rows of `out` and `normed`. -/
def W (d : Inst) (_ : Mem) (p : Fin (launch d).size) : Set Int :=
  d.out.elems (rowO d p.val) ∪ d.normed.elems (rowN d p.val)

/-! ## Values and the per-program result -/

/-- The `bfloat16` element `i` of a buffer in memory `m` (`+0` where absent). -/
def rval (m : Mem) (b : Buf .bf16) (i : Nat) : BF16 :=
  (m.read .bf16 (b.ptr (i : Int)).addr).getD (FloatV.ofPat 0)

/-- The value read from a present element is `rval`. -/
theorem rval_of_read {m : Mem} {b : Buf .bf16} {k : Nat} {v : BF16}
    (h : m.read .bf16 (b.ptr (k : Int)).addr = some v) : rval m b k = v := by
  unfold rval; rw [h]; rfl

/-- `ids[t]` in the initial memory (`0` where absent). -/
def idv (d : Inst) (init : Mem) (t : Nat) : I32 :=
  (init.read .i32 (d.ids.ptr (idsIdx d t : Int)).addr).getD (IntV.ofNat 0)

/-- `table[r, j]` and `w[j]` in the initial memory. -/
def tv (d : Inst) (init : Mem) (r j : Nat) : BF16 := rval init d.table (tableIdx d r j)
def wv (d : Inst) (init : Mem) (j : Nat) : BF16 := rval init d.w (wIdx d j)

/-- The tolerance of `normed[t, j]`, as `Ensures.normed_ok` writes it. -/
noncomputable def ytol (d : Inst) (ids : Nat → I32) (table : Nat → Nat → BF16) (w : Nat → BF16)
    (t j : Nat) : ℝ :=
  (((((2 : ℝ) ^ (-8 : ℤ)) + ((2 : ℝ) ^ (-17 : ℤ))) * (|yRef d ids table w t j|)) +
    (((2 : ℝ) ^ (-148 : ℤ)) * (|(w j).toReal|))) + ((2 : ℝ) ^ (-133 : ℤ))

/-- What row `t` holds in memory `fin`: the gathered row of `out`, bit for bit, and the row of
`normed`, within the tolerance where `rowOk` holds, about the values of the initial memory. -/
def RowDone (d : Inst) (init fin : Mem) (t : Nat) : Prop :=
  (∀ j, j < d.H → fin.read .bf16 (d.out.ptr (outIdx d t j)).addr =
      some (tv d init (Int.toNat (idv d init t).toInt) j)) ∧
  ∀ j, j < d.H → ∃ c : BF16, fin.read .bf16 (d.normed.ptr (normedIdx d t j)).addr = some c ∧
    (rowOk d (idv d init) (tv d init) (wv d init) t → c.isFinite = true ∧
      |c.toReal - yRef d (idv d init) (tv d init) (wv d init) t j| ≤
        ytol d (idv d init) (tv d init) (wv d init) t j)

/-- What program `p` leaves in memory: its rows as `RowDone` says. -/
def Q (d : Inst) (init : Mem) (p : Fin (launch d).size) (m : Mem) : Prop := RowDone d init m p.val

/-! ## Disjointness of the footprints -/

/-- What program `i` writes is disjoint from what any program `j` reads. -/
theorem hWR {d : Inst} (hd : d.ok) (init : Mem) (i j : Fin (launch d).size) :
    Disjoint (W d init i) (R d init j) := by
  have hO := Buf.elems_mono d.out (rowO_subset (idx_lt i))
  have hN := Buf.elems_mono d.normed (rowN_subset (idx_lt i))
  have hI := Buf.elems_mono d.ids (ids_subset (idx_lt j))
  refine Disjoint.union_left
    (Disjoint.union_right (Disjoint.union_right ?_ ?_) ?_)
    (Disjoint.union_right (Disjoint.union_right ?_ ?_) ?_)
  · exact hd.out_ids_disj.mono hO hI
  · exact hd.out_table_disj.mono hO le_rfl
  · exact hd.out_w_disj.mono hO le_rfl
  · exact hd.normed_ids_disj.mono hN hI
  · exact hd.normed_table_disj.mono hN le_rfl
  · exact hd.normed_w_disj.mono hN le_rfl

/-- What program `i` writes is disjoint from what any other program `j` reads or writes. -/
theorem hdisj {d : Inst} (hd : d.ok) (init : Mem) (i j : Fin (launch d).size) (hij : i ≠ j) :
    Disjoint (W d init i) (R d init j ∪ W d init j) := by
  have hij' : i.val ≠ j.val := fun h => hij (Fin.ext h)
  refine Disjoint.union_right (hWR hd init i j) ?_
  have hAA : Disjoint (d.out.elems (rowO d i.val)) (d.out.elems (rowO d j.val)) :=
    Buf.elems_disjoint d.out (rowO_disjoint hij')
  have hAB : Disjoint (d.out.elems (rowO d i.val)) (d.normed.elems (rowN d j.val)) :=
    hd.out_normed_disj.mono (Buf.elems_mono _ (rowO_subset (idx_lt i)))
      (Buf.elems_mono _ (rowN_subset (idx_lt j)))
  have hBA : Disjoint (d.normed.elems (rowN d i.val)) (d.out.elems (rowO d j.val)) :=
    hd.out_normed_disj.symm.mono (Buf.elems_mono _ (rowN_subset (idx_lt i)))
      (Buf.elems_mono _ (rowO_subset (idx_lt j)))
  have hBB : Disjoint (d.normed.elems (rowN d i.val)) (d.normed.elems (rowN d j.val)) :=
    Buf.elems_disjoint d.normed (rowN_disjoint hij')
  simp only [W]
  exact Disjoint.union_left (Disjoint.union_right hAA hAB) (Disjoint.union_right hBA hBB)

/-- A program does not read what it writes. -/
theorem hRW {d : Inst} (hd : d.ok) (init : Mem) (i : Fin (launch d).size) :
    Disjoint (R d init i) (W d init i) :=
  (hWR hd init i i).symm

/-! ## The values the initial memory gives -/

/-- `Pre` reads `ids` as `idv`, and the ids are rows of the table. -/
theorem pre_ids {d : Inst} {init : Mem} (hpre : Pre d init) :
    (∀ t, t < d.T → init.read .i32 (d.ids.ptr (idsIdx d t)).addr = some (idv d init t)) ∧
    ∀ t, t < d.T → 0 ≤ (idv d init t).toInt ∧ (idv d init t).toInt < (d.V : ℤ) := by
  obtain ⟨-, -, -, -, -, ids, hids, hA⟩ := hpre
  have e : ∀ t, t < d.T → idv d init t = ids t := fun t ht => by
    simp only [idv, hids t ht, Option.getD_some]
  exact ⟨fun t ht => by rw [hids t ht, e t ht], fun t ht => by rw [e t ht]; exact hA.ids_ok t ht⟩

/-! ## The per-program results give `Post` -/

/-- The per-program results `Q`, together with the untouched bytes, give `Post`. -/
theorem hpost {d : Inst} (hd : d.ok) {init fin : Mem} (hpre : Pre d init)
    (hloc : ∀ i : Fin (launch d).size,
      ∃ m, Q d init i m ∧ ∀ x ∈ R d init i ∪ W d init i, fin x = m x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ W d init i) → fin x = init x) :
    Post d init fin := by
  obtain ⟨hidr, -⟩ := pre_ids hpre
  have hvt := hpre.2.1
  have hvw := hpre.2.2.2.2.1
  -- every row is done in `fin`
  have hrow : ∀ t, t < d.T → RowDone d init fin t := by
    intro t ht
    have hp : t < (launch d).size := by rw [launch_size]; exact ht
    obtain ⟨m, hQ, hagree⟩ := hloc ⟨t, hp⟩
    obtain ⟨ho, hn⟩ := hQ
    refine ⟨fun j hj => ?_, fun j hj => ?_⟩
    · have hk : outIdx d t j ∈ rowO d t := ⟨j, hj, rfl⟩
      rw [Mem.read_congr (d := .bf16) (a := (d.out.ptr (outIdx d t j : Int)).addr)
        (fun x hx => hagree x (Or.inr (Or.inl (Buf.span_sub_elems d.out hk hx)))), ho j hj]
    · obtain ⟨c, hc, hcb⟩ := hn j hj
      refine ⟨c, ?_, hcb⟩
      have hk : normedIdx d t j ∈ rowN d t := ⟨j, hj, rfl⟩
      rw [Mem.read_congr (d := .bf16) (a := (d.normed.ptr (normedIdx d t j : Int)).addr)
        (fun x hx => hagree x (Or.inr (Or.inr (Buf.span_sub_elems d.normed hk hx)))), hc]
  -- the values of the outputs
  let opick : Nat → Nat → BF16 := fun t j =>
    (fin.read .bf16 (d.out.ptr (outIdx d t j)).addr).getD default
  let npick : Nat → Nat → BF16 := fun t j =>
    (fin.read .bf16 (d.normed.ptr (normedIdx d t j)).addr).getD default
  have hor : ∀ t j, t < d.T → j < d.H →
      fin.read .bf16 (d.out.ptr (outIdx d t j)).addr = some (opick t j) := by
    intro t j ht hj
    simp only [opick, (hrow t ht).1 j hj, Option.getD_some]
  have hnr : ∀ t j, t < d.T → j < d.H →
      fin.read .bf16 (d.normed.ptr (normedIdx d t j)).addr = some (npick t j) := by
    intro t j ht hj
    obtain ⟨c, hc, -⟩ := (hrow t ht).2 j hj
    simp only [npick, hc, Option.getD_some]
  refine ⟨idv d init, tv d init, opick, npick, wv d init, hidr, ?_, hor, hnr, ?_, ⟨?_, ?_⟩, ?_⟩
  · intro i0 i1 h0 h1
    obtain ⟨c, hc⟩ := d.table.read_some hvt (hd.table_fits i0 i1 h0 h1)
    simp only [tv, rval, hc, Option.getD_some]
  · intro i0 h0
    obtain ⟨c, hc⟩ := d.w.read_some hvw (hd.w_fits i0 h0)
    simp only [wv, rval, hc, Option.getD_some]
  · intro t ht j hj
    have h1 := hor t j ht hj
    rw [(hrow t ht).1 j hj] at h1
    exact (Option.some.inj h1).symm
  · intro t ht j hj hok
    obtain ⟨c, hc, hcb⟩ := (hrow t ht).2 j hj
    rw [hnr t j ht hj] at hc
    have hcc : npick t j = c := Option.some.inj hc
    obtain ⟨hcf, hcerr⟩ := hcb hok
    have hx := (hok.1 j hj).1.1
    have hw := (hok.1 j hj).2.1
    rw [hcc]
    exact ⟨hcf, ⟨hx, ⟨hok.2.1, hd.eps_range.1.1⟩, hw⟩, hw, hcerr⟩
  · intro z hz
    apply hfr
    intro i hzi
    refine hz ?_
    rcases hzi with h | h
    · exact Or.inl (Buf.elems_mono _ (rowO_subset (idx_lt i)) h)
    · exact Or.inr (Buf.elems_mono _ (rowN_subset (idx_lt i)) h)

end Claims.FusedEmbedNorm
