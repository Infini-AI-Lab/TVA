import Claim
import TVA.Proof

/-!
# `rms_norm_fwd_bf16`: the grid, the footprints and the per-program result

Program `p < M` of the grid normalises row `p`: it reads the row of `x` (`xIdx d p j`, `j < N`)
and the first `N` elements of `weight`, writes `rstd[p]` and the row of `y` (`yIdx d p j`), and
leaves there the values `Post` asks for (`RowDone`). This file states the footprints (`R`, `W`)
and the per-program result (`Q`), proves the grid facts, that distinct programs write disjoint
bytes and that no program reads what it writes (`hdisj`, `hRW`), and that the per-program results
give `Post` (`hpost`).
-/

namespace Claims.RmsNormFwd

open TVA

/-! ## The grid and the launch -/

/-- The launch has one program per row. -/
theorem launch_size (d : Inst) : (launch d).size = d.M := Launch.size_grid1 _ _ _

/-- Program `i` of the launch has `program_id(0) = i`. -/
theorem launch_pid (d : Inst) (i : Fin (launch d).size) : ((launch d).ctx i).pid 0 = i := by
  have hi : (i : Nat) < d.M := lt_of_lt_of_eq i.isLt (launch_size d)
  simp [Launch.ctx, launch, Launch.grid1, Nat.mod_eq_of_lt hi]

/-- The launch is valid: fewer than `2^31` programs, and the block shape `[BN]` is a power of two
within `2^20` elements. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid :=
  Launch.valid_grid1 hd.grid_x hd.blocks

/-- `BN ≤ 2^15`: `BN < 2·N ≤ 2^16` and a power of two. -/
theorem bn_le {d : Inst} (hd : d.ok) : d.BN ≤ 32768 := by
  obtain ⟨e, he⟩ := hd.bn_pow2
  have h1 : d.BN < 65536 := by have := hd.bn_range.2; have := hd.n_range.2; omega
  rw [he] at h1 ⊢
  have he16 : e < 16 := by
    by_contra hc
    have : 2 ^ 16 ≤ 2 ^ e := Nat.pow_le_pow_right (by norm_num) (by omega)
    omega
  have : 2 ^ e ≤ 2 ^ 15 := Nat.pow_le_pow_right (by norm_num) (by omega)
  simpa using this

/-- `⌈log₂ BN⌉ ≤ 15`. -/
theorem clog_bn {d : Inst} (hd : d.ok) : Nat.clog 2 d.BN ≤ 15 := by
  have h := bn_le hd
  calc Nat.clog 2 d.BN ≤ Nat.clog 2 (2 ^ 15) := Nat.clog_mono_right 2 (by simpa using h)
    _ = 15 := Nat.clog_pow 2 15 (by norm_num)

/-! ## Rows and footprints -/

/-- The elements of `x`'s storage in row `p`. -/
def rowX (d : Inst) (p : Nat) : Set Nat := {k | ∃ j, j < d.N ∧ k = xIdx d p j}

/-- The elements of `y`'s storage in row `p`. -/
def rowY (d : Inst) (p : Nat) : Set Nat := {k | ∃ j, j < d.N ∧ k = yIdx d p j}

theorem rowX_subset {d : Inst} {p : Nat} (hp : p < d.M) : rowX d p ⊆ xElems d :=
  fun _ ⟨j, hj, hk⟩ => ⟨p, j, hp, hj, hk⟩

theorem rowY_subset {d : Inst} {p : Nat} (hp : p < d.M) : rowY d p ⊆ yElems d :=
  fun _ ⟨j, hj, hk⟩ => ⟨p, j, hp, hj, hk⟩

theorem row_rstd_subset {d : Inst} {p : Nat} (hp : p < d.M) : ({p} : Set Nat) ⊆ rstdElems d := by
  intro k hk
  rw [Set.mem_singleton_iff] at hk
  exact ⟨p, hp, by rw [hk]; rfl⟩

/-- Rows of `y` of distinct programs are disjoint (`y_inj`). -/
theorem rowY_disjoint {d : Inst} (hd : d.ok) {p q : Nat} (hp : p < d.M) (hq : q < d.M)
    (hpq : p ≠ q) : Disjoint (rowY d p) (rowY d q) := by
  rw [Set.disjoint_left]
  rintro k ⟨j, hj, rfl⟩ ⟨j', hj', he⟩
  exact hpq (hd.y_inj p j q j' hp hj hq hj' he).1

/-- The program of a launch index is a row below `M`. -/
theorem idx_lt {d : Inst} (i : Fin (launch d).size) : i.val < d.M :=
  lt_of_lt_of_eq i.isLt (launch_size d)

/-- The bytes program `p` reads: its row of `x` and the first `N` elements of `weight`. -/
def R (d : Inst) (_ : Mem) (p : Fin (launch d).size) : Set Int :=
  d.x.elems (rowX d p.val) ∪ d.w.elems (wElems d)

/-- The bytes program `p` writes: its row of `y` and `rstd[p]`. -/
def W (d : Inst) (_ : Mem) (p : Fin (launch d).size) : Set Int :=
  d.y.elems (rowY d p.val) ∪ d.rstd.elems {p.val}

/-! ## Values and the per-program result -/

/-- The `bfloat16` element `i` of a buffer in memory `m` (`+0` where absent). -/
def rval (m : Mem) (b : Buf .bf16) (i : Nat) : BF16 :=
  match m.read .bf16 (b.ptr (i : Int)).addr with
  | some v => v
  | none => FloatV.ofPat 0

/-- The value read from a present element is `rval`. -/
theorem rval_of_read {m : Mem} {b : Buf .bf16} {k : Nat} {v : BF16}
    (h : m.read .bf16 (b.ptr (k : Int)).addr = some v) : rval m b k = v := by
  unfold rval; rw [h]

/-- `x[t, j]` and `weight[j]` in the initial memory. -/
def xv (d : Inst) (init : Mem) (t j : Nat) : BF16 := rval init d.x (xIdx d t j)
def wv (d : Inst) (init : Mem) (j : Nat) : BF16 := rval init d.w (wIdx d j)

/-- The tolerance of `y[t, j]`, as `Ensures.y_ok` writes it. -/
noncomputable def ytol (d : Inst) (x : Nat → Nat → BF16) (w : Nat → BF16) (t j : Nat) : ℝ :=
  (((((2 : ℝ) ^ (-8 : ℤ)) + ((2 : ℝ) ^ (-17 : ℤ))) * (|yRef d x w t j|)) +
    (((2 : ℝ) ^ (-148 : ℤ)) * (|(w j).toReal|))) + ((2 : ℝ) ^ (-133 : ℤ))

/-- What row `t` holds in memory `fin`: `rstd[t]` and the row of `y`, within the tolerances,
about the values of the initial memory. -/
def RowDone (d : Inst) (init fin : Mem) (t : Nat) : Prop :=
  (∃ c : F32, fin.read .f32 (d.rstd.ptr (rstdIdx d t)).addr = some c ∧ c.isFinite = true ∧
    |c.toReal - rstdRef d (xv d init) t| ≤ (2 : ℝ) ^ (-18 : ℤ) * rstdRef d (xv d init) t) ∧
  ∀ j, j < d.N → ∃ c : BF16, fin.read .bf16 (d.y.ptr (yIdx d t j)).addr = some c ∧
    c.isFinite = true ∧ |c.toReal - yRef d (xv d init) (wv d init) t j| ≤ ytol d (xv d init) (wv d init) t j

/-- What program `p` leaves in memory: its row as `RowDone` says. -/
def Q (d : Inst) (init : Mem) (p : Fin (launch d).size) (m : Mem) : Prop := RowDone d init m p.val

/-! ## Disjointness of the footprints -/

/-- What program `i` writes is disjoint from what any program `j` reads. -/
theorem hWR {d : Inst} (hd : d.ok) (init : Mem) (i j : Fin (launch d).size) :
    Disjoint (W d init i) (R d init j) := by
  refine Disjoint.union_left (Disjoint.union_right ?_ ?_) (Disjoint.union_right ?_ ?_)
  · exact hd.y_x_disj.mono (Buf.elems_mono _ (rowY_subset (idx_lt i)))
      (Buf.elems_mono _ (rowX_subset (idx_lt j)))
  · exact hd.y_w_disj.mono (Buf.elems_mono _ (rowY_subset (idx_lt i))) le_rfl
  · exact hd.rstd_x_disj.mono (Buf.elems_mono _ (row_rstd_subset (idx_lt i)))
      (Buf.elems_mono _ (rowX_subset (idx_lt j)))
  · exact hd.rstd_w_disj.mono (Buf.elems_mono _ (row_rstd_subset (idx_lt i))) le_rfl

/-- What program `i` writes is disjoint from what any other program `j` reads or writes. -/
theorem hdisj {d : Inst} (hd : d.ok) (init : Mem) (i j : Fin (launch d).size) (hij : i ≠ j) :
    Disjoint (W d init i) (R d init j ∪ W d init j) := by
  have hij' : i.val ≠ j.val := fun h => hij (Fin.ext h)
  refine Disjoint.union_right (hWR hd init i j) ?_
  have hAA : Disjoint (d.y.elems (rowY d i.val)) (d.y.elems (rowY d j.val)) :=
    Buf.elems_disjoint d.y (rowY_disjoint hd (idx_lt i) (idx_lt j) hij')
  have hAB : Disjoint (d.y.elems (rowY d i.val)) (d.rstd.elems {j.val}) :=
    hd.y_rstd_disj.mono (Buf.elems_mono _ (rowY_subset (idx_lt i)))
      (Buf.elems_mono _ (row_rstd_subset (idx_lt j)))
  have hBA : Disjoint (d.rstd.elems {i.val}) (d.y.elems (rowY d j.val)) :=
    hd.y_rstd_disj.symm.mono (Buf.elems_mono _ (row_rstd_subset (idx_lt i)))
      (Buf.elems_mono _ (rowY_subset (idx_lt j)))
  have hBB : Disjoint (d.rstd.elems {i.val}) (d.rstd.elems {j.val}) :=
    Buf.elems_disjoint d.rstd (Set.disjoint_singleton.mpr hij')
  simp only [W]
  exact Disjoint.union_left (Disjoint.union_right hAA hAB) (Disjoint.union_right hBA hBB)

/-- A program does not read what it writes. -/
theorem hRW {d : Inst} (hd : d.ok) (init : Mem) (i : Fin (launch d).size) :
    Disjoint (R d init i) (W d init i) :=
  (hWR hd init i i).symm

/-! ## The values the initial memory gives -/

/-- The initial values satisfy the assumptions, as read by `xv`, `wv`, and every element the
launch reads is present with that value. -/
theorem pre_values {d : Inst} {init : Mem} (hpre : Pre d init) :
    (∀ i0 i1, i0 < d.M → i1 < d.N →
      init.read .bf16 (d.x.ptr (xIdx d i0 i1)).addr = some (xv d init i0 i1)) ∧
    (∀ i0, i0 < d.N → init.read .bf16 (d.w.ptr (wIdx d i0)).addr = some (wv d init i0)) ∧
    Assumes d (xv d init) (wv d init) := by
  obtain ⟨-, -, -, -, x, w, hx, hw, hA⟩ := hpre
  have ex : ∀ i0 i1, i0 < d.M → i1 < d.N → xv d init i0 i1 = x i0 i1 := fun i0 i1 h0 h1 => by
    simp only [xv, rval, hx i0 i1 h0 h1]
  have ew : ∀ i0, i0 < d.N → wv d init i0 = w i0 := fun i0 h0 => by
    simp only [wv, rval, hw i0 h0]
  refine ⟨fun i0 i1 h0 h1 => by rw [hx i0 i1 h0 h1, ex i0 i1 h0 h1],
    fun i0 h0 => by rw [hw i0 h0, ew i0 h0], ?_⟩
  have hrs : ∀ t, t < d.M → rowSum d (xv d init) t = rowSum d x t := fun t ht =>
    Finset.sum_congr rfl fun j hj => by rw [ex t j ht (Finset.mem_range.mp hj)]
  refine ⟨fun t ht j hj => by rw [ex t j ht hj]; exact hA.x_ok t ht j hj,
    fun j hj => by rw [ew j hj]; exact hA.w_ok j hj, fun t ht => ?_⟩
  obtain ⟨h1, h2⟩ := hA.row_ok t ht
  refine ⟨fun j hj => by rw [ex t j ht hj]; exact h1 j hj, ?_⟩
  rw [hrs t ht]; exact h2

/-! ## The per-program results give `Post` -/

/-- The per-program results `Q`, together with the untouched bytes, give `Post`. -/
theorem hpost {d : Inst} (hd : d.ok) {init fin : Mem} (hpre : Pre d init)
    (hloc : ∀ i : Fin (launch d).size,
      ∃ m, Q d init i m ∧ ∀ x ∈ R d init i ∪ W d init i, fin x = m x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ W d init i) → fin x = init x) :
    Post d init fin := by
  obtain ⟨hxr, hwr, hA⟩ := pre_values hpre
  -- every row is done in `fin`
  have hrow : ∀ t, t < d.M → RowDone d init fin t := by
    intro t ht
    have hp : t < (launch d).size := by rw [launch_size]; exact ht
    obtain ⟨m, hQ, hagree⟩ := hloc ⟨t, hp⟩
    obtain ⟨⟨rc, hrc, hrf, hrb⟩, hy⟩ := hQ
    refine ⟨⟨rc, ?_, hrf, hrb⟩, fun j hj => ?_⟩
    · rw [Mem.read_congr (d := .f32) (a := (d.rstd.ptr (rstdIdx d t)).addr)
        (fun x hx => hagree x (Or.inr (Or.inr (Buf.span_sub_elems d.rstd (Set.mem_singleton t) hx)))),
        hrc]
    · obtain ⟨c, hc, hcf, hcb⟩ := hy j hj
      refine ⟨c, ?_, hcf, hcb⟩
      have hk : yIdx d t j ∈ rowY d t := ⟨j, hj, rfl⟩
      rw [Mem.read_congr (d := .bf16) (a := (d.y.ptr (yIdx d t j : Int)).addr)
        (fun x hx => hagree x (Or.inr (Or.inl (Buf.span_sub_elems d.y hk hx)))), hc]
  -- the values of the outputs
  let ypick : Nat → Nat → BF16 := fun t j => (fin.read .bf16 (d.y.ptr (yIdx d t j)).addr).getD default
  let rpick : Nat → F32 := fun t => (fin.read .f32 (d.rstd.ptr (rstdIdx d t)).addr).getD default
  have hyr : ∀ t j, t < d.M → j < d.N →
      fin.read .bf16 (d.y.ptr (yIdx d t j)).addr = some (ypick t j) := by
    intro t j ht hj
    obtain ⟨c, hc, -⟩ := (hrow t ht).2 j hj
    simp only [ypick, hc, Option.getD_some]
  have hrr : ∀ t, t < d.M → fin.read .f32 (d.rstd.ptr (rstdIdx d t)).addr = some (rpick t) := by
    intro t ht
    obtain ⟨c, hc, -⟩ := (hrow t ht).1
    simp only [rpick, hc, Option.getD_some]
  refine ⟨xv d init, wv d init, ypick, rpick, hxr, hwr, hyr, hrr, ⟨?_, ?_⟩, ?_⟩
  · intro t ht
    obtain ⟨c, hc, hcf, hcb⟩ := (hrow t ht).1
    rw [hrr t ht] at hc
    have hcc : rpick t = c := Option.some.inj hc
    have hok := hA.row_ok t ht
    rw [hcc]
    exact ⟨hcf, ⟨hok.1, hd.eps_range.1.1⟩, hcb⟩
  · intro t ht j hj
    obtain ⟨c, hc, hcf, hcb⟩ := (hrow t ht).2 j hj
    rw [hyr t j ht hj] at hc
    have hcc : ypick t j = c := Option.some.inj hc
    have hok := hA.row_ok t ht
    have hx := hA.x_ok t ht j hj
    have hw := hA.w_ok j hj
    rw [hcc]
    exact ⟨hcf, ⟨hx, ⟨hok.1, hd.eps_range.1.1⟩, hw.1⟩, hw.1, hcb⟩
  · intro z hz
    apply hfr
    intro i hzi
    refine hz ?_
    rcases hzi with h | h
    · exact Or.inl (Buf.elems_mono _ (rowY_subset (idx_lt i)) h)
    · exact Or.inr (Buf.elems_mono _ (row_rstd_subset (idx_lt i)) h)

end Claims.RmsNormFwd
