import Claim
import TVA.Proof
import Proof.Lanes

/-!
# `layer_norm_gated_fwd_bf16`: the grid, the footprints and the per-program result

Program `p` of the grid reads the `[BT, D]` tiles of `x` and `g` and the first `D` elements of
`weight`, writes its `[BT, D]` tile of `y` and its `BT` elements of `rstd` (`R`, `W`), and leaves
there the `rstd` and `y` values `Post` asks for on its rows (`Q`). This file proves the grid facts (`launch_size`, `launch_pid`, validity), that
distinct programs have disjoint write footprints and that no program reads what it writes
(`hdisj`, `hRW`), and that the per-program results give `Post` (`hpost`).
-/

namespace Claims.LayerNormGatedFwd

open TVA

/-! ## The grid and the launch -/

/-- The number of programs, `cdiv(T, BT)`. -/
abbrev grid (d : Inst) : Nat := (d.Tn + d.BT - 1) / d.BT

/-- The launch has one program per `cdiv(T, BT)` block of rows. -/
theorem launch_size (d : Inst) : (launch d).size = grid d := Launch.size_grid1 _ _ _

/-- Program `i` of the launch has `program_id(0) = i`. -/
theorem launch_pid (d : Inst) (i : Fin (launch d).size) : ((launch d).ctx i).pid 0 = i := by
  have hi : (i : Nat) < grid d := lt_of_lt_of_eq i.isLt (launch_size d)
  simp [Launch.ctx, launch, Launch.grid1, Nat.mod_eq_of_lt hi]

/-- The launch runs with `debug = false`. -/
theorem launch_debug (d : Inst) : (launch d).debug = false := rfl

/-- `BD` is positive (a power of two). -/
theorem bd_pos {d : Inst} (hd : d.ok) : 0 < d.BD := by
  obtain ⟨e, he⟩ := hd.bd_pow2
  rw [he]
  exact Nat.two_pow_pos e

/-- `BT` is positive (a power of two). -/
theorem bt_pos {d : Inst} (hd : d.ok) : 0 < d.BT := by
  obtain ⟨e, he⟩ := hd.bt_pow2
  rw [he]
  exact Nat.two_pow_pos e

/-- `BT ≤ 2^20`, from the block bound `BT·BD ≤ 2^20`. -/
theorem bt_le {d : Inst} (hd : d.ok) : d.BT ≤ 2 ^ 20 := by
  have h1 : d.BT * d.BD ≤ 2 ^ 20 := hd.block_le
  have hb : 1 ≤ d.BD := by have := bd_pos hd; omega
  have h2 : d.BT * 1 ≤ d.BT * d.BD := Nat.mul_le_mul_left _ hb
  rw [Nat.mul_one] at h2
  omega

/-- `BD ≤ 2^20`. -/
theorem bd_le20 {d : Inst} (hd : d.ok) : d.BD ≤ 2 ^ 20 := by
  have := hd.bd_le
  omega

/-- The launch is valid: fewer than `2^31` programs, and every block shape is a power of two within `2^20` elements. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid :=
  Launch.valid_grid1 hd.grid_x hd.blocks

/-- Each row is handled by a program of the grid: `t / BT < grid`. -/
theorem div_lt_grid {d : Inst} (hd : d.ok) {t : Nat} (ht : t < d.Tn) : t / d.BT < grid d := by
  have hB := bt_pos hd
  have h1 : t / d.BT ≤ (d.Tn - 1) / d.BT := Nat.div_le_div_right (by omega)
  have h2 : (d.Tn - 1) / d.BT < ((d.Tn - 1) + d.BT) / d.BT := by
    have h := Nat.add_mul_div_left (d.Tn - 1) 1 hB
    rw [Nat.mul_one] at h
    rw [h]
    exact Nat.lt_succ_self _
  have h3 : (d.Tn - 1) + d.BT = d.Tn + d.BT - 1 := by
    rw [Nat.add_sub_assoc (by omega : 1 ≤ d.BT)]
    have h4 : d.Tn - 1 + 1 = d.Tn := Nat.sub_add_cancel (by omega : 1 ≤ d.Tn)
    omega
  show t / d.BT < (d.Tn + d.BT - 1) / d.BT
  rw [← h3]
  exact lt_of_le_of_lt h1 h2

/-- A row of the block of program `p`, with `p` the row's own program. -/
theorem row_mem_tileRow {d : Inst} (hd : d.ok) {t : Nat} (ht : t < d.Tn) :
    t ∈ tileRow d (t / d.BT) := by
  rw [mem_tileRow_iff]
  refine ⟨ht, t % d.BT, Nat.mod_lt _ (bt_pos hd), ?_⟩
  rw [Nat.mul_comm]
  exact (Nat.div_add_mod t d.BT).symm

/-! ## Values, footprints and the per-program result -/

/-- The `bfloat16` element `i` of a buffer in memory `m` (`+0` where absent; `Pre` makes every
element the launch reads present). -/
def rval (m : Mem) (p : Buf .bf16) (i : Nat) : BF16 :=
  match m.read .bf16 (p.ptr (i : Int)).addr with
  | some v => v
  | none => FloatV.ofPat 0

/-- `x[t, j]`, `g[t, j]` and `weight[j]` in the initial memory. -/
def xv (d : Inst) (init : Mem) (t j : Nat) : BF16 := rval init d.x (xIdx d t j)
def gv (d : Inst) (init : Mem) (t j : Nat) : BF16 := rval init d.g (gIdx d t j)
def wv (d : Inst) (init : Mem) (j : Nat) : BF16 := rval init d.w (wIdx d j)

/-- The bytes program `p` reads: its tiles of `x` and `g`, and the first `D` elements of
`weight`. -/
def R (d : Inst) (_ : Mem) (p : Fin (launch d).size) : Set Int :=
  d.x.elems (tileIdx d p.val) ∪ d.g.elems (tileIdx d p.val) ∪ d.w.elems (wElems d)

/-- The bytes program `p` writes: its tile of `y` and its `BT` elements of `rstd`. -/
def W (d : Inst) (_ : Mem) (p : Fin (launch d).size) : Set Int :=
  d.y.elems (tileIdx d p.val) ∪ d.rstd.elems (tileRow d p.val)

/-- What a row `t` of the launch holds in memory `fin`: its `rstd` and its `y` row, within the
tolerances, about the values of the initial memory (the generated `rstdref`, `yref`, `ytol`). -/
def RowDone (d : Inst) (init fin : Mem) (t : Nat) : Prop :=
  (∃ c : F32, fin.read .f32 (d.rstd.ptr (rstdIdx d t)).addr = some c ∧ c.isFinite = true ∧
    |c.toReal - rstdref d (xv d init) t| ≤ (2 : ℝ) ^ (-12 : ℤ) * rstdref d (xv d init) t) ∧
  ∀ j, j < d.D → ∃ c : BF16, fin.read .bf16 (d.y.ptr (yIdx d t j)).addr = some c ∧
    c.isFinite = true ∧
    |c.toReal - yref d (xv d init) (gv d init) (wv d init) t j| ≤
      ytol d (xv d init) (gv d init) (wv d init) t j

/-- What program `p` leaves in memory: each of its rows as `RowDone` says. -/
def Qn (d : Inst) (init : Mem) (p : Nat) (m : Mem) : Prop :=
  ∀ t ∈ tileRow d p, RowDone d init m t

/-- `Qn`, indexed by a program of the grid. -/
def Q (d : Inst) (init : Mem) (p : Fin (launch d).size) (m : Mem) : Prop := Qn d init p.val m

/-! ## Disjointness of the footprints -/

/-- What program `i` writes is disjoint from what any program `j` reads. -/
theorem hWR {d : Inst} (hd : d.ok) (init : Mem) (i j : Fin (launch d).size) :
    Disjoint (W d init i) (R d init j) := by
  refine Disjoint.union_left (Disjoint.union_right (Disjoint.union_right ?_ ?_) ?_)
    (Disjoint.union_right (Disjoint.union_right ?_ ?_) ?_)
  · exact hd.y_x_disj.mono (Buf.elems_mono _ tileIdx_subset_yElems) (Buf.elems_mono _ tileIdx_subset_xElems)
  · exact hd.y_g_disj.mono (Buf.elems_mono _ tileIdx_subset_yElems) (Buf.elems_mono _ tileIdx_subset_gElems)
  · exact hd.y_w_disj.mono (Buf.elems_mono _ tileIdx_subset_yElems) le_rfl
  · exact hd.rstd_x_disj.mono (Buf.elems_mono _ tileRow_subset_rstdElems) (Buf.elems_mono _ tileIdx_subset_xElems)
  · exact hd.rstd_g_disj.mono (Buf.elems_mono _ tileRow_subset_rstdElems) (Buf.elems_mono _ tileIdx_subset_gElems)
  · exact hd.rstd_w_disj.mono (Buf.elems_mono _ tileRow_subset_rstdElems) le_rfl

/-- What program `i` writes is disjoint from what any other program `j` reads or writes. -/
theorem hdisj {d : Inst} (hd : d.ok) (init : Mem) (i j : Fin (launch d).size) (hij : i ≠ j) :
    Disjoint (W d init i) (R d init j ∪ W d init j) := by
  have hij' : i.val ≠ j.val := fun h => hij (Fin.ext h)
  refine Disjoint.union_right (hWR hd init i j) ?_
  have hAA : Disjoint (d.y.elems (tileIdx d i.val)) (d.y.elems (tileIdx d j.val)) :=
    Buf.elems_disjoint d.y (tileIdx_disjoint hd hij')
  have hAB : Disjoint (d.y.elems (tileIdx d i.val)) (d.rstd.elems (tileRow d j.val)) :=
    hd.y_rstd_disj.mono (Buf.elems_mono _ tileIdx_subset_yElems)
      (Buf.elems_mono _ tileRow_subset_rstdElems)
  have hBA : Disjoint (d.rstd.elems (tileRow d i.val)) (d.y.elems (tileIdx d j.val)) :=
    hd.y_rstd_disj.symm.mono (Buf.elems_mono _ tileRow_subset_rstdElems)
      (Buf.elems_mono _ tileIdx_subset_yElems)
  have hBB : Disjoint (d.rstd.elems (tileRow d i.val)) (d.rstd.elems (tileRow d j.val)) :=
    Buf.elems_disjoint d.rstd (tileRow_disjoint (bt_pos hd) hij')
  simp only [W]
  exact Disjoint.union_left (Disjoint.union_right hAA hAB) (Disjoint.union_right hBA hBB)

/-- A program does not read what it writes. -/
theorem hRW {d : Inst} (hd : d.ok) (init : Mem) (i : Fin (launch d).size) :
    Disjoint (R d init i) (W d init i) :=
  (hWR hd init i i).symm

/-! ## The values the initial memory gives -/

/-- The initial values satisfy the assumptions, as read by `xv`, `gv`, `wv`, and every element the
launch reads is present with that value. -/
theorem pre_values {d : Inst} {init : Mem} (hpre : Pre d init) :
    (∀ i0 i1, i0 < d.Tn → i1 < d.D →
      init.read .bf16 (d.x.ptr (xIdx d i0 i1)).addr = some (xv d init i0 i1)) ∧
    (∀ i0 i1, i0 < d.Tn → i1 < d.D →
      init.read .bf16 (d.g.ptr (gIdx d i0 i1)).addr = some (gv d init i0 i1)) ∧
    (∀ i0, i0 < d.D → init.read .bf16 (d.w.ptr (wIdx d i0)).addr = some (wv d init i0)) ∧
    Assumes d (xv d init) (gv d init) (wv d init) := by
  obtain ⟨-, -, -, -, -, x, g, w, hx, hg, hw, hA⟩ := hpre
  have ex : ∀ i0 i1, i0 < d.Tn → i1 < d.D → xv d init i0 i1 = x i0 i1 := fun i0 i1 h0 h1 => by
    simp only [xv, rval, hx i0 i1 h0 h1]
  have eg : ∀ i0 i1, i0 < d.Tn → i1 < d.D → gv d init i0 i1 = g i0 i1 := fun i0 i1 h0 h1 => by
    simp only [gv, rval, hg i0 i1 h0 h1]
  have ew : ∀ i0, i0 < d.D → wv d init i0 = w i0 := fun i0 h0 => by
    simp only [wv, rval, hw i0 h0]
  refine ⟨fun i0 i1 h0 h1 => by rw [hx i0 i1 h0 h1, ex i0 i1 h0 h1],
    fun i0 i1 h0 h1 => by rw [hg i0 i1 h0 h1, eg i0 i1 h0 h1],
    fun i0 h0 => by rw [hw i0 h0, ew i0 h0], ?_⟩
  have hrs : ∀ t, t < d.Tn → rowsum d (xv d init) t = rowsum d x t := fun t ht =>
    Finset.sum_congr rfl fun j hj => by rw [ex t j ht (Finset.mem_range.mp hj)]
  refine ⟨fun t ht j hj => by rw [ex t j ht hj]; exact hA.x_in t ht j hj,
    fun t ht j hj => by rw [eg t j ht hj]; exact hA.g_in t ht j hj,
    fun j hj => by rw [ew j hj]; exact hA.w_in j hj, fun t ht => ?_⟩
  obtain ⟨h1, h2, h3⟩ := hA.range t ht
  refine ⟨fun j hj => by rw [ex t j ht hj]; exact h1 j hj, h2, ?_⟩
  rw [hrs t ht]; exact h3

/-! ## The per-program results give `Post` -/

/-- The per-program results `Q`, together with the untouched bytes, give `Post`. -/
theorem hpost {d : Inst} (hd : d.ok) {init fin : Mem} (hpre : Pre d init)
    (hloc : ∀ i : Fin (launch d).size,
      ∃ m, Q d init i m ∧ ∀ x ∈ R d init i ∪ W d init i, fin x = m x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ W d init i) → fin x = init x) :
    Post d init fin := by
  obtain ⟨hxr, hgr, hwr, hA⟩ := pre_values hpre
  -- every row is done in `fin`
  have hrow : ∀ t, t < d.Tn → RowDone d init fin t := by
    intro t ht
    have hp : t / d.BT < (launch d).size := by
      rw [launch_size]
      exact div_lt_grid hd ht
    obtain ⟨m, hQ, hagree⟩ := hloc ⟨t / d.BT, hp⟩
    have htrow : t ∈ tileRow d (t / d.BT) := row_mem_tileRow hd ht
    obtain ⟨⟨rc, hrc, hrf, hrb⟩, hy⟩ := hQ t htrow
    refine ⟨⟨rc, ?_, hrf, hrb⟩, fun j hj => ?_⟩
    · rw [Mem.read_congr (d := .f32) (a := (d.rstd.ptr (rstdIdx d t)).addr)
        (fun x hx => hagree x (Or.inr (Or.inr (Buf.span_sub_elems d.rstd htrow hx)))), hrc]
    · obtain ⟨c, hc, hcf, hcb⟩ := hy j hj
      refine ⟨c, ?_, hcf, hcb⟩
      have hk : yIdx d t j ∈ tileIdx d (t / d.BT) := ⟨t, htrow, j, hj, rfl⟩
      rw [Mem.read_congr (d := .bf16) (a := (d.y.ptr (yIdx d t j : Int)).addr)
        (fun x hx => hagree x (Or.inr (Or.inl (Buf.span_sub_elems d.y hk hx)))), hc]
  -- the values of the outputs
  let ypick : Nat → Nat → BF16 := fun t j => (fin.read .bf16 (d.y.ptr (yIdx d t j)).addr).getD default
  let rpick : Nat → F32 := fun t => (fin.read .f32 (d.rstd.ptr (rstdIdx d t)).addr).getD default
  have hyr : ∀ t j, t < d.Tn → j < d.D →
      fin.read .bf16 (d.y.ptr (yIdx d t j)).addr = some (ypick t j) := by
    intro t j ht hj
    obtain ⟨c, hc, -⟩ := (hrow t ht).2 j hj
    simp only [ypick, hc, Option.getD_some]
  have hrr : ∀ t, t < d.Tn → fin.read .f32 (d.rstd.ptr (rstdIdx d t)).addr = some (rpick t) := by
    intro t ht
    obtain ⟨c, hc, -⟩ := (hrow t ht).1
    simp only [rpick, hc, Option.getD_some]
  refine ⟨xv d init, gv d init, wv d init, ypick, rpick, hxr, hgr, hwr, hyr, hrr, ⟨?_, ?_⟩, ?_⟩
  · intro t ht
    obtain ⟨c, hc, hcf, hcb⟩ := (hrow t ht).1
    rw [hrr t ht] at hc
    have hcc : rpick t = c := Option.some.inj hc
    have hok := hA.range t ht
    rw [hcc]
    exact ⟨hcf, hcf, ⟨hok.1, hok.2.1⟩, hcb⟩
  · intro t ht j hj
    obtain ⟨c, hc, hcf, hcb⟩ := (hrow t ht).2 j hj
    rw [hyr t j ht hj] at hc
    have hcc : ypick t j = c := Option.some.inj hc
    have hok := hA.range t ht
    have hx := hA.x_in t ht j hj
    have hg := hA.g_in t ht j hj
    have hw := hA.w_in j hj
    have hrefok : rstdref_ok d (xv d init) t := ⟨hok.1, hok.2.1⟩
    have hzok : zref_ok d (xv d init) t j := ⟨hx, hrefok⟩
    have hgate : gateref_ok d (gv d init) t j := ⟨fun _ => ⟨hg.1, hg.1⟩, fun _ => hg.1⟩
    have hgm : gmag_ok d (gv d init) t j := fun _ => hg.1
    have hyok : yref_ok d (xv d init) (gv d init) (wv d init) t j := ⟨hzok, hw.1, hgate⟩
    rw [hcc]
    exact ⟨hcf, hcf, hyok, ⟨hyok, hzok, hw.1, hgm⟩, hcb⟩
  · intro z hz
    apply hfr
    intro i hzi
    refine hz ?_
    rcases hzi with h | h
    · exact Or.inl (Buf.elems_mono _ tileIdx_subset_yElems h)
    · exact Or.inr (Buf.elems_mono _ tileRow_subset_rstdElems h)

end Claims.LayerNormGatedFwd
