import Claim
import TVA.Proof
import Proof.Lanes
import Proof.Facts

/-!
# `l2norm_bwd_bf16`: the grid, the footprints and the per-program result

Program `p` of the grid reads the `[BT, D]` tiles of `y` and `dy` and its `BT` elements of `rstd`,
writes its `[BT, D]` tile of `dx` (`R`, `W`), and leaves there the `dx` values `Post` asks for on
its rows (`Q`). This file proves the grid facts (`launch_size`, `launch_pid`, validity), that
distinct programs have disjoint write footprints and that no program reads what it writes
(`hdisj`, `hRW`), and that the per-program results give `Post` (`hpost`).
-/

namespace Claims.L2NormBwd

open TVA

/-! ## The grid and the launch -/

/-- The number of programs, `cdiv(T, BT)`. -/
abbrev grid (d : Inst) : Nat := (Tn d + d.BT - 1) / d.BT

/-- The launch has one program per `cdiv(T, BT)` block of rows. -/
theorem launch_size (d : Inst) : (launch d).size = grid d := Launch.size_grid1 _ _ _

/-- Program `i` of the launch has `program_id(0) = i`. -/
theorem launch_pid (d : Inst) (i : Fin (launch d).size) : ((launch d).ctx i).pid 0 = i := by
  have hi : (i : Nat) < grid d := lt_of_lt_of_eq i.isLt (launch_size d)
  have hi' : (i : Nat) < (d.T.toNat + d.BT - 1) / d.BT := hi
  simp [Launch.ctx, launch, Launch.grid1, Nat.mod_eq_of_lt hi']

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
theorem div_lt_grid {d : Inst} (hd : d.ok) {t : Nat} (ht : t < Tn d) : t / d.BT < grid d := by
  have hB := bt_pos hd
  have h1 : t / d.BT ≤ (Tn d - 1) / d.BT := Nat.div_le_div_right (by omega)
  have h2 : (Tn d - 1) / d.BT < ((Tn d - 1) + d.BT) / d.BT := by
    have h := Nat.add_mul_div_left (Tn d - 1) 1 hB
    rw [Nat.mul_one] at h
    rw [h]
    exact Nat.lt_succ_self _
  have h3 : (Tn d - 1) + d.BT = Tn d + d.BT - 1 := by
    rw [Nat.add_sub_assoc (by omega : 1 ≤ d.BT)]
    have h4 : Tn d - 1 + 1 = Tn d := Nat.sub_add_cancel (by omega : 1 ≤ Tn d)
    omega
  show t / d.BT < (Tn d + d.BT - 1) / d.BT
  rw [← h3]
  exact lt_of_le_of_lt h1 h2

/-- A row of the block of program `p`, with `p` the row's own program. -/
theorem row_mem_tileRow {d : Inst} (hd : d.ok) {t : Nat} (ht : t < Tn d) :
    t ∈ tileRow d (t / d.BT) := by
  rw [mem_tileRow_iff]
  refine ⟨ht, t % d.BT, Nat.mod_lt _ (bt_pos hd), ?_⟩
  rw [Nat.mul_comm]
  exact (Nat.div_add_mod t d.BT).symm

/-! ## Footprints and the per-program result -/

/-- The bytes program `p` reads: the elements of its tiles of `y` and `dy`, and its rows of
`rstd`. -/
def R (d : Inst) (_ : Mem) (p : Fin (launch d).size) : Set Int :=
  d.y.elems (tileIdx d p.val) ∪ d.dy.elems (tileIdx d p.val) ∪ d.rstd.elems (tileRow d p.val)

/-- The bytes program `p` writes: its tile of `dx`. -/
def W (d : Inst) (_ : Mem) (p : Fin (launch d).size) : Set Int :=
  d.dx.elems (tileIdx d p.val)

/-- What program `p` leaves in memory: on each of its rows, the `dx` values the claim asks for. -/
def Qn (d : Inst) (init : Mem) (p : Nat) (m : Mem) : Prop :=
  ∀ t ∈ tileRow d p, ∃ (a g : Nat → ℝ) (r : ℝ),
    (∀ j, j < d.D → ValAt d.y init (xIdx d t j) (a j)) ∧
    (∀ j, j < d.D → ValAt d.dy init (xIdx d t j) (g j)) ∧ RstdAt d init t r ∧
    ∀ j, j < d.D → DxOk d m (xIdx d t j)
      (g j * r - rowDot a g d.D * a j * r)
      (|r| * (|g j| + rowAbs a g d.D * |a j|))
      ((1 + |r|) * (1 + |a j|))

/-- `Qn`, indexed by a program of the grid. -/
def Q (d : Inst) (init : Mem) (p : Fin (launch d).size) (m : Mem) : Prop := Qn d init p.val m

/-- The bytes of element `k` of `dx`. -/
def spanOf (d : Inst) (k : Nat) : Set Int := Mem.span d.dx_t (d.dx.ptr (k : Int)).addr

/-- `DxOk` for element `k` of `dx` depends only on the bytes of that element. -/
theorem DxOk.congr_read {d : Inst} {m m' : Mem} {k : Nat} {ref M F : ℝ}
    (h : ∀ x ∈ spanOf d k, m' x = m x) : DxOk d m k ref M F → DxOk d m' k ref M F := by
  rintro ⟨c, hc, hf, hb⟩
  exact ⟨c, by rw [Mem.read_congr h, hc], hf, hb⟩

/-! ## Disjointness of the footprints -/

/-- What a program writes is disjoint from what any program reads. -/
theorem hWR {d : Inst} (hd : d.ok) (i j : Nat) :
    Disjoint (d.dx.elems (tileIdx d i))
      (d.y.elems (tileIdx d j) ∪ d.dy.elems (tileIdx d j) ∪ d.rstd.elems (tileRow d j)) :=
  Disjoint.union_right
    (Disjoint.union_right
      (hd.dx_y_disj.mono (Buf.elems_mono _ tileIdx_subset_dxElems) (Buf.elems_mono _ tileIdx_subset_yElems))
      (hd.dx_dy_disj.mono (Buf.elems_mono _ tileIdx_subset_dxElems) (Buf.elems_mono _ tileIdx_subset_dyElems)))
    (hd.dx_rstd_disj.mono (Buf.elems_mono _ tileIdx_subset_dxElems)
      (Buf.elems_mono _ tileRow_subset_rstdElems))

/-- What program `i` writes is disjoint from what any other program `j` reads or writes. -/
theorem hdisj {d : Inst} (hd : d.ok) (init : Mem) (i j : Fin (launch d).size) (hij : i ≠ j) :
    Disjoint (W d init i) (R d init j ∪ W d init j) := by
  have hij' : i.val ≠ j.val := fun h => hij (Fin.ext h)
  simp only [W, R]
  exact Disjoint.union_right (hWR hd i.val j.val)
    (Buf.elems_disjoint _ (tileIdx_disjoint hd hij'))

/-- A program does not read what it writes. -/
theorem hRW {d : Inst} (hd : d.ok) (init : Mem) (i : Fin (launch d).size) :
    Disjoint (R d init i) (W d init i) := by
  simp only [W, R]
  exact (hWR hd i.val i.val).symm

/-! ## The per-program results give `Post` -/

/-- The per-program results `Q`, together with the untouched bytes, give the claim's `Post`. -/
theorem hpost {d : Inst} (hd : d.ok) {init fin : Mem} (hpre : Pre d init)
    (hloc : ∀ i : Fin (launch d).size,
      ∃ m, Q d init i m ∧ ∀ x ∈ R d init i ∪ W d init i, fin x = m x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ W d init i) → fin x = init x) :
    Post d init fin := by
  have hrow : ∀ t, t < Tn d → ∃ (a g : Nat → ℝ) (r : ℝ),
      (∀ j, j < d.D → ValAt d.y init (xIdx d t j) (a j)) ∧
      (∀ j, j < d.D → ValAt d.dy init (xIdx d t j) (g j)) ∧ RstdAt d init t r ∧
      ∀ j, j < d.D → DxOk d fin (xIdx d t j)
        (g j * r - rowDot a g d.D * a j * r)
        (|r| * (|g j| + rowAbs a g d.D * |a j|))
        ((1 + |r|) * (1 + |a j|)) := by
    intro t ht
    have hp : t / d.BT < (launch d).size := by
      rw [launch_size]
      exact div_lt_grid hd ht
    obtain ⟨m, hQ, hagree⟩ := hloc ⟨t / d.BT, hp⟩
    have htrow : t ∈ tileRow d (t / d.BT) := row_mem_tileRow hd ht
    obtain ⟨a, g, r, ha, hg, hr, hdx⟩ := hQ t htrow
    refine ⟨a, g, r, ha, hg, hr, fun j hj => ?_⟩
    refine DxOk.congr_read (fun x hx => hagree x (Or.inr ?_)) (hdx j hj)
    exact Buf.span_sub_elems d.dx (S := tileIdx d (t / d.BT)) (j := xIdx d t j)
      ⟨t, htrow, j, hj, rfl⟩ hx
  have : Nonempty d.y_t.Val := by
    rcases hd.y_t_dtype with h | h <;> rw [h] <;> exact ⟨default⟩
  have : Nonempty d.dy_t.Val := by
    rcases hd.dy_t_dtype with h | h <;> rw [h] <;> exact ⟨default⟩
  have : Nonempty d.dx_t.Val := by
    rcases hd.dx_t_dtype with h | h <;> rw [h] <;> exact ⟨default⟩
  choose! a g r ha hg hr hdx using hrow
  have hy' : ∀ t j, t < Tn d → j < d.D → ∃ c : d.y_t.Val,
      init.read d.y_t (d.y.ptr ((yIdx d t j : Nat) : Int)).addr = some c ∧ y_tFin c = true ∧
        y_tReal c = a t j := fun t j ht hj => ha t ht j hj
  have hg' : ∀ t j, t < Tn d → j < d.D → ∃ c : d.dy_t.Val,
      init.read d.dy_t (d.dy.ptr ((dyIdx d t j : Nat) : Int)).addr = some c ∧ y_tFin c = true ∧
        y_tReal c = g t j := fun t j ht hj => hg t ht j hj
  have hr' : ∀ t, t < Tn d → ∃ c : F32,
      init.read .f32 (d.rstd.ptr ((rstdIdx d t : Nat) : Int)).addr = some c ∧ c.isFinite = true ∧
        c.toReal = r t := fun t ht => hr t ht
  have hx' : ∀ t j, t < Tn d → j < d.D → ∃ c : d.dx_t.Val,
      fin.read d.dx_t (d.dx.ptr ((dxIdx d t j : Nat) : Int)).addr = some c ∧ dx_tFin c = true ∧
        |dx_tReal c - (g t j * r t - rowDot (a t) (g t) d.D * a t j * r t)| ≤
          (if d.dx_t = DType.bf16 then (2 : ℝ) ^ (-8 : ℤ) *
              |g t j * r t - rowDot (a t) (g t) d.D * a t j * r t|
              + (2 : ℝ) ^ (-17 : ℤ) * (|r t| * (|g t j| + rowAbs (a t) (g t) d.D * |a t j|))
              + (2 : ℝ) ^ (-133 : ℤ) * ((1 + |r t|) * (1 + |a t j|))
            else (2 : ℝ) ^ (-18 : ℤ) * (|r t| * (|g t j| + rowAbs (a t) (g t) d.D * |a t j|))
              + (2 : ℝ) ^ (-138 : ℤ) * ((1 + |r t|) * (1 + |a t j|))) :=
    fun t j ht hj => hdx t ht j hj
  choose! cy hcy hcyf hcyr using hy'
  choose! cdy hcdy hcdyf hcdyr using hg'
  choose! cr hcr hcrf hcrr using hr'
  choose! cx hcx hcxf hcxb using hx'
  have hrdot : ∀ t, t < Tn d → row_dot d cy cdy t = rowDot (a t) (g t) d.D := by
    intro t ht
    unfold row_dot rowDot
    refine Finset.sum_congr rfl fun k hk => ?_
    have hk' := Finset.mem_range.1 hk
    rw [dy_tReal_eq, hcdyr t k ht hk', hcyr t k ht hk']
  have hrabs : ∀ t, t < Tn d → row_abs d cy cdy t = rowAbs (a t) (g t) d.D := by
    intro t ht
    unfold row_abs rowAbs
    refine Finset.sum_congr rfl fun k hk => ?_
    have hk' := Finset.mem_range.1 hk
    rw [dy_tReal_eq, hcdyr t k ht hk', hcyr t k ht hk']
  have hrow_ok : ∀ t, t < Tn d → ∀ j, j < d.D → dy_tFin (cdy t j) = true ∧ y_tFin (cy t j) = true :=
    fun t ht j hj => ⟨by rw [dy_tFin_eq]; exact hcdyf t j ht hj, hcyf t j ht hj⟩
  refine ⟨cy, cr, cdy, cx, fun i0 i1 h0 h1 => hcy i0 i1 h0 h1, fun i0 h0 => hcr i0 h0,
    fun i0 i1 h0 h1 => hcdy i0 i1 h0 h1, fun i0 i1 h0 h1 => hcx i0 i1 h0 h1, ⟨?_⟩, ?_⟩
  · intro t ht j hj
    have hF := hcdyf t j ht hj
    have hFd : dy_tFin (cdy t j) = true := by rw [dy_tFin_eq]; exact hF
    have hRf := hcrf t ht
    have hrd : row_dot_ok d cy cdy t := fun j hj => hrow_ok t ht j hj
    have hra : row_abs_ok d cy cdy t := fun j hj => hrow_ok t ht j hj
    have hYf := hcyf t j ht hj
    have hXf : dx_tFin (cx t j) = true := hcxf t j ht hj
    have hb := hcxb t j ht hj
    rw [hrdot t ht, hrabs t ht, dy_tReal_eq, hcdyr t j ht hj, hcyr t j ht hj, hcrr t ht]
    exact ⟨hXf, hFd, hRf, hrd, hYf,
      fun _ => ⟨hFd, hRf, hrd, hYf, hRf, hRf, hFd, hra, hYf, hRf, hYf⟩,
      fun _ => ⟨hRf, hFd, hra, hYf, hRf, hYf⟩, hb⟩
  · intro z hz
    apply hfr
    intro i hzi
    simp only [W] at hzi
    exact hz (Buf.elems_mono _ tileIdx_subset_dxElems hzi)

end Claims.L2NormBwd
