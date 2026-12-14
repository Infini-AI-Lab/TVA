import Claim
import TVA.Proof
import Proof.Lanes
import Proof.Facts

/-!
# `l2norm_fwd_bf16`: the grid, the footprints and the per-program result

Program `p` of the grid reads the `[BT, D]` tile of `x`, writes its `[BT, D]` tile of `y` and its
`BT` elements of `rstd` (`R`, `W`), and leaves there the `rstd` and `y` values `Post` asks for on
its rows (`Q`). This file proves the grid facts (`launch_size`, `launch_pid`, validity), that
distinct programs have disjoint write footprints and that no program reads what it writes
(`hdisj`, `hRW`), and that the per-program results give `Post` (`hpost`).
-/

namespace Claims.L2NormFwd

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

/-- The bytes program `p` reads: the elements of its tile of `x`. -/
def R (d : Inst) (_ : Mem) (p : Fin (launch d).size) : Set Int :=
  d.x.elems (tileIdx d p.val)

/-- The bytes program `p` writes: its tile of `y` and its `BT` elements of `rstd`. -/
def W (d : Inst) (_ : Mem) (p : Fin (launch d).size) : Set Int :=
  d.y.elems (tileIdx d p.val) ∪ d.rstd.elems (tileRow d p.val)

/-- What program `p` leaves in memory: on each of its rows, the values the claim asks for. -/
def Qn (d : Inst) (init : Mem) (p : Nat) (m : Mem) : Prop :=
  ∀ t ∈ tileRow d p, ∃ a : Nat → BF16,
    (∀ j, j < d.D → init.read .bf16 (d.x.ptr (xIdx d t j)).addr = some (a j)) ∧
    (∃ rc : F32, m.read .f32 (d.rstd.ptr t).addr = some rc ∧ rc.isFinite = true ∧
      |rc.toReal - rstdRef a d.D d.eps.toReal| ≤
        (rstdTol : ℝ) * rstdRef a d.D d.eps.toReal) ∧
    (∀ j, j < d.D → YOk d m (xIdx d t j) ((a j).toReal * rstdRef a d.D d.eps.toReal)
      (|(a j).toReal| * rstdRef a d.D d.eps.toReal))

/-- `Qn`, indexed by a program of the grid. -/
def Q (d : Inst) (init : Mem) (p : Fin (launch d).size) (m : Mem) : Prop := Qn d init p.val m

/-- The bytes of element `k` of `y`. -/
def ySpan (d : Inst) (k : Nat) : Set Int := Mem.span d.y_t (d.y.ptr (k : Int)).addr

/-- `YOk` for element `k` of `y` depends only on the bytes of that element. -/
theorem YOk.congr_read {d : Inst} {m m' : Mem} {k : Nat} {ref scale : ℝ}
    (h : ∀ x ∈ ySpan d k, m' x = m x) : YOk d m k ref scale → YOk d m' k ref scale := by
  rintro ⟨c, hc, hf, hb⟩
  exact ⟨c, by rw [Mem.read_congr h, hc], hf, hb⟩

/-! ## Disjointness of the footprints -/

/-- What program `i` writes is disjoint from what any other program `j` reads or writes. -/
theorem hdisj {d : Inst} (hd : d.ok) (init : Mem) (i j : Fin (launch d).size) (hij : i ≠ j) :
    Disjoint (W d init i) (R d init j ∪ W d init j) := by
  have hij' : i.val ≠ j.val := fun h => hij (Fin.ext h)
  have hAC : Disjoint (d.y.elems (tileIdx d i.val)) (d.x.elems (tileIdx d j.val)) :=
    hd.y_x_disj.mono (Buf.elems_mono _ tileIdx_subset_yElems) (Buf.elems_mono _ tileIdx_subset_xElems)
  have hAA : Disjoint (d.y.elems (tileIdx d i.val)) (d.y.elems (tileIdx d j.val)) :=
    Buf.elems_disjoint d.y (tileIdx_disjoint hd hij')
  have hAB : Disjoint (d.y.elems (tileIdx d i.val)) (d.rstd.elems (tileRow d j.val)) :=
    hd.y_rstd_disj.mono (Buf.elems_mono _ tileIdx_subset_yElems) (Buf.elems_mono _ tileRow_subset_rstdElems)
  have hBC : Disjoint (d.rstd.elems (tileRow d i.val)) (d.x.elems (tileIdx d j.val)) :=
    hd.rstd_x_disj.mono (Buf.elems_mono _ tileRow_subset_rstdElems) (Buf.elems_mono _ tileIdx_subset_xElems)
  have hBA : Disjoint (d.rstd.elems (tileRow d i.val)) (d.y.elems (tileIdx d j.val)) :=
    hd.y_rstd_disj.symm.mono (Buf.elems_mono _ tileRow_subset_rstdElems) (Buf.elems_mono _ tileIdx_subset_yElems)
  have hBB : Disjoint (d.rstd.elems (tileRow d i.val)) (d.rstd.elems (tileRow d j.val)) :=
    Buf.elems_disjoint d.rstd (tileRow_disjoint (bt_pos hd) hij')
  simp only [W, R]
  exact Disjoint.union_left
    (Disjoint.union_right hAC (Disjoint.union_right hAA hAB))
    (Disjoint.union_right hBC (Disjoint.union_right hBA hBB))

/-- A program does not read what it writes. -/
theorem hRW {d : Inst} (hd : d.ok) (init : Mem) (i : Fin (launch d).size) :
    Disjoint (R d init i) (W d init i) := by
  simp only [W, R]
  exact Disjoint.union_right
    (hd.y_x_disj.symm.mono (Buf.elems_mono _ tileIdx_subset_xElems) (Buf.elems_mono _ tileIdx_subset_yElems))
    (hd.rstd_x_disj.symm.mono (Buf.elems_mono _ tileIdx_subset_xElems)
      (Buf.elems_mono _ tileRow_subset_rstdElems))

/-! ## The per-program results give `Post` -/

/-- The per-program results `Q`, together with the untouched bytes, give the claim's `Post`. -/
theorem hpost {d : Inst} (hd : d.ok) {init fin : Mem} (hpre : Pre d init)
    (hloc : ∀ i : Fin (launch d).size,
      ∃ m, Q d init i m ∧ ∀ x ∈ R d init i ∪ W d init i, fin x = m x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ W d init i) → fin x = init x) :
    Post d init fin := by
  -- every row has its values
  have hrow : ∀ t, t < Tn d → ∃ a : Nat → BF16,
      (∀ j, j < d.D → init.read .bf16 (d.x.ptr (xIdx d t j)).addr = some (a j)) ∧
      (∃ rc : F32, fin.read .f32 (d.rstd.ptr t).addr = some rc ∧ rc.isFinite = true ∧
        |rc.toReal - rstdRef a d.D d.eps.toReal| ≤
          (rstdTol : ℝ) * rstdRef a d.D d.eps.toReal) ∧
      ∀ j, j < d.D → YOk d fin (xIdx d t j) ((a j).toReal * rstdRef a d.D d.eps.toReal)
        (|(a j).toReal| * rstdRef a d.D d.eps.toReal) := by
    intro t ht
    have hp : t / d.BT < (launch d).size := by
      rw [launch_size]
      exact div_lt_grid hd ht
    obtain ⟨m, hQ, hagree⟩ := hloc ⟨t / d.BT, hp⟩
    have htrow : t ∈ tileRow d (t / d.BT) := row_mem_tileRow hd ht
    obtain ⟨a, ha, ⟨rc, hrc, hrf, hrb⟩, hy⟩ := hQ t htrow
    refine ⟨a, ha, ⟨rc, ?_, hrf, hrb⟩, fun j hj => ?_⟩
    · rw [Mem.read_congr (d := .f32) (a := (d.rstd.ptr t).addr)
        (fun x hx => hagree x (Or.inr (Or.inr (Buf.span_sub_elems d.rstd htrow hx)))), hrc]
    · refine YOk.congr_read (fun x hx => hagree x (Or.inr (Or.inl ?_))) (hy j hj)
      exact Buf.span_sub_elems d.y (S := tileIdx d (t / d.BT)) (j := xIdx d t j)
        ⟨t, htrow, j, hj, rfl⟩ hx
  have : Nonempty d.y_t.Val := by
    rcases hd.y_t_dtype with h | h <;> rw [h] <;> exact ⟨default⟩
  obtain ⟨hfin, -⟩ := row_facts hpre
  choose! a ha hr hy using hrow
  choose! rc hrc hrf hrb using hr
  have hy' : ∀ t j, t < Tn d → j < d.D → ∃ c : d.y_t.Val,
      fin.read d.y_t (d.y.ptr ((xIdx d t j : Nat) : Int)).addr = some c ∧ y_tFin c = true ∧
      |y_tReal c - (a t j).toReal * rstdRef (a t) d.D d.eps.toReal| ≤
        (if d.y_t = DType.bf16 then (2 : ℝ) ^ (-7 : ℤ) else (2 : ℝ) ^ (-11 : ℤ)) *
          (|(a t j).toReal| * rstdRef (a t) d.D d.eps.toReal) +
        (if d.y_t = DType.bf16 then (2 : ℝ) ^ (-132 : ℤ) else (2 : ℝ) ^ (-149 : ℤ)) :=
    fun t j ht hj => hy t ht j hj
  choose! c hc hcf hcb using hy'
  have hafin : ∀ t, t < Tn d → ∀ j, j < d.D → (a t j).isFinite = true := by
    intro t ht j hj
    obtain ⟨a', h1, h2⟩ := hfin t ht j hj
    have := (ha t ht j hj).symm.trans h1
    rw [Option.some.inj this]
    exact h2
  have hok : ∀ t, t < Tn d → row_sum_ok d a t := fun t ht j hj => ⟨hafin t ht j hj, hafin t ht j hj⟩
  have htol : (rstdTol : ℝ) = (2 : ℝ) ^ (-12 : ℤ) := by simp only [rstdTol]; norm_num
  refine ⟨a, c, rc, fun i0 i1 h0 h1 => ha i0 h0 i1 h1, fun i0 i1 h0 h1 => hc i0 i1 h0 h1,
    fun i0 h0 => hrc i0 h0, ⟨?_, ?_⟩, ?_⟩
  · intro t ht
    refine ⟨hrf t ht, ⟨hok t ht, hd.eps_fin⟩, ?_⟩
    rw [rstd_ref_eq, ← htol]
    exact hrb t ht
  · intro t ht j hj
    refine ⟨hcf t j ht hj, hafin t ht j hj, ⟨hok t ht, hd.eps_fin⟩, ?_⟩
    rw [rstd_ref_eq]
    exact hcb t j ht hj
  · intro z hz
    apply hfr
    intro i hzi
    simp only [W] at hzi
    rcases hzi with hzi | hzi
    · exact hz (Or.inl (Buf.elems_mono _ tileIdx_subset_yElems hzi))
    · exact hz (Or.inr (Buf.elems_mono _ tileRow_subset_rstdElems hzi))

end Claims.L2NormFwd
