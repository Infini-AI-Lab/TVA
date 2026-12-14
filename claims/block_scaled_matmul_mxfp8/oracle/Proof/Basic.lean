import Claim
import TVA.Proof
import Proof.Defs

/-!
# `block_scaled_matmul_mxfp8`: the grid, the per-program footprints and the launch facts
-/

namespace Claims.BlockScaledMxfp8

open TVA

/-! ## The grid -/

/-- `cdiv(M, 128)`: the programs along rows of `c`. -/
def gridM (d : Inst) : Nat := (d.M + 127) / 128

/-- `cdiv(N, 256)`: the programs along columns of `c`. -/
def gridN (d : Inst) : Nat := (d.N + 255) / 256

/-- The number of programs, `cdiv(M, 128) · cdiv(N, 256)`. -/
def grid (d : Inst) : Nat := gridM d * gridN d

/-- The launch has `grid d` programs. -/
theorem launch_size (d : Inst) : (launch d).size = grid d := Launch.size_grid1 _ _ _

/-- The launch does not set `debug`. -/
theorem launch_debug (d : Inst) : (launch d).debug = false := rfl

/-- Program `i` has program id `i`. -/
theorem launch_pid (d : Inst) (i : Fin (launch d).size) : ((launch d).ctx i).pid 0 = (i : Nat) := by
  have hi : (i : Nat) < grid d := lt_of_lt_of_eq i.isLt (launch_size d)
  have hi' : (i : Nat) < (d.M + 127) / 128 * ((d.N + 255) / 256) := by
    simpa [grid, gridM, gridN] using hi
  simp [Launch.ctx, launch, Launch.grid1, Nat.mod_eq_of_lt hi']

/-- `M` is positive. -/
theorem M_pos {d : Inst} (hd : d.ok) : 0 < d.M := hd.M_ok.1.1

/-- `N` is positive. -/
theorem N_pos {d : Inst} (hd : d.ok) : 0 < d.N := hd.N_ok.1.1

/-- `K` is positive. -/
theorem K_pos {d : Inst} (hd : d.ok) : 0 < d.K := hd.K_ok.1.1

/-- `M` is a multiple of `128`. -/
theorem M_div (d : Inst) (hd : d.ok) : d.M = 128 * (d.M / 128) :=
  (Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero hd.M_ok.1.2)).symm

/-- `N` is a multiple of `128`. -/
theorem N_div (d : Inst) (hd : d.ok) : d.N = 128 * (d.N / 128) :=
  (Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero hd.N_ok.1.2)).symm

/-- `K` is a multiple of `128`. -/
theorem K_div (d : Inst) (hd : d.ok) : d.K = 128 * (d.K / 128) :=
  (Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero hd.K_ok.1.2)).symm

/-- `gridM = M / 128`. -/
theorem gridM_eq {d : Inst} (hd : d.ok) : gridM d = d.M / 128 := by
  have := hd.M_ok.1.2
  unfold gridM
  omega

/-- `gridN = cdiv(N, 256)`. -/
theorem gridN_eq {d : Inst} (_hd : d.ok) : gridN d = (d.N + 255) / 256 := rfl

/-- There is at least one program row. -/
theorem gridM_pos {d : Inst} (hd : d.ok) : 0 < gridM d := by
  have := M_pos hd
  unfold gridM
  omega

/-- There is at least one program column. -/
theorem gridN_pos {d : Inst} (hd : d.ok) : 0 < gridN d := by
  have := N_pos hd
  unfold gridN
  omega

/-- `gridM` is at most `M / 128`. -/
theorem gridM_le {d : Inst} (hd : d.ok) : gridM d ≤ d.M / 128 := by
  rw [gridM_eq hd]

/-- The grid has fewer than `2^31` programs. -/
theorem grid_lt {d : Inst} (hd : d.ok) : grid d < 2 ^ 31 := hd.grid_x

/-- The launch is valid. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid :=
  Launch.valid_grid1 hd.grid_x hd.blocks

/-! ## Lengths of the storages (from the per-element fits) -/

theorem pred_mul (A B : Nat) (hA : 0 < A) (hB : 0 < B) : (A - 1) * B + (B - 1) + 1 = A * B := by
  obtain ⟨m, rfl⟩ : ∃ m, A = m + 1 := ⟨A - 1, by omega⟩
  obtain ⟨k, rfl⟩ : ∃ k, B = k + 1 := ⟨B - 1, by omega⟩
  simp only [Nat.add_sub_cancel]
  ring

/-- `a`'s storage holds `M · K` elements. -/
theorem a_len {d : Inst} (hd : d.ok) : d.M * d.K ≤ d.a.len := by
  have hM := M_pos hd
  have hK := K_pos hd
  have h := hd.a_fits (d.M - 1) (d.K - 1) (by omega) (by omega)
  simp only [aIdx] at h
  have e := pred_mul d.M d.K hM hK
  omega

/-- `b`'s storage holds `N · (K / EB)` elements. -/
theorem b_len {d : Inst} (hd : d.ok) : d.N * (d.K / d.EB) ≤ d.b.len := by
  have hN := N_pos hd
  have hK := hd.K_ok
  have hE : d.EB = 1 ∨ d.EB = 2 := by
    rcases hd.dtype_eb with h | h
    · exact Or.inr h.2
    · exact Or.inl h.2
  have hKE : 0 < d.K / d.EB := by rcases hE with h | h <;> rw [h] <;> omega
  have h := hd.b_fits (d.N - 1) (d.K / d.EB - 1) (by omega) (by omega)
  simp only [bIdx] at h
  have e := pred_mul d.N (d.K / d.EB) hN hKE
  omega

/-- `a_scale`'s storage holds `(M / 128) · (K / 128) · 512` elements. -/
theorem as_len {d : Inst} (hd : d.ok) : d.M / 128 * (d.K / 128) * 512 ≤ d.a_scale.len := by
  have hM : 0 < d.M / 128 := by have := hd.M_ok; omega
  have hK : 0 < d.K / 128 := by have := hd.K_ok; omega
  have h := hd.a_scale_fits 0 (d.M / 128 - 1) (d.K / 128 - 1) 1 255 (by omega) (by omega) (by omega)
    (by omega) (by omega)
  simp only [a_scaleIdx] at h
  obtain ⟨m, hm⟩ : ∃ m, d.M / 128 = m + 1 := ⟨d.M / 128 - 1, by omega⟩
  obtain ⟨k, hk⟩ : ∃ k, d.K / 128 = k + 1 := ⟨d.K / 128 - 1, by omega⟩
  rw [hm, hk] at h ⊢
  simp only [Nat.add_sub_cancel] at h
  nlinarith

/-- `b_scale`'s storage holds `(N / 128) · (K / 128) · 512` elements. -/
theorem bs_len {d : Inst} (hd : d.ok) : d.N / 128 * (d.K / 128) * 512 ≤ d.b_scale.len := by
  have hM : 0 < d.N / 128 := by have := hd.N_ok; omega
  have hK : 0 < d.K / 128 := by have := hd.K_ok; omega
  have h := hd.b_scale_fits 0 (d.N / 128 - 1) (d.K / 128 - 1) 1 255 (by omega) (by omega) (by omega)
    (by omega) (by omega)
  simp only [b_scaleIdx] at h
  obtain ⟨m, hm⟩ : ∃ m, d.N / 128 = m + 1 := ⟨d.N / 128 - 1, by omega⟩
  obtain ⟨k, hk⟩ : ∃ k, d.K / 128 = k + 1 := ⟨d.K / 128 - 1, by omega⟩
  rw [hm, hk] at h ⊢
  simp only [Nat.add_sub_cancel] at h
  nlinarith

/-- `c`'s storage holds `M · N` elements. -/
theorem c_len {d : Inst} (hd : d.ok) : d.M * d.N ≤ d.c.len := by
  have hM := M_pos hd
  have hN := N_pos hd
  have h := hd.c_fits (d.M - 1) (d.N - 1) (by omega) (by omega)
  simp only [cIdx] at h
  have e := pred_mul d.M d.N hM hN
  omega

/-! ## The storages' elements are the claim's element sets -/

/-- Every element below `n * m` is some `(i0, i1)` of an `n x m` row-major tensor. -/
theorem sub_rowmajor (n m : Nat) :
    {e : Nat | e < n * m} ⊆ {e | ∃ i0 i1, i0 < n ∧ i1 < m ∧ e = i0 * m + i1} := by
  intro e he
  have hm : 0 < m := by
    rcases Nat.eq_zero_or_pos m with h | h
    · subst h; simp at he
    · exact h
  have he' : e < n * m := he
  refine ⟨e / m, e % m, (Nat.div_lt_iff_lt_mul hm).2 he',
    Nat.mod_lt _ hm, ?_⟩
  have := Nat.div_add_mod e m
  nlinarith

/-- Every element below `R * C * 512` is some `[0, i1, i2, i3, i4]` of an `[1, R, C, 2, 256]` tensor. -/
theorem sub_scale (R C : Nat) :
    {e : Nat | e < R * C * 512} ⊆ {e | ∃ i0 i1 i2 i3 i4, i0 < 1 ∧ i1 < R ∧ i2 < C ∧ i3 < 2 ∧ i4 < 256 ∧
      e = i0 * (((R * C) * 2) * 256) + i1 * ((C * 2) * 256) + i2 * (2 * 256) + i3 * 256 + i4} := by
  intro e he
  have he' : e < R * C * 512 := he
  have hC : 0 < C := by
    rcases Nat.eq_zero_or_pos C with h | h
    · subst h; simp at he'
    · exact h
  have hq : e / 512 < R * C := by omega
  have hr : e % 512 < 512 := Nat.mod_lt _ (by norm_num)
  refine ⟨0, (e / 512) / C, (e / 512) % C, (e % 512) / 256, (e % 512) % 256, by norm_num, ?_,
    Nat.mod_lt _ hC, by omega, Nat.mod_lt _ (by norm_num), ?_⟩
  · exact (Nat.div_lt_iff_lt_mul hC).2 hq
  · have h1 := Nat.div_add_mod e 512
    have h2 := Nat.div_add_mod (e / 512) C
    have h3 := Nat.div_add_mod (e % 512) 256
    generalize e / 512 / C = x1 at *
    generalize e / 512 % C = x2 at *
    generalize e % 512 / 256 = y1 at *
    generalize e % 512 % 256 = y2 at *
    generalize e / 512 = q at *
    generalize e % 512 = r at *
    nlinarith

/-- The output shares no byte with an input. -/
theorem c_in {d : Inst} (hd : d.ok) : Disjoint (cEl d) (inEl d) := by
  have hc : cEl d ⊆ d.c.elems (cElems d) := Buf.elems_mono d.c (sub_rowmajor d.M d.N)
  simp only [inEl]
  refine Disjoint.union_right (Disjoint.union_right (Disjoint.union_right ?_ ?_) ?_) ?_
  · exact Disjoint.mono hc (Buf.elems_mono d.a (sub_rowmajor d.M d.K)) hd.c_a_disj
  · exact Disjoint.mono hc (Buf.elems_mono d.b (sub_rowmajor d.N (d.K / d.EB))) hd.c_b_disj
  · exact Disjoint.mono hc (Buf.elems_mono d.a_scale (sub_scale (d.M / 128) (d.K / 128)))
      hd.c_a_scale_disj
  · exact Disjoint.mono hc (Buf.elems_mono d.b_scale (sub_scale (d.N / 128) (d.K / 128)))
      hd.c_b_scale_disj

/-! ## The lanes of a program's tile of `c` -/

/-- The offsets a program passes to `cDesc`: rows `pid_m · 128`, columns `pid_n · 256`. -/
def laneOffs (d : Inst) (i : Fin (launch d).size) : List Int :=
  [(((i : Nat) % gridM d) * 128 : Nat), (((i : Nat) / gridM d) * 256 : Nat)]

/-- The descriptor coordinates of lane `l` of program `i`'s `c` block. -/
def laneCoord (d : Inst) (i : Fin (launch d).size) (l : Idx [128, 256]) (k : Nat) : Int :=
  TensorDesc.coord (laneOffs d i) l k

/-- The mask of lane `l` of program `i`'s `c` block: the lane lies inside `c`. -/
def laneMask (d : Inst) (i : Fin (launch d).size) (l : Idx [128, 256]) : Bool :=
  ((cDesc d).maskAt (laneCoord d i)).get l

/-- Lane `l` of the tile is in bounds exactly when its row is below `M` and its column below `N`. -/
theorem laneMask_eq (d : Inst) (i : Fin (launch d).size) (l : Idx [128, 256]) :
    laneMask d i l =
      decide (0 ≤ laneCoord d i l 0 ∧ laneCoord d i l 0 < d.M ∧
        0 ≤ laneCoord d i l 1 ∧ laneCoord d i l 1 < d.N) := by
  simp only [laneMask, TensorDesc.maskAt, TensorDesc.inbAt, TensorDesc.rank, cDesc]
  congr 1
  apply propext
  constructor
  · intro h
    have h0 := h 0 (by simp)
    have h1 := h 1 (by simp)
    simpa using ⟨h0.1, h0.2, h1.1, h1.2⟩
  · rintro ⟨a, b, c, e⟩ k hk
    simp only [List.length_cons, List.length_nil] at hk
    interval_cases k
    · exact ⟨a, by simpa using b⟩
    · exact ⟨c, by simpa using e⟩

/-- The row of `c` lane `l` of program `i` lands on. -/
def laneRow (d : Inst) (i : Fin (launch d).size) (l : Idx [128, 256]) : Nat :=
  ((i : Nat) % gridM d) * 128 + l.coord 0

/-- The column of `c` lane `l` of program `i` lands on. -/
def laneCol (d : Inst) (i : Fin (launch d).size) (l : Idx [128, 256]) : Nat :=
  ((i : Nat) / gridM d) * 256 + l.coord 1

/-- The element of `c` lane `l` of program `i` lands on. -/
def laneIdx (d : Inst) (i : Fin (launch d).size) (l : Idx [128, 256]) : Nat :=
  laneRow d i l * d.N + laneCol d i l

/-- Coordinate 0 of lane `l` of the tile is its row. -/
theorem laneCoord_zero (d : Inst) (i : Fin (launch d).size) (l : Idx [128, 256]) :
    laneCoord d i l 0 = ((laneRow d i l : Nat) : Int) := by
  simp [laneCoord, TensorDesc.coord, laneOffs, laneRow]

/-- Coordinate 1 of lane `l` of the tile is its column. -/
theorem laneCoord_one (d : Inst) (i : Fin (launch d).size) (l : Idx [128, 256]) :
    laneCoord d i l 1 = ((laneCol d i l : Nat) : Int) := by
  simp [laneCoord, TensorDesc.coord, laneOffs, laneCol]

/-- The element of `c` that lane `l` addresses is `laneIdx d i l`. -/
theorem elemAt_cDesc (d : Inst) (i : Fin (launch d).size) (l : Idx [128, 256]) :
    (cDesc d).elemAt (laneCoord d i l) = ((laneIdx d i l : Nat) : Int) := by
  simp only [TensorDesc.elemAt, TensorDesc.rank, cDesc, List.length_cons, List.length_nil,
    List.range_succ, List.range_zero, List.map_append, List.map_cons, List.map_nil,
    List.sum_cons, List.sum_nil, List.sum_append, List.nil_append, TensorDesc.coord, laneCoord,
    laneOffs, laneIdx, laneRow, laneCol, List.getD_cons_zero, List.getD_cons_succ]
  push_cast
  ring

/-- The set of elements of `c` program `i` writes. -/
def cImg (d : Inst) (i : Fin (launch d).size) : Set Nat :=
  Buf.img (fun l : Idx [128, 256] => laneIdx d i l) (laneMask d i)

/-- The read footprint of a program: every input element. -/
def R (d : Inst) (_i : Fin (launch d).size) : Set Int := inEl d

/-- The write footprint of a program: its tile of `c`. -/
def W (d : Inst) (i : Fin (launch d).size) : Set Int := d.c.elems (cImg d i)

/-- What a program leaves behind: for every in-bounds lane of its `c` tile, the lane holds a
`float16` value that is the rounding of a finite `float32` value near the exact result, as
`Ensures.out` says of the element (the exact result, `vTol`, `cTol` of the values the initial
memory holds). -/
def Q (d : Inst) (init : Mem) (i : Fin (launch d).size) (m : Mem) : Prop :=
  ∀ l : Idx [128, 256], laneMask d i l = true →
    ∃ c : F16, m.read .f16 (d.c.ptr (cIdx d (laneRow d i l) (laneCol d i l))).addr = some c ∧
      ∃ v : F32,
        (((v.isFinite = true) ∧ (v.isFinite = true ∧
          |v.toReal - (ref d (aR d init) (bR d init) (asR d init) (bsR d init)
            (laneRow d i l) (laneCol d i l))| ≤
            vTol d (aR d init) (bR d init) (asR d init) (bsR d init) (laneRow d i l) (laneCol d i l))) ∧
          (FloatV.NaNEq c (v.cvt : F16))) ∧
        (((|ref d (aR d init) (bR d init) (asR d init) (bsR d init) (laneRow d i l) (laneCol d i l)|) +
            (tolOut d (aR d init) (bR d init) (asR d init) (bsR d init) (laneRow d i l) (laneCol d i l))
            ≤ ((Format.binary16.maxVal : ℚ) : ℝ)) →
          ((c.isFinite = true) ∧ (c.isFinite = true ∧
            |(c.toReal) - (ref d (aR d init) (bR d init) (asR d init) (bsR d init)
              (laneRow d i l) (laneCol d i l))| ≤
              cTol d (aR d init) (bR d init) (asR d init) (bsR d init) (laneRow d i l) (laneCol d i l))))

end Claims.BlockScaledMxfp8
