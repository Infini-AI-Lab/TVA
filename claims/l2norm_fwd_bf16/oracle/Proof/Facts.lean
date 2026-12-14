import Claim
import TVA.Proof

/-!
# `l2norm_fwd_bf16`: facts the proof reads off the generated claim

`Tn d` is the row count as a natural number, the `Inst.ok` fields in the shapes the proof uses them,
the row sum and the exact factor as functions of one row, the view of `y` at its dtype, and what
`Pre` gives about the reads of one row.
-/

namespace Claims.L2NormFwd

open TVA

/-- The number of rows `T`, a natural number (`rows : 0 ≤ T`). -/
def Tn (d : Inst) : Nat := d.T.toNat

theorem Tn_cast {d : Inst} (hd : d.ok) : ((Tn d : Nat) : Int) = d.T := Int.toNat_of_nonneg hd.rows

/-! ## The fields of `Inst.ok` -/

theorem Inst.ok.d_pos {d : Inst} (hd : d.ok) : 0 < d.D := hd.d_range.1
theorem Inst.ok.d_le {d : Inst} (hd : d.ok) : d.D ≤ 512 := hd.d_range.2
theorem Inst.ok.d_bd {d : Inst} (hd : d.ok) : d.D ≤ d.BD := hd.bd_range.1.1
theorem Inst.ok.bd_le {d : Inst} (hd : d.ok) : d.BD ≤ 512 := hd.bd_range.1.2
theorem Inst.ok.bd_pow2 {d : Inst} (hd : d.ok) : ∃ e, d.BD = 2 ^ e := hd.bd_range.2
theorem Inst.ok.eps_fin {d : Inst} (hd : d.ok) : d.eps.isFinite = true := hd.eps_range.1.1
theorem Inst.ok.grid_lt {d : Inst} (hd : d.ok) : (Tn d + d.BT - 1) / d.BT < 2 ^ 31 := hd.grid_x

theorem Inst.ok.bt_pow2 {d : Inst} (hd : d.ok) : ∃ e, d.BT = 2 ^ e := by
  have h := hd.blocks [d.BT] (by simp [blockShapes])
  exact h.1 d.BT (by simp)

theorem Inst.ok.block_le {d : Inst} (hd : d.ok) : d.BT * d.BD ≤ 2 ^ 20 := by
  have h := (hd.blocks [d.BT, d.BD] (by simp [blockShapes])).2
  simpa using h

theorem Inst.ok.eps_lo {d : Inst} (hd : d.ok) : (2 : ℚ) ^ (-125 : ℤ) ≤ d.eps.toRat := by
  have h := hd.eps_range.1.2
  simp only [FloatV.toReal] at h
  have h2 : (((2 : ℚ) ^ (-125 : ℤ) : ℚ) : ℝ) ≤ (d.eps.toRat : ℝ) := by push_cast; exact h
  exact_mod_cast h2

theorem Inst.ok.eps_hi {d : Inst} (hd : d.ok) : d.eps.toRat ≤ (2 : ℚ) ^ (126 : ℤ) := by
  have h := hd.eps_range.2.2
  simp only [FloatV.toReal] at h
  have h2 : (d.eps.toRat : ℝ) ≤ ((2 : ℚ) ^ (126 : ℤ) : ℚ) := by
    push_cast at h ⊢; simpa using h
  exact_mod_cast h2

/-- `n` rows of `D ≥ 1` elements fit when every element does. -/
theorem len_of_fits {n D len : Nat} (hD : 0 < D) (h : ∀ i0 i1, i0 < n → i1 < D → i0 * D + i1 < len) :
    n * D ≤ len := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  · obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
    have := h m (D - 1) (by omega) (by omega)
    have h2 : (m + 1) * D = m * D + D := by ring
    omega

theorem Inst.ok.x_len {d : Inst} (hd : d.ok) : Tn d * d.D ≤ d.x.len := len_of_fits hd.d_pos hd.x_fits
theorem Inst.ok.y_len {d : Inst} (hd : d.ok) : Tn d * d.D ≤ d.y.len := len_of_fits hd.d_pos hd.y_fits
theorem Inst.ok.r_len {d : Inst} (hd : d.ok) : Tn d ≤ d.rstd.len := by
  rcases Nat.eq_zero_or_pos (Tn d) with h | h
  · omega
  · have := hd.rstd_fits (Tn d - 1) (Nat.sub_lt h Nat.one_pos)
    simp only [rstdIdx] at this
    omega

/-! ## One row -/

/-- The exact sum of squares of a row, `Σ_{j<D} a_j²`, in the reals. -/
noncomputable def rowSum (a : Nat → BF16) (D : Nat) : ℝ := ∑ j ∈ Finset.range D, (a j).toReal ^ 2

/-- The exact factor of a row: `1 / sqrt(Σ_j a_j² + eps)`. -/
noncomputable def rstdRef (a : Nat → BF16) (D : Nat) (e : ℝ) : ℝ := (√(rowSum a D + e))⁻¹

/-- The relative tolerance of `rstd[t]`, `2^-12`. -/
def rstdTol : ℚ := 2 ^ (-12 : ℤ)

/-- The generated `row_sum` of a row is `rowSum`. -/
theorem row_sum_eq (d : Inst) (x : Nat → Nat → BF16) (t : Nat) : row_sum d x t = rowSum (x t) d.D := by
  simp only [row_sum, rowSum, sq]

/-- The generated `rstd_ref` of a row is `rstdRef`. -/
theorem rstd_ref_eq (d : Inst) (x : Nat → Nat → BF16) (t : Nat) :
    rstd_ref d x t = rstdRef (x t) d.D d.eps.toReal := by
  simp only [rstd_ref, rstdRef, row_sum_eq, one_div]

/-- What `Pre` gives on one row: the reads of the row, and every row that agrees with them is finite
and has `sum + eps ≤ 2^126`. -/
theorem row_facts {d : Inst} {init : Mem} (hpre : Pre d init) :
    (∀ t, t < Tn d → ∀ j, j < d.D → ∃ a : BF16,
      init.read .bf16 (d.x.ptr (xIdx d t j)).addr = some a ∧ a.isFinite = true) ∧
    ∀ t, t < Tn d → ∀ a : Nat → BF16,
      (∀ j, j < d.D → init.read .bf16 (d.x.ptr (xIdx d t j)).addr = some (a j)) →
        rowSum a d.D + d.eps.toReal ≤ 2 ^ 126 := by
  obtain ⟨-, -, -, x, hx, hA⟩ := hpre
  refine ⟨fun t ht j hj => ⟨x t j, hx t j ht hj, hA.x_finite t ht j hj⟩, fun t ht a ha => ?_⟩
  have hax : ∀ j, j < d.D → a j = x t j := fun j hj => by
    have := (ha j hj).symm.trans (hx t j ht hj)
    exact Option.some.inj this
  have hs : rowSum a d.D = row_sum d x t := by
    rw [row_sum_eq]
    exact Finset.sum_congr rfl (fun j hj => by rw [hax j (Finset.mem_range.1 hj)])
  rw [hs]
  have := (hA.row_norm t ht).2.2
  have e : ((2 ^ 126 : ℕ) : ℝ) = 2 ^ 126 := by norm_num
  rw [e] at this
  exact this

/-! ## The view of `y` at its dtype -/

/-- `y` as a `bfloat16` buffer (for `y_t = bf16`). -/
def ybf (d : Inst) : Buf .bf16 := ⟨d.y.base, d.y.len⟩

/-- `y` as a `float32` buffer (for `y_t = f32`). -/
def ycf (d : Inst) : Buf .f32 := ⟨d.y.base, d.y.len⟩

theorem buf_elems_of {t t0 : DType} (b : Buf t) (h : t = t0) (S : Set Nat) :
    b.elems S = (⟨b.base, b.len⟩ : Buf t0).elems S := by subst h; rfl

theorem buf_valid_of {t t0 : DType} (b : Buf t) (h : t = t0) (m : Mem) :
    b.Valid m ↔ (⟨b.base, b.len⟩ : Buf t0).Valid m := by subst h; exact Iff.rfl

theorem buf_ptr_of {t t0 : DType} (b : Buf t) (h : t = t0) (k : Int) :
    (⟨(b.ptr k).addr⟩ : Ptr t0) = (⟨b.base, b.len⟩ : Buf t0).ptr k := by subst h; rfl

theorem buf_span_of {t t0 : DType} (b : Buf t) (h : t = t0) (k : Int) :
    Mem.span t (b.ptr k).addr = Mem.span t0 ((⟨b.base, b.len⟩ : Buf t0).ptr k).addr := by
  subst h; rfl

/-- The value read at an element of `y`, of its dtype, is finite and within the tolerance of the dtype. -/
def YOk (d : Inst) (m : Mem) (k : Nat) (ref scale : ℝ) : Prop :=
  ∃ c : d.y_t.Val, m.read d.y_t (d.y.ptr (k : Int)).addr = some c ∧ y_tFin c = true ∧
    |y_tReal c - ref| ≤ (if d.y_t = DType.bf16 then (2 : ℝ) ^ (-7 : ℤ) else (2 : ℝ) ^ (-11 : ℤ)) * scale
      + (if d.y_t = DType.bf16 then (2 : ℝ) ^ (-132 : ℤ) else (2 : ℝ) ^ (-149 : ℤ))

theorem YOk_bf16 {d : Inst} (hyt : d.y_t = .bf16) (m : Mem) (k : Nat) (ref scale : ℝ)
    (h : ∃ c : BF16, m.read .bf16 ((ybf d).ptr (k : Int)).addr = some c ∧ c.isFinite = true ∧
      |c.toReal - ref| ≤ (2 : ℝ) ^ (-7 : ℤ) * scale + (2 : ℝ) ^ (-132 : ℤ)) : YOk d m k ref scale := by
  obtain ⟨T, D, BD, NB, BT, eps, y_t, x, y, rstd⟩ := d
  simp only at hyt
  subst hyt
  simpa [YOk, ybf, y_tFin, y_tReal] using h

theorem YOk_f32 {d : Inst} (hyt : d.y_t = .f32) (m : Mem) (k : Nat) (ref scale : ℝ)
    (h : ∃ c : F32, m.read .f32 ((ycf d).ptr (k : Int)).addr = some c ∧ c.isFinite = true ∧
      |c.toReal - ref| ≤ (2 : ℝ) ^ (-11 : ℤ) * scale + (2 : ℝ) ^ (-149 : ℤ)) : YOk d m k ref scale := by
  obtain ⟨T, D, BD, NB, BT, eps, y_t, x, y, rstd⟩ := d
  simp only at hyt
  subst hyt
  simpa [YOk, ycf, y_tFin, y_tReal] using h

end Claims.L2NormFwd
