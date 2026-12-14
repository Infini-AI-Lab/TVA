import Claim
import TVA.Proof

/-!
# `l2norm_bwd_bf16`: facts the proof reads off the generated claim

`Tn d` is the row count as a natural number, the `Inst.ok` fields in the shapes the proof uses them,
the row dot product and absolute sum of a row as functions of its values, what a read of a buffer of
any listed dtype gives (`ValAt`, `RstdAt`, `DxOk`, `Stored`), and the view of a buffer at its dtype.
-/

namespace Claims.L2NormBwd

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
theorem Inst.ok.grid_lt {d : Inst} (hd : d.ok) : (Tn d + d.BT - 1) / d.BT < 2 ^ 31 := hd.grid_x

theorem Inst.ok.bt_pow2 {d : Inst} (hd : d.ok) : ∃ e, d.BT = 2 ^ e := by
  have h := hd.blocks [d.BT] (by simp [blockShapes])
  exact h.1 d.BT (by simp)

theorem Inst.ok.block_le {d : Inst} (hd : d.ok) : d.BT * d.BD ≤ 2 ^ 20 := by
  have h := (hd.blocks [d.BT, d.BD] (by simp [blockShapes])).2
  simpa using h

/-- `n` rows of `D ≥ 1` elements fit when every element does. -/
theorem len_of_fits {n D len : Nat} (hD : 0 < D) (h : ∀ i0 i1, i0 < n → i1 < D → i0 * D + i1 < len) :
    n * D ≤ len := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  · obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
    have := h m (D - 1) (by omega) (by omega)
    have h2 : (m + 1) * D = m * D + D := by ring
    omega

theorem Inst.ok.y_len {d : Inst} (hd : d.ok) : Tn d * d.D ≤ d.y.len := len_of_fits hd.d_pos hd.y_fits
theorem Inst.ok.dy_len {d : Inst} (hd : d.ok) : Tn d * d.D ≤ d.dy.len := len_of_fits hd.d_pos hd.dy_fits
theorem Inst.ok.dx_len {d : Inst} (hd : d.ok) : Tn d * d.D ≤ d.dx.len := len_of_fits hd.d_pos hd.dx_fits
theorem Inst.ok.r_len {d : Inst} (hd : d.ok) : Tn d ≤ d.rstd.len := by
  rcases Nat.eq_zero_or_pos (Tn d) with h | h
  · omega
  · have := hd.rstd_fits (Tn d - 1) (Nat.sub_lt h Nat.one_pos)
    simp only [rstdIdx] at this
    omega

/-- Element `j` of row `t` of the `[T, D]` view: `t·D + j` (the index of `y`, `dy` and `dx`). -/
def xIdx (d : Inst) (t j : Nat) : Nat := t * d.D + j

/-! ## One row -/

/-- The exact dot product of a row, `S = Σ_{j<D} g_j·a_j`, in the reals. -/
noncomputable def rowDot (a g : Nat → ℝ) (D : Nat) : ℝ := ∑ j ∈ Finset.range D, g j * a j

/-- The absolute dot product of a row, `A = Σ_{j<D} |g_j·a_j|`, in the reals. -/
noncomputable def rowAbs (a g : Nat → ℝ) (D : Nat) : ℝ := ∑ j ∈ Finset.range D, |g j * a j|

theorem bf16_zero_toReal : (FloatV.ofPat 0 : BF16).toReal = 0 := by
  show ((Format.bfloat16.toRat 0 : ℚ) : ℝ) = 0
  have : Format.bfloat16.toRat 0 = 0 := by decide +kernel
  rw [this]; simp

theorem f32_zero_toReal : (FloatV.ofPat 0 : F32).toReal = 0 := by
  show ((Format.binary32.toRat 0 : ℚ) : ℝ) = 0
  have : Format.binary32.toRat 0 = 0 := by decide +kernel
  rw [this]; simp

/-! ## Reading a buffer of a listed dtype -/

/-- Element `k` of a buffer of dtype `t` holds, in memory `m`, a finite value whose real value is `v`. -/
def ValAt {t : DType} (b : Buf t) (m : Mem) (k : Nat) (v : ℝ) : Prop :=
  ∃ c : t.Val, m.read t (b.ptr k).addr = some c ∧ y_tFin c = true ∧ y_tReal c = v

/-- Element `t` of `rstd` holds, in memory `m`, a finite `float32` whose real value is `r`. -/
def RstdAt (d : Inst) (m : Mem) (t : Nat) (r : ℝ) : Prop :=
  ∃ c : F32, m.read .f32 (d.rstd.ptr t).addr = some c ∧ c.isFinite = true ∧ c.toReal = r

/-- Element `k` of `dx` in the final memory is a finite value of `dx`'s dtype within the tolerance of
that dtype of `ref` (with the scale `M` and the floor factor `F`). -/
def DxOk (d : Inst) (fin : Mem) (k : Nat) (ref M F : ℝ) : Prop :=
  ∃ c : d.dx_t.Val, fin.read d.dx_t (d.dx.ptr (k : Int)).addr = some c ∧ dx_tFin c = true ∧
    |dx_tReal c - ref| ≤
      (if d.dx_t = DType.bf16 then (2 : ℝ) ^ (-8 : ℤ) * |ref| + (2 : ℝ) ^ (-17 : ℤ) * M
        + (2 : ℝ) ^ (-133 : ℤ) * F
       else (2 : ℝ) ^ (-18 : ℤ) * M + (2 : ℝ) ^ (-138 : ℤ) * F)

/-- Element `k` of `dx` holds the store of the `float32` value `x` (for the dtype of `b`): its rounding
to `bfloat16` (up to NaN payload), or `x` itself. -/
def Stored {t : DType} (b : Buf t) (m : Mem) (k : Nat) (x : F32) : Prop :=
  match t, b with
  | .bf16, b => ∃ c : BF16, m.read .bf16 (b.ptr k).addr = some c ∧
      FloatV.NaNEq (FloatV.cvtWith .rn x) c
  | .f32, b => m.read .f32 (b.ptr k).addr = some x
  | _, _ => False

theorem dy_tFin_eq {dt : DType} (x : dt.Val) : dy_tFin x = y_tFin x := by cases dt <;> rfl
theorem dy_tReal_eq {dt : DType} (x : dt.Val) : dy_tReal x = y_tReal x := by cases dt <;> rfl
theorem dx_tFin_eq {dt : DType} (x : dt.Val) : dx_tFin x = y_tFin x := by cases dt <;> rfl
theorem dx_tReal_eq {dt : DType} (x : dt.Val) : dx_tReal x = y_tReal x := by cases dt <;> rfl

/-! ## What `Pre` gives -/

/-- Two reads of one element give one value. -/
theorem valAt_unique {t : DType} {b : Buf t} {m : Mem} {k : Nat} {v w : ℝ}
    (hv : ValAt b m k v) (hw : ValAt b m k w) : v = w := by
  obtain ⟨c, hc, -, rfl⟩ := hv
  obtain ⟨c', hc', -, rfl⟩ := hw
  rw [hc] at hc'
  cases hc'
  rfl

/-- What `Pre` gives on one row `t`: every element read is a finite value, and the room of the row
(`rowAbs` is the sum over the row). -/
theorem pre_facts {d : Inst} {init : Mem} (hpre : Pre d init) :
    (∀ t, t < Tn d → (∃ r, RstdAt d init t r) ∧
      ∀ j, j < d.D → (∃ v, ValAt d.y init (xIdx d t j) v) ∧ (∃ v, ValAt d.dy init (xIdx d t j) v)) ∧
    ∀ t, t < Tn d → ∀ (a g : Nat → ℝ) (r : ℝ),
      (∀ j, j < d.D → ValAt d.y init (xIdx d t j) (a j)) →
      (∀ j, j < d.D → ValAt d.dy init (xIdx d t j) (g j)) → RstdAt d init t r →
      ∀ j, j < d.D → (1 + |r|) * (1 + |a j|) * (1 + |g j| + rowAbs a g d.D) ≤ 2 ^ 124 := by
  obtain ⟨-, -, -, -, y, dy, rstd, hy, hdy, hr, hA⟩ := hpre
  refine ⟨fun t ht => ⟨⟨(rstd t).toReal, rstd t, hr t ht, hA.rstd_finite t ht, rfl⟩, fun j hj =>
    ⟨⟨_, y t j, hy t j ht hj, hA.y_finite t ht j hj, rfl⟩,
      ⟨y_tReal (dy t j), dy t j, hdy t j ht hj, by rw [← dy_tFin_eq]; exact hA.dy_finite t ht j hj, rfl⟩⟩⟩,
    fun t ht a g r hva hvg hvr j hj => ?_⟩
  have hay : ∀ k, k < d.D → a k = y_tReal (y t k) := fun k hk => by
    obtain ⟨c, hc, -, hcr⟩ := hva k hk
    have := (hy t k ht hk).symm.trans hc
    rw [← hcr, Option.some.inj this]
  have hgy : ∀ k, k < d.D → g k = y_tReal (dy t k) := fun k hk => by
    obtain ⟨c, hc, -, hcr⟩ := hvg k hk
    have := (hdy t k ht hk).symm.trans hc
    rw [← hcr, Option.some.inj this]
  have hry : r = (rstd t).toReal := by
    obtain ⟨c, hc, -, hcr⟩ := hvr
    have := (hr t ht).symm.trans hc
    rw [← hcr, Option.some.inj this]
  have hrow : row_abs d y dy t = rowAbs a g d.D := by
    unfold row_abs rowAbs
    refine Finset.sum_congr rfl fun k hk => ?_
    have hk' := Finset.mem_range.1 hk
    rw [dy_tReal_eq, ← hgy k hk', ← hay k hk']
  have h := (hA.room t ht j hj).2.2.2.2
  rw [dy_tReal_eq] at h
  have e : ((2 ^ 124 : ℕ) : ℝ) = 2 ^ 124 := by norm_num
  rw [e] at h
  subst hry
  rw [hay j hj, hgy j hj, ← hrow]
  exact h

/-! ## Transport along `t = t0` -/

theorem valAt_view {t t0 : DType} (b : Buf t) (h : t = t0) {m : Mem} {k : Nat} {v : ℝ} :
    ValAt b m k v → ValAt (⟨b.base, b.len⟩ : Buf t0) m k v := by subst h; exact id

theorem elems_sub_of {t t0 : DType} (b : Buf t) (h : t = t0) {S : Set Nat} {R : Set Int}
    (hR : b.elems S ⊆ R) : (⟨b.base, b.len⟩ : Buf t0).elems S ⊆ R := by subst h; exact hR

theorem stored_of {t t0 : DType} (b : Buf t) (h : t = t0) {m : Mem} {k : Nat} {x : F32} :
    Stored (⟨b.base, b.len⟩ : Buf t0) m k x → Stored b m k x := by subst h; exact id

theorem stored_bf16 {t : DType} (b : Buf t) (h : t = .bf16) {m : Mem} {k : Nat} {x : F32}
    (hs : Stored b m k x) : ∃ c : BF16, m.read .bf16 ((⟨b.base, b.len⟩ : Buf .bf16).ptr k).addr = some c ∧
      FloatV.NaNEq (FloatV.cvtWith .rn x) c := by subst h; exact hs

theorem stored_f32 {t : DType} (b : Buf t) (h : t = .f32) {m : Mem} {k : Nat} {x : F32}
    (hs : Stored b m k x) : m.read .f32 ((⟨b.base, b.len⟩ : Buf .f32).ptr k).addr = some x := by
  subst h; exact hs

theorem DxOk_bf16 {d : Inst} (hyt : d.dx_t = .bf16) (m : Mem) (k : Nat) (ref M F : ℝ)
    (h : ∃ c : BF16, m.read .bf16 ((⟨d.dx.base, d.dx.len⟩ : Buf .bf16).ptr (k : Int)).addr = some c ∧
      c.isFinite = true ∧
      |c.toReal - ref| ≤ (2 : ℝ) ^ (-8 : ℤ) * |ref| + (2 : ℝ) ^ (-17 : ℤ) * M + (2 : ℝ) ^ (-133 : ℤ) * F) :
    DxOk d m k ref M F := by
  obtain ⟨T, D, BD, NB, BT, eps, y_t, dy_t, dx_t, y, rstd, dy, dx⟩ := d
  simp only at hyt
  subst hyt
  simpa [DxOk, dx_tFin, dx_tReal] using h

theorem DxOk_f32 {d : Inst} (hyt : d.dx_t = .f32) (m : Mem) (k : Nat) (ref M F : ℝ)
    (h : ∃ c : F32, m.read .f32 ((⟨d.dx.base, d.dx.len⟩ : Buf .f32).ptr (k : Int)).addr = some c ∧
      c.isFinite = true ∧
      |c.toReal - ref| ≤ (2 : ℝ) ^ (-18 : ℤ) * M + (2 : ℝ) ^ (-138 : ℤ) * F) :
    DxOk d m k ref M F := by
  obtain ⟨T, D, BD, NB, BT, eps, y_t, dy_t, dx_t, y, rstd, dy, dx⟩ := d
  simp only at hyt
  subst hyt
  simpa [DxOk, dx_tFin, dx_tReal] using h

end Claims.L2NormBwd
