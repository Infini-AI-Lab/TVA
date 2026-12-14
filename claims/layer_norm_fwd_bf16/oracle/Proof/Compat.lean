import Claim
import TVA.Proof

/-!
# What the proof takes from the generated claim

Index helpers (the flat element `t * D + j` of a `[T, D]` tensor, the group's element of `weight` and
`bias`), the element sets of a launch, and the facts of the generated `Inst.ok` in the form the walk
uses them: the lengths (`x_len`, ... from the per-element `*_fits`), the sets of elements
(`yElems d = matSet d`, ...), the pairwise disjointness of outputs (`y_mean`, ... from the generated
`*_disj`), and `ℚ` forms of the bounds on `eps`. Also a predicate for one covered value.
-/

namespace Claims.LayerNormFwd

open TVA

/-- Element `(t, j)` of a contiguous `[T, D]` tensor. -/
def idx (d : Inst) (t j : Nat) : Nat := t * d.D + j

/-- Element `j` of row `t`'s group in `weight` and `bias`: `(t % G)·D + j`. -/
def gidx (d : Inst) (t j : Nat) : Nat := (t % d.G) * d.D + j

/-- The elements of a `[T, D]` tensor. -/
def matSet (d : Inst) : Set Nat := {k | k < d.T * d.D}

/-- The elements of `residual` and `res_out` the launch touches: those of a `[T, D]` tensor with a
residual, none without. -/
def resSet (d : Inst) : Set Nat := {k | d.hasRes = true ∧ k < d.T * d.D}

/-- The elements of a `[T]` tensor. -/
def rowSet (d : Inst) : Set Nat := {k | k < d.T}

/-- The elements of a `[G·D]` tensor. -/
def vecSet (d : Inst) : Set Nat := {k | k < d.G * d.D}

/-- The real epsilon. -/
noncomputable abbrev epsR (d : Inst) : ℝ := d.eps.toReal

/-- A finite `bfloat16` of magnitude at most `B`. -/
def InOkB (B : ℚ) (a : BF16) : Prop := a.isFinite = true ∧ |a.toRat| ≤ B

/-- A covered element of `x` or `residual`: finite, of magnitude at most `2^56`. -/
def InOk (a : BF16) : Prop := InOkB (2 ^ 56) a

/-- A covered element of `weight` or `bias`: finite, of magnitude at most `2^16`. -/
def InOkW (a : BF16) : Prop := InOkB (2 ^ 16) a

/-! ## Shims for the fields of the generated `Inst.ok` -/

section ok
variable {d : Inst}

theorem Inst.ok.d_pos (hd : d.ok) : 1 ≤ d.D := hd.d_range.1
theorem Inst.ok.d_le (hd : d.ok) : d.D ≤ 512 := hd.d_range.2
theorem Inst.ok.g_pos (hd : d.ok) : 1 ≤ d.G := hd.g_range.1
theorem Inst.ok.g_le (hd : d.ok) : d.G ≤ 2 ^ 16 := hd.g_range.2
theorem Inst.ok.t_lt (hd : d.ok) : d.T < 2 ^ 31 := hd.T_int32
theorem Inst.ok.eps_fin (hd : d.ok) : d.eps.isFinite = true := hd.eps_range.1.1

theorem Inst.ok.eps_ge (hd : d.ok) : (2 : ℚ) ^ (-125 : ℤ) ≤ d.eps.toRat := by
  have h := hd.eps_range.1.2
  have h' : (((2 : ℚ) ^ (-125 : ℤ) : ℚ) : ℝ) ≤ ((d.eps.toRat : ℚ) : ℝ) := by
    push_cast
    exact h
  exact_mod_cast h'

theorem Inst.ok.eps_le (hd : d.ok) : d.eps.toRat ≤ (2 : ℚ) ^ (126 : ℤ) := by
  have h := hd.eps_range.2.2
  have h1 : ((d.eps.toRat : ℚ) : ℝ) ≤ ((2 ^ 126 : ℕ) : ℝ) := h
  have h2 : d.eps.toRat ≤ ((2 ^ 126 : ℕ) : ℚ) := by exact_mod_cast h1
  calc d.eps.toRat ≤ ((2 ^ 126 : ℕ) : ℚ) := h2
    _ = (2 : ℚ) ^ (126 : ℤ) := by norm_num

/-- A `[T, D]` storage with every element inside holds `T·D` elements. -/
theorem mat_len (hd : d.ok) {len : Nat}
    (h : ∀ i0 i1, i0 < d.T → i1 < d.D → i0 * d.D + i1 < len) : d.T * d.D ≤ len := by
  obtain ⟨T', hT⟩ : ∃ T', d.T = T' + 1 := ⟨d.T - 1, by have := hd.t_pos; omega⟩
  obtain ⟨D', hD⟩ : ∃ D', d.D = D' + 1 := ⟨d.D - 1, by have := hd.d_pos; omega⟩
  have h1 := h T' D' (by omega) (by omega)
  rw [hD] at h1 ⊢
  rw [hT]
  have h2 : (T' + 1) * (D' + 1) = T' * (D' + 1) + D' + 1 := by ring
  omega

theorem Inst.ok.x_len (hd : d.ok) : d.T * d.D ≤ d.x.len := mat_len hd hd.x_fits
theorem Inst.ok.res_len (hd : d.ok) : d.hasRes = true → d.T * d.D ≤ d.res.len :=
  fun h => mat_len hd (hd.res_fits h)
theorem Inst.ok.y_len (hd : d.ok) : d.T * d.D ≤ d.y.len := mat_len hd hd.y_fits
theorem Inst.ok.res_out_len (hd : d.ok) : d.hasRes = true → d.T * d.D ≤ d.res_out.len :=
  fun h => mat_len hd (hd.res_out_fits h)

theorem Inst.ok.mean_len (hd : d.ok) : d.T ≤ d.mean.len := by
  have := hd.mean_fits (d.T - 1) (by have := hd.t_pos; omega)
  have h2 := hd.t_pos
  simp only [meanIdx] at this
  omega

theorem Inst.ok.rstd_len (hd : d.ok) : d.T ≤ d.rstd.len := by
  have := hd.rstd_fits (d.T - 1) (by have := hd.t_pos; omega)
  have h2 := hd.t_pos
  simp only [rstdIdx] at this
  omega

theorem Inst.ok.w_len (hd : d.ok) : d.G * d.D ≤ d.w.len := by
  have h1 : 0 < d.G * d.D := Nat.mul_pos hd.g_pos hd.d_pos
  have := hd.w_fits (d.G * d.D - 1) (by omega)
  simp only [wIdx] at this
  omega

theorem Inst.ok.b_len (hd : d.ok) : d.G * d.D ≤ d.b.len := by
  have h1 : 0 < d.G * d.D := Nat.mul_pos hd.g_pos hd.d_pos
  have := hd.b_fits (d.G * d.D - 1) (by omega)
  simp only [bIdx] at this
  omega

/-! ## The sets of elements -/

/-- A flat element below `T·D` is some `(t, j)` of the `[T, D]` tensor. -/
theorem mat_elem (hd : d.ok) {k : Nat} (hk : k < d.T * d.D) :
    ∃ i0 i1, i0 < d.T ∧ i1 < d.D ∧ k = i0 * d.D + i1 := by
  have hD := hd.d_pos
  refine ⟨k / d.D, k % d.D, ?_, Nat.mod_lt _ (by omega), ?_⟩
  · exact (Nat.div_lt_iff_lt_mul (by omega)).mpr hk
  · rw [Nat.mul_comm]; exact (Nat.div_add_mod k d.D).symm

theorem mat_elem_lt {i0 i1 : Nat} (hi0 : i0 < d.T) (hi1 : i1 < d.D) : i0 * d.D + i1 < d.T * d.D := by
  have h4 : i0 * d.D + d.D = (i0 + 1) * d.D := by ring
  have h5 : (i0 + 1) * d.D ≤ d.T * d.D := Nat.mul_le_mul_right _ hi0
  omega

theorem xElems_eq (hd : d.ok) : xElems d = matSet d := by
  ext k
  constructor
  · rintro ⟨i0, i1, h0, h1, rfl⟩; exact mat_elem_lt h0 h1
  · intro hk
    obtain ⟨i0, i1, h0, h1, h⟩ := mat_elem hd hk
    exact ⟨i0, i1, h0, h1, h⟩

theorem yElems_eq (hd : d.ok) : yElems d = matSet d := by
  ext k
  constructor
  · rintro ⟨i0, i1, h0, h1, rfl⟩; exact mat_elem_lt h0 h1
  · intro hk
    obtain ⟨i0, i1, h0, h1, h⟩ := mat_elem hd hk
    exact ⟨i0, i1, h0, h1, h⟩

theorem resElems_eq (hd : d.ok) : resElems d = matSet d := by
  ext k
  constructor
  · rintro ⟨i0, i1, h0, h1, rfl⟩; exact mat_elem_lt h0 h1
  · intro hk
    obtain ⟨i0, i1, h0, h1, h⟩ := mat_elem hd hk
    exact ⟨i0, i1, h0, h1, h⟩

theorem res_outElems_eq (hd : d.ok) : res_outElems d = matSet d := by
  ext k
  constructor
  · rintro ⟨i0, i1, h0, h1, rfl⟩; exact mat_elem_lt h0 h1
  · intro hk
    obtain ⟨i0, i1, h0, h1, h⟩ := mat_elem hd hk
    exact ⟨i0, i1, h0, h1, h⟩

theorem meanElems_eq : meanElems d = rowSet d := by
  ext k
  constructor
  · rintro ⟨i0, h0, rfl⟩; exact h0
  · intro hk; exact ⟨k, hk, rfl⟩

theorem rstdElems_eq : rstdElems d = rowSet d := by
  ext k
  constructor
  · rintro ⟨i0, h0, rfl⟩; exact h0
  · intro hk; exact ⟨k, hk, rfl⟩

theorem wElems_eq : wElems d = vecSet d := by
  ext k
  constructor
  · rintro ⟨i0, h0, rfl⟩; exact h0
  · intro hk; exact ⟨k, hk, rfl⟩

theorem bElems_eq : bElems d = vecSet d := by
  ext k
  constructor
  · rintro ⟨i0, h0, rfl⟩; exact h0
  · intro hk; exact ⟨k, hk, rfl⟩

/-- Without a residual no element of `residual` / `res_out` is touched. -/
theorem resSet_empty (h : ¬ d.hasRes = true) : resSet d = ∅ := by
  ext k
  simp only [resSet, Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false]
  exact fun hk => h hk.1

theorem Buf.elems_empty {dt : DType} (b : Buf dt) : b.elems ∅ = ∅ := by
  ext x
  simp only [Buf.elems, Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false]
  rintro ⟨j, hj, _⟩
  exact hj

theorem resSet_eq (h : d.hasRes = true) : resSet d = matSet d := by
  ext k
  simp [resSet, matSet, h]

/-! ## The pairwise disjointness of outputs, over the sets above -/

theorem Inst.ok.y_mean (hd : d.ok) :
    Disjoint (d.y.elems (matSet d)) (d.mean.elems (rowSet d)) := by
  have := hd.y_mean_disj
  rwa [yElems_eq hd, meanElems_eq] at this

theorem Inst.ok.y_rstd (hd : d.ok) :
    Disjoint (d.y.elems (matSet d)) (d.rstd.elems (rowSet d)) := by
  have := hd.y_rstd_disj
  rwa [yElems_eq hd, rstdElems_eq] at this

theorem Inst.ok.mean_rstd (hd : d.ok) :
    Disjoint (d.mean.elems (rowSet d)) (d.rstd.elems (rowSet d)) := by
  have := hd.mean_rstd_disj
  rwa [meanElems_eq, rstdElems_eq] at this

theorem Inst.ok.y_res_out (hd : d.ok) :
    Disjoint (d.y.elems (matSet d)) (d.res_out.elems (resSet d)) := by
  by_cases h : d.hasRes = true
  · have := hd.y_res_out_disj h
    rw [resSet_eq h]
    rwa [yElems_eq hd, res_outElems_eq hd] at this
  · rw [resSet_empty h, Buf.elems_empty]
    exact disjoint_bot_right

theorem Inst.ok.res_out_mean (hd : d.ok) :
    Disjoint (d.res_out.elems (resSet d)) (d.mean.elems (rowSet d)) := by
  by_cases h : d.hasRes = true
  · have := hd.res_out_mean_disj h
    rwa [res_outElems_eq hd, meanElems_eq, ← resSet_eq h] at this
  · rw [resSet_empty h, Buf.elems_empty]
    exact disjoint_bot_left

theorem Inst.ok.res_out_rstd (hd : d.ok) :
    Disjoint (d.res_out.elems (resSet d)) (d.rstd.elems (rowSet d)) := by
  by_cases h : d.hasRes = true
  · have := hd.res_out_rstd_disj h
    rwa [res_outElems_eq hd, rstdElems_eq, ← resSet_eq h] at this
  · rw [resSet_empty h, Buf.elems_empty]
    exact disjoint_bot_left

/-- `Assumes`' bound on an element of `x` or `residual`, as `InOk`. -/
theorem inOk_of {a : BF16}
    (h : a.isFinite = true ∧ (a.isFinite = true ∧ |a.toReal| ≤ ((2 ^ 56 : ℕ) : ℝ))) : InOk a := by
  refine ⟨h.1, ?_⟩
  have h1 : (|a.toRat| : ℝ) ≤ ((2 ^ 56 : ℕ) : ℝ) := by
    have := h.2.2
    unfold FloatV.toReal at this
    simpa using this
  exact_mod_cast h1

/-- `Assumes`' bound on an element of `weight` or `bias`, as `InOkW`. -/
theorem inOkW_of {a : BF16} (hf : a.isFinite = true)
    (h : a.isFinite = true ∧ |a.toReal| ≤ ((2 ^ 16 : ℕ) : ℝ)) : InOkW a := by
  refine ⟨hf, ?_⟩
  have h1 : (|a.toRat| : ℝ) ≤ ((2 ^ 16 : ℕ) : ℝ) := by
    have := h.2
    unfold FloatV.toReal at this
    simpa using this
  exact_mod_cast h1

end ok

end Claims.LayerNormFwd
