import Claim
import TVA.Proof
import TVA.Proof.Float.Tree

/-!
# `attn_bwd_pre_f16`: what the proof uses of the generated claim

The proof's own `ℚ` form of the tolerance (`dotQ`, `dotAbsQ`, `tolQ`: the bound of the walk, `fine_le`), the
two index sets the programs read and write (`inSet`, `outSet`), and the facts of the generated `Inst.ok` in the form
the walk uses them.
-/

namespace Claims.AttnBwdPre

open TVA

/-- The exact dot product of two rows (the walk's `ℚ` form). -/
def dotQ (vo vdo : Nat → F16) (D : Nat) : ℚ := ∑ k ∈ Finset.range D, (vo k).toRat * (vdo k).toRat

/-- The sum of the products' magnitudes (the walk's `ℚ` form). -/
def dotAbsQ (vo vdo : Nat → F16) (D : Nat) : ℚ := ∑ k ∈ Finset.range D, |(vo k).toRat * (vdo k).toRat|

/-- The tolerance (the walk's `ℚ` form): `2^-19·B + 2^-138`. -/
def tolQ (B : ℚ) : ℚ := 2 ^ (-19 : ℤ) * B + 2 ^ (-138 : ℤ)

/-- **The tolerance covers the fine bound** at the covered sizes: for `D ≤ 256`, the bound of
`D` products rounded once each in `float32` (`u·|a·b| + η`, `u = 2^-24`, `η = 2^-150`) and summed
along a tree of depth `⌈log₂ D⌉` with `D − 1` fusable additions (`3u`, `4η` each;
`Tree.errBound δ η d N A = ((1 + δ)^d − 1)·A + η·N·(1 + δ)^d`) is below `tolQ B`. -/
theorem fine_le {D : Nat} (hD : D ≤ 256) {B : ℚ} (hB : 0 ≤ B) :
    Tree.errBound (3 * 2 ^ (-24 : ℤ)) (4 * 2 ^ (-150 : ℤ)) (Nat.clog 2 D) (D - 1)
        ((1 + 2 ^ (-24 : ℤ)) * B + D * 2 ^ (-150 : ℤ)) + (2 ^ (-24 : ℤ) * B + D * 2 ^ (-150 : ℤ))
      ≤ tolQ B := by
  have hδ : (0 : ℚ) ≤ 3 * 2 ^ (-24 : ℤ) := by positivity
  have hη : (0 : ℚ) ≤ 4 * 2 ^ (-150 : ℤ) := by positivity
  have hDD : (D : ℚ) ≤ 256 := by exact_mod_cast hD
  have hA : 0 ≤ (1 + 2 ^ (-24 : ℤ)) * B + D * 2 ^ (-150 : ℤ) := by positivity
  have hAA : (1 + 2 ^ (-24 : ℤ)) * B + D * 2 ^ (-150 : ℤ) ≤
      (1 + 2 ^ (-24 : ℤ)) * B + (256 : ℕ) * 2 ^ (-150 : ℤ) := by
    have : (D : ℚ) * 2 ^ (-150 : ℤ) ≤ (256 : ℕ) * 2 ^ (-150 : ℤ) :=
      mul_le_mul_of_nonneg_right (by exact_mod_cast hD) (by positivity)
    linarith
  have hc : Nat.clog 2 256 = 8 := by
    rw [show (256 : ℕ) = 2 ^ 8 by norm_num]; exact Nat.clog_pow 2 8 (by norm_num)
  have h1 := Tree.errBound_mono hδ hη (d := Nat.clog 2 D) (d' := Nat.clog 2 256) (N := D - 1)
    (N' := 256 - 1) (Nat.clog_mono_right 2 hD) (by omega) hA hAA
  have h2 : (D : ℚ) * 2 ^ (-150 : ℤ) ≤ 256 * 2 ^ (-150 : ℤ) :=
    mul_le_mul_of_nonneg_right hDD (by positivity)
  rw [hc] at h1
  unfold Tree.errBound at h1 ⊢
  unfold tolQ
  norm_num at h1 h2 ⊢
  linarith

/-! ## The index sets -/

/-- The rows the launch computes: the elements `r < Z·H·N_CTX` of `Delta`. -/
def outSet (d : Inst) : Set Nat := {r | r < d.Z * d.H * d.N_CTX}

/-- The input elements the launch reads: the elements `e < Z·H·N_CTX·HEAD_DIM` of `O` and `DO`. -/
def inSet (d : Inst) : Set Nat := {e | e < d.Z * d.H * d.N_CTX * d.HEAD_DIM}

theorem outSet_sub (d : Inst) : outSet d ⊆ DeltaElems d := fun r hr => ⟨r, hr, rfl⟩

theorem inSet_sub_O (d : Inst) : inSet d ⊆ OElems d := by
  intro e he
  have hD : 0 < d.HEAD_DIM := by
    rcases Nat.eq_zero_or_pos d.HEAD_DIM with h | h
    · simp [inSet, h] at he
    · exact h
  refine ⟨e / d.HEAD_DIM, e % d.HEAD_DIM, ?_, Nat.mod_lt _ hD, ?_⟩
  · exact (Nat.div_lt_iff_lt_mul hD).2 he
  · simp only [OIdx]; rw [Nat.mul_comm]; exact (Nat.div_add_mod e d.HEAD_DIM).symm

theorem inSet_sub_DO (d : Inst) : inSet d ⊆ DOElems d := by
  intro e he
  have hD : 0 < d.HEAD_DIM := by
    rcases Nat.eq_zero_or_pos d.HEAD_DIM with h | h
    · simp [inSet, h] at he
    · exact h
  refine ⟨e / d.HEAD_DIM, e % d.HEAD_DIM, ?_, Nat.mod_lt _ hD, ?_⟩
  · exact (Nat.div_lt_iff_lt_mul hD).2 he
  · simp only [DOIdx]; rw [Nat.mul_comm]; exact (Nat.div_add_mod e d.HEAD_DIM).symm

/-! ## The facts of `Inst.ok` -/

namespace Inst.ok

theorem block_pow2 {d : Inst} (hd : d.ok) : ∃ e, d.BLOCK_M = 2 ^ e := by
  have h := hd.blocks [d.BLOCK_M] (by simp [blockShapes])
  exact h.1 d.BLOCK_M (by simp)

theorem head_pow2 {d : Inst} (hd : d.ok) : ∃ e, d.HEAD_DIM = 2 ^ e := by
  have h := hd.blocks [d.HEAD_DIM] (by simp [blockShapes])
  exact h.1 d.HEAD_DIM (by simp)

theorem block_le {d : Inst} (hd : d.ok) : d.BLOCK_M * d.HEAD_DIM ≤ 2 ^ 20 := by
  have h := hd.blocks [d.BLOCK_M, d.HEAD_DIM] (by simp [blockShapes])
  simpa [Shape.TritonOk] using h.2

theorem ctx_lt {d : Inst} (hd : d.ok) : d.N_CTX < 2 ^ 31 := hd.N_CTX_int32

theorem bh_lt {d : Inst} (hd : d.ok) : d.Z * d.H < 2 ^ 16 := hd.grid_y

theorem grid_lt {d : Inst} (hd : d.ok) : d.N_CTX / d.BLOCK_M * (d.Z * d.H) < 2 ^ 31 := by
  simpa using hd.grid_size

end Inst.ok

/-- `BLOCK_M` divides `N_CTX`. -/
theorem ctx_dvd' {d : Inst} (hd : d.ok) : d.BLOCK_M ∣ d.N_CTX := Nat.dvd_of_mod_eq_zero hd.ctx_dvd

/-- `(N_CTX - 1) · HEAD_DIM < 2^31` (in `ℕ`). -/
theorem row_fit' {d : Inst} (hd : d.ok) : (d.N_CTX - 1) * d.HEAD_DIM < 2 ^ 31 := by
  have h := hd.row_fit
  rcases Nat.eq_zero_or_pos d.N_CTX with h0 | h0
  · simp [h0]
  · have : ((d.N_CTX - 1 : ℕ) : ℤ) = (d.N_CTX : ℤ) - 1 := by omega
    have h2 : (((d.N_CTX - 1) * d.HEAD_DIM : ℕ) : ℤ) < ((2 ^ 31 : ℕ) : ℤ) := by
      push_cast [this]; exact_mod_cast h
    exact_mod_cast h2

/-- `(Z·H - 1) · HEAD_DIM · N_CTX < 2^31` (in `ℕ`). -/
theorem head_fit' {d : Inst} (hd : d.ok) : (d.Z * d.H - 1) * d.HEAD_DIM * d.N_CTX < 2 ^ 31 := by
  have h := hd.head_fit
  rcases Nat.eq_zero_or_pos (d.Z * d.H) with h0 | h0
  · simp [h0]
  · have : ((d.Z * d.H - 1 : ℕ) : ℤ) = ((d.Z * d.H : ℕ) : ℤ) - 1 := by omega
    have h2 : (((d.Z * d.H - 1) * d.HEAD_DIM * d.N_CTX : ℕ) : ℤ) < ((2 ^ 31 : ℕ) : ℤ) := by
      push_cast [this]; exact_mod_cast h
    exact_mod_cast h2

/-- Storage length from the per-element fit, for a row-major `(R, D)` view. -/
theorem len_of_fits2 {R D len : Nat} (h : ∀ i0 i1, i0 < R → i1 < D → i0 * D + i1 < len) :
    R * D ≤ len := by
  rcases Nat.eq_zero_or_pos R with rfl | hR
  · simp
  rcases Nat.eq_zero_or_pos D with rfl | hD
  · simp
  have := h (R - 1) (D - 1) (by omega) (by omega)
  have e : (R - 1) * D + (D - 1) + 1 = R * D := by
    obtain ⟨R', rfl⟩ : ∃ R', R = R' + 1 := ⟨R - 1, by omega⟩
    obtain ⟨D', rfl⟩ : ∃ D', D = D' + 1 := ⟨D - 1, by omega⟩
    simp only [Nat.add_sub_cancel]; ring
  omega

namespace Inst.ok

theorem O_len {d : Inst} (hd : d.ok) : d.Z * d.H * d.N_CTX * d.HEAD_DIM ≤ d.O.len :=
  len_of_fits2 hd.O_fits

theorem DO_len {d : Inst} (hd : d.ok) : d.Z * d.H * d.N_CTX * d.HEAD_DIM ≤ d.DO.len :=
  len_of_fits2 hd.DO_fits

theorem Delta_len {d : Inst} (hd : d.ok) : d.Z * d.H * d.N_CTX ≤ d.Delta.len := by
  rcases Nat.eq_zero_or_pos (d.Z * d.H * d.N_CTX) with h | h
  · omega
  · have := hd.Delta_fits (d.Z * d.H * d.N_CTX - 1) (by omega)
    simp only [DeltaIdx] at this; omega

theorem Delta_O {d : Inst} (hd : d.ok) :
    Disjoint (d.Delta.elems (outSet d)) (d.O.elems (inSet d)) :=
  hd.Delta_O_disj.mono (d.Delta.elems_mono (outSet_sub d)) (d.O.elems_mono (inSet_sub_O d))

theorem Delta_DO {d : Inst} (hd : d.ok) :
    Disjoint (d.Delta.elems (outSet d)) (d.DO.elems (inSet d)) :=
  hd.Delta_DO_disj.mono (d.Delta.elems_mono (outSet_sub d)) (d.DO.elems_mono (inSet_sub_DO d))

end Inst.ok

/-! ## What one program establishes about a row -/

/-- What a program leaves in element `r` of `Delta`: some `float32` value `c`; and for any finite values of row `r` of
`O` and `DO` in the initial memory, `c` is finite and within `tolQ` of the exact dot product (the walk's `ℚ` form). -/
def RowQ (d : Inst) (init fin : Mem) (r : Nat) : Prop :=
  ∃ c : F32, fin.read .f32 (d.Delta.ptr ↑r).addr = some c ∧
    ∀ vo vdo : Nat → F16,
      (∀ k, k < d.HEAD_DIM → init.read .f16 (d.O.ptr ↑(r * d.HEAD_DIM + k)).addr = some (vo k) ∧
        (vo k).isFinite = true) →
      (∀ k, k < d.HEAD_DIM → init.read .f16 (d.DO.ptr ↑(r * d.HEAD_DIM + k)).addr = some (vdo k) ∧
        (vdo k).isFinite = true) →
      c.isFinite = true ∧
        |c.toRat - dotQ vo vdo d.HEAD_DIM| ≤ tolQ (dotAbsQ vo vdo d.HEAD_DIM)

end Claims.AttnBwdPre
