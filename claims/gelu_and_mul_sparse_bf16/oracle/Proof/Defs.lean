import Claim
import TVA.Proof

/-!
# Shared definitions of the proof

The rounding constants as reals, the logistic function and the GELU's argument (`Proof.Gelu` proves
`geluF x = x · sig (Xof x)`), and `RowP`: one row's exact data, on which `Proof.Row` bounds the
kernel's mean, standard deviation and cutoff.
-/

namespace Claims.GeluAndMulSparse

open TVA

/-- `u` of `float32`, `2^-24`. -/
noncomputable def u32 : ℝ := 2 ^ (-24 : ℤ)
/-- `η` of `float32`, `2^-150`. -/
noncomputable def eta32 : ℝ := 2 ^ (-150 : ℤ)
/-- `u` of `bfloat16`, `2^-8`. -/
noncomputable def ub : ℝ := 2 ^ (-8 : ℤ)
/-- `η` of `bfloat16`, `2^-134`. -/
noncomputable def etab : ℝ := 2 ^ (-134 : ℤ)

/-- The logistic function `1 / (1 + e^(-z))`. -/
noncomputable def sig (z : ℝ) : ℝ := 1 / (1 + Real.exp (-z))

/-- The source's `0.7978845608028654`, as a real. -/
noncomputable def kR : ℝ := 0.7978845608028654
/-- The source's `0.044715`, as a real. -/
noncomputable def aR : ℝ := 0.044715

/-- The logistic's argument in `geluF x = x · sig (Xof x)`: `2·k·(x + a·x³)`. -/
noncomputable def Xof (x : ℝ) : ℝ := 2 * kR * (x + aR * x ^ 3)

/-- The tanh-approximate GELU with the source's constants (the numerics' own copy of the real
function the spec's `geluRef` states; `geluRef_eq` shows they agree). -/
noncomputable def geluF (x : ℝ) : ℝ :=
  x / 2 * (1 + Real.tanh (0.7978845608028654 * (x + 0.044715 * x ^ 3)))

/-- One row's exact data: `d` gate values `g j`, the block `2^L` (`L ≤ 15`), the multiplier `m`. -/
structure RowP where
  d : ℕ
  L : ℕ
  g : ℕ → ℝ
  m : ℝ
  d_pos : 1 ≤ d
  d_le : d ≤ 2 ^ L
  b_lt : 2 ^ L < 2 * d
  L_le : L ≤ 15
  g_le : ∀ j, j < d → |g j| ≤ 2 ^ 32
  m_le : |m| ≤ 64

namespace RowP

variable (r : RowP)

/-- The exact mean. -/
noncomputable def mu : ℝ := (∑ j ∈ Finset.range r.d, r.g j) / r.d
/-- The exact mean magnitude. -/
noncomputable def aMean : ℝ := (∑ j ∈ Finset.range r.d, |r.g j|) / r.d
/-- The exact (biased) standard deviation. -/
noncomputable def sd : ℝ := Real.sqrt ((∑ j ∈ Finset.range r.d, (r.g j - r.mu) ^ 2) / r.d)
/-- The exact cutoff. -/
noncomputable def cRef : ℝ := r.mu + r.m * r.sd
/-- The claim's tolerance of the cutoff. -/
noncomputable def cutTol : ℝ :=
  2 ^ (-6 : ℤ) * (|r.mu| + |r.m| * r.sd) + 2 ^ (-17 : ℤ) * (1 + |r.m|) * r.aMean + 2 ^ (-130 : ℤ)
/-- The block's lanes: `g j` below `d`, `0` beyond. -/
noncomputable def gl (j : ℕ) : ℝ := if j < r.d then r.g j else 0
/-- The row is not nearly constant (the claim's `RowOk`). -/
def Ok : Prop := 2 ^ (-18 : ℤ) * r.aMean + 2 ^ (-62 : ℤ) ≤ r.sd

/-- The bound on the kernel's `float32` mean. -/
noncomputable def meanErr : ℝ := ((r.L : ℝ) + 5) * u32 * r.aMean + 2 ^ (-134 : ℤ)
/-- The bound on the kernel's `float32` standard deviation. -/
noncomputable def stdErr : ℝ := ((r.L : ℝ) + 12) * u32 * r.aMean + 40 * u32 * r.sd

end RowP

/-! ## The values `Pre` gives, and the claim's quantities on them -/

/-- The values `Pre` gives for `x`: what the initial memory reads, and what the `assume`s say. -/
theorem pre_vals {d : Inst} {init : Mem} (hpre : Pre d init) :
    ∃ x : Nat → Nat → BF16,
      (∀ i0 i1, i0 < d.T → i1 < (2 * d.d) →
        init.read .bf16 (d.x.ptr (xIdx d i0 i1)).addr = some (x i0 i1)) ∧ Assumes d x := by
  obtain ⟨-, -, x, h1, h2⟩ := hpre
  exact ⟨x, h1, h2⟩

/-- One choice of those values. -/
noncomputable def xf {d : Inst} {init : Mem} (hpre : Pre d init) : Nat → Nat → BF16 :=
  Classical.choose (pre_vals hpre)

theorem xf_read {d : Inst} {init : Mem} (hpre : Pre d init) {t k : Nat} (ht : t < d.T)
    (hk : k < 2 * d.d) : init.read .bf16 (d.x.ptr (xIdx d t k)).addr = some (xf hpre t k) :=
  (Classical.choose_spec (pre_vals hpre)).1 t k ht hk

theorem assumes {d : Inst} {init : Mem} (hpre : Pre d init) : Assumes d (xf hpre) :=
  (Classical.choose_spec (pre_vals hpre)).2

/-- An element of `x` a covered launch reads is finite and at most `2^32` in magnitude. -/
theorem xf_le {d : Inst} {init : Mem} (hpre : Pre d init) {t k : Nat} (ht : t < d.T)
    (hk : k < 2 * d.d) : (xf hpre t k).isFinite = true ∧ |(xf hpre t k).toReal| ≤ 2 ^ 32 := by
  obtain ⟨h1, -, h3⟩ := (assumes hpre).x_ok t ht k hk
  exact ⟨h1, by exact_mod_cast h3⟩

theorem ok_gv {d : Inst} {x : Nat → Nat → BF16} (h : Assumes d x) {t : Nat} (ht : t < d.T) {j : Nat}
    (hj : j < d.d) : gv_ok d x t j := (h.x_ok t ht j (by omega)).1
theorem ok_uv {d : Inst} {x : Nat → Nat → BF16} (h : Assumes d x) {t : Nat} (ht : t < d.T) {j : Nat}
    (hj : j < d.d) : uv_ok d x t j := (h.x_ok t ht (d.d + j) (by omega)).1
theorem ok_meanRef {d : Inst} {x : Nat → Nat → BF16} (h : Assumes d x) {t : Nat} (ht : t < d.T) :
    meanRef_ok d x t := fun j hj => ok_gv h ht hj
theorem ok_absMean {d : Inst} {x : Nat → Nat → BF16} (h : Assumes d x) {t : Nat} (ht : t < d.T) :
    absMean_ok d x t := fun j hj => ok_gv h ht hj
theorem ok_stdRef {d : Inst} {x : Nat → Nat → BF16} (h : Assumes d x) {t : Nat} (ht : t < d.T) :
    stdRef_ok d x t := fun j hj => ⟨ok_gv h ht hj, ok_meanRef h ht⟩
theorem ok_cutRef {d : Inst} {x : Nat → Nat → BF16} (h : Assumes d x) (hm : d.m.isFinite = true)
    {t : Nat} (ht : t < d.T) : cutRef_ok d x t := ⟨ok_meanRef h ht, hm, ok_stdRef h ht⟩
theorem ok_cutTol {d : Inst} {x : Nat → Nat → BF16} (h : Assumes d x) (hm : d.m.isFinite = true)
    {t : Nat} (ht : t < d.T) : cutTol_ok d x t :=
  ⟨ok_meanRef h ht, hm, ok_stdRef h ht, ok_absMean h ht⟩
theorem ok_sRef {d : Inst} {x : Nat → Nat → BF16} (h : Assumes d x) (hm : d.m.isFinite = true)
    {t : Nat} (ht : t < d.T) {j : Nat} (hj : j < d.d) : sRef_ok d x t j :=
  ⟨ok_gv h ht hj, ok_cutRef h hm ht⟩
theorem ok_yRef {d : Inst} {x : Nat → Nat → BF16} (h : Assumes d x) (hm : d.m.isFinite = true)
    {t : Nat} (ht : t < d.T) {j : Nat} (hj : j < d.d) : yRef_ok d x t j :=
  ⟨ok_sRef h hm ht hj, ok_uv h ht hj⟩
theorem ok_yTol {d : Inst} {x : Nat → Nat → BF16} (h : Assumes d x) (hm : d.m.isFinite = true)
    {t : Nat} (ht : t < d.T) {j : Nat} (hj : j < d.d) : yTol_ok d x t j :=
  ⟨ok_yRef h hm ht hj, ok_uv h ht hj, ok_cutTol h hm ht⟩

/-- The spec's `geluRef` is the numerics' `geluF`. -/
theorem geluRef_eq' (d : Inst) (v : ℝ) : geluRef d v = geluF v := by
  unfold geluRef geluF
  norm_num

end Claims.GeluAndMulSparse
