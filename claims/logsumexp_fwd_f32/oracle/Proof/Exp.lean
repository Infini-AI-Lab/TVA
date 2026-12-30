import Proof.Lane

/-!
# The platform's `exp` of a lane, and the block's max

* `exp_valid`: for a finite `s ≤ 1/2`, `tl.exp(s)` is finite and within
  `(4u + 2u·|s|)·e^s + 2^-140` of `e^s` (`Device.ExpF32` at `X = |s|`);
* `exp_masked`: for `s = −∞` or a finite `s ≤ −2^126`, `tl.exp(s)` is finite and at most `2^-100`
  in magnitude (`Softmax.exp_masked_lane`);
* `max_facts`: the max of a block whose first `n` lanes are finite and whose others are `−∞` is a
  finite lane among the first `n`, at least every one of them.
-/

namespace Claims.LogsumexpFwd

open TVA

/-- The `exp` fact at `X = |s|`, unpacked. -/
lemma exp_acc {P : Platform} (hexp : Device.ExpF32 P) {s e : F32} (hs : s.isFinite = true)
    (hroom : (1 + (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * |s.toReal|)) * Real.exp s.toReal
      + 2 ^ (-140 : ℤ) ≤ ((Format.binary32.maxVal : ℚ) : ℝ))
    (he : P.math .exp .binary32 s e) :
    e.isFinite = true ∧ |e.toReal - Real.exp s.toReal| ≤
      (4 * uR + 2 * uR * |s.toReal|) * Real.exp s.toReal + 2 ^ (-140 : ℤ) := by
  obtain ⟨h1, h2⟩ := Device.ExpF32.apply hexp he hs le_rfl hroom
  have e1 : (2 : ℝ) ^ (-22 : ℤ) = 4 * uR := by unfold uR; norm_num
  have e2 : (2 : ℝ) ^ (-23 : ℤ) = 2 * uR := by unfold uR; norm_num
  rw [e1, e2] at h2
  exact ⟨h1, h2⟩

/-- **`tl.exp` of a valid lane.** -/
lemma exp_valid {P : Platform} (hexp : Device.ExpF32 P) {s e : F32} (hs : s.isFinite = true)
    (hs2 : s.toReal ≤ 1 / 2) (he : P.math .exp .binary32 s e) :
    e.isFinite = true ∧ |e.toReal - Real.exp s.toReal| ≤
      (4 * uR + 2 * uR * |s.toReal|) * Real.exp s.toReal + 2 ^ (-140 : ℤ) := by
  refine exp_acc hexp hs ?_ he
  have hmv := b32_maxVal_ge
  have hX := abs_mul_exp_le hs2
  have hE : Real.exp s.toReal ≤ 2 := le_trans (Real.exp_le_exp.mpr hs2) exp_half_le
  have hE0 := (Real.exp_pos s.toReal).le
  have e1 : (1 + (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * |s.toReal|)) * Real.exp s.toReal
      = (1 + 2 ^ (-22 : ℤ)) * Real.exp s.toReal + 2 ^ (-23 : ℤ) * (|s.toReal| * Real.exp s.toReal) := by
    ring
  rw [e1]
  have h3 : (2 : ℝ) ^ (-23 : ℤ) * (|s.toReal| * Real.exp s.toReal) ≤
      2 ^ (-23 : ℤ) * (16 * Real.exp s.toReal + 2 ^ (-23 : ℤ)) :=
    mul_le_mul_of_nonneg_left hX (by positivity)
  have h4 : (1 + (2 : ℝ) ^ (-22 : ℤ)) * Real.exp s.toReal ≤ (1 + 2 ^ (-22 : ℤ)) * 2 :=
    mul_le_mul_of_nonneg_left hE (by positivity)
  have h5 : (2 : ℝ) ^ (-23 : ℤ) * (16 * Real.exp s.toReal + 2 ^ (-23 : ℤ)) ≤
      2 ^ (-23 : ℤ) * (16 * 2 + 2 ^ (-23 : ℤ)) :=
    mul_le_mul_of_nonneg_left (by linarith) (by positivity)
  have h6 : (1 + (2 : ℝ) ^ (-22 : ℤ)) * 2 + 2 ^ (-23 : ℤ) * (16 * 2 + 2 ^ (-23 : ℤ)) +
      2 ^ (-140 : ℤ) ≤ 2 ^ 127 := by norm_num
  linarith

/-- **`tl.exp` of a masked lane**: `−∞`, or a finite value at most `−2^126`. -/
lemma exp_masked {P : Platform} (hexp : Device.ExpF32 P) (hninf : Device.ExpF32NegInf P)
    {s e : F32} (hs : s = FloatV.negInf ∨ (s.isFinite = true ∧ s.toReal ≤ -2 ^ 126))
    (he : P.math .exp .binary32 s e) :
    e.isFinite = true ∧ |e.toReal| ≤ 2 ^ (-100 : ℤ) := by
  obtain ⟨h1, h2⟩ := Softmax.exp_masked_lane hexp hninf hs he
  exact ⟨h1, le_trans h2 (by norm_num)⟩

/-! ## The block's max -/

/-- **The block's max.** If the first `n` lanes (`n ≥ 1`) of `v` are finite and the others are
`−∞`, a max along a covering tree is one of the first `n` lanes, finite, and at least each of
them. -/
lemma max_facts {n B : Nat} (hn : 0 < n) (hnB : n ≤ B) {v : Tensor [B] F32} {mv : F32}
    (hfin : ∀ (i : Nat) (hi : i < B), i < n → (v.get1 ⟨i, hi⟩).isFinite = true)
    (hneg : ∀ (i : Nat) (hi : i < B), ¬ i < n → v.get1 ⟨i, hi⟩ = FloatV.negInf)
    (hmv : ∃ t : Tree, t.Covers B ∧
      t.Eval (FloatV.MaxRel true) (fun j => if h : j < B then v.get1 ⟨j, h⟩ else default) mv) :
    ∃ (i0 : Nat) (hi0 : i0 < B), i0 < n ∧ mv = v.get1 ⟨i0, hi0⟩ ∧ mv.isFinite = true ∧
      ∀ (i : Nat) (hi : i < B), i < n → (v.get1 ⟨i, hi⟩).toRat ≤ mv.toRat := by
  obtain ⟨t, hcov, hev⟩ := hmv
  have hX : ∀ i (hi : i < B), (if h : i < B then v.get1 ⟨i, h⟩ else default) = v.get1 ⟨i, hi⟩ :=
    fun i hi => dite_eq_left hi
  obtain ⟨i0, hi0, hm, hmf, hle⟩ := Tree.eval_maxRel_masked Format.binary32_regular rfl hn hnB hcov hev
    (fun i hi => by rw [hX i (lt_of_lt_of_le hi hnB)]; exact hfin i _ hi)
    (fun i hni hiB => by rw [hX i hiB]; exact hneg i hiB (not_lt.mpr hni))
  have hi0B := lt_of_lt_of_le hi0 hnB
  refine ⟨i0, hi0B, hi0, by rw [hm, hX i0 hi0B], hmf, fun i hi hin => ?_⟩
  have := hle i hin
  rwa [hX i hi] at this

end Claims.LogsumexpFwd
