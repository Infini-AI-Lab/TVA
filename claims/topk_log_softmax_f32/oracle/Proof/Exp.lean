import Claim
import TVA.Proof

/-!
# Constants and exponential estimates

The unit roundoff `uR = 2^-24` and the small powers of two the row bound uses, and elementary
bounds on `Real.exp` (differences, small arguments, large negative arguments).
-/
namespace Claims.TopkLogSoftmax

open TVA

/-! ## The proof's names for the generated claim


names the walk uses, the facts `Inst.ok` and `Pre` give in the form the walk needs, and a row's
predicates (`RowOk`, `expIn`, `logSoftmax`, tolerances) that the numerics are stated with, with the
lemmas that identify them with the generated `rowok`, `lsm` and the bounds of `Ensures`. -/

/-- Logit `k` of row `r` is element `logitsIdx d r k` of the storage. -/
abbrev inIdx (d : Inst) (r k : Nat) : Nat := logitsIdx d r k
/-- Token id `j` of row `r` is element `idsIdx d r j` of the storage. -/
abbrev idIdx (d : Inst) (r j : Nat) : Nat := idsIdx d r j
/-- The logits the launch reads. -/
abbrev inSet (d : Inst) : Set Nat := logitsElems d
/-- The token ids the launch reads. -/
abbrev idSet (d : Inst) : Set Nat := idsElems d
/-- The output elements the launch writes. -/
abbrev outSet (d : Inst) : Set Nat := outElems d

/-- `logits` holds every row's `vocab_size` logits (from `logits_fits`). -/
theorem Inst.ok.logits_len {d : Inst} (hd : d.ok) :
    ∀ r, r < d.batch → r * d.logits_stride + d.vocab ≤ d.logits.len := by
  intro r hr
  have hv := hd.vocab_pos
  have := hd.logits_fits r (d.vocab - 1) hr (by omega)
  simp only [logitsIdx] at this
  omega

/-- `ids` holds every id the launch reads (`ids_fits`). -/
theorem Inst.ok.ids_len {d : Inst} (hd : d.ok) :
    ∀ r j, r < d.batch → j < d.topk → idIdx d r j < d.ids.len := hd.ids_fits

/-- `out` holds `batch` rows of `topk` (from `out_fits`). -/
theorem Inst.ok.out_len {d : Inst} (hd : d.ok) : d.batch * d.topk ≤ d.out.len := by
  rcases Nat.eq_zero_or_pos d.batch with h | h
  · simp [h]
  rcases Nat.eq_zero_or_pos d.topk with h' | h'
  · simp [h']
  have := hd.out_fits (d.batch - 1) (d.topk - 1) (by omega) (by omega)
  simp only [outIdx] at this
  have h2 : (d.batch - 1 + 1) * d.topk = (d.batch - 1) * d.topk + d.topk := Nat.succ_mul _ _
  have h3 : d.batch - 1 + 1 = d.batch := by omega
  rw [h3] at h2
  omega

/-- `TOPK_BLOCK_SIZE = 2^e` with `e ≤ 10`. -/
theorem tb_old {d : Inst} (hd : d.ok) : ∃ e, e ≤ 10 ∧ d.TOPK_BLOCK_SIZE = 2 ^ e := by
  obtain ⟨⟨e, he⟩, hle⟩ := hd.tb
  refine ⟨e, ?_, he⟩
  by_contra h
  have : 2 ^ 11 ≤ 2 ^ e := Nat.pow_le_pow_right (by norm_num) (by omega)
  omega

/-- Every token id the launch reads is a column of the row (from `Assumes`). -/
theorem pre_ids {d : Inst} {init : Mem} (hpre : Pre d init) :
    ∀ r j, r < d.batch → j < d.topk → ∀ v : I64,
      init.read .i64 (d.ids.ptr (idIdx d r j)).addr = some v → 0 ≤ v.toInt ∧ v.toInt < d.vocab := by
  obtain ⟨-, -, -, ids, hr, ha⟩ := hpre
  intro r j hr' hj v hv
  have h2 : init.read .i64 (d.ids.ptr (idIdx d r j)).addr = some (ids r j) := hr r j hr' hj
  rw [h2] at hv
  have := Option.some.inj hv
  subst this
  exact ha.ids_range r hr' j hj

/-- A stand-in instance of vocabulary `V`: the generated row predicates (`rowok`, `lsum`) read only
`d.vocab`, so the numerics, which are about one row of values, use them through it. -/
def rowInst (V : Nat) : Inst where
  batch := 0
  vocab := V
  topk := 0
  logits_stride := 0
  ids_stride := 0
  TOPK_BLOCK_SIZE := 1
  logits := ⟨0, 0⟩
  ids := ⟨0, 0⟩
  out := ⟨0, 0⟩

/-- The generated `rowok` of the row `xs 0, …, xs (n-1)`. -/
abbrev RowOk (xs : Nat → F32) (n : Nat) : Prop := rowok (rowInst n) (fun _ => xs) 0

/-- `e^a` of a logit `a`, with `e^(-∞) = 0` (the summand of the generated `lsum`). -/
noncomputable def expIn (a : F32) : ℝ := if a = FloatV.negInf then 0 else Real.exp a.toReal

/-- The generated `lsum` of the row `xs 0, …, xs (n-1)`. -/
noncomputable abbrev ZS (xs : Nat → F32) (n : Nat) : ℝ := lsum (rowInst n) (fun _ => xs) 0

theorem ZS_eq (xs : Nat → F32) (n : Nat) : ZS xs n = ∑ k ∈ Finset.range n, expIn (xs k) := rfl

/-- Every value of a `RowOk` row is finite or `-∞`. -/
theorem RowOk.fin_or {xs : Nat → F32} {n : Nat} (h : RowOk xs n) :
    ∀ k, k < n → (xs k).isFinite = true ∨ xs k = FloatV.negInf := h.1.1

/-- A `RowOk` row has a finite value. -/
theorem RowOk.exists_fin {xs : Nat → F32} {n : Nat} (h : RowOk xs n) :
    ∃ k, k < n ∧ (xs k).isFinite = true := h.1.2

/-- Finite values of a `RowOk` row are within `2^127` of each other. -/
theorem RowOk.close {xs : Nat → F32} {n : Nat} (h : RowOk xs n) :
    ∀ k k', k < n → k' < n → (xs k).isFinite = true → (xs k').isFinite = true →
      |(xs k).toReal - (xs k').toReal| ≤ 2 ^ 127 := by
  intro k k' hk hk' f1 f2
  have := (h.2 k hk k' hk' ⟨f1, f2⟩).2.2
  have h127 : ((2 ^ 127 : ℕ) : ℝ) = 2 ^ 127 := by norm_num
  rwa [h127] at this

/-- The generated `lsm` is the log-softmax expression the numerics state. -/
theorem lsm_eq (d : Inst) (L : Nat → Nat → F32) (ids : Nat → Nat → I64) (r j : Nat) :
    lsm d L ids r j = (L r (ids r j).toInt.toNat).toReal - Real.log (ZS (L r) d.vocab) := rfl

/-- `float("-inf")`, the `float32` constant Triton builds for the Python double `-∞`. -/
def negInfC : F32 := FloatV.litF32 (FloatV.ofPat 0xFFF0000000000000)

/-- `0.0`, the `float32` constant of the Python double `+0`. -/
def zeroC : F32 := FloatV.litF32 (FloatV.ofPat 0)

/-! ## Numeric constants, in `ℝ` -/

/-- The unit roundoff of `float32`, `2^-24`. -/
noncomputable def uR : ℝ := 2 ^ (-24 : ℤ)
/-- The smallest subnormal of `float32`, `2^-150` (half of it is the absolute rounding error). -/
noncomputable def etaR : ℝ := 2 ^ (-150 : ℤ)

/-- A numeric fact about the constant. -/
lemma uR_pos : 0 < uR := by unfold uR; norm_num
/-- A numeric fact about the constant. -/
lemma etaR_pos : 0 < etaR := by unfold etaR; norm_num
/-- A numeric fact about the constant. -/
lemma uR_le : uR ≤ 1 / 4 := by unfold uR; norm_num
/-- A numeric fact about the constant. -/
lemma etaR_le_uR : etaR ≤ uR := by unfold uR etaR; norm_num
/-- A numeric fact about powers of two. -/
lemma e22 : (2 : ℝ) ^ (-22 : ℤ) = 4 * uR := by unfold uR; norm_num
/-- A numeric fact about powers of two. -/
lemma e23 : (2 : ℝ) ^ (-23 : ℤ) = 2 * uR := by unfold uR; norm_num
/-- A numeric fact about powers of two. -/
lemma e21 : (2 : ℝ) ^ (-21 : ℤ) = 8 * uR := by unfold uR; norm_num
/-- A numeric fact about powers of two. -/
lemma e20 : (2 : ℝ) ^ (-20 : ℤ) = 16 * uR := by unfold uR; norm_num
/-- A numeric fact about powers of two. -/
lemma e17 : (2 : ℝ) ^ (-17 : ℤ) = 128 * uR := by unfold uR; norm_num
/-- A numeric fact about powers of two. -/
lemma e18 : (2 : ℝ) ^ (-18 : ℤ) = 64 * uR := by unfold uR; norm_num
/-- A numeric fact about powers of two. -/
lemma e24 : (2 : ℝ) ^ (-24 : ℤ) = uR := rfl
/-- A numeric fact about powers of two. -/
lemma e33_le : (2 : ℝ) ^ (-33 : ℤ) ≤ uR := by unfold uR; norm_num
/-- A numeric fact about powers of two. -/
lemma e139_le : (2 : ℝ) ^ (-139 : ℤ) ≤ (2 : ℝ) ^ (-133 : ℤ) := by norm_num
/-- A numeric fact about powers of two. -/
lemma e140_le : (2 : ℝ) ^ (-140 : ℤ) ≤ (2 : ℝ) ^ (-133 : ℤ) := by norm_num
/-- A numeric fact about powers of two. -/
lemma e148_le : (2 : ℝ) ^ (-148 : ℤ) ≤ (2 : ℝ) ^ (-133 : ℤ) := by norm_num
/-- A numeric fact about powers of two. -/
lemma e150_le_133 : (2 : ℝ) ^ (-150 : ℤ) ≤ (2 : ℝ) ^ (-133 : ℤ) := by norm_num
/-- A numeric fact about powers of two. -/
lemma e140_pos : (0:ℝ) < (2 : ℝ) ^ (-140 : ℤ) := by norm_num
/-- A numeric fact about powers of two. -/
lemma e133_pos : (0:ℝ) < (2 : ℝ) ^ (-133 : ℤ) := by norm_num

/-! ## Elementary exponential facts -/

/-- `e^t − e^s ≤ (t − s)·e^t` for `s ≤ t`. -/
lemma exp_sub_le {s t : ℝ} (h : s ≤ t) :
    Real.exp t - Real.exp s ≤ (t - s) * Real.exp t := by
  have h6 : Real.exp (s - t) = Real.exp (-(t - s)) := by ring_nf
  have h7 : Real.exp s = Real.exp t * Real.exp (s - t) := by
    rw [← Real.exp_add]; ring_nf
  have h8 : (0:ℝ) < Real.exp t := Real.exp_pos t
  have h5 : 1 - (t - s) ≤ Real.exp (-(t - s)) := Real.one_sub_le_exp_neg (t - s)
  have hx : (0:ℝ) ≤ t - s := by linarith
  calc Real.exp t - Real.exp s = Real.exp t * (1 - Real.exp (s - t)) := by rw [h7]; ring
    _ ≤ Real.exp t * (t - s) := by
        apply mul_le_mul_of_nonneg_left _ h8.le
        rw [h6]; linarith
    _ = (t - s) * Real.exp t := by ring

/-- `|e^s − e^t| ≤ (t − s)·e^t` for `s ≤ t`. -/
lemma abs_exp_sub_le {s t : ℝ} (h : s ≤ t) :
    |Real.exp s - Real.exp t| ≤ (t - s) * Real.exp t := by
  have h1 : Real.exp s ≤ Real.exp t := Real.exp_le_exp.mpr h
  have h2 : (0:ℝ) ≤ (t - s) * Real.exp t := by
    have := Real.exp_pos t; nlinarith
  rw [abs_of_nonpos (by linarith), neg_sub]
  exact exp_sub_le h

/-- `|e^s − e^t| ≤ (s − t)·e^s` for `t ≤ s`. -/
lemma abs_exp_sub_le' {s t : ℝ} (h : t ≤ s) :
    |Real.exp s - Real.exp t| ≤ (s - t) * Real.exp s := by
  rw [abs_sub_comm]
  exact abs_exp_sub_le h

/-- For `0 ≤ x ≤ 1/2`, `e^x ≤ 1 + 2x`. -/
lemma exp_le_one_add_two_mul {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1/2) :
    Real.exp x ≤ 1 + 2 * x := by
  have h2 : 1 - x ≤ Real.exp (-x) := Real.one_sub_le_exp_neg x
  have h3 : 0 < 1 - x := by linarith
  have h4 : Real.exp x = (Real.exp (-x))⁻¹ := by
    rw [← Real.exp_neg]; ring_nf
  rw [h4]
  have h5 : (Real.exp (-x))⁻¹ ≤ (1 - x)⁻¹ := by
    rw [inv_le_inv₀ (Real.exp_pos (-x)) h3]
    linarith
  have h6 : (1 - x)⁻¹ ≤ 1 + 2 * x := by
    rw [inv_le_iff_one_le_mul₀ h3]
    nlinarith
  linarith

/-- For `32 ≤ z`, `(3z+7)·e^{-z} ≤ 103·e^{-32}`. -/
lemma three_mul_exp_le {z : ℝ} (hz : 32 ≤ z) :
    (3 * z + 7) * Real.exp (-z) ≤ 103 * Real.exp (-32) := by
  have h1 : 1 + 3 * (z - 32) / 103 ≤ Real.exp (3 * (z - 32) / 103) := by
    have := Real.add_one_le_exp (3 * (z - 32) / 103); linarith
  have h2 : Real.exp (3 * (z - 32) / 103) ≤ Real.exp (z - 32) := by
    apply Real.exp_le_exp.mpr; nlinarith
  have key : 103 + 3 * (z - 32) ≤ 103 * Real.exp (z - 32) := by nlinarith
  have h3 : 3 * z + 7 ≤ 103 * Real.exp (z - 32) := by linarith
  have h5 : Real.exp (-z) = Real.exp (-32) * (Real.exp (z - 32))⁻¹ := by
    rw [show (-z : ℝ) = -32 + (-(z-32)) by ring, Real.exp_add,
      show Real.exp (-(z-32)) = (Real.exp (z - 32))⁻¹ by
        rw [show (-(z-32) : ℝ) = -(z-32) by ring, Real.exp_neg]]
  have hexp30 : (0:ℝ) < Real.exp (-32) := Real.exp_pos _
  have hexpz : (0:ℝ) < Real.exp (z - 32) := Real.exp_pos _
  have hmul : (3*z+7) * Real.exp (-z) = Real.exp (-32) * ((3*z+7) / Real.exp (z-32)) := by
    rw [h5]; field_simp
  rw [hmul]
  have hdiv : (3*z+7) / Real.exp (z-32) ≤ 103 := by
    rw [div_le_iff₀ hexpz]; linarith
  calc Real.exp (-32) * ((3*z+7) / Real.exp (z-32)) ≤ Real.exp (-32) * 103 :=
        mul_le_mul_of_nonneg_left hdiv hexp30.le
    _ = 103 * Real.exp (-32) := by ring

/-- For `x ≥ 133`, `e^{-x} ≤ 2^-133`. -/
lemma exp_neg_le_small {x : ℝ} (hx : 133 ≤ x) : Real.exp (-x) ≤ (2:ℝ)^(-133:ℤ) := by
  have h1 : Real.exp (133:ℝ) ≤ Real.exp x := Real.exp_le_exp.mpr hx
  have h2 : Real.exp (133:ℝ) = (Real.exp 1) ^ 133 := by
    rw [← Real.exp_nat_mul]; norm_num
  have h3 : (2:ℝ) ≤ Real.exp 1 := le_of_lt Real.exp_one_gt_two
  have h4 : (2:ℝ)^133 ≤ (Real.exp 1)^133 := pow_le_pow_left₀ (by norm_num) h3 133
  have h5 : (2:ℝ)^133 ≤ Real.exp x := by rw [h2] at h1; linarith
  have h6 : Real.exp (-x) = (Real.exp x)⁻¹ := by rw [← Real.exp_neg]
  have h9 : (2:ℝ)^(-133:ℤ) = ((2:ℝ)^133)⁻¹ := by norm_num
  rw [h6, h9]
  exact (inv_le_inv₀ (Real.exp_pos x) (by positivity)).mpr h5

end Claims.TopkLogSoftmax
