import Claim
import TVA.Proof

/-!
# `masked_topk_sum_bf16`: the numbers

The kernel's accumulator, lane by lane, is a left fold in `float32` over the slots, adding the
widened input of each valid slot and skipping the others (`fold`). This file proves:

* `add_nanEq`, `cvt_nanEq`: an IEEE addition, and a rounding to `bfloat16`, of operands equal up
  to NaN payload are equal up to NaN payload (a NaN operand gives the canonical NaN), so the
  device's results, each up to NaN payload, stay so through the fold;
* `fold_bound`: with the valid slots' inputs finite and their magnitudes summing to at most
  `2^126`, every partial fold is finite and within `j·c·(A + 2^-126)` of the exact partial sum,
  `c = 2^-24·(1 + 2^-10)` (each addition is one rounding, `FloatV.add_err`: within
  `2^-24·|sum| + 2^-150`);
* `out_bound`: the `bfloat16` rounding of the whole fold (`FloatV.cvt_err`: within
  `2^-8·|x| + 2^-134`) is finite and within `2^-8·|S| + topk·2^-23·(A + 2^-126) + 2^-133` of the
  exact sum `S`, the claim's `tol`;
* `fold_zero`: with no valid slot the fold is `+0`, which rounds to the `bfloat16` `+0`.
-/

namespace Claims.MaskedTopkSum

open TVA

set_option maxHeartbeats 1000000

/-- An IEEE addition of operands equal up to NaN payload gives results equal up to NaN payload
(a NaN operand gives the canonical NaN). -/
theorem add_nanEq {f : Format} {a a' b b' : FloatV f} (ha : FloatV.NaNEq a a') (hb : FloatV.NaNEq b b') :
    FloatV.NaNEq (FloatV.add a b) (FloatV.add a' b') := by
  rcases ha with rfl | ⟨ha, ha'⟩
  · rcases hb with rfl | ⟨hb, hb'⟩
    · exact Or.inl rfl
    · left
      simp only [FloatV.isNaN] at hb hb'
      simp only [FloatV.add, Format.add, hb, hb', Bool.or_true, ite_true]
  · left
    simp only [FloatV.isNaN] at ha ha'
    simp only [FloatV.add, Format.add, ha, ha', Bool.true_or, ite_true]

/-- The rounding to `bfloat16` of a value equal, up to NaN payload, to `y` is equal, up to NaN
payload, to `y`'s rounding (every NaN rounds to the canonical NaN). -/
theorem cvt_nanEq {x y : F32} (h : FloatV.NaNEq y x) :
    FloatV.NaNEq (FloatV.cvtWith .rn x : BF16) (FloatV.cvt y : BF16) := by
  rcases h with rfl | ⟨hy, hx⟩
  · rw [FloatV.cvtWith_rn]; exact Or.inl rfl
  · left
    simp only [FloatV.isNaN] at hx hy
    simp only [FloatV.cvtWith, FloatV.cvt, Format.cvt, hx, hy, ite_true]

/-- The `float32` fold over the slots `0, …, j - 1` from `+0`: a valid slot (`v k`) adds its
widened input `x k`, a skipped one leaves the sum. -/
def fold (v : Nat → Bool) (x : Nat → BF16) : Nat → F32
  | 0 => FloatV.ofPat 0
  | j + 1 => if v j then FloatV.add (fold v x j) (FloatV.cvt (x j)) else fold v x j

/-- The exact sum of the valid slots among the first `n`. -/
def Sp (v : Nat → Bool) (x : Nat → BF16) (n : Nat) : ℚ :=
  ∑ k ∈ Finset.range n, if v k = true then (x k).toRat else 0

/-- The sum of their magnitudes. -/
def Ap (v : Nat → Bool) (x : Nat → BF16) (n : Nat) : ℚ :=
  ∑ k ∈ Finset.range n, if v k = true then |(x k).toRat| else 0

/-- The rate of one addition, with room: `2^-24·(1 + 2^-10)`. -/
def cst : ℚ := 2 ^ (-24 : ℤ) * (1 + 2 ^ (-10 : ℤ))

/-- `float32`'s smallest normal magnitude, `2^-126`. -/
def mu : ℚ := 2 ^ (-126 : ℤ)

theorem Ap_nonneg (v : Nat → Bool) (x : Nat → BF16) (n : Nat) : 0 ≤ Ap v x n :=
  Finset.sum_nonneg fun k _ => by split_ifs <;> simp

theorem Ap_mono (v : Nat → Bool) (x : Nat → BF16) {n N : Nat} (h : n ≤ N) : Ap v x n ≤ Ap v x N := by
  unfold Ap
  exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono h)
    fun k _ _ => by split_ifs <;> simp

theorem abs_Sp_le (v : Nat → Bool) (x : Nat → BF16) (n : Nat) : |Sp v x n| ≤ Ap v x n := by
  unfold Sp Ap
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k _ => ?_)
  split_ifs <;> simp

theorem cst_nonneg : (0 : ℚ) ≤ cst := by unfold cst; positivity
theorem mu_nonneg : (0 : ℚ) ≤ mu := by unfold mu; positivity

/-- A widened `bfloat16` is the same finite value in `float32`. -/
theorem cvt_bf16_f32 {x : BF16} (hx : x.isFinite = true) :
    (FloatV.cvt x : F32).isFinite = true ∧ (FloatV.cvt x : F32).toRat = x.toRat := by
  have h := FloatV.toRat_cvt_of_wider Format.bfloat16_regular Format.binary32_regular
    Format.wider_bfloat16_binary32 .rn hx
  rwa [FloatV.cvtWith_rn] at h

/-- **Every partial fold** is finite and within `j·c·(A + 2^-126)` of the exact partial sum, when
the valid slots' inputs are finite and their magnitudes sum to at most `2^126` (`N ≤ 10` slots). -/
theorem fold_bound (v : Nat → Bool) (x : Nat → BF16) (N : Nat) (hN : N ≤ 10)
    (hfin : ∀ k, k < N → v k = true → (x k).isFinite = true) (hA : Ap v x N ≤ 2 ^ 126) :
    ∀ j, j ≤ N → (fold v x j).isFinite = true ∧
      |(fold v x j).toRat - Sp v x j| ≤ (j : ℚ) * cst * (Ap v x N + mu) := by
  have hA0 := Ap_nonneg v x N
  have hc0 := cst_nonneg
  have hm0 := mu_nonneg
  have hB0 : 0 ≤ Ap v x N + mu := by linarith
  intro j
  induction j with
  | zero =>
    intro _
    refine ⟨FloatV.isFinite_ofPat_zero Format.binary32_regular, ?_⟩
    show |(FloatV.ofPat 0 : F32).toRat - Sp v x 0| ≤ _
    simp [Sp]
  | succ j ih =>
    intro hj
    obtain ⟨hf, he⟩ := ih (by omega)
    have hjq : (j : ℚ) ≤ 9 := by exact_mod_cast (show j ≤ 9 by omega)
    have hSs : Sp v x (j + 1) = Sp v x j + (if v j = true then (x j).toRat else 0) := by
      unfold Sp; rw [Finset.sum_range_succ]
    have hmono : ((j : ℚ) * cst * (Ap v x N + mu)) ≤ ((j + 1 : Nat) : ℚ) * cst * (Ap v x N + mu) := by
      push_cast
      have : (j : ℚ) * cst ≤ ((j : ℚ) + 1) * cst := by nlinarith
      exact mul_le_mul_of_nonneg_right this hB0
    by_cases hv : v j = true
    · have hxf : (x j).isFinite = true := hfin j (by omega) hv
      obtain ⟨hcf, hct⟩ := cvt_bf16_f32 hxf
      have hfold : fold v x (j + 1) = FloatV.add (fold v x j) (FloatV.cvt (x j)) := by
        simp only [fold, hv, ite_true]
      rw [hfold]
      simp only [hv, ite_true] at hSs
      -- the partial sum through slot `j` is at most `A`
      have hSj1 : |Sp v x j + (x j).toRat| ≤ Ap v x N := by
        rw [← hSs]; exact (abs_Sp_le v x (j + 1)).trans (Ap_mono v x (by omega))
      have hsum : |(fold v x j).toRat + (FloatV.cvt (x j) : F32).toRat| ≤
          Ap v x N + (j : ℚ) * cst * (Ap v x N + mu) := by
        rw [hct]
        have : (fold v x j).toRat + (x j).toRat =
            ((fold v x j).toRat - Sp v x j) + (Sp v x j + (x j).toRat) := by ring
        rw [this]
        exact (abs_add_le _ _).trans (by linarith)
      have hroom : Ap v x N + (j : ℚ) * cst * (Ap v x N + mu) ≤ Format.binary32.maxVal := by
        rw [Format.binary32_maxVal]
        have h1 : (j : ℚ) * cst * (Ap v x N + mu) ≤ 9 * cst * (2 ^ 126 + mu) := by
          have := mul_le_mul_of_nonneg_right hjq hc0
          have h2 : Ap v x N + mu ≤ 2 ^ 126 + mu := by linarith
          calc (j : ℚ) * cst * (Ap v x N + mu) ≤ 9 * cst * (Ap v x N + mu) :=
                mul_le_mul_of_nonneg_right this hB0
            _ ≤ 9 * cst * (2 ^ 126 + mu) := mul_le_mul_of_nonneg_left h2 (by positivity)
        have h3 : (9 : ℚ) * cst * (2 ^ 126 + mu) ≤ 2 ^ 106 := by norm_num [cst, mu]
        have h4 : (2 : ℚ) ^ 126 + 2 ^ 106 ≤ (2 ^ 24 - 1) * 2 ^ 104 := by norm_num
        linarith
      obtain ⟨haf, hae⟩ := FloatV.add_err Format.binary32_regular hf hcf (hsum.trans hroom)
      rw [Format.binary32_u, Format.binary32_eta] at hae
      refine ⟨haf, ?_⟩
      rw [hSs]
      have hsplit : (FloatV.add (fold v x j) (FloatV.cvt (x j))).toRat - (Sp v x j + (x j).toRat) =
          ((FloatV.add (fold v x j) (FloatV.cvt (x j))).toRat -
            ((fold v x j).toRat + (FloatV.cvt (x j) : F32).toRat)) + ((fold v x j).toRat - Sp v x j) := by
        rw [hct]; ring
      rw [hsplit]
      refine (abs_add_le _ _).trans ?_
      have hu : (2 : ℚ) ^ (-24 : ℤ) * (1 + (j : ℚ) * cst) ≤ cst := by
        have : (j : ℚ) * cst ≤ 9 * cst := mul_le_mul_of_nonneg_right hjq hc0
        have h9 : (2 : ℚ) ^ (-24 : ℤ) * (1 + 9 * cst) ≤ cst := by norm_num [cst]
        have hp : (0 : ℚ) ≤ 2 ^ (-24 : ℤ) := by positivity
        nlinarith
      have hfin_err : |(FloatV.add (fold v x j) (FloatV.cvt (x j))).toRat -
          ((fold v x j).toRat + (FloatV.cvt (x j) : F32).toRat)| ≤
          (Ap v x N + (j : ℚ) * cst * (Ap v x N + mu)) * 2 ^ (-24 : ℤ) + 2 ^ (-150 : ℤ) := by
        refine hae.trans ?_
        have hp : (0 : ℚ) ≤ 2 ^ (-24 : ℤ) := by positivity
        have := mul_le_mul_of_nonneg_right hsum hp
        linarith
      have heta : (2 : ℚ) ^ (-150 : ℤ) = 2 ^ (-24 : ℤ) * mu := by
        unfold mu; rw [← zpow_add₀ (by norm_num)]; norm_num
      -- `(A + e)·u + u·μ + e ≤ (j + 1)·c·(A + μ)` with `e ≤ j·c·(A + μ)`
      have hfinal : (Ap v x N + (j : ℚ) * cst * (Ap v x N + mu)) * 2 ^ (-24 : ℤ) + 2 ^ (-150 : ℤ) +
          (j : ℚ) * cst * (Ap v x N + mu) ≤ ((j + 1 : Nat) : ℚ) * cst * (Ap v x N + mu) := by
        rw [heta]
        push_cast
        have hrw : (Ap v x N + (j : ℚ) * cst * (Ap v x N + mu)) * 2 ^ (-24 : ℤ) + 2 ^ (-24 : ℤ) * mu +
            (j : ℚ) * cst * (Ap v x N + mu) =
            2 ^ (-24 : ℤ) * (1 + (j : ℚ) * cst) * (Ap v x N + mu) + (j : ℚ) * cst * (Ap v x N + mu) := by
          ring
        rw [hrw]
        have := mul_le_mul_of_nonneg_right hu hB0
        nlinarith
      linarith
    · have hv' : v j = false := by simpa using hv
      have hfold : fold v x (j + 1) = fold v x j := by simp only [fold, hv', Bool.false_eq_true, ite_false]
      rw [hfold]
      simp only [hv', Bool.false_eq_true, ite_false, add_zero] at hSs
      rw [hSs]
      exact ⟨hf, he.trans hmono⟩

/-- **The output**: an element equal, up to NaN payload, to the `bfloat16` rounding of the whole
fold is finite and within `2^-8·|S| + N·2^-23·(A + 2^-126) + 2^-133` of the exact sum `S`. -/
theorem out_bound (v : Nat → Bool) (x : Nat → BF16) (N : Nat) (hN : N ≤ 10)
    (hfin : ∀ k, k < N → v k = true → (x k).isFinite = true) (hA : Ap v x N ≤ 2 ^ 126)
    {o : BF16} (ho : FloatV.NaNEq o (FloatV.cvt (fold v x N))) :
    o.isFinite = true ∧ |o.toRat - Sp v x N| ≤
      2 ^ (-8 : ℤ) * |Sp v x N| + (N : ℚ) * 2 ^ (-23 : ℤ) * (Ap v x N + mu) + 2 ^ (-133 : ℤ) := by
  obtain ⟨hf, he⟩ := fold_bound v x N hN hfin hA N le_rfl
  have hA0 := Ap_nonneg v x N
  have hc0 := cst_nonneg
  have hm0 := mu_nonneg
  have hB0 : 0 ≤ Ap v x N + mu := by linarith
  have hNq : (N : ℚ) ≤ 10 := by exact_mod_cast hN
  have hN0 : (0 : ℚ) ≤ N := by positivity
  set G := fold v x N
  set S := Sp v x N
  set e := (N : ℚ) * cst * (Ap v x N + mu)
  have he0 : 0 ≤ e := by positivity
  have hS : |S| ≤ Ap v x N := abs_Sp_le v x N
  have hG : |G.toRat| ≤ |S| + e := by
    have : G.toRat = (G.toRat - S) + S := by ring
    rw [this]; exact (abs_add_le _ _).trans (by linarith)
  have hroom : |G.toRat| ≤ Format.bfloat16.maxVal := by
    rw [Format.bfloat16_maxVal]
    have h1 : e ≤ 10 * cst * (2 ^ 126 + mu) := by
      have := mul_le_mul_of_nonneg_right hNq hc0
      have h2 : Ap v x N + mu ≤ 2 ^ 126 + mu := by linarith
      calc e ≤ 10 * cst * (Ap v x N + mu) := mul_le_mul_of_nonneg_right this hB0
        _ ≤ 10 * cst * (2 ^ 126 + mu) := mul_le_mul_of_nonneg_left h2 (by positivity)
    have h3 : (10 : ℚ) * cst * (2 ^ 126 + mu) ≤ 2 ^ 106 := by norm_num [cst, mu]
    have h4 : (2 : ℚ) ^ 126 + 2 ^ 106 ≤ (2 ^ 8 - 1) * 2 ^ 120 := by norm_num
    linarith
  obtain ⟨hcf, hce⟩ := FloatV.cvt_err (g := Format.bfloat16) Format.bfloat16_regular hf hroom
  rw [Format.bfloat16_u, Format.bfloat16_eta] at hce
  have hoe : o = (FloatV.cvt G : BF16) := ho.symm.eq_of_isFinite hcf
  rw [hoe]
  refine ⟨hcf, ?_⟩
  have hsplit : (FloatV.cvt G : BF16).toRat - S = ((FloatV.cvt G : BF16).toRat - G.toRat) + (G.toRat - S) := by
    ring
  rw [hsplit]
  refine (abs_add_le _ _).trans ?_
  have hp : (0 : ℚ) ≤ 2 ^ (-8 : ℤ) := by positivity
  have h1 : |G.toRat| * 2 ^ (-8 : ℤ) ≤ (|S| + e) * 2 ^ (-8 : ℤ) := mul_le_mul_of_nonneg_right hG hp
  have h2 : (1 + 2 ^ (-8 : ℤ)) * e ≤ (N : ℚ) * 2 ^ (-23 : ℤ) * (Ap v x N + mu) := by
    have hc : (1 + (2 : ℚ) ^ (-8 : ℤ)) * cst ≤ 2 ^ (-23 : ℤ) := by norm_num [cst]
    have : (1 + (2 : ℚ) ^ (-8 : ℤ)) * e = (N : ℚ) * ((1 + 2 ^ (-8 : ℤ)) * cst) * (Ap v x N + mu) := by
      simp only [e]; ring
    rw [this]
    have := mul_le_mul_of_nonneg_left hc hN0
    exact mul_le_mul_of_nonneg_right (by linarith) hB0
  have h3 : (2 : ℚ) ^ (-134 : ℤ) ≤ 2 ^ (-133 : ℤ) := by norm_num
  nlinarith

/-- With no valid slot the fold is `+0`. -/
theorem fold_none (v : Nat → Bool) (x : Nat → BF16) :
    ∀ j, (∀ k, k < j → v k = false) → fold v x j = FloatV.ofPat 0 := by
  intro j
  induction j with
  | zero => intro _; rfl
  | succ j ih =>
    intro h
    simp only [fold, h j (by omega), Bool.false_eq_true, ite_false]
    exact ih fun k hk => h k (by omega)

/-- The `float32` `+0` rounds to the `bfloat16` `+0` (`FloatV.ofRat 0`). -/
theorem cvt_zero : (FloatV.cvt (FloatV.ofPat 0 : F32) : BF16) = FloatV.ofRat (0 : ℚ) := by
  decide +kernel

end Claims.MaskedTopkSum
