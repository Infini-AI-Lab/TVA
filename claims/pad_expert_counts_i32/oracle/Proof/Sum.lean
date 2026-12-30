import Claim
import TVA.Proof

/-!
# `pad_expert_counts_i32`: the room of the padded counts

* `pad_le`, `padSum_le`: a padded count is at most `count + BLOCK_E - 1`, so the padded counts add
  up to at most `num_assignments + num_experts · (BLOCK_E - 1)`.
* `padSum_le_rows`: the padded counts add up to at most the host's `all_tokens`
  (`rows num_assignments`): with `k` nonempty experts, `k ≤ min(num_assignments, num_experts)`
  and `BLOCK_E · (padSum / BLOCK_E - k) ≤ num_assignments - k`.
-/

namespace Claims.PadExpertCounts

open TVA

/-! ## The padded counts -/

variable {d : Inst} {cv : Nat → I32}

theorem B_pos (hd : d.ok) : (0 : ℤ) < d.B := by have := hd.b_pos; omega

/-- A padded count is a nonnegative multiple of `BLOCK_E` at least the count and at most
`count + BLOCK_E - 1`. -/
theorem pad_bounds (hd : d.ok) {e : Nat} (h0 : 0 ≤ (cv e).toInt) :
    0 ≤ pad d cv e ∧ (cv e).toInt ≤ pad d cv e ∧ pad d cv e ≤ (cv e).toInt + d.B - 1 := by
  have hB := B_pos hd
  unfold pad
  generalize (cv e).toInt = c at h0 ⊢
  have h1 := Int.ediv_mul_le (c + d.B - 1) (Int.ne_of_gt hB)
  have h2 := Int.lt_ediv_add_one_mul_self (c + d.B - 1) hB
  refine ⟨mul_nonneg (Int.ediv_nonneg (by omega) hB.le) hB.le, ?_, ?_⟩
  · nlinarith
  · linarith

/-- One count is at most `num_assignments`. -/
theorem cnt_le_N (hA : Assumes d cv) {e : Nat} (he : e < d.E) : (cv e).toInt ≤ d.N := by
  have h := Finset.single_le_sum (f := fun e => (cv e).toInt)
    (fun i hi => hA.cnt_nonneg i (Finset.mem_range.mp hi)) (Finset.mem_range.mpr he)
  exact h.trans hA.cnt_sum

/-- The padded counts add up to at most `num_assignments + num_experts · (BLOCK_E - 1)`. -/
theorem padSum_le (hd : d.ok) (hA : Assumes d cv) :
    0 ≤ padSum d cv ∧ padSum d cv ≤ d.N + d.E * (d.B - 1) := by
  constructor
  · exact Finset.sum_nonneg fun e he =>
      (pad_bounds hd (hA.cnt_nonneg e (Finset.mem_range.mp he))).1
  · have h1 : padSum d cv ≤ ∑ e ∈ Finset.range d.E, ((cv e).toInt + (d.B - 1)) :=
      Finset.sum_le_sum fun e he => by
        have := (pad_bounds hd (hA.cnt_nonneg e (Finset.mem_range.mp he))).2.2; linarith
    rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_range, nsmul_eq_mul] at h1
    have := hA.cnt_sum
    linarith

/-- The padded counts add up to less than `2^31`. -/
theorem padSum_lt (hd : d.ok) (hA : Assumes d cv) : padSum d cv < 2 ^ 31 := by
  have h := (padSum_le hd hA).2
  have hr := hd.room
  have he := hd.e_pos
  have : ((d.N + d.E * d.B : Nat) : ℤ) < 2 ^ 31 := by exact_mod_cast hr
  push_cast at this
  nlinarith

/-- **The host's `all_tokens` holds the padded counts**: with counts adding up to at most
`num_assignments`, the padded counts add up to at most `rows num_assignments`. -/
theorem padSum_le_rows (hd : d.ok) (hA : Assumes d cv) : padSum d cv ≤ rows d d.N := by
  have hB := B_pos hd
  -- `t e`: whether expert `e` is nonempty; `q e`: its padded count in blocks
  set t : Nat → ℤ := fun e => if 0 < (cv e).toInt then 1 else 0 with ht
  set q : Nat → ℤ := fun e => ((cv e).toInt + d.B - 1) / d.B with hq
  have hpad : ∀ e, pad d cv e = q e * d.B := fun e => rfl
  have hstep : ∀ e, e < d.E → d.B * q e ≤ (cv e).toInt + (d.B - 1) * t e ∧ t e ≤ (cv e).toInt ∧
      0 ≤ t e ∧ t e ≤ 1 := by
    intro e he
    have h0 := hA.cnt_nonneg e he
    simp only [ht, hq]
    by_cases hc : 0 < (cv e).toInt
    · simp only [hc, ↓reduceIte]
      have := Int.ediv_mul_le ((cv e).toInt + d.B - 1) (Int.ne_of_gt hB)
      refine ⟨by linarith, by omega, by omega, le_rfl⟩
    · simp only [hc, ↓reduceIte]
      have hc0 : (cv e).toInt = 0 := by omega
      rw [hc0]
      have : (0 + (d.B : ℤ) - 1) / d.B = 0 := Int.ediv_eq_zero_of_lt (by omega) (by omega)
      rw [this]
      refine ⟨by simp, le_rfl, le_rfl, by norm_num⟩
  set S := ∑ e ∈ Finset.range d.E, q e with hS
  set k := ∑ e ∈ Finset.range d.E, t e with hk
  set C := ∑ e ∈ Finset.range d.E, (cv e).toInt with hC
  have hpS : padSum d cv = S * d.B := by
    simp only [padSum, hpad, hS, Finset.sum_mul]
  have h1 : d.B * S ≤ C + (d.B - 1) * k := by
    have := Finset.sum_le_sum fun e (he : e ∈ Finset.range d.E) => (hstep e (Finset.mem_range.mp he)).1
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at this
    exact this
  have hkC : k ≤ C := Finset.sum_le_sum fun e he => (hstep e (Finset.mem_range.mp he)).2.1
  have hkE : k ≤ d.E := by
    have := Finset.sum_le_sum fun e (he : e ∈ Finset.range d.E) => (hstep e (Finset.mem_range.mp he)).2.2.2
    simpa using this
  have hk0 : 0 ≤ k := Finset.sum_nonneg fun e he => (hstep e (Finset.mem_range.mp he)).2.2.1
  have hCN : C ≤ d.N := hA.cnt_sum
  rw [hpS]
  unfold rows
  set m := min (d.N : ℤ) (d.E : ℤ) with hm
  have hkm : k ≤ m := le_min (by linarith) hkE
  have hmN : m ≤ d.N := min_le_left _ _
  -- `B · (S - m) ≤ N - m`
  have h2 : d.B * (S - m) ≤ (d.N : ℤ) - m := by
    have : (d.B - 1) * (m - k) ≥ 0 := mul_nonneg (by omega) (by omega)
    nlinarith
  have h3 : S - m ≤ ((d.N : ℤ) - m) / d.B := by
    rw [Int.le_ediv_iff_mul_le hB]; linarith
  nlinarith

end Claims.PadExpertCounts
