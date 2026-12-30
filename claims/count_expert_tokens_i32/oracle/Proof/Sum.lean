import Proof.Defs

/-!
# Summing the per-lane counts

The kernel stores `Tensor.foldAll (· + ·) (0 : I32) acc`, a wrapping `int32` sum of the lanes.
This file proves that its `toInt` is the `Nat` sum of the lanes' counts, and that the lanes'
counts of expert `e` add up to `countOf d init e`.
-/

namespace Claims.CountExpertTokens

open TVA

/-- The lanes' counts of expert `e` over all positions add up to `countOf d init e`. -/
theorem sum_cnt (d : Inst) (init : Mem) (hd : d.ok) (e : Nat) :
    (∑ l ∈ Finset.range d.B, cnt d init e (numTrips d) l) = countOf d init e := by
  have hB := B_pos hd
  have hcard : (∑ l ∈ Finset.range d.B, cnt d init e (numTrips d) l)
      = ((Finset.range d.B).sigma (fun l => (Finset.range (numTrips d)).filter
          (fun x => x * d.B + l < d.numel ∧ routedI d init (x * d.B + l) = (e : Int)))).card := by
    rw [Finset.card_sigma]
    rfl
  rw [hcard]
  refine Finset.card_bij' (fun p _ => p.2 * d.B + p.1)
    (fun q _ => (⟨q % d.B, q / d.B⟩ : Sigma (fun _ : Nat => Nat))) ?_ ?_ ?_ ?_
  · intro p hp
    rw [Finset.mem_sigma] at hp
    obtain ⟨-, hp2⟩ := hp
    rw [Finset.mem_filter] at hp2
    obtain ⟨-, hlt, hr⟩ := hp2
    exact Finset.mem_filter.mpr ⟨Finset.mem_range.mpr hlt, hr⟩
  · intro q hq
    rw [Finset.mem_filter] at hq
    obtain ⟨hqmem, hr⟩ := hq
    rw [Finset.mem_range] at hqmem
    rw [Finset.mem_sigma]
    constructor
    · rw [Finset.mem_range]
      exact Nat.mod_lt _ hB
    · refine Finset.mem_filter.mpr ⟨Finset.mem_range.mpr ?_, ?_⟩
      · apply Nat.div_lt_of_lt_mul
        rw [Nat.mul_comm]
        exact lt_of_lt_of_le hqmem (numel_le_numTrips_mul hd)
      · show q / d.B * d.B + q % d.B < d.numel ∧
          routedI d init (q / d.B * d.B + q % d.B) = (e : Int)
        rw [Nat.div_add_mod' q d.B]
        exact ⟨hqmem, hr⟩
  · intro p hp
    obtain ⟨l, x⟩ := p
    rw [Finset.mem_sigma] at hp
    obtain ⟨hpl, -⟩ := hp
    rw [Finset.mem_range] at hpl
    have hmod : (x * d.B + l) % d.B = l := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hpl]
    have hdiv : (x * d.B + l) / d.B = x := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ hB, Nat.div_eq_of_lt hpl, Nat.zero_add]
    rw [hmod, hdiv]
  · intro q _
    exact Nat.div_add_mod' q d.B

/-- The `int32` sum of the accumulator is the count of expert `e`. -/
theorem foldAll_toInt {d : Inst} {init : Mem} (hd : d.ok) {e : Nat} {acc : Tensor [d.B] I32}
    (hacc : ∀ l : Fin d.B, (acc.get (l, ())).toInt = (cnt d init e (numTrips d) l : Int)) :
    (Tensor.foldAll (· + ·) (0 : I32) acc).toInt = (countOf d init e : Int) := by
  have hsum : ∑ l ∈ Finset.range d.B, (cnt d init e (numTrips d) l : Int) = (countOf d init e : Int) := by
    rw [← Nat.cast_sum, sum_cnt d init hd e]
  have h1 : countOf d init e ≤ d.numel := by
    rw [countOf]
    exact (Finset.card_filter_le _ _).trans (le_of_eq (Finset.card_range d.numel))
  have h2 := numel_lt hd
  rw [Tensor.toInt_foldAll_add (by norm_num) acc (f := fun l => (cnt d init e (numTrips d) l : Int))
    (fun l => hacc l) (by rw [hsum]; exact IntV.I32.sfits_natCast (by omega)), hsum]

end Claims.CountExpertTokens
