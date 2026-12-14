import Proof.Consts
import TVA.Proof
import Proof.Defs

/-!
# The padded partial sums

Facts about `SQ`, `MQ`, `SA`, `MA`: a trip's slice is the difference of two partial sums, the sums
past `K` are the claim's `QS`, `PQS`, `Aqk`, `PA`, a partial sum is at most its lifted magnitude,
and a lifted magnitude only grows.
-/

namespace Claims.ChunkFwdO

open TVA

variable {d : Inst}

/-- Past `K`, `qPad` is zero. -/
theorem qPad_ge {V : Vv d} {t j x : Nat} (h : d.K ≤ x) : qPad V t j x = 0 := by
  simp [qPad, Nat.not_lt.mpr h]

/-- Past `K`, `kPad` is zero. -/
theorem kPad_ge {V : Vv d} {s j x : Nat} (h : d.K ≤ x) : kPad V s j x = 0 := by
  simp [kPad, Nat.not_lt.mpr h]

/-- Past `K`, `hPad` is zero. -/
theorem hPad_ge {V : Vv d} {r j e x : Nat} (h : d.K ≤ x) : hPad V r j e x = 0 := by
  simp [hPad, Nat.not_lt.mpr h]

/-- Below `K`, `qPad` is `qAt`. -/
theorem qPad_lt {V : Vv d} {t j x : Nat} (h : x < d.K) : qPad V t j x = qAt V t (qh d j) x := by
  simp [qPad, h]

/-- Below `K`, `kPad` is `kAt`. -/
theorem kPad_lt {V : Vv d} {s j x : Nat} (h : x < d.K) : kPad V s j x = kAt V s (qh d j) x := by
  simp [kPad, h]

/-- Below `K`, `hPad` is `hAt`. -/
theorem hPad_lt {V : Vv d} {r j e x : Nat} (h : x < d.K) : hPad V r j e x = hAt V r j x e := by
  simp [hPad, h]

/-! ### Splitting at a trip -/

theorem SQ_split (V : Vv d) (r t j e n m : Nat) :
    SQ V r t j e (n + m) = SQ V r t j e n +
      ∑ k ∈ Finset.range m, qPad V t j (n + k) * hPad V r j e (n + k) := by
  unfold SQ; exact Finset.sum_range_add _ n m

/-- `MQ` over `n + m` terms is `MQ` over `n` plus the sum of the next `m` products. -/
theorem MQ_split (V : Vv d) (r t j e n m : Nat) :
    MQ V r t j e (n + m) = MQ V r t j e n +
      ∑ k ∈ Finset.range m, L (qPad V t j (n + k)) * L (hPad V r j e (n + k)) := by
  unfold MQ; exact Finset.sum_range_add _ n m

/-- `SA` over `n + m` terms is `SA` over `n` plus the sum of the next `m` products. -/
theorem SA_split (V : Vv d) (t s j n m : Nat) :
    SA V t s j (n + m) = SA V t s j n +
      ∑ k ∈ Finset.range m, qPad V t j (n + k) * kPad V s j (n + k) := by
  unfold SA; exact Finset.sum_range_add _ n m

/-- `MA` over `n + m` terms is `MA` over `n` plus the sum of the next `m` products. -/
theorem MA_split (V : Vv d) (t s j n m : Nat) :
    MA V t s j (n + m) = MA V t s j n +
      ∑ k ∈ Finset.range m, L (qPad V t j (n + k)) * L (kPad V s j (n + k)) := by
  unfold MA; exact Finset.sum_range_add _ n m

/-! ### Past `K` -/

theorem SQ_eq_QS {V : Vv d} (r t j e : Nat) {n : Nat} (h : d.K ≤ n) :
    SQ V r t j e n = QSq V r t j e := by
  obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le h
  rw [SQ_split]
  have : ∑ k ∈ Finset.range m, qPad V t j (d.K + k) * hPad V r j e (d.K + k) = 0 :=
    Finset.sum_eq_zero fun k _ => by rw [qPad_ge (by omega)]; simp
  rw [this, add_zero]
  unfold SQ QSq
  exact Finset.sum_congr rfl fun x hx => by
    have := Finset.mem_range.mp hx
    rw [qPad_lt this, hPad_lt this]

/-- Once `n ≥ K`, `MQ` over `n` terms equals `PQS`. -/
theorem MQ_eq_PQS {V : Vv d} (r t j e : Nat) {n : Nat} (h : d.K ≤ n) :
    MQ V r t j e n = PQSq V r t j e := by
  obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le h
  rw [MQ_split]
  have : ∑ k ∈ Finset.range m, L (qPad V t j (d.K + k)) * L (hPad V r j e (d.K + k)) = 0 :=
    Finset.sum_eq_zero fun k _ => by
      rw [qPad_ge (by omega)]; simp [L]
  rw [this, add_zero]
  unfold MQ PQSq
  exact Finset.sum_congr rfl fun x hx => by
    have := Finset.mem_range.mp hx
    rw [qPad_lt this, hPad_lt this]

/-- Once `n ≥ K`, `SA` over `n` terms equals `Aqk`. -/
theorem SA_eq_Aqk {V : Vv d} (t s j : Nat) {n : Nat} (h : d.K ≤ n) :
    SA V t s j n = Aqkq V t s j := by
  obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le h
  rw [SA_split]
  have : ∑ k ∈ Finset.range m, qPad V t j (d.K + k) * kPad V s j (d.K + k) = 0 :=
    Finset.sum_eq_zero fun k _ => by rw [qPad_ge (by omega)]; simp
  rw [this, add_zero]
  unfold SA Aqkq
  exact Finset.sum_congr rfl fun x hx => by
    have := Finset.mem_range.mp hx
    rw [qPad_lt this, kPad_lt this]

/-- Once `n ≥ K`, `MA` over `n` terms equals `PA`. -/
theorem MA_eq_PA {V : Vv d} (t s j : Nat) {n : Nat} (h : d.K ≤ n) :
    MA V t s j n = PAq V t s j := by
  obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le h
  rw [MA_split]
  have : ∑ k ∈ Finset.range m, L (qPad V t j (d.K + k)) * L (kPad V s j (d.K + k)) = 0 :=
    Finset.sum_eq_zero fun k _ => by
      rw [qPad_ge (by omega)]; simp [L]
  rw [this, add_zero]
  unfold MA PAq
  exact Finset.sum_congr rfl fun x hx => by
    have := Finset.mem_range.mp hx
    rw [qPad_lt this, kPad_lt this]

/-! ### Magnitudes -/

theorem L_nonneg (x : ℚ) : 0 ≤ L x := Device.liftMag_nonneg _ _

/-- `|SQ|` is at most `MQ`. -/
theorem abs_SQ_le (V : Vv d) (r t j e n : Nat) : |SQ V r t j e n| ≤ MQ V r t j e n :=
  (Finset.abs_sum_le_sum_abs _ _).trans
    (Finset.sum_le_sum fun _ _ => Device.abs_mul_le_liftMag _ _ _ _)

/-- `|SA|` is at most `MA`. -/
theorem abs_SA_le (V : Vv d) (t s j n : Nat) : |SA V t s j n| ≤ MA V t s j n :=
  (Finset.abs_sum_le_sum_abs _ _).trans
    (Finset.sum_le_sum fun _ _ => Device.abs_mul_le_liftMag _ _ _ _)

/-- `MQ` is monotone in the number of terms. -/
theorem MQ_mono (V : Vv d) (r t j e : Nat) {n m : Nat} (h : n ≤ m) :
    MQ V r t j e n ≤ MQ V r t j e m :=
  Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_subset_range.mpr h)
    fun _ _ _ => mul_nonneg (L_nonneg _) (L_nonneg _)

/-- `MA` is monotone in the number of terms. -/
theorem MA_mono (V : Vv d) (t s j : Nat) {n m : Nat} (h : n ≤ m) :
    MA V t s j n ≤ MA V t s j m :=
  Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_subset_range.mpr h)
    fun _ _ _ => mul_nonneg (L_nonneg _) (L_nonneg _)

end Claims.ChunkFwdO
