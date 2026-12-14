import Proof.Consts
import TVA.Proof
import Proof.Util
import Proof.NumEntry

/-!
# The exact quantities and the covered values

The partial sums of the exact `Σ_c k·q` and of its magnitude over the first `n` components
(`kqP`, `kqMagP`; `kq`, `kqMag` of the claim are the full sums), their elementary properties, and
the consequences of `Assumes` the proof uses.
-/

namespace Claims.ChunkBwdDvLocal

open TVA

/-- `Σ_{c < n} k[p, h, c]·q[j, h, c]` for value head `hv`, exact. -/
noncomputable def kqP (d : Inst) (V : Vv d) (p j hv n : Nat) : ℝ :=
  ∑ c ∈ Finset.range n, ((V.k p (hk d hv) c).toReal) * ((V.q j (hk d hv) c).toReal)

/-- Its magnitude `Σ_{c < n} liftMag k · liftMag q`. -/
noncomputable def kqMagP (d : Inst) (V : Vv d) (p j hv n : Nat) : ℝ :=
  ∑ c ∈ Finset.range n,
    ((Device.liftMag .bf16 (V.k p (hk d hv) c).toRat : ℚ) : ℝ) *
      ((Device.liftMag .bf16 (V.q j (hk d hv) c).toRat : ℚ) : ℝ)

/-- The claim's `kq` is the partial sum over all `K` components. -/
theorem kq_eq (d : Inst) (V : Vv d) (p j hv : Nat) : kq d V.q V.k p j hv = kqP d V p j hv d.K := rfl

/-- The claim's `kqmag` is the partial magnitude over all `K` components. -/
theorem kqMag_eq (d : Inst) (V : Vv d) (p j hv : Nat) :
    kqmag d V.q V.k p j hv = kqMagP d V p j hv d.K := rfl

/-- One term of a partial magnitude is nonnegative. -/
theorem kqMag_term_nonneg (a b : BF16) :
    0 ≤ ((Device.liftMag .bf16 a.toRat : ℚ) : ℝ) * ((Device.liftMag .bf16 b.toRat : ℚ) : ℝ) :=
  mul_nonneg (by exact_mod_cast Device.liftMag_nonneg .bf16 _)
    (by exact_mod_cast Device.liftMag_nonneg .bf16 _)

/-- A partial magnitude is nonnegative. -/
theorem kqMagP_nonneg (d : Inst) (V : Vv d) (p j hv n : Nat) : 0 ≤ kqMagP d V p j hv n :=
  Finset.sum_nonneg fun c _ => kqMag_term_nonneg _ _

/-- A partial magnitude grows with the number of components. -/
theorem kqMagP_mono (d : Inst) (V : Vv d) (p j hv : Nat) {n n' : Nat} (h : n ≤ n') :
    kqMagP d V p j hv n ≤ kqMagP d V p j hv n' := by
  unfold kqMagP
  refine Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_subset_range.mpr h) ?_
  intro c _ _
  exact kqMag_term_nonneg _ _

/-- A partial sum is at most its partial magnitude. -/
theorem abs_kqP_le (d : Inst) (V : Vv d) (p j hv n : Nat) :
    |kqP d V p j hv n| ≤ kqMagP d V p j hv n := by
  unfold kqP kqMagP
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun c _ => ?_)
  show |(((V.k p (hk d hv) c).toRat : ℚ) : ℝ) * (((V.q j (hk d hv) c).toRat : ℚ) : ℝ)| ≤ _
  rw [← Rat.cast_mul, ← Rat.cast_abs, ← Rat.cast_mul]
  exact_mod_cast Device.abs_mul_le_liftMag .bf16 .bf16 _ _

/-- A partial sum over `min ((t+1)·BK) K` indices is the partial sum over `min (t·BK) K` plus the
turn's slab, with `g` standing for `f` shifted and padded by zeros. -/
theorem split_sum {K BK t : Nat} (ht : t * BK < K) (f : Nat → ℝ) (g : Nat → ℝ)
    (hg : ∀ kk, g kk = if t * BK + kk < K then f (t * BK + kk) else 0) :
    (∑ i ∈ Finset.range (min ((t + 1) * BK) K), f i) =
      (∑ i ∈ Finset.range (min (t * BK) K), f i) + ∑ kk ∈ Finset.range BK, g kk := by
  have h1 : t * BK ≤ K := le_of_lt ht
  have h2 : (t + 1) * BK = t * BK + BK := by rw [Nat.succ_mul]
  rw [min_eq_left h1]
  by_cases hle : (t + 1) * BK ≤ K
  · rw [min_eq_left hle, h2, Finset.sum_range_add]
    congr 1
    refine Finset.sum_congr rfl fun kk hkk => ?_
    have hlt : t * BK + kk < K := by
      have : kk < BK := Finset.mem_range.mp hkk
      omega
    rw [hg kk, ite_eq_left hlt]
  · rw [min_eq_right (le_of_lt (Nat.lt_of_not_le hle))]
    have hKM : K - t * BK ≤ BK := by
      have : K < t * BK + BK := by rw [← h2]; exact Nat.lt_of_not_le hle
      omega
    have hsplit : (∑ i ∈ Finset.range K, f i)
        = (∑ i ∈ Finset.range (t * BK), f i)
          + ∑ kk ∈ Finset.range (K - t * BK), f (t * BK + kk) := by
      have h := Finset.sum_range_add (f := f) (t * BK) (K - t * BK)
      rwa [Nat.add_sub_cancel' h1] at h
    rw [hsplit, add_right_inj]
    have hsub : (∑ kk ∈ Finset.range BK, g kk)
        = ∑ kk ∈ Finset.range (K - t * BK), g kk := by
      refine (Finset.sum_subset (Finset.range_subset_range.mpr hKM) ?_).symm
      intro kk hkkBK hkknot
      have hlt : K ≤ t * BK + kk := by
        have : ¬ kk < K - t * BK := fun hc => hkknot (Finset.mem_range.mpr hc)
        omega
      rw [hg kk, ite_eq_right (by omega)]
    rw [hsub]
    refine Finset.sum_congr rfl fun kk hkk => ?_
    have : kk < K - t * BK := Finset.mem_range.mp hkk
    rw [hg kk, ite_eq_left (by omega)]

end Claims.ChunkBwdDvLocal
