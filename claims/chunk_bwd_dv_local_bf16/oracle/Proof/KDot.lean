import Proof.Consts
import TVA.Proof
import Proof.KTrip
import Proof.NumDot
import Proof.NumKStep

/-!
# The dot of one trip of the `K` loop

The loaded tiles `b_k`, `b_q` of trip `t` hold the slab of `k` and `q` (`KvalK`, `KvalQ`), so the
dot at an enabled pair `a ≤ b` is, by `Device.DotBF16`, within `relDot16·slabMag + absDot16` of
the slab's exact sum `kqP(min((t+1)BK, K)) - kqP(min(t·BK, K))`.
-/

namespace Claims.ChunkBwdDvLocal

open TVA

/-- The slab sums: the dot product of row `a` of `b_k` and column `b` of `b_q`, and its lifted
magnitude, are the increments of `kqP` and `kqMagP`. -/
theorem kslab_sums {d : Inst} {V : Vv d} {r bh t : Nat} (ht : t * d.BK < d.K)
    {bk : Tensor [d.BT, d.BK] BF16} {bq : Tensor [d.BK, d.BT] BF16}
    (hKv : KvalK d V r bh t bk) (hQv : KvalQ d V r bh t bq) {a b : Fin d.BT}
    (hae : en d V r bh a = true) (hbe : en d V r bh b = true) :
    ((∑ kk : Fin d.BK, ((bk.get2 a kk).toRat * (bq.get2 kk b).toRat : ℚ) : ℚ) : ℝ) =
        kqP d V (pos d V r bh a) (pos d V r bh b) (hvOf d bh) (min ((t + 1) * d.BK) d.K) -
          kqP d V (pos d V r bh a) (pos d V r bh b) (hvOf d bh) (min (t * d.BK) d.K) ∧
      ((∑ kk : Fin d.BK, (Device.liftMag .bf16 (bk.get2 a kk).toRat *
          Device.liftMag .bf16 (bq.get2 kk b).toRat : ℚ) : ℚ) : ℝ) =
        kqMagP d V (pos d V r bh a) (pos d V r bh b) (hvOf d bh) (min ((t + 1) * d.BK) d.K) -
          kqMagP d V (pos d V r bh a) (pos d V r bh b) (hvOf d bh) (min (t * d.BK) d.K) := by
  set f : Nat → ℝ := fun c =>
    ((V.k (pos d V r bh a) (hk d (hvOf d bh)) c).toReal) *
      ((V.q (pos d V r bh b) (hk d (hvOf d bh)) c).toReal) with hf
  set fm : Nat → ℝ := fun c =>
    ((Device.liftMag .bf16 (V.k (pos d V r bh a) (hk d (hvOf d bh)) c).toRat : ℚ) : ℝ) *
      ((Device.liftMag .bf16 (V.q (pos d V r bh b) (hk d (hvOf d bh)) c).toRat : ℚ) : ℝ)
    with hfm
  refine ⟨?_, ?_⟩
  · have hsplit := split_sum ht f (fun kk => if t * d.BK + kk < d.K then f (t * d.BK + kk) else 0)
      (fun kk => rfl)
    have : kqP d V (pos d V r bh a) (pos d V r bh b) (hvOf d bh) (min ((t + 1) * d.BK) d.K) =
        ∑ i ∈ Finset.range (min ((t + 1) * d.BK) d.K), f i := rfl
    have h2 : kqP d V (pos d V r bh a) (pos d V r bh b) (hvOf d bh) (min (t * d.BK) d.K) =
        ∑ i ∈ Finset.range (min (t * d.BK) d.K), f i := rfl
    rw [this, h2, hsplit]
    rw [add_sub_cancel_left, ← Fin.sum_univ_eq_sum_range (fun kk => if t * d.BK + kk < d.K then f (t * d.BK + kk) else 0)]
    push_cast
    refine Finset.sum_congr rfl fun kk _ => ?_
    obtain ⟨-, h1⟩ := hKv a hae kk
    obtain ⟨-, h2⟩ := hQv b hbe kk
    rw [h1, h2]
    by_cases hkk : t * d.BK + kk.val < d.K
    · simp only [hkk, ite_true, hf]; rfl
    · simp [hkk]
  · have hsplit := split_sum ht fm (fun kk => if t * d.BK + kk < d.K then fm (t * d.BK + kk) else 0)
      (fun kk => rfl)
    have : kqMagP d V (pos d V r bh a) (pos d V r bh b) (hvOf d bh) (min ((t + 1) * d.BK) d.K) =
        ∑ i ∈ Finset.range (min ((t + 1) * d.BK) d.K), fm i := rfl
    have h2 : kqMagP d V (pos d V r bh a) (pos d V r bh b) (hvOf d bh) (min (t * d.BK) d.K) =
        ∑ i ∈ Finset.range (min (t * d.BK) d.K), fm i := rfl
    rw [this, h2, hsplit]
    rw [add_sub_cancel_left, ← Fin.sum_univ_eq_sum_range (fun kk => if t * d.BK + kk < d.K then fm (t * d.BK + kk) else 0)]
    push_cast
    refine Finset.sum_congr rfl fun kk _ => ?_
    obtain ⟨-, h1⟩ := hKv a hae kk
    obtain ⟨-, h2⟩ := hQv b hbe kk
    rw [h1, h2]
    by_cases hkk : t * d.BK + kk.val < d.K
    · simp only [hkk, ite_true, hfm]
    · simp [hkk]

end Claims.ChunkBwdDvLocal
