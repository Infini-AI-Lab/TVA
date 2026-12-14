import Proof.Consts
import TVA.Proof
import Proof.Setup
import Proof.Spec
import Proof.NumGate

/-!
# `ValsOk` at the lanes of a program

`ValsOk` is stated for tokens of a sequence; here it is read at the lanes of the program
`(r, bh)`: finite inputs at enabled lanes, the room bounds at enabled pairs `a ≤ b`, and the
output bound.
-/

namespace Claims.ChunkBwdDvLocal

open TVA

/-- The gate's upper bound `wup` is nonnegative. -/
theorem wUp_nonneg (d : Inst) (V : Vv d) (p j hv : Nat) : 0 ≤ wup d V.g p j hv := by
  unfold wup wt
  by_cases hG : d.useG = true
  · rw [werr_of_useG V hG]
    simp only [hG, ite_true]
    have h1 : (0 : ℝ) ≤ Real.rpow 2 (dg d V.g p j hv) := Real.rpow_nonneg (by norm_num) _
    have h2 := wErrR_ge (dg d V.g p j hv)
    have h3 : (0 : ℝ) ≤ 1 / 2 ^ 126 := by positivity
    linarith
  · rw [werr_of_not_useG V hG]
    simp [hG]

/-- `kqmag` is nonnegative and `|kq| ≤ kqmag`. -/
theorem kq_le_kqMag (d : Inst) (V : Vv d) (p j hv : Nat) :
    0 ≤ kqmag d V.q V.k p j hv ∧ |kq d V.q V.k p j hv| ≤ kqmag d V.q V.k p j hv :=
  ⟨by rw [kqMag_eq]; exact kqMagP_nonneg d V p j hv d.K,
   by rw [kq_eq, kqMag_eq]; exact abs_kqP_le d V p j hv d.K⟩

section
variable {d : Inst} (hd : d.ok) (V : Vv d) {r bh : Nat} (hr : r < nChunks d) (hbh : bh < nRows d)
include hd V hr hbh

/-- The inputs at an enabled lane are finite and in range. -/
theorem vals_tok {l : Nat} (hl : en d V r bh l = true) :
    ((∀ h, h < d.H → ∀ c, c < d.K → (V.q (pos d V r bh l) h c).isFinite = true ∧
        (V.k (pos d V r bh l) h c).isFinite = true) ∧
      (∀ hv, hv < d.HV → ∀ e, e < d.V → (V.dO (pos d V r bh l) hv e).isFinite = true ∧
        |(V.dO (pos d V r bh l) hv e).toReal| ≤ 2 ^ 100)) ∧
    (d.useG = true → ∀ hv, hv < d.HV → (V.g (pos d V r bh l) hv).isFinite = true) := by
  obtain ⟨⟨h1, h2⟩, h3⟩ := V.A.vals_tok (nOf d V r bh) (nOf_lt hd V hr hbh) (pos d V r bh l)
    (lo_le_pos d V r bh l) (pos_lt_hi V (nOf_lt hd V hr hbh) hl)
  refine ⟨⟨?_, ?_⟩, h3⟩
  · intro h hh c hc
    exact h1 h hh c hc
  · intro hv hhv e he
    exact ⟨(h2 hv hhv e he).2.1, by exact_mod_cast (h2 hv hhv e he).2.2⟩

/-- The token of an enabled lane `b` is below the chunk's end as seen from any lane `a`. -/
theorem pos_lt_chunkEnd {a b : Nat} (ha : a < d.BT) (hb : b < d.BT) (hbe : en d V r bh b = true) :
    pos d V r bh b < cend d V.cu (nOf d V r bh) (pos d V r bh a) := by
  unfold cend
  rw [chunkStart_pos hd V r bh ha]
  refine lt_min ?_ (pos_lt_hi V (nOf_lt hd V hr hbh) hbe)
  unfold pos
  omega

/-- **The room at an enabled pair `a ≤ b`** (the second conjunct of `vals_pair`). -/
theorem vals_pair {a b : Nat} (ha : a < d.BT) (hb : b < d.BT) (hab : a ≤ b)
    (hbe : en d V r bh b = true) {hv : Nat} (hhv : hv < d.HV) :
    (d.useG = true → dg d V.g (pos d V r bh a) (pos d V r bh b) hv ≤ 64) ∧
      kqmag d V.q V.k (pos d V r bh a) (pos d V r bh b) hv ≤ 2 ^ 100 ∧
      sig d * kqmag d V.q V.k (pos d V r bh a) (pos d V r bh b) hv *
        (1 + wup d V.g (pos d V r bh a) (pos d V r bh b) hv) ≤ 2 ^ 100 := by
  obtain ⟨⟨h1, h2⟩, h3⟩ := V.A.vals_pair (nOf d V r bh) (nOf_lt hd V hr hbh) (pos d V r bh a)
    (lo_le_pos d V r bh a)
    (lt_of_le_of_lt (by unfold pos; omega) (pos_lt_hi V (nOf_lt hd V hr hbh) hbe)) (pos d V r bh b)
    (by unfold pos; omega) (pos_lt_chunkEnd hd V hr hbh ha hb hbe) hv hhv
  exact ⟨fun hg => (h1 hg).2, by exact_mod_cast h2.2, by exact_mod_cast h3.2.2.2⟩

/-- **The output bound** (the third conjunct of `Assumes`). -/
theorem vals_out {a : Nat} (hae : en d V r bh a = true) {hv e : Nat} (hhv : hv < d.HV)
    (he : e < d.V) :
    ∑ j ∈ Finset.Ico (pos d V r bh a) (cend d V.cu (nOf d V r bh) (pos d V r bh a)),
      sig d * kqmag d V.q V.k (pos d V r bh a) j hv * wup d V.g (pos d V r bh a) j hv *
        domag d V.dO j hv e ≤ 2 ^ 120 :=
  (V.A.vals_out (nOf d V r bh) (nOf_lt hd V hr hbh) (pos d V r bh a) (lo_le_pos d V r bh a)
    (pos_lt_hi V (nOf_lt hd V hr hbh) hae) hv hhv e he).2.trans (by norm_num)

/-- **`σ·kqmag ≤ 2^100`** at an enabled pair. -/
theorem sig_kqMag_le {a b : Nat} (ha : a < d.BT) (hb : b < d.BT) (hab : a ≤ b)
    (hbe : en d V r bh b = true) {hv : Nat} (hhv : hv < d.HV) :
    sig d * kqmag d V.q V.k (pos d V r bh a) (pos d V r bh b) hv ≤ 2 ^ 100 := by
  obtain ⟨-, hMg, hroom⟩ := vals_pair hd V hr hbh ha hb hab hbe hhv
  have hw := wUp_nonneg d V (pos d V r bh a) (pos d V r bh b) hv
  have hσ : 0 ≤ sig d := (hd.sig_bounds).1.trans' (by positivity)
  have hM : 0 ≤ kqmag d V.q V.k (pos d V r bh a) (pos d V r bh b) hv := by
    rw [kqMag_eq]; exact kqMagP_nonneg _ _ _ _ _ _
  have h1 : 0 ≤ sig d * kqmag d V.q V.k (pos d V r bh a) (pos d V r bh b) hv := mul_nonneg hσ hM
  nlinarith [mul_nonneg h1 hw]

end

end Claims.ChunkBwdDvLocal
