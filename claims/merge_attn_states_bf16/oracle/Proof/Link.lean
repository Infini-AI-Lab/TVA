import Claim
import TVA.Proof
import Proof.Defs
import Proof.NumFacts

/-!
# The claim's reference values, as the walk computes them

The walk's results (`MergeRes`, in `Proof.Vals`) speak of the `float32` lse values read from memory and of
`corr`, the kernel's reading of `+∞` as `-∞`. The generated claim's `bothEmpty`, `refMax`, `refLse`,
`refOut` speak of the value functions of its `Pre`. These lemmas identify them, for values that are not NaN:
this is where the claim's `pEmpty`/`sEmpty` (`-∞` or `+∞`) meets `corr`.
-/

namespace Claims.MergeAttnStates

open TVA

/-- `corr x` is `-∞` exactly for the two infinities. -/
theorem corr_eq_negInfC_iff (x : F32) : corr x = negInfC ↔ x = FloatV.negInf ∨ x = FloatV.posInf := by
  rw [← negInfC_eq_negInf, ← posInfC_eq_posInf]
  unfold corr
  constructor
  · intro h
    split_ifs at h with hp
    · exact Or.inr hp
    · exact Or.inl h
  · rintro (h | h)
    · have : x ≠ posInfC := by rw [h]; exact negInfC_ne_posInfC
      simp [this, h]
    · simp [h]

variable {d : Inst} {pl sl : Nat → Nat → F32} {t h : Nat}

theorem bothEmpty_iff : bothEmpty d pl sl t h ↔ bothEmptyM (pl h t) (sl h t) := by
  unfold bothEmpty pEmpty sEmpty bothEmptyM
  rw [corr_eq_negInfC_iff, corr_eq_negInfC_iff]

theorem pEmpty_iff : pEmpty d pl t h ↔ corr (pl h t) = negInfC := by
  unfold pEmpty; rw [corr_eq_negInfC_iff]

theorem sEmpty_iff : sEmpty d sl t h ↔ corr (sl h t) = negInfC := by
  unfold sEmpty; rw [corr_eq_negInfC_iff]

/-- A non-NaN value that is neither infinity is finite. -/
theorem finite_of_nonempty {x : F32} (hx : x.isNaN = false) (hne : ¬ corr x = negInfC) :
    x.isFinite = true := by
  rcases corr_finite_or hx with hf | hf
  · have : corr x = x := corr_of_ne (by
      intro e; apply hne; unfold corr; simp [e])
    rwa [this] at hf
  · exact absurd hf hne

theorem corr_eq_self_of_ne {x : F32} (hne : ¬ corr x = negInfC) : corr x = x :=
  corr_of_ne (by intro e; apply hne; unfold corr; simp [e])

/-- The claim's `refMax`, on a nonempty pair, is the walk's `refMaxM`. -/
theorem refMax_eq (hne : ¬ bothEmpty d pl sl t h) :
    refMax d pl sl t h = refMaxM (corr (pl h t)) (corr (sl h t)) := by
  have hne' := bothEmpty_iff.not.mp hne
  unfold bothEmptyM at hne'
  unfold refMax
  by_cases hp : pEmpty d pl t h
  · have hp' := pEmpty_iff.mp hp
    have hs : ¬ corr (sl h t) = negInfC := fun e => hne' ⟨hp', e⟩
    rw [ite_eq_left hp, hp', refMax_negInf_left, corr_eq_self_of_ne hs]
  · have hp' : ¬ corr (pl h t) = negInfC := fun e => hp (pEmpty_iff.mpr e)
    rw [ite_eq_right hp, corr_eq_self_of_ne hp']
    by_cases hs : sEmpty d sl t h
    · have hs' := sEmpty_iff.mp hs
      rw [ite_eq_left hs, hs', refMax_negInf_right (by rwa [corr_eq_self_of_ne hp'] at hp')]
    · have hs' : ¬ corr (sl h t) = negInfC := fun e => hs (sEmpty_iff.mpr e)
      have hp0 : pl h t ≠ negInfC := by rwa [corr_eq_self_of_ne hp'] at hp'
      have hs0 : sl h t ≠ negInfC := by rwa [corr_eq_self_of_ne hs'] at hs'
      rw [ite_eq_right hs, corr_eq_self_of_ne hs', refMax_eq_max hp0 hs0]
      simp

theorem pSide_eq (hne : ¬ bothEmpty d pl sl t h) :
    pSide d pl sl t h = side (corr (pl h t)) (refMaxM (corr (pl h t)) (corr (sl h t))) := by
  unfold pSide side
  rw [← refMax_eq hne]
  by_cases hp : pEmpty d pl t h
  · rw [ite_eq_left hp, ite_eq_left (pEmpty_iff.mp hp)]
  · have hp' : ¬ corr (pl h t) = negInfC := fun e => hp (pEmpty_iff.mpr e)
    rw [ite_eq_right hp, ite_eq_right hp', corr_eq_self_of_ne hp']

theorem sSide_eq (hne : ¬ bothEmpty d pl sl t h) :
    sSide d pl sl t h = side (corr (sl h t)) (refMaxM (corr (pl h t)) (corr (sl h t))) := by
  unfold sSide side
  rw [← refMax_eq hne]
  by_cases hp : sEmpty d sl t h
  · rw [ite_eq_left hp, ite_eq_left (sEmpty_iff.mp hp)]
  · have hp' : ¬ corr (sl h t) = negInfC := fun e => hp (sEmpty_iff.mpr e)
    rw [ite_eq_right hp, ite_eq_right hp', corr_eq_self_of_ne hp']

theorem refSum_eq (hne : ¬ bothEmpty d pl sl t h) :
    refSum d pl sl t h = refSumM (corr (pl h t)) (corr (sl h t)) := by
  unfold refSum refSumM
  rw [pSide_eq hne, sSide_eq hne]

theorem refLse_eq (hne : ¬ bothEmpty d pl sl t h) :
    refLse d pl sl t h = refLseM (corr (pl h t)) (corr (sl h t)) := by
  unfold refLse refLseM
  rw [refSum_eq hne, refMax_eq hne]

theorem refOut_eq {po so : Nat → Nat → Nat → BF16} {j : Nat} (hne : ¬ bothEmpty d pl sl t h) :
    refOut d po pl so sl t h j =
      refOutM (corr (pl h t)) (corr (sl h t)) (po t h j).toReal (so t h j).toReal := by
  unfold refOut refOutM
  rw [pSide_eq hne, sSide_eq hne, refSum_eq hne]

/-- Finiteness conditions of the claim's references hold for non-NaN lse values, unless both sides are empty. -/
theorem refMax_ok_of (hp : (pl h t).isNaN = false) (hs : (sl h t).isNaN = false)
    (hne : ¬ bothEmpty d pl sl t h) : refMax_ok d pl sl t h := by
  have hne' := bothEmpty_iff.not.mp hne
  unfold bothEmptyM at hne'
  refine ⟨fun hpe => ?_, fun hpe => ⟨fun hse => ?_, fun hse => ?_⟩⟩
  · exact finite_of_nonempty hs (fun e => hne' ⟨pEmpty_iff.mp hpe, e⟩)
  · exact finite_of_nonempty hp (fun e => hpe (pEmpty_iff.mpr e))
  · exact ⟨finite_of_nonempty hp (fun e => hpe (pEmpty_iff.mpr e)),
      finite_of_nonempty hs (fun e => hse (sEmpty_iff.mpr e))⟩

theorem pSide_ok_of (hp : (pl h t).isNaN = false) (hs : (sl h t).isNaN = false)
    (hne : ¬ bothEmpty d pl sl t h) : pSide_ok d pl sl t h :=
  fun hpe => ⟨finite_of_nonempty hp (fun e => hpe (pEmpty_iff.mpr e)), refMax_ok_of hp hs hne⟩

theorem sSide_ok_of (hp : (pl h t).isNaN = false) (hs : (sl h t).isNaN = false)
    (hne : ¬ bothEmpty d pl sl t h) : sSide_ok d pl sl t h :=
  fun hse => ⟨finite_of_nonempty hs (fun e => hse (sEmpty_iff.mpr e)), refMax_ok_of hp hs hne⟩

theorem refSum_ok_of (hp : (pl h t).isNaN = false) (hs : (sl h t).isNaN = false)
    (hne : ¬ bothEmpty d pl sl t h) : refSum_ok d pl sl t h :=
  ⟨pSide_ok_of hp hs hne, sSide_ok_of hp hs hne⟩

theorem refLse_ok_of (hp : (pl h t).isNaN = false) (hs : (sl h t).isNaN = false)
    (hne : ¬ bothEmpty d pl sl t h) : refLse_ok d pl sl t h :=
  ⟨refSum_ok_of hp hs hne, refMax_ok_of hp hs hne⟩

/-- `ofRat 0` is `+0`. -/
theorem ofRat_zero_bf16 : (FloatV.ofRat (0 : ℚ) : BF16) = zeroB := by
  unfold FloatV.ofRat zeroB
  rw [Format.roundRat_zero]
  congr 1

end Claims.MergeAttnStates
