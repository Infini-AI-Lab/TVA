import Proof.Defs

/-!
# From a block's lanes to the claim's clauses

Lane `l < BLOCK` of block `b` is column `lo b + l`; the first `nb b` lanes are the block's columns
`[lo b, hi b)`. `post_notemp` and `post_temps` turn `final_notemp` and `final_temps` (stated over
lanes) into `BlockPost` (stated over columns, with the claim's definitions).
-/

namespace Claims.SoftmaxPartials

open TVA

/-- A filtered sum over `[a, a + n)` is the filtered sum over the lanes `l < n` of `a + l`. -/
lemma sum_Ico_filter (a n : Nat) (q : Nat → Prop) [DecidablePred q] (f : Nat → ℝ) :
    ∑ j ∈ (Finset.Ico a (a + n)).filter q, f j =
      ∑ l ∈ (Finset.range n).filter (fun l => q (a + l)), f (a + l) := by
  rw [Finset.sum_filter, Finset.sum_filter, Finset.sum_Ico_eq_sum_range]
  simp

/-- The columns of block `b < NB`. -/
lemma cols {d : Inst} (hd : d.ok) {b : Nat} (hb : b < d.NB) :
    lo d b = b * d.BLOCK ∧ hi d b = b * d.BLOCK + nb d b ∧ 0 < nb d b ∧ nb d b ≤ d.BLOCK := by
  obtain ⟨h1, h2⟩ := nb_pos hd hb
  have h3 : b * d.BLOCK ≤ d.V := by
    have := (lt_nb_iff (d := d) (b := b) (l := 0) (blk_pos hd)).mp h1
    omega
  exact ⟨rfl, hi_eq b h3, h1, h2⟩

/-- A column of block `b` is lane `j − lo b`. -/
lemma col_lane {d : Inst} (hd : d.ok) {b j : Nat} (hb : b < d.NB) (h1 : lo d b ≤ j)
    (h2 : j < hi d b) : j = b * d.BLOCK + (j - b * d.BLOCK) ∧ j - b * d.BLOCK < nb d b := by
  obtain ⟨hlo, hhi, -, -⟩ := cols hd hb
  rw [hlo] at h1; rw [hhi] at h2
  omega

set_option maxHeartbeats 4000000 in
/-- **A block without temperatures** gives `BlockPost`. -/
theorem post_notemp {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) (hs : d.hasTemps = false)
    {r b : Nat} (hb : b < d.NB) {xs : Nat → Nat → F32} {temps : Nat → F32}
    {v tt ee : Nat → F32} {m S : F32}
    (hv : ∀ l, l < nb d b → v l = xs r (b * d.BLOCK + l))
    (hvm : ∀ l, nb d b ≤ l → l < d.BLOCK → v l = FloatV.negInf)
    (hmx : ∃ t : Tree, t.Covers d.BLOCK ∧ t.Eval (FloatV.MaxRel true) v m)
    (ht : ∀ l, l < d.BLOCK → FloatV.NaNEq (FloatV.sub (v l) m) (tt l))
    (he : ∀ l, l < d.BLOCK → P.math .exp .binary32 (tt l) (ee l))
    (hS : ∃ t : Tree, t.Covers d.BLOCK ∧ t.depth ≤ tl.sumBound P d.BLOCK ∧
      t.Eval (AddRel false) ee S) :
    BlockPost d xs temps (fun _ _ => m) (fun _ _ => S) r b := by
  obtain ⟨hlo, hhi, hn, hnB⟩ := cols hd hb
  have hB := hd.blk_le
  have hF := final_notemp (xs := fun l => xs r (b * d.BLOCK + l)) hP hn hnB hB hv hvm hmx ht he hS
  have hst : ¬ (d.hasTemps = true) := by rw [hs]; decide
  have hyx : ∀ j, y d xs temps r j = (xs r j).toReal := fun j => by simp [y, hs]
  refine ⟨fun _ hok => ?_, fun h => absurd h hst, fun hok => ?_⟩
  · obtain ⟨⟨l, hl, hml⟩, hle⟩ := hF.1 (fun l hl => hok _ (by rw [hlo]; omega) (by rw [hhi]; omega))
    refine ⟨⟨b * d.BLOCK + l, by rw [hlo]; omega, by rw [hhi]; omega, hml⟩, fun j h1 h2 => ?_⟩
    obtain ⟨e1, e2⟩ := col_lane hd hb h1 h2
    have := hle _ e2
    rw [← e1] at this
    exact this
  · obtain ⟨⟨-, hlanes⟩, ⟨j0, hj0a, hj0b, hj0f⟩⟩ := hok
    have hymax : yMax d = 2 ^ 126 := by simp only [yMax, hs]; norm_num
    have hlok : ∀ l, l < nb d b → xs r (b * d.BLOCK + l) = FloatV.negInf ∨
        ((xs r (b * d.BLOCK + l)).isFinite = true ∧ |(xs r (b * d.BLOCK + l)).toReal| ≤ 2 ^ 126) := by
      intro l hl
      rcases hlanes (b * d.BLOCK + l) (by rw [hlo]; omega) (by rw [hhi]; omega) with h | ⟨hf, -, hy⟩
      · exact Or.inl h
      · rw [hyx, hymax] at hy; exact Or.inr ⟨hf, hy⟩
    obtain ⟨e1, e2⟩ := col_lane hd hb hj0a hj0b
    obtain ⟨hSf, hmf, hSe⟩ := hF.2 hlok ⟨j0 - b * d.BLOCK, e2, by rw [← e1]; exact hj0f⟩
    have hok_ : ∀ j, lo d b ≤ j → j < hi d b → (xs r j).isFinite = true →
        y_ok d xs temps r j ∧ m.isFinite = true := fun j _ _ hf =>
      ⟨⟨fun h => absurd h hst, fun _ => hf⟩, hmf⟩
    refine ⟨hSf, hSf, fun j h1 h2 hf => hok_ j h1 h2 hf,
      fun j h1 h2 hf => ⟨(hok_ j h1 h2 hf).1, hmf, hmf, (hok_ j h1 h2 hf).1, (hok_ j h1 h2 hf).1⟩, ?_⟩
    have hrefe : ref d xs temps (fun _ _ => m) r b =
        ∑ l ∈ (Finset.range (nb d b)).filter (fun l => (xs r (b * d.BLOCK + l)).isFinite = true),
          Real.exp ((xs r (b * d.BLOCK + l)).toReal - m.toReal) := by
      unfold ref
      rw [hlo, hhi, sum_Ico_filter]
      refine Finset.sum_congr rfl fun l _ => ?_
      rw [hyx]
    have hwte : wt d xs temps (fun _ _ => m) r b =
        ∑ l ∈ (Finset.range (nb d b)).filter (fun l => (xs r (b * d.BLOCK + l)).isFinite = true),
          Real.exp ((xs r (b * d.BLOCK + l)).toReal - m.toReal) *
            (|(xs r (b * d.BLOCK + l)).toReal - m.toReal| + 0 + 3) := by
      unfold wt
      rw [hlo, hhi, sum_Ico_filter]
      refine Finset.sum_congr rfl fun l _ => ?_
      rw [hyx, abs_sub_comm]
      simp [divW, hs]
    rw [hrefe, hwte]
    have htw : tolW d = 2 ^ (-21 : ℤ) := rfl
    have ht0 : tol0 d = 2 ^ (-127 : ℤ) := rfl
    rw [htw, ht0]
    exact hSe

set_option maxHeartbeats 4000000 in
/-- **A block with temperatures** gives `BlockPost`. -/
theorem post_temps {P : Platform} (hP : Device P) {fusion : Bool} {d : Inst} (hd : d.ok)
    (hs : d.hasTemps = true) {r b : Nat} (hb : b < d.NB) {xs : Nat → Nat → F32} {temps : Nat → F32}
    {z0 v tt ee : Nat → F32} {m S : F32}
    (hz0 : ∀ l, l < nb d b → z0 l = xs r (b * d.BLOCK + l))
    (hz0m : ∀ l, nb d b ≤ l → l < d.BLOCK → z0 l = FloatV.negInf)
    (hdv : ∀ l, l < d.BLOCK → P.div .binary32 (z0 l) (temps r) (v l))
    (hmx : ∃ t : Tree, t.Covers d.BLOCK ∧ t.Eval (FloatV.MaxRel true) v m)
    (ht : ∀ l, l < d.BLOCK → AddRel fusion (v l) (FloatV.neg m) (tt l))
    (he : ∀ l, l < d.BLOCK → P.math .exp .binary32 (tt l) (ee l))
    (hS : ∃ t : Tree, t.Covers d.BLOCK ∧ t.depth ≤ tl.sumBound P d.BLOCK ∧
      t.Eval (AddRel false) ee S) :
    BlockPost d xs temps (fun _ _ => m) (fun _ _ => S) r b := by
  obtain ⟨hlo, hhi, hn, hnB⟩ := cols hd hb
  have hB := hd.blk_le
  have hyx : ∀ j, y d xs temps r j = (xs r j).toReal / (temps r).toReal := fun j => by simp [y, hs]
  have hymax : yMax d = 2 ^ 16 := by simp only [yMax, hs]; norm_num
  have hnot : ¬ ¬ (d.hasTemps = true) := fun h => h hs
  -- the block's facts from `BlockOk`
  have hmain : BlockOk d xs temps r b → (temps r).isFinite = true ∧ 0 < (temps r).toReal ∧
      _ := fun hok => by
    obtain ⟨⟨htok, hlanes⟩, ⟨j0, hj0a, hj0b, hj0f⟩⟩ := hok
    obtain ⟨hTf, -, hTpos⟩ := htok hs
    have hlok : ∀ l, l < nb d b → xs r (b * d.BLOCK + l) = FloatV.negInf ∨
        ((xs r (b * d.BLOCK + l)).isFinite = true ∧
          |(xs r (b * d.BLOCK + l)).toReal / (temps r).toReal| ≤ 2 ^ 16) := by
      intro l hl
      rcases hlanes (b * d.BLOCK + l) (by rw [hlo]; omega) (by rw [hhi]; omega) with h | ⟨hf, -, hy⟩
      · exact Or.inl h
      · rw [hyx, hymax] at hy; exact Or.inr ⟨hf, hy⟩
    obtain ⟨e1, e2⟩ := col_lane hd hb hj0a hj0b
    exact ⟨hTf, hTpos, final_temps (xs := fun l => xs r (b * d.BLOCK + l)) hP hn hnB hB hTf hTpos
      hz0 hz0m hdv hmx ht he hS hlok ⟨j0 - b * d.BLOCK, e2, by rw [← e1]; exact hj0f⟩⟩
  refine ⟨fun h => absurd hs h, fun _ hok => ?_, fun hok => ?_⟩
  · obtain ⟨hTf, -, hmf, ⟨l0, hl0, hxl0, hml0⟩, hall, -⟩ := hmain hok
    have hyok : ∀ j, (xs r j).isFinite = true → y_ok d xs temps r j :=
      fun j hf => ⟨fun _ => ⟨hf, hTf⟩, fun h => absurd hs h⟩
    refine ⟨⟨hmf, hmf, fun j _ _ hf => ⟨hyok j hf, hyok j hf⟩, ?_⟩, fun j h1 h2 hf => ?_⟩
    · -- the supremum over the finite columns
      have : Finite {j : Nat // lo d b ≤ j ∧ j < hi d b ∧ (xs r j).isFinite = true} :=
        Finite.of_injective (fun j_ => (⟨j_.val, j_.2.2.1⟩ : Fin (hi d b)))
          (fun a c h => Subtype.ext (by simpa using congrArg Fin.val h))
      have hj : lo d b ≤ b * d.BLOCK + l0 ∧ b * d.BLOCK + l0 < hi d b ∧
          (xs r (b * d.BLOCK + l0)).isFinite = true := ⟨by rw [hlo]; omega, by rw [hhi]; omega, hxl0⟩
      refine le_ciSup_of_le (Set.finite_range _).bddAbove ⟨b * d.BLOCK + l0, hj⟩ ?_
      show m.toReal ≤ y d xs temps r (b * d.BLOCK + l0) + divTol d xs temps r (b * d.BLOCK + l0)
      unfold divTol
      rw [hyx]
      exact hml0
    · obtain ⟨e1, e2⟩ := col_lane hd hb h1 h2
      have := hall _ e2 (by rw [← e1]; exact hf)
      rw [← e1] at this
      refine ⟨hyok j hf, hmf, hyok j hf, ?_⟩
      unfold divTol
      rw [hyx]
      exact this
  · obtain ⟨hTf, -, hmf, -, -, hSf, hSe⟩ := hmain hok
    have hyok : ∀ j, (xs r j).isFinite = true → y_ok d xs temps r j :=
      fun j hf => ⟨fun _ => ⟨hf, hTf⟩, fun h => absurd hs h⟩
    refine ⟨hSf, hSf, fun j _ _ hf => ⟨hyok j hf, hmf⟩,
      fun j _ _ hf => ⟨hyok j hf, hmf, hmf, hyok j hf, hyok j hf⟩, ?_⟩
    have hrefe : ref d xs temps (fun _ _ => m) r b =
        ∑ l ∈ (Finset.range (nb d b)).filter (fun l => (xs r (b * d.BLOCK + l)).isFinite = true),
          Real.exp ((xs r (b * d.BLOCK + l)).toReal / (temps r).toReal - m.toReal) := by
      unfold ref
      rw [hlo, hhi, sum_Ico_filter]
      refine Finset.sum_congr rfl fun l _ => ?_
      rw [hyx]
    have hwte : wt d xs temps (fun _ _ => m) r b =
        ∑ l ∈ (Finset.range (nb d b)).filter (fun l => (xs r (b * d.BLOCK + l)).isFinite = true),
          Real.exp ((xs r (b * d.BLOCK + l)).toReal / (temps r).toReal - m.toReal) *
            (|(xs r (b * d.BLOCK + l)).toReal / (temps r).toReal - m.toReal| +
              2 * |(xs r (b * d.BLOCK + l)).toReal / (temps r).toReal| + 3) := by
      unfold wt
      rw [hlo, hhi, sum_Ico_filter]
      refine Finset.sum_congr rfl fun l _ => ?_
      rw [hyx, abs_sub_comm]
      simp [divW, hs]
    rw [hrefe, hwte]
    have htw : tolW d = 2 ^ (-21 : ℤ) := rfl
    have ht0 : tol0 d = 2 ^ (-127 : ℤ) := rfl
    rw [htw, ht0]
    exact hSe

end Claims.SoftmaxPartials
