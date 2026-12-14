import Claim
import TVA.Proof
import Proof.Basic

/-!
# The numeric bound of one output element

An output element is the evaluation of one tree of IEEE `float32` additions (`AddRel false`):
the block's scan at its lane, joined with the running sum's tree. `tree_err` bounds any such
tree of depth and node count at most `2^23` by `D·2^-23·A + 2^-126` (`Tree.errBound` relaxed
with `one_add_pow_le`); `good_of_tree` adds the scale's product (`FloatV.mul_err`) and gives
`Good`.
-/

namespace Claims.ChunkGlobalCumsum

open TVA

/-- `(1 + u)^m ≤ 1 + 2·m·u` whenever `2·m·u ≤ 1`. -/
theorem one_add_pow_le (u : ℚ) (hu0 : 0 ≤ u) (m : Nat) (hm : 2 * (m : ℚ) * u ≤ 1) :
    (1 + u) ^ m ≤ 1 + 2 * (m : ℚ) * u := by
  induction m with
  | zero => simp
  | succ k ih =>
    have hm' : 2 * ((k : ℚ) + 1) * u ≤ 1 := by push_cast at hm; linarith
    have hk : 2 * (k : ℚ) * u ≤ 1 := by
      have h1 : 2 * (k : ℚ) * u ≤ 2 * ((k : ℚ) + 1) * u := by nlinarith
      linarith
    have ih' := ih hk
    have hku : 2 * (k : ℚ) * u * u ≤ u := by
      have h1 := mul_le_mul_of_nonneg_right hk hu0
      simpa using h1
    have hmul := mul_le_mul_of_nonneg_right ih' (show (0 : ℚ) ≤ 1 + u by linarith)
    have hstep : (1 + 2 * (k : ℚ) * u) * (1 + u) ≤ 1 + 2 * ((k : ℚ) + 1) * u := by
      nlinarith
    rw [pow_succ]
    push_cast
    linarith

/-- The tree bound of `float32` at depth and node count at most `2^23`. -/
theorem errBound_relax (A : ℚ) (hA : 0 ≤ A) (D N : Nat) (hD : D ≤ 2 ^ 23) (hN : N ≤ 2 ^ 23) :
    Tree.errBound Format.binary32.u Format.binary32.eta D N A ≤
      (D : ℚ) * 2 ^ (-23 : ℤ) * A + 2 ^ (-126 : ℤ) := by
  rw [Format.binary32_u, Format.binary32_eta]
  have h24 : (2 : ℚ) ^ (-24 : ℤ) = 1 / 2 ^ 24 := by norm_num
  have h23 : (2 : ℚ) ^ (-23 : ℤ) = 1 / 2 ^ 23 := by norm_num
  have h126 : (2 : ℚ) ^ (-126 : ℤ) = 1 / 2 ^ 126 := by norm_num
  have h150 : (2 : ℚ) ^ (-150 : ℤ) = 1 / 2 ^ 150 := by norm_num
  rw [h24, h23, h126, h150]
  unfold Tree.errBound
  have hDQ : (D : ℚ) ≤ 2 ^ 23 := by exact_mod_cast hD
  have hNQ : (N : ℚ) ≤ 2 ^ 23 := by exact_mod_cast hN
  have hu0 : (0 : ℚ) ≤ 1 / 2 ^ 24 := by norm_num
  have hm1 : 2 * (D : ℚ) * (1 / 2 ^ 24) ≤ 1 := by nlinarith
  have hpow := one_add_pow_le (1 / 2 ^ 24) hu0 D hm1
  have hG : ((1 : ℚ) + 1 / 2 ^ 24) ^ D ≤ 2 := by linarith
  have hterm : ((1 + 1 / 2 ^ 24) ^ D - 1) * A ≤ (D : ℚ) * (1 / 2 ^ 23) * A := by
    have hle : (1 + 1 / 2 ^ 24) ^ D - 1 ≤ (D : ℚ) * (1 / 2 ^ 23) := by nlinarith
    exact mul_le_mul_of_nonneg_right hle hA
  have hNG : (N : ℚ) * (1 + 1 / 2 ^ 24) ^ D ≤ 2 ^ 23 * 2 :=
    mul_le_mul hNQ hG (by positivity) (by positivity)
  have heta : 1 / 2 ^ 150 * (N : ℚ) * (1 + 1 / 2 ^ 24) ^ D ≤ 1 / 2 ^ 126 := by
    have h1 : 1 / 2 ^ 150 * (N : ℚ) * (1 + 1 / 2 ^ 24) ^ D
        = 1 / 2 ^ 150 * ((N : ℚ) * (1 + 1 / 2 ^ 24) ^ D) := by ring
    rw [h1]
    calc 1 / 2 ^ 150 * ((N : ℚ) * (1 + 1 / 2 ^ 24) ^ D)
        ≤ 1 / 2 ^ 150 * (2 ^ 23 * 2) := mul_le_mul_of_nonneg_left hNG (by norm_num)
      _ = 1 / 2 ^ 126 := by norm_num
  linarith

/-- **A tree of `float32` additions** of depth and node count at most `2^23` over finite leaves
whose magnitudes sum to at most `2^126`: finite, within `D·2^-23·A + 2^-126` of the exact sum. -/
theorem tree_err {x : Nat → F32} {t : Tree} {r : F32} (h : t.Eval (AddRel false) x r)
    (hx : ∀ q ∈ t.leaves, (x q).isFinite = true)
    (hA : Tree.absSumOf FloatV.toRat x t ≤ 2 ^ 126) (hD : t.depth ≤ 2 ^ 23)
    (hN : t.nodes ≤ 2 ^ 23) :
    r.isFinite = true ∧
      |r.toRat - Tree.sumOf FloatV.toRat x t| ≤
        (t.depth : ℚ) * 2 ^ (-23 : ℤ) * Tree.absSumOf FloatV.toRat x t + 2 ^ (-126 : ℤ) := by
  have hA0 := Tree.absSumOf_nonneg FloatV.toRat x t
  have hrel := errBound_relax _ hA0 t.depth t.nodes hD hN
  have hM : Tree.absSumOf FloatV.toRat x t +
      Tree.errBound Format.binary32.u Format.binary32.eta t.depth t.nodes
        (Tree.absSumOf FloatV.toRat x t) ≤ Format.binary32.maxVal := by
    have hDQ : (t.depth : ℚ) ≤ 2 ^ 23 := by exact_mod_cast hD
    have h23 : (2 : ℚ) ^ (-23 : ℤ) = 1 / 2 ^ 23 := by norm_num
    have h126 : (2 : ℚ) ^ (-126 : ℤ) = 1 / 2 ^ 126 := by norm_num
    rw [h23, h126] at hrel
    have hq : (t.depth : ℚ) * (1 / 2 ^ 23) ≤ 1 := by nlinarith
    have hstep : (t.depth : ℚ) * (1 / 2 ^ 23) * Tree.absSumOf FloatV.toRat x t ≤
        1 * Tree.absSumOf FloatV.toRat x t := mul_le_mul_of_nonneg_right hq hA0
    rw [Format.binary32_maxVal]
    have hnum : (2 : ℚ) ^ 126 + 2 ^ 126 + 1 / 2 ^ 126 ≤ (2 ^ 24 - 1) * 2 ^ 104 := by norm_num
    linarith
  obtain ⟨hfin, herr⟩ := sum_err Format.binary32_regular x h hx hM
  exact ⟨hfin, herr.trans hrel⟩

/-- `tree_err` on `toReal`. -/
theorem tree_err_real {x : Nat → F32} {t : Tree} {r : F32} (h : t.Eval (AddRel false) x r)
    (hx : ∀ q ∈ t.leaves, (x q).isFinite = true)
    (hA : ((Tree.absSumOf FloatV.toRat x t : ℚ) : ℝ) ≤ 2 ^ 126) (hD : t.depth ≤ 2 ^ 23)
    (hN : t.nodes ≤ 2 ^ 23) :
    r.isFinite = true ∧
      |r.toReal - ((Tree.sumOf FloatV.toRat x t : ℚ) : ℝ)| ≤
        (t.depth : ℝ) * 2 ^ (-23 : ℤ) * ((Tree.absSumOf FloatV.toRat x t : ℚ) : ℝ) + 2 ^ (-126 : ℤ) := by
  obtain ⟨hf, he⟩ := tree_err h hx (by exact_mod_cast hA) hD hN
  refine ⟨hf, ?_⟩
  have he' : ((|r.toRat - Tree.sumOf FloatV.toRat x t| : ℚ) : ℝ) ≤
      (((t.depth : ℚ) * 2 ^ (-23 : ℤ) * Tree.absSumOf FloatV.toRat x t + 2 ^ (-126 : ℤ) : ℚ) : ℝ) := by
    exact_mod_cast he
  push_cast at he'
  unfold FloatV.toReal
  exact he'

/-- A `float32` conversion of a Python float is finite only if the double is. -/
theorem hostF32_finite {c : F64} (h : (FloatV.hostF32 c).isFinite = true) : c.isFinite = true := by
  by_contra hc
  have hc' : c.isFinite = false := by simpa using hc
  unfold FloatV.hostF32 at h
  by_cases hn : c.isNaN = true
  · rw [ite_eq_left hn] at h
    unfold FloatV.nanNarrow FloatV.qNaN at h
    rw [FloatV.isFinite_ofPat (Format.setSign_lt _ _), Format.isFinite_setSign] at h
    generalize (Format.binary64.fracField c.pat / 2 ^ (Format.binary64.m - Format.binary32.m)) = w at h
    have hlt : w % 2 ^ (Format.binary32.m - 1) < 2 ^ 22 := by
      have := Nat.mod_lt w (show 0 < 2 ^ (Format.binary32.m - 1) by positivity)
      simpa [Format.binary32] using this
    generalize w % 2 ^ (Format.binary32.m - 1) = u at h hlt
    simp only [Format.isFinite, Format.isNaN, Format.isInf, Format.expField, Format.fracField,
      Format.mag, Format.signBit, Format.infMag, Format.binary32] at h
    simp at h
    omega
  · rw [ite_eq_right hn] at h
    rw [FloatV.isFinite_cvt_of_not_isFinite Format.binary32_std hc'] at h
    exact absurd h (by decide)

/-- **An output element** computed along a tree of depth at most `depth` (and at most `2^23`
nodes), whose leaves give `refsum` and `abssum` and are finite when the element is in range, and
then scaled (or not) as the kernel does, is `Good`. -/
theorem good_of_tree {d : Inst} {V : Vals d} {n p h : Nat} {x : Nat → F32} {t : Tree} {r v : F32}
    (hE : t.Eval (AddRel false) x r)
    (hx : inrange d V.s V.cu n p h → ∀ q ∈ t.leaves, (x q).isFinite = true)
    (hS : ((Tree.sumOf FloatV.toRat x t : ℚ) : ℝ) = refsum d V.s V.cu n p h)
    (hAs : ((Tree.absSumOf FloatV.toRat x t : ℚ) : ℝ) = abssum d V.s V.cu n p h)
    (hD : (t.depth : ℤ) ≤ depth d V.cu n p) (hD23 : depth d V.cu n p ≤ 2 ^ 23)
    (hN : t.nodes ≤ 2 ^ 23)
    (hv : if d.hasScale then FloatV.NaNEq (FloatV.mul r (sigma32 d)) v else v = r) :
    Good d V n p h v := by
  intro hIR
  have hs32 : sig32_ok d := fun hs => (hIR.2 hs).1 hs
  have hsok : sig_ok d := fun hs => hostF32_finite (hs32 hs)
  suffices key : v.isFinite = true ∧
      |v.toReal - sig d * refsum d V.s V.cu n p h| ≤ tol d V.s V.cu n p h from
    ⟨key.1, key.1, hsok, hIR.1.1, ⟨hs32, hIR.1.2.1, hsok⟩, key.2⟩
  have hA126 : abssum d V.s V.cu n p h ≤ 2 ^ 126 := by
    have h1 := hIR.1.2.2
    simpa only [Nat.cast_pow, Nat.cast_ofNat] using h1
  have hA0 : 0 ≤ abssum d V.s V.cu n p h := by
    unfold abssum; exact Finset.sum_nonneg (fun q _ => abs_nonneg _)
  have hD2 : t.depth ≤ 2 ^ 23 := by
    have := le_trans hD hD23
    exact_mod_cast this
  obtain ⟨hrf, hre⟩ := tree_err_real hE (hx hIR) (by rw [hAs]; exact hA126) hD2 hN
  rw [hS, hAs] at hre
  set A := abssum d V.s V.cu n p h with hAdef
  set S := refsum d V.s V.cu n p h with hSdef
  have hSA : |S| ≤ A := by
    rw [← hS, ← hAs]
    have h1 := Tree.abs_sumOf_le FloatV.toRat x t
    exact_mod_cast h1
  obtain ⟨D, hDdef⟩ : ∃ D : ℝ, D = ((depth d V.cu n p : ℤ) : ℝ) := ⟨_, rfl⟩
  have hDQ : (t.depth : ℝ) ≤ D := by rw [hDdef]; exact_mod_cast hD
  have hD23Q : D ≤ 2 ^ 23 := by rw [hDdef]; exact_mod_cast hD23
  have hcast : (((depth d V.cu n p + 1 : ℤ)) : ℝ) = D + 1 := by rw [hDdef]; push_cast; ring
  have h23 : (2 : ℝ) ^ (-23 : ℤ) = 1 / 2 ^ 23 := by norm_num
  have h126 : (2 : ℝ) ^ (-126 : ℤ) = 1 / 2 ^ 126 := by norm_num
  have h125 : (2 : ℝ) ^ (-125 : ℤ) = 1 / 2 ^ 125 := by norm_num
  rw [h23, h126] at hre
  -- the tree's error, relaxed to `depth`
  have hE1 : |r.toReal - S| ≤ D * (1 / 2 ^ 23) * A + 1 / 2 ^ 126 := by
    have : (t.depth : ℝ) * (1 / 2 ^ 23) * A ≤ D * (1 / 2 ^ 23) * A := by
      apply mul_le_mul_of_nonneg_right _ hA0
      exact mul_le_mul_of_nonneg_right hDQ (by norm_num)
    linarith
  by_cases hs : d.hasScale = true
  · rw [ite_eq_left hs] at hv
    have hsig32 : sig32 d = (sigma32 d).toReal := by rw [sig32, ite_eq_left hs]
    have hσf : (sigma32 d).isFinite = true := hs32 hs
    have hσA : |(sigma32 d).toReal| * A ≤ 2 ^ 126 := by
      have h1 := (hIR.2 hs).2.2
      rw [hsig32] at h1
      simpa only [Nat.cast_pow, Nat.cast_ofNat] using h1
    set σ := (sigma32 d).toReal with hσdef
    have hσ0 : (0 : ℝ) ≤ |σ| := abs_nonneg _
    have hσmax : |σ| ≤ (2 ^ 24 - 1) * 2 ^ 104 := by
      have h1 := FloatV.abs_toReal_le_maxVal Format.binary32_regular hσf
      rw [Format.binary32_maxVal_real] at h1
      exact h1
    have hdA : D * (1 / 2 ^ 23) * A ≤ A := by
      have hq : D * (1 / 2 ^ 23) ≤ 1 := by nlinarith
      nlinarith
    have hrle : |r.toReal| ≤ 2 * A + 1 / 2 ^ 126 := by
      have h := abs_add_le (r.toReal - S) S
      rw [sub_add_cancel] at h
      linarith
    have hmax : |r.toReal * σ| ≤ (Format.binary32.maxVal : ℝ) := by
      rw [abs_mul, Format.binary32_maxVal_real]
      have h1 : |r.toReal| * |σ| ≤ (2 * A + 1 / 2 ^ 126) * |σ| :=
        mul_le_mul_of_nonneg_right hrle hσ0
      have h2 : (1 / 2 ^ 126 : ℝ) * |σ| ≤ 4 := by
        have := mul_le_mul_of_nonneg_left hσmax (by norm_num : (0 : ℝ) ≤ 1 / 2 ^ 126)
        have hnum : (1 / 2 ^ 126 : ℝ) * ((2 ^ 24 - 1) * 2 ^ 104) ≤ 4 := by norm_num
        linarith
      have h3 : A * |σ| ≤ 2 ^ 126 := by rw [mul_comm]; exact hσA
      have hnum : (2 : ℝ) * 2 ^ 126 + 4 ≤ (2 ^ 24 - 1) * 2 ^ 104 := by norm_num
      nlinarith
    obtain ⟨hwfin, hwerr⟩ :=
      FloatV.mul_err_real (f := Format.binary32) Format.binary32_regular hrf hσf hmax
    have hweq : v = FloatV.mul r (sigma32 d) := hv.eq (FloatV.isFinite_iff.mp hwfin).1
    rw [Format.binary32_u_real, Format.binary32_eta_real] at hwerr
    have h24 : (2 : ℝ) ^ (-24 : ℤ) = 1 / 2 ^ 24 := by norm_num
    have h150 : (2 : ℝ) ^ (-150 : ℤ) = 1 / 2 ^ 150 := by norm_num
    rw [h24, h150] at hwerr
    refine ⟨by rw [hweq]; exact hwfin, ?_⟩
    rw [hweq]
    unfold tol
    rw [hsig32, hcast, h23, h125, ← hAdef]
    -- the triangle inequality over the product's rounding, the tree, and the scale
    have htri : |(FloatV.mul r (sigma32 d)).toReal - sig d * S| ≤
        |(FloatV.mul r (sigma32 d)).toReal - r.toReal * σ| + |σ| * |r.toReal - S| +
          |sig d - σ| * A := by
      have h1 := abs_add_le ((FloatV.mul r (sigma32 d)).toReal - r.toReal * σ)
        ((r.toReal * σ - σ * S) + (σ * S - sig d * S))
      have h2 := abs_add_le (r.toReal * σ - σ * S) (σ * S - sig d * S)
      have hc : ((FloatV.mul r (sigma32 d)).toReal - r.toReal * σ) +
          ((r.toReal * σ - σ * S) + (σ * S - sig d * S)) =
          (FloatV.mul r (sigma32 d)).toReal - sig d * S := by ring
      rw [hc] at h1
      have h3 : |r.toReal * σ - σ * S| = |σ| * |r.toReal - S| := by
        rw [show r.toReal * σ - σ * S = σ * (r.toReal - S) by ring, abs_mul]
      have h4 : |σ * S - sig d * S| ≤ |sig d - σ| * A := by
        rw [show σ * S - sig d * S = (σ - sig d) * S by ring, abs_mul, abs_sub_comm σ (sig d)]
        exact mul_le_mul_of_nonneg_left hSA (abs_nonneg _)
      linarith
    have hrσ : |r.toReal * σ| ≤ (A + (D * (1 / 2 ^ 23) * A + 1 / 2 ^ 126)) * |σ| := by
      rw [abs_mul]
      apply mul_le_mul_of_nonneg_right _ hσ0
      have h := abs_add_le (r.toReal - S) S
      rw [sub_add_cancel] at h
      linarith
    have hb1 : |(FloatV.mul r (sigma32 d)).toReal - r.toReal * σ| ≤
        (A + (D * (1 / 2 ^ 23) * A + 1 / 2 ^ 126)) * |σ| * (1 / 2 ^ 24) +
          1 / 2 ^ 150 := by
      have := mul_le_mul_of_nonneg_right hrσ (by norm_num : (0 : ℝ) ≤ 1 / 2 ^ 24)
      linarith
    have hb2 : |σ| * |r.toReal - S| ≤
        |σ| * (D * (1 / 2 ^ 23) * A + 1 / 2 ^ 126) :=
      mul_le_mul_of_nonneg_left hE1 hσ0
    -- the relative part: `u·(1 + D·2^-23) + D·2^-23 ≤ (D + 1)·2^-23` for `D ≤ 2^23`
    have hrelA : (A + D * (1 / 2 ^ 23) * A) * |σ| * (1 / 2 ^ 24) +
        |σ| * (D * (1 / 2 ^ 23) * A) ≤
        (D + 1) * (1 / 2 ^ 23) * (|σ| * A) := by
      have hσA0 : 0 ≤ |σ| * A := mul_nonneg hσ0 hA0
      have hq : (1 + D * (1 / 2 ^ 23)) * (1 / 2 ^ 24) ≤ 1 / 2 ^ 23 := by
        nlinarith
      have e1 : (A + D * (1 / 2 ^ 23) * A) * |σ| * (1 / 2 ^ 24) +
          |σ| * (D * (1 / 2 ^ 23) * A) =
          ((1 + D * (1 / 2 ^ 23)) * (1 / 2 ^ 24)) * (|σ| * A) +
            D * (1 / 2 ^ 23) * (|σ| * A) := by ring
      have e2 : (D + 1) * (1 / 2 ^ 23) * (|σ| * A) =
          (1 / 2 ^ 23) * (|σ| * A) + D * (1 / 2 ^ 23) * (|σ| * A) := by ring
      rw [e1, e2]
      have := mul_le_mul_of_nonneg_right hq hσA0
      linarith
    -- the absolute part
    have hrelB : (1 / 2 ^ 126 : ℝ) * |σ| * (1 / 2 ^ 24) + 1 / 2 ^ 150 + |σ| * (1 / 2 ^ 126) ≤
        1 / 2 ^ 125 * (1 + |σ|) := by nlinarith
    nlinarith [htri, hb1, hb2, hrelA, hrelB]
  · rw [ite_eq_right hs] at hv
    subst hv
    have hsig : sig d = 1 := by rw [sig, ite_eq_right hs]
    have hsig32 : sig32 d = 1 := by rw [sig32, ite_eq_right hs]
    refine ⟨hrf, ?_⟩
    unfold tol
    rw [hsig, hsig32, one_mul, ← hAdef, hcast, h23, h125]
    have : D * (1 / 2 ^ 23) * A ≤
        (D + 1) * (1 / 2 ^ 23) * (|(1 : ℝ)| * A) := by
      rw [abs_one, one_mul]
      have := mul_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 2 ^ 23) hA0
      nlinarith
    have h0 : |(1 : ℝ) - 1| * A = 0 := by simp
    have hpos : (1 / 2 ^ 126 : ℝ) ≤ 1 / 2 ^ 125 * (1 + |(1 : ℝ)|) := by norm_num
    linarith

end Claims.ChunkGlobalCumsum
