import Proof.Tile.Acc1
import Proof.Tile.Val
import Proof.Bridge

/-!
# From the loop's accumulator to `OutSpec`

The last step of a tile: the loop leaves, in lane `(x, y)`, a `float32` accumulator value
`S (2·stepsQ K)` whose partial-value sequence obeys the chunk laws (`Acc1.Steps`).  `Acc1.final`
bounds it by `tolQ`; `cvt` rounds it to `float16`.  This file turns that into the claim's
`OutSpec`, matching the row and column values of `OutSpec` with the ones the lanes read
(`vaOf`, `vbOf`).
-/

namespace Claims.MatmulE5m2

open TVA

/-! ## Agreement below `K` -/

/-- `prodV` only looks at the indices below `K`. -/
theorem prodV_congr {K : Nat} {va vb va' vb' : Nat → F8E5}
    (ha : ∀ k, k < K → va k = va' k) (hb : ∀ k, k < K → vb k = vb' k) :
    prodV va vb K = prodV va' vb' K := by
  funext e
  unfold prodV
  by_cases h : e < K
  · simp only [h, ite_true, ha e h, hb e h]
  · simp only [h, ite_false]

/-- `liftV` only looks at the indices below `K`. -/
theorem liftV_congr {K : Nat} {va vb va' vb' : Nat → F8E5}
    (ha : ∀ k, k < K → va k = va' k) (hb : ∀ k, k < K → vb k = vb' k) :
    liftV va vb K = liftV va' vb' K := by
  funext e
  unfold liftV
  by_cases h : e < K
  · simp only [h, ite_true, ha e h, hb e h]
  · simp only [h, ite_false]

/-- `dotSum` only looks at the indices below `K`. -/
theorem dotSum_congr {K : Nat} {va vb va' vb' : Nat → F8E5}
    (ha : ∀ k, k < K → va k = va' k) (hb : ∀ k, k < K → vb k = vb' k) :
    dotSum va vb K = dotSum va' vb' K := by
  unfold dotSum
  refine Finset.sum_congr rfl fun k hk => ?_
  rw [Finset.mem_range] at hk
  rw [ha k hk, hb k hk]

/-- `tolQ` only looks at the indices below `K`. -/
theorem tol_congr {K : Nat} {va vb va' vb' : Nat → F8E5}
    (ha : ∀ k, k < K → va k = va' k) (hb : ∀ k, k < K → vb k = vb' k) :
    tolQ va vb K = tolQ va' vb' K := by
  unfold tolQ
  rw [prodV_congr ha hb, liftV_congr ha hb]

/-! ## The lane's value meets `LaneOut` -/

/-- **The lane's contribution to `Post`.**  If the stored `float16` value `c` is the rounding of a
`float32` accumulator value `acc` that, when the row and column values the lane read are all finite,
has a partial-value sequence `S` obeying the chunk laws of the reduction, then `LaneOut` holds at the
lane's element of `c`: the finiteness of the row and the column is what `LaneOut` assumes, so the
sequence is promised only under it. -/
theorem laneOut_of_acc_cond {d : Inst} (hd : d.ok) {init : Mem} {p x y : Nat}
    (hx : ocm d p x < d.M) (hy : ocn d p y < d.N)
    {acc : F32} {c : F16}
    (hne : FloatV.NaNEq (FloatV.cvt acc) c)
    (hv : (∀ k, k < d.K → (vaOf d init p x k).isFinite = true) →
      (∀ k, k < d.K → (vbOf d init p y k).isFinite = true) →
      ∃ Sq : Nat → ℚ, Sq 0 = 0 ∧
        Steps (prodV (vaOf d init p x) (vbOf d init p y) d.K)
          (liftV (vaOf d init p x) (vbOf d init p y) d.K) Sq (2 * stepsQ d.K) ∧
        DType.val? .f32 acc = some (Sq (2 * stepsQ d.K))) :
    LaneOut d (pa d init) (pb d init) (ocm d p x) (ocn d p y) c := by
  have h128 : 128 ∣ d.K := Nat.dvd_of_mod_eq_zero hd.K_dim.1.2
  have hK64 : 64 ∣ d.K := (by norm_num : 64 ∣ 128).trans h128
  have ha : pa d init (ocm d p x) = vaOf d init p x := by
    funext k
    simp only [pa, vaOf, aOff, aIdx, om_eq hx]
  have hb : (fun k => pb d init k (ocn d p y)) = vbOf d init p y := by
    funext k
    simp only [pb, vbOf, bOff, bIdx, on_eq hy]
  intro hfin
  have hfinA : ∀ k, k < d.K → (vaOf d init p x k).isFinite = true := by
    intro k hk
    rw [← congrFun ha k]
    exact (hfin k hk).1
  have hfinB : ∀ k, k < d.K → (vbOf d init p y k).isFinite = true := by
    intro k hk
    have h := congrFun hb k
    rw [← h]
    exact (hfin k hk).2
  obtain ⟨Sq, hS0, hSteps, hval⟩ := hv hfinA hfinB
  obtain ⟨hfin32, hrat⟩ := DType.val?_f32.mp hval
  have hbound : |acc.toRat - dotSum (vaOf d init p x) (vbOf d init p y) d.K| ≤
      tolQ (vaOf d init p x) (vbOf d init p y) d.K := by
    rw [hrat]
    exact final hK64 hS0 hSteps
  -- the claim's real-valued `S` and `tol` are the casts of the rational ones
  have hSr : S d (pa d init) (pb d init) (ocm d p x) (ocn d p y) =
      ((dotSum (vaOf d init p x) (vbOf d init p y) d.K : ℚ) : ℝ) := by
    rw [S_eq, ha, hb]
  have htr : tol d (pa d init) (pb d init) (ocm d p x) (ocn d p y) =
      ((tolQ (vaOf d init p x) (vbOf d init p y) d.K : ℚ) : ℝ) := by
    rw [tol_eq, ha, hb]
  have hTok : tol_ok d (pa d init) (pb d init) (ocm d p x) (ocn d p y) := tol_ok_of hfin
  rw [hSr, htr]
  set D := dotSum (vaOf d init p x) (vbOf d init p y) d.K with hD
  set T := tolQ (vaOf d init p x) (vbOf d init p y) d.K with hT
  have hacc : acc.toReal = (acc.toRat : ℝ) := rfl
  refine ⟨acc, ⟨⟨hfin32, hfin32, hfin, hTok, ?_⟩, hne.symm⟩, ?_⟩
  · rw [hacc]
    exact_mod_cast hbound
  · rintro ⟨-, -, hroom⟩
    have hroomQ : |D| + T ≤ Format.binary16.maxVal := by exact_mod_cast hroom
    have hle : |acc.toRat| ≤ |D| + T := by
      have h1 := abs_add_le (acc.toRat - D) D
      have h2 : acc.toRat - D + D = acc.toRat := by ring
      rw [h2] at h1
      linarith
    have hmax : |acc.toRat| ≤ Format.binary16.maxVal := by linarith
    obtain ⟨hcfin, hcerr⟩ := FloatV.cvt_err (g := Format.binary16)
      Format.binary16_regular hfin32 hmax
    have hceq : c = FloatV.cvt acc :=
      hne.eq (FloatV.isFinite_iff.mp hcfin).1
    have hcfin' : c.isFinite = true := by rw [hceq]; exact hcfin
    refine ⟨hcfin', hcfin', hfin, hTok, ?_⟩
    have hu : (0 : ℚ) ≤ Format.binary16.u := le_of_lt Format.u_pos
    have hmul : |acc.toRat| * Format.binary16.u ≤ (|D| + T) * Format.binary16.u :=
      mul_le_mul_of_nonneg_right hle hu
    have htri : |c.toRat - D| ≤ |c.toRat - acc.toRat| + |acc.toRat - D| := by
      have h1 := abs_add_le (c.toRat - acc.toRat) (acc.toRat - D)
      have h2 : c.toRat - acc.toRat + (acc.toRat - D) = c.toRat - D := by ring
      rw [h2] at h1
      exact h1
    have hq : |c.toRat - D| ≤ T + (|D| + T) * Format.binary16.u + Format.binary16.eta := by
      rw [hceq] at htri ⊢
      linarith
    have hr : |(c.toRat : ℝ) - (D : ℝ)| ≤ (T : ℝ) + ((|D| : ℚ) + T : ℝ) * (Format.binary16.u : ℝ) +
        (Format.binary16.eta : ℝ) := by
      exact_mod_cast hq
    show |(c.toRat : ℝ) - (D : ℝ)| ≤ ((T : ℝ) + (|(D : ℝ)| + (T : ℝ)) * ((Format.binary16.u : ℚ) : ℝ)) +
        ((Format.binary16.eta : ℚ) : ℝ)
    rw [← Rat.cast_abs]
    linarith

end Claims.MatmulE5m2
