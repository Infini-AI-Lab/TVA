import Proof.Pat

/-!
# The clamp to `[-448, 448]` and the conversion into fp8

The kernel clamps the quotient `q` with `tl.minimum(q, 448)` then `tl.maximum(·, -448)` before the
store converts it into `float8e4nv`. Whatever `q` is (a NaN included), the clamped value is a
finite `float32` in `[-448, 448]` (`clamp_sat`); for a `q` that is not NaN, its saturating
conversion is that of `q` itself (`clamp_eq`): the conversion saturates at `±448` anyway.
-/
namespace Claims.Relu2Fp8Quant

open TVA FloatV

/-- `448` in `float32`. -/
def c448 : F32 := ofPat 0x43E00000
/-- `-448` in `float32`. -/
def cm448 : F32 := ofPat 0xC3E00000

theorem lit_448 : (litF32 (ofPat 0x407C000000000000) : F32) = c448 := by decide +kernel
theorem lit_m448 : (litF32 (ofPat 0xC07C000000000000) : F32) = cm448 := by decide +kernel
theorem lit_one : (litF32 (ofPat 0x3FF0000000000000) : F32) = ofPat 0x3F800000 := by decide +kernel

theorem c448_nan : c448.isNaN = false := by decide +kernel
theorem cm448_nan : cm448.isNaN = false := by decide +kernel
theorem c448_val : c448.toRat = 448 := by decide +kernel
theorem cm448_val : cm448.toRat = -448 := by decide +kernel
theorem c448_zero : c448.isZero = false := by decide +kernel
theorem e4m3_maxVal : Format.e4m3.maxVal = 448 := by decide +kernel
theorem f32_maxVal_ge : (448 : ℚ) ≤ Format.binary32.maxVal := by decide +kernel
theorem cvtSat_c448 : (cvtSat .rn c448 : F8E4).toRat = 448 := by decide +kernel
theorem cvtSat_cm448 : (cvtSat .rn cm448 : F8E4).toRat = -448 := by decide +kernel

/-- **The clamp is a finite value in `[-448, 448]`**, whatever `q` is. -/
theorem clamp_sat {q t11 q2 : F32} (h11 : MaxRel false q c448 t11) (h12 : MaxRel true t11 cm448 q2) :
    q2.isNaN = false ∧ q2.isFinite = true ∧ |q2.toRat| ≤ 448 := by
  have ht : t11.isNaN = false ∧ t11.toRat ≤ 448 := by
    cases hq : q.isNaN
    · refine ⟨isNaN_of_mem hq c448_nan (h11.mem hq c448_nan), ?_⟩
      rw [h11.toRat_eq_min hq c448_nan, c448_val]; exact min_le_right _ _
    · rcases h11 with h | ⟨-, hz, -⟩
      · simp only [Bool.false_eq_true, ite_false] at h
        have hmin : FloatV.min q c448 = c448 := by
          unfold FloatV.min Format.minNum
          have hq' : Format.binary32.isNaN q.pat = true := hq
          have hc : Format.binary32.isNaN c448.pat = false := c448_nan
          rw [if_pos hq', hc]; exact ofPat_pat _
        rw [hmin] at h
        rw [h.eq c448_nan, c448_val]; exact ⟨c448_nan, le_refl _⟩
      · rw [c448_zero] at hz; cases hz
  have hn2 := isNaN_of_mem ht.1 cm448_nan (h12.mem ht.1 cm448_nan)
  have hv := h12.toRat_eq_max ht.1 cm448_nan
  rw [cm448_val] at hv
  have habs : |q2.toRat| ≤ 448 := by
    rw [hv, abs_le]
    exact ⟨le_trans (by norm_num) (le_max_right _ _), max_le ht.2 (by norm_num)⟩
  exact ⟨hn2, isFinite_of_abs_toRat_le_maxVal Format.binary32_regular (habs.trans f32_maxVal_ge), habs⟩

/-- A non-NaN value at least `448` converts (saturating) as `448` does. -/
theorem sat_hi {q : F32} (hq : q.isNaN = false) (h : 448 ≤ q.toRat) :
    (cvtSat .rn q : F8E4) = cvtSat .rn c448 := by
  have hv : (cvtSat .rn q : F8E4).toRat = 448 := by
    cases hf : q.isFinite
    · have hinf : q.isInf = true := by
        have := (isFinite_iff (x := q)).not.mp (by simp [hf])
        simp only [not_and, Bool.not_eq_false] at this; exact this hq
      have hs : q.sign = false := sign_of_toRat_pos (f := Format.binary32) (by
        show (0 : ℚ) < q.toRat; linarith)
      rw [(cvtSat_of_isInf Format.e4m3_regular .rn hinf).2, hs, e4m3_maxVal]; rfl
    · rcases h.lt_or_eq with h' | h'
      · have hg : Format.e4m3.maxVal < |q.toRat| := by
          rw [e4m3_maxVal, abs_of_pos (by linarith)]; exact h'
        rw [(cvtSat_of_gt Format.e4m3_regular .rn hf hg).2, e4m3_maxVal, if_neg (by linarith)]
      · rw [V.eq_of_toRat (x := q) (y := c448) (by rw [c448_val, h']) (by rw [← h']; norm_num)]
        exact cvtSat_c448
  exact V.eq_of_toRat (by rw [hv, cvtSat_c448]) (by rw [hv]; norm_num)

/-- A non-NaN value at most `-448` converts (saturating) as `-448` does. -/
theorem sat_lo {q : F32} (hq : q.isNaN = false) (h : q.toRat ≤ -448) :
    (cvtSat .rn q : F8E4) = cvtSat .rn cm448 := by
  have hv : (cvtSat .rn q : F8E4).toRat = -448 := by
    cases hf : q.isFinite
    · have hinf : q.isInf = true := by
        have := (isFinite_iff (x := q)).not.mp (by simp [hf])
        simp only [not_and, Bool.not_eq_false] at this; exact this hq
      have hs : q.sign = true := sign_of_toRat_neg (f := Format.binary32) (by
        show q.toRat < 0; linarith)
      rw [(cvtSat_of_isInf Format.e4m3_regular .rn hinf).2, hs, e4m3_maxVal]; rfl
    · rcases h.lt_or_eq with h' | h'
      · have hg : Format.e4m3.maxVal < |q.toRat| := by
          rw [e4m3_maxVal, abs_of_neg (by linarith)]; linarith
        rw [(cvtSat_of_gt Format.e4m3_regular .rn hf hg).2, e4m3_maxVal, if_pos (by linarith)]
      · rw [V.eq_of_toRat (x := q) (y := cm448) (by rw [cm448_val, h']) (by rw [h']; norm_num)]
        exact cvtSat_cm448
  exact V.eq_of_toRat (by rw [hv, cvtSat_cm448]) (by rw [hv]; norm_num)

/-- **For a non-NaN `q`, the clamp does not change the fp8 value**: the saturating conversion of
the clamped value is that of `q`. -/
theorem clamp_eq {q t11 q2 : F32} (hq : q.isNaN = false) (h11 : MaxRel false q c448 t11)
    (h12 : MaxRel true t11 cm448 q2) : (cvtSat .rn q2 : F8E4) = cvtSat .rn q := by
  have hm1 := h11.mem hq c448_nan
  have hv1 := h11.toRat_eq_min hq c448_nan
  have hn1 := isNaN_of_mem hq c448_nan hm1
  have hm2 := h12.mem hn1 cm448_nan
  have hv2 := h12.toRat_eq_max hn1 cm448_nan
  rw [c448_val] at hv1
  rw [cm448_val] at hv2
  rcases hm2 with rfl | rfl
  · rcases hm1 with rfl | rfl
    · rfl
    · rw [c448_val] at hv1
      exact (sat_hi hq (by
        by_contra hc; rw [min_eq_left (le_of_lt (not_le.mp hc))] at hv1; linarith)).symm
  · rw [cm448_val] at hv2
    have ht : t11.toRat ≤ -448 := by
      by_contra hc; rw [max_eq_left (le_of_lt (not_le.mp hc))] at hv2; linarith
    rcases hm1 with rfl | rfl
    · exact (sat_lo hq ht).symm
    · rw [c448_val] at ht; norm_num at ht

end Claims.Relu2Fp8Quant
