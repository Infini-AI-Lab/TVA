import Claim
import Proof.Clamp

/-!
# One element

`elem`: what the kernel's lane computes from an input `xb` and the scale `s` (each step as the
walk's rules give it) meets the five `ensure` clauses of the claim at that element (`ElemPost`).
The reciprocal `r = 1 / s` is the platform's (`Device.DivFull` bounds it); the store's conversion
into fp8 is the platform's too (`Device.CvtSatF32E4m3`: the saturating rounding).
-/
namespace Claims.Relu2Fp8Quant

open TVA FloatV

/-- The five `ensure` clauses at one element (input `xb`, scale `s`, output `o`), as `Ensures`
states them. -/
def ElemPost (xb : BF16) (s : F32) (o : F8E4) : Prop :=
  ((xb.isNaN = true) → (o.isNaN = true)) ∧
  ((¬(xb.isNaN = true)) → (o.isFinite = true)) ∧
  (((((FloatV.lt (FloatV.ofRat (0 : ℚ) : BF16) xb = true) ∧ (((FloatV.mul (xb.cvt : F32) (xb.cvt : F32)).cvt : BF16).isFinite = true)) ∧ (s.isFinite = true)) ∧ (s.isFinite = true ∧ (2 : ℝ) ^ (-126 : ℤ) ≤ |s.toReal|)) → (∃ r : F32, (r.isFinite = true ∧ s.isFinite = true ∧ |r.toReal - ((1 : ℝ) / (s.toReal))| ≤ (((2 : ℝ) ^ (-22 : ℤ)) * (|(1 : ℝ) / (s.toReal)|)) + ((2 : ℝ) ^ (-148 : ℤ))) ∧ (FloatV.NaNEq o (FloatV.cvtSat .rn (FloatV.mul (((FloatV.mul (xb.cvt : F32) (xb.cvt : F32)).cvt : BF16).cvt : F32) r) : F8E4)))) ∧
  (((((FloatV.lt (FloatV.ofRat (0 : ℚ) : BF16) xb = true) ∧ (((FloatV.mul (xb.cvt : F32) (xb.cvt : F32)).cvt : BF16) = FloatV.posInf ∨ ((FloatV.mul (xb.cvt : F32) (xb.cvt : F32)).cvt : BF16) = FloatV.negInf)) ∧ (s.isFinite = true)) ∧ (s.isFinite = true ∧ (2 : ℝ) ^ (-126 : ℤ) ≤ |s.toReal|)) → (o.bits.toNat = (if s.isFinite = true ∧ s.toReal > (0 : ℝ) then 126 else 254))) ∧
  ((((FloatV.le xb (FloatV.ofRat (0 : ℚ) : BF16) = true) ∧ (s.isFinite = true)) ∧ (s.isFinite = true ∧ (2 : ℝ) ^ (-126 : ℤ) ≤ |s.toReal|)) → (o.bits.toNat = (if s.isFinite = true ∧ s.toReal > (0 : ℝ) then 0 else 128)))

/-- `1` in `float32`. -/
def one32 : F32 := ofPat 0x3F800000

theorem one32_fin : one32.isFinite = true := by decide +kernel
theorem one32_val : one32.toRat = 1 := by decide +kernel
theorem f32_maxVal_lt : Format.binary32.maxVal < 2 ^ 128 := by decide +kernel

/-- **The reciprocal of a scale in the division's bound** is finite, within the bound, and has the
scale's sign (so it is not a zero). -/
theorem recip {P : Platform} (hP : Device P) {s r : F32} (hr : P.div .binary32 one32 s r)
    (hs : s.isFinite = true) (hs2 : (2 : ℝ) ^ (-126 : ℤ) ≤ |s.toReal|) :
    r.isFinite = true ∧
      |r.toReal - 1 / s.toReal| ≤ 2 ^ (-22 : ℤ) * |1 / s.toReal| + 2 ^ (-148 : ℤ) ∧
      (0 < s.toRat → 0 < r.toRat) ∧ (s.toRat < 0 → r.toRat < 0) := by
  have hs2q : (2 : ℚ) ^ (-126 : ℤ) ≤ |s.toRat| := by
    have : ((2 : ℚ) ^ (-126 : ℤ) : ℝ) ≤ ((|s.toRat| : ℚ) : ℝ) := by
      push_cast; exact hs2
    exact_mod_cast this
  have hs0 : s.toRat ≠ 0 := by
    intro h; rw [h, abs_zero] at hs2q; exact absurd hs2q (not_le.mpr (by positivity))
  have hspos : 0 < |s.toRat| := abs_pos.mpr hs0
  have hq : |one32.toRat / s.toRat| ≤ 2 ^ 126 := by
    rw [one32_val, abs_div, abs_one, div_le_iff₀ hspos]
    calc (1 : ℚ) = 2 ^ 126 * 2 ^ (-126 : ℤ) := by norm_num
      _ ≤ 2 ^ 126 * |s.toRat| := by gcongr
  obtain ⟨hrf, hb⟩ := hP.divFull one32 s r hr one32_fin hs hs0 (by exact_mod_cast hq)
  rw [one32_val] at hb
  have hmax : |s.toRat| < 2 ^ 128 :=
    lt_of_le_of_lt (abs_toRat_le_maxVal Format.binary32_regular hs) f32_maxVal_lt
  -- `|1/s| > 2^-128`, so the bound is below `|1/s|`
  have hinv : (2 : ℚ) ^ (-128 : ℤ) < |1 / s.toRat| := by
    rw [abs_div, abs_one, lt_div_iff₀ hspos]
    calc (2 : ℚ) ^ (-128 : ℤ) * |s.toRat| < 2 ^ (-128 : ℤ) * 2 ^ 128 := by gcongr
      _ = 1 := by norm_num
  have hlt : (2 : ℚ) ^ (-22 : ℤ) * |1 / s.toRat| + 2 ^ (-148 : ℤ) < |1 / s.toRat| := by
    have : (2 : ℚ) ^ (-148 : ℤ) < (1 - 2 ^ (-22 : ℤ)) * 2 ^ (-128 : ℤ) := by norm_num
    nlinarith
  refine ⟨hrf, ?_, ?_, ?_⟩
  · have : ((|r.toRat - 1 / s.toRat| : ℚ) : ℝ) ≤
        (((2 : ℚ) ^ (-22 : ℤ) * |1 / s.toRat| + 2 ^ (-148 : ℤ) : ℚ) : ℝ) := by exact_mod_cast hb
    push_cast at this
    simpa [FloatV.toReal_eq] using this
  · intro hpos
    have h1 : 0 < 1 / s.toRat := by positivity
    rw [abs_of_pos h1] at hlt hb
    have := (abs_le.mp hb).1
    linarith
  · intro hneg
    have h1 : 1 / s.toRat < 0 := by rw [one_div]; exact inv_lt_zero.mpr hneg
    rw [abs_of_neg h1] at hlt hb
    have := (abs_le.mp hb).2
    linarith

/-- `a < x` is false for a NaN `x`. -/
theorem lt_nan {f : Format} {a x : FloatV f} (hx : x.isNaN = true) : FloatV.lt a x = false := by
  unfold FloatV.lt Format.cmp
  have : f.isNaN x.pat = true := hx
  simp [this]

/-- `x <= a` is false for a NaN `x`. -/
theorem le_nan {f : Format} {a x : FloatV f} (hx : x.isNaN = true) : FloatV.le x a = false := by
  unfold FloatV.le Format.cmp
  have : f.isNaN x.pat = true := hx
  simp [this]

/-- ReLU of a positive value is the value. -/
theorem relu_pos {xf relu : F32} (h : MaxRel true xf (ofPat 0) relu) (hn : xf.isNaN = false)
    (hp : 0 < xf.toRat) : relu = xf := by
  have hz : (ofPat 0 : F32).isNaN = false := isNaN_ofPat_zero Format.binary32_regular
  have hv := h.toRat_eq_max hn hz
  rw [toRat_ofPat_zero, max_eq_left hp.le] at hv
  rcases h.mem hn hz with h1 | h1
  · exact h1
  · rw [h1, toRat_ofPat_zero] at hv; linarith

/-- ReLU of a value at most `0` is a zero. -/
theorem relu_nonpos {xf relu : F32} (h : MaxRel true xf (ofPat 0) relu) (hn : xf.isNaN = false)
    (hp : xf.toRat ≤ 0) : relu.isNaN = false ∧ relu.toRat = 0 := by
  have hz : (ofPat 0 : F32).isNaN = false := isNaN_ofPat_zero Format.binary32_regular
  exact ⟨isNaN_of_mem hn hz (h.mem hn hz), by rw [h.toRat_eq_max hn hz, toRat_ofPat_zero, max_eq_right hp]⟩

/-- A zero squared is `+0`. -/
theorem mul_zero_self {z : F32} (h0 : z.toRat = 0) : mul z z = ofPat 0 := by
  have hzero : Format.binary32.isZero z.pat = true := (Format.toRat_eq_zero_iff).mp h0
  have hfin : z.isFinite = true := by
    apply Format.isFinite_of_mag_le Format.binary32_regular
    unfold Format.isZero at hzero; simp only [beq_iff_eq] at hzero; rw [hzero]; exact Nat.zero_le _
  unfold FloatV.mul; rw [Format.mul_of_finite .rn hfin hfin]
  have : Format.binary32.toRat z.pat * Format.binary32.toRat z.pat = 0 := by
    rw [show Format.binary32.toRat z.pat = z.toRat from rfl, h0]; ring
  rw [this, Format.roundRat_zero, bne_self_eq_false]
  rfl

/-- `+0 · r` for a finite `r`: the zero of `r`'s sign. -/
theorem mul_zero_left {r : F32} (hr : r.isFinite = true) :
    mul (ofPat 0 : F32) r = ofPat (Format.binary32.setSign r.sign 0) := by
  unfold FloatV.mul
  rw [pat_ofPat (by decide), Format.mul_of_finite .rn (by decide +kernel) hr,
    show Format.binary32.toRat 0 = 0 by decide +kernel, zero_mul, Format.roundRat_zero]
  have : Format.binary32.sign 0 = false := by decide +kernel
  rw [this, Bool.false_bne]; rfl

/-- `+∞ · r` for a finite nonzero `r`: the infinity of `r`'s sign. -/
theorem mul_posInf {r : F32} (hr : r.isFinite = true) (hr0 : r.isZero = false) :
    mul (posInf : F32) r = ofPat (Format.binary32.infPat r.sign) := by
  unfold FloatV.mul Format.mul
  have h1 : Format.binary32.isNaN (posInf : F32).pat = false := by decide +kernel
  have h2 : Format.binary32.isInf (posInf : F32).pat = true := by decide +kernel
  have h3 : Format.binary32.isZero (posInf : F32).pat = false := by decide +kernel
  have h4 : Format.binary32.sign (posInf : F32).pat = false := by decide +kernel
  obtain ⟨hrn, -⟩ := isFinite_iff.mp hr
  have hrn' : Format.binary32.isNaN r.pat = false := hrn
  have hr0' : Format.binary32.isZero r.pat = false := hr0
  simp only [h1, h2, h3, h4, hrn', hr0', Bool.or_false, Bool.false_eq_true,
    ite_false, ite_true, Bool.true_or, Bool.false_bne]
  rfl

/-- A square of a nonzero non-NaN value is not negative (its sign bit is clear). -/
theorem mul_self_sign {x : F32} (hx : x.isNaN = false) (hx0 : x.isZero = false) :
    (mul x x).sign = false := by
  unfold FloatV.mul Format.mul
  have hx' : Format.binary32.isNaN x.pat = false := hx
  have hx0' : Format.binary32.isZero x.pat = false := hx0
  simp only [hx', hx0', Bool.or_self, Bool.false_eq_true, ite_false, bne_self_eq_false]
  split_ifs with h1
  · obtain ⟨hlt, -, hsg⟩ := infPat_ok (f := Format.binary32) rfl false
    rw [FloatV.sign, pat_ofPat hlt, hsg]
  · obtain ⟨hlt, -, hsg⟩ := roundRat_ok Format.binary32_regular rfl false
      (Format.binary32.toRat x.pat * Format.binary32.toRat x.pat)
    rw [FloatV.sign, pat_ofPat hlt, hsg]
    split_ifs with h0
    · rfl
    · simp only [decide_eq_false_iff_not, not_lt]; exact mul_self_nonneg _

/-- **The scale's sign is the reciprocal's sign bit.** -/
theorem scond {s r : F32} (hs : s.isFinite = true) (hs0 : s.toRat ≠ 0)
    (hrpos : 0 < s.toRat → 0 < r.toRat) (hrneg : s.toRat < 0 → r.toRat < 0) :
    (s.isFinite = true ∧ s.toReal > (0 : ℝ)) ↔ r.sign = false := by
  constructor
  · rintro ⟨-, h⟩
    have : 0 < s.toRat := by rw [FloatV.toReal_eq] at h; exact_mod_cast h
    exact sign_of_toRat_pos (f := Format.binary32) (hrpos this)
  · intro h
    refine ⟨hs, ?_⟩
    rcases lt_or_gt_of_ne hs0 with hn | hp
    · have := sign_of_toRat_neg (f := Format.binary32) (hrneg hn)
      change r.sign = true at this
      rw [h] at this; cases this
    · rw [FloatV.toReal_eq]; exact_mod_cast hp

/-- **One element**: the lane's steps (as the walk's rules give them) meet the five clauses. -/
theorem elem {P : Platform} (hP : Device P) {xb : BF16} {s : F32} {o : F8E4}
    {xf relu t5 act r q t11 q2 : F32} {t6 : BF16}
    (hxf : NaNEq (cvtWith .rn xb) xf) (hrelu : MaxRel true xf (ofPat 0) relu)
    (h5 : NaNEq (mul relu relu) t5) (h6 : NaNEq (cvtWith .rn t5) t6)
    (h7 : NaNEq (cvtWith .rn t6) act) (hr : P.div .binary32 one32 s r) (hq : NaNEq (mul act r) q)
    (h11 : MaxRel false q c448 t11) (h12 : MaxRel true t11 cm448 q2)
    (ho : P.cvt .binary32 .e4m3 .rn (if FloatV.ne xf xf then xf else q2) o) :
    ElemPost xb s o := by
  have hsat := hP.cvtSatF32E4m3 _ _ ho
  rw [cvtWith_rn] at hxf h6 h7
  rw [V.ne_self] at hsat
  cases hxn : xb.isNaN
  · -- an input that is not NaN
    obtain ⟨hcn, hcv⟩ := V.cvt_bf16 hxn
    have hxf' : xf = cvt xb := hxf.eq hcn
    subst hxf'
    rw [hcn] at hsat
    simp only [Bool.false_eq_true, ite_false] at hsat
    obtain ⟨-, hq2f, -⟩ := clamp_sat h11 h12
    have hcf : (cvtSat .rn q2 : F8E4).isFinite = true := (cvtSat_rn_err Format.e4m3_regular hq2f).1
    have ho' : o = cvtSat .rn q2 := hsat.eq_of_isFinite hcf
    have hz0 : (ofPat 0 : BF16).isNaN = false := isNaN_ofPat_zero Format.bfloat16_regular
    refine ⟨(fun h => by rw [hxn] at h; cases h), (fun _ => by rw [ho']; exact hcf), ?_, ?_, ?_⟩
    · -- `pos`
      rintro ⟨⟨⟨hlt, hBf⟩, hsf⟩, -, hs2⟩
      obtain ⟨hrf, hrb, -, -⟩ := recip hP hr hsf hs2
      have hx0 : 0 < xb.toRat := by
        rw [ofRat_zero] at hlt
        have := (lt_iff hz0 hxn).mp hlt
        rwa [toRat_ofPat_zero] at this
      have hrelu' : relu = cvt xb := relu_pos hrelu hcn (by rw [hcv]; exact hx0)
      subst hrelu'
      have hxz : (cvt xb : F32).isZero = false := by
        cases h : (cvt xb : F32).isZero
        · rfl
        · have := toRat_of_isZero (x := (cvt xb : F32)) h; rw [hcv] at this; linarith
      have hmn : (mul (cvt xb : F32) (cvt xb)).isNaN = false :=
        V.mul_not_nan Format.binary32_regular rfl hcn hcn (by simp [hxz])
      have ht5 : t5 = mul (cvt xb) (cvt xb) := h5.eq hmn
      subst ht5
      have ht6 := h6.eq_of_isFinite hBf
      subst ht6
      obtain ⟨hAf, -, -⟩ := cvt_bf16_f32_exact hBf
      have hact := h7.eq_of_isFinite hAf
      subst hact
      obtain ⟨hAn, hAi⟩ := isFinite_iff.mp hAf
      obtain ⟨hrn, hri⟩ := isFinite_iff.mp hrf
      have hmq : (mul (cvt (cvt (mul (cvt xb : F32) (cvt xb)) : BF16) : F32) r).isNaN = false :=
        V.mul_not_nan Format.binary32_regular rfl hAn hrn (by simp [hAi, hri])
      have hq' := hq.eq hmq
      subst hq'
      refine ⟨r, ⟨hrf, hsf, hrb⟩, ?_⟩
      rw [ho', clamp_eq hmq h11 h12]
      exact NaNEq.refl _
    · -- `big`
      rintro ⟨⟨⟨hlt, hB⟩, hsf⟩, -, hs2⟩
      obtain ⟨hrf, -, hrpos, hrneg⟩ := recip hP hr hsf hs2
      have hs0 : s.toRat ≠ 0 := by
        intro h; rw [FloatV.toReal_eq, h] at hs2; norm_num at hs2
      have hx0 : 0 < xb.toRat := by
        rw [ofRat_zero] at hlt
        have := (lt_iff hz0 hxn).mp hlt
        rwa [toRat_ofPat_zero] at this
      have hrelu' : relu = cvt xb := relu_pos hrelu hcn (by rw [hcv]; exact hx0)
      subst hrelu'
      have hxz : (cvt xb : F32).isZero = false := by
        cases h : (cvt xb : F32).isZero
        · rfl
        · have := toRat_of_isZero (x := (cvt xb : F32)) h; rw [hcv] at this; linarith
      have hmn : (mul (cvt xb : F32) (cvt xb)).isNaN = false :=
        V.mul_not_nan Format.binary32_regular rfl hcn hcn (by simp [hxz])
      have ht5 : t5 = mul (cvt xb) (cvt xb) := h5.eq hmn
      subst ht5
      have hsg : (cvt (mul (cvt xb : F32) (cvt xb)) : BF16).sign = false := by
        rw [(V.cvt_ok Format.bfloat16_regular rfl hmn).2]; exact mul_self_sign hcn hxz
      have hBp : (cvt (mul (cvt xb : F32) (cvt xb)) : BF16) = posInf := by
        rcases hB with h | h
        · exact h
        · rw [h] at hsg; exact absurd hsg (by decide +kernel)
      rw [hBp] at h6
      have ht6 := h6.eq (by decide +kernel)
      subst ht6
      rw [show (cvt (posInf : BF16) : F32) = posInf by decide +kernel] at h7
      have hact := h7.eq (by decide +kernel)
      subst hact
      have hrz : r.isZero = false := by
        cases h : r.isZero
        · rfl
        · have := toRat_of_isZero (x := r) h
          rcases lt_or_gt_of_ne hs0 with hn | hp
          · have := hrneg hn; linarith
          · have := hrpos hp; linarith
      rw [mul_posInf hrf hrz] at hq
      have hc := scond hsf hs0 hrpos hrneg
      rw [ho']
      cases hb : r.sign
      · rw [hb] at hq
        have hq' := hq.eq (by decide +kernel)
        subst hq'
        rw [clamp_eq (by decide +kernel) h11 h12, if_pos (hc.mpr hb)]
        decide +kernel
      · rw [hb] at hq
        have hq' := hq.eq (by decide +kernel)
        subst hq'
        rw [clamp_eq (by decide +kernel) h11 h12, if_neg (fun h => by rw [hc.mp h] at hb; cases hb)]
        decide +kernel
    · -- `nonpos`
      rintro ⟨⟨hle, hsf⟩, -, hs2⟩
      obtain ⟨hrf, -, hrpos, hrneg⟩ := recip hP hr hsf hs2
      have hs0 : s.toRat ≠ 0 := by
        intro h; rw [FloatV.toReal_eq, h] at hs2; norm_num at hs2
      have hx0 : xb.toRat ≤ 0 := by
        rw [ofRat_zero] at hle
        have := (le_iff hxn hz0).mp hle
        rwa [toRat_ofPat_zero] at this
      obtain ⟨-, hrv⟩ := relu_nonpos hrelu hcn (by rw [hcv]; exact hx0)
      rw [mul_zero_self hrv] at h5
      have ht5 := h5.eq (isNaN_ofPat_zero Format.binary32_regular)
      subst ht5
      rw [cvt_ofPat_zero Format.binary32_regular] at h6
      have ht6 := h6.eq (isNaN_ofPat_zero Format.bfloat16_regular)
      subst ht6
      rw [cvt_ofPat_zero Format.bfloat16_regular] at h7
      have hact := h7.eq (isNaN_ofPat_zero Format.binary32_regular)
      subst hact
      rw [mul_zero_left hrf] at hq
      have hc := scond hsf hs0 hrpos hrneg
      rw [ho']
      cases hb : r.sign
      · rw [hb] at hq
        have hq' := hq.eq (by decide +kernel)
        subst hq'
        rw [clamp_eq (by decide +kernel) h11 h12, if_pos (hc.mpr hb)]
        decide +kernel
      · rw [hb] at hq
        have hq' := hq.eq (by decide +kernel)
        subst hq'
        rw [clamp_eq (by decide +kernel) h11 h12, if_neg (fun h => by rw [hc.mp h] at hb; cases hb)]
        decide +kernel
  · -- a NaN input
    have hxfn : xf.isNaN = true := by rw [← hxf.isNaN_eq]; exact V.cvt_nan_f32 hxn
    rw [hxfn] at hsat
    simp only [ite_true] at hsat
    have hon : o.isNaN = true := by rw [← hsat.isNaN_eq]; exact V.cvtSat_nan hxfn
    refine ⟨(fun _ => hon), (fun h => absurd hxn h), (fun h => ?_), (fun h => ?_), (fun h => ?_)⟩
    · rw [lt_nan hxn] at h; cases h.1.1.1
    · rw [lt_nan hxn] at h; cases h.1.1.1
    · rw [le_nan hxn] at h; cases h.1.1

end Claims.Relu2Fp8Quant
