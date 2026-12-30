import Claim
import TVA.Proof
import TVA
import Proof.Vals

/-!
# Numerical tools

Elementary bounds on `Real.log`, a wide variant of `AddRel.err`, and the
conversion into `bfloat16` up to the overflow threshold (`Format.roundRat_rn_err_slack`).
-/

namespace Claims.MergeAttnStates

open TVA

/-! ## Real analysis -/

/-- **The mean value bound for `log`.** -/
theorem log_sub_le {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    |Real.log a - Real.log b| ≤ |a - b| / min a b := by
  rcases le_total a b with h | h
  · have hmin : min a b = a := min_eq_left h
    have hl : Real.log b - Real.log a ≤ (b - a) / a := by
      have h1 := Real.log_le_sub_one_of_pos (div_pos hb ha)
      rw [Real.log_div hb.ne' ha.ne'] at h1
      have he : b / a - 1 = (b - a) / a := by field_simp
      rwa [he] at h1
    have h1 : |Real.log a - Real.log b| = Real.log b - Real.log a := by
      rw [abs_of_nonpos (show Real.log a - Real.log b ≤ 0 by linarith [Real.log_le_log ha h])]
      ring
    have h2 : |a - b| = b - a := by
      rw [abs_of_nonpos (show a - b ≤ 0 by linarith)]; ring
    rw [hmin, h1, h2]
    exact hl
  · have hmin : min a b = b := min_eq_right h
    have hl : Real.log a - Real.log b ≤ (a - b) / b := by
      have h1 := Real.log_le_sub_one_of_pos (div_pos ha hb)
      rw [Real.log_div ha.ne' hb.ne'] at h1
      have he : a / b - 1 = (a - b) / b := by field_simp
      rwa [he] at h1
    have h1 : |Real.log a - Real.log b| = Real.log a - Real.log b := by
      rw [abs_of_nonneg (show 0 ≤ Real.log a - Real.log b by linarith [Real.log_le_log hb h])]
    have h2 : |a - b| = a - b := by
      rw [abs_of_nonneg (show 0 ≤ a - b by linarith)]
    rw [hmin, h1, h2]
    exact hl

/-- Two nearby positive arguments, the second not too small, have nearby logs. -/
theorem log_close {a b : ℝ} (ha : 0 < a) (hb : 1 - 2 ^ (-18 : ℤ) ≤ b)
    (h : |a - b| ≤ 2 ^ (-18 : ℤ)) : |Real.log a - Real.log b| ≤ 2 ^ (-17 : ℤ) := by
  have hbpos : (0 : ℝ) < b := by
    have : (0 : ℝ) < 1 - 2 ^ (-18 : ℤ) := by norm_num
    linarith
  have hamin : 1 - 2 ^ (-17 : ℤ) ≤ a := by
    have h2 := (abs_sub_le_iff.mp h).2
    have h1 : (1 : ℝ) - 2 ^ (-18 : ℤ) - 2 ^ (-18 : ℤ) = 1 - 2 ^ (-17 : ℤ) := by norm_num
    linarith
  have hpow : (2 : ℝ) ^ (-18 : ℤ) ≤ 2 ^ (-17 : ℤ) := by norm_num
  have hmin : 1 - 2 ^ (-17 : ℤ) ≤ min a b := le_min hamin (by linarith)
  have hminpos : (0 : ℝ) < min a b := by
    have : (0 : ℝ) < 1 - 2 ^ (-17 : ℤ) := by norm_num
    linarith
  have hnum : (2 : ℝ) ^ (-18 : ℤ) / (1 - 2 ^ (-17 : ℤ)) ≤ 2 ^ (-17 : ℤ) := by norm_num
  have hle : |a - b| / min a b ≤ (2 : ℝ) ^ (-18 : ℤ) / (1 - 2 ^ (-17 : ℤ)) := by
    have h1 : |a - b| / min a b ≤ (2 : ℝ) ^ (-18 : ℤ) / min a b :=
      (div_le_div_iff_of_pos_right hminpos).mpr h
    have h2 : (2 : ℝ) ^ (-18 : ℤ) / min a b ≤ (2 : ℝ) ^ (-18 : ℤ) / (1 - 2 ^ (-17 : ℤ)) :=
      (div_le_div_iff_of_pos_left (by positivity) hminpos (by norm_num)).mpr hmin
    linarith
  exact (log_sub_le ha hbpos).trans (hle.trans hnum)

/-- A convex combination is bounded by the largest element. -/
theorem abs_le_max_of_weights {w₁ w₂ x y : ℝ} (h₁ : 0 ≤ w₁) (h₂ : 0 ≤ w₂) (h : w₁ + w₂ = 1) :
    |w₁ * x + w₂ * y| ≤ max |x| |y| := by
  have hx : |x| ≤ max |x| |y| := le_max_left _ _
  have hy : |y| ≤ max |x| |y| := le_max_right _ _
  have h1 : |w₁ * x| = w₁ * |x| := by rw [abs_mul, abs_of_nonneg h₁]
  have h2 : |w₂ * y| = w₂ * |y| := by rw [abs_mul, abs_of_nonneg h₂]
  have h3 : w₁ * |x| ≤ w₁ * max |x| |y| := mul_le_mul_of_nonneg_left hx h₁
  have h4 : w₂ * |y| ≤ w₂ * max |x| |y| := mul_le_mul_of_nonneg_left hy h₂
  have h5 : w₁ * max |x| |y| + w₂ * max |x| |y| = max |x| |y| := by
    rw [← add_mul, h, one_mul]
  calc |w₁ * x + w₂ * y| ≤ |w₁ * x| + |w₂ * y| := abs_add_le _ _
    _ = w₁ * |x| + w₂ * |y| := by rw [h1, h2]
    _ ≤ max |x| |y| := by linarith

/-! ## The wide addition bound -/

/-- **A contractible addition of finite operands is within three roundings**, under a hypothesis
that only bounds the exact sum plus the rounding allowance. -/
theorem addRel_err_w {f : Format} (hf : f.Regular) (hs : f.specials ≠ .finite) (hu : f.u ≤ 1 / 16)
    {fusion : Bool} {x y r : FloatV f} (h : AddRel fusion x y r)
    (hx : x.isFinite = true) (hy : y.isFinite = true)
    (hM : |x.toRat + y.toRat| + f.u * (|x.toRat| + |y.toRat|) + 2 * f.eta ≤ f.maxVal) :
    r.isFinite = true ∧
      |r.toRat - (x.toRat + y.toRat)| ≤ 3 * f.u * (|x.toRat| + |y.toRat|) + 4 * f.eta := by
  have hu0 := Format.u_nonneg (f := f)
  have he0 := Format.eta_nonneg (f := f)
  have hS0 : 0 ≤ |x.toRat| + |y.toRat| := by positivity
  have hxy : |x.toRat + y.toRat| ≤ |x.toRat| + |y.toRat| := abs_add_le _ _
  have hxyM : |x.toRat + y.toRat| ≤ f.maxVal := by
    have h1 : 0 ≤ f.u * (|x.toRat| + |y.toRat|) := mul_nonneg hu0 hS0
    linarith
  rcases h with hne | ⟨-, ⟨p, q, hp, hq, hpq_eq, z, hr⟩ | ⟨p, hp, hyi, -⟩ | ⟨q, hq, hxi, -⟩⟩
  · -- the IEEE sum
    obtain ⟨hfin, herr⟩ := FloatV.add_err hf hx hy hxyM
    rw [hne.eq (FloatV.isFinite_iff.mp hfin).1]
    refine ⟨hfin, herr.trans ?_⟩
    nlinarith [mul_le_mul_of_nonneg_right hxy hu0]
  · -- the fused sum
    have ep := RoundsTo.err hf hs hp hx
    have eq := RoundsTo.err hf hs hq hy
    have hpq : |p + q| ≤ (1 + f.u) * (|x.toRat| + |y.toRat|) + 2 * f.eta := by
      have h1 := abs_sub_abs_le_abs_sub p x.toRat
      have h2 := abs_sub_abs_le_abs_sub q y.toRat
      have := abs_add_le p q
      nlinarith
    have hpqM : |p + q| ≤ f.maxVal := by
      have hqy : |q - y.toRat| ≤ |y.toRat| * f.u + f.eta := eq
      have hpx : |p - x.toRat| ≤ |x.toRat| * f.u + f.eta := ep
      rcases hpq_eq with hpx' | hqy'
      · have h1 : |p + q| ≤ |x.toRat + y.toRat| + |q - y.toRat| := by
          have e : p + q = (x.toRat + y.toRat) + (q - y.toRat) := by rw [hpx']; ring
          rw [e]; exact abs_add_le _ _
        have h2 : f.u * |y.toRat| ≤ f.u * (|x.toRat| + |y.toRat|) := by
          have : |y.toRat| ≤ |x.toRat| + |y.toRat| := by linarith [abs_nonneg x.toRat]
          exact mul_le_mul_of_nonneg_left this hu0
        linarith
      · have h1 : |p + q| ≤ |x.toRat + y.toRat| + |p - x.toRat| := by
          have e : p + q = (x.toRat + y.toRat) + (p - x.toRat) := by rw [hqy']; ring
          rw [e]; exact abs_add_le _ _
        have h2 : f.u * |x.toRat| ≤ f.u * (|x.toRat| + |y.toRat|) := by
          have : |x.toRat| ≤ |x.toRat| + |y.toRat| := by linarith [abs_nonneg y.toRat]
          exact mul_le_mul_of_nonneg_left this hu0
        linarith
    obtain ⟨hfin, herr⟩ := FloatV.ofPat_roundRat_err hf false z hpqM
    rw [hr.eq (FloatV.isFinite_iff.mp hfin).1]
    refine ⟨hfin, ?_⟩
    have e : (FloatV.ofPat (f.roundRat .rn false z (p + q)) : FloatV f).toRat - (x.toRat + y.toRat) =
        ((FloatV.ofPat (f.roundRat .rn false z (p + q)) : FloatV f).toRat - (p + q)) +
          (p - x.toRat) + (q - y.toRat) := by ring
    rw [e]
    have t1 := abs_add_le (((FloatV.ofPat (f.roundRat .rn false z (p + q)) : FloatV f).toRat - (p + q)) +
      (p - x.toRat)) (q - y.toRat)
    have t2 := abs_add_le ((FloatV.ofPat (f.roundRat .rn false z (p + q)) : FloatV f).toRat - (p + q))
      (p - x.toRat)
    have hb : |p + q| * f.u ≤ ((1 + f.u) * (|x.toRat| + |y.toRat|) + 2 * f.eta) * f.u :=
      mul_le_mul_of_nonneg_right hpq hu0
    nlinarith [mul_nonneg hu0 hS0, mul_nonneg (mul_nonneg hu0 hu0) hS0, mul_nonneg hu0 he0]
  · exfalso; rw [(FloatV.isFinite_iff.mp hy).2] at hyi; cases hyi
  · exfalso; rw [(FloatV.isFinite_iff.mp hx).2] at hxi; cases hxi

/-! ## Rounding into `bfloat16` -/

/-- **The `float32` to `bfloat16` conversion of an in-range finite value**: it is finite and
within one `bfloat16` rounding of the input. -/
theorem cvtWith_bf16_rn {x : F32} (hx : x.isFinite = true)
    (hq : |x.toRat| ≤ (255 + 255 / 512) * 2 ^ (120 : ℤ)) :
    (FloatV.cvtWith .rn x : BF16).isFinite = true ∧
      |(FloatV.cvtWith .rn x : BF16).toRat - x.toRat| ≤
        |(FloatV.cvtWith .rn x : BF16).toRat| * 2 ^ (-8 : ℤ) + 2 ^ (-134 : ℤ) := by
  have hcvt : (FloatV.cvtWith .rn x : BF16) =
      FloatV.ofPat (Format.bfloat16.roundRat .rn false (Format.binary32.sign x.pat)
        (Format.binary32.toRat x.pat)) := by
    unfold FloatV.cvtWith
    rw [Format.cvt_of_finite (f := Format.binary32) (g := Format.bfloat16) .rn false hx]
  have hq' : |Format.binary32.toRat x.pat| ≤
      Format.bfloat16.maxVal * (1 + Format.bfloat16.u / 2) := by
    rw [Format.bfloat16_maxVal, Format.bfloat16_u]; exact hq.trans (le_of_eq (by norm_num))
  obtain ⟨hlt, hfin, -⟩ := Format.roundRat_rn_err_slack Format.bfloat16_regular false
    (Format.binary32.sign x.pat) hq'
  have herr := Format.roundRat_rn_err_of_finite (f := Format.bfloat16) Format.bfloat16_regular
    (by decide : Format.bfloat16.specials ≠ .finite) (Format.binary32.sign x.pat) hfin
  rw [hcvt, FloatV.isFinite_ofPat (f := Format.bfloat16) hlt,
    FloatV.toRat_ofPat (f := Format.bfloat16) hlt]
  refine ⟨hfin, ?_⟩
  rw [Format.bfloat16_u, Format.bfloat16_eta] at herr
  show |Format.bfloat16.toRat (Format.bfloat16.roundRat .rn false (Format.binary32.sign x.pat)
      (Format.binary32.toRat x.pat)) - Format.binary32.toRat x.pat| ≤
    |Format.bfloat16.toRat (Format.bfloat16.roundRat .rn false (Format.binary32.sign x.pat)
      (Format.binary32.toRat x.pat))| * 2 ^ (-8 : ℤ) + 2 ^ (-134 : ℤ)
  exact herr

end Claims.MergeAttnStates
