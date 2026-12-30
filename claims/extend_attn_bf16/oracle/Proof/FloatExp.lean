import Proof.CoreLemmas

/-!
# `tl.exp` of a rounded difference, as the core analysis wants it

* `exp_ok`: `tl.exp (a − b)` for `a ≤ b` (the difference by `FloatV.NaNEq.sub_err_f32`, the
  exponential by `Device.ExpF32.apply_le88`): the result is `exp (a − b)` times a factor within
  `expm1 (e1 + e2·(b − a))` of `1`, up to `eps0` (`TripStat.scale`, `TripStat.weight`).
* `exp_negInf_eq`: `tl.exp (−∞ − b) = +0` (its value: `Softmax.exp_sub_negInf`).
-/

namespace Claims.ExtendAttn

open TVA

noncomputable section

/-- Clamping a value that is within `θ·E + ζ` of `E ≥ 0` to the interval `E (1 ± θ)` moves it by
at most `ζ`. -/
theorem clamp_exists {r E θ ζ : ℝ} (hθ : 0 ≤ θ) (hE : 0 ≤ E) (hζ : 0 ≤ ζ)
    (h : |r - E| ≤ θ * E + ζ) :
    ∃ r' : ℝ, |r - r'| ≤ ζ ∧ |r' - E| ≤ θ * E := by
  have hθE : 0 ≤ θ * E := mul_nonneg hθ hE
  have hb := abs_le.mp h
  by_cases h1 : r - E ≤ θ * E
  · by_cases h2 : -(θ * E) ≤ r - E
    · exact ⟨r, by simp; linarith, abs_le.mpr ⟨by linarith, by linarith⟩⟩
    · refine ⟨E - θ * E, ?_, ?_⟩
      · rw [abs_le]; constructor <;> linarith
      · rw [abs_le]; constructor <;> linarith
  · refine ⟨E + θ * E, ?_, ?_⟩
    · rw [abs_le]; constructor <;> linarith
    · rw [abs_le]; constructor <;> linarith

/-- **`tl.exp` of a `float32` difference `a − b ≤ 0`** (gap `y = b − a ≤ 2^15`, the difference
rounded, then the device's `tl.exp`): the result is finite and `exp (a − b)` times a factor `f`
within `expm1 (e1 + e2·y)` of `1`, up to `eps0`. -/
theorem exp_ok {P : Platform} (hP : Device P) {a b d r : F32} (ha : a.isFinite = true)
    (hb : b.isFinite = true) (hab : a.toReal ≤ b.toReal) (hgap : b.toReal - a.toReal ≤ 2 ^ 15)
    (hd : FloatV.NaNEq (FloatV.sub a b) d) (hr : P.math .exp .binary32 d r) :
    r.isFinite = true ∧ ∃ f : ℝ, |f - 1| ≤ expm1 (e1 + e2 * (b.toReal - a.toReal)) ∧
      |r.toReal - Real.exp (a.toReal - b.toReal) * f| ≤ eps0 := by
  set y := b.toReal - a.toReal with hy
  have hy0 : 0 ≤ y := by rw [hy]; linarith
  have hxabs : |a.toReal - b.toReal| = y := by
    rw [abs_of_nonpos (by linarith)]; rw [hy]; ring
  obtain ⟨hdf, hde⟩ := hd.sub_err_f32 ha hb (by rw [hxabs]; exact hgap.trans (by norm_num))
  rw [hxabs, show (2 : ℝ) ^ (-24 : ℤ) = 1 / 2 ^ 24 by norm_num,
    show (2 : ℝ) ^ (-150 : ℤ) = 1 / 2 ^ 150 by norm_num] at hde
  set x := a.toReal - b.toReal with hx
  have hxy : x = -y := by rw [hx, hy]; ring
  set xt := d.toReal with hxt
  set δ := 1 / 2 ^ 24 * y + 1 / 2 ^ 150 with hδ
  have hδ0 : 0 ≤ δ := by rw [hδ]; positivity
  have hδ1 : δ ≤ 1 / 2 ^ 8 := by
    rw [hδ]
    have : 1 / 2 ^ 24 * y ≤ 1 / 2 ^ 24 * 2 ^ 15 := mul_le_mul_of_nonneg_left hgap (by norm_num)
    norm_num at this ⊢; linarith
  have hxt0 : xt ≤ 1 / 2 ^ 100 := by
    have := (abs_le.mp hde).2
    rw [hxy] at this
    have h2 : 1 / 2 ^ 24 * y ≤ y := by nlinarith
    have h3 : (1 : ℝ) / 2 ^ 150 ≤ 1 / 2 ^ 100 := by norm_num
    nlinarith
  obtain ⟨hrf, hre⟩ := Device.ExpF32.apply_le88 hP.expF32 hr hdf (hxt0.trans (by norm_num)) le_rfl
  rw [show (2 : ℝ) ^ (-22 : ℤ) = 1 / 2 ^ 22 by norm_num, show (2 : ℝ) ^ (-23 : ℤ) = 1 / 2 ^ 23 by norm_num,
    show (2 : ℝ) ^ (-140 : ℤ) = 1 / 2 ^ 140 by norm_num] at hre
  refine ⟨hrf, ?_⟩
  set θ := 1 / 2 ^ 22 + 1 / 2 ^ 23 * |xt| with hθ
  have hθ0 : 0 ≤ θ := by rw [hθ]; positivity
  have hxtabs : |xt| ≤ y + δ := by
    have := abs_sub_abs_le_abs_sub xt x
    linarith [hde, hxabs]
  have hθA : θ + δ ≤ e1 + e2 * y := by
    have h3 : 1 / 2 ^ 23 * |xt| ≤ 1 / 2 ^ 23 * (y + δ) := mul_le_mul_of_nonneg_left hxtabs (by norm_num)
    have hcoef : (1 / 2 ^ 23 + 1 / 2 ^ 23 * (1 / 2 ^ 24) + 1 / 2 ^ 24 : ℝ) ≤ e2 := by unfold e2; norm_num
    have hconst : (1 / 2 ^ 22 + 1 / 2 ^ 23 * (1 / 2 ^ 150) + 1 / 2 ^ 150 : ℝ) ≤ e1 := by unfold e1; norm_num
    have h4 := mul_le_mul_of_nonneg_right hcoef hy0
    have e : θ + δ = 1 / 2 ^ 22 + 1 / 2 ^ 23 * |xt| + δ := by rw [hθ]
    rw [e]
    have e2' : 1 / 2 ^ 23 * (y + δ) + δ = (1 / 2 ^ 23 + 1 / 2 ^ 23 * (1 / 2 ^ 24) + 1 / 2 ^ 24) * y +
        (1 / 2 ^ 23 * (1 / 2 ^ 150) + 1 / 2 ^ 150) := by rw [hδ]; ring
    linarith
  have hθ1 : θ ≤ 1 / 2 := by
    have : θ ≤ e1 + e2 * y := by linarith
    have h4 : e2 * y ≤ e2 * 2 ^ 15 := mul_le_mul_of_nonneg_left hgap e2_pos.le
    unfold e1 e2 at *
    norm_num at h4 this ⊢
    linarith
  obtain ⟨r', hrr', hr'E⟩ := clamp_exists (r := r.toReal) (E := Real.exp xt) (θ := θ) (ζ := 1 / 2 ^ 140)
    hθ0 (Real.exp_pos _).le (by norm_num) hre
  have hEx : Real.exp xt = Real.exp x * Real.exp (xt - x) := by rw [← Real.exp_add]; congr 1; ring
  have hexpx : 0 < Real.exp x := Real.exp_pos _
  refine ⟨r' / Real.exp x, ?_, ?_⟩
  · -- the factor
    set A := e1 + e2 * y with hA
    have hr'b := abs_le.mp hr'E
    have hq : r' / Real.exp x ≤ Real.exp (xt - x) * (1 + θ) := by
      rw [div_le_iff₀ hexpx, hEx] at *
      nlinarith [hr'b.2]
    have hq' : Real.exp (xt - x) * (1 - θ) ≤ r' / Real.exp x := by
      rw [le_div_iff₀ hexpx]
      rw [hEx] at hr'b
      nlinarith [hr'b.1]
    have hxx : |xt - x| ≤ δ := hde
    have hup : r' / Real.exp x ≤ Real.exp A := by
      refine hq.trans ?_
      calc Real.exp (xt - x) * (1 + θ) ≤ Real.exp δ * Real.exp θ := by
            apply mul_le_mul (Real.exp_le_exp.mpr (le_trans (le_abs_self _) hxx))
              (by linarith [Real.add_one_le_exp θ]) (by linarith) (Real.exp_pos _).le
        _ = Real.exp (δ + θ) := by rw [← Real.exp_add]
        _ ≤ Real.exp A := Real.exp_le_exp.mpr (by linarith)
    have hlo : 1 - A ≤ r' / Real.exp x := by
      refine le_trans ?_ hq'
      have h1 : 1 - δ ≤ Real.exp (xt - x) := by
        have := Real.add_one_le_exp (xt - x)
        have := (abs_le.mp hxx).1
        linarith
      have h2 : 0 ≤ 1 - θ := by linarith
      nlinarith [mul_nonneg hδ0 hθ0]
    rw [abs_le]
    unfold expm1
    constructor
    · have := Real.add_one_le_exp A
      linarith
    · linarith
  · -- the absolute part
    have e : Real.exp x * (r' / Real.exp x) = r' := by field_simp
    rw [show Real.exp (a.toReal - b.toReal) = Real.exp x from rfl, e]
    refine hrr'.trans ?_
    unfold eps0; norm_num

/-- **`tl.exp (−∞ − b) = +0`** for a finite `b`. -/
theorem exp_negInf_eq {P : Platform} (hP : Device P) {b d r : F32} (hb : b.isFinite = true)
    (hd : FloatV.NaNEq (FloatV.sub FloatV.negInf b) d) (hr : P.math .exp .binary32 d r) :
    r = FloatV.ofPat 0 := by
  have hs : Format.binary32.specials = .ieee := rfl
  rw [FloatV.sub_negInf_left hs hb] at hd
  have hn : (FloatV.negInf : F32).isNaN = false := FloatV.negInf_isNaN hs
  have hdd : d = FloatV.negInf := hd.eq hn
  subst hdd
  exact hP.expF32NegInf r hr


end

end Claims.ExtendAttn
