import Proof.CoreLemmas

/-!
# `tl.exp` of a rounded difference, as the core analysis wants it

* `exp_ok`: `tl.exp (a − b)` for `a ≤ b` (the kit's `Softmax.exp_sub_lane_mul` at this kernel's
  constants): the result is `exp (a − b)` times a factor within `expm1 (e1 + e2·(b − a))` of `1`, up
  to `eps0` (`TripStat.scale`, `TripStat.weight`).
* `tl.exp (−∞ − b) = +0` is the kit's `Softmax.exp_sub_negInf_eq`.
-/

namespace Claims.ExtendAttn

open TVA

noncomputable section

/-- **`tl.exp` of a `float32` difference `a − b ≤ 0`** (gap `y = b − a ≤ 2^15`, the difference
rounded, then the device's `tl.exp`): the result is finite and `exp (a − b)` times a factor `f`
within `expm1 (e1 + e2·y)` of `1`, up to `eps0`. -/
theorem exp_ok {P : Platform} (hP : Device P) {a b d r : F32} (ha : a.isFinite = true)
    (hb : b.isFinite = true) (hab : a.toReal ≤ b.toReal) (hgap : b.toReal - a.toReal ≤ 2 ^ 15)
    (hd : FloatV.NaNEq (FloatV.sub a b) d) (hr : P.math .exp .binary32 d r) :
    r.isFinite = true ∧ ∃ f : ℝ, |f - 1| ≤ expm1 (e1 + e2 * (b.toReal - a.toReal)) ∧
      |r.toReal - Real.exp (a.toReal - b.toReal) * f| ≤ eps0 := by
  obtain ⟨hrf, f, hf1, hf2⟩ := Softmax.exp_sub_lane_mul hP.expF32 ha hb hab
    (hgap.trans (by norm_num)) hd hr (c₁ := e1) (c₂ := e2) (ζ := eps0)
    (by unfold e1; norm_num) (by unfold e2; norm_num) (by unfold eps0; norm_num)
  exact ⟨hrf, f, by unfold expm1; exact hf1, hf2⟩

end

end Claims.ExtendAttn
