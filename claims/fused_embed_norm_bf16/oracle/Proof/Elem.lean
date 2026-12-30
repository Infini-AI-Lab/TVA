import Proof.Ops

/-!
# `fused_embed_norm_bf16`: one output element

`y = (x * rrms) * w`, two `float32` products, then the rounding to `bfloat16`. With
`rrms` within `2^-18` of `R` (relative), the widened inputs `X`, `W` exact, `|X|·R ≤ 2^9` and
`|W| ≤ 2^64`, the stored element is finite and within `(2^-8 + 2^-17)·|X·R·W| + 2^-148·|W| + 2^-133`
of `X·R·W` (`elem_err`).
-/

set_option maxHeartbeats 1000000

namespace Claims.FusedEmbedNorm

open TVA

/-- **One output element.** -/
theorem elem_err {xf wf r z1 z2 : F32} {y16 : BF16} {X W R : ℝ}
    (hxf : xf.isFinite = true) (hxv : xf.toReal = X) (hwf : wf.isFinite = true) (hwv : wf.toReal = W)
    (hrf : r.isFinite = true) (hR0 : 0 < R)
    (hr : |r.toReal - R| ≤ (2 : ℝ) ^ (-18 : ℤ) * R)
    (hXR : |X| * R ≤ (2 : ℝ) ^ (9 : ℤ)) (hW : |W| ≤ (2 : ℝ) ^ (64 : ℤ))
    (h1 : FloatV.NaNEq (FloatV.mul xf r) z1) (h2 : FloatV.NaNEq (FloatV.mul z1 wf) z2)
    (h3 : FloatV.NaNEq (FloatV.cvtWith .rn z2) y16) :
    y16.isFinite = true ∧
      |y16.toReal - X * R * W| ≤
        ((2 : ℝ) ^ (-8 : ℤ) + (2 : ℝ) ^ (-17 : ℤ)) * |X * R * W| + (2 : ℝ) ^ (-148 : ℤ) * |W| +
          (2 : ℝ) ^ (-133 : ℤ) := by
  set u : ℝ := (2 : ℝ) ^ (-24 : ℤ) with hu
  clear_value u
  set k : ℝ := (2 : ℝ) ^ (-18 : ℤ) with hk
  clear_value k
  have hu0 : 0 < u := by rw [hu]; positivity
  have hk0 : 0 < k := by rw [hk]; positivity
  have hku : k = 64 * u := by rw [hk, hu]; norm_num
  have hu1 : u ≤ 1 / 1000000 := by rw [hu]; norm_num
  set a : ℝ := |X| with ha
  set b : ℝ := |W| with hb
  have ha0 : 0 ≤ a := abs_nonneg _
  have hb0 : 0 ≤ b := abs_nonneg _
  have hYabs : |X * R * W| = a * R * b := by rw [abs_mul, abs_mul, abs_of_pos hR0]
  -- `r` against `R`
  have hrlo : (1 - k) * R ≤ r.toReal := by have := (abs_le.mp hr).1; linarith
  have hrhi : r.toReal ≤ (1 + k) * R := by have := (abs_le.mp hr).2; linarith
  have hr0 : 0 ≤ r.toReal := by
    have : 0 ≤ (1 - k) * R := mul_nonneg (by rw [hku]; linarith) hR0.le
    linarith
  have hXr : |X * r.toReal| = a * r.toReal := by rw [abs_mul, abs_of_nonneg hr0]
  have haR : 0 ≤ a * R := by positivity
  have hXr_le : a * r.toReal ≤ (1 + k) * (a * R) := by nlinarith
  -- the first product
  have hXr_room : |xf.toReal * r.toReal| ≤ (2 : ℝ) ^ (127 : ℤ) := by
    rw [hxv, hXr]
    have : (1 + k) * (a * R) ≤ 2 * (2 : ℝ) ^ (9 : ℤ) := by
      have : 1 + k ≤ 2 := by rw [hku]; linarith
      nlinarith
    have e : 2 * (2 : ℝ) ^ (9 : ℤ) ≤ (2 : ℝ) ^ (127 : ℤ) := by norm_num
    linarith
  obtain ⟨hz1f, hz1⟩ := mul32 h1 hxf hrf hXr_room
  rw [hxv, hXr, ← hu] at hz1
  have hz1a : |z1.toReal| ≤ (1 + u) * (a * r.toReal) + (2 : ℝ) ^ (-150 : ℤ) := by
    have h := abs_sub_abs_le_abs_sub z1.toReal (X * r.toReal)
    rw [hXr] at h
    linarith
  -- the second product
  have hz1W : |z1.toReal * wf.toReal| = |z1.toReal| * b := by rw [abs_mul, hwv]
  have hz1b : |z1.toReal| ≤ (2 : ℝ) ^ (12 : ℤ) := by
    have h1' : (1 + u) * (a * r.toReal) ≤ (1 + u) * ((1 + k) * (a * R)) :=
      mul_le_mul_of_nonneg_left hXr_le (by linarith)
    have h2' : (1 + u) * ((1 + k) * (a * R)) ≤ 2 * (2 * (2 : ℝ) ^ (9 : ℤ)) := by
      have e1 : 1 + u ≤ 2 := by linarith
      have e2 : 1 + k ≤ 2 := by rw [hku]; linarith
      have e3 : (1 + k) * (a * R) ≤ 2 * (2 : ℝ) ^ (9 : ℤ) := by nlinarith
      nlinarith
    have e : 2 * (2 * (2 : ℝ) ^ (9 : ℤ)) + (2 : ℝ) ^ (-150 : ℤ) ≤ (2 : ℝ) ^ (12 : ℤ) := by norm_num
    linarith
  have hz2_room : |z1.toReal * wf.toReal| ≤ (2 : ℝ) ^ (127 : ℤ) := by
    rw [hz1W]
    have : |z1.toReal| * b ≤ (2 : ℝ) ^ (12 : ℤ) * (2 : ℝ) ^ (64 : ℤ) :=
      mul_le_mul hz1b hW hb0 (by positivity)
    have e : (2 : ℝ) ^ (12 : ℤ) * (2 : ℝ) ^ (64 : ℤ) ≤ (2 : ℝ) ^ (127 : ℤ) := by norm_num
    linarith
  obtain ⟨hz2f, hz2⟩ := mul32 h2 hz1f hwf hz2_room
  rw [hz1W, hwv, ← hu] at hz2
  -- the rounding to `bfloat16`
  have hz2a : |z2.toReal| ≤ (2 : ℝ) ^ (127 : ℤ) := by
    have h := abs_sub_abs_le_abs_sub z2.toReal (z1.toReal * W)
    have e1 : |z1.toReal * W| = |z1.toReal| * b := by rw [abs_mul]
    rw [e1] at h
    have e2 : |z1.toReal| * b ≤ (2 : ℝ) ^ (12 : ℤ) * (2 : ℝ) ^ (64 : ℤ) :=
      mul_le_mul hz1b hW hb0 (by positivity)
    have e3 : u * (|z1.toReal| * b) ≤ |z1.toReal| * b := by
      have : 0 ≤ |z1.toReal| * b := by positivity
      nlinarith
    have e4 : 2 * ((2 : ℝ) ^ (12 : ℤ) * (2 : ℝ) ^ (64 : ℤ)) + (2 : ℝ) ^ (-150 : ℤ) ≤
        (2 : ℝ) ^ (127 : ℤ) := by norm_num
    linarith
  obtain ⟨hyf, hy⟩ := cvt16 h3 hz2f hz2a
  refine ⟨hyf, ?_⟩
  rw [hYabs]
  -- the error of `z2` against `X·R·W`
  have hsplit : z2.toReal - X * R * W =
      (z2.toReal - z1.toReal * W) + (z1.toReal - X * r.toReal) * W + X * (r.toReal - R) * W := by
    ring
  have hE1 : |(z1.toReal - X * r.toReal) * W| ≤ (u * (a * r.toReal) + (2 : ℝ) ^ (-150 : ℤ)) * b := by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_right hz1 hb0
  have hE2 : |X * (r.toReal - R) * W| ≤ k * (a * R * b) := by
    rw [abs_mul, abs_mul]
    have : a * |r.toReal - R| * b ≤ a * (k * R) * b :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hr ha0) hb0
    linarith
  have hE0 : |z2.toReal - z1.toReal * W| ≤ u * (|z1.toReal| * b) + (2 : ℝ) ^ (-150 : ℤ) := hz2
  have hE : |z2.toReal - X * R * W| ≤
      u * (|z1.toReal| * b) + (2 : ℝ) ^ (-150 : ℤ) +
        (u * (a * r.toReal) + (2 : ℝ) ^ (-150 : ℤ)) * b + k * (a * R * b) := by
    rw [hsplit]
    refine (abs_add_le _ _).trans ?_
    refine (add_le_add (abs_add_le _ _) le_rfl).trans ?_
    linarith
  -- the products in terms of `a·R·b`
  set Y : ℝ := a * R * b with hY
  have hY0 : 0 ≤ Y := by positivity
  have hP1 : a * r.toReal * b ≤ (1 + k) * Y := by
    have h0 := mul_le_mul_of_nonneg_right hXr_le hb0
    have e : (1 + k) * (a * R) * b = (1 + k) * Y := by rw [hY]; ring
    linarith
  have hP2 : |z1.toReal| * b ≤ (1 + u) * ((1 + k) * Y) + (2 : ℝ) ^ (-150 : ℤ) * b := by
    have := mul_le_mul_of_nonneg_right hz1a hb0
    have h' : (1 + u) * (a * r.toReal) * b ≤ (1 + u) * ((1 + k) * Y) := by
      have e : (1 + u) * (a * r.toReal) * b = (1 + u) * (a * r.toReal * b) := by ring
      rw [e]; exact mul_le_mul_of_nonneg_left hP1 (by linarith)
    have e2 : ((1 + u) * (a * r.toReal) + (2 : ℝ) ^ (-150 : ℤ)) * b =
        (1 + u) * (a * r.toReal) * b + (2 : ℝ) ^ (-150 : ℤ) * b := by ring
    linarith
  -- the final bound
  have htri : |y16.toReal - X * R * W| ≤ |y16.toReal - z2.toReal| + |z2.toReal - X * R * W| :=
    abs_sub_le _ _ _
  have hz2Y : |z2.toReal| ≤ Y + |z2.toReal - X * R * W| := by
    have h := abs_sub_abs_le_abs_sub z2.toReal (X * R * W)
    rw [hYabs] at h
    linarith
  -- collect: `|E| ≤ c1·Y + c2·b + c3`
  have hEY : |z2.toReal - X * R * W| ≤
      (u * (1 + u) * (1 + k) + u * (1 + k) + k) * Y +
        (u * (2 : ℝ) ^ (-150 : ℤ) + (2 : ℝ) ^ (-150 : ℤ)) * b + (2 : ℝ) ^ (-150 : ℤ) := by
    have e1 : u * (|z1.toReal| * b) ≤ u * ((1 + u) * ((1 + k) * Y) + (2 : ℝ) ^ (-150 : ℤ) * b) :=
      mul_le_mul_of_nonneg_left hP2 hu0.le
    have e2 : u * (a * r.toReal) * b ≤ u * ((1 + k) * Y) := by
      have e : u * (a * r.toReal) * b = u * (a * r.toReal * b) := by ring
      rw [e]; exact mul_le_mul_of_nonneg_left hP1 hu0.le
    have e3 : (u * (a * r.toReal) + (2 : ℝ) ^ (-150 : ℤ)) * b =
        u * (a * r.toReal) * b + (2 : ℝ) ^ (-150 : ℤ) * b := by ring
    have e4 : u * ((1 + u) * ((1 + k) * Y) + (2 : ℝ) ^ (-150 : ℤ) * b) =
        u * (1 + u) * (1 + k) * Y + u * (2 : ℝ) ^ (-150 : ℤ) * b := by ring
    have e5 : u * ((1 + k) * Y) = u * (1 + k) * Y := by ring
    have e6 : (u * (1 + u) * (1 + k) + u * (1 + k) + k) * Y +
        (u * (2 : ℝ) ^ (-150 : ℤ) + (2 : ℝ) ^ (-150 : ℤ)) * b + (2 : ℝ) ^ (-150 : ℤ) =
        u * (1 + u) * (1 + k) * Y + u * (2 : ℝ) ^ (-150 : ℤ) * b + (2 : ℝ) ^ (-150 : ℤ) +
          (u * (1 + k) * Y + (2 : ℝ) ^ (-150 : ℤ) * b) + k * Y := by ring
    rw [e6]
    rw [e3] at hE
    linarith [e1, e2, e4, e5]
  -- the constants
  set E : ℝ := |z2.toReal - X * R * W| with hEdef
  have hc1 : u * (1 + u) * (1 + k) + u * (1 + k) + k ≤ (2 : ℝ) ^ (-18 : ℤ) * (1 + 1 / 16) := by
    rw [hku, hu]; norm_num
  have hcoef : (1 + (2 : ℝ) ^ (-8 : ℤ)) * ((2 : ℝ) ^ (-18 : ℤ) * (1 + 1 / 16)) ≤
      (2 : ℝ) ^ (-17 : ℤ) := by norm_num
  have hc2 : (1 + (2 : ℝ) ^ (-8 : ℤ)) * (u * (2 : ℝ) ^ (-150 : ℤ) + (2 : ℝ) ^ (-150 : ℤ)) ≤
      (2 : ℝ) ^ (-148 : ℤ) := by rw [hu]; norm_num
  have hc3 : (1 + (2 : ℝ) ^ (-8 : ℤ)) * (2 : ℝ) ^ (-150 : ℤ) + (2 : ℝ) ^ (-134 : ℤ) ≤
      (2 : ℝ) ^ (-133 : ℤ) := by norm_num
  generalize hc8 : (2 : ℝ) ^ (-8 : ℤ) = c8 at *
  generalize (2 : ℝ) ^ (-17 : ℤ) = c17 at *
  generalize (2 : ℝ) ^ (-18 : ℤ) = c18 at *
  generalize (2 : ℝ) ^ (-148 : ℤ) = c148 at *
  generalize (2 : ℝ) ^ (-150 : ℤ) = c150 at *
  generalize (2 : ℝ) ^ (-134 : ℤ) = c134 at *
  generalize (2 : ℝ) ^ (-133 : ℤ) = c133 at *
  -- `|y − Y| ≤ 2^-8·Y + (1 + 2^-8)·E + 2^-134`
  have hc80 : 0 ≤ c8 := by rw [← hc8]; positivity
  have hfin1 : |y16.toReal - X * R * W| ≤ c8 * Y + (1 + c8) * E + c134 := by
    have : c8 * |z2.toReal| ≤ c8 * (Y + E) := mul_le_mul_of_nonneg_left hz2Y hc80
    linarith
  have hfin2 : (1 + c8) * E ≤
      (1 + c8) * ((u * (1 + u) * (1 + k) + u * (1 + k) + k) * Y + (u * c150 + c150) * b + c150) :=
    mul_le_mul_of_nonneg_left hEY (by linarith)
  have hfin3 : (1 + c8) * ((u * (1 + u) * (1 + k) + u * (1 + k) + k) * Y) ≤ c17 * Y := by
    have h1' : (u * (1 + u) * (1 + k) + u * (1 + k) + k) * Y ≤ (c18 * (1 + 1 / 16)) * Y :=
      mul_le_mul_of_nonneg_right hc1 hY0
    have h2' := mul_le_mul_of_nonneg_left h1' (by linarith : (0 : ℝ) ≤ 1 + c8)
    have h3' := mul_le_mul_of_nonneg_right hcoef hY0
    have e : (1 + c8) * ((c18 * (1 + 1 / 16)) * Y) = ((1 + c8) * (c18 * (1 + 1 / 16))) * Y := by ring
    linarith
  have hfin4 : (1 + c8) * ((u * c150 + c150) * b) ≤ c148 * b := by
    have h0 := mul_le_mul_of_nonneg_right hc2 hb0
    have e : (1 + c8) * ((u * c150 + c150) * b) = ((1 + c8) * (u * c150 + c150)) * b := by ring
    linarith
  have hexp : (1 + c8) * ((u * (1 + u) * (1 + k) + u * (1 + k) + k) * Y + (u * c150 + c150) * b + c150) =
      (1 + c8) * ((u * (1 + u) * (1 + k) + u * (1 + k) + k) * Y) + (1 + c8) * ((u * c150 + c150) * b) +
        (1 + c8) * c150 := by ring
  rw [hexp] at hfin2
  have hgoal : (c8 + c17) * Y = c8 * Y + c17 * Y := by ring
  rw [hgoal]
  linarith

end Claims.FusedEmbedNorm
