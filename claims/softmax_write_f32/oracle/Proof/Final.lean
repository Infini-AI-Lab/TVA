import Proof.Mode

/-!
# One output element

* `div_s`: the division of a lane's `tl.exp` result `e` (within `E·ρ + a` of `E ≥ 0`, at most
  `2^93`) by the row's sum `s ≥ 2^-32` (`div.full.f32`: the quotient is at most `2^125`).
* `fin_bound`: the claim's tolerance from `div_s`'s bound, when `ρ(1 + 2^-22) + 2^-22 ≤ 2^-21·W`.
* `ElemPost`: the claim's clause at one element `(r, j)`, about the value `o` stored there.
* `elem_of`: `ElemPost` from the two cases, a `−∞` logit and a finite one.
* `elem_notemp`, `elem_temps`: one element in each mode, from the walk's per-lane relations.
-/

namespace Claims.SoftmaxWrite

open TVA

/-- **The division by the row's sum.** -/
theorem div_s {P : Platform} (hdiv : Device.DivFull P) {e s o : F32} {E ρ a : ℝ}
    (he : e.isFinite = true) (he93 : |e.toReal| ≤ 2 ^ 93) (hE : 0 ≤ E)
    (herr : |e.toReal - E| ≤ E * ρ + a)
    (hs : s.isFinite = true) (hs32 : (2 : ℝ) ^ (-32 : ℤ) ≤ s.toReal) (h : P.div .binary32 e s o) :
    o.isFinite = true ∧ |o.toReal - E / s.toReal| ≤
      E / s.toReal * (ρ + 2 ^ (-22 : ℤ) * (1 + ρ)) + a * (1 + 2 ^ (-22 : ℤ)) / s.toReal +
        2 ^ (-148 : ℤ) := by
  have hspos : 0 < s.toReal := lt_of_lt_of_le (by positivity) hs32
  have hs0 : s.toRat ≠ 0 := by
    intro h0; rw [FloatV.toReal_eq, h0] at hspos; simp at hspos
  have hq : |e.toReal / s.toReal| ≤ 2 ^ 125 := by
    rw [abs_div, abs_of_pos hspos, div_le_iff₀ hspos]
    calc |e.toReal| ≤ 2 ^ 93 := he93
      _ = 2 ^ 125 * 2 ^ (-32 : ℤ) := by norm_num
      _ ≤ 2 ^ 125 * s.toReal := by gcongr
  have hqQ : |e.toRat / s.toRat| ≤ 2 ^ 126 := by
    have h1 : ((|e.toRat / s.toRat| : ℚ) : ℝ) ≤ ((2 ^ 126 : ℚ) : ℝ) := by
      push_cast; rw [← FloatV.toReal_eq, ← FloatV.toReal_eq]
      linarith [show (2 : ℝ) ^ 125 ≤ 2 ^ 126 by norm_num]
    exact_mod_cast h1
  obtain ⟨hof, hoerr⟩ := hdiv e s o h he hs hs0 hqQ
  refine ⟨hof, ?_⟩
  have h3 : ((|o.toRat - e.toRat / s.toRat| : ℚ) : ℝ) ≤
      ((2 ^ (-22 : ℤ) * |e.toRat / s.toRat| + 2 ^ (-148 : ℤ) : ℚ) : ℝ) := by exact_mod_cast hoerr
  push_cast at h3
  rw [← FloatV.toReal_eq, ← FloatV.toReal_eq, ← FloatV.toReal_eq] at h3
  set S := s.toReal with hS
  have hea : |e.toReal| ≤ E * (1 + ρ) + a := by
    have := abs_sub_abs_le_abs_sub e.toReal E
    rw [abs_of_nonneg hE] at this; nlinarith
  have h4 : |e.toReal / S - E / S| ≤ (E * ρ + a) / S := by
    rw [← sub_div, abs_div, abs_of_pos hspos]; exact div_le_div_of_nonneg_right herr hspos.le
  have h5 : |e.toReal / S| ≤ (E * (1 + ρ) + a) / S := by
    rw [abs_div, abs_of_pos hspos]; exact div_le_div_of_nonneg_right hea hspos.le
  have htri : |o.toReal - E / S| ≤ |o.toReal - e.toReal / S| + |e.toReal / S - E / S| := by
    have := abs_add_le (o.toReal - e.toReal / S) (e.toReal / S - E / S)
    rwa [show o.toReal - e.toReal / S + (e.toReal / S - E / S) = o.toReal - E / S by ring] at this
  have hc : (0 : ℝ) ≤ 2 ^ (-22 : ℤ) := by positivity
  have h6 : 2 ^ (-22 : ℤ) * |e.toReal / S| ≤ 2 ^ (-22 : ℤ) * ((E * (1 + ρ) + a) / S) :=
    mul_le_mul_of_nonneg_left h5 hc
  have e7 : E / S * (ρ + 2 ^ (-22 : ℤ) * (1 + ρ)) + a * (1 + 2 ^ (-22 : ℤ)) / S =
      (E * ρ + a) / S + 2 ^ (-22 : ℤ) * ((E * (1 + ρ) + a) / S) := by
    field_simp; ring
  linarith

/-- **The claim's tolerance** from `div_s`'s bound. -/
theorem fin_bound {o E S ρ W : ℝ} (hS : 0 < S) (hE : 0 ≤ E)
    (hρW : ρ * (1 + 2 ^ (-22 : ℤ)) + 2 ^ (-22 : ℤ) ≤ 2 ^ (-21 : ℤ) * W)
    (h : |o - E / S| ≤ E / S * (ρ + 2 ^ (-22 : ℤ) * (1 + ρ)) +
      2 ^ (-140 : ℤ) * (1 + 2 ^ (-20 : ℤ)) * (1 + 2 ^ (-22 : ℤ)) / S + 2 ^ (-148 : ℤ)) :
    |o - E / S| ≤ 2 ^ (-21 : ℤ) * (E / S * W) + 2 ^ (-139 : ℤ) / S + 2 ^ (-147 : ℤ) := by
  have hES : 0 ≤ E / S := div_nonneg hE hS.le
  have h1 : E / S * (ρ + 2 ^ (-22 : ℤ) * (1 + ρ)) ≤ 2 ^ (-21 : ℤ) * (E / S * W) := by
    have : E / S * (ρ + 2 ^ (-22 : ℤ) * (1 + ρ)) = E / S * (ρ * (1 + 2 ^ (-22 : ℤ)) + 2 ^ (-22 : ℤ)) := by
      ring
    rw [this]
    calc E / S * (ρ * (1 + 2 ^ (-22 : ℤ)) + 2 ^ (-22 : ℤ)) ≤ E / S * (2 ^ (-21 : ℤ) * W) :=
          mul_le_mul_of_nonneg_left hρW hES
      _ = 2 ^ (-21 : ℤ) * (E / S * W) := by ring
  have h2 : (2 : ℝ) ^ (-140 : ℤ) * (1 + 2 ^ (-20 : ℤ)) * (1 + 2 ^ (-22 : ℤ)) / S ≤ 2 ^ (-139 : ℤ) / S :=
    div_le_div_of_nonneg_right (by norm_num) hS.le
  have h3 : (2 : ℝ) ^ (-148 : ℤ) ≤ 2 ^ (-147 : ℤ) := by norm_num
  linarith

/-- **The claim's clause at element `(r, j)`**, about the value `o` stored there. -/
def ElemPost (d : Inst) (logits : Nat → Nat → F32) (temps : Nat → F32) (row_max : Nat → F32)
    (row_sum : Nat → F32) (r j : Nat) (o : F32) : Prop :=
  ((RowOk d temps row_max row_sum r) ∧ (LaneOk d logits temps row_max r j)) →
    ((o.isFinite = true) ∧ (o.isFinite = true ∧ ref_ok d logits temps row_max row_sum r j ∧
      wt_ok d logits temps row_max row_sum r j ∧ (row_sum r).isFinite = true ∧
      |(o.toReal) - (ref d logits temps row_max row_sum r j)| ≤
        (((tolW d) * (wt d logits temps row_max row_sum r j)) + ((tolS d) / ((row_sum r).toReal))) +
          (tol0 d)))

/-- `RowOk`, unpacked. -/
theorem rowOk_parts {d : Inst} {temps row_max row_sum : Nat → F32} {r : Nat}
    (h : RowOk d temps row_max row_sum r) :
    (d.hasTemps = true → (temps r).isFinite = true ∧ 0 < (temps r).toReal) ∧
      (row_max r).isFinite = true ∧ |(row_max r).toReal| ≤ mMax d ∧
      (row_sum r).isFinite = true ∧ (2 : ℝ) ^ (-32 : ℤ) ≤ (row_sum r).toReal := by
  obtain ⟨⟨⟨⟨ht, hm⟩, -, hmM⟩, hs⟩, -, hs32⟩ := h
  exact ⟨fun h => ⟨(ht h).1, (ht h).2.2⟩, hm, hmM, hs, hs32⟩

/-- **`ElemPost` from the two cases.** -/
theorem elem_of {d : Inst} {logits : Nat → Nat → F32} {temps row_max row_sum : Nat → F32}
    {r j : Nat} {o : F32}
    (hninf : RowOk d temps row_max row_sum r → logits r j = FloatV.negInf →
      o.isFinite = true ∧
        |o.toReal| ≤ 2 ^ (-139 : ℤ) / (row_sum r).toReal + 2 ^ (-147 : ℤ))
    (hfin : RowOk d temps row_max row_sum r → (logits r j).isFinite = true →
      y_ok d logits temps r j → |y d logits temps r j| ≤ yMax d →
      y d logits temps r j ≤ (row_max r).toReal + 64 →
      o.isFinite = true ∧
        |o.toReal - Real.exp (y d logits temps r j - (row_max r).toReal) / (row_sum r).toReal| ≤
          2 ^ (-21 : ℤ) * (Real.exp (y d logits temps r j - (row_max r).toReal) / (row_sum r).toReal *
            (|(row_max r).toReal - y d logits temps r j| + divW d * |y d logits temps r j| + 2)) +
          2 ^ (-139 : ℤ) / (row_sum r).toReal + 2 ^ (-147 : ℤ)) :
    ElemPost d logits temps row_max row_sum r j o := by
  rintro ⟨hrow, hlane⟩
  obtain ⟨-, hm, -, hs, -⟩ := rowOk_parts hrow
  rcases hlane with hni | ⟨⟨hxf, hyok, hyM⟩, -, -, hyle⟩
  · obtain ⟨hof, hb⟩ := hninf hrow hni
    have hnf : (logits r j).isFinite = false := by rw [hni]; exact negInf_not_finite
    have href : ref d logits temps row_max row_sum r j = 0 := by
      simp only [ref, hnf, Bool.false_eq_true, ite_false]
    have hwt : wt d logits temps row_max row_sum r j = 0 := by
      simp only [wt, hnf, Bool.false_eq_true, ite_false]
    refine ⟨hof, hof, ?_, ?_, hs, ?_⟩
    · intro h; rw [hnf] at h; cases h
    · intro h; rw [hnf] at h; cases h
    rw [href, hwt, sub_zero]
    simp only [tolW, tolS, tol0, mul_zero, zero_add]
    exact hb
  · obtain ⟨hof, hb⟩ := hfin hrow hxf hyok hyM hyle
    have href : ref d logits temps row_max row_sum r j =
        Real.exp (y d logits temps r j - (row_max r).toReal) / (row_sum r).toReal := by
      simp only [ref, hxf, ite_true]
    have hwt : wt d logits temps row_max row_sum r j =
        Real.exp (y d logits temps r j - (row_max r).toReal) / (row_sum r).toReal *
          (|(row_max r).toReal - y d logits temps r j| + divW d * |y d logits temps r j| + 2) := by
      simp only [wt, hxf, ite_true, href]
    refine ⟨hof, hof, ?_, ?_, hs, ?_⟩
    · intro _; exact ⟨hyok, hm, hs⟩
    · intro _; exact ⟨fun _ => ⟨hyok, hm, hs⟩, hm, hyok, hyok⟩
    rw [href, hwt]
    simp only [tolW, tolS, tol0]
    exact hb

/-- `−∞` through `tl.exp` and the division by `s`. -/
theorem ninf_tail {P : Platform} (hP : Device P) {t e s o : F32}
    (ht : t = FloatV.negInf ∨ (t.isFinite = true ∧ t.toReal ≤ -2 ^ 126))
    (he : P.math .exp .binary32 t e) (hs : s.isFinite = true)
    (hs32 : (2 : ℝ) ^ (-32 : ℤ) ≤ s.toReal) (ho : P.div .binary32 e s o) :
    o.isFinite = true ∧ |o.toReal| ≤ 2 ^ (-139 : ℤ) / s.toReal + 2 ^ (-147 : ℤ) := by
  obtain ⟨hef, hea⟩ := lane_junk hP.expF32 hP.expF32NegInf ht he
  have hspos : 0 < s.toReal := lt_of_lt_of_le (by positivity) hs32
  have he93 : |e.toReal| ≤ 2 ^ 93 := le_trans hea (by norm_num)
  obtain ⟨hof, hb⟩ := div_s (E := 0) (ρ := 0) (a := 2 ^ (-140 : ℤ) * (1 + 2 ^ (-20 : ℤ))) hP.divFull hef he93 le_rfl
    (by simpa using hea) hs hs32 ho
  refine ⟨hof, ?_⟩
  rw [zero_div, sub_zero, zero_mul, zero_add] at hb
  have h2 : (2 : ℝ) ^ (-140 : ℤ) * (1 + 2 ^ (-20 : ℤ)) * (1 + 2 ^ (-22 : ℤ)) / s.toReal ≤
      2 ^ (-139 : ℤ) / s.toReal := div_le_div_of_nonneg_right (by norm_num) hspos.le
  have h3 : (2 : ℝ) ^ (-148 : ℤ) ≤ 2 ^ (-147 : ℤ) := by norm_num
  linarith

/-- **One element without temperatures.** -/
theorem elem_notemp {P : Platform} (hP : Device P) {d : Inst} (hs : d.hasTemps = false)
    {logits : Nat → Nat → F32} {temps row_max row_sum : Nat → F32} {r j : Nat} {t e o : F32}
    (ht : FloatV.NaNEq (FloatV.sub (logits r j) (row_max r)) t) (he : P.math .exp .binary32 t e)
    (ho : P.div .binary32 e (row_sum r) o) :
    ElemPost d logits temps row_max row_sum r j o := by
  refine elem_of (fun hrow hni => ?_) (fun hrow hxf _ hyM hyle => ?_)
  · obtain ⟨-, hm, -, hsf, hs32⟩ := rowOk_parts hrow
    rw [hni] at ht
    rw [FloatV.sub_negInf_left b32_ieee hm] at ht
    exact ninf_tail hP (Or.inl (ht.eq negInf_isNaN32)) he hsf hs32 ho
  · obtain ⟨-, hm, hmM, hsf, hs32⟩ := rowOk_parts hrow
    have hy : y d logits temps r j = (logits r j).toReal := by simp [y, hs]
    have hyM' : yMax d = 2 ^ 126 := by simp [yMax, hs]; norm_num
    have hmM' : mMax d = 2 ^ 126 := by simp [mMax, hs]; norm_num
    have hdw : divW d = 0 := by simp [divW, hs]
    rw [hy] at hyM hyle ⊢
    rw [hyM'] at hyM
    rw [hmM'] at hmM
    rw [hdw]
    set D := (logits r j).toReal - (row_max r).toReal with hD
    obtain ⟨hef, he93, herr⟩ := lane_notemp hP.expF32 hxf hm hyM hmM (by linarith) ht he
    have hspos : 0 < (row_sum r).toReal := lt_of_lt_of_le (by positivity) hs32
    obtain ⟨hof, hb⟩ := div_s hP.divFull hef he93 (Real.exp_pos D).le herr hsf hs32 ho
    refine ⟨hof, ?_⟩
    rw [show |(row_max r).toReal - (logits r j).toReal| = |D| by rw [hD, abs_sub_comm]]
    refine fin_bound hspos (Real.exp_pos D).le ?_ hb
    have hu : uR = 1 / 16777216 := by unfold uR; norm_num
    have hη : etaR ≤ 1 / 2 ^ 140 := by unfold etaR; norm_num
    have hη0 := etaR_pos
    have hD0 := abs_nonneg D
    unfold rho
    rw [hu]
    norm_num
    nlinarith

/-- **One element with temperatures.** -/
theorem elem_temps {P : Platform} (hP : Device P) {fusion : Bool} {d : Inst} (hs : d.hasTemps = true)
    {logits : Nat → Nat → F32} {temps row_max row_sum : Nat → F32} {r j : Nat} {v t e o : F32}
    (hv : P.div .binary32 (logits r j) (temps r) v)
    (ht : AddRel fusion v (FloatV.neg (row_max r)) t) (he : P.math .exp .binary32 t e)
    (ho : P.div .binary32 e (row_sum r) o) :
    ElemPost d logits temps row_max row_sum r j o := by
  refine elem_of (fun hrow hni => ?_) (fun hrow hxf _ hyM hyle => ?_)
  · obtain ⟨hT, hm, hmM, hsf, hs32⟩ := rowOk_parts hrow
    obtain ⟨hTf, hTpos⟩ := hT hs
    rw [hni] at hv
    have hv' := div_negInf_pos hP.divF32InfDividend hTf hTpos hv
    rw [hv'] at ht
    have hmM' : mMax d = 2 ^ 17 := by simp [mMax, hs]; norm_num
    rw [hmM'] at hmM
    have hm20 : |(row_max r).toRat| ≤ 2 ^ 20 := by
      have h1 : ((|(row_max r).toRat| : ℚ) : ℝ) ≤ ((2 ^ 20 : ℚ) : ℝ) := by
        push_cast; rw [← FloatV.toReal_eq]; linarith [show (2 : ℝ) ^ 17 ≤ 2 ^ 20 by norm_num]
      exact_mod_cast h1
    exact ninf_tail hP (addRel_negInf hm hm20 ht) he hsf hs32 ho
  · obtain ⟨hT, hm, hmM, hsf, hs32⟩ := rowOk_parts hrow
    obtain ⟨hTf, hTpos⟩ := hT hs
    have hy : y d logits temps r j = (logits r j).toReal / (temps r).toReal := by simp [y, hs]
    have hyM' : yMax d = 2 ^ 16 := by simp [yMax, hs]; norm_num
    have hmM' : mMax d = 2 ^ 17 := by simp [mMax, hs]; norm_num
    have hdw : divW d = 2 := by simp [divW, hs]
    rw [hy] at hyM hyle ⊢
    rw [hyM'] at hyM
    rw [hmM'] at hmM
    rw [hdw]
    set Y := (logits r j).toReal / (temps r).toReal with hY
    obtain ⟨hvf, hvy⟩ := div_lane hP.divFull hxf hTf hTpos hyM hv
    set D := Y - (row_max r).toReal with hD
    obtain ⟨hef, he93, herr⟩ := lane_temps hP.expF32 hvf hvy hyM hm hmM (by linarith) ht he
    have hspos : 0 < (row_sum r).toReal := lt_of_lt_of_le (by positivity) hs32
    obtain ⟨hof, hb⟩ := div_s hP.divFull hef he93 (Real.exp_pos D).le herr hsf hs32 ho
    refine ⟨hof, ?_⟩
    rw [show |(row_max r).toReal - Y| = |D| by rw [hD, abs_sub_comm]]
    refine fin_bound hspos (Real.exp_pos D).le ?_ hb
    have hu : uR = 1 / 16777216 := by unfold uR; norm_num
    have hD0 := abs_nonneg D
    have hY0 := abs_nonneg Y
    unfold rho
    rw [hu]
    norm_num
    nlinarith

end Claims.SoftmaxWrite
