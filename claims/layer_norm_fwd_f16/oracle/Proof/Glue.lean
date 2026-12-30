import Claim
import TVA.Proof
import Proof.Row

/-!
# Float facts for the kernel's operations

Each lemma turns what the model allows for one operation (`AddRel`, `NaNEq`, a device fact) into a
bound on real values, in the form the stages of `Proof.Row` take: `LaneErr` for the subtractions,
`3u d² + 4η` for the squares, and so on.
-/

namespace Claims.LayerNormFwdF16

open TVA

set_option maxHeartbeats 800000

/-- The arithmetic of a fused subtraction: one operand exact, the other within one rounding, and the
sum rounded once. -/
theorem lane_sub_core (a b p q res u η : ℚ) (hu : 0 ≤ u) (hu1 : u ≤ 1) (hη : 0 ≤ η)
    (hres : |res - (p + q)| ≤ |p + q| * u + η) (hp : |p - a| ≤ |a| * u + η)
    (hq : |q + b| ≤ |b| * u + η) (hpq : p = a ∨ q = -b) :
    |res - (a - b)| ≤ u * |a - b| + u * (1 + u) * (|a| + |b|) + 3 * η := by
  have ha := abs_nonneg a
  have hb := abs_nonneg b
  have hab := abs_nonneg (a - b)
  have hua : 0 ≤ u * (1 + u) * |a| := by positivity
  have hub : 0 ≤ u * (1 + u) * |b| := by positivity
  have huη : u * η ≤ η := by nlinarith
  rcases hpq with rfl | rfl
  · have h1 : |p + q| ≤ |p - b| + (|b| * u + η) := by
      have : p + q = (p - b) + (q + b) := by ring
      rw [this]; exact (abs_add_le _ _).trans (by linarith)
    have h2 : |res - (p - b)| ≤ |res - (p + q)| + |q + b| := by
      have : res - (p - b) = (res - (p + q)) + (q + b) := by ring
      rw [this]; exact abs_add_le _ _
    nlinarith [mul_le_mul_of_nonneg_right h1 hu]
  · have h1 : |p + -b| ≤ |a - b| + (|a| * u + η) := by
      have : p + (-b) = (a - b) + (p - a) := by ring
      rw [this]; exact (abs_add_le _ _).trans (by linarith)
    have h2 : |res - (a - b)| ≤ |res - (p + -b)| + |p - a| := by
      have : res - (a - b) = (res - (p + -b)) + (p - a) := by ring
      rw [this]; exact abs_add_le _ _
    nlinarith [mul_le_mul_of_nonneg_right h1 hu]

/-- **A fusable subtraction** `x - m` of finite `float32` values of moderate size: finite, with the
lane error `LaneErr`. -/
theorem lane_sub {fusion : Bool} {x m r : F32} (hx : x.isFinite = true) (hm : m.isFinite = true)
    (hxb' : |x.toReal| ≤ 2 ^ 20) (hmb' : |m.toReal| ≤ 2 ^ 20)
    (h : AddRel fusion x (FloatV.neg m) r) :
    r.isFinite = true ∧ LaneErr x.toReal m.toReal r.toReal := by
  have hxb : |x.toRat| ≤ 2 ^ 20 := by unfold FloatV.toReal at hxb'; exact_mod_cast hxb'
  have hmb : |m.toRat| ≤ 2 ^ 20 := by unfold FloatV.toReal at hmb'; exact_mod_cast hmb'
  have hf := Format.binary32_regular
  have hs : Format.binary32.specials ≠ Format.Specials.finite := by
    rw [(Format.binary32_std.ieee)]; decide
  have hu : Format.binary32.u = 2 ^ (-24 : ℤ) := Format.binary32_u
  have he : Format.binary32.eta = 2 ^ (-150 : ℤ) := Format.binary32_eta
  have hM : (Format.binary32.maxVal : ℚ) = (2 ^ 24 - 1) * 2 ^ 104 := Format.binary32_maxVal
  have hmn : (FloatV.neg m).isFinite = true := (FloatV.isFinite_neg m).trans hm
  have hmnr : (FloatV.neg m).toRat = -m.toRat := FloatV.toRat_neg m
  have hu0 : (0 : ℚ) ≤ 2 ^ (-24 : ℤ) := by positivity
  have hu1 : (2 : ℚ) ^ (-24 : ℤ) ≤ 1 := by norm_num
  have hη0 : (0 : ℚ) ≤ 2 ^ (-150 : ℤ) := by positivity
  have hmaxv22 : (2 : ℚ) ^ 22 ≤ Format.binary32.maxVal := by rw [hM]; norm_num
  have habs : |x.toRat + (FloatV.neg m).toRat| ≤ 2 ^ 21 := by
    rw [hmnr]
    calc _ ≤ |x.toRat| + |-m.toRat| := abs_add_le _ _
      _ ≤ 2 ^ 20 + 2 ^ 20 := by rw [abs_neg]; linarith
      _ = 2 ^ 21 := by norm_num
  have hmaxv : (2 : ℚ) ^ 21 ≤ Format.binary32.maxVal := by rw [hM]; norm_num
  have key : r.isFinite = true ∧ |r.toRat - (x.toRat - m.toRat)| ≤
      2 ^ (-24 : ℤ) * |x.toRat - m.toRat| + 2 ^ (-24 : ℤ) * (1 + 2 ^ (-24 : ℤ)) *
        (|x.toRat| + |m.toRat|) + 3 * 2 ^ (-150 : ℤ) := by
    have h1 : 0 ≤ 2 ^ (-24 : ℤ) * (1 + 2 ^ (-24 : ℤ)) * (|x.toRat| + |m.toRat|) := by positivity
    rcases h with hne | ⟨-, hfu⟩
    · obtain ⟨hfin, herr⟩ := FloatV.add_err hf hx hmn (habs.trans hmaxv)
      rw [hne.eq (FloatV.isFinite_iff.mp hfin).1]
      refine ⟨hfin, ?_⟩
      rw [hmnr, ← sub_eq_add_neg, hu, he] at herr
      have h2 : |x.toRat - m.toRat| * 2 ^ (-24 : ℤ) = 2 ^ (-24 : ℤ) * |x.toRat - m.toRat| :=
        mul_comm _ _
      linarith
    · rcases hfu with ⟨p, q, hp, hq, hpq, z, hne⟩ | ⟨p, -, hyi, -⟩ | ⟨q, -, hxi, -⟩
      · have ep := RoundsTo.err hf hs hp hx
        have eq := RoundsTo.err hf hs hq hmn
        rw [hmnr, hu, he] at eq
        rw [hu, he] at ep
        rw [abs_neg] at eq
        have hpq' : |p + q| ≤ 2 ^ 22 := by
          have := abs_add_le p q
          have h3 : |p| ≤ |x.toRat| + (|x.toRat| * 2 ^ (-24 : ℤ) + 2 ^ (-150 : ℤ)) := by
            have := abs_sub_abs_le_abs_sub p x.toRat; linarith [abs_sub_comm p x.toRat]
          have h4 : |q| ≤ |m.toRat| + (|m.toRat| * 2 ^ (-24 : ℤ) + 2 ^ (-150 : ℤ)) := by
            have := abs_sub_abs_le_abs_sub q (-m.toRat); rw [abs_neg] at this
            linarith [abs_sub_comm q (-m.toRat)]
          norm_num at h3 h4 ⊢
          nlinarith [abs_nonneg p, abs_nonneg q]
        obtain ⟨hfin, herr⟩ := FloatV.ofPat_roundRat_err hf false z (hpq'.trans hmaxv22)
        rw [hne.eq (FloatV.isFinite_iff.mp hfin).1]
        refine ⟨hfin, ?_⟩
        rw [hu, he] at herr
        have := lane_sub_core x.toRat m.toRat p q _ (2 ^ (-24 : ℤ)) (2 ^ (-150 : ℤ)) hu0 hu1 hη0
          herr ep (by rw [show q + m.toRat = q - -m.toRat by ring]; exact eq) (by rwa [hmnr] at hpq)
        exact this
      · exfalso; rw [(FloatV.isFinite_iff.mp hmn).2] at hyi; cases hyi
      · exfalso; rw [(FloatV.isFinite_iff.mp hx).2] at hxi; cases hxi
  obtain ⟨hfin, herr⟩ := key
  refine ⟨hfin, ?_⟩
  unfold LaneErr u32 eta32 FloatV.toReal
  have := (Rat.cast_le (K := ℝ)).mpr herr
  push_cast at this
  convert this using 2

/-- `+0 + x`: the first trip's `_mean += a` is within one rounding of `a`. -/
theorem add_zero_lane {x r : F32} (hx : x.isFinite = true) (hb : |x.toReal| ≤ 2 ^ 20)
    (h : FloatV.NaNEq (FloatV.add (FloatV.ofPat 0) x) r) :
    r.isFinite = true ∧ |r.toReal - x.toReal| ≤ u32 * |x.toReal| + eta32 := by
  have h0 := FloatV.toReal_ofPat_zero (f := Format.binary32)
  obtain ⟨hfin, herr⟩ := h.add_err_f32 FloatV.isFinite_zero_f32 hx
    (by rw [h0, zero_add]; exact hb.trans (by norm_num))
  rw [h0, zero_add] at herr
  exact ⟨hfin, herr⟩

/-- `d·d + 0` (a fused square): within `3u d² + 4η` of `d²`. -/
theorem muladd_sq {fusion : Bool} {d r : F32} (hd : d.isFinite = true) (hb : |d.toReal| ≤ 2 ^ 20)
    (h : FloatV.NaNEq (FloatV.add (FloatV.mul d d) (FloatV.ofPat 0)) r ∨
      (fusion = true ∧ FloatV.NaNEq (FloatV.fma d d (FloatV.ofPat 0)) r)) :
    r.isFinite = true ∧ |r.toReal - d.toReal ^ 2| ≤ 3 * u32 * d.toReal ^ 2 + 4 * eta32 := by
  have h0 := FloatV.toReal_ofPat_zero (f := Format.binary32)
  obtain ⟨hfin, herr⟩ := FloatV.mulAdd_err_f32 h hd hd FloatV.isFinite_zero_f32 (by
    rw [h0, abs_zero, add_zero, abs_mul]
    exact (mul_le_mul hb hb (abs_nonneg _) (by positivity)).trans (by norm_num))
  rw [h0, abs_zero, add_zero, add_zero, abs_mul_self, ← sq] at herr
  refine ⟨hfin, herr.trans (le_of_eq ?_)⟩
  unfold u32 eta32; norm_num

/-- **A `tl.sum` of `n ≤ 2^15` finite `float32` lanes with tree depth at most `D ≤ 15`** (IEEE
additions, any tree): finite, within `((1+u)^D − 1) Σ|l| + η (n−1) (1+u)^D` of the exact sum
(`sum_err_approx` with exact leaves). -/
theorem sum_real {n D : ℕ} (hD : D ≤ 15) (hn : n ≤ 2 ^ 15) (l : ℕ → F32) {t : Tree} {S : F32}
    (hcov : t.Covers n) (hd : t.depth ≤ D) (heval : t.Eval (AddRel false) l S)
    (hfin : ∀ i, i < n → (l i).isFinite = true)
    (hb : ∀ i, i < n → |(l i).toReal| ≤ 2 ^ 40) :
    S.isFinite = true ∧
      |S.toReal - ∑ i ∈ Finset.range n, (l i).toReal| ≤
        ((1 + u32) ^ D - 1) * ∑ i ∈ Finset.range n, |(l i).toReal| +
          eta32 * ((n - 1 : ℕ) : ℝ) * (1 + u32) ^ D := by
  have hp := one_add_u_pow_le hD
  have hp0 : 0 ≤ (1 + u32) ^ D := by unfold u32; positivity
  have hA0 : 0 ≤ ∑ i ∈ Finset.range n, |(l i).toReal| := Finset.sum_nonneg fun i _ => abs_nonneg _
  have hA : ∑ i ∈ Finset.range n, |(l i).toReal| ≤ 2 ^ 55 := by
    calc _ ≤ ∑ i ∈ Finset.range n, (2 : ℝ) ^ 40 :=
          Finset.sum_le_sum fun i hi => hb i (Finset.mem_range.mp hi)
      _ = n * 2 ^ 40 := by simp
      _ ≤ 2 ^ 15 * 2 ^ 40 := by gcongr; exact_mod_cast hn
      _ = 2 ^ 55 := by norm_num
  have hn' : ((n - 1 : ℕ) : ℝ) ≤ 2 ^ 15 := by exact_mod_cast (show n - 1 ≤ 2 ^ 15 by omega)
  have hc : ((((1 + 2 ^ (-24 : ℤ)) ^ D - 1 : ℚ)) : ℝ) = (1 + u32) ^ D - 1 := by
    unfold u32; push_cast; ring
  obtain ⟨hfinS, herr⟩ := sum_err_approx Format.binary32_regular (a := fun i => (l i).toReal)
    (ρ := 0) (ε := 0) (c := (1 + 2 ^ (-24 : ℤ)) ^ D - 1) hcov hd heval
    (fun i hi => ⟨hfin i hi, by simp⟩) (by rw [Format.binary32_u]; linarith) (by
      rw [hc, Format.binary32_eta_real, Format.binary32_maxVal_real]
      simp only [one_mul, add_zero, add_sub_cancel]
      have e1 : (1 + u32) ^ D * ∑ i ∈ Finset.range n, |(l i).toReal| ≤ 2 * 2 ^ 55 :=
        mul_le_mul hp hA hA0 (by norm_num)
      have e2 : (2 : ℝ) ^ (-150 : ℤ) * ((n - 1 : ℕ) : ℝ) * (1 + u32) ^ D ≤
          2 ^ (-150 : ℤ) * 2 ^ 15 * 2 := by gcongr
      norm_num at e1 e2 ⊢
      linarith)
  refine ⟨hfinS, ?_⟩
  rw [hc, Format.binary32_eta_real] at herr
  simp only [zero_mul, zero_add, add_zero, Finset.sum_const_zero, one_mul, add_sub_cancel] at herr
  unfold eta32
  exact herr

/-- **The constant `1` of line 81**, as a `float32`: exactly `1`. -/
theorem litF32_one : (FloatV.litF32 (FloatV.ofPat 4607182418800017408 : F64)).isFinite = true ∧
    (FloatV.litF32 (FloatV.ofPat 4607182418800017408 : F64)).toReal = 1 := by
  rw [FloatV.litF32_one]; exact ⟨FloatV.isFinite_ofRat_one_f32, FloatV.toReal_ofRat_one_f32⟩

/-- **`N` as a `float32` scalar** (`tl.itof` of the `int32` `N`, line 72): exact for `N < 2^24`. -/
theorem itof_exact {N : ℕ} (hN : N < 2 ^ 24) {r : F32}
    (h : tl.ItofRel .binary32 ((IntV.ofNat N : I32).toInt) r) :
    r.isFinite = true ∧ r.toReal = N := by
  rw [IntV.I32.toInt_ofNat (by omega)] at h
  obtain ⟨h1, h2⟩ := tl.ItofRel.binary32_exact (by rw [abs_of_nonneg (by positivity)]; exact_mod_cast hN.le) h
  exact ⟨h1, by rw [h2]; simp⟩

/-- **A fusable addition** (`tl.addc`) of finite `float32` values with room: finite, within
`3u(|x| + |y|) + 4η` of `x + y`. (The kit's `AddRel.err_f32` asks room `2^126`; `eps` may reach
`2^126` here.) -/
theorem addc_real {fusion : Bool} {x y r : F32} (hx : x.isFinite = true) (hy : y.isFinite = true)
    (hb : |x.toReal| + |y.toReal| ≤ 2 ^ 126 + 2 ^ 111)
    (h : AddRel fusion x y r) :
    r.isFinite = true ∧
      |r.toReal - (x.toReal + y.toReal)| ≤ 3 * u32 * (|x.toReal| + |y.toReal|) + 4 * eta32 := by
  obtain ⟨hfin, herr⟩ := FloatV.AddRel.err_real Format.binary32_regular (by decide)
    (by rw [Format.binary32_u]; norm_num) h hx hy
    (by rw [Format.binary32_maxVal_real, Format.binary32_eta_real]; exact hb.trans (by norm_num))
  rw [Format.binary32_u_real, Format.binary32_eta_real] at herr
  exact ⟨hfin, herr⟩

/-- **`tl.mul_add a b c`** of finite `float32` values with room: finite, within
`3u(|a b| + |c|) + 4η` of `a b + c`. -/
theorem muladd_lane {fusion : Bool} {a b c r : F32} (ha : a.isFinite = true) (hb : b.isFinite = true)
    (hc : c.isFinite = true) (hroom : |a.toReal * b.toReal| + |c.toReal| ≤ 2 ^ 40)
    (h : FloatV.NaNEq (FloatV.add (FloatV.mul a b) c) r ∨
      (fusion = true ∧ FloatV.NaNEq (FloatV.fma a b c) r)) :
    r.isFinite = true ∧ |r.toReal - (a.toReal * b.toReal + c.toReal)| ≤
      3 * u32 * (|a.toReal * b.toReal| + |c.toReal|) + 4 * eta32 := by
  obtain ⟨hfin, herr⟩ := FloatV.mulAdd_err_f32 h ha hb hc (hroom.trans (by norm_num))
  refine ⟨hfin, herr.trans (le_of_eq ?_)⟩
  unfold u32 eta32; norm_num

end Claims.LayerNormFwdF16
