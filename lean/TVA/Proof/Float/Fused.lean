import TVA.Proof.Float.Tree

/-!
# Errors of fusable additions

With `enable_fp_fusion` (the default) the compiler may contract a product and an addition into
an `fma`, so the product enters the addition unrounded. The model does not track which operand
is a product: `AddRel fusion x y r` (`TVA.Triton.Arith`) allows the IEEE sum, and also the
rounding of `p + q` for exact `p`, `q` that round to the operands (`RoundsTo`). Such a result is
not within `u·|x + y| + η` of `x + y` (with `x = 1`, `y = −1` it may be about `2^-24` in
`float32` while `x + y = 0`), but it is within a bound relative to the operands' magnitudes:

* `RoundsTo.err`: an exact value that rounds to a finite `x` is within `|x|·u + η` of it, also
  above `maxVal`; `RoundsTo.abs_le`: so `|p| ≤ (1 + u)·|x| + η`.
* `FloatV.AddRel.err`: a fusable `x + y` of finite operands with `|x| + |y| ≤ maxVal/2 − 2η` is
  finite and within `3u·(|x| + |y|) + 4η` of `x + y`. A tree of such nodes is bounded by
  `Tree.eval_err_abs` with `δ = 3u` and `4η` (`TVA.Proof.Float.Sum`).
* `FloatV.mulAdd_err`: `tl.mul_add a b c` (two roundings, or one `fma`) is within
  `3u·(|a·b| + |c|) + 4η` of `a·b + c`.

Also: `AddRel.err_real`, `mulAdd_err_real` (on `toReal`), `AddRel.err_f32`, `mulAdd_err_f32`
(`float32`, room `2^126`, `3·2^-24·(…) + 2^-148`); `RoundsTo.lt_of_negInf` (an exact value that
rounds to `−∞` lies below `−maxVal`) and `AddRel.negInf_add_f32` (a fusable `−∞ + y`, as in
`tl.subc` of a masked lane, is `−∞` or a finite value at most `−2^126`).

The format must have infinities or a NaN (`specials ≠ .finite`), so that a finite rounding is not
an overflow, and `u ≤ 1/16` (at least 3 fraction bits): `float16`, `bfloat16`, `float32`,
`float64` and `float8e4nv`, not `float8e5` or `e2m1`.
-/
namespace TVA

variable {f : Format}

/-- **An exact value that rounds to a finite `x` is within one rounding's bound of `x`**,
`|x|·u + η`. -/
theorem RoundsTo.err (hf : f.Regular) (hs : f.specials ≠ .finite) {p : ℚ} {x : FloatV f}
    (h : RoundsTo p x) (hx : x.isFinite = true) : |p - x.toRat| ≤ |x.toRat| * f.u + f.eta := by
  rcases h with ⟨hfin, -, heq⟩ | ⟨hinf, heq⟩
  · have := Format.roundRat_rn_err_of_finite hf hs false hfin
    rw [heq] at this
    rw [abs_sub_comm]; exact this
  · exfalso
    have hxi : x.isInf = true := by unfold FloatV.isInf; rw [← heq]; exact hinf
    rw [(FloatV.isFinite_iff.mp hx).2] at hxi
    cases hxi

/-- An exact value that rounds to a finite `x` is at most `(1 + u)·|x| + η` in magnitude. -/
theorem RoundsTo.abs_le (hf : f.Regular) (hs : f.specials ≠ .finite) {p : ℚ} {x : FloatV f}
    (h : RoundsTo p x) (hx : x.isFinite = true) : |p| ≤ (1 + f.u) * |x.toRat| + f.eta := by
  have e := RoundsTo.err hf hs h hx
  have := abs_sub_abs_le_abs_sub p x.toRat
  nlinarith [abs_nonneg x.toRat]

/-- **An exact value that rounds to `−∞` is below `−maxVal`** (a format with infinities): what a
fused operand that is `−∞` may stand for. -/
theorem RoundsTo.lt_of_negInf {f : Format} (hf : f.Regular) (hs : f.specials = .ieee) {p : ℚ}
    (h : RoundsTo p (FloatV.negInf : FloatV f)) : p < -f.maxVal := by
  rcases h with ⟨-, hfin, -⟩ | ⟨hinf, heq⟩
  · rw [FloatV.negInf_isFinite hs] at hfin; cases hfin
  · rcases Format.roundRat_rn_cases hf hs false p with ⟨h1, -⟩ | ⟨h1, h2⟩
    · rw [(Format.isFinite_iff _).mp h1 |>.2] at hinf; cases hinf
    · rw [h1, FloatV.negInf_pat] at heq
      have hsg := congrArg f.sign heq
      rw [Format.sign_setSign, Format.sign_setSign] at hsg
      have hp : p < 0 := by simpa using hsg
      rw [abs_of_neg hp] at h2; linarith

namespace FloatV

/-- **A fusable addition** (`AddRel`, either `fusion`) of finite operands with room is finite
and within `3u·(|x| + |y|) + 4η` of `x + y`. Use it for `tl.addc` and for each node of a
reduction of products (`tl.sumc`). -/
theorem AddRel.err (hf : f.Regular) (hs : f.specials ≠ .finite) (hu : f.u ≤ 1 / 16) {fusion : Bool}
    {x y r : FloatV f} (h : AddRel fusion x y r) (hx : x.isFinite = true) (hy : y.isFinite = true)
    (hM : |x.toRat| + |y.toRat| ≤ f.maxVal / 2 - 2 * f.eta) :
    r.isFinite = true ∧
      |r.toRat - (x.toRat + y.toRat)| ≤ 3 * f.u * (|x.toRat| + |y.toRat|) + 4 * f.eta := by
  have hu0 := Format.u_nonneg (f := f)
  have he0 := Format.eta_nonneg (f := f)
  have hmax0 := Format.maxVal_pos hf
  have hxy : |x.toRat + y.toRat| ≤ |x.toRat| + |y.toRat| := abs_add_le _ _
  have hS0 : 0 ≤ |x.toRat| + |y.toRat| := by positivity
  rcases h with hne | ⟨-, hfu⟩
  · -- the IEEE sum
    obtain ⟨hfin, herr⟩ := add_err hf hx hy (by linarith)
    rw [hne.eq (isFinite_iff.mp hfin).1]
    refine ⟨hfin, herr.trans ?_⟩
    nlinarith [mul_le_mul_of_nonneg_right hxy hu0]
  · rcases hfu with ⟨p, q, hp, hq, -, z, hne⟩ | ⟨p, -, hyi, -⟩ | ⟨q, -, hxi, -⟩
    · have ep := RoundsTo.err hf hs hp hx
      have eq := RoundsTo.err hf hs hq hy
      have hpq : |p + q| ≤ (1 + f.u) * (|x.toRat| + |y.toRat|) + 2 * f.eta := by
        have h1 := abs_sub_abs_le_abs_sub p x.toRat
        have h2 := abs_sub_abs_le_abs_sub q y.toRat
        have := abs_add_le p q
        nlinarith
      have hpqM : |p + q| ≤ f.maxVal := by nlinarith
      obtain ⟨hfin, herr⟩ := ofPat_roundRat_err hf false z hpqM
      rw [hne.eq (isFinite_iff.mp hfin).1]
      refine ⟨hfin, ?_⟩
      have e : (ofPat (f.roundRat .rn false z (p + q)) : FloatV f).toRat - (x.toRat + y.toRat) =
          ((ofPat (f.roundRat .rn false z (p + q)) : FloatV f).toRat - (p + q)) +
            (p - x.toRat) + (q - y.toRat) := by ring
      rw [e]
      have t1 := abs_add_le (((ofPat (f.roundRat .rn false z (p + q)) : FloatV f).toRat - (p + q)) +
        (p - x.toRat)) (q - y.toRat)
      have t2 := abs_add_le ((ofPat (f.roundRat .rn false z (p + q)) : FloatV f).toRat - (p + q))
        (p - x.toRat)
      have hb : |p + q| * f.u ≤ ((1 + f.u) * (|x.toRat| + |y.toRat|) + 2 * f.eta) * f.u :=
        mul_le_mul_of_nonneg_right hpq hu0
      nlinarith [mul_nonneg hu0 hS0, mul_nonneg (mul_nonneg hu0 hu0) hS0, mul_nonneg hu0 he0]
    · exfalso; rw [(isFinite_iff.mp hy).2] at hyi; cases hyi
    · exfalso; rw [(isFinite_iff.mp hx).2] at hxi; cases hxi

/-- **`tl.mul_add a b c`**: the product rounded then the sum rounded, or one `fma`. Finite
operands with room give a finite result within `3u·(|a·b| + |c|) + 4η` of `a·b + c`. -/
theorem mulAdd_err (hf : f.Regular) (hu : f.u ≤ 1 / 16) {fusion : Bool} {a b c r : FloatV f}
    (h : NaNEq (add (mul a b) c) r ∨ (fusion = true ∧ NaNEq (fma a b c) r))
    (ha : a.isFinite = true) (hb : b.isFinite = true) (hc : c.isFinite = true)
    (hM : |a.toRat * b.toRat| + |c.toRat| ≤ f.maxVal / 2 - 2 * f.eta) :
    r.isFinite = true ∧
      |r.toRat - (a.toRat * b.toRat + c.toRat)| ≤ 3 * f.u * (|a.toRat * b.toRat| + |c.toRat|) + 4 * f.eta := by
  have hu0 := Format.u_nonneg (f := f)
  have he0 := Format.eta_nonneg (f := f)
  have hmax0 := Format.maxVal_pos hf
  have hS0 : 0 ≤ |a.toRat * b.toRat| + |c.toRat| := by positivity
  have hsum : |a.toRat * b.toRat + c.toRat| ≤ |a.toRat * b.toRat| + |c.toRat| := abs_add_le _ _
  have hab0 := abs_nonneg (a.toRat * b.toRat)
  have hc0 := abs_nonneg c.toRat
  have hu1 : f.u * |a.toRat * b.toRat| ≤ 1 / 16 * |a.toRat * b.toRat| := mul_le_mul_of_nonneg_right hu hab0
  rcases h with hne | ⟨-, hne⟩
  · obtain ⟨hpf, hpe⟩ := mul_err hf ha hb (by linarith)
    have hp : |(mul a b).toRat| ≤ (1 + f.u) * |a.toRat * b.toRat| + f.eta := by
      have := abs_sub_abs_le_abs_sub (mul a b).toRat (a.toRat * b.toRat)
      nlinarith [abs_nonneg (a.toRat * b.toRat)]
    have hpc : |(mul a b).toRat + c.toRat| ≤ (1 + f.u) * |a.toRat * b.toRat| + f.eta + |c.toRat| :=
      (abs_add_le _ _).trans (by linarith)
    obtain ⟨hrf, hre⟩ := add_err hf hpf hc (by linarith)
    rw [hne.eq (isFinite_iff.mp hrf).1]
    refine ⟨hrf, ?_⟩
    have e : (add (mul a b) c).toRat - (a.toRat * b.toRat + c.toRat) =
        ((add (mul a b) c).toRat - ((mul a b).toRat + c.toRat)) + ((mul a b).toRat - a.toRat * b.toRat) := by
      ring
    rw [e]
    have t := abs_add_le ((add (mul a b) c).toRat - ((mul a b).toRat + c.toRat))
      ((mul a b).toRat - a.toRat * b.toRat)
    have hb2 : |(mul a b).toRat + c.toRat| * f.u ≤
        ((1 + f.u) * |a.toRat * b.toRat| + f.eta + |c.toRat|) * f.u := mul_le_mul_of_nonneg_right hpc hu0
    nlinarith [mul_nonneg hu0 (abs_nonneg (a.toRat * b.toRat)), mul_nonneg hu0 (abs_nonneg c.toRat),
      mul_nonneg (mul_nonneg hu0 hu0) (abs_nonneg (a.toRat * b.toRat)), mul_nonneg hu0 he0]
  · obtain ⟨hrf, hre⟩ := fma_err hf ha hb hc (by linarith)
    rw [hne.eq (isFinite_iff.mp hrf).1]
    refine ⟨hrf, hre.trans ?_⟩
    nlinarith [mul_le_mul_of_nonneg_right hsum hu0]

/-! ## On real values, `float32` forms, `−∞` -/

/-- **A fusable addition on real values** (`tl.addc`, a node of `tl.sumc`): finite operands with
room give a finite result within `3u·(|x| + |y|) + 4η` of `x + y`. -/
theorem AddRel.err_real (hf : f.Regular) (hs : f.specials ≠ .finite) (hu : f.u ≤ 1 / 16)
    {fusion : Bool} {x y r : FloatV f} (h : AddRel fusion x y r) (hx : x.isFinite = true)
    (hy : y.isFinite = true)
    (hM : |x.toReal| + |y.toReal| ≤ (f.maxVal : ℝ) / 2 - 2 * (f.eta : ℝ)) :
    r.isFinite = true ∧
      |r.toReal - (x.toReal + y.toReal)| ≤ 3 * (f.u : ℝ) * (|x.toReal| + |y.toReal|) + 4 * (f.eta : ℝ) := by
  have hM' : |x.toRat| + |y.toRat| ≤ f.maxVal / 2 - 2 * f.eta := by
    unfold toReal at hM; exact_mod_cast hM
  obtain ⟨h1, h2⟩ := AddRel.err hf hs hu h hx hy hM'
  refine ⟨h1, ?_⟩
  unfold toReal; exact_mod_cast h2

/-- **A fusable `float32` addition** with room `2^126`: finite, within
`3·2^-24·(|x| + |y|) + 2^-148`. -/
theorem AddRel.err_f32 {fusion : Bool} {x y r : F32} (h : AddRel fusion x y r)
    (hx : x.isFinite = true) (hy : y.isFinite = true)
    (hmax : |x.toReal| + |y.toReal| ≤ (2 : ℝ) ^ (126 : ℤ)) :
    r.isFinite = true ∧ |r.toReal - (x.toReal + y.toReal)| ≤
      3 * (2 : ℝ) ^ (-24 : ℤ) * (|x.toReal| + |y.toReal|) + (2 : ℝ) ^ (-148 : ℤ) := by
  have hu : Format.binary32.u ≤ 1 / 16 := by rw [Format.binary32_u]; norm_num
  obtain ⟨h1, h2⟩ := AddRel.err_real Format.binary32_regular (by decide) hu h hx hy
    (by rw [Format.binary32_maxVal_real, Format.binary32_eta_real]
        exact hmax.trans (by norm_num))
  rw [Format.binary32_u_real, Format.binary32_eta_real] at h2
  refine ⟨h1, h2.trans (le_of_eq ?_)⟩
  norm_num

/-- **`tl.mul_add a b c` on real values** (two roundings, or one `fma`): finite operands with
room give a finite result within `3u·(|a·b| + |c|) + 4η` of `a·b + c`. -/
theorem mulAdd_err_real (hf : f.Regular) (hu : f.u ≤ 1 / 16) {fusion : Bool} {a b c r : FloatV f}
    (h : NaNEq (add (mul a b) c) r ∨ (fusion = true ∧ NaNEq (fma a b c) r))
    (ha : a.isFinite = true) (hb : b.isFinite = true) (hc : c.isFinite = true)
    (hM : |a.toReal * b.toReal| + |c.toReal| ≤ (f.maxVal : ℝ) / 2 - 2 * (f.eta : ℝ)) :
    r.isFinite = true ∧ |r.toReal - (a.toReal * b.toReal + c.toReal)| ≤
      3 * (f.u : ℝ) * (|a.toReal * b.toReal| + |c.toReal|) + 4 * (f.eta : ℝ) := by
  have hM' : |a.toRat * b.toRat| + |c.toRat| ≤ f.maxVal / 2 - 2 * f.eta := by
    unfold toReal at hM; exact_mod_cast hM
  obtain ⟨h1, h2⟩ := mulAdd_err hf hu h ha hb hc hM'
  refine ⟨h1, ?_⟩
  unfold toReal; exact_mod_cast h2

/-- **`tl.mul_add a b c` on `float32`** with room `2^126`: finite, within
`3·2^-24·(|a·b| + |c|) + 2^-148`. -/
theorem mulAdd_err_f32 {fusion : Bool} {a b c r : F32}
    (h : NaNEq (add (mul a b) c) r ∨ (fusion = true ∧ NaNEq (fma a b c) r))
    (ha : a.isFinite = true) (hb : b.isFinite = true) (hc : c.isFinite = true)
    (hmax : |a.toReal * b.toReal| + |c.toReal| ≤ (2 : ℝ) ^ (126 : ℤ)) :
    r.isFinite = true ∧ |r.toReal - (a.toReal * b.toReal + c.toReal)| ≤
      3 * (2 : ℝ) ^ (-24 : ℤ) * (|a.toReal * b.toReal| + |c.toReal|) + (2 : ℝ) ^ (-148 : ℤ) := by
  have hu : Format.binary32.u ≤ 1 / 16 := by rw [Format.binary32_u]; norm_num
  obtain ⟨h1, h2⟩ := mulAdd_err_real Format.binary32_regular hu h ha hb hc
    (by rw [Format.binary32_maxVal_real, Format.binary32_eta_real]
        exact hmax.trans (by norm_num))
  rw [Format.binary32_u_real, Format.binary32_eta_real] at h2
  refine ⟨h1, h2.trans (le_of_eq ?_)⟩
  norm_num

/-- **A fusable `−∞ + y`** on `float32` (`tl.subc` of a masked lane minus a finite maximum), for
a finite `y` with `|y| ≤ 2^120`: `−∞`, or a finite value at most `−2^126` (an `fma` whose product
overflowed may round back below `−maxVal`). -/
theorem AddRel.negInf_add_f32 {fusion : Bool} {y r : F32} (hy : y.isFinite = true)
    (hy120 : |y.toRat| ≤ 2 ^ 120) (h : AddRel fusion negInf y r) :
    r = negInf ∨ (r.isFinite = true ∧ r.toReal ≤ -2 ^ 126) := by
  have hf := Format.binary32_regular
  have hs : Format.binary32.specials = .ieee := rfl
  rcases h with hne | ⟨-, hfu⟩
  · left
    rw [add_negInf_left hs hy] at hne
    exact hne.eq (negInf_isNaN hs)
  · rcases hfu with ⟨p, q, hp, hq, -, z, hne⟩ | ⟨p, -, hyi, -⟩ | ⟨q, -, -, hr⟩
    · have hpl := RoundsTo.lt_of_negInf hf hs hp
      have hql := RoundsTo.abs_le hf (by decide) hq hy
      rw [Format.binary32_u, Format.binary32_eta] at hql
      have hmx := Format.binary32_maxVal_lt
      have hmx2 : (2 : ℚ) ^ 127 ≤ Format.binary32.maxVal := by
        rw [Format.binary32_maxVal]; norm_num
      have hqb : |q| ≤ 2 ^ 121 := by
        have : (1 + (2 : ℚ) ^ (-24 : ℤ)) * |y.toRat| ≤ (1 + 2 ^ (-24 : ℤ)) * 2 ^ 120 :=
          mul_le_mul_of_nonneg_left hy120 (by positivity)
        have h2 : (1 + (2 : ℚ) ^ (-24 : ℤ)) * 2 ^ 120 + 2 ^ (-150 : ℤ) ≤ 2 ^ 121 := by norm_num
        linarith
      have hpq : p + q < -Format.binary32.maxVal + 2 ^ 121 := by
        have := (abs_le.mp hqb).2; linarith
      have hneg : p + q < 0 := by
        have : (2 : ℚ) ^ 121 < 2 ^ 127 := by norm_num
        linarith
      rcases Format.roundRat_rn_neg_cases hf hs z hneg with ⟨hfin, -⟩ | ⟨hinf, -⟩
      · right
        have hlt := Format.roundRat_rn_lt hf (by decide) z (p + q)
        have hof : (ofPat (Format.binary32.roundRat .rn false z (p + q)) : F32).isFinite = true := by
          rw [isFinite_ofPat hlt]; exact hfin
        rw [hne.eq_of_isFinite hof]
        refine ⟨hof, ?_⟩
        have herr := Format.roundRat_rn_err_of_finite hf (by decide) z hfin
        have hv := abs_toRat_le_maxVal hf hof
        rw [toRat_ofPat hlt] at hv
        rw [toReal_eq, toRat_ofPat hlt]
        set v := Format.binary32.toRat (Format.binary32.roundRat .rn false z (p + q))
        rw [Format.binary32_u, Format.binary32_eta] at herr
        have h1 := (abs_le.mp herr).2
        have h2 : |v| * (2 : ℚ) ^ (-24 : ℤ) ≤ Format.binary32.maxVal * 2 ^ (-24 : ℤ) :=
          mul_le_mul_of_nonneg_right hv (by positivity)
        have h3 : v ≤ -2 ^ 126 := by
          have h4 : Format.binary32.maxVal * (2 : ℚ) ^ (-24 : ℤ) ≤ 2 ^ 128 * 2 ^ (-24 : ℤ) :=
            mul_le_mul_of_nonneg_right hmx.le (by positivity)
          have h5 : -(2 : ℚ) ^ 127 + 2 ^ 121 + 2 ^ 128 * 2 ^ (-24 : ℤ) + 2 ^ (-150 : ℤ) ≤ -2 ^ 126 := by
            norm_num
          linarith
        exact_mod_cast h3
      · left
        have e : (ofPat (Format.binary32.roundRat .rn false z (p + q)) : F32) = negInf := by
          rw [hinf]; rfl
        rw [e] at hne
        exact hne.eq (negInf_isNaN hs)
    · rw [(isFinite_iff.mp hy).2] at hyi; cases hyi
    · left; exact hr

end FloatV

end TVA
