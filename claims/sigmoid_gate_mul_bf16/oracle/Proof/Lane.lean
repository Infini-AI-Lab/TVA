import Claim
import TVA.Proof
import Proof.Real

/-!
# `sigmoid_gate_mul_bf16`: one lane

`lane`: for finite `bfloat16` inputs `a` (the row's gate) and `b` (an element of the row), every
result the device facts allow for the lane's chain (the widening of `a`, `tl.sigmoid`'s negation,
`tl.exp`, `1 + ·` and `/`, the widening of `b`, the product `b·S`, the rounding to `bfloat16`)
satisfies `YOk d a b`:

* `a ≤ -89` (`lane_under`): `tl.exp(-a)` is `+∞` (`Device.ExpF32Overflow`), `1 + ∞ = ∞`, `1/∞ = +0`
  (`Device.DivF32InfDivisor`), so the product and the output are zeros;
* `a > -89`, so `a ≥ -88.5` (`bf16_gap`; `lane_main`): `Device.ExpF32`, the IEEE sum,
  `Device.DivFull` and `sig_err` put the sigmoid within `2^-16` of `σ(a)`; the product is one
  IEEE rounding, the conversion one rounding to `bfloat16` (`bf16_cvt_near`, also just above
  `bfloat16`'s range), and `out_err` gives the tolerance.
-/

namespace Claims.SigmoidGateMul

open TVA

/-- An output `o` for the gate `a` and the input `b` is right: the spec's clause `out_ok` at one
element (`sig`, `yTol` of the claim). -/
def YOk (d : Inst) (a b o : BF16) : Prop :=
  o.isFinite = true ∧
    (if a.isFinite = true ∧ a.toReal ≤ -(89 : ℝ) then o.isFinite = true ∧ |o.toReal| ≤ (0 : ℝ)
     else o.isFinite = true ∧ (b.isFinite = true ∧ a.isFinite = true) ∧
       |o.toReal - b.toReal * sig d a.toReal| ≤ yTol d (b.toReal * sig d a.toReal))

/-- The `float32` constant `1` of `tl.sigmoid`. -/
theorem one32_toRat : (FloatV.ofRat 1 : F32).toRat = 1 := by decide +kernel

theorem one32_toReal : (FloatV.ofRat 1 : F32).toReal = 1 := by
  simp [FloatV.toReal, one32_toRat]

theorem one32_fin : (FloatV.ofRat 1 : F32).isFinite = true := by decide +kernel

theorem add_one_posInf : FloatV.add (FloatV.ofRat 1 : F32) FloatV.posInf = FloatV.posInf := by
  decide +kernel

theorem div_one_posInf :
    (FloatV.ofPat (Format.binary32.zeroPat ((FloatV.ofRat 1 : F32).sign != (FloatV.posInf : F32).sign))
      : F32) = FloatV.ofPat 0 := by decide +kernel

/-- An exact `float32` product of finite operands one of which is zero is a zero. -/
theorem mul_zero_of {x y r : F32} (hx : x.isFinite = true) (hy : y.isFinite = true)
    (h0 : x.toReal * y.toReal = 0) (h : FloatV.NaNEq (FloatV.mul x y) r) :
    r.isFinite = true ∧ r.toReal = 0 := by
  obtain ⟨h1, h2⟩ := FloatV.mul_err_real Format.binary32_regular hx hy
    (by rw [h0, abs_zero, Format.binary32_maxVal_real]; norm_num)
  rw [h0, abs_zero, zero_mul, zero_add, sub_zero, Format.binary32_eta_real] at h2
  obtain ⟨hr1, -, hr3⟩ := h.exact_of_isFinite h1
  exact ⟨hr1, by rw [hr3]; exact f32_zero_of_small h2⟩

/-- The rounding to `bfloat16` of a `float32` zero is a zero. -/
theorem cvt_zero_of {z : F32} {o : BF16} (hz : z.isFinite = true) (h0 : z.toReal = 0)
    (h : FloatV.NaNEq (FloatV.cvtWith .rn z) o) : o.isFinite = true ∧ o.toReal = 0 := by
  obtain ⟨h1, h2⟩ := FloatV.cvt_err_real (g := Format.bfloat16) Format.bfloat16_regular hz
    (by rw [h0, abs_zero, Format.bfloat16_maxVal_real]; norm_num)
  rw [h0, abs_zero, zero_mul, zero_add, sub_zero, Format.bfloat16_eta_real] at h2
  obtain ⟨hr1, -, hr3⟩ := h.exact_of_isFinite h1
  exact ⟨hr1, by rw [hr3]; exact bf16_zero_of_small h2⟩

/-- The `bfloat16 → float32` widening is exact. -/
theorem widen {a : BF16} {x : F32} (ha : a.isFinite = true)
    (h : FloatV.NaNEq (FloatV.cvtWith .rn a) x) : x.isFinite = true ∧ x.toReal = a.toReal := by
  obtain ⟨h1, h2⟩ := FloatV.toRat_cvt_of_wider (g := Format.binary32) Format.bfloat16_regular
    Format.binary32_regular Format.wider_bfloat16_binary32 .rn ha
  obtain ⟨hr1, hr2, -⟩ := h.exact_of_isFinite h1
  exact ⟨hr1, by simp only [FloatV.toReal, hr2, h2]⟩

/-- **The lane when `a ≤ -89`**: the output is a zero. -/
theorem lane_under {P : Platform} (hov : Device.ExpF32Overflow P)
    (hinf : Device.DivF32InfDivisor P) {a : BF16} (hle : a.toReal ≤ -89)
    {nx ex den s xf z : F32} {o : BF16}
    (hxf : xf.isFinite = true)
    (hnx : nx.isFinite = true ∧ nx.toReal = -a.toReal)
    (hex : P.math .exp .binary32 nx ex)
    (hden : FloatV.NaNEq (FloatV.add (FloatV.ofRat 1) ex) den)
    (hs : P.div .binary32 (FloatV.ofRat 1) den s)
    (hz : FloatV.NaNEq (FloatV.mul xf s) z)
    (ho : FloatV.NaNEq (FloatV.cvtWith .rn z) o) : o.isFinite = true ∧ o.toReal = 0 := by
  have hge : (1453635 / 16384 : ℚ) ≤ nx.toRat := by
    have h1 : ((1453635 / 16384 : ℚ) : ℝ) ≤ (nx.toRat : ℝ) := by
      show _ ≤ nx.toReal
      rw [hnx.2]; push_cast; linarith
    exact_mod_cast h1
  have hex' : ex = FloatV.posInf := hov nx (Or.inl ⟨hnx.1, hge⟩) ex hex
  subst hex'
  rw [add_one_posInf] at hden
  have hden' : den = FloatV.posInf := hden.eq (by decide)
  subst hden'
  have hs' := hinf _ _ one32_fin (by decide) s hs
  rw [div_one_posInf] at hs'
  subst hs'
  have hsfin : (FloatV.ofPat 0 : F32).isFinite = true := by decide
  obtain ⟨hz1, hz2⟩ := mul_zero_of hxf hsfin (by simp) hz
  exact cvt_zero_of hz1 hz2 ho

set_option maxHeartbeats 1000000 in
/-- **The lane when `a > -89`**: within the tolerance of `b·σ(a)`. -/
theorem lane_main {P : Platform} (hexp : Device.ExpF32 P) (hdiv : Device.DivFull P)
    {a b : BF16} (ha : a.isFinite = true) (hb : b.isFinite = true) (hgt : -89 < a.toReal)
    {nx ex den s xf z : F32} {o : BF16}
    (hxf : xf.isFinite = true ∧ xf.toReal = b.toReal)
    (hnx : nx.isFinite = true ∧ nx.toReal = -a.toReal)
    (hex : P.math .exp .binary32 nx ex)
    (hden : FloatV.NaNEq (FloatV.add (FloatV.ofRat 1) ex) den)
    (hs : P.div .binary32 (FloatV.ofRat 1) den s)
    (hz : FloatV.NaNEq (FloatV.mul xf s) z)
    (ho : FloatV.NaNEq (FloatV.cvtWith .rn z) o) :
    o.isFinite = true ∧ |o.toReal - b.toReal * (1 / (1 + Real.exp (-a.toReal)))| ≤
      (2 ^ (-8 : ℤ) + 2 ^ (-14 : ℤ)) * |b.toReal * (1 / (1 + Real.exp (-a.toReal)))| + 2 ^ (-133 : ℤ) := by
  have hga := bf16_gap hgt
  set av := a.toReal with hav
  set e := Real.exp (-av) with he
  have he0 : 0 < e := Real.exp_pos _
  set u := 1 + e with hu
  have hu1 : 1 ≤ u := by linarith
  have hu2 : u ≤ 2 ^ 128 := one_add_exp_le hga
  -- `tl.exp(-a)`
  obtain ⟨ref, href, hacc⟩ := hexp |nx.toReal| (abs_nonneg _)
  have href' : ref = Real.exp := by
    simp only [MathFn.ref, Option.some.injEq] at href; exact href.symm
  subst href'
  have hroom := exp_room hga (bf16_abs_le ha)
  rw [← hnx.2] at hroom
  obtain ⟨hexfin, hE⟩ := hacc nx ex hex hnx.1 ⟨neg_abs_le _, le_abs_self _⟩ (Set.mem_univ _) hroom
  rw [hnx.2, abs_of_pos (Real.exp_pos _)] at hE
  -- `1 + E`
  have hrel := exp_rel hga
  have hEe : |ex.toReal - e| ≤ 3 * 2 ^ (-18 : ℤ) * u + 2 ^ (-140 : ℤ) := by
    rw [← he] at hE hrel; linarith
  have h1E : 0 ≤ 1 + ex.toReal ∧ 1 + ex.toReal ≤ (Format.binary32.maxVal : ℝ) := by
    rw [Format.binary32_maxVal_real]
    have h41 : e ≤ 41 / 50 * 2 ^ 128 := le_trans (Real.exp_le_exp.mpr (by linarith)) exp_885
    have hEe' := hEe
    rw [k18, k140] at hEe'
    have := abs_le.mp hEe'
    constructor <;> linarith
  obtain ⟨hd1, hd2⟩ := FloatV.add_err_real Format.binary32_regular one32_fin hexfin
    (by rw [one32_toReal, abs_of_nonneg h1E.1]; exact h1E.2)
  obtain ⟨hdenfin, -, hdenr⟩ := hden.exact_of_isFinite hd1
  rw [one32_toReal, Format.binary32_u_real, Format.binary32_eta_real, ← hdenr] at hd2
  have hD := den_err hga he hE (by rw [mul_comm] at hd2 ⊢; linarith)
  -- the division
  have hc16 : (4 / 5 : ℝ) * 2 ^ (-16 : ℤ) ≤ 1 / 50000 := by norm_num
  have hDlo : (1 - 1 / 50000) * u ≤ den.toReal := by
    have := (abs_le.mp hD).1; nlinarith
  have hDpos : 0 < den.toReal := by nlinarith
  have hDq : den.toRat ≠ 0 := by
    intro h0; have : den.toReal = 0 := by simp [FloatV.toReal, h0]
    linarith
  have hq126 : |(FloatV.ofRat 1 : F32).toRat / den.toRat| ≤ 2 ^ 126 := by
    rw [one32_toRat]
    have h1 : ((|1 / den.toRat| : ℚ) : ℝ) ≤ ((2 ^ 126 : ℚ) : ℝ) := by
      push_cast
      rw [show ((den.toRat : ℚ) : ℝ) = den.toReal from rfl, abs_of_pos (by positivity)]
      rw [div_le_iff₀ hDpos]; nlinarith
    exact_mod_cast h1
  obtain ⟨hsfin, hS⟩ := hdiv _ _ s hs one32_fin hdenfin hDq hq126
  have hS' : |s.toReal - 1 / den.toReal| ≤ 2 ^ (-22 : ℤ) * |1 / den.toReal| + 2 ^ (-148 : ℤ) := by
    rw [one32_toRat] at hS
    have h1 : ((|s.toRat - 1 / den.toRat| : ℚ) : ℝ) ≤
        (((2 : ℚ) ^ (-22 : ℤ) * |1 / den.toRat| + 2 ^ (-148 : ℤ) : ℚ) : ℝ) := by exact_mod_cast hS
    push_cast at h1
    exact h1
  have hsig := sig_err hu1 hu2 hD hS'
  -- `σ`
  set σ := 1 / u with hσ
  have hσ0 : 0 < σ := by positivity
  have hσ1 : σ ≤ 1 := by rw [hσ, div_le_one (by linarith)]; exact hu1
  have hSle : |s.toReal| ≤ 1 + 1 / 65536 := by
    have : |s.toReal| ≤ |σ| + |s.toReal - σ| := by
      have : s.toReal = σ + (s.toReal - σ) := by ring
      conv_lhs => rw [this]
      exact abs_add_le _ _
    rw [abs_of_pos hσ0] at this
    rw [k16] at hsig
    nlinarith
  -- the product `b·S`
  have hb1 := bf16_abs_le hb
  have hbs : |xf.toReal * s.toReal| ≤ 255 * 2 ^ 120 * (1 + 1 / 65536) := by
    rw [abs_mul, hxf.2]
    exact mul_le_mul hb1 hSle (abs_nonneg _) (by positivity)
  have hzroom : |xf.toReal * s.toReal| ≤ (Format.binary32.maxVal : ℝ) := by
    rw [Format.binary32_maxVal_real]
    have : (255 : ℝ) * 2 ^ 120 * (1 + 1 / 65536) ≤ (2 ^ 24 - 1) * 2 ^ 104 := by norm_num
    linarith
  obtain ⟨hp1, hp2⟩ := FloatV.mul_err_real Format.binary32_regular hxf.1 hsfin hzroom
  obtain ⟨hzfin, -, hzr⟩ := hz.exact_of_isFinite hp1
  rw [Format.binary32_u_real, Format.binary32_eta_real, ← hzr, hxf.2] at hp2
  -- the rounding
  have hzle : |z.toReal| ≤ 255 * 2 ^ 120 + 2 ^ 118 := by
    have : |z.toReal| ≤ |b.toReal * s.toReal| + |z.toReal - b.toReal * s.toReal| := by
      have : z.toReal = b.toReal * s.toReal + (z.toReal - b.toReal * s.toReal) := by ring
      conv_lhs => rw [this]
      exact abs_add_le _ _
    rw [hxf.2] at hbs
    rw [k24, k150] at hp2
    have : (255 : ℝ) * 2 ^ 120 * (1 + 1 / 65536) * (1 + 1 / 16777216) + 1 / 2 ^ 150 ≤
        255 * 2 ^ 120 + 2 ^ 118 := by norm_num
    nlinarith
  rw [FloatV.cvtWith_rn] at ho
  obtain ⟨ho1, ho2⟩ := bf16_cvt_near hzfin hzle
  obtain ⟨hofin, -, hor⟩ := ho.exact_of_isFinite ho1
  rw [← hor] at ho2
  exact ⟨hofin, out_err hσ0 hsig hp2 ho2⟩

/-- **One lane**: every result the device facts allow for the chain satisfies `YOk`. -/
theorem lane {P : Platform} (hexp : Device.ExpF32 P) (hov : Device.ExpF32Overflow P)
    (hdiv : Device.DivFull P) (hinf : Device.DivF32InfDivisor P) (d : Inst)
    {a b : BF16} (ha : a.isFinite = true) (hb : b.isFinite = true)
    {gf nx ex den s xf z : F32} {o : BF16}
    (hgf : FloatV.NaNEq (FloatV.cvtWith .rn a) gf)
    (hnx : FloatV.NaNEq (FloatV.neg gf) nx)
    (hex : P.math .exp .binary32 nx ex)
    (hden : FloatV.NaNEq (FloatV.add (FloatV.ofRat 1) ex) den)
    (hs : P.div .binary32 (FloatV.ofRat 1) den s)
    (hxf : FloatV.NaNEq (FloatV.cvtWith .rn b) xf)
    (hz : FloatV.NaNEq (FloatV.mul xf s) z)
    (ho : FloatV.NaNEq (FloatV.cvtWith .rn z) o) : YOk d a b o := by
  have hg := widen ha hgf
  have hx := widen hb hxf
  have hn : nx.isFinite = true ∧ nx.toReal = -a.toReal := by
    have h1 : (FloatV.neg gf).isFinite = true := by rw [FloatV.isFinite_neg]; exact hg.1
    obtain ⟨hr1, -, hr3⟩ := hnx.exact_of_isFinite h1
    exact ⟨hr1, by rw [hr3, FloatV.toReal_neg, hg.2]⟩
  by_cases hle : a.toReal ≤ -89
  · obtain ⟨h1, h2⟩ := lane_under hov hinf hle hx.1 hn hex hden hs hz ho
    refine ⟨h1, ?_⟩
    rw [ite_eq_left ⟨ha, hle⟩]
    exact ⟨h1, by rw [h2, abs_zero]⟩
  · push Not at hle
    obtain ⟨h1, h2⟩ := lane_main hexp hdiv ha hb hle hx hn hex hden hs hz ho
    refine ⟨h1, ?_⟩
    rw [ite_eq_right (fun h => absurd h.2 (not_le.mpr hle))]
    exact ⟨h1, ⟨hb, ha⟩, h2⟩

end Claims.SigmoidGateMul
