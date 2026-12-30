import Proof.Consts
import TVA.Proof
import Proof.Bridge
import Proof.FloatStep
import Proof.ExpRoom

/-!
# The value stored in `beta_output`, per lane

The `sigmoid` chain of one lane: widen `b` (exact), then `tl.sigmoid` (negate, `tl.exp`, the IEEE
`1 + ·`, the default `float32` `/`: the kit's `Sigmoid.f32`, within `2^-16·σ`), round to
`bfloat16`, widen back (exact).
-/

set_option maxHeartbeats 1000000

namespace Claims.GdnGating

open TVA

/-- The `bfloat16` rounding `b` of a value `q` within `2^-16·σ` of `σ > 0`, widened back exactly to
`r`: within `bTol`'s `2^-7·|σ| + 2^-133` of `σ`. -/
theorem beta_final {σ q b r : ℝ} (hσ0 : 0 < σ) (hq : |q - σ| ≤ 2 ^ (-16 : ℤ) * σ)
    (hb : |b - q| ≤ 2 ^ (-8 : ℤ) * |q| + 2 ^ (-134 : ℤ)) (hr : r = b) :
    |r - σ| ≤ 2 ^ (-7 : ℤ) * |σ| + 2 ^ (-133 : ℤ) := by
  subst hr
  rw [abs_of_pos hσ0]
  have e16 : (2 : ℝ) ^ (-16 : ℤ) = 1 / 65536 := by norm_num
  have e8 : (2 : ℝ) ^ (-8 : ℤ) = 1 / 256 := by norm_num
  have e7 : (2 : ℝ) ^ (-7 : ℤ) = 1 / 128 := by norm_num
  have e133 : (2 : ℝ) ^ (-133 : ℤ) = 2 * 2 ^ (-134 : ℤ) := by norm_num
  rw [e16] at hq
  rw [e8] at hb
  rw [e7, e133]
  have h134 : (0 : ℝ) ≤ 2 ^ (-134 : ℤ) := by positivity
  have hqa : |q| ≤ σ + 1 / 65536 * σ := by
    have := abs_sub_abs_le_abs_sub q σ
    rw [abs_of_pos hσ0] at this
    linarith
  have := abs_sub_le r q σ
  linarith

/-- **One lane's `beta_output`.** -/
theorem lane_beta {P : Platform} (hexp : Device.ExpF32 P) (hfull : Device.DivFull P)
    {bv : BF16} (hbv : bv.isFinite = true) (hroom : ExpRoomP (-bv.toReal))
    {b32 nb eb den q : F32} {b16 : BF16} {r : F32}
    (hb32 : FloatV.NaNEq (FloatV.cvt (g := Format.binary32) bv) b32)
    (hnb : FloatV.NaNEq (FloatV.neg b32) nb)
    (heb : P.math .exp .binary32 nb eb)
    (hden : FloatV.NaNEq (FloatV.add oneF32 eb) den)
    (hq : P.div .binary32 oneF32 den q)
    (hb16 : FloatV.NaNEq (FloatV.cvtWith RoundMode.rn (g := Format.bfloat16) q) b16)
    (hr : FloatV.NaNEq (FloatV.cvt (g := Format.binary32) b16) r) :
    r.isFinite = true ∧ |r.toReal - sigRefP bv.toReal| ≤ bTolP bv.toReal := by
  -- 1. the widening of `bv` is exact
  obtain ⟨hcvt_fin, hcvt_val⟩ := cvt_up hbv
  have hb32eq : b32 = FloatV.cvt (g := Format.binary32) bv := FloatV.NaNEq.eq_of_isFinite hb32 hcvt_fin
  have hb32fin : b32.isFinite = true := by rw [hb32eq]; exact hcvt_fin
  have hb32val : b32.toReal = bv.toReal := by rw [hb32eq]; exact hcvt_val
  -- 2. `tl.sigmoid` (`Sigmoid.f32`): `exp(-b)` has room, so `b > -89`, and no `bfloat16` lies in
  -- `(-89, -88.5)`
  have h89 : -89 < bv.toReal := by have := expRoom_lt hroom; linarith
  have hlo : -(177 / 2 : ℝ) ≤ b32.toReal := by rw [hb32val]; exact FloatV.bf16_gap h89
  rw [← ofRat_one_eq] at hden hq
  obtain ⟨hqfin, hqerr⟩ := Sigmoid.f32 hexp hfull hb32fin hlo hnb heb hden hq
  rw [hb32val] at hqerr
  have hσ0 : 0 < sigRefP bv.toReal := by
    show 0 < 1 / (1 + Real.exp (-bv.toReal)); positivity
  have hσ1 : sigRefP bv.toReal ≤ 1 := by
    show 1 / (1 + Real.exp (-bv.toReal)) ≤ 1
    rw [div_le_one (by positivity)]; linarith [Real.exp_pos (-bv.toReal)]
  have hqerr' : |q.toReal - sigRefP bv.toReal| ≤ 2 ^ (-16 : ℤ) * sigRefP bv.toReal := hqerr
  -- 3. the `bfloat16` rounding, and the exact widening back
  have hq2 : |q.toReal| ≤ (2 : ℝ) ^ (127 : ℤ) := by
    have := abs_sub_abs_le_abs_sub q.toReal (sigRefP bv.toReal)
    rw [abs_of_pos hσ0] at this
    have h3 : (2 : ℝ) ^ (-16 : ℤ) * sigRefP bv.toReal ≤ 1 * 1 :=
      mul_le_mul (by norm_num) hσ1 hσ0.le (by norm_num)
    have h4 : (2 : ℝ) ≤ 2 ^ (127 : ℤ) := by norm_num
    linarith
  obtain ⟨hb16fin, hb16err⟩ := hb16.cvt_err_f32_bf16 hqfin hq2
  obtain ⟨hrfin_cvt, hrval_cvt⟩ := cvt_up hb16fin
  have hreq : r = FloatV.cvt (g := Format.binary32) b16 := FloatV.NaNEq.eq_of_isFinite hr hrfin_cvt
  refine ⟨hreq ▸ hrfin_cvt, ?_⟩
  exact beta_final hσ0 hqerr' hb16err (by rw [hreq, hrval_cvt])

end Claims.GdnGating
