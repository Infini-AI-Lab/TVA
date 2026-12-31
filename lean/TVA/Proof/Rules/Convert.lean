import TVA.Proof.Safe
import TVA.Proof.Float.Error

/-!
# Rules: conversions

The proof rules for `TVA.Triton.Convert`. Each rule is `Safe … (op >>= k)`; its last premise is
the rest `k`, for every result the conversion may give.

* `safe_convert`: `tl.convert d d' x` (`x.to(d')` with the default rounding, and every implicit
  conversion of an operand): each element as `ConvRel` allows on the platform.
* Between standard float formats: `safe_cvt` (one rounding, up to NaN payload).
* Into and out of fp8: `safe_cvt8` (the platform's conversion), `safe_cvtFrom8` (exact on finite
  elements).
* Between integers and floats: `safe_itof` (`ItofRel`), `safe_ftoi` (`FtoiRel`: truncation, the
  element finite and in range).

Integers converted to floats: `tl.ItofRel.exact` (into a standard format, an integer of magnitude
at most `2^(m+1)` is exact), `tl.ItofRel.binary32_exact` (`|z| ≤ 2^24`), `tl.ItofRel.binary32_err`
(`|z| ≤ 2^53`: one rounding, `2^-24·|z| + 2^-150`); in `ℚ`: `tl.ItofRel.binary32_exact_rat`,
`tl.ItofRel.binary32_err_rat`.

How this fits: model → `Safe` per program (the rules of `TVA.Proof.Rules`) → `correct_of_safe`.
-/
namespace TVA

open Prog

variable {E : Env} {R W : Set Int} {α : Type} {Q : α → Mem → Prop} {m : Mem}
variable {s : Shape} {f : Format}

/-- **`tl.convert d d' x`**: when every element has a result `ConvRel` allows on the platform, the
rest must be safe for every tensor of such results. -/
theorem safe_convert {d d' : DType} {x : Tensor s d.Val} {k : Tensor s d'.Val → Prog α}
    (hex : ∀ i, ∃ r, ConvRel E.P d d' (x.get i) r)
    (hk : ∀ r : Tensor s d'.Val, (∀ i, ConvRel E.P d d' (x.get i) (r.get i)) →
      Safe E R W Q m (k r)) :
    Safe E R W Q m (tl.convert d d' x >>= k) := by
  simp only [tl.convert, bind_eq, Prog.bind]
  refine .env (.pick ⟨⟨fun i => Classical.choose (hex i)⟩,
    fun i => Classical.choose_spec (hex i)⟩ ?_)
  intro r hr
  simpa [Prog.bind] using hk r hr

/-- **A conversion with one result**: when every element of `x` has exactly one result, the
element of `y` (`ConvRel E.P d d' (x.get i) r ↔ r = y.get i`), `tl.convert d d' x` followed by `k`
is safe exactly when `k y` is. Use it to replace a conversion by its value: between integer
dtypes other than `int1`, `y = x.castInt` (`ConvRel.iff_cast_i32_i64` and the other pairs), so
`x.to(tl.int64)` may be read as `tl.convert .i32 .i64 x` or as `x.castInt`. -/
theorem safe_convert_iff {d d' : DType} {x : Tensor s d.Val} {y : Tensor s d'.Val}
    {k : Tensor s d'.Val → Prog α} (h : ∀ i r, ConvRel E.P d d' (x.get i) r ↔ r = y.get i) :
    Safe E R W Q m (tl.convert d d' x >>= k) ↔ Safe E R W Q m (k y) := by
  constructor
  · intro hs
    simp only [tl.convert, bind_eq, Prog.bind] at hs
    cases hs with
    | env h1 =>
      cases h1 with
      | pick _ hall =>
        simpa [Prog.bind] using hall y fun i => (h i (y.get i)).2 rfl
  · intro hs
    refine safe_convert (fun i => ⟨y.get i, (h i _).2 rfl⟩) fun r hr => ?_
    have : r = y := Tensor.ext (funext fun i => (h i _).1 (hr i))
    rw [this]; exact hs

/-- **`x.to(dtype, fp_downcast_rounding=rnd)` between standard float formats**: the pair is one
Triton compiles (`hok`); each element is the rounding of `x`, up to NaN payload. -/
theorem safe_cvt {g : Format} {x : Tensor s (FloatV f)} {rnd : RoundMode}
    {k : Tensor s (FloatV g) → Prog α} (hok : f.Std ∧ g.Std ∧ tl.RoundOk f g rnd)
    (hk : ∀ r : Tensor s (FloatV g),
      (∀ i, FloatV.NaNEq (FloatV.cvtWith rnd (x.get i)) (r.get i)) → Safe E R W Q m (k r)) :
    Safe E R W Q m (tl.cvt x rnd >>= k) := by
  simp only [tl.cvt, tl.upToNaN, bind_eq, Prog.bind]
  exact .guard hok fun _ => .pick ⟨_, fun _ => Or.inl rfl⟩ hk

/-- **`x.to(fp8)`**: the pair is one Triton compiles (`hok`), a platform result exists for every
element (`hex`, from the device facts); the rest must be safe for every result the platform
allows. -/
theorem safe_cvt8 {g : Format} {x : Tensor s (FloatV f)} {rnd : RoundMode}
    {k : Tensor s (FloatV g) → Prog α}
    (hok : (f = .binary16 ∨ f = .bfloat16 ∨ f = .binary32) ∧ g.F8 ∧ tl.RoundOk f g rnd)
    (hex : ∀ i, ∃ r, E.P.cvt f g rnd (x.get i) r)
    (hk : ∀ r : Tensor s (FloatV g), (∀ i, E.P.cvt f g rnd (x.get i) (r.get i)) →
      Safe E R W Q m (k r)) :
    Safe E R W Q m (tl.cvt8 x rnd >>= k) := by
  simp only [tl.cvt8, bind_eq, Prog.plat_bind, Prog.bind]
  exact .guard hok fun _ =>
    .plat ⟨⟨fun i => Classical.choose (hex i)⟩, fun i => Classical.choose_spec (hex i)⟩ hk

/-- **`x.to(dtype)` out of fp8**: finite elements convert exactly. -/
theorem safe_cvtFrom8 {g : Format} {x : Tensor s (FloatV f)} {k : Tensor s (FloatV g) → Prog α}
    (hok : f.F8 ∧ (g = .binary16 ∨ g = .bfloat16 ∨ g = .binary32))
    (hk : ∀ r : Tensor s (FloatV g),
      (∀ i, (x.get i).isFinite = true → r.get i = FloatV.cvt (x.get i)) →
      Safe E R W Q m (k r)) :
    Safe E R W Q m (tl.cvtFrom8 x >>= k) := by
  simp only [tl.cvtFrom8, bind_eq, Prog.bind]
  exact .guard hok fun _ =>
    .pick ⟨x.map FloatV.cvt, fun i _ => by simp [Tensor.get_map]⟩ hk

/-- **`x.to(float)` of an integer tensor**: each element is one of the roundings `tl.ItofRel`
allows. -/
theorem safe_itof {sg : Bool} {w : Nat} {x : Tensor s (IntV sg w)}
    {k : Tensor s (FloatV f) → Prog α} (hstd : f.Std)
    (hk : ∀ r : Tensor s (FloatV f), (∀ i, tl.ItofRel f (x.get i).toInt (r.get i)) →
      Safe E R W Q m (k r)) :
    Safe E R W Q m (tl.itof x >>= k) := by
  simp only [tl.itof, bind_eq, Prog.bind]
  exact .guard hstd fun _ =>
    .pick ⟨x.map fun a => FloatV.ofRat (a.toInt : Rat),
      fun i => Or.inl (by simp [Tensor.get_map])⟩ hk

/-- **`x.to(int)` of a float tensor**: every element is finite and in range (`FtoiRel` has a
result); the result truncates each element toward zero. -/
theorem safe_ftoi {sg : Bool} {w : Nat} {x : Tensor s (FloatV f)}
    {k : Tensor s (IntV sg w) → Prog α} (hstd : f.Std)
    (hex : ∀ i, ∃ r, FtoiRel sg w (x.get i) r)
    (hk : ∀ r : Tensor s (IntV sg w), (∀ i, FtoiRel sg w (x.get i) (r.get i)) →
      Safe E R W Q m (k r)) :
    Safe E R W Q m (tl.ftoi x >>= k) := by
  simp only [tl.ftoi, bind_eq, Prog.bind]
  exact .guard hstd fun _ =>
    .pick ⟨⟨fun i => Classical.choose (hex i)⟩, fun i => Classical.choose_spec (hex i)⟩ hk

/-! ## Integers converted to floats -/

namespace tl

/-- `2^(m+1) ≤ maxVal` for the standard formats: every integer that is exact in them is in range. -/
private theorem two_pow_le_maxVal_of_std {g : Format} (hg : g.Std) :
    (2 : ℚ) ^ (g.m + 1) ≤ g.maxVal ∧ g.m ≤ 52 := by
  rcases hg with rfl | rfl | rfl | rfl
  · rw [Format.binary16_maxVal]; exact ⟨by show (2 : ℚ) ^ (10 + 1) ≤ _; norm_num, by decide⟩
  · rw [Format.bfloat16_maxVal]; exact ⟨by show (2 : ℚ) ^ (7 + 1) ≤ _; norm_num, by decide⟩
  · rw [Format.binary32_maxVal]; exact ⟨by show (2 : ℚ) ^ (23 + 1) ≤ _; norm_num, by decide⟩
  · rw [Format.binary64_maxVal]
    refine ⟨?_, by decide⟩
    show (2 : ℚ) ^ (52 + 1) ≤ _
    exact le_trans (by norm_num : (2 : ℚ) ^ (52 + 1) ≤ (2 ^ 53 - 1) * 2)
      (mul_le_mul_of_nonneg_left (le_self_pow₀ (by norm_num) (by norm_num)) (by norm_num))

/-- **An integer converted to a standard float format (`x.to(…)`, `tl.ItofRel`) is exact** when it
has magnitude at most `2^(m+1)` (`2^24` for `float32`, `2^11` for `float16`): every result
`ItofRel` allows is finite with the integer's value. -/
theorem ItofRel.exact {g : Format} (hg : g.Std) {z : ℤ} (hz : |z| ≤ 2 ^ (g.m + 1)) {r : FloatV g}
    (h : tl.ItofRel g z r) : r.isFinite = true ∧ r.toRat = z ∧ r.toReal = z := by
  obtain ⟨hgm, hm52⟩ := two_pow_le_maxVal_of_std hg
  have hzq : |(z : ℚ)| ≤ (2 : ℚ) ^ (g.m + 1) := by
    have : ((|z| : ℤ) : ℚ) ≤ ((2 ^ (g.m + 1) : ℤ) : ℚ) := by exact_mod_cast hz
    rw [Int.cast_abs] at this; exact_mod_cast this
  have hmax : |(z : ℚ)| ≤ g.maxVal := hzq.trans hgm
  rcases h with h | ⟨hg', h⟩ | ⟨hg', h⟩
  · subst h; exact FloatV.ofRat_intCast_exact hg.regular hz hmax
  · -- through `float64`
    have hz64 : |z| ≤ 2 ^ (Format.binary64.m + 1) :=
      hz.trans (pow_le_pow_right₀ (by norm_num) (by show g.m + 1 ≤ 52 + 1; omega))
    have hm64 : |(z : ℚ)| ≤ Format.binary64.maxVal :=
      hzq.trans ((pow_le_pow_right₀ (by norm_num) (by show g.m + 1 ≤ 52 + 1; omega)).trans
        (two_pow_le_maxVal_of_std Format.binary64_std).1)
    obtain ⟨c1, c2, -⟩ := FloatV.ofRat_intCast_exact Format.binary64_regular hz64 hm64
    subst h; exact FloatV.cvt_intCast_exact hg.regular c1 c2 hz hmax
  · -- through `float32` (`float16`, `bfloat16`)
    have hm23 : g.m ≤ 23 := by rcases hg' with rfl | rfl <;> decide
    have hz32 : |z| ≤ 2 ^ (Format.binary32.m + 1) :=
      hz.trans (pow_le_pow_right₀ (by norm_num) (by show g.m + 1 ≤ 23 + 1; omega))
    have hm32 : |(z : ℚ)| ≤ Format.binary32.maxVal :=
      hzq.trans ((pow_le_pow_right₀ (by norm_num) (by show g.m + 1 ≤ 23 + 1; omega)).trans
        (two_pow_le_maxVal_of_std Format.binary32_std).1)
    obtain ⟨c1, c2, -⟩ := FloatV.ofRat_intCast_exact Format.binary32_regular hz32 hm32
    subst h; exact FloatV.cvt_intCast_exact hg.regular c1 c2 hz hmax

/-- **An integer `|z| ≤ 2^24` converted to `float32` is exact** (`tl.ItofRel .binary32`). -/
theorem ItofRel.binary32_exact {z : ℤ} (hz : |z| ≤ 2 ^ 24) {r : F32}
    (h : tl.ItofRel .binary32 z r) : r.isFinite = true ∧ r.toReal = z := by
  obtain ⟨h1, -, h3⟩ := ItofRel.exact Format.binary32_std hz h
  exact ⟨h1, h3⟩

/-- **An integer `|z| ≤ 2^53` converted to `float32`** (`tl.ItofRel .binary32`, directly or through
`float64`): one rounding, finite and within `2^-24·|z| + 2^-150`. -/
theorem ItofRel.binary32_err {z : ℤ} (hz : |z| ≤ 2 ^ 53) {r : F32} (h : tl.ItofRel .binary32 z r) :
    r.isFinite = true ∧ |r.toReal - z| ≤ (2 : ℝ) ^ (-24 : ℤ) * |(z : ℝ)| + (2 : ℝ) ^ (-150 : ℤ) := by
  have hzq : |(z : ℚ)| ≤ (2 : ℚ) ^ 53 := by
    have : ((|z| : ℤ) : ℚ) ≤ ((2 ^ 53 : ℤ) : ℚ) := by exact_mod_cast hz
    rw [Int.cast_abs] at this; exact_mod_cast this
  have hm32 : |(z : ℚ)| ≤ Format.binary32.maxVal := hzq.trans (by rw [Format.binary32_maxVal]; norm_num)
  have hzR : |(z : ℝ)| = ((|(z : ℚ)| : ℚ) : ℝ) := by push_cast; rfl
  -- the value is one rounding of `z`
  obtain ⟨zs, hr⟩ : ∃ zs : Bool, r = FloatV.ofPat (Format.binary32.roundRat .rn false zs (z : ℚ)) := by
    rcases h with h | ⟨-, h⟩ | ⟨hg', -⟩
    · exact ⟨false, h⟩
    · have hm64 : |(z : ℚ)| ≤ Format.binary64.maxVal :=
        hzq.trans (two_pow_le_maxVal_of_std Format.binary64_std).1
      obtain ⟨c1, c2, -⟩ := FloatV.ofRat_intCast_exact Format.binary64_regular
        (hz.trans (by decide)) hm64
      refine ⟨Format.binary64.sign (FloatV.ofRat (z : ℚ) : F64).pat, ?_⟩
      rw [h]; unfold FloatV.cvt; rw [Format.cvt_of_finite _ .rn false c1]
      have c2' : Format.binary64.toRat (FloatV.ofRat (z : ℚ) : F64).pat = z := c2
      rw [c2']
    · rcases hg' with hg' | hg' <;> exact absurd hg' (by decide)
  obtain ⟨hlt, hfin, herr⟩ := Format.roundRat_rn_err Format.binary32_regular false zs hm32
  subst hr
  rw [FloatV.isFinite_ofPat hlt, FloatV.toReal_eq, FloatV.toRat_ofPat hlt]
  refine ⟨hfin, ?_⟩
  rw [Format.binary32_u, Format.binary32_eta] at herr
  have h3 : ((|Format.binary32.toRat (Format.binary32.roundRat .rn false zs (z : ℚ)) - (z : ℚ)| : ℚ) : ℝ) ≤
      ((|(z : ℚ)| * (2 : ℚ) ^ (-24 : ℤ) + (2 : ℚ) ^ (-150 : ℤ) : ℚ) : ℝ) := by exact_mod_cast herr
  push_cast at h3
  rw [hzR]; push_cast
  linarith

/-- **An integer `|z| ≤ 2^24` converted to `float32` is exact, in `ℚ`** (`tl.ItofRel .binary32`):
finite, with value `z`. -/
theorem ItofRel.binary32_exact_rat {z : ℤ} (hz : |z| ≤ 2 ^ 24) {r : F32}
    (h : tl.ItofRel .binary32 z r) : r.isFinite = true ∧ r.toRat = z := by
  obtain ⟨h1, h2, -⟩ := ItofRel.exact Format.binary32_std hz h
  exact ⟨h1, h2⟩

/-- **An integer `|z| ≤ 2^53` converted to `float32`, in `ℚ`** (`tl.ItofRel .binary32`): one
rounding, finite and within `2^-24·|z| + 2^-150`. -/
theorem ItofRel.binary32_err_rat {z : ℤ} (hz : |z| ≤ 2 ^ 53) {r : F32}
    (h : tl.ItofRel .binary32 z r) :
    r.isFinite = true ∧ |r.toRat - z| ≤ (2 : ℚ) ^ (-24 : ℤ) * |(z : ℚ)| + (2 : ℚ) ^ (-150 : ℤ) := by
  obtain ⟨h1, h2⟩ := ItofRel.binary32_err hz h
  refine ⟨h1, ?_⟩
  have e : (((2 : ℚ) ^ (-24 : ℤ) * |(z : ℚ)| + (2 : ℚ) ^ (-150 : ℤ) : ℚ) : ℝ) =
      (2 : ℝ) ^ (-24 : ℤ) * |(z : ℝ)| + (2 : ℝ) ^ (-150 : ℤ) := by push_cast; rfl
  have e2 : ((r.toRat - z : ℚ) : ℝ) = r.toReal - z := by push_cast; rfl
  rw [← e, ← e2, ← Rat.cast_abs] at h2
  exact_mod_cast h2

end tl

end TVA
