import TVA.Proof.Float.RatErr

/-!
# Rounding keeps a power-of-two bound

A power of two `2^E` with `emin ≤ E` (and `2^E ≤ maxVal`) is a value of the format, and rounding is
monotone, so rounding never crosses it:

* `Format.abs_roundRat_le_two_zpow`: `|q| ≤ 2^E` gives `|round q| ≤ 2^E` (any mode);
  `abs_roundRat_le_two_pow` with a natural exponent;
* `Format.two_zpow_le_roundRat`: `2^E ≤ q ≤ maxVal` gives `2^E ≤ round q` (any mode);
* on values: `FloatV.abs_cvt_le_two_zpow`, `two_zpow_le_cvt` (a conversion to nearest),
  `abs_add_le_two_zpow`, `two_zpow_le_add`, `abs_mul_le_two_zpow`, `two_zpow_le_mul` (finite
  operands, the exact result bounded);
* the host's `float32` of a double (`hostF32`, a Python float argument such as `eps`):
  `FloatV.abs_hostF32_le_two_zpow`, `two_zpow_le_hostF32` (`−126 ≤ E`, in `ℚ`), and
  `abs_hostF32_le_two_zpow_real`, `two_zpow_le_hostF32_real` (in `ℝ`).
-/
namespace TVA

namespace Format

variable {f : Format}

/-- **Rounding keeps an upper power-of-two bound**: `|q| ≤ 2^E` with `2^E ≤ maxVal` and
`emin ≤ E` gives `|round q| ≤ 2^E`, in every rounding mode (`2^E` is a value of the format). -/
theorem abs_roundRat_le_two_zpow (hf : f.Regular) (rnd : RoundMode) (sat zs : Bool) {q : ℚ} {E : ℤ}
    (hE : (2 : ℚ) ^ E ≤ f.maxVal) (hemin : f.emin ≤ E) (hq : |q| ≤ (2 : ℚ) ^ E) :
    |f.toRat (f.roundRat rnd sat zs q)| ≤ (2 : ℚ) ^ E := by
  by_cases hq0 : q = 0
  · subst hq0
    obtain ⟨-, -, h3⟩ := roundRat_zero_spec (f := f) (rnd := rnd) (sat := sat) (zs := zs) hf
    rw [h3, abs_zero]; positivity
  obtain ⟨-, -, hval⟩ := roundRat_spec hf rnd sat zs hq0 (hq.trans hE)
  rw [hval]
  set a : ℚ := |q| with ha_def
  have ha : 0 < a := abs_pos.mpr hq0
  have hqa : a ≤ (2 : ℚ) ^ E := hq
  have hc : |(if q < 0 then (-1 : ℚ) else 1)| = 1 := by split_ifs <;> norm_num
  have hv : (0 : ℚ) ≤ (roundSig rnd a (f.qexp a) : ℚ) * (2 : ℚ) ^ (f.qexp a) := by positivity
  rw [abs_mul, hc, one_mul, abs_of_nonneg hv]
  have hlogE : Int.log 2 ((2 : ℚ) ^ E) = E := Int.log_zpow (b := 2) (by norm_num) E
  have hlog : Int.log 2 a ≤ E := hlogE ▸ Int.log_mono_right (b := 2) ha hqa
  have hQle : f.qexp a ≤ E - f.m := by
    rw [qexp_eq (f := f) ha]
    have := max_le hlog hemin
    linarith
  by_cases hcase : f.qexp a ≤ E - f.m - 1
  · -- the significand is at most `2^(m+1)` and the quantum at most `2^(E-m-1)`
    obtain ⟨hN, -, -⟩ := roundSig_bounds (f := f) rnd ha
    have hN' : (roundSig rnd a (f.qexp a) : ℚ) ≤ (2 : ℚ) ^ ((f.m : ℤ) + 1) := by
      rw [show ((f.m : ℤ) + 1) = ((f.m + 1 : ℕ) : ℤ) by push_cast; ring, zpow_natCast]
      exact_mod_cast hN
    calc (roundSig rnd a (f.qexp a) : ℚ) * (2 : ℚ) ^ (f.qexp a)
        ≤ (2 : ℚ) ^ ((f.m : ℤ) + 1) * (2 : ℚ) ^ (f.qexp a) :=
          mul_le_mul_of_nonneg_right hN' (by positivity)
      _ = (2 : ℚ) ^ ((f.m : ℤ) + 1 + f.qexp a) := by rw [← zpow_add₀ (by norm_num)]
      _ ≤ (2 : ℚ) ^ ((f.m : ℤ) + 1 + (E - f.m - 1)) :=
          zpow_le_zpow_right₀ (by norm_num) (by linarith)
      _ = (2 : ℚ) ^ E := by congr 1; ring
  · -- the quantum is `2^(E-m)` and the significand at most `2^m`
    rw [not_le] at hcase
    have hQe : f.qexp a = E - f.m := le_antisymm hQle (by omega)
    have hscaled : a * (2 : ℚ) ^ (-(f.qexp a)) ≤ ((2 ^ f.m : ℕ) : ℚ) := by
      calc a * (2 : ℚ) ^ (-(f.qexp a)) ≤ (2 : ℚ) ^ E * (2 : ℚ) ^ (-(f.qexp a)) :=
            mul_le_mul_of_nonneg_right hqa (by positivity)
        _ = (2 : ℚ) ^ (E + -(f.qexp a)) := by rw [zpow_add₀ (by norm_num)]
        _ = (2 : ℚ) ^ ((f.m : ℕ) : ℤ) := by rw [hQe]; congr 1; ring
        _ = ((2 ^ f.m : ℕ) : ℚ) := by rw [zpow_natCast]; push_cast; rfl
    have hK : roundSig rnd a (f.qexp a) ≤ 2 ^ f.m := by
      rw [roundSig_eq]
      exact rnat_le rnd (by positivity) hscaled
    calc (roundSig rnd a (f.qexp a) : ℚ) * (2 : ℚ) ^ (f.qexp a)
        ≤ ((2 ^ f.m : ℕ) : ℚ) * (2 : ℚ) ^ (f.qexp a) :=
          mul_le_mul_of_nonneg_right (by exact_mod_cast hK) (by positivity)
      _ = (2 : ℚ) ^ ((f.m : ℕ) : ℤ) * (2 : ℚ) ^ (f.qexp a) := by rw [zpow_natCast]; push_cast; rfl
      _ = (2 : ℚ) ^ ((f.m : ℤ) + f.qexp a) := by rw [← zpow_add₀ (by norm_num)]
      _ = (2 : ℚ) ^ E := by rw [hQe]; congr 1; ring

/-- **Rounding keeps an upper power-of-two bound**, natural exponent: `|q| ≤ 2^E` with
`2^E ≤ maxVal` and `emin ≤ E` gives `|round q| ≤ 2^E`. -/
theorem abs_roundRat_le_two_pow (hf : f.Regular) (rnd : RoundMode) (sat zs : Bool) {q : ℚ} {E : ℕ}
    (hE : (2 : ℚ) ^ E ≤ f.maxVal) (hemin : f.emin ≤ (E : ℤ)) (hq : |q| ≤ (2 : ℚ) ^ E) :
    |f.toRat (f.roundRat rnd sat zs q)| ≤ (2 : ℚ) ^ E := by
  have h := abs_roundRat_le_two_zpow hf rnd sat zs (E := (E : ℤ)) (by rwa [zpow_natCast]) hemin
    (by rwa [zpow_natCast])
  rwa [zpow_natCast] at h

/-- **Rounding keeps a lower power-of-two bound**: `2^E ≤ q ≤ maxVal` with `emin ≤ E` gives
`2^E ≤ round q`, in every rounding mode. -/
theorem two_zpow_le_roundRat (hf : f.Regular) (rnd : RoundMode) (sat zs : Bool) {q : ℚ} {E : ℤ}
    (hemin : f.emin ≤ E) (hlo : (2 : ℚ) ^ E ≤ q) (hhi : q ≤ f.maxVal) :
    (2 : ℚ) ^ E ≤ f.toRat (f.roundRat rnd sat zs q) := by
  have hq0 : 0 < q := lt_of_lt_of_le (by positivity) hlo
  obtain ⟨-, -, hval⟩ := roundRat_spec hf rnd sat zs (ne_of_gt hq0) (by rw [abs_of_pos hq0]; exact hhi)
  rw [hval]
  simp only [not_lt.mpr hq0.le, ite_false, one_mul, abs_of_pos hq0]
  have hlog : E ≤ Int.log 2 q := le_log_of_le hq0 hlo
  have hsig : (2 ^ f.m : ℕ) ≤ roundSig rnd q (f.qexp q) := roundSig_ge rnd hq0 (hemin.trans hlog)
  have hsig' : (2 : ℚ) ^ ((f.m : ℕ) : ℤ) ≤ (roundSig rnd q (f.qexp q) : ℚ) := by
    rw [zpow_natCast]; exact_mod_cast hsig
  have hQ : E - f.m ≤ f.qexp q := by
    rw [qexp_eq hq0]; have := le_max_left (Int.log 2 q) f.emin; omega
  have hpow : (2 : ℚ) ^ (E - f.m) ≤ (2 : ℚ) ^ (f.qexp q) := zpow_le_zpow_right₀ (by norm_num) hQ
  calc (2 : ℚ) ^ E = (2 : ℚ) ^ ((f.m : ℕ) : ℤ) * (2 : ℚ) ^ (E - f.m) := by
        rw [← zpow_add₀ (by norm_num)]; congr 1; ring
    _ ≤ _ := mul_le_mul hsig' hpow (by positivity) (by positivity)

end Format

namespace FloatV

variable {f : Format}

/-- **A conversion to nearest keeps an upper power-of-two bound**: `|x| ≤ 2^E` (with
`2^E ≤ maxVal` and `emin ≤ E` of `g`) gives `|cvt x| ≤ 2^E`. -/
theorem abs_cvt_le_two_zpow {g : Format} (hg : g.Regular) {x : FloatV f} (hx : x.isFinite = true)
    {E : ℤ} (hE : (2 : ℚ) ^ E ≤ g.maxVal) (hemin : g.emin ≤ E) (hq : |x.toRat| ≤ (2 : ℚ) ^ E) :
    |(cvt x : FloatV g).toRat| ≤ (2 : ℚ) ^ E := by
  have hlt := (Format.roundRat_rn_err hg false (f.sign x.pat) (q := f.toRat x.pat) (hq.trans hE)).1
  unfold cvt; rw [Format.cvt_of_finite g .rn false hx, toRat_ofPat hlt]
  exact Format.abs_roundRat_le_two_zpow hg .rn false _ hE hemin hq

/-- **A conversion to nearest keeps a lower power-of-two bound**: `2^E ≤ x ≤ maxVal` of `g`
(`emin ≤ E`) gives `2^E ≤ cvt x`. -/
theorem two_zpow_le_cvt {g : Format} (hg : g.Regular) {x : FloatV f} (hx : x.isFinite = true)
    {E : ℤ} (hemin : g.emin ≤ E) (hlo : (2 : ℚ) ^ E ≤ x.toRat) (hhi : x.toRat ≤ g.maxVal) :
    (2 : ℚ) ^ E ≤ (cvt x : FloatV g).toRat := by
  have h0 : 0 ≤ x.toRat := le_trans (by positivity) hlo
  have hlt := (Format.roundRat_rn_err hg false (f.sign x.pat) (q := f.toRat x.pat)
    (abs_of_nonneg h0 ▸ hhi)).1
  unfold cvt; rw [Format.cvt_of_finite g .rn false hx, toRat_ofPat hlt]
  exact Format.two_zpow_le_roundRat hg .rn false _ hemin hlo hhi

/-- **`x + y` keeps an upper power-of-two bound**: finite operands with `|x + y| ≤ 2^E`
(`2^E ≤ maxVal`, `emin ≤ E`) give `|x + y|` rounded at most `2^E`. -/
theorem abs_add_le_two_zpow (hf : f.Regular) {x y : FloatV f} (hx : x.isFinite = true)
    (hy : y.isFinite = true) {E : ℤ} (hE : (2 : ℚ) ^ E ≤ f.maxVal) (hemin : f.emin ≤ E)
    (hq : |x.toRat + y.toRat| ≤ (2 : ℚ) ^ E) : |(add x y).toRat| ≤ (2 : ℚ) ^ E := by
  have hlt := (Format.roundRat_rn_err hf false (f.sign x.pat && f.sign y.pat)
    (q := f.toRat x.pat + f.toRat y.pat) (hq.trans hE)).1
  unfold add; rw [Format.add_of_finite .rn hx hy, toRat_ofPat hlt]
  exact Format.abs_roundRat_le_two_zpow hf .rn false _ hE hemin hq

/-- **`x + y` keeps a lower power-of-two bound**: `2^E ≤ x + y ≤ maxVal` (`emin ≤ E`) gives
`2^E` at most the rounded sum. -/
theorem two_zpow_le_add (hf : f.Regular) {x y : FloatV f} (hx : x.isFinite = true)
    (hy : y.isFinite = true) {E : ℤ} (hemin : f.emin ≤ E) (hlo : (2 : ℚ) ^ E ≤ x.toRat + y.toRat)
    (hhi : x.toRat + y.toRat ≤ f.maxVal) : (2 : ℚ) ^ E ≤ (add x y).toRat := by
  have h0 : 0 ≤ x.toRat + y.toRat := le_trans (by positivity) hlo
  have hlt := (Format.roundRat_rn_err hf false (f.sign x.pat && f.sign y.pat)
    (q := f.toRat x.pat + f.toRat y.pat) ((abs_of_nonneg h0).trans_le hhi)).1
  unfold add; rw [Format.add_of_finite .rn hx hy, toRat_ofPat hlt]
  exact Format.two_zpow_le_roundRat hf .rn false _ hemin hlo hhi

/-- **`x * y` keeps an upper power-of-two bound**: finite operands with `|x·y| ≤ 2^E`
(`2^E ≤ maxVal`, `emin ≤ E`) give the rounded product at most `2^E` in magnitude. -/
theorem abs_mul_le_two_zpow (hf : f.Regular) {x y : FloatV f} (hx : x.isFinite = true)
    (hy : y.isFinite = true) {E : ℤ} (hE : (2 : ℚ) ^ E ≤ f.maxVal) (hemin : f.emin ≤ E)
    (hq : |x.toRat * y.toRat| ≤ (2 : ℚ) ^ E) : |(mul x y).toRat| ≤ (2 : ℚ) ^ E := by
  have hlt := (Format.roundRat_rn_err hf false (f.sign x.pat != f.sign y.pat)
    (q := f.toRat x.pat * f.toRat y.pat) (hq.trans hE)).1
  unfold mul; rw [Format.mul_of_finite .rn hx hy, toRat_ofPat hlt]
  exact Format.abs_roundRat_le_two_zpow hf .rn false _ hE hemin hq

/-- **`x * y` keeps a lower power-of-two bound**: `2^E ≤ x·y ≤ maxVal` (`emin ≤ E`) gives `2^E`
at most the rounded product. -/
theorem two_zpow_le_mul (hf : f.Regular) {x y : FloatV f} (hx : x.isFinite = true)
    (hy : y.isFinite = true) {E : ℤ} (hemin : f.emin ≤ E) (hlo : (2 : ℚ) ^ E ≤ x.toRat * y.toRat)
    (hhi : x.toRat * y.toRat ≤ f.maxVal) : (2 : ℚ) ^ E ≤ (mul x y).toRat := by
  have h0 : 0 ≤ x.toRat * y.toRat := le_trans (by positivity) hlo
  have hlt := (Format.roundRat_rn_err hf false (f.sign x.pat != f.sign y.pat)
    (q := f.toRat x.pat * f.toRat y.pat) ((abs_of_nonneg h0).trans_le hhi)).1
  unfold mul; rw [Format.mul_of_finite .rn hx hy, toRat_ofPat hlt]
  exact Format.two_zpow_le_roundRat hf .rn false _ hemin hlo hhi

/-! ## The host's `float32` of a double -/

/-- **The host's `float32` keeps an upper power-of-two bound**: a finite double with
`|c| ≤ 2^E`, `−126 ≤ E ≤ 127`, gives `|hostF32 c| ≤ 2^E`. -/
theorem abs_hostF32_le_two_zpow {c : F64} (hc : c.isFinite = true) {E : ℤ} (hlo : -126 ≤ E)
    (hhi : E ≤ 127) (hq : |c.toRat| ≤ (2 : ℚ) ^ E) : |(hostF32 c).toRat| ≤ (2 : ℚ) ^ E := by
  rw [hostF32_eq_cvt (isFinite_iff.mp hc).1]
  exact abs_cvt_le_two_zpow Format.binary32_regular hc (Format.two_zpow_le_binary32_maxVal hhi)
    (by rw [Format.binary32_emin]; exact hlo) hq

/-- **The host's `float32` keeps a lower power-of-two bound**: a finite double with
`2^E ≤ c ≤ maxVal` of `float32`, `−126 ≤ E`, gives `2^E ≤ hostF32 c` (e.g. `eps ≥ 2^-125`). -/
theorem two_zpow_le_hostF32 {c : F64} (hc : c.isFinite = true) {E : ℤ} (hE : -126 ≤ E)
    (hlo : (2 : ℚ) ^ E ≤ c.toRat) (hhi : c.toRat ≤ Format.binary32.maxVal) :
    (2 : ℚ) ^ E ≤ (hostF32 c).toRat := by
  rw [hostF32_eq_cvt (isFinite_iff.mp hc).1]
  exact two_zpow_le_cvt Format.binary32_regular hc (by rw [Format.binary32_emin]; exact hE) hlo hhi

/-- **`abs_hostF32_le_two_zpow` in `ℝ`**: `|c| ≤ 2^E`, `−126 ≤ E ≤ 127`, gives
`|hostF32 c| ≤ 2^E`. -/
theorem abs_hostF32_le_two_zpow_real {c : F64} (hc : c.isFinite = true) {E : ℤ} (hlo : -126 ≤ E)
    (hhi : E ≤ 127) (hq : |c.toReal| ≤ (2 : ℝ) ^ E) : |(hostF32 c).toReal| ≤ (2 : ℝ) ^ E := by
  have e : (((2 : ℚ) ^ E : ℚ) : ℝ) = (2 : ℝ) ^ E := by push_cast; rfl
  have hq' : |c.toRat| ≤ (2 : ℚ) ^ E := by
    rw [toReal_eq, ← e, ← Rat.cast_abs] at hq; exact_mod_cast hq
  have := abs_hostF32_le_two_zpow hc hlo hhi hq'
  rw [toReal_eq, ← e, ← Rat.cast_abs]; exact_mod_cast this

/-- **`two_zpow_le_hostF32` in `ℝ`**: `2^E ≤ c ≤ maxVal` of `float32`, `−126 ≤ E`, gives
`2^E ≤ hostF32 c`. -/
theorem two_zpow_le_hostF32_real {c : F64} (hc : c.isFinite = true) {E : ℤ} (hE : -126 ≤ E)
    (hlo : (2 : ℝ) ^ E ≤ c.toReal) (hhi : c.toReal ≤ ((Format.binary32.maxVal : ℚ) : ℝ)) :
    (2 : ℝ) ^ E ≤ (hostF32 c).toReal := by
  have e : (((2 : ℚ) ^ E : ℚ) : ℝ) = (2 : ℝ) ^ E := by push_cast; rfl
  rw [toReal_eq, ← e] at hlo
  rw [toReal_eq] at hhi
  have := two_zpow_le_hostF32 hc hE (by exact_mod_cast hlo) (by exact_mod_cast hhi)
  rw [toReal_eq, ← e]; exact_mod_cast this

end FloatV

end TVA
