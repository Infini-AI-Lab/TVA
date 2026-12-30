import Claim
import TVA.Proof
import Proof.Vals

/-!
# The numerics of one chunk

One trip of the chunk loop computes `scale · state + new_states` with `scale = tl.exp(dA_cs)`.
This file bounds it from the device fact for `tl.exp` (`Device.ExpF32`) and the IEEE
operations, with the constants of the claim's tolerance `tol`.
-/
namespace Claims.SsdStatePassing

open TVA Classical

/-- **`scale * state + new_states`**: with finite operands whose product is at most `M` and
`M + |n| ≤ 2^126`, the result (two roundings, or one `fma`) is finite and within
`(2^-23 + 2^-47)·(M + |n|) + 3·2^-150` of the exact `s·v + n`. -/
theorem muladd_step {fusion : Bool} {s v n r : F32} (hs : s.isFinite = true)
    (hv : v.isFinite = true) (hn : n.isFinite = true)
    (h : FloatV.NaNEq (FloatV.add (FloatV.mul s v) n) r ∨
      (fusion = true ∧ FloatV.NaNEq (FloatV.fma s v n) r))
    {M : ℝ} (hM : |s.toReal * v.toReal| ≤ M) (hroom : M + |n.toReal| ≤ 2 ^ 126) :
    r.isFinite = true ∧
      |r.toReal - (s.toReal * v.toReal + n.toReal)| ≤ (2 ^ (-23 : ℤ) + 2 ^ (-47 : ℤ)) * (M + |n.toReal|) + 3 * 2 ^ (-150 : ℤ) := by
  have hreg := Format.binary32_regular
  have hmax : (2 : ℝ) ^ 127 ≤ ((Format.binary32.maxVal : ℚ) : ℝ) := by
    simpa using Format.binary32_maxVal_ge
  have hu : (2 : ℝ) ^ (-24 : ℤ) = 1 / 16777216 := by norm_num
  have he : (2 : ℝ) ^ (-150 : ℤ) ≥ 0 := by positivity
  set a := s.toReal * v.toReal with ha
  set N := n.toReal with hN
  have haM : |a| ≤ 2 ^ 126 := by
    have := abs_nonneg N; linarith
  have hMn : |a| + |N| ≤ M + |N| := by linarith
  have h0a := abs_nonneg a
  have h0N := abs_nonneg N
  have h126 : (2 : ℝ) ^ 126 ≤ 2 ^ 127 / 2 := by norm_num
  rcases h with hne | ⟨-, hne⟩
  · -- two roundings
    obtain ⟨hpf, hpe⟩ := FloatV.mul_err_real hreg hs hv (by linarith)
    rw [Format.binary32_u_real, Format.binary32_eta_real] at hpe
    set p := (FloatV.mul s v).toReal with hp
    have hpabs : |p| ≤ |a| * 2 ^ (-24 : ℤ) + 2 ^ (-150 : ℤ) + |a| := by
      have := abs_sub_abs_le_abs_sub p a
      have h2 := abs_sub_comm p a
      linarith
    have hpN : |p + N| ≤ ((Format.binary32.maxVal : ℚ) : ℝ) := by
      have := abs_add_le p N
      have hh : |a| * 2 ^ (-24 : ℤ) ≤ 2 ^ 102 := by
        have := mul_le_mul_of_nonneg_right haM (show (0:ℝ) ≤ 2 ^ (-24 : ℤ) by positivity)
        have e : (2:ℝ) ^ 126 * 2 ^ (-24 : ℤ) = 2 ^ 102 := by norm_num
        linarith
      have h1 : (2:ℝ) ^ (-150 : ℤ) ≤ 1 := by norm_num
      have h2 : (2:ℝ) ^ 126 + 2 ^ 102 + 1 ≤ 2 ^ 127 := by norm_num
      have h3 : |N| + |a| ≤ 2 ^ 126 := by linarith
      linarith
    obtain ⟨hrf, hre⟩ := FloatV.add_err_real hreg hpf hn hpN
    rw [Format.binary32_u_real, Format.binary32_eta_real] at hre
    have hr := hne.exact_of_isFinite hrf
    refine ⟨hr.1, ?_⟩
    rw [hr.2.2]
    have e1 : (FloatV.add (FloatV.mul s v) n).toReal - (a + N) =
        ((FloatV.add (FloatV.mul s v) n).toReal - (p + N)) + (p - a) := by ring
    rw [e1]
    have t := abs_add_le ((FloatV.add (FloatV.mul s v) n).toReal - (p + N)) (p - a)
    have hpN' : |p + N| ≤ (1 + 2 ^ (-24 : ℤ)) * |a| + 2 ^ (-150 : ℤ) + |N| := by
      have := abs_add_le p N
      nlinarith
    have hb : |p + N| * 2 ^ (-24 : ℤ) ≤
        ((1 + 2 ^ (-24 : ℤ)) * |a| + 2 ^ (-150 : ℤ) + |N|) * 2 ^ (-24 : ℤ) :=
      mul_le_mul_of_nonneg_right hpN' (by positivity)
    have k1 : (2 : ℝ) ^ (-24 : ℤ) * 2 ^ (-24 : ℤ) ≤ 2 ^ (-47 : ℤ) := by norm_num
    have k2 : (2 : ℝ) ^ (-24 : ℤ) * 2 ^ (-150 : ℤ) ≤ 2 ^ (-150 : ℤ) := by norm_num
    have k3 : (2 : ℝ) ^ (-24 : ℤ) ≤ 2 ^ (-23 : ℤ) := by norm_num
    have k4 : (2 : ℝ) ^ (-24 : ℤ) * 2 = 2 ^ (-23 : ℤ) := by norm_num
    nlinarith [mul_nonneg h0a h0N, mul_le_mul_of_nonneg_left k1 h0a,
      mul_le_mul_of_nonneg_left k3 h0N, mul_le_mul_of_nonneg_left hMn (show (0:ℝ) ≤ 2 ^ (-23 : ℤ) + 2 ^ (-47 : ℤ) by positivity)]
  · -- one fma
    obtain ⟨hrf, hre⟩ := hne.fma_err_f32 hs hv hn (by
      have := abs_add_le a N
      have : (2 : ℝ) ^ (126 : ℕ) ≤ 2 ^ (127 : ℤ) := by norm_num
      linarith)
    refine ⟨hrf, hre.trans ?_⟩
    have hsum := abs_add_le a N
    have k3 : (2 : ℝ) ^ (-24 : ℤ) ≤ 2 ^ (-23 : ℤ) + 2 ^ (-47 : ℤ) := by norm_num
    have k5 : (2 : ℝ) ^ (-150 : ℤ) ≤ 3 * 2 ^ (-150 : ℤ) := by linarith
    nlinarith [mul_le_mul_of_nonneg_left (show |a + N| ≤ M + |N| by linarith)
      (show (0:ℝ) ≤ 2 ^ (-24 : ℤ) by positivity),
      mul_le_mul_of_nonneg_right k3 (show (0:ℝ) ≤ M + |N| by linarith)]


/-! ## The decay -/

/-- `2^-150` as a fraction. -/
theorem z150 : (2 : ℝ) ^ (-150 : ℤ) = 1 / 2 ^ 150 := by norm_num

/-- **The decay's error** (`Device.ExpF32`): if the computed exponent is within `δ` of the exact
`D`, `D ≤ 64`, then every result of `tl.exp` is finite and within the claim's `errE` of `e^D`. -/
theorem exp_step {P : Platform} (hexp : Device.ExpF32 P) {D δ : ℝ} (hD : D ≤ 64) (hδ0 : 0 ≤ δ)
    (hδ : δ ≤ |D| * 2 ^ (-24 : ℤ) + 2 ^ (-150 : ℤ)) {a e : F32} (ha : a.isFinite = true)
    (hae : |a.toReal - D| ≤ δ) (he : P.math .exp .binary32 a e) :
    e.isFinite = true ∧ |e.toReal - Real.exp D| ≤
      (1 + (2 ^ (-22 : ℤ) + 2 ^ (-23 : ℤ) * (|D| + δ))) * Real.exp (D + δ) - Real.exp D +
        2 ^ (-140 : ℤ) := by
  have hroom : D + δ ≤ 88 := by
    have k2 : (2 : ℝ) ^ (-150 : ℤ) ≤ 1 := by norm_num
    rw [show (2 : ℝ) ^ (-24 : ℤ) = 1 / 16777216 by norm_num] at hδ
    rcases abs_cases D with ⟨h, -⟩ | ⟨h, -⟩ <;> rw [h] at hδ <;> linarith
  obtain ⟨hf, herr⟩ := hexp.near he ha hae hroom
  refine ⟨hf, herr.trans (le_of_eq ?_)⟩
  rw [Real.exp_add]; ring


/-- **The decay's exponent**: the `float32` difference of two non-positive finite `dA_cumsum`
values is finite and within `|d|·2^-24 + 2^-150` of the exact difference `d`. -/
theorem sub_step {q b a : F32} (hq : q.isFinite = true) (hq0 : q.toRat ≤ 0)
    (hb : b.isFinite = true) (hb0 : b.toRat ≤ 0) (h : FloatV.NaNEq (FloatV.sub q b) a) :
    a.isFinite = true ∧
      |a.toReal - (q.toReal - b.toReal)| ≤ |q.toReal - b.toReal| * 2 ^ (-24 : ℤ) + 2 ^ (-150 : ℤ) := by
  have hreg := Format.binary32_regular
  have hqm := FloatV.abs_toRat_le_maxVal hreg hq
  have hbm := FloatV.abs_toRat_le_maxVal hreg hb
  have hqr : q.toReal ≤ 0 := by unfold FloatV.toReal; exact_mod_cast hq0
  have hbr : b.toReal ≤ 0 := by unfold FloatV.toReal; exact_mod_cast hb0
  have hqmR : |q.toReal| ≤ ((Format.binary32.maxVal : ℚ) : ℝ) := by
    unfold FloatV.toReal; rw [← Rat.cast_abs]; exact_mod_cast hqm
  have hbmR : |b.toReal| ≤ ((Format.binary32.maxVal : ℚ) : ℝ) := by
    unfold FloatV.toReal; rw [← Rat.cast_abs]; exact_mod_cast hbm
  have hd : |q.toReal - b.toReal| ≤ ((Format.binary32.maxVal : ℚ) : ℝ) := by
    rw [abs_of_nonpos] at hqmR hbmR <;> try assumption
    rw [abs_le]; constructor <;> linarith
  obtain ⟨hf, he⟩ := h.sub_err_real hreg hq hb hd
  rw [Format.binary32_u_real, Format.binary32_eta_real] at he
  exact ⟨hf, he⟩

/-- **The new state** `scale·state + new_states` of one chunk: from the product's error against
the exact `e^{dRef}·x` and its size, the result is finite and within the claim's `tol` of
`sRef`. -/
theorem chunk_final {d : Inst} {S D I : Nat → Nat → Nat → F32} {h m c : Nat}
    (hV : vals d S D I) (hh : h < d.nheads)
    (hm : m < d.dim) (hc : c < d.nchunks) {fusion : Bool} {s v nw r : F32}
    (hs : s.isFinite = true) (hvf : v.isFinite = true) (hnf : nw.isFinite = true)
    (hn : nw.toReal = newV d S c h m)
    (hprod : |s.toReal * v.toReal - Real.exp (dRef d D h c) * xRef d S D I h m c| ≤
      eHat d D h c * tolIn d S D I h m c + errE d D h c * |xRef d S D I h m c|)
    (hmag : |s.toReal * v.toReal| ≤ eHat d D h c * (|xRef d S D I h m c| + tolIn d S D I h m c))
    (hmul : FloatV.NaNEq (FloatV.add (FloatV.mul s v) nw) r ∨
      (fusion = true ∧ FloatV.NaNEq (FloatV.fma s v nw) r)) :
    r.isFinite = true ∧ |r.toReal - sRef d S D I h m (c + 1)| ≤ tol d S D I h m (c + 1) := by
  obtain ⟨-, -, -, -, hroom⟩ := (hV.2 h hh m hm c hc).2
  have hroom' : eHat d D h c * (|xRef d S D I h m c| + tolIn d S D I h m c) + |nw.toReal| ≤ 2 ^ 126 := by
    rw [hn]; exact_mod_cast hroom
  obtain ⟨hrf, hre⟩ := muladd_step hs hvf hnf hmul hmag hroom'
  refine ⟨hrf, ?_⟩
  rw [z150] at hre
  have e1 : r.toReal - sRef d S D I h m (c + 1) =
      (r.toReal - (s.toReal * v.toReal + nw.toReal)) +
        (s.toReal * v.toReal - Real.exp (dRef d D h c) * xRef d S D I h m c) := by
    rw [sRef_succ, xRef, hn]
    ring
  rw [e1, hn]
  refine (abs_add_le _ _).trans ?_
  have hrho : rho d = 2 ^ (-23 : ℤ) + 2 ^ (-47 : ℤ) := rfl
  rw [tol_succ, z150, hrho]
  rw [hn] at hre
  linarith

/-- The decay's error bound is non-negative. -/
theorem dErr_nonneg (d : Inst) (D : Nat → Nat → Nat → F32) (h c : Nat) : 0 ≤ dErr d D h c := by
  unfold dErr; split_ifs <;> positivity

/-- The decay's error bound is at most one `float32` rounding of the exponent. -/
theorem dErr_le (d : Inst) (D : Nat → Nat → Nat → F32) (h c : Nat) :
    dErr d D h c ≤ |dRef d D h c| * 2 ^ (-24 : ℤ) + 2 ^ (-150 : ℤ) := by
  unfold dErr; split_ifs
  · exact le_rfl
  · positivity

/-- **The computed exponent** of chunk `c`: the loaded `dA_cumsum` value, or (when the chunk
starts a request after its first token) the `float32` difference with the value before it, is
finite and within `dErr` of `dRef`. -/
theorem dA_ok {d : Inst} {S D I : Nat → Nat → Nat → F32} {h c : Nat} (hV : vals d S D I)
    (hh : h < d.nheads)
    (hc : c < d.nchunks) {q b dAcs : F32}
    (hq : D h c (d.chunk - 1) = q)
    (hch : 0 < d.chunk)
    (hcase : (¬ hasSub d c ∧ dAcs = q) ∨
      (hasSub d c ∧ D h c (offR d c - 1) = b ∧ FloatV.NaNEq (FloatV.sub q b) dAcs))
    (hoff : hasSub d c → offR d c - 1 < d.chunk) :
    dAcs.isFinite = true ∧ |dAcs.toReal - dRef d D h c| ≤ dErr d D h c := by
  obtain ⟨hqf, -, hq0⟩ := hV.1.2 h hh c hc (d.chunk - 1) (by omega)
  rw [hq] at hqf hq0
  have hq0' : q.toRat ≤ 0 := by unfold FloatV.toReal at hq0; exact_mod_cast hq0
  have hqf' : q.isFinite = true := hqf
  rcases hcase with ⟨hs, rfl⟩ | ⟨hs, hb, hsub⟩
  · refine ⟨hqf', ?_⟩
    have : dRef d D h c = dAcs.toReal := by
      rw [dRef_eq, hq]
      simp [hs]
    rw [this, sub_self, abs_zero]
    unfold dErr; simp [hs]
  · obtain ⟨hbf, -, hb0⟩ := hV.1.2 h hh c hc (offR d c - 1) (hoff hs)
    rw [hb] at hbf hb0
    obtain ⟨hf, he⟩ := sub_step hqf' hq0' hbf (by unfold FloatV.toReal at hb0; exact_mod_cast hb0) hsub
    have hD : dRef d D h c = q.toReal - b.toReal := by
      rw [dRef_eq, hq, hb]
      simp [hs]
    refine ⟨hf, ?_⟩
    rw [hD]
    unfold dErr; simp only [hs, ite_true]; rw [hD]
    exact he

/-- **The decay, `exp`, and the state**: with the exponent within `dErr` of `dRef` and the state
within `tolIn` of `xRef`, the product `tl.exp(dA_cs) · state` is within `eHat·tolIn +
errE·|xRef|` of `e^{dRef}·xRef` and at most `eHat·(|xRef| + tolIn)`. -/
theorem prod_exp {P : Platform} (hexp : Device.ExpF32 P) {d : Inst}
    {S D I : Nat → Nat → Nat → F32} {h m c : Nat}
    (hV : vals d S D I) (hh : h < d.nheads) (hm : m < d.dim) (hc : c < d.nchunks)
    {dAcs e v : F32} (hdAf : dAcs.isFinite = true)
    (hdAe : |dAcs.toReal - dRef d D h c| ≤ dErr d D h c) (he : P.math .exp .binary32 dAcs e)
    (hve : |v.toReal - xRef d S D I h m c| ≤ tolIn d S D I h m c) :
    e.isFinite = true ∧
      |e.toReal * v.toReal - Real.exp (dRef d D h c) * xRef d S D I h m c| ≤
        eHat d D h c * tolIn d S D I h m c + errE d D h c * |xRef d S D I h m c| ∧
      |e.toReal * v.toReal| ≤ eHat d D h c * (|xRef d S D I h m c| + tolIn d S D I h m c) := by
  have hD64 := (hV.2 h hh m hm c hc).1.2
  obtain ⟨hef, hee⟩ := exp_step hexp hD64 (dErr_nonneg d D h c) (dErr_le d D h c) hdAf hdAe he
  have hee' : |e.toReal - Real.exp (dRef d D h c)| ≤ errE d D h c := hee
  have hE := Real.exp_pos (dRef d D h c)
  have he_abs : |e.toReal| ≤ eHat d D h c := by
    unfold eHat
    have := abs_sub_abs_le_abs_sub e.toReal (Real.exp (dRef d D h c))
    rw [abs_of_pos hE] at this
    linarith
  have hT : 0 ≤ tolIn d S D I h m c := (abs_nonneg _).trans hve
  have hX := abs_nonneg (xRef d S D I h m c)
  refine ⟨hef, ?_, ?_⟩
  · have e1 : e.toReal * v.toReal - Real.exp (dRef d D h c) * xRef d S D I h m c =
        e.toReal * (v.toReal - xRef d S D I h m c) +
          (e.toReal - Real.exp (dRef d D h c)) * xRef d S D I h m c := by ring
    rw [e1]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul]
    have a1 : |e.toReal| * |v.toReal - xRef d S D I h m c| ≤ eHat d D h c * tolIn d S D I h m c :=
      mul_le_mul he_abs hve (abs_nonneg _) ((abs_nonneg _).trans he_abs)
    have a2 : |e.toReal - Real.exp (dRef d D h c)| * |xRef d S D I h m c| ≤
        errE d D h c * |xRef d S D I h m c| := mul_le_mul_of_nonneg_right hee' hX
    linarith
  · rw [abs_mul]
    have hv : |v.toReal| ≤ |xRef d S D I h m c| + tolIn d S D I h m c := by
      have := abs_sub_abs_le_abs_sub v.toReal (xRef d S D I h m c)
      linarith
    exact mul_le_mul he_abs hv (abs_nonneg _) ((abs_nonneg _).trans he_abs)

end Claims.SsdStatePassing
