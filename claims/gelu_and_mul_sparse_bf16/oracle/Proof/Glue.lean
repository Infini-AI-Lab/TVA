import Proof.Consts

/-!
# The model's float operations as bounds on reals

Each lemma turns what the model allows for one operation (`NaNEq` to the IEEE result, `AddRel`, a
device fact) into finiteness and a bound on real values.
-/

namespace Claims.GeluAndMulSparse

open TVA

set_option maxHeartbeats 800000

/-- **A `tl.sum` of `n ≤ 2^15` finite `float32` lanes with tree depth at most `D ≤ 15`** (IEEE
additions, any tree): finite, within `((1+u)^D − 1) Σ|l| + η (n−1) (1+u)^D` of the exact sum. -/
theorem sum_real {n D : ℕ} (hD : D ≤ 15) (hn : n ≤ 2 ^ 15) (l : ℕ → F32) {t : Tree} {S : F32}
    (hcov : t.Covers n) (hd : t.depth ≤ D) (heval : t.Eval (AddRel false) l S)
    (hfin : ∀ i, i < n → (l i).isFinite = true)
    (hb : ∀ i, i < n → |(l i).toReal| ≤ 2 ^ 40) :
    S.isFinite = true ∧
      |S.toReal - ∑ i ∈ Finset.range n, (l i).toReal| ≤
        ((1 + u32) ^ D - 1) * ∑ i ∈ Finset.range n, |(l i).toReal| +
          eta32 * ((n - 1 : ℕ) : ℝ) * (1 + u32) ^ D := by
  have hf := Format.binary32_regular
  have hM : (Format.binary32.maxVal : ℚ) = (2 ^ 24 - 1) * 2 ^ 104 := Format.binary32_maxVal
  have hbq : ∀ i, i < n → |(l i).toRat| ≤ 2 ^ 40 := fun i hi => by
    have := hb i hi; unfold FloatV.toReal at this; exact_mod_cast this
  have hA : ((List.range n).map fun i => |(l i).toRat|).sum ≤ 2 ^ 55 := by
    rw [List.sum_map_range]
    calc _ ≤ ∑ i ∈ Finset.range n, (2 : ℚ) ^ 40 :=
          Finset.sum_le_sum fun i hi => hbq i (Finset.mem_range.mp hi)
      _ = n * 2 ^ 40 := by simp
      _ ≤ 2 ^ 15 * 2 ^ 40 := by
          have : (n : ℚ) ≤ 2 ^ 15 := by exact_mod_cast hn
          nlinarith
      _ = 2 ^ 55 := by norm_num
  have hu1 : (1 + Format.binary32.u) ^ D ≤ 2 := by
    rw [Format.binary32_u]
    calc (1 + (2 : ℚ) ^ (-24 : ℤ)) ^ D ≤ (1 + 2 ^ (-24 : ℤ)) ^ 15 :=
          pow_le_pow_right₀ (by norm_num) hD
      _ ≤ 2 := by norm_num
  have hA0 : 0 ≤ ((List.range n).map fun i => |(l i).toRat|).sum := by
    rw [List.sum_map_range]; exact Finset.sum_nonneg fun i _ => abs_nonneg _
  obtain ⟨hfinS, herr⟩ := sum_err_depth hf l hcov hd heval hfin (by
    unfold Tree.errBound
    rw [Format.binary32_eta, hM]
    have hn' : ((n - 1 : ℕ) : ℚ) ≤ 2 ^ 15 := by
      have : n - 1 ≤ 2 ^ 15 := by omega
      exact_mod_cast this
    have hp : 0 ≤ (1 + Format.binary32.u) ^ D :=
      pow_nonneg (by linarith [Format.u_nonneg (f := Format.binary32)]) D
    have h1 : ((1 + Format.binary32.u) ^ D - 1) * ((List.range n).map fun i => |(l i).toRat|).sum ≤
        2 ^ 55 := by nlinarith
    have h2 : (2 : ℚ) ^ (-150 : ℤ) * ((n - 1 : ℕ) : ℚ) * (1 + Format.binary32.u) ^ D ≤ 1 := by
      have : (2 : ℚ) ^ (-150 : ℤ) * ((n - 1 : ℕ) : ℚ) * (1 + Format.binary32.u) ^ D ≤
          2 ^ (-150 : ℤ) * 2 ^ 15 * 2 := by
        gcongr
      refine this.trans ?_
      norm_num
    norm_num at h1 h2 ⊢
    linarith)
  refine ⟨hfinS, ?_⟩
  rw [List.sum_map_range, List.sum_map_range, Format.binary32_u, Format.binary32_eta] at herr
  have := (Rat.cast_le (K := ℝ)).mpr herr
  unfold Tree.errBound at this
  push_cast at this
  unfold u32 eta32 FloatV.toReal
  simpa using this

/-- **`/` on `float32`** (`Device.DivFull`): finite, within `2^-22 |x/y| + 2^-148` of `x / y`. -/
theorem div_real {P : Platform} (hP : Device P) {x y r : F32} (hx : x.isFinite = true)
    (hy : y.isFinite = true) (hy0 : y.toReal ≠ 0) (hq : |x.toReal / y.toReal| ≤ 2 ^ 126)
    (h : P.div .binary32 x y r) :
    r.isFinite = true ∧
      |r.toReal - x.toReal / y.toReal| ≤ 2 ^ (-22 : ℤ) * |x.toReal / y.toReal| + 2 ^ (-148 : ℤ) := by
  exact Device.DivFull.apply hP.divFull h hx hy hy0 hq

/-- **`tl.sqrt` on `float32`** (`Device.SqrtF32`): on a normal input of moderate size, finite and
within `2^-22 √s + 2^-149` of `√s`. -/
theorem sqrt_real {P : Platform} (hP : Device P) {s r : F32} (hs : s.isFinite = true)
    (hlo : (2 : ℝ) ^ (-126 : ℤ) ≤ s.toReal) (_hhi : s.toReal ≤ 2 ^ 127)
    (h : P.math .sqrt .binary32 s r) :
    r.isFinite = true ∧
      |r.toReal - Real.sqrt s.toReal| ≤ 2 ^ (-22 : ℤ) * Real.sqrt s.toReal + 2 ^ (-149 : ℤ) := by
  exact Device.SqrtF32.apply hP.sqrtF32 h hs (Or.inr hlo)

/-- **The host's `eps` as a `float32`**: within `u |eps| + η`. -/
theorem hostF32_err {c : F64} (hc : c.isFinite = true) (hb : |c.toReal| ≤ 2 ^ 126) :
    (FloatV.hostF32 c).isFinite = true ∧
      |(FloatV.hostF32 c).toReal - c.toReal| ≤ u32 * |c.toReal| + eta32 := by
  unfold u32 eta32; exact FloatV.hostF32_err_real hc (hb.trans (by norm_num))

/-- **A fusable addition** (`tl.addc`) of finite `float32` values with room: finite, within
`3u(|x| + |y|) + 4η` of `x + y`. -/
theorem addc_real {fusion : Bool} {x y r : F32} (hx : x.isFinite = true) (hy : y.isFinite = true)
    (hb : |x.toReal| + |y.toReal| ≤ 2 ^ 126 + 2 ^ 111)
    (h : AddRel fusion x y r) :
    r.isFinite = true ∧
      |r.toReal - (x.toReal + y.toReal)| ≤ 3 * u32 * (|x.toReal| + |y.toReal|) + 4 * eta32 := by
  have hu : Format.binary32.u ≤ 1 / 16 := by rw [Format.binary32_u]; norm_num
  have h' := FloatV.AddRel.err_real Format.binary32_regular (by decide) hu h hx hy (by
    rw [Format.binary32_maxVal_real, Format.binary32_eta_real]; exact hb.trans (by norm_num))
  rw [Format.binary32_u_real, Format.binary32_eta_real] at h'
  exact h'

/-- **An IEEE product** of finite `float32` values with room: finite, within `u |a b| + η`. -/
theorem mul_lane {a b r : F32} (ha : a.isFinite = true) (hb : b.isFinite = true)
    (hab : |a.toReal * b.toReal| ≤ 2 ^ 120) (h : FloatV.NaNEq (FloatV.mul a b) r) :
    r.isFinite = true ∧ |r.toReal - a.toReal * b.toReal| ≤ u32 * |a.toReal * b.toReal| + eta32 := by
  exact h.mul_err_f32 ha hb (hab.trans (by norm_num))

/-- **`tl.mul_add a b c`** of finite `float32` values with room: finite, within
`3u(|a b| + |c|) + 4η` of `a b + c`. -/
theorem muladd_lane {fusion : Bool} {a b c r : F32} (ha : a.isFinite = true) (hb : b.isFinite = true)
    (hc : c.isFinite = true) (hroom : |a.toReal * b.toReal| + |c.toReal| ≤ 2 ^ 120)
    (h : FloatV.NaNEq (FloatV.add (FloatV.mul a b) c) r ∨
      (fusion = true ∧ FloatV.NaNEq (FloatV.fma a b c) r)) :
    r.isFinite = true ∧ |r.toReal - (a.toReal * b.toReal + c.toReal)| ≤
      3 * u32 * (|a.toReal * b.toReal| + |c.toReal|) + 4 * eta32 := by
  have h' := FloatV.mulAdd_err_f32 h ha hb hc (hroom.trans (by norm_num))
  unfold u32 eta32; exact ⟨h'.1, h'.2.trans (by norm_num)⟩

/-- **A `tl.sum` of products along a tree of fusable additions** (`tl.sumc`), `n ≤ 2^15` finite
lanes of magnitude at most `2^70`, depth at most `D ≤ 15`: finite, within
`((1+3u)^D − 1) Σ|l| + 4η (n−1) (1+3u)^D` of the exact sum. -/
theorem sumc_real {fusion : Bool} {n D : ℕ} (hD : D ≤ 15) (hn : n ≤ 2 ^ 15) (l : ℕ → F32)
    {t : Tree} {S : F32}
    (hcov : t.Covers n) (hd : t.depth ≤ D) (heval : t.Eval (AddRel fusion) l S)
    (hfin : ∀ i, i < n → (l i).isFinite = true)
    (hb : ∀ i, i < n → |(l i).toReal| ≤ 2 ^ 70) :
    S.isFinite = true ∧
      |S.toReal - ∑ i ∈ Finset.range n, (l i).toReal| ≤
        ((1 + 3 * u32) ^ D - 1) * ∑ i ∈ Finset.range n, |(l i).toReal| +
          4 * eta32 * ((n - 1 : ℕ) : ℝ) * (1 + 3 * u32) ^ D := by
  have hf := Format.binary32_regular
  have hs : Format.binary32.specials ≠ Format.Specials.finite := by
    rw [(Format.binary32_std.ieee)]; decide
  have hu : Format.binary32.u ≤ 1 / 16 := by rw [Format.binary32_u]; norm_num
  have hM : (Format.binary32.maxVal : ℚ) = (2 ^ 24 - 1) * 2 ^ 104 := Format.binary32_maxVal
  have hbq : ∀ i, i < n → |(l i).toRat| ≤ 2 ^ 70 := fun i hi => by
    have := hb i hi; unfold FloatV.toReal at this; exact_mod_cast this
  have hA : ((List.range n).map fun i => |(l i).toRat|).sum ≤ 2 ^ 85 := by
    rw [List.sum_map_range]
    calc _ ≤ ∑ i ∈ Finset.range n, (2 : ℚ) ^ 70 :=
          Finset.sum_le_sum fun i hi => hbq i (Finset.mem_range.mp hi)
      _ = n * 2 ^ 70 := by simp
      _ ≤ 2 ^ 15 * 2 ^ 70 := by
          have : (n : ℚ) ≤ 2 ^ 15 := by exact_mod_cast hn
          nlinarith
      _ = 2 ^ 85 := by norm_num
  have hu1 : (1 + 3 * Format.binary32.u) ^ D ≤ 2 := by
    rw [Format.binary32_u]
    calc (1 + 3 * (2 : ℚ) ^ (-24 : ℤ)) ^ D ≤ (1 + 3 * 2 ^ (-24 : ℤ)) ^ 15 :=
          pow_le_pow_right₀ (by norm_num) hD
      _ ≤ 2 := by norm_num
  have hA0 : 0 ≤ ((List.range n).map fun i => |(l i).toRat|).sum := by
    rw [List.sum_map_range]; exact Finset.sum_nonneg fun i _ => abs_nonneg _
  obtain ⟨hfinS, herr⟩ := sumc_err_depth hf hs hu fusion l hcov hd heval hfin (by
    unfold Tree.errBound
    rw [Format.binary32_eta, hM]
    have hn' : ((n - 1 : ℕ) : ℚ) ≤ 2 ^ 15 := by
      have : n - 1 ≤ 2 ^ 15 := by omega
      exact_mod_cast this
    have hp : 0 ≤ (1 + 3 * Format.binary32.u) ^ D :=
      pow_nonneg (by linarith [Format.u_nonneg (f := Format.binary32)]) D
    have h1 : ((1 + 3 * Format.binary32.u) ^ D - 1) *
        ((List.range n).map fun i => |(l i).toRat|).sum ≤ 2 ^ 85 := by nlinarith
    have h2 : 4 * (2 : ℚ) ^ (-150 : ℤ) * ((n - 1 : ℕ) : ℚ) * (1 + 3 * Format.binary32.u) ^ D ≤ 1 := by
      have : 4 * (2 : ℚ) ^ (-150 : ℤ) * ((n - 1 : ℕ) : ℚ) * (1 + 3 * Format.binary32.u) ^ D ≤
          4 * 2 ^ (-150 : ℤ) * 2 ^ 15 * 2 := by
        gcongr
      refine this.trans ?_
      norm_num
    norm_num at h1 h2 ⊢
    linarith)
  refine ⟨hfinS, ?_⟩
  rw [List.sum_map_range, List.sum_map_range, Format.binary32_u, Format.binary32_eta] at herr
  have := (Rat.cast_le (K := ℝ)).mpr herr
  unfold Tree.errBound at this
  push_cast at this
  unfold u32 eta32 FloatV.toReal
  simpa using this

/-- **An IEEE sum** of finite `float32` values with room: finite, within `u |x + y| + η`. -/
theorem add_lane {x y r : F32} (hx : x.isFinite = true) (hy : y.isFinite = true)
    (hxy : |x.toReal + y.toReal| ≤ 2 ^ 120) (h : FloatV.NaNEq (FloatV.add x y) r) :
    r.isFinite = true ∧ |r.toReal - (x.toReal + y.toReal)| ≤ u32 * |x.toReal + y.toReal| + eta32 := by
  exact h.add_err_f32 hx hy (hxy.trans (by norm_num))

/-- **An IEEE difference** of finite `float32` values with room: finite, within `u |x − y| + η`. -/
theorem sub_lane {x y r : F32} (hx : x.isFinite = true) (hy : y.isFinite = true)
    (hxy : |x.toReal - y.toReal| ≤ 2 ^ 120) (h : FloatV.NaNEq (FloatV.sub x y) r) :
    r.isFinite = true ∧ |r.toReal - (x.toReal - y.toReal)| ≤ u32 * |x.toReal - y.toReal| + eta32 := by
  exact h.sub_err_f32 hx hy (hxy.trans (by norm_num))

/-- **`float32 → bfloat16`** (`.to(bfloat16)`, the store's conversion): finite, within
`2^-8 |y| + 2^-134`. -/
theorem cvt16_lane {y : F32} {r : BF16} (hy : y.isFinite = true) (hb : |y.toReal| ≤ 2 ^ 120)
    (h : FloatV.NaNEq (FloatV.cvtWith .rn y) r) :
    r.isFinite = true ∧ |r.toReal - y.toReal| ≤ ub * |y.toReal| + etab := by
  exact h.cvt_err_f32_bf16 hy (hb.trans (by norm_num))

/-- **`bfloat16 → float32`** (`.to(tl.float32)`): exact on a finite value. -/
theorem cvt32_lane {x : BF16} {r : F32} (hx : x.isFinite = true)
    (h : FloatV.NaNEq (FloatV.cvtWith .rn x) r) :
    r.isFinite = true ∧ r.toReal = x.toReal := by
  exact h.widen_bf16_f32 hx

/-- **`-x`**: exact on a finite value. -/
theorem neg_lane {x r : F32} (hx : x.isFinite = true) (h : FloatV.NaNEq (FloatV.neg x) r) :
    r.isFinite = true ∧ r.toReal = -x.toReal := by
  exact h.neg_exact hx

end Claims.GeluAndMulSparse
