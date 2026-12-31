import TVA.Proof.Float

/-!
# A row's dot product `tl.sum(x * y)` in `ℝ`

`sum_bcast_mul_depth_err` (`TVA.Proof.Float.SumBcast`) bounds a sum of rounded `float32` products
along a tree in `ℚ` over `List.range K`. A kernel usually states its tolerance on real values of
the first `D` lanes, the lanes from `D` to the block size `K` being masked to zero:

* `Dot.sum_range_of_zero`: terms that vanish from `N` to `B` drop out, `Σ_{k<B} = Σ_{k<N}`;
* `Dot.sum_mul_err`: the IEEE products `x k * y k` (`k < K`), summed along a tree of fusable
  additions of depth at most `Dp` with `(1 + 3·2^-24)^Dp ≤ 1 + c`, the lanes `k < D` of real values
  `X k`, `Y k` and the others zero: finite and within
  `(2^-24 + c·(1 + 2^-24))·A + 5·K·(1 + c)·2^-150` of `Σ_{k<D} X k·Y k`, `A = Σ_{k<D} |X k·Y k|`.
-/
namespace TVA.Dot

/-- **Zero lanes past `N`**: if `f k = 0` for `N ≤ k < B` (`N ≤ B`), then
`Σ_{k<B} f k = Σ_{k<N} f k`. -/
theorem sum_range_of_zero {M : Type*} [AddCommMonoid M] {N B : ℕ} (hNB : N ≤ B) (f : ℕ → M)
    (hz : ∀ k, N ≤ k → k < B → f k = 0) :
    ∑ k ∈ Finset.range B, f k = ∑ k ∈ Finset.range N, f k := by
  rw [← Finset.sum_range_add_sum_Ico _ hNB]
  rw [Finset.sum_eq_zero (s := Finset.Ico N B) (fun k hk => hz k (Finset.mem_Ico.1 hk).1
    (Finset.mem_Ico.1 hk).2), add_zero]

/-- **A row's dot product along a tree, in `ℝ`.** The IEEE products `p k` of finite `float32`
lanes `x k`, `y k` (`k < K`), summed along a tree `t` of fusable additions of depth at most `Dp`
with `(1 + 3·2^-24)^Dp ≤ 1 + c`; the lanes `k < D` have real values `X k`, `Y k`, and from `D` on
one factor is zero. With `A = Σ_{k<D} |X k·Y k|` and room
`(1 + c)·((1 + 2^-24)·A + 5·K·2^-150) ≤ 2^127 − 2^104`, the sum is finite and within
`(2^-24 + c·(1 + 2^-24))·A + 5·K·(1 + c)·2^-150` of `Σ_{k<D} X k·Y k`. -/
theorem sum_mul_err {fusion : Bool} {D K Dp : ℕ} (x y p : ℕ → F32) {t : Tree} {s : F32}
    (X Y : ℕ → ℝ) {c : ℚ} (hDK : D ≤ K)
    (hp : ∀ k, k < K → tl.MulRel .f32 (x k) (y k) (p k))
    (hcov : t.Covers K) (hd : t.depth ≤ Dp) (ht : t.Eval (AddRel fusion) p s)
    (hx : ∀ k, k < K → (x k).isFinite = true) (hy : ∀ k, k < K → (y k).isFinite = true)
    (hX : ∀ k, k < D → (x k).toReal = X k) (hY : ∀ k, k < D → (y k).toReal = Y k)
    (hz : ∀ k, D ≤ k → k < K → (x k).toReal = 0 ∨ (y k).toReal = 0)
    (hc : (1 + 3 * (2 : ℚ) ^ (-24 : ℤ)) ^ Dp ≤ 1 + c)
    (hroom : (1 + (c : ℝ)) * ((1 + 2 ^ (-24 : ℤ)) * ∑ k ∈ Finset.range D, |X k * Y k| +
      5 * K * 2 ^ (-150 : ℤ)) ≤ 2 ^ (127 : ℤ) - 2 ^ (104 : ℤ)) :
    s.isFinite = true ∧ |s.toReal - ∑ k ∈ Finset.range D, X k * Y k| ≤
      (2 ^ (-24 : ℤ) + (c : ℝ) * (1 + 2 ^ (-24 : ℤ))) * ∑ k ∈ Finset.range D, |X k * Y k| +
        5 * K * (1 + (c : ℝ)) * 2 ^ (-150 : ℤ) := by
  set a : ℕ → ℝ := fun k => (x k).toReal * (y k).toReal with ha
  have hz' : ∀ k, D ≤ k → k < K → a k = 0 := fun k h1 h2 => by
    rcases hz k h1 h2 with h | h <;> simp [ha, h]
  have hSa : ∑ k ∈ Finset.range K, a k = ∑ k ∈ Finset.range D, X k * Y k := by
    rw [sum_range_of_zero hDK a hz']
    exact Finset.sum_congr rfl fun k hk => by
      have hk' := Finset.mem_range.mp hk; simp only [ha, hX k hk', hY k hk']
  have hAa : ∑ k ∈ Finset.range K, |a k| = ∑ k ∈ Finset.range D, |X k * Y k| := by
    rw [sum_range_of_zero hDK (fun k => |a k|) (fun k h1 h2 => by simp [hz' k h1 h2])]
    exact Finset.sum_congr rfl fun k hk => by
      have hk' := Finset.mem_range.mp hk; simp only [ha, hX k hk', hY k hk']
  set A := ∑ k ∈ Finset.range D, |X k * Y k| with hAdef
  have hA0 : 0 ≤ A := Finset.sum_nonneg fun _ _ => abs_nonneg _
  have hc0 : (0 : ℚ) ≤ c := by
    have := Tree.one_le_pow (by positivity : (0 : ℚ) ≤ 3 * (2 : ℚ) ^ (-24 : ℤ)) Dp; linarith
  have hc0R : (0 : ℝ) ≤ c := by exact_mod_cast hc0
  -- every product is at most `A ≤ 2^127`
  have hA127 : A ≤ 2 ^ (127 : ℤ) := by
    have h1 : A ≤ (1 + (c : ℝ)) * ((1 + 2 ^ (-24 : ℤ)) * A + 5 * K * 2 ^ (-150 : ℤ)) := by
      have h2 : A ≤ (1 + 2 ^ (-24 : ℤ)) * A + 5 * K * 2 ^ (-150 : ℤ) := by
        have : (0 : ℝ) ≤ 2 ^ (-24 : ℤ) * A + 5 * K * 2 ^ (-150 : ℤ) := by positivity
        linarith
      have h3 : 0 ≤ (1 + 2 ^ (-24 : ℤ)) * A + 5 * K * 2 ^ (-150 : ℤ) := by positivity
      nlinarith
    have : (2 : ℝ) ^ (127 : ℤ) - 2 ^ (104 : ℤ) ≤ 2 ^ (127 : ℤ) := by norm_num
    linarith
  have hleaf : ∀ k, k < K → (p k).isFinite = true ∧
      |(p k).toReal - a k| ≤ 2 ^ (-24 : ℤ) * |a k| + 2 ^ (-150 : ℤ) := by
    intro k hk
    have hak : |a k| ≤ A := by
      rw [← hAa]
      exact Finset.single_le_sum (f := fun k => |a k|) (fun _ _ => abs_nonneg _)
        (Finset.mem_range.mpr hk)
    have hne : FloatV.NaNEq (FloatV.mul (x k) (y k)) (p k) := hp k hk
    exact hne.mul_err_f32 (hx k hk) (hy k hk) (hak.trans hA127)
  have hS1 : ∑ k ∈ Finset.range K, ((2 : ℝ) ^ (-24 : ℤ) * |a k| + 2 ^ (-150 : ℤ)) =
      2 ^ (-24 : ℤ) * A + K * 2 ^ (-150 : ℤ) := by
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_range, nsmul_eq_mul,
      hAa]
  have hS2 : ∑ k ∈ Finset.range K, ((1 + (2 : ℝ) ^ (-24 : ℤ)) * |a k| + 2 ^ (-150 : ℤ)) =
      (1 + 2 ^ (-24 : ℤ)) * A + K * 2 ^ (-150 : ℤ) := by
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_range, nsmul_eq_mul,
      hAa]
  have hn1 : ((K - 1 : ℕ) : ℝ) ≤ K := by exact_mod_cast Nat.sub_le K 1
  have hη : 4 * (2 : ℝ) ^ (-150 : ℤ) * ((K - 1 : ℕ) : ℝ) * (1 + c) ≤
      (1 + c) * (4 * K * 2 ^ (-150 : ℤ)) := by
    have := mul_le_mul_of_nonneg_left hn1 (by positivity : (0 : ℝ) ≤ 4 * 2 ^ (-150 : ℤ) * (1 + c))
    nlinarith
  obtain ⟨hfin, herr⟩ := sumc_err_approx (ρ := 2 ^ (-24 : ℤ)) (ε := 2 ^ (-150 : ℤ))
    Format.binary32_regular (by decide)
    (by rw [Format.binary32_u]; norm_num) fusion hcov hd ht hleaf
    (by rw [Format.binary32_u]; exact hc)
    (by
      rw [hS2, Format.binary32_eta_real, Format.binary32_maxVal_real]
      have e : (1 + (c : ℝ)) * ((1 + 2 ^ (-24 : ℤ)) * A + K * 2 ^ (-150 : ℤ)) +
          (1 + c) * (4 * K * 2 ^ (-150 : ℤ)) =
          (1 + (c : ℝ)) * ((1 + 2 ^ (-24 : ℤ)) * A + 5 * K * 2 ^ (-150 : ℤ)) := by ring
      have e2 : (2 : ℝ) ^ (127 : ℤ) - 2 ^ (104 : ℤ) ≤ (2 ^ 24 - 1) * 2 ^ 104 / 2 - 2 * 2 ^ (-150 : ℤ) := by
        norm_num
      generalize (2 : ℝ) ^ (-150 : ℤ) = η at *
      generalize (2 : ℝ) ^ (-24 : ℤ) = u at *
      generalize (2 : ℝ) ^ (127 : ℤ) - 2 ^ (104 : ℤ) = M at *
      linarith)
  refine ⟨hfin, ?_⟩
  rw [← hSa]
  refine herr.trans ?_
  rw [hS1, hS2, Format.binary32_eta_real]
  have e : (2 : ℝ) ^ (-24 : ℤ) * A + K * 2 ^ (-150 : ℤ) +
      c * ((1 + 2 ^ (-24 : ℤ)) * A + K * 2 ^ (-150 : ℤ)) + (1 + c) * (4 * K * 2 ^ (-150 : ℤ)) =
      (2 ^ (-24 : ℤ) + (c : ℝ) * (1 + 2 ^ (-24 : ℤ))) * A + 5 * K * (1 + (c : ℝ)) * 2 ^ (-150 : ℤ) := by
    ring
  linarith

end TVA.Dot
