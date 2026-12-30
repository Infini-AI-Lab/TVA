import Proof.Defs

/-!
# `gemma_rmsnorm_bf16`: one program's row satisfies `RowDone`

`qn`: from the facts the walk gives (`Proof.Walk`), the row `p` of program `p` has the `out`
values `RowDone` asks for, in the final memory: the row sum (`Norm.sq_err`, `Norm.sumsq_err`), the
factor (`Norm.mean_err`, `Norm.add_eps_err`, `Norm.rstd_sqrt_div`) and each element
(`Norm.elem_err` with the rounded weight `1.0 + w`, `FloatV.NaNEq.cvt_approx_f32_bf16`).
-/

set_option maxHeartbeats 4000000

namespace Claims.GemmaRmsNorm

open TVA

/-- `|X|·R ≤ 2^9` for an element `X` of a row whose sum of squares is `A ≥ X²`, with
`R = 1/√(A/N + eps)`, `0 < N ≤ 2^18`, `eps > 0`. -/
theorem xr_le {X A eps : ℝ} {N : Nat} (hN0 : 0 < N) (hN : N ≤ 262144) (hXA : X ^ 2 ≤ A)
    (heps : 0 < eps) :
    |X| * (1 / Real.sqrt (A / N + eps)) ≤ (2 : ℝ) ^ (9 : ℤ) := by
  have hNr : (0 : ℝ) < N := by exact_mod_cast hN0
  have hA0 : 0 ≤ A := le_trans (sq_nonneg X) hXA
  have hV : 0 < A / N + eps := by positivity
  have hs : 0 < Real.sqrt (A / N + eps) := Real.sqrt_pos.mpr hV
  rw [mul_one_div, div_le_iff₀ hs]
  -- `X² ≤ 2^18·(A/N + eps)`, then take square roots
  have h1 : X ^ 2 ≤ ((2 : ℝ) ^ (9 : ℤ)) ^ 2 * (A / N + eps) := by
    have e : ((2 : ℝ) ^ (9 : ℤ)) ^ 2 = 262144 := by norm_num
    rw [e]
    have hNle : (N : ℝ) ≤ 262144 := by exact_mod_cast hN
    have h2 : A ≤ N * (A / N) := by rw [mul_div_cancel₀ A hNr.ne']
    have h3 : N * (A / N) ≤ 262144 * (A / N) :=
      mul_le_mul_of_nonneg_right hNle (div_nonneg hA0 hNr.le)
    nlinarith
  have h2 : Real.sqrt (X ^ 2) ≤ Real.sqrt (((2 : ℝ) ^ (9 : ℤ)) ^ 2 * (A / N + eps)) :=
    Real.sqrt_le_sqrt h1
  rw [Real.sqrt_sq_eq_abs, Real.sqrt_mul (by positivity), Real.sqrt_sq (by positivity)] at h2
  exact h2

/-- **One program**: from the values the walk computed and the facts the `Safe` rules gave, the
final memory satisfies `RowDone` at row `p`. -/
theorem qn {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {p : Nat} (hp : p < d.M)
    (m : Mem) (P : Platform) (hdiv : Device.DivFull P) (hsqrt : Device.SqrtF32 P)
    (hdepth : Device.SumDepth P) {fusion : Bool} (one : F32) (hone : one = FloatV.litF32 (FloatV.ofPat 0x3FF0000000000000))
    (x16 : Tensor [d.BN] BF16) (xf xx : Tensor [d.BN] F32) (s : F32) (nf q v s1 r : Tensor [] F32)
    (w16 : Tensor [d.BN] BF16) (wf z1 cw z2 : Tensor [d.BN] F32) (y16 : Tensor [d.BN] BF16)
    (hx16 : ∀ l : Idx [d.BN], l.1.val < d.N →
      init.read .bf16 (d.x.ptr (xIdx d p l.1.val : Int)).addr = some (x16.get l))
    (hz : ∀ l : Idx [d.BN], ¬ l.1.val < d.N → x16.get l = FloatV.litBF16 (FloatV.ofPat 0))
    (hxf : ∀ l : Idx [d.BN], FloatV.NaNEq (FloatV.cvtWith .rn (x16.get l)) (xf.get l))
    (hxx : ∀ l : Idx [d.BN], FloatV.NaNEq (FloatV.mul (xf.get l) (xf.get l)) (xx.get l))
    (htree : ∃ t : Tree, t.Covers d.BN ∧ t.depth ≤ tl.sumBound P d.BN ∧
      t.Eval (AddRel fusion) (fun i => if h : i < d.BN then xx.get1 ⟨i, h⟩ else default) s)
    (hnf : tl.ItofRel .binary32 (d.N : ℤ) (nf.get ()))
    (hq : P.div .binary32 s (nf.get ()) (q.get ()))
    (hv : AddRel fusion q.item (FloatV.hostF32 d.eps) (v.get ()))
    (hs1 : P.math .sqrt .binary32 (v.get ()) (s1.get ()))
    (hr : P.div .binary32 one (s1.get ()) (r.get ()))
    (hw16 : ∀ l : Idx [d.BN], l.1.val < d.N →
      init.read .bf16 (d.w.ptr (l.1.val : Int)).addr = some (w16.get l))
    (hwf : ∀ l : Idx [d.BN], FloatV.NaNEq (FloatV.cvtWith .rn (w16.get l)) (wf.get l))
    (hz1 : ∀ l : Idx [d.BN], FloatV.NaNEq (FloatV.mul (xf.get l) r.item) (z1.get l))
    (hcw : ∀ l : Idx [d.BN], FloatV.NaNEq (FloatV.add one (wf.get l)) (cw.get l))
    (hz2 : ∀ l : Idx [d.BN], FloatV.NaNEq (FloatV.mul (z1.get l) (cw.get l)) (z2.get l))
    (hy16 : ∀ l : Idx [d.BN], FloatV.NaNEq (FloatV.cvtWith .rn (z2.get l)) (y16.get l))
    (hyread : ∀ l : Idx [d.BN], l.1.val < d.N →
      m.read .bf16 (d.out.ptr (outIdx d p l.1.val : Int)).addr = some (y16.get l)) :
    RowDone d init m p := by
  obtain ⟨-, -, hA⟩ := pre_values hpre
  have hN1 : 1 ≤ d.N := hd.n_range.1
  have hN2 : d.N ≤ 131072 := hd.n_range.2
  have hNBN : d.N ≤ d.BN := hd.bn_range.1
  have hBN := bn_le hd
  have hone' : one.isFinite = true ∧ one.toReal = 1 := by
    rw [hone, FloatV.litF32_one]; exact ⟨FloatV.isFinite_ofRat_one_f32, FloatV.toReal_ofRat_one_f32⟩
  -- the row's inputs
  let a : Nat → BF16 := fun j => xv d init p j
  have hxa : ∀ l : Idx [d.BN], l.1.val < d.N → x16.get l = a l.1.val := by
    intro l hl
    exact (rval_of_read (hx16 l hl)).symm
  have hfa : ∀ j, j < d.N → (a j).isFinite = true := fun j hj => hA.x_ok p hp j hj
  set A : ℝ := rowSum d (xv d init) p with hAdef
  have hAsum : A = ∑ j ∈ Finset.range d.BN, (if j < d.N then (a j).toReal ^ 2 else 0) := by
    rw [hAdef, rowSum]
    have h1 : ∑ j ∈ Finset.range d.N, (xv d init p j).toReal ^ (2 : ℤ) =
        ∑ j ∈ Finset.range d.N, (if j < d.N then (a j).toReal ^ 2 else 0) := by
      refine Finset.sum_congr rfl fun j hj => ?_
      rw [if_pos (Finset.mem_range.mp hj), zpow_two, pow_two]
    rw [h1]
    refine Finset.sum_subset (Finset.range_subset_range.mpr hNBN) ?_
    intro j _ hj
    rw [if_neg (fun h => hj (Finset.mem_range.mpr h))]
  have hAle : A ≤ (2 : ℝ) ^ (125 : ℤ) := by
    have h := (hA.row_ok p hp).2
    rw [show ((2 ^ 125 : ℕ) : ℝ) = (2 : ℝ) ^ (125 : ℤ) by norm_num] at h
    exact h
  have hAle' : A ≤ (2 : ℝ) ^ (126 : ℤ) := hAle.trans (by norm_num)
  have hA0 : 0 ≤ A := Finset.sum_nonneg fun j _ => by positivity
  have hsq : ∀ j, j < d.N → (a j).toReal ^ 2 ≤ A := by
    intro j hj
    rw [hAsum]
    have := Finset.single_le_sum (f := fun k => if k < d.N then (a k).toReal ^ 2 else 0)
      (fun k _ => by positivity) (Finset.mem_range.mpr (lt_of_lt_of_le hj hNBN))
    simpa [hj] using this
  -- the per-lane squares (`Norm.sq_err`)
  let aa : Nat → ℝ := fun j => if j < d.N then (a j).toReal ^ 2 else 0
  have hleaf : ∀ j, j < d.BN →
      ((fun i => if h : i < d.BN then xx.get1 ⟨i, h⟩ else default) j).isFinite = true ∧
      |((fun i => if h : i < d.BN then xx.get1 ⟨i, h⟩ else default) j).toReal - aa j| ≤
        (2 : ℝ) ^ (-24 : ℤ) * aa j + (2 : ℝ) ^ (-150 : ℤ) := by
    intro j hj
    simp only [hj, dite_true]
    let l : Idx [d.BN] := (⟨j, hj⟩, ())
    show (xx.get l).isFinite = true ∧ |(xx.get l).toReal - _| ≤ _
    have hval : (xf.get l).isFinite = true ∧ (xf.get l).toReal ^ 2 = aa j := by
      by_cases hjN : j < d.N
      · have hb : x16.get l = a j := hxa l hjN
        obtain ⟨hf1, hv1⟩ := (hxf l).widen_bf16_f32 (by rw [hb]; exact hfa j hjN)
        rw [hb] at hv1
        exact ⟨hf1, by simp only [aa, if_pos hjN, hv1]⟩
      · have hb : x16.get l = FloatV.ofPat 0 := by rw [hz l hjN, FloatV.litBF16_ofPat_zero]
        obtain ⟨hf1, hv1⟩ := (hxf l).widen_bf16_f32 (by rw [hb]; exact FloatV.isFinite_ofPat_zero Format.bfloat16_regular)
        rw [hb, FloatV.toReal_ofPat_zero] at hv1
        exact ⟨hf1, by simp only [aa, if_neg hjN, hv1]; norm_num⟩
    have h63 : |(xf.get l).toReal| ≤ 2 ^ (63 : ℤ) := by
      have h1 : (xf.get l).toReal ^ 2 ≤ ((2 : ℝ) ^ (63 : ℤ)) ^ 2 := by
        rw [hval.2]
        have : aa j ≤ A := by
          simp only [aa]; split_ifs with hjN
          · exact hsq j hjN
          · exact hA0
        exact this.trans (hAle'.trans (by norm_num))
      exact abs_le_of_sq_le_sq' h1 (by positivity) |>.elim (fun h1 h2 => abs_le.mpr ⟨h1, h2⟩)
    obtain ⟨h1, h2⟩ := Norm.sq_err (hxx l) hval.1 h63
    rw [hval.2] at h2
    exact ⟨h1, h2⟩
  -- the tree sum (`Norm.sumsq_err`, depth `≤ 17`)
  obtain ⟨tr, hcov, hdep, hev⟩ := htree
  have hdep17 : tr.depth ≤ 17 := hdep.trans (Device.SumDepth.sumBound_le hdepth (by omega))
  have hAsum' : ∑ j ∈ Finset.range d.BN, aa j = A := hAsum.symm
  have hBNr : (d.BN : ℝ) ≤ 131072 := by exact_mod_cast hBN
  obtain ⟨hsf, hserr⟩ := Norm.sumsq_err (c := 52 * 2 ^ (-24 : ℤ))
    (fun j _ => by simp only [aa]; split_ifs <;> positivity) hleaf hcov hdep17 hev (by norm_num)
    (by
      rw [hAsum']; push_cast
      have := mul_le_mul_of_nonneg_left hBNr (by positivity : (0 : ℝ) ≤ 5 * 2 ^ (-150 : ℤ))
      have h1 : (1 + 2 ^ (-24 : ℤ)) * A + 5 * d.BN * 2 ^ (-150 : ℤ) ≤
          (1 + 2 ^ (-24 : ℤ)) * 2 ^ (126 : ℤ) + 5 * 131072 * 2 ^ (-150 : ℤ) := by
        have := mul_le_mul_of_nonneg_left hAle' (by positivity : (0 : ℝ) ≤ 1 + 2 ^ (-24 : ℤ)); nlinarith
      refine (mul_le_mul_of_nonneg_left h1 (by positivity)).trans ?_
      norm_num)
  rw [hAsum'] at hserr
  have hs' : |s.toReal - A| ≤ 54 * 2 ^ (-24 : ℤ) * A + 2 ^ (-127 : ℤ) := by
    refine hserr.trans ?_
    push_cast
    have h1 : ((2 : ℝ) ^ (-24 : ℤ) + 52 * 2 ^ (-24 : ℤ) * (1 + 2 ^ (-24 : ℤ))) * A ≤ 54 * 2 ^ (-24 : ℤ) * A :=
      mul_le_mul_of_nonneg_right (by norm_num) hA0
    have h2 : 5 * (d.BN : ℝ) * (1 + 52 * 2 ^ (-24 : ℤ)) * 2 ^ (-150 : ℤ) ≤ 2 ^ (-127 : ℤ) := by
      have := mul_le_mul_of_nonneg_right hBNr (by positivity : (0 : ℝ) ≤ 5 * (1 + 52 * 2 ^ (-24 : ℤ)) * 2 ^ (-150 : ℤ))
      have e : (131072 : ℝ) * (5 * (1 + 52 * 2 ^ (-24 : ℤ)) * 2 ^ (-150 : ℤ)) ≤ 2 ^ (-127 : ℤ) := by norm_num
      nlinarith
    linarith
  -- the mean (`Norm.mean_err`, the row length exact in `float32`)
  obtain ⟨hnff, hnfv⟩ := tl.ItofRel.binary32_exact (by rw [abs_of_nonneg (by positivity)]; push_cast; omega) hnf
  have hNr : (1 : ℝ) ≤ d.N := by exact_mod_cast hN1
  obtain ⟨hqf, hqerr⟩ := Norm.mean_err (N := (d.N : ℝ)) hdiv hA0 hNr (by positivity) hsf hs'
    (by
      have := mul_le_mul_of_nonneg_left hNr (by positivity : (0 : ℝ) ≤ 2 ^ (126 : ℤ))
      have h1 : (1 + 54 * (2 : ℝ) ^ (-24 : ℤ)) * A ≤ (1 + 54 * 2 ^ (-24 : ℤ)) * 2 ^ (125 : ℤ) :=
        mul_le_mul_of_nonneg_left hAle (by positivity)
      have e : (1 + 54 * (2 : ℝ) ^ (-24 : ℤ)) * 2 ^ (125 : ℤ) + 2 ^ (-127 : ℤ) ≤ 2 ^ (126 : ℤ) * 1 := by
        norm_num
      linarith)
    hnff (by rw [hnfv]; push_cast; rfl) hq
  -- `+ eps` (`Norm.add_eps_err`, `eps` the host's `float32`)
  set mm : ℝ := A / d.N with hmm
  have hmm0 : 0 ≤ mm := div_nonneg hA0 (by positivity)
  have hmm125 : mm ≤ (2 : ℝ) ^ (125 : ℤ) := by
    rw [hmm, div_le_iff₀ (by positivity)]
    have : (2 : ℝ) ^ (125 : ℤ) * 1 ≤ (2 : ℝ) ^ (125 : ℤ) * d.N :=
      mul_le_mul_of_nonneg_left hNr (by positivity)
    linarith
  have he1 : (2 : ℝ) ^ (-100 : ℤ) ≤ d.eps.toReal := hd.eps_range.1.2
  have he2 : d.eps.toReal ≤ (2 : ℝ) ^ (100 : ℤ) := by
    have h := hd.eps_range.2.2
    rw [show ((2 ^ 100 : ℕ) : ℝ) = (2 : ℝ) ^ (100 : ℤ) by norm_num] at h
    exact h
  have heps0 : 0 < d.eps.toReal := lt_of_lt_of_le (by positivity) he1
  obtain ⟨hef, heerr⟩ := FloatV.hostF32_err_real hd.eps_range.1.1
    (by rw [abs_of_pos heps0]; exact he2.trans (by norm_num))
  obtain ⟨hvf, hverr⟩ := Norm.add_eps_err (ε₀ := 2 ^ (-100 : ℤ)) hmm0 (by norm_num) (by positivity)
    (by positivity) he1 hqf hqerr hef heerr
    (by
      have h1 : (1 + (54 * 2 ^ (-24 : ℤ) + 2 ^ (-22 : ℤ) * (1 + 54 * 2 ^ (-24 : ℤ)))) * mm ≤
          (1 + (54 * 2 ^ (-24 : ℤ) + 2 ^ (-22 : ℤ) * (1 + 54 * 2 ^ (-24 : ℤ)))) * 2 ^ (125 : ℤ) :=
        mul_le_mul_of_nonneg_left hmm125 (by positivity)
      have h2 : (1 + (2 : ℝ) ^ (-24 : ℤ)) * d.eps.toReal ≤ (1 + 2 ^ (-24 : ℤ)) * 2 ^ (100 : ℤ) :=
        mul_le_mul_of_nonneg_left he2 (by positivity)
      have e : (1 + (54 * (2 : ℝ) ^ (-24 : ℤ) + 2 ^ (-22 : ℤ) * (1 + 54 * 2 ^ (-24 : ℤ)))) * 2 ^ (125 : ℤ) +
          ((1 + 2 ^ (-22 : ℤ)) * 2 ^ (-127 : ℤ) + 2 ^ (-148 : ℤ)) + (1 + 2 ^ (-24 : ℤ)) * 2 ^ (100 : ℤ) +
          2 ^ (-150 : ℤ) ≤ 2 ^ (127 : ℤ) - 2 ^ (104 : ℤ) := by norm_num
      linarith)
    hv
  -- the factor (`Norm.rstd_sqrt_div`)
  obtain ⟨hrf, hrerr⟩ := Norm.rstd_sqrt_div hsqrt hdiv
    (le_trans (by norm_num) (by linarith : (2 : ℝ) ^ (-100 : ℤ) ≤ mm + d.eps.toReal))
    (by positivity) (by norm_num) hvf hverr hs1 hone'.1 hone'.2 hr
  have hRdef : rstdRef d (xv d init) p = 1 / Real.sqrt (mm + d.eps.toReal) := by
    rw [rstdRef, ← hAdef, hmm]
  have hR0 : 0 < 1 / Real.sqrt (mm + d.eps.toReal) := by
    have : 0 < mm + d.eps.toReal := by linarith
    positivity
  have hrerr' : |(r.get ()).toReal - 1 / Real.sqrt (mm + d.eps.toReal)| ≤
      (2 : ℝ) ^ (-18 : ℤ) * (1 / Real.sqrt (mm + d.eps.toReal)) :=
    hrerr.trans (mul_le_mul_of_nonneg_right (by norm_num) hR0.le)
  intro j hj
  -- one element (`Norm.elem_err` with the weight `1.0 + w`, then the rounding to `bfloat16`)
  have hjB : j < d.BN := lt_of_lt_of_le hj hNBN
  let l : Idx [d.BN] := (⟨j, hjB⟩, ())
  have hb : x16.get l = a j := hxa l hj
  obtain ⟨hxff, hxfv⟩ := (hxf l).widen_bf16_f32 (by rw [hb]; exact hfa j hj)
  rw [hb] at hxfv
  have hwfin := (hA.w_ok j hj).1
  have hwb : w16.get l = wv d init j := (rval_of_read (hw16 l hj)).symm
  obtain ⟨hwff, hwfv⟩ := (hwf l).widen_bf16_f32 (by rw [hwb]; exact hwfin)
  rw [hwb] at hwfv
  have hW64 : |(wv d init j).toReal| ≤ (2 : ℝ) ^ (64 : ℤ) := by
    have h := (hA.w_ok j hj).2.2
    rw [show ((2 ^ 64 : ℕ) : ℝ) = (2 : ℝ) ^ (64 : ℤ) by norm_num] at h
    exact h
  set W : ℝ := 1 + (wv d init j).toReal with hW
  have hW65 : |W| ≤ 2 ^ (65 : ℤ) := by
    have := abs_add_le (1 : ℝ) (wv d init j).toReal
    rw [abs_one] at this
    have e : (1 : ℝ) + 2 ^ (64 : ℤ) ≤ 2 ^ (65 : ℤ) := by norm_num
    rw [hW]; linarith
  obtain ⟨hcwf, hcwerr⟩ := (hcw l).add_err_f32 hone'.1 hwff
    (by rw [hone'.2, hwfv]; exact hW65.trans (by norm_num))
  rw [hone'.2, hwfv, ← hW] at hcwerr
  have hXR : |(a j).toReal| * (1 / Real.sqrt (mm + d.eps.toReal)) ≤ (2 : ℝ) ^ (9 : ℤ) := by
    rw [hmm]
    exact xr_le (by omega) (by omega) (hsq j hj) heps0
  obtain ⟨hz2f, hz2err⟩ := Norm.elem_err (W := W) hxff hxfv hrf hR0 (by norm_num) (by norm_num)
    hrerr' hcwf (by positivity) hcwerr hXR (by norm_num)
    (by
      have := mul_le_mul_of_nonneg_left hW65 (by positivity : (0 : ℝ) ≤ 1 + 2 ^ (-24 : ℤ))
      have h1 : (1 + (2 : ℝ) ^ (-24 : ℤ)) * |W| + 2 ^ (-150 : ℤ) ≤ (1 + 2 ^ (-24 : ℤ)) * 2 ^ (65 : ℤ) + 2 ^ (-150 : ℤ) := by
        linarith
      refine (mul_le_mul_of_nonneg_left h1 (by positivity)).trans ?_
      norm_num)
    (hz1 l) (hz2 l)
  set Y := (a j).toReal * (1 / Real.sqrt (mm + d.eps.toReal)) * W with hY
  have hYa : |Y| ≤ 2 ^ (9 : ℤ) * 2 ^ (65 : ℤ) := by
    rw [hY, abs_mul, abs_mul, abs_of_pos hR0]
    exact mul_le_mul hXR hW65 (abs_nonneg _) (by positivity)
  rw [add_assoc] at hz2err
  set κ : ℝ := (1 + 2 ^ (-24 : ℤ)) * ((2 ^ (-18 : ℤ) + 2 ^ (-24 : ℤ) * (1 + 2 ^ (-18 : ℤ))) *
    (1 + 2 ^ (-24 : ℤ)) + 2 ^ (-24 : ℤ)) + 2 ^ (-24 : ℤ) with hκ
  set β : ℝ := (1 + 2 ^ (-24 : ℤ)) * 2 ^ (-150 : ℤ) * (1 + 2 ^ (-24 : ℤ)) * |W| +
    ((1 + 2 ^ (-24 : ℤ)) * ((1 + (2 ^ (-18 : ℤ) + 2 ^ (-24 : ℤ) * (1 + 2 ^ (-18 : ℤ)))) * 2 ^ (-150 : ℤ) *
      2 ^ (9 : ℤ) + 2 ^ (-150 : ℤ) * 2 ^ (-150 : ℤ)) + 2 ^ (-150 : ℤ)) with hβ
  have hκ1 : κ ≤ 1 / 1000 := by rw [hκ]; norm_num
  have hβ1 : β ≤ 1 := by
    rw [hβ]
    have := mul_le_mul_of_nonneg_left hW65 (by positivity :
      (0 : ℝ) ≤ (1 + 2 ^ (-24 : ℤ)) * 2 ^ (-150 : ℤ) * (1 + 2 ^ (-24 : ℤ)))
    have e : (1 + (2 : ℝ) ^ (-24 : ℤ)) * 2 ^ (-150 : ℤ) * (1 + 2 ^ (-24 : ℤ)) * 2 ^ (65 : ℤ) +
      ((1 + 2 ^ (-24 : ℤ)) * ((1 + (2 ^ (-18 : ℤ) + 2 ^ (-24 : ℤ) * (1 + 2 ^ (-18 : ℤ)))) * 2 ^ (-150 : ℤ) *
      2 ^ (9 : ℤ) + 2 ^ (-150 : ℤ) * 2 ^ (-150 : ℤ)) + 2 ^ (-150 : ℤ)) ≤ 1 := by norm_num
    linarith
  clear_value κ β
  have hz2a : |(z2.get l).toReal| ≤ (2 : ℝ) ^ (127 : ℤ) := by
    have h := abs_sub_abs_le_abs_sub (z2.get l).toReal Y
    have h1 : κ * |Y| ≤ 1 / 1000 * (2 ^ (9 : ℤ) * 2 ^ (65 : ℤ)) :=
      mul_le_mul hκ1 hYa (abs_nonneg _) (by norm_num)
    have e : (2 : ℝ) ^ (9 : ℤ) * 2 ^ (65 : ℤ) + 1 / 1000 * (2 ^ (9 : ℤ) * 2 ^ (65 : ℤ)) + 1 ≤ 2 ^ (127 : ℤ) := by
      norm_num
    generalize (2 : ℝ) ^ (9 : ℤ) * 2 ^ (65 : ℤ) = K at *
    linarith
  obtain ⟨hyf, hyerr⟩ := (hy16 l).cvt_approx_f32_bf16 hz2f hz2err hz2a
  refine ⟨y16.get l, hyread l hj, hyf, ?_⟩
  have hyref : yRef d (xv d init) (wv d init) p j = Y := by rw [yRef, hRdef]
  rw [ytol, hyref, ← hW]
  refine hyerr.trans ?_
  have h1 : ((2 : ℝ) ^ (-8 : ℤ) + (1 + 2 ^ (-8 : ℤ)) * κ) * |Y| ≤ (2 ^ (-8 : ℤ) + 2 ^ (-17 : ℤ)) * |Y| :=
    mul_le_mul_of_nonneg_right (by rw [hκ]; norm_num) (abs_nonneg _)
  have h2 : (1 + (2 : ℝ) ^ (-8 : ℤ)) * β + 2 ^ (-134 : ℤ) ≤ 2 ^ (-148 : ℤ) * |W| + 2 ^ (-133 : ℤ) := by
    rw [hβ]
    have h3 : (1 + (2 : ℝ) ^ (-8 : ℤ)) * ((1 + 2 ^ (-24 : ℤ)) * 2 ^ (-150 : ℤ) * (1 + 2 ^ (-24 : ℤ))) ≤
        2 ^ (-148 : ℤ) := by norm_num
    have h4 := mul_le_mul_of_nonneg_right h3 (abs_nonneg W)
    have e : (1 + (2 : ℝ) ^ (-8 : ℤ)) * ((1 + 2 ^ (-24 : ℤ)) * ((1 + (2 ^ (-18 : ℤ) + 2 ^ (-24 : ℤ) *
        (1 + 2 ^ (-18 : ℤ)))) * 2 ^ (-150 : ℤ) * 2 ^ (9 : ℤ) + 2 ^ (-150 : ℤ) * 2 ^ (-150 : ℤ)) +
        2 ^ (-150 : ℤ)) + 2 ^ (-134 : ℤ) ≤ 2 ^ (-133 : ℤ) := by norm_num
    nlinarith
  linarith

end Claims.GemmaRmsNorm
