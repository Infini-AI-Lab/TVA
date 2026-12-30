import Proof.Defs

/-!
# `fused_embed_norm_bf16`: one program's rows satisfy `RowDone`

`qn`: from the facts the walk gives (`Proof.Walk`), rows `p` of `out` and `normed` hold, in the
final memory, what `RowDone` asks for: the gathered row bit for bit, and, where `rowOk` holds, the
normalised row within its tolerance, through the row sum (`Norm.sq_err`, `Norm.sumsq_err`), the
factor (`FloatV.litF32_natCast`, `Norm.mean_err`, `Norm.add_eps_err`, `Norm.rstd_rsqrt`) and each
element (`Norm.elem_err`, `FloatV.NaNEq.cvt_approx_f32_bf16`).
-/

set_option maxHeartbeats 4000000

namespace Claims.FusedEmbedNorm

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
theorem qn {d : Inst} (hd : d.ok) {init : Mem} {p : Nat}
    (m : Mem) (P : Platform) (hdiv : Device.DivFull P) (hrs : Device.RsqrtF32 P)
    (hdepth : Device.SumDepth P) {fusion : Bool} (t0 : I32) (ht0 : idv d init p = t0)
    (x16 : Tensor [d.BLOCK] BF16) (w16 : Tensor [d.BLOCK] BF16)
    (xf xx : Tensor [d.BLOCK] F32) (s : F32) (q v r : Tensor [] F32) (wf : Tensor [d.BLOCK] F32)
    (z1 z2 : Tensor [d.BLOCK] F32) (y16 : Tensor [d.BLOCK] BF16)
    (hx16 : ∀ l : Idx [d.BLOCK], l.1.val < d.H →
      init.read .bf16 (d.table.ptr (tableIdx d (Int.toNat t0.toInt) l.1.val : Int)).addr =
        some (x16.get l))
    (hz : ∀ l : Idx [d.BLOCK], ¬ l.1.val < d.H → x16.get l = FloatV.litBF16 (FloatV.ofPat 0))
    (horead : ∀ l : Idx [d.BLOCK], l.1.val < d.H →
      m.read .bf16 (d.out.ptr (outIdx d p l.1.val : Int)).addr = some (x16.get l))
    (hw16 : ∀ l : Idx [d.BLOCK], l.1.val < d.H →
      init.read .bf16 (d.w.ptr (l.1.val : Int)).addr = some (w16.get l))
    (hxf : ∀ l : Idx [d.BLOCK], FloatV.NaNEq (FloatV.cvtWith .rn (x16.get l)) (xf.get l))
    (hxx : ∀ l : Idx [d.BLOCK], FloatV.NaNEq (FloatV.mul (xf.get l) (xf.get l)) (xx.get l))
    (htree : ∃ t : Tree, t.Covers d.BLOCK ∧ t.depth ≤ tl.sumBound P d.BLOCK ∧
      t.Eval (AddRel fusion) (fun i => if h : i < d.BLOCK then xx.get1 ⟨i, h⟩ else default) s)
    (hq : P.div .binary32 s (FloatV.litF32 (FloatV.ofRat (d.H : ℚ))) (q.get ()))
    (hv : AddRel fusion q.item (FloatV.hostF32 d.eps) (v.get ()))
    (hr : P.math .rsqrt .binary32 (v.get ()) (r.get ()))
    (hwf : ∀ l : Idx [d.BLOCK], FloatV.NaNEq (FloatV.cvtWith .rn (w16.get l)) (wf.get l))
    (hz1 : ∀ l : Idx [d.BLOCK], FloatV.NaNEq (FloatV.mul (xf.get l) r.item) (z1.get l))
    (hz2 : ∀ l : Idx [d.BLOCK], FloatV.NaNEq (FloatV.mul (z1.get l) (wf.get l)) (z2.get l))
    (hy16 : ∀ l : Idx [d.BLOCK], FloatV.NaNEq (FloatV.cvtWith .rn (z2.get l)) (y16.get l))
    (hnread : ∀ l : Idx [d.BLOCK], l.1.val < d.H →
      m.read .bf16 (d.normed.ptr (normedIdx d p l.1.val : Int)).addr = some (y16.get l)) :
    RowDone d init m p := by
  have hH1 : 1 ≤ d.H := hd.h_range.1
  have hH17 : d.H ≤ 131072 := by have := hd.h_range.2; norm_num at this; omega
  have hHB : d.H ≤ d.BLOCK := hd.block_range.1
  have hBL := block_le hd
  -- the row's inputs
  let a : Nat → BF16 := fun j => tv d init (Int.toNat t0.toInt) j
  have hxa : ∀ l : Idx [d.BLOCK], l.1.val < d.H → x16.get l = a l.1.val := by
    intro l hl
    exact (rval_of_read (hx16 l hl)).symm
  refine ⟨fun j hj => ?_, fun j hj => ?_⟩
  · -- the gathered row
    let l : Idx [d.BLOCK] := (⟨j, lt_of_lt_of_le hj hHB⟩, ())
    rw [ht0]
    exact (horead l hj).trans (by rw [hxa l hj])
  let lj : Idx [d.BLOCK] := (⟨j, lt_of_lt_of_le hj hHB⟩, ())
  refine ⟨y16.get lj, hnread lj hj, fun hok => ?_⟩
  -- the normalised row, where `rowOk` holds
  simp only [rowOk, ht0] at hok
  have hfa : ∀ j, j < d.H → (a j).isFinite = true := fun j hj => (hok.1 j hj).1.1
  set A : ℝ := rowSum d (idv d init) (tv d init) p with hAdef
  have hAsum : A = ∑ j ∈ Finset.range d.BLOCK, (if j < d.H then (a j).toReal ^ 2 else 0) := by
    rw [hAdef, rowSum]
    have h1 : ∑ j ∈ Finset.range d.H, (x d (idv d init) (tv d init) p j) ^ (2 : ℤ) =
        ∑ j ∈ Finset.range d.H, (if j < d.H then (a j).toReal ^ 2 else 0) := by
      refine Finset.sum_congr rfl fun j hj => ?_
      rw [if_pos (Finset.mem_range.mp hj), zpow_two, pow_two, x, ht0]
    rw [h1]
    refine Finset.sum_subset (Finset.range_subset_range.mpr hHB) ?_
    intro j _ hj
    rw [if_neg (fun h => hj (Finset.mem_range.mpr h))]
  have hAle : A ≤ (2 : ℝ) ^ (125 : ℤ) := by
    have h := hok.2.2
    rw [show ((2 ^ 125 : ℕ) : ℝ) = (2 : ℝ) ^ (125 : ℤ) by norm_num] at h
    exact h
  have hA0 : 0 ≤ A := by rw [hAsum]; exact Finset.sum_nonneg fun j _ => by positivity
  have hsq : ∀ j, j < d.H → (a j).toReal ^ 2 ≤ A := by
    intro j hj
    rw [hAsum]
    have := Finset.single_le_sum (f := fun k => if k < d.H then (a k).toReal ^ 2 else 0)
      (fun k _ => by positivity) (Finset.mem_range.mpr (lt_of_lt_of_le hj hHB))
    simpa [hj] using this
  -- the per-lane squares (`Norm.sq_err`)
  let aa : Nat → ℝ := fun j => if j < d.H then (a j).toReal ^ 2 else 0
  have hleaf : ∀ j, j < d.BLOCK →
      ((fun i => if h : i < d.BLOCK then xx.get1 ⟨i, h⟩ else default) j).isFinite = true ∧
      |((fun i => if h : i < d.BLOCK then xx.get1 ⟨i, h⟩ else default) j).toReal - aa j| ≤
        (2 : ℝ) ^ (-24 : ℤ) * aa j + (2 : ℝ) ^ (-150 : ℤ) := by
    intro j hj
    simp only [hj, dite_true]
    let l : Idx [d.BLOCK] := (⟨j, hj⟩, ())
    show (xx.get l).isFinite = true ∧ |(xx.get l).toReal - _| ≤ _
    have hval : (xf.get l).isFinite = true ∧ (xf.get l).toReal ^ 2 = aa j := by
      by_cases hjN : j < d.H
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
        exact this.trans (hAle.trans (by norm_num))
      exact abs_le_of_sq_le_sq' h1 (by positivity) |>.elim (fun h1 h2 => abs_le.mpr ⟨h1, h2⟩)
    obtain ⟨h1, h2⟩ := Norm.sq_err (hxx l) hval.1 h63
    rw [hval.2] at h2
    exact ⟨h1, h2⟩
  -- the tree sum (`Norm.sumsq_err`, depth `≤ 17`)
  obtain ⟨tr, hcov, hdep, hev⟩ := htree
  have hdep17 : tr.depth ≤ 17 := hdep.trans (Device.SumDepth.sumBound_le hdepth (by omega))
  have hAsum' : ∑ j ∈ Finset.range d.BLOCK, aa j = A := hAsum.symm
  have hBNr : (d.BLOCK : ℝ) ≤ 131072 := by exact_mod_cast hBL
  obtain ⟨hsf, hserr⟩ := Norm.sumsq_err (c := 52 * 2 ^ (-24 : ℤ))
    (fun j _ => by simp only [aa]; split_ifs <;> positivity) hleaf hcov hdep17 hev (by norm_num)
    (by
      rw [hAsum']; push_cast
      have := mul_le_mul_of_nonneg_left hBNr (by positivity : (0 : ℝ) ≤ 5 * 2 ^ (-150 : ℤ))
      have h1 : (1 + 2 ^ (-24 : ℤ)) * A + 5 * d.BLOCK * 2 ^ (-150 : ℤ) ≤
          (1 + 2 ^ (-24 : ℤ)) * 2 ^ (125 : ℤ) + 5 * 131072 * 2 ^ (-150 : ℤ) := by
        have := mul_le_mul_of_nonneg_left hAle (by positivity : (0 : ℝ) ≤ 1 + 2 ^ (-24 : ℤ)); nlinarith
      refine (mul_le_mul_of_nonneg_left h1 (by positivity)).trans ?_
      norm_num)
  rw [hAsum'] at hserr
  have hs' : |s.toReal - A| ≤ 54 * 2 ^ (-24 : ℤ) * A + 2 ^ (-127 : ℤ) := by
    refine hserr.trans ?_
    push_cast
    have h1 : ((2 : ℝ) ^ (-24 : ℤ) + 52 * 2 ^ (-24 : ℤ) * (1 + 2 ^ (-24 : ℤ))) * A ≤ 54 * 2 ^ (-24 : ℤ) * A :=
      mul_le_mul_of_nonneg_right (by norm_num) hA0
    have h2 : 5 * (d.BLOCK : ℝ) * (1 + 52 * 2 ^ (-24 : ℤ)) * 2 ^ (-150 : ℤ) ≤ 2 ^ (-127 : ℤ) := by
      have := mul_le_mul_of_nonneg_right hBNr (by positivity : (0 : ℝ) ≤ 5 * (1 + 52 * 2 ^ (-24 : ℤ)) * 2 ^ (-150 : ℤ))
      have e : (131072 : ℝ) * (5 * (1 + 52 * 2 ^ (-24 : ℤ)) * 2 ^ (-150 : ℤ)) ≤ 2 ^ (-127 : ℤ) := by norm_num
      nlinarith
    linarith
  -- the mean (`Norm.mean_err`, the divisor `HIDDEN_SIZE` an exact `float32` constant)
  obtain ⟨hHf, hHv⟩ := FloatV.litF32_natCast (n := d.H) (by omega)
  have hHr : (1 : ℝ) ≤ d.H := by exact_mod_cast hH1
  obtain ⟨hqf, hqerr⟩ := Norm.mean_err (N := (d.H : ℝ)) hdiv hA0 hHr (by positivity) hsf hs'
    (by
      have := mul_le_mul_of_nonneg_left hHr (by positivity : (0 : ℝ) ≤ 2 ^ (126 : ℤ))
      have h1 : (1 + 54 * (2 : ℝ) ^ (-24 : ℤ)) * A ≤ (1 + 54 * 2 ^ (-24 : ℤ)) * 2 ^ (125 : ℤ) :=
        mul_le_mul_of_nonneg_left hAle (by positivity)
      have e : (1 + 54 * (2 : ℝ) ^ (-24 : ℤ)) * 2 ^ (125 : ℤ) + 2 ^ (-127 : ℤ) ≤ 2 ^ (126 : ℤ) * 1 := by
        norm_num
      linarith)
    hHf hHv hq
  -- `+ eps` (`Norm.add_eps_err`, `eps` the host's `float32`)
  set mm : ℝ := A / d.H with hmm
  have hmm0 : 0 ≤ mm := div_nonneg hA0 (by positivity)
  have hmm125 : mm ≤ (2 : ℝ) ^ (125 : ℤ) := by
    rw [hmm, div_le_iff₀ (by positivity)]
    have : (2 : ℝ) ^ (125 : ℤ) * 1 ≤ (2 : ℝ) ^ (125 : ℤ) * d.H :=
      mul_le_mul_of_nonneg_left hHr (by positivity)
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
  -- the factor (`Norm.rstd_rsqrt`)
  obtain ⟨hrf, hrerr⟩ := Norm.rstd_rsqrt hrs
    (le_trans (by norm_num) (by linarith : (2 : ℝ) ^ (-100 : ℤ) ≤ mm + d.eps.toReal))
    (by positivity) (by norm_num) hvf hverr hr
  have hRdef : rrmsRef d (idv d init) (tv d init) p = 1 / Real.sqrt (mm + d.eps.toReal) := by
    rw [rrmsRef, ← hAdef, hmm]
  have hR0 : 0 < 1 / Real.sqrt (mm + d.eps.toReal) := by
    have : 0 < mm + d.eps.toReal := by linarith
    positivity
  have hrerr' : |(r.get ()).toReal - 1 / Real.sqrt (mm + d.eps.toReal)| ≤
      (2 : ℝ) ^ (-18 : ℤ) * (1 / Real.sqrt (mm + d.eps.toReal)) :=
    hrerr.trans (mul_le_mul_of_nonneg_right (by norm_num) hR0.le)
  -- one element (`Norm.elem_err`, then the rounding to `bfloat16`)
  have hb : x16.get lj = a j := hxa lj hj
  obtain ⟨hxff, hxfv⟩ := (hxf lj).widen_bf16_f32 (by rw [hb]; exact hfa j hj)
  rw [hb] at hxfv
  have hwfin := (hok.1 j hj).2.1
  have hwb : w16.get lj = wv d init j := (rval_of_read (hw16 lj hj)).symm
  obtain ⟨hwff, hwfv⟩ := (hwf lj).widen_bf16_f32 (by rw [hwb]; exact hwfin)
  rw [hwb] at hwfv
  have hW64 : |(wv d init j).toReal| ≤ (2 : ℝ) ^ (64 : ℤ) := by
    have h := (hok.1 j hj).2.2
    rw [show ((2 ^ 64 : ℕ) : ℝ) = (2 : ℝ) ^ (64 : ℤ) by norm_num] at h
    exact h
  have hXR : |(a j).toReal| * (1 / Real.sqrt (mm + d.eps.toReal)) ≤ (2 : ℝ) ^ (9 : ℤ) := by
    rw [hmm]
    exact xr_le (by omega) (by omega) (hsq j hj) heps0
  obtain ⟨hz2f, hz2err⟩ := Norm.elem_err (W := (wv d init j).toReal) (ω := 0) (θ := 0) hxff hxfv hrf
    hR0 (by norm_num) (by norm_num) hrerr' hwff (le_refl _) (by rw [hwfv]; simp) hXR (by norm_num)
    (by
      have := mul_le_mul_of_nonneg_left hW64 (by positivity :
        (0 : ℝ) ≤ (1 + 2 ^ (-18 : ℤ)) * (1 + 2 ^ (-24 : ℤ)) * 2 ^ (9 : ℤ) + 2 ^ (-150 : ℤ))
      have e : ((1 + (2 : ℝ) ^ (-18 : ℤ)) * (1 + 2 ^ (-24 : ℤ)) * 2 ^ (9 : ℤ) + 2 ^ (-150 : ℤ)) *
          2 ^ (64 : ℤ) ≤ 2 ^ (127 : ℤ) := by norm_num
      simp only [add_zero, one_mul] at this ⊢
      linarith)
    (hz1 lj) (hz2 lj)
  simp only [add_zero, mul_zero, zero_mul, zero_add, mul_one] at hz2err
  set Y := (a j).toReal * (1 / Real.sqrt (mm + d.eps.toReal)) * (wv d init j).toReal with hY
  have hYa : |Y| ≤ 2 ^ (9 : ℤ) * 2 ^ (64 : ℤ) := by
    rw [hY, abs_mul, abs_mul, abs_of_pos hR0]
    exact mul_le_mul hXR hW64 (abs_nonneg _) (by positivity)
  have hz2a : |(z2.get lj).toReal| ≤ (2 : ℝ) ^ (127 : ℤ) := by
    have h := abs_sub_abs_le_abs_sub (z2.get lj).toReal Y
    have h1 : ((1 + 2 ^ (-24 : ℤ)) * (2 ^ (-18 : ℤ) + 2 ^ (-24 : ℤ) * (1 + 2 ^ (-18 : ℤ))) +
        2 ^ (-24 : ℤ)) * |Y| ≤ ((1 + 2 ^ (-24 : ℤ)) * (2 ^ (-18 : ℤ) + 2 ^ (-24 : ℤ) * (1 + 2 ^ (-18 : ℤ))) +
        2 ^ (-24 : ℤ)) * (2 ^ (9 : ℤ) * 2 ^ (64 : ℤ)) := mul_le_mul_of_nonneg_left hYa (by positivity)
    have h2 : (1 + (2 : ℝ) ^ (-24 : ℤ)) * 2 ^ (-150 : ℤ) * |(wv d init j).toReal| ≤
        (1 + 2 ^ (-24 : ℤ)) * 2 ^ (-150 : ℤ) * 2 ^ (64 : ℤ) := mul_le_mul_of_nonneg_left hW64 (by positivity)
    have e : (2 : ℝ) ^ (9 : ℤ) * 2 ^ (64 : ℤ) + ((1 + 2 ^ (-24 : ℤ)) * (2 ^ (-18 : ℤ) + 2 ^ (-24 : ℤ) *
        (1 + 2 ^ (-18 : ℤ))) + 2 ^ (-24 : ℤ)) * (2 ^ (9 : ℤ) * 2 ^ (64 : ℤ)) +
        (1 + 2 ^ (-24 : ℤ)) * 2 ^ (-150 : ℤ) * 2 ^ (64 : ℤ) + 2 ^ (-150 : ℤ) ≤ 2 ^ (127 : ℤ) := by norm_num
    generalize ((1 + 2 ^ (-24 : ℤ)) * (2 ^ (-18 : ℤ) + 2 ^ (-24 : ℤ) * (1 + 2 ^ (-18 : ℤ))) +
        2 ^ (-24 : ℤ) : ℝ) = κ at *
    generalize ((1 + 2 ^ (-24 : ℤ)) * 2 ^ (-150 : ℤ) : ℝ) = lw at *
    generalize (2 : ℝ) ^ (-150 : ℤ) = η at *
    generalize (2 : ℝ) ^ (9 : ℤ) * 2 ^ (64 : ℤ) = K at *
    generalize (2 : ℝ) ^ (64 : ℤ) = K' at *
    linarith
  rw [add_assoc] at hz2err
  obtain ⟨hyf, hyerr⟩ := (hy16 lj).cvt_approx_f32_bf16 hz2f hz2err hz2a
  refine ⟨hyf, ?_⟩
  have hyref : yRef d (idv d init) (tv d init) (wv d init) p j = Y := by rw [yRef, hRdef, x, ht0]
  rw [ytol, hyref]
  refine hyerr.trans ?_
  have h1 : ((2 : ℝ) ^ (-8 : ℤ) + (1 + 2 ^ (-8 : ℤ)) * ((1 + 2 ^ (-24 : ℤ)) * (2 ^ (-18 : ℤ) +
      2 ^ (-24 : ℤ) * (1 + 2 ^ (-18 : ℤ))) + 2 ^ (-24 : ℤ))) * |Y| ≤ (2 ^ (-8 : ℤ) + 2 ^ (-17 : ℤ)) * |Y| :=
    mul_le_mul_of_nonneg_right (by norm_num) (abs_nonneg _)
  have h2 : (1 + (2 : ℝ) ^ (-8 : ℤ)) * ((1 + 2 ^ (-24 : ℤ)) * 2 ^ (-150 : ℤ) * |(wv d init j).toReal| +
      2 ^ (-150 : ℤ)) + 2 ^ (-134 : ℤ) ≤ 2 ^ (-148 : ℤ) * |(wv d init j).toReal| + 2 ^ (-133 : ℤ) := by
    have h3 : (1 + (2 : ℝ) ^ (-8 : ℤ)) * (1 + 2 ^ (-24 : ℤ)) * 2 ^ (-150 : ℤ) ≤ 2 ^ (-148 : ℤ) := by norm_num
    have h4 := mul_le_mul_of_nonneg_right h3 (abs_nonneg (wv d init j).toReal)
    have e : (1 + (2 : ℝ) ^ (-8 : ℤ)) * 2 ^ (-150 : ℤ) + 2 ^ (-134 : ℤ) ≤ 2 ^ (-133 : ℤ) := by norm_num
    nlinarith
  linarith

end Claims.FusedEmbedNorm
