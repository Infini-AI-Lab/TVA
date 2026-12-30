import Proof.Defs
import Proof.Sum
import Proof.Rstd
import Proof.Elem
import Proof.Const

/-!
# `fused_embed_norm_bf16`: one program's rows satisfy `RowDone`

`qn`: from the facts the walk gives (`Proof.Walk`), rows `p` of `out` and `normed` hold, in the
final memory, what `RowDone` asks for: the gathered row bit for bit, and, where `rowOk` holds, the
normalised row within its tolerance, through the row sum (`row_sum_err`), the factor (`hconst`,
`quot_err`, `div32`, `host32`, `addc32`, `v_err`, `rstd_err`) and each element (`elem_err`).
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
  -- the per-lane squares
  have hleaf : ∀ j, j < d.BLOCK →
      ((fun i => if h : i < d.BLOCK then xx.get1 ⟨i, h⟩ else default) j).isFinite = true ∧
      |((fun i => if h : i < d.BLOCK then xx.get1 ⟨i, h⟩ else default) j).toReal -
        (if j < d.H then (a j).toReal ^ 2 else 0)| ≤
        (2 : ℝ) ^ (-24 : ℤ) * (if j < d.H then (a j).toReal ^ 2 else 0) + (2 : ℝ) ^ (-150 : ℤ) := by
    intro j hj
    simp only [hj, dite_true]
    let l : Idx [d.BLOCK] := (⟨j, hj⟩, ())
    show (xx.get l).isFinite = true ∧ |(xx.get l).toReal - _| ≤ _
    by_cases hjN : j < d.H
    · simp only [if_pos hjN]
      have hb : x16.get l = a j := hxa l hjN
      obtain ⟨hf1, hv1⟩ := widen16 (hxf l) (by rw [hb]; exact hfa j hjN)
      rw [hb] at hv1
      have hroom : |(xf.get l).toReal * (xf.get l).toReal| ≤ (2 : ℝ) ^ (127 : ℤ) := by
        rw [hv1, ← pow_two, abs_of_nonneg (sq_nonneg _)]
        exact (hsq j hjN).trans (hAle.trans (by norm_num))
      obtain ⟨h1, h2⟩ := mul32 (hxx l) hf1 hf1 hroom
      rw [hv1, ← pow_two, abs_of_nonneg (sq_nonneg ((a j).toReal))] at h2
      exact ⟨h1, h2⟩
    · simp only [if_neg hjN]
      have hb : x16.get l = FloatV.ofPat 0 := by rw [hz l hjN, FloatV.litBF16_ofPat_zero]
      obtain ⟨hf1, hv1⟩ := widen16 (hxf l) (by rw [hb]; exact zero16.1)
      rw [hb, zero16.2] at hv1
      have hroom : |(xf.get l).toReal * (xf.get l).toReal| ≤ (2 : ℝ) ^ (127 : ℤ) := by
        rw [hv1]; norm_num
      obtain ⟨h1, h2⟩ := mul32 (hxx l) hf1 hf1 hroom
      rw [hv1] at h2
      refine ⟨h1, ?_⟩
      simpa using h2
  -- the tree sum
  obtain ⟨tr, hcov, hdep, hev⟩ := htree
  have hdep17 : tr.depth ≤ 17 := by
    refine hdep.trans ?_
    unfold tl.sumBound
    exact max_le ((hdepth d.BLOCK).trans (clog_block hd)) (clog_block hd)
  have hAsum' : ∑ j ∈ Finset.range d.BLOCK, (if j < d.H then (a j).toReal ^ 2 else 0) ≤
      (2 : ℝ) ^ (126 : ℤ) := by rw [← hAsum]; exact hAle.trans (by norm_num)
  obtain ⟨hsf, hserr⟩ := row_sum_err hBL (fun j => by positivity) hleaf hAsum' hcov hdep17 hev
  rw [← hAsum] at hserr
  -- the divisor `H` and the quotient
  obtain ⟨hHf, hHv⟩ := hconst hH1 hH17
  have hquot := quot_err hH1 hserr
  set mm : ℝ := A / d.H with hmm
  have hHr : (1 : ℝ) ≤ d.H := by exact_mod_cast hH1
  have hmm0 : 0 ≤ mm := div_nonneg hA0 (by positivity)
  have hmm125 : mm ≤ (2 : ℝ) ^ (125 : ℤ) := by
    rw [hmm, div_le_iff₀ (by positivity)]
    have : (2 : ℝ) ^ (125 : ℤ) * 1 ≤ (2 : ℝ) ^ (125 : ℤ) * d.H :=
      mul_le_mul_of_nonneg_left hHr (by positivity)
    linarith
  have hsq_abs : |s.toReal / (d.H : ℝ)| ≤ (1 + 54 * (2 : ℝ) ^ (-24 : ℤ)) * mm +
      (2 : ℝ) ^ (-129 : ℤ) := by
    have h := abs_sub_abs_le_abs_sub (s.toReal / (d.H : ℝ)) mm
    rw [abs_of_nonneg hmm0] at h
    linarith
  have hq126 : |s.toReal / (FloatV.litF32 (FloatV.ofRat (d.H : ℚ))).toReal| ≤
      (2 : ℝ) ^ (126 : ℤ) := by
    rw [hHv]
    refine hsq_abs.trans ?_
    have h1 : (1 + 54 * (2 : ℝ) ^ (-24 : ℤ)) * mm ≤
        (1 + 54 * (2 : ℝ) ^ (-24 : ℤ)) * (2 : ℝ) ^ (125 : ℤ) :=
      mul_le_mul_of_nonneg_left hmm125 (by positivity)
    have h2 : (1 + 54 * (2 : ℝ) ^ (-24 : ℤ)) * (2 : ℝ) ^ (125 : ℤ) + (2 : ℝ) ^ (-129 : ℤ) ≤
        (2 : ℝ) ^ (126 : ℤ) := by norm_num
    linarith
  have hH0 : (FloatV.litF32 (FloatV.ofRat (d.H : ℚ))).toReal ≠ 0 := by
    rw [hHv]; positivity
  obtain ⟨hqf, hqerr⟩ := div32 hdiv hq hsf hHf hH0 hq126
  rw [hHv] at hqerr
  have hqm : |(q.get ()).toReal - mm| ≤ 59 * (2 : ℝ) ^ (-24 : ℤ) * mm + (2 : ℝ) ^ (-128 : ℤ) := by
    have htri : |(q.get ()).toReal - mm| ≤
        |(q.get ()).toReal - s.toReal / (d.H : ℝ)| + |s.toReal / (d.H : ℝ) - mm| :=
      abs_sub_le _ _ _
    have h4 : (2 : ℝ) ^ (-22 : ℤ) * |s.toReal / (d.H : ℝ)| ≤
        (2 : ℝ) ^ (-22 : ℤ) * ((1 + 54 * (2 : ℝ) ^ (-24 : ℤ)) * mm + (2 : ℝ) ^ (-129 : ℤ)) :=
      mul_le_mul_of_nonneg_left hsq_abs (by positivity)
    have e1 : (2 : ℝ) ^ (-22 : ℤ) * ((1 + 54 * (2 : ℝ) ^ (-24 : ℤ)) * mm + (2 : ℝ) ^ (-129 : ℤ)) =
        ((2 : ℝ) ^ (-22 : ℤ) * (1 + 54 * (2 : ℝ) ^ (-24 : ℤ))) * mm +
          (2 : ℝ) ^ (-22 : ℤ) * (2 : ℝ) ^ (-129 : ℤ) := by ring
    have c1 : (2 : ℝ) ^ (-22 : ℤ) * (1 + 54 * (2 : ℝ) ^ (-24 : ℤ)) + 54 * (2 : ℝ) ^ (-24 : ℤ) ≤
        59 * (2 : ℝ) ^ (-24 : ℤ) := by norm_num
    have c2 : (2 : ℝ) ^ (-22 : ℤ) * (2 : ℝ) ^ (-129 : ℤ) + (2 : ℝ) ^ (-148 : ℤ) +
        (2 : ℝ) ^ (-129 : ℤ) ≤ (2 : ℝ) ^ (-128 : ℤ) := by norm_num
    have c3 := mul_le_mul_of_nonneg_right c1 hmm0
    have e2 : 54 * (2 : ℝ) ^ (-24 : ℤ) * (A / d.H) = 54 * (2 : ℝ) ^ (-24 : ℤ) * mm := by rw [hmm]
    rw [e2] at hquot
    have e3 : ((2 : ℝ) ^ (-22 : ℤ) * (1 + 54 * (2 : ℝ) ^ (-24 : ℤ)) + 54 * (2 : ℝ) ^ (-24 : ℤ)) * mm =
        ((2 : ℝ) ^ (-22 : ℤ) * (1 + 54 * (2 : ℝ) ^ (-24 : ℤ))) * mm + 54 * (2 : ℝ) ^ (-24 : ℤ) * mm := by
      ring
    rw [e1] at h4
    generalize (2 : ℝ) ^ (-22 : ℤ) * (1 + 54 * (2 : ℝ) ^ (-24 : ℤ)) = k1 at *
    generalize (2 : ℝ) ^ (-22 : ℤ) * (2 : ℝ) ^ (-129 : ℤ) = k2 at *
    generalize (2 : ℝ) ^ (-24 : ℤ) = k3 at *
    generalize (2 : ℝ) ^ (-22 : ℤ) = k4 at *
    generalize (2 : ℝ) ^ (-148 : ℤ) = k5 at *
    generalize (2 : ℝ) ^ (-129 : ℤ) = k6 at *
    generalize (2 : ℝ) ^ (-128 : ℤ) = k7 at *
    linarith
  -- `eps` in `float32`, and the sum
  have he1 : (2 : ℝ) ^ (-100 : ℤ) ≤ d.eps.toReal := hd.eps_range.1.2
  have he2 : d.eps.toReal ≤ (2 : ℝ) ^ (100 : ℤ) := by
    have h := hd.eps_range.2.2
    rw [show ((2 ^ 100 : ℕ) : ℝ) = (2 : ℝ) ^ (100 : ℤ) by norm_num] at h
    exact h
  have heps0 : 0 < d.eps.toReal := lt_of_lt_of_le (by positivity) he1
  obtain ⟨hef, heerr⟩ := host32 hd.eps_range.1.1 (by rw [abs_of_pos heps0]; exact he2.trans (by norm_num))
  rw [abs_of_pos heps0] at heerr
  have hqa : |(q.get ()).toReal| ≤ (2 : ℝ) ^ (125 : ℤ) + (2 : ℝ) ^ (108 : ℤ) := by
    have h := abs_sub_abs_le_abs_sub (q.get ()).toReal mm
    rw [abs_of_nonneg hmm0] at h
    have h1 : 59 * (2 : ℝ) ^ (-24 : ℤ) * mm ≤ 59 * (2 : ℝ) ^ (-24 : ℤ) * (2 : ℝ) ^ (125 : ℤ) :=
      mul_le_mul_of_nonneg_left hmm125 (by positivity)
    have h2 : 59 * (2 : ℝ) ^ (-24 : ℤ) * (2 : ℝ) ^ (125 : ℤ) + (2 : ℝ) ^ (-128 : ℤ) ≤
        (2 : ℝ) ^ (108 : ℤ) := by norm_num
    linarith
  have hea : |(FloatV.hostF32 d.eps).toReal| ≤ (2 : ℝ) ^ (101 : ℤ) := by
    have h := abs_sub_abs_le_abs_sub (FloatV.hostF32 d.eps).toReal d.eps.toReal
    rw [abs_of_pos heps0] at h
    have h1 : (2 : ℝ) ^ (-24 : ℤ) * d.eps.toReal ≤ (2 : ℝ) ^ (-24 : ℤ) * (2 : ℝ) ^ (100 : ℤ) :=
      mul_le_mul_of_nonneg_left he2 (by positivity)
    have h2 : (2 : ℝ) ^ (100 : ℤ) + (2 : ℝ) ^ (-24 : ℤ) * (2 : ℝ) ^ (100 : ℤ) +
        (2 : ℝ) ^ (-150 : ℤ) ≤ (2 : ℝ) ^ (101 : ℤ) := by norm_num
    linarith
  have hroom : |q.item.toReal| + |(FloatV.hostF32 d.eps).toReal| ≤ (2 : ℝ) ^ (126 : ℤ) := by
    show |(q.get ()).toReal| + _ ≤ _
    have : (2 : ℝ) ^ (125 : ℤ) + (2 : ℝ) ^ (108 : ℤ) + (2 : ℝ) ^ (101 : ℤ) ≤ (2 : ℝ) ^ (126 : ℤ) := by
      norm_num
    linarith
  obtain ⟨hvf, hverr⟩ := addc32 hv hqf hef hroom
  have hvV := v_err hmm0 he1 hqm heerr hverr
  -- the factor
  obtain ⟨hrf, hrerr⟩ := rstd_err hrs hmm0 hmm125 he1 he2 hvf hvV hr
  have hRdef : rrmsRef d (idv d init) (tv d init) p = 1 / Real.sqrt (mm + d.eps.toReal) := by
    rw [rrmsRef, ← hAdef, hmm]
  have hR0 : 0 < 1 / Real.sqrt (mm + d.eps.toReal) := by
    have : 0 < mm + d.eps.toReal := by linarith
    positivity
  -- one element
  have hb : x16.get lj = a j := hxa lj hj
  obtain ⟨hxff, hxfv⟩ := widen16 (hxf lj) (by rw [hb]; exact hfa j hj)
  rw [hb] at hxfv
  have hwfin := (hok.1 j hj).2.1
  have hwb : w16.get lj = wv d init j := (rval_of_read (hw16 lj hj)).symm
  obtain ⟨hwff, hwfv⟩ := widen16 (hwf lj) (by rw [hwb]; exact hwfin)
  rw [hwb] at hwfv
  have hW64 : |(wv d init j).toReal| ≤ (2 : ℝ) ^ (64 : ℤ) := by
    have h := (hok.1 j hj).2.2
    rw [show ((2 ^ 64 : ℕ) : ℝ) = (2 : ℝ) ^ (64 : ℤ) by norm_num] at h
    exact h
  have hXR : |(a j).toReal| * (1 / Real.sqrt (mm + d.eps.toReal)) ≤ (2 : ℝ) ^ (9 : ℤ) := by
    rw [hmm]
    exact xr_le (by omega) (by omega) (hsq j hj) heps0
  obtain ⟨hyf, hyerr⟩ := elem_err hxff hxfv hwff hwfv hrf hR0 hrerr hXR hW64 (hz1 lj) (hz2 lj) (hy16 lj)
  refine ⟨hyf, ?_⟩
  have hyref : yRef d (idv d init) (tv d init) (wv d init) p j =
      (a j).toReal * (1 / Real.sqrt (mm + d.eps.toReal)) * (wv d init j).toReal := by
    rw [yRef, hRdef, x, ht0]
  rw [ytol, hyref]
  exact hyerr

end Claims.FusedEmbedNorm
