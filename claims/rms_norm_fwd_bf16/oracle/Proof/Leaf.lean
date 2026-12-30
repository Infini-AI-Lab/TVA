import Proof.Defs
import Proof.Sum
import Proof.Rstd
import Proof.Elem

/-!
# `rms_norm_fwd_bf16`: one program's row satisfies `RowDone`

`qn`: from the facts the walk gives (`Proof.Walk`), the row `p` of program `p` has the `rstd` and
the `y` values `RowDone` asks for, in the final memory: the row sum (`row_sum_err`), the factor
(`quot_err`, `div32`, `host32`, `addc32`, `v_err`, `rstd_err`) and each element (`elem_err`).
-/

set_option maxHeartbeats 4000000

namespace Claims.RmsNormFwd

open TVA

/-- `|X|·R ≤ 2^8` for an element `X` of a row whose sum of squares is `A ≥ X²`, with
`R = 1/√(A/N + eps)`, `0 < N ≤ 2^16`, `eps > 0`. -/
theorem xr_le {X A eps : ℝ} {N : Nat} (hN0 : 0 < N) (hN : N ≤ 65536) (hXA : X ^ 2 ≤ A)
    (heps : 0 < eps) :
    |X| * (1 / Real.sqrt (A / N + eps)) ≤ (2 : ℝ) ^ (8 : ℤ) := by
  have hNr : (0 : ℝ) < N := by exact_mod_cast hN0
  have hA0 : 0 ≤ A := le_trans (sq_nonneg X) hXA
  have hV : 0 < A / N + eps := by positivity
  have hs : 0 < Real.sqrt (A / N + eps) := Real.sqrt_pos.mpr hV
  rw [mul_one_div, div_le_iff₀ hs]
  -- `X² ≤ 2^16·(A/N + eps)`, then take square roots
  have h1 : X ^ 2 ≤ ((2 : ℝ) ^ (8 : ℤ)) ^ 2 * (A / N + eps) := by
    have e : ((2 : ℝ) ^ (8 : ℤ)) ^ 2 = 65536 := by norm_num
    rw [e]
    have hNle : (N : ℝ) ≤ 65536 := by exact_mod_cast hN
    have h2 : A ≤ N * (A / N) := by rw [mul_div_cancel₀ A hNr.ne']
    have h3 : N * (A / N) ≤ 65536 * (A / N) :=
      mul_le_mul_of_nonneg_right hNle (div_nonneg hA0 hNr.le)
    nlinarith
  have h2 : Real.sqrt (X ^ 2) ≤ Real.sqrt (((2 : ℝ) ^ (8 : ℤ)) ^ 2 * (A / N + eps)) :=
    Real.sqrt_le_sqrt h1
  rw [Real.sqrt_sq_eq_abs, Real.sqrt_mul (by positivity), Real.sqrt_sq (by positivity)] at h2
  exact h2

/-- **One program**: from the values the walk computed and the facts the `Safe` rules gave, the
final memory satisfies `RowDone` at row `p`. -/
theorem qn {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {p : Nat} (hp : p < d.M)
    (m : Mem) (P : Platform) (hdiv : Device.DivFull P) (hrs : Device.RsqrtF32 P)
    (hdepth : Device.SumDepth P) {fusion : Bool}
    (w16 : Tensor [d.BN] BF16) (wf : Tensor [d.BN] F32) (x16 : Tensor [d.BN] BF16)
    (xf xx : Tensor [d.BN] F32) (s : F32) (nf q v r : Tensor [] F32)
    (z1 z2 : Tensor [d.BN] F32) (y16 : Tensor [d.BN] BF16)
    (hw16 : ∀ l : Idx [d.BN], l.1.val < d.N →
      init.read .bf16 (d.w.ptr (l.1.val : Int)).addr = some (w16.get l))
    (hwf : ∀ l : Idx [d.BN], FloatV.NaNEq (FloatV.cvtWith .rn (w16.get l)) (wf.get l))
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
    (hr : P.math .rsqrt .binary32 (v.get ()) (r.get ()))
    (hz1 : ∀ l : Idx [d.BN], FloatV.NaNEq (FloatV.mul (xf.get l) r.item) (z1.get l))
    (hz2 : ∀ l : Idx [d.BN], FloatV.NaNEq (FloatV.mul (z1.get l) (wf.get l)) (z2.get l))
    (hy16 : ∀ l : Idx [d.BN], FloatV.NaNEq (FloatV.cvtWith .rn (z2.get l)) (y16.get l))
    (hyread : ∀ l : Idx [d.BN], l.1.val < d.N →
      m.read .bf16 (d.y.ptr (yIdx d p l.1.val : Int)).addr = some (y16.get l))
    (hrread : m.read .f32 (d.rstd.ptr (rstdIdx d p)).addr = some r.item) :
    RowDone d init m p := by
  obtain ⟨-, -, hA⟩ := pre_values hpre
  have hN1 : 2048 < d.N := hd.n_range.1
  have hN2 : d.N ≤ 32768 := hd.n_range.2
  have hNBN : d.N ≤ d.BN := hd.bn_range.1
  have hBN := bn_le hd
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
  have hAle : A ≤ (2 : ℝ) ^ (126 : ℤ) := by
    have h := (hA.row_ok p hp).2
    rw [show ((2 ^ 126 : ℕ) : ℝ) = (2 : ℝ) ^ (126 : ℤ) by norm_num] at h
    exact h
  have hA0 : 0 ≤ A := Finset.sum_nonneg fun j _ => by positivity
  have hsq : ∀ j, j < d.N → (a j).toReal ^ 2 ≤ A := by
    intro j hj
    rw [hAsum]
    have := Finset.single_le_sum (f := fun k => if k < d.N then (a k).toReal ^ 2 else 0)
      (fun k _ => by positivity) (Finset.mem_range.mpr (lt_of_lt_of_le hj hNBN))
    simpa [hj] using this
  -- the per-lane squares
  have hleaf : ∀ j, j < d.BN →
      ((fun i => if h : i < d.BN then xx.get1 ⟨i, h⟩ else default) j).isFinite = true ∧
      |((fun i => if h : i < d.BN then xx.get1 ⟨i, h⟩ else default) j).toReal -
        (if j < d.N then (a j).toReal ^ 2 else 0)| ≤
        (2 : ℝ) ^ (-24 : ℤ) * (if j < d.N then (a j).toReal ^ 2 else 0) + (2 : ℝ) ^ (-150 : ℤ) := by
    intro j hj
    simp only [dite_eq_left_iff, hj, dite_true]
    let l : Idx [d.BN] := (⟨j, hj⟩, ())
    show (xx.get l).isFinite = true ∧ |(xx.get l).toReal - _| ≤ _
    by_cases hjN : j < d.N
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
  have hdep15 : tr.depth ≤ 15 := by
    refine hdep.trans ?_
    unfold tl.sumBound
    exact max_le ((hdepth d.BN).trans (clog_bn hd)) (clog_bn hd)
  have hAsum' : ∑ j ∈ Finset.range d.BN, (if j < d.N then (a j).toReal ^ 2 else 0) ≤
      (2 : ℝ) ^ (126 : ℤ) := by rw [← hAsum]; exact hAle
  obtain ⟨hsf, hserr⟩ := row_sum_err hBN (fun j => by positivity) hleaf hAsum' hcov hdep15 hev
  rw [← hAsum] at hserr
  -- the row length in `float32`
  obtain ⟨hnff, hnferr⟩ := itof32 (n := d.N) (by omega) hnf
  obtain ⟨hnfpos, hquot⟩ := quot_err (N := d.N) (by omega) hA0 hserr hnferr
  -- the division
  set mm : ℝ := A / d.N with hmm
  have hNr : (2048 : ℝ) ≤ d.N := by exact_mod_cast hN1.le
  have hmm0 : 0 ≤ mm := div_nonneg hA0 (by positivity)
  have hmm116 : mm ≤ (2 : ℝ) ^ (115 : ℤ) := by
    rw [hmm, div_le_iff₀ (by positivity)]
    have : (2 : ℝ) ^ (115 : ℤ) * 2048 ≤ (2 : ℝ) ^ (115 : ℤ) * d.N :=
      mul_le_mul_of_nonneg_left hNr (by positivity)
    have e : (2 : ℝ) ^ (115 : ℤ) * 2048 = (2 : ℝ) ^ (126 : ℤ) := by norm_num
    linarith
  have hsq_abs : |s.toReal / (nf.get ()).toReal| ≤ (1 + 50 * (2 : ℝ) ^ (-24 : ℤ)) * mm +
      (2 : ℝ) ^ (-141 : ℤ) := by
    have h := abs_sub_abs_le_abs_sub (s.toReal / (nf.get ()).toReal) mm
    rw [abs_of_nonneg hmm0] at h
    linarith
  have hq126 : |s.toReal / (nf.get ()).toReal| ≤ (2 : ℝ) ^ (126 : ℤ) := by
    refine hsq_abs.trans ?_
    have h1 : (1 + 50 * (2 : ℝ) ^ (-24 : ℤ)) * mm ≤ (1 + 50 * (2 : ℝ) ^ (-24 : ℤ)) * (2 : ℝ) ^ (115 : ℤ) :=
      mul_le_mul_of_nonneg_left hmm116 (by positivity)
    have h2 : (1 + 50 * (2 : ℝ) ^ (-24 : ℤ)) * (2 : ℝ) ^ (115 : ℤ) + (2 : ℝ) ^ (-141 : ℤ) ≤
        (2 : ℝ) ^ (126 : ℤ) := by norm_num
    linarith
  obtain ⟨hqf, hqerr⟩ := div32 hdiv hq hsf hnff hnfpos.ne' hq126
  have hqm : |(q.get ()).toReal - mm| ≤ 55 * (2 : ℝ) ^ (-24 : ℤ) * mm + (2 : ℝ) ^ (-140 : ℤ) := by
    have htri : |(q.get ()).toReal - mm| ≤
        |(q.get ()).toReal - s.toReal / (nf.get ()).toReal| + |s.toReal / (nf.get ()).toReal - mm| :=
      abs_sub_le _ _ _
    have h4 : (2 : ℝ) ^ (-22 : ℤ) * |s.toReal / (nf.get ()).toReal| ≤
        (2 : ℝ) ^ (-22 : ℤ) * ((1 + 50 * (2 : ℝ) ^ (-24 : ℤ)) * mm + (2 : ℝ) ^ (-141 : ℤ)) :=
      mul_le_mul_of_nonneg_left hsq_abs (by positivity)
    have e1 : (2 : ℝ) ^ (-22 : ℤ) * ((1 + 50 * (2 : ℝ) ^ (-24 : ℤ)) * mm + (2 : ℝ) ^ (-141 : ℤ)) =
        ((2 : ℝ) ^ (-22 : ℤ) * (1 + 50 * (2 : ℝ) ^ (-24 : ℤ))) * mm +
          (2 : ℝ) ^ (-22 : ℤ) * (2 : ℝ) ^ (-141 : ℤ) := by ring
    have c1 : (2 : ℝ) ^ (-22 : ℤ) * (1 + 50 * (2 : ℝ) ^ (-24 : ℤ)) + 50 * (2 : ℝ) ^ (-24 : ℤ) ≤
        55 * (2 : ℝ) ^ (-24 : ℤ) := by norm_num
    have c2 : (2 : ℝ) ^ (-22 : ℤ) * (2 : ℝ) ^ (-141 : ℤ) + (2 : ℝ) ^ (-148 : ℤ) +
        (2 : ℝ) ^ (-141 : ℤ) ≤ (2 : ℝ) ^ (-140 : ℤ) := by norm_num
    have c3 := mul_le_mul_of_nonneg_right c1 hmm0
    have e2 : 50 * (2 : ℝ) ^ (-24 : ℤ) * (A / d.N) = 50 * (2 : ℝ) ^ (-24 : ℤ) * mm := by rw [hmm]
    rw [e2] at hquot
    have e3 : ((2 : ℝ) ^ (-22 : ℤ) * (1 + 50 * (2 : ℝ) ^ (-24 : ℤ)) + 50 * (2 : ℝ) ^ (-24 : ℤ)) * mm =
        ((2 : ℝ) ^ (-22 : ℤ) * (1 + 50 * (2 : ℝ) ^ (-24 : ℤ))) * mm + 50 * (2 : ℝ) ^ (-24 : ℤ) * mm := by
      ring
    rw [e1] at h4
    generalize (2 : ℝ) ^ (-22 : ℤ) * (1 + 50 * (2 : ℝ) ^ (-24 : ℤ)) = k1 at *
    generalize (2 : ℝ) ^ (-22 : ℤ) * (2 : ℝ) ^ (-141 : ℤ) = k2 at *
    generalize (2 : ℝ) ^ (-24 : ℤ) = k3 at *
    generalize (2 : ℝ) ^ (-22 : ℤ) = k4 at *
    generalize (2 : ℝ) ^ (-148 : ℤ) = k5 at *
    generalize (2 : ℝ) ^ (-141 : ℤ) = k6 at *
    generalize (2 : ℝ) ^ (-140 : ℤ) = k7 at *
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
  have hqa : |(q.get ()).toReal| ≤ (2 : ℝ) ^ (117 : ℤ) := by
    have h := abs_sub_abs_le_abs_sub (q.get ()).toReal mm
    rw [abs_of_nonneg hmm0] at h
    have h1 : 55 * (2 : ℝ) ^ (-24 : ℤ) * mm ≤ 55 * (2 : ℝ) ^ (-24 : ℤ) * (2 : ℝ) ^ (115 : ℤ) :=
      mul_le_mul_of_nonneg_left hmm116 (by positivity)
    have h2 : (2 : ℝ) ^ (115 : ℤ) + 55 * (2 : ℝ) ^ (-24 : ℤ) * (2 : ℝ) ^ (115 : ℤ) +
        (2 : ℝ) ^ (-140 : ℤ) ≤ (2 : ℝ) ^ (117 : ℤ) := by norm_num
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
    have : (2 : ℝ) ^ (117 : ℤ) + (2 : ℝ) ^ (101 : ℤ) ≤ (2 : ℝ) ^ (126 : ℤ) := by norm_num
    linarith
  obtain ⟨hvf, hverr⟩ := addc32 hv hqf hef hroom
  have hvV := v_err hmm0 he1 hqm heerr hverr
  -- the factor
  have hmm116' : mm ≤ (2 : ℝ) ^ (116 : ℤ) := hmm116.trans (by norm_num)
  obtain ⟨hrf, hrerr⟩ := rstd_err hrs hmm0 hmm116' he1 he2 hvf hvV hr
  have hRdef : rstdRef d (xv d init) p = 1 / Real.sqrt (mm + d.eps.toReal) := by
    rw [rstdRef, ← hAdef, hmm]
  have hR0 : 0 < 1 / Real.sqrt (mm + d.eps.toReal) := by
    have : 0 < mm + d.eps.toReal := by linarith
    positivity
  refine ⟨⟨r.item, hrread, hrf, by rw [hRdef]; exact hrerr⟩, fun j hj => ?_⟩
  -- one element
  have hjB : j < d.BN := lt_of_lt_of_le hj hNBN
  let l : Idx [d.BN] := (⟨j, hjB⟩, ())
  have hb : x16.get l = a j := hxa l hj
  obtain ⟨hxff, hxfv⟩ := widen16 (hxf l) (by rw [hb]; exact hfa j hj)
  rw [hb] at hxfv
  have hwfin := (hA.w_ok j hj).1
  have hwb : w16.get l = wv d init j := (rval_of_read (hw16 l hj)).symm
  obtain ⟨hwff, hwfv⟩ := widen16 (hwf l) (by rw [hwb]; exact hwfin)
  rw [hwb] at hwfv
  have hW64 : |(wv d init j).toReal| ≤ (2 : ℝ) ^ (64 : ℤ) := by
    have h := (hA.w_ok j hj).2.2
    rw [show ((2 ^ 64 : ℕ) : ℝ) = (2 : ℝ) ^ (64 : ℤ) by norm_num] at h
    exact h
  have hXR : |(a j).toReal| * (1 / Real.sqrt (mm + d.eps.toReal)) ≤ (2 : ℝ) ^ (8 : ℤ) := by
    rw [hmm]
    exact xr_le (by omega) (by omega) (hsq j hj) heps0
  obtain ⟨hyf, hyerr⟩ := elem_err hxff hxfv hwff hwfv hrf hR0 hrerr hXR hW64 (hz1 l) (hz2 l) (hy16 l)
  refine ⟨y16.get l, hyread l hj, hyf, ?_⟩
  have hyref : yRef d (xv d init) (wv d init) p j =
      (a j).toReal * (1 / Real.sqrt (mm + d.eps.toReal)) * (wv d init j).toReal := by
    rw [yRef, hRdef]
  rw [ytol, hyref]
  exact hyerr

end Claims.RmsNormFwd
