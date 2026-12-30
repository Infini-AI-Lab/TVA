import Claim
import TVA.Proof
import Proof.Basic
import Proof.Geo
import Proof.Vals
import Proof.Num

/-!
# The value of one output element

`lane_value`: a column's leaves (the chunk's `L` inputs widened to `float32`, then `+0`), summed
along a tree of depth `log₂ BT`, divided by the exact `float32` `L` with the platform's division,
and rounded to `bfloat16`, give an element within `tol` of the chunk's mean (`Num.mean_err`).
-/

namespace Claims.MeanPoolingFwd

open TVA

/-- A sum over `range n` of a function that vanishes from `L ≤ n` on is the sum over `range L`. -/
theorem sum_range_trunc (f : ℕ → ℚ) {L n : ℕ} (hL : L ≤ n) (h0 : ∀ r, L ≤ r → r < n → f r = 0) :
    ∑ r ∈ Finset.range n, f r = ∑ r ∈ Finset.range L, f r := by
  induction n with
  | zero => have : L = 0 := by omega
            subst this; rfl
  | succ n ih =>
    rcases Nat.eq_or_lt_of_le hL with h | h
    · rw [h]
    · rw [Finset.sum_range_succ, h0 n (by omega) (by omega), add_zero]
      exact ih (by omega) fun r h1 h2 => h0 r h1 (by omega)

/-- **One output element.** The leaves `y r`, `r < BT`, are the chunk's inputs `x[start + r]`
widened (`r < L`) and `+0` (`r ≥ L`), up to NaN payload; `s` is their sum along a tree covering
`BT` leaves of depth at most `log₂ BT`; `L32` is the exact `float32` `L`; `q` a platform quotient
of `s` by `L32`; `c` the `bfloat16` rounding of `q`. When the element is in range, `c` is finite
and within `tol` of the mean: `LaneOut`. -/
theorem lane_value {d : Inst} (hd : d.ok) {cu : Nat → d.idxD.Val} {ci : Nat → Nat → d.idxD.Val}
    (hA : Assumes d cu ci) {i : Nat}
    (hi : i < gx d * gy d) {P : Platform} (hP : Device P) (x : Nat → Nat → Nat → Nat → BF16) (j : Nat)
    {y : Nat → F32}
    (hy1 : ∀ r, r < Lof d cu ci i →
      FloatV.NaNEq (FloatV.cvt (x ((start d cu ci (outRow d i) + r) / d.T)
        ((start d cu ci (outRow d i) + r) % d.T) (hOf d i) j)) (y r))
    (hy0 : ∀ r, Lof d cu ci i ≤ r → r < d.BT → FloatV.NaNEq (FloatV.ofPat 0) (y r))
    {t : Tree} (hcov : t.Covers d.BT) (hdep : t.depth ≤ Nat.log 2 d.BT) {s : F32}
    (hs : t.Eval (AddRel false) y s)
    {L32 : F32} (hL32f : L32.isFinite = true) (hL32 : L32.toRat = (Lof d cu ci i : ℚ))
    {q : F32} (hq : P.div .binary32 s L32 q)
    {c : BF16} (hc : FloatV.NaNEq (FloatV.cvtWith .rn q) c) :
    LaneOut d x cu ci (outRow d i) (hOf d i) j c := by
  intro hin
  obtain ⟨hL1, hLB⟩ := Lof_bounds hd hA hi
  obtain ⟨hlen, hstop⟩ := len_eq hd hA hi
  set g := outRow d i with hg
  set st := start d cu ci g with hst
  set L := Lof d cu ci i with hLdef
  obtain ⟨hfinx, -, hAle'⟩ := hin
  have hAle : absSumQ d x cu ci g (hOf d i) j ≤ 2 ^ 125 := by
    rw [abssum_eq] at hAle'
    exact_mod_cast hAle'
  -- the leaves
  have hxfin : ∀ r, r < L → (x ((st + r) / d.T) ((st + r) % d.T) (hOf d i) j).isFinite = true :=
    fun r hr => hfinx _ (by omega) (by rw [hstop]; omega)
  have hyv : ∀ r, r < d.BT → (y r).isFinite = true ∧
      (y r).toRat = if r < L then (x ((st + r) / d.T) ((st + r) % d.T) (hOf d i) j).toRat else 0 := by
    intro r hr
    by_cases hrL : r < L
    · obtain ⟨h1, h2, -⟩ := FloatV.cvt_bf16_f32_exact (hxfin r hrL)
      obtain ⟨h3, h4, -⟩ := (hy1 r hrL).exact_of_isFinite h1
      exact ⟨h3, by rw [ite_eq_left hrL, h4, h2]⟩
    · obtain ⟨h3, h4, -⟩ := (hy0 r (by omega) hr).exact_of_isFinite FloatV.isFinite_zero_f32
      exact ⟨h3, by rw [ite_eq_right hrL, h4, FloatV.toRat_ofPat_zero]⟩
  have hSum : ((List.range d.BT).map fun r => (y r).toRat).sum = refSumQ d x cu ci g (hOf d i) j := by
    rw [List.sum_map_range]
    rw [Finset.sum_congr rfl (fun r hr => (hyv r (Finset.mem_range.mp hr)).2)]
    rw [sum_range_trunc _ hLB (fun r h1 h2 => by rw [ite_eq_right (by omega)])]
    unfold refSumQ
    rw [hstop, Finset.sum_Ico_eq_sum_range]
    rw [show st + L - st = L by omega]
    exact Finset.sum_congr rfl fun r hr => by rw [ite_eq_left (Finset.mem_range.mp hr)]
  have hAbs : ((List.range d.BT).map fun r => |(y r).toRat|).sum = absSumQ d x cu ci g (hOf d i) j := by
    rw [List.sum_map_range]
    rw [Finset.sum_congr rfl (fun r hr => by rw [(hyv r (Finset.mem_range.mp hr)).2])]
    rw [sum_range_trunc _ hLB (fun r h1 h2 => by rw [ite_eq_right (by omega), abs_zero])]
    unfold absSumQ
    rw [hstop, Finset.sum_Ico_eq_sum_range]
    rw [show st + L - st = L by omega]
    exact Finset.sum_congr rfl fun r hr => by rw [ite_eq_left (Finset.mem_range.mp hr)]
  have hA0 : 0 ≤ absSumQ d x cu ci g (hOf d i) j := Finset.sum_nonneg fun _ _ => abs_nonneg _
  have hSA : |refSumQ d x cu ci g (hOf d i) j| ≤ absSumQ d x cu ci g (hOf d i) j :=
    Finset.abs_sum_le_sum_abs _ _
  obtain ⟨he16a, he16⟩ := bt_log hd
  have hN : d.BT - 1 < 2 ^ 16 := by have := bt_le hd; omega
  -- the sum
  obtain ⟨hsf, hserr⟩ := sum_err_depth Format.binary32_regular y hcov hdep hs
    (fun r hr => (hyv r hr).1) (by rw [hAbs]; exact sum_room he16 hN hA0 hAle)
  rw [hSum, hAbs, Format.binary32_u, Format.binary32_eta] at hserr
  -- the division
  have hLq : (1 : ℚ) ≤ (L : ℚ) := by exact_mod_cast hL1
  obtain ⟨hroom, -⟩ := div_room he16 hN hLq hSA hAle hserr
  have hL0 : L32.toRat ≠ 0 := by rw [hL32]; positivity
  obtain ⟨hqf, hqerr⟩ := hP.divFull s L32 q hq hsf hL32f hL0 (by rw [hL32]; exact hroom)
  rw [hL32] at hqerr
  -- the rounding to `bfloat16`
  have hqroom := cvt_room hroom hqerr
  obtain ⟨hcf0, hcerr0⟩ := FloatV.cvt_err Format.bfloat16_regular hqf hqroom
  rw [FloatV.cvtWith_rn] at hc
  obtain ⟨hcf, hcv, -⟩ := hc.exact_of_isFinite hcf0
  rw [Format.bfloat16_u, Format.bfloat16_eta] at hcerr0
  have key := mean_err he16 hN hLq hSA hserr hqerr hcerr0
  have hq' : |c.toRat - meanQ d x cu ci g (hOf d i) j| ≤
      tolQ d.BT (meanQ d x cu ci g (hOf d i) j) (absMeanQ d x cu ci g (hOf d i) j) := by
    rw [hcv]
    unfold tolQ meanQ absMeanQ
    rw [hlen]
    exact key
  refine ⟨hcf, hcf, mean_ok_of hfinx, tol_ok_of hfinx, ?_⟩
  rw [mean_eq, tol_eq]
  have hr : c.toReal = (c.toRat : ℝ) := rfl
  rw [hr]
  exact_mod_cast hq'

end Claims.MeanPoolingFwd
