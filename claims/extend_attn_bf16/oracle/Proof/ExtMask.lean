import Proof.Spec
import Proof.Lanes
import Proof.Load

/-!
# The mask lanes of one new-token trip

The lane lemmas the walks of the generated new-token bodies (`Proof.ExtStep`) use: the validity of a lane, the
mask-pointer load, the causal and window comparisons.
-/

namespace Claims.ExtendAttn

open TVA

/-- The tree/causal lane of the claim for new token `i` against new token `j`. -/
def mpLane (d : Inst) (init : Mem) (i : Nat) (r : Nat) (j : Nat) : Prop :=
  if d.cm = true then maskBit d init (bOf d i) (mOf d i * d.BM + r) j = true
  else j ≤ mOf d i * d.BM + r

/-- The window lane. -/
def winLane (d : Inst) (i : Nat) (r : Nat) (j : Nat) : Prop :=
  0 < d.sw → mOf d i * d.BM + r ≤ j + d.sw

instance (d : Inst) (init : Mem) (i r j : Nat) : Decidable (mpLane d init i r j) := by
  unfold mpLane; infer_instance

instance (d : Inst) (i r j : Nat) : Decidable (winLane d i r j) := by
  unfold winLane; infer_instance

/-- The extend-phase validity flag of a valid row at offset `S + c` holds exactly when the position is inside the block, passes the mask-pointer test, and lies in the window. -/
theorem vE_iff {d : Inst} {init : Mem} (hpre : Pre d init) {i : Nat} (hi : i < (launch d).size)
    {r : Fin d.BM} (hr : validRow d init i r) (S c : Nat) :
    vE d init i r S c = true ↔
      (S + c < blockEnd d init i ∧ mpLane d init i r (S + c) ∧ winLane d i r (S + c)) := by
  obtain ⟨hb, -, -⟩ := prog_range hi
  unfold vE keys attends blockEnd mpLane winLane
  have hr' : r.val < d.BM := r.isLt
  have hrb : (mOf d i + 1) * d.BM = mOf d i * d.BM + d.BM := by ring
  rw [hrb]
  have hv : mOf d i * d.BM + r.val < extOf d init (bOf d i) := hr
  obtain ⟨M, hMdef⟩ : ∃ M, M = mOf d i * d.BM := ⟨_, rfl⟩
  rw [← hMdef] at hv ⊢
  simp only [decide_eq_true_eq, Finset.mem_filter, Finset.mem_range, Bool.and_eq_true,
    Bool.or_eq_true]
  by_cases hcm : d.cm = true
  · have hM := (hpre.2.2.2.2.2.2.2.2.2.2.2.1 hcm (bOf d i) hb).2.2.2
    simp only [hcm, ite_true]
    have hb2 := (hM _ hv).2
    have e1 : preOf d init (bOf d i) + (S + c) - preOf d init (bOf d i) = S + c := by omega
    rw [e1]
    constructor
    · rintro ⟨h1, h2, h3⟩
      have h2' : maskBit d init (bOf d i) (M + ↑r) (S + c) = true := by
        rcases h2 with h | h
        · omega
        · exact h
      refine ⟨?_, h2', ?_⟩
      · have : S + c ≤ M + r.val := by
          by_contra hn
          have := hb2 (S + c) (by omega) (by omega)
          rw [this] at h2'; exact absurd h2' (by simp)
        omega
      · intro hw; omega
    · rintro ⟨h1, h2, h3⟩
      refine ⟨by omega, Or.inr h2, ?_⟩
      rcases Nat.eq_zero_or_pos d.sw with h | h
      · exact Or.inl h
      · exact Or.inr (by have := h3 h; omega)
  · simp only [hcm, Bool.false_eq_true, ite_false, decide_eq_true_eq]
    constructor
    · rintro ⟨h1, h2, h3⟩
      refine ⟨by omega, by omega, ?_⟩
      intro hw; omega
    · rintro ⟨h1, h2, h3⟩
      refine ⟨by omega, Or.inr (by omega), ?_⟩
      rcases Nat.eq_zero_or_pos d.sw with h | h
      · exact Or.inl h
      · exact Or.inr (by have := h3 h; omega)

/-- The extend length of the block is at most 2^18. -/
theorem ext_le_pow {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {i : Nat}
    (hi : i < (launch d).size) : extOf d init (bOf d i) ≤ 2 ^ 18 := by
  obtain ⟨hb, -, -⟩ := prog_range hi
  have := req_sizes hpre hb
  have := hd.maxExt_le
  omega

/-- The block end never exceeds the extend length of its batch. -/
theorem blockEnd_le_ext (d : Inst) (init : Mem) (i : Nat) : blockEnd d init i ≤ extOf d init (bOf d i) :=
  Nat.min_le_left _ _

/-- Lane `c` of `arange 0 BN` has integer value `c`. -/
theorem ar_toInt (c : Fin BN) : ((tl.arange 0 BN : Tensor [BN] I32).get1 c).toInt = c :=
  IntV.I32.toInt_tl_arange (by norm_num [BN]) c

/-- Lane `r` of `arange 0 BM` has integer value `r`. -/
theorem arM_toInt (d : Inst) (hd : d.ok) (r : Fin d.BM) :
    ((tl.arange 0 d.BM : Tensor [d.BM] I32).get1 r).toInt = r :=
  IntV.I32.toInt_tl_arange (le_trans (bm_le hd) (by norm_num)) r

/-- Lane `c` of the query-width cast of `arange 0 BN` has integer value `c`. -/
theorem arQ_toInt (qo32 : Bool) (c : Fin BN) :
    ((toQv qo32 (tl.arange 0 BN : Tensor [BN] I32)).get1 c).toInt = c := by
  have e : (toQv qo32 (tl.arange 0 BN : Tensor [BN] I32)).get1 c =
      castQ qo32 ((tl.arange 0 BN : Tensor [BN] I32).get1 c) := toQv_get _ _ _
  rw [e, castQ_toInt]; exact ar_toInt c

/-- `mask_n`'s lanes. -/
theorem mn_lane {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {i : Nat}
    (hi : i < (launch d).size) {cbe sn : QI d.cm} {S : Nat}
    (hcbe : cbe.toInt = (blockEnd d init i : Int)) (hsn : sn.toInt = (S : Int))
    (hS : S < blockEnd d init i) (c : Fin BN) :
    ((sn + toQv d.cm (tl.arange 0 BN : Tensor [BN] I32)).ltS cbe).get1 c = decide (S + c < blockEnd d init i) := by
  have h1 := ext_le_pow hd hpre hi
  have h2 := blockEnd_le_ext d init i
  have hc := c.isLt
  have e : ((sn + toQv d.cm (tl.arange 0 BN : Tensor [BN] I32)).get1 c).toInt = ((S + c : Nat) : Int) := by
    simp only [Tensor.get1_sadd]
    exact IntV.add_nat hsn (arQ_toInt d.cm c) (lt_pow_qoW d.cm (by simp [BN] at hc; omega))
  rw [Tensor.get1_ltS, IntV.lt_eq, e, hcbe]
  simp only [decide_eq_decide]; omega


/-- Row `r` of the block-row offset `cur_block_m * BM + arange` has integer value `mOf * BM + r`. -/
theorem mrow_lane {d : Inst} (hd : d.ok) {init : Mem} {i : Nat} (hi : i < (launch d).size)
    {s : Sc d} (hs : ScOk d init i s) (r : Fin d.BM) :
    ((s.cur_block_m * (IntV.ofNat d.BM : I32) + (tl.arange 0 d.BM : Tensor [d.BM] I32)).get1 r).toInt =
      ((mOf d i * d.BM + r : Nat) : Int) := by
  obtain ⟨-, -, hm⟩ := prog_range hi
  have hnb := hd.nb_lt
  have hbm := bm_le hd
  have hB : (IntV.ofNat d.BM : I32).toInt = d.BM := IntV.I32.toInt_ofNat (by omega)
  have hmb : mOf d i * d.BM ≤ 2 ^ 16 * 128 := Nat.mul_le_mul (by omega) hbm
  have h1 : (s.cur_block_m * (IntV.ofNat d.BM : I32)).toInt = ((mOf d i * d.BM : Nat) : Int) :=
    IntV.mul_ofNat hs.blk (by omega)
  exact IntV.I32.toInt_sadd_arange (n := d.BM) h1 (by omega) r

/-- Entry `(r, c)` of the broadcast, query-width-cast block-row offset has the same integer value as `mrow_lane` gives. -/
theorem mrowQ_lane {d : Inst} (hd : d.ok) {init : Mem} {i : Nat} (hi : i < (launch d).size)
    {s : Sc d} (hs : ScOk d init i s) (r : Fin d.BM) (c : Fin BN) :
    ((toQv d.cm (s.cur_block_m * (IntV.ofNat d.BM : I32) +
      (tl.arange 0 d.BM : Tensor [d.BM] I32).col BN)).get2 r c).toInt =
      ((mOf d i * d.BM + r : Nat) : Int) := by
  have e : (toQv d.cm (s.cur_block_m * (IntV.ofNat d.BM : I32) +
      (tl.arange 0 d.BM : Tensor [d.BM] I32).col BN)).get2 r c = castQ d.cm
      ((s.cur_block_m * (IntV.ofNat d.BM : I32) +
      (tl.arange 0 d.BM : Tensor [d.BM] I32).col BN : Tensor [d.BM, BN] I32).get2 r c) :=
    toQv_get (s := [d.BM, BN]) d.cm _ (r, c, ())
  rw [e, castQ_toInt]
  exact mrow_lane hd hi hs r

/-- Entry `(r, c)` of the row-broadcast query-width cast of `arange 0 BN` has integer value `c`. -/
theorem arQ_row_lane (d : Inst) (r : Fin d.BM) (c : Fin BN) :
    ((toQv d.cm ((tl.arange 0 BN : Tensor [BN] I32).row d.BM)).get2 r c).toInt = c := by
  rw [toQv_row_get, castQ_toInt]; exact ar_toInt c


/-- Combining the row-valid flag, the in-block flag and a mask flag that is correct when both hold gives the lane predicate. -/
theorem lane_core {d : Inst} {init : Mem} (hpre : Pre d init) {i : Nat} (hi : i < (launch d).size)
    (r : Fin d.BM) (S c : Nat) (A B M : Bool) (hA : A = decide (validRow d init i r))
    (hB : B = decide (S + c < blockEnd d init i))
    (hM : (A && B) = true → (M = true ↔ mpLane d init i r (S + c))) :
    (((A && B) && M) && decide (winLane d i r (S + c))) =
      (decide (validRow d init i r) && vE d init i r S c) := by
  by_cases hv : validRow d init i r
  · have hA' : A = true := by rw [hA]; exact decide_eq_true hv
    have hvE := vE_iff hpre hi hv S c
    have hBb : B = true ↔ S + c < blockEnd d init i := by rw [hB]; exact decide_eq_true_iff
    subst hA'
    rw [decide_eq_true hv, Bool.true_and, Bool.true_and]
    apply Bool.eq_iff_iff.mpr
    simp only [Bool.and_eq_true, decide_eq_true_eq]
    rw [hvE, hBb]
    constructor
    · rintro ⟨⟨hb, hm⟩, hw⟩
      exact ⟨hb, (hM (by simpa using hBb.mpr hb)).mp hm, hw⟩
    · rintro ⟨hb, hm, hw⟩
      exact ⟨⟨hb, (hM (by simpa using hBb.mpr hb)).mpr hm⟩, hw⟩
  · have hA' : A = false := by rw [hA]; exact decide_eq_false hv
    subst hA'
    rw [decide_eq_false hv]
    simp

/-- The causal comparison of the position `S + c` against the row index agrees lane-wise with the causal predicate. -/
theorem causal_lane {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {i : Nat}
    (hi : i < (launch d).size) {s : Sc d} (hs : ScOk d init i s) {sn : QI d.cm} {S : Nat}
    (hsn : sn.toInt = (S : Int)) (hS : S < blockEnd d init i) (r : Fin d.BM) (c : Fin BN) :
    IntV.le ((sn + toQv d.cm ((tl.arange 0 BN : Tensor [BN] I32).row d.BM)).get (r, c, ()))
      ((toQv d.cm (s.cur_block_m * (IntV.ofNat d.BM : I32) +
        (tl.arange 0 d.BM : Tensor [d.BM] I32).col BN)).get (r, c, ())) =
      decide (S + c ≤ mOf d i * d.BM + r) := by
  have h1 := ext_le_pow hd hpre hi
  have h2 := blockEnd_le_ext d init i
  have hc := c.isLt
  have hA := mrowQ_lane hd hi hs r c
  have hb := arQ_row_lane d r c
  have hB : ((sn + toQv d.cm ((tl.arange 0 BN : Tensor [BN] I32).row d.BM)).get (r, c, ())).toInt =
      ((S + c : Nat) : Int) :=
    IntV.add_nat hsn hb (lt_pow_qoW d.cm (by simp [BN] at hc; omega))
  rw [IntV.le_eq]
  have hA' : ((toQv d.cm (s.cur_block_m * (IntV.ofNat d.BM : I32) +
        (tl.arange 0 d.BM : Tensor [d.BM] I32).col BN)).get (r, c, ())).toInt = ((mOf d i * d.BM + r : Nat) : Int) := hA
  rw [hB, hA']
  simp only [Nat.cast_le]

section
variable {E : Env} {R W : Set Int} {α : Type} {Q : α → Mem → Prop} {m : Mem} {s : Shape}

/-- `tl.convert(tl.convert(0, int8), int1)` (the `other` of the mask's load) is a tile of `false`. -/
theorem safe_conv_zero_i1 {k : Tensor s Bool → Prog α} :
    Safe E R W Q m (tl.convert .i32 .i8 (tl.full s (IntV.ofInt 0 : I32)) >>= fun o8 =>
      tl.convert .i8 .i1 o8 >>= k) ↔
      Safe E R W Q m (k (tl.full s false)) := by
  rw [safe_convert_iff (y := tl.full s (IntV.ofInt 0 : IntV true 8))
    (fun i r => by simp [ConvRel, ofIntRel, tl.full, IntV.toInt_ofInt_zero])]
  refine safe_convert_iff fun i r => ?_
  simp [ConvRel, ofIntRel, tl.full, IntV.toInt_ofInt_zero]
end

/-- When the custom-mask flag is set, the mask buffer lies in the readable region. -/
theorem cmask_sub_Rf (d : Inst) (hcm : d.cm = true) : d.cmask.bytes ⊆ Rf d := by
  intro x hx
  simp only [Rf, Set.mem_union, hcm, ite_true]
  tauto

/-- A mask element of a row of the request and a new token inside it is in `custom_mask`. -/
theorem maskIdx_lt {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {i : Nat}
    (hi : i < (launch d).size) (hcm : d.cm = true) {r j : Nat}
    (hr : validRow d init i r) (hj : j < extOf d init (bOf d i)) :
    maskIdx d init (bOf d i) (mOf d i * d.BM + r) j < d.cmask.len := by
  obtain ⟨hb, -, -⟩ := prog_range hi
  have hM := (hpre.2.2.2.2.2.2.2.2.2.2.2.1 hcm (bOf d i) hb).2.2.1
  have hlen := hd.cmask_len hcm
  have hv : mOf d i * d.BM + r < extOf d init (bOf d i) := hr
  unfold maskIdx
  generalize mOf d i * d.BM + r = I at *
  have h1 : (I + 1) * (preOf d init (bOf d i) + extOf d init (bOf d i) + wOff d init (bOf d i)) ≤
      extOf d init (bOf d i) * (preOf d init (bOf d i) + extOf d init (bOf d i) + wOff d init (bOf d i)) :=
    Nat.mul_le_mul_right _ hv
  have h2 : (I + 1) * (preOf d init (bOf d i) + extOf d init (bOf d i) + wOff d init (bOf d i)) =
      I * (preOf d init (bOf d i) + extOf d init (bOf d i) + wOff d init (bOf d i)) +
      (preOf d init (bOf d i) + extOf d init (bOf d i) + wOff d init (bOf d i)) := by ring
  omega

/-- The tree-mask load: `tl.load` of the mask pointers under the load mask, `other` all false. -/
theorem tree_load_gen {P : Platform} {d : Inst} (hd : d.ok) {init : Mem}
    (hpre : Pre d init) {i : Nat} (hi : i < (launch d).size)
    (hcm : d.cm = true) {S : Nat} {Q : LoopSt d → Mem → Prop}
    {ptrs : Tensor [d.BM, BN] (Ptr .i1)} {mask : Tensor [d.BM, BN] Bool}
    (hmask : ∀ (r : Fin d.BM) (c : Fin BN), mask.get2 r c =
      (decide (validRow d init i r) && decide (S + c < blockEnd d init i)))
    (hptr : ∀ (r : Fin d.BM) (c : Fin BN), validRow d init i r → S + c < blockEnd d init i →
      ptrs.get2 r c = d.cmask.ptr (maskIdx d init (bOf d i) (mOf d i * d.BM + r) (S + c) : Nat))
    {K : Tensor [d.BM, BN] Bool → Prog (LoopSt d)}
    (hK : ∀ cmk : Tensor [d.BM, BN] Bool,
      (∀ (r : Fin d.BM) (c : Fin BN), cmk.get2 r c =
        ((decide (validRow d init i r) && decide (S + c < blockEnd d init i)) &&
          maskBit d init (bOf d i) (mOf d i * d.BM + r) (S + c))) →
      Safe ((launch d).env P) (Rf d) ∅ Q init (K cmk)) :
    Safe ((launch d).env P) (Rf d) ∅ Q init
      (tl.load ptrs (some mask) (some (tl.full [d.BM, BN] false)) >>= K) := by
  have hext := blockEnd_le_ext d init i
  refine safe_load_en d.cmask (fun ix : Idx [d.BM, BN] => decide (validRow d init i ix.1) &&
      decide (S + ix.2.1 < blockEnd d init i))
    (fun ix : Idx [d.BM, BN] => maskIdx d init (bOf d i) (mOf d i * d.BM + ix.1) (S + ix.2.1)) ?_ ?_ ?_
    (hpre.2.2.2.2.2.2.2.2.2.1 hcm).1 (cmask_sub_Rf d hcm) fun v hv1 hv2 => hK v fun r c => ?_
  · rintro ⟨r, c, ⟨⟩⟩
    exact hmask r c
  · rintro ⟨r, c, ⟨⟩⟩ hen
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hen
    exact hptr r c hen.1 hen.2
  · rintro ⟨r, c, ⟨⟩⟩ hen
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hen
    exact maskIdx_lt (j := S + c) hd hpre hi hcm hen.1 (by omega)
  · by_cases hen : (decide (validRow d init i r) && decide (S + c < blockEnd d init i)) = true
    · have h := hv1 (r, c, ()) hen
      unfold maskBit
      have h' : init.read .i1 (d.cmask.ptr (maskIdx d init (bOf d i) (mOf d i * d.BM + r) (S + c) : Nat)).addr = some (v.get2 r c) := h
      rw [hen, Bool.true_and]
      rw [h']
      rfl
    · have hf : (decide (validRow d init i r) && decide (S + c < blockEnd d init i)) = false :=
        Bool.eq_false_iff.mpr hen
      rw [hf, Bool.false_and]
      exact hv2 (r, c, ()) hf (tl.full [d.BM, BN] false) rfl

/-- The load mask of a trip's tiles: the block's rows and the trip's keys inside the block. -/
theorem mask2_lane {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {i : Nat}
    (hi : i < (launch d).size) {s : Sc d} (hs : ScOk d init i s) {cbe sn : QI d.cm} {S : Nat}
    (hcbe : cbe.toInt = (blockEnd d init i : Int)) (hsn : sn.toInt = (S : Int))
    (hS : S < blockEnd d init i) (r : Fin d.BM) (c : Fin BN) :
    ((((maskM d s).col BN).and
      (((((bc sn : Tensor [BN] (QI d.cm)) + toQv d.cm (tl.arange 0 BN : Tensor [BN] I32)).lt
        (bc cbe)).row d.BM))).get2 r c) =
      (decide (validRow d init i r) && decide (S + c < blockEnd d init i)) := by
  show ((maskM d s).get1 r && ((sn + toQv d.cm (tl.arange 0 BN : Tensor [BN] I32)).ltS cbe).get1 c) = _
  rw [maskM_lane hd hi hs r, mn_lane hd hpre hi hcbe hsn hS c]

/-- With the custom mask on, the mask-pointer offset of batch `b` is at most 2^40. -/
theorem wOff_le {d : Inst} {init : Mem} (hpre : Pre d init) {b : Nat} (hb : b < d.batch)
    (hcm : d.cm = true) : wOff d init b ≤ 2 ^ 40 := by
  unfold wOff
  split_ifs with hsw
  · obtain ⟨w', hw', -, hw2⟩ := (hpre.2.2.2.2.2.2.2.2.2.2.2.1 hcm b hb).2.1 hsw
    unfold val64
    rw [hw']
    simp only
    omega
  · omega

/-- Comparing `b2i x` with 0 for inequality recovers the boolean `x`. -/
theorem b2i_ne (x : Bool) : (!IntV.eq (b2i x) (IntV.ofInt 0)) = x := by
  cases x <;> decide



end Claims.ExtendAttn
