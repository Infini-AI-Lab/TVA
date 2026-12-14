import TVA.Proof
import Claim
import Proof.Reads
import Proof.Out
import Proof.Bridge
import Proof.Pid
import Proof.Foot
import Proof.Defs
import Proof.Tol
import Proof.Store
import Proof.Inv

/-!
# The epilogue

`tail_safe`: `tailOf` (lines 403-420) loads the routing weights (with `MUL_ROUTED_WEIGHT`),
multiplies, rounds to `bfloat16` and stores the tile; from `AccInv` after all trips, every stored
element satisfies `QE`.
-/

namespace Claims.FusedMoe

open TVA


/-- A nonnegative integer below `n` has a `toNat` below `n`. -/
theorem toNat_lt_of_lt {x : Int} {n : Nat} (h0 : 0 ≤ x) (h : x < (n : Int)) : x.toNat < n := by omega

/-- A conversion gives one value for every NaN, so it respects equality up to NaN payload. -/
theorem cvt_congr {f g : Format} {x y : FloatV f} (h : FloatV.NaNEq x y) :
    (FloatV.cvt x : FloatV g) = FloatV.cvt y := by
  rcases h with rfl | ⟨hx, hy⟩
  · rfl
  · have hx' : f.isNaN x.pat = true := hx
    have hy' : f.isNaN y.pat = true := hy
    unfold FloatV.cvt
    rw [show Format.cvt f g .rn false x.pat = g.nanMag by simp [Format.cvt, hx'],
      show Format.cvt f g .rn false y.pat = g.nanMag by simp [Format.cvt, hy']]

/-- Without the routing weight, the rounding of an accumulator within `T` of `S` is finite when `|S| + T`
is within the `bfloat16` range. -/
theorem fin_norw {u : F32} {cv : BF16} {S T : ℚ} (hu : u.isFinite = true) (hT : |u.toRat - S| ≤ T)
    (hnan : FloatV.NaNEq (FloatV.cvt u) cv) (hle : |S| + T ≤ Format.bfloat16.maxVal) :
    cv.isFinite = true := by
  have hmax : |u.toRat| ≤ Format.bfloat16.maxVal := by
    have := abs_sub_abs_le_abs_sub u.toRat S
    linarith
  obtain ⟨hfin, -⟩ := FloatV.cvt_err (g := Format.bfloat16) Format.bfloat16_regular hu hmax
  rw [← hnan.isFinite_eq]; exact hfin

/-- With the routing weight: the product and its rounding are finite when `|u · w| ≤ 2^126`. -/
theorem fin_rw {u wv : F32} {r : F32} {cv : BF16} (hwf : wv.isFinite = true) (hu : u.isFinite = true)
    (h1 : |u.toRat * wv.toRat| ≤ 2 ^ 126) (hmul : FloatV.NaNEq (FloatV.mul u wv) r)
    (hcv : FloatV.NaNEq (FloatV.cvt r) cv) : (FloatV.mul u wv).isFinite = true ∧ cv.isFinite = true := by
  have hmax32 : |u.toRat * wv.toRat| ≤ Format.binary32.maxVal := by
    rw [Format.binary32_maxVal]; refine h1.trans ?_; norm_num
  obtain ⟨hmfin, hmerr⟩ := FloatV.mul_err Format.binary32_regular hu hwf hmax32
  have hrfin : r.isFinite = true := by rw [← hmul.isFinite_eq]; exact hmfin
  refine ⟨hmfin, ?_⟩
  have hrval : r.toRat = (FloatV.mul u wv).toRat := (hmul.exact_of_isFinite hmfin).2.1
  have hr2 : |r.toRat| ≤ Format.bfloat16.maxVal := by
    rw [Format.binary32_u, Format.binary32_eta] at hmerr
    rw [Format.bfloat16_maxVal, hrval]
    have h2 := abs_sub_abs_le_abs_sub (FloatV.mul u wv).toRat (u.toRat * wv.toRat)
    have h3 : |u.toRat * wv.toRat| * 2 ^ (-24 : ℤ) ≤ 2 ^ 126 * 2 ^ (-24 : ℤ) :=
      mul_le_mul_of_nonneg_right h1 (by norm_num)
    have h4 : (2 : ℚ) ^ 126 * 2 ^ (-24 : ℤ) + 2 ^ (-150 : ℤ) + 2 ^ 126 ≤ (2 ^ 8 - 1) * 2 ^ 120 := by norm_num
    linarith
  obtain ⟨hcfin, -⟩ := FloatV.cvt_err (g := Format.bfloat16) Format.bfloat16_regular hrfin hr2
  rw [← hcv.isFinite_eq]; exact hcfin

/-- **A stored lane satisfies `QE`**: the lane's accumulator after all trips is within `tol` of the exact
dot product, and the stored element is the rounding of it (times the routing weight). -/
theorem QE_of_lane {d : Inst} (hd : d.ok) {init m' : Mem} (hpre : Pre d init)
    {pmN pnN e l j : Nat} (he : e < d.E) (hE : eOf d init pmN = (e : Int)) (hl : l < d.BM)
    (hj : j < d.BN) (hpos : pmN * d.BM + l < ntpOf d init)
    (hent : entryOf d init (pmN * d.BM + l) < (d.nv : Int)) (hc : pnN * d.BN + j < d.N)
    {acc : Tensor [d.BM, d.BN] F32}
    (hacc : AccInv d init pmN pnN e (steps d.BK d.K) acc) {cv : BF16}
    (hread : m'.read .bf16 (d.C.ptr (((entryOf d init (pmN * d.BM + l)).toNat * d.N + (pnN * d.BN + j) : Nat) : Int)).addr
      = some cv)
    (hrel : (d.rw = false → FloatV.NaNEq (FloatV.cvt (acc.get2 ⟨l, hl⟩ ⟨j, hj⟩)) cv) ∧
      (d.rw = true → ∃ r : F32, FloatV.NaNEq (FloatV.mul (acc.get2 ⟨l, hl⟩ ⟨j, hj⟩)
          (Wv d init (entryOf d init (pmN * d.BM + l)).toNat)) r ∧ FloatV.NaNEq (FloatV.cvt r) cv)) :
    QE d init m' (pmN * d.BM + l) (entryOf d init (pmN * d.BM + l)).toNat (pnN * d.BN + j) := by
  have hBM := (cfg_facts hd).1
  have hBK := (cfg_facts hd).2.2.1
  have hdiv : (pmN * d.BM + l) / d.BM = pmN := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hl, Nat.zero_add]
  have hent0 := pre_s1 hpre hpos
  obtain ⟨f, hf⟩ : ∃ f, f = (entryOf d init (pmN * d.BM + l)).toNat := ⟨_, rfl⟩
  rw [← hf] at hread hrel ⊢
  have hfnv : f < d.nv := by omega
  have hfM : f / d.top_k < d.M := by
    apply Nat.div_lt_of_lt_mul
    rw [Nat.mul_comm d.top_k d.M]
    have := hd.nv_def
    omega
  refine ⟨cv, hread, ?_⟩
  unfold OutEl
  rw [hdiv]
  have hE' : (EIDv d init pmN).toInt = (e : Int) := hE
  have hne : ¬ ((EIDv d init pmN).toInt = -(1 : ℤ)) := by rw [hE']; omega
  rw [ite_eq_right hne]
  have he' : Int.toNat ((EIDv d init pmN).toInt) = e := by rw [hE']; simp
  rw [he']
  intro hA hB hmag
  have hbc : bcol d pnN j = pnN * d.BN + j := Nat.mod_eq_of_lt hc
  have hm := hmag.2
  rw [dotMag_eq] at hm
  have hmQ : Q.dotMag (rowA d (Av d init) f) (colB (Bv d init) e (pnN * d.BN + j)) d.K ≤ 2 ^ 120 := by
    exact_mod_cast hm
  have hva : ∀ k, k < d.K → init.read .bf16 (d.A.ptr ((arow d init pmN l * d.K + k : Nat) : Int)).addr =
      some (rowA d (Av d init) f k) ∧ (rowA d (Av d init) f k).isFinite = true := by
    intro k hk
    have harow : arow d init pmN l = f / d.top_k := by unfold arow; rw [hf]
    rw [harow]
    exact ⟨Av_read hd (pre_va hpre) hfM hk, hA k hk⟩
  have hvb : ∀ k, k < d.K → init.read .bf16
      (d.B.ptr ((e * d.stride_be + bcol d pnN j * d.stride_bn + k : Nat) : Int)).addr =
        some (colB (Bv d init) e (pnN * d.BN + j) k) ∧
      (colB (Bv d init) e (pnN * d.BN + j) k).isFinite = true := by
    intro k hk
    rw [hbc]
    exact ⟨Bv_read hd (pre_vb hpre) he hc hk, hB k hk⟩
  obtain ⟨v, hv, hbound⟩ := hacc ⟨l, hl⟩ ⟨j, hj⟩ hent _ _ hva hvb hmQ
  obtain ⟨hfin, hval⟩ := DType.val?_f32.mp hv
  have hfin_ := Q.accErr_final (BK := d.BK) (K := d.K) hBK hd.K_le15 (rowA d (Av d init) f)
    (colB (Bv d init) e (pnN * d.BN + j))
  have hps := Q.preSum_final (BK := d.BK) (K := d.K) hBK (rowA d (Av d init) f)
    (colB (Bv d init) e (pnN * d.BN + j))
  have hT : |(acc.get2 ⟨l, hl⟩ ⟨j, hj⟩).toRat - Q.dotSum (rowA d (Av d init) f)
      (colB (Bv d init) e (pnN * d.BN + j)) d.K| ≤
      Q.tol d.BK d.K (rowA d (Av d init) f) (colB (Bv d init) e (pnN * d.BN + j)) := by
    rw [hval]; rw [hps] at hbound; exact hbound.trans hfin_
  have hTR : |(acc.get2 ⟨l, hl⟩ ⟨j, hj⟩).toReal - dsum d (Av d init) (Bv d init) f e (pnN * d.BN + j)| ≤
      tol d (Av d init) (Bv d init) f e (pnN * d.BN + j) := by
    rw [dsum_eq, tol_eq, FloatV.toReal_eq, ← Rat.cast_sub, ← Rat.cast_abs]
    exact_mod_cast hT
  have hok1 := dsum_ok_of d (Av d init) (Bv d init) f e (pnN * d.BN + j) hA hB
  have hok2 := tol_ok_of d (Av d init) (Bv d init) f e (pnN * d.BN + j) hA hB
  refine ⟨acc.get2 ⟨l, hl⟩ ⟨j, hj⟩, ⟨hfin, hfin, hok1, hok2, hTR⟩, ?_⟩
  by_cases hrw : d.rw = true
  · rw [ite_eq_left hrw]
    obtain ⟨r, hmul, hcv⟩ := hrel.2 hrw
    refine ⟨?_, ?_⟩
    · rw [cvt_congr hmul]; exact hcv.symm
    · rintro ⟨-, -, hwf, hle⟩
      have hu' : |(acc.get2 ⟨l, hl⟩ ⟨j, hj⟩).toReal| ≤
          |dsum d (Av d init) (Bv d init) f e (pnN * d.BN + j)| +
            tol d (Av d init) (Bv d init) f e (pnN * d.BN + j) := by
        have := abs_sub_abs_le_abs_sub (acc.get2 ⟨l, hl⟩ ⟨j, hj⟩).toReal
          (dsum d (Av d init) (Bv d init) f e (pnN * d.BN + j))
        linarith
      have h1R : |(acc.get2 ⟨l, hl⟩ ⟨j, hj⟩).toReal * (Wv d init f).toReal| ≤ ((2 ^ 126 : ℕ) : ℝ) := by
        rw [abs_mul]
        exact le_trans (mul_le_mul_of_nonneg_right hu' (abs_nonneg _)) hle
      have h1 : |(acc.get2 ⟨l, hl⟩ ⟨j, hj⟩).toRat * (Wv d init f).toRat| ≤ 2 ^ 126 := by
        have h2 : ((|(acc.get2 ⟨l, hl⟩ ⟨j, hj⟩).toRat * (Wv d init f).toRat| : ℚ) : ℝ) ≤
            ((2 ^ 126 : ℕ) : ℝ) := by
          rw [Rat.cast_abs, Rat.cast_mul]; exact h1R
        exact_mod_cast h2
      exact fin_rw hwf hfin h1 hmul hcv
  · rw [ite_eq_right hrw]
    have hnan := hrel.1 (by simpa using hrw)
    refine ⟨hnan.symm, ?_⟩
    rintro ⟨-, -, hle⟩
    rw [dsum_eq, tol_eq] at hle
    exact fin_norw hfin hT hnan (by exact_mod_cast hle)

/-- **The epilogue stores the tile and leaves `QE` in every element.** -/
theorem tail_safe {P : Platform} {d : Inst} (hd : d.ok) {init : Mem}
    (hpre : Pre d init) {pmN pnN e : Nat} (he : e < d.E) (hE : eOf d init pmN = (e : Int))
    (hact : pmN * d.BM + d.BM ≤ ntpOf d init) {pn : I32} (hpn : pn.toInt = (pnN : Int))
    (hpnb : pnN * d.BN + d.BN ≤ d.N + d.BN - 1)
    {ot : Tensor [d.BM] I64} {tm : Tensor [d.BM] Bool} (hl : TokLanes d init pmN ot tm)
    {acc : Tensor [d.BM, d.BN] F32} (hacc : AccInv d init pmN pnN e (steps d.BK d.K) acc) :
    Safe ((launch d).env P) (Rfp d) (d.C.elems (Wset d init pmN pnN))
      (fun _ m => QT d init pmN pnN m) init (tailOf d pn ot tm acc) := by
  have hBM := (cfg_facts hd).1
  have hnv := hd.nv_int32
  have hent0 : ∀ l : Fin d.BM, 0 ≤ entryOf d init (pmN * d.BM + l) := fun l =>
    pre_s1 hpre (by have := l.isLt; omega)
  have hrowv : ∀ l : Fin d.BM, (ot.get1 l).toInt =
      (((entryOf d init (pmN * d.BM + l)).toNat : Nat) : Int) :=
    fun l => by rw [hl.1 l]; exact (Int.toNat_of_nonneg (hent0 l)).symm
  have hrnd : (Format.binary32.Std ∧ Format.bfloat16.Std ∧ tl.RoundOk Format.binary32 Format.bfloat16 .rn) :=
    ⟨Or.inr (Or.inr (Or.inl rfl)), Or.inr (Or.inl rfl), Or.inl rfl⟩
  unfold tailOf
  by_cases hrw : d.rw = true
  · rw [ite_eq_left hrw]
    refine safe_convert (d := .i32) (d' := .f32) (x := tl.full [d.BM] (IntV.ofInt 0 : I32))
      (fun i => ⟨FloatV.ofRat _, Or.inl rfl⟩) fun za _ => ?_
    refine safe_load_buf d.W
      (g := fun idx : Idx [d.BM] => (entryOf d init (pmN * d.BM + idx.1)).toNat)
      (en := fun idx : Idx [d.BM] => decide (entryOf d init (pmN * d.BM + idx.1) < (d.nv : Int)))
      ?_ ?_ (pre_vw hpre hrw) ?_ fun mw hmw _ => ?_
    · refine Buf.addrs_of_get d.W (fun i => hl.2 i.1) fun i hi => ?_
      show (d.W.ptr 0).offset (ot.get i).toInt = _
      rw [show (ot.get i).toInt = (((entryOf d init (pmN * d.BM + i.1)).toNat : Nat) : Int) from hrowv i.1,
        Buf.ptr_offset]
      simp
    · intro i hi
      simp only [decide_eq_true_eq] at hi
      have := hent0 i.1
      exact hd.W_fits hrw _ (toNat_lt_of_lt this hi)
    · refine Set.Subset.trans (d.W.elems_mono ?_) (Rfp_w d hrw)
      rintro x ⟨i, hi, rfl⟩
      simp only [decide_eq_true_eq] at hi
      have := hent0 i.1
      exact ⟨_, toNat_lt_of_lt this hi, rfl⟩
    · refine safe_mul fun pr hpr => ?_
      refine safe_cvt (g := .bfloat16) hrnd fun cc hcc => ?_
      refine safe_last (safe_storeC hd hpre hpn hpnb hact hl cc (Set.Subset.refl _)
        fun m' hread hframe => ?_)
      refine safe_ret ?_
      intro l j hl' hj' hpos hent hc
      have hf : (entryOf d init (pmN * d.BM + l)).toNat < d.nv :=
        toNat_lt_of_lt (hent0 ⟨l, hl'⟩) hent
      have hwr := Wv_read hd hpre hrw hf
      have hmwl : mw.get1 ⟨l, hl'⟩ = Wv d init (entryOf d init (pmN * d.BM + l)).toNat := by
        have h1 := hmw (⟨l, hl'⟩, ()) (by simp [hent])
        exact Option.some.inj (h1.symm.trans hwr)
      refine QE_of_lane hd hpre he hE hl' hj' hpos hent hc hacc
        (hread ⟨l, hl'⟩ ⟨j, hj'⟩ hent hc)
        ⟨fun h => absurd h (by simp [hrw]), fun _ => ⟨pr.get2 ⟨l, hl'⟩ ⟨j, hj'⟩, ?_, ?_⟩⟩
      · have h := hpr (⟨l, hl'⟩, ⟨j, hj'⟩, ())
        rw [show ((mw.unsqueeze1.bcastCols d.BN).get (⟨l, hl'⟩, ⟨j, hj'⟩, ())) =
          Wv d init (entryOf d init (pmN * d.BM + l)).toNat from hmwl] at h
        exact h
      · have h := hcc (⟨l, hl'⟩, ⟨j, hj'⟩, ())
        rw [FloatV.cvtWith_rn] at h
        exact h
  · have hrw' : d.rw = false := by simpa using hrw
    rw [ite_eq_right hrw]
    refine safe_cvt (g := .bfloat16) hrnd fun cc hcc => ?_
    refine safe_last (safe_storeC hd hpre hpn hpnb hact hl cc (Set.Subset.refl _)
      fun m' hread hframe => ?_)
    refine safe_ret ?_
    intro l j hl' hj' hpos hent hc
    refine QE_of_lane hd hpre he hE hl' hj' hpos hent hc hacc
      (hread ⟨l, hl'⟩ ⟨j, hj'⟩ hent hc) ⟨fun _ => ?_, fun h => absurd h hrw⟩
    have h := hcc (⟨l, hl'⟩, ⟨j, hj'⟩, ())
    rw [FloatV.cvtWith_rn] at h
    exact h

end Claims.FusedMoe
