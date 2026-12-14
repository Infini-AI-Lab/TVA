import Claim
import TVA.Proof
import Proof.Basic
import Proof.Arith
import Proof.Off
import Proof.Foot
import Proof.Lane
import Proof.Tol
import Proof.Step
import Proof.Bridge

/-!
# The `K`-loop of one program: its trips keep the invariant, the final accumulator is rounded to `float16` and stored, and the store's footprint is the program's tile of `c`.
-/

open TVA

namespace Claims.BlockScaledMxfp8

/-! ## The descriptor's offsets -/

theorem cDesc_offsets {d : Inst} {i : Fin (launch d).size} {am bn : I32}
    (ham : am.toInt = (((i : Nat) % gridM d) * 128 : Nat))
    (hbn : bn.toInt = (((i : Nat) / gridM d) * 256 : Nat)) :
    (([am, bn] : List I32).map IntV.toInt) = laneOffs d i := by
  simp only [laneOffs, List.map_cons, List.map_nil, ham, hbn]

/-- The coordinates of lane `l` of the store are the tile's row and column. -/
theorem cDesc_coord_offs {d : Inst} {i : Fin (launch d).size} {am bn : I32}
    (ham : am.toInt = (((i : Nat) % gridM d) * 128 : Nat))
    (hbn : bn.toInt = (((i : Nat) / gridM d) * 256 : Nat)) (l : Idx [128, 256]) :
    TensorDesc.coord (([am, bn] : List I32).map IntV.toInt) l = laneCoord d i l := by
  funext k
  simp only [laneCoord, laneOffs, List.map_cons, List.map_nil, ham, hbn]

/-- A lane of the store is in bounds exactly when `laneMask` says so. -/
theorem cDesc_inbAt_offs {d : Inst} {i : Fin (launch d).size} {am bn : I32}
    (ham : am.toInt = (((i : Nat) % gridM d) * 128 : Nat))
    (hbn : bn.toInt = (((i : Nat) / gridM d) * 256 : Nat)) (l : Idx [128, 256]) :
    (cDesc d).inbAt (TensorDesc.coord (([am, bn] : List I32).map IntV.toInt) l) =
      laneMask d i l := by
  rw [cDesc_coord_offs ham hbn, cDesc_laneMask]

/-- The element of `c` that a lane of the store addresses is `laneIdx`. -/
theorem cDesc_elemAt_offs {d : Inst} {i : Fin (launch d).size} {am bn : I32}
    (ham : am.toInt = (((i : Nat) % gridM d) * 128 : Nat))
    (hbn : bn.toInt = (((i : Nat) / gridM d) * 256 : Nat)) (l : Idx [128, 256]) :
    ((cDesc d).elemAt (TensorDesc.coord (([am, bn] : List I32).map IntV.toInt) l)).toNat =
      laneIdx d i l := by
  rw [cDesc_coord_offs ham hbn, elemAt_cDesc, Int.toNat_natCast]

/-- An in-bounds lane of the store addresses an element below the length of `c`. -/
theorem cDesc_hin {d : Inst} (hd : d.ok) (i : Fin (launch d).size) {am bn : I32}
    (ham : am.toInt = (((i : Nat) % gridM d) * 128 : Nat))
    (hbn : bn.toInt = (((i : Nat) / gridM d) * 256 : Nat)) (l : Idx [128, 256])
    (hl : laneMask d i l = true) :
    ((cDesc d).elemAt (TensorDesc.coord (([am, bn] : List I32).map IntV.toInt) l)).toNat <
      d.c.len := by
  rw [cDesc_elemAt_offs ham hbn]
  obtain ⟨hrow, hcol⟩ := laneMask_bounds hl
  have h := off_mul_add_lt_mul hrow hcol
  have hlen : d.M * d.N ≤ d.c.len := c_len hd
  unfold laneIdx
  omega

/-- The elements of `c` a store at the offsets `[am, bn]` touches. -/
def storeSet (d : Inst) (am bn : I32) : Set Nat :=
  Buf.img (fun l : Idx [128, 256] =>
      ((cDesc d).elemAt (TensorDesc.coord (([am, bn] : List I32).map IntV.toInt) l)).toNat)
    (fun l : Idx [128, 256] =>
      (cDesc d).inbAt (TensorDesc.coord (([am, bn] : List I32).map IntV.toInt) l))

/-- The bytes of `c` a store at the offsets `[am, bn]` touches. -/
def storeBytes (d : Inst) (am bn : I32) : Set Int := d.c.elems (storeSet d am bn)

/-- The elements the store writes are the tile's `storeSet`. -/
theorem storeSet_eq {d : Inst} {i : Fin (launch d).size} {am bn : I32}
    (ham : am.toInt = (((i : Nat) % gridM d) * 128 : Nat))
    (hbn : bn.toInt = (((i : Nat) / gridM d) * 256 : Nat)) :
    storeSet d am bn = cImg d i := by
  unfold storeSet cImg
  simp only [cDesc_elemAt_offs ham hbn, cDesc_inbAt_offs ham hbn]

/-- The bytes the store writes are the footprint `W` of the program. -/
theorem storeBytes_eq {d : Inst} {i : Fin (launch d).size} {am bn : I32}
    (ham : am.toInt = (((i : Nat) % gridM d) * 128 : Nat))
    (hbn : bn.toInt = (((i : Nat) / gridM d) * 256 : Nat)) :
    storeBytes d am bn = W d i := by
  unfold storeBytes W
  rw [storeSet_eq ham hbn]

/-! ## The initial accumulator -/

theorem zeros_get (l : Idx [128, 256]) :
    (tl.zeros [128, 256] .f32).get l = (FloatV.ofPat 0 : F32) := rfl

/-- Every element of the initial accumulator is finite. -/
theorem zeros_isFinite (l : Idx [128, 256]) :
    ((tl.zeros [128, 256] .f32).get l).isFinite = true := by
  rw [zeros_get l, FloatV.isFinite_ofPat (Nat.two_pow_pos _)]
  exact Format.isFinite_zero Format.binary32_regular

/-- Every element of the initial accumulator is `0`. -/
theorem zeros_toRat (l : Idx [128, 256]) :
    ((tl.zeros [128, 256] .f32).get l).toRat = 0 := by
  rw [zeros_get l, FloatV.toRat_ofPat (Nat.two_pow_pos _)]
  exact Format.toRat_of_isZero (by decide)

/-- The partial sum of `0` steps is `0`. -/
theorem partSum_zero (p : Nat → ℚ) : partSumQ p 0 = 0 := by simp [partSumQ]

/-- The tolerance after `0` steps is `0`. -/
theorem tol_zero (p : Nat → ℚ) : tolQ p 0 = 0 := rfl

/-! ## The epilogue -/

/-- **The store of the program's tile**: the converted accumulator `r` of the loop, stored at the
program's offsets, is safe and leaves the claim's per-lane guarantee. -/
theorem epilogue_store (P : Platform) {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init)
    (i : Fin (launch d).size) {acc : Tensor [128, 256] F32} {am bn : I32}
    (hacc : ∀ l : Idx [128, 256], laneMask d i l = true →
      (acc.get l).isFinite = true ∧
        |(acc.get l).toRat - partSumQ (prods d init (laneRow d i l) (laneCol d i l)) (d.K / 128)| ≤
          tolQ (prods d init (laneRow d i l) (laneCol d i l)) (d.K / 128))
    (ham : am.toInt = (((i : Nat) % gridM d) * 128 : Nat))
    (hbn : bn.toInt = (((i : Nat) / gridM d) * 256 : Nat))
    {r : Tensor [128, 256] F16}
    (hr : ∀ l : Idx [128, 256], FloatV.NaNEq (FloatV.cvtWith .rn (acc.get l)) (r.get l)) :
    Safe ((launch d).env P) (R d i) (W d i) (fun _ m => Q d init i m) init
      (tl.desc_store (cDesc d) [am, bn] r) := by
  have hrr := reads_readers hd hpre
  have hinj : ∀ l l' : Idx [128, 256],
      (cDesc d).inbAt (TensorDesc.coord (([am, bn] : List I32).map IntV.toInt) l) = true →
      (cDesc d).inbAt (TensorDesc.coord (([am, bn] : List I32).map IntV.toInt) l') = true →
      ((cDesc d).elemAt (TensorDesc.coord (([am, bn] : List I32).map IntV.toInt) l)).toNat =
        ((cDesc d).elemAt (TensorDesc.coord (([am, bn] : List I32).map IntV.toInt) l')).toNat →
      l = l' := by
    intro l l' hl hl' he
    rw [cDesc_inbAt_offs ham hbn] at hl
    rw [cDesc_inbAt_offs ham hbn] at hl'
    rw [cDesc_elemAt_offs ham hbn, cDesc_elemAt_offs ham hbn] at he
    exact laneIdx_inj hd hl hl' he
  have hin : ∀ l : Idx [128, 256],
      (cDesc d).inbAt (TensorDesc.coord (([am, bn] : List I32).map IntV.toInt) l) = true →
      ((cDesc d).elemAt (TensorDesc.coord (([am, bn] : List I32).map IntV.toInt) l)).toNat <
        d.c.len := by
    intro l hl
    rw [cDesc_inbAt_offs ham hbn] at hl
    exact cDesc_hin hd i ham hbn l hl
  have hW' : d.c.elems (Buf.img
      (fun l : Idx [128, 256] =>
        ((cDesc d).elemAt (TensorDesc.coord (([am, bn] : List I32).map IntV.toInt) l)).toNat)
      (fun l : Idx [128, 256] =>
        (cDesc d).inbAt (TensorDesc.coord (([am, bn] : List I32).map IntV.toInt) l))) ⊆ W d i := by
    show storeBytes d am bn ⊆ W d i
    rw [storeBytes_eq ham hbn]
  simpa only [Prog.bind_eq, Prog.bind_ret] using
    (safe_desc_store (b := d.c) (bs := [128, 256]) (D := cDesc d) (offsets := [am, bn])
      (vals := r) (k := Prog.ret) (Q := fun _ m => Q d init i m) (E := (launch d).env P)
      (R := R d i) rfl
      (by rw [cDesc_offsets ham hbn]; exact cDesc_access hd i)
      hin hinj hpre.2.2.2.2.1 hW'
      (fun m' hread _hout _hnone => Safe.ret (by
        intro l hl
        have hreadl : m'.read .f16 (d.c.ptr ((laneIdx d i l : Nat) : Int)).addr =
            some (r.get l) := by
          have h := hread l (by
            show (cDesc d).inbAt (TensorDesc.coord (([am, bn] : List I32).map IntV.toInt) l) = true
            rw [cDesc_inbAt_offs ham hbn]; exact hl)
          simpa only [cDesc_elemAt_offs ham hbn] using h
        obtain ⟨hMrow, hNcol⟩ := laneMask_bounds hl
        have hfin := (hacc l hl).1
        have hinv := (hacc l hl).2
        have hvQ := acc_ref_bound hd hinv
        have hcvt : FloatV.NaNEq (FloatV.cvt (acc.get l)) (r.get l) := by
          simpa only [FloatV.cvtWith_rn] using hr l
        refine ⟨r.get l, by simpa only [laneIdx, cIdx] using hreadl, acc.get l, ⟨⟨hfin, hfin, ?_⟩, hcvt.symm⟩, ?_⟩
        · rw [ref_cast hd hrr hMrow hNcol, vTol_cast hd hrr hMrow hNcol]
          have h2 : |(acc.get l).toRat - dotSumQ (prods d init (laneRow d i l) (laneCol d i l)) d.K| ≤
              2 ^ (-14 : ℤ) * stepMagQ (prods d init (laneRow d i l) (laneCol d i l)) (d.K / 128) +
                2 ^ (-108 : ℤ) := hvQ
          have h3 := (Rat.cast_le (K := ℝ)).2 h2
          push_cast at h3 ⊢
          exact h3
        · intro hroom
          rw [ref_cast hd hrr hMrow hNcol, tolOut_cast hd hrr hMrow hNcol] at hroom
          have hroomQ : |dotSumQ (prods d init (laneRow d i l) (laneCol d i l)) d.K| +
              tolQ (prods d init (laneRow d i l) (laneCol d i l)) (d.K / 128) ≤
              Format.binary16.maxVal := by
            have h := hroom
            rw [← Rat.cast_abs, ← Rat.cast_add] at h
            exact_mod_cast h
          have hv : |(acc.get l).toRat - partSumQ (prods d init (laneRow d i l) (laneCol d i l)) (d.K / 128)| ≤
              tolQ (prods d init (laneRow d i l) (laneCol d i l)) (d.K / 128) := hinv
          have hv' : |(acc.get l).toRat - dotSumQ (prods d init (laneRow d i l) (laneCol d i l)) d.K| ≤
              tolQ (prods d init (laneRow d i l) (laneCol d i l)) (d.K / 128) := by
            rw [← partSum_ref hd]; exact hv
          obtain ⟨hcfin, hcb⟩ := cvt_bound (prods d init (laneRow d i l) (laneCol d i l))
            (T := d.K / 128) (divK_le hd) hfin hv' hcvt hroomQ
          refine ⟨hcfin, hcfin, ?_⟩
          rw [ref_cast hd hrr hMrow hNcol, cTol_cast hd hrr hMrow hNcol]
          have h3 := (Rat.cast_le (K := ℝ)).2 hcb
          push_cast at h3 ⊢
          exact h3)))

end Claims.BlockScaledMxfp8
