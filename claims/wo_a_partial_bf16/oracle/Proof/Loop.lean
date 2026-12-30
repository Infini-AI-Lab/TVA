import Proof.Lanes
import Proof.Numeric

/-!
# The loop of lines 56–62

Trip `t` of `for i in range(4)` loads the `16 × 128` tile of `x` at `k = 512·s + 128·t + q` (rows
`m ≥ M` masked) and the `128 × 64` tile of `w`, and adds `tl.dot(x, w)` into the accumulator
(`tl.dot_add`: folded into the dot or not). The invariant `inv` says, for each row `r < M` and
column `j`: the memory is `init`, and for finite row values with room the accumulator element is
finite, within `DotLoop.bound rho alpha t` of the exact sum of the first `128·t` products, and at
most `2^121` in magnitude. A row `r ≥ M` is not constrained: it is never stored.
-/

namespace Claims.WoAPartial

open TVA

set_option maxHeartbeats 1600000

/-- **The loop invariant** after `t` trips, for the program of group `g`, part `s` and tile `tl0`. -/
def inv (d : Inst) (init : Mem) (g s tl0 : Nat) : Nat → Tensor [16, 64] F32 → Mem → Prop :=
  fun t acc m => m = init ∧
    ∀ (r : Fin 16) (j : Fin 64), r.val < d.M → ∀ va vb : Nat → BF16,
      (∀ k, k < 512 → init.read .bf16 (d.x.ptr (xIdx d r g (512 * s + k) : Int)).addr = some (va k) ∧
        (va k).isFinite = true) →
      (∀ k, k < 512 → init.read .bf16 (d.w.ptr (wIdx d g (tl0 * 64 + j) (512 * s + k) : Int)).addr =
        some (vb k) ∧ (vb k).isFinite = true) →
      dotMag va vb 512 ≤ 2 ^ 120 →
      (acc.get2 r j).isFinite = true ∧
      |(acc.get2 r j).toRat - dotSum va vb (128 * t)| ≤ DotLoop.bound rho alpha t (dotMag va vb (128 * t)) ∧
      |(acc.get2 r j).toRat| ≤ 2 ^ 121

/-- `DType.val?` of a `bfloat16`. -/
theorem val?_bf16 {x : BF16} {v : ℚ} :
    DType.val? .bf16 x = some v ↔ x.isFinite = true ∧ x.toRat = v := by
  show (if x.isFinite = true then some x.toRat else none) = some v ↔ _
  split_ifs with h
  · simp [h]
  · simp [h]

/-- The `float32` `+0` has the value `0`. -/
theorem f32_zero_val : DType.val? .f32 (FloatV.ofPat 0) = some 0 := by
  show (if (FloatV.ofPat 0 : F32).isFinite = true then some (FloatV.ofPat 0 : F32).toRat else none) = some 0
  rw [FloatV.isFinite_zero_f32, FloatV.toRat_ofPat_zero]
  rfl

/-- **The invariant before the loop**: the accumulator `tl.zeros` is `+0`. -/
theorem inv_zero (d : Inst) (init : Mem) (g s tl0 : Nat) :
    inv d init g s tl0 0 (tl.zeros [16, 64] .f32) init := by
  refine ⟨rfl, fun r j _ va vb _ _ _ => ?_⟩
  have h0 : (tl.zeros [16, 64] .f32).get2 r j = (FloatV.ofPat 0 : F32) := rfl
  rw [h0, FloatV.toRat_ofPat_zero]
  refine ⟨FloatV.isFinite_zero_f32, ?_, by norm_num⟩
  simp [dotSum, DotLoop.bound]

/-- **One trip of the loop** keeps the invariant: the two loads read `x` and `w` (within `R`), and
`DotLift.dotAdd_step` (`Device.DotBF16`) with `DotLoop.accum_step` carries the bound. -/
theorem step_safe {P : Platform} {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (hP : Device P)
    {g s tl0 : Nat} {grp : I32} {nn : Tensor [64] I32} {kk : Tensor [128] I32}
    (hg : grp.toInt = (g : Int)) (hg2 : g < 2)
    (hn : ∀ j : Fin 64, (nn.get1 j).toInt = ((tl0 * 64 + j.val : Nat) : Int)) (htl : tl0 < 16)
    (hk : ∀ q : Fin 128, (kk.get1 q).toInt = ((512 * s + q.val : Nat) : Int)) (hs : s < 8)
    (t : Nat) (ht : t < 4) {acc : Tensor [16, 64] F32} {m₁ : Mem}
    (hinv : inv d init g s tl0 t acc m₁) :
    Safe ((launch d).env P) (R d) ∅ (fun acc' m₂ => inv d init g s tl0 (t + 1) acc' m₂) m₁
      (Translated.Claims.WoAPartial.gen_wo_a_partial_L56 (d.x.ptr 0) (d.w.ptr 0) d.M d.SX grp
        (tl.arange 0 16) nn kk
        (IntV.ofInt ((IntV.ofInt 0 : I32).toInt + (t : Int) * (IntV.ofInt 1 : I32).toInt)) acc) := by
  obtain ⟨rfl, hnum⟩ := hinv
  have hit := trip_toInt ht
  simp only [Translated.Claims.WoAPartial.gen_wo_a_partial_L56]
  refine safe_convert (fun _ => ⟨FloatV.ofRat 0, Or.inl rfl⟩) fun z _ => ?_
  refine safe_load_buf d.x
    (g := fun idx : Idx [16, 128] => xIdx d idx.1 g (512 * s + (128 * t + idx.2.1.val)))
    (en := fun idx : Idx [16, 128] => decide (idx.1.val < d.M))
    (Buf.addrs_of_get d.x (fun idx => xmask_get hd idx.1 idx.2.1)
      (fun idx hen => xptr_get hd hg hg2 hk hs hit ht idx.1 idx.2.1 (by simpa using hen)))
    (fun idx hen => hd.x_fits _ _ _ (by simpa using hen) hg2 (by have := idx.2.1.isLt; omega))
    hpre.1 ?_ fun xv hxv _ => ?_
  · refine (d.x.elems_mono ?_).trans Set.subset_union_left
    rintro e ⟨idx, hen, rfl⟩
    exact ⟨idx.1, g, _, by simpa using hen, hg2, by have := idx.2.1.isLt; omega, rfl⟩
  refine safe_load_buf d.w
    (g := fun idx : Idx [128, 64] => wIdx d g (tl0 * 64 + idx.2.1.val) (512 * s + (128 * t + idx.1.val)))
    (en := fun _ => true)
    (Buf.addrs_of_get_all d.w (fun idx => wptr_get d hg hg2 hn htl hk hs hit ht idx.1 idx.2.1))
    (fun idx _ => hd.w_fits _ _ _ hg2 (by have := idx.2.1.isLt; omega) (by have := idx.1.isLt; omega))
    hpre.2.1 ?_ fun wv hwv _ => ?_
  · refine (d.w.elems_mono ?_).trans Set.subset_union_right
    rintro e ⟨idx, -, rfl⟩
    exact ⟨g, _, _, hg2, by have := idx.2.1.isLt; omega, by have := idx.1.isLt; omega, rfl⟩
  refine safe_last ?_
  refine safe_dot_add (cfg := cfg) (hP.dotTotal cfg xv wv acc) fun acc' hacc => ?_
  refine Safe.ret ⟨rfl, fun r j hr va vb hva hvb hmag => ?_⟩
  have hvaS : ∀ k : Fin 128, DType.val? .bf16 (xv.get2 r k) = some ((blk t va k.val).toRat) := by
    intro k
    have hk' : 128 * t + k.val < 512 := by have := k.isLt; omega
    have hread := hxv (r, k, ()) (by simpa using hr)
    have hval : xv.get2 r k = va (128 * t + k.val) :=
      Option.some.inj (hread.symm.trans (hva _ hk').1)
    rw [val?_bf16, hval]
    exact ⟨(hva _ hk').2, rfl⟩
  have hvbS : ∀ k : Fin 128, DType.val? .bf16 (wv.get2 k j) = some ((blk t vb k.val).toRat) := by
    intro k
    have hk' : 128 * t + k.val < 512 := by have := k.isLt; omega
    have hread := hwv (k, j, ()) rfl
    have hval : wv.get2 k j = vb (128 * t + k.val) :=
      Option.some.inj (hread.symm.trans (hvb _ hk').1)
    rw [val?_bf16, hval]
    exact ⟨(hvb _ hk').2, rfl⟩
  obtain ⟨hc, he0, hcb⟩ := hnum r j hr va vb hva hvb hmag
  have hmag1 : dotMag va vb (128 * (t + 1)) ≤ 2 ^ 120 :=
    (dotMag_mono (by omega)).trans hmag
  have hA : dotMag (blk t va) (blk t vb) 128 ≤ 2 ^ 120 := by
    have := dotMag_succ va vb t
    have := dotMag_nonneg va vb (128 * t)
    linarith
  have hroom := room_le (vc := (acc.get2 r j).toRat)
    (A := ∑ k : Fin 128, Device.liftMag .bf16 (blk t va k.val).toRat * Device.liftMag .bf16 (blk t vb k.val).toRat)
    hcb (by rw [sum_fin_dotMag]; exact hA)
  have hz0 : DType.val? .f32 ((Tensor.full (cfg.acc.ofBits 0) : Tensor [16, 64] F32).get2 r j) = some 0 :=
    f32_zero_val
  have hstep := DotLift.dotAdd_step (hP.dotBF16 .tf32) rel_nonneg abs_nonneg' hacc r j hz0 hvaS hvbS hc hroom
  have he : |(acc'.get2 r j).toRat - ((acc.get2 r j).toRat + dotSum (blk t va) (blk t vb) 128)| ≤
      rho * (|(acc.get2 r j).toRat| + dotMag (blk t va) (blk t vb) 128) + alpha := by
    have h := hstep.2
    rw [sum_fin_dotSum, sum_fin_dotMag] at h
    exact h
  have h2 := DotLoop.accum_step rho_nonneg alpha_nonneg (abs_dotSum_le va vb (128 * t))
    (abs_dotSum_le (blk t va) (blk t vb) 128) he0 he
  rw [← dotSum_succ, ← dotMag_succ] at h2
  have hb := bound_small (t := t + 1) (by omega) (dotMag_nonneg va vb (128 * (t + 1)))
  have hds := abs_dotSum_le va vb (128 * (t + 1))
  have htri := abs_sub_abs_le_abs_sub (acc'.get2 r j).toRat (dotSum va vb (128 * (t + 1)))
  have hds' : |dotSum va vb (128 * (t + 1))| ≤ 2 ^ 120 := hds.trans hmag1
  have hb' : DotLoop.bound rho alpha (t + 1) (dotMag va vb (128 * (t + 1))) ≤ 1 / 2 ^ 10 * 2 ^ 120 + 1 / 2 ^ 110 := by
    have := mul_le_mul_of_nonneg_left hmag1 (by norm_num : (0 : ℚ) ≤ 1 / 2 ^ 10)
    linarith
  have h2' := h2
  have : (1 : ℚ) / 2 ^ 10 * 2 ^ 120 + 1 / 2 ^ 110 + 2 ^ 120 ≤ 2 ^ 121 := by norm_num
  have key : |(acc'.get2 r j).toRat| ≤ 2 ^ 121 := by linarith
  exact ⟨hstep.1, h2, key⟩

end Claims.WoAPartial
