import Proof.Body

/-!
# `layer_norm_fwd_bf16`: the proof

1. Program `i` handles rows `32 i … 32 i + 31`. Its footprints are `R` (the bytes of `x`, `residual`,
   `weight`, `bias` it reads) and `W` (the bytes of `res_out`, `mean`, `rstd`, `y` of those rows).
2. `safe_program` walks the kernel body once, line by line: the `float32` sum, `mean`, `rstd` and
   `y` of each row are computed from the lanes, and the row's results meet their tolerances
   (`Proof.Tol*`, `Proof.Y*`), with the device facts for `/`, `sqrt` and the depth of a `tl.sum`.
3. Different programs write different bytes, and none writes what any reads (`R_disjoint_W`,
   `W_disjoint_W`).
4. `correct_of_safe` combines the programs into `Post`.
-/
namespace Claims.LayerNormFwd

open TVA

/-- **The claim.** Each program is safe on its own rows (`safe_program`); the footprints of distinct
programs are disjoint, and the rows' results give `Post`. -/
theorem main : claim.Holds := by
  intro P hP d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  obtain ⟨hvx, hvres, hvw, hvb, hvy, hvresout, hvmean, hvrstd, xf, rf, wf, bf, hxr, hrr, hwr, hbr,
    hass⟩ := hpre
  refine correct_of_safe (fun i => R d i) (fun i => W d i) (fun i m => Q d xf rf wf bf i m)
    (launch_valid hd)
    (fun i => safe_program hd hvx hvres hvw hvb hvy hvresout hvmean hvrstd hxr hrr hwr hbr hass P
      (hP.divTotal _) (hP.mathTotal _ _) hP.sqrtF32 hP.divFull hP.sumDepth i)
    (fun i j hij => Disjoint.union_right (Disjoint.symm (R_disjoint_W hd j i))
      (W_disjoint_W hd (fun h => hij (Fin.ext h))))
    (fun i => R_disjoint_W hd i i) ?_
  intro fin hloc hfr
  have hrow : ∀ t, t < d.T → RowDone d xf rf wf bf fin t := by
    intro t ht
    have hp : t / 32 < (launch d).size := by
      rw [launch_size d]
      exact div32_lt hd ht
    obtain ⟨m, hQ, hagree⟩ := hloc ⟨t / 32, hp⟩
    exact rowDone_congr ht rfl hagree (hQ t ht rfl)
  -- the final values of the outputs, read from `fin`
  let yv : Nat → Nat → BF16 := fun t j =>
    (fin.read .bf16 (d.y.ptr (yIdx d t j)).addr).getD (FloatV.ofPat 0)
  let ov : Nat → Nat → BF16 := fun t j =>
    (fin.read .bf16 (d.res_out.ptr (res_outIdx d t j)).addr).getD (FloatV.ofPat 0)
  let mv : Nat → F32 := fun t => (fin.read .f32 (d.mean.ptr (meanIdx d t)).addr).getD (FloatV.ofPat 0)
  let rv : Nat → F32 := fun t => (fin.read .f32 (d.rstd.ptr (rstdIdx d t)).addr).getD (FloatV.ofPat 0)
  have hov : d.hasRes = true → ∀ t, t < d.T → ∀ j, j < d.D →
      fin.read .bf16 (d.res_out.ptr (res_outIdx d t j)).addr = some (ov t j) ∧
      ov t j = ((FloatV.add ((xf t j).cvt : F32) ((rf t j).cvt : F32)).cvt : BF16) := by
    intro hr t ht j hj
    have h1 : fin.read .bf16 (d.res_out.ptr (res_outIdx d t j)).addr
        = some ((FloatV.add ((xf t j).cvt : F32) ((rf t j).cvt : F32)).cvt : BF16) :=
      (hrow t ht).1 hr j hj
    have h2 : ov t j = ((FloatV.add ((xf t j).cvt : F32) ((rf t j).cvt : F32)).cvt : BF16) := by
      show (fin.read .bf16 (d.res_out.ptr (res_outIdx d t j)).addr).getD _ = _
      rw [h1]; rfl
    exact ⟨by rw [h1, h2], h2⟩
  have hmv : ∀ t, t < d.T → fin.read .f32 (d.mean.ptr (meanIdx d t)).addr = some (mv t) ∧
      (mv t).isFinite = true ∧ |(mv t).toReal - meanRef d xf rf t| ≤ meanTol d xf rf t := by
    intro t ht
    obtain ⟨c, hc, hf, hb⟩ := (hrow t ht).2.1
    have h1 : fin.read .f32 (d.mean.ptr (meanIdx d t)).addr = some c := hc
    have h2 : mv t = c := by
      show (fin.read .f32 (d.mean.ptr (meanIdx d t)).addr).getD _ = c
      rw [h1]; rfl
    rw [h2]; exact ⟨h1, hf, hb⟩
  have hrv : ∀ t, t < d.T → fin.read .f32 (d.rstd.ptr (rstdIdx d t)).addr = some (rv t) ∧
      (rv t).isFinite = true ∧ |(rv t).toReal - rstdRef d xf rf t| ≤ rstdTol d xf rf t := by
    intro t ht
    obtain ⟨c, hc, hf, hb⟩ := (hrow t ht).2.2.1
    have h1 : fin.read .f32 (d.rstd.ptr (rstdIdx d t)).addr = some c := hc
    have h2 : rv t = c := by
      show (fin.read .f32 (d.rstd.ptr (rstdIdx d t)).addr).getD _ = c
      rw [h1]; rfl
    rw [h2]; exact ⟨h1, hf, hb⟩
  have hyv : ∀ t, t < d.T → ∀ j, j < d.D →
      fin.read .bf16 (d.y.ptr (yIdx d t j)).addr = some (yv t j) ∧
      (yv t j).isFinite = true ∧
        |(yv t j).toReal - yRef d xf rf wf bf t j| ≤ yTol d xf rf wf bf t j := by
    intro t ht j hj
    obtain ⟨c, hc, hf, hb⟩ := (hrow t ht).2.2.2 j hj
    have h1 : fin.read .bf16 (d.y.ptr (yIdx d t j)).addr = some c := hc
    have h2 : yv t j = c := by
      show (fin.read .bf16 (d.y.ptr (yIdx d t j)).addr).getD _ = c
      rw [h1]; rfl
    rw [h2]; exact ⟨h1, hf, hb⟩
  refine ⟨xf, rf, wf, bf, yv, ov, mv, rv, hxr, hrr, hwr, hbr,
    fun t j ht hj => (hyv t ht j hj).1, fun hr t j ht hj => (hov hr t ht j hj).1,
    fun t ht => (hmv t ht).1, fun t ht => (hrv t ht).1,
    ⟨fun hr t ht j hj => (hov hr t ht j hj).2, fun t ht => ?_, fun t ht => ?_,
      fun t ht j hj => ?_⟩,
    fun z hz => hfr z fun i hzi => hz (W_sub_out d i hzi)⟩
  · exact ⟨(hmv t ht).2.1, ok_meanRef hass ht, ok_meanTol hass ht, (hmv t ht).2.2⟩
  · exact ⟨(hrv t ht).2.1, ok_rstdRef hass ht hd, ok_rstdTol hass ht hd, (hrv t ht).2.2⟩
  · exact ⟨(hyv t ht j hj).2.1, ok_yRef hass ht hj hd, ok_yTol hass ht hj hd, (hyv t ht j hj).2.2⟩

end Claims.LayerNormFwd
