import Claim
import TVA.Proof
import Proof.Footprints

/-!
# The proof of `layer_norm_fwd_f16`

One program of the grid `(M,)` normalises one row; the proof shows each program `Safe` by itself
and composes them with `correct_of_safe`.

1. `Proof.Row`, `Proof.Mean`, `Proof.VarChain`, `Proof.SumSq`, `Proof.SStage`, `Proof.RstdStage`,
   `Proof.ZStage`: the numerics, on plain reals. A `RowP` is one row's values; the mean, the
   variance, the input of `tl.sqrt`, `rstd`, the standardised value and the output are each bounded
   in turn (the rounding errors of the sums, the divisions, the fusable subtractions and `var + eps`
   against the claim's tolerances).
2. `Proof.Glue`, `Proof.OutLane`: the float operations of the model (`AddRel`, `NaNEq`; the device
   facts for `/` and `tl.sqrt` through the kit's `Device.DivFull.apply`, `Device.SqrtF32.apply`) as
   bounds on real values; `out_lane` is one output element.
3. `Proof.Lanes`, `Proof.LoadX`, `Proof.Walk1`, `Proof.Walk2`, `Proof.Walk3`, `Proof.Stores`,
   `Proof.Program`: program `t` walked line by line (`safe_program`): the mean, `rstd`, the two
   stores and the output loop; it reads inside `R d t`, writes inside `W d t`, and ends with
   `RowDone`.
4. `Proof.Footprints` and `main`: the programs' footprints are disjoint, and every row's `RowDone`
   gives `Post`.
-/

namespace Claims.LayerNormFwdF16

open TVA

/-- `RowDone` depends only on the bytes the program writes. -/
theorem rowDone_congr {d : Inst} {init : Mem} {hpre : Pre d init} {m fin : Mem} {t : Nat}
    (ht : t < d.M) (hfin : ∀ z ∈ W d t, fin z = m z) (h : RowDone d hpre m t) :
    RowDone d hpre fin t := by
  obtain ⟨⟨c1, hc1, hf1, hb1⟩, ⟨c2, hc2, hf2, hb2⟩, hy⟩ := h
  refine ⟨⟨c1, ?_, hf1, hb1⟩, ⟨c2, ?_, hf2, hb2⟩, fun j hj => ?_⟩
  · rw [← hc1]
    exact Mem.read_congr fun z hz => hfin z (Or.inl (Or.inr (mean_span_sub ht hz)))
  · rw [← hc2]
    exact Mem.read_congr fun z hz => hfin z (Or.inr (rstd_span_sub hz))
  · obtain ⟨c, hc, hcf, hcb⟩ := hy j hj
    refine ⟨c, ?_, hcf, hcb⟩
    rw [← hc]
    exact Mem.read_congr fun z hz =>
      hfin z (Or.inl (Or.inl (d.y.span_sub_elems (S := rowEls d t) (j := idx d t j) ⟨j, hj, rfl⟩ hz)))

/-- **The claim.** Each program is safe on its own row (`safe_program`); the footprints of distinct
programs are disjoint, and the rows' results give `Post`. -/
theorem main : claim.Holds := by
  intro P hP d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  have hsize : (launch d).size = d.M := by simp [launch, Launch.grid1, Launch.size]
  have hM31 : d.M < 2 ^ 31 := by have := hd.m_ctx; omega
  refine correct_of_safe (fun i => R d i) (fun i => W d i) (fun i m => RowDone d hpre m i) ?_
    (fun i => ?_) ?_ ?_ ?_
  · exact Launch.valid_grid1 hd.grid_x hd.blocks
  · have hi : (i : Nat) < d.M := hsize ▸ i.isLt
    refine safe_program hd hpre hi _ hP _ ?_
    simp only [Launch.ctx, launch, Launch.grid1]
    exact Nat.mod_eq_of_lt hi
  · intro i j hij
    have hi : (i : Nat) < d.M := hsize ▸ i.isLt
    have hj : (j : Nat) < d.M := hsize ▸ j.isLt
    exact Disjoint.union_right (W_disjoint_R hd hi hj)
      (W_disjoint_W hd hi hj fun h => hij (Fin.ext h))
  · intro i
    exact R_disjoint_W hd (hsize ▸ i.isLt)
  · intro fin hloc hfr
    have hrow : ∀ t, t < d.M → RowDone d hpre fin t := by
      intro t ht
      obtain ⟨m, hQ, hagree⟩ := hloc ⟨t, hsize ▸ ht⟩
      exact rowDone_congr ht (fun z hz => hagree z (Or.inr hz)) hQ
    -- the final values of the outputs, read from `fin`
    let yv : Nat → Nat → F16 := fun t j =>
      (fin.read .f16 (d.y.ptr (yIdx d t j)).addr).getD (FloatV.ofPat 0)
    let mv : Nat → F32 := fun t => (fin.read .f32 (d.mean.ptr (meanIdx d t)).addr).getD (FloatV.ofPat 0)
    let rv : Nat → F32 := fun t => (fin.read .f32 (d.rstd.ptr (rstdIdx d t)).addr).getD (FloatV.ofPat 0)
    have hmv : ∀ t, t < d.M → fin.read .f32 (d.mean.ptr (meanIdx d t)).addr = some (mv t) ∧
        (mv t).isFinite = true ∧ |(mv t).toReal - meanRef d (xf hpre) t| ≤ meanTol d (xf hpre) t := by
      intro t ht
      obtain ⟨c, hc, hf, hb⟩ := (hrow t ht).1
      have h1 : fin.read .f32 (d.mean.ptr (meanIdx d t)).addr = some c := hc
      have h2 : mv t = c := by show (fin.read .f32 (d.mean.ptr (meanIdx d t)).addr).getD _ = c; rw [h1]; rfl
      rw [h2]; exact ⟨h1, hf, hb⟩
    have hrv : ∀ t, t < d.M → fin.read .f32 (d.rstd.ptr (rstdIdx d t)).addr = some (rv t) ∧
        (rv t).isFinite = true ∧ |(rv t).toReal - rstdRef d (xf hpre) t| ≤ rstdTol d (xf hpre) t := by
      intro t ht
      obtain ⟨c, hc, hf, hb⟩ := (hrow t ht).2.1
      have h1 : fin.read .f32 (d.rstd.ptr (rstdIdx d t)).addr = some c := hc
      have h2 : rv t = c := by show (fin.read .f32 (d.rstd.ptr (rstdIdx d t)).addr).getD _ = c; rw [h1]; rfl
      rw [h2]; exact ⟨h1, hf, hb⟩
    have hyv : ∀ t, t < d.M → ∀ j, j < d.N → fin.read .f16 (d.y.ptr (yIdx d t j)).addr = some (yv t j) ∧
        (yv t j).isFinite = true ∧ |(yv t j).toReal - yRef d (xf hpre) (wf hpre) (bf hpre) t j| ≤
          yTol d (xf hpre) (wf hpre) (bf hpre) t j := by
      intro t ht j hj
      obtain ⟨c, hc, hf, hb⟩ := (hrow t ht).2.2 j hj
      have h1 : fin.read .f16 (d.y.ptr (yIdx d t j)).addr = some c := hc
      have h2 : yv t j = c := by show (fin.read .f16 (d.y.ptr (yIdx d t j)).addr).getD _ = c; rw [h1]; rfl
      rw [h2]; exact ⟨h1, hf, hb⟩
    have hass := assumes hpre
    have he : d.eps.isFinite = true := hd.eps_range.1.1
    refine ⟨xf hpre, wf hpre, bf hpre, yv, mv, rv, fun i0 i1 h0 h1 => xf_read hpre h0 h1,
      fun i0 h => wf_read hpre h, fun i0 h => bf_read hpre h,
      fun t j ht hj => (hyv t ht j hj).1, fun t ht => (hmv t ht).1, fun t ht => (hrv t ht).1,
      ⟨fun t ht => ?_, fun t ht => ?_, fun t ht j hj => ?_⟩,
      fun z hz => hfr z fun i hzi => hz (W_sub_out (hsize ▸ i.isLt) hzi)⟩
    · exact ⟨(hmv t ht).2.1, ok_meanRef hass ht, ok_meanTol hass ht, (hmv t ht).2.2⟩
    · exact ⟨(hrv t ht).2.1, ok_rstdRef hass he ht, ok_rstdTol hass he ht, (hrv t ht).2.2⟩
    · exact ⟨(hyv t ht j hj).2.1, ok_yRef hass he ht hj, ok_yTol hass he ht hj, (hyv t ht j hj).2.2⟩


end Claims.LayerNormFwdF16
