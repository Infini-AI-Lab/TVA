import Claim
import TVA.Proof
import Proof.Row
import Proof.Lanes

/-!
# The claim's row as a `RowP`

`rowP` packs row `t` of a covered launch into the plain-real data of `Proof.Row`, with the values
`Pre` gives (`xf`, `wf`, `bf`: the values the initial memory holds); the claim's quantities
(`meanRef`, `meanTol`, `rstdRef`, ...) at those values are then those of `Proof.Row`
(`mu_eq`, `Delta_eq`, ...), and the finiteness conditions the generated definitions carry (`*_ok`)
hold on a covered launch.
-/

namespace Claims.LayerNormFwdF16

open TVA

/-- A finite `float16` value is at most `65504` in magnitude. -/
theorem abs_f16_le {x : F16} (hx : x.isFinite = true) : |x.toReal| ≤ 65504 := by
  have := FloatV.abs_toReal_le_maxVal Format.binary16_regular hx
  rwa [Format.binary16_maxVal_real] at this

/-- The block size is `2^depth`. -/
theorem Inst.ok.block_eq {d : Inst} (hd : d.ok) : d.BLOCK = 2 ^ depth d := by
  obtain ⟨e, he⟩ := hd.block_pow2
  rw [depth, he, Nat.clog_pow _ _ (by norm_num)]

/-! ## The values the initial memory holds -/

/-- The values `Pre` gives for `x`, `weight` and `bias`: what the initial memory reads, and what
the `assume`s say about them. -/
theorem pre_vals {d : Inst} {init : Mem} (hpre : Pre d init) :
    ∃ v : (Nat → Nat → F16) × (Nat → F16) × (Nat → F16),
      (∀ i0 i1, i0 < d.M → i1 < d.N → init.read .f16 (d.x.ptr (xIdx d i0 i1)).addr = some (v.1 i0 i1)) ∧
      (∀ i0, i0 < d.N → init.read .f16 (d.w.ptr (wIdx d i0)).addr = some (v.2.1 i0)) ∧
      (∀ i0, i0 < d.N → init.read .f16 (d.b.ptr (bIdx d i0)).addr = some (v.2.2 i0)) ∧
      Assumes d v.1 v.2.1 v.2.2 := by
  obtain ⟨-, -, -, -, -, -, x, w, b, h1, h2, h3, h4⟩ := hpre
  exact ⟨(x, w, b), h1, h2, h3, h4⟩

section vals
variable {d : Inst} {init : Mem}

/-- One choice of the values (a covered launch's, `pre_vals`). -/
noncomputable def vals (hpre : Pre d init) := Classical.choose (pre_vals hpre)

/-- `x[t, j]` as the initial memory holds it. -/
noncomputable def xf (hpre : Pre d init) : Nat → Nat → F16 := (vals hpre).1
/-- `weight[j]`. -/
noncomputable def wf (hpre : Pre d init) : Nat → F16 := (vals hpre).2.1
/-- `bias[j]`. -/
noncomputable def bf (hpre : Pre d init) : Nat → F16 := (vals hpre).2.2

theorem xf_read (hpre : Pre d init) {t j : Nat} (ht : t < d.M) (hj : j < d.N) :
    init.read .f16 (d.x.ptr (xIdx d t j)).addr = some (xf hpre t j) :=
  (Classical.choose_spec (pre_vals hpre)).1 t j ht hj

theorem wf_read (hpre : Pre d init) {j : Nat} (hj : j < d.N) :
    init.read .f16 (d.w.ptr (wIdx d j)).addr = some (wf hpre j) :=
  (Classical.choose_spec (pre_vals hpre)).2.1 j hj

theorem bf_read (hpre : Pre d init) {j : Nat} (hj : j < d.N) :
    init.read .f16 (d.b.ptr (bIdx d j)).addr = some (bf hpre j) :=
  (Classical.choose_spec (pre_vals hpre)).2.2.1 j hj

theorem assumes (hpre : Pre d init) : Assumes d (xf hpre) (wf hpre) (bf hpre) :=
  (Classical.choose_spec (pre_vals hpre)).2.2.2

end vals

/-! ## The finiteness conditions of the generated definitions -/

section ok
variable {d : Inst} {x : Nat → Nat → F16} {w b : Nat → F16}

theorem ok_meanRef (h : Assumes d x w b) {t : Nat} (ht : t < d.M) : meanRef_ok d x t :=
  fun j hj => h.x_fin t ht j hj
theorem ok_absMean (h : Assumes d x w b) {t : Nat} (ht : t < d.M) : absMean_ok d x t :=
  fun j hj => h.x_fin t ht j hj
theorem ok_varRef (h : Assumes d x w b) {t : Nat} (ht : t < d.M) : varRef_ok d x t :=
  fun j hj => ⟨h.x_fin t ht j hj, ok_meanRef h ht⟩
theorem ok_rstdRef (h : Assumes d x w b) (he : d.eps.isFinite = true) {t : Nat} (ht : t < d.M) : rstdRef_ok d x t :=
  ⟨ok_varRef h ht, he⟩
theorem ok_meanTol (h : Assumes d x w b) {t : Nat} (ht : t < d.M) : meanTol_ok d x t :=
  ok_absMean h ht
theorem ok_cond (h : Assumes d x w b) (he : d.eps.isFinite = true) {t : Nat} (ht : t < d.M) : cond_ok d x t :=
  ⟨ok_meanTol h ht, ok_rstdRef h he ht⟩
theorem ok_zRef (h : Assumes d x w b) (he : d.eps.isFinite = true) {t j : Nat} (ht : t < d.M) (hj : j < d.N) : zRef_ok d x t j :=
  ⟨h.x_fin t ht j hj, ok_meanRef h ht, ok_rstdRef h he ht⟩
theorem ok_mTerm (h : Assumes d x w b) (he : d.eps.isFinite = true) {t : Nat} (ht : t < d.M) : mTerm_ok d x t := ok_cond h he ht
theorem ok_rstdTol (h : Assumes d x w b) (he : d.eps.isFinite = true) {t : Nat} (ht : t < d.M) : rstdTol_ok d x t :=
  ⟨fun _ => ⟨he, ok_cond h he ht, ok_rstdRef h he ht⟩, fun _ => he⟩
theorem ok_zTol (h : Assumes d x w b) (he : d.eps.isFinite = true) {t j : Nat} (ht : t < d.M) (hj : j < d.N) : zTol_ok d x t j :=
  ⟨fun _ => ⟨he, ok_zRef h he ht hj, he, ok_mTerm h he ht, ok_cond h he ht, ok_rstdRef h he ht⟩,
    fun _ => ⟨ok_zRef h he ht hj, he, h.x_fin t ht j hj, ok_meanRef h ht, ok_meanTol h ht, he, he⟩⟩
theorem ok_wv (h : Assumes d x w b) {j : Nat} (hj : j < d.N) : wv_ok d w j := (h.wb_fin j hj).1
theorem ok_bv (h : Assumes d x w b) {j : Nat} (hj : j < d.N) : bv_ok d b j := (h.wb_fin j hj).2
theorem ok_yRef (h : Assumes d x w b) (he : d.eps.isFinite = true) {t j : Nat} (ht : t < d.M) (hj : j < d.N) : yRef_ok d x w b t j :=
  ⟨ok_zRef h he ht hj, ok_wv h hj, ok_bv h hj⟩
theorem ok_yMag (h : Assumes d x w b) (he : d.eps.isFinite = true) {t j : Nat} (ht : t < d.M) (hj : j < d.N) : yMag_ok d x w b t j :=
  ⟨ok_wv h hj, ok_zRef h he ht hj, ok_bv h hj⟩
theorem ok_yTol (h : Assumes d x w b) (he : d.eps.isFinite = true) {t j : Nat} (ht : t < d.M) (hj : j < d.N) : yTol_ok d x w b t j :=
  ⟨ok_yMag h he ht hj, ok_wv h hj, ok_zTol h he ht hj⟩
end ok

/-- Row `t` of a covered launch, as plain real data. -/
noncomputable def rowP (d : Inst) (hd : d.ok) (init : Mem) (hpre : Pre d init) (t : Nat)
    (ht : t < d.M) : RowP where
  N := d.N
  B := d.BLOCK
  D := depth d
  block_eq := hd.block_eq
  x := xR d (xf hpre) t
  eps := d.eps.toReal
  n_ge := by have := hd.n_dim.1; have := hd.n_ge; omega
  n_le := hd.n_le
  n_le_block := hd.n_le_block
  block_lt := hd.block_lt
  x_le := fun j hj => abs_f16_le ((assumes hpre).x_fin t ht j hj)
  eps_ge := hd.eps_range.1.2
  eps_le := by
    have := hd.eps_range.2.2
    norm_num at this ⊢
    exact this

/-! ## The row's quantities are the claim's -/

section eq
variable {d : Inst} {init : Mem} (hd : d.ok) (hpre : Pre d init) {t : Nat} (ht : t < d.M)

theorem mu_eq : (rowP d hd init hpre t ht).mu = meanRef d (xf hpre) t := rfl
theorem aMean_eq : (rowP d hd init hpre t ht).aMean = absMean d (xf hpre) t := rfl
theorem sig2_eq : (rowP d hd init hpre t ht).sig2 = varRef d (xf hpre) t := rfl
theorem R_eq : (rowP d hd init hpre t ht).R = rstdRef d (xf hpre) t := rfl
theorem zRef_eq (j : Nat) : (rowP d hd init hpre t ht).zRef j = zRef d (xf hpre) t j := rfl

theorem Delta_eq : (rowP d hd init hpre t ht).Delta = meanTol d (xf hpre) t := by
  unfold RowP.Delta meanTol
  push_cast
  rfl

theorem cond_eq : (rowP d hd init hpre t ht).cond = cond d (xf hpre) t := by
  unfold RowP.cond cond
  rw [Delta_eq, R_eq]

theorem gam_eq : (rowP d hd init hpre t ht).gam = gam d := by
  unfold RowP.gam gam
  push_cast
  rfl

theorem mTerm_eq : (rowP d hd init hpre t ht).mTerm = mTerm d (xf hpre) t := by
  unfold RowP.mTerm mTerm
  rw [cond_eq]
  norm_num

theorem rstdTol_eq : rstdTol d (xf hpre) t = (rowP d hd init hpre t ht).rstdTol := by
  have hc := ok_cond (assumes hpre) hd.eps_range.1.1 ht
  unfold rstdTol RowP.rstdTol
  by_cases h : (rowP d hd init hpre t ht).cond ≤ 1 / 2
  · rw [ite_eq_left ⟨hc, by rw [← cond_eq hd hpre ht]; exact h⟩, ite_eq_left h, ← cond_eq hd hpre ht]
    rfl
  · rw [ite_eq_right (fun hh => h (by rw [cond_eq hd hpre ht]; exact hh.2)), ite_eq_right h]
    rfl

theorem zTol_eq (j : Nat) : zTol d (xf hpre) t j = (rowP d hd init hpre t ht).zTol j := by
  have hc := ok_cond (assumes hpre) hd.eps_range.1.1 ht
  unfold zTol RowP.zTol
  by_cases h : (rowP d hd init hpre t ht).cond ≤ 1 / 2
  · rw [ite_eq_left ⟨hc, by rw [← cond_eq hd hpre ht]; exact h⟩, ite_eq_left h, ← cond_eq hd hpre ht,
      ← gam_eq hd hpre ht, ← mTerm_eq hd hpre ht]
    rfl
  · rw [ite_eq_right (fun hh => h (by rw [cond_eq hd hpre ht]; exact hh.2)), ite_eq_right h]
    rw [← gam_eq hd hpre ht, ← Delta_eq hd hpre ht]
    rfl

end eq

end Claims.LayerNormFwdF16
