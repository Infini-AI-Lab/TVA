import Proof.RowVals

set_option linter.unusedSectionVars false

/-!
# The finiteness conditions of the generated definitions

The generated `*_ok` predicates say that the floats a definition turns into numbers are finite. On
a covered launch they hold: the inputs are finite and at most `2^56` in magnitude, so the `float32`
sum of two of them is finite (`add_cvt_isFinite`).
-/

namespace Claims.LayerNormFwd

open TVA
open Format

noncomputable section

section ok
variable {d : Inst} {x res : Nat → Nat → BF16} {w b : Nat → BF16}

/-- With a residual, `s j` is the `float32` sum of the widened inputs. -/
theorem sv_of_res {t j : Nat} (h : d.hasRes = true) :
    sv d x res t j = (FloatV.add ((x t j).cvt : F32) ((res t j).cvt : F32)).toReal := by
  unfold sv
  rw [ite_eq_left h]

/-- Without a residual, `s j` is the widened `x`. -/
theorem sv_of_nores {t j : Nat} (h : ¬ d.hasRes = true) :
    sv d x res t j = ((x t j).cvt : F32).toReal := by
  unfold sv
  rw [ite_eq_right h]

/-- The covered values of `x` and `residual`, from `Assumes`. -/
theorem inOk_all (h : Assumes d x res w b) :
    ∀ t, t < d.T → ∀ j, j < d.D → InOk (x t j) ∧ (d.hasRes = true → InOk (res t j)) :=
  fun t ht j hj => ⟨inOk_of (h.x_ok t ht j hj), fun hr => inOk_of (h.res_ok hr t ht j hj)⟩

/-- The covered values of `weight` and `bias`, from `Assumes`. -/
theorem inOkW_all (h : Assumes d x res w b) :
    ∀ k, k < d.G * d.D → InOkW (w k) ∧ InOkW (b k) := fun k hk =>
  ⟨inOkW_of (h.wb_ok k hk).1.1.1 (h.wb_ok k hk).1.1.2,
    inOkW_of (h.wb_ok k hk).1.2 (h.wb_ok k hk).2⟩

theorem ok_sv {t j : Nat} (hx : InOk (x t j)) (hr : d.hasRes = true → InOk (res t j)) :
    sv_ok d x res t j := by
  refine ⟨fun h => ?_, fun h => ?_⟩
  · have h1 := hx.2
    have h2 := (hr h).2
    refine add_cvt_isFinite hx.1 (hr h).1 ?_
    have h3 : (2 : ℚ) ^ 57 = 2 ^ 56 + 2 ^ 56 := by norm_num
    linarith
  · exact (cvt_bf16_f32_spec hx.1).1

section
variable (h : Assumes d x res w b) {t : Nat} (ht : t < d.T)
include h ht

theorem ok_meanRef : meanRef_ok d x res t :=
  fun j hj => ok_sv (inOk_all h t ht j hj).1 (inOk_all h t ht j hj).2
theorem ok_absMean : absMean_ok d x res t := ok_meanRef h ht
theorem ok_rmsS : rmsS_ok d x res t := ok_meanRef h ht
theorem ok_varRef : varRef_ok d x res t :=
  fun j hj => ⟨ok_sv (inOk_all h t ht j hj).1 (inOk_all h t ht j hj).2, ok_meanRef h ht⟩
theorem ok_rstdRef (hd : d.ok) : rstdRef_ok d x res t := ⟨ok_varRef h ht, hd.eps_fin⟩
theorem ok_meanTol : meanTol_ok d x res t := ok_absMean h ht
theorem ok_cond (hd : d.ok) : cond_ok d x res t :=
  ⟨ok_meanTol h ht, ok_absMean h ht, ok_rmsS h ht, ok_rstdRef h ht hd⟩
theorem ok_rstdTol (hd : d.ok) : rstdTol_ok d x res t := by
  refine ⟨fun _ => ⟨ok_cond h ht hd, hd.eps_fin, ok_rstdRef h ht hd⟩, fun _ => hd.eps_fin⟩
theorem ok_eTol {j : Nat} (hj : j < d.D) : eTol_ok d x res t j :=
  ⟨ok_meanTol h ht, ok_sv (inOk_all h t ht j hj).1 (inOk_all h t ht j hj).2, ok_absMean h ht⟩
theorem ok_zRef {j : Nat} (hj : j < d.D) (hd : d.ok) : zRef_ok d x res t j :=
  ⟨ok_sv (inOk_all h t ht j hj).1 (inOk_all h t ht j hj).2, ok_meanRef h ht, ok_rstdRef h ht hd⟩
theorem ok_zTol {j : Nat} (hj : j < d.D) (hd : d.ok) : zTol_ok d x res t j :=
  ⟨ok_sv (inOk_all h t ht j hj).1 (inOk_all h t ht j hj).2, ok_meanRef h ht, ok_rstdTol h ht hd,
    ok_eTol h ht hj, ok_rstdRef h ht hd⟩
theorem ok_wv {j : Nat} (hj : j < d.D) (hd : d.ok) : wv_ok d w t j :=
  (inOkW_all h (gidx d t j) (gidx_lt_GD hd hj)).1.1
theorem ok_bv {j : Nat} (hj : j < d.D) (hd : d.ok) : bv_ok d b t j :=
  (inOkW_all h (gidx d t j) (gidx_lt_GD hd hj)).2.1
theorem ok_yRef {j : Nat} (hj : j < d.D) (hd : d.ok) : yRef_ok d x res w b t j :=
  ⟨ok_zRef h ht hj hd, ok_wv h ht hj hd, ok_bv h ht hj hd⟩
theorem ok_yTol {j : Nat} (hj : j < d.D) (hd : d.ok) : yTol_ok d x res w b t j :=
  ⟨ok_yRef h ht hj hd, ok_wv h ht hj hd, ok_zTol h ht hj hd, ok_bv h ht hj hd⟩
end

end ok

end

end Claims.LayerNormFwd
