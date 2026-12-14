import Proof.Defs

/-!
# `lora_shrink_bf16`: the claim's quantities at one row are the row quantities

The generated claim states the tolerance with real-valued functions of the tensors' values
(`Claims.LoraShrink.partSum`, ..., `tol`). The walk's invariants speak of the same numbers for one
row `va` of `inputs` and one row `vb` of an adapter's weights, in `ℚ` (`Row.partSum`, ..., `Row.tol`).
Here each generated quantity, at the row of the element `(s, t, j)`, is the cast of the row's.
-/

namespace Claims.LoraShrink.Row

open TVA Classical

/-- The weights' row `j` of token `t`'s adapter in slice `s`: `lora1` with one slice, member `s`
of `lora` with several. -/
def rowB (d : Inst) (lora1 : Nat → Nat → Nat → BF16) (lora : Nat → Nat → Nat → Nat → BF16)
    (s t j : Nat) (k : Nat) : BF16 :=
  if d.S = 1 then lora1 (d.adapter t).toNat j k else lora s (d.adapter t).toNat j k

section Bridge

variable {d : Inst} (hd : d.ok) (inp : Nat → Nat → BF16) (lora1 : Nat → Nat → Nat → BF16)
  (lora : Nat → Nat → Nat → Nat → BF16) (s t j : Nat)

theorem g_wv (k : Nat) :
    Claims.LoraShrink.wv d lora1 lora s t j k = (((rowB d lora1 lora s t j k).toRat : ℚ) : ℝ) := by
  unfold Claims.LoraShrink.wv rowB; split_ifs <;> rfl

theorem g_wlift (k : Nat) :
    Claims.LoraShrink.wlift d lora1 lora s t j k =
      (((Device.liftMag .bf16 (rowB d lora1 lora s t j k).toRat : ℚ)) : ℝ) := by
  unfold Claims.LoraShrink.wlift rowB; split_ifs <;> rfl

include hd

theorem g_blocks : Claims.LoraShrink.blocks d = blocks d := by
  unfold Claims.LoraShrink.blocks blocks; rw [hd.bk_eq]

theorem g_stepsOf (p : Nat) : Claims.LoraShrink.stepsOf d p = stepsOf d p := by
  unfold Claims.LoraShrink.stepsOf stepsOf
  rw [g_blocks hd, hd.sk_eq]
  congr 1
  omega

theorem g_cw : Claims.LoraShrink.cw d = cw d := by
  unfold Claims.LoraShrink.cw cw; rw [hd.bk_eq]

theorem g_cpb : Claims.LoraShrink.cpb d = cpb d := by
  unfold Claims.LoraShrink.cpb cpb; rw [g_cw hd, hd.bk_eq]

theorem g_nChunks (p : Nat) : Claims.LoraShrink.nChunks d p = nChunks d p := by
  unfold Claims.LoraShrink.nChunks nChunks; rw [g_cpb hd, g_stepsOf hd]

theorem g_partLen : (Claims.LoraShrink.partLen d : ℝ) = (partLen d : ℝ) := by
  unfold Claims.LoraShrink.partLen partLen; rw [g_stepsOf hd, hd.bk_eq]

theorem g_inChunk (p q k : Nat) :
    Claims.LoraShrink.inChunk d p q k ↔
      (k / bk d = p + sk d * (q / cpb d) ∧ k % bk d / cw d = q % cpb d) := by
  unfold Claims.LoraShrink.inChunk
  rw [g_cpb hd, g_cw hd, hd.bk_eq, hd.sk_eq]

theorem g_chunk (p q : Nat) :
    (Finset.range d.K).filter (fun k => Claims.LoraShrink.inChunk d p q k) = chunkK d p q := by
  unfold chunkK
  exact Finset.filter_congr fun k _ => g_inChunk hd p q k

theorem g_rho : Claims.LoraShrink.rho d = ((rho d : ℚ) : ℝ) := by
  unfold Claims.LoraShrink.rho rho; rw [hd.bk_eq]

theorem g_alpha : Claims.LoraShrink.alpha d = ((alpha d : ℚ) : ℝ) := by
  unfold Claims.LoraShrink.alpha alpha; rw [hd.bk_eq]

theorem g_cSum (p q : Nat) :
    Claims.LoraShrink.cSum d inp lora1 lora s t j p q =
      ((cSum d (inp t) (rowB d lora1 lora s t j) p q : ℚ) : ℝ) := by
  unfold Claims.LoraShrink.cSum cSum
  rw [g_chunk hd]
  push_cast
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [g_wv]; rfl

theorem g_partLift (p : Nat) :
    Claims.LoraShrink.partLift d inp lora1 lora s t j p =
      ((partLift d (inp t) (rowB d lora1 lora s t j) p : ℚ) : ℝ) := by
  unfold Claims.LoraShrink.partLift partLift
  rw [g_nChunks hd]
  push_cast
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [g_chunk hd]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [g_wlift]

theorem g_partSum (p : Nat) :
    Claims.LoraShrink.partSum d inp lora1 lora s t j p =
      ((partSum d (inp t) (rowB d lora1 lora s t j) p : ℚ) : ℝ) := by
  unfold Claims.LoraShrink.partSum partSum
  rw [g_nChunks hd]
  push_cast
  exact Finset.sum_congr rfl fun q _ => g_cSum hd inp lora1 lora s t j p q

theorem g_pSum (p g : Nat) :
    Claims.LoraShrink.pSum d inp lora1 lora s t j p g =
      ((pSum d (inp t) (rowB d lora1 lora s t j) p g : ℚ) : ℝ) := by
  unfold Claims.LoraShrink.pSum pSum
  push_cast
  exact Finset.sum_congr rfl fun q _ => g_cSum hd inp lora1 lora s t j p q


theorem g_cLift (p q : Nat) :
    Claims.LoraShrink.cLift d inp lora1 lora s t j p q =
      ((cLift d (inp t) (rowB d lora1 lora s t j) p q : ℚ) : ℝ) := by
  unfold Claims.LoraShrink.cLift cLift
  set f : Nat → ℚ := fun k => Device.liftMag .bf16 (inp t k).toRat *
    Device.liftMag .bf16 (rowB d lora1 lora s t j k).toRat with hf
  have hf0 : ∀ k, 0 ≤ f k := fun k => mul_nonneg (Device.liftMag_nonneg _ _) (Device.liftMag_nonneg _ _)
  have hfe : ∀ k, (Device.liftMag .bf16 (inp t k).toRat : ℝ) *
      Claims.LoraShrink.wlift d lora1 lora s t j k = ((f k : ℚ) : ℝ) := by
    intro k; rw [g_wlift]; simp [hf]
  simp only [hfe]
  set S := chunkK d p q with hS
  have hmem : ∀ k : Nat, (k < d.K ∧ Claims.LoraShrink.inChunk d p q k) ↔ k ∈ S := by
    intro k
    have := Finset.ext_iff.mp (g_chunk hd p q) k
    rw [hS]; simpa using this
  have : Finite {k : Nat // k < d.K ∧ Claims.LoraShrink.inChunk d p q k} :=
    Finite.of_injective (fun x => (⟨x.1, x.2.1⟩ : Fin d.K))
      (fun a b h => Subtype.ext (by simpa using congrArg Fin.val h))
  have hbdd : BddAbove (Set.range fun k_ : {k : Nat // k < d.K ∧ Claims.LoraShrink.inChunk d p q k} =>
      ((f k_.val : ℚ) : ℝ)) := (Set.finite_range _).bddAbove
  have hnn : 0 ≤ ⨆ k_ : {k : Nat // k < d.K ∧ Claims.LoraShrink.inChunk d p q k},
      ((f k_.val : ℚ) : ℝ) := Real.iSup_nonneg fun k_ => by exact_mod_cast hf0 _
  have hle : ∀ k, k ∈ S → ((f k : ℚ) : ℝ) ≤ ⨆ k_ : {k : Nat // k < d.K ∧
      Claims.LoraShrink.inChunk d p q k}, ((f k_.val : ℚ) : ℝ) := fun k hk =>
    le_ciSup hbdd (⟨k, (hmem k).mpr hk⟩ : {k : Nat // k < d.K ∧ Claims.LoraShrink.inChunk d p q k})
  refine le_antisymm ?_ ?_
  · -- the supremum is at most the fold
    have hm0 : (0 : ℝ) ≤ ((S.fold max 0 f : ℚ) : ℝ) := by
      have : (0 : ℚ) ≤ S.fold max 0 f := (Finset.le_fold_max _).mpr (Or.inl le_rfl)
      exact_mod_cast this
    by_cases hne : Nonempty {k : Nat // k < d.K ∧ Claims.LoraShrink.inChunk d p q k}
    · refine ciSup_le fun k_ => ?_
      have : f k_.val ≤ S.fold max 0 f :=
        (Finset.le_fold_max _).mpr (Or.inr ⟨k_.val, (hmem _).mp k_.property, le_rfl⟩)
      exact_mod_cast this
    · rw [not_nonempty_iff] at hne
      rw [Real.iSup_of_isEmpty]; exact hm0
  · by_contra hlt
    rw [not_le] at hlt
    obtain ⟨c, hc1, hc2⟩ := exists_rat_btwn hlt
    have hcm : c < S.fold max 0 f := by exact_mod_cast hc2
    rcases (Finset.lt_fold_max _).mp hcm with h0 | ⟨x, hx, hcx⟩
    · have : (c : ℝ) < 0 := by exact_mod_cast h0
      linarith
    · have h1 : (c : ℝ) < ((f x : ℚ) : ℝ) := by exact_mod_cast hcx
      linarith [hle x hx]

omit hd in
theorem g_cStep (er Pg mg Pg2 : ℚ) :
    Claims.LoraShrink.cStep d (er : ℝ) (Pg : ℝ) (mg : ℝ) (Pg2 : ℝ) = ((cStep er Pg mg Pg2 : ℚ) : ℝ) := by
  unfold Claims.LoraShrink.cStep cStep
  push_cast
  rfl

theorem g_cChain (m p g0 : Nat) (offQ erQ : ℚ) :
    Claims.LoraShrink.cChain d inp lora1 lora m s t j p g0 (offQ : ℝ) (erQ : ℝ) =
      ((cChain d (inp t) (rowB d lora1 lora s t j) p g0
        (fun g => pSum d (inp t) (rowB d lora1 lora s t j) p g - offQ) erQ m : ℚ) : ℝ) := by
  induction m with
  | zero => simp [Claims.LoraShrink.cChain, cChain]
  | succ m ih =>
    unfold Claims.LoraShrink.cChain cChain
    have e1 : Int.toNat (((g0 + (m + 1) : ℕ) : ℤ) - 1) = g0 + m := by omega
    rw [e1, ih, g_pSum hd, g_pSum hd, g_cLift hd]
    rw [← g_cStep (d := d)]
    push_cast
    rfl

theorem g_tripL (p tt : Nat) :
    Claims.LoraShrink.tripL d inp lora1 lora s t j p tt =
      ((cChain d (inp t) (rowB d lora1 lora s t j) p (tt * cpb d)
        (fun g => pSum d (inp t) (rowB d lora1 lora s t j) p g -
          pSum d (inp t) (rowB d lora1 lora s t j) p (tt * cpb d)) 0 (cpb d) : ℚ) : ℝ) := by
  unfold Claims.LoraShrink.tripL
  rw [g_cpb hd, g_pSum hd]
  have := g_cChain hd inp lora1 lora s t j (cpb d) p (tt * cpb d)
    (pSum d (inp t) (rowB d lora1 lora s t j) p (tt * cpb d)) 0
  push_cast at this ⊢
  exact this

theorem g_tripErr (p tt : Nat) (erQ : ℚ) :
    Claims.LoraShrink.tripErr d inp lora1 lora s t j p tt (erQ : ℝ) =
      ((tripErr d (inp t) (rowB d lora1 lora s t j) p tt erQ : ℚ) : ℝ) := by
  unfold Claims.LoraShrink.tripErr tripErr
  rw [g_tripL hd, g_cpb hd]
  have h1 := g_cChain hd inp lora1 lora s t j (cpb d) p (tt * cpb d) 0 erQ
  have e0 : (fun g => pSum d (inp t) (rowB d lora1 lora s t j) p g - 0) =
      pSum d (inp t) (rowB d lora1 lora s t j) p := by funext g; simp
  rw [e0] at h1
  push_cast at h1 ⊢
  rw [h1, g_pSum hd, g_pSum hd]

theorem g_accErr (m p : Nat) :
    Claims.LoraShrink.accErr d inp lora1 lora m s t j p =
      ((accErr d (inp t) (rowB d lora1 lora s t j) p m : ℚ) : ℝ) := by
  induction m with
  | zero => simp [Claims.LoraShrink.accErr, accErr]
  | succ m ih =>
    unfold Claims.LoraShrink.accErr accErr
    have e1 : Int.toNat (((m + 1 : ℕ) : ℤ) - 1) = m := by omega
    rw [e1, ih, g_tripErr hd]

theorem g_errChunk (p : Nat) :
    Claims.LoraShrink.errChunk d inp lora1 lora s t j p =
      ((errChunk d (inp t) (rowB d lora1 lora s t j) p : ℚ) : ℝ) := by
  unfold Claims.LoraShrink.errChunk errChunk
  rw [g_stepsOf hd, g_accErr hd]

theorem g_errStep (p : Nat) :
    Claims.LoraShrink.errStep d inp lora1 lora s t j p =
      ((errStep d (inp t) (rowB d lora1 lora s t j) p : ℚ) : ℝ) := by
  unfold Claims.LoraShrink.errStep errStep DotLoop.bound
  rw [g_rho hd, g_alpha hd, g_partLift hd, g_stepsOf hd]
  push_cast
  rfl

theorem g_errPart (p : Nat) :
    Claims.LoraShrink.errPart d inp lora1 lora s t j p =
      ((errPart d (inp t) (rowB d lora1 lora s t j) p : ℚ) : ℝ) := by
  unfold Claims.LoraShrink.errPart errPart
  rw [g_errChunk hd, g_errStep hd]
  push_cast
  rfl

theorem g_dotSum :
    Claims.LoraShrink.dotSum d inp lora1 lora s t j =
      ((dotSum d (inp t) (rowB d lora1 lora s t j) : ℚ) : ℝ) := by
  unfold Claims.LoraShrink.dotSum dotSum
  push_cast
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [g_wv]; rfl

theorem g_dotMag :
    Claims.LoraShrink.dotMag d inp lora1 lora s t j =
      ((dotMag d (inp t) (rowB d lora1 lora s t j) : ℚ) : ℝ) := by
  unfold Claims.LoraShrink.dotMag dotMag
  push_cast
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [g_wlift]

theorem g_partMag :
    Claims.LoraShrink.partMag d inp lora1 lora s t j =
      ((partMag d (inp t) (rowB d lora1 lora s t j) : ℚ) : ℝ) := by
  unfold Claims.LoraShrink.partMag partMag
  rw [hd.sk_eq]
  push_cast
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [g_partSum hd, g_errPart hd]

omit hd in
theorem g_scaling : (FloatV.hostF32 d.scaling).toReal = ((scaling32 d).toRat : ℝ) := rfl

theorem g_mulTol :
    Claims.LoraShrink.mulTol d inp lora1 lora s t j =
      ((mulTol d (inp t) (rowB d lora1 lora s t j) : ℚ) : ℝ) := by
  unfold Claims.LoraShrink.mulTol mulTol
  rw [g_partMag hd, g_scaling, hd.sk_eq]
  push_cast
  rfl

theorem g_vMag :
    Claims.LoraShrink.vMag d inp lora1 lora s t j =
      ((vMag d (inp t) (rowB d lora1 lora s t j) : ℚ) : ℝ) := by
  unfold Claims.LoraShrink.vMag vMag
  rw [g_mulTol hd, g_partMag hd, g_scaling]
  push_cast
  rfl

theorem g_atomTol :
    Claims.LoraShrink.atomTol d inp lora1 lora s t j =
      ((atomTol d (inp t) (rowB d lora1 lora s t j) : ℚ) : ℝ) := by
  unfold Claims.LoraShrink.atomTol atomTol DotLoop.bound
  rw [g_vMag hd, hd.sk_eq]
  push_cast
  rfl

theorem g_tol :
    Claims.LoraShrink.tol d inp lora1 lora s t j =
      ((tol d (inp t) (rowB d lora1 lora s t j) : ℚ) : ℝ) := by
  unfold Claims.LoraShrink.tol tol
  rw [g_dotMag hd, g_partLen hd]
  push_cast
  rfl

end Bridge

end Claims.LoraShrink.Row
