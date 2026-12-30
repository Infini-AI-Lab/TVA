import Proof.Program
import Proof.Replay
import Proof.Scale

/-!
# `quant_mla_fp8_stage1_bf16`: the launch, and the claim

Every program is `SafeA` (`safeA_program`) with its row as private reads, no private writes and the
one shared cell `x_s[0]`. `correct_of_safeA` composes them; in its last goal each program's log is
paired with its good quotient (`Qp`), `Paired.merge` pairs the whole interleaved log with all of
them, and `replay_fmax` gives the cell's final value: finite, at least the initial value and every
quotient, and equal to one of them. `Proof.Scale` turns that into the claim's bound.
-/

namespace Claims.QuantMlaFp8Stage1

open TVA

/-- The cell `x_s[0]` is outside every program's reads. -/
theorem disjoint_cell_Rf {d : Inst} (hd : d.ok) (p : Fin (launch d).size) :
    Disjoint (cellBytes (cell d)) (Rf d (ph d p) (ps d p) ∪ ∅) := by
  have hp : (p : Nat) < d.S * d.H := lt_of_lt_of_eq p.isLt (launch_size d)
  rw [cellBytes_cell, Set.union_empty]
  exact hd.xs_x_disj.mono_right (Buf.elems_mono _ (rowElems_sub (ph_lt hp) (ps_lt hp)))

/-- **One covered launch** ends normally with `Post`. -/
theorem correct (P : Platform) (hP : Device P) (d : Inst) (hd : d.ok) (init : Mem)
    (hpre : Pre d init) : Correct ((launch d).env P) (model d) (launch d) init (Post d init) := by
  obtain ⟨hxv, hxsv, x, xs0, hxr, hxsr, hA⟩ := hpre
  have hxf := hA.x_finite
  have hxr' : ∀ h s j, h < d.H → s < d.S → j < d.D →
      init.read .bf16 (d.x.ptr (xIdx d h s j)).addr = some (x h s j) := hxr
  have hxf' : ∀ h s j, h < d.H → s < d.S → j < d.D → (x h s j).isFinite = true :=
    fun h s j hh hs hj => hxf h hh s hs j hj
  set a : Int := (d.xs.ptr 0).addr with ha
  have h0 : init.read DType.f32 a = some (xs0 0) := hxsr 0 Nat.zero_lt_one
  refine correct_of_safeA (fun p => Rf d (ph d p) (ps d p)) (fun _ => ∅) (cell d)
    (fun p log _ => Qp d x (ph d p) (ps d p) log) (launch_valid hd)
    (fun p => safeA_program hP hd x hxv hxsv hxr' hxf' p)
    (fun p => Qp_perm d x (ph d p) (ps d p)) (fun _ _ _ => Set.empty_disjoint _)
    (fun _ => Set.disjoint_empty _) (disjoint_cell_Rf hd) ?_ ?_ ?_
  · intro c hc c' hc' _
    rw [cell, Set.mem_singleton_iff] at hc hc'
    rw [hc, hc']
  · intro y hy
    rw [cellBytes_cell] at hy
    have hsub : d.xs.elems (xsElems d) ⊆ d.xs.bytes :=
      d.xs.elems_sub_bytes (by
        rintro j ⟨i0, hi0, hj⟩
        rw [hj]
        exact hd.xs_fits i0 hi0)
    exact hxsv.2.2.2 y (hsub hy)
  intro fin G hQ hrep hframe
  obtain ⟨mA, hrep, hAgree⟩ := hrep
  -- each program's quotient
  have hQ' : ∀ i : Fin (launch d).size, ∃ v : F32, Good d x (ph d i) (ps d i) v ∧
      Paired (MaxStep a) (proj G i) {v} := by
    intro i
    obtain ⟨m, ⟨v, hv, hpair⟩, -⟩ := hQ i
    exact ⟨v, hv, hpair⟩
  choose v hv using hQ'
  obtain ⟨L, hmL, hoL, hrL⟩ := Paired.merge (fun i => (hv i).2)
  have hmem : ∀ w, w ∈ L.filterMap Prod.snd ↔ ∃ i, w = v i := by
    intro w
    rw [← Multiset.mem_coe, hoL, Multiset.mem_sum]
    simp only [Finset.mem_univ, Multiset.mem_singleton, true_and]
  rw [← hmL] at hrep
  obtain ⟨y, hy, hyf, hxy, hvy, hyx⟩ := replay_fmax hrep hrL h0 hA.xs_finite
    (fun w hw => by obtain ⟨i, rfl⟩ := (hmem w).mp hw; exact (hv i).1.1)
  have hyfin : fin.read DType.f32 a = some y := by
    rw [← hy]
    refine Mem.read_congr fun z hz => hAgree z ⟨_, rfl, hz⟩
  refine ⟨x, xs0, fun _ => y, hxr, hxsr, fun i0 hi0 => ?_, ⟨?_⟩, fun z hz => ?_⟩
  · have : i0 = 0 := by omega
    subst this
    exact hyfin
  · by_cases hHS : d.H * d.S = 0
    · rw [ite_eq_left hHS]
      rcases hyx with h | h
      · exact h
      · obtain ⟨i, -⟩ := (hmem y).mp h
        have := lt_of_lt_of_eq i.isLt (launch_size d)
        rw [Nat.mul_comm, hHS] at this
        omega
    · rw [ite_eq_right hHS]
      have hH : 0 < d.H := Nat.pos_of_ne_zero (fun h => hHS (by rw [h, Nat.zero_mul]))
      have hS : 0 < d.S := Nat.pos_of_ne_zero (fun h => hHS (by rw [h, Nat.mul_zero]))
      refine ⟨hyf, hA.xs_finite, ⟨hxf, hd.eps_pos.1, hd.fmax_range.1⟩, ?_⟩
      -- the best row's program
      obtain ⟨hb, sb, hhb, hsb, hqb⟩ := exists_rowQ_eq_ref x hH hS
      obtain ⟨hpb, hpsb, hphb⟩ := pid_of hsb hhb
      let ib : Fin (launch d).size := ⟨sb + d.S * hb, by rw [launch_size]; exact hpb⟩
      have hgb := (hv ib).1
      have hib1 : ph d ib = hb := hphb
      have hib2 : ps d ib = sb := hpsb
      rw [hib1, hib2] at hgb
      obtain ⟨-, hbnd⟩ := hgb
      rw [hqb] at hbnd
      have ht : 0 ≤ (2 : ℝ) ^ (-22 : ℤ) * ref d x + (2 : ℝ) ^ (-148 : ℤ) := by
        have := rowQ_nonneg hd x hb sb
        rw [hqb] at this
        positivity
      refine scale_bound hxy ?_ ?_ ht
      · have := hvy (v ib) ((hmem _).mpr ⟨ib, rfl⟩)
        have h2 := (abs_le.mp hbnd).1
        linarith
      · rcases hyx with h | h
        · exact Or.inl (by rw [h])
        · right
          obtain ⟨i, rfl⟩ := (hmem y).mp h
          have hp : (i : Nat) < d.S * d.H := lt_of_lt_of_eq i.isLt (launch_size d)
          obtain ⟨-, hbi⟩ := (hv i).1
          have hle := rowQ_le_ref hd x (ph_lt hp) (ps_lt hp)
          have hnn := rowQ_nonneg hd x (ph d i) (ps d i)
          have h2 := (abs_le.mp hbi).2
          have h3 : (2 : ℝ) ^ (-22 : ℤ) * rowQ d x (ph d i) (ps d i) ≤
              (2 : ℝ) ^ (-22 : ℤ) * ref d x :=
            mul_le_mul_of_nonneg_left hle (by positivity)
          linarith
  · refine hframe z ?_ fun _ h => h
    rw [cellBytes_cell]
    exact hz

/-- **The claim.** -/
theorem main : claim.Holds := fun P hP d hd init hpre => correct P hP d hd init hpre

end Claims.QuantMlaFp8Stage1
