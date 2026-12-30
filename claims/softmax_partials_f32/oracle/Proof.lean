import TVA.Proof
import Proof.Consts
import Proof.Enc
import Proof.Lane
import Proof.Block
import Proof.Mode
import Proof.Final
import Proof.Defs
import Proof.Bridge
import Proof.Walk

/-!
# `softmax_partials_f32`: the proof

The route is `correct_of_safe`, one program of the grid `(R, NB)` at a time.

1. `Proof.Defs`: program `p` handles row `pn p` and block `pi p`; it reads the block's columns of
   `logits` and, with temperatures, the row's temperature (`Rf`), writes one element of
   `partial_max` and one of `partial_sum` (`Wf`), and leaves the claim's clauses at its block
   (`Qf`, `BlockPost`).
2. The numerics: `Proof.Enc` (`−∞` through the division and the fusable subtraction),
   `Proof.Lane` (`tl.exp` of a lane, near and far from the max, and of a masked lane),
   `Proof.Block` (the max along any tree; the sum along a tree of depth at most `12`),
   `Proof.Mode` (one lane without and with temperatures), `Proof.Final` (one block in each mode),
   `Proof.Bridge` (from lanes to the claim's columns and definitions).
3. `Proof.Walk`: each program is `Safe`, one `tl.*` operation at a time.
4. `main`: the launch is valid, the footprints are disjoint, and the programs' results give
   `Post`.
-/

namespace Claims.SoftmaxPartials

open TVA

/-- The program of row `r`, block `b`, as an element of the grid. -/
def progOf (d : Inst) {r b : Nat} (hr : r < d.R) (hb : b < d.NB) : Fin (launch d).size :=
  ⟨r + d.R * b, by rw [launch_size]; exact (pid_of hr hb).1⟩

/-- The outputs' elements. -/
def Wall (d : Inst) : Set Int :=
  d.partial_max.elems (partial_maxElems d) ∪ d.partial_sum.elems (partial_sumElems d)

/-- The inputs' elements. -/
def Rall (d : Inst) : Set Int :=
  d.logits.elems (logitsElems d) ∪ (if d.hasTemps = true then d.temps.elems (tempsElems d) else ∅)

theorem Wf_sub {d : Inst} {r b : Nat} (hr : r < d.R) (hb : b < d.NB) : Wf d r b ⊆ Wall d :=
  Set.union_subset_union (Buf.elems_mono _ (by rintro k rfl; exact ⟨r, b, hr, hb, rfl⟩))
    (Buf.elems_mono _ (by rintro k rfl; exact ⟨r, b, hr, hb, rfl⟩))

theorem Rf_sub {d : Inst} (hd : d.ok) {r b : Nat} (hr : r < d.R) : Rf d r b ⊆ Rall d := by
  refine Set.union_subset_union (Buf.elems_mono _ ?_) ?_
  · rintro k ⟨j, -, hj2, rfl⟩
    refine ⟨r, j, hr, ?_, rfl⟩
    have : hi d j ≤ d.V := min_le_left _ _
    simp only [hi] at hj2
    omega
  · split_ifs
    · exact Buf.elems_mono _ (fun k hk => ⟨r, hr, hk⟩)
    · exact le_refl _

theorem Wall_Rall {d : Inst} (hd : d.ok) : Disjoint (Wall d) (Rall d) := by
  refine Disjoint.union_left (Disjoint.union_right hd.partial_max_logits_disj ?_)
    (Disjoint.union_right hd.partial_sum_logits_disj ?_)
  · split_ifs with h
    · exact hd.partial_max_temps_disj h
    · exact Set.disjoint_empty _
  · split_ifs with h
    · exact hd.partial_sum_temps_disj h
    · exact Set.disjoint_empty _

/-- The write footprints of distinct blocks are disjoint. -/
theorem Wf_disj {d : Inst} (hd : d.ok) {r b r' b' : Nat} (hr : r < d.R) (hb : b < d.NB)
    (hr' : r' < d.R) (hb' : b' < d.NB) (hne : ¬ (r = r' ∧ b = b')) :
    Disjoint (Wf d r b) (Wf d r' b') := by
  have hinj : ∀ {r b r' b' : Nat}, b < d.NB → b' < d.NB → r * d.NB + b = r' * d.NB + b' →
      r = r' ∧ b = b' := by
    intro r b r' b' hb hb' h
    have h1 : (r * d.NB + b) / d.NB = r := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hb, Nat.zero_add]
    have h2 : (r' * d.NB + b') / d.NB = r' := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hb', Nat.zero_add]
    have hn : r = r' := by rw [← h1, ← h2, h]
    subst hn
    exact ⟨rfl, by omega⟩
  have hpp := hd.partial_max_partial_sum_disj.mono
    (Buf.elems_mono _ (show ({partial_maxIdx d r b} : Set Nat) ⊆ partial_maxElems d by
      rintro k rfl; exact ⟨r, b, hr, hb, rfl⟩))
    (Buf.elems_mono _ (show ({partial_sumIdx d r' b'} : Set Nat) ⊆ partial_sumElems d by
      rintro k rfl; exact ⟨r', b', hr', hb', rfl⟩))
  have hpp' := hd.partial_max_partial_sum_disj.mono
    (Buf.elems_mono _ (show ({partial_maxIdx d r' b'} : Set Nat) ⊆ partial_maxElems d by
      rintro k rfl; exact ⟨r', b', hr', hb', rfl⟩))
    (Buf.elems_mono _ (show ({partial_sumIdx d r b} : Set Nat) ⊆ partial_sumElems d by
      rintro k rfl; exact ⟨r, b, hr, hb, rfl⟩))
  refine Disjoint.union_left (Disjoint.union_right ?_ hpp) (Disjoint.union_right hpp'.symm ?_)
  · refine Buf.elems_disjoint _ ?_
    rw [Set.disjoint_singleton]
    intro he
    exact hne (hinj hb hb' he)
  · refine Buf.elems_disjoint _ ?_
    rw [Set.disjoint_singleton]
    intro he
    exact hne (hinj hb hb' he)

/-- **The claim.** -/
theorem main : claim.Holds := by
  intro P hP d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  have hsz : ∀ p : Fin (launch d).size, (p : Nat) < d.R * d.NB :=
    fun p => lt_of_lt_of_eq p.isLt (launch_size d)
  refine correct_of_safe (fun p => Rf d (pn d p) (pi d p)) (fun p => Wf d (pn d p) (pi d p))
    (fun p m => Qf d init (pn d p) (pi d p) m) (launch_valid hd)
    (fun p => safe_program hP hd hpre p) ?_ ?_ ?_
  · -- distinct programs: disjoint writes, and no write meets another's reads
    intro p q hpq
    have hp := hsz p
    have hq := hsz q
    refine Disjoint.union_right ?_ ?_
    · exact (Wall_Rall hd).mono (Wf_sub (pn_lt hp) (pi_lt hp)) (Rf_sub hd (pn_lt hq))
    · refine Wf_disj hd (pn_lt hp) (pi_lt hp) (pn_lt hq) (pi_lt hq) ?_
      rintro ⟨h1, h2⟩
      exact hpq (Fin.ext (pid_inj hp hq h1 h2))
  · intro p
    have hp := hsz p
    exact ((Wall_Rall hd).mono (Wf_sub (pn_lt hp) (pi_lt hp)) (Rf_sub hd (pn_lt hp))).symm
  · intro fin hloc hfr
    let pick := fun (m : Mem) (b : Buf .f32) (k : Nat) => (m.read .f32 (b.ptr k).addr).getD default
    -- each block's outputs and clauses
    have hq : ∀ r b, r < d.R → b < d.NB → ∃ cm cs : F32,
        fin.read .f32 (d.partial_max.ptr (partial_maxIdx d r b)).addr = some cm ∧
        fin.read .f32 (d.partial_sum.ptr (partial_sumIdx d r b)).addr = some cs ∧
        BlockPost d (xsOf d init) (tOf d init) (fun _ _ => cm) (fun _ _ => cs) r b := by
      intro r b hr hb
      obtain ⟨hpl, hpn, hpi⟩ := pid_of hr hb
      obtain ⟨m, hQ, hag⟩ := hloc (progOf d hr hb)
      have hpn' : pn d (progOf d hr hb) = r := hpn
      have hpi' : pi d (progOf d hr hb) = b := hpi
      rw [hpn', hpi'] at hQ
      rw [hpn', hpi'] at hag
      obtain ⟨cm, cs, hcm, hcs, hpost⟩ := hQ
      refine ⟨cm, cs, ?_, ?_, hpost⟩
      · rw [← hcm]
        exact Mem.read_congr fun x hx => hag x (Or.inr (Or.inl ⟨_, rfl, hx⟩))
      · rw [← hcs]
        exact Mem.read_congr fun x hx => hag x (Or.inr (Or.inr ⟨_, rfl, hx⟩))
    have hxr : ∀ i0 i1, i0 < d.R → i1 < d.V →
        init.read .f32 (d.logits.ptr (logitsIdx d i0 i1)).addr = some (xsOf d init i0 i1) := by
      intro i0 i1 h0 h1
      obtain ⟨v, hv⟩ := Buf.read_some d.logits hpre.1 (hd.logits_fits i0 i1 h0 h1)
      simp only [xsOf]
      rw [hv]
      rfl
    have htr : d.hasTemps = true → ∀ i0, i0 < d.R →
        init.read .f32 (d.temps.ptr (tempsIdx d i0)).addr = some (tOf d init i0) := by
      intro hs i0 h0
      obtain ⟨v, hv⟩ := Buf.read_some d.temps (hpre.2.1 hs) (hd.temps_fits hs i0 h0)
      simp only [tOf]
      rw [hv]
      rfl
    let pmF := fun r b => pick fin d.partial_max (partial_maxIdx d r b)
    let psF := fun r b => pick fin d.partial_sum (partial_sumIdx d r b)
    have hpost : ∀ r b, r < d.R → b < d.NB → BlockPost d (xsOf d init) (tOf d init) pmF psF r b := by
      intro r b hr hb
      obtain ⟨cm, cs, hcm, hcs, hP'⟩ := hq r b hr hb
      refine BlockPost_congr ?_ ?_ hP'
      · show cm = pick fin d.partial_max (partial_maxIdx d r b)
        simp only [pick, hcm, Option.getD_some]
      · show cs = pick fin d.partial_sum (partial_sumIdx d r b)
        simp only [pick, hcs, Option.getD_some]
    refine ⟨xsOf d init, tOf d init, pmF, psF, hxr, htr, ?_, ?_, ?_,
      fun z hz => hfr z fun p hzp => hz (Wf_sub (pn_lt (hsz p)) (pi_lt (hsz p)) hzp)⟩
    · intro r b hr hb
      obtain ⟨cm, -, hcm, -, -⟩ := hq r b hr hb
      simp only [pmF, pick, hcm, Option.getD_some]
    · intro r b hr hb
      obtain ⟨-, cs, -, hcs, -⟩ := hq r b hr hb
      simp only [psF, pick, hcs, Option.getD_some]
    · exact ⟨fun hs r hr b hb hok => (hpost r b hr hb).1 hs hok,
        fun hs r hr b hb hok => (hpost r b hr hb).2.1 hs hok,
        fun r hr b hb hok => (hpost r b hr hb).2.2 hok⟩

end Claims.SoftmaxPartials
