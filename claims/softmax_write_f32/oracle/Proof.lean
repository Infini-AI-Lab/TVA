import TVA.Proof
import Proof.Consts
import Proof.Enc
import Proof.Lane
import Proof.Mode
import Proof.Final
import Proof.Defs
import Proof.Walk

/-!
# `softmax_write_f32`: the proof

The route is `correct_of_safe`, one program of the grid `(R, cdiv(V, BLOCK))` at a time.

1. `Proof.Defs`: program `p` handles row `pn p` and block `pi p`; it reads the block's columns of
   `logits`, with temperatures the row's temperature, and the row's `row_max` and `row_sum` (`Rf`),
   writes the block's columns of row `r` of `out` (`Wf`), and leaves there the claim's clause at
   each column (`Qf`, `ElemPost`).
2. The numerics: `Proof.Enc` (`−∞` through the division and the fusable subtraction),
   `Proof.Lane` (`tl.exp` of a lane within `δ` of `D ≤ 64`, near and far from the maximum, and of a
   `−∞` lane), `Proof.Mode` (the shifted value in each mode), `Proof.Final` (the division by the
   row's sum, and one element in each mode).
3. `Proof.Walk`: each program is `Safe`, one `tl.*` operation at a time.
4. `main`: the launch is valid, the footprints are disjoint, and the programs' results give
   `Post`.
-/

namespace Claims.SoftmaxWrite

open TVA

/-- The program of row `r`, block `b`, as an element of the grid. -/
def progOf (d : Inst) {r b : Nat} (hr : r < d.R) (hb : b < NB d) : Fin (launch d).size :=
  ⟨r + d.R * b, by rw [launch_size]; exact (pid_of hr hb).1⟩

/-- The output's elements. -/
def Wall (d : Inst) : Set Int := d.out.elems (outElems d)

/-- The inputs' elements. -/
def Rall (d : Inst) : Set Int :=
  (d.logits.elems (logitsElems d) ∪ (if d.hasTemps = true then d.temps.elems (tempsElems d) else ∅)) ∪
    (d.row_max.elems (row_maxElems d) ∪ d.row_sum.elems (row_sumElems d))

theorem Wf_sub {d : Inst} {r b : Nat} (hr : r < d.R) : Wf d r b ⊆ Wall d :=
  Buf.elems_mono _ (by rintro k ⟨j, ⟨-, hj, -⟩, rfl⟩; exact ⟨r, j, hr, hj, rfl⟩)

theorem Rf_sub {d : Inst} {r b : Nat} (hr : r < d.R) : Rf d r b ⊆ Rall d := by
  refine Set.union_subset_union (Set.union_subset_union (Buf.elems_mono _ ?_) ?_)
    (Set.union_subset_union (Buf.elems_mono _ ?_) (Buf.elems_mono _ ?_))
  · rintro k ⟨j, ⟨-, hj, -⟩, rfl⟩
    exact ⟨r, j, hr, hj, rfl⟩
  · split_ifs
    · exact Buf.elems_mono _ (fun k hk => ⟨r, hr, hk⟩)
    · exact le_refl _
  · exact fun k hk => ⟨r, hr, hk⟩
  · exact fun k hk => ⟨r, hr, hk⟩

theorem Wall_Rall {d : Inst} (hd : d.ok) : Disjoint (Wall d) (Rall d) := by
  refine Disjoint.union_right (Disjoint.union_right hd.out_logits_disj ?_)
    (Disjoint.union_right hd.out_row_max_disj hd.out_row_sum_disj)
  split_ifs with h
  · exact hd.out_temps_disj h
  · exact Set.disjoint_empty _

/-- A column lies in its block. -/
theorem inBlk_div {d : Inst} (hd : d.ok) {j : Nat} (hj : j < d.V) :
    j / d.BLOCK < NB d ∧ InBlk d (j / d.BLOCK) j := by
  have hB := blk_pos hd
  have h1 : j / d.BLOCK * d.BLOCK ≤ j := Nat.div_mul_le_self _ _
  have h2 : j < j / d.BLOCK * d.BLOCK + d.BLOCK := Nat.lt_div_mul_add hB
  refine ⟨?_, h1, hj, h2⟩
  by_contra hc
  push Not at hc
  have h3 : NB d * d.BLOCK ≤ j / d.BLOCK * d.BLOCK := Nat.mul_le_mul_right _ hc
  have h4 : d.V + d.BLOCK - 1 < (d.V + d.BLOCK - 1) / d.BLOCK * d.BLOCK + d.BLOCK :=
    Nat.lt_div_mul_add hB
  simp only [NB] at h3
  omega

/-- The write footprints of distinct blocks are disjoint. -/
theorem Wf_disj {d : Inst} (hd : d.ok) {r b r' b' : Nat} (hr : r < d.R) (hr' : r' < d.R)
    (hne : ¬ (r = r' ∧ b = b')) : Disjoint (Wf d r b) (Wf d r' b') := by
  refine Buf.elems_disjoint _ ?_
  rw [Set.disjoint_left]
  rintro k ⟨j, ⟨hj1, hj2, hj3⟩, rfl⟩ ⟨j', ⟨hj1', hj2', hj3'⟩, he⟩
  obtain ⟨hrr, hjj⟩ := hd.out_inj r j r' j' hr hj2 hr' hj2' he
  subst hrr hjj
  apply hne
  refine ⟨rfl, ?_⟩
  have hB := blk_pos hd
  by_contra hbb
  rcases Nat.lt_or_gt_of_ne hbb with h | h
  · have : (b + 1) * d.BLOCK ≤ b' * d.BLOCK := Nat.mul_le_mul_right _ h
    rw [Nat.succ_mul] at this; omega
  · have : (b' + 1) * d.BLOCK ≤ b * d.BLOCK := Nat.mul_le_mul_right _ h
    rw [Nat.succ_mul] at this; omega

/-- **The claim.** -/
theorem main : claim.Holds := by
  intro P hP d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  have hsz : ∀ p : Fin (launch d).size, (p : Nat) < d.R * NB d :=
    fun p => lt_of_lt_of_eq p.isLt (launch_size d)
  refine correct_of_safe (fun p => Rf d (pn d p) (pi d p)) (fun p => Wf d (pn d p) (pi d p))
    (fun p m => Qf d init (pn d p) (pi d p) m) (launch_valid hd)
    (fun p => safe_program hP hd hpre p) ?_ ?_ ?_
  · -- distinct programs: disjoint writes, and no write meets another's reads
    intro p q hpq
    have hp := hsz p
    have hq := hsz q
    refine Disjoint.union_right ?_ ?_
    · exact (Wall_Rall hd).mono (Wf_sub (pn_lt hp)) (Rf_sub (pn_lt hq))
    · refine Wf_disj hd (pn_lt hp) (pn_lt hq) ?_
      rintro ⟨h1, h2⟩
      exact hpq (Fin.ext (pid_inj hp hq h1 h2))
  · intro p
    have hp := hsz p
    exact ((Wall_Rall hd).mono (Wf_sub (pn_lt hp)) (Rf_sub (pn_lt hp))).symm
  · intro fin hloc hfr
    -- each element's output and clause
    have hq : ∀ r j, r < d.R → j < d.V → ∃ o : F32,
        fin.read .f32 (d.out.ptr (outIdx d r j)).addr = some o ∧
        ElemPost d (xsOf d init) (tOf d init) (mOf d init) (sOf d init) r j o := by
      intro r j hr hj
      obtain ⟨hb, hin⟩ := inBlk_div hd hj
      obtain ⟨hpl, hpn, hpi⟩ := pid_of hr hb
      obtain ⟨m, hQ, hag⟩ := hloc (progOf d hr hb)
      have hpn' : pn d (progOf d hr hb) = r := hpn
      have hpi' : pi d (progOf d hr hb) = j / d.BLOCK := hpi
      rw [hpn', hpi'] at hQ
      rw [hpn', hpi'] at hag
      obtain ⟨o, ho, hpost⟩ := hQ j hin
      refine ⟨o, ?_, hpost⟩
      rw [← ho]
      exact Mem.read_congr fun x hx => hag x (Or.inr (d.out.span_sub_elems
        (show outIdx d r j ∈ oBlk d r (j / d.BLOCK) from ⟨j, hin, rfl⟩) hx))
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
    have hmr : ∀ i0, i0 < d.R →
        init.read .f32 (d.row_max.ptr (row_maxIdx d i0)).addr = some (mOf d init i0) := by
      intro i0 h0
      obtain ⟨v, hv⟩ := Buf.read_some d.row_max hpre.2.2.1 (hd.row_max_fits i0 h0)
      simp only [mOf]
      rw [hv]
      rfl
    have hsr : ∀ i0, i0 < d.R →
        init.read .f32 (d.row_sum.ptr (row_sumIdx d i0)).addr = some (sOf d init i0) := by
      intro i0 h0
      obtain ⟨v, hv⟩ := Buf.read_some d.row_sum hpre.2.2.2.1 (hd.row_sum_fits i0 h0)
      simp only [sOf]
      rw [hv]
      rfl
    let outF := fun r j => (fin.read .f32 (d.out.ptr (outIdx d r j)).addr).getD default
    refine ⟨xsOf d init, tOf d init, mOf d init, sOf d init, outF, hxr, htr, hmr, hsr, ?_, ⟨?_⟩,
      fun z hz => hfr z fun p hzp => hz (Wf_sub (pn_lt (hsz p)) hzp)⟩
    · intro r j hr hj
      obtain ⟨o, ho, -⟩ := hq r j hr hj
      simp only [outF, ho, Option.getD_some]
    · intro r hr j hj hok
      obtain ⟨o, ho, hpost⟩ := hq r j hr hj
      have : outF r j = o := by simp only [outF, ho, Option.getD_some]
      rw [this]
      exact hpost hok

end Claims.SoftmaxWrite
