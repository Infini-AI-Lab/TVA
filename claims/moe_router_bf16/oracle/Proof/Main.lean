import Proof.Defs
import TVA.Proof
import Proof.Setup
import Proof.Spine

/-!
# The claim from the programs

`correct_of_safe` turns the per-program `safe_program` into `Correct` for the launch.
-/

namespace Claims.MoeRouter

open TVA

/-- **The claim**, from `safe_program`, the disjoint footprints and `post_of_q`. -/
theorem main_holds : claim.Holds := by
  intro P hP d hd init hpre
  obtain ⟨hvx, hvw, hvo, hvi, xs, ws, hxr, hwr, hA⟩ := hpre
  have hsafe : ∀ i : Fin (launch d).size, Safe ((launch d).env P) (R d init i) (W d init i)
      (fun _ m => Q d xs ws i m) init ((model d).body ((launch d).ctx i)) := fun i =>
    safe_program hd (hP.mathTotal _ _) hP.expF32 (hP.divTotal _) hP.divFull hP.sumDepth
      hvx hvw hvo hvi hxr hwr hA i
  have hpost' : ∀ fin, (∀ i : Fin (launch d).size, ∃ m, Q d xs ws i m ∧ ∀ x ∈ R d init i ∪ W d init i, fin x = m x) →
      (∀ x, (∀ i : Fin (launch d).size, x ∉ W d init i) → fin x = init x) → Post d init fin :=
    fun fin hloc hfr => post_of_q hxr hwr hA (fun t ht => by
      obtain ⟨m, hQ, hag⟩ := hloc ⟨t, lt_size ht⟩
      exact q_frame ⟨t, lt_size ht⟩ hag hQ) hfr
  exact correct_of_safe (R d init) (W d init) (fun i m => Q d xs ws i m) (launch_valid hd) hsafe
    (hdisj hd init) (hRW hd init) hpost'

end Claims.MoeRouter
