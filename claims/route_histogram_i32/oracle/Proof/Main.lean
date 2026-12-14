import Proof.Private
import Proof.Post

/-!
# `route_histogram_i32`: the launch, and the claim

Every program of the launch is `SafeA` (`safe_private`) with the private reads `Rpriv`, no private
writes and the shared cells `cells d`. `correct_of_safeA` composes them; its last goal is `Post`,
from the per-program `Qset` facts and the replay of all logs (`post_of_shared`).
-/

namespace Claims.RouteHistogram

open TVA
open TVA.Block

/-- **The claim.** -/
theorem main : claim.Holds := by
  intro P _ d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  have hbody : ∀ i : Fin (launch d).size,
      SafeA ((launch d).env P) (Rpriv d) ∅ (cells d)
        (fun (_ : Unit) (log : List AtomicStep) (m : Mem) => Qset d init (i : Nat) log m) [] init
        ((model d).body ((launch d).ctx i)) := by
    intro i
    rw [body_pid (d : Inst) i]
    exact safe_private hd (launch_size (d : Inst) ▸ i.isLt) hpre
  refine correct_of_safeA (fun _ => Rpriv d) (fun _ => (∅ : Set Int)) (cells d)
    (fun i log m => Qset d init (i : Nat) log m) (launch_valid hd) hbody
    (fun i => Qset_perm d init (i : Nat)) (fun i j _ => Set.empty_disjoint _)
    (fun i => Set.disjoint_empty _) (fun i => by simpa using disjoint_cellBytes_Rpriv hd)
    (cells_distinct d) (cells_present hd hpre) ?_
  intro fin G hQ hrep hframe
  obtain ⟨mA, hrep, hAgree⟩ := hrep
  obtain ⟨htokV, hgrpV, hcntV⟩ := hpre
  have hQ' : ∀ i : Fin (launch d).size, ∃ m : Mem, Qset d init (i : Nat) (proj G i) m ∧
      ∀ x ∈ Rpriv d, fin x = m x := by
    intro i
    obtain ⟨m, hm, hx⟩ := hQ i
    exact ⟨m, hm, fun x hx' => hx x (Or.inl hx')⟩
  obtain ⟨hcnt, hfr⟩ := post_of_shared hd hQ' hrep hAgree
    (fun x hx => hframe x hx (fun i h => h))
    (fun b hb => read_pk hcntV (Nat.lt_of_lt_of_le hb hd.counts_len))
  · have hread : ∀ b, b < d.numBuckets →
        pk fin d.counts b = cntV d init b + IntV.ofNat (pairCount d init b) := by
      intro b hb
      simp only [pk, hcnt b hb, Option.getD_some]
    refine ⟨tsV d init, giV d init, cntV d init, pk fin d.counts, ?_, ?_, ?_, ?_, ⟨?_⟩, hfr⟩
    · intro i0 hi0
      exact read_pk htokV (hd.tokenSlots_fits i0 hi0)
    · intro hg i0 hi0
      exact read_pk (hgrpV hg) (hd.groupIds_fits hg i0 hi0)
    · intro i0 hi0
      exact read_pk hcntV (hd.counts_fits i0 hi0)
    · intro i0 hi0
      show fin.read DType.i32 (d.counts.ptr (i0 : Int)).addr = some (pk fin d.counts i0)
      rw [hread i0 hi0]
      exact hcnt i0 hi0
    · intro b hb
      rw [hread b hb, toInt_add_ofNat]
      simp [pairCount]

end Claims.RouteHistogram
