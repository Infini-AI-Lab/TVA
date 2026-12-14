import TVA.Proof
import Claim
import Proof.Rat

/-!
# The claim's real-valued error bound is the proof's rational one

The claim states its tolerance over the real numbers (`tol d a b i j`, from `S`, `prod`, `lift`,
`part`, `chunkMax`, `chunkAbs`, `step`, `err`). The proof's invariants carry the same recurrence over
the rationals (`Proof/Rat.lean`), the type of the device fact. Here: the generated definitions at a
row `a i` and a column `fun k => b k j` are the casts of the rational ones, and the finiteness
guards of the generated definitions hold when every element below `K` is finite.
-/

namespace Claims.MatmulE5m2

open TVA
open scoped BigOperators

section
variable {d : Inst} {a b : Nat → Nat → F8E5} {i j : Nat}

theorem S_eq : S d a b i j = ((dotSum (a i) (fun k => b k j) d.K : ℚ) : ℝ) := by
  unfold S dotSum
  push_cast
  rfl

theorem prod_eq (e : Nat) :
    prod d a b i j e = ((prodV (a i) (fun k => b k j) d.K e : ℚ) : ℝ) := by
  unfold prod prodV
  split_ifs <;> simp [FloatV.toReal_eq]

theorem lift_eq (e : Nat) :
    lift d a b i j e = ((liftV (a i) (fun k => b k j) d.K e : ℚ) : ℝ) := by
  unfold lift liftV
  split_ifs <;> simp

theorem part_eq (t : Nat) :
    part d a b i j t = ((partSum (prodV (a i) (fun k => b k j) d.K) t : ℚ) : ℝ) := by
  unfold part partSum
  push_cast
  exact Finset.sum_congr rfl fun e _ => prod_eq e

theorem chunkMax_eq (t : Nat) :
    chunkMax d a b i j t = ((cMaxQ (liftV (a i) (fun k => b k j) d.K) t : ℚ) : ℝ) := by
  unfold chunkMax cMaxQ
  simp only [lift_eq]
  apply le_antisymm
  · exact ciSup_le fun k => by
      exact_mod_cast Finset.le_sup' (fun k : Fin 32 => liftV (a i) (fun k => b k j) d.K (32 * t + k))
        (Finset.mem_univ k)
  · obtain ⟨k, -, hk⟩ := Finset.exists_mem_eq_sup' (Finset.univ_nonempty (α := Fin 32))
      (fun k : Fin 32 => liftV (a i) (fun k => b k j) d.K (32 * t + k))
    rw [hk]
    exact le_ciSup (f := fun k : Fin 32 => (((liftV (a i) (fun k => b k j) d.K (32 * t + k.val) : ℚ)) : ℝ))
      (Finite.bddAbove_range _) k

theorem chunkAbs_eq (t : Nat) :
    chunkAbs d a b i j t = ((cAbsQ (prodV (a i) (fun k => b k j) d.K) t : ℚ) : ℝ) := by
  unfold chunkAbs cAbsQ
  push_cast
  rw [Fin.sum_univ_eq_sum_range (fun k => |((prodV (a i) (fun k => b k j) d.K (32 * t + k) : ℚ) : ℝ)|) 32]
  exact Finset.sum_congr rfl fun k _ => by rw [prod_eq]

theorem step_eq (t : Nat) (E : ℚ) :
    step d a b i j t (E : ℝ) =
      (((1 + Device.sigmaChunk8) * E +
        min (Device.rhoChunk8 * (max |partSum (prodV (a i) (fun k => b k j) d.K) t|
              (cMaxQ (liftV (a i) (fun k => b k j) d.K) t) + E))
          (Device.kappaChunk8 * cAbsQ (prodV (a i) (fun k => b k j) d.K) t +
            Device.rhoLossChunk8 * (max |partSum (prodV (a i) (fun k => b k j) d.K) t|
              (cMaxQ (liftV (a i) (fun k => b k j) d.K) t) + E)) +
        Device.sigmaChunk8 * |partSum (prodV (a i) (fun k => b k j) d.K) (t + 1)| +
        Device.alphaChunk8 : ℚ) : ℝ) := by
  unfold step
  rw [part_eq, part_eq, chunkMax_eq, chunkAbs_eq]
  push_cast
  rfl

theorem err_eq (t : Nat) :
    err d a b i j t = ((errAt (prodV (a i) (fun k => b k j) d.K)
      (liftV (a i) (fun k => b k j) d.K) t : ℚ) : ℝ) := by
  induction t with
  | zero => simp [err, errAt]
  | succ t ih =>
    have h : Int.toNat (((t + 1 : ℕ) : ℤ) - 1) = t := by omega
    simp only [err, h, ih]
    rw [step_eq, errAt_succ]

theorem steps_eq' : steps d = stepsQ d.K := by
  unfold steps stepsQ; omega

theorem tol_eq : tol d a b i j =
    ((tolQ (a i) (fun k => b k j) d.K : ℚ) : ℝ) := by
  unfold tol tolQ
  rw [steps_eq', err_eq]

/-! ## The finiteness guards -/

theorem prod_ok_of (hf : ∀ k, k < d.K → (a i k).isFinite = true ∧ (b k j).isFinite = true) (e : Nat) :
    prod_ok d a b i j e := fun h => hf e h

theorem lift_ok_of (hf : ∀ k, k < d.K → (a i k).isFinite = true ∧ (b k j).isFinite = true) (e : Nat) :
    lift_ok d a b i j e := fun h => hf e h

theorem part_ok_of (hf : ∀ k, k < d.K → (a i k).isFinite = true ∧ (b k j).isFinite = true) (t : Nat) :
    part_ok d a b i j t := fun e _ => prod_ok_of hf e

theorem step_ok_of (hf : ∀ k, k < d.K → (a i k).isFinite = true ∧ (b k j).isFinite = true)
    (t : Nat) (E : ℝ) : step_ok d a b i j t E :=
  ⟨part_ok_of hf t, fun _ _ => lift_ok_of hf _, fun _ _ => prod_ok_of hf _, part_ok_of hf _⟩

theorem err_ok_of (hf : ∀ k, k < d.K → (a i k).isFinite = true ∧ (b k j).isFinite = true) (t : Nat) :
    err_ok d a b i j t := by
  induction t with
  | zero => trivial
  | succ t ih => exact ⟨ih, step_ok_of hf _ _⟩

theorem tol_ok_of (hf : ∀ k, k < d.K → (a i k).isFinite = true ∧ (b k j).isFinite = true) :
    tol_ok d a b i j := err_ok_of hf _

end

end Claims.MatmulE5m2
