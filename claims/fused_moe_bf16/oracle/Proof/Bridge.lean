import TVA.Proof
import Claim
import Proof.Qdefs

/-!
# From the rationals of the loop's arithmetic to the claim's real numbers

`Proof.Tol` bounds the accumulator in `ℚ` against `Q.dotSum`, `Q.tol` and `Q.dotMag` of the values `va`, `vb`
of one row of `A` and one column of `B`. The claim's `dsum`, `tol`, `dotMag` are the same quantities as
real numbers of the tensors' values `A (f / top_k) k` and `B e c k`; these lemmas are the casts, and the
`_ok` finiteness conditions follow from the finiteness of the operands.
-/

namespace Claims.FusedMoe

open TVA

section
variable (d : Inst) (A : Nat → Nat → BF16) (B : Nat → Nat → Nat → BF16) (f e c : Nat)

/-- The row of `A` as a function of `k`. -/
abbrev rowA (f : Nat) : Nat → BF16 := fun k => A (f / d.top_k) k

/-- The column of `B` as a function of `k`. -/
abbrev colB (e c : Nat) : Nat → BF16 := fun k => B e c k

theorem dsum_eq : dsum d A B f e c = ((Q.dotSum (rowA d A f) (colB B e c) d.K : ℚ) : ℝ) := by
  unfold dsum Q.dotSum
  push_cast
  rfl

theorem dotMag_eq : dotMag d A B f e c = ((Q.dotMag (rowA d A f) (colB B e c) d.K : ℚ) : ℝ) := by
  unfold dotMag Q.dotMag Q.magB
  push_cast
  rfl

theorem prodAt_eq (k : Nat) :
    prodAt d A B f e c k = ((Q.prodAt (rowA d A f) (colB B e c) d.K k : ℚ) : ℝ) := by
  unfold prodAt Q.prodAt
  split_ifs <;> push_cast <;> rfl

theorem liftAt_eq (k : Nat) :
    liftAt d A B f e c k = ((Q.liftAt (rowA d A f) (colB B e c) d.K k : ℚ) : ℝ) := by
  unfold liftAt Q.liftAt Q.magB
  split_ifs <;> push_cast <;> rfl

theorem chunkSum_eq (g : Nat) :
    chunkSum d A B f e c g = ((Q.chunkSum (rowA d A f) (colB B e c) d.K g : ℚ) : ℝ) := by
  unfold chunkSum Q.chunkSum
  push_cast
  exact Finset.sum_congr rfl fun i _ => prodAt_eq d A B f e c _

theorem chunkLift_eq (g : Nat) :
    chunkLift d A B f e c g = ((Q.chunkLift (rowA d A f) (colB B e c) d.K g : ℚ) : ℝ) := by
  unfold chunkLift Q.chunkLift
  push_cast
  exact Finset.sum_congr rfl fun i _ => liftAt_eq d A B f e c _

theorem preSum_eq (g : Nat) :
    preSum d A B f e c g = ((Q.preSum (rowA d A f) (colB B e c) d.K g : ℚ) : ℝ) := by
  unfold preSum Q.preSum
  push_cast
  exact Finset.sum_congr rfl fun i _ => chunkSum_eq d A B f e c _

theorem pathMag_eq : pathMag d A B f e c =
    ((Q.pathMag (rowA d A f) (colB B e c) d.BK d.K : ℚ) : ℝ) := by
  unfold pathMag Q.pathMag steps
  push_cast
  refine Finset.sum_congr rfl fun g hg => ?_
  have h : Int.toNat ((g : ℤ) - (g : ℤ) % ((d.BK : ℤ) / 64)) = g - g % (d.BK / 64) := by
    have := Nat.mod_le g (d.BK / 64)
    have h2 : ((g % (d.BK / 64) : ℕ) : ℤ) = (g : ℤ) % ((d.BK : ℤ) / 64) := by push_cast; rfl
    omega
  rw [h, preSum_eq, preSum_eq, chunkLift_eq]

theorem tol_eq : tol d A B f e c = ((Q.tol d.BK d.K (rowA d A f) (colB B e c) : ℚ) : ℝ) := by
  unfold tol Q.tol
  rw [pathMag_eq]
  push_cast
  rfl

/-! ## The finiteness conditions follow from finite operands -/

theorem prodAt_ok_of (hA : ∀ k, k < d.K → (A (f / d.top_k) k).isFinite = true)
    (hB : ∀ k, k < d.K → (B e c k).isFinite = true) (k : Nat) : prodAt_ok d A B f e c k :=
  fun hk => ⟨hA k hk, hB k hk⟩

theorem dotMag_ok_of (hA : ∀ k, k < d.K → (A (f / d.top_k) k).isFinite = true)
    (hB : ∀ k, k < d.K → (B e c k).isFinite = true) : dotMag_ok d A B f e c :=
  fun k hk => ⟨hA k hk, hB k hk⟩

theorem dsum_ok_of (hA : ∀ k, k < d.K → (A (f / d.top_k) k).isFinite = true)
    (hB : ∀ k, k < d.K → (B e c k).isFinite = true) : dsum_ok d A B f e c :=
  fun k hk => ⟨hA k hk, hB k hk⟩

theorem tol_ok_of (hA : ∀ k, k < d.K → (A (f / d.top_k) k).isFinite = true)
    (hB : ∀ k, k < d.K → (B e c k).isFinite = true) : tol_ok d A B f e c := by
  have hp : ∀ k, prodAt_ok d A B f e c k := prodAt_ok_of d A B f e c hA hB
  have hl : ∀ k, liftAt_ok d A B f e c k := fun k hk => ⟨hA k hk, hB k hk⟩
  have hch : ∀ g, chunkSum_ok d A B f e c g := fun g i _ => hp _
  have hcl : ∀ g, chunkLift_ok d A B f e c g := fun g i _ => hl _
  have hps : ∀ g, preSum_ok d A B f e c g := fun g h _ => hch h
  exact fun g _ => ⟨hps _, hps _, hcl _⟩

end

end Claims.FusedMoe
