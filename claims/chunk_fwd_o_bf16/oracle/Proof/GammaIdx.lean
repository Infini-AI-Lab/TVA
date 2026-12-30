import Proof.Consts
import TVA.Proof
import Proof.Peel

/-!
# The `g_gamma` gate's index vector

`tl.convert(tl.arange(0, BT) + 1, float32)` (line 168) is the exact vector `1, …, 64`: an integer
below `2^24` converts to `float32` exactly (`tl.ItofRel.exact`).
-/

open TVA
namespace Claims.ChunkFwdO

variable {E : Env} {R W : Set Int} {α : Type} {Q : α → Mem → Prop} {m : Mem}

/-- **The index vector** `tl.itof(tl.arange(0, BT) + 1)` (the `float32` conversion): lane `i` is finite
with value `i + 1`. -/
theorem safe_gamma_idx {k : Tensor [BT] F32 → Prog α}
    (hk : ∀ nf : Tensor [BT] F32, (∀ i : Fin BT, (nf.get1 i).isFinite = true ∧
      (nf.get1 i).toRat = ((i : Nat) + 1 : ℚ)) → Safe E R W Q m (k nf)) :
    Safe E R W Q m (tl.itof ((tl.arange 0 BT : Tensor [BT] I32) +
      (bc (IntV.ofInt 1 : I32) : Tensor [BT] I32)) >>= k) := by
  have hval : ∀ i : Fin BT, (((tl.arange 0 BT : Tensor [BT] I32) +
      (bc (IntV.ofInt 1 : I32) : Tensor [BT] I32)).get1 i).toInt = (((i : Nat) + 1 : Nat) : Int) := by
    intro i
    show ((tl.arange 0 BT : Tensor [BT] I32).get1 i + (IntV.ofInt 1 : I32)).toInt = _
    have h1 : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := by decide
    exact IntV.add_nat (IntV.I32.toInt_tl_arange (by norm_num [BT]) i) h1
      (by have := i.isLt; simp [BT] at *; omega)
  refine safe_itof (Or.inr (Or.inr (Or.inl rfl))) fun r hr => hk r fun i => ?_
  have h := hr (i, ())
  have h2 : (((tl.arange 0 BT : Tensor [BT] I32) + (bc (IntV.ofInt 1 : I32) : Tensor [BT] I32)).get
      (i, ())).toInt = (((i : Nat) + 1 : Nat) : Int) := hval i
  rw [h2] at h
  obtain ⟨hf, hv, -⟩ := tl.ItofRel.exact Format.binary32_std (by
    have := i.isLt; simp only [BT] at this
    rw [abs_of_nonneg (by positivity)]; show _ ≤ (2 : ℤ) ^ 24; push_cast; omega) h
  refine ⟨hf, ?_⟩
  rw [show r.get1 i = r.get (i, ()) from rfl, hv]
  push_cast; ring

end Claims.ChunkFwdO
