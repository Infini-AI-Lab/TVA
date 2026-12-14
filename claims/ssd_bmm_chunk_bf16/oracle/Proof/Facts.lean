import Proof.Defs
import TVA.Proof
import Proof.Base

/-!
# Facts read off the generated `Inst.ok` and `Pre`

The generated conditions state the `int32` fits with integer casts and `32` for the block size; the
walk wants them with natural numbers and `BK`. Each lemma below is one such reading.
-/

namespace Claims.SsdBmm

open TVA

/-- `out.stride(1) = ngroups · chunk_size²` (written `(G·C)·C` in the model) is an `int32`. -/
theorem oC_lt_31 {d : Inst} (hd : d.ok) : oC d < 2 ^ 31 := by
  have h := hd.oC_lt
  unfold oC
  rw [Nat.mul_assoc]
  exact h

/-- The `int32` lane offset of `a_ptrs` does not wrap (`a_fit` in natural numbers). -/
theorem a_fit_nat {d : Inst} (hd : d.ok) : (d.C - 1) * d.aS + (BK - 1) * d.aK < 2 ^ 31 := by
  have h := hd.a_fit
  have hC := hd.C_ge
  have e1 : ((d.C - 1 : ℕ) : ℤ) = (d.C : ℤ) - 1 := by omega
  have e2 : (BK - 1 : ℕ) = 31 := by norm_num [BK]
  have e3 : (((d.C - 1) * d.aS + (BK - 1) * d.aK : ℕ) : ℤ)
      = ((d.C : ℤ) - 1) * d.aS + ((31 * d.aK : ℕ) : ℤ) := by
    rw [e2]; push_cast [e1]; ring
  have h2 : (((d.C - 1) * d.aS + (BK - 1) * d.aK : ℕ) : ℤ) < ((2 ^ 31 : ℕ) : ℤ) := by
    rw [e3]; exact h
  exact_mod_cast h2

/-- The `int32` lane offset of `b_ptrs` does not wrap (`b_fit` in natural numbers). -/
theorem b_fit_nat {d : Inst} (hd : d.ok) : (BK - 1) * d.bK + (d.C - 1) * d.bS < 2 ^ 31 := by
  have h := hd.b_fit
  have hC := hd.C_ge
  have e1 : ((d.C - 1 : ℕ) : ℤ) = (d.C : ℤ) - 1 := by omega
  have e2 : (BK - 1 : ℕ) = 31 := by norm_num [BK]
  have e3 : (((BK - 1) * d.bK + (d.C - 1) * d.bS : ℕ) : ℤ)
      = ((31 * d.bK : ℕ) : ℤ) + ((d.C : ℤ) - 1) * d.bS := by
    rw [e2]; push_cast [e1]; ring
  have h2 : (((BK - 1) * d.bK + (d.C - 1) * d.bS : ℕ) : ℤ) < ((2 ^ 31 : ℕ) : ℤ) := by
    rw [e3]; exact h
  exact_mod_cast h2

/-- The `int32` step `BK · stride_ak` of the pointer tile does not wrap. -/
theorem aK_step_BK {d : Inst} (hd : d.ok) : BK * d.aK < 2 ^ 31 := hd.aK_step

/-- The `int32` step `BK · stride_bk` of the pointer tile does not wrap. -/
theorem bK_step_BK {d : Inst} (hd : d.ok) : BK * d.bK < 2 ^ 31 := hd.bK_step

/-- Every `seq_idx` entry of the tokens is a non-negative `int32` (the `assume`, read off `Pre`). -/
theorem seq_nonneg_of_pre {d : Inst} {init : Mem} (hpre : Pre d init) :
    ∀ t, t < d.T → ∃ w : I32, init.read .i32 (d.seq_idx.ptr (t : Int)).addr = some w ∧
      0 ≤ w.toInt := by
  obtain ⟨_, _, _, _, f, hf, hA⟩ := hpre
  intro t ht
  exact ⟨f t, hf t ht, hA.seq_nonneg t ht⟩

end Claims.SsdBmm
