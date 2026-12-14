import Claim
import TVA.Proof
import Proof.Basic

/-!
# The loop's invariant

After step `t` of the `K`-loop, memory is the initial one, the accumulator's in-bounds lanes hold
finite values within the loop's tolerance of the partial sum over the first `128 · t` terms, and
the three counters have advanced by `128 · t` (bytes of `a`), `(128 / ELEM_PER_BYTE_B) · t`
(bytes of `b`) and `t` (scale blocks).
-/

namespace Claims.BlockScaledMxfp8

open TVA

/-- The state the loop carries: the accumulator and the three offsets. -/
def LoopState : Type := Tensor [128, 256] F32 × I32 × I32 × I32

/-- The translation's loop body (source line 219) of the instance's signature, at the program's
offsets `am bn sm sn`, one trip (`k`): the generated `gen_<sig>_L219` of the `mxfp8` (`b` of
`float8e4nv`) or the `mixed` (`b` of packed `uint8`) signature. -/
def bodyG : Inst → I32 → I32 → I32 → I32 → I32 → LoopState → Prog LoopState
  | ⟨false, M, N, K, a, b, asc, bsc, c⟩, am, bn, sm, sn, k, st =>
      let d : Inst := ⟨false, M, N, K, a, b, asc, bsc, c⟩
      Translated.Claims.BlockScaledMxfp8.gen_block_scaled_matmul_kernel_mxfp8_L219 (aDesc d) (aScaleDesc d) (bDesc d)
        (bScaleDesc d) 1 (epbB d.mixed) 32 128 256 128 1 2 1 rfl rfl am bn sm sn k st
  | ⟨true, M, N, K, a, b, asc, bsc, c⟩, am, bn, sm, sn, k, st =>
      let d : Inst := ⟨true, M, N, K, a, b, asc, bsc, c⟩
      Translated.Claims.BlockScaledMxfp8.gen_block_scaled_matmul_kernel_mixed_L219 (aDesc d) (aScaleDesc d) (bDesc d)
        (bScaleDesc d) 1 (epbB d.mixed) 32 128 256 128 1 2 1 rfl rfl am bn sm sn k st

/-- The loop's invariant at step `t`. -/
def Inv (d : Inst) (init : Mem) (i : Fin (launch d).size) (t : Nat)
    (st : LoopState) (m : Mem) : Prop :=
  m = init ∧
    (∀ l : Idx [128, 256], laneMask d i l = true →
      (st.1.get l).isFinite = true ∧
        |(st.1.get l).toRat - partSum (prods d init (laneRow d i l) (laneCol d i l)) t| ≤
          tol (prods d init (laneRow d i l) (laneCol d i l)) t) ∧
    st.2.1.toInt = ((128 * t : Nat) : Int) ∧
    st.2.2.1.toInt = (((128 / epbB d.mixed) * t : Nat) : Int) ∧
    st.2.2.2.toInt = ((t : Nat) : Int)

end Claims.BlockScaledMxfp8
