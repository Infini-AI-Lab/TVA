import Proof.Consts
import TVA.Proof

/-!
# Float operations on one lane

The kernel's IEEE operations on a single lane are the kit's (`FloatV.NaNEq.mul_err_f32`,
`sub_err_f32`, `cvt_err_f32_bf16`, `FloatV.hostF32_err_real`). Only the fusable sum keeps a
local form, with the room `2^105` and the subnormal term written `4·2^-150` as the epilogue's
bounds use it.
-/

open TVA
namespace Claims.ChunkFwdO

/-- `x + y` that a product may feed (`AddRel`, fused or not) on `float32`, with
`|x| + |y| ≤ 2^105` (`FloatV.AddRel.err_f32`). -/
theorem addc32_lane {x y r : F32} {fusion : Bool} (hx : x.isFinite = true)
    (hy : y.isFinite = true) (hmax : |x.toReal| + |y.toReal| ≤ 2 ^ 105)
    (hr : AddRel fusion x y r) :
    r.isFinite = true ∧ |r.toReal - (x.toReal + y.toReal)| ≤
      3 * 2 ^ (-24 : ℤ) * (|x.toReal| + |y.toReal|) + 4 * 2 ^ (-150 : ℤ) := by
  obtain ⟨hf, he⟩ := FloatV.AddRel.err_f32 hr hx hy (hmax.trans (by norm_num))
  exact ⟨hf, by linarith [show (2 : ℝ) ^ (-148 : ℤ) = 4 * 2 ^ (-150 : ℤ) by norm_num]⟩

end Claims.ChunkFwdO
