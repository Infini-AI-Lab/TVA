import Claim
import TVA.Proof

/-!
# A refutation: `theorem refute : ¬ claim.Holds`

The claim lets `BLOCK_SIZE` be any size up to `2^20`, but Triton accepts only power-of-two block
shapes (`Shape.TritonOk`). The counterexample: `n = 1`, `BLOCK_SIZE = 3` (one program), `p = 0.5`,
seed `123`. It is covered, but the launch's block shape `[3]` is not one Triton accepts, so the
launch is not `Launch.Valid`, which `Correct` requires.
-/

namespace Claims.SeededDropoutV2

open TVA

/-- The counterexample: one element and a block of three. -/
def bad : Inst where
  n := 1
  BLOCK_SIZE := 3
  p := FloatV.ofPat 0x3FE0000000000000
  seed := 123
  x := ⟨2 ^ 34, 1⟩
  output := ⟨2 * 2 ^ 34, 1⟩

theorem bad_ok : bad.ok where
  n_int32 := by norm_num [bad]
  seed_pyint := by norm_num [bad]
  block_le := by norm_num [bad]
  translated := by
    norm_num [bad, Translated.Claims.SeededDropoutV2._seeded_dropout_ok,
      Translated.Claims.SeededDropoutV2.gen__seeded_dropout_i32_ok,
      Translated.Claims.SeededDropoutV2.gen__seeded_dropout_i64_ok, tl.py.floordiv, Int.fdiv_eq_ediv]
  x_fits := by intros; simp only [xIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  output_fits := by intros; simp only [outputIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  output_x_disj := Buf.elems_disjoint_of _ _
    (by
      rw [Set.disjoint_left]; intro z hz hz'
      simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true,
        ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [outputIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [xIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  grid_x := by norm_num [bad]

theorem bad_pre : Pre bad testMem :=
  ⟨⟨by norm_num [bad], by norm_num [bad, DType.bytes], by norm_num [bad, DType.bytes],
      fun _ _ => by simp [testMem]⟩, ⟨by norm_num [bad], by norm_num [bad, DType.bytes], by norm_num [bad, DType.bytes],
      fun _ _ => by simp [testMem]⟩⟩

/-- `3` is not a power of two. -/
theorem three_ne_pow (e : Nat) : 3 ≠ 2 ^ e := by
  rcases e with _ | _ | e
  · decide
  · decide
  · intro h
    have : 2 ^ 2 ≤ 2 ^ (e + 2) := Nat.pow_le_pow_right (by norm_num) (by omega)
    omega

/-- The launch is not valid: its block shape `[3]` is not one Triton accepts. -/
theorem bad_invalid : ¬ (launch bad).Valid := by
  intro hv
  obtain ⟨e, he⟩ := (hv.2.2.2.2.2.2.2 [3] (by simp [launch, blockShapes, bad, Launch.grid1])).1 3 (by simp)
  exact three_ne_pow e he

/-- **The claim is false.** -/
theorem refute : ¬ claim.Holds := by
  intro h
  exact bad_invalid (h Device.refPlatform Device.ref_ok bad bad_ok testMem bad_pre).1

end Claims.SeededDropoutV2
