import Claim
import TVA.Proof

/-!
# `theorem refute : ¬ claim.Holds`

The conditions bound `K ≤ 2^20` and `D ≤ 2^17` but not their product, and the launch passes
`input.stride(0) = K * D` as an `int32`. Counterexample: `T = 2`, `K = 2^20`, `D = 2^11`
(`K * D = 2^31`), `BLOCK_M = BLOCK_DIM = 1`, `input` at `2^20`. The argument `int32(2^31)` is
`-2^31`; the kernel widens it to `int64` (still `-2^31`). Program `1` (token `1`, column `0`)
advances `input_ptr` by `1 * (-2^31)` elements. Before its first memory access it takes ten silent
steps: the `env` and `pick` of the four `int32 → int64` conversions (the three strides and
`offs_token`), then, in the first trip of the `topk_num` loop (peeled with `tl.forRange_peel`), of the
loop index's conversion and of `other=0.`'s conversion to `bfloat16`. Its first load then has lane
`0` enabled (`1 < 2`, `0 < 2^11`) at the address `2^20 - 2^32 < 0`: undefined behaviour.
-/

namespace Claims.MoeSumReduceV2

open TVA

/-- The counterexample: two tokens of `2^20` rows of `2^11` columns, blocks of one element. -/
def bad : Inst where
  T := 2
  K := 2 ^ 20
  D := 2 ^ 11
  BLOCK_M := 1
  BLOCK_DIM := 1
  routed_scaling_factor := FloatV.ofPat 0x3FF0000000000000
  input := ⟨2 ^ 20, 2 * 2 ^ 31⟩
  output := ⟨2 ^ 40, 2 * 2 ^ 11⟩

/-- `bad` is covered: no condition bounds the product `K * D`. -/
theorem bad_ok : bad.ok where
  T_int32 := by norm_num [bad]
  K_int32 := by norm_num [bad]
  D_int32 := by norm_num [bad]
  T_pos := by norm_num [bad]
  K_le := by norm_num [bad]
  D_dim := by norm_num [bad]
  T_ctx := by norm_num [bad]
  translated := by norm_num [bad, Translated.Claims.MoeSumReduceV2.moe_sum_reduce_kernel_ok, Translated.Claims.MoeSumReduceV2.gen_moe_sum_reduce_kernel_ok, tl.py.floordiv, Int.fdiv_eq_ediv]
  input_fits := by intros; simp only [inputIdx, bad] at *; omega
  output_fits := by intros; simp only [outputIdx, bad] at *; omega
  output_input_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes] at hz hz'; omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [outputIdx, bad] at *; omega)
    (by rintro _ ⟨i0, i1, i2, h0, h1, h2, rfl⟩; simp only [inputIdx, bad] at *; omega)
  grid_x := by norm_num [bad]
  grid_y := by norm_num [bad]
  grid_size := by norm_num [bad]
  blocks := by
    intro s hs
    simp only [blockShapes, List.mem_cons, List.mem_nil_iff, or_false] at hs
    rcases hs with rfl | rfl | rfl | rfl | rfl
    all_goals exact tritonOk_of (by decide) (by decide)

/-- Every storage of `bad` is valid in `testMem`. -/
theorem bad_pre : Pre bad testMem :=
  ⟨⟨by norm_num [bad], by norm_num [bad, DType.bytes], by norm_num [bad, DType.bytes],
      fun _ _ => by simp [testMem]⟩,
    ⟨by norm_num [bad], by norm_num [bad, DType.bytes], by norm_num [bad, DType.bytes],
      fun _ _ => by simp [testMem]⟩⟩

theorem bad_ub (P : Platform) :
    Outcomes ((launch bad).env P) (model bad) (launch bad) testMem .ub := by
  have hpeel := tl.forRange_peel (IntV.ofInt 0 : I32) (IntV.ofNat bad.K : I32) (IntV.ofInt 1 : I32) (2 ^ 20 - 1)
    (by decide) (by decide) (σ := Tensor [bad.BLOCK_M, bad.BLOCK_DIM] F32)
  have r0 : Reach ((launch bad).env P) (Config.start (model bad) (launch bad) testMem) []
      ⟨testMem, Function.update (Config.start (model bad) (launch bad) testMem).progs
        ⟨1, by decide⟩ ((Config.start (model bad) (launch bad) testMem).progs ⟨1, by decide⟩)⟩ := by
    rw [Function.update_eq_self]; exact .refl _
  have r1 := Reach.step_update r0 (Step.of_eq (by
    simp only [Config.start, model, Translated.Claims.MoeSumReduceV2.moe_sum_reduce_kernel,
      Translated.Claims.MoeSumReduceV2.gen_moe_sum_reduce_kernel,
      Translated.Claims.MoeSumReduceV2.gen_moe_sum_reduce_kernel_L89, Prog.bind_eq, hpeel,
      Prog.bind_assoc]
    rfl) Step.env)
  have r2 := Reach.step_update r1 Step.convert_i32_i64
  have r3 := Reach.step_update r2 Step.env
  have r4 := Reach.step_update r3 Step.convert_i32_i64
  have r5 := Reach.step_update r4 Step.env
  have r6 := Reach.step_update r5 Step.convert_i32_i64
  have r7 := Reach.step_update r6 Step.env
  have r8 := Reach.step_update r7 Step.convert_i32_i64
  have r9 := Reach.step_update r8 Step.env
  have r10 := Reach.step_update r9 Step.convert_i32_i64
  have r11 := Reach.step_update r10 Step.env
  have r12 := Reach.step_update r11 Step.convert_f32_bf16
  refine ⟨_, _, r12, ⟨1, by decide⟩, ?_⟩
  simp only [Function.update_self]
  exact Step.loadUB ⟨((0 : Fin 1), (0 : Fin 1), ()), 2 ^ 20 - 2 ^ 32, by decide, by decide⟩

theorem refute : ¬ claim.Holds :=
  Claim.not_holds_of_ub claim Device.ref_ok bad_ok bad_pre (bad_ub _)

end Claims.MoeSumReduceV2
