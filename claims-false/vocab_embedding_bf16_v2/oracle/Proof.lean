import Claim
import TVA.Proof

/-!
# A refutation: `theorem refute : ¬ claim.Holds`

The assumption `ids` bounds an id of the added range only from above (`id - added_offset <
weight_rows`). With an empty original range written as `org_vocab_start_index = 1 >
org_vocab_end_index = 0` (no `require` orders them), `added_offset = added_vocab_start_index + 1`,
so the id `added_vocab_start_index` names the local row `-1`: the weight's row `-1`, the
`weight_stride0` elements before the weight.

The counterexample: two tokens (`int64` ids, both `0`), `hidden_dim = BLOCK_H = 128` (grid
`(2, 1)`), one weight row of stride `128`, the added range `[0, 1)`; `output` (two rows) at `2^34`,
`weight` right after it at `2^34 + 512`, so the weight's row `-1` is `output`'s row `1`. Every byte
present and `0` (`testMem`). It is a **race between programs** (`WellBehaved.noInterRace`):

* program `0` (row `0`) runs up to and including its load of the weight's row `-1`: its event reads
  the bytes of `output`'s row `1`, from `2^34 + 256`;
* then program `1` (row `1`) runs to its store of `output`'s row `1`, which writes those bytes.

The integer steps (`program_id`, the id, the `int32` constants) are taken with their exact values;
the conversion of `other`, the two weight loads and the store are not computed: a configuration
whose next step allowed none would be stuck on undefined behaviour, which `WellBehaved.noUB`
excludes (`Reach.pick`, `Reach.load`, `Reach.store`). The two steps conflict, belong to different
programs and are no atomics: an `InterRace` on a trace of the launch.
-/

namespace Claims.VocabEmbeddingV2

open TVA

/-! ## The counterexample -/

/-- The counterexample: an empty original range `[1, 0)`, the added range `[0, 1)`, two ids `0`;
the weight right after the output, so its row `-1` is the output's row `1`. -/
def bad : Inst where
  idx_t := .i64
  n_tokens := 2
  hidden_dim := 128
  BLOCK_H := 128
  weight_stride0 := 128
  weight_rows := 1
  org_vocab_start_index := 1
  org_vocab_end_index := 0
  num_org_vocab_padding := 0
  added_vocab_start_index := 0
  added_vocab_end_index := 1
  input_ := ⟨2 ^ 35, 2⟩
  weight := ⟨2 ^ 34 + 512, 128⟩
  output := ⟨2 ^ 34, 256⟩

/-- It is covered. -/
theorem bad_ok : bad.ok where
  idx_t_dtype := by decide
  block_le := by norm_num [bad, added_offset]
  hidden_lt := by norm_num [bad, added_offset]
  hidden_dim_ok := by norm_num [bad, added_offset]
  tokens_le := by norm_num [bad, added_offset]
  vocab_range := by norm_num [bad, added_offset]
  offset_range := by norm_num [bad, added_offset]
  stride_lt := by norm_num [bad, added_offset]
  rows_lt := by norm_num [bad, added_offset]
  translated := by
    norm_num [bad, Translated.Claims.VocabEmbeddingV2.vocab_parallel_embedding_kernel_ok,
      Translated.Claims.VocabEmbeddingV2.gen_vocab_parallel_embedding_kernel_i64_ok]
    dsimp only [bad]
  input__fits := by intros; simp only [input_Idx, bad] at *; omega
  weight_fits := by intros; simp only [weightIdx, bad] at *; omega
  output_fits := by intros; simp only [outputIdx, bad] at *; omega
  output_input__disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes] at hz hz'; omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [outputIdx, bad] at *; omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [input_Idx, bad] at *; omega)
  output_weight_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes] at hz hz'; omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [outputIdx, bad] at *; omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [weightIdx, bad] at *; omega)
  grid_x := by norm_num [bad]
  grid_y := by norm_num [bad]
  grid_size := by norm_num [bad]
  blocks := by
    intro s hs
    simp only [blockShapes, List.mem_cons, List.mem_nil_iff, or_false] at hs
    subst hs
    exact tritonOk_of (by decide) (by decide)

/-- The all-zero memory is covered: the ids `0` are in the added range, and `0 - 1 < 1`. -/
theorem bad_pre : Pre bad testMem := by
  have hv_input_ : bad.input_.Valid testMem := ⟨by dsimp only [bad]; norm_num [DType.bytes],
    by dsimp only [bad]; norm_num [DType.bytes], by dsimp only [bad]; norm_num [DType.bytes], fun _ _ => by simp [testMem]⟩
  have hv_weight : bad.weight.Valid testMem := ⟨by dsimp only [bad]; norm_num [DType.bytes],
    by dsimp only [bad]; norm_num [DType.bytes], by dsimp only [bad]; norm_num [DType.bytes], fun _ _ => by simp [testMem]⟩
  have hv_output : bad.output.Valid testMem := ⟨by dsimp only [bad]; norm_num [DType.bytes],
    by dsimp only [bad]; norm_num [DType.bytes], by dsimp only [bad]; norm_num [DType.bytes], fun _ _ => by simp [testMem]⟩
  refine ⟨hv_input_, hv_weight, hv_output, fun _ => DType.ofBits bad.idx_t 0,
    fun i0 h0 => testMem_read (Buf.aligned _ hv_input_ (bad_ok.input__fits i0 h0)), ⟨?_⟩⟩
  intro r hr
  have h0 : idx_tInt (DType.ofBits bad.idx_t 0) = 0 := by decide
  rw [h0]
  norm_num [in_org, in_added, added_offset, bad]

/-- The two programs (rows `0` and `1`). -/
def i0 : Fin (launch bad).size := ⟨0, by decide⟩
def i1 : Fin (launch bad).size := ⟨1, by decide⟩

/-- In a launch without undefined behaviour, some trace has a race: program `0`'s load of the
weight's row `-1` (the output's row `1`), then program `1`'s steps up to its store of that row. -/
theorem bad_race (P : Platform) (hnub : ∀ tr c, Reach ((launch bad).env P)
      (Config.start (model bad) (launch bad) testMem) tr c → ¬ c.StuckUB ((launch bad).env P)) :
    ∃ tr c, Reach ((launch bad).env P) (Config.start (model bad) (launch bad) testMem) tr c ∧
      InterRace tr := by
  have r := Reach.step (Reach.refl (E := (launch bad).env P) (Config.start (model bad) (launch bad) testMem)) i0 Step.env
  have r := Reach.step_update r Step.convert_i32_i64
  have r := Reach.step_update r (Step.load (Tensor.full (DType.ofBits .i64 0 : I64)) (by
    intro i a h
    cases i
    obtain rfl : a = 2 ^ 35 :=
      Option.some.inj (h.symm.trans (by decide : _ = some ((2 : Int) ^ 35)))
    exact testMem_read (by decide)))
  have r := Reach.step_update r Step.env
  have r := Reach.step_update r Step.convert_i64_i64
  have r := Reach.step_update r Step.env
  have r := Reach.step_update r Step.convert_i32_i64
  have r := Reach.step_update r Step.env
  have r := Reach.step_update r Step.convert_i32_i64
  have r := Reach.step_update r Step.env
  have r := Reach.step_update r Step.convert_i32_i64
  have r := Reach.step_update r Step.env
  have r := Reach.step_update r Step.convert_i32_i64
  have r := Reach.step_update r Step.env
  have r := Reach.step_update r Step.convert_i32_i64
  have r := Reach.step_update r Step.env
  obtain ⟨_, r⟩ := Reach.pick hnub r
  obtain ⟨_, r⟩ := Reach.load hnub r
  have hnub1 := Reach.noUB_from hnub r
  have q := Reach.step (Reach.here r) i1 Step.env
  have q := Reach.step_update q Step.convert_i32_i64
  have q := Reach.step_update q (Step.load (Tensor.full (DType.ofBits .i64 0 : I64)) (by
    intro i a h
    cases i
    obtain rfl : a = 2 ^ 35 + 8 :=
      Option.some.inj (h.symm.trans (by decide : _ = some ((2 : Int) ^ 35 + 8)))
    exact testMem_read (by decide)))
  have q := Reach.step_update q Step.env
  have q := Reach.step_update q Step.convert_i64_i64
  have q := Reach.step_update q Step.env
  have q := Reach.step_update q Step.convert_i32_i64
  have q := Reach.step_update q Step.env
  have q := Reach.step_update q Step.convert_i32_i64
  have q := Reach.step_update q Step.env
  have q := Reach.step_update q Step.convert_i32_i64
  have q := Reach.step_update q Step.env
  have q := Reach.step_update q Step.convert_i32_i64
  have q := Reach.step_update q Step.env
  have q := Reach.step_update q Step.convert_i32_i64
  have q := Reach.step_update q Step.env
  obtain ⟨_, q⟩ := Reach.pick hnub1 q
  obtain ⟨_, q⟩ := Reach.load hnub1 q
  have q := Reach.store hnub1 q
  refine ⟨_, _, Reach.trans r q, InterRace.of_steps (by decide) (Or.inr ⟨2 ^ 34 + 256, ?_, ?_⟩) ?_⟩
  · exact ⟨((0 : Fin 128), ()), 2 ^ 34 + 256, by decide, le_refl _, by norm_num [DType.bytes]⟩
  · exact ⟨((0 : Fin 128), ()), 2 ^ 34 + 256, by decide, le_refl _, by norm_num [DType.bytes]⟩
  · rintro ⟨⟨sc, hsc, -⟩, -⟩
    simp at hsc

/-- **The claim is false.** -/
theorem refute : ¬ claim.Holds :=
  Claim.not_holds_of_not_wellBehaved claim Device.ref_ok bad_ok bad_pre fun hwb => by
    obtain ⟨tr, c, hr, hrace⟩ := bad_race _ hwb.noUB
    exact hwb.noInterRace tr c hr hrace

end Claims.VocabEmbeddingV2
