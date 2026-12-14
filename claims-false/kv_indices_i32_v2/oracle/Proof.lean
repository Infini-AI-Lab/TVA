import Claim
import TVA.Proof

/-!
# A refutation: `/-- **The claim is false.** -/
theorem refute : ¬ claim.Holds`

The claim says nothing of where a request's row lies: `req_pool_indices[b]` may name a row past
the table. The counterexample: one request (one program), a table of one row of one entry
(`max_context_len = 1`), `int32` indices, no `kv_start_idx`, `req_pool_indices = [1]`,
`seq_lens = [1]`, `kv_indptr = [0, 1]`. Program `0` loads the row `1` (`Step.load`, the value the
memory holds) and converts it, loads `kv_indptr[0]` and the length `1`, converts it, takes the
`//` of `tl.cdiv`, enters the loop's one trip and takes its four conversions (each an `env` and a
`pick`); its next step, the masked load of the table, has lane `0` enabled at element
`1 · 1 + 0 + 0 = 1` of a one-element table: the four bytes after the table, which the launch
was not given. That load is undefined behaviour (`Step.loadUB`), so the launch has the outcome
`ub`, and `Correct` says every outcome is a normal end.
-/

namespace Claims.KvIndicesV2

open TVA

/-- The counterexample: one request whose row `1` is past a one-row table. -/
def bad : Inst where
  max_context_len := 1
  bs := 1
  dP := .i32
  dL := .i32
  hasStart := false
  dS := .i32
  table_len := 1
  kv_total := 1
  maxLen := 1
  req_to_token := ⟨2 ^ 32, 1⟩
  req_pool_indices := ⟨2 ^ 33, 1⟩
  seq_lens := ⟨2 ^ 34, 1⟩
  kv_indptr := ⟨2 ^ 35, 2⟩
  kv_start_idx := ⟨2 ^ 36, 0⟩
  kv_indices := ⟨2 ^ 37, 1⟩

set_option linter.unusedTactic false
set_option linter.unnecessarySeqFocus false
set_option linter.unreachableTactic false

/-- It is covered. -/
theorem bad_ok : bad.ok where
  max_context_len_int32 := by norm_num [bad]
  dP_dtype := by decide
  dL_dtype := by decide
  dS_dtype := by decide
  bs_le := by norm_num [bad]
  mcl_le := by norm_num [bad]
  maxLen_le := by norm_num [bad]
  ds_none := by norm_num [bad]
  start_nz := by norm_num [bad]
  translated := by norm_num [bad, Translated.Claims.KvIndicesV2.create_flashinfer_kv_indices_triton_ok, Translated.Claims.KvIndicesV2.gen_create_flashinfer_kv_indices_triton_i64_i64_i64_ok, Translated.Claims.KvIndicesV2.gen_create_flashinfer_kv_indices_triton_i64_i64_i32_ok, Translated.Claims.KvIndicesV2.gen_create_flashinfer_kv_indices_triton_i64_i64_none_ok, Translated.Claims.KvIndicesV2.gen_create_flashinfer_kv_indices_triton_i64_i32_i64_ok, Translated.Claims.KvIndicesV2.gen_create_flashinfer_kv_indices_triton_i64_i32_i32_ok, Translated.Claims.KvIndicesV2.gen_create_flashinfer_kv_indices_triton_i64_i32_none_ok, Translated.Claims.KvIndicesV2.gen_create_flashinfer_kv_indices_triton_i32_i64_i64_ok, Translated.Claims.KvIndicesV2.gen_create_flashinfer_kv_indices_triton_i32_i64_i32_ok, Translated.Claims.KvIndicesV2.gen_create_flashinfer_kv_indices_triton_i32_i64_none_ok, Translated.Claims.KvIndicesV2.gen_create_flashinfer_kv_indices_triton_i32_i32_i64_ok, Translated.Claims.KvIndicesV2.gen_create_flashinfer_kv_indices_triton_i32_i32_i32_ok, Translated.Claims.KvIndicesV2.gen_create_flashinfer_kv_indices_triton_i32_i32_none_ok, tl.py.floordiv, Int.fdiv_eq_ediv] <;> dsimp only [bad] <;> norm_num [Translated.Claims.KvIndicesV2.create_flashinfer_kv_indices_triton_ok, Translated.Claims.KvIndicesV2.gen_create_flashinfer_kv_indices_triton_i64_i64_i64_ok, Translated.Claims.KvIndicesV2.gen_create_flashinfer_kv_indices_triton_i64_i64_i32_ok, Translated.Claims.KvIndicesV2.gen_create_flashinfer_kv_indices_triton_i64_i64_none_ok, Translated.Claims.KvIndicesV2.gen_create_flashinfer_kv_indices_triton_i64_i32_i64_ok, Translated.Claims.KvIndicesV2.gen_create_flashinfer_kv_indices_triton_i64_i32_i32_ok, Translated.Claims.KvIndicesV2.gen_create_flashinfer_kv_indices_triton_i64_i32_none_ok, Translated.Claims.KvIndicesV2.gen_create_flashinfer_kv_indices_triton_i32_i64_i64_ok, Translated.Claims.KvIndicesV2.gen_create_flashinfer_kv_indices_triton_i32_i64_i32_ok, Translated.Claims.KvIndicesV2.gen_create_flashinfer_kv_indices_triton_i32_i64_none_ok, Translated.Claims.KvIndicesV2.gen_create_flashinfer_kv_indices_triton_i32_i32_i64_ok, Translated.Claims.KvIndicesV2.gen_create_flashinfer_kv_indices_triton_i32_i32_i32_ok, Translated.Claims.KvIndicesV2.gen_create_flashinfer_kv_indices_triton_i32_i32_none_ok, tl.py.floordiv, Int.fdiv_eq_ediv]
  req_to_token_fits := by intros; simp only [req_to_tokenIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  req_pool_indices_fits := by intros; simp only [req_pool_indicesIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  seq_lens_fits := by intros; simp only [seq_lensIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  kv_indptr_fits := by intros; simp only [kv_indptrIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  kv_start_idx_fits := by intros; simp only [kv_start_idxIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  kv_indices_fits := by intros; simp only [kv_indicesIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  kv_indices_req_to_token_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [kv_indicesIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [req_to_tokenIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  kv_indices_req_pool_indices_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [kv_indicesIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [req_pool_indicesIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  kv_indices_seq_lens_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [kv_indicesIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [seq_lensIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  kv_indices_kv_indptr_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [kv_indicesIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [kv_indptrIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  kv_indices_kv_start_idx_disj := fun _ => Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [kv_indicesIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [kv_start_idxIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  grid_x := by norm_num [bad]
  blocks := by
    intro s hs
    simp only [blockShapes, List.mem_cons, List.mem_nil_iff, or_false] at hs
    subst hs
    all_goals exact tritonOk_of (by decide) (by decide)

/-- The initial memory: exactly the buffers' bytes; `req_pool_indices[0] = 1`, `seq_lens[0] = 1`,
`kv_indptr = [0, 1]`, every other byte `0`. -/
def mem : Mem := fun a =>
  if a = 2 ^ 33 ∨ a = 2 ^ 34 ∨ a = 2 ^ 35 + 4 then some 1
  else if (2 ^ 32 ≤ a ∧ a < 2 ^ 32 + 4) ∨ (2 ^ 33 < a ∧ a < 2 ^ 33 + 4) ∨
      (2 ^ 34 < a ∧ a < 2 ^ 34 + 4) ∨ (2 ^ 35 ≤ a ∧ a < 2 ^ 35 + 8) ∨
      (2 ^ 37 ≤ a ∧ a < 2 ^ 37 + 4) then some 0 else none

/-- A conversion from `int32` to `int64` steps to the sign-extended values. -/
theorem conv_i32_i64 {E : Env} {m : Mem} {α : Type} {P : Platform} {s : Shape} {x : Tensor s I32}
    {k : Tensor s I64 → Prog α} :
    Step E m (.pick (Site.convert P s .i32 .i64 x) k)
      (.next m (k (x.map fun v => (IntV.ofInt v.toInt : I64))) .silent) :=
  Step.pick _ (fun _ => rfl)

/-- A conversion from `int32` to `int32` steps to the same values. -/
theorem conv_i32_i32 {E : Env} {m : Mem} {α : Type} {P : Platform} {s : Shape} {x : Tensor s I32}
    {k : Tensor s I32 → Prog α} :
    Step E m (.pick (Site.convert P s .i32 .i32 x) k)
      (.next m (k (x.map fun v => (IntV.ofInt v.toInt : I32))) .silent) :=
  Step.pick _ (fun _ => rfl)

/-- The only program. -/
def i0 : Fin (launch bad).size := ⟨0, by decide⟩

/-- The launch can end in undefined behaviour: program `0`'s steps up to the load of the table,
whose lane `0` reads past the table. -/
theorem bad_ub (P : Platform) :
    Outcomes ((launch bad).env P) (model bad) (launch bad) mem .ub := by
  have r := (Reach.refl (E := (launch bad).env P) (Config.start (model bad) (launch bad) mem)).tail
    (.step i0 (Step.load (Tensor.scalar (IntV.ofInt 1 : I32)) (by intro i a h; cases h; cases i; show mem.read _ _ = _; decide)))
  have r := r.tail (.step i0 Step.env)
  have r := r.tail (.step i0 conv_i32_i64)
  have r := r.tail (.step i0 (Step.load (Tensor.scalar (IntV.ofInt 0 : I32)) (by intro i a h; cases h; cases i; show mem.read _ _ = _; decide)))
  have r := r.tail (.step i0 (Step.load (Tensor.scalar (IntV.ofInt 1 : I32)) (by intro i a h; cases h; cases i; show mem.read _ _ = _; decide)))
  have r := r.tail (.step i0 Step.env)
  have r := r.tail (.step i0 conv_i32_i32)
  have r := r.tail (.step i0 (Step.pick (Tensor.scalar (IntV.ofInt 1 : I32))
    (by intro i; cases i; decide)))
  have r := r.tail (.step i0 Step.env)
  have r := r.tail (.step i0 conv_i32_i64)
  have r := r.tail (.step i0 Step.env)
  have r := r.tail (.step i0 conv_i32_i64)
  have r := r.tail (.step i0 Step.env)
  have r := r.tail (.step i0 conv_i32_i64)
  have r := r.tail (.step i0 Step.env)
  have r := r.tail (.step i0 conv_i32_i64)
  exact ⟨_, _, r, i0, Step.loadUB ⟨((0 : Fin 512), ()), 2 ^ 32 + 4, by decide,
    by show mem.read _ _ = none; decide⟩⟩

/-- The memory is covered. -/
theorem bad_pre : Pre bad mem := by
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩,
    fun h => by simp [bad] at h, ⟨?_, ?_, ?_, ?_⟩,
    fun _ => (1 : I32), fun _ => (0 : I32),
    fun i => if i = 0 then (0 : I32) else (1 : I32), ?_, fun h => by simp [bad] at h, ?_, ?_, ?_, ?_, ?_⟩
  all_goals first
    | (intro z hz
       simp only [Buf.bytes, bad, DType.bytes, Set.mem_ofPred_eq] at hz
       simp only [mem]
       norm_num at hz ⊢
       split_ifs <;> (try simp) <;> omega)
    | (intro b hb
       have hb0 : b = 0 := by simp only [bad] at hb; omega
       subst hb0
       first | decide | (simp [slen, rpi, sidx, ind, bad, dLInt, dPInt, dSInt]; done))
    | (intro b hb
       have hb0 : b = 0 ∨ b = 1 := by simp only [bad] at hb; omega
       rcases hb0 with rfl | rfl <;> first | decide | (simp [slen, rpi, sidx, ind, bad, dLInt, dPInt, dSInt]; done))
    | (simp only [bad, DType.bytes]; norm_num)

/-- **The claim is false.** -/
theorem refute : ¬ claim.Holds := by
  intro h
  obtain ⟨-, -, hout⟩ := h Device.refPlatform Device.ref_ok bad bad_ok mem bad_pre
  obtain ⟨fin, hfin, -⟩ := hout .ub (bad_ub _)
  cases hfin

end Claims.KvIndicesV2
