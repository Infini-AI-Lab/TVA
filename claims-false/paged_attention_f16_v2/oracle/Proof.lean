import Claim
import TVA.Proof

/-!
# A refutation: `theorem refute : ¬ claim.Holds`

The claim bounds the grid `(num_seqs, num_heads, 1)` only by `num_seqs·num_heads < 2^31` and
`num_seqs < 2^31`; CUDA also needs the grid's `y`, `num_heads`, below `2^16` (`Launch.Valid`). The
counterexample: one sequence and `2^16` heads (one key/value head, `HEAD_DIM = 128`,
`PAGE_SIZE = 16`, one page), in a memory of zeros. It is covered, but its launch is not valid,
which `Correct` requires.
-/

namespace Claims.PagedAttentionV2

open TVA

/-- The counterexample: one sequence, `2^16` heads (each storage at its own address, holding exactly
its tensor). -/
def bad : Inst where
  num_seqs := 1
  num_heads := 65536
  num_kv_heads := 1
  HEAD_DIM := 128
  PAGE_SIZE := 16
  QUERIES_PER_KV := 65536
  num_pages := 1
  max_pages := 1
  scale := FloatV.ofPat 0x3FB6A09E667F3BCD
  stride_qs := 8388608
  stride_qh := 128
  stride_kp := 2048
  stride_kt := 128
  stride_kh := 128
  stride_bs := 1
  stride_os := 8388608
  stride_oh := 128
  q := ⟨1 * 2 ^ 34, 8388608⟩
  k_cache := ⟨2 * 2 ^ 34, 2048⟩
  v_cache := ⟨3 * 2 ^ 34, 2048⟩
  block_tables := ⟨4 * 2 ^ 34, 1⟩
  seq_lens := ⟨5 * 2 ^ 34, 1⟩
  out := ⟨6 * 2 ^ 34, 8388608⟩

/-- The value of the double `scale` of `bad`, exactly. -/
theorem bad_scale_toReal : ((FloatV.ofPat 0x3FB6A09E667F3BCD : F64).toReal : ℝ) = (6369051672525773 : ℝ) / 72057594037927936 := by
  have h : (FloatV.ofPat 0x3FB6A09E667F3BCD : F64).toRat = (6369051672525773 : ℚ) / 72057594037927936 := by decide +kernel
  rw [FloatV.toReal, h]; norm_num

/-- The counterexample is covered (as the generated proofs for the instances: every generated
condition except `grid_y`, which the claim leaves out). -/
theorem bad_ok : bad.ok where
  stride_qs_int32 := by norm_num [bad, bad_scale_toReal]
  stride_qh_int32 := by norm_num [bad, bad_scale_toReal]
  stride_kp_int32 := by norm_num [bad, bad_scale_toReal]
  stride_kt_int32 := by norm_num [bad, bad_scale_toReal]
  stride_kh_int32 := by norm_num [bad, bad_scale_toReal]
  stride_bs_int32 := by norm_num [bad, bad_scale_toReal]
  stride_os_int32 := by norm_num [bad, bad_scale_toReal]
  stride_oh_int32 := by norm_num [bad, bad_scale_toReal]
  kv_pos := by norm_num [bad, bad_scale_toReal]
  kv_dvd := by norm_num [bad, bad_scale_toReal]
  seqs_le := by norm_num [bad, bad_scale_toReal]
  head_dim := by norm_num [bad, bad_scale_toReal] <;> exact pow2_of_lt (by decide)
  page_size := by norm_num [bad, bad_scale_toReal] <;> exact pow2_of_lt (by decide)
  max_pages_le := by norm_num [bad, bad_scale_toReal]
  prods_qs := by norm_num [bad, bad_scale_toReal]
  prods_qh := by norm_num [bad, bad_scale_toReal]
  prods_os := by norm_num [bad, bad_scale_toReal]
  prods_oh := by norm_num [bad, bad_scale_toReal]
  prods_bs := by norm_num [bad, bad_scale_toReal]
  prods_kt := by norm_num [bad, bad_scale_toReal]
  prods_kh := by norm_num [bad, bad_scale_toReal]
  scale_range := by first | decide +kernel | (norm_num [bad, bad_scale_toReal] <;> decide)
  translated := by norm_num [bad, Translated.Claims.PagedAttentionV2.paged_attention_kernel_ok, Translated.Claims.PagedAttentionV2.gen_paged_attention_kernel_ok, tl.py.floordiv, Int.fdiv_eq_ediv]
  q_fits := by intros; simp only [qIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  k_cache_fits := by intros; simp only [k_cacheIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  v_cache_fits := by intros; simp only [v_cacheIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  block_tables_fits := by intros; simp only [block_tablesIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  seq_lens_fits := by intros; simp only [seq_lensIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  out_fits := by intros; simp only [outIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  out_inj := by intros; simp only [outIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  out_q_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, i1, i2, h0, h1, h2, rfl⟩; simp only [outIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, i1, i2, h0, h1, h2, rfl⟩; simp only [qIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  out_k_cache_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, i1, i2, h0, h1, h2, rfl⟩; simp only [outIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, i1, i2, i3, h0, h1, h2, h3, rfl⟩; simp only [k_cacheIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  out_v_cache_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, i1, i2, h0, h1, h2, rfl⟩; simp only [outIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, i1, i2, i3, h0, h1, h2, h3, rfl⟩; simp only [v_cacheIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  out_block_tables_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, i1, i2, h0, h1, h2, rfl⟩; simp only [outIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [block_tablesIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  out_seq_lens_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, i1, i2, h0, h1, h2, rfl⟩; simp only [outIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [seq_lensIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  grid_x := by norm_num [bad, bad_scale_toReal]
  grid_size := by norm_num [bad, bad_scale_toReal]
  blocks := by
    intro s hs
    simp only [blockShapes, List.mem_cons, List.mem_nil_iff, or_false] at hs
    rcases hs with rfl | rfl | rfl | rfl | rfl
    all_goals exact tritonOk_of (by decide) (by decide)


/-- Every aligned `int32` read of `testMem` gives `0`. -/
theorem oracleMem_read {a : Int} (ha : Mem.Aligned .i32 a) :
    ∃ v : I32, testMem.read .i32 a = some v ∧ v.toInt = 0 := by
  have hb : testMem.readBytes a 4 = some [0, 0, 0, 0] := by
    simp [Mem.readBytes, testMem]
  unfold Mem.read
  rw [show DType.i32.bytes = 4 from rfl]
  simp only [ha, ite_true, hb, Option.map_some]
  exact ⟨_, rfl, by decide⟩

/-- The counterexample's inputs are covered: every storage is valid in `testMem`, and `seq_lens[0] = 0`. -/
theorem bad_pre : Pre bad testMem := by
  have hv : ∀ {dt : DType} (b : Buf dt), 0 ≤ b.base → b.base + b.len * dt.bytes ≤ 2 ^ 64 →
      b.base % dt.bytes = 0 → b.Valid testMem := fun b h1 h2 h3 => ⟨h1, h2, h3, fun _ _ => by simp [testMem]⟩
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals try exact hv _ (by simp [bad]) (by simp [bad, DType.bytes]) (by simp [bad, DType.bytes])
  obtain ⟨v, hrd, hv0⟩ := oracleMem_read (a := (bad.seq_lens.ptr ((seq_lensIdx bad 0 : ℕ) : ℤ)).addr)
    ⟨by simp [bad, seq_lensIdx, Buf.ptr, DType.bytes], by simp [bad, seq_lensIdx, Buf.ptr, DType.bytes],
      by simp [bad, seq_lensIdx, Buf.ptr, DType.bytes]⟩
  obtain ⟨vb, hrb, -⟩ := oracleMem_read (a := (bad.block_tables.ptr ((block_tablesIdx bad 0 0 : ℕ) : ℤ)).addr)
    ⟨by simp [bad, block_tablesIdx, Buf.ptr, DType.bytes], by simp [bad, block_tablesIdx, Buf.ptr, DType.bytes],
      by simp [bad, block_tablesIdx, Buf.ptr, DType.bytes]⟩
  refine ⟨fun _ => v, fun _ _ => vb, ?_, ?_, ?_⟩
  · intro i0 hi0
    have : i0 = 0 := by simp only [bad] at hi0; omega
    subst this
    exact hrd
  · intro i0 i1 hi0 hi1
    have h0 : i0 = 0 := by simp only [bad] at hi0; omega
    have h1 : i1 = 0 := by simp only [bad] at hi1; omega
    subst h0; subst h1
    exact hrb
  · refine ⟨fun s hs => ?_⟩
    refine ⟨⟨⟨by omega, by omega⟩, by omega⟩, fun j hj hlt => ?_⟩
    omega

/-- The launch is not valid: the grid's `y` is `2^16`. -/
theorem bad_invalid : ¬ (launch bad).Valid := by
  intro hv
  have := hv.2.1
  simp [launch, bad] at this

/-- **The claim is false.** -/
theorem refute : ¬ claim.Holds := by
  intro h
  exact bad_invalid (h Device.refPlatform Device.ref_ok bad bad_ok testMem bad_pre).1

end Claims.PagedAttentionV2
