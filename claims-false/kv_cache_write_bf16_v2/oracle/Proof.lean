import Claim
import TVA.Proof

/-!
# `theorem refute : ¬ claim.Holds`

Nothing bounds `num_heads * head_size` below `2^31`, yet the tile positions
`tile_i * TILE_SIZE + arange(TILE_SIZE)` are `int32`. Counterexample: one token, 2 heads of
`2^30 + 1` (so `n = 2^31 + 2`), `TILE_SIZE = 2^16` (`2^15 + 1` tiles). The translation splits on the
constant `n = num_heads * head_size` as Triton types it by its value: here a `uint32`, and the
`int32` tile positions are compared after a conversion to `uint32`. In program `(0, 2^15, 0)` the
tile positions `2^31 + k` wrap to `-2^31 + k`; lanes `0` and `1` pass the mask
(`2^31 + k < 2^31 + 2` unsigned), and lane 0's load of `key` reads the element `-2^31`, at the
negative address `2^20 - 2^32`: undefined behaviour.

Before that load the program takes 17 steps (the load of its slot, `0` in the all-zero memory, its
conversions, `//` and `%` by `block_size`, the two conversions of `token_idx`, `//` and `%` of the
tile positions by `head_size`, their two conversions, and the conversion of the tile positions to
`uint32` for the mask). The step lemmas are stated on `bind`s so that the translation's kernel
matches each step syntactically.
-/

namespace Claims.KvCacheWriteV2

open TVA

/-- `num_heads * head_size = 2^31 + 2`. -/
def n : Nat := 2 * (2 ^ 30 + 1)

/-- The counterexample: one token, 2 heads of `2^30 + 1`, one block of one slot, tiles of `2^16`,
`bfloat16` inputs and caches. -/
def bad : Inst where
  kd := DType.bf16
  cd := DType.bf16
  num_tokens := 1
  num_heads := 2
  head_size := 2 ^ 30 + 1
  block_size := 1
  num_blocks := 1
  TILE_SIZE := 2 ^ 16
  key_stride := n
  value_stride := n
  block_stride := n
  page_stride := n
  head_stride := 2 ^ 30 + 1
  key := ⟨2 ^ 20, n⟩
  value := ⟨2 * 2 ^ 34, n⟩
  key_cache := ⟨3 * 2 ^ 34, n⟩
  value_cache := ⟨4 * 2 ^ 34, n⟩
  slot_mapping := ⟨5 * 2 ^ 34, 1⟩
  k_scale := ⟨6 * 2 ^ 34, 1⟩
  v_scale := ⟨7 * 2 ^ 34, 1⟩

/-- `bad` is covered (the fields are proved as `tva-spec` proves an instance's). -/
theorem bad_ok : bad.ok where
  kd_dtype := by decide
  cd_dtype := by decide
  key_stride_int64 := by norm_num [bad, n]
  value_stride_int64 := by norm_num [bad, n]
  block_stride_int64 := by norm_num [bad, n]
  page_stride_int64 := by norm_num [bad, n]
  head_stride_int64 := by norm_num [bad, n]
  tokens_ctx := by norm_num [bad, n]
  hs_lt := by norm_num [bad, n]
  block_size_lt := by norm_num [bad, n]
  key_ext := by norm_num [bad, n]
  value_ext := by norm_num [bad, n]
  cache_ext := by norm_num [bad, n]
  translated := by norm_num [bad, Translated.Claims.KvCacheWriteV2.reshape_and_cache_kernel_flash_ok, Translated.Claims.KvCacheWriteV2.gen_reshape_and_cache_kernel_flash_bf16_bf16_ok, Translated.Claims.KvCacheWriteV2.gen_reshape_and_cache_kernel_flash_bf16_f8e4nv_ok, Translated.Claims.KvCacheWriteV2.gen_reshape_and_cache_kernel_flash_f8e4nv_f8e4nv_ok, tl.py.floordiv, Int.fdiv_eq_ediv] <;> dsimp only [bad, n] <;> norm_num [Translated.Claims.KvCacheWriteV2.reshape_and_cache_kernel_flash_ok, Translated.Claims.KvCacheWriteV2.gen_reshape_and_cache_kernel_flash_bf16_bf16_ok, Translated.Claims.KvCacheWriteV2.gen_reshape_and_cache_kernel_flash_bf16_f8e4nv_ok, Translated.Claims.KvCacheWriteV2.gen_reshape_and_cache_kernel_flash_f8e4nv_f8e4nv_ok, tl.py.floordiv, Int.fdiv_eq_ediv]
  key_fits := by intros; simp only [keyIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  value_fits := by intros; simp only [valueIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  key_cache_fits := by intros; simp only [key_cacheIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  value_cache_fits := by intros; simp only [value_cacheIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  slot_mapping_fits := by intros; simp only [slot_mappingIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  k_scale_fits := by intros; simp only [k_scaleIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  v_scale_fits := by intros; simp only [v_scaleIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  key_cache_inj := by intros; simp only [key_cacheIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  value_cache_inj := by intros; simp only [value_cacheIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  key_cache_key_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, n, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, i1, i2, i3, h0, h1, h2, h3, rfl⟩; simp only [key_cacheIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, i1, i2, h0, h1, h2, rfl⟩; simp only [keyIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  key_cache_value_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, n, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, i1, i2, i3, h0, h1, h2, h3, rfl⟩; simp only [key_cacheIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, i1, i2, h0, h1, h2, rfl⟩; simp only [valueIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  key_cache_value_cache_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, n, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, i1, i2, i3, h0, h1, h2, h3, rfl⟩; simp only [key_cacheIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, i1, i2, i3, h0, h1, h2, h3, rfl⟩; simp only [value_cacheIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  key_cache_slot_mapping_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, n, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, i1, i2, i3, h0, h1, h2, h3, rfl⟩; simp only [key_cacheIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [slot_mappingIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  key_cache_k_scale_disj := fun _ => Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, n, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, i1, i2, i3, h0, h1, h2, h3, rfl⟩; simp only [key_cacheIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [k_scaleIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  key_cache_v_scale_disj := fun _ => Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, n, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, i1, i2, i3, h0, h1, h2, h3, rfl⟩; simp only [key_cacheIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [v_scaleIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  value_cache_key_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, n, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, i1, i2, i3, h0, h1, h2, h3, rfl⟩; simp only [value_cacheIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, i1, i2, h0, h1, h2, rfl⟩; simp only [keyIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  value_cache_value_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, n, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, i1, i2, i3, h0, h1, h2, h3, rfl⟩; simp only [value_cacheIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, i1, i2, h0, h1, h2, rfl⟩; simp only [valueIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  value_cache_slot_mapping_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, n, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, i1, i2, i3, h0, h1, h2, h3, rfl⟩; simp only [value_cacheIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [slot_mappingIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  value_cache_k_scale_disj := fun _ => Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, n, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, i1, i2, i3, h0, h1, h2, h3, rfl⟩; simp only [value_cacheIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [k_scaleIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  value_cache_v_scale_disj := fun _ => Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, n, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, i1, i2, i3, h0, h1, h2, h3, rfl⟩; simp only [value_cacheIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [v_scaleIdx, bad, n, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  grid_x := by norm_num [bad, n]
  grid_y := by norm_num [bad, n]
  grid_size := by norm_num [bad, n]
  dtypes := by decide
  blocks := by
    intro s hs
    simp only [blockShapes, List.mem_cons, List.mem_nil_iff, or_false] at hs
    subst hs
    all_goals exact tritonOk_of (by decide) (by decide)

/-- The memory every byte of which is present and `0` (`testMem`) reads `0` at an aligned address. -/
theorem readBytes_testMem : ∀ (n : Nat) (a : Int),
    testMem.readBytes a n = some (List.replicate n 0) := by
  intro n
  induction n with
  | zero => intro a; rfl
  | succ n ih =>
    intro a
    show (match testMem a, testMem.readBytes (a + 1) n with
      | some b, some bs => some (b :: bs)
      | _, _ => none) = _
    rw [ih (a + 1)]
    rfl

theorem oracleMem_read {d : DType} {a : Int} (h : Mem.Aligned d a) :
    testMem.read d a = some (DType.ofBits d 0) := by
  simp only [Mem.read, h, ↓reduceIte, readBytes_testMem, Option.map_some]
  have hlv : ∀ n : Nat, Bytes.leValue (List.replicate n 0) = 0 := by
    intro n
    induction n with
    | zero => rfl
    | succ n ih => simp only [List.replicate, Bytes.leValue, ih]; norm_num
  rw [hlv]

theorem bad_pre : Pre bad testMem := by
  refine ⟨⟨?_, ?_, ?_, fun _ _ => by simp [testMem]⟩, ⟨?_, ?_, ?_, fun _ _ => by simp [testMem]⟩,
    ⟨?_, ?_, ?_, fun _ _ => by simp [testMem]⟩, ⟨?_, ?_, ?_, fun _ _ => by simp [testMem]⟩,
    ⟨?_, ?_, ?_, fun _ _ => by simp [testMem]⟩, fun h => absurd rfl h, fun h => absurd rfl h,
    fun _ => DType.ofBits .i64 0, ?_, ?_, ?_⟩
  rotate_left 15
  · intro i0 hi0
    simp only [slot_mappingIdx]
    have h0 : i0 = 0 := by simp only [bad] at hi0; omega
    subst h0
    exact oracleMem_read (by simp only [bad, Buf.ptr_addr, DType.bytes]; norm_num [Mem.Aligned]; decide)
  · intro t _
    have h0 : (DType.ofBits .i64 0).toInt = 0 := by decide +kernel
    rw [h0]; simp [bad]
  · intro t ht u hu _
    simp only [bad] at ht hu
    omega
  all_goals (simp only [bad, n, DType.bytes]; norm_num)

/-- A scalar load that a program runs first, at a valid address. -/
theorem step_load1 {E : Env} {m : Mem} {d : DType} {β : Type} (p : Ptr d) (v : d.Val)
    (h : m.read d p.addr = some v) (f : d.Val → Prog β) :
    Step E m ((tl.load1 p).bind f)
      (.next m (f v) { reads := accBytes d (s := []) (fun _ => some p.addr) }) := by
  show Step E m (Prog.load d [] (fun _ => some p.addr) (fun v => (Prog.ret v.item).bind f)) _
  exact Step.load (Tensor.scalar v) (fun _ a ha => by cases ha; exact h)

/-- The `pick` step of a conversion `int32 → uint32`: the same bits, read unsigned. -/
theorem step_cvt_u32 {E : Env} {m : Mem} {s : Shape} {β : Type} (x : Tensor s DType.i32.Val)
    (f : Tensor s DType.u32.Val → Prog β) :
    Step E m ((Prog.pick (Site.convert E.P s .i32 .u32 x) Prog.ret).bind f)
      (.next m (f (x.map fun (v : I32) => (IntV.ofInt v.toInt : U32))) .silent) := by
  show Step E m (Prog.pick (Site.convert E.P s .i32 .u32 x) (fun b => (Prog.ret b).bind f)) _
  exact Step.pick (s := Site.convert E.P s .i32 .u32 x) (k := fun b => (Prog.ret b).bind f)
    (x.map fun (v : I32) => (IntV.ofInt v.toInt : U32)) (fun _ => rfl)

/-- `x // y` by a constant divisor `c` other than `0` and `-1`. -/
theorem step_idiv {E : Env} {m : Mem} {s : Shape} {w : Nat} {β : Type} (x y : Tensor s (IntV true w))
    (c : IntV true w) (hy : ∀ i, y.get i = c) (h0 : c.bits ≠ 0) (h1 : c.bits ≠ -1)
    (f : Tensor s (IntV true w) → Prog β) :
    Step E m ((tl.idiv x y).bind f)
      (.next m (f ⟨fun i => ⟨(x.get i).bits.sdiv c.bits⟩⟩) .silent) := by
  show Step E m (Prog.pick (Site.lanes s _ fun i => (x.get i).div? (y.get i))
    (fun b => (Prog.ret b).bind f)) _
  exact Step.pick (s := Site.lanes s _ fun i => (x.get i).div? (y.get i))
    (k := fun b => (Prog.ret b).bind f) ⟨fun i => ⟨(x.get i).bits.sdiv c.bits⟩⟩
    (fun i => by
      simp only [hy i, IntV.div?]; rw [ite_eq_right h0, ite_eq_left trivial, ite_eq_right (fun h => h1 h.2)])

/-- `x % y` by a constant divisor `c` other than `0` and `-1`. -/
theorem step_irem {E : Env} {m : Mem} {s : Shape} {w : Nat} {β : Type} (x y : Tensor s (IntV true w))
    (c : IntV true w) (hy : ∀ i, y.get i = c) (h0 : c.bits ≠ 0) (h1 : c.bits ≠ -1)
    (f : Tensor s (IntV true w) → Prog β) :
    Step E m ((tl.irem x y).bind f)
      (.next m (f ⟨fun i => ⟨(x.get i).bits.srem c.bits⟩⟩) .silent) := by
  show Step E m (Prog.pick (Site.lanes s _ fun i => (x.get i).rem? (y.get i))
    (fun b => (Prog.ret b).bind f)) _
  exact Step.pick (s := Site.lanes s _ fun i => (x.get i).rem? (y.get i))
    (k := fun b => (Prog.ret b).bind f) ⟨fun i => ⟨(x.get i).bits.srem c.bits⟩⟩
    (fun i => by
      simp only [hy i, IntV.rem?]; rw [ite_eq_right h0, ite_eq_left trivial, ite_eq_right (fun h => h1 h.2)])

theorem bad_ub (P : Platform) :
    Outcomes ((launch bad).env P) (model bad) (launch bad) testMem .ub := by
  have r0 : Reach ((launch bad).env P) (Config.start (model bad) (launch bad) testMem) []
      ⟨testMem, Function.update (Config.start (model bad) (launch bad) testMem).progs
        ⟨2 ^ 15, by decide⟩
        ((Config.start (model bad) (launch bad) testMem).progs ⟨2 ^ 15, by decide⟩)⟩ := by
    rw [Function.update_eq_self]; exact .refl _
  have r1 := Reach.step_update r0 (step_load1 _ (DType.ofBits .i64 0) (oracleMem_read (by decide)) _)
  have r2 := Reach.step_update r1 Step.env
  have r3 := Reach.step_update r2 Step.convert_i64_i64
  have r3a := Reach.step_update r3 Step.env
  have r3b := Reach.step_update r3a Step.convert_i32_i64
  have r4 := Reach.step_update r3b (step_idiv _ _ _ (fun _ => rfl) (by decide) (by decide) _)
  have r5 := Reach.step_update r4 (step_irem _ _ _ (fun _ => rfl) (by decide) (by decide) _)
  have r6 := Reach.step_update r5 Step.env
  have r7 := Reach.step_update r6 Step.convert_i32_i64
  have r8 := Reach.step_update r7 Step.env
  have r9 := Reach.step_update r8 Step.convert_i32_i64
  have r10 := Reach.step_update r9 (step_idiv _ _ _ (fun _ => rfl) (by decide) (by decide) _)
  have r11 := Reach.step_update r10 (step_irem _ _ _ (fun _ => rfl) (by decide) (by decide) _)
  have r12 := Reach.step_update r11 Step.env
  have r13 := Reach.step_update r12 Step.convert_i32_i64
  have r14 := Reach.step_update r13 Step.env
  have r15 := Reach.step_update r14 Step.convert_i32_i64
  -- `n < 2 ^ 31` is false and `n < 2 ^ 32` true: the mask's constant is a `uint32`
  have r16 := Reach.step_update r15 Step.env
  have r17 := Reach.step_update r16 (step_cvt_u32 _ _)
  refine ⟨_, _, r17, ⟨2 ^ 15, by decide⟩, ?_⟩
  simp only [Function.update_self]
  exact Step.loadUB ⟨((0 : Fin (2 ^ 16)), ()), 2 ^ 20 - 2 ^ 32, by decide, by decide⟩

theorem refute : ¬ claim.Holds :=
  Claim.not_holds_of_ub claim Device.ref_ok bad_ok bad_pre (bad_ub _)

end Claims.KvCacheWriteV2
