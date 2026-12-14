import Proof.Tgt

/-!
# `kv_cache_write_bf16`: shared facts for the `Safe` proofs of the programs

The program's ids, the read footprint's parts, and the positivity of a slot's block size.
-/

namespace Claims.KvCacheWrite

open TVA

/-- The `x` id of a program is its token. -/
theorem pid0_eq (d : Inst) (i : Fin (launch d).size) :
    tl.program_id ((launch d).ctx i) 0 = (IntV.ofNat (tk d (i : Nat)) : I32) := by
  simp only [tl.program_id, launch_pid0, tk]

/-- The `y` id of a program is its tile. -/
theorem pid1_eq (d : Inst) (i : Fin (launch d).size) :
    tl.program_id ((launch d).ctx i) 1 = (IntV.ofNat (ti d (i : Nat)) : I32) := by
  simp only [tl.program_id, launch_pid1, ti]

/-- The slot of a token below `T` is among the bytes the kernel reads. -/
theorem R_sub_slot_elem (d : Inst) {t : Nat} (ht : t < d.num_tokens) :
    Mem.span .i64 (d.slot_mapping.ptr (t : Int)).addr ⊆ R d := by
  refine (d.slot_mapping.span_sub_elems (S := slot_mappingElems d) ⟨t, ht, rfl⟩).trans ?_
  intro x hx; simp only [R, Set.mem_union]; tauto

/-- The source elements of the enabled lanes are in the elements `key` has. -/
theorem giK_mem {d : Inst} (hd : d.ok) {p : Nat} (hp : p < d.num_tokens * numTiles d) {init : Mem}
    {l : Idx [d.TILE_SIZE]} (hen : en d init p l = true) : giK d p l ∈ keyElems d := by
  have hhs : 0 < d.head_size := head_pos hd hp
  have h := pos_lt_vals hen
  simp only [numVals] at h
  refine ⟨tk d p, pos d p l / d.head_size, pos d p l % d.head_size, tk_lt hp, ?_, Nat.mod_lt _ hhs, ?_⟩
  · rwa [Nat.div_lt_iff_lt_mul hhs]
  · simp only [giK, kIdx, keyIdx]
    have := Nat.div_add_mod (pos d p l) d.head_size
    nlinarith

theorem giV_mem {d : Inst} (hd : d.ok) {p : Nat} (hp : p < d.num_tokens * numTiles d) {init : Mem}
    {l : Idx [d.TILE_SIZE]} (hen : en d init p l = true) : giV d p l ∈ valueElems d := by
  have hhs : 0 < d.head_size := head_pos hd hp
  have h := pos_lt_vals hen
  simp only [numVals] at h
  refine ⟨tk d p, pos d p l / d.head_size, pos d p l % d.head_size, tk_lt hp, ?_, Nat.mod_lt _ hhs, ?_⟩
  · rwa [Nat.div_lt_iff_lt_mul hhs]
  · simp only [giV, vIdx, valueIdx]
    have := Nat.div_add_mod (pos d p l) d.head_size
    nlinarith

/-- The key elements the enabled lanes read are among the bytes the kernel reads. -/
theorem R_sub_key {d : Inst} (hd : d.ok) {p : Nat} (hp : p < d.num_tokens * numTiles d) {init : Mem} :
    d.key.elems (Buf.img (giK d p) (en d init p)) ⊆ R d := by
  refine (Buf.elems_mono d.key (fun j hj => ?_ : Buf.img (giK d p) (en d init p) ⊆ keyElems d)).trans ?_
  · obtain ⟨l, hen, rfl⟩ := hj
    exact giK_mem hd hp hen
  · intro x hx; simp only [R, Set.mem_union]; tauto

theorem R_sub_value {d : Inst} (hd : d.ok) {p : Nat} (hp : p < d.num_tokens * numTiles d) {init : Mem} :
    d.value.elems (Buf.img (giV d p) (en d init p)) ⊆ R d := by
  refine (Buf.elems_mono d.value (fun j hj => ?_ : Buf.img (giV d p) (en d init p) ⊆ valueElems d)).trans ?_
  · obtain ⟨l, hen, rfl⟩ := hj
    exact giV_mem hd hp hen
  · intro x hx; simp only [R, Set.mem_union]; tauto

/-- With a quantized cache, the key scale's element is among the bytes the kernel reads. -/
theorem R_sub_kscale {d : Inst} (hm : d.kd ≠ d.cd) :
    Mem.span .f32 (d.k_scale.ptr 0).addr ⊆ R d := by
  refine (d.k_scale.span_sub_elems (S := k_scaleElems d) (j := 0) ⟨0, by norm_num, rfl⟩).trans ?_
  intro x hx; simp only [R, Set.mem_union]; exact Or.inr ⟨hm, Or.inl hx⟩

theorem R_sub_vscale {d : Inst} (hm : d.kd ≠ d.cd) :
    Mem.span .f32 (d.v_scale.ptr 0).addr ⊆ R d := by
  refine (d.v_scale.span_sub_elems (S := v_scaleElems d) (j := 0) ⟨0, by norm_num, rfl⟩).trans ?_
  intro x hx; simp only [R, Set.mem_union]; exact Or.inr ⟨hm, Or.inr hx⟩

/-- A slot in the cache's range makes the cache's block size positive. -/
theorem block_size_pos' {d : Inst} {init : Mem} {t : Nat}
    (hsl0 : 0 ≤ slotAt d init t) (hsl : slotAt d init t < (numSlots d : Int)) :
    0 < d.block_size := by
  rcases Nat.eq_zero_or_pos d.block_size with h0 | h0
  · exfalso
    have hz : numSlots d = 0 := by simp only [numSlots, h0, Nat.mul_zero]
    omega
  · exact h0

/-- The `int64` value of zero. -/
theorem I64_toInt_zero : (IntV.ofInt 0 : I64).toInt = 0 :=
  I64_toInt_ofInt (by norm_num [IntV.SFits])

/-- The `int32` value of zero. -/
theorem I32_toInt_zero : (IntV.ofInt 0 : I32).toInt = 0 :=
  I32_toInt_ofInt (by norm_num [IntV.SFits])

/-- The zero constant converted from `int32` to `int64` is zero. -/
theorem zero_conv_toInt {P : Platform} {z : Tensor [] DType.i64.Val}
    (h : ∀ u, ConvRel P .i32 .i64 (Tensor.scalar (IntV.ofInt 0 : I32)).item (z.get u)) :
    z.item.toInt = 0 := by
  have h1 := conv_i32_i64_toInt (P := P) (h ())
  simpa only [Tensor.item, Tensor.scalar, I32_toInt_zero] using h1

/-- A negative-slot test that succeeds means the slot is negative. -/
theorem lt_zero_of_true {a z : I64} (hz : z.toInt = 0) (h : IntV.lt a z = true) : a.toInt < 0 := by
  rw [IntV.lt_eq, hz, decide_eq_true_eq] at h
  exact h

/-- A negative-slot test that fails means the slot is non-negative. -/
theorem le_zero_of_not_true {a z : I64} (hz : z.toInt = 0) (h : ¬ IntV.lt a z = true) :
    0 ≤ a.toInt := by
  rw [IntV.lt_eq, hz, decide_eq_true_eq] at h
  omega

end Claims.KvCacheWrite
