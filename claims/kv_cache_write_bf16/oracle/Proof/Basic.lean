import Claim
import TVA.Proof

/-!
# `kv_cache_write_bf16`: the model of one program

Helper definitions of the proof (the grid's tile count, the cache's slot count, the flat indices the
kernel computes, the slot read from memory), the facts about the instance that follow from the generated
`Inst.ok` and `Pre`, the grid, the per-program token/tile/lane arithmetic, and the footprints.
-/

namespace Claims.KvCacheWrite

open TVA

/-! ## Helper definitions -/

/-- `nh * hs`: the values of one token's key (and value) row. -/
def numVals (d : Inst) : Nat := d.num_heads * d.head_size

/-- `NB * bs`: the cache's slots. -/
def numSlots (d : Inst) : Nat := d.num_blocks * d.block_size

/-- The grid's `y`: `cdiv(nh * hs, TILE)`. -/
def numTiles (d : Inst) : Nat := (numVals d + d.TILE_SIZE - 1) / d.TILE_SIZE

/-- Position `p` of token `t`'s row of `key`: the storage element `t * key_stride + p`. -/
def kIdx (d : Inst) (t p : Nat) : Nat := t * d.key_stride + p

/-- Position `p` of token `t`'s row of `value`. -/
def vIdx (d : Inst) (t p : Nat) : Nat := t * d.value_stride + p

/-- Element `(b, r, h, e)` of either cache. -/
def kvIdx (d : Inst) (b r h e : Nat) : Nat :=
  b * d.block_stride + r * d.page_stride + h * d.head_stride + e

/-- The `int64` value of `slot[t]` in memory `m` (`0` when absent). -/
def slotAt (d : Inst) (m : Mem) (t : Nat) : Int :=
  match m.read .i64 (d.slot_mapping.ptr (t : Int)).addr with
  | some v => v.toInt
  | none => 0

/-- The cache element that receives component `e` of head `h` of token `t`. -/
def dstIdx (d : Inst) (m : Mem) (t h e : Nat) : Nat :=
  kvIdx d ((slotAt d m t).toNat / d.block_size) ((slotAt d m t).toNat % d.block_size) h e

/-- The cache elements a launch from `m` writes: those of every non-padding token's row. -/
def dstSet (d : Inst) (m : Mem) : Set Nat :=
  {k | ∃ (t h e : Nat), t < d.num_tokens ∧ 0 ≤ slotAt d m t ∧ h < d.num_heads ∧ e < d.head_size ∧
    k = dstIdx d m t h e}

/-! ## Facts from the generated conditions -/

/-- A storage that holds every element `i < n` (a `*_fits` with the identity index) has at least `n`
elements. -/
theorem len_of_fits {n len : Nat} (idx : Nat → Nat) (hid : ∀ i, idx i = i)
    (h : ∀ i, i < n → idx i < len) : n ≤ len := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · exact Nat.zero_le _
  · have := h (n - 1) (by omega); rw [hid] at this; omega

theorem Inst.ok.blocks_facts {d : Inst} (hd : d.ok) : (∃ e, d.TILE_SIZE = 2 ^ e) ∧ d.TILE_SIZE ≤ 2 ^ 20 := by
  have hb := hd.blocks [d.TILE_SIZE] (by simp [blockShapes])
  simpa [Shape.TritonOk] using hb

theorem Inst.ok.tile_pow2 {d : Inst} (hd : d.ok) : ∃ e, d.TILE_SIZE = 2 ^ e := hd.blocks_facts.1

theorem Inst.ok.tile_le {d : Inst} (hd : d.ok) : d.TILE_SIZE ≤ 2 ^ 20 := hd.blocks_facts.2

theorem Inst.ok.tokens_lt {d : Inst} (hd : d.ok) : d.num_tokens < 2 ^ 31 := hd.grid_x

theorem Inst.ok.tokens_ctx {d : Inst} (hd : d.ok) : d.num_tokens ≤ 2 ^ 22 := hd.ctx

theorem Inst.ok.tiles_lt {d : Inst} (hd : d.ok) : numTiles d < 2 ^ 16 := hd.grid_y

theorem Inst.ok.programs_lt {d : Inst} (hd : d.ok) : d.num_tokens * numTiles d < 2 ^ 31 := by
  have h := hd.grid_size
  simpa [numTiles, numVals] using h

/-- The translation's range assumptions at the instance (the dispatcher's row for its dtypes). -/
theorem translated_facts {d : Inst} (hd : d.ok) :
    d.block_size < 2 ^ 63 ∧ d.head_size < 2 ^ 31 ∧ d.num_heads * d.head_size < 2 ^ 31 := by
  have h := hd.translated
  have hdt := hd.dtypes
  clear * - h hdt
  obtain ⟨T, NB, nh, hs, bs, TILE, a1, a2, a3, a4, a5, kd, cd, k, v, kc, vc, sm, ks, vs⟩ := d
  dsimp only at *
  rcases hdt with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
    simp only [Translated.Claims.KvCacheWrite.reshape_and_cache_kernel_flash_ok,
      Translated.Claims.KvCacheWrite.gen_reshape_and_cache_kernel_flash_bf16_bf16_ok,
      Translated.Claims.KvCacheWrite.gen_reshape_and_cache_kernel_flash_bf16_f8e4nv_ok,
      Translated.Claims.KvCacheWrite.gen_reshape_and_cache_kernel_flash_f8e4nv_f8e4nv_ok] at h <;>
    omega

theorem Inst.ok.vals_lt {d : Inst} (hd : d.ok) : numVals d < 2 ^ 31 := (translated_facts hd).2.2

theorem Inst.ok.hs_lt {d : Inst} (hd : d.ok) : d.head_size < 2 ^ 31 := (translated_facts hd).2.1

theorem Inst.ok.block_size_lt {d : Inst} (hd : d.ok) : d.block_size < 2 ^ 63 := (translated_facts hd).1

theorem Inst.ok.slot_len {d : Inst} (hd : d.ok) : d.num_tokens ≤ d.slot_mapping.len :=
  len_of_fits (slot_mappingIdx d) (fun _ => rfl) hd.slot_mapping_fits

/-- `key` holds every element the kernel reads. -/
theorem Inst.ok.key_len {d : Inst} (hd : d.ok) (t p : Nat) (ht : t < d.num_tokens) (hp : p < numVals d) :
    kIdx d t p < d.key.len := by
  have hhs : 0 < d.head_size := Nat.pos_of_mul_pos_left (Nat.lt_of_le_of_lt (Nat.zero_le _) hp)
  have h := hd.key_fits t (p / d.head_size) (p % d.head_size) ht
    (by rwa [Nat.div_lt_iff_lt_mul hhs]) (Nat.mod_lt _ hhs)
  have e : keyIdx d t (p / d.head_size) (p % d.head_size) = kIdx d t p := by
    simp only [keyIdx, kIdx]
    have := Nat.div_add_mod p d.head_size
    nlinarith
  rwa [e] at h

theorem Inst.ok.value_len {d : Inst} (hd : d.ok) (t p : Nat) (ht : t < d.num_tokens) (hp : p < numVals d) :
    vIdx d t p < d.value.len := by
  have hhs : 0 < d.head_size := Nat.pos_of_mul_pos_left (Nat.lt_of_le_of_lt (Nat.zero_le _) hp)
  have h := hd.value_fits t (p / d.head_size) (p % d.head_size) ht
    (by rwa [Nat.div_lt_iff_lt_mul hhs]) (Nat.mod_lt _ hhs)
  have e : valueIdx d t (p / d.head_size) (p % d.head_size) = vIdx d t p := by
    simp only [valueIdx, vIdx]
    have := Nat.div_add_mod p d.head_size
    nlinarith
  rwa [e] at h

/-- Both caches hold every element of the view. -/
theorem Inst.ok.kv_len {d : Inst} (hd : d.ok) (b r h e : Nat) (hb : b < d.num_blocks) (hr : r < d.block_size)
    (hh : h < d.num_heads) (he : e < d.head_size) :
    kvIdx d b r h e < d.key_cache.len ∧ kvIdx d b r h e < d.value_cache.len :=
  ⟨hd.key_cache_fits b r h e hb hr hh he, hd.value_cache_fits b r h e hb hr hh he⟩

/-- The cache view is non-overlapping. -/
theorem Inst.ok.kv_inj {d : Inst} (hd : d.ok) (b r h e b' r' h' e' : Nat) (hb : b < d.num_blocks)
    (hr : r < d.block_size) (hh : h < d.num_heads) (he : e < d.head_size) (hb' : b' < d.num_blocks) (hr' : r' < d.block_size)
    (hh' : h' < d.num_heads) (he' : e' < d.head_size) (h0 : kvIdx d b r h e = kvIdx d b' r' h' e') :
    b = b' ∧ r = r' ∧ h = h' ∧ e = e' :=
  hd.key_cache_inj b r h e b' r' h' e' hb hr hh he hb' hr' hh' he' h0

/-- The `int64` offset of an enabled lane of `key` does not wrap. -/
theorem Inst.ok.key_idx_lt {d : Inst} (hd : d.ok) (t p : Nat) (ht : t < d.num_tokens) (hp : p < numVals d) :
    kIdx d t p < 2 ^ 63 := by
  have h := hd.key_off
  have h1 : t + 1 ≤ d.num_tokens := ht
  have h2 : t * d.key_stride ≤ (d.num_tokens - 1) * d.key_stride := Nat.mul_le_mul_right _ (by omega)
  simp only [kIdx, numVals] at *
  zify at h hp h2 ⊢
  have hT : ((d.num_tokens - 1 : Nat) : ℤ) = (d.num_tokens : ℤ) - 1 := by omega
  rw [hT] at h2
  push_cast at h hp h2 ⊢
  omega

theorem Inst.ok.value_idx_lt {d : Inst} (hd : d.ok) (t p : Nat) (ht : t < d.num_tokens) (hp : p < numVals d) :
    vIdx d t p < 2 ^ 63 := by
  have h := hd.value_off
  have h1 : t + 1 ≤ d.num_tokens := ht
  have h2 : t * d.value_stride ≤ (d.num_tokens - 1) * d.value_stride := Nat.mul_le_mul_right _ (by omega)
  simp only [vIdx, numVals] at *
  zify at h hp h2 ⊢
  have hT : ((d.num_tokens - 1 : Nat) : ℤ) = (d.num_tokens : ℤ) - 1 := by omega
  rw [hT] at h2
  push_cast at h hp h2 ⊢
  omega

/-- The `int64` offset of a cache element does not wrap. -/
theorem Inst.ok.kv_idx_lt {d : Inst} (hd : d.ok) (b r h e : Nat) (hb : b < d.num_blocks) (hr : r < d.block_size)
    (hh : h < d.num_heads) (he : e < d.head_size) : kvIdx d b r h e < 2 ^ 63 := by
  have h0 := hd.cache_off
  have h1 : b * d.block_stride ≤ (d.num_blocks - 1) * d.block_stride := Nat.mul_le_mul_right _ (by omega)
  have h2 : r * d.page_stride ≤ (d.block_size - 1) * d.page_stride := Nat.mul_le_mul_right _ (by omega)
  have h3 : h * d.head_stride ≤ (d.num_heads - 1) * d.head_stride := Nat.mul_le_mul_right _ (by omega)
  simp only [kvIdx]
  zify at h0 h1 h2 h3 he ⊢
  have e1 : ((d.num_blocks - 1 : Nat) : ℤ) = (d.num_blocks : ℤ) - 1 := by omega
  have e2 : ((d.block_size - 1 : Nat) : ℤ) = (d.block_size : ℤ) - 1 := by omega
  have e3 : ((d.num_heads - 1 : Nat) : ℤ) = (d.num_heads : ℤ) - 1 := by omega
  rw [e1] at h1
  rw [e2] at h2
  rw [e3] at h3
  push_cast at h0 h1 h2 h3 he ⊢
  omega

theorem Inst.ok.strides_lt {d : Inst} (hd : d.ok) :
    d.key_stride < 2 ^ 63 ∧ d.value_stride < 2 ^ 63 ∧ d.block_stride < 2 ^ 63 ∧
      d.page_stride < 2 ^ 63 ∧ d.head_stride < 2 ^ 63 :=
  ⟨hd.key_stride_int64, hd.value_stride_int64, hd.block_stride_int64, hd.page_stride_int64,
    hd.head_stride_int64⟩

/-! ## Facts from `Pre` -/

/-- The slots as the initial memory holds them. -/
theorem pre_slotAt {d : Inst} {init : Mem} (hpre : Pre d init) :
    ∃ slot : Nat → I64, (∀ t, t < d.num_tokens → slotAt d init t = (slot t).toInt) ∧
      (∀ t, t < d.num_tokens → init.read .i64 (d.slot_mapping.ptr (slot_mappingIdx d t)).addr = some (slot t)) ∧
      Assumes d slot := by
  obtain ⟨-, -, -, -, -, -, -, slot, hr, ha⟩ := hpre
  refine ⟨slot, fun t ht => ?_, hr, ha⟩
  have := hr t ht
  simp only [slot_mappingIdx] at this
  simp only [slotAt, this]

theorem pre_slots {d : Inst} {init : Mem} (hpre : Pre d init) :
    ∀ t, t < d.num_tokens → slotAt d init t < (numSlots d : Int) := by
  obtain ⟨slot, hs, -, ha⟩ := pre_slotAt hpre
  intro t ht
  rw [hs t ht]
  exact ha.slots t ht

theorem pre_inj {d : Inst} {init : Mem} (hpre : Pre d init) :
    ∀ t t', t < d.num_tokens → t' < d.num_tokens → 0 ≤ slotAt d init t →
      slotAt d init t = slotAt d init t' → t = t' := by
  obtain ⟨slot, hs, -, ha⟩ := pre_slotAt hpre
  intro t t' ht ht' h0 h
  rw [hs t ht, hs t' ht'] at h
  rw [hs t ht] at h0
  refine ha.distinct t ht t' ht' ⟨h0, ?_⟩
  exact IntV.ext_toInt h

/-- The launch has num_tokens times numTiles programs. -/
theorem launch_size (d : Inst) : (launch d).size = d.num_tokens * numTiles d := by
  simp [launch, Launch.size, numTiles, numVals]

/-- Program id 0 of program i is its index modulo num_tokens (the token). -/
theorem launch_pid0 (d : Inst) (i : Fin (launch d).size) :
    ((launch d).ctx i).pid 0 = (i : Nat) % d.num_tokens := by
  simp [Launch.ctx, launch, numTiles, numVals]

/-- Program id 1 of program i is its index divided by num_tokens, modulo numTiles (the tile). -/
theorem launch_pid1 (d : Inst) (i : Fin (launch d).size) :
    ((launch d).ctx i).pid 1 = (i : Nat) / d.num_tokens % numTiles d := by
  simp [Launch.ctx, launch, numTiles, numVals]

/-- An instance satisfying the claim's conditions yields a valid launch. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid :=
  ⟨hd.tokens_lt, hd.tiles_lt, by simp [launch], by rw [launch_size]; exact hd.programs_lt,
    rfl, rfl, rfl, hd.blocks⟩

/-- The token of program `p`. -/
def tk (d : Inst) (p : Nat) : Nat := p % d.num_tokens

/-- The tile of program `p`. -/
def ti (d : Inst) (p : Nat) : Nat := p / d.num_tokens % numTiles d

/-- The position (in the token's row) of lane `l` of program `p`. -/
def pos (d : Inst) (p : Nat) (l : Idx [d.TILE_SIZE]) : Nat := ti d p * d.TILE_SIZE + l.1.val

/-- The lane is enabled: in range and its slot is not a padding slot. -/
def en (d : Inst) (init : Mem) (p : Nat) (l : Idx [d.TILE_SIZE]) : Bool :=
  decide (pos d p l < numVals d) && decide (0 ≤ slotAt d init (tk d p))

/-- The cache element lane `l` of program `p` writes. -/
def gi (d : Inst) (init : Mem) (p : Nat) (l : Idx [d.TILE_SIZE]) : Nat :=
  dstIdx d init (tk d p) (pos d p l / d.head_size) (pos d p l % d.head_size)

/-- The `float32` value of a one-element scale tensor in memory `m` (`+0` when absent). -/
def scaleAt (m : Mem) (b : Buf .f32) : F32 :=
  match m.read .f32 (b.ptr 0).addr with
  | some v => v
  | none => FloatV.ofPat 0

/-- A scale read from a buffer's first element is its `scaleAt`. -/
theorem scaleAt_read {m : Mem} {b : Buf .f32} {v : F32}
    (h : m.read .f32 (b.ptr 0).addr = some v) : scaleAt m b = v := by
  simp only [scaleAt, h]

/-- The read footprint of the programs: the elements of `key`, `value` and `slot` they read and, with
a quantized cache, of the scales. -/
def R (d : Inst) : Set Int :=
  d.key.elems (keyElems d) ∪ d.value.elems (valueElems d) ∪ d.slot_mapping.elems (slot_mappingElems d) ∪
    {x | d.kd ≠ d.cd ∧ x ∈ d.k_scale.elems (k_scaleElems d) ∪ d.v_scale.elems (v_scaleElems d)}

/-- The write footprint of program `p`: its key and value cache elements. -/
def W (d : Inst) (init : Mem) (p : Nat) : Set Int :=
  d.key_cache.elems (Buf.img (gi d init p) (en d init p)) ∪
    d.value_cache.elems (Buf.img (gi d init p) (en d init p))

/-- What one lane's cache element holds of its input element `x`, when the scale is `s`: the same
bits when the dtypes agree; otherwise (bf16 inputs, an fp8 cache), under the finiteness conditions, the
saturating fp8 conversion of a finite `float32` within the division's bound of `x / s`. -/
def LaneRel (d : Inst) (s : F32) (x : d.kd.Val) (v : d.cd.Val) : Prop :=
  (d.kd = d.cd → cdBits v = kdBits x) ∧
  (d.kd ≠ d.cd → kdFin x = true → s.isFinite = true → s.toReal ≠ 0 →
    |kdReal x / s.toReal| ≤ ((2 ^ 126 : ℕ) : ℝ) →
    ∃ r : F32, r.isFinite = true ∧
      |r.toReal - kdReal x / s.toReal| ≤
        ((2 : ℝ) ^ (-22 : ℤ)) * |kdReal x / s.toReal| + (2 : ℝ) ^ (-148 : ℤ) ∧
      v = cdCvtSat d.cd r)

/-- What program `p` leaves in its own memory `m`: every enabled lane's cache elements hold what
`LaneRel` says of the elements it read. -/
def Q (d : Inst) (init : Mem) (p : Nat) (m : Mem) : Prop :=
  ∀ l : Idx [d.TILE_SIZE], en d init p l = true →
    (∃ x v, init.read d.kd (d.key.ptr (kIdx d (tk d p) (pos d p l))).addr = some x ∧
      m.read d.cd (d.key_cache.ptr (gi d init p l)).addr = some v ∧
      LaneRel d (scaleAt init d.k_scale) x v) ∧
    (∃ x v, init.read d.kd (d.value.ptr (vIdx d (tk d p) (pos d p l))).addr = some x ∧
      m.read d.cd (d.value_cache.ptr (gi d init p l)).addr = some v ∧
      LaneRel d (scaleAt init d.v_scale) x v)

/-- The tile size is positive. -/
theorem tile_pos' {d : Inst} (hd : d.ok) : 0 < d.TILE_SIZE := by
  obtain ⟨e, he⟩ := hd.tile_pow2
  rw [he]; exact Nat.two_pow_pos e

/-- With at least one program, the number of values per token is positive. -/
theorem numVals_pos {d : Inst} (hd : d.ok) {p : Nat} (hp : p < d.num_tokens * numTiles d) :
    0 < numVals d := by
  rcases Nat.eq_zero_or_pos (numVals d) with h | h
  · exfalso
    have hT := tile_pos' hd
    have : numTiles d = 0 := by
      simp only [numTiles, h, Nat.zero_add]
      exact Nat.div_eq_of_lt (by omega)
    rw [this, Nat.mul_zero] at hp
    omega
  · exact h

/-- `numTiles d * TILE_SIZE ≤ 2^31`: the tile positions of the whole grid fit in an `int32`. -/
theorem tiles_mul_le {d : Inst} (hd : d.ok) : numTiles d * d.TILE_SIZE ≤ 2 ^ 31 := by
  obtain ⟨e, he⟩ := hd.tile_pow2
  have he20 : e ≤ 20 := by
    have h := hd.tile_le; rw [he] at h
    exact (Nat.pow_le_pow_iff_right (by norm_num)).mp h
  have hT : 0 < d.TILE_SIZE := tile_pos' hd
  have hsplit : 2 ^ 31 = 2 ^ e * 2 ^ (31 - e) := by
    rw [← Nat.pow_add, Nat.add_sub_cancel' (by omega : e ≤ 31)]
  have hmul : (2 ^ (31 - e) + 1) * d.TILE_SIZE = 2 ^ 31 + d.TILE_SIZE := by
    rw [Nat.add_mul, Nat.one_mul, he, Nat.mul_comm (2 ^ (31 - e)) (2 ^ e), ← hsplit]
  have key : numVals d + d.TILE_SIZE - 1 < (2 ^ (31 - e) + 1) * d.TILE_SIZE := by
    have hvals := hd.vals_lt
    rw [hmul]; omega
  have hnum : numTiles d ≤ 2 ^ (31 - e) := by
    have h := (Nat.div_lt_iff_lt_mul hT).mpr key
    simp only [numTiles] at h ⊢
    omega
  simp only [numTiles]
  calc (numVals d + d.TILE_SIZE - 1) / d.TILE_SIZE * d.TILE_SIZE
      ≤ 2 ^ (31 - e) * d.TILE_SIZE := Nat.mul_le_mul_right _ hnum
    _ = 2 ^ 31 := by rw [Nat.mul_comm, he, ← hsplit]

/-- With at least one program, the head size is positive. -/
theorem head_pos {d : Inst} (hd : d.ok) {p : Nat} (hp : p < d.num_tokens * numTiles d) :
    0 < d.head_size := by
  have h := numVals_pos hd hp
  simp only [numVals] at h
  exact Nat.pos_of_mul_pos_left h

/-- With at least one program, the token count is positive. -/
theorem tokens_pos {d : Inst} {p : Nat} (hp : p < d.num_tokens * numTiles d) :
    0 < d.num_tokens :=
  Nat.pos_of_mul_pos_right (lt_of_le_of_lt (Nat.zero_le p) hp)

/-- The token index of a program is below the token count. -/
theorem tk_lt {d : Inst} {p : Nat} (hp : p < d.num_tokens * numTiles d) :
    tk d p < d.num_tokens :=
  Nat.mod_lt _ (tokens_pos hp)

/-- The tile index of a program is below the tile count. -/
theorem ti_lt {d : Inst} {p : Nat} (hp : p < d.num_tokens * numTiles d) :
    ti d p < numTiles d := by
  have h : 0 < d.num_tokens := tokens_pos hp
  have h' : p / d.num_tokens < numTiles d := by
    rw [Nat.div_lt_iff_lt_mul h]
    calc p < d.num_tokens * numTiles d := hp
      _ = numTiles d * d.num_tokens := Nat.mul_comm _ _
  simp only [ti]
  rw [Nat.mod_eq_of_lt h']
  exact h'

/-- Every lane position of a program is below 2^31. -/
theorem pos_lt {d : Inst} (hd : d.ok) {p : Nat} (hp : p < d.num_tokens * numTiles d)
    (l : Idx [d.TILE_SIZE]) : pos d p l < 2 ^ 31 := by
  have hl : l.1.val < d.TILE_SIZE := l.1.isLt
  have h1 : ti d p < numTiles d := ti_lt hp
  have hT : 0 < d.TILE_SIZE := tile_pos' hd
  have h3 : (ti d p + 1) * d.TILE_SIZE ≤ numTiles d * d.TILE_SIZE :=
    Nat.mul_le_mul_right _ (Nat.succ_le_of_lt h1)
  have h4 := tiles_mul_le hd
  have h5 : ti d p * d.TILE_SIZE + l.1.val < (ti d p + 1) * d.TILE_SIZE := by
    rw [Nat.succ_mul]; omega
  simp only [pos]
  omega

/-- An enabled lane's position lies below the number of values per token. -/
theorem pos_lt_vals {d : Inst} {init : Mem} {p : Nat}
    {l : Idx [d.TILE_SIZE]} (hen : en d init p l = true) : pos d p l < numVals d := by
  simp only [en, Bool.and_eq_true, decide_eq_true_eq] at hen
  exact hen.1

/-- An enabled lane implies its token's slot is nonnegative. -/
theorem en_slot {d : Inst} {init : Mem} {p : Nat}
    {l : Idx [d.TILE_SIZE]} (hen : en d init p l = true) : 0 ≤ slotAt d init (tk d p) := by
  simp only [en, Bool.and_eq_true, decide_eq_true_eq] at hen
  exact hen.2

/-- If all tokens' slots are below the slot count, so is the slot of the program's token. -/
theorem slot_lt {d : Inst} {init : Mem}
    (hsl : ∀ t, t < d.num_tokens → slotAt d init t < (numSlots d : Int))
    {p : Nat} (hp : p < d.num_tokens * numTiles d) :
    slotAt d init (tk d p) < (numSlots d : Int) :=
  hsl _ (tk_lt hp)

/-- An enabled lane with an in-range slot implies the block size is positive. -/
theorem block_size_pos {d : Inst} {init : Mem} {p : Nat} {l : Idx [d.TILE_SIZE]}
    (hsl : slotAt d init (tk d p) < (numSlots d : Int)) (hen : en d init p l = true) :
    0 < d.block_size := by
  have h0 : (0 : Int) ≤ slotAt d init (tk d p) := en_slot hen
  rcases Nat.eq_zero_or_pos d.block_size with h | h
  · exfalso
    have : numSlots d = 0 := by simp [numSlots, h]
    rw [this] at hsl
    omega
  · exact h

end Claims.KvCacheWrite
