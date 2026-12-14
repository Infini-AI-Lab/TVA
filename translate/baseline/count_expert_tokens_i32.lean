import TVA

/-!
# `count_expert_tokens_i32`: MoE expert token counts, vLLM

The kernel is the `@triton.jit` function `_count_expert_num_tokens` of
`source/count_expert_tokens.py` (lines 45–74); it reads the module-level names `triton` and `tl`
(lines 41–42). Its host wrapper `count_expert_num_tokens` (lines 78–107) allocates
`expert_num_tokens` and launches the kernel on a 1-D grid of `num_local_experts` programs with
`BLOCK_SIZE = next_power_of_2(min(topk_ids.numel(), 1024))` and `HAS_EXPERT_MAP = expert_map is not
None`; `SETUP.md` lists the launches.

One program per local expert scans all of `topk_ids` in blocks of `BLOCK_SIZE`, counts the
entries whose (optionally mapped) id is the program's expert, and stores the count.

What is claimed: every covered launch ends normally; element `e` of `expert_num_tokens` is the
exact number of positions `j < topk_ids.numel()` routed to local expert `e` (the entry itself
without an expert map; with one, `expert_map[entry]` for a non-negative entry and `-1` for a
negative one), for every `e < num_local_experts`; every other byte is unchanged.

The conditions: `topk_ids` is `int32` or `int64`; `BLOCK_SIZE` a power of two at most `2^20`;
`numel + BLOCK_SIZE ≤ 2^31`; `num_local_experts < 2^31`; the buffers hold what the launch touches,
and the output shares no byte with an input; with a map, every entry is below the number of global
experts. Without a map every entry value is covered.

The kernel is integer-only: the specification uses no device fact.
-/

namespace Claims.CountExpertTokens

open TVA

/-- The integer a loaded entry of `topk_ids` holds (`int32`/`int64` two's complement). -/
def entryInt : (d : DType) → d.Val → Int
  | .i32, x => x.toInt
  | .i64, x => x.toInt
  | _, _ => 0

<<translation>>

namespace Claims.CountExpertTokens

open TVA

/-! ## The conditions -/

/-- What the host chooses: one launch through the wrapper `count_expert_num_tokens`, with the
contents of its two input tensors. -/
structure Inst where
  /-- The dtype of `topk_ids`. -/
  dtype : DType
  /-- `HAS_EXPERT_MAP = expert_map is not None`. -/
  hasMap : Bool
  /-- `num_local_experts`: the grid, the output's length and the argument `num_experts`. -/
  numLocal : Nat
  /-- The number of global experts (the map's length when there is a map). -/
  numGlobal : Nat
  /-- `topk_ids.numel()` (the argument `topk_numel`; the kernel reads `topk_ids` flat). -/
  numel : Nat
  /-- `BLOCK_SIZE` (the wrapper's `next_power_of_2(min(topk_ids.numel(), 1024))`). -/
  B : Nat
  /-- `topk_ids`, contiguous. -/
  ids : Buf dtype
  /-- The entries of `topk_ids` (flat). -/
  idsVal : Nat → dtype.Val
  /-- `expert_map` (unused when `hasMap` is false). -/
  emap : Buf .i32
  /-- The entries of `expert_map`. -/
  mapVal : Nat → I32
  /-- `expert_num_tokens`, allocated fresh by the wrapper. -/
  out : Buf .i32

/-- The instances covered: both paths of `HAS_EXPERT_MAP`, either ids dtype, every block size up
to `2^20`, every size whose `int32` index arithmetic does not wrap, buffers that hold what the
launch touches, and an output sharing no byte with an input. -/
structure Inst.ok (d : Inst) : Prop where
  /-- `topk_ids` is `int32` or `int64`. -/
  dtype_ok : d.dtype = .i32 ∨ d.dtype = .i64
  /-- `BLOCK_SIZE` is a power of two (`tl.arange`). -/
  b_pow2 : ∃ e, d.B = 2 ^ e
  /-- `BLOCK_SIZE ≤ 2^20` (Triton's largest block; the wrapper's is at most `1024`). -/
  b_le : d.B ≤ 2 ^ 20
  /-- `numel + BLOCK_SIZE ≤ 2^31`: `topk_numel` is an `int32` and `tl.cdiv`'s addition
  `topk_numel + (BLOCK_SIZE - 1)` does not wrap (a limit of the kernel: README, Exclusions). -/
  numel_b : d.numel + d.B ≤ 2 ^ 31
  /-- `topk_ids` holds its `numel` entries. -/
  ids_len : d.numel ≤ d.ids.len
  /-- With a map, the map holds the global experts. -/
  emap_len : d.hasMap = true → d.numGlobal ≤ d.emap.len
  /-- The output holds the local experts. -/
  out_len : d.numLocal ≤ d.out.len
  /-- `num_local_experts < 2^31`: the grid and the `int32` argument `num_experts`. -/
  numLocal_lt : d.numLocal < 2 ^ 31
  /-- The output shares no byte with `topk_ids` (the wrapper allocates it). -/
  out_ids : Disjoint d.out.bytes d.ids.bytes
  /-- With a map, the output shares no byte with `expert_map`. -/
  out_emap : d.hasMap = true → Disjoint d.out.bytes d.emap.bytes

/-- The inputs covered: the buffers are valid (aligned, inside `[0, 2^64)`, every byte present)
and hold the instance's entries; with a map, every entry of `topk_ids` is below `numGlobal` (a
global expert id, or negative: a negative entry is masked out of the gather). Without a map the
entries are only compared, so every value is covered. -/
def Pre (d : Inst) (init : Mem) : Prop :=
  d.ids.Valid init ∧ d.out.Valid init ∧ d.ids.Holds init d.idsVal ∧
  (d.hasMap = true → (d.emap.Valid init ∧ d.emap.Holds init d.mapVal ∧
    ∀ j : Nat, j < d.numel → entryInt d.dtype (d.idsVal j) < d.numGlobal))

/-- The model of record: the machine translation of the kernel (`Translated`) at the instance's arguments. -/
def model (d : Inst) : Kernel :=
  Translated.Claims.CountExpertTokens.count_kernel d.dtype d.hasMap d.B (d.ids.ptr 0) (d.emap.ptr 0) (d.out.ptr 0)
    (IntV.ofNat d.numLocal) (IntV.ofNat d.numel)

/-- Where the model of record is Triton's program: the translation's range assumptions at the instance's arguments (`translation_ok`: every covered launch). -/
def modelOk (d : Inst) : Prop :=
  Translated.Claims.CountExpertTokens.count_kernel_ok d.dtype d.hasMap d.B (d.ids.ptr 0) (d.emap.ptr 0) (d.out.ptr 0)
    (IntV.ofNat d.numLocal) (IntV.ofNat d.numel)

/-- The wrapper's launch (lines 95–105): a 1-D grid of `num_local_experts` programs, the block
shape `[BLOCK_SIZE]`; `enable_fp_fusion = true` (Triton's default; the kernel has no float
operation), `debug = false`, `num_ctas = 1`, no `launch_pdl`. `num_warps = 4` is performance-only;
`num_stages = 3` changes no outcome of a model without a conflict inside a program. -/
def launch (d : Inst) : Launch := Launch.grid1 d.numLocal [[d.B]]

/-! ## The specification -/

/-- The local expert position `j` is routed to, from the host's inputs: without a map, the entry
itself; with one, `expert_map[entry]` for a non-negative entry and `-1` for a negative one. -/
def routed (d : Inst) (j : Nat) : Int :=
  let a := entryInt d.dtype (d.idsVal j)
  if d.hasMap then (if 0 ≤ a then (d.mapVal a.toNat).toInt else -1) else a

/-- The number of positions `j < numel` routed to expert `e`. -/
def countOf (d : Inst) (e : Nat) : Nat :=
  ((Finset.range d.numel).filter (fun j => routed d j = (e : Int))).card

/-- What the launch leaves: element `e` of `expert_num_tokens` is the exact count `countOf d e`
for every local expert `e`; every byte outside those elements is unchanged. -/
def Post (d : Inst) (init fin : Mem) : Prop :=
  (∀ e : Nat, e < d.numLocal → ∃ c : I32,
      fin.read .i32 (d.out.ptr e).addr = some c ∧ c.toInt = (countOf d e : Int)) ∧
    ∀ z, z ∉ d.out.elems {e | e < d.numLocal} → fin z = init z

/-! ## The claim -/

/-- **The claim**: every covered launch of `_count_expert_num_tokens` ends normally with `Post`. -/
def claim : TVA.Claim where
  Inst := Inst
  ok := Inst.ok
  kernel := model
  launch := launch
  Pre := Pre
  Post := Post

/-! ## Not vacuous -/

/-- An instance of the wrapper's launch with the buffers at fixed, separate addresses (`topk_ids`
at `2^32`, `expert_map` at `2^33`, the output at `2^34`) and zero contents: `dt` the ids' dtype,
`hm` whether a map is passed, `nl` local and `ng` global experts, `numel` entries and
`BLOCK_SIZE = 2^e`. -/
def mk (dt : DType) (hm : Bool) (nl ng numel e : Nat) : Inst where
  dtype := dt
  hasMap := hm
  numLocal := nl
  numGlobal := ng
  numel := numel
  B := 2 ^ e
  ids := ⟨2 ^ 32, numel⟩
  idsVal := fun _ => dt.ofBits 0
  emap := ⟨2 ^ 33, ng⟩
  mapVal := fun _ => (0 : I32)
  out := ⟨2 ^ 34, nl⟩

theorem bytes_disj {d d' : DType} (b : Buf d) (c : Buf d')
    (h : b.base + b.len * d.bytes ≤ c.base ∨ c.base + c.len * d'.bytes ≤ b.base) :
    Disjoint b.bytes c.bytes := by
  rw [Set.disjoint_left]
  intro x hx hy
  simp only [Buf.bytes, Set.mem_ofPred_eq] at hx hy
  omega

theorem mk_ok {dt : DType} {hm : Bool} {nl ng numel e : Nat}
    (hdt : dt = .i32 ∨ dt = .i64) (he : e ≤ 20) (hn : numel + 2 ^ e ≤ 2 ^ 31) (hnl : nl < 2 ^ 31)
    (hsz : numel * dt.bytes ≤ 2 ^ 32) (hng : ng * 4 ≤ 2 ^ 32) :
    (mk dt hm nl ng numel e).ok where
  dtype_ok := hdt
  b_pow2 := ⟨e, rfl⟩
  b_le := Nat.pow_le_pow_right (by norm_num) he
  numel_b := hn
  ids_len := le_refl _
  emap_len := fun _ => le_refl _
  out_len := le_refl _
  numLocal_lt := hnl
  out_ids := bytes_disj _ _ (Or.inr (by simp only [mk]; push_cast; omega))
  out_emap := fun _ => bytes_disj _ _ (Or.inr (by simp only [mk, DType.bytes]; push_cast; omega))

/-- A memory in which every byte is present (and `0`). -/
def zeroMem : Mem := fun _ => some 0

theorem claim_satisfiable : claim.Satisfiable := by
  refine ⟨mk .i32 false 1 1 1 0, zeroMem,
    mk_ok (Or.inl rfl) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num), ?_⟩
  have hb4 : (DType.i32.bytes : Int) = 4 := rfl
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ?_, ?_⟩
  · simp [mk]
  · simp only [mk, hb4]; norm_num
  · simp only [mk, hb4]; decide
  · intro x _; simp [zeroMem]
  · simp [mk]
  · simp only [mk, hb4]; norm_num
  · simp only [mk, hb4]; decide
  · intro x _; simp [zeroMem]
  · intro i hi
    have hi0 : i = 0 := by simp only [mk] at hi; omega
    subst hi0
    simp only [mk, Mem.read, Mem.Aligned, Buf.ptr, hb4, Nat.cast_zero]
    norm_num
    exact ⟨[0, 0, 0, 0], rfl, rfl⟩
  · intro hc; simp [mk] at hc

/-! ## Coverage of the host's launches

Every launch of the host's test (source lines 146–180): each `(num_tokens, topk, experts, ep_size,
dtype)` case at the ranks `0` and `ep_size - 1`, with the map and without it (the test's second
call, `local_ids`), `num_local_experts` as `make_expert_map` gives it and `BLOCK_SIZE` the
wrapper's `next_power_of_2(min(numel, 1024))`. The contents are not part of `Inst.ok`. Names:
`<case>_<tokens>x<topk>_e<experts>_ep<rank>of<ep_size>_<map|nomap>`. -/

def setup_vllm_1x2_e64_ep0of1_map : Inst := mk .i64 true 64 64 2 1
theorem setup_vllm_1x2_e64_ep0of1_map_ok : (setup_vllm_1x2_e64_ep0of1_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_1x2_e64_ep0of1_nomap : Inst := mk .i64 false 64 64 2 1
theorem setup_vllm_1x2_e64_ep0of1_nomap_ok : (setup_vllm_1x2_e64_ep0of1_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_1x6_e64_ep0of2_map : Inst := mk .i64 true 32 64 6 3
theorem setup_vllm_1x6_e64_ep0of2_map_ok : (setup_vllm_1x6_e64_ep0of2_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_1x6_e64_ep0of2_nomap : Inst := mk .i64 false 32 64 6 3
theorem setup_vllm_1x6_e64_ep0of2_nomap_ok : (setup_vllm_1x6_e64_ep0of2_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_1x8_e64_ep0of4_map : Inst := mk .i64 true 16 64 8 3
theorem setup_vllm_1x8_e64_ep0of4_map_ok : (setup_vllm_1x8_e64_ep0of4_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_1x8_e64_ep0of4_nomap : Inst := mk .i64 false 16 64 8 3
theorem setup_vllm_1x8_e64_ep0of4_nomap_ok : (setup_vllm_1x8_e64_ep0of4_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_4x2_e64_ep0of1_map : Inst := mk .i64 true 64 64 8 3
theorem setup_vllm_4x2_e64_ep0of1_map_ok : (setup_vllm_4x2_e64_ep0of1_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_4x2_e64_ep0of1_nomap : Inst := mk .i64 false 64 64 8 3
theorem setup_vllm_4x2_e64_ep0of1_nomap_ok : (setup_vllm_4x2_e64_ep0of1_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_4x6_e64_ep0of2_map : Inst := mk .i64 true 32 64 24 5
theorem setup_vllm_4x6_e64_ep0of2_map_ok : (setup_vllm_4x6_e64_ep0of2_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_4x6_e64_ep0of2_nomap : Inst := mk .i64 false 32 64 24 5
theorem setup_vllm_4x6_e64_ep0of2_nomap_ok : (setup_vllm_4x6_e64_ep0of2_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_4x8_e64_ep0of4_map : Inst := mk .i64 true 16 64 32 5
theorem setup_vllm_4x8_e64_ep0of4_map_ok : (setup_vllm_4x8_e64_ep0of4_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_4x8_e64_ep0of4_nomap : Inst := mk .i64 false 16 64 32 5
theorem setup_vllm_4x8_e64_ep0of4_nomap_ok : (setup_vllm_4x8_e64_ep0of4_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_11x2_e64_ep0of1_map : Inst := mk .i64 true 64 64 22 5
theorem setup_vllm_11x2_e64_ep0of1_map_ok : (setup_vllm_11x2_e64_ep0of1_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_11x2_e64_ep0of1_nomap : Inst := mk .i64 false 64 64 22 5
theorem setup_vllm_11x2_e64_ep0of1_nomap_ok : (setup_vllm_11x2_e64_ep0of1_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_11x6_e64_ep0of2_map : Inst := mk .i64 true 32 64 66 7
theorem setup_vllm_11x6_e64_ep0of2_map_ok : (setup_vllm_11x6_e64_ep0of2_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_11x6_e64_ep0of2_nomap : Inst := mk .i64 false 32 64 66 7
theorem setup_vllm_11x6_e64_ep0of2_nomap_ok : (setup_vllm_11x6_e64_ep0of2_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_11x8_e64_ep0of4_map : Inst := mk .i64 true 16 64 88 7
theorem setup_vllm_11x8_e64_ep0of4_map_ok : (setup_vllm_11x8_e64_ep0of4_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_11x8_e64_ep0of4_nomap : Inst := mk .i64 false 16 64 88 7
theorem setup_vllm_11x8_e64_ep0of4_nomap_ok : (setup_vllm_11x8_e64_ep0of4_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_127x2_e64_ep0of1_map : Inst := mk .i64 true 64 64 254 8
theorem setup_vllm_127x2_e64_ep0of1_map_ok : (setup_vllm_127x2_e64_ep0of1_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_127x2_e64_ep0of1_nomap : Inst := mk .i64 false 64 64 254 8
theorem setup_vllm_127x2_e64_ep0of1_nomap_ok : (setup_vllm_127x2_e64_ep0of1_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_127x6_e64_ep0of2_map : Inst := mk .i64 true 32 64 762 10
theorem setup_vllm_127x6_e64_ep0of2_map_ok : (setup_vllm_127x6_e64_ep0of2_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_127x6_e64_ep0of2_nomap : Inst := mk .i64 false 32 64 762 10
theorem setup_vllm_127x6_e64_ep0of2_nomap_ok : (setup_vllm_127x6_e64_ep0of2_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_127x8_e64_ep0of4_map : Inst := mk .i64 true 16 64 1016 10
theorem setup_vllm_127x8_e64_ep0of4_map_ok : (setup_vllm_127x8_e64_ep0of4_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_127x8_e64_ep0of4_nomap : Inst := mk .i64 false 16 64 1016 10
theorem setup_vllm_127x8_e64_ep0of4_nomap_ok : (setup_vllm_127x8_e64_ep0of4_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_128x2_e64_ep0of1_map : Inst := mk .i64 true 64 64 256 8
theorem setup_vllm_128x2_e64_ep0of1_map_ok : (setup_vllm_128x2_e64_ep0of1_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_128x2_e64_ep0of1_nomap : Inst := mk .i64 false 64 64 256 8
theorem setup_vllm_128x2_e64_ep0of1_nomap_ok : (setup_vllm_128x2_e64_ep0of1_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_128x6_e64_ep0of2_map : Inst := mk .i64 true 32 64 768 10
theorem setup_vllm_128x6_e64_ep0of2_map_ok : (setup_vllm_128x6_e64_ep0of2_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_128x6_e64_ep0of2_nomap : Inst := mk .i64 false 32 64 768 10
theorem setup_vllm_128x6_e64_ep0of2_nomap_ok : (setup_vllm_128x6_e64_ep0of2_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_128x8_e64_ep0of4_map : Inst := mk .i64 true 16 64 1024 10
theorem setup_vllm_128x8_e64_ep0of4_map_ok : (setup_vllm_128x8_e64_ep0of4_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_128x8_e64_ep0of4_nomap : Inst := mk .i64 false 16 64 1024 10
theorem setup_vllm_128x8_e64_ep0of4_nomap_ok : (setup_vllm_128x8_e64_ep0of4_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_3333x2_e64_ep0of1_map : Inst := mk .i64 true 64 64 6666 10
theorem setup_vllm_3333x2_e64_ep0of1_map_ok : (setup_vllm_3333x2_e64_ep0of1_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_3333x2_e64_ep0of1_nomap : Inst := mk .i64 false 64 64 6666 10
theorem setup_vllm_3333x2_e64_ep0of1_nomap_ok : (setup_vllm_3333x2_e64_ep0of1_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_3333x6_e64_ep0of2_map : Inst := mk .i64 true 32 64 19998 10
theorem setup_vllm_3333x6_e64_ep0of2_map_ok : (setup_vllm_3333x6_e64_ep0of2_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_3333x6_e64_ep0of2_nomap : Inst := mk .i64 false 32 64 19998 10
theorem setup_vllm_3333x6_e64_ep0of2_nomap_ok : (setup_vllm_3333x6_e64_ep0of2_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_3333x8_e64_ep0of4_map : Inst := mk .i64 true 16 64 26664 10
theorem setup_vllm_3333x8_e64_ep0of4_map_ok : (setup_vllm_3333x8_e64_ep0of4_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_3333x8_e64_ep0of4_nomap : Inst := mk .i64 false 16 64 26664 10
theorem setup_vllm_3333x8_e64_ep0of4_nomap_ok : (setup_vllm_3333x8_e64_ep0of4_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_7317x2_e64_ep0of1_map : Inst := mk .i64 true 64 64 14634 10
theorem setup_vllm_7317x2_e64_ep0of1_map_ok : (setup_vllm_7317x2_e64_ep0of1_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_7317x2_e64_ep0of1_nomap : Inst := mk .i64 false 64 64 14634 10
theorem setup_vllm_7317x2_e64_ep0of1_nomap_ok : (setup_vllm_7317x2_e64_ep0of1_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_7317x6_e64_ep0of2_map : Inst := mk .i64 true 32 64 43902 10
theorem setup_vllm_7317x6_e64_ep0of2_map_ok : (setup_vllm_7317x6_e64_ep0of2_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_7317x6_e64_ep0of2_nomap : Inst := mk .i64 false 32 64 43902 10
theorem setup_vllm_7317x6_e64_ep0of2_nomap_ok : (setup_vllm_7317x6_e64_ep0of2_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_7317x8_e64_ep0of4_map : Inst := mk .i64 true 16 64 58536 10
theorem setup_vllm_7317x8_e64_ep0of4_map_ok : (setup_vllm_7317x8_e64_ep0of4_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_vllm_7317x8_e64_ep0of4_nomap : Inst := mk .i64 false 16 64 58536 10
theorem setup_vllm_7317x8_e64_ep0of4_nomap_ok : (setup_vllm_7317x8_e64_ep0of4_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_numel_1x1_e32_ep0of2_map : Inst := mk .i64 true 16 32 1 0
theorem setup_numel_1x1_e32_ep0of2_map_ok : (setup_numel_1x1_e32_ep0of2_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_numel_1x1_e32_ep0of2_nomap : Inst := mk .i64 false 16 32 1 0
theorem setup_numel_1x1_e32_ep0of2_nomap_ok : (setup_numel_1x1_e32_ep0of2_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_numel_112x1_e32_ep0of2_map : Inst := mk .i64 true 16 32 112 7
theorem setup_numel_112x1_e32_ep0of2_map_ok : (setup_numel_112x1_e32_ep0of2_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_numel_112x1_e32_ep0of2_nomap : Inst := mk .i64 false 16 32 112 7
theorem setup_numel_112x1_e32_ep0of2_nomap_ok : (setup_numel_112x1_e32_ep0of2_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_numel_1024x1_e32_ep0of2_map : Inst := mk .i64 true 16 32 1024 10
theorem setup_numel_1024x1_e32_ep0of2_map_ok : (setup_numel_1024x1_e32_ep0of2_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_numel_1024x1_e32_ep0of2_nomap : Inst := mk .i64 false 16 32 1024 10
theorem setup_numel_1024x1_e32_ep0of2_nomap_ok : (setup_numel_1024x1_e32_ep0of2_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_numel_1025x1_e32_ep0of2_map : Inst := mk .i64 true 16 32 1025 10
theorem setup_numel_1025x1_e32_ep0of2_map_ok : (setup_numel_1025x1_e32_ep0of2_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_numel_1025x1_e32_ep0of2_nomap : Inst := mk .i64 false 16 32 1025 10
theorem setup_numel_1025x1_e32_ep0of2_nomap_ok : (setup_numel_1025x1_e32_ep0of2_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_numel_2047x1_e32_ep0of2_map : Inst := mk .i64 true 16 32 2047 10
theorem setup_numel_2047x1_e32_ep0of2_map_ok : (setup_numel_2047x1_e32_ep0of2_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_numel_2047x1_e32_ep0of2_nomap : Inst := mk .i64 false 16 32 2047 10
theorem setup_numel_2047x1_e32_ep0of2_nomap_ok : (setup_numel_2047x1_e32_ep0of2_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_numel_8191x1_e32_ep0of2_map : Inst := mk .i64 true 16 32 8191 10
theorem setup_numel_8191x1_e32_ep0of2_map_ok : (setup_numel_8191x1_e32_ep0of2_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_numel_8191x1_e32_ep0of2_nomap : Inst := mk .i64 false 16 32 8191 10
theorem setup_numel_8191x1_e32_ep0of2_nomap_ok : (setup_numel_8191x1_e32_ep0of2_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_dsv3_4096x8_e256_ep0of8_map : Inst := mk .i32 true 32 256 32768 10
theorem setup_dsv3_4096x8_e256_ep0of8_map_ok : (setup_dsv3_4096x8_e256_ep0of8_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_dsv3_4096x8_e256_ep0of8_nomap : Inst := mk .i32 false 32 256 32768 10
theorem setup_dsv3_4096x8_e256_ep0of8_nomap_ok : (setup_dsv3_4096x8_e256_ep0of8_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_dsv3rr_16384x8_e256_ep0of16_map : Inst := mk .i32 true 16 256 131072 10
theorem setup_dsv3rr_16384x8_e256_ep0of16_map_ok : (setup_dsv3rr_16384x8_e256_ep0of16_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_dsv3rr_16384x8_e256_ep0of16_nomap : Inst := mk .i32 false 16 256 131072 10
theorem setup_dsv3rr_16384x8_e256_ep0of16_nomap_ok : (setup_dsv3rr_16384x8_e256_ep0of16_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_qwen_2000x8_e128_ep0of1_map : Inst := mk .i32 true 128 128 16000 10
theorem setup_qwen_2000x8_e128_ep0of1_map_ok : (setup_qwen_2000x8_e128_ep0of1_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_qwen_2000x8_e128_ep0of1_nomap : Inst := mk .i32 false 128 128 16000 10
theorem setup_qwen_2000x8_e128_ep0of1_nomap_ok : (setup_qwen_2000x8_e128_ep0of1_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_uneven_513x8_e128_ep0of3_map : Inst := mk .i32 true 43 128 4104 10
theorem setup_uneven_513x8_e128_ep0of3_map_ok : (setup_uneven_513x8_e128_ep0of3_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_uneven_513x8_e128_ep0of3_nomap : Inst := mk .i32 false 43 128 4104 10
theorem setup_uneven_513x8_e128_ep0of3_nomap_ok : (setup_uneven_513x8_e128_ep0of3_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_uneven_513x8_e128_ep2of3_map : Inst := mk .i32 true 42 128 4104 10
theorem setup_uneven_513x8_e128_ep2of3_map_ok : (setup_uneven_513x8_e128_ep2of3_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_uneven_513x8_e128_ep2of3_nomap : Inst := mk .i32 false 42 128 4104 10
theorem setup_uneven_513x8_e128_ep2of3_nomap_ok : (setup_uneven_513x8_e128_ep2of3_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_mixtral_777x2_e8_ep0of1_map : Inst := mk .i32 true 8 8 1554 10
theorem setup_mixtral_777x2_e8_ep0of1_map_ok : (setup_mixtral_777x2_e8_ep0of1_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_mixtral_777x2_e8_ep0of1_nomap : Inst := mk .i32 false 8 8 1554 10
theorem setup_mixtral_777x2_e8_ep0of1_nomap_ok : (setup_mixtral_777x2_e8_ep0of1_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_one_1x8_e256_ep0of8_map : Inst := mk .i32 true 32 256 8 3
theorem setup_one_1x8_e256_ep0of8_map_ok : (setup_one_1x8_e256_ep0of8_map).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)
def setup_one_1x8_e256_ep0of8_nomap : Inst := mk .i32 false 32 256 8 3
theorem setup_one_1x8_e256_ep0of8_nomap_ok : (setup_one_1x8_e256_ep0of8_nomap).ok := mk_ok (by decide) (by norm_num) (by norm_num) (by norm_num) (by decide) (by norm_num)

set_option linter.unusedTactic false in
set_option linter.unreachableTactic false in
set_option linter.unusedSimpArgs false in
/-- **The translation is Triton's program on every covered launch**: its range assumptions hold (`modelOk`), and every covered launch is at a translated signature. -/
theorem translation_ok (d : Inst) (h : Inst.ok d) : modelOk d := by
  cases h with | mk dtype_ok b_pow2 b_le numel_b ids_len emap_len out_len numLocal_lt out_ids out_emap => ?_
  obtain ⟨e, he⟩ := b_pow2
  have hB : 1 ≤ d.B := by rw [he]; exact Nat.one_le_two_pow
  have h1 : d.B - 1 < 2 ^ 31 := by omega
  have h2 : d.B < 2 ^ 31 := by omega
  clear emap_len out_len ids_len out_ids out_emap he numel_b numLocal_lt
  obtain ⟨dt, hm, nl, ng, ne, B, ids, idsV, emap, mapV, out⟩ := d
  dsimp only at *
  rcases dtype_ok with rfl | rfl <;> cases hm <;>
    simp only [modelOk, Translated.Claims.CountExpertTokens.count_kernel_ok, Translated.Claims.CountExpertTokens.gen_count_kernel_i32_map_ok, Translated.Claims.CountExpertTokens.gen_count_kernel_i32_nomap_ok, Translated.Claims.CountExpertTokens.gen_count_kernel_i64_map_ok, Translated.Claims.CountExpertTokens.gen_count_kernel_i64_nomap_ok] <;> omega

end Claims.CountExpertTokens
