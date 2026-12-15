# `count_expert_tokens_i32`: expert token counts for MoE, vLLM

Every covered launch ends normally; element `e` of `expert_num_tokens` is the number of positions `j < numel` of `topk_ids` routed to the local expert `e` (the entry itself without an expert map; `expert_map[entry]` for a non-negative entry and `-1` for a negative one, with a map), exactly, and every other byte is unchanged.

The kernel is `_count_expert_num_tokens` of `source/count_expert_tokens.py` (lines 45-74); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.CountExpertTokens.claim` in `Claim.lean`.

`Claim.lean` is generated from the spec below by TVA's spec tool (`tva-spec lean`; `spec/README.md` of
TVA) and is its meaning: where the spec and `Claim.lean` seem to disagree, `Claim.lean` is the claim. How the
one maps to the other:

- the model is the kernel's machine translation (`## The translation` in `Claim.lean`), at the signature the
  `launch` gives;
- each `param` and `tensor` is a field of `Inst` (a tensor is its storage, a `Buf`); element `t[i, j]` of a
  tensor is element `tIdx d i j` of its storage (strides as declared, contiguous by default);
- `Inst.ok` holds the spec's `require` clauses and the conditions every launch needs, marked "(auto)": each
  `int32`/`int64` param's range, each storage holding its tensor (`_fits`), distinct output elements at distinct
  storage elements (`_inj`), outputs sharing no byte with other tensors (`_disj`), the grid within CUDA's
  limits, Triton's block shapes (`blocks`), the translation's own side conditions (`translated`);
- `Pre`: every storage valid, and the `assume` clauses (`Assumes`) on the initial values;
- `Post`: the tensors' values, as functions (`x : Nat → Nat → F32`): an input's initial values, an output's
  final ones (an `inout`'s initial ones are `t_init`); they satisfy the `ensure` clauses (`Ensures`); every
  byte outside the elements the launch writes is unchanged;
- a comparison that uses a float element as a number holds only where that element is finite (`isFinite`
  conjuncts, and `<def>_ok` for a `def` whose value uses elements); `==` between float elements is
  `FloatV.NaNEq`, `identical` is equality of the bits; `a - b` of naturals is an integer subtraction;
- each `instance` is a covered launch (`inst_<name>`, `inst_<name>_ok`); `claim_satisfiable` shows the
  conditions can hold together (at the `witness` instance when the spec has an `assume`).

## The spec

```
spec count_expert_tokens_i32
  "Every covered launch ends normally; element `e` of `expert_num_tokens` is the number of positions
   `j < numel` of `topk_ids` routed to the local expert `e` (the entry itself without an expert map;
   `expert_map[entry]` for a non-negative entry and `-1` for a negative one, with a map), exactly, and
   every other byte is unchanged."
title "expert token counts for MoE, vLLM"
namespace Claims.CountExpertTokens
source "source/count_expert_tokens.py" lines "45-74" kernel "_count_expert_num_tokens"
translate style loop_order = "assign", int_conv = "cast", other_conv = "fold"

param dtype : dtype {i32, i64}  "the dtype of `topk_ids` (`int32` from vLLM's routers, `int64` from DeepEP and the test)"
param hasMap : bool            "`HAS_EXPERT_MAP = expert_map is not None`"
param numLocal : int32         "`num_local_experts`: the grid, the output's length and the argument `num_experts`"
param numGlobal : nat          "the number of global experts (the map's length when there is a map)"
param numel : int32             "`topk_ids.numel()` (the argument `topk_numel`; the kernel reads `topk_ids` flat)"
param B : const        "the wrapper's `next_power_of_2(min(numel, 1024))`"

tensor ids : dtype[numel] in                   "`topk_ids`, contiguous"
tensor emap : i32[numGlobal] in when hasMap "`expert_map`: global id to local id or `-1`"
tensor out : i32[numLocal] out       "allocated fresh by the wrapper"

launch count_kernel(ids, out, numLocal, numel,
    if hasMap then some(emap) else none, hasMap, B)
  grid (numLocal)
  blocks [[B]]
  num_warps = 4  num_stages = 3

require numel_b : numel + B <= 2^31
  "`topk_numel` is an `int32` and `tl.cdiv`'s addition `topk_numel + (BLOCK_SIZE - 1)` does not wrap"

def routed(j : nat) : int :=
  if hasMap then (if ids[j] >= 0 then emap[nat(ids[j])] else -1) else ids[j]
  "the local expert position `j` is routed to"

assume ids_lt : hasMap -> forall j < numel: ids[j] < numGlobal
  "with a map, every entry is below the number of global experts (a global id, or negative)"

ensure count : forall e < numLocal: out[e] == sum(j < numel: if routed(j) == e then 1 else 0)
  "the exact count of positions routed to `e`"

gen ids := "rng.integers(-1, (max(numGlobal, 1) if hasMap else numLocal + 1), shape)"
gen emap := "rng.integers(-1, max(numLocal, 1), shape)"

instance setup_vllm_1x2_e64_ep0of1_map { dtype = i64, hasMap = true, numLocal = 64, numGlobal = 64,
    numel = 2, B = 2 }
instance setup_vllm_1x2_e64_ep0of1_nomap { dtype = i64, hasMap = false, numLocal = 64, numGlobal = 64,
    numel = 2, B = 2 }
instance setup_vllm_1x6_e64_ep0of2_map { dtype = i64, hasMap = true, numLocal = 32, numGlobal = 64,
    numel = 6, B = 8 }
instance setup_vllm_1x6_e64_ep0of2_nomap { dtype = i64, hasMap = false, numLocal = 32, numGlobal = 64,
    numel = 6, B = 8 }
instance setup_vllm_1x8_e64_ep0of4_map { dtype = i64, hasMap = true, numLocal = 16, numGlobal = 64,
    numel = 8, B = 8 }
instance setup_vllm_1x8_e64_ep0of4_nomap { dtype = i64, hasMap = false, numLocal = 16, numGlobal = 64,
    numel = 8, B = 8 }
instance setup_vllm_4x2_e64_ep0of1_map { dtype = i64, hasMap = true, numLocal = 64, numGlobal = 64,
    numel = 8, B = 8 }
instance setup_vllm_4x2_e64_ep0of1_nomap { dtype = i64, hasMap = false, numLocal = 64, numGlobal = 64,
    numel = 8, B = 8 }
instance setup_vllm_4x6_e64_ep0of2_map { dtype = i64, hasMap = true, numLocal = 32, numGlobal = 64,
    numel = 24, B = 32 }
instance setup_vllm_4x6_e64_ep0of2_nomap { dtype = i64, hasMap = false, numLocal = 32, numGlobal = 64,
    numel = 24, B = 32 }
instance setup_vllm_4x8_e64_ep0of4_map { dtype = i64, hasMap = true, numLocal = 16, numGlobal = 64,
    numel = 32, B = 32 }
instance setup_vllm_4x8_e64_ep0of4_nomap { dtype = i64, hasMap = false, numLocal = 16, numGlobal = 64,
    numel = 32, B = 32 }
instance setup_vllm_11x2_e64_ep0of1_map { dtype = i64, hasMap = true, numLocal = 64, numGlobal = 64,
    numel = 22, B = 32 }
instance setup_vllm_11x2_e64_ep0of1_nomap { dtype = i64, hasMap = false, numLocal = 64, numGlobal = 64,
    numel = 22, B = 32 }
instance setup_vllm_11x6_e64_ep0of2_map { dtype = i64, hasMap = true, numLocal = 32, numGlobal = 64,
    numel = 66, B = 128 }
instance setup_vllm_11x6_e64_ep0of2_nomap { dtype = i64, hasMap = false, numLocal = 32, numGlobal = 64,
    numel = 66, B = 128 }
instance setup_vllm_11x8_e64_ep0of4_map { dtype = i64, hasMap = true, numLocal = 16, numGlobal = 64,
    numel = 88, B = 128 }
instance setup_vllm_11x8_e64_ep0of4_nomap { dtype = i64, hasMap = false, numLocal = 16, numGlobal = 64,
    numel = 88, B = 128 }
instance setup_vllm_127x2_e64_ep0of1_map { dtype = i64, hasMap = true, numLocal = 64, numGlobal = 64,
    numel = 254, B = 256 }
instance setup_vllm_127x2_e64_ep0of1_nomap { dtype = i64, hasMap = false, numLocal = 64, numGlobal = 64,
    numel = 254, B = 256 }
instance setup_vllm_127x6_e64_ep0of2_map { dtype = i64, hasMap = true, numLocal = 32, numGlobal = 64,
    numel = 762, B = 1024 }
instance setup_vllm_127x6_e64_ep0of2_nomap { dtype = i64, hasMap = false, numLocal = 32, numGlobal = 64,
    numel = 762, B = 1024 }
instance setup_vllm_127x8_e64_ep0of4_map { dtype = i64, hasMap = true, numLocal = 16, numGlobal = 64,
    numel = 1016, B = 1024 }
instance setup_vllm_127x8_e64_ep0of4_nomap { dtype = i64, hasMap = false, numLocal = 16, numGlobal = 64,
    numel = 1016, B = 1024 }
instance setup_vllm_128x2_e64_ep0of1_map { dtype = i64, hasMap = true, numLocal = 64, numGlobal = 64,
    numel = 256, B = 256 }
instance setup_vllm_128x2_e64_ep0of1_nomap { dtype = i64, hasMap = false, numLocal = 64, numGlobal = 64,
    numel = 256, B = 256 }
instance setup_vllm_128x6_e64_ep0of2_map { dtype = i64, hasMap = true, numLocal = 32, numGlobal = 64,
    numel = 768, B = 1024 }
instance setup_vllm_128x6_e64_ep0of2_nomap { dtype = i64, hasMap = false, numLocal = 32, numGlobal = 64,
    numel = 768, B = 1024 }
instance setup_vllm_128x8_e64_ep0of4_map { dtype = i64, hasMap = true, numLocal = 16, numGlobal = 64,
    numel = 1024, B = 1024 }
instance setup_vllm_128x8_e64_ep0of4_nomap { dtype = i64, hasMap = false, numLocal = 16, numGlobal = 64,
    numel = 1024, B = 1024 }
instance setup_vllm_3333x2_e64_ep0of1_map { dtype = i64, hasMap = true, numLocal = 64, numGlobal = 64,
    numel = 6666, B = 1024 }
instance setup_vllm_3333x2_e64_ep0of1_nomap { dtype = i64, hasMap = false, numLocal = 64, numGlobal = 64,
    numel = 6666, B = 1024 }
instance setup_vllm_3333x6_e64_ep0of2_map { dtype = i64, hasMap = true, numLocal = 32, numGlobal = 64,
    numel = 19998, B = 1024 }
instance setup_vllm_3333x6_e64_ep0of2_nomap { dtype = i64, hasMap = false, numLocal = 32, numGlobal = 64,
    numel = 19998, B = 1024 }
instance setup_vllm_3333x8_e64_ep0of4_map { dtype = i64, hasMap = true, numLocal = 16, numGlobal = 64,
    numel = 26664, B = 1024 }
instance setup_vllm_3333x8_e64_ep0of4_nomap { dtype = i64, hasMap = false, numLocal = 16, numGlobal = 64,
    numel = 26664, B = 1024 }
instance setup_vllm_7317x2_e64_ep0of1_map { dtype = i64, hasMap = true, numLocal = 64, numGlobal = 64,
    numel = 14634, B = 1024 }
instance setup_vllm_7317x2_e64_ep0of1_nomap { dtype = i64, hasMap = false, numLocal = 64, numGlobal = 64,
    numel = 14634, B = 1024 }
instance setup_vllm_7317x6_e64_ep0of2_map { dtype = i64, hasMap = true, numLocal = 32, numGlobal = 64,
    numel = 43902, B = 1024 }
instance setup_vllm_7317x6_e64_ep0of2_nomap { dtype = i64, hasMap = false, numLocal = 32, numGlobal = 64,
    numel = 43902, B = 1024 }
instance setup_vllm_7317x8_e64_ep0of4_map { dtype = i64, hasMap = true, numLocal = 16, numGlobal = 64,
    numel = 58536, B = 1024 }
instance setup_vllm_7317x8_e64_ep0of4_nomap { dtype = i64, hasMap = false, numLocal = 16, numGlobal = 64,
    numel = 58536, B = 1024 }
instance setup_numel_1x1_e32_ep0of2_map { dtype = i64, hasMap = true, numLocal = 16, numGlobal = 32,
    numel = 1, B = 1 }
instance setup_numel_1x1_e32_ep0of2_nomap { dtype = i64, hasMap = false, numLocal = 16, numGlobal = 32,
    numel = 1, B = 1 }
instance setup_numel_112x1_e32_ep0of2_map { dtype = i64, hasMap = true, numLocal = 16, numGlobal = 32,
    numel = 112, B = 128 }
instance setup_numel_112x1_e32_ep0of2_nomap { dtype = i64, hasMap = false, numLocal = 16, numGlobal = 32,
    numel = 112, B = 128 }
instance setup_numel_1024x1_e32_ep0of2_map { dtype = i64, hasMap = true, numLocal = 16, numGlobal = 32,
    numel = 1024, B = 1024 }
instance setup_numel_1024x1_e32_ep0of2_nomap { dtype = i64, hasMap = false, numLocal = 16, numGlobal = 32,
    numel = 1024, B = 1024 }
instance setup_numel_1025x1_e32_ep0of2_map { dtype = i64, hasMap = true, numLocal = 16, numGlobal = 32,
    numel = 1025, B = 1024 }
instance setup_numel_1025x1_e32_ep0of2_nomap { dtype = i64, hasMap = false, numLocal = 16, numGlobal = 32,
    numel = 1025, B = 1024 }
instance setup_numel_2047x1_e32_ep0of2_map { dtype = i64, hasMap = true, numLocal = 16, numGlobal = 32,
    numel = 2047, B = 1024 }
instance setup_numel_2047x1_e32_ep0of2_nomap { dtype = i64, hasMap = false, numLocal = 16, numGlobal = 32,
    numel = 2047, B = 1024 }
instance setup_numel_8191x1_e32_ep0of2_map { dtype = i64, hasMap = true, numLocal = 16, numGlobal = 32,
    numel = 8191, B = 1024 }
instance setup_numel_8191x1_e32_ep0of2_nomap { dtype = i64, hasMap = false, numLocal = 16, numGlobal = 32,
    numel = 8191, B = 1024 }
instance setup_dsv3_4096x8_e256_ep0of8_map { dtype = i32, hasMap = true, numLocal = 32, numGlobal = 256,
    numel = 32768, B = 1024 }
instance setup_dsv3_4096x8_e256_ep0of8_nomap { dtype = i32, hasMap = false, numLocal = 32, numGlobal = 256,
    numel = 32768, B = 1024 }
instance setup_dsv3rr_16384x8_e256_ep0of16_map { dtype = i32, hasMap = true, numLocal = 16, numGlobal = 256,
    numel = 131072, B = 1024 }
instance setup_dsv3rr_16384x8_e256_ep0of16_nomap { dtype = i32, hasMap = false, numLocal = 16, numGlobal = 256,
    numel = 131072, B = 1024 }
instance setup_qwen_2000x8_e128_ep0of1_map { dtype = i32, hasMap = true, numLocal = 128, numGlobal = 128,
    numel = 16000, B = 1024 }
instance setup_qwen_2000x8_e128_ep0of1_nomap { dtype = i32, hasMap = false, numLocal = 128, numGlobal = 128,
    numel = 16000, B = 1024 }
instance setup_uneven_513x8_e128_ep0of3_map { dtype = i32, hasMap = true, numLocal = 43, numGlobal = 128,
    numel = 4104, B = 1024 }
instance setup_uneven_513x8_e128_ep0of3_nomap { dtype = i32, hasMap = false, numLocal = 43, numGlobal = 128,
    numel = 4104, B = 1024 }
instance setup_uneven_513x8_e128_ep2of3_map { dtype = i32, hasMap = true, numLocal = 42, numGlobal = 128,
    numel = 4104, B = 1024 }
instance setup_uneven_513x8_e128_ep2of3_nomap { dtype = i32, hasMap = false, numLocal = 42, numGlobal = 128,
    numel = 4104, B = 1024 }
instance setup_mixtral_777x2_e8_ep0of1_map { dtype = i32, hasMap = true, numLocal = 8, numGlobal = 8,
    numel = 1554, B = 1024 }
instance setup_mixtral_777x2_e8_ep0of1_nomap { dtype = i32, hasMap = false, numLocal = 8, numGlobal = 8,
    numel = 1554, B = 1024 }
instance setup_one_1x8_e256_ep0of8_map { dtype = i32, hasMap = true, numLocal = 32, numGlobal = 256,
    numel = 8, B = 8 }
instance setup_one_1x8_e256_ep0of8_nomap { dtype = i32, hasMap = false, numLocal = 32, numGlobal = 256,
    numel = 8, B = 8 }

witness setup_numel_1x1_e32_ep0of2_map
```
