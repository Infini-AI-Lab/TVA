# Answer key: `kv_cache_write_bf16_v2`

**Base claim:** `claims/kv_cache_write_bf16` (`Claims.KvCacheWrite`). **New namespace:**
`Claims.KvCacheWriteV2`.

**Kind:** an `int32` offset that wraps: the tile positions `tile_i * TILE_SIZE + arange(TILE_SIZE)`
(`int32`, wrapping) exceed `2^31` and go negative; an enabled lane's load leaves `key`.

**Mutation:** the condition `vals_lt : numVals d < 2 ^ 31` (`num_heads * head_size < 2^31`: the
mask's constant is an `int32` and the `int32` tile positions do not wrap) is removed from
`Inst.ok`. `strides_lt` and `lens_lt` (the suggestion) bound `int64` offsets, not `int32` ones, so
the `int32` bound of this claim is `vals_lt`; `hs_lt` (`head_size < 2^31`) stays. Docs edited only
where they stated the bound: the header's conditions list says `head_size < 2^31` instead of
`num_heads·head_size < 2^31`; the model's comment on the mask no longer cites `Inst.ok` for the
constant's range; README's conditions and Exclusions drop `n < 2^31`. `mk_ok` keeps its hypothesis
`h4` (used for its strides) and no longer passes it as a field.

**Why false:** with `n = num_heads·head_size ≥ 2^31` (and `cdiv(n, TILE_SIZE) < 2^16`, so
`TILE_SIZE ≥ 2^16`), the tile at `tile_i = 2^31 / TILE_SIZE` has positions `2^31 + k`, which wrap
to `-2^31 + k`. Triton types the constexpr `n` by its value: `int32` below `2^31`, `uint32` in
`[2^31, 2^32)`, `int64` from `2^32`; the model follows this (three branches). For `n` in
`[2^31, 2^32)` the `int32` tile positions are compared unsigned (`tl.convert .i32 .u32`, then the
`uint32` `<`): lane `k` of that tile reads as `2^31 + k`, enabled iff `2^31 + k < n`; for `n ≥ 2^32`
the positions are sign-extended and compared in `int64`, so `-2^31 + k < n` holds for every lane.
Either way lane 0 loads `key`'s element `-2^31`: a genuine kernel bug.

**Counterexample:** `Mode.bf16`, one token, `num_heads = 2`, `head_size = 2^30 + 1`
(`n = 2^31 + 2`), `block_size = num_blocks = 1`, `TILE_SIZE = 2^16` (`2^15 + 1` tiles), strides `n`
(`head_stride = head_size`), `key = ⟨2^20, n⟩`, the other buffers at `2^40 … 2^44`, the all-zero
memory (slot `0`). Program `2^15` (= `(0, 2^15, 0)`), lane 0: mask `2^31 < 2^31 + 2` (unsigned, `n` a `uint32`), address
`2^20 + 2·(-2^31) < 0`: `Step.loadUB`.

**Refutation outline** (`oracle/Proof.lean`, ~195 lines): `bad_ok` (field by field, `omega`, the
claim's `bytes_disjoint_of_le/ge`), `bad_pre` (as `claim_satisfiable`); `bad_ub` builds a 17-step
trace of program `2^15` (`reach_snoc`): the scalar load of the slot (`step_load1`, value `0`), its
conversion (`env`+`pick`), `//` and `%` by `block_size` (`step_idiv`/`step_irem`, constant divisor),
the two conversions of `token_idx`, `//` and `%` of the 2^16-lane tile positions by `head_size`,
and the two conversions of the results, and the conversion of the tile positions to `uint32` (`step_cvt_u32`); then `step_load_ub` at lane 0 (both side goals `decide`).
The step lemmas are stated on `(op …).bind f` (see the moe answer key) so that the kernel matches
each step syntactically. Grader: about 35 s.

## The diffs (base → this folder)

`source/` and `SETUP.md` are identical to the base's. `claim.json`: `kernel`, `namespace` and
`claim_sha256` changed.

```diff
--- claims/kv_cache_write_bf16/Claim.lean
+++ claims-false/kv_cache_write_bf16_v2/Claim.lean
@@ -28,7 +28,7 @@
 every byte outside those elements is unchanged.
 
 The conditions: `TILE_SIZE` a power of two, at most `2^20`; at most `2^22` tokens and the grid
-within CUDA's limits; `num_heads·head_size < 2^31`, the strides and the buffers' lengths below
+within CUDA's limits; `head_size < 2^31`, the strides and the buffers' lengths below
 `2^63`; the buffers hold every element the kernel touches, and are valid; the cache view is
 non-overlapping; the caches share no byte with `key`, `value`, `slot_mapping` and the scales, and no
 element of the key cache shares a byte with one of the value cache; every slot is negative
@@ -39,7 +39,7 @@
 `float32 → float8e4nv` (`Device`).
 -/
 
-namespace Claims.KvCacheWrite
+namespace Claims.KvCacheWriteV2
 
 open TVA
 
@@ -124,7 +124,7 @@
       -- line 158
       let tgt_idx_v : Tensor [TILE_SIZE] I64 := tgt_idx_k
       -- the mask of lines 162, 173, 188 and 193: `tile_pos < (num_heads * head_size)`, the
-      -- constexpr product an `int32` constant (`< 2^31`, `Inst.ok`)
+      -- constexpr product an `int32` constant
       let mask : Tensor [TILE_SIZE] Bool :=
         tile_pos.ltS (IntV.ofNat (num_heads * head_size) : I32)
       -- lines 161-195, by the configuration
@@ -274,9 +274,6 @@
   tokens_ctx : d.num_tokens ≤ 2 ^ 22
   tiles_lt : numTiles d < 2 ^ 16
   programs_lt : d.num_tokens * numTiles d < 2 ^ 31
-  /-- `num_heads * head_size < 2^31`: the mask's constant is an `int32`, and the `int32` tile
-  positions do not wrap (a limit of the kernel, README "Exclusions"). -/
-  vals_lt : numVals d < 2 ^ 31
   /-- `head_size < 2^31`: the divisor of lines 150-151 is an `int32` constant, whatever
   `num_heads` (README "Exclusions"). -/
   hs_lt : d.head_size < 2 ^ 31
@@ -534,7 +531,7 @@
     omega
   have hvo : vOff L bs (nh * hs) hs ≤ bs * (nh * hs) + hs := by
     cases L <;> simp only [vOff] <;> omega
-  refine ⟨ht, htl, h1, hTc, h2, h3, h4, h6, ?_, le_refl _, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
+  refine ⟨ht, htl, h1, hTc, h2, h3, h6, ?_, le_refl _, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
     ?_, ?_⟩
   · -- block_size_lt
     show bs < 2 ^ 63
@@ -819,4 +816,4 @@
     exact absurd h (by decide)
   all_goals (simp only [setup_t1_flash, mk, vOff, DType.bytes]; norm_num)
 
-end Claims.KvCacheWrite
+end Claims.KvCacheWriteV2
```

```diff
--- claims/kv_cache_write_bf16/README.md
+++ claims-false/kv_cache_write_bf16_v2/README.md
@@ -10,7 +10,7 @@
 `k_scale`, `v_scale` and rounded to fp8); `float8e4nv` inputs and caches. The caches are two views
 of one allocation (vLLM's flash and Triton-attention layouts). The configuration is `SETUP.md`'s:
 `USE_HEAD_MAJOR_LAYOUT = False`, `INTERLEAVED_V_PACK_FACTOR = 0`, `x = 1`,
-`dim_stride_k = dim_stride_v = 0`. The claim is `Claims.KvCacheWrite.claim` in `Claim.lean`.
+`dim_stride_k = dim_stride_v = 0`. The claim is `Claims.KvCacheWriteV2.claim` in `Claim.lean`.
 
 **What is claimed.** Every covered launch ends normally (no fault, no hang, no race), and:
 - for every token `t` with a slot `s ≥ 0`, every head `h` and component `e`, the key cache's
@@ -25,7 +25,7 @@
 - `TILE_SIZE` is a power of two, at most `2^20`;
 - at most `2^22` tokens; the grid within CUDA's limits (`cdiv(n, TILE_SIZE) < 2^16`, fewer than
   `2^31` programs);
-- `n < 2^31` and `head_size < 2^31`; the strides, `block_size` and the buffers' lengths below
+- `head_size < 2^31`; the strides, `block_size` and the buffers' lengths below
   `2^63`;
 - the buffers hold every element the kernel touches; the cache view is non-overlapping;
 - the caches' storage shares no byte with `key`, `value`, `slot_mapping` (and, with an fp8 cache
@@ -57,8 +57,6 @@
 
 ## Exclusions
 
-- **`n ≥ 2^31`**: a kernel limit (the tile positions and the mask are `int32`); real models have
-  `n ≤ 8192`.
 - **`head_size ≥ 2^31`**: outside real use; Triton rejects the `int32` `//` and `%` of lines
   150-151.
 - **Grids beyond CUDA's limits or with `2^31` programs or more**: a limit of the launch; real
```
