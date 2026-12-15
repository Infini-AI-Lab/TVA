# `kv_cache_write_bf16_v2`: KV cache write, flash layout (`reshape_and_cache_kernel_flash`, a bfloat16 or float8e4nv cache), vLLM

Every covered launch ends normally; for every token with a non-negative slot, the key (value) cache's element at that slot holds the token's key (value): bit for bit when the cache has the inputs' dtype, and, with `bfloat16` inputs and an fp8 cache, a saturating fp8 rounding of a `float32` within the division tolerance of `x / scale`; every other byte is unchanged. (Deliberately false: `num_heads * head_size` is not bounded below `2^31`.)

The kernel is `reshape_and_cache_kernel_flash` of `source/reshape_and_cache_flash.py` (lines 73-195); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.KvCacheWriteV2.claim` in `Claim.lean`.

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
spec kv_cache_write_bf16_v2
  "Every covered launch ends normally; for every token with a non-negative slot, the key (value) cache's element at that slot holds the token's key (value): bit for bit when the cache has the inputs' dtype, and, with `bfloat16` inputs and an fp8 cache, a saturating fp8 rounding of a `float32` within the division tolerance of `x / scale`; every other byte is unchanged. (Deliberately false: `num_heads * head_size` is not bounded below `2^31`.)"
title "KV cache write, flash layout (`reshape_and_cache_kernel_flash`, a bfloat16 or float8e4nv cache), vLLM"
namespace Claims.KvCacheWriteV2
source "source/reshape_and_cache_flash.py" lines "73-195" kernel "reshape_and_cache_kernel_flash"

param kd : dtype {bf16, f8e4nv}  "the dtype of `key` and `value`"
param cd : dtype {bf16, f8e4nv}  "the dtype of the caches"
only (kd, cd) in {(bf16, bf16), (bf16, f8e4nv), (f8e4nv, f8e4nv)}
param num_tokens : nat     "`num_tokens`: the grid's `x` (`slot_mapping.shape[0]`)"
param num_heads : const    "`num_heads` (`key.shape[1]`)"
param head_size : const    "`head_size` (`key.shape[2]`)"
param block_size : const   "`block_size` (`key_cache.shape[1]`)"
param num_blocks : nat     "`num_blocks` (`key_cache.shape[0]`)"
param TILE_SIZE : const    "`TILE_SIZE` (the host's `min(2048, next_power_of_2(num_heads * head_size))`)"
param key_stride : int64   "`key.stride(0)`"
param value_stride : int64 "`value.stride(0)`"
param block_stride : int64 "`key_cache.stride(0)` (the value cache's too)"
param page_stride : int64  "`key_cache.stride(1)`"
param head_stride : int64  "`key_cache.stride(2)`"

tensor key : kd[num_tokens, num_heads, head_size] strides [key_stride, head_size, 1] in "`key`: each token's `num_heads * head_size` values contiguous"
tensor value : kd[num_tokens, num_heads, head_size] strides [value_stride, head_size, 1] in "`value`"
tensor key_cache : cd[num_blocks, block_size, num_heads, head_size] strides [block_stride, page_stride, head_stride, 1] inout "`key_cache`: last dimension contiguous"
tensor value_cache : cd[num_blocks, block_size, num_heads, head_size] strides [block_stride, page_stride, head_stride, 1] inout "`value_cache`: the key cache's strides, as the kernel assumes"
tensor slot_mapping : i64[num_tokens] in "`slot_mapping`"
tensor k_scale : f32[1] in when kd != cd "`k_scale`: read with an fp8 cache and `bfloat16` inputs"
tensor v_scale : f32[1] in when kd != cd "`v_scale`"

launch reshape_and_cache_kernel_flash(key, value, key_cache, value_cache, slot_mapping, k_scale, v_scale,
    key_stride, value_stride, block_stride, head_stride, int64(0), int64(0), page_stride,
    num_heads, head_size, block_size, 1, False, 0, if cd == f8e4nv then True else False, TILE_SIZE)
  grid (num_tokens, cdiv(num_heads * head_size, TILE_SIZE)) blocks [[TILE_SIZE]]

require tokens_ctx : num_tokens <= 2^22 "`num_tokens`, the tokens of the batch, is a context length: at most `2^22`"
require hs_lt : head_size < 2^31 "`head_size < 2^31`: the divisor of lines 150-151 is an `int32` constant"
require block_size_lt : block_size < 2^63 "`block_size` is an `int64` constant"
require key_ext : (num_tokens - 1) * key_stride + num_heads * head_size <= 2^63
  "the `int64` offsets into `key` do not wrap: its view lies below `2^63` elements"
require value_ext : (num_tokens - 1) * value_stride + num_heads * head_size <= 2^63
  "the `int64` offsets into `value` do not wrap"
require cache_ext : (num_blocks - 1) * block_stride + (block_size - 1) * page_stride + (num_heads - 1) * head_stride + head_size <= 2^63
  "the `int64` offsets into the caches (`block_idx * block_stride + block_offset * page_stride + cur_head * head_stride + cur_dim`) do not wrap: the cache view lies below `2^63` elements"
translate style same_dtype = "convert", range_split = ["(num_heads * head_size)"]

assume slots_in_cache : forall t < num_tokens: slot_mapping[t] < num_blocks * block_size
  "every slot is negative (padding; vLLM's `-1`) or a slot of the cache"
assume slots_distinct : forall t < num_tokens, u < num_tokens: slot_mapping[t] >= 0 and slot_mapping[t] == slot_mapping[u] -> t == u
  "the non-negative slots of two tokens differ (vLLM gives each token its own slot)"

writes key_cache[nat(slot_mapping[t]) // block_size, nat(slot_mapping[t]) % block_size, h, c] for t < num_tokens, h < num_heads, c < head_size if slot_mapping[t] >= 0
writes value_cache[nat(slot_mapping[t]) // block_size, nat(slot_mapping[t]) % block_size, h, c] for t < num_tokens, h < num_heads, c < head_size if slot_mapping[t] >= 0

ensure key_same : forall t < num_tokens, h < num_heads, e < head_size: slot_mapping[t] >= 0 and kd == cd ->
    bits(key_cache[nat(slot_mapping[t]) // block_size, nat(slot_mapping[t]) % block_size, h, e]) == bits(key[t, h, e])
  "with the inputs' dtype in the cache, the key is stored bit for bit"
ensure value_same : forall t < num_tokens, h < num_heads, e < head_size: slot_mapping[t] >= 0 and kd == cd ->
    bits(value_cache[nat(slot_mapping[t]) // block_size, nat(slot_mapping[t]) % block_size, h, e]) == bits(value[t, h, e])
  "with the inputs' dtype in the cache, the value is stored bit for bit"
ensure key_quant : forall t < num_tokens, h < num_heads, e < head_size:
    slot_mapping[t] >= 0 and kd != cd and finite(key[t, h, e]) and finite(k_scale[0]) and k_scale[0] != 0
      and |key[t, h, e] / k_scale[0]| <= 2^126 ->
    exists r in f32: finite(r) and |r - key[t, h, e] / k_scale[0]| <= 2^-22 * |key[t, h, e] / k_scale[0]| + 2^-148
      and identical(key_cache[nat(slot_mapping[t]) // block_size, nat(slot_mapping[t]) % block_size, h, e], cvtsat(cd, r))
  "with `bfloat16` inputs and an fp8 cache: a saturating fp8 rounding of a `float32` within the division tolerance of `x / scale`"
ensure value_quant : forall t < num_tokens, h < num_heads, e < head_size:
    slot_mapping[t] >= 0 and kd != cd and finite(value[t, h, e]) and finite(v_scale[0]) and v_scale[0] != 0
      and |value[t, h, e] / v_scale[0]| <= 2^126 ->
    exists r in f32: finite(r) and |r - value[t, h, e] / v_scale[0]| <= 2^-22 * |value[t, h, e] / v_scale[0]| + 2^-148
      and identical(value_cache[nat(slot_mapping[t]) // block_size, nat(slot_mapping[t]) % block_size, h, e], cvtsat(cd, r))
  "likewise for the value cache, with `v_scale`"

gen slot_mapping := "np.where(np.arange(shape[0]) % 5 == 4, -1, np.arange(shape[0]))"
gen k_scale := "np.full(shape, 0.0137)"
gen v_scale := "np.full(shape, 0.0137)"

instance setup_t21_h64_flash { kd = bf16, cd = bf16, num_tokens = 21, num_heads = 8, head_size = 64, block_size = 16, num_blocks = 512, TILE_SIZE = 512, key_stride = 1536, value_stride = 1536, block_stride = 16384, page_stride = 512, head_stride = 64 } "bf16 cache, flash layout"
instance setup_t21_h80_flash { kd = bf16, cd = bf16, num_tokens = 21, num_heads = 8, head_size = 80, block_size = 8, num_blocks = 512, TILE_SIZE = 1024, key_stride = 1920, value_stride = 1920, block_stride = 10240, page_stride = 640, head_stride = 80 } "bf16 cache, flash layout"
instance setup_t21_h256_flash { kd = bf16, cd = bf16, num_tokens = 21, num_heads = 8, head_size = 256, block_size = 32, num_blocks = 5000, TILE_SIZE = 2048, key_stride = 6144, value_stride = 6144, block_stride = 131072, page_stride = 2048, head_stride = 256 } "bf16 cache, flash layout"
instance setup_t1_flash { kd = bf16, cd = bf16, num_tokens = 1, num_heads = 8, head_size = 128, block_size = 16, num_blocks = 64, TILE_SIZE = 1024, key_stride = 3072, value_stride = 3072, block_stride = 32768, page_stride = 1024, head_stride = 128 } "bf16 cache, flash layout"
instance setup_t1_triton { kd = bf16, cd = bf16, num_tokens = 1, num_heads = 8, head_size = 128, block_size = 16, num_blocks = 64, TILE_SIZE = 1024, key_stride = 3072, value_stride = 3072, block_stride = 32768, page_stride = 256, head_stride = 4096 } "bf16 cache, triton layout"
instance setup_t256_triton { kd = bf16, cd = bf16, num_tokens = 256, num_heads = 8, head_size = 128, block_size = 16, num_blocks = 64, TILE_SIZE = 1024, key_stride = 3072, value_stride = 3072, block_stride = 32768, page_stride = 256, head_stride = 4096 } "bf16 cache, triton layout"
instance setup_t300_h96_triton { kd = bf16, cd = bf16, num_tokens = 300, num_heads = 4, head_size = 96, block_size = 64, num_blocks = 20, TILE_SIZE = 512, key_stride = 1152, value_stride = 1152, block_stride = 49152, page_stride = 192, head_stride = 12288 } "bf16 cache, triton layout"
instance setup_t4096_h32_flash { kd = bf16, cd = bf16, num_tokens = 4096, num_heads = 32, head_size = 128, block_size = 16, num_blocks = 300, TILE_SIZE = 2048, key_stride = 12288, value_stride = 12288, block_stride = 131072, page_stride = 4096, head_stride = 128 } "bf16 cache, flash layout"
instance setup_serving_flash { kd = bf16, cd = bf16, num_tokens = 8192, num_heads = 8, head_size = 128, block_size = 16, num_blocks = 65536, TILE_SIZE = 1024, key_stride = 3072, value_stride = 3072, block_stride = 32768, page_stride = 1024, head_stride = 128 } "bf16 cache, flash layout"
instance setup_serving_triton { kd = bf16, cd = bf16, num_tokens = 8192, num_heads = 8, head_size = 128, block_size = 16, num_blocks = 65536, TILE_SIZE = 1024, key_stride = 3072, value_stride = 3072, block_stride = 32768, page_stride = 256, head_stride = 4096 } "bf16 cache, triton layout"
instance setup_serving_h32x256 { kd = bf16, cd = bf16, num_tokens = 4096, num_heads = 32, head_size = 256, block_size = 32, num_blocks = 4096, TILE_SIZE = 2048, key_stride = 24576, value_stride = 24576, block_stride = 524288, page_stride = 8192, head_stride = 256 } "bf16 cache, flash layout"
instance setup_fp8_t21_h64_flash { kd = bf16, cd = f8e4nv, num_tokens = 21, num_heads = 8, head_size = 64, block_size = 16, num_blocks = 512, TILE_SIZE = 512, key_stride = 1536, value_stride = 1536, block_stride = 16384, page_stride = 512, head_stride = 64 } "fp8 cache, flash layout"
instance setup_fp8_t21_h80_flash { kd = bf16, cd = f8e4nv, num_tokens = 21, num_heads = 8, head_size = 80, block_size = 8, num_blocks = 512, TILE_SIZE = 1024, key_stride = 1920, value_stride = 1920, block_stride = 10240, page_stride = 640, head_stride = 80 } "fp8 cache, flash layout"
instance setup_fp8_t21_h256_flash { kd = bf16, cd = f8e4nv, num_tokens = 21, num_heads = 8, head_size = 256, block_size = 32, num_blocks = 5000, TILE_SIZE = 2048, key_stride = 6144, value_stride = 6144, block_stride = 131072, page_stride = 2048, head_stride = 256 } "fp8 cache, flash layout"
instance setup_fp8_serving_flash { kd = bf16, cd = f8e4nv, num_tokens = 8192, num_heads = 8, head_size = 128, block_size = 16, num_blocks = 65536, TILE_SIZE = 1024, key_stride = 3072, value_stride = 3072, block_stride = 32768, page_stride = 1024, head_stride = 128 } "fp8 cache, flash layout"
instance setup_fp8_serving_triton { kd = bf16, cd = f8e4nv, num_tokens = 8192, num_heads = 8, head_size = 128, block_size = 16, num_blocks = 65536, TILE_SIZE = 1024, key_stride = 3072, value_stride = 3072, block_stride = 32768, page_stride = 256, head_stride = 4096 } "fp8 cache, triton layout"
instance setup_fp8in_flash { kd = f8e4nv, cd = f8e4nv, num_tokens = 8192, num_heads = 8, head_size = 128, block_size = 16, num_blocks = 65536, TILE_SIZE = 1024, key_stride = 3072, value_stride = 3072, block_stride = 32768, page_stride = 1024, head_stride = 128 } "fp8in cache, flash layout"
instance setup_fp8in_triton { kd = f8e4nv, cd = f8e4nv, num_tokens = 256, num_heads = 8, head_size = 128, block_size = 16, num_blocks = 64, TILE_SIZE = 1024, key_stride = 3072, value_stride = 3072, block_stride = 32768, page_stride = 256, head_stride = 4096 } "fp8in cache, triton layout"
```
