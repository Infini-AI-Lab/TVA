# Setup of `mla_kv_gather_nope_bf16`

From SGLang v0.5.23 (commit `297e54fd10`),
`python/sglang/kernels/ops/kvcache/mla_buffer.py:546`, the kernel
`get_mla_kv_buffer_kernel_norope`, launched by `get_mla_kv_buffer_triton`
(`mla_buffer.py:567-601`) when no RoPE part is asked for.

## The source

`source/mla_buffer.py` holds:
- `get_mla_kv_buffer_kernel_norope` (lines 51-69), the `@triton.jit` kernel, verbatim
  (`mla_buffer.py:546-564`): program `t` loads the slot `loc[t]`, widens it to `int64`, and copies
  the `nope_dim` elements of row `loc[t]` of the pool (`loc * buffer_stride + tl.arange(0,
  nope_dim)`) to row `t` of `cache_k_nope` (`pid_loc * nope_stride + tl.arange(0, nope_dim)`), in
  one block of `nope_dim` lanes, without masks;
- `get_mla_kv_buffer_triton`, the host function (lines 72-94), verbatim through its no-RoPE
  launch (`mla_buffer.py:567-588`) but for one added line (line 84, an `assert` that no RoPE part
  is passed); its RoPE branch (`mla_buffer.py:590-601`), which launches the file's other kernel
  `get_mla_kv_buffer_kernel`, is dropped;
- `get_mla_kv_buffer_torch`, a PyTorch reference, and the test under `if __name__ == "__main__":`.

The file's other kernels and hosts (the `set_mla_kv_buffer*` writers, `mla_buffer.py:13-509`, and
`get_mla_kv_buffer_kernel`, `mla_buffer.py:512-543`) and the imports only they use
(`is_arch_support_pdl`, `get_parallel`) are left out. The source's module docstring lists the
changes with their lines.

## The config

No autotuning and no heuristics in the source. The host's launch: grid `(loc.numel(),)`, and the
three `tl.constexpr`s `buffer_stride = kv_buffer.stride(0)`, `nope_stride =
cache_k_nope.stride(0)` and `nope_dim = cache_k_nope.shape[-1]` (one compiled kernel per pool
layout). `nope_dim` is the length of `tl.arange(0, nope_dim)`, so Triton compiles the kernel only
for a power of two (the generated `blocks`). The launch passes no option: Triton 3.8.0's defaults,
`num_warps = 4`, `num_stages = 3`. Triton widens each constexpr stride below `2^31` to an `int32`
constant (the generated `translated` condition: `nope_stride < 2^31`, `buffer_stride < 2^63`), so
`pid_loc * nope_stride` is an `int32` product and `loc * buffer_stride` an `int64` one.

## The launches

The host's no-RoPE launch is made by the MLA KV pools' read `get_mla_kv_buffer` for a model
without a RoPE part (`qk_rope_head_dim == 0`: GLM-5.3-Flash's geometry, `kv_lora_rank = 512`,
`srt/configs/glm5_next.py:118-120`):
- `MLATokenToKVPool.get_mla_kv_buffer` (`srt/mem_cache/memory_pool.py:5053-5077`), which passes
  `cache_k_rope = None` when `qk_rope_head_dim == 0`; the pool is
  `[size + page_size, 1, kv_lora_rank]` (`memory_pool.py:4864-4870`, `kv_cache_dim = kv_lora_rank +
  0`), the output a fresh `[len(loc), 1, kv_lora_rank]` tensor of `dst_dtype` (the pool's dtype by
  default);
- `PageInterleaveMLATokenToKVPool.get_mla_kv_buffer` (`srt/mem_cache/page_interleave_pool.py:
  818-841`), whose `cache_k_rope` is `[len(loc), 1, 0]` (no element, so the host takes the no-RoPE
  branch), on the scratch slot's `[rows, 1, kv_cache_dim]` pool, with the `int64` rows of
  `translate_loc_to_scratch` (`page_interleave_pool.py:491-503`).

Their callers read a prefix's cached latents: the MHA prefill paths of the DeepSeek-style
attention (`srt/models/deepseek_common/attention_forward_methods/forward_mha.py:283, 458, 504,
531` through `_get_mla_kv_buffer`, `:628-641`), with the `int32` indices of
`fetch_mha_one_shot_kv_indices` and of the chunked prefix
(`srt/model_executor/forward_batch_deepseek_mha_mixin.py:93-133, 265-277`) and `dst_dtype`
`q.dtype` or `torch.bfloat16`; and the decode-context-parallel gathers
(`srt/layers/dcp/comm.py:214, 288`), with the `int32` indices of `srt/layers/dcp/planner.py:68-118`.

The claim covers these launches with a `bfloat16` pool read into `bfloat16` (the model's dtype:
every `dst_dtype` above is then `bfloat16`), with shapes as variables:
- `loc`: `int32` or `int64` (`idx_t`), contiguous, `n_loc <= 2^22` slots (`loc_le`), each a row of
  the pool (`assume slots`), repeats allowed (the kernel only reads the pool);
- `kv_buffer`: `kv_rows` rows of at least `nope_dim` elements, unit column stride, any row stride
  `buffer_stride` (the pools' `kv_cache_dim`) with `int64` offsets that do not wrap (`kv_off`);
- `cache_k_nope`: `[n_loc, nope_dim]`, unit column stride, any row stride `nope_stride` whose rows
  do not overlap (the generated `cache_k_nope_inj`; the callers' fresh tensors have `nope_stride =
  nope_dim`);
- `nope_dim` a power of two up to `2^17` (`dim_le`; `512` in the code base's NoPE model);
- the kernel's `int32` product `pid_loc * nope_stride` does not wrap (`out_off`: `(n_loc - 1) *
  nope_stride < 2^31`). This is a limit of the kernel, not of the callers' sizes: at `nope_stride
  = 512` it holds for every `n_loc <= 2^22` (`setup_max`);
- the empty read (`n_loc = 0`, an empty grid: `setup_empty`).

Not covered:
- a pool of another dtype: a `float16` model (its pool `float16`, and `dst_dtype` `float16` or
  `bfloat16`: a converting store); a `float8_e4m3fn` pool (`MLATokenToKVPool.get_key_buffer`
  views a `uint8` store as `float8_e4m3fn`, then the store converts to `dst_dtype`); the q8 sparse
  prefill backend refuses an fp8 pool for a NoPE model (`srt/layers/attention/dsa_backend.py:
  444-449`), and the packed fp8 DSA pool is read by another path (`page_interleave_pool.py:
  1029-1045`, `forward_mha.py:651-690`);
- `python/sglang/kernels/ops/attention/dsa/dequant_k_cache.py:590-599`, which reaches the
  no-RoPE launch only when `head_dim == nope_dim` is not a power of two (the power-of-two case takes
  `_gather_cast_kv_bf16_paged_vec_kernel`): Triton does not compile `tl.arange(0, nope_dim)`
  there, so no launch;
- the ROCm paths (`forward_mha_rocm.py`), which are not CUDA.

The spec's instances, each proved covered (`inst_<name>_ok`): `setup_t1` (one slot,
grid), `setup_t333`, `setup_prefix_16k` and `setup_prefix_128k` (prefixes of 16K and 128K tokens,
`int32` slots, `nope_dim = 512`), `setup_i64` (`int64` slots), `setup_wide_rows` (a pool row of 576
with `nope_dim = 256` and an output row stride of 1024), `setup_d128` (`nope_dim = 128`, more slots
than pool rows), `setup_empty` (no slot) and `setup_max` (`2^22` `int64` slots, `notest`).

## Checked on the H200

The GPU test, `tva-spec test spec.tvs`, launches the kernel directly on each instance but
`setup_max` (8 GB of tensors) and checks `gather` (bit for bit) and the frame (sentinel guards
around every tensor, the gaps between strided output rows unchanged). Wrong kernels fail it: a
slot read one off, the pool row stride replaced by `nope_dim`, the output row stride replaced by
`nope_dim` (caught by `setup_wide_rows`, in `gather` and in the frame), the last column left
unwritten, and the values rounded through `float16`.
