# Setup of `memcpy_offset_bf16`

From SGLang v0.5.23 (commit `297e54fd10`), `python/sglang/kernels/ops/memory/memcpy_triton.py:12`,
the kernel `memcpy_triton_kernel`, launched by the host `memcpy_triton` (`memcpy_triton.py:41-49`),
which data-parallel attention calls through `memcpy` (`python/sglang/srt/layers/dp_attention.py:644-648`:
`memcpy_triton` on every device but the CPU).

## The source

`source/memcpy_triton.py` holds:
- `memcpy_triton_kernel`, the `@triton.jit` kernel, verbatim (`memcpy_triton.py:11-34`): it loads the
  one-element integer tensors `offset` and `sz`, multiplies each by `chunk_size` in `int64`, and
  program `p` copies the flat elements `p * 8192 ... p * 8192 + 8191` below `sz * chunk_size`, from
  `src + offset * chunk_size` to `dst` when `offset_src` is set, and from `src` to
  `dst + offset * chunk_size` otherwise;
- `prod` and the host `memcpy_triton`, verbatim (`memcpy_triton.py:37-49`);
- `memcpy_cpu`, the code base's PyTorch version of the same copy (its CPU path), copied from
  `dp_attention.py:617-641` as a reference;
- the test under `if __name__ == "__main__":`.

Changes from the code base: none to the kernel or the host. The module's imports are those the copied
code uses, plus `torch`; the reference and the test are added. The source's module docstring lists
the changes with their lines.

## The config

No autotuning and no heuristics in the source. The host's launch: grid
`(cdiv(min(src.numel(), dst.numel()), 8192),)`, `BLOCK_SIZE = 8192` (a `tl.constexpr`),
`offset_src` (a `tl.constexpr`, `True` or `False`), `chunk_size = prod(src.shape[1:])` as a runtime
integer (below `2^31`, so `int32`; a `chunk_size` of `1` is specialised by Triton to the constant `1`,
which the model's `int32` argument covers: its two uses multiply it with a tensor), and `offset`, `sz`
passed as tensors (pointers). The launch passes no option: Triton 3.8.0's defaults, `num_warps = 4`,
`num_stages = 3`.

## The launches

`memcpy` has two callers, both in `dp_attention.py`:
- the gather `_dp_gather_via_all_reduce` (`:686-688`, under `dp_gather_partial` and
  `dp_gather_replicate`): `memcpy(global_tokens, local_tokens, 0, local_start_pos, local_num_tokens,
  False)`, the rank's rows into its slot of the global buffer;
- the scatter `dp_scatter` (`:1103-1105`): `memcpy(local_tokens, global_tokens, 0, local_start_pos,
  local_num_tokens, True)`, the rank's slot back.

Both assert that the two buffers are contiguous and do not share storage, and call only for a
nonempty local buffer. `local_start_pos` and `local_num_tokens` come from `get_dp_local_info`
(`:579-593`) or `LogitsMetadata.compute_dp_attention_metadata`
(`srt/layers/logits_processor.py:424-435`): the start is a `cumsum` of the per-rank token counts
(`int64`) or, on rank 0, `zeros_like` of a count; the size is the rank's count. The counts are
`int64` (`srt/model_executor/forward_batch_info.py:945-947`) or, in the padded buffers the model runner keeps
for its fixed batch sizes, `int32` (`srt/model_executor/runner/base_runner.py:168-176`); so the offset is `int64` or
(rank 0 of the logits' metadata) `int32`, and the size `int64` or `int32`. The start plus the count
lies in the global buffer, and the count in the local buffer (which may be padded).

The `bfloat16` callers pass hidden states of the model's hidden size
(`srt/layers/layer_boundary/ops.py:255-331`, `srt/models/deepseek_common/moe_transport.py:187-310`,
`srt/models/muse_spark.py:758-768`, `srt/models/qwen4_exp.py:732-749`, the logits processor's
hidden states at `logits_processor.py:1239`) and the logits' rows (`logits_processor.py:1320-1333`,
a row of the vocabulary in the LM head's dtype).

The claim covers these launches with shapes as variables: `bfloat16` buffers `[src_rows,
chunk_size]` and `[dst_rows, chunk_size]` (a buffer of more dimensions flattened to its rows), any
row counts up to `2^22` and rows up to `2^18` elements (`rows_le`, `row_le`: token counts and a hidden
size or a vocabulary; with them every `int64` offset is below `2^40`), both values of `offset_src`,
an `int64` or `int32` offset and size (`odt`, `sdt`, all four combinations), a nonnegative size and,
for a nonempty copy, a nonnegative offset with the copied rows inside both buffers (`counts`,
`rows_fit`; an empty copy may hold any offset). The spec's instances, each proved covered
(`inst_<name>_ok`) and run by the GPU test:
- `setup_gather_h7168_dp8`, `setup_scatter_h7168_dp8`: 256 local rows of hidden size 7168 and a
  global buffer of 8 ranks (2048 rows), `int64` counts;
- `setup_gather_i32sz_h4096`, `setup_scatter_i32sz_h4096`: hidden size 4096, 128 local and 1024
  global rows, an `int64` offset and an `int32` size (the padded `int32` counts);
- `setup_scatter_logits_rank0`: the logits' scatter on rank 0, rows of 129280 logits, `int32`
  offset and size; `setup_gather_logits_rank0`: the matching gather of hidden states (7168);
- `setup_gather_odd`, `setup_scatter_odd`: 5 local and 37 global rows of hidden size 2880 (no size a
  multiple of the block);
- `setup_gather_one`: one token of one rank.

The launches not listed as instances are the other shapes of the same callers, covered by the same
conditions. Not covered: the callers that pass integer buffers (`int32`/`int64` token ids and
indices: `srt/layers/engram.py:1226`, `srt/models/deepseek_v4.py:3531`,
`srt/lora/backend/triton_backend.py:103`, ...) and `float32` logits (`use_fp32_lm_head`): other
signatures of the kernel (another element dtype), which this claim does not state.

## Checked on the H200

The GPU test, `tva-spec test spec.tvs`, launches the kernel directly on each of the 9 instances (none
is `notest`) and checks `from_offset`, `to_offset` and the frame (sentinel guards around every
tensor, and every `dst` element outside the copied rows unchanged, bit for bit). Its data: the size
is the smaller buffer's rows less a fifth of them (so that some rows of `dst` stay unwritten), the
offset a random row at which the copy fits.
