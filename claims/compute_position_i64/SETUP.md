# Setup of `compute_position_i64`

From SGLang v0.5.23 (commit `297e54fd10`), `python/sglang/kernels/ops/attention/position.py:33`,
the kernel `compute_position_kernel`, launched by `compute_position_triton` in the same file.

## The source

`source/position.py` is the whole upstream file with a module docstring added:
- `compute_position_triton`, the host function, verbatim: it allocates `positions`
  (`extend_seq_lens_sum` `int64` elements) and `extend_start_loc` (`bs` `int32` elements) with
  `torch.empty`, sets `has_prefix = extend_prefix_lens.shape[0] == bs`, and launches the kernel on
  the grid `(bs,)`;
- `compute_position_kernel`, the `@triton.jit` kernel, verbatim.

## The config

The kernel has no `@triton.autotune` or `@triton.heuristics`. Its one `tl.constexpr` parameter is
`has_prefix`, set by the host; `BLOCK_SIZE = 512` is set in the kernel's body. The launch passes no
options, so they are Triton 3.8.0's defaults: `num_warps=4, num_stages=3`.

## The launches

The host is called through `compute_position` (`srt/model_executor/forward_batch_info.py:2378`,
when the attention backend supports Triton), with `extend_seq_lens_sum` the sum of the lengths:
- `ForwardBatch.init_new` (`forward_batch_info.py:1249`) for every extend batch: prefill, mixed
  chunked prefill and speculative draft extends. The lengths and prefixes are `int32`, built from
  the batch's lists (`:1234-1239`) or handed in as device tensors by the speculative workers
  (`srt/speculative/eagle_worker_common.py:170-185`, `int32` from
  `kernels/ops/speculative/eagle.py:298-326` or built there); prefixes are given per request
  (`has_prefix`). The batch has `bs` from 1 to the running batch size, each length from 1 to the
  chunked-prefill budget (draft extends: the number of draft tokens), each prefix the request's
  cached length;
- two-batch overlap's split child batch (`srt/batch_overlap/two_batch_overlap.py:658`), with the
  device fields rebuilt in their own `int32` dtype (`:176-193`);
- DFlash and DSpark prefills (`srt/speculative/dflash_worker_v2.py:2401`,
  `srt/speculative/dspark_components/dspark_kv_inject.py:80`), `int32` lengths and prefixes;
- the code base's test (`test/registered/kernels/ops/speculative/test_next_verify_prep.py:112-134`):
  `bs` in `{1, 3, 129}`, every length the width in `{1, 4, 7}`, every prefix the value in
  `{0, 1, 131000}`, `int32`.

The claim covers these with shapes as variables (`Inst.ok`, over every `bs` with or without
prefixes); the spec's instances (`inst_<name>_ok`) are the test's three batch sizes
(`setup_test_bs1`, `setup_test_bs3`, `setup_test_bs129`), a 64-request prefill in an 8192-token
budget (`setup_prefill_bs64`), one `2^20`-token request (`setup_prefill_long`), 4096 requests in
65536 tokens (`setup_prefill_bs4096`), 256 draft extends of 8 tokens (`setup_draft_extend_bs256`),
the host without prefixes (`setup_no_prefix_bs16`; `extend_prefix_lens` of another length, which no
caller passes but the host accepts), and an empty batch (`setup_empty`, `bs = 0`, no program).

## Checked on the H200

The GPU test, `tva-spec test spec.tvs` (Triton 3.8.0), launches the kernel directly on each of
the nine instances (none `notest`) and passes on all nine. It checks the `positions` and `starts`
clauses on every written position and start, and that every other byte (the sentinel around every
tensor) is unchanged.
