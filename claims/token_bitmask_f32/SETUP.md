# Setup of `token_bitmask_f32`

From SGLang v0.5.23 (commit `297e54fd10`),
`python/sglang/kernels/ops/grammar/bitmask_ops.py:14` `apply_token_bitmask_inplace_kernel`
(adapted by SGLang from xgrammar v0.1.17).

## The source

`source/bitmask_ops.py` holds:
- `apply_token_bitmask_inplace_kernel`, the `@triton.jit` kernel, copied verbatim
  (`bitmask_ops.py:13-81`): a persistent loop over the work items (a row and a block of `4096`
  tokens) that sets to `-inf` the logits whose bit in the packed `int32` bitmask is `0`;
- `apply_token_bitmask_inplace_triton`, the host (`bitmask_ops.py:84-141`), copied verbatim;
- `get_device_core_count`, the host's helper (`python/sglang/srt/utils/common.py:1161-1167`), with
  its MUSA and XPU branches dropped (it replaces the file's import of it): the CUDA device's
  multiprocessor count, else `0`.

## The config

The kernel has no `@triton.autotune` or `@triton.heuristics`. The host's configuration:
`BLOCK_SIZE = 4096`; on a CUDA device `NUM_SMS = get_device_core_count()` (`132` on the H200) and
`grid = (NUM_SMS,)`; on a device that reports no multiprocessors `grid = (num_rows * cdiv(vocab_size,
4096),)` and `NUM_SMS = next_power_of_2(grid[0])`; `num_warps = 4096 // 32 // (16 //
logits.element_size())` (`32` for `float32`), `num_stages = 3`. The kernel's arguments:
`num_rows` (`len(indices)`, or the logits' rows), `vocab_size = min(width, 32 * bitmask width)`,
`logits_strides = width` (the logits are contiguous), `bitmask_strides` the bitmask's width. A 1-D
logits or bitmask is one row. No flags.

## The launches

SGLang calls the host from the xgrammar backend's `apply_vocab_mask`
(`srt/constrained/xgrammar_backend.py:130-135, 301-306`; CUDA, not ROCm), through
`SamplingBatchInfo.apply_logits_bias` (`srt/sampling/sampling_batch_info.py:443-449`) on the
sampler's logits, and in speculative decoding on the draft and verify logits
(`srt/speculative/spec_utils.py:760-789`). The claim covers these launches, with shapes as
variables:
- `logits`: `[bs, vocab_size]`, `float32`, contiguous: the logits processor slices the lm head's
  output to the model's vocabulary and converts it to a fresh `float32` tensor
  (`srt/layers/logits_processor.py:1346-1369`);
- `bitmask`: `[bs, cdiv(vocab_size, 32)]`, `int32` (xgrammar's `get_bitmask_shape` and
  `bitmask_dtype`), filled by the grammars (`-1`, every token allowed, for rows without a grammar,
  `xgrammar_backend.py:66-75`) and moved to the device; any words;
- no `indices`;
- vocabularies of real models: 32000 (Llama 2, Mistral), 128256 (Llama 3), 129280 (DeepSeek-V3),
  151936 (Qwen 2 and 3), 152064 (Qwen 2.5), 202048 (Llama 4), 262144 (Gemma 3);
- batches from 1 to the maximum number of running requests, times the candidate tokens per request
  in speculative decoding (up to 8192 rows).

The host's interface also accepts (and the claim covers): a logits row wider than
`32 * bitmask width` (a padded lm head; only `vocab_size` tokens are processed), a 1-D logits and
bitmask, `indices` (a list or tensor of distinct rows, made `int32` by the host), and its branch
for a device without multiprocessors.

## The GPU test

The spec lists 13 instances (`inst_<name>_ok` in `Claim.lean`): the vocabularies above at batches 1 to
8192 (`setup_bs1_v32000`, `setup_bs64_v128256`, `setup_bs256_v129280`, `setup_bs1024_v151936`,
`setup_bs37_v152064`, `setup_bs16_v202048`, `setup_bs8_v262144`, `setup_spec_bs8192_v129280`,
`setup_bs8192_v262144`), a padded row (`setup_padded_v32000`), the no-multiprocessor branch
(`setup_nosm_bs5_v16384`, `setup_nosm_empty`) and `indices` (`setup_indices_v32000`).
`tva-spec test spec.tvs` launches the kernel on them and checks `masked` on the results and the frame
(every byte outside the cleared logits unchanged, sentinel-guarded). At the port six instances pass
(`setup_bs1_v32000`, `setup_padded_v32000`, `setup_nosm_bs5_v16384`, `setup_nosm_empty`,
`setup_indices_v32000`, `setup_bs8_v262144`); the larger ones were not run (the test's numpy
evaluator needs hours and gigabytes for them).
