# Setup of `ep_src2dst_i32`

From SGLang v0.5.23 (commit `297e54fd10`), `python/sglang/kernels/ops/moe/ep_moe_kernels.py:147`,
the kernel `compute_src2dst_triton_kernel`, launched by `cutlass_w4_run_moe_ep_preproess`
(`ep_moe_kernels.py:205`).

## The source

`source/ep_src2dst.py` holds:
- `compute_src2dst_triton_kernel`, the `@triton.jit` kernel, verbatim (`ep_moe_kernels.py:146-168`):
  every program finds the first non-negative sorted id (a binary search when `sorted_topk_ids[0]`
  is negative), then one program per 512 sorted positions stores each position's packed row (or
  `-1`) at its slot `reorder_ids[i]` of `src2dst`;
- `cutlass_w4_run_moe_ep_preproess`, the host, verbatim (`ep_moe_kernels.py:205-217`);
- `reference`, a test helper (the map from its definition, on the CPU);
- the test under `if __name__ == "__main__":`.

Changes from the code base: none to the kernel or the host. The source module's other kernels and
hosts, its logging, its `sglang` imports and its device checks are dropped (neither copied function
uses them); the module docstring lists this.

## The config

No autotuning and no heuristics in the source. The host's own choice: grid
`(triton.cdiv(numel, 512),)`, `num_toks = topk_ids.numel()` (a runtime `int32`), `BLOCK_SIZE = 512`
(a `tl.constexpr`); no launch options, so `num_warps=4`, `num_stages=3`, Triton's defaults. The host
launches nothing when `numel = 0`.

## The launches

The caller in the code base is `cutlass_w4a8_moe` (`srt/layers/moe/cutlass_w4a8_moe.py:166`, the
W4A8 MoE of `srt/layers/quantization/w4afp8.py:315` and of the compressed-tensors W4A8-FP8 scheme),
on its path without the CUDA op `cutlass_prepare_moe_input`. The claim covers the host's launches
with shapes as variables:
- `topk_ids`: `[num_tokens, topk]`, made contiguous `int32` by the caller
  (`cutlass_w4a8_moe.py:131-132`); an entry is a local expert id, or negative for a slot routed to
  no local expert (expert parallelism, padded tokens), which the kernel gives `-1`;
- `sorted_topk_ids`, `reorder_ids`: `torch.sort(topk_ids.view(-1), stable=True)`, `int32` ascending
  and the `int64` permutation of `[0, numel)`;
- `src2dst`: `[numel]`, `int32`, a fresh `torch.empty`;
- sizes: the host's test (1 to 4096 tokens, top-1 to top-8, 8 to 160 experts, from none to all of
  the slots negative); serving: decode (one token, top-8, DeepSeek-V3's routing), prefill chunks of
  16384 tokens, batches up to `2^22` tokens (`2^25` slots of top-8).

## Checked on the H200

The GPU test, `tva-spec test spec.tvs` (Triton 3.8.0), launches the kernel directly on each of the
six instances of the spec (`test_1x1`, `test_7x8`, `test_512x8`, `test_1000x8`, `test_300x4`,
`decode_1x8`; none `notest`; Lean: `inst_<name>_ok`): the host's small test cases and decode. It
checks the `packed` clause on every written element and that every other byte (the sentinel around
every tensor) is unchanged. The serving shapes above (a `16384×8` prefill, `2^22` tokens of top-8,
the `4096×6` test case) and the kernel's limit `n = 2^31 - 1` are not listed as instances: the GPU
test's evaluation of the `nneg()` count is quadratic in `n` and does not finish for `n ≥ 24576`.
They are covered by `Inst.ok`.
