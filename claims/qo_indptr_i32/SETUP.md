# Setup of `qo_indptr_i32`

From SGLang v0.5.23 (commit `297e54fd10`),
`python/sglang/kernels/ops/speculative/ragged_verify_kernels.py:167`, the kernel `_qo_indptr_kernel`,
launched by `build_qo_indptr_triton` in the same file, which `BuildQoIndptr.execute` (`:143-147`)
selects for a CUDA tensor.

## The source

`source/ragged_verify_kernels.py` holds:
- `_qo_indptr_kernel`, the `@triton.jit` kernel, verbatim (`ragged_verify_kernels.py:167-182`): one
  program loads the verify lengths into a block of `BLOCK` lanes, takes their inclusive running sum
  with `tl.cumsum` in `int32`, and stores `0` at `qo_indptr[0]`, the inclusive sums at
  `qo_indptr[1:bs + 1]` and the exclusive sums (inclusive minus the lane's length) at
  `extend_start_loc[0:bs]`;
- `build_qo_indptr_triton`, the host function, verbatim (`:185-199`): it allocates `qo_indptr`
  (`bs + 1` `int32` elements) and `extend_start_loc` (`bs` `int32` elements) with `torch.empty`,
  sets `BLOCK = triton.next_power_of_2(max(bs, 1))`, and launches the kernel on the grid `(1,)`;
- `build_qo_indptr`, the torch path of the same computation, verbatim (`:158-164`), used as the
  test's reference;
- the test under `if __name__ == "__main__":` (new).

Changes from SGLang, each listed with its source lines in the module docstring: `QoIndptrResult`
(`:138-140`) is a `typing.NamedTuple` with the same two fields instead of a `msgspec.Struct`, and
the `msgspec` import is dropped; the dispatch class `BuildQoIndptr` (`:143-155`) and the file's
other kernel with its host code (`PaddedToBucket`, `pad_verify_lens_to_bucket`,
`_padded_to_bucket_kernel`, `pad_verify_lens_to_bucket_triton`, `:9-135`) are not copied.

## The config

The kernel has no `@triton.autotune` or `@triton.heuristics`. Its one `tl.constexpr` is `BLOCK`, the
next power of two of `max(bs, 1)`, set by the host. `bs` is a runtime integer argument (an `int32`;
Triton compiles `bs = 1` as a constant, the same program). The launch passes no options, so they are
Triton 3.8.0's defaults: `num_warps=4, num_stages=3`. The claim covers every power of two `BLOCK`
with `bs ≤ BLOCK ≤ 2^20` (the host's choice and every larger block).

## The launches

The host is reached only through `RaggedVerifyLayout._assemble_device`
(`python/sglang/srt/speculative/ragged_verify.py:92-116`), which converts the lengths to `int32`
(`:106`) before the call, so every launch has `int32` lengths. It builds the layout of a ragged
speculative-verify batch (each request verifies its own number of draft tokens), from:
- `from_verify_lens` (`:146-164`, through `_assemble`, `:118-133`): lengths given as a host list,
  each at least `1`, at least one request (`__post_init__`, `:62-85`); called for the decode
  runner's fixed-size tiers (`_capture_ragged_verify_layout` in `srt/model_executor/runner/`,
  lengths from `build_capture_verify_lens`, `ragged_verify.py:198-216`: `num_slots` rows of
  `⌈num_tokens / num_slots⌉` or `⌊num_tokens / num_slots⌋` tokens) and by the DSpark planner
  (`srt/speculative/dspark_components/dspark_planner.py:466`, `:670`, `:706`);
- `from_verify_lens_device` (`:135-144`): lengths already on the device
  (`dspark_planner.py:457`);
- `padded_to_bucket` (`:167-194`): the lengths padded to a fixed-size tier's `padded_bs` slots by
  `_padded_to_bucket_kernel` (`int32`), clamped to the draft width when `cap` is given; called by
  the attention backends for target-verify batches (`srt/layers/attention/flashattention_backend.py:3175`,
  `trtllm_mha_backend.py:1202`, `trtllm_mla_backend.py:1560`, `deepseek_v4_backend.py:1454`,
  `hybrid_linear_attn_backend.py:895`), by `srt/speculative/dflash_info.py:156` and by the decode
  runner (`_stage_ragged_verify_layout` in `srt/model_executor/runner/`);
- the code base's test (`test/registered/spec/dspark/test_dspark_kernel_parity.py:399-411`): 129
  requests with lengths in `[1, 8)` (from `int32` and from `int64` lengths converted to `int32`),
  and the lengths `[3, 1, 5]`.

Every launch has `bs ≥ 1` requests (a batch's requests, or a tier's slots), `BLOCK` the host's power
of two, and lengths whose sums are token counts of one verify batch (at most the tier's token
count), far below `2^31`. The claim covers every `bs` (`0` included: the host accepts an
empty tensor, though no caller passes one) and every `int32` lengths: each sum is stated as the
`int32` with its low 32 bits, which is the exact sum whenever it fits `int32`, as on every launch
above. A batch of more than `2^20` requests would need a block Triton rejects (more than `2^20`
elements), so no launch has one.

The spec's instances (`inst_<name>_ok` in `Claim.lean`) are the test's two batches
(`setup_test_bs129`, `setup_test_bs3`), one request (`setup_one_request`, where `bs` is compiled as a
constant), a fixed-size tier of 64 slots (`setup_tier_bs64`), a tier of 160 slots in a block of
256 (`setup_padded_bs160`), batches of 1024 and 8192 requests (`setup_serving_bs1024`,
`setup_serving_bs8192`), 1000 requests with arbitrary `int32` lengths whose running sums wrap
(`setup_wrap_bs1000`; no caller passes such lengths), and an empty batch (`setup_empty`).

Not covered: the AMD backend's launches (`srt/layers/attention/deepseek_v4_backend_hip_radix.py:2017`),
whose target is not the H200; and the torch path `build_qo_indptr` (CPU tensors), which launches no
kernel.

## Checked on the GPU

The GPU test, `tva-spec test spec.tvs` (Triton 3.8.0), launches the kernel directly on each of the
nine instances (none `notest`) and passes on all nine: it checks `first`, `incl` and `excl` on every
element of both outputs, and that every other byte (the sentinel around every tensor, and the
input) is unchanged. Lengths are drawn in `[1, 9)`, and on `setup_wrap_bs1000` over the whole
`int32` range, where the running sums wrap. Changed specs fail it: the exclusive sum stated as the
inclusive one, `qo_indptr[0]` stated as `1`, the last inclusive sum off by one, and the inclusive
sums stated without the `int32` wrap (on `setup_wrap_bs1000`).
