# Setup of `pad_expert_counts_i32`

From SGLang (commit `297e54fd10`), `python/sglang/kernels/ops/moe/triton_pad_expert_counts.py:7`
`_pad_expert_counts_kernel`, launched by `pad_expert_counts` (`triton_pad_expert_counts.py:27`),
which SGLang's DeepGEMM MoE runner calls when it lays the routed tokens out contiguously
(`pre_permute_standard_to_deep_gemm`, `python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:1093`).

## The source

`source/triton_pad_expert_counts.py` holds:
- `_pad_expert_counts_kernel`, the kernel, with its decorator `@triton.jit`
  (`triton_pad_expert_counts.py:6-24`), verbatim: one program over `NE_POW2` lanes loads the
  `num_experts` counts (`0` on the other lanes), rounds each up to a multiple of `BLOCK_E`, sums
  them, and adds the slack `all_tokens - sum` to the last expert's entry before storing the
  `num_experts` entries;
- `pad_expert_counts`, the host (`triton_pad_expert_counts.py:27-41`), verbatim.

Changes from the code base: a module docstring is added (it lists the change). The file holds
nothing else.

## The config

No autotuning and no heuristics. The host's launch: grid `(1,)`, `BLOCK_E = block_e`,
`NE_POW2 = next_power_of_2(num_experts)`, `num_warps = 4` (the host passes it), `num_stages = 3`
(Triton's default); `num_experts = counts.numel()` and `all_tokens` are runtime `int32` arguments
(both below `2^31` on every launch the runner makes, see below). The output is a fresh `int32`
tensor of `num_experts` elements.

Triton compiles an integer argument equal to `1` as the constant `1`. `num_experts` is used in
`i < num_experts` (compared with the `int32` lanes) and in `num_experts - 1` (then compared with the
lanes); with the constant, `1 - 1` is the constant `0` and both comparisons give the same lanes as
the `int32` arithmetic of the model. `all_tokens` is used only in `all_tokens - tl.sum(padded)`,
`int32` arithmetic with an `int32` scalar, which gives the same value with the constant. So the
claim's `int32` model covers the launches with one local expert (`num_experts = 1`) and the
(hypothetical) `all_tokens = 1`.

## The launches

`pad_expert_counts` has one caller, the DeepGEMM runner's contiguous ("compact") layout on CUDA
(`deep_gemm.py:1078-1093`; other platforms compute the same entries with torch operations and do
not launch the kernel):
- `counts` is `tokens_per_expert` from `fused_moe_dispatch_index(topk_ids, num_local_experts, 1)`
  (`python/sglang/kernels/ops/moe/ep_moe_kernels.py:1638-1671`): an `int32` tensor of
  `num_local_experts` elements, element `e` the number of entries of `topk_ids` routed to local
  expert `e`; entries routed to other ranks' experts or masked (`-1`) are not counted, so the counts
  are nonnegative and add up to at most `num_assignments = topk_ids.numel()` (tokens times `top_k`);
- `block_e` is `get_contiguous_layout_alignment(num_assignments, num_experts)`
  (`python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py:173-194`): DeepGEMM's M alignment for
  the contiguous layout (`128` on the H200), or DeepGEMM's smaller per-call alignment when it has one
  (a positive value at most the alignment);
- `all_tokens` is `_get_compact_all_tokens(num_assignments, num_experts, block_e)`
  (`deep_gemm.py:255-262`), `block_e * (m + (num_assignments - m) // block_e)` with
  `m = min(num_assignments, num_experts)`: the claim's `rows(num_assignments)`.

The claim covers these with shapes as variables (`Inst.ok`): any `num_experts ≥ 1` and any
power-of-two block `NE_POW2 ≥ num_experts` (the host's `next_power_of_2`; at most `2^20` by Triton's
rule), any `BLOCK_E ≥ 1`, any `all_tokens` in `[0, 2^31)`, and any nonnegative `int32` counts adding
up to at most `num_assignments`. Its one kernel limit is `room`,
`num_assignments + num_experts * BLOCK_E < 2^31`: the `int32` sums `counts[e] + BLOCK_E` and the
`int32` `tl.sum` of the padded counts do not wrap (the runner's sizes are far below it: `2^22`
tokens of `top_k = 8` and `256` experts of alignment `128` are `2^25 + 2^15`).

**The slack is not negative.** The last entry is its padded count plus
`all_tokens - padSum`. The claim proves (`no_negative`) that with `all_tokens ≥ rows(num_assignments)`,
in particular the runner's `all_tokens = rows(num_assignments)`, the padded counts add up to at most
`all_tokens`, so the last entry is at least its own padded count and no entry is negative: with `k`
nonempty experts, `k ≤ min(num_assignments, num_experts)`, and the padded counts in blocks `S`
satisfy `BLOCK_E · (S - k) ≤ num_assignments - k`, so `S ≤ m + (num_assignments - m) // BLOCK_E`.

The spec's instances (`inst_<name>_ok` in `Claim.lean`; `N` is `num_assignments`, the counts are
`N` pairs dealt at random over the local experts and one bin of pairs routed elsewhere):

| instance | `num_experts` | `all_tokens` | `BLOCK_E` | `NE_POW2` | `N` |
|---|---|---|---|---|---|
| `setup_dsv3_ep8_bs1` (DeepSeek-V3 at EP 8, 1 token) | 32 | 1024 | 128 | 32 | 8 |
| `setup_dsv3_ep8_bs64` | 32 | 4480 | 128 | 32 | 512 |
| `setup_dsv3_ep8_bs4096` | 32 | 36736 | 128 | 32 | 32768 |
| `setup_dsv3_ep1_bs256` (256 local experts) | 256 | 34560 | 128 | 256 | 2048 |
| `setup_qwen3_ep4_bs100` (Qwen3-235B-A22B at EP 4) | 32 | 4864 | 128 | 32 | 800 |
| `setup_mixtral_e8_bs7` (Mixtral, top-2) | 8 | 1024 | 128 | 8 | 14 |
| `setup_e6_bs33` (six experts) | 6 | 768 | 128 | 8 | 66 |
| `setup_align64_e72` (alignment 64) | 72 | 41344 | 64 | 128 | 36864 |
| `setup_one_expert` | 1 | 1024 | 128 | 1 | 1000 |
| `setup_empty` (no pairs) | 32 | 0 | 128 | 32 | 0 |
| `setup_test_1` | 1 | 32 | 16 | 1 | 0 |
| `setup_test_2` | 4 | 48 | 8 | 4 | 18 |
| `setup_test_3` | 7 | 160 | 16 | 8 | 88 |

Every `all_tokens` of the first ten is the runner's `rows(N)`. The last three have the shapes,
`BLOCK_E` and `all_tokens` of SGLang's unit test (`test/registered/kernels/ops/moe/test_pad_expert_counts.py`),
whose `all_tokens` are not the runner's (for `setup_test_3`, `160 < rows(88) = 192`; the exact
entries are still covered there, and `no_negative` says nothing).

Not covered: the unit test's `int64` counts (the same test cases with `counts` in `int64`): the
runner's counts are `int32`, and an `int64` tensor is another signature of the kernel (its
`.to(tl.int32)` a conversion), which this claim does not state.

## Checked on the GPU

The GPU test `tva-spec test spec.tvs` launches `_pad_expert_counts_kernel` directly on the 13
instances above, with the output in a sentinel-filled storage, and passes on all 13. It checks
`padded`, `last`, `total` and `no_negative` on every output element, and that the counts and every
guard are unchanged. The single-expert instances leave `padded` without an element (there is no
expert but the last), and `setup_test_3` leaves `no_negative`'s premise false, as the table says.
