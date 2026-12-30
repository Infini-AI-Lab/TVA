# Setup of `wo_a_partial_bf16`

From SGLang v0.5.23 (commit `297e54fd10`), `python/sglang/kernels/ops/gemm/dsv4_wo_a.py:50`, the
kernel `_wo_a_partial`, the first kernel of DeepSeek-V4's small-batch WO-A GEMM at the TP4 shape,
launched by `wo_a_bf16_small_batch` (`dsv4_wo_a.py:78`) and `wo_a_bf16_small_batch_mxfp8`
(`dsv4_wo_a.py:125`).

## The source

`source/dsv4_wo_a.py` holds:
- `_wo_a_partial` (lines 49–67, the upstream line numbers), the `@triton.jit` kernel, verbatim: a
  program takes one tile of 64 output columns (`program_id(0)`, 16 tiles), one of the 2 groups
  (`program_id(1)`) and one of 8 parts of 512 consecutive `k` (`program_id(2)`); it loads a 16-row
  tile of `x` (rows `m >= M` masked, loaded as `0`) and a `128 x 64` tile of the group's weight rows
  four times, adds each `bfloat16` `tl.dot` into a `float32` accumulator from `tl.zeros`
  (`acc += tl.dot(x, w)`), and stores rows `m < M` of the accumulator at
  `partial[split, m, group, n]`;
- `wo_a_partial`, the host, adapted from `wo_a_bf16_small_batch` (lines 70–84);
- `reference` (the partial sums in `float64`) and the test under `if __name__ == "__main__":`.

Changes from the code base (each listed with its upstream `file:line` in the file's docstring):
lines 1–7: the import of `ue8m0_scale` removed (nothing here uses it), and a docstring added; the
other kernels of the file (`_wo_a_bf16_gemv_kernel`, `_wo_a_reduce`, `_wo_a_reduce_quant`) and
their hosts (`wo_a_bf16_gemv`, `_quantize_partial`) removed; the host `wo_a_partial` is
`wo_a_bf16_small_batch` without the allocation of the `bfloat16` result and the `_wo_a_reduce`
launch: the same checks, the same allocation of `partial`, the same launch, and it returns
`partial`. `wo_a_bf16_small_batch_mxfp8` makes the same checks and the same launch (then the MXFP8
reduction). The kernel is unchanged.

## The config

The kernel has no `@triton.autotune` or `@triton.heuristics`. Both hosts launch
`_wo_a_partial[(16, 2, 8)](x, weight, partial, m, x.stride(0), num_warps=4, num_stages=3)`:
`M = m` (the tokens) and `SX = x.stride(0)` are `tl.constexpr`s (Triton compiles one program per
pair of values); the grid is `(16, 2, 8)` for every launch; `enable_fp_fusion` is Triton's default.

## The launches

`_apply_wo_a_bf16_matmul` (`python/sglang/srt/models/deepseek_v4.py:502-565`) calls the two hosts
for DeepSeek-V4.1's fast path (`fast_path`, CUDA) with `2 <= o.shape[0] <= 8` rows (target-verify
batches; decode of one token goes to the GEMV kernel), only at the exact TP4 shape it checks:
- `x = o`: the attention output viewed as `[T, 2, 4096]` (`deepseek_v4.py:2962`), `bfloat16`,
  `stride(2) = 1`, `stride(1) = 4096`, `stride(0) >= 8192`. `o` is `o[:, tp_slice, :]` of the
  attention backend's `[T, heads, 512]` output (`deepseek_v4.py:2904`), so `stride(0)` is `8192`
  for a contiguous `o` and `heads * 512` for a slice of the heads (`32768` at 64 heads, `65536` at
  128);
- `weight = wo_a`: the WO-A weight viewed as `[2, 1024, 4096]`, `bfloat16`, contiguous;
- `partial`: `[8, m, 2, 1024]` `float32`, freshly allocated (`torch.empty`), contiguous;
- `2 <= m <= 8` (asserted by both hosts).

The claim covers every such launch, with `M` and `SX` as variables: `1 <= M <= 16` (the kernel's
tile holds 16 rows; the hosts pass 2 to 8) and any `SX` with `(M - 1) * SX + 8192 <= 2^31` (the
`int32` offsets of the rows the kernel reads do not wrap; at `M = 8`, every `SX` below `2^28`,
which holds every head count). The claim does not ask `SX >= 8192`: a smaller stride (rows of `x`
that overlap) is covered too.

## The GPU test

The spec lists 10 instances: `M = 2, …, 8` with a contiguous `o` (`SX = 8192`; `setup_m2` …
`setup_m8`), and slices of a 64-head and a 128-head output (`setup_m4_heads64`, `SX = 32768`;
`setup_m8_heads128` and `setup_m2_heads128`, `SX = 65536`), each with `inst_<name>_ok` in
`Claim.lean`. `tva-spec test spec.tvs` launches the kernel on all of them and checks `out` on every
element of `partial` and the frame (every byte outside `partial` unchanged, sentinel-guarded). All
ten pass on the H200; the tightest element uses 0.00175 of its tolerance (random normal inputs,
where the tolerance's bound on the lifted magnitudes is far from tight). A kernel that runs three
trips instead of four, rounds each trip's `tl.dot` to `bfloat16`, or masks one row too many fails
the test.
