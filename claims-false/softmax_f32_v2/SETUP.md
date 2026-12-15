# Setup of `softmax_f32`

Triton 3.8.0 tutorial 02, "Fused Softmax" (`python/tutorials/02-fused-softmax.py`), kernel
`softmax_kernel` and its host `softmax`.

## The source

`source/02-fused-softmax.py` is the tutorial file, unchanged: the `@triton.jit` kernel
`softmax_kernel` (lines 84–109), the device properties (lines 115–121), the host `softmax` (lines
124–175), `naive_softmax`, the tutorial's test (lines 186–190) and its benchmark (`benchmark`,
lines 203–226, run at line 229). The kernel has no `@triton.autotune` and no `@triton.heuristics`.

## The config

Launched directly, through a precompiled kernel: `softmax` sets `BLOCK_SIZE =
triton.next_power_of_2(n_cols)`, `num_warps = 8`, `num_stages = 4 if SIZE_SMEM > 200000 else 2`
(`4` on the H200), allocates `y = torch.empty_like(x)`, compiles with
`softmax_kernel.warmup(y, x, x.stride(0), y.stride(0), n_rows, n_cols, BLOCK_SIZE=…,
num_stages=…, num_warps=8, grid=(1,))`, and launches that `CompiledKernel` with the same arguments
on the grid `(num_programs, 1, 1)`, `num_programs = min(NUM_SM · occupancy, n_rows)` (occupancy
from the compiled kernel's registers and shared memory). No other launch option.

## The launches

The claim must cover every launch the file makes, through `softmax(x)`:
- `x` a contiguous `float32` matrix `n_rows × n_cols`, `y` fresh and contiguous;
- the test: `1823 × 781` (`torch.randn`, seed 0), `BLOCK_SIZE = 1024`;
- the benchmark: `4096 × N` for `N = 256, 384, …, 12672` (`128·i`, `i = 2 … 99`, `torch.randn`),
  `BLOCK_SIZE = next_power_of_2(N)` from `256` to `16384`;
- `num_programs` as the host computes it; on the H200 (132 SMs) it is `1056` for
  `BLOCK_SIZE ≤ 2048`, `528` for `4096`, `264` for `8192`, `132` for `16384` (the claim covers every
  value from `1` to `n_rows`);
- input values: any `float32` values (the file uses `torch.randn`).

## Checked on the GPU

`tva-spec test spec.tvs` launches the kernel directly on each of the spec's 98 instances (none is
`notest`): the benchmark's `4096 x N` shapes (the file's test shape `1823 x 781` is not listed
as an instance; the claim covers it). It checks `Post`'s `ensure`
clauses on the results and the frame (sentinel guards around every tensor, bit for bit).
