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

The claim covers the launches the file makes through `softmax(x)` whose shapes satisfy the spec's
`require` clauses:
- `x` a contiguous `float32` matrix `n_rows × n_cols`, `y` fresh and contiguous; `n_cols` a
  positive multiple of `128` at most `2^17` (`cols_dim`), `n_cols ≤ BLOCK_SIZE ≤ 2^14` (`cols_le`,
  `block_le`);
- the benchmark: `4096 × N` for `N = 256, 384, …, 12672` (`128·i`, `i = 2 … 99`, `torch.randn`),
  `BLOCK_SIZE = next_power_of_2(N)` from `256` to `16384`; the spec lists these 98 launches as the
  instances `setup_bench_4096xN` (`BLOCK_SIZE`, `num_stages = 4` and `num_programs` as the host computes
  them on the H200: `1056` for `BLOCK_SIZE ≤ 2048`, `528` for `4096`, `264` for `8192`, `132` for
  `16384`), each as `inst_setup_bench_4096xN_ok`;
- the test, `1823 × 781` (`torch.randn`, seed 0), `BLOCK_SIZE = 1024`, is not covered: `781` is not a
  multiple of `128` (`cols_dim`), and it is not listed as an instance;
- `num_programs` as the host computes it; the claim covers every value from `1` to `n_rows`
  (`grid_pos`, `rows_grid`);
- input values: any `float32` values (the file uses `torch.randn`); the guarantee `rows` is claimed
  for each row whose values are finite or `-inf` with at least one finite (`row_ok`).

## The GPU test

`tva-spec test spec.tvs` launches the kernel on the 98 instances (none is `notest`) with inputs of
normal values and a few `-inf`, checks `rows` on the results and the frame (every byte outside `y`
unchanged, sentinel-guarded).
