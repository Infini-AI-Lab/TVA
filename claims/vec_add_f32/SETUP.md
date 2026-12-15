# Setup of `vec_add_f32`

Triton 3.8.0 tutorial 01, "Vector Addition" (`python/tutorials/01-vector-add.py`), kernel
`add_kernel` and its host `add`.

## The source

`source/01-vector-add.py` is the tutorial file, unchanged: the `@triton.jit` kernel `add_kernel`
(lines 29–54), the host `add` (lines 62–78), the tutorial's test (lines 84–93) and its benchmark
(`benchmark`, lines 107–129, run at line 135). The kernel has no `@triton.autotune` and no
`@triton.heuristics`.

## The config

Launched directly: `add` launches `add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)` on
the grid `(cdiv(n_elements, 1024),)`, with no launch option (Triton's defaults: `num_warps = 4`,
`num_stages = 3`, `enable_fp_fusion = True`, `debug = False`).

## The launches

The claim covers every launch the file makes, through `add(x, y)`, and every `n < 2^31` with any
power-of-two `BLOCK_SIZE` up to `2^20` (`n_int32`, `blocks`):
- `x`, `y` contiguous `float32` vectors of one size `n`, `output = torch.empty_like(x)` (fresh), and
  `n_elements = n`, `BLOCK_SIZE = 1024`;
- the test: `n = 98432` (`torch.rand`, seed 0), the spec's instance `test` (`inst_test_ok`);
- the benchmark: `n = 2^12, 2^13, …, 2^27` (`torch.rand(size, dtype=torch.float32)`), not listed as
  instances;
- input values: any `float32` values (the file uses `torch.rand`).

## The GPU test

`tva-spec test spec.tvs` launches the kernel on the instance `test` and checks `sum` on the result
and the frame (every byte outside `output` unchanged, sentinel-guarded).
