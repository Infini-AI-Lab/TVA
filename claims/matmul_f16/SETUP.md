# Setup of `matmul_f16`

From Triton 3.8.0, `python/tutorials/03-matrix-multiplication.py`: the kernel `matmul_kernel` and its
host `matmul`, on the tutorial's `float16` run.

## The source

`source/03-matrix-multiplication.py` is the tutorial's file with two changes, and nothing else (line numbers here and in the
folder are those of `source/`):

1. The `@triton.autotune(configs=get_autotune_config(), key=['M', 'N', 'K'])` decorator of
   `matmul_kernel` is removed: `matmul_kernel` (line 228 here) is a plain `@triton.jit` function,
   launched directly.
2. The launch in `matmul` (lines 339-349) passes the config's meta-parameters and launch options
   (below), before `ACTIVATION=activation`.

The functions that build the config lists (`get_cuda_autotune_config`, `get_hip_autotune_config`,
`get_autotune_config`) stay in the file; nothing calls them. The `@triton.jit` helper `leaky_relu`
stays too; no launch uses it (`ACTIVATION` is always `""`). The file runs its test (lines 359-388)
and benchmark (lines 400-440) at module level.

## The config

The first config of `get_cuda_autotune_config()` (lines 166-167), with no `pre_hook`:
- `BLOCK_SIZE_M = 128`, `BLOCK_SIZE_N = 256`, `BLOCK_SIZE_K = 64`, `GROUP_SIZE_M = 8`;
- `num_stages = 3`, `num_warps = 8`;
- grid `(cdiv(M, 128) · cdiv(N, 256),)`; `ACTIVATION = ""` (`matmul`'s default; the file never passes
  another).

## The launches

The claim covers every launch of `matmul_kernel` that the file's `float16` code makes through
`matmul(a, b)`:
- `a` `float16` `[M, K]`, contiguous (`matmul` asserts it); `b` `float16` `[K, N]`, contiguous; `c` the
  fresh contiguous `float16` `[M, N]` that `matmul` allocates;
- the test (lines 359-370): `M = N = K = 512`, `a`, `b` drawn as `torch.rand(...) - 0.5`;
- the benchmark's `fp16` line (lines 402-440, `fp8_inputs = False`, provider `triton`):
  `M = N = K = 128·i` for `i = 2, …, 32` (`256, 384, …, 4096`), `a`, `b` drawn as `torch.randn`.

The file's `float8e5` test (lines 372-388) and the benchmark's `fp8` line launch the same kernel
with `float8e5` operands: that is a different instantiation of the kernel (other pointer dtypes and
another `tl.dot`), and those launches are not part of this setup.

## Checked on the GPU

The GPU test `tva-spec test spec.tvs` launches `matmul_kernel` directly on the spec's instances: the test
(`setup_test_512`), the benchmark sizes `setup_bench_256 ... setup_bench_1152` and `padded` (padded rows
of `a`, column-major `b` and `c`, a launch the file's `matmul` does not make). It checks `out` on every
element and that no byte outside `c` is written. The benchmark sizes from `1280` on are `notest`: the
test's numpy evaluation of the spec grows as `M·N·K` (`1024³` took 410 s on 2026-12-15) and they are
covered in Lean only (`inst_setup_bench_1280_ok`, ..., `inst_setup_bench_4096_ok`). At the port it passed
on `padded` (tightest bound 0.713 of the tolerance) and `setup_bench_256` (0.705); `setup_bench_512` and
`setup_bench_1024` passed on 2026-12-15.
