# Setup of `streamk_matmul_f16`

A classic kernel, Stream-K GEMM (Osama et al., "Stream-K: Work-centric Parallel Decomposition for
Dense Matrix-Matrix Multiplication on the GPU", 2023), written in Triton 3.8.0 for TVA:
`source/streamk_matmul.py`, kernel `streamk_matmul_kernel`, host `streamk_matmul`.

## The source

`source/streamk_matmul.py` holds the `@triton.jit` kernel `streamk_matmul_kernel` (lines 26–64), the
block sizes (line 67), the host wrapper `streamk_matmul` (lines 70–93) and the test under
`if __name__ == "__main__":` (lines 96–114). It has no upstream file to differ from.

`C = A @ B` with `float16` `A`, `B` and a `float32` `C`. The work is `num_tiles · iters_per_tile`
iterations of the K loop, split into equal contiguous ranges, one per program. For each tile its
range touches, a program computes the partial product over the K iterations it owns; it stores the
tile if it owns all of the tile's iterations, and otherwise adds the partial product into `C` with
`tl.atomic_add`; the wrapper allocates `C` with `torch.zeros`.

## The config

No autotuning and no heuristics. The wrapper launches with `BLOCK_M = BLOCK_N = 128`,
`BLOCK_K = 64`, `num_warps=8`, `num_stages=3`, grid `(num_programs,)`, where `num_programs` is the
device's SM count unless the caller passes one, `total_iters = cdiv(M, 128)·cdiv(N, 128)·cdiv(K, 64)`
and `iters_per_program = cdiv(total_iters, num_programs)`.

## The launches

The claim covers the wrapper's launches as the test makes them, with shapes as variables, under the
spec's `require` and `assume` clauses:
- `float16` `A` (`M × K`) and `B` (`K × N`), contiguous (`torch.randn`), a fresh zero-initialised
  `float32` `C` (`assume c_zero`; its rows may be padded, `stride_cm ≥ N·stride_cn`, `c_rows`), and
  positive `M`, `N`, `K` with `N` and `K` multiples of `128` (`N_mul`, `K_mul`) and `K ≤ 2^13`
  (`K_le`);
- the test's shapes and program counts: `512³`, `3072 × 4096 × 1024` and `8192 × 8192 × 4096` with the
  SM count (132 on the H200) are covered; the spec lists them as the instances
  `setup_512_512_512_p132`, `setup_3072_4096_1024_p132` and `setup_8192_8192_4096_p132`. The test's
  `1000³`, `257 × 129 × 4097` with 7 programs and `64³` with 3 programs are not covered (`N` or `K` is not
  a multiple of `128`) and are not listed as instances; the fourth instance, `small`, is `200 × 256 ×
  384` with 7 programs and `C` padded to 300 columns;
- input values: any `float16` values (the test uses `torch.randn`).

With 132 programs at `512³` every tile is stored by one program; at `3072 × 4096 × 1024` and `8192 ×
8192 × 4096` some tiles are stored by one program and others are split between two (accumulated with
atomics); in `small`, 7 programs split tiles.

## The GPU test

`tva-spec test spec.tvs` launches the kernel on the instances, checks `out` on the results and the
frame (every byte outside `C` unchanged, sentinel-guarded). `small` and `setup_512_512_512_p132` pass
(tightest bound `0.0026` and `0.00099` of the tolerance at the port). `setup_3072_4096_1024_p132` passed
on 2026-12-15 in 866 s and, with `setup_8192_8192_4096_p132`, is `notest` (too slow for the test's numpy
evaluation; covered in Lean only).
