# Setup of `l2norm_bwd_bf16`

From flash-linear-attention (fla) v0.6.0 (commit `413ad2c655`), `fla/modules/norm/l2norm.py:93`,
the function `l2norm_bwd_kernel`.

## The source

`source/l2norm.py` holds:
- `l2norm_bwd_kernel`, the `@triton.jit` kernel (lines 51-67), verbatim from
  `fla/modules/norm/l2norm.py:92-108`: each row's
  `dx = dy * rstd - (sum dy * y) * y * rstd`, one program per `BT` rows;
- `l2norm_bwd`, the host, adapted from fla's wrapper `l2norm_bwd` (`l2norm.py:142-168`);
- `reference`, the formula in `float64`, and the test under `if __name__ == "__main__":`.

Changes from fla's source (each listed with its `file:line` in the module docstring): the
autotuner `@fla_cache_autotune(...)` is removed from the kernel; the host drops fla's `@dispatch`
(its backend registry, which falls back to this function on NVIDIA GPUs), passes one
configuration explicitly, and replaces the branch for `D > 512`, which launches another kernel
(`l2norm_bwd_kernel_row`), by an assert. The file's other kernels and functions (the forward, the
row kernels, the autograd function and the module) are left out. `reference` and the test under
`__main__` are new.

## The config

Removed: `@fla_cache_autotune(configs=[triton.Config({"BT": BT}, num_warps=num_warps) for
num_warps in [1, 2, 4, 8, 16] for BT in BT_LIST], key=["D", "NB"], ...)`
(`fla/modules/norm/l2norm.py:87-91`, `BT_LIST = [8, 16, 32, 64, 128]` at line 17).

Chosen: `BT = 16`, `num_warps = 4`, the 12th of the list's 25 configurations (`num_warps = 4`,
`BT = 16`); `num_stages` is Triton's default. The wrapper's own values: grid
`(triton.cdiv(T, BT),)`, `BD = min(65536 // y.element_size(), triton.next_power_of_2(D))`,
`NB = triton.cdiv(T, 2048 * 32)` (an autotune key only; the body does not read it), `eps` and `T`
passed as runtime scalars (`T` under `do_not_specialize`; the body does not read `eps`). No
heuristics.

## The launches

The claim should cover the host's launches with shapes as variables. fla calls `l2norm_bwd` from
the backward of `l2norm` (`L2NormFunction.backward`, `l2norm.py:181-186`) and from the backward of
its delta-rule layers with `use_qk_l2norm_in_kernel` (`fla/ops/gated_delta_rule/chunk.py:384-385`,
`fla/ops/delta_rule/chunk.py:221-222`, `fla/ops/kda/chunk.py:204-205`, and the other chunked
delta-rule variants), on the normalised queries and keys and their gradients:
- `y` `bfloat16`, contiguous, viewed as `[T, D]` (the forward's output for a `bfloat16` input),
  or `float32` (the forward with `output_dtype = torch.float32`: PaTH attention normalises its `w`
  so, `fla/layers/path_attn.py:124, 147, 203`, heads of 64 at its default 32 heads of hidden size
  2048); `rstd` `float32`, the forward's factors; `dy` the gradient of `y`, of `y`'s dtype through
  autograd, and as the delta-rule backward kernels produce it (`bfloat16` for `bfloat16` models);
  `dx = empty_like(y)`; `eps = 1e-6` (the default; the kernel does not read it). The claim covers
  each of `y`, `dy`, `dx` in `bfloat16` or `float32`, in any combination;
- `D` from 1 to 512 (this kernel's path; fla's delta-rule layers normalise queries and keys of
  head dim 64, 128 or 256; DeltaNet's default config has 16 heads of 128, GatedDeltaNet's 6 heads
  of 256), `BD` the next power of two;
- `T` (the rows: batch × tokens × heads) from 1 up, not a multiple of `BT` in general; fla's tests
  (`tests/modules/test_l2norm.py:20-29`) use up to 3 × 1024 × 4 rows on this path, and a training
  batch of 4 × 4096 tokens × 16 heads is about 2.6·10^5 rows.

## Checked on the H200

The GPU test, `tva-spec test spec.tvs`, launches the kernel directly on each of the 12 `instance`s of
the spec (none is `notest`): the host test's nine shapes `(B, T, H, D)`, from `(1, 1, 1, 1)` to
`(3, 1024, 4, 128)`, the `(4, 4096, 16, 128)` shape, GatedDeltaNet's 6 heads of 256 on 4 × 4096
tokens, PaTH attention's 32 heads of 64 in `float32` on 4 × 4096 tokens, and a `float32` `dy` into a
`bfloat16` `y`. It checks the `ensure` clause `dx_ok` on the results and the frame (sentinel guards
around every tensor, bit for bit). The other launches listed above (the other `D` classes and dtype
pairs, the edge rows, other `BT`, the `int64` class of `T`) are not listed as instances.
