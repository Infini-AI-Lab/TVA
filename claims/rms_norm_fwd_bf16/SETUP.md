# Setup of `rms_norm_fwd_bf16`

From vLLM v0.33.0 (commit `4ba787ec99`), `vllm/models/inkling/nvidia/ops/norm.py:36`, the kernel
`_rmsnorm_fwd_kernel`, launched by `rmsnorm` (`norm.py:370`), whose caller is `InklingRMSNorm.forward`
(`vllm/models/inkling/nvidia/layernorm.py:20-26`), the RMSNorm module of the Inkling model.

## The source

`source/norm.py` holds:
- `_rmsnorm_fwd_kernel`, the `@triton.jit` kernel (lines 61-86), verbatim from `norm.py:35-60`: one
  program per row of `x`; it loads the row and `weight` (both widened to `float32`), sums the squares
  of the row along a tree, divides by `n_cols`, adds `eps`, takes `tl.math.rsqrt`, stores that
  factor in `rstd`, and stores `x * rstd * weight`, rounded to the dtype of `y`;
- `rmsnorm`, the host, adapted from `norm.py:370-414`, with `_get_num_warps_from_block_size`
  (`norm.py:14-21`) and `_MAX_FUSED_SIZE` (`norm.py:11`);
- `reference`, the RMSNorm in `float64`, and the test under `if __name__ == "__main__":`.

Changes from the code base (each listed with its `file:line` in the module docstring): `from
vllm.triton_utils import tl, triton` (vLLM's re-export of Triton) is written `import triton` and
`import triton.language as tl`; the module's other kernels and hosts (`_rmsnorm_fwd_kernel_block_m`,
`add_rmsnorm`, `embed_rmsnorm`, `embed_dual_rmsnorm_cat` and their kernels) and the two helpers only
they use are not copied; in `rmsnorm`, the branch for `block_size_m > 1` (`n_cols <= 2048`), which
launches `_rmsnorm_fwd_kernel_block_m`, is replaced by an assert. `reference` and the test under
`__main__` are new.

## The config

No autotuning and no heuristics. The host's own values: grid `(n_rows,)`; `block_size_n =
triton.next_power_of_2(n_cols)`, with a `RuntimeError` when it exceeds `65536 // x.element_size()`
(`32768` for `bfloat16`); `num_warps` from `block_size_n` (`8` below `8192`, `16` from `8192`, `32`
from `32768`); `eps`, `x.stride(0)`, `y.stride(0)` and `n_cols` passed as runtime scalars (`n_cols`
and the strides are above `2048`, so Triton passes them as `int32` and never specialises them to the
constant `1`). The host launches this kernel when `block_size_m = max(1, 4096 // block_size_n)` is
`1`, that is `block_size_n >= 4096`, `n_cols > 2048`.

## The launches

`InklingRMSNorm.forward` (`layernorm.py:20-26`) returns at once on an empty input, and otherwise
passes `x.contiguous().view(-1, hidden_size)`, its weight and `variance_epsilon` to `rmsnorm`. Its
instances in the model (`vllm/models/inkling/nvidia/model.py:151, 172, 278, 293`,
`vllm/models/inkling/nvidia/mtp.py:87-88, 155, 170`) are the attention and MLP norms of every
decoder layer, the embedding norm, the final norm and the MTP heads' norms, all of width
`hidden_size`, with `eps = rms_norm_eps` (`1e-6` by default, `vllm/models/inkling/configs.py:39`);
the per-head query and key norms (`vllm/models/inkling/nvidia/attention.py:134-135`) have width
`head_dim` (`128`), which takes `_rmsnorm_fwd_kernel_block_m`. On this kernel:
- `x`: `bfloat16`, contiguous `[n_rows, hidden_size]` (row stride `n_cols`); `weight`: the module's
  `[hidden_size]` parameter in the model's dtype, `bfloat16` (vLLM builds the modules under the
  model's default dtype; vLLM's tests of these norms use `bfloat16` weights,
  `tests/models/inkling/test_mtp_input_fusion.py:36-50`); `y = torch.empty_like(x)` (the same
  dtype and row stride); `rstd`: a fresh `float32` `[n_rows]`;
- `n_cols` the hidden size: `6144` for Inkling (vLLM's tests use `1536` and `6144`; `1536` takes the
  other kernel); on this path every `n_cols` from `2049` to `32768`, `block_size_n` the next power
  of two;
- `n_rows` the tokens of the step: from `1` (one decoding token) to the scheduler's token budget
  (`max_num_batched_tokens`, `8192` and more for a prefill chunk), times the speculative tokens with
  MTP.

The spec covers every such launch with shapes as variables (`M` rows, `2048 < N <= 32768`,
`BN = next_power_of_2(N)`), with row strides `sx >= N` for `x` and `sy >= N` for `y` (the caller's
are both `N`), every `n_rows` the grid allows (`M = 0` too: the host's launch with an empty grid,
which writes nothing; `InklingRMSNorm` itself never makes it), and every `eps` in
`[2^-100, 2^100]`. Its instances (`inst_<name>_ok`): Inkling's hidden size on 1, 7 and 256 rows (the
shapes of vLLM's tests) and on a prefill chunk of 8192 rows; the shortest (`2049`, `BN = 4096`) and
the longest (`32768`) rows of this path; and a launch with row strides wider than the row. The
other launches above (other token counts, other `eps`, `M = 0`) are covered by `Inst.ok` but not
listed as instances.

Not covered: the launches of `rmsnorm` with `n_cols <= 2048` (the host sends them to
`_rmsnorm_fwd_kernel_block_m`, another kernel) and inputs of other dtypes (the model runs
`bfloat16`). The spec assumes finite inputs, `|weight[j]| <= 2^64` and a sum of squares per row at
most `2^126` (a root mean square below `2^63 / sqrt(N)`): real activations and weights are far
inside.

## Checked on the H200

The GPU test, `tva-spec test spec.tvs`, launches the kernel directly on each of the 7 `instance`s of
the spec (none is `notest`) and passes on all 7. It checks the `ensure` clauses `rstd_ok` and `y_ok`
on the results and the frame (sentinel guards around every tensor and in the gaps between the rows
of the strided instance, bit for bit). `rstd_ok` uses at most `0.037` of its tolerance and `y_ok`
`0.994` (the `bfloat16` rounding of `y` reaches its bound `2^-8`). Plausible wrong kernels fail it:
dividing by `block_size_n` instead of `n_cols`, dropping the weight, scaling `rstd` by `1.0001`,
and rounding `y` toward zero.
