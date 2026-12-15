# Setup of `logsumexp_fwd_f32`

From flash-linear-attention (fla) v0.6.0 (commit `413ad2c655`),
`fla/modules/fused_linear_cross_entropy/ops.py:50`, the function `logsumexp_fwd_kernel`, and its
host `logsumexp_fwd` (lines 94–107). On NVIDIA GPUs the host's only caller in fla is its test
(`tests/modules/test_cross_entropy.py:415-421`); fla's fused linear cross entropy on Ascend NPUs
uses a counterpart of this kernel (`triton_ascend.py`) for the log-sum-exp of its logits.

## The source

`source/ops.py` holds:
- `exp`, `log`, `tanh` (lines 55–64): the `@triton.jit` helpers of `fla/ops/utils/op.py:44-53`
  in the default branch (`FLA_USE_FAST_OPS` not `'1'`): `tl.exp`, `tl.log` and libdevice `tanh`
  of the argument converted to `float32`;
- `logsumexp_fwd_kernel` (lines 67–91), the kernel's signature and body verbatim from
  `ops.py:49-73`;
- `logsumexp_fwd` (lines 94–108), the host, adapted from `ops.py:94-107`;
- `reference`, the log-sum-exp in `float64`, and the test under `if __name__ == "__main__":`.

Changes from fla's source (each listed with its `file:line` in the module docstring): the
decorator `@triton.heuristics` (`HAS_SCALE`, `HAS_SOFTCAPPING`) is removed and the host passes the
two flags it computed; the host drops fla's `@dispatch` (its backend registry, which calls this
function on NVIDIA GPUs); the helpers of `op.py` are copied in (the fast-math branch is not).
`reference` and the test are new.

## The config

No autotuning. Removed: `@triton.heuristics({'HAS_SCALE': lambda args: args['scale'] is not None,
'HAS_SOFTCAPPING': lambda args: args['softcapping'] is not None})`. The host's values: grid
`(N, ND)`, `BD = min(triton.next_power_of_2(D), 64 * 1024)`, `ND = triton.cdiv(D, BD)`, `D` and
`BD` constexprs, `scale` and `softcapping` runtime scalars (or `None`); `num_warps` and
`num_stages` are Triton's defaults.

## The launches

The claim should cover the host's launches with shapes as variables:
- `x` `float32`, contiguous, any shape `[..., D]` viewed as `[N, D]` (logits of a chunk of
  tokens, `D` the vocabulary size; fla's test passes a `float32` `2 × 1025`); `z` fresh,
  `float32`, `[N, ND]`;
- `scale = None` or a Python `float` (a logit scale; fla's test passes `1.0`); `softcapping =
  None` (fla's test passes `0.5`; the claim does not cover softcapping);
- `D` from 1 up; fla's test uses `2 × 1025`, and common vocabularies give `D = 32000, 50257, 128256, 151936, 262144` (`ND` from 1 to 4);
- `N` from 0 up (the tokens of a chunk, thousands).

## Checked on the H200

The GPU test, `tva-spec test spec.tvs`, launches the kernel directly on each of the 13 `instance`s of
the spec (none is `notest`): `1 × 1`, fla's `2 × 1025` input with no scale, scale `1` and scale `0`,
`63 × 50257`, `64 × 65536`, and the logits chunks `32 × 128256`, `16 × 151936`, `8 × 262144`
(scale `30`), `2048 × 32000`, `1024 × 128256`, `512 × 151936` and `256 × 262144`. It checks the
`ensure` clause `lse_ok` on the results and the frame (sentinel guards around every tensor, bit for
bit). At the port the test reported `lse_ok` not tested (it quantifies over `M` on the right of a
comparison inside a nested `forall`); the same spec with the bound written at
`M = max_j |x·sig|` passed all 13 instances, tightest bound used `0.042` of the tolerance. The other
launches listed above (the host's other shapes, the edge scales, 3-D inputs, `N = 0`) are not
listed as instances.
