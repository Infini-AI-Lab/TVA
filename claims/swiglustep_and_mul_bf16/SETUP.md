# Setup of `swiglustep_and_mul_bf16`

From vLLM (commit `4ba787ec99`), `vllm/model_executor/layers/activation.py:21`, the kernel
`_swiglustep_and_mul_kernel`, launched by the host `swiglustep_and_mul_triton` (same file, line 50).

## The source

`source/activation.py` holds:
- `_swiglustep_and_mul_kernel`, the `@triton.jit` kernel (lines 49-75), verbatim from
  `activation.py:21-47`: program `(i, j)` of the grid `(b, cdiv(d, 1024))` loads the `gate` and `up`
  values of columns `j*1024 ... j*1024 + 1023` of row `i` (masked at `d`), widens them to `float32`,
  computes `tl.sigmoid(gate) * gate`, clamps it above at `limit` (`tl.minimum`), clamps `up` to
  `[-limit, limit]` (`tl.maximum`, then `tl.minimum`), multiplies the two, rounds the product to
  the input dtype and stores it in row `i` of `output`;
- `swiglustep_and_mul_triton`, the host (lines 78-97), verbatim (`activation.py:50-70`);
- `SwigluStepAndMul` (lines 100-130), adapted from `activation.py:510-552`: its `__init__`,
  `forward_native` and `forward_cuda` verbatim;
- `reference`, `forward_native` in `float64`, and the test under `if __name__ == "__main__":`.

Changes from vLLM's source (each listed with its `file:line` in the module docstring): `triton` and
`triton.language` are imported directly, not through `vllm.triton_utils`, and `math`, `vllm.ir`,
`vllm.logger`, `vllm.model_executor.custom_op`, `vllm.platforms` and `vllm.utils.collection_utils`
are not imported (only the code not copied uses them); `SwigluStepAndMul` drops its
`@CustomOp.register("swiglustep_and_mul")` decorator and derives from `nn.Module` instead of
`CustomOp` (vLLM's dispatch, which calls `forward_cuda` on CUDA), and drops `forward_xpu` (another
backend's kernel) and `extra_repr`; the file's other activations are not copied. The kernel's body
and the host's body are verbatim. `reference` and the test are new.

## The config

The kernel has no `@triton.autotune` or `@triton.heuristics`, and its parameters have no defaults.
The configuration is the host's own: grid `(b, triton.cdiv(d, 1024))` with `b, n = input.shape`
(the host asserts a two-dimensional input with an even `n`) and `d = n // 2`; `limit`, `d` and
`BLOCK_SIZE = 1024` are `tl.constexpr`s; `output.stride(0)` and `input.stride(0)` are runtime
integer arguments; `num_warps` and `num_stages` are Triton's defaults. No flags.

`limit` is a `tl.constexpr`, so each value is its own compiled program. The claim covers the two
values the callers pass (below): the Python `float` `7.0` (signature `none` of the translation: the
`float32` constants `7.0` and `-7.0`) and the Python `int` `16` (signature `some`: the `int32`
constants `16` and `-16`, converted to `float32` by `tl.minimum` / `tl.maximum`), selected by the
spec's `bool` param `big`.

## The launches

The claim should cover the kernel's launches as vLLM makes them, with shapes as variables:
- **The dense caller.** `SwigluStepAndMul.forward_cuda` allocates a fresh contiguous `output` of
  shape `x.shape[:-1] + (d,)` and calls `swiglustep_and_mul_triton(out, x, self.limit)`. Its user is
  Step-3.5's MLP (`Step3p5MLP`, `vllm/model_executor/models/step3p5.py:125-172`; also `Step5`'s,
  `vllm/models/step5/nvidia/model.py:828-836`), used for the dense layers and as the shared expert of
  the MoE layers (`step3p5.py:379-386`, `intermediate_size=config.share_expert_dim`): on a layer
  whose `swiglu_limits_shared` entry is non-zero it applies `SwigluStepAndMul(limit=<the entry>)` to
  the output of `gate_up_proj`, a `MergedColumnParallelLinear` of `[intermediate_size] * 2`, so
  `x = [gate | up]` (contiguous, `[tokens, 2 * d]`, `d = intermediate_size / tp`).
- **The MoE caller.** `apply_moe_activation` (`vllm/model_executor/layers/fused_moe/activation.py:389-392`)
  calls `swiglustep_and_mul_triton(output, input)` (the default `limit = 7.0`) for
  `MoEActivation.SWIGLUSTEP`, which Step-3.5's MoE block selects on layers whose `swiglu_limits`
  entry is non-zero (`step3p5.py:359-371`, which asserts it is `7.0`); `input` is the experts'
  first GEMM output, `[tokens * top_k, 2 * d]`, and `output` a `[tokens * top_k, d]` buffer, both
  two-dimensional (`_validate_moe_activation_shapes`).
- The configuration of `stepfun-ai/Step-3.5-Flash` (and its FP8 checkpoint; not part of the vLLM
  tree): `torch_dtype` `bfloat16`; `share_expert_dim = moe_intermediate_size = 1280`;
  `moe_top_k = 8`; `swiglu_limits` is `7` on two of the last MoE layers and `0` elsewhere;
  `swiglu_limits_shared` is the JSON integer `16` on one of the last layers and `0` elsewhere. So:
- dtype `bfloat16` for `input` and `output`;
- `limit = 7.0` (a Python `float`: the routed experts, and the default) or `16` (a Python `int`:
  the shared expert);
- `d = 1280 / tp` for `tp` in 1, 2, 4, 8 (`1280`, `640`, `320`, `160`), with expert parallelism the
  full `1280`;
- the rows: the tokens of the batch (shared expert), or tokens times `top_k = 8` (routed experts),
  from 1 to the prefill chunk times 8; contiguous tensors, row strides `2 * d` and `d`;
- any finite activations.

vLLM's test (`tests/kernels/core/test_activation.py:136-229`, `swiglustep_and_mul`) launches it with
`limit = 7.0` on 7, 83 and 2048 tokens with `d` 512 and 13824, in `float16`, `bfloat16` and
`float32`.

Covered (as instances): the Step-3.5-Flash shapes for both limits, vLLM's `bfloat16` test shapes,
the source's test shape `d = 100`, a launch with padded row strides, and `d = 1`. The claim itself
covers every `b` (the grid's `x`, below `2^31`), `1 <= d <= 2^17`, and every `int32` row stride
(each tensor's storage holding its view, `output`'s rows not overlapping, and `output` sharing no
byte with `input`, as the generated conditions say). A row stride equal to `1` (only `output`'s,
when `d = 1`) is specialised by Triton to the constant `1`; the model's argument `IntV.ofNat 1`
computes the same offsets (`o_stride * i` is converted to `int64` either way).

Not part of the claim: `float16` and `float32` inputs (other compiled kernels; vLLM's test runs
them, the models do not); `limit` values other than `7.0` and `16` (each another compiled
program; no caller passes one); non-finite inputs (on a NaN or infinite gate or up value the
kernel's `tl.minimum` / `tl.maximum` return a clamp bound rather than the NaN); inputs of more
than two dimensions (the host asserts two).

## Checked on the H200

The GPU test, `tva-spec test spec.tvs`, launches the kernel directly on each of the 12 `instance`s of
the spec (none is `notest`) and checks the `ensure` clause `out_ok` on the results and the frame
(sentinel guards around every tensor, gaps between strided rows, bit for bit). The test data are
normal values of scale 6 (both clamps act) with some gates at `-95` (where `tl.exp(-g)`
overflows). The tightest comparison uses about `0.94` of its tolerance: the `bfloat16` rounding
alone reaches `2^-8 / (2^-8 + 2^-12)` of it. `setup_one` (one row, `d = 1`) is the spec's
`witness`: the all-zero memory meets the `assume` clause, so `claim_satisfiable` is proved in
`Claim.lean`.
