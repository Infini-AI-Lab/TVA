# Setup of `sigmoid_gate_mul_bf16`

From SGLang (commit `297e54fd10`), `python/sglang/kernels/ops/elementwise/elementwise.py:116`, the kernel
`_sigmoid_gate_mul_broadcast_kernel`, launched by the host `sigmoid_gate_mul_broadcast` (same file, line 138).

## The source

`source/elementwise.py` holds:
- `_sigmoid_gate_mul_broadcast_kernel`, the `@triton.jit` kernel (lines 41-61), verbatim from
  `elementwise.py:115-135`: program `i` of the grid `(N,)` loads `gate[i]`, widens it to `float32` and
  takes `tl.sigmoid` of it (`1 / (1 + exp(-g))`), loads the `D` elements of row `i` of `x` (a block of
  `BLOCK_SIZE` lanes, masked at `D`, without `other`), widens them to `float32`, multiplies them by the
  sigmoid, rounds the products to the dtype of `x` and stores them in row `i` of `out`;
- `sigmoid_gate_mul_broadcast`, the host (lines 64-81), verbatim (`elementwise.py:138-155`);
- `reference` (`x * sigmoid(gate)` in `float64`) and the test under `if __name__ == "__main__":`.

Changes from SGLang's source (each listed with its `file:line` in the module docstring): of the imports
(`elementwise.py:1-10`) only `torch`, `triton` and `triton.language` are kept (the others serve only the
code not copied), and `_is_hip`, which the host reads, is computed in the file as
`torch.version.hip is not None` (the body of `sglang.srt.utils.is_hip`) instead of being imported. The
file's other kernels and hosts are not copied. The kernel's body and the host's body are verbatim;
`reference` and the test are new.

## The config

The kernel has no `@triton.autotune` or `@triton.heuristics`. The configuration is the host's own:
`bs, hidden_dim = x.shape`, `out = torch.empty_like(x)`, grid `(bs,)`, `hidden_dim` and
`BLOCK_SIZE = triton.next_power_of_2(hidden_dim)` passed as `tl.constexpr`s, and
`num_warps = max(min(next_power_of_2(cdiv(hidden_dim, 256)), max_warps), 4)` with `max_warps = 32`
(`16` on ROCm); `num_stages` is Triton's default. The spec's launch passes
`num_warps = max(min(B // 256, 32), 4)`, the same number for `B = next_power_of_2(D)`. `num_warps` changes
no result (`docs/SEMANTICS.md`), so the claim covers every value. No flags.

## The launches

The claim should cover the kernel's launches as SGLang makes them, with shapes as variables:
- **The caller.** `Qwen2MoeSparseMoeBlock._forward_shared_experts`
  (`python/sglang/srt/models/qwen2_moe.py:517-552`) gates the shared expert's output: on ROCm (`_is_hip`)
  it computes `gate = self.shared_expert_gate(hidden_states)` (a `torch.nn.Linear(hidden_size, 1,
  bias=False)`, `qwen2_moe.py:394`) and calls `sigmoid_gate_mul_broadcast(shared_output, gate)`, where
  `shared_output = self.shared_expert(hidden_states)` (a `Qwen2MoeMLP`, whose `down_proj` returns a fresh
  contiguous `[tokens, hidden_size]` tensor). On other platforms the same block uses PyTorch's
  `F.sigmoid(...) * shared_output` (or a CPU / NPU kernel) instead. The block is the MoE layer of
  Qwen1.5-MoE / Qwen2-MoE (`qwen2_moe.py:1026`), Qwen3-Next (`qwen3_next.py:549, 706`) and Qwen3.5-MoE
  (`qwen3_5.py:1148, 1382`).
- So: `x` is `[N, D]` contiguous with `D = hidden_size` (`2048` for Qwen1.5-MoE-A2.7B and
  Qwen3-Next-80B-A3B, `3584` for Qwen2-57B-A14B; the shared expert's output is all-reduced, so `D` does not
  depend on tensor parallelism); `gate` is `[N, 1]` contiguous (element `i` at `i`); `out` a fresh
  contiguous `[N, D]` tensor; `N` the tokens of the batch, from `0` (an empty grid) to the prefill chunk.
- dtype: `bfloat16` for `x`, `gate` and `out` (the models' `torch_dtype`; the gate is a linear layer of the
  model's dtype, and `out` takes the dtype of `x`).
- any finite activations and gates.

SGLang's test (`test/registered/kernels/ops/elementwise/test_sigmoid_gate_mul_broadcast.py`) launches it
on `(1, 4096)`, `(4, 4096)`, `(8, 4096)`, `(32, 8192)`, `(1, 128)` and `(16, 16384)` in `bfloat16`,
`float16` and `float32`, with standard normal `x` and `gate`.

Covered (as instances): one decoding token and a prefill chunk of 8192 tokens at `D = 2048`, 4096 and 83
tokens at `D = 3584`, SGLang's `bfloat16` test shapes except `(4, 4096)` (between two that are covered),
`D = 100` (one masked block), `N = D = 1`, and `2^20` tokens at `D = 2048` (`setup_limit`, `notest`: the
largest `N` the claim covers there). The claim itself covers every `N` with `(N - 1) * D < 2^31`, every
`1 <= D <= 2^17` and `BLOCK_SIZE = next_power_of_2(D)`, each tensor's storage holding its view and `out`
sharing no byte with `gate` or `x`, as the generated conditions say.

`(N - 1) * D < 2^31` is a limit of the kernel: `row * hidden_dim` (lines 55 and 58) is an `int32` product
(the program id times a constexpr that fits `int32`), which wraps beyond, and the program then reads and
writes outside its row. At `D = 2048` it allows `2^20` tokens in one launch, at `D = 3584` about
`6·10^5`; SGLang's prefill chunks are far smaller.

The kernel's tolerance: for `gate[i] <= -89` the kernel's `tl.exp(-g)` overflows to `+inf`, its sigmoid
is `+0` and the row's outputs are zeros (the exact value `x / (1 + e^-g)` is below `2^-128 * |x|`); above
`-89` (so at least `-88.5`, the next `bfloat16`) each output is within `(2^-8 + 2^-14) * |yRef| + 2^-133`:
the `bfloat16` rounding (`2^-8`), the `float32` steps before it (`tl.exp` within
`(2^-22 + 2^-23 * 88.5) * e^-g + 2^-140` of `e^-g`, the IEEE sum, `div.full.f32` within `2^-22`
relatively, the IEEE product: together below `2^-15`), and the subnormal floors.

Not part of the claim: `float16` and `float32` tensors (other compiled kernels; SGLang's test runs them,
the models do not); non-contiguous `x` or a `gate` whose rows are not one element apart (the kernel takes
no strides; the caller's tensors are contiguous); non-finite inputs (a NaN gate or input gives a NaN
output, `+inf` times a zero sigmoid is NaN). The caller runs the kernel only on ROCm GPUs; the claim is
stated with TVA's device facts (NVIDIA H200), on which the source's host and the GPU test launch it.

## Checked on the H200

The GPU test, `tva-spec test spec.tvs`, launches the kernel directly on each of the 12 `instance`s of the
spec except `setup_limit` (`notest`) and checks the `ensure` clause `out_ok` on the results and the frame
(sentinel guards around every tensor, bit for bit). The test data are gates of scale 8 with some at
`-88.5` (the lowest `bfloat16` above `-89`, where the sigmoid is a `float32` subnormal) and some at or
below `-89`, and inputs scaled by powers of two from `2^-20` to `2^20`. The tightest comparison uses about
`0.98` of its tolerance: the `bfloat16` rounding alone reaches `2^-8 / (2^-8 + 2^-14)` of it. Kernels
computing `sigmoid(-g)`, rounding toward zero, perturbing the product by `10^-3 * g`, or dropping the
row's last column all fail it. `setup_one` (one row, `D = 1`) is the spec's `witness`: the all-zero memory
meets the `assume` clause, so `claim_satisfiable` is proved in `Claim.lean`.
