# Setup of `chunk_fwd_o_bf16`

From flash-linear-attention (fla) v0.6.0 (commit `413ad2c655`), `fla/ops/common/chunk_o.py:58`,
the kernel `chunk_fwd_kernel_o`, launched by fla's `chunk_fwd_o` (`chunk_o.py:543-586`).

## The source

`source/chunk_o.py` holds:
- `chunk_fwd_kernel_o` (lines 83-181), the `@triton.jit` kernel, verbatim but for its decorators
  (below): the output of chunked linear attention, one program per (block of `BV` value columns,
  64-token chunk, batch row and value head). For a token `t` of a chunk with state `S` (`h`'s
  chunk), value head `j` and query/key head `j // (HV // H)`, it computes
  `scale·(2^g[t]·q[t]·S + Σ_{s ≤ t in the chunk} (q[t]·k[s])·2^(g[t]−g[s])·v[s])`, with
  `γ[j]·(i+1)` for `g[t]` (`i` the local position of `t` in the chunk) when `g_gamma` is given,
  and the gates `1` without either; the two products with `tl.dot` over `K` in steps of `BK`, the scores rounded to
  `bfloat16` before their product with `v`;
- `unflatten_program_id` (lines 69-76), copied verbatim from `fla/ops/utils/op.py:22-29`, and
  `exp2` (lines 79-80), `fla/ops/utils/op.py:46-47` as fla defines it when `FLA_USE_FAST_OPS` is
  unset (its default, `op.py:32,43`): the `@triton.jit` helpers the kernel calls;
- the host: `chunk_fwd_o` (lines 223-273, fla's `chunk_o.py:543-586`) and fla's torch helpers
  `prepare_lens`, `_segmented_arange` and `prepare_chunk_indices` (`fla/ops/utils/index.py:40-42,
  113-134, 155-164`), which build the `[NT, 2]` table of (sequence, chunk) pairs of a
  variable-length batch;
- `reference`, the output in `float64` chunk by chunk, and the test under `if __name__ == "__main__":`.

Changes from fla, each listed with its `file:line` in the module docstring: the kernel's
decorators `@triton.heuristics` and `@fla_cache_autotune` removed
(`@triton.jit(do_not_specialize=['T'])` kept); the module-level config lists removed; the host
passes the heuristics' flags and, for the autotuner's choice, the configuration its new argument
`BK` names (default 64) explicitly; the host's decorator
`@dispatch('common')` (backend selection; Triton on NVIDIA GPUs) removed; the index helpers copied
without their `@tensor_cache` memo. The kernel's signature and body are unchanged.

## The config

- Removed: `@triton.heuristics({'USE_G': lambda args: args['g'] is not None, 'USE_G_GAMMA':
  lambda args: args['g_gamma'] is not None, 'IS_VARLEN': lambda args: args['cu_seqlens'] is not
  None})` and `@fla_cache_autotune(configs=_O_CONFIGS, key=['H', 'HV', 'K', 'V', 'BT',
  'STATE_V_FIRST'], ...)` (`chunk_o.py:51-56`).
- Covered: every entry of the source's list on an H200, `BK = BV = 128` with 8 warps,
  `BK = BV = 64` with 4 warps, `BK = BV = 32` with 2 warps, all with 3 stages
  (`chunk_o.py:34-42`; Hopper is not Blackwell, so the first entry is kept). The autotuner's
  choice depends on the shape: `BK = BV = 128` with 8 warps is the faster on fla's benchmark
  shapes with 64 and 96 heads (`B1_T8192_H96_D128`, `B4_T4096_H64_D128`), `BK = BV = 64` on
  others. The host's argument `BK` (32, 64 or 128; default 64) names the entry, and the host
  passes `BV = BK` and its `num_warps`.
- Flags set by the host: `USE_G = g is not None`, `USE_G_GAMMA = g_gamma is not None`,
  `IS_VARLEN = cu_seqlens is not None`. The host itself passes `STATE_V_FIRST = state_v_first`,
  `BT = chunk_size = 64`, `T = q.shape[1]`, `H`, `HV`, `K`, `V`, and `scale = K ** -0.5` when none
  is given.

## The launches

The claim covers the host's launches as fla's linear-attention ops make them:
- the delta-rule family: the gated DeltaNet chunk forward (`fla/ops/gated_delta_rule/chunk.py:111-121`:
  gates `g` from `chunk_local_cumsum(…, scale=RCP_LN2)` or `gdn_gate_chunk_cumsum`,
  `chunk.py:51-68`: `float32`, cumulative within each 64-token chunk, nonpositive), the delta rule
  (`fla/ops/delta_rule/chunk.py:51-61`, `g=None`), comba (`fla/ops/comba/chunk.py:76-85`), the
  preconditioned gated delta rule (`fla/ops/precond_gated_delta_rule/chunk.py:109-119`) and cyfa
  (`fla/ops/cyfa/chunk.py:621-632`);
- simple GLA (`fla/ops/simple_gla/chunk.py:45-57`): with `g` (`chunk_local_cumsum(…,
  scale=RCP_LN2)`, `chunk.py:173-179`; fla's simple GLA layer, `fla/layers/simple_gla.py:244-253`,
  `state_v_first=True`), with `g_gamma` (`[H]` `float32` per-head decays, scaled by `RCP_LN2`,
  `chunk.py:180-181`), or with neither (linear attention, `fla/ops/linear_attn/chunk.py:73`); its
  `g_gamma` callers are RetNet (`fla/ops/retention/chunk.py:68-79`: `log(1 − 2^(−5−h))`, used by
  `fla/layers/multiscale_retention.py:256`) and lightning attention
  (`fla/ops/lightning_attn/chunk.py:74-85`: `−(8/H)·(1 − layer_idx/num_layers)·h`); fla's
  benchmark registry runs both (`benchmarks/ops/registry.py:317-322, 576-582`). No caller passes
  both `g` and `g_gamma` (`chunk_simple_gla`'s docstring: "Only one of `g` or `g_gamma` should be
  provided", `chunk.py:264-267`);

with:
- `bfloat16` `q`, `k` (`[B, T, H, K]`), `v` (`[B, T, HV, V]`), `h` (`[B, NT, HV, K, V]`, or
  `[B, NT, HV, V, K]` with `state_v_first=True`, as fla's gated DeltaNet and simple GLA layers and
  cyfa call it: `fla/layers/gated_deltanet.py:302-317`, `fla/ops/cyfa/chunk.py:619-631`), and the
  output; `float32` `g`, or `float32` `g_gamma` with at least `HV` entries, or neither;
  contiguous tensors; `chunk_size = 64` (the default);
- `state_v_first` either way;
- `scale` a Python `float` in `[2^-64, 2^64]` (the spec's `scale_ok`; the default is `K ** -0.5`);
- each of the three configurations `BK = BV = 32`, `64`, `128` ("The config": the autotuner's
  choice depends on the shape);
- fixed length (`cu_seqlens = None`), `B ≥ 1` rows of `T` tokens, `B·HV < 65536` (README,
  Exclusions); or variable length (`B = 1`, which the gated delta rule and simple GLA assert,
  `fla/ops/gated_delta_rule/chunk.py:550-553`, `fla/ops/simple_gla/chunk.py:328-333`):
  `cu_seqlens` `int32` (the layers' `prepare_cu_seqlens_from_mask`,
  `fla/ops/utils/index.py:58-63`) or `int64` (fla's tests, `torch.LongTensor`), nonnegative,
  nondecreasing and at most `T`, sequences of any length from 0, and `chunk_indices` as
  `prepare_chunk_indices` builds it (the host's default) or as the caller passes it (the same rows
  in any order, `h`'s chunks in that order);
- shapes as variables: `H ≥ 1` query/key heads and `HV` a multiple of `H` value heads (grouped
  value heads), `K ≤ 256`, `V ≤ 512`; fla's tests (`tests/ops/test_gdn_kernels.py:451-479`:
  `(B, T, H, HV, D) = (2, 128, 2, 2, 64)`, `(2, 128, 2, 4, 64)` with gates, `(2, 128, 2, 2, 64)`
  without, in `bfloat16`; `:706-722`: one packed batch of 8192 tokens, `cu_seqlens = [0, 5000,
  8192]`, 8 heads, `K = V = 128`; `tests/ops/test_gdn.py:74-81, 157-167`: head dims 60, 64, 100,
  128); fla's op benchmarks (`benchmarks/ops/registry.py:203-209`: up to `B = 8`, `T = 16384`,
  96 heads, head dim 256); fla's gated DeltaNet defaults
  (`fla/models/gated_deltanet/configuration_gated_deltanet.py:26-33`: 6 heads, `K = 256`,
  `V = 512`); fla's multiscale retention defaults (`fla/layers/multiscale_retention.py:74-77`: 8
  heads, `K = 128`, `V = 256`); Qwen3-Next's gated DeltaNet layers, whose integration fla's
  `README.md:55` announces (16 query/key heads, 32 value heads, `K = V = 128`), from prefills of a
  few tokens to training batches of `2^20` tokens.

Chunk sizes 16 and 32 are not part of the setup: they are an opt-in keyword of the gated delta
rule and simple GLA (`fla/ops/gated_delta_rule/chunk.py:538-540`), which no layer or model config
passes; fla tests them only in `float32` and `float16` (`tests/ops/test_gdn.py:245-250`,
`tests/ops/test_retention.py:70-79`). Nor are `float16` or `float32` inputs.

## Checked on the H200

The GPU test, `tva-spec test spec.tvs` (Triton 3.8.0), launches the kernel directly on each
instance of the spec that is not `notest` (Lean: `inst_<name>_ok`): the instances cover fla's test
cases (`setup_test_*`, `setup_det_varlen`), Qwen3-Next's heads (`setup_qwen3next*`), fla's gated
DeltaNet defaults (`setup_gdn_default*`), the benchmark shapes (`setup_bench_*`), head dims 60 and
100 (`setup_dims_60_100*`), the `B·HV = 65535` grid (`setup_grid_edge`), RetNet and lightning
attention with `g_gamma` (`setup_retnet*`, `setup_lightning_*`), each at `BK = BV = 64` and, with a
`_bk32` or `_bk128` suffix, at 32 and 128. The two `2^20`-token instances (`setup_qwen3next_1m`,
`setup_qwen3next_1m_bk128`) are `notest`: covered in Lean only. At the port it passed on
`setup_test_g`, `setup_test_gva`, `setup_test_nog`, `setup_test_g_bk32`, `setup_dims_60_100`,
`setup_grid_edge` and `setup_retnet` among others (not `setup_det_varlen`). It checks every written
element against the `out_bound` clause and that every other byte (the sentinel around every tensor)
is unchanged. The other launches above are covered by `Inst.ok` but are not listed as instances.
