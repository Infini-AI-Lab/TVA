# Setup of `gemma_rmsnorm_bf16`

From SGLang (commit `297e54fd10`), `python/sglang/kernels/ops/layernorm/minimax_m3_rmsnorm.py:18-44`, the
kernel `_gemma_rmsnorm_kernel`, launched by `gemma_rmsnorm` (`minimax_m3_rmsnorm.py:97-116`), whose
caller is `GemmaRMSNorm.forward_hip` (`python/sglang/srt/layers/layernorm.py:1180-1193`): the Gemma
RMSNorm (`normalize(x) * (1 + weight)`) of MiniMax-M3 on ROCm with AITER (`layernorm.py:136-147`
imports it; `forward_hip` calls it when there is no residual).

## The source

`source/minimax_m3_rmsnorm.py` holds:
- `_gemma_rmsnorm_kernel`, the `@triton.jit` kernel (lines 45-70, with its comment on line 44),
  verbatim from `minimax_m3_rmsnorm.py:18-44`: one program per row; it loads the row through a row
  stride and a column stride and widens it to `float32`, sums the squares along a tree, divides by
  `n_cols`, adds `eps`, takes `tl.sqrt` and `1.0 /` of it (`rstd`), loads `weight` (widened to
  `float32`), and stores `x * rstd * (1.0 + w)`, rounded to the dtype of `out`, at `row * n_cols +
  cols`;
- `_num_warps` and `gemma_rmsnorm`, the host, verbatim from `minimax_m3_rmsnorm.py:89-116`;
- `reference`, the Gemma RMSNorm in `float64`, and the test under `if __name__ == "__main__":`.

Changes from the code base (each listed with its `file:line` in the module docstring): the module
docstring is replaced; the module's other kernel and its host (`_gemma_fused_add_rmsnorm_kernel`,
`gemma_fused_add_rmsnorm`, `minimax_m3_rmsnorm.py:47-86, 119-152`, the path with a residual) are
not copied. `reference` and the test under `__main__` are new.

## The config

No autotuning and no heuristics. The host's own values: grid `(m,)` with `m` the rows of
`x2 = x.reshape(-1, n)`; `BLOCK_N = triton.next_power_of_2(n)` (no upper limit in the host);
`num_warps` from `BLOCK_N` (`4` below `1024`, `8` from `1024`, `16` from `4096`); `n_cols = n`,
`x2.stride(0)`, `x2.stride(1)` and `eps` passed as runtime scalars (Triton passes an `int` below
`2^31` as an `int32`; the column stride of every caller is `1`, which Triton compiles as the
constant `1`: the kernel's only use of it, `cols * stride_col`, makes it a tensor first, so the
model's `int32` argument computes the same); `out = torch.empty((m, n), dtype=x.dtype)`,
contiguous. The kernel is written for AMD GPUs (the caller's path is ROCm only); the claim is
about the program as TVA's semantics and the device facts of the H200 give it, where the GPU test
runs it.

## The launches

`GemmaRMSNorm` (`layernorm.py:1103`) holds `weight = nn.Parameter(torch.zeros(hidden_size))`
(`layernorm.py:1110`), built under the model's dtype (`model_loader/loader.py:838`,
`set_default_torch_dtype(model_config.dtype)`): `bfloat16` for MiniMax-M3, like its activations.
With `use_gemma_norm`, MiniMax-M3 (`python/sglang/srt/models/minimax_m3.py`) uses it as:
- the decoder layer's `input_layernorm` and `post_attention_layernorm` and the final `norm`, of
  width `hidden_size` (`minimax_m3.py:1748-1753, 1883`); a call with a residual goes to the other
  kernel (`gemma_fused_add_rmsnorm`), a call without to this one, on the contiguous hidden states
  (`m` the tokens of the step);
- the per-head query and key norms, width `head_dim = 128` (`minimax_m3.py:875-876`;
  `test/registered/kernels/benchmark/attention/bench_minimax_qknorm_rope.py:20`), on
  `q.reshape(-1, head_dim).contiguous()` (`minimax_m3.py:1056-1059`): `m` the tokens times the
  heads of the rank, row stride `128`;
- the index query and key norms of the sparse-attention layers, width `idx_head_dim`
  (`minimax_m3.py:882-887`), on `idx_q.reshape(-1, idx_head_dim)` and
  `idx_k.reshape(-1, idx_head_dim)` (`minimax_m3.py:1098-1099`, no `.contiguous()`): a column slice
  of the fused index projection, so `x2` is a view whose row stride is the projection's width
  (wider than the row) and whose column stride is `1` (a slice of several heads is copied by
  `reshape`, and is then contiguous).

`eps` is the config's `rms_norm_eps` (the kernel benchmark uses `1e-6`). `m` is the tokens of the
step (from `1` for one decoding token to the scheduler's chunk, `chunked_prefill_size`, `2048` to
`16384` by default, `arg_groups/memory_hook.py:95-177`), times the heads for the per-head norms.

The spec covers every such launch with shapes as variables: `M` rows (`M = 0` too: an empty grid
writes nothing), any row length `1 <= N <= 2^17`, `BN = next_power_of_2(N)`, any row stride `sx`
and column stride `sc` of the input, every `eps` in `[2^-100, 2^100]`, under three limits of the
kernel's `int32` index arithmetic: `row * stride_row`, `cols * stride_col` and
`row * n_cols + cols` do not wrap (`(M - 1) * sx < 2^31`, `(N - 1) * sc < 2^31`,
`M * N <= 2^31`). Its instances (`inst_<name>_ok`): a hidden-size norm (widths `3072` and `6144`)
on 1, 256 and 8192 tokens; the per-head query norm on 1 and 4096 tokens (8 heads of 128 per rank);
the index key's norm on a column slice (row stride `256`); the shortest (`N = 1`) and the longest
(`N = 2^17`) rows; and a view with a column stride `3` and a row stride `3001` (no caller passes
one; the kernel reads it). The other launches above are covered by `Inst.ok` but not listed as
instances.

Not covered: a step whose rows hold more than `2^31` elements (`M * N > 2^31`: more than about
`350000` tokens of hidden size `6144` in one call, or a per-head norm whose tokens times
`q_size` exceed `2^31`), where the kernel's `int32` offsets wrap; SGLang's chunked prefill keeps a
step's tokens to its chunk size, far below. Inputs of other dtypes (`float16` models, a `float32`
weight) are not covered: SGLang builds the weight in the model's dtype and MiniMax-M3 runs
`bfloat16`. The spec assumes finite inputs, `|weight[j]| <= 2^64` and a sum of squares per row at
most `2^125`: real activations and weights are far inside.

## Checked on the H200

The GPU test, `tva-spec test spec.tvs`, launches the kernel directly on each of the 9 `instance`s
of the spec (none is `notest`) and passes on all 9. It checks the `ensure` clause `out_ok` on the
results and the frame (sentinel guards around every tensor and in the gaps of the strided input,
bit for bit). `out_ok` uses at most `0.994` of its tolerance (the `bfloat16` rounding of `out`
reaches its bound `2^-8`). Plausible wrong kernels fail it: dividing by `BLOCK_N` instead of
`n_cols`, a weight `w` instead of `1 + w`, scaling `rstd` by `1.0001`, rounding `out` toward zero,
and ignoring the column stride (which fails on the strided instance).
