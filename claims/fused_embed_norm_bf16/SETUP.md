# Setup of `fused_embed_norm_bf16`

From vLLM v0.33.0 (commit `4ba787ec99`), `vllm/model_executor/layers/fused_embed_norm.py:86`, the kernel
`_fused_embed_norm_kernel` with its `@triton.jit` helper `_rms_norm` (`fused_embed_norm.py:31`), launched by
`fused_embed_norm` (`fused_embed_norm.py:111`), whose caller is `DeepseekV32Model.forward`
(`vllm/models/deepseek_v32/nvidia/model.py:241-262`), the input embedding of the DeepSeek V3.2 model.

## The source

`source/fused_embed_norm.py` holds:
- `_rms_norm`, the `@triton.jit` helper (lines 46-52), verbatim from `fused_embed_norm.py:30-36`: it widens a row
  and a weight to `float32`, sums the squares of the row along a tree, divides by the `tl.constexpr` `H`, adds
  `eps`, takes `tl.rsqrt`, and returns `(x * rrms) * w`;
- `_fused_embed_norm_kernel`, the `@triton.jit` kernel (lines 55-77), verbatim from `fused_embed_norm.py:85-107`:
  one program per token loads the token's id, loads that row of the table (`H` columns, padded to the power of
  two `BLOCK`), stores it to the token's row of `out`, and with `HAS_NORM` loads the weight, normalises the row
  with `_rms_norm`, rounds it to the dtype of `normed` and stores it to the token's row of `normed`;
- `fused_embed_norm`, the host (lines 80-120), verbatim from `fused_embed_norm.py:110-150`;
- `reference`, the gather and the RMSNorm in `float64`, and the test under `if __name__ == "__main__":`.

Changes from the code base (each listed with its `file:line` in the module docstring): `from
vllm.triton_utils import tl, triton` (vLLM's re-export of Triton) is written `import triton` and
`import triton.language as tl`, and the imports that only the code not copied uses (`vllm.envs`,
`get_tensor_model_parallel_world_size`, `UnquantizedEmbeddingMethod`, `VocabParallelEmbedding`) are dropped; the
module's other host code (`make_input_embedding`, `has_full_vocab_on_rank`) and its other kernel and host
(`_fused_embed_eh_norm_kernel`, `fused_embed_eh_norm`) are not copied. `reference` and the test under `__main__`
are new.

## The config

No autotuning and no heuristics. The host's own values: grid `(t,)`, one program per token, and no launch for
an empty input (`t > 0`); `H = h = embed_table.shape[1]` and `BLOCK = triton.next_power_of_2(h)`, both
`tl.constexpr`s (one compiled kernel per hidden size); `num_warps = min(32, max(4, block // 512))`;
`HAS_NORM = chain_weight is not None`; `eps` and `embed_table.stride(0)` passed as runtime scalars (the stride is
below `2^31`, so Triton passes it as an `int32`; it is the constant `1` only for `h = 1`, where Triton compiles
the same program with `1` in its place).

## The launches

`DeepseekV32Model.forward` (`model.py:250-262`) calls `fused_embed_norm` on the first pipeline rank when the
embedding table is whole on the rank (`replicated_embed`, `model.py:214`: `has_full_vocab_on_rank`, true at
tensor-parallel size 1 or with `VLLM_REPLICATE_EMBED=1`, `fused_embed_norm.py:39-82`), with
`chain_weight = self.layers[self.start_layer].input_layernorm.weight` and `eps = self.config.rms_norm_eps`. The
same `forward` serves GLM-5 (`glm_moe_dsa`, `vllm/models/deepseek_v32/__init__.py:16-21`) and Dots3Note
(`vllm/models/dots3_note/nvidia/model.py:572`, a subclass that keeps the `forward`). vLLM's test
(`tests/kernels/core/test_fused_embed_norm.py:42-58`) makes the same call. On this kernel:
- `HAS_NORM = True`: every caller passes a `chain_weight`; no caller in the code base calls `fused_embed_norm`
  without one;
- `ids`: `input_ids.view(-1)`, `int32` (vLLM's GPU model runner keeps `input_ids` as an `int32` buffer,
  `vllm/v1/worker/gpu_model_runner.py:774`, `vllm/v1/worker/gpu/input_batch.py:29`; the test passes `int32`
  ids), each a row of the table;
- `table`: the embedding's weight, `bfloat16` (the model's dtype), `[V, H]` with `V` the vocabulary padded to a
  multiple of `64` (`129280` for DeepSeek V3.2), contiguous (row stride `H`); `chain_weight`: the norm's `[H]`
  weight in the model's dtype, `bfloat16`; `out` and `normed`: fresh contiguous `[t, H]` tensors of the table's
  dtype;
- `H` the hidden size (`7168` for DeepSeek V3.2; the test uses `4096`), `BLOCK` the next power of two;
- `t` the tokens of the step: from `1` (one decoding token) to the scheduler's token budget
  (`max_num_batched_tokens`, `8192` and more for a prefill chunk);
- `eps = rms_norm_eps` (`1e-6` for DeepSeek V3.2 and in the test).

The spec covers every such launch with shapes as variables: `T` tokens (`T = 0` too: an empty grid, which writes
nothing; the host itself never launches it), any table of `V` rows with a row stride `st` below `2^31` (rows
may be padded or even overlap: the table is only read), hidden sizes `0 < H <= 2^17` (a model dimension) with
`BLOCK = next_power_of_2(H)`, and every `eps` in `[2^-100, 2^100]`. It assumes only that every id names a row
of the table (`0 <= ids[t] < V`: the kernel does not check it, and another id reads outside the table). The
gathered row is claimed bit for bit for every input; the normalised row is claimed for the tokens whose row
and weight are finite, with `|w[j]| <= 2^64` and a sum of squares of the row at most `2^125` (`rowOk`; real
embeddings and weights are far inside), and nothing is claimed about the values of `normed` for the others.
Its instances (`inst_<name>_ok`): DeepSeek V3.2's shape (vocabulary 129280, hidden 7168) on 1 and 129 tokens and
on a prefill chunk of 8192 tokens (with the table cut to 8192 rows to keep the test small), hidden 6144 with a
vocabulary of 154880 and `eps = 1e-5` on 77 tokens, vLLM's test shape (vocabulary 8192, hidden 4096, 129 tokens),
a table with padded rows (hidden 3000, row stride 3072), and the largest (`2^17`) and smallest (`1`) hidden
sizes. The other launches above (other token counts, vocabularies, `eps`, `T = 0`) are covered by `Inst.ok`
but not listed as instances.

Not covered: `HAS_NORM = False` (`fused_embed_norm` without a `chain_weight`: a gather alone, which no caller
makes), `int64` ids and tables of other dtypes (the callers use `int32` ids and `bfloat16` models), and hidden
sizes above `2^17`.

## Checked on the H200

The GPU test, `tva-spec test spec.tvs`, launches the kernel directly on each of the 8 `instance`s of the spec
(none is `notest`) and passes on all 8. It checks the `ensure` clauses `gather` and `normed_ok` on the results
and the frame (sentinel guards around every tensor, bit for bit). `normed_ok` uses at most `0.994` of its
tolerance (the `bfloat16` rounding of `normed` reaches its bound `2^-8`). Plausible wrong kernels fail it:
dividing by `BLOCK` instead of `H`, dropping the weight, gathering row `t` instead of row `ids[t]`, scaling
`rrms` by `1.0001`, and rounding `normed` toward zero.
