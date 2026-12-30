# Setup of `masked_topk_sum_bf16`

From vLLM v0.33.0 (commit `4ba787ec99`),
`vllm/model_executor/layers/fused_moe/experts/gpt_oss_triton_kernels_moe.py:982`, the kernel
`_masked_topk_sum_kernel`, launched by `masked_moe_sum` (lines 1004-1014), which
`UnfusedOAITritonExperts.apply` calls after the down GEMM (line 1502,
`masked_moe_sum(intermediate_cache3.view(-1, topk, K), topk_ids, output)`).

## The source

`source/masked_moe_sum.py` holds:
- `_masked_topk_sum_kernel` (lines 42-62), the `@triton.jit` kernel, verbatim from the source's lines 981-1001:
  one program per token and block of `BLOCK_K = 1024` hidden columns; it walks the token's `topk` slots
  (`tl.static_range(topk)`, unrolled at compile time), loads each slot's expert id, and for a slot whose id is
  not negative loads the slot's row on its columns, widens it to `float32` and adds it to a `float32`
  accumulator that starts at zero; it stores the accumulator rounded to the output's dtype, masking the columns
  past `K`. A slot with a negative id is skipped: its row (which the down GEMM never wrote) is not read;
- `masked_moe_sum` (lines 65-77), the host, verbatim from the source's lines 1004-1014;
- `reference` (the sum of the valid slots in `float64`) and a small test under `if __name__ == "__main__":`.

The changes from vLLM's source (the module docstring lists each with its line): the import
`from vllm.triton_utils import tl, triton` (line 33) becomes `import triton` and `import triton.language as tl`
(vLLM's module re-exports Triton's); the rest of the file (the other kernels, the routing helpers, the expert
classes) is not copied; `reference` and the test are new. The kernel and its host are unchanged.

## The config

No autotuning and no heuristics: the host launches the kernel directly on the grid `(M, cdiv(K, 1024))` with
`K`, `topk` (a `tl.constexpr`) and `BLOCK_K = 1024`, and no launch option (Triton's defaults: `num_warps = 4`,
`num_stages = 3`, `enable_fp_fusion = True`, `debug = False`).

## The launches

The source makes one launch per call of `UnfusedOAITritonExperts.apply` on its `triton_kernels` path other than
`3.8` (the MXFP4 MoE backend `TRITON_UNFUSED`: chosen with `moe_backend="triton_unfused"`, and the fallback
for DeepSeek-V4 on ROCm), with shapes as variables:
- `inp`: `intermediate_cache3.view(-1, topk, K)`, `[M, topk, K]`, `bfloat16` (the activations are `bfloat16`,
  `apply` asserts it, and the workspace has their dtype), contiguous (a view of the start of the contiguous
  workspace `workspace2`); a slot the router marked `-1`, or one routed to an expert of another
  expert-parallel rank, is never written by the down GEMM and holds whatever the workspace held (NaN,
  infinities, stale values);
- `ids`: `topk_ids`, `[M, topk]`, contiguous; `int32` from vLLM's routers (their default `indices_type`), or
  `int64` when an expert map is given (`remap_topk_to_local`'s default `out_dtype`, which maps non-local and
  invalid slots to `-1`); any values in the claim (every negative id is skipped);
- `out`: `output`, `[M, K]`, `bfloat16`, contiguous (the modular kernel's output buffer; the source notes it
  may lie in `workspace13`, never in `workspace2`, which holds `inp`); disjoint from `inp` and `ids`;
- `M`: the batch's tokens (`hidden_states.shape[0]`, at most `2^22` in the claim), `0` included (an empty grid);
- `K`: the model's hidden size (`2880` for gpt-oss-20b and gpt-oss-120b; at most `2^17` in the claim), a
  runtime `int32` argument (`K = 1` would be specialised to a constant by Triton: covered, the model treats it
  as the `int32` `1`);
- `topk`: the model's experts per token (`topk_ids.size(1)`).

The claim covers `topk` in `{1, 2, 3, 4, 6, 8, 10}`: `4` for gpt-oss (the MXFP4 model this backend is written
for), and the counts of the other MoE models an MXFP4 checkpoint may use it with (`1`: Llama-4; `2`: Mixtral;
`3`: Step-3; `6`: DeepSeek-V2-Lite; `8`: DeepSeek-V3, Kimi-K2, Qwen3-MoE, Ling; `10`:
Qwen3-Next). `topk` is a `tl.constexpr` that bounds a `tl.static_range`: Triton compiles one program per value,
unrolling the loop, and TVA's translator unrolls it only at a known `topk`, so the spec lists the values (one
translated signature each, for each `ids` dtype: 14 signatures). A launch with another count (`5`, `7`, `9`,
`12`, `16`, ...) is not covered.

The spec's instances (each proved covered, `inst_<name>_ok`, and run by the GPU test): gpt-oss's `K = 2880`
with `topk = 4` at `M = 1`, `37` (`int64` ids) and `4096` (`gptoss_m1`, `gptoss_m37_i64`, `gptoss_m4096`), the
empty grid (`empty`), every other listed `topk` once with a model's hidden size or a size that is not a multiple
of `1024` (`top1` ... `top10`, both ids dtypes), and `K = 1` (`k1`).

## Checked on the H200

The GPU test, `tva-spec test spec.tvs`, launches the kernel directly on each of the 11 instances, with expert
ids in `[0, 128)`, `-1` for a fifth of the slots, other negative ids, and a tenth of the tokens with no valid
slot; the valid slots' inputs are normal values scaled by `2^-20` to `2^20` (sums with cancellation), the
skipped slots' inputs NaN, infinities, `3e38` or ordinary values. It checks `sum` (the tightest bound used
`0.996` of `tol`: the `bfloat16` rounding of the result, which `tol` charges in full) and `empty` bit for bit up
to NaN payload, and the frame (sentinel guards around every tensor, every byte outside `out` unchanged). A
kernel that reads the skipped slots, or rounds the accumulator to `bfloat16` after every slot, fails it.
