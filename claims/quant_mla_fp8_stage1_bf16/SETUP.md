# Setup of `quant_mla_fp8_stage1_bf16`

From SGLang (commit `297e54fd10`), `python/sglang/kernels/ops/quantization/fp8_kernel.py:775`, the kernel
`_per_tensor_quant_mla_fp8_stage1`, launched by `per_tensor_quant_mla_fp8` (lines 828-872), the per-tensor fp8
quantization of the activations of DeepSeek's absorbed multi-head latent attention.

## The source

`source/fp8_mla_stage1.py` holds:
- `_per_tensor_quant_mla_fp8_stage1` (lines 51-71), the `@triton.jit` kernel, verbatim from the source's lines
  775-795: one program per row `(seq, head)` of `x` (`[num_head, num_seq, head_size]`); it loads the row (`other=0.0`
  past `head_size`), widens it to `float32`, takes the largest `|x|` (`tl.max(tl.abs(x))`), at least `eps`
  (`tl.maximum`), divides it by `fp8_max` and folds the quotient into the one-element scale with
  `tl.atomic_max(x_s_ptr, ...)`;
- `per_tensor_quant_mla_fp8_stage1` (lines 74-100), the host: the asserts and the first launch of
  `per_tensor_quant_mla_fp8`;
- a small test under `if __name__ == "__main__":` (the scale of `q_nope.transpose(0, 1)` against PyTorch's
  `amax`).

The changes from SGLang's source, all on the host (the module docstring lists each with its line): the SGLang
imports, the platform switches and the other module-level definitions are removed; the module-level `fp8_max`
(`torch.finfo(torch.float8_e4m3fn).max = 448.0` on CUDA, lines 102-108) is the host's default argument
`fp8_max=448.0`; the host keeps the asserts and the first launch with the same arguments, grid and block size, and
does not allocate `x_q` (line 842) or make the second launch (`_per_tensor_quant_mla_fp8_stage2`, lines 858-870,
another kernel, which divides by the scale and converts to fp8); it returns `x_s_out`. The kernel is unchanged.

## The config

No autotuning and no heuristics: the host launches the kernel directly on the grid `(num_seq, num_head)` with
`BLOCK_SIZE = triton.next_power_of_2(head_size)`, the runtime scalars `head_size`, `x.stride(0)`, `x.stride(1)`,
`eps` (default `1e-12`) and `fp8_max` (`448.0`), and no launch option (Triton's defaults: `num_warps = 4`,
`num_stages = 3`, `enable_fp_fusion = True`, `debug = False`).

## The launches

`per_tensor_quant_mla_fp8(x, x_s_out)` is called with a fresh zero scale (`torch.zeros((1,), float32)`, or one
element of a zeroed `BumpAllocator` buffer, `srt/utils/common.py:3970-3979`) and a `bfloat16` `x`, before an fp8
batched GEMM against fp8 weights:
- `srt/models/deepseek_common/attention_forward_methods/forward_mla.py:570`: `x = q_nope.transpose(0, 1)`,
  `[num_local_heads, tokens, qk_nope_head_dim]`, a view of `q` `[tokens, heads, qk_nope_head_dim +
  qk_rope_head_dim]` (DeepSeek-V2/V3/R1: `128 + 64`, strides `(192, heads · 192, 1)`);
- the same file, line 897: `x = attn_output.transpose(0, 1)`, `[num_local_heads, tokens, kv_lora_rank]`
  (`kv_lora_rank = 512`, strides `(512, heads · 512, 1)`);
- `srt/models/sarvam_moe.py:618` (`_maybe_fp8_bmm`): the same two activations of Sarvam's MLA.

`num_local_heads` is `128` over the tensor-parallel size (`128`, `64`, `32`, `16`, `8`; `16` for
DeepSeek-V2-Lite); `tokens` is a batch's tokens (decode: the batch size; prefill: up to the chunked-prefill size),
`0` included (an empty grid). Every `x` has last stride `1` (the kernel reads `head_size` consecutive elements per
row and never reads `x.stride(2)`).

The claim covers all of these with the shapes and strides as variables: any `H`, `S ≤ 2^22`, `D ≤ BLOCK_SIZE`
(`BLOCK_SIZE` a power of two, at most `2^20`), `int32` strides with the row offsets in `int32`, any positive
`float32` `eps` and any `fp8_max ≥ 4`, finite `bfloat16` inputs and any finite initial scale. The spec's instances
(each proved covered, `inst_<name>_ok`, and run by the GPU test): DeepSeek-V3 at TP 8 (`q_nope` with 1 and 300
tokens, `attn_output` with 64 tokens), at TP 1 (`q_nope` with 4096 tokens, `attn_output` with 1024),
DeepSeek-V2-Lite (`q_nope`, 33 tokens), a contiguous `[3, 5, 100]` tensor (a masked tail), an all-zero tensor (the
scale is `eps / 448`), and the empty grid.

Not covered:
- a view spanning more than `2^31` elements (`(H - 1)·x.stride(0) + (S - 1)·x.stride(1) ≥ 2^31`): the kernel's
  `int32` offset `head_id * x_stride_h + seq_id * x_stride_s` wraps there (a kernel limit; the callers' batches,
  at most a chunked prefill of `heads × tokens × 512` elements, stay far below);
- a non-finite input or initial scale (an infinite `|x|` gives an infinite quotient, about which the division's
  accuracy fact says nothing);
- `srt/models/deepseek_common/attention_forward_methods/forward_mla_fused_rope_rocm.py:80, 213`: the ROCm path,
  outside the H200 target (these calls also pass a `dtype=` keyword that `per_tensor_quant_mla_fp8` does not
  take).

## Checked on the H200

The GPU test, `tva-spec test spec.tvs`, launches the kernel directly on each of the 9 instances, with inputs across
several binades (normal values times `2^-6 .. 2^6`), an all-zero tensor, and initial scales of `0` (as the callers
pass it) and of values above and below the rows' quotients (`1.5`, `2^-45`, `-3`). It checks `scale` (the
tightest bound used at most `0.33` of its tolerance) and the frame (sentinel guards around every tensor, every byte
outside `xs` unchanged). Kernels that drop the `tl.abs`, the `eps`, or replace `tl.atomic_max` by `tl.atomic_add`
fail it.
