# Setup of `dequant_group_fp8_bf16`

From SGLang (commit `297e54fd10`), `python/sglang/srt/layers/dp_attention.py:788`, the kernel
`_dequant_per_token_group_fp8_kernel`, launched by `_dp_gather_via_all_gatherv_fp8` (lines 858-892), the fp8
branch of the variable-length DP-attention gather `_dp_gather_via_all_gatherv` (lines 963-969).

## The source

`source/dp_attention_fp8.py` holds:
- `_dequant_per_token_group_fp8_kernel` (lines 54-73), the `@triton.jit` kernel, verbatim from the source's
  lines 788-807: one program per row of the global buffer; it walks the row in blocks of `BLOCK = 2048`
  columns (`tl.static_range(0, HIDDEN, BLOCK)`, unrolled at compile time), loads the fp8 payload and the
  row's `float32` scale of each group of `GROUP = 128` columns, multiplies them in `float32` and stores the
  product rounded to `bfloat16`, masking the columns past `HIDDEN` of the last block;
- `dequant_per_token_group_fp8` (lines 77-93), the host: the launch of `_dp_gather_via_all_gatherv_fp8`, with
  the fp8-path conditions of `_dp_gather_via_all_gatherv` as asserts;
- a small test under `if __name__ == "__main__":` (quantize random rows per group of `128`, dequantize, compare
  with PyTorch).

The changes from SGLang's source, all on the host (the module docstring lists each with its line): the SGLang
imports are removed; the constant `_DP_GATHER_FP8_GROUP` (line 762) is the literal `128`; the host keeps only
the kernel's launch: the quantization of the local rows (`sglang_per_token_group_quant_fp8`, another kernel),
the grow-only gather buffers (`_get_dp_gather_fp8_bufs`) and the two NCCL `all_gatherv` calls that fill them are
not copied, so `dequant_per_token_group_fp8` takes the gathered payload `gq` (`uint8`) and scales `gs` as
arguments; the conditions of the fp8 branch (`global_tokens` is `bfloat16`, its last dimension a multiple of
`128`) are asserts, and the environment switch `SGLANG_ENABLE_DP_GATHER_FP8` is not read. The kernel is
unchanged.

## The config

No autotuning and no heuristics: the host launches the kernel directly on the grid `(rows,)` with
`HIDDEN = hidden`, `NGROUPS = hidden // 128`, `GROUP = 128`, `BLOCK = 2048` and no launch option (Triton's
defaults: `num_warps = 4`, `num_stages = 3`, `enable_fp_fusion = True`, `debug = False`).

## The launches

The source makes one launch per fp8 DP gather (SGLang's server with `SGLANG_DP_USE_GATHERV` and
`SGLANG_ENABLE_DP_GATHER_FP8`, attention data parallelism with `attn_tp_size == 1`, a prefill batch under
`SUM_LEN` padding), with shapes as variables:
- `q`: the gathered payload `gq.view(torch.float8_e4m3fn)`, `[rows, hidden]`, contiguous (the first `rows` rows
  of a contiguous grow-only `uint8` buffer `[≥ rows, hidden]`); any `float8e4nv` values (the quantizer's
  outputs, within `±448`, or NaN for a NaN input);
- `s`: the gathered scales `gs`, `float32`, `[rows, hidden // 128]`, contiguous (the first `rows` rows of a
  contiguous buffer); positive in practice (`max(amax / 448, 1e-10)`), any values in the claim;
- `out`: `global_tokens`, the global DP buffer, `bfloat16`, `[rows, hidden]`, a fresh contiguous `torch.empty`
  (`_DpGatheredBufferWrapper.get_global_dp_buffer`); disjoint from `q` and `s`;
- `rows = sum(sizes)`, the tokens of the batch summed over the DP ranks (up to a few times
  `chunked_prefill_size` per rank: at most `2^22` in the claim), `0` included (an empty grid);
- `hidden`: the model's hidden size, a multiple of `128` (otherwise the host takes the `bfloat16` gather).

The claim covers `hidden` in `{2048, 2560, 3072, 3584, 4096, 5120, 6144, 7168, 8192}`, the hidden sizes of the
MoE models SGLang serves with DP attention (`2048`: Qwen3-30B-A3B, DeepSeek-V2-Lite; `4096`: Qwen3-235B-A22B,
GLM-4.5-Air, Mixtral-8x7B; `5120`: DeepSeek-V2, GLM-4.5, Llama-4; `6144`: Qwen3-Coder-480B, Mixtral-8x22B;
`7168`: DeepSeek-V3/R1, Kimi-K2; and the others). `HIDDEN` is a `tl.constexpr` that bounds a
`tl.static_range`: Triton compiles one program per value, unrolling the loop, and TVA's translator unrolls it
only at a known `HIDDEN`, so the spec lists the values (one translated signature each). A launch with another
multiple of `128` (a model with hidden size `1024`, `1536`, `2880`... below `2048` or above `8192`, or between the
listed sizes) is not covered.

The spec's instances (each proved covered, `inst_<name>_ok`, and run by the GPU test): every listed `hidden`
at least once, with `rows` from `0` to `4096` (`setup_dsv3_r1`, `setup_dsv3_r300`, `setup_dsv3_r4096`,
`setup_empty`, `setup_h2048` ... `setup_h8192`).

## Checked on the H200

The GPU test, `tva-spec test spec.tvs`, launches the kernel directly on each of the 12 instances, with
`float8e4nv` payloads across the format's range (subnormals, values rounding to `0`, the largest values, NaN)
and scales that include zeros, a negative scale, infinities, NaN, `float32` subnormals and values whose
product overflows `bfloat16` or falls below its subnormals. It checks `deq` bit for bit up to NaN payload and
the frame (sentinel guards around every tensor, every byte outside `out` unchanged).
