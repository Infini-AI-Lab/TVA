# Setup of `dcp_local_seq_lens_i32`

From vLLM v0.33.0 (commit `4ba787ec99`), `vllm/v1/worker/gpu/cp_utils.py:38`
`_dcp_local_seq_lens_kernel`, launched by `prepare_dcp_local_seq_lens` (`cp_utils.py:8`), which the
GPU model runner and its helpers call whenever decode context parallelism (DCP) is on.

## The source

`source/cp_utils.py` holds:
- `prepare_dcp_local_seq_lens`, the host (`cp_utils.py:8-34`), verbatim;
- `_dcp_local_seq_lens_kernel`, the kernel, with its decorator `@triton.jit` (`cp_utils.py:37-63`),
  verbatim: one program per block of 128 entries computes, for each request below `num_reqs`, how
  many of its `seq_lens` tokens live on rank `dcp_rank` (the KV cache is dealt round-robin to
  `dcp_size` ranks in runs of `cp_interleave` tokens), and `0` for the entries from `num_reqs` to
  `max_num_reqs`.

Changes from the code base: vLLM's `from vllm.triton_utils import tl, triton` is `import triton`
and `import triton.language as tl`; a module docstring is added; the `@triton.jit` helper
`cp_local_slot` (`cp_utils.py:66-84`), which the kernel does not call, is not copied. The module
docstring lists the changes.

## The config

No autotuning and no heuristics. The host's launch: grid `(cdiv(max_num_reqs, 128),)` with
`max_num_reqs = dcp_local_seq_lens.shape[0]`, `BLOCK_SIZE = 128`, the five integers `dcp_size`,
`dcp_rank`, `cp_interleave`, `num_reqs`, `max_num_reqs` as runtime `int32` arguments; launch options
Triton's defaults (`num_warps = 4`, `num_stages = 3`). Triton compiles an integer argument equal to
`1` as the constant `1` (`dcp_rank = 1`, the default `cp_interleave = 1`, a single request or
slot); every use of these arguments is `int32` arithmetic with a tensor or with another of them,
which gives the same values with the constant, so the claim's `int32` model covers those launches.

The load of `seq_lens` is masked by `num_reqs` and has no `other`: a lane past `num_reqs` reads
nothing and holds an unspecified `int32` (in the library, any value: the load's `pick`). The kernel
divides it by `dcp_size * cp_interleave` (defined for every value, the divisor being positive) and
then replaces the lane's result by `0` with `tl.where`, so the claim holds whatever it holds.

## The launches

`prepare_dcp_local_seq_lens` asserts `dcp_size > 1`. Its callers pass vLLM's persistent `int32`
buffers (`vllm/v1/worker/gpu/input_batch.py:35-39`: `seq_lens` and `dcp_local_seq_lens`, both
`[max_num_reqs]`), `dcp_size` the decode-context-parallel size, `dcp_rank` the rank in its DCP
group, and `cp_interleave` the configured `cp_kv_cache_interleave_size` (default `1`; at most the KV
block size, which it divides, `vllm/config/parallel.py:423-433`):
- the model runner's input preparation (`vllm/v1/worker/gpu/model_runner.py:1928`):
  `input_batch.seq_lens` (`seq_lens[:num_reqs]` of the buffer) and the batch's `num_reqs`;
- the dummy batches of capture and profiling (`vllm/v1/worker/gpu/cudagraph_utils.py:865`);
- micro-batching (`vllm/v1/worker/gpu/ubatch_utils.py:153`): each micro-batch's own `int32`
  `seq_lens` and `dcp_local_seq_lens` buffers (`ubatch_utils.py:317-326`, `[max_num_reqs]`), with the
  micro-batch's requests;
- speculative decoding (`vllm/v1/worker/gpu/spec_decode/speculator.py:374`, `:597`): the drafter's
  own `InputBuffers` (`speculator.py:149`), the whole `seq_lens` buffer, and the batch's `num_reqs`.

Sizes: `num_reqs ≤ max_num_reqs = max_num_seqs` (vLLM's default 256 or 1024, up to thousands),
`dcp_size` a divisor of the tensor-parallel size, or with prefill context parallelism its size or
the TP · PCP size (`vllm/config/parallel.py:594-607`; 2 to 16 in practice), `cp_interleave` from `1` to
the block size (16, 64, 128, ...), lengths up to the model's context (`max_model_len`).

The claim covers these with shapes as variables (`Inst.ok`): any `max_num_reqs` and `num_reqs`
(including `num_reqs = 0` and `num_reqs > max_num_reqs`), any `1 ≤ dcp_size` and `1 ≤ cp_interleave`
whose `int32` product does not wrap, any rank below `dcp_size`, and any nonnegative `int32`
lengths. Its two kernel limits are the product `dcp_size * cp_interleave < 2^31` and
`max_num_reqs + 128 ≤ 2^31` (the last program's `int32` offsets). The spec's instances
(`inst_<name>_ok` in `Claim.lean`):

| instance | `max_num_reqs` | `num_reqs` | `dcp_size` | `dcp_rank` | `cp_interleave` |
|---|---|---|---|---|---|
| `setup_decode_dcp2_rank0` | 256 | 8 | 2 | 0 | 1 |
| `setup_decode_dcp2_rank1` | 256 | 37 | 2 | 1 | 1 |
| `setup_dcp4_i16` | 1024 | 1000 | 4 | 3 | 16 |
| `setup_dcp8_i64` | 1024 | 513 | 8 | 5 | 64 |
| `setup_full_batch` | 128 | 128 | 2 | 0 | 1 |
| `setup_one_request` | 1 | 1 | 2 | 1 | 1 |
| `setup_capture_empty` | 512 | 0 | 2 | 0 | 1 |
| `setup_long_context` | 256 | 3 | 4 | 2 | 128 |
| `setup_serving_max` | 8192 | 8191 | 8 | 7 | 1 |

Not covered: negative lengths (no caller makes one: a length counts tokens; the kernel's truncating
`//` and `%` would not give the count there).

## Checked on the GPU

The GPU test `tva-spec test spec.tvs` launches `_dcp_local_seq_lens_kernel` directly on the nine
instances above (lengths random in `[0, max(2^22 / num_reqs, 64))`, so up to `2^20` tokens in the
small batches), with the output in a sentinel-filled storage, and passes on all nine. It checks
`local_len` (each request's count, computed by summing over its tokens) and `pad` on every output
element, and that every input and every guard is unchanged.
