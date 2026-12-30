# Setup of `get_last_loc_i32`

From SGLang v0.5.23 (commit `297e54fd10`), `python/sglang/kernels/ops/memory/common.py:121`, the
kernel `get_last_loc_kernel`, launched by `get_last_loc_triton` (`common.py:144-163`), which the
dispatcher `get_last_loc` (`python/sglang/srt/mem_cache/allocation.py:108-137`) picks on CUDA when
neither attention backend is `ascend` or `torch_native` (on HIP and NPU it picks the other kernel
of the file, `_get_last_loc_safe_kernel`).

## The source

`source/get_last_loc.py` holds:
- `get_last_loc_kernel`, the `@triton.jit` kernel, verbatim (`common.py:120-141`): program `p`
  serves the requests `p * 256 ... p * 256 + 255` below `num_tokens`; it loads their
  `prefix_lens` and `req_pool_indices`, gathers `req_to_token[req_pool_indices[j] * stride +
  prefix_lens[j] - 1]` for the requests with `prefix_lens[j] > 0` (`-1` for the others) and stores
  the result;
- `get_last_loc_triton`, the host function, verbatim (`common.py:144-163`);
- `get_last_loc_torch`, the code base's PyTorch version of the same function, copied from
  `allocation.py:140-149` as a reference;
- the test under `if __name__ == "__main__":`.

Changes from the code base: none to the kernel or the host. The module's other kernels and hosts
(`write_req_to_token_pool_triton`, `_get_last_loc_safe_kernel`, `get_last_loc_triton_safe`,
`common.py:8-117`) are left out; the reference and the test are added. The source's module
docstring lists the changes with their lines.

## The config

No autotuning and no heuristics in the source. The host's launch: grid
`(cdiv(num_tokens, 256),)`, `num_tokens = prefix_lens_tensor.shape[0]` and
`req_to_token.stride(0)` as runtime integers (both below `2^31`, so `int32`; a `num_tokens` of
`1` is specialised by Triton to the constant `1`, which the model's `int32` argument covers: its
one use is the comparison `offset < num_tokens`), `BLOCK_SIZE = 256` (passed positionally, a
`tl.constexpr`), and `result = torch.empty_like(prefix_lens_tensor)`, so `result` has the dtype of
`prefix_lens_tensor` (`int64` results are written from the gathered `int32` entries by the store's
implicit widening). The launch passes no option: Triton 3.8.0's defaults, `num_warps = 4`,
`num_stages = 3`.

## The launches

The callers of the source's host:
- `alloc_for_spec_decode` (`allocation.py:780-830`; the call at `:797`), when the KV pool's page
  size is above `1`, on `req_to_token_pool.req_to_token`, the batch's `req_pool_indices` and the
  current KV lengths `cur_kv_lens`; it is called by the speculative-decoding workers:
  `srt/speculative/eagle_utils.py:910` (`cur_kv_lens` `int32`, `:876`),
  `srt/speculative/dflash_info_v2.py:197` (an `int32` buffer, `:95-98`) and
  `srt/speculative/uno_info.py:167` (`int32`, `:146-160`);
- the code base's benchmark, `benchmark/kernels/scheduler_batch/benchmark_get_last_loc_triton.py`:
  its test (`:68-91`: a `4097 x 6148` table, 20 requests, `int64` lengths drawn from
  `[-3074, 6148)`) and its timing launches (`:110-123`: a `2048 x 16384` table, batches of 1 to
  1024 requests, `int64` lengths).

In every launch `req_to_token` is the `int32` table `[size + 1, max_context_len]`, contiguous
(`srt/mem_cache/memory_pool.py:402-407`; its row stride is `max_context_len`), and
`req_pool_indices` is `int64` (`allocation.py:408-411`, `srt/managers/schedule_batch.py:3609`).

The claim covers these launches with shapes as variables: any `num_tokens` and row stride below
`2^31` (the generated `num_tokens_int32`, `req_to_token_stride_int32`: the host passes them as
`int32`; no other `require`), a flat table of `table_len` elements with any row stride,
`prefix_lens` and `result` both `int32` or both `int64` (`dL`), and the empty batch (an empty
grid). The one `assume`, `last_in_table`, asks only of a request with `prefix_lens[j] > 0` that its
row is nonnegative and its last cached position lies in the table; a request with
`prefix_lens[j] <= 0` (the benchmark's negative lengths) may hold any row. The spec's instances,
each proved covered (`inst_<name>_ok`) and run by the GPU test:
- `setup_bs1_i32`, `setup_bs37_i32`, `setup_bs256_i32`, `setup_bs257_i32`, `setup_long_i32`,
  `setup_bs8192_i32`: the speculative-decoding launches (`int32` lengths): 1 request (the
  constant-`1` specialisation), 37, one full block of 256, a full block and one more, 64 requests
  of 128K-token rows, and 8192 requests (32 blocks), on pools from `64 x 4096` to `8193 x 32768`;
- `setup_bench_i64`: the benchmark's test (`4097 x 6148`, 20 requests, `int64`);
- `setup_bench1024_i64`, `setup_bs1_i64`: the benchmark's largest and smallest batch on the test's
  table; `setup_benchperf_i64`: its timing launch at 1024 requests on `2048 x 16384`.

The launches not listed as instances are the other batch sizes of the same callers, covered by
the same conditions; the empty batch is covered but not run (no program).

## Checked on the H200

The GPU test, `tva-spec test spec.tvs`, launches the kernel directly on each of the 10 instances
(none is `notest`) and checks `last_loc` on the results and the frame (sentinel guards around
every tensor). Its data mixes requests with a valid row and a length in `[-2, stride]` (small
lengths often) with requests holding an arbitrary row (any `int64` value) and a length `<= 0`.
