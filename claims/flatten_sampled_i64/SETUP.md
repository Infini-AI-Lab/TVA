# Setup of `flatten_sampled_i64`

From vLLM v0.33.0 (commit `4ba787ec99`), `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py:58`, the
kernel `_flatten_sampled_kernel`, launched by `RejectionSampler._get_logprobs_tensors`
(`rejection_sampler.py:183`), whose one caller is `RejectionSampler._verify_in_chunks`
(`rejection_sampler.py:361`), once per verification chunk of a speculative-decoding step that returns
logprobs.

## The source

`source/flatten_sampled.py` holds:
- `_flatten_sampled_kernel`, the `@triton.jit` kernel, verbatim (`rejection_sampler.py:57-74`): one
  program per request loads the request's first logits row `cu_num_logits[r]` and its count
  `num_sampled[r]`, and copies, with a runtime loop of `num_sampled[r]` trips, element `i` of row `r` of
  `sampled` to `flat_sampled[cu_num_logits[r] + i]`;
- `flatten_sampled`, the host: the part of `_get_logprobs_tensors` that computes `flat_sampled`
  (`rejection_sampler.py:195-207`), with the same allocation, grid, arguments and `num_warps=1`;
- `reference` (exact, on the CPU) and `make_batch`, test helpers;
- the test under `if __name__ == "__main__":`.

Changes from the code base: none to the kernel. `from vllm.triton_utils import tl, triton` (vLLM's
re-export of Triton, `rejection_sampler.py:11`) is written `import triton` and `import triton.language as
tl`. The host is the `flat_sampled` part of the method `_get_logprobs_tensors`: it takes `num_logits`
(vLLM: `logits.shape[0]`, line 196) instead of the logits; the method's early return without logprobs
(lines 192-193) and its call of `compute_topk_scores` (which reads `flat_sampled`, lines 208-224) are
dropped, with the class `RejectionSampler`, the file's other kernel (`_gather_draft_sampled_kernel`) and
functions, and the imports only they use. The module docstring lists the changes with their source lines.

## The config

No autotuning and no heuristics. The launch the host makes: grid `(num_reqs,)` with `num_reqs =
cu_num_logits.shape[0] - 1`; `sampled_stride = sampled.stride(0)`, a runtime integer (an `int32`;
the value `1`, which Triton would compile as a constant, does not occur: the row length is
`num_speculative_steps + 1 >= 2`); launch option `num_warps=1` (others Triton's defaults). The kernel
has no `tl.constexpr` parameter and no block value.

## The launches

`_verify_in_chunks` (`rejection_sampler.py:298-414`) splits the batch into chunks of whole requests
(`_iter_request_chunks`, one chunk when the logits fit `MAX_CHUNK_BYTES`) and for each chunk calls
`rejection_sample` (`rejection_sampler_utils.py:1085`) and then `_get_logprobs_tensors` with:
- `sampled`: `[num_reqs, num_speculative_steps + 1]`, `int64`, contiguous, fresh from
  `rejection_sample` (`rejection_sampler_utils.py:1300-1302`), so `sampled.stride(0) =
  num_speculative_steps + 1`; `num_speculative_tokens >= 1` (`vllm/config/speculative.py:1967`);
- `num_sampled`: `[num_reqs]`, `int32` (`rejection_sampler_utils.py:1303`): the accepted drafts of the
  request, plus one for the resampled or bonus token (`_insert_resampled_kernel`,
  `rejection_sampler_utils.py:1041-1048`), so `1 <= num_sampled[r] <= cu_num_logits[r + 1] -
  cu_num_logits[r] <= num_speculative_steps + 1`;
- `cu_num_logits`: `[num_reqs + 1]`, `int32`: the chunk's slice of the batch's running sums minus its
  first entry (`input_batch.cu_num_logits[start : end + 1] - lo`, line 346), so `0` then the running sums
  of the requests' logits rows, `1 + ` the request's drafts each (`vllm/v1/worker/gpu/model_runner.py:
  1414-1441`; `0, 1, ..., num_reqs` without drafts). With adaptive verification the running sums are
  recomputed on the device from the admitted draft counts
  (`vllm/v1/worker/gpu/spec_decode/adaptive_verification.py:456-461`, an `int32` buffer) and the batch is
  one chunk;
- `num_logits`: the chunk's logits rows (`logits[lo:hi].shape[0]`), the last running sum (at least it
  with adaptive verification); `flat_sampled` is allocated fresh with `torch.zeros` (`int64`, the dtype
  of `sampled`).

The spec covers these with shapes as variables: `B = num_reqs` up to `8192`, `stride =
sampled.stride(0)`, `L = num_logits`; any `int64` tokens; any initial `flat_sampled` (the host's zeros
included); its `assume`s are what the launches above satisfy (running sums from a nonnegative start that
do not decrease and end inside `flat_sampled`; `num_sampled[r]` at most the request's logits rows and at
most `stride`; a count `<= 0`, which no caller passes, copies nothing). The one `require` beyond the batch
size is a kernel limit: the `int32` product `req_idx * sampled_stride` must not wrap,
`(B - 1) * stride < 2^31`, far above the real `B <= 8192` with `stride = num_speculative_steps + 1`.

Sizes in the code base: `num_speculative_tokens` typically `1` (MTP), `3` to `7` (EAGLE), `8` or more
(n-gram); `num_reqs` up to `max_num_seqs` (256 to 1024 by default).
The spec's instances (`inst_<name>_ok`): `setup_single` (one request, `stride = 2`), `setup_mtp1` (8
requests, `stride = 2`), `setup_eagle3` (64, `4`), `setup_eagle7` (256, `8`), `setup_ngram8` (1024,
`9`), `setup_spec128` (37, `129`), `setup_b8192` (8192, `9`) and `setup_empty` (`num_reqs = 0`, a
launch with an empty grid, which the host does not make in a step with requests). Other launches
(other strides, chunks of a split batch, `num_logits` above the last running sum) are covered by
`Inst.ok` and `Pre` but are not instances.

## Checked on the GPU

The GPU test, `tva-spec test spec.tvs` (Triton 3.8.0), launches the kernel directly on each of the 8
instances and passes on all 8. Its data: running sums of `1` to `stride` logits rows per request,
counts between `1` and the request's rows (rarely `<= 0`), `int64` tokens over the whole range and
random initial `flat_sampled`. It checks the `copied` clause on every copied element and that every
other byte (the unwritten elements of `flat_sampled`, the inputs, the guards around every tensor) is
unchanged. A spec whose `copied` clause reads `sampled[r, 0]`, one whose `writes` omits each request's
last slot, and a kernel whose loop runs one trip more all fail it.
