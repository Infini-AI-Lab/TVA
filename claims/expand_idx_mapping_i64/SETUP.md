# Setup of `expand_idx_mapping_i64`

From vLLM v0.33.0 (commit `4ba787ec99`), `vllm/v1/worker/gpu/input_batch.py:722`
`_expand_idx_mapping_kernel`, launched by `expand_idx_mapping` (`input_batch.py:741`), whose one
caller is the GPU model runner's input preparation (`vllm/v1/worker/gpu/model_runner.py:1480`).

## The source

`source/expand_idx_mapping.py` holds:
- `_expand_idx_mapping_kernel`, the kernel, verbatim with its decorator `@triton.jit`
  (`input_batch.py:721-738`): one program per request stores the request's state slot and the
  positions `0 .. n_r - 1` at the request's logits, with one masked store of `BLOCK_SIZE` lanes to
  each output;
- `expand_idx_mapping`, the host (`input_batch.py:741-759`), verbatim;
- `reference` (exact, on the CPU) and the test under `if __name__ == "__main__":`.

Changes from the code base: vLLM's `from vllm.triton_utils import tl, triton` is `import triton`
and `import triton.language as tl` (vLLM's module re-exports Triton's); the module's other imports,
classes and kernels are not copied. `reference` and the test are new. The module docstring lists
the changes.

## The config

No autotuning and no heuristics. The host's launch: grid `(num_reqs,)` with
`num_reqs = idx_mapping.shape[0]`, `BLOCK_SIZE = triton.next_power_of_2(max_expand_len)` (a
`tl.constexpr`); launch options Triton's defaults (`num_warps = 4`, `num_stages = 3`). The kernel
has no runtime scalar argument.

## The launches

The model runner calls `expand_idx_mapping(idx_mapping, total_num_logits, cu_num_logits,
self.decode_query_len)` (`model_runner.py:1479-1482`) on every step that schedules draft tokens
(the branch of `model_runner.py:1426-1441`; a step without drafts uses `idx_mapping` itself and
launches nothing):
- `idx_mapping`: `[num_reqs]`, `int64`, each request's slot in the request states
  (`model_runner.py:1406-1408`, `async_tensor_h2d(..., dtype=torch.int64)`);
- `cu_num_logits`: `[num_reqs + 1]`, `int32`, `0` and then the running sums of
  `num_logits = num_draft_tokens + num_bonus_tokens` per request (`model_runner.py:1436-1441`); with
  adaptive verification, the running sums of the admitted drafts plus the bonus tokens, from `0`,
  in the `int32` buffer `_cu_num_logits` (`vllm/v1/worker/gpu/spec_decode/adaptive_verification.py:179`,
  `:456-460`, `:483-488`);
- `total_num_logits = num_reqs * num_bonus_tokens + total_num_draft_tokens`
  (`model_runner.py:1432`, `:1477`), at least `cu_num_logits[num_reqs]`;
- `max_expand_len = decode_query_len = num_speculative_steps + num_new_sampled_tokens_per_step`
  (`model_runner.py:439-442`; `num_new_sampled_tokens_per_step` is `1`,
  `vllm/v1/worker/gpu/model_states/interface.py:254`), so each request has at most `max_expand_len`
  logits (at most `num_speculative_steps` drafts, one bonus token) and `BLOCK_SIZE` is the next power
  of two;
- the outputs `expanded_idx_mapping = idx_mapping.new_empty(total_num_logits)` (`int64`) and
  `expanded_local_pos = torch.empty(total_num_logits, dtype=torch.int32)`.

With shapes as variables: `num_reqs ≥ 1` requests (the claim also covers an empty grid), request
`r` with `n_r = cu_num_logits[r + 1] - cu_num_logits[r]` logits, `0 ≤ n_r ≤ BLOCK_SIZE` (the
spec's `counts`; the host's `n_r` are between `1` and `max_expand_len ≤ BLOCK_SIZE`),
`cu_num_logits[0] ≥ 0` and `cu_num_logits[num_reqs] ≤ total_num_logits` (the spec's `ends`; the
host's start at `0`). `idx_mapping` may hold any `int64` values (the kernel copies them). Sizes:
`num_reqs ≤ max_num_reqs = max_num_seqs` (vLLM's default 256 or 1024, up to thousands),
`num_speculative_steps` typically 1 to 8 (MTP, EAGLE, n-gram), up to a few dozen. The claim needs no
size limit beyond the generated ones (fewer than `2^31` programs; `BLOCK_SIZE` a power of two of at
most `2^20` elements, Triton's limit for `tl.arange`).

The source's own test (source lines 100-129) runs random batches of `num_reqs` requests with
`num_spec` speculative tokens (`max_expand_len = num_spec + 1`), each request with `0` to `num_spec`
drafts:

| `num_reqs` | `num_spec` | `BLOCK_SIZE` | instance |
|---|---|---|---|
| 1 | 1 | 2 | `setup_b1_s1` |
| 8 | 1 | 2 | `setup_b8_s1` |
| 64 | 3 | 4 | `setup_b64_s3` |
| 256 | 4 | 8 | `setup_b256_s4` |
| 1024 | 7 | 8 | `setup_b1024_s7` |
| 37 | 15 | 16 | `setup_b37_s15` |
| 8192 | 3 | 4 | `setup_b8192_s3` |

Each instance takes `total_num_logits = num_reqs * (num_spec + 1)`, the batch whose requests all have
their `num_spec` drafts (a smaller total is the same launch with a shorter output). Two more
instances: `setup_b64_s127` (64 requests, 127 speculative tokens, `BLOCK_SIZE = 128`) and
`setup_serving_max` (8192 requests, 15 speculative tokens, `BLOCK_SIZE = 16`, `2^17` logits). Each is
a spec `instance` with an `inst_<name>_ok` theorem in `Claim.lean`.

## Checked on the GPU

The GPU test `tva-spec test spec.tvs` launches `_expand_idx_mapping_kernel` directly on the spec's
nine instances, with `cu_num_logits` the running sums of `0` to `BLOCK_SIZE` logits per request
(never more than `total_num_logits / num_reqs`) from a random offset, `idx_mapping` random `int64`
values, and both outputs carved from sentinel-filled pools and initialised to `-7` / `-9`. It checks
the spec's `ensure` clauses on every logit of every request, bit for bit, and that every other
output element, every input and every guard is unchanged; it passes on all nine. Edge launches
(no request, requests with no logit, `BLOCK_SIZE = 1`, `cu_num_logits` from a positive offset with
a shorter batch than the outputs) are covered by the spec's `assume` clauses; the random offset and
the empty requests are exercised by the test.
