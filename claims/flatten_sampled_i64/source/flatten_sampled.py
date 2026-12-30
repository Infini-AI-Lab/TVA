"""
Flatten the sampled tokens of speculative decoding (vLLM)
=========================================================

After rejection sampling, request ``r`` of a batch has ``num_sampled[r]`` sampled tokens (its
accepted drafts and one resampled or bonus token) in the first columns of row ``r`` of
``sampled``. Its logits rows are ``cu_num_logits[r] .. cu_num_logits[r + 1] - 1``. One program per
request copies the request's sampled tokens to the start of its logits rows,
``flat_sampled[cu_num_logits[r] + i] = sampled[r, i]`` for ``i < num_sampled[r]``, with a runtime
loop; the rows past a request's sampled tokens keep the ``0`` the host filled in. The flattened
tokens are the tokens whose logprobs and ranks vLLM then computes, one per logits row.

Layouts and dtypes:

* ``sampled``: ``[num_reqs, num_speculative_steps + 1]``, ``int64``, contiguous (row stride
  ``sampled.stride(0) = num_speculative_steps + 1``);
* ``num_sampled``: ``[num_reqs]``, ``int32``, request ``r``'s count in
  ``[1, cu_num_logits[r + 1] - cu_num_logits[r]]``;
* ``cu_num_logits``: ``[num_reqs + 1]``, ``int32``, ``0`` then the running sums of the requests'
  logits rows (each at most ``num_speculative_steps + 1``);
* ``flat_sampled`` (output, allocated fresh and filled with ``0``): ``[num_logits]``, ``int64``.

Provenance: vLLM v0.33.0 (commit ``4ba787ec99``),
``vllm/v1/worker/gpu/spec_decode/rejection_sampler.py``:

* ``_flatten_sampled_kernel``: ``rejection_sampler.py:57-74`` (``@triton.jit`` at line 57, ``def``
  at 58);
* the host, from ``RejectionSampler._get_logprobs_tensors`` (``rejection_sampler.py:183-224``):
  the allocation of ``flat_sampled`` and the launch (``rejection_sampler.py:195-207``).

Changes from the source:

* ``rejection_sampler.py:57-74``: the kernel, copied verbatim with its ``@triton.jit``; it has no
  autotuning or heuristics and calls no helper.
* ``from vllm.triton_utils import tl, triton`` (vLLM's re-export of Triton,
  ``rejection_sampler.py:11``) is written ``import triton`` and ``import triton.language as tl``.
* The host ``flatten_sampled`` is the part of the method ``_get_logprobs_tensors`` that computes
  ``flat_sampled``: ``num_reqs = cu_num_logits.shape[0] - 1``, ``num_logits = logits.shape[0]``
  (taken as the argument ``num_logits``), the allocation with ``torch.zeros`` and the launch with
  the same grid, arguments and ``num_warps=1`` (``rejection_sampler.py:195-207``). The rest of the
  method (the early return without logprobs, ``compute_topk_scores``, which reads
  ``flat_sampled``), the class ``RejectionSampler``, the file's other kernel
  (``_gather_draft_sampled_kernel``) and functions, and the imports only they use are dropped.
* ``reference`` and the ``__main__`` test are new.
"""

import torch

import triton
import triton.language as tl


@triton.jit
def _flatten_sampled_kernel(
    # [num_logits]
    flat_sampled_ptr,
    # [num_reqs, num_speculative_steps + 1]
    sampled_ptr,
    sampled_stride,
    # [num_reqs]
    num_sampled_ptr,
    # [num_reqs + 1]
    cu_num_logits_ptr,
):
    req_idx = tl.program_id(0)
    start_idx = tl.load(cu_num_logits_ptr + req_idx)
    num_sampled = tl.load(num_sampled_ptr + req_idx)
    for i in range(num_sampled):
        token_id = tl.load(sampled_ptr + req_idx * sampled_stride + i)
        tl.store(flat_sampled_ptr + start_idx + i, token_id)


def flatten_sampled(
    sampled: torch.Tensor,
    num_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_logits: int,
) -> torch.Tensor:
    """The `flat_sampled` part of vLLM's `RejectionSampler._get_logprobs_tensors`
    (`rejection_sampler.py:195-207`)."""
    num_reqs = cu_num_logits.shape[0] - 1
    flat_sampled = torch.zeros(
        num_logits, dtype=sampled.dtype, device=sampled.device
    )
    _flatten_sampled_kernel[(num_reqs,)](
        flat_sampled,
        sampled,
        sampled.stride(0),
        num_sampled,
        cu_num_logits,
        num_warps=1,
    )
    return flat_sampled


def reference(sampled, num_sampled, cu_num_logits, num_logits):
    """Exact, on the CPU."""
    out = torch.zeros(num_logits, dtype=sampled.dtype)
    for r in range(cu_num_logits.shape[0] - 1):
        s = int(cu_num_logits[r])
        n = int(num_sampled[r])
        out[s : s + n] = sampled[r, :n]
    return out


def make_batch(num_reqs, num_spec, gen):
    """A rejection sampler's output: request `r` has `1 + d_r` logits rows (`d_r <= num_spec`
    drafts) and `1 <= n_r <= 1 + d_r` sampled tokens."""
    drafts = torch.randint(0, num_spec + 1, (num_reqs,), generator=gen)
    rows = drafts + 1
    cu = torch.zeros(num_reqs + 1, dtype=torch.int32)
    cu[1:] = torch.cumsum(rows, 0).to(torch.int32)
    ns = (torch.rand(num_reqs, generator=gen) * rows).floor().to(torch.int32) + 1
    sampled = torch.randint(0, 152064, (num_reqs, num_spec + 1), generator=gen, dtype=torch.int64)
    return sampled, ns, cu, int(cu[-1])


if __name__ == "__main__":
    DEVICE = triton.runtime.driver.active.get_active_torch_device()
    gen = torch.Generator().manual_seed(0)

    # Batches of 1 to 1024 requests; MTP (1 draft), EAGLE (3 to 7), n-gram (8) and long drafts.
    for num_reqs, num_spec in [(1, 1), (8, 3), (64, 5), (256, 7), (1024, 8), (37, 128)]:
        sampled, ns, cu, num_logits = make_batch(num_reqs, num_spec, gen)
        got = flatten_sampled(sampled.to(DEVICE), ns.to(DEVICE), cu.to(DEVICE), num_logits).cpu()
        ok = torch.equal(got, reference(sampled, ns, cu, num_logits))
        print(f"{num_reqs} requests, {num_spec} speculative steps: {'exact' if ok else 'MISMATCH'}")
        assert ok
    print("✅ flattened sampled tokens match the reference exactly")
