"""
Expand the request index mapping to the logits of a speculative-decoding step (vLLM)
====================================================================================

With speculative decoding, a request ``r`` of the batch (its *batch index*) has
``n_r = cu_num_logits[r + 1] - cu_num_logits[r]`` logits to sample (its draft tokens plus the
bonus token), packed at ``cu_num_logits[r] .. cu_num_logits[r + 1] - 1``. The sampler indexes
per-request state by logit, so ``expand_idx_mapping`` gives each logit its request's state slot
and its position within the request. One program per request ``r`` writes, for ``j < n_r``,

* ``expanded_idx_mapping[cu_num_logits[r] + j] = idx_mapping[r]``, and
* ``expanded_local_pos[cu_num_logits[r] + j] = j``,

with one masked store of ``BLOCK_SIZE = next_power_of_2(max_expand_len)`` lanes each
(``max_expand_len`` bounds every ``n_r``).

Layouts and dtypes (``vllm/v1/worker/gpu/model_runner.py:1406-1482``):

* ``idx_mapping``: ``[num_reqs]``, ``int64`` (batch index to request-state slot);
* ``cu_num_logits``: ``[num_reqs + 1]``, ``int32``, the running sums of the ``n_r`` from ``0``;
* ``expanded_idx_mapping`` (output, ``idx_mapping.new_empty(total_num_logits)``):
  ``[total_num_logits]``, ``int64``;
* ``expanded_local_pos`` (output, ``torch.empty``): ``[total_num_logits]``, ``int32``.

Provenance: vLLM v0.33.0 (commit ``4ba787ec99``), ``vllm/v1/worker/gpu/input_batch.py``:

* ``_expand_idx_mapping_kernel``: ``input_batch.py:721-738`` (``@triton.jit`` at 721, ``def`` at
  722);
* ``expand_idx_mapping``, the host: ``input_batch.py:741-759``;
* its one caller, ``GPUModelRunner.prepare_inputs``: ``vllm/v1/worker/gpu/model_runner.py:1479-1482``.

Changes from the source:

* ``input_batch.py:10``: ``from vllm.triton_utils import tl, triton`` (vLLM's re-export of
  Triton) is written ``import triton`` and ``import triton.language as tl``; the module's other
  imports, classes and kernels are not copied.
* ``input_batch.py:721-738``: the kernel, verbatim with its decorator ``@triton.jit``; it has no
  autotuning or heuristics and calls no helper.
* ``input_batch.py:741-759``: the host, verbatim.
* ``reference`` and the ``__main__`` test are new; the batches follow the model runner's
  (``model_runner.py:1426-1482``).
"""

import torch

import triton
import triton.language as tl


@triton.jit
def _expand_idx_mapping_kernel(
    idx_mapping_ptr,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    cu_num_logits_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0)
    start_idx = tl.load(cu_num_logits_ptr + req_idx)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    num_tokens = end_idx - start_idx

    block = tl.arange(0, BLOCK_SIZE)
    mask = block < num_tokens
    req_state_idx = tl.load(idx_mapping_ptr + req_idx)
    tl.store(expanded_idx_mapping_ptr + start_idx + block, req_state_idx, mask=mask)
    tl.store(expanded_local_pos_ptr + start_idx + block, block, mask=mask)


def expand_idx_mapping(
    idx_mapping: torch.Tensor,
    total_num_logits: int,
    cu_num_logits: torch.Tensor,
    max_expand_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_reqs = idx_mapping.shape[0]
    expanded_idx_mapping = idx_mapping.new_empty(total_num_logits)
    expanded_local_pos = torch.empty(
        total_num_logits, dtype=torch.int32, device=idx_mapping.device
    )
    _expand_idx_mapping_kernel[(num_reqs,)](
        idx_mapping,
        expanded_idx_mapping,
        expanded_local_pos,
        cu_num_logits,
        BLOCK_SIZE=triton.next_power_of_2(max_expand_len),
    )
    return expanded_idx_mapping, expanded_local_pos


def reference(idx_mapping, num_logits):
    """Exact, on the CPU: ``idx_mapping[r]`` repeated ``n_r`` times, and ``0 .. n_r - 1`` per request."""
    counts = torch.tensor(num_logits, dtype=torch.int64)
    expanded = torch.repeat_interleave(idx_mapping, counts)
    local = torch.cat([torch.arange(n, dtype=torch.int32) for n in num_logits]
                      + [torch.zeros(0, dtype=torch.int32)])
    return expanded, local


if __name__ == "__main__":
    DEVICE = triton.runtime.driver.active.get_active_torch_device()
    gen = torch.Generator().manual_seed(0)

    # The model runner's call (model_runner.py:1426-1482): each request has between 0 and
    # num_speculative_steps draft tokens plus one bonus token, cu_num_logits the running sums from
    # 0, and max_expand_len = decode_query_len = num_speculative_steps + 1.
    for num_reqs, num_spec, max_num_reqs in [
        (1, 1, 4),
        (8, 1, 256),
        (64, 3, 256),
        (256, 4, 1024),
        (1024, 7, 1024),
        (37, 15, 128),
        (8192, 3, 8192),
    ]:
        drafts = torch.randint(0, num_spec + 1, (num_reqs,), generator=gen)
        num_logits = (drafts + 1).tolist()
        total_num_logits = sum(num_logits)
        cu = torch.zeros(num_reqs + 1, dtype=torch.int32)
        cu[1:] = torch.tensor(num_logits, dtype=torch.int64).cumsum(0).to(torch.int32)
        idx_mapping = torch.randperm(max_num_reqs, generator=gen)[:num_reqs].to(torch.int64)
        got_idx, got_pos = expand_idx_mapping(
            idx_mapping.to(DEVICE), total_num_logits, cu.to(DEVICE), num_spec + 1
        )
        ref_idx, ref_pos = reference(idx_mapping, num_logits)
        ok = torch.equal(got_idx.cpu(), ref_idx) and torch.equal(got_pos.cpu(), ref_pos)
        print(f"num_reqs {num_reqs} num_spec {num_spec}: {'exact' if ok else 'MISMATCH'}")
        assert ok
    print("expand_idx_mapping matches the reference exactly")
