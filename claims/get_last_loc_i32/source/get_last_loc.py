"""
The last KV location of each request (``get_last_loc``)
=======================================================

The request-to-token table ``req_to_token`` holds, for each request slot, the KV-cache location
of each of its tokens. For a batch of requests with prefix lengths ``prefix_lens``, the paged
allocator wants the location of each request's last cached token: element
``prefix_lens[b] - 1`` of row ``req_pool_indices[b]``, or ``-1`` for a request with no prefix
(``prefix_lens[b] <= 0``). One program per block of 256 requests (``BLOCK_SIZE``) gathers them.

Layouts:

* ``req_to_token``: ``[num_slots, max_context_len]``, ``int32``, row stride
  ``req_to_token.stride(0)``;
* ``req_pool_indices_tensor``: ``[bs]``, ``int64``, each request's row of ``req_to_token``;
* ``prefix_lens_tensor``: ``[bs]``, ``int32`` (the speculative-decoding callers) or ``int64``
  (the code base's benchmark test);
* ``result`` (the output): ``[bs]``, of ``prefix_lens_tensor``'s dtype.

Provenance: SGLang v0.5.23, commit ``297e54fd10``,
``python/sglang/kernels/ops/memory/common.py``:

* ``get_last_loc_kernel``: ``common.py:120-141``;
* the host ``get_last_loc_triton``: ``common.py:144-163``;
* ``get_last_loc_torch``, the code base's own PyTorch version of the same function, is copied from
  ``python/sglang/srt/mem_cache/allocation.py:140-149``, as a reference.

Changes from the source:

* ``get_last_loc_kernel`` and ``get_last_loc_triton`` are copied verbatim (the source has no
  autotuning or heuristics on the kernel).
* The file's other kernels and hosts (``write_req_to_token_pool_triton``,
  ``_get_last_loc_safe_kernel``, ``get_last_loc_triton_safe``) are dropped: they are other
  kernels. The dispatcher ``get_last_loc`` (``allocation.py:108-137``), which picks
  ``get_last_loc_triton`` on CUDA with a Triton attention backend, is not copied.
* ``get_last_loc_torch`` (from ``allocation.py``) is added as a reference, and the ``__main__``
  test is new.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def get_last_loc_kernel(
    req_to_token,
    req_pool_indices_tensor,
    prefix_lens_tensor,
    result,
    num_tokens,
    req_to_token_stride,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offset = tl.arange(0, BLOCK_SIZE) + pid * BLOCK_SIZE
    mask = offset < num_tokens

    prefix_lens = tl.load(prefix_lens_tensor + offset, mask=mask, other=0)
    req_pool_indices = tl.load(req_pool_indices_tensor + offset, mask=mask, other=0)

    token_mask = prefix_lens > 0
    token_index = req_pool_indices * req_to_token_stride + (prefix_lens - 1)
    tokens = tl.load(req_to_token + token_index, mask=token_mask, other=-1)

    tl.store(result + offset, tokens, mask=mask)


def get_last_loc_triton(
    req_to_token: torch.Tensor,
    req_pool_indices_tensor: torch.Tensor,
    prefix_lens_tensor: torch.Tensor,
) -> torch.Tensor:
    BLOCK_SIZE = 256
    num_tokens = prefix_lens_tensor.shape[0]
    result = torch.empty_like(prefix_lens_tensor)
    grid = (triton.cdiv(num_tokens, BLOCK_SIZE),)

    get_last_loc_kernel[grid](
        req_to_token,
        req_pool_indices_tensor,
        prefix_lens_tensor,
        result,
        num_tokens,
        req_to_token.stride(0),
        BLOCK_SIZE,
    )
    return result


def get_last_loc_torch(
    req_to_token: torch.Tensor,
    req_pool_indices_tensor: torch.Tensor,
    prefix_lens_tensor: torch.Tensor,
) -> torch.Tensor:
    return torch.where(
        prefix_lens_tensor > 0,
        req_to_token[req_pool_indices_tensor, prefix_lens_tensor - 1],
        torch.full_like(prefix_lens_tensor, -1),
    )


if __name__ == "__main__":
    torch.manual_seed(0)
    for bs, num_slots, max_context_len, dtype in [
        (1, 64, 4096, torch.int32),
        (37, 512, 4096, torch.int32),
        (1000, 1024, 2048, torch.int64),
    ]:
        req_to_token = torch.randint(
            -(2**31), 2**31 - 1, (num_slots, max_context_len), dtype=torch.int32, device="cuda"
        )
        req_pool_indices = torch.randint(0, num_slots, (bs,), dtype=torch.int64, device="cuda")
        prefix_lens = torch.randint(-3, max_context_len + 1, (bs,), dtype=dtype, device="cuda")
        out = get_last_loc_triton(req_to_token, req_pool_indices, prefix_lens)
        ref = get_last_loc_torch(req_to_token, req_pool_indices, prefix_lens)
        assert out.dtype == prefix_lens.dtype
        assert torch.equal(out, ref), (bs, dtype)
    print("ok")
