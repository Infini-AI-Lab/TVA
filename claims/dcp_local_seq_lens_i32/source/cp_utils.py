"""
Decode-context-parallel local sequence lengths (vLLM)
=====================================================

Under decode context parallelism (DCP) the KV cache of every request is spread over ``dcp_size``
ranks, round-robin in runs of ``cp_interleave`` tokens: token ``p`` of a request lives on rank
``(p // cp_interleave) % dcp_size``. For the ``num_reqs`` requests of a batch, rank ``dcp_rank``
writes

* ``dcp_local_seq_lens[r]``: how many of the ``seq_lens[r]`` tokens of request ``r`` live on this
  rank, ``rounds * cp_interleave + min(max(remainder - dcp_rank * cp_interleave, 0),
  cp_interleave)`` with ``rounds, remainder = divmod(seq_lens[r], dcp_size * cp_interleave)``;
* ``dcp_local_seq_lens[r] = 0`` for the padding entries ``num_reqs <= r < max_num_reqs``
  (``max_num_reqs = dcp_local_seq_lens.shape[0]``),

one program per block of ``BLOCK_SIZE = 128`` entries.

Layouts and dtypes (vLLM's ``InputBuffers``): ``seq_lens``, ``int32``, at least ``num_reqs``
entries (a view of the ``[max_num_reqs]`` buffer); ``dcp_local_seq_lens`` (output),
``[max_num_reqs]``, ``int32``.

Provenance: vLLM v0.33.0 (commit ``4ba787ec99``), ``vllm/v1/worker/gpu/cp_utils.py``:

* the host ``prepare_dcp_local_seq_lens``: ``cp_utils.py:8-34``;
* ``_dcp_local_seq_lens_kernel``: ``cp_utils.py:37-63`` (``@triton.jit`` at 37, ``def`` at 38).

Changes from the source:

* ``from vllm.triton_utils import tl, triton`` is ``import triton`` and
  ``import triton.language as tl``;
* this module docstring is added;
* the ``@triton.jit`` helper ``cp_local_slot`` (``cp_utils.py:66-84``), which the kernel does not
  call, is not copied.

The host and the kernel are otherwise verbatim.
"""

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
import triton
import triton.language as tl


def prepare_dcp_local_seq_lens(
    dcp_local_seq_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    num_reqs: int,
    dcp_size: int,
    dcp_rank: int,
    cp_interleave: int,
    *,
    num_reqs_padded: int | None = None,
) -> torch.Tensor | None:
    """Populate caller-owned storage and return its padded view, or None without DCP."""
    assert dcp_size > 1

    max_num_reqs = dcp_local_seq_lens.shape[0]
    BLOCK_SIZE = 128
    num_blocks = triton.cdiv(max_num_reqs, BLOCK_SIZE)
    _dcp_local_seq_lens_kernel[(num_blocks,)](
        dcp_local_seq_lens,
        seq_lens,
        dcp_size,
        dcp_rank,
        cp_interleave,
        num_reqs,
        max_num_reqs,
        BLOCK_SIZE,
    )
    return dcp_local_seq_lens[:num_reqs_padded]


@triton.jit
def _dcp_local_seq_lens_kernel(
    out_ptr,
    seq_lens_ptr,
    dcp_size,
    dcp_rank,
    cp_interleave,
    num_reqs,
    max_num_reqs,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    seq_lens = tl.load(seq_lens_ptr + block, mask=block < num_reqs)

    # Distribute KV cache among different ranks, in a round-robin manner.
    rounds = seq_lens // (dcp_size * cp_interleave)
    remainder = seq_lens % (dcp_size * cp_interleave)

    remainder = tl.maximum(remainder - dcp_rank * cp_interleave, 0)
    remainder = tl.minimum(remainder, cp_interleave)
    local_seq_lens = rounds * cp_interleave + remainder

    # For [num_reqs, max_num_reqs), pad with 0
    local_seq_lens = tl.where(block < num_reqs, local_seq_lens, 0)
    tl.store(out_ptr + block, local_seq_lens, mask=block < max_num_reqs)
