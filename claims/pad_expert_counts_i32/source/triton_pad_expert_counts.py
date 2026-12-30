"""
Expert token counts padded to the contiguous DeepGEMM layout (SGLang)
=====================================================================

SGLang's DeepGEMM MoE runner lays the routed tokens of the ``num_experts`` local experts out
contiguously, each expert's segment a multiple of ``block_e`` rows, in a buffer of ``all_tokens``
rows fixed in advance. One program over ``NE_POW2 = next_power_of_2(num_experts)`` lanes writes

* ``out[e] = cdiv(counts[e], BLOCK_E) * BLOCK_E`` for every expert ``e < num_experts - 1``;
* ``out[num_experts - 1]``: the same, plus the slack ``all_tokens - sum_e cdiv(counts[e], BLOCK_E) *
  BLOCK_E``, so that the entries add up to ``all_tokens``.

Layouts and dtypes: ``counts`` (``tokens_per_expert``), ``int32``, ``[num_experts]``, contiguous;
``out``, ``int32``, ``[num_experts]``, allocated fresh by the host.

Provenance: SGLang (commit ``297e54fd10``),
``python/sglang/kernels/ops/moe/triton_pad_expert_counts.py``:

* ``_pad_expert_counts_kernel``: lines 6-24 (``@triton.jit`` at 6, ``def`` at 7);
* the host ``pad_expert_counts``: lines 27-41.

Changes from the source: this module docstring is added. The host and the kernel are otherwise
verbatim.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _pad_expert_counts_kernel(
    counts_ptr,
    out_ptr,
    num_experts,
    all_tokens,
    BLOCK_E: tl.constexpr,
    NE_POW2: tl.constexpr,
):
    i = tl.arange(0, NE_POW2)
    m = i < num_experts
    c = tl.load(counts_ptr + i, mask=m, other=0).to(tl.int32)
    padded = ((c + BLOCK_E - 1) // BLOCK_E) * BLOCK_E
    padded = tl.where(m, padded, 0)
    # The trailing segment absorbs the difference so the total stays
    # graph-static; its m_indices remain -1 and DeepGEMM skips those rows.
    slack = all_tokens - tl.sum(padded, axis=0)
    padded = tl.where(i == num_experts - 1, padded + slack, padded)
    tl.store(out_ptr + i, padded, mask=m)


def pad_expert_counts(
    counts: torch.Tensor, block_e: int, all_tokens: int
) -> torch.Tensor:
    ne = counts.numel()
    out = torch.empty(ne, dtype=torch.int32, device=counts.device)
    _pad_expert_counts_kernel[(1,)](
        counts,
        out,
        ne,
        all_tokens,
        BLOCK_E=block_e,
        NE_POW2=triton.next_power_of_2(ne),
        num_warps=4,
    )
    return out
