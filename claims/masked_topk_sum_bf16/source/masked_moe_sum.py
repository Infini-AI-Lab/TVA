"""
Masked MoE top-k sum (the combine of the experts' outputs, skipping invalid slots)
=================================================================================

After the down GEMM of vLLM's unfused OpenAI-Triton MoE path, each token has ``topk`` output rows, one
per routing slot. A slot whose expert id is ``-1`` (an invalid slot, or one routed to an expert of
another expert-parallel rank) is never written by the GEMM, so its row holds whatever the workspace
held. This kernel sums, per token, the rows of the slots whose expert id is not negative, in
``float32`` and in slot order, and stores the sum in the output's dtype. A program handles one token
and ``BLOCK_K`` hidden columns.

Layouts (contiguous):

* ``intermediate``: ``[M, topk, K]``, ``bfloat16``;
* ``topk_ids``: ``[M, topk]``, ``int32`` or ``int64``, ``-1`` for a skipped slot;
* ``output``: ``[M, K]``, ``bfloat16``.

Provenance: vLLM v0.33.0, commit ``4ba787ec99`` (``4ba787ec9959e566d3b587a796dff07673324da5``),
``vllm/model_executor/layers/fused_moe/experts/gpt_oss_triton_kernels_moe.py``:

* ``_masked_topk_sum_kernel``: lines 981-1001 (decorator line 981);
* ``masked_moe_sum`` (the host): lines 1004-1014;
* its caller ``UnfusedOAITritonExperts.apply``: line 1502,
  ``masked_moe_sum(intermediate_cache3.view(-1, topk, K), topk_ids, output)``.

Changes from the source:

* The imports: ``from vllm.triton_utils import tl, triton`` (line 33) becomes ``import triton`` and
  ``import triton.language as tl`` (vLLM's module re-exports Triton's); the rest of the file (the
  other kernels, the routing helpers, the expert classes) is dropped.
* ``_masked_topk_sum_kernel`` (lines 981-1001) and ``masked_moe_sum`` (lines 1004-1014) are copied
  verbatim (the kernel has no autotune or heuristics decorator, and no parameter default).
* ``reference`` and the ``__main__`` test are new.
"""

import torch

import triton
import triton.language as tl


@triton.jit
def _masked_topk_sum_kernel(
    inp_ptr,  # (M, topk, K) contiguous
    topk_ids_ptr,  # (M, topk) int: -1 marks an invalid / non-local slot
    out_ptr,  # (M, K), same dtype as inp
    K,
    topk: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k < K
    base = pid_m * topk
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for j in tl.static_range(topk):
        eid = tl.load(topk_ids_ptr + base + j)
        # NOTE: This is NaN-safe because the invalid slots are skipped.
        if eid >= 0:
            x = tl.load(inp_ptr + (base + j) * K + k, mask=k_mask)
            acc += x.to(tl.float32)
    tl.store(out_ptr + pid_m * K + k, acc.to(out_ptr.dtype.element_ty), mask=k_mask)


def masked_moe_sum(
    intermediate: torch.Tensor,  # (M, topk, K)
    topk_ids: torch.Tensor,  # (M, topk) int, -1 = invalid / non-local slot
    output: torch.Tensor,  # (M, K)
) -> None:
    M, topk, K = intermediate.shape
    BLOCK_K = 1024
    grid = (M, triton.cdiv(K, BLOCK_K))
    _masked_topk_sum_kernel[grid](
        intermediate, topk_ids, output, K, topk=topk, BLOCK_K=BLOCK_K
    )


def reference(intermediate: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
    """The exact sum of the valid slots' rows, in ``float64``."""
    valid = (topk_ids >= 0).unsqueeze(-1)
    x = torch.where(valid, intermediate.to(torch.float64), torch.zeros((), dtype=torch.float64,
                                                                         device=intermediate.device))
    return x.sum(dim=1)


if __name__ == "__main__":
    torch.manual_seed(0)
    for M, topk, K, idt in [(1, 4, 2880, torch.int32), (37, 4, 2880, torch.int64), (300, 8, 1000, torch.int32)]:
        inter = torch.randn((M, topk, K), dtype=torch.bfloat16, device="cuda")
        ids = torch.randint(-1, 32, (M, topk), dtype=idt, device="cuda")
        inter[(ids < 0)] = float("nan")
        out = torch.empty((M, K), dtype=torch.bfloat16, device="cuda")
        masked_moe_sum(inter, ids, out)
        ref = reference(inter, ids)
        err = (out.double() - ref).abs().max().item()
        print(M, topk, K, idt, "max error", err)
        assert err <= 2 ** -8 * ref.abs().max().item() + 1e-6
