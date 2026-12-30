"""
DeepSeek-V4 WO-A split-K partial products (SGLang's ``_wo_a_partial``), bfloat16 inputs
=======================================================================================

The first kernel of SGLang's small-batch WO-A GEMM at the TP4 shape: ``einsum('tgd,grd->tgr', x,
weight)`` with ``x`` ``[m, 2, 4096]`` (``2 <= m <= 8`` tokens, 2 groups of ``4096``) and ``weight``
``[2, 1024, 4096]``, both ``bfloat16``. A program takes one tile of 64 output columns (axis 0, 16
tiles), one group (axis 1) and one of 8 parts of 512 consecutive ``k`` (axis 2); it accumulates the
16-row tile (rows ``m >= M`` load as zero) in ``float32`` with four ``acc += tl.dot(x, w)`` of 128
``k`` each and stores rows ``m < M`` of the partial sum:

    partial[split, t, g, r] = sum_{k < 512} x[t, g, 512 * split + k] * weight[g, r, 512 * split + k]

(``partial`` ``[8, m, 2, 1024]`` ``float32``, contiguous). SGLang then adds the 8 parts
(``_wo_a_reduce``, or ``_wo_a_reduce_quant`` with an MXFP8 epilogue); those kernels are not part of
this file.

Provenance: SGLang v0.5.23 (commit ``297e54fd10``),
``python/sglang/kernels/ops/gemm/dsv4_wo_a.py``:

* ``_wo_a_partial``: ``dsv4_wo_a.py:49-67``, copied verbatim (below);
* its two hosts, ``wo_a_bf16_small_batch`` (``dsv4_wo_a.py:78-93``) and
  ``wo_a_bf16_small_batch_mxfp8`` (``dsv4_wo_a.py:125-138``), which make the same launch
  ``_wo_a_partial[(16, 2, 8)](x, weight, partial, m, x.stride(0), num_warps=4, num_stages=3)``
  after the same checks;
* their caller: ``python/sglang/srt/models/deepseek_v4.py:502-565`` (``_apply_wo_a_bf16_matmul``,
  for ``2 <= o.shape[0] <= 8`` rows of the attention output ``o`` viewed as ``[T, 2, 4096]``).

Changes from the source:

* ``dsv4_wo_a.py:1-7``: the import of ``ue8m0_scale`` (``from sglang.kernels.ops.quantization.
  mxfp8_epilogue import ue8m0_scale``) is removed; nothing here uses it.
* ``dsv4_wo_a.py:10-46, 70-75, 96-122``: the other kernels (``_wo_a_bf16_gemv_kernel``,
  ``_wo_a_reduce``, ``_wo_a_reduce_quant``) and their hosts (``wo_a_bf16_gemv``,
  ``_quantize_partial``) are removed.
* ``dsv4_wo_a.py:78-93, 125-138``: the host ``wo_a_partial`` below is ``wo_a_bf16_small_batch``
  without the allocation of ``result`` and the ``_wo_a_reduce`` launch: it makes the checks (the
  union of the two hosts' asserts, which are the same), allocates ``partial``, launches
  ``_wo_a_partial`` as both hosts do, and returns ``partial``.
* ``reference`` and the test under ``if __name__ == "__main__":`` are new.
"""

import torch

import triton
import triton.language as tl


@triton.jit
def _wo_a_partial(X, W, P, M: tl.constexpr, SX: tl.constexpr):
    tile, group, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    m = tl.arange(0, 16)
    n = tile * 64 + tl.arange(0, 64)
    k = split * 512 + tl.arange(0, 128)
    acc = tl.zeros((16, 64), tl.float32)
    for i in range(4):
        offsets = k + i * 128
        x = tl.load(
            X + m[:, None] * SX + group * 4096 + offsets[None, :], m[:, None] < M, 0
        )
        w = tl.load(W + (group * 1024 + n[None, :]) * 4096 + offsets[:, None])
        acc += tl.dot(x, w)
    tl.store(
        P + ((split * M + m[:, None]) * 2 + group) * 1024 + n[None, :],
        acc,
        m[:, None] < M,
    )


def wo_a_partial(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """The split-K partial products of ``einsum('tgd,grd->tgr', x, weight)`` for the TP4 WO-A
    shape: ``partial[s, t, g, r]`` sums ``k`` in ``[512 s, 512 s + 512)``, in FP32."""
    m = x.shape[0]
    assert 2 <= m <= 8 and x.shape[1:] == (2, 4096)
    assert weight.shape == (2, 1024, 4096) and weight.is_contiguous()
    assert x.dtype == weight.dtype == torch.bfloat16
    assert x.is_cuda and x.device == weight.device
    assert x.stride(2) == 1 and x.stride(1) == 4096 and x.stride(0) >= 8192
    partial = torch.empty((8, m, 2, 1024), dtype=torch.float32, device=x.device)
    _wo_a_partial[(16, 2, 8)](
        x, weight, partial, m, x.stride(0), num_warps=4, num_stages=3
    )
    return partial


def reference(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """The partial products in float64: ``[8, m, 2, 1024]``."""
    m = x.shape[0]
    xs = x.double().reshape(m, 2, 8, 512)
    ws = weight.double().reshape(2, 1024, 8, 512)
    return torch.einsum("tgsk,grsk->stgr", xs, ws)


if __name__ == "__main__":
    torch.manual_seed(0)
    weight = torch.randn((2, 1024, 4096), dtype=torch.bfloat16, device="cuda")
    for m in range(2, 9):
        for row in (8192, 65536):
            o = torch.randn((m, row), dtype=torch.bfloat16, device="cuda")
            x = o[:, :8192].view(m, 2, 4096)
            got = wo_a_partial(x, weight)
            ref = reference(x, weight)
            err = (got.double() - ref).abs().max().item()
            print(f"m={m} stride0={x.stride(0)}: max |err| = {err:.3e}")
            assert err < 1e-2
