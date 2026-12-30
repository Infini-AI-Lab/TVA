"""Column-parallel softmax over very wide float32 rows (SGLang multi-layer EAGLE).

Provenance: SGLang, commit ``297e54fd10``,
``python/sglang/kernels/ops/speculative/multi_layer_eagle.py``. This file holds that file's
three ``@triton.jit`` kernels ``_wide_row_softmax_partials_kernel`` (source lines 305-328),
``_wide_row_softmax_finalize_kernel`` (331-348) and ``_wide_row_softmax_write_kernel``
(351-375), and their host ``wide_row_softmax_triton`` (378-425), verbatim and in the same order.
The claim is about ``_wide_row_softmax_partials_kernel`` and its launch in
``wide_row_softmax_triton``.

Changes from the source: this module docstring is new; of the source's lines 1-27 (license
header, imports, the CPU/NPU switches) only ``import torch``, ``import triton`` and
``import triton.language as tl`` are kept; the file's other kernels and hosts (lines 28-302 and
428-796) are left out. No other change.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _wide_row_softmax_partials_kernel(
    logits_ptr,  # [bs, vocab] fp32
    temperatures_ptr,  # [bs, 1] fp32 (dummy when HAS_TEMPS is False)
    partial_max_ptr,  # [bs, nblocks] fp32
    partial_sum_ptr,  # [bs, nblocks] fp32
    vocab,
    nblocks,
    HAS_TEMPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < vocab
    z = tl.load(
        logits_ptr + row.to(tl.int64) * vocab + offs, mask=mask, other=-float("inf")
    )
    if HAS_TEMPS:
        z = z / tl.load(temperatures_ptr + row)
    m = tl.max(z, axis=0)
    s = tl.sum(tl.exp(z - m), axis=0)
    tl.store(partial_max_ptr + row * nblocks + blk, m)
    tl.store(partial_sum_ptr + row * nblocks + blk, s)


@triton.jit
def _wide_row_softmax_finalize_kernel(
    partial_max_ptr,
    partial_sum_ptr,
    row_max_ptr,  # [bs] fp32
    row_sum_ptr,  # [bs] fp32
    nblocks,
    NBLOCK_POW2: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, NBLOCK_POW2)
    mask = offs < nblocks
    m = tl.load(partial_max_ptr + row * nblocks + offs, mask=mask, other=-float("inf"))
    s = tl.load(partial_sum_ptr + row * nblocks + offs, mask=mask, other=0.0)
    gm = tl.max(m, axis=0)
    gs = tl.sum(s * tl.exp(m - gm), axis=0)
    tl.store(row_max_ptr + row, gm)
    tl.store(row_sum_ptr + row, gs)


@triton.jit
def _wide_row_softmax_write_kernel(
    logits_ptr,
    temperatures_ptr,
    row_max_ptr,
    row_sum_ptr,
    out_ptr,  # [bs, out_row_stride] fp32; row i written at i * out_row_stride
    vocab,
    out_row_stride,
    HAS_TEMPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < vocab
    z = tl.load(
        logits_ptr + row.to(tl.int64) * vocab + offs, mask=mask, other=-float("inf")
    )
    if HAS_TEMPS:
        z = z / tl.load(temperatures_ptr + row)
    gm = tl.load(row_max_ptr + row)
    gs = tl.load(row_sum_ptr + row)
    q = tl.exp(z - gm) / gs
    tl.store(out_ptr + row.to(tl.int64) * out_row_stride + offs, q, mask=mask)


def wide_row_softmax_triton(
    logits: torch.Tensor,
    temperatures,
    out: torch.Tensor,
) -> torch.Tensor:
    """Column-parallel softmax over very wide fp32 rows, optionally with
    per-row temperature (q = softmax(logits / T)), written into ``out``
    (any row stride >= vocab). torch.softmax gives one block per row, which
    serializes a single wide draft-vocab row onto one SM."""
    bs, vocab = logits.shape
    BLOCK = 4096
    nblocks = triton.cdiv(vocab, BLOCK)
    partial_max = torch.empty((bs, nblocks), dtype=torch.float32, device=logits.device)
    partial_sum = torch.empty((bs, nblocks), dtype=torch.float32, device=logits.device)
    row_max = torch.empty((bs,), dtype=torch.float32, device=logits.device)
    row_sum = torch.empty((bs,), dtype=torch.float32, device=logits.device)
    has_temps = temperatures is not None
    dummy = row_max
    _wide_row_softmax_partials_kernel[(bs, nblocks)](
        logits,
        temperatures if has_temps else dummy,
        partial_max,
        partial_sum,
        vocab,
        nblocks,
        HAS_TEMPS=has_temps,
        BLOCK=BLOCK,
    )
    _wide_row_softmax_finalize_kernel[(bs,)](
        partial_max,
        partial_sum,
        row_max,
        row_sum,
        nblocks,
        NBLOCK_POW2=triton.next_power_of_2(nblocks),
    )
    _wide_row_softmax_write_kernel[(bs, nblocks)](
        logits,
        temperatures if has_temps else dummy,
        row_max,
        row_sum,
        out,
        vocab,
        out.stride(0),
        HAS_TEMPS=has_temps,
        BLOCK=BLOCK,
    )
    return out
