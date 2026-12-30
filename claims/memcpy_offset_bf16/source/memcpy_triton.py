"""
Offset/size-driven device memcpy (``memcpy_triton``)
====================================================

Data-parallel attention keeps each rank's tokens in a local buffer ``[local_rows, ...]`` and all
ranks' tokens in a global buffer ``[global_rows, ...]``, the ranks' rows back to back. The gather
copies a rank's ``sz`` rows into the global buffer at row ``offset``; the scatter copies them back
from row ``offset``. Both ``offset`` and ``sz`` are one-element integer tensors on the device (the
host does not synchronise to read them), so the kernel loads them and copies the first
``sz * chunk_size`` elements, offsetting the source (``offset_src``) or the destination by
``offset * chunk_size`` elements, where ``chunk_size`` is the number of elements of a row. One
program copies a block of 8192 elements (``BLOCK_SIZE``); the grid covers the smaller of the two
buffers.

Provenance: SGLang v0.5.23, commit ``297e54fd10``,
``python/sglang/kernels/ops/memory/memcpy_triton.py``:

* ``memcpy_triton_kernel``: ``memcpy_triton.py:11-34``;
* the helper ``prod`` and the host ``memcpy_triton``: ``memcpy_triton.py:37-49``;
* ``memcpy_cpu``, the code base's own PyTorch version of the same copy (its CPU path), is copied
  from ``python/sglang/srt/layers/dp_attention.py:617-641``, as a reference.

Changes from the source:

* ``memcpy_triton_kernel``, ``prod`` and ``memcpy_triton`` are copied verbatim (the source has no
  autotuning or heuristics on the kernel); the module's imports are those the copied code uses,
  plus ``torch`` for the reference and the test.
* ``memcpy_cpu`` (from ``dp_attention.py``) is added as a reference (verbatim, with its comments),
  and the ``__main__`` test is new.
"""

import functools

import torch
import triton
import triton.language as tl


@triton.jit
def memcpy_triton_kernel(
    dst_ptr,
    src_ptr,
    offset_ptr,
    sz_ptr,
    offset_src: tl.constexpr,
    chunk_size,  # multiplied for offset and sz
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0).to(tl.int64)
    offset = tl.load(offset_ptr).to(tl.int64) * chunk_size
    sz = tl.load(sz_ptr).to(tl.int64) * chunk_size

    start_index = pid * BLOCK_SIZE
    offs = tl.arange(0, BLOCK_SIZE)
    mask = start_index + offs < sz

    if offset_src:
        data = tl.load(src_ptr + offset + start_index + offs, mask=mask)
        tl.store(dst_ptr + start_index + offs, data, mask=mask)
    else:
        data = tl.load(src_ptr + start_index + offs, mask=mask)
        tl.store(dst_ptr + offset + start_index + offs, data, mask=mask)


def prod(x):
    return functools.reduce(lambda a, b: a * b, x, 1)


def memcpy_triton(dst, src, dim, offset, sz, offset_src):
    max_size = min(src.numel(), dst.numel())
    assert dim == 0, "dim != 0 unsupported"
    assert src.shape[1:] == dst.shape[1:], "src and dst must have same shape"
    chunk_size = prod(src.shape[1:])
    BLOCK_SIZE = 8192
    grid = (triton.cdiv(max_size, BLOCK_SIZE),)

    memcpy_triton_kernel[grid](dst, src, offset, sz, offset_src, chunk_size, BLOCK_SIZE)


# TODO: write c++ kernel for cpu
def memcpy_cpu(dst, src, dim, offset, sz, offset_src):
    assert dim == 0, "Only dim=0 supported"
    assert src.shape[1:] == dst.shape[1:], "src and dst must have same trailing shape"

    total_rows_dst, total_rows_src = dst.shape[0], src.shape[0]
    dst_start, src_start = 0, 0

    if offset_src:
        # src[offset:] → dst[0:]
        src_start = offset
        dst_start = 0
    else:
        # src[0:] → dst[offset:]
        src_start = 0
        dst_start = offset

    dst_end = min(dst_start + sz, total_rows_dst)
    src_end = min(src_start + sz, total_rows_src)
    actual_sz = min(dst_end - dst_start, src_end - src_start)

    if actual_sz <= 0:
        return

    dst[dst_start : dst_start + actual_sz].copy_(src[src_start : src_start + actual_sz])


if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cuda"
    # (rows of the global buffer, rows of the local buffer, hidden size, offset dtype, size dtype)
    cases = [
        (2048, 256, 7168, torch.int64, torch.int64),
        (1024, 128, 4096, torch.int64, torch.int32),
        (512, 64, 4096, torch.int32, torch.int32),
        (37, 5, 2880, torch.int64, torch.int64),
    ]
    for g_rows, l_rows, hidden, odt, sdt in cases:
        for offset_src in (False, True):
            n = l_rows - 3
            off = g_rows - l_rows
            glob = torch.randn(g_rows, hidden, device=dev, dtype=torch.bfloat16)
            loc = torch.randn(l_rows, hidden, device=dev, dtype=torch.bfloat16)
            if offset_src:
                dst, src = loc, glob
            else:
                dst, src = glob, loc
            ref = dst.clone().cpu()
            memcpy_cpu(ref, src.cpu(), 0, off, n, offset_src)
            memcpy_triton(dst, src, 0, torch.tensor(off, device=dev, dtype=odt),
                          torch.tensor(n, device=dev, dtype=sdt), offset_src)
            torch.cuda.synchronize()
            assert torch.equal(dst.cpu().view(torch.int16), ref.view(torch.int16)), (g_rows, offset_src)
    print("ok")
