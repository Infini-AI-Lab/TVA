"""
Query index pointers of a ragged speculative-verify batch (SGLang)
==================================================================

A speculative-decoding verify step checks ``bs`` requests at once; request ``b`` verifies
``verify_lens[b]`` tokens, and the tokens of all requests are packed one request after another.
The attention backends need, for each request, where its tokens start: ``qo_indptr`` (``bs + 1``
entries, ``qo_indptr[0] = 0`` and ``qo_indptr[b + 1] = verify_lens[0] + ... + verify_lens[b]``,
the inclusive running sum) and ``extend_start_loc`` (``bs`` entries, ``extend_start_loc[b] =
qo_indptr[b]``, the exclusive running sum). One program loads the lengths into a block of
``BLOCK`` lanes (``BLOCK`` the next power of two of ``bs``), takes ``tl.cumsum`` of them in
``int32``, and stores both sums.

Layouts:

* ``verify_lens``: ``[bs]``, ``int32`` (every caller converts it to ``int32`` first);
* ``qo_indptr`` (output): ``[bs + 1]``, ``int32``;
* ``extend_start_loc`` (output): ``[bs]``, ``int32``.

Provenance: SGLang v0.5.23, commit ``297e54fd10``,
``python/sglang/kernels/ops/speculative/ragged_verify_kernels.py``. Its caller is
``RaggedVerifyLayout._assemble_device`` (``python/sglang/srt/speculative/ragged_verify.py:92-116``),
through ``BuildQoIndptr.execute`` (``ragged_verify_kernels.py:143-147``) on a CUDA tensor.

Changes from the source:

* ``_qo_indptr_kernel`` (``ragged_verify_kernels.py:167-182``) and the host
  ``build_qo_indptr_triton`` (``:185-199``) are copied verbatim, with the ``@triton.jit``
  decorator (the source has no autotuning or heuristics on the kernel). ``build_qo_indptr``
  (``:158-164``), the torch path of the same computation, is copied verbatim as the test's
  reference.
* ``QoIndptrResult`` (``:138-140``) is a ``typing.NamedTuple`` with the same two fields instead of
  a ``msgspec.Struct`` (the ``msgspec`` import, ``:3``, is dropped): only the result's container changes.
* Not copied: the dispatch class ``BuildQoIndptr`` (``:143-155``, which selects
  ``build_qo_indptr_triton`` for a CUDA tensor), and the other kernel of the file with its host
  code (``PaddedToBucket``, ``pad_verify_lens_to_bucket``, ``_padded_to_bucket_kernel``,
  ``pad_verify_lens_to_bucket_triton``, ``:9-135``).
* The test under ``if __name__ == "__main__":`` is new.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl


class QoIndptrResult(NamedTuple):
    qo_indptr: torch.Tensor
    extend_start_loc: torch.Tensor


def build_qo_indptr(*, verify_lens: torch.Tensor) -> QoIndptrResult:
    verify_lens = verify_lens.to(torch.int32)
    cumsum = torch.cumsum(verify_lens, dim=0).to(torch.int32)
    zero = torch.zeros(1, dtype=torch.int32, device=verify_lens.device)
    qo_indptr = torch.cat([zero, cumsum])
    extend_start_loc = qo_indptr[:-1].clone()
    return QoIndptrResult(qo_indptr=qo_indptr, extend_start_loc=extend_start_loc)


@triton.jit
def _qo_indptr_kernel(
    verify_lens_ptr,
    qo_indptr_ptr,
    extend_start_loc_ptr,
    bs,
    BLOCK: tl.constexpr,
):
    idx = tl.arange(0, BLOCK)
    valid = idx < bs
    vl = tl.load(verify_lens_ptr + idx, mask=valid, other=0).to(tl.int32)
    incl = tl.cumsum(vl, axis=0)
    excl = incl - vl
    tl.store(qo_indptr_ptr, 0)
    tl.store(qo_indptr_ptr + 1 + idx, incl, mask=valid)
    tl.store(extend_start_loc_ptr + idx, excl, mask=valid)


def build_qo_indptr_triton(*, verify_lens: torch.Tensor) -> QoIndptrResult:
    bs = verify_lens.shape[0]
    device = verify_lens.device
    verify_lens = verify_lens.contiguous()
    qo_indptr = torch.empty(bs + 1, dtype=torch.int32, device=device)
    extend_start_loc = torch.empty(bs, dtype=torch.int32, device=device)
    BLOCK = triton.next_power_of_2(max(bs, 1))
    _qo_indptr_kernel[(1,)](
        verify_lens,
        qo_indptr,
        extend_start_loc,
        bs,
        BLOCK=BLOCK,
    )
    return QoIndptrResult(qo_indptr=qo_indptr, extend_start_loc=extend_start_loc)


if __name__ == "__main__":
    for lens in ([1], [4, 1, 7], [3] * 129, list(range(1, 65)), [8] * 1024):
        vl = torch.tensor(lens, dtype=torch.int32, device="cuda")
        got = build_qo_indptr_triton(verify_lens=vl)
        ref = build_qo_indptr(verify_lens=vl)
        assert torch.equal(got.qo_indptr, ref.qo_indptr), lens
        assert torch.equal(got.extend_start_loc, ref.extend_start_loc), lens
    print("ok")
