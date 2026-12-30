"""
Per-token-group fp8 dequantization (SGLang, DP-attention gather)
================================================================

SGLang's variable-length DP gather can send the hidden states over the wire in fp8: each rank
quantizes its rows per token and per group of ``128`` columns (an ``float8_e4m3fn`` payload and one
``float32`` scale per group), the ranks gather payload and scales, and this kernel dequantizes the
gathered rows into the ``bfloat16`` global buffer:

    out[r, c] = bfloat16(float32(q[r, c]) * s[r, c // 128])

One program per row (grid ``(rows,)``); the program walks the row in ``BLOCK = 2048`` columns at a
time (``tl.static_range(0, HIDDEN, BLOCK)``, unrolled at compile time), masking the tail when
``HIDDEN`` is not a multiple of ``BLOCK``.

Layouts:

* ``q``: ``[rows, HIDDEN]``, ``float8_e4m3fn``, contiguous (the gathered payload buffer, a
  ``uint8`` buffer viewed as ``float8_e4m3fn``);
* ``s``: ``[rows, HIDDEN // 128]``, ``float32``, contiguous (the gathered scales);
* ``out``: ``[rows, HIDDEN]``, ``bfloat16``, contiguous (the global DP buffer).

Provenance: SGLang, commit ``297e54fd10``, ``python/sglang/srt/layers/dp_attention.py``:

* ``_dequant_per_token_group_fp8_kernel``: lines 788-807, copied verbatim;
* ``_dp_gather_via_all_gatherv_fp8`` (lines 858-892) and the branch of ``_dp_gather_via_all_gatherv``
  that selects it (lines 963-969): adapted below as ``dequant_per_token_group_fp8``;
* ``_DP_GATHER_FP8_GROUP = 128`` (line 762): the literal ``128`` below.

Changes from the source:

* ``dp_attention.py:1-40``: the SGLang imports are removed; the file imports ``torch``, ``triton``
  and ``triton.language`` directly.
* ``dp_attention.py:762``: the module-level constant ``_DP_GATHER_FP8_GROUP`` is the literal ``128``
  (the file has no module-level assignments).
* ``dp_attention.py:858-892``: the host keeps only the kernel's launch. The quantization of the
  local rows (``sglang_per_token_group_quant_fp8``, another kernel), the grow-only gather buffers
  (``_get_dp_gather_fp8_bufs``) and the two NCCL ``all_gatherv`` calls that fill them are not
  copied: ``dequant_per_token_group_fp8`` takes the gathered payload ``gq`` (``uint8``) and scales
  ``gs`` as arguments and launches the kernel on them exactly as the source does.
* ``dp_attention.py:963-969``: the conditions under which the source takes the fp8 path
  (``global_tokens`` is ``bfloat16`` and its last dimension is a multiple of ``128``) are asserts of
  ``dequant_per_token_group_fp8``; the environment switch ``SGLANG_ENABLE_DP_GATHER_FP8`` is not
  read.
* The other kernels and functions of the module are not copied.
"""

import torch

import triton
import triton.language as tl


@triton.jit
def _dequant_per_token_group_fp8_kernel(
    q_ptr,
    s_ptr,
    out_ptr,
    HIDDEN: tl.constexpr,
    NGROUPS: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    # HIDDEN may not be a multiple of BLOCK (e.g. DeepSeek 7168 vs BLOCK
    # 2048): the tail iteration must be masked or it reads/writes up to
    # BLOCK-1 elements past the row (cross-row corruption + OOB on the last
    # row).  HIDDEN is constexpr, so the mask folds away when it divides.
    for start in tl.static_range(0, HIDDEN, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < HIDDEN
        qv = tl.load(q_ptr + row * HIDDEN + offs, mask=mask, other=0.0).to(tl.float32)
        sv = tl.load(s_ptr + row * NGROUPS + offs // GROUP, mask=mask, other=0.0)
        tl.store(out_ptr + row * HIDDEN + offs, (qv * sv).to(tl.bfloat16), mask=mask)


def dequant_per_token_group_fp8(gq: torch.Tensor, gs: torch.Tensor, global_tokens: torch.Tensor):
    """Dequantize the gathered fp8 rows ``gq`` (``uint8``, ``[rows, hidden]``) with their scales
    ``gs`` (``float32``, ``[rows, hidden // 128]``) into ``global_tokens`` (``bfloat16``,
    ``[rows, hidden]``), as ``_dp_gather_via_all_gatherv_fp8`` does after its gathers."""
    assert global_tokens.dtype == torch.bfloat16 and global_tokens.shape[-1] % 128 == 0
    rows = global_tokens.shape[0]
    hidden = global_tokens.shape[-1]
    assert gq.shape == (rows, hidden) and gs.shape == (rows, hidden // 128)
    _dequant_per_token_group_fp8_kernel[(rows,)](
        gq.view(torch.float8_e4m3fn),
        gs,
        global_tokens,
        HIDDEN=hidden,
        NGROUPS=hidden // 128,
        GROUP=128,
        BLOCK=2048,
    )


if __name__ == "__main__":
    torch.manual_seed(0)
    rows, hidden = 300, 7168
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.float32)
    s = x.view(rows, hidden // 128, 128).abs().amax(-1).clamp(min=1e-10) / 448.0
    q = (x.view(rows, hidden // 128, 128) / s[..., None]).clamp(-448, 448).view(rows, hidden)
    gq = q.to(torch.float8_e4m3fn).view(torch.uint8)
    out = torch.empty(rows, hidden, device="cuda", dtype=torch.bfloat16)
    dequant_per_token_group_fp8(gq, s, out)
    ref = (gq.view(torch.float8_e4m3fn).float().view(rows, hidden // 128, 128) * s[..., None]).view(rows, hidden)
    assert torch.equal(out, ref.to(torch.bfloat16))
    print("ok")
