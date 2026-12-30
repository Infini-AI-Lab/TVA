# SPDX-License-Identifier: Apache-2.0
"""
Gemma RMSNorm, one program per row (SGLang, MiniMax-M3)
=======================================================

Each row of ``x`` is scaled by the inverse of its root mean square and multiplied by
``1 + weight``: ``out[m, :] = x[m, :] * rstd * (1 + weight)`` with
``rstd = 1 / sqrt(sum_n x[m, n]^2 / n_cols + eps)``, computed in ``float32`` (the sum of squares
along a tree, ``/ n_cols``, ``+ eps``, ``tl.sqrt``, ``1.0 /``) and rounded to the output's dtype on
the store. One program normalises one row; the row length ``n_cols`` is padded to the power of two
``BLOCK_N``. The input is read through a row stride and a column stride (a view of a wider tensor);
the output is a fresh contiguous ``[m, n]`` tensor.

Layouts:

* ``x``: ``[m, n_cols]``, row stride ``x2.stride(0)``, column stride ``x2.stride(1)``, ``bfloat16``;
* ``weight``: ``[n_cols]``, the dtype of the module's parameter (``bfloat16``);
* ``out`` (``torch.empty``): ``[m, n_cols]``, contiguous, the dtype of ``x``.

Provenance: SGLang (commit ``297e54fd10``),
``python/sglang/kernels/ops/layernorm/minimax_m3_rmsnorm.py``:

* ``_gemma_rmsnorm_kernel``: ``minimax_m3_rmsnorm.py:18-44``;
* ``_num_warps``: ``minimax_m3_rmsnorm.py:89-94``;
* ``gemma_rmsnorm``, the host: ``minimax_m3_rmsnorm.py:97-116``;
* its caller, ``GemmaRMSNorm.forward_hip``: ``python/sglang/srt/layers/layernorm.py:1180-1193``.

Changes from the source:

* ``minimax_m3_rmsnorm.py:2-10``: the module docstring is replaced by this one.
* ``minimax_m3_rmsnorm.py:18-44``: the kernel, verbatim (with its comment).
* ``minimax_m3_rmsnorm.py:47-86`` (``_gemma_fused_add_rmsnorm_kernel``) and
  ``minimax_m3_rmsnorm.py:119-152`` (``gemma_fused_add_rmsnorm``): the module's other kernel and its
  host are not copied.
* ``minimax_m3_rmsnorm.py:89-116`` (``_num_warps``, ``gemma_rmsnorm``): verbatim.
* ``reference`` and the test under ``__main__`` are new.
"""

import torch
import triton
import triton.language as tl


# Gemma (1 + weight) RMSNorm over strided rows; no other Triton RMSNorm covers that.
@triton.jit
def _gemma_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    n_cols,
    stride_row,
    stride_col,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride_row + cols * stride_col, mask=mask, other=0.0).to(
        tl.float32
    )
    var = tl.sum(x * x, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    out = x * rstd * (1.0 + w)
    tl.store(
        out_ptr + row * n_cols + cols,
        out.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def _num_warps(block_n: int) -> int:
    if block_n >= 4096:
        return 16
    if block_n >= 1024:
        return 8
    return 4


def gemma_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Gemma RMSNorm = normalize(x) * (1 + weight), fp32 math, single pass."""
    orig_shape = x.shape
    n = orig_shape[-1]
    x2 = x.reshape(-1, n)
    m = x2.shape[0]
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    block_n = triton.next_power_of_2(n)
    _gemma_rmsnorm_kernel[(m,)](
        x2,
        weight,
        out,
        n,
        x2.stride(0),
        x2.stride(1),
        eps,
        BLOCK_N=block_n,
        num_warps=_num_warps(block_n),
    )
    return out.reshape(orig_shape)


def reference(x, weight, eps=1e-6):
    """normalize(x) * (1 + weight) in float64, over the last dimension."""
    xd = x.double()
    rstd = 1.0 / torch.sqrt((xd * xd).mean(-1, keepdim=True) + eps)
    return xd * rstd * (1.0 + weight.double())


if __name__ == "__main__":
    DEVICE = triton.runtime.driver.active.get_active_torch_device()
    gen = torch.Generator().manual_seed(0)
    # (rows, width, view): a hidden-size norm on a few tokens, the per-head q/k norms (head_dim 128,
    # contiguous), and the index key's norm on a column slice of a wider projection (row stride
    # wider than the row).
    cases = [(1, 3072, None), (7, 3072, None), (256, 128, None), (33, 128, 384), (5, 1000, None)]
    for rows, n, width in cases:
        base = (torch.randn((rows, width or n), generator=gen) * 2).to(device=DEVICE, dtype=torch.bfloat16)
        x = base[:, -n:] if width else base
        w = (torch.randn((n,), generator=gen) * 0.1).to(device=DEVICE, dtype=torch.bfloat16)
        y = gemma_rmsnorm(x, w, 1e-6)
        y_ref = reference(x, w)
        assert y.dtype == torch.bfloat16 and y.shape == x.shape
        err = ((y.double() - y_ref).abs() / (y_ref.abs() + 1e-30)).max().item()
        print(f"rows {rows} n {n} row stride {x.stride(0)}: max relative error {err:.2e}")
        # bfloat16 rounds to 2^-9 relative (at most 2^-8 next to a power of two).
        assert err < 2 ** -7, err
    print("gemma_rmsnorm matches the float64 reference")
