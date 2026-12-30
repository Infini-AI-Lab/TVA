"""
RMSNorm forward, one program per row (vLLM, Inkling)
====================================================

Each row of ``x`` is scaled by the inverse of its root mean square and multiplied by ``weight``:
``y[m, :] = x[m, :] * rstd[m] * weight`` with ``rstd[m] = 1 / sqrt(sum_n x[m, n]^2 / n_cols + eps)``,
computed in ``float32`` (the sum of squares along a tree, ``/ n_cols``, ``+ eps``, ``tl.math.rsqrt``)
and rounded to the output's dtype on the store. ``rstd`` is written as well. One program normalises
one row; the row length ``n_cols`` is padded to the power of two ``block_size_n``. The host uses this
kernel for rows longer than 2048 (``block_size_n >= 4096``); Inkling's hidden size is 6144.

Layouts:

* ``x``: ``[n_rows, n_cols]``, row stride ``x.stride(0)``, unit column stride, ``bfloat16``;
* ``weight``: ``[n_cols]``, ``bfloat16``;
* ``y`` (``torch.empty_like(x)``): ``[n_rows, n_cols]``, row stride ``y.stride(0)``, the dtype of ``x``;
* ``rstd`` (``torch.empty``): ``[n_rows]``, ``float32``.

Provenance: vLLM v0.33.0 (commit ``4ba787ec99``), ``vllm/models/inkling/nvidia/ops/norm.py``:

* ``_rmsnorm_fwd_kernel``: ``norm.py:35-60``;
* ``rmsnorm``, the host: ``norm.py:370-414``, with ``_get_num_warps_from_block_size``
  (``norm.py:14-21``) and ``_MAX_FUSED_SIZE`` (``norm.py:11``);
* its caller, ``InklingRMSNorm.forward``: ``vllm/models/inkling/nvidia/layernorm.py:20-26``.

Changes from the source:

* ``norm.py:9``: ``from vllm.triton_utils import tl, triton`` (vLLM's re-export of Triton) is
  written ``import triton`` and ``import triton.language as tl``; ``from functools import
  lru_cache`` (``norm.py:5``) is dropped with the helpers that used it.
* ``norm.py:24-32`` (``_largest_power_of_2``, ``_get_grid_size_for_mem_bw_kernel``), ``norm.py:63-106``
  (``_rmsnorm_fwd_kernel_block_m``) and ``norm.py:109-367`` (``_add_rmsnorm_fwd_kernel``,
  ``add_rmsnorm``, ``_embed_rmsnorm_kernel``, ``embed_rmsnorm``, ``_embed_dual_rmsnorm_cat_kernel``,
  ``embed_dual_rmsnorm_cat``): the module's other kernels and hosts are not copied.
* ``norm.py:35-60``: the kernel, verbatim.
* ``norm.py:370-414`` (``rmsnorm``): the branch for ``block_size_m > 1`` (``n_cols <= 2048``), which
  launches the other kernel (``_rmsnorm_fwd_kernel_block_m``, ``norm.py:398-414``), is replaced by an
  assert. The rest (the asserts, the allocations, ``block_size_n``, the size check, ``num_warps``
  and the launch) is the host's.
* ``reference`` and the test under ``__main__`` are new.
"""

import torch

import triton
import triton.language as tl

_MAX_FUSED_SIZE = 65536


def _get_num_warps_from_block_size(block_size: int) -> int:
    if block_size >= 32768:
        return 32
    if block_size >= 8192:
        return 16
    if block_size >= 2048:
        return 8
    return 4


@triton.jit
def _rmsnorm_fwd_kernel(
    x_ptr,
    weight_ptr,
    y_ptr,
    rstd_ptr,
    eps,
    x_stride_0,
    y_stride_0,
    n_cols,
    block_size_n: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    offs_n = tl.arange(0, block_size_n)
    mask_n = offs_n < n_cols

    weight = tl.load(weight_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + pid_m * x_stride_0 + offs_n, mask=mask_n, other=0.0).to(
        tl.float32
    )
    row_var = tl.sum(x * x, axis=0) / n_cols
    rstd = tl.math.rsqrt(row_var + eps)
    tl.store(rstd_ptr + pid_m, rstd)

    y = x * rstd * weight
    tl.store(y_ptr + pid_m * y_stride_0 + offs_n, y, mask=mask_n)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    assert x.ndim == 2, f"{x.shape=}"
    assert weight.ndim == 1, f"{weight.shape=}"
    n_rows, n_cols = x.shape
    assert weight.shape[0] == n_cols, f"{weight.shape=} {x.shape=}"
    y = torch.empty_like(x)
    rstd = torch.empty((n_rows,), dtype=torch.float32, device=x.device)

    block_size_n = triton.next_power_of_2(n_cols)
    max_block_size_n = _MAX_FUSED_SIZE // x.element_size()
    if max_block_size_n < block_size_n:
        raise RuntimeError(f"Large {n_cols=} is not supported")
    block_size_m = max(1, 4096 // block_size_n)
    num_warps = _get_num_warps_from_block_size(block_size_n)

    # vLLM launches another kernel (_rmsnorm_fwd_kernel_block_m) when block_size_m > 1.
    assert block_size_m == 1
    _rmsnorm_fwd_kernel[(n_rows,)](
        x,
        weight,
        y,
        rstd,
        eps,
        x.stride(0),
        y.stride(0),
        n_cols,
        block_size_n,
        num_warps=num_warps,
    )
    return y


def reference(x, weight, eps=1e-6):
    """The normalised rows and 1 / sqrt(mean x^2 + eps), in float64."""
    xd = x.double()
    rstd = 1.0 / torch.sqrt((xd * xd).mean(-1) + eps)
    return xd * rstd[:, None] * weight.double(), rstd


if __name__ == "__main__":
    DEVICE = triton.runtime.driver.active.get_active_torch_device()
    gen = torch.Generator().manual_seed(0)
    # (n_rows, n_cols): Inkling's hidden size 6144 on 1, 7 and 256 tokens (vLLM's tests,
    # tests/models/inkling/test_mtp_input_fusion.py:36-37) and a prefill chunk; the shortest and
    # longest rows of this path.
    for n_rows, n_cols in [(1, 6144), (7, 6144), (256, 6144), (8192, 6144), (5, 2049), (3, 32768)]:
        x = (torch.randn((n_rows, n_cols), generator=gen) * 2).to(device=DEVICE, dtype=torch.bfloat16)
        w = torch.randn((n_cols,), generator=gen).to(device=DEVICE, dtype=torch.bfloat16)
        y = rmsnorm(x, w, 1e-6)
        y_ref, _ = reference(x, w)
        assert y.dtype == torch.bfloat16 and y.shape == x.shape
        err = ((y.double() - y_ref).abs() / (y_ref.abs() + 1e-30)).max().item()
        print(f"n_rows {n_rows} n_cols {n_cols}: y max relative error {err:.2e}")
        # bfloat16 rounds to 2^-9 relative (at most 2^-8 next to a power of two).
        assert err < 2 ** -7, err
    print("rmsnorm matches the float64 reference")
