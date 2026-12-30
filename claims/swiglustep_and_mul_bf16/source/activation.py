"""
Clamped SwiGLU-and-multiply (``swiglustep_and_mul``, Step-3.5's activation)
=============================================================================

For each row of ``input = [gate | up]`` (``2 * d`` elements), the kernel stores
``min(silu(gate), limit) * clamp(up, -limit, limit)`` (``d`` elements), computed in ``float32``
from the ``bfloat16`` inputs and rounded back to the input dtype. ``silu(g) = tl.sigmoid(g) * g``.

The grid is ``(b, cdiv(d, 1024))``: program ``(i, j)`` handles columns ``j * 1024 .. j * 1024 + 1023``
(masked at ``d``) of row ``i``. ``limit`` and ``d`` are ``tl.constexpr``s.

Layouts:

* ``input``: ``[b, 2 * d]``, row stride ``input.stride(0)``, last dimension contiguous; row ``i``
  holds ``gate`` at elements ``i * stride .. i * stride + d - 1`` and ``up`` at the next ``d``;
* ``output``: ``[b, d]``, row stride ``output.stride(0)``, last dimension contiguous.

Provenance: vLLM commit ``4ba787ec99``, ``vllm/model_executor/layers/activation.py``:

* ``_swiglustep_and_mul_kernel``: line 21 (its decorator) to line 47;
* the host ``swiglustep_and_mul_triton``: lines 50-70;
* ``SwigluStepAndMul``: line 510 (its decorator) to line 552.

Changes from the source:

* The imports (``activation.py:5-16``): ``triton`` and ``triton.language as tl`` are imported
  directly instead of through ``vllm.triton_utils``; ``math``, ``vllm.ir``, ``vllm.logger`` (and
  the module's ``logger``), ``vllm.model_executor.custom_op``, ``vllm.platforms`` and
  ``vllm.utils.collection_utils`` are not imported (used only by the code not copied).
* ``_swiglustep_and_mul_kernel`` (``activation.py:21-47``) and the host
  ``swiglustep_and_mul_triton`` (``activation.py:50-70``) are copied verbatim.
* ``SwigluStepAndMul`` (``activation.py:510-552``) is copied without its
  ``@CustomOp.register("swiglustep_and_mul")`` decorator, as an ``nn.Module`` instead of a
  ``CustomOp`` (vLLM's dispatch, which calls ``forward_cuda`` on CUDA), and without
  ``forward_xpu`` (another backend's kernel) and ``extra_repr``; ``__init__``,
  ``forward_native`` and ``forward_cuda`` are verbatim. The other activations of the file are
  not copied.
* ``reference`` (``forward_native`` in ``float64``) and the test under ``__main__`` are new.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import triton
import triton.language as tl


@triton.jit
def _swiglustep_and_mul_kernel(
    o_ptr,
    o_stride,
    x_ptr,
    x_stride,
    limit: tl.constexpr,
    d: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
) -> None:
    i = tl.program_id(axis=0).to(tl.int64)
    j = tl.program_id(axis=1)
    o_row_ptr = o_ptr + o_stride * i
    x_row_ptr = x_ptr + x_stride * i
    offsets = j * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < d

    gate = tl.load(x_row_ptr + offsets, mask=mask).to(tl.float32)
    up = tl.load(x_row_ptr + offsets + d, mask=mask).to(tl.float32)

    gate_silu = tl.sigmoid(gate) * gate
    gate_clamped = tl.minimum(gate_silu, limit)
    up_clamped = tl.minimum(tl.maximum(up, -limit), limit)

    result = gate_clamped * up_clamped
    result = result.to(x_ptr.dtype.element_ty)
    tl.store(o_row_ptr + offsets, result, mask=mask)


def swiglustep_and_mul_triton(
    output: torch.Tensor, input: torch.Tensor, limit: float = 7.0
):
    b, n = input.shape
    assert input.ndim == 2
    assert n % 2 == 0
    d = n // 2

    def grid(meta):
        return (b, triton.cdiv(d, meta["BLOCK_SIZE"]))

    _swiglustep_and_mul_kernel[grid](
        output,
        output.stride(0),
        input,
        input.stride(0),
        limit=limit,
        d=d,
        BLOCK_SIZE=1024,
    )


class SwigluStepAndMul(nn.Module):
    """An activation function for SwiGLU with clamping.

    Computes x -> silu(x[:d]).clamp(max=limit) * x[d:].clamp(-limit, limit)
    where d = x.shape[-1] // 2.

    Shapes:
        x: (num_tokens, 2 * d) or (batch_size, seq_len, 2 * d)
        return: (num_tokens, d) or (batch_size, seq_len, d)
    """

    def __init__(self, limit: float = 7.0):
        super().__init__()
        if limit is None:
            raise ValueError("SwigluStepAndMul requires limit to be set.")
        self.limit = limit

    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        """PyTorch-native implementation equivalent to forward()."""
        gate, up = x.chunk(2, dim=-1)
        gate = F.silu(gate)
        gate = gate.clamp(max=self.limit)
        up = up.clamp(min=-self.limit, max=self.limit)
        return gate * up

    def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        output_shape = x.shape[:-1] + (d,)
        out = torch.empty(output_shape, dtype=x.dtype, device=x.device)
        swiglustep_and_mul_triton(out, x, self.limit)
        return out


def reference(x: torch.Tensor, limit: float) -> torch.Tensor:
    """``forward_native`` in ``float64``."""
    xd = x.double()
    gate, up = xd.chunk(2, dim=-1)
    return F.silu(gate).clamp(max=limit) * up.clamp(min=-limit, max=limit)


if __name__ == "__main__":
    torch.manual_seed(0)
    # Step-3.5-Flash: limit 7.0 (the routed experts) and 16 (a shared expert), d = 1280 / tp.
    for limit in (7.0, 16):
        layer = SwigluStepAndMul(limit)
        for tokens, d in [(1, 1280), (7, 640), (33, 160), (5, 100), (256, 1280)]:
            x = torch.randn(tokens, 2 * d, device="cuda", dtype=torch.bfloat16) * 8
            y = layer.forward_cuda(x)
            ref = reference(x, limit)
            err = (y.double() - ref).abs().max().item()
            print(f"limit {limit:4} tokens {tokens:3d} d {d:5d}: max |y - ref| = {err:.3e}")
