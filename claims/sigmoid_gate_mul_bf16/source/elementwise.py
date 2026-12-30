"""
Sigmoid-gated row scaling (``sigmoid_gate_mul_broadcast``, SGLang)
===================================================================

For ``x`` of shape ``(N, D)`` and ``gate`` of shape ``(N, 1)``, the kernel stores
``x * sigmoid(gate)``: row ``i`` of ``x`` times the sigmoid of the row's scalar gate, computed in
``float32`` and rounded back to the dtype of ``x``. One program per row: program ``i`` loads
``gate[i]``, widens it to ``float32`` and takes ``tl.sigmoid`` of it, then loads the ``D``
elements of row ``i`` (a block of ``BLOCK_SIZE = next_power_of_2(D)`` lanes, masked at ``D``),
multiplies them by the sigmoid and stores the products in row ``i`` of ``out``.

Layouts (all contiguous): ``x`` and ``out`` ``[N, D]`` (row ``i`` at elements
``i * D .. i * D + D - 1``), ``gate`` ``[N, 1]`` (element ``i`` at ``i``).

Provenance: SGLang commit ``297e54fd10``,
``python/sglang/kernels/ops/elementwise/elementwise.py``:

* ``_sigmoid_gate_mul_broadcast_kernel``: line 115 (its decorator) to line 135;
* the host ``sigmoid_gate_mul_broadcast``: lines 138-155.

Changes from the source:

* The imports (``elementwise.py:1-10``): ``torch``, ``triton`` and ``triton.language`` are kept;
  ``torch.fx.experimental.symbolic_shapes``, ``sglang.kernels.jit.utils`` and
  ``sglang.srt.batch_invariant_ops`` are not imported (only the code not copied uses them), and
  ``_is_hip = is_hip()`` (``sglang.srt.utils.is_hip``) is computed here as
  ``torch.version.hip is not None``, which is what ``is_hip`` returns.
* ``_sigmoid_gate_mul_broadcast_kernel`` (``elementwise.py:115-135``) and the host
  ``sigmoid_gate_mul_broadcast`` (``elementwise.py:138-155``) are copied verbatim. The file's other
  kernels and hosts are not copied.
* ``reference`` (``x * sigmoid(gate)`` in ``float64``) and the test under ``__main__`` are new.
"""

import torch
import triton
import triton.language as tl

_is_hip = torch.version.hip is not None


@triton.jit
def _sigmoid_gate_mul_broadcast_kernel(
    out_ptr,
    gate_ptr,
    x_ptr,
    hidden_dim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    g = tl.load(gate_ptr + row).to(tl.float32)
    g = tl.sigmoid(g)

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < hidden_dim
    x = tl.load(x_ptr + row * hidden_dim + offs, mask=mask).to(tl.float32)
    out = x * g
    tl.store(
        out_ptr + row * hidden_dim + offs,
        out.to(x_ptr.dtype.element_ty),
        mask=mask,
    )


def sigmoid_gate_mul_broadcast(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Compute ``x * sigmoid(gate)`` where gate is (N, 1) and x is (N, D)."""
    bs, hidden_dim = x.shape
    out = torch.empty_like(x)
    BLOCK_SIZE = triton.next_power_of_2(hidden_dim)
    max_warps = 16 if _is_hip else 32
    num_warps = max(
        min(triton.next_power_of_2(triton.cdiv(hidden_dim, 8 * 32)), max_warps), 4
    )
    _sigmoid_gate_mul_broadcast_kernel[(bs,)](
        out,
        gate,
        x,
        hidden_dim=hidden_dim,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
    )
    return out


def reference(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``x * sigmoid(gate)`` in ``float64``."""
    return x.double() * torch.sigmoid(gate.double())


if __name__ == "__main__":
    torch.manual_seed(0)
    # Qwen MoE shared-expert gating: (tokens, hidden_size) and a (tokens, 1) gate, bfloat16.
    for bs, d in [(1, 2048), (7, 3584), (256, 2048), (33, 4096), (5, 100), (16, 16384)]:
        x = torch.randn(bs, d, device="cuda", dtype=torch.bfloat16)
        gate = torch.randn(bs, 1, device="cuda", dtype=torch.bfloat16) * 4
        y = sigmoid_gate_mul_broadcast(x, gate)
        err = (y.double() - reference(x, gate)).abs().max().item()
        print(f"bs {bs:4d} d {d:5d}: max |y - ref| = {err:.3e}")
