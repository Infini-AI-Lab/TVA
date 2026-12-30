"""
ReLU² fused with static per-tensor fp8 quantization (vLLM)
==========================================================

The activation of a ReLU² MLP (Nemotron-H's ``relu2``) fused with the input quantization of the
``down_proj`` linear that consumes it, when that linear takes a static per-tensor fp8 input
(``kFp8StaticTensorSym``). Elementwise, on the flattened ``bfloat16`` activation ``x``:

    out[i] = fp8(clamp(float32(bfloat16(relu(x[i])^2)) * (1 / scale), -448, 448)),   NaN kept

``relu(x)^2`` is computed in ``float32`` and rounded to ``bfloat16`` (the standalone ReLU² kernel's
output), widened back, multiplied by the reciprocal of the static scale, clamped to the fp8 range
and stored as ``float8_e4m3fn``; a NaN input gives a NaN. One program per ``BLOCK_SIZE`` consecutive
elements (grid ``(cdiv(numel, BLOCK_SIZE),)``), the tail masked.

Layouts:

* ``x``: ``bfloat16``, contiguous, any shape (``[num_tokens, intermediate_size]`` in the models),
  read as ``x.numel()`` consecutive elements;
* ``scale``: one-element ``float32`` tensor (the linear's ``input_scale``);
* ``output``: ``float8_e4m3fn``, contiguous, ``x``'s shape (a fresh ``torch.empty_like``).

Provenance: vLLM v0.33.0, commit ``4ba787ec99``,
``vllm/model_executor/layers/fusion/relu2_fp8_quant.py``:

* ``_relu_squared_static_fp8_quant_kernel``: lines 18-40, copied verbatim;
* ``relu_squared_static_fp8_quant`` (the host): lines 43-73, adapted below.

Changes from the source:

* ``relu2_fp8_quant.py:4-13``: the vLLM imports (``QuantizedActivation``, ``LinearBase``,
  ``get_fp8_min_max``, ``kFp8StaticTensorSym``, ``current_platform``, ``vllm.triton_utils``) are
  removed; the file imports ``torch``, ``triton`` and ``triton.language`` directly.
* ``relu2_fp8_quant.py:15``: the module-level ``_FP8_MIN, _FP8_MAX = get_fp8_min_max()`` is not kept
  (the file has no module-level assignments); the host passes the literals ``-448.0`` and
  ``448.0``, the values of ``torch.finfo(torch.float8_e4m3fn)`` that ``get_fp8_min_max`` returns
  on CUDA (``vllm/model_executor/layers/quantization/utils/quant_utils.py:99-107``).
* ``relu2_fp8_quant.py:43-56``: the host takes the scale tensor ``scale`` instead of the linear
  (the source reads ``linear.input_scale``), and ``current_platform.fp8_dtype()`` is
  ``torch.float8_e4m3fn``, its value on an H200.
* ``relu2_fp8_quant.py:67-73``: the host returns the fp8 tensor instead of wrapping it in a
  ``QuantizedActivation`` (data, the same scale, the original dtype and shape, the quant key).
"""

import torch

import triton
import triton.language as tl


@triton.jit
def _relu_squared_static_fp8_quant_kernel(
    x_ptr,
    scale_ptr,
    output_ptr,
    num_elements,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    input_is_nan = x != x
    relu = tl.maximum(x, 0.0)
    # Preserve the standalone ReLU2 kernel's BF16 output boundary.
    activated = (relu * relu).to(tl.bfloat16).to(tl.float32)
    # Match O2's Inductor-compiled QuantFP8 reciprocal-then-multiply.
    quantized = activated * (1.0 / tl.load(scale_ptr))
    quantized = tl.maximum(tl.minimum(quantized, FP8_MAX), FP8_MIN)
    # Match the O2 native chain by preserving NaN through the FP8 conversion.
    quantized = tl.where(input_is_nan, x, quantized)
    tl.store(output_ptr + offsets, quantized, mask=mask)


def relu_squared_static_fp8_quant(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """BF16 ReLU2 followed by static per-tensor FP8 quantization."""
    assert x.dtype == torch.bfloat16
    assert x.is_contiguous()
    assert scale.dtype == torch.float32
    assert x.device == scale.device
    assert scale.numel() == 1

    output = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    if x.numel() != 0:
        block_size = min(triton.next_power_of_2(x.shape[-1]), 2048)
        num_warps = min(max(block_size // 256, 1), 4)
        grid = lambda meta: (triton.cdiv(x.numel(), meta["BLOCK_SIZE"]),)
        _relu_squared_static_fp8_quant_kernel[grid](
            x,
            scale,
            output,
            x.numel(),
            FP8_MIN=-448.0,
            FP8_MAX=448.0,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )

    return output


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(300, 7680, device="cuda", dtype=torch.bfloat16) * 4
    x[0, :5] = torch.tensor([float("nan"), float("inf"), -float("inf"), 0.0, -0.0])
    scale = torch.tensor([0.05], device="cuda", dtype=torch.float32)
    out = relu_squared_static_fp8_quant(x, scale)
    act = (torch.relu(x.float()) ** 2).to(torch.bfloat16).float()
    ref = (act * (1.0 / scale)).clamp(-448.0, 448.0)
    ref = torch.where(x.float().isnan(), x.float(), ref).to(torch.float8_e4m3fn)
    o, r = out.float(), ref.float()
    assert torch.equal(o.isnan(), r.isnan())
    assert torch.equal(torch.nan_to_num(o), torch.nan_to_num(r))
    print("ok")
