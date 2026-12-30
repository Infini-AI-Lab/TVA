"""
Per-tensor fp8 quantization for absorbed MLA, stage 1: the tensor's scale (SGLang)
=================================================================================

Before the batched fp8 GEMMs of DeepSeek's absorbed multi-head latent attention (``q_nope`` times
``w_kc``, the attention output times ``w_vc``), SGLang quantizes the ``bfloat16`` activation
``x`` (``[num_head, num_seq, head_size]``) to ``float8_e4m3fn`` with one ``float32`` scale for the
whole tensor. Stage 1 computes that scale: one program per row ``(seq, head)``, which takes the
row's largest absolute value, at least ``eps``, divides it by ``fp8_max = 448`` and folds the
quotient into the one-element scale ``x_s`` with ``tl.atomic_max``:

    x_s = max(x_s, max over rows of max(max_j |x[h, s, j]|, eps) / fp8_max)

(stage 2, another kernel, then divides by the scale and converts to fp8).

Layouts:

* ``x``: ``[num_head, num_seq, head_size]``, ``bfloat16``, last stride ``1`` (the kernel reads
  ``head_size`` consecutive elements per row), strides ``x.stride(0)`` and ``x.stride(1)``
  (``q_nope.transpose(0, 1)``, a view of a wider tensor);
* ``x_s_out``: ``[1]``, ``float32``, zero at the launch (the callers' ``torch.zeros`` or a slice of
  a zeroed ``BumpAllocator`` buffer).

Provenance: SGLang, commit ``297e54fd10``,
``python/sglang/kernels/ops/quantization/fp8_kernel.py``:

* ``_per_tensor_quant_mla_fp8_stage1``: lines 775-795, copied verbatim with its ``@triton.jit``;
* the host ``per_tensor_quant_mla_fp8_stage1`` is adapted from ``per_tensor_quant_mla_fp8``
  (lines 828-872), whose first launch (lines 848-857) it makes.

Changes from the source:

* ``fp8_kernel.py:15-130``: the SGLang imports, the platform switches and the other module-level
  definitions are removed; the file imports ``torch``, ``triton`` and ``triton.language`` directly.
* ``fp8_kernel.py:102-108``: the module-level ``fp8_max`` (``torch.finfo(torch.float8_e4m3fn).max``
  on CUDA, ``448.0``) is the default argument ``fp8_max=448.0`` of the host.
* ``fp8_kernel.py:828-872``: the host keeps the asserts and the first launch
  (``_per_tensor_quant_mla_fp8_stage1``, lines 848-857) with the same arguments, grid and block size;
  the allocation of ``x_q`` (line 842) and the second launch (``_per_tensor_quant_mla_fp8_stage2``,
  lines 858-870, another kernel) are not copied, and the host returns ``x_s_out``.
* The other kernels and functions of the module are not copied.
* The test under ``if __name__ == "__main__":`` is new.
"""

import torch

import triton
import triton.language as tl


@triton.jit
def _per_tensor_quant_mla_fp8_stage1(
    x_ptr,
    x_s_ptr,
    head_size,
    x_stride_h,
    x_stride_s,
    eps,
    fp8_max,
    BLOCK_SIZE: tl.constexpr,
):
    seq_id = tl.program_id(0)
    head_id = tl.program_id(1)
    offset = tl.arange(0, BLOCK_SIZE)
    mask = offset < head_size

    x_ptr += head_id * x_stride_h + seq_id * x_stride_s
    x = tl.load(x_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    _absmax = tl.maximum(tl.max(tl.abs(x)), eps)

    tl.atomic_max(x_s_ptr, _absmax / fp8_max)


def per_tensor_quant_mla_fp8_stage1(
    x: torch.Tensor, x_s_out: torch.Tensor, eps: float = 1e-12, fp8_max: float = 448.0
) -> torch.Tensor:
    """The scale of ``per_tensor_quant_mla_fp8``: folds ``max(absmax(row), eps) / fp8_max`` of every
    row of ``x`` into ``x_s_out`` (stage 1 only)."""
    assert x.dim() == 3, "`x` is not a 3d-tensor"
    assert (
        x_s_out.shape == (1,)
        and x_s_out.dtype == torch.float32
        and x_s_out.device == x.device
    )

    num_head, num_seq, head_size = x.shape
    BLOCK_SIZE = triton.next_power_of_2(head_size)
    grid = (num_seq, num_head)

    _per_tensor_quant_mla_fp8_stage1[grid](
        x,
        x_s_out,
        head_size,
        x.stride(0),
        x.stride(1),
        eps,
        fp8_max,
        BLOCK_SIZE,
    )
    return x_s_out


if __name__ == "__main__":
    torch.manual_seed(0)
    num_tokens, num_head = 300, 16
    q = torch.randn(num_tokens, num_head, 192, device="cuda", dtype=torch.bfloat16)
    q_nope = q[..., :128]
    x = q_nope.transpose(0, 1)
    x_s = per_tensor_quant_mla_fp8_stage1(x, torch.zeros((1,), dtype=torch.float32, device="cuda"))
    ref = x.float().abs().amax().clamp(min=1e-12) / 448.0
    assert abs(x_s.item() - ref.item()) <= 2.0 ** -22 * ref.item()
    print("ok")
