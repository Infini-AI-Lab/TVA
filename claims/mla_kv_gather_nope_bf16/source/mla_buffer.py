"""
MLA KV-cache gather, no-RoPE part (``get_mla_kv_buffer_kernel_norope``)
=======================================================================

An MLA KV pool keeps, per layer, one row of ``kv_cache_dim`` values per KV slot: the compressed
latent (``kv_lora_rank`` values) followed by the RoPE part (``qk_rope_head_dim`` values). For a
model without the RoPE part (``qk_rope_head_dim == 0``, a "NoPE" MLA model), reading the cached
rows of a list of slots ``loc`` into a fresh ``[n_loc, 1, kv_lora_rank]`` tensor is this kernel:
program ``t`` loads ``loc[t]`` and copies the first ``nope_dim`` values of row ``loc[t]`` of the
pool into row ``t`` of ``cache_k_nope``, in one block of ``nope_dim`` lanes (so ``nope_dim`` must
be a power of two).

Layouts:

* ``kv_buffer``: ``[size + page_size, 1, kv_cache_dim]``, row stride ``kv_buffer.stride(0)``
  (``kv_cache_dim``), unit column stride;
* ``cache_k_nope`` (the output): ``[n_loc, 1, nope_dim]``, row stride
  ``cache_k_nope.stride(0)``, unit column stride;
* ``loc``: ``[n_loc]``, contiguous, the slots (``int32`` in the code base's callers).

Provenance: SGLang v0.5.23, commit ``297e54fd10``,
``python/sglang/kernels/ops/kvcache/mla_buffer.py``:

* ``get_mla_kv_buffer_kernel_norope``: ``mla_buffer.py:546-564`` (here lines 51-69);
* the host ``get_mla_kv_buffer_triton``: ``mla_buffer.py:567-601``.

Changes from the source:

* ``get_mla_kv_buffer_kernel_norope`` is copied verbatim (the source has no autotuning or
  heuristics on the kernel).
* ``get_mla_kv_buffer_triton`` is copied verbatim through its no-RoPE launch (source lines 567-588,
  here lines 72-94, but for line 84); its RoPE branch (source lines 590-601), which launches the
  file's other kernel ``get_mla_kv_buffer_kernel``, is dropped, and line 84, an ``assert`` that
  no RoPE part is passed, is added.
* The file's other kernels and hosts (the ``set_mla_kv_buffer*`` writers, source lines 13-509,
  and ``get_mla_kv_buffer_kernel``, source lines 512-543) and the imports only they use
  (``is_arch_support_pdl``, ``get_parallel``) are dropped.
* ``get_mla_kv_buffer_torch`` (a PyTorch reference, lines 97-101) and the ``__main__`` test
  (lines 104-120) are new.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def get_mla_kv_buffer_kernel_norope(
    kv_buffer_ptr,
    cache_k_nope_ptr,
    loc_ptr,
    buffer_stride: tl.constexpr,
    nope_stride: tl.constexpr,
    nope_dim: tl.constexpr,
):
    pid_loc = tl.program_id(0)
    loc = tl.load(loc_ptr + pid_loc).to(tl.int64)
    loc_src_ptr = kv_buffer_ptr + loc * buffer_stride

    nope_offs = tl.arange(0, nope_dim)
    nope_src = tl.load(loc_src_ptr + nope_offs)
    tl.store(
        cache_k_nope_ptr + pid_loc * nope_stride + nope_offs,
        nope_src,
    )


def get_mla_kv_buffer_triton(
    kv_buffer: torch.Tensor,
    loc: torch.Tensor,
    cache_k_nope: torch.Tensor,
    cache_k_rope: Optional[torch.Tensor] = None,
):
    # The source data type will be implicitly converted to the target data type.
    nope_dim = cache_k_nope.shape[-1]  # 512
    n_loc = loc.numel()
    grid = (n_loc,)

    has_rope = cache_k_rope is not None and cache_k_rope.numel() > 0
    assert not has_rope, "the RoPE branch launches another kernel"
    if not has_rope:
        get_mla_kv_buffer_kernel_norope[grid](
            kv_buffer,
            cache_k_nope,
            loc,
            kv_buffer.stride(0),
            cache_k_nope.stride(0),
            nope_dim,
        )
        return


def get_mla_kv_buffer_torch(
    kv_buffer: torch.Tensor, loc: torch.Tensor, nope_dim: int
) -> torch.Tensor:
    rows = kv_buffer.view(kv_buffer.shape[0], -1)
    return rows[loc.long(), :nope_dim].unsqueeze(1)


if __name__ == "__main__":
    torch.manual_seed(0)
    for n_loc, slots, kv_lora_rank, loc_dtype in [
        (1, 64, 512, torch.int32),
        (333, 4096, 512, torch.int32),
        (5000, 65536, 512, torch.int64),
        (17, 300, 256, torch.int32),
    ]:
        kv_buffer = torch.randn(slots, 1, kv_lora_rank, device="cuda").to(torch.bfloat16)
        loc = torch.randint(0, slots, (n_loc,), dtype=loc_dtype, device="cuda")
        cache_k_nope = torch.empty(
            (n_loc, 1, kv_lora_rank), dtype=torch.bfloat16, device="cuda"
        )
        get_mla_kv_buffer_triton(kv_buffer, loc, cache_k_nope, None)
        ref = get_mla_kv_buffer_torch(kv_buffer, loc, kv_lora_rank)
        assert torch.equal(cache_k_nope.view(torch.int16), ref.view(torch.int16)), n_loc
    print("ok")
