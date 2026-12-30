"""
Embedding row gather fused with the next RMSNorm (vLLM, DeepSeek V3.2)
======================================================================

One program per token ``t``: it loads the token's id, copies row ``ids[t]`` of the embedding table into
``out[t, :]`` (the residual stream), and, with ``HAS_NORM``, also writes the RMSNorm of that row with the weight
``chain_w`` into ``normed[t, :]``: ``normed[t, :] = x * rrms * w`` with ``rrms = 1 / sqrt(sum_j x_j^2 / H + eps)``,
computed in ``float32`` (the sum of squares along a tree, ``/ H``, ``+ eps``, ``tl.rsqrt``, two products) and
rounded to ``normed``'s dtype on the store. The row length ``H`` is a compile-time value, padded to the power of
two ``BLOCK``.

Layouts:

* ``ids``: ``[T]`` token ids (vLLM's ``input_ids``, ``int32``);
* ``table``: ``[V, H]``, row stride ``table.stride(0)``, unit column stride, ``bfloat16``;
* ``out``, ``normed`` (``torch.empty``): ``[T, H]``, contiguous, the table's dtype;
* ``chain_w``: ``[H]``, ``bfloat16``.

Provenance: vLLM v0.33.0 (commit ``4ba787ec99``), ``vllm/model_executor/layers/fused_embed_norm.py``:

* ``_rms_norm``, the ``@triton.jit`` helper: ``fused_embed_norm.py:30-36``;
* ``_fused_embed_norm_kernel``: ``fused_embed_norm.py:85-107``;
* ``fused_embed_norm``, the host: ``fused_embed_norm.py:110-150``;
* its caller, ``DeepseekV32Model.forward``: ``vllm/models/deepseek_v32/nvidia/model.py:241-262`` (the call: ``257-262``).

Changes from the source:

* ``fused_embed_norm.py:21-27``: ``import vllm.envs``, ``get_tensor_model_parallel_world_size``,
  ``UnquantizedEmbeddingMethod``, ``VocabParallelEmbedding`` (used only by the code not copied) are dropped, and
  ``from vllm.triton_utils import tl, triton`` (vLLM's re-export of Triton) is written ``import triton`` and
  ``import triton.language as tl``.
* ``fused_embed_norm.py:39-82`` (``make_input_embedding``, ``has_full_vocab_on_rank``) and
  ``fused_embed_norm.py:153-231`` (``_fused_embed_eh_norm_kernel``, ``fused_embed_eh_norm``): the module's other
  host code and its other kernel are not copied.
* ``fused_embed_norm.py:30-36`` and ``85-107``: the helper and the kernel, verbatim.
* ``fused_embed_norm.py:110-150`` (``fused_embed_norm``): verbatim.
* ``reference`` and the test under ``__main__`` are new.
"""

import torch

import triton
import triton.language as tl


@triton.jit
def _rms_norm(x, w, eps, HIDDEN_SIZE: tl.constexpr):
    x = x.to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / HIDDEN_SIZE
    rrms = tl.rsqrt(mean_sq + eps)
    w = w.to(tl.float32)
    return (x * rrms) * w


@triton.jit
def _fused_embed_norm_kernel(
    ids_ptr,  # [T] token ids
    table_ptr,  # [V, H] embedding table (full vocab, replicated on-rank)
    table_stride_0,
    out_ptr,  # [T, H] gathered embedding (the residual stream)
    normed_ptr,  # [T, H] rmsnorm(out, chain_w) (HAS_NORM only)
    chain_w_ptr,  # [H] next norm weight (HAS_NORM only)
    eps,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_NORM: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    off = tl.arange(0, BLOCK)
    mask = off < H
    row = tl.load(ids_ptr + tok).to(tl.int64)
    x = tl.load(table_ptr + row * table_stride_0 + off, mask=mask, other=0.0)
    tl.store(out_ptr + tok * H + off, x, mask=mask)
    if HAS_NORM:
        w = tl.load(chain_w_ptr + off, mask=mask)
        y = _rms_norm(x, w, eps, H).to(normed_ptr.dtype.element_ty)
        tl.store(normed_ptr + tok * H + off, y, mask=mask)


# Base model fusion
def fused_embed_norm(
    input_ids: torch.Tensor,
    embed_table: torch.Tensor,
    chain_weight: torch.Tensor | None = None,
    eps: float = 0.0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Fused embedding row gather (``embed_table[input_ids]``).

    Requires the full vocab on-rank (replicated embedding). When
    ``chain_weight`` is given, also emits ``rmsnorm(gathered, chain_weight)``
    (the first decoder layer's ``input_layernorm``) as a second output in the
    same launch, so the returned pair is ``(residual, normed_input)``. Bit-exact
    vs a plain gather followed by an ``RMSNorm``.
    """
    assert embed_table.ndim == 2, embed_table.shape
    ids = input_ids.view(-1)
    (t,) = ids.shape
    h = embed_table.shape[1]
    if chain_weight is not None:
        assert chain_weight.shape == (h,), (chain_weight.shape, h)
    out = torch.empty((t, h), dtype=embed_table.dtype, device=embed_table.device)
    normed = torch.empty_like(out) if chain_weight is not None else None
    if t > 0:
        block = triton.next_power_of_2(h)
        _fused_embed_norm_kernel[(t,)](
            ids,
            embed_table,
            embed_table.stride(0),
            out,
            normed if normed is not None else out,
            chain_weight if chain_weight is not None else embed_table,
            eps,
            h,
            block,
            HAS_NORM=chain_weight is not None,
            num_warps=min(32, max(4, block // 512)),
        )
    if normed is not None:
        return out, normed
    return out


def reference(ids, table, weight, eps=1e-6):
    """The gathered rows, and their RMSNorm with ``weight`` in float64."""
    x = table[ids.long()]
    xd = x.double()
    rrms = 1.0 / torch.sqrt((xd * xd).mean(-1) + eps)
    return x, xd * rrms[:, None] * weight.double()


if __name__ == "__main__":
    DEVICE = triton.runtime.driver.active.get_active_torch_device()
    gen = torch.Generator().manual_seed(0)
    # (vocab, hidden, tokens): DeepSeek V3.2 (vocabulary 129280, hidden 7168) on 1, 129 and 2048 tokens, hidden
    # 6144, and vLLM's test shape (vocabulary 8192, hidden 4096, 129 tokens,
    # tests/kernels/core/test_fused_embed_norm.py:26).
    for vocab, hidden, tokens in [(129280, 7168, 1), (129280, 7168, 129), (8192, 7168, 2048),
                                  (4096, 6144, 77), (8192, 4096, 129)]:
        table = torch.randn((vocab, hidden), generator=gen).to(device=DEVICE, dtype=torch.bfloat16)
        w = (1.0 + 0.1 * torch.randn((hidden,), generator=gen)).to(device=DEVICE, dtype=torch.bfloat16)
        ids = torch.randint(0, vocab, (tokens,), generator=gen, dtype=torch.int32).to(DEVICE)
        out, normed = fused_embed_norm(ids, table, chain_weight=w, eps=1e-6)
        x_ref, y_ref = reference(ids, table, w)
        assert torch.equal(out, x_ref)
        err = ((normed.double() - y_ref).abs() / (y_ref.abs() + 1e-30)).max().item()
        print(f"vocab {vocab} hidden {hidden} tokens {tokens}: normed max relative error {err:.2e}")
        # bfloat16 rounds to 2^-9 relative (at most 2^-8 next to a power of two).
        assert err < 2 ** -7, err
    print("fused_embed_norm matches the gather and the float64 RMSNorm")
