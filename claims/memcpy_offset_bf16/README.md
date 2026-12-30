# `memcpy_offset_bf16`: offset/size-driven row copy between a rank's buffer and the global buffer, bfloat16, SGLang

Every covered launch ends normally; with `offset_src`, row `r < sz` of `dst` holds row `offset + r` of `src`, and without it, row `offset + r` of `dst` holds row `r < sz` of `src`, bit for bit, where `offset` and `sz` are the one-element integer tensors the kernel loads (`int64` or `int32` each); every other byte is unchanged.

The kernel is `memcpy_triton_kernel` of `source/memcpy_triton.py` (lines 39-62); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.MemcpyOffset.claim` in `Claim.lean`.

`Claim.lean` is generated from the spec below by TVA's spec tool (`tva-spec lean`; `spec/README.md` of
TVA) and is its meaning: where the spec and `Claim.lean` seem to disagree, `Claim.lean` is the claim. How the
one maps to the other:

- the model is the kernel's machine translation (`## The translation` in `Claim.lean`), at the signature the
  `launch` gives;
- each `param` and `tensor` is a field of `Inst` (a tensor is its storage, a `Buf`); element `t[i, j]` of a
  tensor is element `tIdx d i j` of its storage (strides as declared, contiguous by default);
- `Inst.ok` holds the spec's `require` clauses and the conditions every launch needs, marked "(auto)": each
  `int32`/`int64` param's range, each storage holding its tensor (`_fits`), distinct output elements at distinct
  storage elements (`_inj`), outputs sharing no byte with other tensors (`_disj`), the grid within CUDA's
  limits, Triton's block shapes (`blocks`), the translation's own side conditions (`translated`);
- `Pre`: every storage valid, and the `assume` clauses (`Assumes`) on the initial values;
- `Post`: the tensors' values, as functions (`x : Nat → Nat → F32`): an input's initial values, an output's
  final ones (an `inout`'s initial ones are `t_init`); they satisfy the `ensure` clauses (`Ensures`); every
  byte outside the elements the launch writes is unchanged;
- a comparison that uses a float element as a number holds only where that element is finite (`isFinite`
  conjuncts, and `<def>_ok` for a `def` whose value uses elements); `==` between float elements is
  `FloatV.NaNEq`, `identical` is equality of the bits; `a - b` of naturals is an integer subtraction;
- each `instance` is a covered launch (`inst_<name>`, `inst_<name>_ok`); `claim_satisfiable` shows the
  conditions can hold together (at the `witness` instance when the spec has an `assume`).

## The spec

```
spec memcpy_offset_bf16
  "Every covered launch ends normally; with `offset_src`, row `r < sz` of `dst` holds row `offset + r` of `src`,
   and without it, row `offset + r` of `dst` holds row `r < sz` of `src`, bit for bit, where `offset` and `sz` are
   the one-element integer tensors the kernel loads (`int64` or `int32` each); every other byte is unchanged."
title "offset/size-driven row copy between a rank's buffer and the global buffer, bfloat16, SGLang"
namespace Claims.MemcpyOffset
source "source/memcpy_triton.py" lines "39-62"

param offset_src : bool   "the `tl.constexpr` `offset_src`: the offset applies to the source (`dp_scatter`) or to the destination (the gather)"
param src_rows : nat      "`src.shape[0]`"
param dst_rows : nat      "`dst.shape[0]`"
param chunk_size : int32  "`prod(src.shape[1:])`: the elements of a row (the host asserts `src.shape[1:] == dst.shape[1:]`)"
param odt : dtype {i64, i32}  "the dtype of the `offset` tensor"
param sdt : dtype {i64, i32}  "the dtype of the `sz` tensor"

tensor dst : bf16[dst_rows, chunk_size] inout  "`dst`, contiguous, flattened to its rows"
tensor src : bf16[src_rows, chunk_size] in     "`src`, contiguous, flattened to its rows"
tensor sz : sdt[1] in                          "`sz`: the number of rows to copy"
tensor offset : odt[1] in                      "`offset`: the row where the copy starts in `src` (`offset_src`) or in `dst`"

launch memcpy_triton_kernel(dst, src, offset, sz, offset_src, chunk_size, 8192)
  grid (cdiv(min(src_rows * chunk_size, dst_rows * chunk_size), 8192))
  blocks [[8192]]

require rows_le : src_rows <= 2^22 and dst_rows <= 2^22
  "`src_rows`, `dst_rows` are token counts (a rank's tokens, or all ranks' tokens): at most `2^22`"
require row_le : chunk_size <= 2^18
  "a row is a hidden state or a row of logits (a vocabulary): at most `2^18` elements"

assume counts : 0 <= sz[0] and (0 < sz[0] -> 0 <= offset[0])
  "the row count is nonnegative, and the offset of a nonempty copy too"
assume rows_fit : 0 < sz[0] ->
    (offset_src -> offset[0] + sz[0] <= src_rows and sz[0] <= dst_rows) and
    (not offset_src -> offset[0] + sz[0] <= dst_rows and sz[0] <= src_rows)
  "a nonempty copy's rows lie in both buffers (an empty one may hold any offset: the kernel copies nothing)"

writes dst[r, c] for r < dst_rows, c < chunk_size if offset_src and r < sz[0]
  "with `offset_src`: the first `sz` rows of `dst`"
writes dst[nat(offset[0]) + r, c] for r < src_rows, c < chunk_size if not offset_src and r < sz[0]
  "without it: the `sz` rows of `dst` from row `offset`"

ensure from_offset : offset_src -> forall r < dst_rows, c < chunk_size: r < sz[0] ->
    identical(dst[r, c], src[nat(offset[0]) + r, c])
  "the scatter: row `offset + r` of `src` into row `r` of `dst`, bit for bit"
ensure to_offset : not offset_src -> forall r < src_rows, c < chunk_size: r < sz[0] ->
    identical(dst[nat(offset[0]) + r, c], src[r, c])
  "the gather: row `r` of `src` into row `offset + r` of `dst`, bit for bit"

gen sz := "np.full(shape, min(src_rows, dst_rows) - min(src_rows, dst_rows) // 5)"
  "most rows of the smaller buffer (all of a buffer of fewer than 5 rows)"
gen offset := "rng.integers(0, (src_rows if offset_src else dst_rows) - sz[0] + 1, shape)"
  "a random offset at which the copy fits"

instance setup_gather_h7168_dp8 { offset_src = false, src_rows = 256, dst_rows = 2048, chunk_size = 7168, odt = i64, sdt = i64 }
  "the gather (`_dp_gather_via_all_reduce`): 256 local rows of hidden size 7168 into a global buffer of 8 ranks x 256"
instance setup_scatter_h7168_dp8 { offset_src = true, src_rows = 2048, dst_rows = 256, chunk_size = 7168, odt = i64, sdt = i64 }
  "the scatter (`dp_scatter`): the same rows back"
instance setup_gather_i32sz_h4096 { offset_src = false, src_rows = 128, dst_rows = 1024, chunk_size = 4096, odt = i64, sdt = i32 }
  "the gather under the padded `int32` token counts: an `int64` offset (a `cumsum`), an `int32` size"
instance setup_scatter_i32sz_h4096 { offset_src = true, src_rows = 1024, dst_rows = 128, chunk_size = 4096, odt = i64, sdt = i32 }
  "the scatter under the padded `int32` token counts"
instance setup_scatter_logits_rank0 { offset_src = true, src_rows = 64, dst_rows = 8, chunk_size = 129280, odt = i32, sdt = i32 }
  "the logits' scatter on DP rank 0 under `int32` counts (`zeros_like` of an `int32` count): rows of 129280 logits"
instance setup_gather_logits_rank0 { offset_src = false, src_rows = 8, dst_rows = 64, chunk_size = 7168, odt = i32, sdt = i32 }
  "the logits' gather of hidden states on DP rank 0 under `int32` counts"
instance setup_gather_odd { offset_src = false, src_rows = 5, dst_rows = 37, chunk_size = 2880, odt = i64, sdt = i64 }
  "a few tokens of hidden size 2880 (neither size a multiple of the block)"
instance setup_scatter_odd { offset_src = true, src_rows = 37, dst_rows = 5, chunk_size = 2880, odt = i64, sdt = i64 }
  "the same, scattered"
instance setup_gather_one { offset_src = false, src_rows = 1, dst_rows = 8, chunk_size = 4096, odt = i64, sdt = i64 }
  "one decode token of one rank"

witness setup_gather_one
```
