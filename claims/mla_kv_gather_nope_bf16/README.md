# `mla_kv_gather_nope_bf16`: MLA KV-cache gather of the latent (no-RoPE) part, bfloat16, SGLang

Every covered launch ends normally; for each location `t < n_loc` and column `c < nope_dim`, element `(t, c)` of `cache_k_nope` holds, bit for bit, element `(loc[t], c)` of the KV buffer (column `c` of the pool row the slot `loc[t]` names); every other byte is unchanged. The slots are `int32` or `int64`.

The kernel is `get_mla_kv_buffer_kernel_norope` of `source/mla_buffer.py` (lines 51-69); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.MlaKvGatherNope.claim` in `Claim.lean`.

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
spec mla_kv_gather_nope_bf16
  "Every covered launch ends normally; for each location `t < n_loc` and column `c < nope_dim`, element `(t, c)`
   of `cache_k_nope` holds, bit for bit, element `(loc[t], c)` of the KV buffer (column `c` of the pool row the
   slot `loc[t]` names); every other byte is unchanged. The slots are `int32` or `int64`."
title "MLA KV-cache gather of the latent (no-RoPE) part, bfloat16, SGLang"
namespace Claims.MlaKvGatherNope
source "source/mla_buffer.py" lines "51-69" kernel "get_mla_kv_buffer_kernel_norope"

param idx_t : dtype {i32, i64}   "the slots' dtype (`int32` in the code base's callers; the host accepts any integer tensor)"
param n_loc : nat                "`loc.numel()`: the slots to read (the grid's `x`)"
param kv_rows : nat              "the KV buffer's rows (`size + page_size` of the pool)"
param buffer_stride : const      "`kv_buffer.stride(0)`, in elements (the pool's `kv_cache_dim`)"
param nope_stride : const        "`cache_k_nope.stride(0)`, in elements"
param nope_dim : const           "`cache_k_nope.shape[-1]`: the latent's width `kv_lora_rank`, the block's lanes"

tensor kv_buffer : bf16[kv_rows, nope_dim] strides [buffer_stride, 1] in
  "the layer's pool `[kv_rows, 1, kv_cache_dim]`, its first `nope_dim` columns (unit column stride, any row stride)"
tensor cache_k_nope : bf16[n_loc, nope_dim] strides [nope_stride, 1] out
  "the output `[n_loc, 1, nope_dim]`, unit column stride, any row stride"
tensor loc : idx_t[n_loc] in     "the slots, contiguous"

launch get_mla_kv_buffer_kernel_norope(kv_buffer, cache_k_nope, loc, buffer_stride, nope_stride, nope_dim)
  grid (n_loc)
  blocks [[nope_dim]]
  num_warps = 4  num_stages = 3

require dim_le : nope_dim <= 2^17
  "`nope_dim` is a model dimension (a power of two: the generated `blocks`; `512` in the code base's models)"
require loc_le : n_loc <= 2^22  "`n_loc`, the tokens of a prefix: at most `2^22`"
require out_off : (n_loc - 1) * nope_stride < 2^31
  "the `int32` product `pid_loc * nope_stride` (line 66) does not wrap: `pid_loc` is `int32` and `nope_stride` an
   `int32` constant (a kernel limit: at the code base's `nope_stride = 512` it allows every `n_loc <= 2^22`)"
require kv_off : (kv_rows - 1) * buffer_stride + nope_dim <= 2^63
  "the `int64` offset `loc * buffer_stride + c` of a pool element (lines 61, 64) does not wrap"

assume slots : forall t < n_loc: 0 <= loc[t] < kv_rows
  "every slot names a row of the pool"

ensure gather : forall t < n_loc, c < nope_dim: identical(cache_k_nope[t, c], kv_buffer[nat(loc[t]), c])
  "the pool's element, bit for bit"

gen loc := "rng.integers(0, kv_rows, shape)"
gen kv_buffer := "rng.standard_normal(shape) * 50"

instance setup_t1 { idx_t = i32, n_loc = 1, kv_rows = 64, buffer_stride = 512, nope_stride = 512, nope_dim = 512 }
  "one slot (`n_loc = 1`), a pool of 64 rows of 512"
instance setup_t333 { idx_t = i32, n_loc = 333, kv_rows = 4096, buffer_stride = 512, nope_stride = 512, nope_dim = 512 }
  "333 slots of a pool of 4096 rows"
instance setup_prefix_16k { idx_t = i32, n_loc = 16384, kv_rows = 131136, buffer_stride = 512, nope_stride = 512, nope_dim = 512 }
  "a 16K-token prefix from a pool of `131072 + 64` rows (page size 64)"
instance setup_prefix_128k { idx_t = i32, n_loc = 131072, kv_rows = 262145, buffer_stride = 512, nope_stride = 512, nope_dim = 512 }
  "a 128K-token prefix (one program per token) from a pool of `262144 + 1` rows"
instance setup_i64 { idx_t = i64, n_loc = 5000, kv_rows = 65536, buffer_stride = 512, nope_stride = 512, nope_dim = 512 }
  "`int64` slots (the page-interleave pool's translated rows)"
instance setup_wide_rows { idx_t = i32, n_loc = 77, kv_rows = 1000, buffer_stride = 576, nope_stride = 1024, nope_dim = 256 }
  "a pool row wider than the latent and an output row stride above `nope_dim`"
instance setup_d128 { idx_t = i64, n_loc = 4097, kv_rows = 300, buffer_stride = 128, nope_stride = 128, nope_dim = 128 }
  "a 128-wide latent, more slots than pool rows (slots repeat)"
instance setup_empty { idx_t = i32, n_loc = 0, kv_rows = 64, buffer_stride = 512, nope_stride = 512, nope_dim = 512 }
  "no slot (an empty grid: no program runs)"
instance setup_max { idx_t = i64, n_loc = 4194304, kv_rows = 4194368, buffer_stride = 512, nope_stride = 512, nope_dim = 512 } notest
  "the largest covered prefix, `2^22` slots, from a pool of `2^22 + 64` rows (8 GB of tensors: not run by the GPU test)"

witness setup_t1
```
