# `attn_bwd_pre_f16`: attention backward preprocess, Triton tutorial 06

Every covered launch ends normally; for each row `r` of `o` (one `(batch, head, position)`), when the row's inputs in `o` and `do` are finite, element `r` of `delta` is finite and within `2^-19 B + 2^-138` of the exact `sum_k o[r, k] * do[r, k]`, `B = sum_k |o[r, k] * do[r, k]|`; every other byte is unchanged.

The kernel is `_attn_bwd_preprocess` of `source/06-fused-attention.py` (lines 248-262); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.AttnBwdPre.claim` in `Claim.lean`.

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
spec attn_bwd_pre_f16
  "Every covered launch ends normally; for each row `r` of `o` (one `(batch, head, position)`), when the
   row's inputs in `o` and `do` are finite, element `r` of `delta` is finite and within
   `2^-19 B + 2^-138` of the exact `sum_k o[r, k] * do[r, k]`, `B = sum_k |o[r, k] * do[r, k]|`; every
   other byte is unchanged."
title "attention backward preprocess, Triton tutorial 06"
namespace Claims.AttnBwdPre
source "source/06-fused-attention.py" lines "248-262" kernel "_attn_bwd_preprocess"

param Z : int32          "`Z` (the host passes `BATCH = q.shape[0]`)"
param H : int32          "`H` (the host passes `N_HEAD = q.shape[1]`)"
param N_CTX : int32      "`N_CTX` (the host passes `q.shape[2]`)"
param HEAD_DIM : const   "`HEAD_DIM` (the host passes `ctx.HEAD_DIM`, `q.shape[-1]`)"
param BLOCK_M : const    "`BLOCK_M` (the host passes `PRE_BLOCK = 128`)"

tensor O : f16[Z * H * N_CTX, HEAD_DIM] in
  "`O`: the forward output `o`; row `(b * H + h) * N_CTX + m`, column `k` of the `(Z, H, N_CTX, HEAD_DIM)` tensor"
tensor DO : f16[Z * H * N_CTX, HEAD_DIM] in      "`DO`: the gradient `do`, laid out as `O`"
tensor Delta : f32[Z * H * N_CTX] out
  "`Delta`: the output `delta`; element `(b * H + h) * N_CTX + m` of the `(Z, H, N_CTX)` tensor"

launch _attn_bwd_preprocess(O, DO, Delta, Z, H, N_CTX, BLOCK_M, HEAD_DIM)
  grid (N_CTX // BLOCK_M, Z * H)
  blocks [[BLOCK_M], [HEAD_DIM], [BLOCK_M, 1], [1, HEAD_DIM], [BLOCK_M, HEAD_DIM]]

require head_le : HEAD_DIM <= 256
  "the largest head dimension the host admits (line 512); the tolerance is stated up to it"
require ctx_dvd : N_CTX % BLOCK_M == 0
  "the host asserts `N_CTX % PRE_BLOCK == 0` (line 599), so the grid covers every position"
require ctx_le : N_CTX <= 2^22      "`N_CTX` is a context length: at most `2^22` tokens"
require batch_le : Z <= 8192        "`Z` is a batch size: at most `8192`"
require row_fit : (N_CTX - 1) * HEAD_DIM < 2^31
  "the `int32` products `off_m * HEAD_DIM` (lines 258-259) do not wrap"
require head_fit : (Z * H - 1) * HEAD_DIM * N_CTX < 2^31
  "the `int32` products `off_hz * HEAD_DIM * N_CTX` (lines 258-259) do not wrap"

def dotSum(r : nat) : real := sum(k < HEAD_DIM: O[r, k] * DO[r, k])
  "the exact dot product of row `r` of `o` with row `r` of `do`"
def dotAbs(r : nat) : real := sum(k < HEAD_DIM: |O[r, k] * DO[r, k]|)
  "the sum of the products' magnitudes"
def tol(B : real) : real := 2^-19 * B + 2^-138
  "the tolerance of one output whose products have absolute sum `B`"

ensure rows : forall r < Z * H * N_CTX:
    (forall k < HEAD_DIM: finite(O[r, k]) and finite(DO[r, k])) ->
      |Delta[r] - dotSum(r)| <= tol(dotAbs(r))
  "each row with finite inputs: finite, within `tol` of the exact dot product"

instance test_small { Z = 1, H = 2, N_CTX = 128, HEAD_DIM = 64, BLOCK_M = 128 }
  "the test's smallest launch"
instance test_large { Z = 4, H = 48, N_CTX = 4096, HEAD_DIM = 128, BLOCK_M = 128 }
  "the test's largest launch"
instance bench_large { Z = 4, H = 32, N_CTX = 16384, HEAD_DIM = 128, BLOCK_M = 128 }
  "the benchmark's largest launch"
instance hd16 { Z = 4, H = 48, N_CTX = 4096, HEAD_DIM = 16, BLOCK_M = 128 }
instance hd32 { Z = 4, H = 48, N_CTX = 4096, HEAD_DIM = 32, BLOCK_M = 128 }
instance hd256 { Z = 4, H = 48, N_CTX = 4096, HEAD_DIM = 256, BLOCK_M = 128 }
```
