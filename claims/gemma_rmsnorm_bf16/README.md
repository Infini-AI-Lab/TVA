# `gemma_rmsnorm_bf16`: Gemma RMSNorm with weight `1 + w` over strided rows (SGLang, MiniMax-M3)

Every covered launch ends normally; each `out[t, j]` is a finite `bfloat16` within `(2^-8 + 2^-17) * |yRef| + 2^-148 * |1 + w[j]| + 2^-133` of `yRef = x[t, j] * rstdRef(t) * (1 + w[j])`, where `rstdRef(t) = 1 / sqrt(sum_j x[t, j]^2 / N + eps)` (the sum exact, `eps` the host's double); every other byte is unchanged.

The kernel is `_gemma_rmsnorm_kernel` of `source/minimax_m3_rmsnorm.py` (lines 45-70); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.GemmaRmsNorm.claim` in `Claim.lean`.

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
spec gemma_rmsnorm_bf16
  "Every covered launch ends normally; each `out[t, j]` is a finite `bfloat16` within
   `(2^-8 + 2^-17) * |yRef| + 2^-148 * |1 + w[j]| + 2^-133` of `yRef = x[t, j] * rstdRef(t) * (1 + w[j])`, where
   `rstdRef(t) = 1 / sqrt(sum_j x[t, j]^2 / N + eps)` (the sum exact, `eps` the host's double); every other byte
   is unchanged."
title "Gemma RMSNorm with weight `1 + w` over strided rows (SGLang, MiniMax-M3)"
namespace Claims.GemmaRmsNorm
source "source/minimax_m3_rmsnorm.py" lines "45-70" kernel "_gemma_rmsnorm_kernel"

param M : nat          "`m` (`x2.shape[0]`, the rows of `x.reshape(-1, n)`): the grid, one program per row"
param N : int32        "`n_cols` (`x.shape[-1]`), the row length"
param BN : const       "`BLOCK_N`: the host passes `triton.next_power_of_2(n)`"
param sx : int32       "`stride_row`, `x2.stride(0)`: the input's row stride"
param sc : int32       "`stride_col`, `x2.stride(1)`: the input's column stride (`1` from every caller)"
param eps : double     "`eps`, the Python `float` (`variance_epsilon`, the config's `rms_norm_eps`)"

tensor x : bf16[M, N] strides [sx, sc] in  "`x2`, the input: a view of `x` with one row per program"
tensor w : bf16[N] in                      "`weight`, the module's parameter"
tensor out : bf16[M, N] out                "`out = torch.empty((m, n), dtype=x.dtype)`, contiguous"

launch _gemma_rmsnorm_kernel(x, w, out, N, sx, sc, eps, BN)
  grid (M)
  blocks [[BN]]
  num_warps = if BN >= 4096 then 16 else if BN >= 1024 then 8 else 4
translate style other_conv = "fold", int_conv = "cast"

require n_range : 1 <= N <= 2^17
  "a row has at least one element (`x.reshape(-1, 0)` raises) and at most `2^17` (a model dimension)"
require bn_pow2 : pow2(BN)          "`BLOCK_N` is a power of two"
require bn_range : N <= BN < 2 * N  "with the above, `BLOCK_N = next_power_of_2(n)`"
require row_off : (M - 1) * sx < 2^31
  "the kernel's `int32` product `row * stride_row` does not wrap (a kernel limit)"
require col_off : (N - 1) * sc < 2^31
  "the kernel's `int32` product `cols * stride_col` does not wrap on the row's columns (a kernel limit)"
require out_off : M * N <= 2^31
  "the kernel's `int32` offset `row * n_cols + cols` does not wrap (a kernel limit: at most `2^31` output elements)"
require eps_range : 2^-100 <= eps <= 2^100
  "`eps` is a double in `[2^-100, 2^100]` (real use: `1e-6`); its `float32` is normal, so `var + eps` is in `tl.sqrt`'s domain, and the `float32` underflow of the squares is negligible against it"

def rowSum(t : nat) : real := sum(j < N: x[t, j]^2)  "the row's exact sum of squares"
def rstdRef(t : nat) : real := 1 / sqrt(rowSum(t) / N + eps)
  "the exact `1 / sqrt(mean(x^2) + eps)`, with the host's double `eps`"
def yRef(t : nat, j : nat) : real := x[t, j] * rstdRef(t) * (1 + w[j])  "the exact output"

assume x_ok : forall t < M, j < N: finite(x[t, j])  "every `x` element is a finite `bfloat16`"
assume w_ok : forall j < N: finite(w[j]) and |w[j]| <= 2^64
  "every `weight` element is finite, of magnitude at most `2^64`"
assume row_ok : forall t < M: rowSum(t) <= 2^125
  "every row's sum of squares is at most `2^125` (the `float32` sum stays finite, and its quotient by `N` within `2^126`, the domain of the device fact for `/`)"

ensure out_ok : forall t < M, j < N:
    |out[t, j] - yRef(t, j)| <= (2^-8 + 2^-17) * |yRef(t, j)| + 2^-148 * |1 + w[j]| + 2^-133
  "`out[t, j]` is a finite `bfloat16` within the `bfloat16` rounding (`2^-8` relative) of `yRef`, plus the error of the `float32` factor `rstd` (the device facts bound the tree sum of the squares, depth `log2 BN <= 17`, `3 * 2^-24` per level, `/`, `tl.sqrt` and `1.0 /` by `2^-22` each, `+ eps` by `3 * 2^-24`, the `float32` of `eps` by `2^-24`: about `2^-18` relative in all), of `1.0 + w` and of the two `float32` products (`2^-17` in all), and a floor for the `float32` and `bfloat16` underflow"

instance setup_3072_t1 { M = 1, N = 3072, BN = 4096, sx = 3072, sc = 1, eps = 1e-6 }
  "a hidden-size norm (width `3072`) on one decoding token"
instance setup_3072_t256 { M = 256, N = 3072, BN = 4096, sx = 3072, sc = 1, eps = 1e-6 }  "the same on `256` tokens"
instance setup_6144_t8192 { M = 8192, N = 6144, BN = 8192, sx = 6144, sc = 1, eps = 1e-6 }
  "a hidden size `6144` on a prefill chunk of `8192` tokens"
instance setup_qhead_t1 { M = 8, N = 128, BN = 128, sx = 128, sc = 1, eps = 1e-6 }
  "the per-head query norm (`head_dim = 128`, `8` heads per rank) on one token: `q.reshape(-1, 128).contiguous()`"
instance setup_qhead_t4096 { M = 32768, N = 128, BN = 128, sx = 128, sc = 1, eps = 1e-6 }  "the same on `4096` tokens"
instance setup_idxk_view { M = 1000, N = 128, BN = 128, sx = 256, sc = 1, eps = 1e-6 }
  "the index key's norm on its column slice of the index projection (row stride `256`: one index query head and the key)"
instance setup_n1 { M = 5, N = 1, BN = 1, sx = 1, sc = 1, eps = 1e-5 }  "the shortest row"
instance setup_n2p17 { M = 2, N = 131072, BN = 131072, sx = 131072, sc = 1, eps = 1e-6 }  "the longest row"
instance setup_cols { M = 33, N = 1000, BN = 1024, sx = 3001, sc = 3, eps = 1e-5 }
  "a column stride above `1` and a row stride wider than the row (no caller passes such a view; the kernel reads it)"

witness setup_3072_t1 unfold
```
