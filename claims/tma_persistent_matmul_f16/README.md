# `tma_persistent_matmul_f16`: persistent matmul with host TMA descriptors, Triton tutorial 09 (float16)

Every covered launch ends normally; each element of the matrix `c` is the `float16` rounding of a finite `float32` value within `tol` of the exact dot product of its row of `a` and row of `b` (when those are finite), finite when `float16` has room; every other byte is unchanged.

The kernel is `matmul_kernel_tma_persistent` of `source/09-persistent-matmul.py` (lines 407-463); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.TmaPersistentMatmul.claim` in `Claim.lean`.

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
spec tma_persistent_matmul_f16
  "Every covered launch ends normally; each element of the matrix `c` is the `float16` rounding of a finite
   `float32` value within `tol` of the exact dot product of its row of `a` and row of `b` (when those are
   finite), finite when `float16` has room; every other byte is unchanged."
title "persistent matmul with host TMA descriptors, Triton tutorial 09 (float16)"
namespace Claims.TmaPersistentMatmul
source "source/09-persistent-matmul.py" lines "407-463" kernel "matmul_kernel_tma_persistent"

param M, N, K : int32
  "`a.shape[0]`, `b.shape[0]`, `a.shape[1]`: `a` is `M x K`, `b` is `N x K`, `c = a . b^T` is `M x N`"
param NUM_SMS : const
  "the device's multiprocessor count (`132` on the H200): the tile loop's step and the grid's bound"
param lda, ldb, ldc : nat  "the row strides of `a`, `b`, `c` (`.stride(0)`), in elements"

tensor a : f16[M, K] strides [lda, 1] in
tensor b : f16[N, K] strides [ldb, 1] in
tensor c : f16[M, N] strides [ldc, 1] out

launch matmul_kernel_tma_persistent(tdesc(a, block=[128, 64]), tdesc(b, block=[256, 64]), tdesc(c, block=[128, 128]),
    M, N, K, 128, 256, 64, 8, False, True, NUM_SMS, False)
  grid (min(NUM_SMS, cdiv(M, 128) * cdiv(N, 256)))
  blocks [[128, 256], [128, 64], [256, 64], [64, 256], [128, 2, 128], [128, 128, 2], [128, 128]]
  num_warps = 8  num_stages = 4

let tiles := cdiv(M, 128) * cdiv(N, 256)  "the number of tiles (line 424)"

require pos : 0 < M and 0 < N and 0 < K
  "the host's `TensorDescriptor` rejects a zero shape entry"
require M_le : M + 128 <= 2^31  "`tl.cdiv(M, 128)` computes `M + 127` in `int32`"
require N_le : N + 256 <= 2^31
  "likewise for `tl.cdiv(N, 256)`, and the column offset `offs_bn_c + 128` stays below `2^31`"
require sms : 0 < NUM_SMS and NUM_SMS < 2^31  "`NUM_SMS` is positive (the tile loop's step) and an `int32` constant"
require tiles_le : tiles + NUM_SMS <= 2^31
  "the `int32` `num_tiles` does not wrap, and the tile loop's bounds are valid"
require K_le : K <= 2^13  "the tolerance of `ensure` is stated for at most `128` steps"
require N_dim : N % 128 == 0 and N <= 2^17  "`N` is a model dimension (the output features)"
require K_dim : K % 128 == 0 and K <= 2^17  "`K` is a model dimension (the input features)"
require M_ctx : M <= 2^22  "`M`, the tokens, is a context length"
require ld8 : lda % 8 == 0 and ldb % 8 == 0 and ldc % 8 == 0
  "each row stride is a multiple of `8` elements (`16` bytes: the host's `TensorDescriptor` asserts it)"
require N_ldc : N <= ldc  "each row of `c` lies within `ldc`: no two lanes or programs store to one element"
require base_al : base(a) % 16 == 0 and base(b) % 16 == 0 and base(c) % 16 == 0
  "each matrix starts at a `16`-byte-aligned address (the host's `TensorDescriptor` asserts it)"

let steps := cdiv(K, 64)  "the `tl.dot` steps of the inner loop (line 438)"
def S(i : nat, j : nat) : real := sum(k < K: a[i, k] * b[j, k])
  "the exact dot product of row `i` of `a` and row `j` of `b`"
def prod(i : nat, j : nat, e : nat) : real := if e < K then a[i, e] * b[j, e] else 0
  "product `e` of the reduction, `0` from `K` on (the lanes the descriptors' loads pad with zeros)"
def lift(i : nat, j : nat, e : nat) : real :=
  if e < K then liftmag(f16, a[i, e]) * liftmag(f16, b[j, e]) else 0
  "the lifted magnitude of product `e` (`Device.liftMag`: a nonzero subnormal counts as `2^-14`)"
def part(i : nat, j : nat, t : nat) : real := sum(e < 64 * t: prod(i, j, e))
  "the exact partial sum before step `t`"
def stepmag(i : nat, j : nat, t : nat) : real := sum(k < 64: lift(i, j, 64 * t + k))
  "the lifted magnitude of step `t`'s 64 products"
def pathmag(i : nat, j : nat) : real := sum(t < steps: |part(i, j, t)| + stepmag(i, j, t))
  "the magnitude the accumulation carries: the exact partial sum before each step plus the step's lifted magnitude"
def tol(i : nat, j : nat) : real := 2^-15 * pathmag(i, j) + 2^-112
  "the accumulation's tolerance"

ensure out : forall i < M, j < N:
    (forall k < K: finite(a[i, k]) and finite(b[j, k])) ->
      exists v in f32: finite(v) and |v - S(i, j)| <= tol(i, j) and c[i, j] == cvt(f16, v) and
        (|S(i, j)| + tol(i, j) <= maxval(f16) -> finite(c[i, j]))
  "each output: the `float16` rounding of a finite `float32` value within `tol` of the exact product"

instance setup_k128 { M = 8192, N = 8192, K = 128, NUM_SMS = 132, lda = 128, ldb = 128, ldc = 8192 } notest
instance setup_k256 { M = 8192, N = 8192, K = 256, NUM_SMS = 132, lda = 256, ldb = 256, ldc = 8192 } notest
instance setup_k384 { M = 8192, N = 8192, K = 384, NUM_SMS = 132, lda = 384, ldb = 384, ldc = 8192 } notest
instance setup_k512 { M = 8192, N = 8192, K = 512, NUM_SMS = 132, lda = 512, ldb = 512, ldc = 8192 } notest
instance setup_k640 { M = 8192, N = 8192, K = 640, NUM_SMS = 132, lda = 640, ldb = 640, ldc = 8192 } notest
instance setup_k768 { M = 8192, N = 8192, K = 768, NUM_SMS = 132, lda = 768, ldb = 768, ldc = 8192 } notest
instance setup_k896 { M = 8192, N = 8192, K = 896, NUM_SMS = 132, lda = 896, ldb = 896, ldc = 8192 } notest
instance setup_k1024 { M = 8192, N = 8192, K = 1024, NUM_SMS = 132, lda = 1024, ldb = 1024, ldc = 8192 } notest
instance padded { M = 300, N = 384, K = 256, NUM_SMS = 7, lda = 264, ldb = 256, ldc = 392 }
  "partial row tiles, padded rows of `a` and `c`, a small `NUM_SMS`"
```
