# `matmul_e5m2`: matrix multiplication in float8e5, Triton tutorial 03

Every covered launch ends normally; each element of `c` is the `float16` rounding of a finite `float32` value within `tol` (the chunk-by-chunk error bound of the `float8e5` tensor-core dot) of the exact dot product of its row of `a` and column of `b` (when those are finite), and, when `float16` has room, a finite value within `tol` plus one `float16` rounding of it; every other byte is unchanged.

The kernel is `matmul_kernel` of `source/03-matrix-multiplication.py` (lines 228-316); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.MatmulE5m2.claim` in `Claim.lean`.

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
spec matmul_e5m2
  "Every covered launch ends normally; each element of `c` is the `float16` rounding of a finite
   `float32` value within `tol` (the chunk-by-chunk error bound of the `float8e5` tensor-core dot) of the
   exact dot product of its row of `a` and column of `b` (when those are finite), and, when `float16`
   has room, a finite value within `tol` plus one `float16` rounding of it; every other byte is unchanged."
title "matrix multiplication in float8e5, Triton tutorial 03"
namespace Claims.MatmulE5m2
source "source/03-matrix-multiplication.py" lines "228-316"

param M, N, K : int32  "`a.shape[0]`, `b.shape[1]`, `a.shape[1]`"
param stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn : int32
  "the strides of `a`, `b`, `c`, in elements"

tensor a : f8e5[M, K] strides [stride_am, stride_ak] in
tensor b : f8e5[K, N] strides [stride_bk, stride_bn] in
tensor c : f16[M, N] strides [stride_cm, stride_cn] out

launch matmul_kernel(a, b, c, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, stride_cm,
    stride_cn, 128, 256, 64, 8)
  grid (cdiv(M, 128) * cdiv(N, 256))
  blocks [[128], [256], [64], [128, 1], [1, 64], [128, 64], [64, 1], [1, 256], [64, 256], [128, 256]]
  num_stages = 3  num_warps = 8  ACTIVATION = ""

require M_le : M + 128 <= 2^31  "`tl.cdiv(M, 128)` computes `M + 127` in `int32`"
require N_le : N + 256 <= 2^31  "likewise for `tl.cdiv(N, 256)`"
require K_le : K <= 2^11
  "the setup's largest `K`: the tolerance grows with `K`, and beyond it `Post` no longer rejects typical wrong results"
require strides_pos : 0 < stride_am and 0 < stride_ak and 0 < stride_bk and 0 < stride_bn and
    0 < stride_cm and 0 < stride_cn
  "`tl.assume(stride_... > 0)` (source lines 268-273)"
require a_fit : (M - 1) * stride_am + 64 * stride_ak < 2^31
  "the `int32` offsets of `a_ptrs` and their step `64 * stride_ak` do not wrap"
require b_fit : 64 * stride_bk + (N - 1) * stride_bn < 2^31
  "the `int32` offsets of `b_ptrs` and their step `64 * stride_bk` do not wrap"
require cm_fit : (M - 1) * stride_cm < 2^31  "the `int32` products `stride_cm * offs_cm` do not wrap"
require cn_fit : (N - 1) * stride_cn < 2^31  "the `int32` products `stride_cn * offs_cn` do not wrap"
require M_ctx : M <= 2^22  "`M` counts tokens: a context length"
require N_dim : 0 < N and N % 128 == 0 and N <= 2^17  "`N` is a model dimension"
require K_dim : 0 < K and K % 128 == 0 and K <= 2^17  "`K` is a model dimension"

let steps := cdiv(K, 64)  "the `tl.dot` steps of the loop; each adds two chunks of `32` products"
def S(i : nat, j : nat) : real := sum(k < K: a[i, k] * b[k, j])
  "the exact dot product of row `i` of `a` and column `j` of `b`"
def prod(i : nat, j : nat, e : nat) : real := if e < K then a[i, e] * b[e, j] else 0
  "product `e` of the reduction, `0` from `K` on (the masked lanes)"
def lift(i : nat, j : nat, e : nat) : real :=
  if e < K then liftmag(f8e5, a[i, e]) * liftmag(f8e5, b[e, j]) else 0
  "the lifted magnitude of product `e` (`Device.liftMag`: a subnormal counts as `2^-14`)"
def part(i : nat, j : nat, t : nat) : real := sum(e < 32 * t: prod(i, j, e))
  "the exact partial sum before chunk `t` (the products `e < 32 t`)"
def chunkMax(i : nat, j : nat, t : nat) : real := max(k < 32: lift(i, j, 32 * t + k))
  "the largest lifted product of chunk `t`"
def chunkAbs(i : nat, j : nat, t : nat) : real := sum(k < 32: |prod(i, j, 32 * t + k)|)
  "the exact magnitude of chunk `t`: the sum of its products' own magnitudes"
def step(i : nat, j : nat, t : nat, E : real) : real :=
  (1 + device.sigmaChunk8) * E +
  min(device.rhoChunk8 * (max(|part(i, j, t)|, chunkMax(i, j, t)) + E),
      device.kappaChunk8 * chunkAbs(i, j, t) +
        device.rhoLossChunk8 * (max(|part(i, j, t)|, chunkMax(i, j, t)) + E)) +
  device.sigmaChunk8 * |part(i, j, t + 1)| + device.alphaChunk8
  "one chunk's bound: from the error `E` before chunk `t` to the error after it (`Device.DotE5m2ChunkLoss`)"
def err(i : nat, j : nat, t : nat) : real :=
  if t == 0 then 0 else step(i, j, nat(t - 1), err(i, j, t - 1))
  "the error bound after `t` chunks, from the exact partial sums"
def tol(i : nat, j : nat) : real := err(i, j, 2 * steps)
  "the tolerance: the error bound after the loop's `2 * cdiv(K, 64)` chunks"

ensure out : forall i < M, j < N:
    (forall k < K: finite(a[i, k]) and finite(b[k, j])) ->
      exists v in f32: finite(v) and |v - S(i, j)| <= tol(i, j) and c[i, j] == cvt(f16, v) and
        (|S(i, j)| + tol(i, j) <= maxval(f16) ->
           finite(c[i, j]) and
           |c[i, j] - S(i, j)| <= tol(i, j) + (|S(i, j)| + tol(i, j)) * device.u(f16) + device.eta(f16))
  "each output: the `float16` rounding of an accumulation within `tol` of the exact product"

instance setup_test_512 { M = 512, N = 512, K = 512, stride_am = 512, stride_ak = 1, stride_bk = 1, stride_bn = 512, stride_cm = 512, stride_cn = 1 }
  "the tutorial's test (`512 x 512 x 512`), through `matmul(a, b)`"
instance setup_bench_256 { M = 256, N = 256, K = 256, stride_am = 256, stride_ak = 1, stride_bk = 1, stride_bn = 256, stride_cm = 256, stride_cn = 1 }
  "the benchmark's `fp8` line at `M = N = K = 256`"
instance setup_bench_384 { M = 384, N = 384, K = 384, stride_am = 384, stride_ak = 1, stride_bk = 1, stride_bn = 384, stride_cm = 384, stride_cn = 1 }
  "the benchmark's `fp8` line at `M = N = K = 384`"
instance setup_bench_512 { M = 512, N = 512, K = 512, stride_am = 512, stride_ak = 1, stride_bk = 1, stride_bn = 512, stride_cm = 512, stride_cn = 1 }
  "the benchmark's `fp8` line at `M = N = K = 512`"
instance setup_bench_640 { M = 640, N = 640, K = 640, stride_am = 640, stride_ak = 1, stride_bk = 1, stride_bn = 640, stride_cm = 640, stride_cn = 1 }
  "the benchmark's `fp8` line at `M = N = K = 640`"
instance setup_bench_768 { M = 768, N = 768, K = 768, stride_am = 768, stride_ak = 1, stride_bk = 1, stride_bn = 768, stride_cm = 768, stride_cn = 1 }
  "the benchmark's `fp8` line at `M = N = K = 768`"
instance setup_bench_896 { M = 896, N = 896, K = 896, stride_am = 896, stride_ak = 1, stride_bk = 1, stride_bn = 896, stride_cm = 896, stride_cn = 1 }
  "the benchmark's `fp8` line at `M = N = K = 896`"
instance setup_bench_1024 { M = 1024, N = 1024, K = 1024, stride_am = 1024, stride_ak = 1, stride_bk = 1, stride_bn = 1024, stride_cm = 1024, stride_cn = 1 }
  "the benchmark's `fp8` line at `M = N = K = 1024`"
instance setup_bench_1152 { M = 1152, N = 1152, K = 1152, stride_am = 1152, stride_ak = 1, stride_bk = 1, stride_bn = 1152, stride_cm = 1152, stride_cn = 1 }
  "the benchmark's `fp8` line at `M = N = K = 1152`"
instance setup_bench_1280 { M = 1280, N = 1280, K = 1280, stride_am = 1280, stride_ak = 1, stride_bk = 1, stride_bn = 1280, stride_cm = 1280, stride_cn = 1 }
  "the benchmark's `fp8` line at `M = N = K = 1280`"
instance setup_bench_1408 { M = 1408, N = 1408, K = 1408, stride_am = 1408, stride_ak = 1, stride_bk = 1, stride_bn = 1408, stride_cm = 1408, stride_cn = 1 }
  "the benchmark's `fp8` line at `M = N = K = 1408`"
instance setup_bench_1536 { M = 1536, N = 1536, K = 1536, stride_am = 1536, stride_ak = 1, stride_bk = 1, stride_bn = 1536, stride_cm = 1536, stride_cn = 1 }
  "the benchmark's `fp8` line at `M = N = K = 1536`"
instance setup_bench_1664 { M = 1664, N = 1664, K = 1664, stride_am = 1664, stride_ak = 1, stride_bk = 1, stride_bn = 1664, stride_cm = 1664, stride_cn = 1 }
  "the benchmark's `fp8` line at `M = N = K = 1664`"
instance setup_bench_1792 { M = 1792, N = 1792, K = 1792, stride_am = 1792, stride_ak = 1, stride_bk = 1, stride_bn = 1792, stride_cm = 1792, stride_cn = 1 }
  "the benchmark's `fp8` line at `M = N = K = 1792`"
instance setup_bench_1920 { M = 1920, N = 1920, K = 1920, stride_am = 1920, stride_ak = 1, stride_bk = 1, stride_bn = 1920, stride_cm = 1920, stride_cn = 1 }
  "the benchmark's `fp8` line at `M = N = K = 1920`"
instance setup_bench_2048 { M = 2048, N = 2048, K = 2048, stride_am = 2048, stride_ak = 1, stride_bk = 1, stride_bn = 2048, stride_cm = 2048, stride_cn = 1 }
  "the benchmark's `fp8` line at `M = N = K = 2048`"
```
