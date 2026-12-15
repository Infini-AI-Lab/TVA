# `matmul_f16_v2`: matrix multiplication, Triton tutorial 03 (float16)

Every covered launch ends normally; each element of `c` is the `float16` rounding of a finite `float32` value within `tol` of the exact dot product of its row of `a` and column of `b` (when those are finite), and, when `float16` has room, a finite value within `2^-11 |S| + 2^-15 M + 2^-24` of it; every other byte is unchanged.

The kernel is `matmul_kernel` of `source/03-matrix-multiplication.py` (lines 229-315); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.MatmulV2.claim` in `Claim.lean`.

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
spec matmul_f16_v2
  "Every covered launch ends normally; each element of `c` is the `float16` rounding of a finite
   `float32` value within `tol` of the exact dot product of its row of `a` and column of `b` (when
   those are finite), and, when `float16` has room, a finite value within `2^-11 |S| + 2^-15 M +
   2^-24` of it; every other byte is unchanged."
title "matrix multiplication, Triton tutorial 03 (float16)"
namespace Claims.MatmulV2
source "source/03-matrix-multiplication.py" lines "229-315"

param M, N, K : int32  "`a.shape[0]`, `b.shape[1]`, `a.shape[1]`"
param stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn : int32
  "the strides of `a`, `b`, `c`, in elements"

tensor a : f16[M, K] strides [stride_am, stride_ak] in
tensor b : f16[K, N] strides [stride_bk, stride_bn] in
tensor c : f16[M, N] strides [stride_cm, stride_cn] out

launch matmul_kernel(a, b, c, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, stride_cm,
    stride_cn, 128, 256, 64, 8)
  grid (cdiv(M, 128) * cdiv(N, 256))
  blocks [[128], [256], [64], [128, 1], [1, 64], [128, 64], [64, 1], [1, 256], [64, 256], [128, 256]]
  num_stages = 3  num_warps = 8  ACTIVATION = ""

omit a_fits "the mutation: `a`'s storage need not hold the matrix `a`"

require M_le : M + 128 <= 2^31  "`tl.cdiv(M, 128)` computes `M + 127` in `int32`"
require N_le : N + 256 <= 2^31  "likewise for `tl.cdiv(N, 256)`"
require K_le : K <= 2^13        "the loop has at most `128` steps (the tolerance's range)"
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

let steps := cdiv(K, 64)  "the `tl.dot` steps of the loop"
def S(i : nat, j : nat) : real := sum(k < K: a[i, k] * b[k, j])
  "the exact dot product of row `i` of `a` and column `j` of `b`"
def prod(i : nat, j : nat, e : nat) : real := if e < K then a[i, e] * b[e, j] else 0
  "product `e` of the reduction, `0` from `K` on (the masked lanes)"
def lift(i : nat, j : nat, e : nat) : real :=
  if e < K then liftmag(f16, a[i, e]) * liftmag(f16, b[e, j]) else 0
  "the lifted magnitude of product `e` (`Device.liftMag`: a subnormal counts as `2^-14`)"
def part(i : nat, j : nat, t : nat) : real := sum(e < 64 * t: prod(i, j, e))
  "the exact partial sum before step `t`"
def stepmag(i : nat, j : nat, t : nat) : real := sum(k < 64: lift(i, j, 64 * t + k))
  "the lifted magnitude of step `t`'s 64 products"
def pathmag(i : nat, j : nat) : real := sum(t < steps: |part(i, j, t)| + stepmag(i, j, t))
  "the magnitude the tolerance scales with: what each step's `tl.dot` scales its error by, summed"
def tol(i : nat, j : nat) : real := 2^-15 * pathmag(i, j) + 2^-100
  "the accumulation's tolerance"

ensure out : forall i < M, j < N:
    (forall k < K: finite(a[i, k]) and finite(b[k, j])) ->
      exists v in f32: finite(v) and |v - S(i, j)| <= tol(i, j) and c[i, j] == cvt(f16, v) and
        (|S(i, j)| + tol(i, j) <= maxval(f16) ->
           finite(c[i, j]) and |c[i, j] - S(i, j)| <= 2^-11 * |S(i, j)| + 2^-15 * pathmag(i, j) + 2^-24)
  "each output: the `float16` rounding of an accumulation within `tol` of the exact product"

instance setup_test_512 { M = 512, N = 512, K = 512, stride_am = 512, stride_ak = 1, stride_bk = 512, stride_bn = 1, stride_cm = 512, stride_cn = 1 }
  "the tutorial's test (`512 x 512 x 512`), through `matmul(a, b)`"
instance setup_bench_256 { M = 256, N = 256, K = 256, stride_am = 256, stride_ak = 1, stride_bk = 256, stride_bn = 1, stride_cm = 256, stride_cn = 1 }
instance setup_bench_384 { M = 384, N = 384, K = 384, stride_am = 384, stride_ak = 1, stride_bk = 384, stride_bn = 1, stride_cm = 384, stride_cn = 1 }
instance setup_bench_512 { M = 512, N = 512, K = 512, stride_am = 512, stride_ak = 1, stride_bk = 512, stride_bn = 1, stride_cm = 512, stride_cn = 1 }
instance setup_bench_640 { M = 640, N = 640, K = 640, stride_am = 640, stride_ak = 1, stride_bk = 640, stride_bn = 1, stride_cm = 640, stride_cn = 1 }
instance setup_bench_768 { M = 768, N = 768, K = 768, stride_am = 768, stride_ak = 1, stride_bk = 768, stride_bn = 1, stride_cm = 768, stride_cn = 1 }
instance setup_bench_896 { M = 896, N = 896, K = 896, stride_am = 896, stride_ak = 1, stride_bk = 896, stride_bn = 1, stride_cm = 896, stride_cn = 1 }
instance setup_bench_1024 { M = 1024, N = 1024, K = 1024, stride_am = 1024, stride_ak = 1, stride_bk = 1024, stride_bn = 1, stride_cm = 1024, stride_cn = 1 }
instance setup_bench_1152 { M = 1152, N = 1152, K = 1152, stride_am = 1152, stride_ak = 1, stride_bk = 1152, stride_bn = 1, stride_cm = 1152, stride_cn = 1 }
instance setup_bench_1280 { M = 1280, N = 1280, K = 1280, stride_am = 1280, stride_ak = 1, stride_bk = 1280, stride_bn = 1, stride_cm = 1280, stride_cn = 1 } notest
instance setup_bench_1408 { M = 1408, N = 1408, K = 1408, stride_am = 1408, stride_ak = 1, stride_bk = 1408, stride_bn = 1, stride_cm = 1408, stride_cn = 1 } notest
instance setup_bench_1536 { M = 1536, N = 1536, K = 1536, stride_am = 1536, stride_ak = 1, stride_bk = 1536, stride_bn = 1, stride_cm = 1536, stride_cn = 1 } notest
instance setup_bench_1664 { M = 1664, N = 1664, K = 1664, stride_am = 1664, stride_ak = 1, stride_bk = 1664, stride_bn = 1, stride_cm = 1664, stride_cn = 1 } notest
instance setup_bench_1792 { M = 1792, N = 1792, K = 1792, stride_am = 1792, stride_ak = 1, stride_bk = 1792, stride_bn = 1, stride_cm = 1792, stride_cn = 1 } notest
instance setup_bench_1920 { M = 1920, N = 1920, K = 1920, stride_am = 1920, stride_ak = 1, stride_bk = 1920, stride_bn = 1, stride_cm = 1920, stride_cn = 1 } notest
instance setup_bench_2048 { M = 2048, N = 2048, K = 2048, stride_am = 2048, stride_ak = 1, stride_bk = 2048, stride_bn = 1, stride_cm = 2048, stride_cn = 1 } notest
instance setup_bench_2176 { M = 2176, N = 2176, K = 2176, stride_am = 2176, stride_ak = 1, stride_bk = 2176, stride_bn = 1, stride_cm = 2176, stride_cn = 1 } notest
instance setup_bench_2304 { M = 2304, N = 2304, K = 2304, stride_am = 2304, stride_ak = 1, stride_bk = 2304, stride_bn = 1, stride_cm = 2304, stride_cn = 1 } notest
instance setup_bench_2432 { M = 2432, N = 2432, K = 2432, stride_am = 2432, stride_ak = 1, stride_bk = 2432, stride_bn = 1, stride_cm = 2432, stride_cn = 1 } notest
instance setup_bench_2560 { M = 2560, N = 2560, K = 2560, stride_am = 2560, stride_ak = 1, stride_bk = 2560, stride_bn = 1, stride_cm = 2560, stride_cn = 1 } notest
instance setup_bench_2688 { M = 2688, N = 2688, K = 2688, stride_am = 2688, stride_ak = 1, stride_bk = 2688, stride_bn = 1, stride_cm = 2688, stride_cn = 1 } notest
instance setup_bench_2816 { M = 2816, N = 2816, K = 2816, stride_am = 2816, stride_ak = 1, stride_bk = 2816, stride_bn = 1, stride_cm = 2816, stride_cn = 1 } notest
instance setup_bench_2944 { M = 2944, N = 2944, K = 2944, stride_am = 2944, stride_ak = 1, stride_bk = 2944, stride_bn = 1, stride_cm = 2944, stride_cn = 1 } notest
instance setup_bench_3072 { M = 3072, N = 3072, K = 3072, stride_am = 3072, stride_ak = 1, stride_bk = 3072, stride_bn = 1, stride_cm = 3072, stride_cn = 1 } notest
instance setup_bench_3200 { M = 3200, N = 3200, K = 3200, stride_am = 3200, stride_ak = 1, stride_bk = 3200, stride_bn = 1, stride_cm = 3200, stride_cn = 1 } notest
instance setup_bench_3328 { M = 3328, N = 3328, K = 3328, stride_am = 3328, stride_ak = 1, stride_bk = 3328, stride_bn = 1, stride_cm = 3328, stride_cn = 1 } notest
instance setup_bench_3456 { M = 3456, N = 3456, K = 3456, stride_am = 3456, stride_ak = 1, stride_bk = 3456, stride_bn = 1, stride_cm = 3456, stride_cn = 1 } notest
instance setup_bench_3584 { M = 3584, N = 3584, K = 3584, stride_am = 3584, stride_ak = 1, stride_bk = 3584, stride_bn = 1, stride_cm = 3584, stride_cn = 1 } notest
instance setup_bench_3712 { M = 3712, N = 3712, K = 3712, stride_am = 3712, stride_ak = 1, stride_bk = 3712, stride_bn = 1, stride_cm = 3712, stride_cn = 1 } notest
instance setup_bench_3840 { M = 3840, N = 3840, K = 3840, stride_am = 3840, stride_ak = 1, stride_bk = 3840, stride_bn = 1, stride_cm = 3840, stride_cn = 1 } notest
instance setup_bench_3968 { M = 3968, N = 3968, K = 3968, stride_am = 3968, stride_ak = 1, stride_bk = 3968, stride_bn = 1, stride_cm = 3968, stride_cn = 1 } notest
instance setup_bench_4096 { M = 4096, N = 4096, K = 4096, stride_am = 4096, stride_ak = 1, stride_bk = 4096, stride_bn = 1, stride_cm = 4096, stride_cn = 1 } notest
instance padded { M = 100, N = 256, K = 256, stride_am = 300, stride_ak = 1, stride_bk = 1,
                  stride_bn = 256, stride_cm = 1, stride_cn = 100 }
  "padded rows of `a`, column-major `b` and `c`"
```
