# `persistent_matmul_f16`: persistent matrix multiplication, Triton tutorial 09 (float16)

Every covered launch ends normally; each element of `c` is the `float16` rounding of a finite `float32` value within `tol` of the exact dot product of its row of `a` and column of `b` (when those are finite), and, when `float16` has room, a finite value within `tol + (|S| + tol) 2^-11 + 2^-25` of it; every other byte is unchanged.

The kernel is `matmul_kernel_persistent` of `source/09-persistent-matmul.py` (lines 287-357); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.PersistentMatmul.claim` in `Claim.lean`.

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
spec persistent_matmul_f16
  "Every covered launch ends normally; each element of `c` is the `float16` rounding of a finite
   `float32` value within `tol` of the exact dot product of its row of `a` and column of `b` (when
   those are finite), and, when `float16` has room, a finite value within `tol + (|S| + tol) 2^-11 +
   2^-25` of it; every other byte is unchanged."
title "persistent matrix multiplication, Triton tutorial 09 (float16)"
namespace Claims.PersistentMatmul
source "source/09-persistent-matmul.py" lines "287-357"

param M, N, K : int32  "`a.shape[0]`, `b.shape[1]`, `a.shape[1]`"
param NUM_SMS : const  "the device's multiprocessor count (`132` on the H200), the tile loop's step"
param stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn : int32
  "the strides of `a`, `b`, `c`, in elements"

tensor a : f16[M, K] strides [stride_am, stride_ak] in
tensor b : f16[K, N] strides [stride_bk, stride_bn] in
tensor c : f16[M, N] strides [stride_cm, stride_cn] out

launch matmul_kernel_persistent(a, b, c, M, N, K, stride_am, stride_ak, stride_bk, stride_bn,
    stride_cm, stride_cn, 128, 256, 64, 8, NUM_SMS)
  grid (min(NUM_SMS, cdiv(M, 128) * cdiv(N, 256)))
  blocks [[128], [256], [64], [128, 1], [1, 64], [128, 64], [64, 1], [1, 256], [64, 256], [128, 256]]
  num_stages = 3  num_warps = 8

let tiles := cdiv(M, 128) * cdiv(N, 256)  "the number of tiles (line 317)"

require M_tile : M % 128 == 0
  "`M` is a multiple of `BLOCK_SIZE_M`: on a partial tile `offs_am` (line 332) is not contiguous, and the hint pair of line 334 is false"
require N_tile : N % 256 == 0  "`N` is a multiple of `BLOCK_SIZE_N` (line 335, likewise)"
require M_le : M + 128 <= 2^31  "`tl.cdiv(M, 128)` computes `M + 127` in `int32`"
require N_le : N + 256 <= 2^31  "likewise for `tl.cdiv(N, 256)`"
require sms : 0 < NUM_SMS and NUM_SMS < 2^31  "`NUM_SMS` is positive (the tile loop's step) and an `int32` constant"
require tiles_le : tiles + NUM_SMS <= 2^31
  "the `int32` `num_tiles` does not wrap, and the tile loop's bounds are valid"
require K_le : K <= 2^13  "the loop has at most `128` steps (the tolerance's range)"
require a_fit : (M - 1) * stride_am + (K - 1) * stride_ak < 2^31
  "the `int32` offsets of `a_ptrs` on the enabled lanes (`i < M`, `k < K`) do not wrap"
require b_fit : (K - 1) * stride_bk + (N - 1) * stride_bn < 2^31
  "the `int32` offsets of `b_ptrs` on the enabled lanes (`k < K`, `j < N`) do not wrap"
require cm_fit : (M - 1) * stride_cm < 2^31  "the `int32` products `stride_cm * offs_cm` do not wrap"
require cn_fit : (N - 1) * stride_cn < 2^31  "the `int32` products `stride_cn * offs_cn` do not wrap"
require M_ctx : M <= 2^22  "`M` counts tokens: a context length"
require N_dim : 0 < N and N % 128 == 0 and N <= 2^17  "`N` is a model dimension"
require K_dim : 0 < K and K % 128 == 0 and K <= 2^17  "`K` is a model dimension"

let steps := cdiv(K, 64)  "the `tl.dot` steps of the inner loop"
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
def accmag(i : nat, j : nat) : real := sum(t < steps: |part(i, j, t)| + stepmag(i, j, t))
  "the magnitude the accumulator passes through: what each step's `tl.dot` scales its error by, summed"
def tol(i : nat, j : nat) : real := 2^-15 * accmag(i, j) + 2^-112
  "the accumulation's tolerance"

ensure out : forall i < M, j < N:
    (forall k < K: finite(a[i, k]) and finite(b[k, j])) ->
      exists v in f32: finite(v) and |v - S(i, j)| <= tol(i, j) and c[i, j] == cvt(f16, v) and
        (|S(i, j)| + tol(i, j) <= maxval(f16) ->
           finite(c[i, j]) and |c[i, j] - S(i, j)| <= tol(i, j) + (|S(i, j)| + tol(i, j)) * 2^-11 + 2^-25)
  "each output: the `float16` rounding of an accumulation within `tol` of the exact product"

instance setup_k128 { M = 8192, N = 8192, K = 128, NUM_SMS = 132, stride_am = 128, stride_ak = 1, stride_bk = 1, stride_bn = 128, stride_cm = 8192, stride_cn = 1 } notest
instance setup_k256 { M = 8192, N = 8192, K = 256, NUM_SMS = 132, stride_am = 256, stride_ak = 1, stride_bk = 1, stride_bn = 256, stride_cm = 8192, stride_cn = 1 } notest
instance setup_k384 { M = 8192, N = 8192, K = 384, NUM_SMS = 132, stride_am = 384, stride_ak = 1, stride_bk = 1, stride_bn = 384, stride_cm = 8192, stride_cn = 1 } notest
instance setup_k512 { M = 8192, N = 8192, K = 512, NUM_SMS = 132, stride_am = 512, stride_ak = 1, stride_bk = 1, stride_bn = 512, stride_cm = 8192, stride_cn = 1 } notest
instance setup_k640 { M = 8192, N = 8192, K = 640, NUM_SMS = 132, stride_am = 640, stride_ak = 1, stride_bk = 1, stride_bn = 640, stride_cm = 8192, stride_cn = 1 } notest
instance setup_k768 { M = 8192, N = 8192, K = 768, NUM_SMS = 132, stride_am = 768, stride_ak = 1, stride_bk = 1, stride_bn = 768, stride_cm = 8192, stride_cn = 1 } notest
instance setup_k896 { M = 8192, N = 8192, K = 896, NUM_SMS = 132, stride_am = 896, stride_ak = 1, stride_bk = 1, stride_bn = 896, stride_cm = 8192, stride_cn = 1 } notest
instance setup_k1024 { M = 8192, N = 8192, K = 1024, NUM_SMS = 132, stride_am = 1024, stride_ak = 1, stride_bk = 1, stride_bn = 1024, stride_cm = 8192, stride_cn = 1 } notest
instance padded { M = 256, N = 512, K = 256, NUM_SMS = 7, stride_am = 300, stride_ak = 1, stride_bk = 1,
                  stride_bn = 256, stride_cm = 1, stride_cn = 256 }
  "padded rows of `a`, `b` transposed, column-major `c`, a small `NUM_SMS`"
```
