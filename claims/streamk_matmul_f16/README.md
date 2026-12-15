# `streamk_matmul_f16`: Stream-K matrix multiplication (float16 into float32 with atomic adds)

Every covered launch ends normally; every element of `c` (zero beforehand) is a finite `float32` value within `tol` of the exact dot product of its row of `a` and column of `b` (when those are finite), whatever the split of its tile between programs and the order of the atomic additions; every other byte is unchanged.

The kernel is `streamk_matmul_kernel` of `source/streamk_matmul.py` (lines 26-64); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.StreamKMatmul.claim` in `Claim.lean`.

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
spec streamk_matmul_f16
  "Every covered launch ends normally; every element of `c` (zero beforehand) is a finite `float32`
   value within `tol` of the exact dot product of its row of `a` and column of `b` (when those are
   finite), whatever the split of its tile between programs and the order of the atomic additions;
   every other byte is unchanged."
title "Stream-K matrix multiplication (float16 into float32 with atomic adds)"
namespace Claims.StreamKMatmul
source "source/streamk_matmul.py" lines "26-64"

param M, N, K : int32  "`a.shape[0]`, `b.shape[1]`, `a.shape[1]`"
param stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn : int32
  "the strides of `a`, `b`, `c`, in elements"
param num_programs : nat  "the size of the 1-D grid (the SM count unless the caller passes one)"
param iters_per_program : int32  "`cdiv(total_iters, num_programs)`"
param total_iters : int32  "`num_tiles * cdiv(K, BLOCK_K)`"

tensor a : f16[M, K] strides [stride_am, stride_ak] in
tensor b : f16[K, N] strides [stride_bk, stride_bn] in
tensor c : f32[M, N] strides [stride_cm, stride_cn] inout

launch streamk_matmul_kernel(a, b, c, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, stride_cm,
    stride_cn, iters_per_program, total_iters, 128, 128, 64)
  grid (num_programs)
  blocks [[128], [64], [128, 1], [1, 64], [128, 64], [64, 1], [1, 128], [64, 128], [128, 128]]
  num_stages = 3  num_warps = 8

let steps := cdiv(K, 64)  "`iters_per_tile = cdiv(K, BLOCK_K)` (line 38): the `tl.dot` steps of a whole tile"
let tilesM := cdiv(M, 128)  "the tile rows"
let tilesN := cdiv(N, 128)  "the tile columns, `num_pid_n` (line 37)"

require M_pos : 0 < M and 0 < N and 0 < K  "`streamk_matmul` asserts it (line 75)"
require M_le : M + 127 <= 2^31
  "the tile rows `pid_m * 128 + i` (line 48) stay below `cdiv(M, 128) * 128 <= M + 127`"
require N_le : N + 128 <= 2^31  "`tl.cdiv(N, 128)` computes `N + 127` in `int32` (line 37)"
require K_le : K <= 2^13  "at most `128` chunks (the tolerance's range); `K + 63 < 2^31` for `tl.cdiv(K, 64)`"
require N_mul : N % 128 == 0 and N <= 2^17  "`N` is a model dimension"
require K_mul : K % 128 == 0 and K <= 2^17  "`K` is a model dimension"
require M_le22 : M <= 2^22  "`M` counts tokens: a context length"
require cn : 0 < stride_cn  "with `c_rows`, distinct elements of `c` are distinct elements of its storage"
require am_fit : (M - 1) * stride_am < 2^31  "the `int32` products `offs_m * stride_am` do not wrap (line 53)"
require ak_fit : (K - 1) * stride_ak < 2^31  "the `int32` products `offs_k * stride_ak` do not wrap (line 53)"
require bk_fit : (K - 1) * stride_bk < 2^31  "the `int32` products `offs_k * stride_bk` do not wrap (line 55)"
require bn_fit : (N - 1) * stride_bn < 2^31  "the `int32` products `offs_n * stride_bn` do not wrap (line 55)"
require cm_fit : (M - 1) * stride_cm < 2^31  "the `int32` products `offs_m * stride_cm` do not wrap (line 58)"
require c_rows : N * stride_cn <= stride_cm
  "each row of `c` fits in `stride_cm`, so the rows do not overlap"
require total : total_iters == tilesM * tilesN * steps  "the host's `num_tiles * cdiv(K, BLOCK_K)` (lines 79-80)"
require cover : total_iters <= num_programs * iters_per_program
  "the programs' ranges cover every iteration (`iters_per_program = cdiv(total_iters, num_programs)`)"
require progs_lt : num_programs * iters_per_program < 2^31
  "the `int32` values `pid * iters_per_program` and `it + iters_per_program` do not wrap"

assume c_zero : forall i < M, j < N: |init(c[i, j])| <= 0
  "`c` is `torch.zeros` (line 78): every element of the matrix holds a zero"

gen c := "np.zeros(shape, dtype=np.float32)"  "`c` is `torch.zeros` (line 78)"

def chunksum(i : nat, j : nat, t : nat) : real :=
  sum(k < 64: if 64 * t + k < K then a[i, 64 * t + k] * b[64 * t + k, j] else 0)
  "the exact sum of chunk `t`: the products `k` in `[64 t, min(64 t + 64, K))`, one `tl.dot`"
def chunkmag(i : nat, j : nat, t : nat) : real :=
  sum(k < 64: if 64 * t + k < K then liftmag(f16, a[i, 64 * t + k]) * liftmag(f16, b[64 * t + k, j]) else 0)
  "the lifted magnitude of chunk `t` (`Device.liftMag`: a subnormal counts as `2^-14`)"
def pre(i : nat, j : nat, s : nat) : real := sum(u < s: chunksum(i, j, u))
  "the exact sum of the first `s` chunks"
def dev(i : nat, j : nat, t : nat) : real := max(s < t + 1: |pre(i, j, t) - pre(i, j, s)|)
  "the largest exact sum of consecutive chunks ending before chunk `t`: what a program's accumulator can hold at chunk `t`"
def S(i : nat, j : nat) : real := sum(k < K: a[i, k] * b[k, j])
  "the exact dot product of row `i` of `a` and column `j` of `b`"
def tolmag(i : nat, j : nat) : real :=
  sum(t < steps + 1: dev(i, j, t)) + sum(t < steps: chunkmag(i, j, t))
  "the magnitude the tolerance scales with"
def tol(i : nat, j : nat) : real := 2^-15 * tolmag(i, j) + 2^-100
  "the tolerance, whatever the split of the tile between programs and the order of the atomic additions"

ensure out : forall i < M, j < N:
    (forall k < K: finite(a[i, k]) and finite(b[k, j])) ->
      finite(c[i, j]) and |c[i, j] - S(i, j)| <= tol(i, j)
  "each output: finite and within `tol` of the exact product"

instance setup_512_512_512_p132 { M = 512, N = 512, K = 512, num_programs = 132, stride_am = 512, stride_ak = 1, stride_bk = 512, stride_bn = 1, stride_cm = 512, stride_cn = 1, iters_per_program = 1, total_iters = 128 }
instance setup_3072_4096_1024_p132 { M = 3072, N = 4096, K = 1024, num_programs = 132, stride_am = 1024, stride_ak = 1, stride_bk = 4096, stride_bn = 1, stride_cm = 4096, stride_cn = 1, iters_per_program = 94, total_iters = 12288 } notest
instance setup_8192_8192_4096_p132 { M = 8192, N = 8192, K = 4096, num_programs = 132, stride_am = 4096, stride_ak = 1, stride_bk = 8192, stride_bn = 1, stride_cm = 8192, stride_cn = 1, iters_per_program = 1986, total_iters = 262144 } notest
instance small { M = 200, N = 256, K = 384, num_programs = 7, stride_am = 384, stride_ak = 1, stride_bk = 256, stride_bn = 1, stride_cm = 300, stride_cn = 1, iters_per_program = 4, total_iters = 24 }
  "a padded `c`, a program count that splits tiles"

witness small
```
