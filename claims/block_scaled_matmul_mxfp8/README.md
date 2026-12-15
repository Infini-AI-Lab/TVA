# `block_scaled_matmul_mxfp8`: Block-scaled matmul, Triton tutorial 10 (`block_scaled_matmul_kernel`, mxfp8 and mixed: e4m3 by e4m3 or by e2m1 with e8m0 scales, float16 output)

Every covered launch ends normally; each element of `c` is the `float16` rounding of a finite `float32` value within `vTol` of the exact block-scaled dot product `S` of its row of `a` and row of `b`, and when `float16` has room, finite and within `cTol` of `S`; every other byte is unchanged.

The kernel is `block_scaled_matmul_kernel` of `source/10-block-scaled-matmul.py` (lines 174-240); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.BlockScaledMxfp8.claim` in `Claim.lean`.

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
spec block_scaled_matmul_mxfp8
  "Every covered launch ends normally; each element of `c` is the `float16` rounding of a finite `float32` value
   within `vTol` of the exact block-scaled dot product `S` of its row of `a` and row of `b`, and when `float16`
   has room, finite and within `cTol` of `S`; every other byte is unchanged."
title "Block-scaled matmul, Triton tutorial 10 (`block_scaled_matmul_kernel`, mxfp8 and mixed: e4m3 by e4m3 or by e2m1 with e8m0 scales, float16 output)"
namespace Claims.BlockScaledMxfp8
source "source/10-block-scaled-matmul.py" lines "174-240" kernel "block_scaled_matmul_kernel"

param M, N, K : const
  "`M`, `N`, `K` (the host passes them as `tl.constexpr`s): `a` is `M x K`, `b` is `N x K`, `c` is `M x N`"
param bdt : dtype {f8e4nv, u8}
  "the storage dtype of `b`: `u8` (two `e2m1` elements per byte, `to_packed_tensor(dim=1)`, line 363) for `block_scale_type = mixed`, `float8e4nv` for `mxfp8`"
param EB : const
  "`ELEM_PER_BYTE_B` (line 337): `2` for `mixed`, `1` for `mxfp8`"

tensor a : f8e4nv[M, K] in  "`a`, contiguous `M x K` (`a_ref.to(torch.float8_e4m3fn)`, line 354)"
tensor b : bdt[N, K // EB] in
  "`b`, contiguous: `N x K` `float8e4nv` for `mxfp8`; `N x (K / 2)` `uint8` of packed `e2m1` for `mixed`, element `(j, k)` in byte `(j, k // 2)`, the low nibble for an even `k`"
tensor a_scale : u8[1, M // 128, K // 128, 2, 256] in
  "the `e8m0` scales of `a`, `[M // 128, K // 128, 32, 16]` (line 370) viewed as `[1, M // 128, K // 128, 2, 256]` (line 401)"
tensor b_scale : u8[1, N // 128, K // 128, 2, 256] in
  "the `e8m0` scales of `b`, `[N // 128, K // 128, 32, 16]` (line 371) viewed as `[1, N // 128, K // 128, 2, 256]` (line 402)"
tensor c : f16[M, N] out  "the output (`torch.empty((M, N), dtype=torch.float16)`, line 244)"

launch block_scaled_matmul_kernel(tdesc(a, block=[128, 128]), tdesc(a_scale, block=[1, 1, 1, 2, 256]),
    tdesc(b, block=[256, 128 // EB]), tdesc(b_scale, block=[1, 2, 1, 2, 256]), tdesc(c, block=[128, 256]),
    M, N, K, 1, 1, EB, 32, 128, 256, 128, 1, 2, 1, 4, True)
  grid (cdiv(M, 128) * cdiv(N, 256))
  blocks [[128, 256], [128, 128], [256, 128 // EB], [128 // EB, 256], [1, 1, 1, 2, 256],
    [1, 1, 32, 4, 4], [1, 4, 32, 1, 4], [128, 4], [1, 2, 1, 2, 256], [2, 1, 32, 4, 4],
    [2, 4, 32, 1, 4], [256, 4]]

require dtype_eb : (bdt == u8 and EB == 2) or (bdt == f8e4nv and EB == 1)
  "`ELEM_PER_BYTE_B` follows `b`'s storage (line 337)"
require M_ok : 0 < M and M % 128 == 0 and M < 2^31
  "`M` is a positive multiple of `128`: the scales of `a` come in blocks of `128` rows (`M // 128`, line 370); every tile of `a` is then full"
require N_ok : 0 < N and N % 128 == 0 and N < 2^31
  "`N` is a positive multiple of `128` (`N // 128`, line 371); the last column of tiles may be half outside `c`"
require K_ok : 0 < K and K % 128 == 0 and K <= 2^17
  "`K` is a positive multiple of `128` (`K // VEC_SIZE // 4`, line 370; the benchmark's `assert K % 128 == 0`, line 473), at most `2^17` (eight times the largest the file launches; beyond it the tolerance grows past a few percent of the typical output)"
require M_ctx : M <= 2^22  "`M` counts tokens (the rows of the activations): a context length"
require N_dim : N <= 2^17  "`N` is a model dimension (the output features)"
require base_al : base(a) % 16 == 0 and base(b) % 16 == 0 and base(a_scale) % 16 == 0 and base(b_scale) % 16 == 0 and base(c) % 16 == 0
  "each tensor starts at a `16`-byte-aligned address (the host's `TensorDescriptor` asserts it; PyTorch's allocations are)"

translate ttir ELEM_PER_BYTE_B = if bdt == u8 then 2 else 1

let mixed := bdt == u8  "`block_scale_type == \"mixed\"`"

def scaleV(s : nat) : real := 2 ^ (s - 127)  "the value of an `e8m0` scale byte `s`: `2^(s - 127)` (OCP MX)"
def sIdx(r : nat, k : nat) : nat :=
  16 * (r % 32) + 4 * (r % 128 // 32) + k % 128 // 32
  "the position of the scale of element `(r, k)` inside its `[2, 256]` block of the scale layout (the `128 x 4` blocks of the cuBLAS/`tcgen05` layout, lines 47-63), as the host's reference unpacks it (`unpack_scale`, lines 411-416: the permutation `(0, 3, 2, 1, 4)` of the `[R // 128, K // 128, 32, 4, 4]` view)"
def saB(i : nat, k : nat) : nat := bits(a_scale[0, i // 128, k // 128, sIdx(i, k) // 256, sIdx(i, k) % 256])
  "the scale byte of element `(i, k)` of `a`"
def sbB(j : nat, k : nat) : nat := bits(b_scale[0, j // 128, k // 128, sIdx(j, k) // 256, sIdx(j, k) % 256])
  "the scale byte of element `(j, k)` of `b`"
def xbBits(j : nat, k : nat) : nat :=
  if mixed then bits(b[j, k // 2]) // 2 ^ (4 * (k % 2)) % 16 else bits(b[j, k])
  "the bits of element `(j, k)` of `b`: for `mixed` the nibble `k % 2` (low first: `(high << 4) | low`, `MXFP4Tensor.to_packed_tensor`) of byte `(j, k // 2)`"
def bFin(j : nat, k : nat) : prop := if mixed then ffin(e2m1, xbBits(j, k)) else ffin(e4m3, xbBits(j, k))
  "whether element `(j, k)` of `b` is finite (every `e2m1` pattern is)"
def bVal(j : nat, k : nat) : real := if mixed then fval(e2m1, xbBits(j, k)) else fval(e4m3, xbBits(j, k))
  "the value of element `(j, k)` of `b`"
def aVal(i : nat, k : nat) : real := fval(e4m3, bits(a[i, k]))  "the value of element `(i, k)` of `a`"
def aFin(i : nat, k : nat) : prop := ffin(e4m3, bits(a[i, k]))  "whether element `(i, k)` of `a` is finite"

def prodV(i : nat, j : nat, k : nat) : real := aVal(i, k) * scaleV(saB(i, k)) * (bVal(j, k) * scaleV(sbB(j, k)))
  "product `k` of the reduction of output element `(i, j)`: each element times `2^(s - 127)` of its scale byte"
let rho := device.relDot16(128)  "the relative constant of one `tl.dot_scaled` step of `128` products: `relDot16 128 = 130 * 2^-22`"
let alpha := device.absDot16(128)  "the absolute constant of one step: `absDot16 128 = 130 * 2^-126`"
def ref(i : nat, j : nat) : real := sum(k < K: prodV(i, j, k))  "the exact result `S` of element `(i, j)`"
def dotAbs(i : nat, j : nat) : real := sum(k < K: |prodV(i, j, k)|)  "the sum of the products' magnitudes"
def partSum(i : nat, j : nat, t : nat) : real := sum(k < 128 * t: prodV(i, j, k))
  "the exact partial sum after `t` steps of the loop (the products `k < 128 t`)"
def chunkAbs(i : nat, j : nat, t : nat) : real := sum(k < 128: |prodV(i, j, 128 * t + k)|)
  "the magnitude of step `t`'s products (`128 t <= k < 128 (t + 1)`)"
def tol(i : nat, j : nat, t : nat) : real :=
  if t == 0 then 0 else tol(i, j, t - 1) + rho * (|partSum(i, j, nat(t - 1))| + tol(i, j, t - 1) + chunkAbs(i, j, nat(t - 1))) + alpha
  "the step recursion after `t` steps: `tol 0 = 0`, step `t` adds `rho * (|partSum t| + tol t + chunkAbs t) + alpha`, the library's bound for one `tl.dot_scaled` of `128` products into the accumulator"
def tolOut(i : nat, j : nat) : real := tol(i, j, K // 128)  "the step recursion over the `K / 128` steps of the loop"
def magOut(i : nat, j : nat) : real := sum(t < K // 128: |partSum(i, j, t)| + chunkAbs(i, j, t))
  "the magnitude the loop's steps carry: `mu = sum_t (|partSum t| + chunkAbs t)`"
def vTol(i : nat, j : nat) : real := 2 ^ (-14) * magOut(i, j) + 2 ^ (-108)  "the tolerance of the `float32` result: `2^-14 mu + 2^-108`"
def cTol(i : nat, j : nat) : real := 2 ^ (-11) * |ref(i, j)| + 2 ^ (-14) * magOut(i, j) + 2 ^ (-24)
  "the tolerance of the `float16` output: one rounding of the result plus `2^-14 mu + 2^-24`"

assume a_dom : forall i < M, k < K:
    aFin(i, k) and device.e8m0Dom(saB(i, k)) and device.scaledDomBF16(aVal(i, k) * scaleV(saB(i, k)))
  "every element of `a` with its scale is in the domain of the device facts: finite, the scale byte in `1 ... 254`, the scaled value `0` or a normal `bfloat16` magnitude"
assume b_dom : forall j < N, k < K:
    bFin(j, k) and device.e8m0Dom(sbB(j, k)) and device.scaledDomBF16(bVal(j, k) * scaleV(sbB(j, k)))
  "every element of `b` with its scale is in the domain of the device facts"
assume room : forall i < M, j < N: dotAbs(i, j) + tolOut(i, j) <= 2^127  "room in `float32` for every output element"

ensure out : forall i < M, j < N:
    exists v in f32: finite(v) and |v - ref(i, j)| <= vTol(i, j) and c[i, j] == cvt(f16, v) and
      (|ref(i, j)| + tolOut(i, j) <= maxval(f16) -> finite(c[i, j]) and |c[i, j] - ref(i, j)| <= cTol(i, j))
  "each output: the `float16` rounding of a finite `float32` value within `vTol` of the exact result; when there is room in `float16`, finite and within `cTol`"

instance setup_test_8192 { M = 8192, N = 8192, K = 8192, bdt = f8e4nv, EB = 1 } notest
instance setup_bench_k512 { M = 8192, N = 8192, K = 512, bdt = f8e4nv, EB = 1 } notest
instance setup_bench_k8192 { M = 8192, N = 8192, K = 8192, bdt = f8e4nv, EB = 1 } notest
instance setup_bench_k10240 { M = 8192, N = 8192, K = 10240, bdt = f8e4nv, EB = 1 } notest
instance setup_bench_k12288 { M = 8192, N = 8192, K = 12288, bdt = f8e4nv, EB = 1 } notest
instance setup_bench_k14336 { M = 8192, N = 8192, K = 14336, bdt = f8e4nv, EB = 1 } notest
instance setup_bench_k16384 { M = 8192, N = 8192, K = 16384, bdt = f8e4nv, EB = 1 } notest
instance setup_bench_k131072 { M = 8192, N = 8192, K = 131072, bdt = f8e4nv, EB = 1 } notest
instance setup_mixed_test_8192 { M = 8192, N = 8192, K = 8192, bdt = u8, EB = 2 } notest
instance setup_mixed_bench_k512 { M = 8192, N = 8192, K = 512, bdt = u8, EB = 2 } notest
instance setup_mixed_bench_k131072 { M = 8192, N = 8192, K = 131072, bdt = u8, EB = 2 } notest
instance small_mxfp8 { M = 256, N = 384, K = 512, bdt = f8e4nv, EB = 1 } notest
instance small_mixed { M = 128, N = 256, K = 384, bdt = u8, EB = 2 } notest

instance tiny_mxfp8 { M = 128, N = 128, K = 256, bdt = f8e4nv, EB = 1 }
instance tiny_mixed { M = 128, N = 128, K = 256, bdt = u8, EB = 2 }

gen a_scale := "rng.integers(100, 127, shape).astype(np.uint8)"
gen b_scale := "rng.integers(100, 127, shape).astype(np.uint8)"

witness tiny_mxfp8 unfold { a_scale = 127, b_scale = 127 }
```
