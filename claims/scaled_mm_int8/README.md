# `scaled_mm_int8`: scaled int8 GEMM, vLLM

Every covered launch ends normally; every element `c[i, j]` holds a value of the output dtype; when row `i` of `a`, column `j` of `b`, the two scales and the bias are finite with room in `float32`, `c[i, j]` is the rounding to nearest even of a finite `float32` value within `tol` of `sa * sb * S + bias`, and, when that plus `tol` is within the output format's range, it is finite and within `outTol` of it; every byte outside the matrix `c` is unchanged.

The kernel is `scaled_mm_kernel` of `source/triton_scaled_mm.py` (lines 55-206); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.ScaledMmInt8.claim` in `Claim.lean`.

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
spec scaled_mm_int8
  "Every covered launch ends normally; every element `c[i, j]` holds a value of the output dtype; when row `i` of
   `a`, column `j` of `b`, the two scales and the bias are finite with room in `float32`, `c[i, j]` is the
   rounding to nearest even of a finite `float32` value within `tol` of `sa * sb * S + bias`, and, when that plus
   `tol` is within the output format's range, it is finite and within `outTol` of it; every byte outside the
   matrix `c` is unchanged."
title "scaled int8 GEMM, vLLM"
namespace Claims.ScaledMmInt8
source "source/triton_scaled_mm.py" lines "55-206" kernel "scaled_mm_kernel"

param M, N, K : int32  "`input.shape[0]`, `weight.shape[1]`, `input.shape[1]`"
param stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn : int32
  "the strides of `input`, `weight`, `result`, in elements"
param BM, BN, BK : const  "`BLOCK_SIZE_M`, `BLOCK_SIZE_N`, `BLOCK_SIZE_K`: the host's tile"
param BSA, BSB : const  "`BLOCK_SIZE_SCALE_A`, `BLOCK_SIZE_SCALE_B`"
param saVec : bool  "`scale_a` has one value per row (`BLOCK_SIZE_SCALE_A = BLOCK_SIZE_M`), else one for all rows (`1`)"
param sbVec : bool  "`scale_b` has one value per column (`BLOCK_SIZE_SCALE_B = BLOCK_SIZE_N`), else `1`"
param od : dtype {bf16, f16}  "the output's dtype (`out_dtype`), also the bias's"
param hasBias : bool  "a bias is passed (`bias` is not `None`)"
param acc : dtype {i32}  "`ACCUMULATOR_DTYPE`: `tl.int32` (the inputs are not floating point)"

tensor a : i8[M, K] strides [stride_am, stride_ak] in  "`a_ptr`: `input`, the quantised activations"
tensor b : i8[K, N] strides [stride_bk, stride_bn] in  "`b_ptr`: `weight`, the quantised weights"
tensor sa : f32[if saVec then M else 1] in  "`scale_a_ptr`: `scale_a`, contiguous: the kernel reads element `i` for row `i`"
tensor sb : f32[if sbVec then N else 1] in  "`scale_b_ptr`: `scale_b`, contiguous"
tensor c : od[M, N] strides [stride_cm, stride_cn] out  "`c_ptr`: the result"
tensor bias : od[N] in when hasBias  "`bias_ptr`, contiguous"

launch scaled_mm_kernel(a, b, sa, sb, c, if hasBias then some(bias) else none, M, N, K, stride_am, stride_ak,
    stride_bk, stride_bn, stride_cm, stride_cn, acc, BM, BN, BK, BSA, BSB, False, False)
  grid (cdiv(M, BM) * cdiv(N, BN))
  blocks [[BM], [BN], [BK], [BM, 1], [1, BK], [BM, BK], [BK, 1], [1, BN], [BK, BN], [BM, BN],
    [BSA], [BSA, 1], [BSB], [BSB, 1],
    [1], [1, 1], [BN, 1]]

translate style float_conv = "convert"

require tile_ok : (M <= 32 and N < 8192 and BM == 64 and BN == 64 and BK == 256) or
    (M <= 32 and 8192 <= N and BM == 64 and BN == 128 and BK == 256) or
    (32 < M and M <= 64 and BM == 64 and BN == 64 and BK == 256) or
    (64 < M and M <= 128 and BM == 64 and BN == 128 and BK == 128) or
    (128 < M and BM == 128 and BN == 128 and BK == 128) or
    (BM == 32 and BN == 32 and BK == 32)
  "the tile is the host's heuristic's (`use_heuristic=True`, every caller's default) or its default block sizes (`use_heuristic=False`)"
require bsa : BSA == (if saVec then BM else 1)  "`BLOCK_SIZE_SCALE_A` (line 265)"
require bsb : BSB == (if sbVec then BN else 1)  "`BLOCK_SIZE_SCALE_B` (line 266)"
require M_pos : 0 < M  "the host's assertion `M, N, K > 0`"
require N_pos : 0 < N  "as `M_pos`"
require K_pos : 0 < K  "as `M_pos`"
require K_div : K % BK == 0
  "`K` is a multiple of `BLOCK_SIZE_K`: otherwise the last trip's masked loads have no `other`, and unspecified values enter every output's `tl.dot`"
require K_lt : K < 2^17  "each product of two `int8` values is at most `2^14`, so the `int32` accumulator never wraps"
require K_dim : K % 128 == 0 and K <= 2^17  "`K` is a model dimension (the layer's input features)"
require M_ctx : M <= 2^22  "`M`, the batch's tokens, is a context length"
require M_le : M + BM <= 2^31  "`M + BLOCK_SIZE_M` fits an `int32`"
require N_le : N + BN <= 2^31  "`tl.cdiv(N, BLOCK_SIZE_N)` computes `N + BLOCK_SIZE_N - 1` in `int32`"
require steps : BK * stride_ak < 2^31 and BK * stride_bk < 2^31
  "the `int32` products `BLOCK_SIZE_K * stride_ak` and `BLOCK_SIZE_K * stride_bk` do not wrap"
require bias_nz : hasBias -> base(bias) != 0  "line 188 tests the pointer: a CUDA tensor's data pointer is never null"

def S(i : nat, j : nat) : int := sum(k < K: a[i, k] * b[k, j])
  "the exact dot product of row `i` of `a` and column `j` of `b`"
def sca(i : nat) : real := if saVec then sa[i] else sa[0]  "row `i`'s scale"
def scb(j : nat) : real := if sbVec then sb[j] else sb[0]  "column `j`'s scale"
def beta(j : nat) : real := if hasBias then bias[j] else 0  "column `j`'s bias (`0` without one)"
def R(i : nat, j : nat) : real := sca(i) * scb(j) * S(i, j) + beta(j)  "the value the launch approximates"
def e1(i : nat, j : nat) : real := |S(i, j)| * 2^-24 + 2^-150
  "the error after `accumulator.to(tl.float32)`: one rounding"
def e2(i : nat, j : nat) : real := |sca(i)| * e1(i, j) + (|sca(i) * S(i, j)| + |sca(i)| * e1(i, j)) * 2^-24 + 2^-150
  "the error of `scale_a * x`"
def e3(i : nat, j : nat) : real :=
    |scb(j)| * e2(i, j) + (|sca(i) * scb(j) * S(i, j)| + |scb(j)| * e2(i, j)) * 2^-24 + 2^-150
  "the error of `scale_b.T * y`"
def mag(i : nat, j : nat) : real := |sca(i) * scb(j)| * (|S(i, j)| + 1) + |beta(j)|
  "the magnitude of the terms of `R`"
def tol(i : nat, j : nat) : real := 2^-21 * mag(i, j) + 2^-21
  "the `float32` tolerance before the output's rounding: above the conversion, the two scale products and the bias addition"
def room(i : nat, j : nat) : prop :=
    |sca(i)| * (|S(i, j)| + e1(i, j)) <= maxval(f32) and
    |scb(j)| * (|sca(i) * S(i, j)| + e2(i, j)) <= maxval(f32) and
    |sca(i) * scb(j) * S(i, j)| + e3(i, j) + |beta(j)| <= maxval(f32) / 2 - 2 * 2^-150
  "room in `float32` for every intermediate value"
def outU() : real := if od == f16 then 2^-11 else 2^-8  "the output format's unit roundoff"
def outMax() : real := if od == f16 then maxval(f16) else maxval(bf16)  "the output format's largest value"
def outTol(i : nat, j : nat) : real := 2 * outU() * mag(i, j) + 2^-20
  "the output's tolerance: `tol` plus one rounding of the output format"

ensure out : forall i < M, j < N:
    (if saVec then finite(sa[i]) else finite(sa[0])) and (if sbVec then finite(sb[j]) else finite(sb[0])) and
    (hasBias -> finite(bias[j])) and room(i, j) ->
      exists v in f32: finite(v) and |v - R(i, j)| <= tol(i, j) and identical(c[i, j], cvt(od, v)) and
        (|R(i, j)| + tol(i, j) <= outMax() -> finite(c[i, j]) and |c[i, j] - R(i, j)| <= outTol(i, j))
  "each output: the rounding of a `float32` value within `tol` of `R`, and, with room, within `outTol` of it"

instance setup_llama_m1_bf16 { M = 1, N = 4096, K = 4096, stride_am = 4096, stride_ak = 1, stride_bk = 1, stride_bn = 4096, stride_cm = 4096, stride_cn = 1, BM = 64, BN = 64, BK = 256, BSA = 1, BSB = 64, saVec = false, sbVec = true, od = bf16, hasBias = false, acc = i32 }
  "Llama-class layer, a single token: `(K, N) = (4096, 4096)`, per-tensor `scale_a`, per-channel `scale_b`, the weight as the transposed `[N, K]` view"

instance setup_llama_m48_f16 { M = 48, N = 2048, K = 512, stride_am = 512, stride_ak = 1, stride_bk = 2048, stride_bn = 1, stride_cm = 2048, stride_cn = 1, BM = 64, BN = 64, BK = 256, BSA = 64, BSB = 1, saVec = true, sbVec = false, od = f16, hasBias = false, acc = i32 }
  "Llama-class layer `(512, 2048)`, `M = 48`, `float16` output, per-channel-free `scale_b`, contiguous `B`"

instance setup_llama_wide_n { M = 1, N = 8192, K = 1024, stride_am = 1024, stride_ak = 1, stride_bk = 1, stride_bn = 1024, stride_cm = 8192, stride_cn = 1, BM = 64, BN = 128, BK = 256, BSA = 64, BSB = 128, saVec = true, sbVec = true, od = bf16, hasBias = false, acc = i32 }
  "Llama-class layer `(1024, 8192)`, `M = 1`: the tile `(64, 128, 256)` (`N >= 8192`)"

instance setup_llama128_k640 { M = 70, N = 5120, K = 640, stride_am = 640, stride_ak = 1, stride_bk = 1, stride_bn = 640, stride_cm = 5120, stride_cn = 1, BM = 64, BN = 128, BK = 128, BSA = 64, BSB = 128, saVec = true, sbVec = true, od = bf16, hasBias = false, acc = i32 }
  "a `K` that is a multiple of `128` but not of `256` (`(640, 5120)`), `M = 70`: the tile's `BLOCK_SIZE_K` is `128`"

instance setup_vllm_plain_64_4096_4096 { M = 64, N = 4096, K = 4096, stride_am = 4096, stride_ak = 1, stride_bk = 1, stride_bn = 4096, stride_cm = 4096, stride_cn = 1, BM = 64, BN = 64, BK = 256, BSA = 64, BSB = 64, saVec = true, sbVec = true, od = bf16, hasBias = false, acc = i32 }
  "vLLM's descriptor test, plain path: `(M, N, K) = (64, 4096, 4096)`"
instance setup_llama_m16_bias { M = 16, N = 2048, K = 256, stride_am = 256, stride_ak = 1, stride_bk = 1, stride_bn = 256, stride_cm = 2048, stride_cn = 1, BM = 64, BN = 64, BK = 256, BSA = 64, BSB = 64, saVec = true, sbVec = true, od = bf16, hasBias = true, acc = i32 }
  "Llama-class layer `(256, 2048)`, `M = 16`, per-token and per-channel scales, a bias"
instance setup_llama_m100 { M = 100, N = 2048, K = 512, stride_am = 512, stride_ak = 1, stride_bk = 1, stride_bn = 512, stride_cm = 2048, stride_cn = 1, BM = 64, BN = 128, BK = 128, BSA = 64, BSB = 128, saVec = true, sbVec = true, od = f16, hasBias = true, acc = i32 }
  "Llama-class layer `(512, 2048)`, `M = 100`: the tile `(64, 128, 128)`"
instance setup_llama_m300 { M = 300, N = 2048, K = 256, stride_am = 256, stride_ak = 1, stride_bk = 2048, stride_bn = 1, stride_cm = 2048, stride_cn = 1, BM = 128, BN = 128, BK = 128, BSA = 1, BSB = 1, saVec = false, sbVec = false, od = bf16, hasBias = true, acc = i32 }
  "Llama-class layer `(256, 2048)`, `M = 300`: the tile `(128, 128, 128)`, per-tensor scales"
instance setup_vllm_test_64_971_1024 { M = 64, N = 971, K = 1024, stride_am = 1024, stride_ak = 1, stride_bk = 1, stride_bn = 1024, stride_cm = 971, stride_cn = 1, BM = 64, BN = 64, BK = 256, BSA = 64, BSB = 64, saVec = true, sbVec = true, od = f16, hasBias = true, acc = i32 }
  "vLLM's test shape `(M, N, K) = (64, 971, 1024)`, with a bias"
instance setup_vllm_test_512_20486_1024 { M = 512, N = 20486, K = 1024, stride_am = 1024, stride_ak = 1, stride_bk = 1, stride_bn = 1024, stride_cm = 20486, stride_cn = 1, BM = 128, BN = 128, BK = 128, BSA = 128, BSB = 128, saVec = true, sbVec = true, od = bf16, hasBias = true, acc = i32 } notest
  "vLLM's test shape `(512, 20486, 1024)`, with a bias"
instance setup_default_tile { M = 33, N = 64, K = 128, stride_am = 128, stride_ak = 1, stride_bk = 64, stride_bn = 1, stride_cm = 64, stride_cn = 1, BM = 32, BN = 32, BK = 32, BSA = 32, BSB = 32, saVec = true, sbVec = true, od = bf16, hasBias = true, acc = i32 }
  "the host's default block sizes `(32, 32, 32)` (`use_heuristic=False`)"
```
