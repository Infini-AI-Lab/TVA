# `attn_bwd_f16`: attention backward (float16), Triton tutorial 06

Every covered launch ends normally; for each head, row and column, each of `dv`, `dk`, `dq` holds a `float16` value `c`; when the head's values are covered (`headOk`), `c` is the `float16` rounding of a finite `float32` value within the tolerance (`dvTol`, `dkTol`, `dqTol`) of the exact value `E`, and when `|E| + T <= 65504`, `c` is finite and within `T + (|E| + T) 2^-11 + 2^-25` of `E`; every other byte is unchanged.

The kernel is `_attn_bwd` of `source/06-fused-attention.py` (lines 366-500); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.AttnBwd.claim` in `Claim.lean`.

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
spec attn_bwd_f16
  "Every covered launch ends normally; for each head, row and column, each of `dv`, `dk`, `dq` holds a
   `float16` value `c`; when the head's values are covered (`headOk`), `c` is the `float16` rounding of a
   finite `float32` value within the tolerance (`dvTol`, `dkTol`, `dqTol`) of the exact value `E`, and
   when `|E| + T <= 65504`, `c` is finite and within `T + (|E| + T) 2^-11 + 2^-25` of `E`; every other
   byte is unchanged."
title "attention backward (float16), Triton tutorial 06"
namespace Claims.AttnBwd
source "source/06-fused-attention.py" lines "366-500" kernel "_attn_bwd"

param Z : int32        "`BATCH` (`q.shape[0]`)"
param H : int32        "`N_HEAD` (`q.shape[1]`), the kernel's `H`"
param N_CTX : int32    "`N_CTX` (`q.shape[2]`)"
param HEAD_DIM : const "`HEAD_DIM` (`ctx.HEAD_DIM`, the last dimension)"
param CAUSAL : bool    "`CAUSAL` (`ctx.causal`)"
param sm_scale : double "`sm_scale` (`ctx.sm_scale`), the Python float the host passes"

tensor Q : f16[Z * H * N_CTX, HEAD_DIM] in
  "`Q`: `q`; row `(z * H + h) * N_CTX + r`, column `c` of the `(BATCH, N_HEAD, N_CTX, HEAD_DIM)` tensor"
tensor K : f16[Z * H * N_CTX, HEAD_DIM] in
  "`K`: `arg_k = k * (sm_scale * RCP_LN2)` (line 597), laid out as `Q`"
tensor V : f16[Z * H * N_CTX, HEAD_DIM] in      "`V`: `v`, laid out as `Q`"
tensor DO : f16[Z * H * N_CTX, HEAD_DIM] in     "`DO`: `do`, laid out as `Q`"
tensor DQ : f16[Z * H * N_CTX, HEAD_DIM] out    "`DQ`: `dq` (`torch.empty_like(q)`), laid out as `Q`"
tensor DK : f16[Z * H * N_CTX, HEAD_DIM] out    "`DK`: `dk`, laid out as `Q`"
tensor DV : f16[Z * H * N_CTX, HEAD_DIM] out    "`DV`: `dv`, laid out as `Q`"
tensor M : f32[Z * H * N_CTX] in
  "`M`: the forward's base-2 log-sum-exp; element `(z * H + h) * N_CTX + r` of the `(BATCH, N_HEAD, N_CTX)` tensor"
tensor D : f32[Z * H * N_CTX] in                "`D`: `delta`, laid out as `M`"

launch _attn_bwd(Q, K, V, sm_scale, DO, DQ, DK, DV, M, D,
    int32(H * N_CTX * HEAD_DIM), int32(N_CTX * HEAD_DIM), int32(HEAD_DIM), int32(1),
    H, N_CTX, 32, 128, 128, 32, 2, HEAD_DIM, CAUSAL)
  grid (N_CTX // 128, 1, Z * H)
  blocks [[16], [32], [128], [HEAD_DIM], [1, 16], [1, 32], [16, 1], [32, 1], [128, 1], [1, HEAD_DIM],
    [HEAD_DIM, 1], [HEAD_DIM, 16], [HEAD_DIM, 32], [16, HEAD_DIM], [32, HEAD_DIM], [128, 16], [128, 32],
    [128, HEAD_DIM]]
  num_warps = 4  num_stages = 5

translate style int_conv = "cast", same_dtype = "convert"

require hd : HEAD_DIM == 16 or HEAD_DIM == 32 or HEAD_DIM == 64 or HEAD_DIM == 128 or HEAD_DIM == 256
  "the forward's assertion (line 512), which made `M`"
require n_mod : N_CTX % 128 == 0           "the host asserts `N_CTX % 128 == 0` (line 599)"
require n_le : N_CTX <= 2^14               "the benchmark's largest context (`2^10 ... 2^14`, line 718)"
require z_le : Z <= 8192                   "`BATCH` is a batch size, the number of sequences"
require off_lt : (Z * H - 1) * N_CTX * HEAD_DIM < 2^31
  "the kernel's `int32` offsets (`adj` and `bhid * N_CTX`, lines 384-385) do not wrap"
require stride_lt : H * N_CTX * HEAD_DIM < 2^31
  "`stride_z = q.stride(0)` is passed as an `int32`"
require sm_le : |f32(sm_scale)| <= 2^16
  "the `float32` the kernel receives for `sm_scale` is finite and at most `2^16` in magnitude"

let relH := device.relDot16(HEAD_DIM)
  "the relative constant of one `tl.dot` over `HEAD_DIM` products (`Device.relDot16`)"
let absH := device.absDot16(HEAD_DIM)
  "the absolute constant of one `tl.dot` over `HEAD_DIM` products (`Device.absDot16`)"
let rhoStep := device.stepRel(32)
  "the relative error of one accumulation step `acc += tl.dot(a, b)` over at most `32` products"
let alphaStep := device.stepAbs(32)
  "the absolute error of one accumulation step"
let LN2 := 1453635 / 2097152
  "the `float32` constant `LN2` (line 381): `0x3f317218`"

def accBound(T : nat, B : real) : real := ((1 + rhoStep) ^ T - 1) * B + T * (1 + rhoStep) ^ T * alphaStep
  "the error after `T` accumulation steps whose products' magnitudes sum to `B`"
def liftBound(B : real) : real := if B < 2^-24 then 0 else max(B, 2^-14)
  "a bound on the lifted magnitude of a `float16` value of magnitude at most `B`"
def subErr(s : real, a : real, x : real) : real :=
  relH * a + absH + 3 * device.u(f32) * (|s| + relH * a + absH + |x|) + 4 * device.eta(f32)
  "the error bound of a computed `tl.dot(a, b) - x` (a dot of exact sum `s` and lifted magnitude sum `a`, then the `float32` subtraction of `x`)"

def interacts(n : nat, m : nat) : prop := not CAUSAL or n <= m
  "key row `n` and query row `m` interact: `CAUSAL` is off, or `n <= m`"

def dotKQ(b : nat, n : nat, m : nat) : real := sum(c < HEAD_DIM: K[b * N_CTX + n, c] * Q[b * N_CTX + m, c])
  "`sum_c K[n, c] Q[m, c]` in head `b`"
def magKQ(b : nat, n : nat, m : nat) : real :=
  sum(c < HEAD_DIM: liftmag(f16, K[b * N_CTX + n, c]) * liftmag(f16, Q[b * N_CTX + m, c]))
  "the lifted magnitude of that dot"
def dotVD(b : nat, n : nat, m : nat) : real := sum(c < HEAD_DIM: V[b * N_CTX + n, c] * DO[b * N_CTX + m, c])
  "`sum_c V[n, c] dO[m, c]`"
def magVD(b : nat, n : nat, m : nat) : real :=
  sum(c < HEAD_DIM: liftmag(f16, V[b * N_CTX + n, c]) * liftmag(f16, DO[b * N_CTX + m, c]))
  "the lifted magnitude of that dot"

def expE(b : nat, n : nat, m : nat) : real := dotKQ(b, n, m) - M[b * N_CTX + m]
  "the exact exponent `sum_c K[n, c] Q[m, c] - L[m]`"
def expErr(b : nat, n : nat, m : nat) : real := subErr(dotKQ(b, n, m), magKQ(b, n, m), M[b * N_CTX + m])
  "the bound on the computed exponent's error"
def dpE(b : nat, n : nat, m : nat) : real := dotVD(b, n, m) - D[b * N_CTX + m]
  "the exact `dP[n, m] - Delta[m]`"
def dpErr(b : nat, n : nat, m : nat) : real := subErr(dotVD(b, n, m), magVD(b, n, m), D[b * N_CTX + m])
  "the bound on its computed value's error"
def dpBound(b : nat, n : nat, m : nat) : real := |dpE(b, n, m)| + dpErr(b, n, m)
  "a bound on the computed `dP - Delta`'s magnitude"
def pBound(b : nat, n : nat, m : nat) : real := (1 + 2^-22) * exp2(expE(b, n, m) + expErr(b, n, m)) + 2^-126
  "a bound on the computed `tl.math.exp2`'s magnitude (`Device.Exp2F32`'s `2^-22` and `2^-126`, at the largest exponent the error allows)"
def pExact(b : nat, n : nat, m : nat) : real := if interacts(n, m) then exp2(expE(b, n, m)) else 0
  "the exact `P[n, m]`"
def dsExact(b : nat, n : nat, m : nat) : real := pExact(b, n, m) * dpE(b, n, m)
  "the exact `dS[n, m] = P[n, m] (dP[n, m] - Delta[m])`"
def p16Error(b : nat, n : nat, m : nat) : real :=
  if interacts(n, m) then
    pBound(b, n, m) - exp2(expE(b, n, m)) + device.u(f16) * pBound(b, n, m) + device.eta(f16)
  else 0
  "the error bound of the `float16` `P` (line 302): the exponent's and `exp2`'s errors, and one rounding to `float16`; `0` when masked"
def p16Bound(b : nat, n : nat, m : nat) : real :=
  if interacts(n, m) then (1 + device.u(f16)) * pBound(b, n, m) + device.eta(f16) else 0
  "a bound on the `float16` `P`'s magnitude"
def p16Lift(b : nat, n : nat, m : nat) : real := liftBound(p16Bound(b, n, m))
  "a bound on the `float16` `P`'s lifted magnitude, the operand of line 303's `tl.dot`"
def dsError(b : nat, n : nat, m : nat) : real :=
  (pBound(b, n, m) - exp2(expE(b, n, m))) * dpBound(b, n, m) + exp2(expE(b, n, m)) * dpErr(b, n, m) +
    device.u(f32) * (pBound(b, n, m) * dpBound(b, n, m)) + device.eta(f32)
  "the error bound of the `float32` `dS` (line 308), before its rounding to `float16`"
def dsBound(b : nat, n : nat, m : nat) : real :=
  (1 + device.u(f32)) * (pBound(b, n, m) * dpBound(b, n, m)) + device.eta(f32)
  "a bound on the `float32` `dS`'s magnitude"
def ds16Error(b : nat, n : nat, m : nat) : real :=
  if interacts(n, m) then dsError(b, n, m) + device.u(f16) * dsBound(b, n, m) + device.eta(f16) else 0
  "the error bound of the `float16` `dS` (line 309); `0` when masked"
def ds16Bound(b : nat, n : nat, m : nat) : real :=
  if interacts(n, m) then (1 + device.u(f16)) * dsBound(b, n, m) + device.eta(f16) else 0
  "a bound on the `float16` `dS`'s magnitude"
def ds16Lift(b : nat, n : nat, m : nat) : real := liftBound(ds16Bound(b, n, m))
  "a bound on the `float16` `dS`'s lifted magnitude, the operand of lines 310 and 358's `tl.dot`"

def kvSteps(n : nat) : nat := if CAUSAL then nat(8 + (N_CTX - 128 * (n // 128) - 128) // 32) else N_CTX // 32
  "the accumulation steps for key row `n` (lines 415-443): `N_CTX / 32`; with `CAUSAL`, `8` masked steps and the rows past the block"
def qSteps(m : nat) : nat := if CAUSAL then 8 + 128 * (m // 128) // 32 else N_CTX // 32
  "the accumulation steps for query row `m` (lines 468-496)"

def dvExact(b : nat, n : nat, j : nat) : real := sum(m < N_CTX: pExact(b, n, m) * DO[b * N_CTX + m, j])
  "the exact `dV[n, j] = sum_m P[n, m] dO[m, j]`"
def dvTol(b : nat, n : nat, j : nat) : real :=
  sum(m < N_CTX: p16Error(b, n, m) * |DO[b * N_CTX + m, j]|) +
    accBound(kvSteps(n), sum(m < N_CTX: p16Lift(b, n, m) * liftmag(f16, DO[b * N_CTX + m, j])))
  "the tolerance of `dV[n, j]`'s `float32` value: the `float16` `P`'s errors weighted by `|dO|`, and the accumulation's error"
def dkSum(b : nat, n : nat, j : nat) : real := sum(m < N_CTX: dsExact(b, n, m) * Q[b * N_CTX + m, j])
  "`sum_m dS[n, m] Q[m, j]`"
def dkAcc(b : nat, n : nat, j : nat) : real :=
  sum(m < N_CTX: ds16Error(b, n, m) * |Q[b * N_CTX + m, j]|) +
    accBound(kvSteps(n), sum(m < N_CTX: ds16Lift(b, n, m) * liftmag(f16, Q[b * N_CTX + m, j])))
  "the tolerance of the accumulated `sum_m dS[n, m] Q[m, j]`"
def dkExact(b : nat, n : nat, j : nat) : real := f32(sm_scale) * dkSum(b, n, j)
  "the exact `dK[n, j] = sm_scale sum_m dS[n, m] Q[m, j]` (`sm_scale` as the kernel receives it)"
def dkTol(b : nat, n : nat, j : nat) : real :=
  |f32(sm_scale)| * dkAcc(b, n, j) + device.u(f32) * (|f32(sm_scale)| * (|dkSum(b, n, j)| + dkAcc(b, n, j))) +
    device.eta(f32)
  "the tolerance of `dK[n, j]`'s `float32` value: the accumulation's, scaled, and the rounding of the product by `sm_scale` (line 449)"
def dqSum(b : nat, m : nat, j : nat) : real := sum(n < N_CTX: dsExact(b, n, m) * K[b * N_CTX + n, j])
  "`sum_n dS[n, m] K[n, j]`"
def dqAcc(b : nat, m : nat, j : nat) : real :=
  sum(n < N_CTX: ds16Error(b, n, m) * |K[b * N_CTX + n, j]|) +
    accBound(qSteps(m), sum(n < N_CTX: ds16Lift(b, n, m) * liftmag(f16, K[b * N_CTX + n, j])))
  "the tolerance of the accumulated `sum_n dS[n, m] K[n, j]`"
def dqExact(b : nat, m : nat, j : nat) : real := LN2 * dqSum(b, m, j)
  "the exact `dQ[m, j] = LN2 sum_n dS[n, m] K[n, j]`"
def dqTol(b : nat, m : nat, j : nat) : real :=
  LN2 * dqAcc(b, m, j) + device.u(f32) * (LN2 * (|dqSum(b, m, j)| + dqAcc(b, m, j))) + device.eta(f32)
  "the tolerance of `dQ[m, j]`'s `float32` value: the accumulation's, scaled, and the rounding of the product by `LN2` (line 499)"

def headOk(b : nat) : prop :=
  (forall r < N_CTX, c < HEAD_DIM:
      finite(Q[b * N_CTX + r, c]) and finite(K[b * N_CTX + r, c]) and finite(V[b * N_CTX + r, c]) and
        finite(DO[b * N_CTX + r, c])) and
    (forall r < N_CTX: |M[b * N_CTX + r]| <= 2^126 and |D[b * N_CTX + r]| <= 2^126) and
    (forall n < N_CTX, m < N_CTX:
      interacts(n, m) -> expE(b, n, m) + expErr(b, n, m) <= 15 and pBound(b, n, m) * dpBound(b, n, m) <= 2^15)
  "the inputs of head `b` that the accuracy covers: every value finite; `|L|` and `|Delta|` at most `2^126`; and for every interacts pair, the exponent at most `15` with its error (so `P <= 2^15` fits `float16` and `float32`) and `|P (dP - Delta)|`'s bound at most `2^15` (it fits `float16`). On the host's inputs `P <= 1`"

ensure dv : forall b < Z * H, r < N_CTX, j < HEAD_DIM:
    headOk(b) ->
      exists v in f32: finite(v) and |v - dvExact(b, r, j)| <= dvTol(b, r, j) and
          DV[b * N_CTX + r, j] == cvt(f16, v) and
        (|dvExact(b, r, j)| + dvTol(b, r, j) <= maxval(f16) ->
          finite(DV[b * N_CTX + r, j]) and
            |DV[b * N_CTX + r, j] - dvExact(b, r, j)| <=
              dvTol(b, r, j) + (|dvExact(b, r, j)| + dvTol(b, r, j)) * device.u(f16) + device.eta(f16))
  "each `dv` element: the `float16` rounding of a `float32` within `dvTol` of the exact value, and when there is room in `float16`, finite and within the tolerance plus one `float16` rounding"
ensure dk : forall b < Z * H, r < N_CTX, j < HEAD_DIM:
    headOk(b) ->
      exists v in f32: finite(v) and |v - dkExact(b, r, j)| <= dkTol(b, r, j) and
          DK[b * N_CTX + r, j] == cvt(f16, v) and
        (|dkExact(b, r, j)| + dkTol(b, r, j) <= maxval(f16) ->
          finite(DK[b * N_CTX + r, j]) and
            |DK[b * N_CTX + r, j] - dkExact(b, r, j)| <=
              dkTol(b, r, j) + (|dkExact(b, r, j)| + dkTol(b, r, j)) * device.u(f16) + device.eta(f16))
  "each `dk` element, as `dv` with `dkExact` and `dkTol`"
ensure dq : forall b < Z * H, r < N_CTX, j < HEAD_DIM:
    headOk(b) ->
      exists v in f32: finite(v) and |v - dqExact(b, r, j)| <= dqTol(b, r, j) and
          DQ[b * N_CTX + r, j] == cvt(f16, v) and
        (|dqExact(b, r, j)| + dqTol(b, r, j) <= maxval(f16) ->
          finite(DQ[b * N_CTX + r, j]) and
            |DQ[b * N_CTX + r, j] - dqExact(b, r, j)| <=
              dqTol(b, r, j) + (|dqExact(b, r, j)| + dqTol(b, r, j)) * device.u(f16) + device.eta(f16))
  "each `dq` element, as `dv` with `dqExact` and `dqTol`"

gen Q := "rng.standard_normal(shape) * 0.5"  "`q`, as the tutorial's test draws it"
gen K := "rng.standard_normal(shape) * (0.5 * sm_scale * 1.4426950408889634)"
  "`arg_k = k * (sm_scale * RCP_LN2)` (line 597), `k` as the test draws it"
gen M := "np.log2(np.where(np.logical_or(not CAUSAL, np.arange(N_CTX)[:, None] <= np.arange(N_CTX)[None, :]), np.exp2(np.einsum('bnc,bmc->bnm', K.astype(np.float64).reshape(Z * H, N_CTX, HEAD_DIM), Q.astype(np.float64).reshape(Z * H, N_CTX, HEAD_DIM))), 0).sum(1)).reshape(shape)"
  "the forward's base-2 log-sum-exp of each query row over the rows it interacts with, so that `P <= 1` as on the host's inputs"
gen D := "rng.standard_normal(shape) * 0.1"  "`delta` (small values: the host's `sum o * do`)"

instance test_small { Z = 1, H = 2, N_CTX = 128, HEAD_DIM = 64, CAUSAL = false, sm_scale = 0.5 }
  "the test's smallest launch, not causal"
instance test_small_causal { Z = 1, H = 2, N_CTX = 128, HEAD_DIM = 64, CAUSAL = true, sm_scale = 0.5 }
  "the test's smallest launch, causal"
instance test_1024 { Z = 1, H = 2, N_CTX = 1024, HEAD_DIM = 128, CAUSAL = true, sm_scale = 0.5 }
  "a test launch at `N_CTX = 1024`"
instance test_large { Z = 4, H = 48, N_CTX = 4096, HEAD_DIM = 128, CAUSAL = true, sm_scale = 0.5 }
  "the test's largest launch (`SETUP.md`)"
instance bench_large { Z = 4, H = 32, N_CTX = 16384, HEAD_DIM = 128, CAUSAL = true, sm_scale = 1.3 }
  "the benchmark's largest launch (`SETUP.md`)"
instance bench_1024 { Z = 4, H = 32, N_CTX = 1024, HEAD_DIM = 64, CAUSAL = false, sm_scale = 1.3 }
  "the benchmark's smallest launch"
instance hd16 { Z = 4, H = 32, N_CTX = 16384, HEAD_DIM = 16, CAUSAL = true, sm_scale = 1.3 }
instance hd32 { Z = 4, H = 32, N_CTX = 16384, HEAD_DIM = 32, CAUSAL = true, sm_scale = 1.3 }
instance hd256 { Z = 4, H = 32, N_CTX = 16384, HEAD_DIM = 256, CAUSAL = true, sm_scale = 1.3 }
```
