# `attn_fwd_f16`: Fused attention, tutorial 06 (`_attn_fwd`, float16, host tensor descriptors)

Every covered launch ends normally; every element of `o` holds a `float16` value and every element of `M` a `float32` value; for a head whose values are covered (`HeadOk`: finite inputs, `|v| <= 2^15`, scaled score magnitudes at most `2^10`), each `o` is finite and, for every bound `X` of the row's scaled score magnitudes, within `epsO(X) * attnMag + 2^-24` of the exact attention `attnRef`, and each `M` is finite and within `epsM(X)` of the exact base-2 log-sum-exp `lseRef`; every other byte is unchanged.

The kernel is `_attn_fwd` of `source/06-fused-attention.py` (lines 47-245); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.AttnFwd.claim` in `Claim.lean`.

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
spec attn_fwd_f16
  "Every covered launch ends normally; every element of `o` holds a `float16` value and every element of `M` a
   `float32` value; for a head whose values are covered (`HeadOk`: finite inputs, `|v| <= 2^15`, scaled score
   magnitudes at most `2^10`), each `o` is finite and, for every bound `X` of the row's scaled score magnitudes,
   within `epsO(X) * attnMag + 2^-24` of the exact attention `attnRef`, and each `M` is finite and within
   `epsM(X)` of the exact base-2 log-sum-exp `lseRef`; every other byte is unchanged."
title "Fused attention, tutorial 06 (`_attn_fwd`, float16, host tensor descriptors)"
namespace Claims.AttnFwd
source "source/06-fused-attention.py" lines "47-245" kernel "_attn_fwd"

param Z : int32          "`q.shape[0]`, the batch"
param H : int32          "`q.shape[1]`, the heads"
param N_CTX : int32      "`q.shape[2]`, the sequence length (the host passes it as the keyword `N_CTX`)"
param HEAD_DIM : const   "`k.shape[-1]` (which line 511 asserts equal to `q`'s and `v`'s)"
param STAGE : const      "`3` when causal, `1` otherwise (line 514)"
param sm_scale : double  "`sm_scale`, the Python `float`"

tensor q : f16[Z * H * N_CTX, HEAD_DIM] in
  "`q`, contiguous `[Z, H, N_CTX, HEAD_DIM]` viewed as the `[Z*H*N_CTX, HEAD_DIM]` rows the descriptors address: `q[bh * N_CTX + n, e]` is element `(bh * N_CTX + n) * HEAD_DIM + e`"
tensor k : f16[Z * H * N_CTX, HEAD_DIM] in  "`k`, as `q`"
tensor v : f16[Z * H * N_CTX, HEAD_DIM] in  "`v`, as `q`"
tensor o : f16[Z * H * N_CTX, HEAD_DIM] out  "`o = torch.empty_like(q)` (line 513), as `q`"
tensor M : f32[Z * H * N_CTX] out
  "the base-2 log-sum-exp, `float32` `[Z, H, N_CTX]` (line 521): element `(z, h, n)` is element `(z * H + h) * N_CTX + n`"

launch attn_fwd(sm_scale, M, Z, H, tdesc(q, block=[128, HEAD_DIM]), tdesc(k, block=[64, HEAD_DIM]),
    tdesc(v, block=[64, HEAD_DIM]), tdesc(o, block=[128, HEAD_DIM]), N_CTX, HEAD_DIM, 128, 64, False, STAGE, False, True)
  grid (cdiv(N_CTX, 128), Z * H, 1)
  blocks [[128], [64], [128, 1], [1, 64], [128, 64], [HEAD_DIM, 64], [64, HEAD_DIM], [128, HEAD_DIM]]
  num_warps = 4  num_stages = 2

translate style if_value = "do"

require head_dim : HEAD_DIM == 64 or HEAD_DIM == 128 or HEAD_DIM == 256
  "`HEAD_DIM` is `64`, `128` or `256`; the wrapper also allows `16` and `32` (line 512), which line 188's `tl.static_assert(BLOCK_N <= HEAD_DIM)` rejects"
require stage : STAGE == 1 or STAGE == 3  "`causal` is `STAGE = 3`, else `STAGE = 1` (line 514)"
require n_mul : 0 < N_CTX and N_CTX % 128 == 0
  "`N_CTX` is a positive multiple of `BLOCK_M = 128`: otherwise the last query tile of a head runs into the next head's rows"
require n_le : N_CTX <= 2^16  "which keeps the tolerance meaningful (the host's largest is `2^14`)"
require zh_pos : 0 < Z and 0 < H  "at least one batch and head"
require z_batch : Z <= 8192  "`Z` is a batch size"
require zh_lt : Z * H < 2^16  "the grid's `y` is `Z * H` (line 549), below CUDA's limit"
require rows_lt : Z * H * N_CTX < 2^31
  "`y_dim` (line 194) and every row offset are `int32` values that do not wrap, and the descriptors' shape entries are below `2^31`"
require scale : 2^-64 <= sm_scale and sm_scale <= 2^64  "`sm_scale` is a finite double in `[2^-64, 2^64]` (the host passes `0.5` and `1.3`)"
require align : base(q) % 16 == 0 and base(k) % 16 == 0 and base(v) % 16 == 0 and base(o) % 16 == 0
  "the four tensors' storage is 16-byte aligned (TMA's requirement; PyTorch's allocations are)"

let sigma : real := sm_scale  "`sm_scale` as a number"

def score(bh : nat, n : nat, j : nat) : real := sum(e < HEAD_DIM: q[bh * N_CTX + n, e] * k[bh * N_CTX + j, e])
  "the exact score `q[bh, n] . k[bh, j]` of the input values"
def scoreMag(bh : nat, n : nat, j : nat) : real :=
  sum(e < HEAD_DIM: liftmag(f16, q[bh * N_CTX + n, e]) * liftmag(f16, k[bh * N_CTX + j, e]))
  "the score's magnitude, `sum_e liftMag q * liftMag k`: what the error of the score's `tl.dot` is relative to (for zero and normal values `sum_e |q * k|`)"

def HeadOk(bh : nat) : prop :=
  (forall n < N_CTX, e < HEAD_DIM:
    finite(q[bh * N_CTX + n, e]) and finite(k[bh * N_CTX + n, e]) and finite(v[bh * N_CTX + n, e])) and
  (forall n < N_CTX, e < HEAD_DIM: |v[bh * N_CTX + n, e]| <= 2^15) and
  (forall n < N_CTX, j < N_CTX: sigma * scoreMag(bh, n, j) <= 2^10)
  "the values of head `bh` are covered: every element of `q`, `k`, `v` in the head is finite, every `|v| <= 2^15`, and every scaled score magnitude `sm_scale * scoreMag <= 2^10` (on the host's inputs this holds except with probability below `4 * 10^-6`)"

def weight(bh : nat, n : nat, j : nat) : real := exp(sigma * score(bh, n, j))
  "the exact softmax weight of key `j` for query `n`, unnormalised: `exp(sm_scale * score)`"
def attnRef(bh : nat, n : nat, e : nat) : real :=
  (sum(j < N_CTX where (STAGE == 1 or j <= n): weight(bh, n, j) * v[bh * N_CTX + j, e])) /
    sum(j < N_CTX where (STAGE == 1 or j <= n): weight(bh, n, j))
  "the exact attention output `sum_j w_j * v[bh, j, e] / sum_j w_j` over the keys query `n` attends (`j <= n` when causal)"
def attnAbs(bh : nat, n : nat, e : nat) : real :=
  (sum(j < N_CTX where (STAGE == 1 or j <= n): weight(bh, n, j) * |v[bh * N_CTX + j, e]|)) /
    sum(j < N_CTX where (STAGE == 1 or j <= n): weight(bh, n, j))
  "the same weighted mean of `|v|`: the scale of the output's tolerance"
def vAbsSum(bh : nat, n : nat, e : nat) : real :=
  sum(j < N_CTX where (STAGE == 1 or j <= n): |v[bh * N_CTX + j, e]|)  "`sum_j |v[bh, j, e]|` over the attended keys"
def nkeys(n : nat) : real := real(sum(j < N_CTX where (STAGE == 1 or j <= n): 1))  "the number of keys query `n` attends"
def attnMag(bh : nat, n : nat, e : nat) : real := max(attnAbs(bh, n, e), vAbsSum(bh, n, e) / nkeys(n))
  "the larger of the weighted mean of `|v|` and the plain mean over the row's keys"
def lseRef(bh : nat, n : nat) : real := log2(sum(j < N_CTX where (STAGE == 1 or j <= n): weight(bh, n, j)))
  "the exact log-sum-exp in base 2: `log2 sum_j exp(sm_scale * score)`"

def epsO(X : real) : real := (HEAD_DIM * X + N_CTX + 2^10) / 2^20
  "the output's relative tolerance, `2^-20 * (D * X + N + 2^10)`, for a bound `X` on the row's scaled score magnitudes"
def epsM(X : real) : real := (HEAD_DIM * X + 2^10) / 2^20  "`M`'s absolute tolerance (base-2 log space), `2^-20 * (D * X + 2^10)`"

ensure o_ok : forall bh < Z * H, n < N_CTX, e < HEAD_DIM:
    HeadOk(bh) ->
      finite(o[bh * N_CTX + n, e]) and
      forall X in real: X <= 2^10 -> (forall j < N_CTX: (STAGE == 1 or j <= n) -> sigma * scoreMag(bh, n, j) <= X) ->
        |o[bh * N_CTX + n, e] - attnRef(bh, n, e)| <= epsO(X) * attnMag(bh, n, e) + 2^-24
  "for a covered head, each output is finite and within `epsO(X) * attnMag + 2^-24` of the exact attention, for every bound `X <= 2^10` on the row's scaled score magnitudes"
ensure M_ok : forall bh < Z * H, n < N_CTX:
    HeadOk(bh) ->
      finite(M[bh * N_CTX + n]) and
      forall X in real: X <= 2^10 -> (forall j < N_CTX: (STAGE == 1 or j <= n) -> sigma * scoreMag(bh, n, j) <= X) ->
        |M[bh * N_CTX + n] - lseRef(bh, n)| <= epsM(X)
  "for a covered head, each `M` is finite and within `epsM(X)` of the exact base-2 log-sum-exp"

instance setup_test_small { Z = 1, H = 2, N_CTX = 128, HEAD_DIM = 64, STAGE = 3, sm_scale = 0.5 }
  "the test's smallest launch (causal, `sm_scale = 0.5`)"
instance setup_test_mid_causal { Z = 1, H = 2, N_CTX = 1024, HEAD_DIM = 128, STAGE = 3, sm_scale = 0.5 }
  "a launch of the test (`N_CTX = 1024`, `HEAD_DIM = 128`, causal)"
instance setup_test_mid { Z = 1, H = 2, N_CTX = 1024, HEAD_DIM = 128, STAGE = 1, sm_scale = 0.5 }
  "a launch of the test (`N_CTX = 1024`, `HEAD_DIM = 128`, not causal)"
instance setup_bench_like_causal { Z = 1, H = 2, N_CTX = 1024, HEAD_DIM = 128, STAGE = 3, sm_scale = 1.3 }
  "the benchmark's `sm_scale = 1.3` at a size the test evaluator can check (the benchmark's launches have `Z = 4`, `H = 32`, `N_CTX` up to `2^14`)"
instance setup_bench_like { Z = 1, H = 2, N_CTX = 1024, HEAD_DIM = 128, STAGE = 1, sm_scale = 1.3 }
  "the same, not causal"
instance setup_test_large { Z = 4, H = 48, N_CTX = 4096, HEAD_DIM = 128, STAGE = 1, sm_scale = 0.5 } notest
  "the test's largest launch (`Z = 4`, `H = 48`, `N_CTX = 4096`, not causal, `sm_scale = 0.5`): too big for the numpy evaluator"
instance setup_bench_causal { Z = 4, H = 32, N_CTX = 16384, HEAD_DIM = 128, STAGE = 3, sm_scale = 1.3 } notest
  "the benchmark's launch at `N_CTX = 2^14` (causal, `sm_scale = 1.3`)"
instance setup_bench_noncausal { Z = 4, H = 32, N_CTX = 16384, HEAD_DIM = 128, STAGE = 1, sm_scale = 1.3 } notest
  "the same, not causal"
```
