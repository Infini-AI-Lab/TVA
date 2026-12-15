# `fused_moe_bf16`: fused mixture-of-experts GEMM, bfloat16, vLLM

Every covered launch ends normally; for every flat index `f < M * top_k` and column `c < N`, element `(f, c)` of `C` is unchanged when no position below the padded total holds `f`, is the `bfloat16` `+0.0` when the block's expert is `-1`, and otherwise (finite row of `A`, finite column of the expert's `B`, `dotMag <= 2^120`) the `bfloat16` rounding of a finite `float32` value within `2^-12 * pathMag + 2^-133` of the exact dot product (times the routing weight with `MUL_ROUTED_WEIGHT`); every other byte is unchanged.

The kernel is `fused_moe_kernel` of `source/fused_moe.py` (lines 109-420); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.FusedMoe.claim` in `Claim.lean`.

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
spec fused_moe_bf16
  "Every covered launch ends normally; for every flat index `f < M * top_k` and column `c < N`, element `(f, c)`
   of `C` is unchanged when no position below the padded total holds `f`, is the `bfloat16` `+0.0` when the
   block's expert is `-1`, and otherwise (finite row of `A`, finite column of the expert's `B`, `dotMag <= 2^120`)
   the `bfloat16` rounding of a finite `float32` value within `2^-12 * pathMag + 2^-133` of the exact dot
   product (times the routing weight with `MUL_ROUTED_WEIGHT`); every other byte is unchanged."
title "fused mixture-of-experts GEMM, bfloat16, vLLM"
namespace Claims.FusedMoe
source "source/fused_moe.py" lines "109-420" kernel "fused_moe_kernel"

param M : nat           "`A.shape[0]`: the tokens, or `M_tok * top_k_ids` for the second GEMM"
param top_k : const     "the kernel's constexpr `top_k`"
param E : nat           "the local experts (`B.shape[0]`)"
param N : int32         "the output features (`B.shape[1]`)"
param K : int32         "the hidden size (`A.shape[1]`, `B.shape[2]`)"
param EM : int32        "the launch's `EM` (`sorted_token_ids.size(0)`, possibly `min`'d)"
param nv : int32        "`num_valid_tokens` (`A.size(0) * top_k`)"
param stride_be : int32 "`B.stride(0)`, in elements"
param stride_bn : int32 "`B.stride(1)`, in elements"
param rw : bool         "`MUL_ROUTED_WEIGHT`"
param naive : bool      "`naive_block_assignment` (`sorted_token_ids is None`)"
param BM : const        "`BLOCK_SIZE_M`"
param BN : const        "`BLOCK_SIZE_N`"
param BK : const        "`BLOCK_SIZE_K`"
param GM : const        "`GROUP_SIZE_M`"
param ctype : dtype {bf16}    "`compute_type`"
param elen : nat        "the number of entries of `expert_ids`"

tensor A : bf16[M, K] in          "`a_ptr`: contiguous, `stride_am = K`, `stride_ak = 1`"
tensor B : bf16[E, N, K] strides [stride_be, stride_bn, 1] in  "`b_ptr`: `stride_bk = 1`"
tensor C : bf16[nv, N] inout
  "`c_ptr`: a contiguous `[M, top_k, N]`, element `(f, c)` at `f * N + c`; only the routed rows are written"
tensor W : f32[nv] in when rw      "`topk_weights_ptr`, indexed flat by the entries of `sorted_token_ids` (read, so passed, only with `MUL_ROUTED_WEIGHT`)"
tensor S : i32[EM] in when not naive  "`sorted_token_ids_ptr` (with `naive` the host passes `None`)"
tensor EID : i32[elen] in          "`expert_ids_ptr`"
tensor NTP : i32[1] in             "`num_tokens_post_padded_ptr`"

launch fused_moe_kernel(A, B, C, none, none, none, if rw then some(W) else none, if not naive then some(S) else none, EID, NTP, N, K, EM, nv,
    K, 1, stride_be, 1, stride_bn, N, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, naive, BM, BN, BK, GM, 1, rw, top_k, ctype)
  grid (cdiv(EM, BM) * cdiv(N, BN))
  blocks [[BM], [BN], [BK], [BM, BK], [BK, BN], [BM, BN]]
  python (A, B, C, None, None, None, W, S, EID, NTP, N, K, EM, nv, K, 1, stride_be, 1,
    stride_bn, N, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, naive, BM, BN, BK, GM, 1, rw, top_k, ctype,
    False, False, False, False, False, False, False)

require cfg : (BM == 16 and BN == 32 and BK == 64 and GM == 1) or
    (BM == 16 and BN == 32 and BK == 128 and GM == 1) or
    (BM == 16 and BN == 32 and BK == 128 and GM == 64) or
    (BM == 16 and BN == 64 and BK == 64 and GM == 1) or
    (BM == 16 and BN == 64 and BK == 64 and GM == 16) or
    (BM == 16 and BN == 64 and BK == 64 and GM == 32) or
    (BM == 16 and BN == 64 and BK == 64 and GM == 64) or
    (BM == 16 and BN == 64 and BK == 128 and GM == 1) or
    (BM == 16 and BN == 64 and BK == 128 and GM == 16) or
    (BM == 16 and BN == 64 and BK == 128 and GM == 32) or
    (BM == 16 and BN == 64 and BK == 128 and GM == 64) or
    (BM == 16 and BN == 64 and BK == 256 and GM == 1) or
    (BM == 16 and BN == 64 and BK == 256 and GM == 16) or
    (BM == 16 and BN == 128 and BK == 64 and GM == 1) or
    (BM == 16 and BN == 128 and BK == 64 and GM == 16) or
    (BM == 16 and BN == 128 and BK == 64 and GM == 32) or
    (BM == 16 and BN == 128 and BK == 64 and GM == 64) or
    (BM == 16 and BN == 128 and BK == 128 and GM == 1) or
    (BM == 16 and BN == 128 and BK == 128 and GM == 16) or
    (BM == 16 and BN == 128 and BK == 128 and GM == 32) or
    (BM == 16 and BN == 128 and BK == 128 and GM == 64) or
    (BM == 16 and BN == 128 and BK == 256 and GM == 1) or
    (BM == 16 and BN == 128 and BK == 256 and GM == 16) or
    (BM == 16 and BN == 128 and BK == 256 and GM == 32) or
    (BM == 16 and BN == 256 and BK == 128 and GM == 1) or
    (BM == 16 and BN == 256 and BK == 128 and GM == 16) or
    (BM == 32 and BN == 64 and BK == 64 and GM == 1) or
    (BM == 32 and BN == 64 and BK == 64 and GM == 32) or
    (BM == 32 and BN == 64 and BK == 128 and GM == 1) or
    (BM == 32 and BN == 128 and BK == 64 and GM == 1) or
    (BM == 32 and BN == 128 and BK == 64 and GM == 16) or
    (BM == 32 and BN == 128 and BK == 64 and GM == 64) or
    (BM == 32 and BN == 128 and BK == 128 and GM == 1) or
    (BM == 32 and BN == 128 and BK == 128 and GM == 16) or
    (BM == 32 and BN == 128 and BK == 128 and GM == 32) or
    (BM == 32 and BN == 128 and BK == 128 and GM == 64) or
    (BM == 32 and BN == 256 and BK == 64 and GM == 1) or
    (BM == 32 and BN == 256 and BK == 64 and GM == 32) or
    (BM == 32 and BN == 256 and BK == 128 and GM == 1) or
    (BM == 32 and BN == 256 and BK == 128 and GM == 16) or
    (BM == 32 and BN == 256 and BK == 128 and GM == 64) or
    (BM == 64 and BN == 64 and BK == 64 and GM == 1) or
    (BM == 64 and BN == 64 and BK == 64 and GM == 64) or
    (BM == 64 and BN == 128 and BK == 64 and GM == 1) or
    (BM == 64 and BN == 128 and BK == 64 and GM == 16) or
    (BM == 64 and BN == 128 and BK == 64 and GM == 32) or
    (BM == 64 and BN == 128 and BK == 64 and GM == 64) or
    (BM == 64 and BN == 128 and BK == 128 and GM == 1) or
    (BM == 128 and BN == 128 and BK == 64 and GM == 1) or
    (BM == 128 and BN == 128 and BK == 64 and GM == 16) or
    (BM == 128 and BN == 128 and BK == 64 and GM == 32) or
    (BM == 128 and BN == 128 and BK == 64 and GM == 64) or
    (BM == 128 and BN == 256 and BK == 64 and GM == 1) or
    (BM == 128 and BN == 256 and BK == 64 and GM == 16) or
    (BM == 128 and BN == 256 and BK == 64 and GM == 32) or
    (BM == 128 and BN == 256 and BK == 64 and GM == 64)
  "the tile is one of the 56 tiles of vLLM's tuned `bfloat16` H200 files, which include `get_default_config`'s"
require topk_pos : 0 < top_k  "the kernel divides by it"
require E_pos : 0 < E
require N_pos : 0 < N
require K_pos : 0 < K
require K_le : K + BK <= 2^31  "`tl.cdiv(K, BLOCK_SIZE_K)` computes `K + BK - 1` in `int32`"
require K_le15 : K <= 2^15  "the largest `K` of real use; the tolerance grows with `K`"
require N_le17 : N <= 2^17  "`N` is a model dimension"
require N_le : N + BN <= 2^31  "`tl.cdiv(N, BLOCK_SIZE_N)` computes `N + BN - 1` in `int32`"
require N_group : cdiv(N, BN) * GM < 2^31  "`num_pid_in_group` does not wrap"
require EM_le : EM + BM <= 2^31  "`tl.cdiv(EM, BLOCK_SIZE_M)` computes `EM + BM - 1` in `int32`"
require nv_def : nv == M * top_k  "`num_valid_tokens`"
require b_off : (E - 1) * stride_be + (N - 1) * stride_bn + (K + BK - 1) < 2^63
  "the `int64` offsets of `B` (also those of the loop's masked last trips) do not wrap"

def ntp() : nat := nat(NTP[0])  "the value the kernel loads from `num_tokens_post_padded` (line 215)"
def entry(pos : nat) : int :=
  if naive then (if pos % BM == 0 then pos // BM else nv) else (if pos < EM then S[pos] else nv)
  "the flat index of position `pos`: `sorted_token_ids[pos]`, or with `naive` the block's index in its first lane and `num_valid_tokens` in the others"

assume ntp_nonneg : 0 <= NTP[0]  "the padded total is nonnegative"
assume ntp_bm : ntp() % BM == 0  "the padded total is a multiple of the block size"
assume ntp_em : ntp() <= EM  "the padded total is at most `EM`"
assume elen_ok : ntp() <= elen * BM  "`expert_ids` holds the entries of every block below the padded total"
assume s1 : forall pos < ntp(): 0 <= entry(pos)  "the entries below the padded total are nonnegative"
assume s2 : forall pos < ntp(), pos2 < ntp(): entry(pos) < nv and entry(pos2) == entry(pos) -> pos2 == pos
  "the valid entries below the padded total are pairwise distinct"
assume erange : forall pid_m < elen: pid_m * BM < ntp() -> (EID[pid_m] == -1 or (0 <= EID[pid_m] and EID[pid_m] < E))
  "the expert of every block below the padded total is `-1` or a local expert"
assume wfin : rw -> forall f < nv: finite(W[f])  "with `MUL_ROUTED_WEIGHT` the routing weights are finite"

def dotMag(f : nat, e : nat, c : nat) : real :=
  sum(k < K: liftmag(bf16, A[f // top_k, k]) * liftmag(bf16, B[e, c, k]))
  "the sum of the products' lifted magnitudes"
def dsum(f : nat, e : nat, c : nat) : real := sum(k < K: A[f // top_k, k] * B[e, c, k])  "the exact dot product"
def prodAt(f : nat, e : nat, c : nat, k : nat) : real := if k < K then A[f // top_k, k] * B[e, c, k] else 0
  "the product of position `k` (`0` past `K`)"
def liftAt(f : nat, e : nat, c : nat, k : nat) : real :=
  if k < K then liftmag(bf16, A[f // top_k, k]) * liftmag(bf16, B[e, c, k]) else 0
  "the lifted product of position `k`"
def chunkSum(f : nat, e : nat, c : nat, g : nat) : real := sum(i < 64: prodAt(f, e, c, 64 * g + i))
  "the exact sum of chunk `g`"
def chunkLift(f : nat, e : nat, c : nat, g : nat) : real := sum(i < 64: liftAt(f, e, c, 64 * g + i))
  "the sum of the lifted products of chunk `g`"
def preSum(f : nat, e : nat, c : nat, g : nat) : real := sum(h < g: chunkSum(f, e, c, h))
  "the exact partial sum of the first `g` chunks"
def pathMag(f : nat, e : nat, c : nat) : real :=
  sum(g < cdiv(K, BK) * (BK // 64): max(max(|preSum(f, e, c, g)|, |preSum(f, e, c, nat(g - g % (BK // 64)))|),
    chunkLift(f, e, c, g)))
  "the magnitude the chunked accumulation carries"
def tol(f : nat, e : nat, c : nat) : real := 2^-12 * pathMag(f, e, c) + 2^-133  "the accumulation's tolerance"

writes C[f, c] for f < nv, c < N if exists pos < ntp(): entry(pos) == f
  "the elements of `C` of the routed flat indices"

ensure out : forall f < nv, c < N, pos < ntp():
    entry(pos) == f ->
      (if EID[pos // BM] == -1 then C[f, c] == lit(bf16, 0)
       else ((forall k < K: finite(A[f // top_k, k])) ->
             (forall k < K: finite(B[nat(EID[pos // BM]), c, k])) ->
             dotMag(f, nat(EID[pos // BM]), c) <= 2^120 ->
             exists u in f32: finite(u) and
               |u - dsum(f, nat(EID[pos // BM]), c)| <= tol(f, nat(EID[pos // BM]), c) and
               (if rw then (C[f, c] == cvt(bf16, fmul(u, W[f])) and
                  ((|dsum(f, nat(EID[pos // BM]), c)| + tol(f, nat(EID[pos // BM]), c)) * |W[f]| <= 2^126 ->
                     finite(fmul(u, W[f])) and finite(C[f, c])))
                else (C[f, c] == cvt(bf16, u) and
                  (|dsum(f, nat(EID[pos // BM]), c)| + tol(f, nat(EID[pos // BM]), c) <= maxval(bf16) ->
                     finite(C[f, c]))))))
  "unrouted rows are unchanged (the frame); an expert `-1` writes `+0`; otherwise the rounding of the accumulator"

gen NTP := "np.array([nv * BM if naive else (EM // BM) * BM])"
  "the naive assignment's `M * top_k * BLOCK_SIZE_M`, else every block of `EM`"
gen EID := "rng.integers(-1, E, shape)"  "`topk_ids.view(-1)`: the expert of each flat index (`-1`: not local)"
gen S := "(lambda q: np.where(q < nv, q, nv))(rng.permutation(EM))"
  "the sorted flat indices, each valid one once, the rest padding (unused with the naive assignment)"
gen W := "rng.random(shape)"  "routing weights"

instance small_naive { M = 2, top_k = 2, E = 8, N = 64, K = 128, EM = 64, nv = 4, stride_be = 8192, stride_bn = 128,
   rw = false, naive = true, ctype = bf16, BM = 16, BN = 64, BK = 128, GM = 1, elen = 4 }
instance small_naive_rw { M = 2, top_k = 2, E = 8, N = 64, K = 128, EM = 64, nv = 4, stride_be = 8192, stride_bn = 128,
   rw = true, naive = true, ctype = bf16, BM = 16, BN = 64, BK = 128, GM = 1, elen = 4 }
  "the naive assignment with the routing weight"
instance small_sorted { M = 2, top_k = 2, E = 8, N = 64, K = 128, EM = 64, nv = 4, stride_be = 8192, stride_bn = 128,
   rw = false, naive = false, ctype = bf16, BM = 16, BN = 64, BK = 128, GM = 1, elen = 4 }
  "a sorted assignment (`sorted_token_ids` passed)"
instance small_sorted_rw { M = 2, top_k = 2, E = 8, N = 64, K = 128, EM = 64, nv = 4, stride_be = 8192, stride_bn = 128,
   rw = true, naive = false, ctype = bf16, BM = 16, BN = 64, BK = 128, GM = 1, elen = 4 }
  "a sorted assignment with the routing weight"

witness small_naive
```
