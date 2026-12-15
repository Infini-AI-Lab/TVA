# `lora_shrink_bf16`: multi-LoRA shrink, vLLM

Multi-LoRA shrink, vLLM: a program takes one adapter group (axis 2), one slice (axis 1), one `32 x 16` tile of the group's rows and of the rank and one of the `SPLIT_K` parts of `K` (axis 0); it gathers the tile's token indices, multiplies those rows of `inputs` by the adapter's LoRA A rows over its part of `K` in `bfloat16` with a `float32` accumulator, scales by `scaling` and adds the `float32` tile into the zeroed output with a relaxed `tl.atomic_add`. With one slice the kernel reads the weight tensor itself; with several it reads each slice's weights through a `uint64` table of their addresses.

The kernel is `_lora_shrink_kernel` of `source/lora_shrink.py` (lines 83-423); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.LoraShrink.claim` in `Claim.lean`.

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
spec lora_shrink_bf16
  "Multi-LoRA shrink, vLLM: a program takes one adapter group (axis 2), one slice (axis 1), one `32 x 16` tile of the group's rows and
   of the rank and one of the `SPLIT_K` parts of `K` (axis 0); it gathers the tile's token indices, multiplies those rows of `inputs`
   by the adapter's LoRA A rows over its part of `K` in `bfloat16` with a `float32` accumulator, scales by `scaling` and adds the
   `float32` tile into the zeroed output with a relaxed `tl.atomic_add`. With one slice the kernel reads the weight tensor itself;
   with several it reads each slice's weights through a `uint64` table of their addresses."
title "multi-LoRA shrink, vLLM"
namespace Claims.LoraShrink
source "source/lora_shrink.py" lines "83-423" kernel "_lora_shrink_kernel"

param M : int32            "the number of tokens (`inputs.size(0)`, the kernel's `M`)"
param K : int32            "the hidden size"
param R : int32            "the rank (the kernel's `N`)"
param maxL : nat           "`max_loras`: the adapter rows of each weight tensor"
param S : nat              "the number of slices, `len(lora_a_weights)` (`SLICE_NUM`)"
param n : nat              "the number of distinct adapter values of the mapping, `-1` included when present"
param G : nat              "`num_active_loras`, the grid's axis 2"
param BLOCK_M : const      "the host's tile of tokens (`32`)"
param BLOCK_N : const      "the host's tile of the rank (`16`)"
param GROUP_SIZE_M : const "`8`"
param BLOCK_K : const      "the host's default shrink config: `256` below 128 tokens, `32` from 128"
param SPLIT_K : const      "`64` below 128 tokens, `8` from 128"
param EVEN_K : bool        "`K % (BLOCK_K * SPLIT_K) == 0`"
param scaling : double     "the host's Python float"
host adapter : nat -> int       "the host's `token_lora_mapping`: the adapter of each token, `-1` for none"
host groupId : nat -> int       "the distinct adapter values in increasing order (`-1` first when present)"
host groupCnt : nat -> nat      "the number of tokens of group `g`"
host groupStart : nat -> nat    "the cumulative sums of `groupCnt` from `0`"
host tIdx : nat -> nat          "`token_indices_sorted_by_lora_ids`, as values"

tensor inp : bf16[M, K] in                    "`inputs`: `[M, K]` contiguous"
tensor lora1 : bf16[maxL, R, K] in when S == 1   "with one slice, `lora_a_weights[0]` itself: `[maxL, R, K]` contiguous"
tensor tab : u64[S] in when 2 <= S            "with several slices, the slices' weight addresses (`_get_lora_a_ptr`)"
family lora : bf16[maxL, R, K] for s < S via tab when 2 <= S   "with several slices, `lora_a_weights[s]`: `[maxL, R, K]` contiguous"
tensor out : f32[S, M, R] inout               "the output, contiguous, from `torch.zeros`"
tensor tIdxBuf : i32[M] in                    "`token_indices_sorted_by_lora_ids`"
tensor cntBuf : i32[G] in                     "`num_tokens_per_lora`: an entry per group of the grid"
tensor startBuf : i32[G] in                   "`lora_token_start_loc`: an entry per group of the grid"
tensor idBuf : i32[G] in                      "`lora_ids`: an entry per group of the grid"

launch lora_shrink_kernel(inp, if S == 1 then lora1 else tab, out, M, R, K, tIdxBuf, cntBuf, startBuf, idBuf, scaling,
                          int32(K), int32(1), int32(R * K), int32(K), int32(1), int32(M * R), int32(R), int32(1),
                          BLOCK_M, BLOCK_N, BLOCK_K, EVEN_K, SPLIT_K, GROUP_SIZE_M, if S == 1 then 1 else S, False, False, False, 0, 0, 0)
  grid (SPLIT_K * cdiv(M, BLOCK_M) * cdiv(R, BLOCK_N), S, G)
  blocks [[BLOCK_M], [BLOCK_N], [BLOCK_K], [BLOCK_M, BLOCK_N], [BLOCK_M, BLOCK_K], [BLOCK_K, BLOCK_N], [BLOCK_M, BLOCK_K], [BLOCK_K, BLOCK_N]]
  num_warps = 4 num_stages = 2 num_ctas = 1

translate facts SLICE_NUM >= 2
translate ttir BLOCK_M = 32, BLOCK_N = 16, BLOCK_K = 32, SPLIT_K = 8, GROUP_SIZE_M = 8, SLICE_NUM = 2

require tile : BLOCK_M == 32 and BLOCK_N == 16 and GROUP_SIZE_M == 8   "the host's tile"
require cfg : (M < 128 -> BLOCK_K == 256 and SPLIT_K == 64) and (128 <= M -> BLOCK_K == 32 and SPLIT_K == 8)  "vLLM's default configuration"
require even : EVEN_K <-> K % (BLOCK_K * SPLIT_K) == 0     "the host's `EVEN_K`"
require R_blk : R % 16 == 0   "a limit of the kernel: `BLOCK_N = 16` divides the rank (line 237's `tl.max_contiguous(tl.multiple_of(offset_n % N, 16), 16)`)"
require R_pos : 0 < R
require K_pos : 0 < K
require K_top : K <= 2^17
require M_le : M <= 2^22
require RK_lt : R * K < 2^31
require out_wrap : (M - 1) * R < 2^31                       "a limit of the kernel: line 290's `int32` product"
require lora_wrap : forall t < M: 0 <= adapter(t) -> adapter(t) * (R * K) < 2^31   "a limit of the kernel: line 249's `int32` product"
require S_pos : 0 < S
require slice_wrap : 1 < S -> (S - 1) * (M * R) < 2^31     "a limit of the kernel: line 286's `int32` product"
require n_le_G : n <= G
require G_le : G <= maxL + 1
require sc_fin : finite(scaling) and -2^128 < f32(scaling) and f32(scaling) < 2^128  "`scaling` is finite, and so is its `float32` rounding"
require ad_range : forall t < M: -1 <= adapter(t) and adapter(t) < maxL
require grp_nonempty : forall g < n: exists t < M: adapter(t) == groupId(g)
require grp_inj : forall g < n, h < n: groupId(g) == groupId(h) -> g == h
require grp_incr : forall g < n, h < n: h < g -> groupId(h) < groupId(g)
require grp_cover : forall t < M: exists g < n: adapter(t) == groupId(g)
require cnt_def : forall g < n: groupCnt(g) == sum(t < M where adapter(t) == groupId(g): 1)
require start_zero : groupStart(0) == 0
require start_succ : forall g < n: groupStart(g + 1) == groupStart(g) + groupCnt(g)
require tid_range : forall g < n: forall p in groupStart(g)..groupStart(g) + groupCnt(g): p < M and tIdx(p) < M and adapter(tIdx(p)) == groupId(g)
require tid_inj : forall p < M, q < M: tIdx(p) == tIdx(q) -> p == q
require tid_cover : forall t < M, g < n: adapter(t) == groupId(g) -> exists p < groupStart(g) + groupCnt(g): groupStart(g) <= p and tIdx(p) == t

def idAt(g : nat) : int := if g < n then groupId(g) else -1                 "group `g`'s id (line 366's `lora_id`): `-1` past the distinct ids"
def cntAt(g : nat) : nat := if g < n then groupCnt(g) else 0               "group `g`'s token count: `0` past the distinct ids"
def startAt(g : nat) : nat := if g <= n then groupStart(g) else 0          "entry `g` of `lora_token_start_loc`: the cumulative sum for `g <= n`, else `0`"

def wv(s : nat, t : nat, j : nat, k : nat) : real :=
    if S == 1 then lora1[nat(adapter(t)), j, k] else lora[s][nat(adapter(t)), j, k]
  "element `k` of row `j` of the weights of token `t`'s adapter in slice `s`: `lora1` with one slice, member `s` of `lora` with several"
def wfin(s : nat, t : nat, j : nat, k : nat) : prop :=
    if S == 1 then finite(lora1[nat(adapter(t)), j, k]) else finite(lora[s][nat(adapter(t)), j, k])
  "that weight is finite"
def wlift(s : nat, t : nat, j : nat, k : nat) : real :=
    if S == 1 then liftmag(bf16, lora1[nat(adapter(t)), j, k]) else liftmag(bf16, lora[s][nat(adapter(t)), j, k])
  "its lifted magnitude"

let blocks := cdiv(K, BLOCK_K)        "the `tl.dot` steps of a tile together: one per block of `BLOCK_K` consecutive `k` below `K`"
def stepsOf(p : nat) : nat := nat(blocks + SPLIT_K - 1 - p) // SPLIT_K  "the `tl.dot` steps of the program of part `p`: the blocks `b` with `b % SPLIT_K = p`"
let cw := min(64, BLOCK_K)            "the width of a chunk of `Device.DotBF16Chunk` in one `tl.dot` of `K`-extent `BLOCK_K`: `64` consecutive `k`, or all `BLOCK_K` when `BLOCK_K < 64`"
let cpb := BLOCK_K // cw              "the chunks per `tl.dot`: `4` at `256`, `1` at `32`"
let rho := device.stepRel(BLOCK_K)    "`DotLoop.stepRel relDot16 BLOCK_K`"
let alpha := device.stepAbs(BLOCK_K)  "`DotLoop.stepAbs absDot16 BLOCK_K`"
def nChunks(p : nat) : nat := cpb * stepsOf(p)   "the chunks of the program of part `p`, in the order it adds them"
def inChunk(p : nat, q : nat, k : nat) : prop := k // BLOCK_K == p + SPLIT_K * (q // cpb) and (k % BLOCK_K) // cw == q % cpb
  "`k` is in chunk `q` of part `p`: chunk `q % cpb` of its step `q // cpb`, whose block is `p + SPLIT_K * (q // cpb)`"

def cSum(s : nat, t : nat, j : nat, p : nat, q : nat) : real := sum(k < K where inChunk(p, q, k): inp[t, k] * wv(s, t, j, k))
  "the exact sum of chunk `q` of part `p`"
def cLift(s : nat, t : nat, j : nat, p : nat, q : nat) : real :=
    max(k < K where inChunk(p, q, k): liftmag(bf16, inp[t, k]) * wlift(s, t, j, k))
  "the largest lifted product of chunk `q` of part `p` (`0` for an empty chunk)"
def partSum(s : nat, t : nat, j : nat, p : nat) : real := sum(q < nChunks(p): cSum(s, t, j, p, q))
  "the exact part of the dot product the program of part `p` accumulates"
def partLift(s : nat, t : nat, j : nat, p : nat) : real :=
    sum(q < nChunks(p): sum(k < K where inChunk(p, q, k): liftmag(bf16, inp[t, k]) * wlift(s, t, j, k)))
  "the lifted magnitude of part `p`: `Sum liftMag a * liftMag b` over its `k`"
def pSum(s : nat, t : nat, j : nat, p : nat, g : nat) : real := sum(q < g: cSum(s, t, j, p, q))
  "the exact partial sum of the first `g` chunks of part `p`"

def cStep(er : real, Pg : real, mg : real, Pg2 : real) : real :=
    (1 + device.rhoChunk16 + device.sigmaChunk16) * er + device.rhoChunk16 * max(|Pg|, mg) + device.sigmaChunk16 * |Pg2| + device.alphaChunk16
  "one chunk step of `Device.DotBF16Chunk`, from a partial value within `er` of the exact partial sum `Pg`, `mg` the chunk's largest lifted product, to the next exact partial sum `Pg2`"
def cChain(m : nat, s : nat, t : nat, j : nat, p : nat, g0 : nat, off : real, er : real) : real :=
    if m == 0 then er
    else cStep(cChain(m - 1, s, t, j, p, g0, off, er), pSum(s, t, j, p, nat(g0 + m - 1)) - off, cLift(s, t, j, p, nat(g0 + m - 1)),
               pSum(s, t, j, p, g0 + m) - off)
  "`m` chunk steps of part `p` from its chunk `g0`, starting within `er`, against its exact partial sums less `off`"
def tripL(s : nat, t : nat, j : nat, p : nat, tt : nat) : real := cChain(cpb, s, t, j, p, tt * cpb, pSum(s, t, j, p, tt * cpb), 0)
  "the error of one `tl.dot`'s own chunk chain from `0`, against its own exact partial sums"
def tripErr(s : nat, t : nat, j : nat, p : nat, tt : nat, er : real) : real :=
    max(cChain(cpb, s, t, j, p, tt * cpb, 0, er),
        er + tripL(s, t, j, p, tt) + 3 * device.u(f32) * (|pSum(s, t, j, p, tt * cpb + cpb) - pSum(s, t, j, p, tt * cpb)| + tripL(s, t, j, p, tt) + |pSum(s, t, j, p, tt * cpb)| + er) + 4 * device.eta(f32))
  "the error after step `tt + 1` of part `p`'s loop, from the error `er` after step `tt`: `tl.dot(a, b, acc)` continues the accumulator's chunk chain; `tl.dot(a, b)` then the `float32` addition adds the addition's error; the larger covers both"
def accErr(m : nat, s : nat, t : nat, j : nat, p : nat) : real := if m == 0 then 0 else tripErr(s, t, j, p, nat(m - 1), accErr(m - 1, s, t, j, p))
  "the error after `m` steps of part `p`, from the exact `+0.0` of `tl.zeros`"
def errChunk(s : nat, t : nat, j : nat, p : nat) : real := accErr(stepsOf(p), s, t, j, p)
  "the chunk-by-chunk bound on the accumulator of part `p` against `partSum` (`Device.DotBF16Chunk`)"
def errStep(s : nat, t : nat, j : nat, p : nat) : real :=
    ((1 + rho)^stepsOf(p) - 1) * partLift(s, t, j, p) + stepsOf(p) * (1 + rho)^stepsOf(p) * alpha
  "the step-by-step bound on the same accumulator: `DotLoop.bound rho alpha (stepsOf p) (partLift p)`"
def errPart(s : nat, t : nat, j : nat, p : nat) : real := min(errChunk(s, t, j, p), errStep(s, t, j, p))
  "the bound on the accumulator of part `p`: the smaller of the two (both hold)"
def dotSum(s : nat, t : nat, j : nat) : real := sum(k < K: inp[t, k] * wv(s, t, j, k))
  "the exact dot product of row `t` of `inputs` and row `j` of the adapter's weights of slice `s`"
def dotMag(s : nat, t : nat, j : nat) : real := sum(k < K: liftmag(bf16, inp[t, k]) * wlift(s, t, j, k))
  "`Sum liftMag a * liftMag b`: the room the `tl.dot`s need is stated on it"
def partMag(s : nat, t : nat, j : nat) : real := sum(p < SPLIT_K: |partSum(s, t, j, p)| + errPart(s, t, j, p))
  "a bound on the accumulators' magnitudes together"
def mulTol(s : nat, t : nat, j : nat) : real := device.u(f32) * |f32(scaling)| * partMag(s, t, j) + SPLIT_K * device.eta(f32)
  "the roundings of the `SPLIT_K` products by the kernel's `float32` `scaling`, one `float32` rounding each"
def vMag(s : nat, t : nat, j : nat) : real := |f32(scaling)| * partMag(s, t, j) + mulTol(s, t, j)
  "a bound on the sum of the magnitudes of the `SPLIT_K` scaled parts the atomic additions add"
def atomTol(s : nat, t : nat, j : nat) : real :=
    ((1 + 2^-23)^SPLIT_K - 1) * vMag(s, t, j) + SPLIT_K * (1 + 2^-23)^SPLIT_K * 2^-124
  "the `SPLIT_K` `float32` atomic additions, in any order: `DotLoop.bound 2^-23 2^-124 SPLIT_K vMag`"
let partLen := BLOCK_K * stepsOf(0)
  "the `k` one program accumulates, in whole blocks: `BLOCK_K` times the steps of part `0`, the most of any part"
def tol(s : nat, t : nat, j : nat) : real :=
    partLen * 2^-21 * (|scaling| * dotMag(s, t, j)) + 2^-100 * (1 + |scaling| + dotMag(s, t, j))
  "the tolerance against the host's `scaling * S`: `2^-21` per `k` of a program's accumulation of the scaled lifted magnitude, and a floor"

assume cnt_buf : forall g < G: cntBuf[g] == cntAt(g) and idBuf[g] == idAt(g)
  "`num_tokens_per_lora` and `lora_ids` hold the counts and ids as `lora_kernel_meta` writes them"
assume start_buf : forall g < G: startBuf[g] == startAt(g)   "`lora_token_start_loc`: the cumulative sums then `0`"
assume tid_buf : forall p < M: tIdxBuf[p] == tIdx(p)                 "`token_indices_sorted_by_lora_ids`"
assume out_zero : forall s < S, t < M, j < R: identical(init(out[s, t, j]), lit(f32, 0))  "the output is `torch.zeros`"

ensure outs : forall s < S, t < M, j < R:
    (adapter(t) < 0 -> identical(out[s, t, j], lit(f32, 0)))
    and (0 <= adapter(t) ->
         (forall k < K: finite(inp[t, k]) and wfin(s, t, j, k)) ->
         dotMag(s, t, j) <= 2^120 ->
         vMag(s, t, j) + atomTol(s, t, j) <= maxval(f32) ->
         finite(out[s, t, j]) and |out[s, t, j] - scaling * dotSum(s, t, j)| <= tol(s, t, j))
  "a token with no adapter keeps `+0.0`; for a token on adapter `l >= 0`, when its row and the weights' row are finite, `dotMag <= 2^120`
   and there is room in `float32`, the element is finite and within `tol` of `scaling * S`, whatever order the atomic additions ran in"

gen tIdxBuf := "np.array(tIdx[:M])"
gen cntBuf := "np.array([groupCnt[g] if g < n else 0 for g in range(G)])"
gen startBuf := "np.array([groupStart[g] if g <= n else 0 for g in range(G)])"
gen idBuf := "np.array([groupId[g] if g < n else -1 for g in range(G)])"
gen out := "np.zeros(shape)"


instance setup_c1 { M = 1, BLOCK_M = 32, BLOCK_N = 16, GROUP_SIZE_M = 8, K = 4096, R = 16, maxL = 4, S = 1, n = 1, G = 5, BLOCK_K = 256, SPLIT_K = 64, EVEN_K = false, scaling = 0.5,
             adapter = (i => 0), groupId = [0], groupCnt = [1], groupStart = [0, 1], tIdx = identity }
instance setup_c4 { M = 128, BLOCK_M = 32, BLOCK_N = 16, GROUP_SIZE_M = 8, K = 4096, R = 64, maxL = 32, S = 1, n = 2, G = 33, BLOCK_K = 32, SPLIT_K = 8, EVEN_K = true, scaling = 0.5,
             adapter = (i => 31 - 32 * min(max(13 - i, 0), 1)), groupId = [-1, 31], groupCnt = [13, 115], groupStart = [0, 13, 128], tIdx = identity } notest
instance setup_c5 { M = 512, BLOCK_M = 32, BLOCK_N = 16, GROUP_SIZE_M = 8, K = 2049, R = 256, maxL = 8, S = 2, n = 2, G = 9, BLOCK_K = 32, SPLIT_K = 8, EVEN_K = false, scaling = 0.5,
             adapter = (i => 7 - 8 * min(max(102 - i, 0), 1)), groupId = [-1, 7], groupCnt = [102, 410], groupStart = [0, 102, 512], tIdx = identity } notest
instance setup_c6 { M = 300, BLOCK_M = 32, BLOCK_N = 16, GROUP_SIZE_M = 8, K = 14336, R = 32, maxL = 4, S = 3, n = 1, G = 1, BLOCK_K = 32, SPLIT_K = 8, EVEN_K = true, scaling = 0.5,
             adapter = (i => 3), groupId = [3], groupCnt = [300], groupStart = [0, 300], tIdx = identity } notest
instance setup_c7 { M = 2048, BLOCK_M = 32, BLOCK_N = 16, GROUP_SIZE_M = 8, K = 8192, R = 16, maxL = 128, S = 1, n = 2, G = 129, BLOCK_K = 32, SPLIT_K = 8, EVEN_K = true, scaling = 0.5,
             adapter = (i => 127 - 128 * min(max(205 - i, 0), 1)), groupId = [-1, 127], groupCnt = [205, 1843], groupStart = [0, 205, 2048], tIdx = identity } notest
instance setup_c8 { M = 4096, BLOCK_M = 32, BLOCK_N = 16, GROUP_SIZE_M = 8, K = 5120, R = 128, maxL = 8, S = 1, n = 1, G = 9, BLOCK_K = 32, SPLIT_K = 8, EVEN_K = true, scaling = 0.5,
             adapter = (i => 0), groupId = [0], groupCnt = [4096], groupStart = [0, 4096], tIdx = identity } notest
instance setup_decode_qkv { M = 8, BLOCK_M = 32, BLOCK_N = 16, GROUP_SIZE_M = 8, K = 4096, R = 16, maxL = 4, S = 3, n = 1, G = 5, BLOCK_K = 256, SPLIT_K = 64, EVEN_K = false, scaling = 1.0,
             adapter = (i => 1), groupId = [1], groupCnt = [8], groupStart = [0, 8], tIdx = identity }
instance setup_prefill_gate_up { M = 2048, BLOCK_M = 32, BLOCK_N = 16, GROUP_SIZE_M = 8, K = 4096, R = 64, maxL = 8, S = 2, n = 2, G = 9, BLOCK_K = 32, SPLIT_K = 8, EVEN_K = true, scaling = 1.0,
             adapter = (i => 5 - 6 * min(max(100 - i, 0), 1)), groupId = [-1, 5], groupCnt = [100, 1948], groupStart = [0, 100, 2048], tIdx = identity } notest
instance setup_layer { M = 4096, BLOCK_M = 32, BLOCK_N = 16, GROUP_SIZE_M = 8, K = 14336, R = 256, maxL = 32, S = 1, n = 2, G = 33, BLOCK_K = 32, SPLIT_K = 8, EVEN_K = true, scaling = 1.0,
             adapter = (i => 31 - 32 * min(max(100 - i, 0), 1)), groupId = [-1, 31], groupCnt = [100, 3996], groupStart = [0, 100, 4096], tIdx = identity } notest
instance setup_hidden2 { M = 37, BLOCK_M = 32, BLOCK_N = 16, GROUP_SIZE_M = 8, K = 2, R = 16, maxL = 1, S = 1, n = 1, G = 2, BLOCK_K = 256, SPLIT_K = 64, EVEN_K = false, scaling = 0.5,
             adapter = (i => 0), groupId = [0], groupCnt = [37], groupStart = [0, 37], tIdx = identity }
instance setup_hidden_max { M = 64, BLOCK_M = 32, BLOCK_N = 16, GROUP_SIZE_M = 8, K = 128256, R = 256, maxL = 128, S = 1, n = 2, G = 129, BLOCK_K = 256, SPLIT_K = 64, EVEN_K = false, scaling = 1.0,
             adapter = (i => 65 - 66 * min(max(1 - i, 0), 1)), groupId = [-1, 65], groupCnt = [1, 63], groupStart = [0, 1, 64], tIdx = identity } notest
instance t { M = 6, BLOCK_M = 32, BLOCK_N = 16, GROUP_SIZE_M = 8, K = 512, R = 16, maxL = 3, S = 2, n = 3, G = 4, BLOCK_K = 256, SPLIT_K = 64, EVEN_K = false, scaling = 0.5,
             adapter = [0, 2, -1, 0, 2, 2], groupId = [-1, 0, 2], groupCnt = [1, 2, 3], groupStart = [0, 1, 3, 6],
             tIdx = [2, 0, 3, 1, 4, 5] }
instance t1 { M = 6, BLOCK_M = 32, BLOCK_N = 16, GROUP_SIZE_M = 8, K = 512, R = 16, maxL = 3, S = 1, n = 3, G = 4, BLOCK_K = 256, SPLIT_K = 64, EVEN_K = false, scaling = 0.5,
             adapter = [0, 2, -1, 0, 2, 2], groupId = [-1, 0, 2], groupCnt = [1, 2, 3], groupStart = [0, 1, 3, 6],
             tIdx = [2, 0, 3, 1, 4, 5] }
instance t2 { M = 128, BLOCK_M = 32, BLOCK_N = 16, GROUP_SIZE_M = 8, K = 256, R = 16, maxL = 2, S = 2, n = 2, G = 3, BLOCK_K = 32, SPLIT_K = 8, EVEN_K = true, scaling = 1.0,
             adapter = (i => 1 - 2 * min(max(40 - i, 0), 1)), groupId = [-1, 1], groupCnt = [40, 88], groupStart = [0, 40, 128], tIdx = identity }

witness setup_c1 unfold { cntBuf = [1, 0, 0, 0, 0], idBuf = [0, -1, -1, -1, -1], startBuf = [0, 1, 0, 0, 0], tIdxBuf = [0] }
```
