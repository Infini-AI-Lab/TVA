# `extend_attn_bf16`: extend attention over a paged KV cache (bfloat16), SGLang

Every covered launch ends normally; every `o_extend[qo_indptr[b] + i, h, e]` (`b < batch`, `i < ext_b`, `h < num_heads`, `e < D`) is a finite `bfloat16` `c` with `|c - attnRef| <= tolRel(BD, tripsPre, tripsExt, Xrow) * attnAbs + tolAbs(vSum)`, where `attnRef` is the exact softmax-weighted mean of the values over the positions the row attends (its prefix, then its new tokens up to itself or as the tree mask allows, with a window `W` only those with `pre_b + i <= j + W`), computed in the reals from the initial inputs, `attnAbs` the same mean of `|v|`, `Xrow` the row's largest `sm_scale * sum liftMag q * liftMag k`, and `tolAbs(s) = 2^-80 * (1 + s)`; every other byte is unchanged.

The kernel is `_fwd_kernel` of `source/extend_attention.py` (lines 99-638); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.ExtendAttn.claim` in `Claim.lean`.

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
spec extend_attn_bf16
  "Every covered launch ends normally; every `o_extend[qo_indptr[b] + i, h, e]` (`b < batch`, `i < ext_b`, `h < num_heads`,
   `e < D`) is a finite `bfloat16` `c` with `|c - attnRef| <= tolRel(BD, tripsPre, tripsExt, Xrow) * attnAbs + tolAbs(vSum)`,
   where `attnRef` is the exact softmax-weighted mean of the values over the positions the row attends (its prefix, then its
   new tokens up to itself or as the tree mask allows, with a window `W` only those with `pre_b + i <= j + W`), computed in
   the reals from the initial inputs, `attnAbs` the same mean of `|v|`, `Xrow` the row's largest
   `sm_scale * sum liftMag q * liftMag k`, and `tolAbs(s) = 2^-80 * (1 + s)`; every other byte is unchanged."
title "extend attention over a paged KV cache (bfloat16), SGLang"
namespace Claims.ExtendAttn
source "source/extend_attention.py" lines "99-638" kernel "_fwd_kernel"

param cm : bool       "`USE_CUSTOM_MASK` (`custom_mask` given): a target verification, whose `qo_indptr` the backend builds as `int32`; without it an extend batch"
param qo_t : dtype {i32, i64}  "the dtype of `qo_indptr`: `int32` with the custom mask (a target verification), `int64` without (an extend batch)"
param sw : const      "`SLIDING_WINDOW_SIZE` when the layer has a sliding window (`> 0`); `0` for the host's `-1` (no window): the kernel only tests `SLIDING_WINDOW_SIZE > 0`"
param batch : nat     "`qo_indptr.shape[0] - 1`: the grid's `x`"
param T : nat         "`q_extend.shape[0]` (`= k_extend.shape[0] = v_extend.shape[0]`): the new tokens"
param S : nat         "`k_buffer.shape[0]` (`= v_buffer.shape[0]`): the cache's slots"
param NI : nat        "`kv_indices.shape[0]`"
param NM : nat        "`custom_mask.shape[0]` (with the custom mask)"
param NW : nat        "`window_kv_offsets.shape[0]` (with the custom mask)"
param H : nat         "`q_extend.shape[1]`: `num_heads`, the grid's `y`"
param HKV : nat       "`k_extend.shape[1]` (`= v_extend`, `k_buffer`, `v_buffer`): `num_kv_heads`"
param D : const       "the head dimension `Lq = Lk = Lv` (the last dimension of every tensor)"
param BD : const      "`BLOCK_DMODEL = BLOCK_DV = triton.next_power_of_2(D)`"
param BM : const      "`BLOCK_M`"
param maxExt : nat    "`max_len_extend`"
param sm_scale : double  "`sm_scale`, the Python `float` (by default `1/sqrt(Lq)`)"
param kv_group_num : int32  "`kv_group_num = num_heads // num_kv_heads` (line 746)"
param sqt, sqh : int32    "`q_extend.stride(0)`, `.stride(1)`"
param skt, skh : int32    "`k_extend.stride(0)`, `.stride(1)`"
param svt, svh : int32    "`v_extend.stride(0)`, `.stride(1)`"
param sot, soh : int32    "`o_extend.stride(0)`, `.stride(1)`"
param sbkt, sbkh : int32  "`k_buffer.stride(0)`, `.stride(1)` (`_extract_kv_strides`)"
param sbvt, sbvh : int32  "`v_buffer.stride(0)`, `.stride(1)`"

tensor q : bf16[T, H, D] strides [sqt, sqh, 1] in         "`Q_Extend`"
tensor k : bf16[T, HKV, D] strides [skt, skh, 1] in       "`K_Extend`"
tensor v : bf16[T, HKV, D] strides [svt, svh, 1] in       "`V_Extend`"
tensor o : bf16[T, H, D] strides [sot, soh, 1] inout      "`O_Extend`: written at the requests' new tokens only"
tensor kb : bf16[S, HKV, D] strides [sbkt, sbkh, 1] in    "`K_Buffer`"
tensor vb : bf16[S, HKV, D] strides [sbvt, sbvh, 1] in    "`V_Buffer`"
tensor qo : qo_t[batch + 1] in                            "`qo_indptr`"
tensor kvp : i32[batch + 1] in                            "`kv_indptr`"
tensor kvi : i64[NI] in                                   "`kv_indices`"
tensor wko : i64[NW * min(sw, 1)] in when cm                           "`window_kv_offsets` (the window's first position of each request; read only with the custom mask and a window, so it has `NW` elements only then; passed only with the custom mask)"
tensor mip : i64[batch + 1] in when cm                    "`mask_indptr` (passed only with the custom mask)"
tensor cmask : i1[NM] in when cm                          "`custom_mask` (`bool`; passed only with the custom mask)"

launch fwd_kernel(q, k, v, o, none, kb, vb, qo, kvp, kvi, if cm then some(cmask) else none, if cm then some(mip) else none,
    none, if cm then some(wko) else none, sm_scale, 1.0, 1.0, kv_group_num, sqt, sqh, skt, skh, svt, svh, sot, soh,
    0, 0, sbkt, sbkh, sbvt, sbvh, 0, 0, 0, 0, 0, sw, 0.0, -1, D, D, BD, 0, BD, BM, 64, 64, cm, True, True,
    False, False, False, False, False, False, False, False, False, 1.0, False, 1, False, none, none, 0, 0, 0)
  grid (batch, H, cdiv(maxExt, BM))
  blocks [[BM], [BD], [64], [BM, BD], [BD, 64], [BM, 64], [64, BD], [BM, 1], [1, BD], [1, 64], [BD, 1], [64, 1]]
  python (q, k, v, o, None, kb, vb, qo, kvp, kvi, cmask, mip, None, wko, sm_scale, 1.0, 1.0, kv_group_num, sqt, sqh, skt, skh,
    svt, svh, sot, soh, 0, 0, sbkt, sbkh, sbvt, sbvh, 0, 0, 0, 0, 0, sw, 0.0, -1, D, D, BD, 0, BD, BM, 64, 64, cm, True, True,
    False, False, False, False, False, False, False, False, False, 1.0, False, 1, False, None, None, 0, 0, 0)
  num_warps = 8  num_stages = 1

translate ttir SLIDING_WINDOW_SIZE = 64, Lq = 64, Lv = 64, BLOCK_DMODEL = 64, BLOCK_DV = 64, BLOCK_M = 64

require qo_cm : (cm -> qo_t == i32) and (not cm -> qo_t == i64)
  "`qo_indptr` is `int32` exactly with the custom mask (the backend builds a target verification's as `int32`, an extend batch's as `int64`)"
require kv_pos : 0 < HKV  "`num_kv_heads >= 1`"
require kv_dvd : H % HKV == 0  "`num_kv_heads` divides `num_heads`"
require kv_group : kv_group_num == H // HKV  "the host's `kv_group_num` (line 746)"
require D_pos : 0 < D  "a head has at least one component"
require D_ne : not (D == 192)
  "`D != 192`: at `Lq = 192` the host launches with `BLOCK_DMODEL = 128`, `BLOCK_DPE = 64` (lines 653-655), the RoPE split this claim does not describe"
require bd_pow2 : pow2(BD)  "`BLOCK_DMODEL` is a power of two"
require D_le : D <= BD  "`BLOCK_DMODEL >= D`"
require bd_le : BD <= 256  "head dimensions above 256 are outside the setup"
require bm : BM == if D <= 128 then 128 else 64  "`BLOCK_M`, the H200's choice (lines 664-669): `128` for head dims up to `128`, else `64`"
require maxExt_le : maxExt <= 2^18  "`max_len_extend <= 2^18`"
require cm_maxExt : cm -> maxExt <= 2^12  "with the custom mask (target verification's draft tokens per request) `max_len_extend <= 2^12`"
require T_le : T <= 2^22  "`q_extend.shape[0]`, the new tokens of the batch, is a context length: at most `2^22` tokens"
require batch_le : batch <= 8192  "the number of requests is a batch size: at most `8192`"
require sw_le : sw <= 2^18  "a window of at most `2^18` positions (`SLIDING_WINDOW_SIZE`, an `int32` constant)"
require scale : 2^-64 <= sm_scale and sm_scale <= 2^64  "`sm_scale` is a finite double in `[2^-64, 2^64]` (by default `1/sqrt(D)`)"
require wko_len : cm -> 0 < sw -> batch <= NW  "with the custom mask and a window, `window_kv_offsets` holds one offset per request"
require heads_i32 : (H - 1) * sqh < 2^31 and (HKV - 1) * skh < 2^31 and (HKV - 1) * svh < 2^31 and (H - 1) * soh < 2^31 and
    (HKV - 1) * sbkh < 2^31 and (HKV - 1) * sbvh < 2^31
  "a limit of the kernel: its `int32` products `cur_head * stride_qh`, `cur_kv_head * stride_kh`, ... (lines 241, 317, 412, 513, 577, 623) do not wrap"
require cm_i32 : cm -> 0 < T ->
    (T - 1) * sqt + (H - 1) * sqh + D <= 2^31 and (T - 1) * skt + (HKV - 1) * skh + D <= 2^31 and
    (T - 1) * svt + (HKV - 1) * svh + D <= 2^31 and (T - 1) * sot + (H - 1) * soh + D <= 2^31
  "a limit of the kernel with an `int32` `qo_indptr` (the custom mask): the element offsets of `q_extend`, `k_extend`, `v_extend`, `o_extend` (lines 238-243, 511-515, 575-579, 620-625) are then `int32` and do not wrap"

def qs(b : nat) : nat := nat(qo[b])  "request `b`'s first new token, `qo_indptr[b]`"
def ext(b : nat) : nat := nat(qo[b + 1] - qo[b])  "request `b`'s number of new tokens, `qo_indptr[b + 1] - qo_indptr[b]`"
def ks(b : nat) : nat := nat(kvp[b])  "where request `b`'s prefix slots start in `kv_indices`, `kv_indptr[b]`"
def pre(b : nat) : nat := nat(kvp[b + 1] - kvp[b])  "request `b`'s prefix length, `kv_indptr[b + 1] - kv_indptr[b]`"
def slot(b : nat, j : nat) : nat := nat(kvi[ks(b) + j])  "the cache slot of request `b`'s prefix token `j`, `kv_indices[kv_indptr[b] + j]`"
def mstart(b : nat) : nat := nat(mip[b])  "where request `b`'s block of the custom mask starts, `mask_indptr[b]`"
def woff(b : nat) : nat := if 0 < sw then nat(wko[b]) else 0
  "request `b`'s window offset: `window_kv_offsets[b]` with a window, else `0` (the kernel's `window_kv_offset = 0`)"
def maskidx(b : nat, i : nat, j : nat) : nat := mstart(b) + i * (pre(b) + ext(b) + woff(b)) + woff(b) + pre(b) + j
  "the element of `custom_mask` for new token `i` of request `b` and its new token `j`: request `b`'s block is row-major, `ext_b` rows of `pre_b + ext_b + woff` (the window's offset, then the prefix, then the new tokens)"
def attends(b : nat, i : nat, j : nat) : prop :=
    (j < pre(b) or (if cm then cmask[maskidx(b, i, nat(j - pre(b)))] else j <= pre(b) + i)) and (sw == 0 or pre(b) + i <= j + sw)
  "whether new token `i` of request `b` attends its sequence position `j`: a prefix position (`j < pre_b`; the kernel does not read the mask's prefix columns, `SKIP_PREFIX_CUSTOM_MASK`), or a new token `j - pre_b` that is at most `i` (causal) or, with the custom mask, that its row of the mask allows; with a window `W = sw > 0`, only if also `pre_b + i <= j + W`"
def kvh(h : nat) : nat := h // kv_group_num  "the key/value head of query head `h`: `h // kv_group_num`"
def keyk(b : nat, h : nat, j : nat, e : nat) : real :=
    if j < pre(b) then kb[slot(b, j), kvh(h), e] else k[qs(b) + nat(j - pre(b)), kvh(h), e]
  "component `e` of the key at sequence position `j` of request `b`, for query head `h`: the cached prefix token `j` (through `kv_indices`), or the new token `j - pre_b`"
def keyv(b : nat, h : nat, j : nat, e : nat) : real :=
    if j < pre(b) then vb[slot(b, j), kvh(h), e] else v[qs(b) + nat(j - pre(b)), kvh(h), e]
  "component `e` of the value at sequence position `j` of request `b`, for query head `h`"
def score(b : nat, h : nat, i : nat, j : nat) : real :=
    sm_scale * sum(e < D: q[qs(b) + i, h, e] * keyk(b, h, j, e))
  "the exact score of new token `i` (request `b`, head `h`) against sequence position `j`: `sm_scale * sum_e q * k`"
def scoremag(b : nat, h : nat, i : nat, j : nat) : real :=
    sm_scale * sum(e < D: liftmag(bf16, q[qs(b) + i, h, e]) * (if j < pre(b) then liftmag(bf16, kb[slot(b, j), kvh(h), e]) else liftmag(bf16, k[qs(b) + nat(j - pre(b)), kvh(h), e])))
  "the score's magnitude, `sm_scale * sum_e liftMag q * liftMag k` (`Device.liftMag`: a subnormal counted at `2^-126`), the magnitude `Device.DotBF16`'s error is relative to; at least `|score|`"
def xrow(b : nat, h : nat, i : nat) : real :=
    max(j < pre(b) + ext(b) where attends(b, i, j): scoremag(b, h, i, j))
  "the row's score bound: the largest `scoremag` over the positions it attends (which include its own, `pre_b + i`, on every covered input)"
def attnref(b : nat, h : nat, i : nat, e : nat) : real :=
    sum(j < pre(b) + ext(b) where attends(b, i, j): exp(score(b, h, i, j)) * keyv(b, h, j, e))
      / sum(j < pre(b) + ext(b) where attends(b, i, j): exp(score(b, h, i, j)))
  "the exact attention of new token `i` of request `b`, head `h`, component `e`: the softmax-weighted mean `sum_j e^score_j * v_j / sum_j e^score_j` over the positions it attends"
def attnabs(b : nat, h : nat, i : nat, e : nat) : real :=
    sum(j < pre(b) + ext(b) where attends(b, i, j): exp(score(b, h, i, j)) * |keyv(b, h, j, e)|)
      / sum(j < pre(b) + ext(b) where attends(b, i, j): exp(score(b, h, i, j)))
  "the same weighted mean of `|v|`, the scale of the tolerance (`>= |attnref|`)"
def vsum(b : nat, h : nat, i : nat, e : nat) : real :=
    sum(j < pre(b) + ext(b) where attends(b, i, j): |keyv(b, h, j, e)|)
  "`sum_j |v_j|` over the attended positions, the scale of the absolute floor"
def trips_pre(b : nat) : nat := cdiv(pre(b), 64)  "the prefix trips of request `b`'s programs: `cdiv(pre_b, 64)`"
def trips_ext(b : nat, i : nat) : nat := cdiv(min(ext(b), (i // BM + 1) * BM), 64)
  "the trips over the new tokens of new token `i`'s program: `cdiv(min(ext_b, (i // BM + 1) * BM), 64)`"
def dlt(X : real) : real := (real(BD) + 8) * (1 / 2^22) * X + 1 / 2^40
  "the bound on each computed score's error: the score `tl.dot` (`(BD + 2) * 2^-22` of `scoremag`), the `float32` rounding of `sm_scale`, the products by it (and by `k_scale = 1`), and absolute floors"
def rho(T2 : nat, X : real) : real := exp(1 / 2^8 + (real(T2) + 8) * (1 / 2^20) + (X + dlt(X)) * (1 / 2^17)) - 1
  "the bound on the relative error of each position's coefficient and of the normaliser `deno`: one `bfloat16` rounding of `p` (`2^-8`), the `float32` roundings and `tl.exp`/`/` errors of each trip (`2^-20` per trip) and of the row (`8 * 2^-20`), and `tl.exp`'s error that grows with its argument (`2^-17 * (X + dlt)`)"
def gam(Tp : nat, Te : nat) : real := exp((66 + 2 * real(Tp) + 72 * real(Te)) * (1 / 2^22)) - 1
  "the bound on the accumulated `p * v` `tl.dot` errors and the accumulator's roundings, relative to the coefficients' weighted `|v|`: the prefix stage's dots `66 * 2^-22` once, its roundings `2 * 2^-22` per prefix trip, and the new-token stage's `72 * 2^-22` per trip (`tl.dot` with the accumulator), compounded"
def errE(Tp : nat, Te : nat, X : real) : real :=
    exp(2 * dlt(X)) * (rho(Tp + Te, X) + gam(Tp, Te) * (1 + rho(Tp + Te, X))) / (1 - rho(Tp + Te, X)) + (exp(2 * dlt(X)) - 1)
  "the bound on `|acc / deno - attnref| / attnabs` before the store"
def tolrel(Tp : nat, Te : nat, X : real) : real := 1 / 2^8 + (1 + 1 / 2^8) * errE(Tp, Te, X)
  "the output's tolerance relative to `attnabs`: the store's `bfloat16` rounding and `errE`"
def tolabs(vs : real) : real := (1 / 2^80) * (1 + vs)  "the output's absolute floor: `2^-80 * (1 + sum |v|)` (subnormal and absolute terms)"

assume reqs : forall b < batch:
    0 <= qo[b] and qo[b] <= qo[b + 1] and qo[b + 1] <= T and qo[b + 1] - qo[b] <= maxExt and
    0 <= kvp[b] and kvp[b] <= kvp[b + 1] and kvp[b + 1] <= NI and
    (kvp[b + 1] - kvp[b]) + (qo[b + 1] - qo[b]) <= 2^18 and
    (forall j < pre(b): 0 <= kvi[ks(b) + j] and kvi[ks(b) + j] < S)
  "the requests: `qo_indptr[b] <= qo_indptr[b + 1]` within the new tokens with at most `max_len_extend` new tokens, `kv_indptr[b] <= kv_indptr[b + 1]` within `kv_indices`, a prefix and new tokens of at most `2^18` positions in all, and every prefix slot `kv_indices[kv_indptr[b] + j]` (`j < pre_b`) a slot of the cache"
assume masks : cm -> forall b < batch:
    0 <= mip[b] and (0 < sw -> 0 <= wko[b] and wko[b] <= 2^40) and
    mstart(b) + ext(b) * (pre(b) + ext(b) + woff(b)) <= NM and
    (forall i < ext(b): cmask[maskidx(b, i, i)] and (forall j in i + 1..ext(b): not cmask[maskidx(b, i, j)]))
  "the custom mask: `mask_indptr[b] >= 0` and, with a window, `0 <= window_kv_offsets[b] <= 2^40`, request `b`'s block within `custom_mask`, and its tree mask over the new tokens: each new token attends itself and no later new token (a draft token sees its ancestors, which come before it)"
assume vals_q : forall b < batch: forall i < ext(b), h < H, e < D: finite(q[qs(b) + i, h, e])
  "every query component of a request's new tokens is a finite `bfloat16`"
assume vals_k : forall b < batch: forall i < ext(b), g < HKV, e < D:
    finite(k[qs(b) + i, g, e]) and finite(v[qs(b) + i, g, e]) and |v[qs(b) + i, g, e]| <= 2^100
  "every key and value component of a request's new tokens is a finite `bfloat16`, `|v| <= 2^100`"
assume vals_kb : forall b < batch: forall j < pre(b), g < HKV, e < D:
    finite(kb[slot(b, j), g, e]) and finite(vb[slot(b, j), g, e]) and |vb[slot(b, j), g, e]| <= 2^100
  "every key and value component of a request's prefix slots is a finite `bfloat16`, `|v| <= 2^100`"
assume vals_score : forall b < batch: forall h < H, i < ext(b), j < pre(b) + ext(b):
    attends(b, i, j) -> scoremag(b, h, i, j) <= 2^12
  "every attended pair has `scoremag <= 2^12`"

writes o[qs(b) + i, h, c] for b < batch, i < maxExt, h < H, c < D if i < ext(b)
  "every new token of every request, every head, every component"

ensure attn : forall b < batch: forall i < ext(b), h < H, e < D:
    finite(o[qs(b) + i, h, e]) and
      |o[qs(b) + i, h, e] - attnref(b, h, i, e)| <=
        tolrel(trips_pre(b), trips_ext(b, i), xrow(b, h, i)) * attnabs(b, h, i, e) + tolabs(vsum(b, h, i, e))
  "a finite `bfloat16` within `tolrel * attnabs + tolabs` of the exact attention, over the initial inputs"

gen qo := "np.arange(batch + 1) * (T // batch)"  "uniform requests: `T // batch` new tokens each"
gen kvp := "np.arange(batch + 1) * (NI // batch)"  "uniform prefixes: `NI // batch` slots each"
gen kvi := "rng.integers(0, S, size=shape)"  "prefix slots anywhere in the cache"
gen wko := "np.arange(shape[0]) % 3"  "small window offsets"
gen mip := "np.concatenate([[0], np.cumsum([(T // batch) * ((NI // batch) + (T // batch) + (int(wko[b]) if (sw > 0 and b < len(wko)) else 0)) for b in range(batch)])])"  "request `b`'s block of the mask, one after the other"
gen cmask := "(lambda E, P, w, m: (lambda idx, ii, jj: (m.__setitem__(idx, np.where(jj == ii, True, np.where(jj < ii, m[idx], False))), m)[1])(mip[:batch][:, None, None] + np.arange(E)[None, :, None] * (P + E + w[:, None, None]) + w[:, None, None] + P + np.arange(E)[None, None, :], np.arange(E)[None, :, None], np.arange(E)[None, None, :]))(T // batch, NI // batch, np.array([int(wko[b]) if (sw > 0 and b < len(wko)) else 0 for b in range(batch)]), rng.integers(0, 2, size=shape[0]).astype(bool)) if cm else np.zeros(shape, dtype=bool)"  "a tree mask: each row attends itself, any earlier new token, and no later one"

instance setup_test256 { cm = false, qo_t = i64, sw = 0, batch = 19, T = 117116, S = 234232, NI = 117116, NM = 0, NW = 0, H = 12, HKV = 4, D = 256, BD = 256, BM = 64, maxExt = 6164, sm_scale = 0.0625, kv_group_num = 3, sqt = 3072, sqh = 256, skt = 1024, skh = 256, svt = 1024, svh = 256, sot = 3072, soh = 256, sbkt = 1024, sbkh = 256, sbvt = 1024, sbvh = 256 }
  "the code base's test at its largest draw, head dim 256 (19 requests, 12 heads on 4 KV heads)"
instance setup_test128 { cm = false, qo_t = i64, sw = 0, batch = 19, T = 117116, S = 234232, NI = 117116, NM = 0, NW = 0, H = 12, HKV = 4, D = 128, BD = 128, BM = 128, maxExt = 6164, sm_scale = 0.08838834764831843, kv_group_num = 3, sqt = 1536, sqh = 128, skt = 512, skh = 128, svt = 512, svh = 128, sot = 1536, soh = 128, sbkt = 512, sbkh = 128, sbvt = 512, sbvh = 128 }
  "the code base's test, head dim 128"
instance setup_test96 { cm = false, qo_t = i64, sw = 0, batch = 19, T = 117116, S = 234232, NI = 117116, NM = 0, NW = 0, H = 12, HKV = 4, D = 96, BD = 128, BM = 128, maxExt = 6164, sm_scale = 0.10206207261596577, kv_group_num = 3, sqt = 1152, sqh = 96, skt = 384, skh = 96, svt = 384, svh = 96, sot = 1152, soh = 96, sbkt = 384, sbkh = 96, sbvt = 384, sbvh = 96 }
  "the code base's test, head dim 96"
instance setup_test80 { cm = false, qo_t = i64, sw = 0, batch = 19, T = 117116, S = 234232, NI = 117116, NM = 0, NW = 0, H = 12, HKV = 4, D = 80, BD = 128, BM = 128, maxExt = 6164, sm_scale = 0.11180339887498948, kv_group_num = 3, sqt = 960, sqh = 80, skt = 320, skh = 80, svt = 320, svh = 80, sot = 960, soh = 80, sbkt = 320, sbkh = 80, sbvt = 320, sbvh = 80 }
  "the code base's test, head dim 80"
instance setup_test13 { cm = false, qo_t = i64, sw = 0, batch = 19, T = 117116, S = 234232, NI = 117116, NM = 0, NW = 0, H = 12, HKV = 4, D = 13, BD = 16, BM = 128, maxExt = 6164, sm_scale = 0.2773500981126146, kv_group_num = 3, sqt = 156, sqh = 13, skt = 52, skh = 13, svt = 52, svh = 13, sot = 156, soh = 13, sbkt = 52, sbkh = 13, sbvt = 52, sbvh = 13 }
  "the code base's test, head dim 13"
instance setup_llama { cm = false, qo_t = i64, sw = 0, batch = 8, T = 8192, S = 1048576, NI = 1048576, NM = 0, NW = 0, H = 32, HKV = 8, D = 128, BD = 128, BM = 128, maxExt = 8192, sm_scale = 0.08838834764831843, kv_group_num = 4, sqt = 4096, sqh = 128, skt = 1024, skh = 128, svt = 1024, svh = 128, sot = 4096, soh = 128, sbkt = 1024, sbkh = 128, sbvt = 1024, sbvh = 128 }
  "Llama-3-8B (32 heads on 8 KV heads, head dim 128), eight chunked-prefill requests of 1024 new tokens"
instance setup_qwen { cm = false, qo_t = i64, sw = 0, batch = 4, T = 16384, S = 2097152, NI = 1048576, NM = 0, NW = 0, H = 28, HKV = 4, D = 128, BD = 128, BM = 128, maxExt = 16384, sm_scale = 0.08838834764831843, kv_group_num = 7, sqt = 3584, sqh = 128, skt = 512, skh = 128, svt = 512, svh = 128, sot = 3584, soh = 128, sbkt = 512, sbkh = 128, sbvt = 512, sbvh = 128 }
  "Qwen2.5-7B (28 heads on 4 KV heads, head dim 128)"
instance setup_h64 { cm = false, qo_t = i64, sw = 0, batch = 64, T = 4096, S = 1048576, NI = 1048576, NM = 0, NW = 0, H = 14, HKV = 2, D = 64, BD = 64, BM = 128, maxExt = 512, sm_scale = 0.125, kv_group_num = 7, sqt = 896, sqh = 64, skt = 128, skh = 64, svt = 128, svh = 64, sot = 896, soh = 64, sbkt = 128, sbkh = 64, sbvt = 128, sbvh = 64 }
  "Qwen2.5-0.5B (14 heads on 2 KV heads, head dim 64), 64 requests"
instance setup_gemma { cm = false, qo_t = i64, sw = 0, batch = 8, T = 8192, S = 1048576, NI = 1048576, NM = 0, NW = 0, H = 16, HKV = 8, D = 256, BD = 256, BM = 64, maxExt = 8192, sm_scale = 0.0625, kv_group_num = 2, sqt = 4096, sqh = 256, skt = 2048, skh = 256, svt = 2048, svh = 256, sot = 4096, soh = 256, sbkt = 2048, sbkh = 256, sbvt = 2048, sbvh = 256 }
  "Gemma-3-12B global layers (16 heads on 8 KV heads, head dim 256)"
instance setup_mqa { cm = false, qo_t = i64, sw = 0, batch = 128, T = 16384, S = 1048576, NI = 1048576, NM = 0, NW = 0, H = 8, HKV = 1, D = 128, BD = 128, BM = 128, maxExt = 1024, sm_scale = 0.08838834764831843, kv_group_num = 8, sqt = 1024, sqh = 128, skt = 128, skh = 128, svt = 128, svh = 128, sot = 1024, soh = 128, sbkt = 128, sbkh = 128, sbvt = 128, sbvh = 128 }
  "one KV head per rank (8 heads on 1), 128 requests"
instance setup_long { cm = false, qo_t = i64, sw = 0, batch = 1, T = 8192, S = 131072, NI = 131072, NM = 0, NW = 0, H = 32, HKV = 8, D = 128, BD = 128, BM = 128, maxExt = 8192, sm_scale = 0.08838834764831843, kv_group_num = 4, sqt = 4096, sqh = 128, skt = 1024, skh = 128, svt = 1024, svh = 128, sot = 4096, soh = 128, sbkt = 1024, sbkh = 128, sbvt = 1024, sbvh = 128 }
  "a 128K context: one request, 8192 new tokens over a 122880-token prefix"
instance setup_long256 { cm = false, qo_t = i64, sw = 0, batch = 1, T = 8192, S = 262144, NI = 262144, NM = 0, NW = 0, H = 32, HKV = 4, D = 128, BD = 128, BM = 128, maxExt = 8192, sm_scale = 0.08838834764831843, kv_group_num = 8, sqt = 4096, sqh = 128, skt = 512, skh = 128, svt = 512, svh = 128, sot = 4096, soh = 128, sbkt = 512, sbkh = 128, sbvt = 512, sbvh = 128 }
  "a 256K context (the Qwen3-2507 family)"
instance setup_test_swa { cm = false, qo_t = i64, sw = 127, batch = 19, T = 117116, S = 234232, NI = 117116, NM = 0, NW = 0, H = 64, HKV = 8, D = 128, BD = 128, BM = 128, maxExt = 6164, sm_scale = 0.08838834764831843, kv_group_num = 8, sqt = 8192, sqh = 128, skt = 1024, skh = 128, svt = 1024, svh = 128, sot = 8192, soh = 128, sbkt = 1024, sbkh = 128, sbvt = 1024, sbvh = 128 }
  "the code base's sliding-window test (window 127, 64 heads on 8, head dim 128)"
instance setup_gemma_local { cm = false, qo_t = i64, sw = 1023, batch = 8, T = 8192, S = 1048576, NI = 8184, NM = 0, NW = 0, H = 16, HKV = 8, D = 256, BD = 256, BM = 64, maxExt = 8192, sm_scale = 0.0625, kv_group_num = 2, sqt = 4096, sqh = 256, skt = 2048, skh = 256, svt = 2048, svh = 256, sot = 4096, soh = 256, sbkt = 2048, sbkh = 256, sbvt = 2048, sbvh = 256 }
  "Gemma-3's local layers (window 1023, window prefixes)"
instance setup_verify { cm = true, qo_t = i32, sw = 0, batch = 32, T = 2048, S = 4194304, NI = 4194304, NM = 536870912, NW = 32, H = 32, HKV = 8, D = 128, BD = 128, BM = 128, maxExt = 64, sm_scale = 0.08838834764831843, kv_group_num = 4, sqt = 4096, sqh = 128, skt = 1024, skh = 128, svt = 1024, svh = 128, sot = 4096, soh = 128, sbkt = 1024, sbkh = 128, sbvt = 1024, sbvh = 128 }
  "a target verification with 64 draft tokens per request, 32 requests"
instance setup_verify_chain { cm = true, qo_t = i32, sw = 0, batch = 256, T = 1024, S = 4194304, NI = 4194304, NM = 268435456, NW = 256, H = 28, HKV = 4, D = 128, BD = 128, BM = 128, maxExt = 4, sm_scale = 0.08838834764831843, kv_group_num = 7, sqt = 3584, sqh = 128, skt = 512, skh = 128, svt = 512, svh = 128, sot = 3584, soh = 128, sbkt = 512, sbkh = 128, sbvt = 512, sbvh = 128 }
  "a target verification with a chain of 4 draft tokens, 256 requests"
instance setup_verify_swa { cm = true, qo_t = i32, sw = 1023, batch = 16, T = 128, S = 1048576, NI = 16368, NM = 67108864, NW = 16, H = 16, HKV = 8, D = 256, BD = 256, BM = 64, maxExt = 8, sm_scale = 0.0625, kv_group_num = 2, sqt = 4096, sqh = 256, skt = 2048, skh = 256, svt = 2048, svh = 256, sot = 4096, soh = 256, sbkt = 2048, sbkh = 256, sbvt = 2048, sbvh = 256 }
  "a target verification on Gemma-3's local layers (window 1023, 8 draft tokens, 16 requests)"
instance small_extend { cm = false, qo_t = i64, sw = 0, batch = 3, T = 60, S = 64, NI = 111, NM = 0, NW = 0, H = 4, HKV = 2, D = 16, BD = 16, BM = 128, maxExt = 20, sm_scale = 0.25, kv_group_num = 2, sqt = 64, sqh = 16, skt = 32, skh = 16, svt = 32, svh = 16, sot = 64, soh = 16, sbkt = 32, sbkh = 16, sbvt = 32, sbvh = 16 }
  "a small extend batch for the GPU test (3 requests of 20 new tokens over 37-token prefixes)"
instance small_swa { cm = false, qo_t = i64, sw = 9, batch = 3, T = 60, S = 128, NI = 111, NM = 0, NW = 0, H = 4, HKV = 2, D = 16, BD = 16, BM = 128, maxExt = 20, sm_scale = 0.25, kv_group_num = 2, sqt = 64, sqh = 16, skt = 32, skh = 16, svt = 32, svh = 16, sot = 64, soh = 16, sbkt = 32, sbkh = 16, sbvt = 32, sbvh = 16 }
  "a small extend batch with a window of 9"
instance small_d13 { cm = false, qo_t = i64, sw = 0, batch = 2, T = 280, S = 64, NI = 22, NM = 0, NW = 0, H = 4, HKV = 2, D = 13, BD = 16, BM = 128, maxExt = 140, sm_scale = 0.2773500981126146, kv_group_num = 2, sqt = 52, sqh = 13, skt = 26, skh = 13, svt = 26, svh = 13, sot = 52, soh = 13, sbkt = 26, sbkh = 13, sbvt = 26, sbvh = 13 }
  "head dim 13 over BLOCK_DMODEL 16, two blocks of BLOCK_M = 128 per request"
instance small_verify { cm = true, qo_t = i32, sw = 0, batch = 3, T = 24, S = 64, NI = 111, NM = 1080, NW = 3, H = 4, HKV = 2, D = 16, BD = 16, BM = 128, maxExt = 8, sm_scale = 0.25, kv_group_num = 2, sqt = 64, sqh = 16, skt = 32, skh = 16, svt = 32, svh = 16, sot = 64, soh = 16, sbkt = 32, sbkh = 16, sbvt = 32, sbvh = 16 }
  "a small target verification for the GPU test (8 draft tokens)"
instance small_verify_swa { cm = true, qo_t = i32, sw = 9, batch = 3, T = 24, S = 128, NI = 111, NM = 1104, NW = 3, H = 4, HKV = 2, D = 16, BD = 16, BM = 128, maxExt = 8, sm_scale = 0.25, kv_group_num = 2, sqt = 64, sqh = 16, skt = 32, skh = 16, svt = 32, svh = 16, sot = 64, soh = 16, sbkt = 32, sbkh = 16, sbvt = 32, sbvh = 16 }
  "a small target verification with a window of 9"

witness small_extend unfold
```
