# `prefill_attn_varlen_bf16`: varlen prefill attention (bfloat16), SGLang

Every covered launch ends normally; for every sequence `b < batch` (tokens `start_b ... start_b + len_b - 1`), query `p < len_b`, head `h < H` and component `e < Lk`, `o[start_b + p, h, e]` is a finite `bfloat16` within `tolRel * attnAbs + 2^-80 * (1 + vSum)` of the exact softmax-weighted attention `attnRef` over the keys the query attends (`j <= p` when causal, every key of the sequence otherwise); every other byte is unchanged.

The kernel is `_fwd_kernel` of `source/prefill_attention.py` (lines 51-184); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.PrefillAttnVarlen.claim` in `Claim.lean`.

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
spec prefill_attn_varlen_bf16
  "Every covered launch ends normally; for every sequence `b < batch` (tokens `start_b ... start_b + len_b - 1`),
   query `p < len_b`, head `h < H` and component `e < Lk`, `o[start_b + p, h, e]` is a finite `bfloat16` within
   `tolRel * attnAbs + 2^-80 * (1 + vSum)` of the exact softmax-weighted attention `attnRef` over the keys the query
   attends (`j <= p` when causal, every key of the sequence otherwise); every other byte is unchanged."
title "varlen prefill attention (bfloat16), SGLang"
namespace Claims.PrefillAttnVarlen
source "source/prefill_attention.py" lines "51-184" kernel "_fwd_kernel"

param batch : nat    "`b_seq_len.shape[0]`: the grid's `x`"
param total : nat    "`q.shape[0]` (`= k.shape[0] = v.shape[0]`): `total_tokens`"
param H : nat        "`q.shape[1]`: `num_heads`, the grid's `y`"
param HKV : nat      "`k.shape[1]` (`= v.shape[1]`): `num_kv_heads`"
param maxLen : nat   "`max_input_len`"
param Lk : const     "`Lk = k.shape[-1]`: the head dimension"
param BD : const     "`BLOCK_DMODEL = triton.next_power_of_2(Lk)`"
param kv_group_num : const  "`kv_group_num = num_heads // num_kv_heads` (line 213)"
param causal : bool  "`is_causal`, passed as the constexpr `IS_CAUSAL`"
param sm_scale : double  "the softmax scale, a Python float (by default `1/sqrt(Lq)`)"
param sqt, sqh : int32  "`q.stride(0)`, `q.stride(1)`"
param skt, skh : int32  "`k.stride(0)`, `k.stride(1)`"
param svt, svh : int32  "`v.stride(0)`, `v.stride(1)`"
param sot, soh : int32  "`o.stride(0)`, `o.stride(1)`"

tensor q : bf16[total, H, Lk] strides [sqt, sqh, 1] in      "`Q`"
tensor k : bf16[total, HKV, Lk] strides [skt, skh, 1] in    "`K`"
tensor v : bf16[total, HKV, Lk] strides [svt, svh, 1] in    "`V`"
tensor o : bf16[total, H, Lk] strides [sot, soh, 1] inout   "`Out`: written at the sequences' tokens only"
tensor b_seq_len : i32[batch] in    "`B_Seqlen`"
tensor b_start_loc : i32[batch] in  "`B_Start_Loc`"

launch fwd_kernel(q, k, v, sm_scale, b_start_loc, b_seq_len, o, sqt, sqh, skt, skh, svt, svh, sot, soh,
    kv_group_num, 128, BD, 128, causal, Lk)
  grid (batch, H, cdiv(maxLen, 128))
  blocks [[128], [BD], [128, BD], [BD, 128], [128, 128], [128, 1], [1, 128], [1, BD], [BD, 1]]
  num_warps = 8  num_stages = 1

require kv_pos : 0 < HKV  "`num_kv_heads >= 1`"
require kv_dvd : H % HKV == 0  "`num_kv_heads` divides `num_heads`"
require kv_group : kv_group_num == H // HKV  "the host's `kv_group_num`"
require lk_pos : 0 < Lk  "a head has at least one component"
require bd_pow2 : pow2(BD)  "`BLOCK_DMODEL` is a power of two"
require lk_le : Lk <= BD  "`BLOCK_DMODEL >= Lk`"
require bd_le : BD <= 256  "head dimensions above 256 are outside real use"
require maxLen_le : maxLen <= 2^17  "prompts of up to 131072 tokens"
require total_le : total <= 2^22  "`total_tokens`, the tokens of the packed batch, is a context length"
require batch_le : batch <= 8192  "the number of sequences is a batch size"
require scale : 2^-64 <= sm_scale and sm_scale <= 2^64  "`sm_scale` is a double in `[2^-64, 2^64]` (by default `1/sqrt(Lq)`)"
require q_i32 : 0 < total -> (total - 1) * sqt + (H - 1) * sqh + Lk <= 2^31
  "the kernel's `int32` element offsets of `q` do not wrap"
require k_i32 : 0 < total -> (total - 1) * skt + (HKV - 1) * skh + Lk <= 2^31
  "the kernel's `int32` element offsets of `k` do not wrap"
require v_i32 : 0 < total -> (total - 1) * svt + (HKV - 1) * svh + Lk <= 2^31
  "the kernel's `int32` element offsets of `v` do not wrap"
require o_i32 : 0 < total -> (total - 1) * sot + (H - 1) * soh + Lk <= 2^31
  "the kernel's `int32` element offsets of `o` do not wrap"

def st(b : nat) : nat := nat(b_start_loc[b])  "`b_start_loc[b]`: the first token of sequence `b`"
def ln(b : nat) : nat := nat(b_seq_len[b])    "`b_seq_len[b]`: the length of sequence `b`"
def lastk(b : nat, p : nat) : nat := if causal then p else nat(ln(b) - 1)
  "the last key query `p` of sequence `b` attends: `p` when causal, else the sequence's last"
def score(b : nat, h : nat, p : nat, j : nat) : real :=
    sm_scale * sum(e < Lk: q[st(b) + p, h, e] * k[st(b) + j, h // kv_group_num, e])
  "the exact score of query `p` against key `j`: `sm_scale * sum_e q * k`"
def scoremag(b : nat, h : nat, p : nat, j : nat) : real :=
    sm_scale * sum(e < Lk: liftmag(bf16, q[st(b) + p, h, e]) * liftmag(bf16, k[st(b) + j, h // kv_group_num, e]))
  "the score's magnitude, `sm_scale * sum_e liftMag q * liftMag k`, which `tl.dot`'s error is relative to"
def xrow(b : nat, h : nat, p : nat) : real := max(j < lastk(b, p) + 1: scoremag(b, h, p, j))
  "the row's score bound: the largest `scoremag` over the keys it attends"
def attnref(b : nat, h : nat, p : nat, e : nat) : real :=
    sum(j < lastk(b, p) + 1: exp(score(b, h, p, j)) * v[st(b) + j, h // kv_group_num, e])
      / sum(j < lastk(b, p) + 1: exp(score(b, h, p, j)))
  "the exact attention: the softmax-weighted mean of the values"
def attnabs(b : nat, h : nat, p : nat, e : nat) : real :=
    sum(j < lastk(b, p) + 1: exp(score(b, h, p, j)) * |v[st(b) + j, h // kv_group_num, e]|)
      / sum(j < lastk(b, p) + 1: exp(score(b, h, p, j)))
  "the same weighted mean of `|v|`, the scale of the tolerance"
def vsum(b : nat, h : nat, p : nat, e : nat) : real := sum(j < lastk(b, p) + 1: |v[st(b) + j, h // kv_group_num, e]|)
  "the sum of `|v|` over the attended keys, the scale of the absolute floor"
def tolrel(b : nat, h : nat, p : nat) : real :=
    2^-6 + (lastk(b, p) // 128 + 1) * 2^-14 + (BD + 16) * xrow(b, h, p) * 2^-20
  "the relative tolerance: `2^-6`, `2^-14` per loop trip, `(BD + 16) * 2^-20` per unit of the row's score bound"

assume seq_ok : forall b < batch:
    0 <= b_start_loc[b] and 0 <= b_seq_len[b] and b_seq_len[b] <= maxLen and b_start_loc[b] + b_seq_len[b] <= total
  "each sequence: `0 <= start`, `0 <= len <= max_input_len`, `start + len <= total_tokens`"
assume seq_disj : forall b < batch, b2 < batch:
    not (b == b2) and 0 < ln(b) and 0 < ln(b2) -> (st(b) + ln(b) <= st(b2) or st(b2) + ln(b2) <= st(b))
  "no two non-empty sequences share a token"
assume vals_q : forall b < batch: forall p < ln(b), h < H, e < Lk: finite(q[st(b) + p, h, e])
  "every query component of a sequence is finite"
assume vals_kv : forall b < batch: forall j < ln(b), g < HKV, e < Lk:
    finite(k[st(b) + j, g, e]) and finite(v[st(b) + j, g, e]) and |v[st(b) + j, g, e]| <= 2^120
  "every key and value component of a sequence is finite, `|v| <= 2^120`"
assume vals_score : forall b < batch: forall h < H, p < ln(b), j < ln(b): scoremag(b, h, p, j) <= 2^12
  "every query-key pair of a sequence (masked ones included) has score magnitude at most `2^12`"

writes o[st(b) + p, h, c] for b < batch, p < maxLen, h < H, c < Lk if p < ln(b)
  "the sequences' token rows"

ensure attn : forall b < batch: forall p < ln(b), h < H, e < Lk:
    finite(o[st(b) + p, h, e]) and
      |o[st(b) + p, h, e] - attnref(b, h, p, e)| <= tolrel(b, h, p) * attnabs(b, h, p, e) + 1 / 2^80 * (1 + vsum(b, h, p, e))
  "a finite `bfloat16` within `tolRel * attnAbs + 2^-80 * (1 + vSum)` of the exact attention"

gen b_seq_len := "np.full(shape, total // batch)"
gen b_start_loc := "np.arange(batch) * (total // batch)"

instance setup_h128 { batch = 2, total = 20, H = 4, HKV = 4, Lk = 128, BD = 128, maxLen = 12, sm_scale = 0.088388347648318432714376058356720022857189178466796875, causal = true, kv_group_num = 1, sqt = 512, sqh = 128, skt = 512, skh = 128, svt = 512, svh = 128, sot = 512, soh = 128 }
  "the host's test case (4 heads, head dim 128)"
instance setup_h96 { batch = 2, total = 20, H = 4, HKV = 4, Lk = 96, BD = 128, maxLen = 12, sm_scale = 0.10206207261596576818529769070664769969880580902099609375, causal = true, kv_group_num = 1, sqt = 384, sqh = 96, skt = 384, skh = 96, svt = 384, svh = 96, sot = 384, soh = 96 }
  "the host's test case (head dim 96)"
instance setup_h80 { batch = 2, total = 20, H = 4, HKV = 4, Lk = 80, BD = 128, maxLen = 12, sm_scale = 0.11180339887498948192590120243039564229547977447509765625, causal = true, kv_group_num = 1, sqt = 320, sqh = 80, skt = 320, skh = 80, svt = 320, svh = 80, sot = 320, soh = 80 }
  "the host's test case (head dim 80)"
instance setup_h13 { batch = 2, total = 20, H = 4, HKV = 4, Lk = 13, BD = 16, maxLen = 12, sm_scale = 0.27735009811261457368658511768444441258907318115234375, causal = true, kv_group_num = 1, sqt = 52, sqh = 13, skt = 52, skh = 13, svt = 52, svh = 13, sot = 52, soh = 13 }
  "the host's test case (head dim 13)"
instance setup_llama { batch = 5, total = 1385, H = 32, HKV = 8, Lk = 128, BD = 128, maxLen = 1000, sm_scale = 0.088388347648318432714376058356720022857189178466796875, causal = true, kv_group_num = 4, sqt = 4096, sqh = 128, skt = 1024, skh = 128, svt = 1024, svh = 128, sot = 4096, soh = 128 }
  "Llama-3-8B's heads, five prompts"
instance setup_qwen { batch = 3, total = 2306, H = 28, HKV = 4, Lk = 128, BD = 128, maxLen = 2048, sm_scale = 0.088388347648318432714376058356720022857189178466796875, causal = true, kv_group_num = 7, sqt = 3584, sqh = 128, skt = 512, skh = 128, svt = 512, svh = 128, sot = 3584, soh = 128 }
  "Qwen2.5-7B's heads, three prompts"
instance setup_vision { batch = 3, total = 1089, H = 16, HKV = 16, Lk = 80, BD = 128, maxLen = 1024, sm_scale = 0.11180339887498948192590120243039564229547977447509765625, causal = true, kv_group_num = 1, sqt = 1280, sqh = 80, skt = 1280, skh = 80, svt = 1280, svh = 80, sot = 1280, soh = 80 }
  "a vision encoder's shapes, causal"
instance setup_h64 { batch = 2, total = 813, H = 8, HKV = 1, Lk = 64, BD = 64, maxLen = 513, sm_scale = 0.125, causal = true, kv_group_num = 8, sqt = 512, sqh = 64, skt = 64, skh = 64, svt = 64, svh = 64, sot = 512, soh = 64 }
  "head dim 64, one key/value head"
instance setup_large { batch = 2, total = 16384, H = 64, HKV = 8, Lk = 128, BD = 128, maxLen = 8192, sm_scale = 0.088388347648318432714376058356720022857189178466796875, causal = true, kv_group_num = 8, sqt = 8192, sqh = 128, skt = 1024, skh = 128, svt = 1024, svh = 128, sot = 8192, soh = 128 }
  "64 heads with 8 KV heads, two prompts of 8192"
instance setup_fused { batch = 5, total = 1385, H = 32, HKV = 8, Lk = 128, BD = 128, maxLen = 1000, sm_scale = 0.088388347648318432714376058356720022857189178466796875, causal = true, kv_group_num = 4, sqt = 6144, sqh = 128, skt = 6144, skh = 128, svt = 6144, svh = 128, sot = 4096, soh = 128 }
  "Llama-3-8B's heads on a fused `qkv` projection: q, k, v are views of one [total, 6144] tensor; o = empty_like(q) is contiguous"
instance setup_vit_full { batch = 1, total = 5476, H = 16, HKV = 16, Lk = 80, BD = 128, maxLen = 5476, sm_scale = 0.11180339887498948192590120243039564229547977447509765625, causal = false, kv_group_num = 1, sqt = 3840, sqh = 80, skt = 3840, skh = 80, svt = 3840, svh = 80, sot = 1280, soh = 80 }
  "a vision encoder, full attention (Qwen2.5-VL), fused qkv views"
instance setup_vit_window { batch = 100, total = 5476, H = 16, HKV = 16, Lk = 80, BD = 128, maxLen = 64, sm_scale = 0.11180339887498948192590120243039564229547977447509765625, causal = false, kv_group_num = 1, sqt = 3840, sqh = 80, skt = 3840, skh = 80, svt = 3840, svh = 80, sot = 1280, soh = 80 }
  "window attention: 100 windows"
instance setup_vit_max { batch = 1, total = 65536, H = 16, HKV = 16, Lk = 80, BD = 128, maxLen = 65536, sm_scale = 0.11180339887498948192590120243039564229547977447509765625, causal = false, kv_group_num = 1, sqt = 3840, sqh = 80, skt = 3840, skh = 80, svt = 3840, svh = 80, sot = 1280, soh = 80 }
  "the largest image"
instance setup_vit_max_tp8 { batch = 1, total = 65536, H = 2, HKV = 2, Lk = 80, BD = 128, maxLen = 65536, sm_scale = 0.11180339887498948192590120243039564229547977447509765625, causal = false, kv_group_num = 1, sqt = 480, sqh = 80, skt = 480, skh = 80, svt = 480, svh = 80, sot = 160, soh = 80 }
  "the largest image at tensor parallel 8"
instance setup_vit_video { batch = 16, total = 49152, H = 16, HKV = 16, Lk = 80, BD = 128, maxLen = 3072, sm_scale = 0.11180339887498948192590120243039564229547977447509765625, causal = false, kv_group_num = 1, sqt = 3840, sqh = 80, skt = 3840, skh = 80, svt = 3840, svh = 80, sot = 1280, soh = 80 }
  "a video: 16 frames"
instance setup_vit_qwen3 { batch = 2, total = 5120, H = 16, HKV = 16, Lk = 72, BD = 128, maxLen = 4096, sm_scale = 0.11785113019775793341548109083305462263524532318115234375, causal = false, kv_group_num = 1, sqt = 3456, sqh = 72, skt = 3456, skh = 72, svt = 3456, svh = 72, sot = 1152, soh = 72 }
  "Qwen3-VL (head dim 72)"
instance setup_vit_mimo { batch = 2, total = 5120, H = 32, HKV = 8, Lk = 64, BD = 64, maxLen = 4096, sm_scale = 0.125, causal = false, kv_group_num = 4, sqt = 3072, sqh = 64, skt = 3072, skh = 64, svt = 3072, svh = 64, sot = 2048, soh = 64 }
  "MiMo-VL (32 heads, 8 KV heads, head dim 64)"
instance setup_vit_scale1 { batch = 2, total = 1280, H = 16, HKV = 16, Lk = 64, BD = 64, maxLen = 1024, sm_scale = 1.0, causal = false, kv_group_num = 1, sqt = 1024, sqh = 64, skt = 1024, skh = 64, svt = 1024, svh = 64, sot = 1024, soh = 64 }
  "`sm_scale = 1.0`, non-causal, contiguous"

witness setup_h13
```
