import TVA

/-!
# `extend_attn_bf16`: extend attention over a paged KV cache, SGLang

The kernel is `_fwd_kernel` of `source/extend_attention.py` (lines 99–638); it reads the
module-level names `triton` and `tl` (lines 89–90), and names the helper `tanh` (lines 93–96) only
in branches the covered launches do not visit. The host `extend_attention_fwd` (lines 687–857)
launches it on `bfloat16` `q_extend` (`[total_extend_tokens, num_heads, head_dim]`), `k_extend`,
`v_extend` (`[total_extend_tokens, num_kv_heads, head_dim]`), the KV cache `k_buffer`, `v_buffer`
(`[num_slots, num_kv_heads, head_dim]`), `qo_indptr` (`int64` for an extend batch, `int32` for a
target verification), the `int32` `kv_indptr` (both `[batch + 1]`) and the `int64` `kv_indices`,
with a target verification's tree mask (`custom_mask`, `bool`, and `mask_indptr`, `int64`) or
none, with a layer's sliding window (`SLIDING_WINDOW_SIZE > 0`, and `window_kv_offsets`, `int64`)
or none, and writes `o_extend = torch.empty_like(q_extend)`, on the grid
`(batch, num_heads, cdiv(max_len_extend, BLOCK_M))`, with the H200's block sizes (`BLOCK_M = 128`
for head dims up to 128, `64` up to 256; `BLOCK_N = BLOCK_N_PREFIX = 64`),
`BLOCK_DMODEL = BLOCK_DV = next_power_of_2(head_dim)` and the other flags of SGLang's Triton
backend (`SETUP.md`). Each program computes one block of `BLOCK_M` new tokens of one request and
one head: an online softmax over the request's cached prefix (through `kv_indices`), then over
its new tokens (causal, or the tree mask), each optionally limited to the window.

What is claimed: every covered launch ends normally; every output element
`o_extend[qo_indptr[b] + i, h, e]` is a finite `bfloat16` within
`tolRel · attnAbs + tolAbs(Σ|v|)` of the exact attention `attnRef` over the positions the row
attends (its prefix, then its new tokens up to itself or as the tree mask allows, within the
window), computed from the initial inputs; every other byte is unchanged. `tolRel` grows with the
row's loop trips and its score bound `Xrow`.

The conditions: the grid is within CUDA's limits; `num_kv_heads` divides `num_heads`; the head
dimension is at most `256`, not `192`, with the H200's block sizes; at most `8192` requests, `2^22`
new tokens, `max_len_extend ≤ 2^18` (`≤ 2^12` with the tree mask), a window of at most `2^18`;
`sm_scale` in `[2^-64, 2^64]`; the strides and the kernel's `int32` offsets do not overflow; the
buffers hold their tensors and the output is fresh. The requests are well formed (at most `2^18`
positions each, every prefix slot in the cache), the tree mask lets each new token attend itself
and no later one, every input value is a finite `bfloat16`, every value `|v| ≤ 2^100`, and every
attended score magnitude is at most `2^12`.

The tolerances rest on the device facts for `tl.dot` of `bfloat16` operands, `tl.exp` and `/` on
`float32` (`Device`).
-/

namespace Claims.ExtendAttn

open TVA

/-- The double `1.0`, the host's `k_scale` and `v_scale` (Python `float`s, lines 723–724). -/
def one64 : F64 := FloatV.ofPat 0x3FF0000000000000

/-- `BLOCK_N = BLOCK_N_PREFIX = 64`, the H200's choice for head dims up to 256 (lines 663–669;
`FP8_BLOCK_N` is not used: `USE_FP8_PREFIX = USE_FP8_EXTEND = False`, lines 758–764). -/
def BN : Nat := 64

/-- The element type of `qo_indptr`: `int32` (`qo32 = true`) or `int64`. -/
def qoD : Bool → DType
  | true => .i32
  | false => .i64

<<translation>>

namespace Claims.ExtendAttn

open TVA

/-! ## The conditions -/

/-- What the host chooses: one launch of `_fwd_kernel` through `extend_attention_fwd(q_extend,
k_extend, v_extend, k_buffer, v_buffer, qo_indptr, kv_indptr, kv_indices, max_len_extend,
sm_scale, custom_mask, mask_indptr, sliding_window_size, window_kv_offsets)`. Each tensor is its
storage (`Buf`) and its own strides in elements, the last dimension contiguous. -/
structure Inst where
  /-- `USE_CUSTOM_MASK` (`custom_mask` given): a target verification, whose `qo_indptr` the
  backend builds as `int32`; without it an extend batch, with an `int64` `qo_indptr`. -/
  cm : Bool
  /-- `SLIDING_WINDOW_SIZE` when the layer has a sliding window (`> 0`); `0` for the host's `-1`
  (no window). -/
  sw : Nat
  /-- `qo_indptr.shape[0] - 1`: the grid's `x`. -/
  batch : Nat
  /-- `q_extend.shape[0]` (`= k_extend.shape[0] = v_extend.shape[0]`): the new tokens. -/
  T : Nat
  /-- `k_buffer.shape[0]` (`= v_buffer.shape[0]`): the cache's slots. -/
  S : Nat
  /-- `kv_indices.shape[0]`. -/
  NI : Nat
  /-- `custom_mask.shape[0]` (with the custom mask). -/
  NM : Nat
  /-- `q_extend.shape[1]`: `num_heads`, the grid's `y`. -/
  H : Nat
  /-- `k_extend.shape[1]` (`= v_extend`, `k_buffer`, `v_buffer`): `num_kv_heads`. -/
  HKV : Nat
  /-- The head dimension `Lq = Lk = Lv` (the last dimension of every tensor). -/
  D : Nat
  /-- `BLOCK_DMODEL = BLOCK_DV = triton.next_power_of_2(D)`. -/
  BD : Nat
  /-- `BLOCK_M`. -/
  BM : Nat
  /-- `max_len_extend`. -/
  maxExt : Nat
  /-- `sm_scale`, the Python `float` (a double; by default `1/sqrt(Lq)`, line 744). -/
  sm_scale : F64
  /-- `q_extend.stride(0)`, `.stride(1)`. -/
  sqt : Nat
  sqh : Nat
  /-- `k_extend.stride(0)`, `.stride(1)`. -/
  skt : Nat
  skh : Nat
  /-- `v_extend.stride(0)`, `.stride(1)`. -/
  svt : Nat
  svh : Nat
  /-- `o_extend.stride(0)`, `.stride(1)`. -/
  sot : Nat
  soh : Nat
  /-- `k_buffer.stride(0)`, `.stride(1)` (`_extract_kv_strides`). -/
  sbkt : Nat
  sbkh : Nat
  /-- `v_buffer.stride(0)`, `.stride(1)`. -/
  sbvt : Nat
  sbvh : Nat
  /-- The storages of `q_extend`, `k_extend`, `v_extend`, `o_extend`, `k_buffer`, `v_buffer`. -/
  q : Buf .bf16
  k : Buf .bf16
  v : Buf .bf16
  o : Buf .bf16
  kb : Buf .bf16
  vb : Buf .bf16
  /-- The storages of `qo_indptr` (`int32` with the custom mask, else `int64`), `kv_indptr`,
  `kv_indices`. -/
  qo : Buf (qoD cm)
  kvp : Buf .i32
  kvi : Buf .i64
  /-- The storages of `custom_mask` (`bool`), `mask_indptr` and `window_kv_offsets` (`int64`),
  read only with the custom mask (`window_kv_offsets` only with a window too). -/
  cmask : Buf .i1
  mip : Buf .i64
  wko : Buf .i64

/-- Element `[t, h, e]` of `q_extend`, by its own strides. -/
def qIdx (d : Inst) (t h e : Nat) : Nat := t * d.sqt + h * d.sqh + e
/-- Element `[t, g, e]` of `k_extend`. -/
def kIdx (d : Inst) (t g e : Nat) : Nat := t * d.skt + g * d.skh + e
/-- Element `[t, g, e]` of `v_extend`. -/
def vIdx (d : Inst) (t g e : Nat) : Nat := t * d.svt + g * d.svh + e
/-- Element `[t, h, e]` of `o_extend`. -/
def oIdx (d : Inst) (t h e : Nat) : Nat := t * d.sot + h * d.soh + e
/-- Element `[s, g, e]` of `k_buffer`. -/
def kbIdx (d : Inst) (s g e : Nat) : Nat := s * d.sbkt + g * d.sbkh + e
/-- Element `[s, g, e]` of `v_buffer`. -/
def vbIdx (d : Inst) (s g e : Nat) : Nat := s * d.sbvt + g * d.sbvh + e

/-- `kv_group_num = num_heads // num_kv_heads` (line 746). -/
def kvg (d : Inst) : Nat := d.H / d.HKV

/-- The key/value head of query head `h`: `h // kv_group_num` (the reference's
`repeat_interleave(group)`). -/
def kvh (d : Inst) (h : Nat) : Nat := h / kvg d

/-- The number of query blocks, `cdiv(max_len_extend, BLOCK_M)` (line 771). -/
def nBlocks (d : Inst) : Nat := (d.maxExt + d.BM - 1) / d.BM

/-- The instances covered. -/
structure Inst.ok (d : Inst) : Prop where
  /-- The grid `(batch, num_heads, cdiv(max_len_extend, BLOCK_M))` within CUDA's limits and fewer
  than `2^31` programs (`Launch.Valid`). -/
  batch_lt : d.batch < 2 ^ 31
  H_lt : d.H < 2 ^ 16
  nb_lt : nBlocks d < 2 ^ 16
  grid_lt : d.batch * d.H * nBlocks d < 2 ^ 31
  /-- `num_kv_heads ≥ 1` divides `num_heads` (SETUP.md). -/
  kv_pos : 0 < d.HKV
  kv_dvd : d.HKV ∣ d.H
  /-- The head dimension: `1 ≤ D`, `D ≠ 192`, and `BLOCK_DMODEL` a power of two with
  `D ≤ BLOCK_DMODEL ≤ 256` (`next_power_of_2(D)` for `D ≤ 256` other than `192`; SETUP.md's head
  dims are 13 to 256). -/
  D_pos : 0 < d.D
  /-- `D ≠ 192`: at `Lq = 192` the host launches with `BLOCK_DMODEL = 128`, `BLOCK_DPE = 64`
  (lines 653–655), the RoPE split this claim does not describe (README, Exclusions). -/
  D_ne : d.D ≠ 192
  bd_pow2 : ∃ a, d.BD = 2 ^ a
  D_le : d.D ≤ d.BD
  bd_le : d.BD ≤ 256
  /-- `BLOCK_M`, the H200's choice (lines 664–669): `128` for head dims up to `128`, else `64`. -/
  bm : d.BM = if d.D ≤ 128 then 128 else 64
  /-- `max_len_extend ≤ 2^18`; with the custom mask (target verification's draft tokens per
  request) `≤ 2^12`. -/
  maxExt_le : d.maxExt ≤ 2 ^ 18
  cm_maxExt : d.cm = true → d.maxExt ≤ 2 ^ 12
  /-- `q_extend.shape[0]`, the new tokens of the batch, is a context length: at most `2^22`
  tokens. -/
  T_le : d.T ≤ 2 ^ 22
  /-- `qo_indptr.shape[0] - 1`, the number of requests, is a batch size: at most `8192`. -/
  batch_le : d.batch ≤ 8192
  /-- A window of at most `2^18` positions (`SLIDING_WINDOW_SIZE`, an `int32` constant). -/
  sw_le : d.sw ≤ 2 ^ 18
  /-- `sm_scale` is a finite double in `[2^-64, 2^64]` (by default `1/sqrt(D) ∈ [1/16, 1]`). -/
  scale : d.sm_scale.isFinite = true ∧ (1 / 2 ^ 64 : ℚ) ≤ d.sm_scale.toRat ∧
    d.sm_scale.toRat ≤ 2 ^ 64
  /-- The twelve strides are `int32` arguments. -/
  strides_lt : d.sqt < 2 ^ 31 ∧ d.sqh < 2 ^ 31 ∧ d.skt < 2 ^ 31 ∧ d.skh < 2 ^ 31 ∧
    d.svt < 2 ^ 31 ∧ d.svh < 2 ^ 31 ∧ d.sot < 2 ^ 31 ∧ d.soh < 2 ^ 31 ∧
    d.sbkt < 2 ^ 31 ∧ d.sbkh < 2 ^ 31 ∧ d.sbvt < 2 ^ 31 ∧ d.sbvh < 2 ^ 31
  /-- **A limit of the kernel**: its `int32` products `cur_head * stride_qh`,
  `cur_kv_head * stride_kh`, … (lines 241, 317, 412, 513, 577, 623) do not wrap. -/
  heads_i32 : (d.H - 1) * d.sqh < 2 ^ 31 ∧ (d.HKV - 1) * d.skh < 2 ^ 31 ∧
    (d.HKV - 1) * d.svh < 2 ^ 31 ∧ (d.H - 1) * d.soh < 2 ^ 31 ∧
    (d.HKV - 1) * d.sbkh < 2 ^ 31 ∧ (d.HKV - 1) * d.sbvh < 2 ^ 31
  /-- **A limit of the kernel with an `int32` `qo_indptr`** (the custom mask): the element
  offsets of `q_extend`, `k_extend`, `v_extend`, `o_extend` (lines 238–243, 511–515, 575–579,
  620–625) are then `int32` and do not wrap. -/
  cm_i32 : d.cm = true → 0 < d.T →
    (d.T - 1) * d.sqt + (d.H - 1) * d.sqh + d.D ≤ 2 ^ 31 ∧
    (d.T - 1) * d.skt + (d.HKV - 1) * d.skh + d.D ≤ 2 ^ 31 ∧
    (d.T - 1) * d.svt + (d.HKV - 1) * d.svh + d.D ≤ 2 ^ 31 ∧
    (d.T - 1) * d.sot + (d.H - 1) * d.soh + d.D ≤ 2 ^ 31
  /-- Each storage holds its tensor's last element. -/
  q_len : 0 < d.T → (d.T - 1) * d.sqt + (d.H - 1) * d.sqh + d.D ≤ d.q.len
  k_len : 0 < d.T → (d.T - 1) * d.skt + (d.HKV - 1) * d.skh + d.D ≤ d.k.len
  v_len : 0 < d.T → (d.T - 1) * d.svt + (d.HKV - 1) * d.svh + d.D ≤ d.v.len
  o_len : 0 < d.T → (d.T - 1) * d.sot + (d.H - 1) * d.soh + d.D ≤ d.o.len
  kb_len : 0 < d.S → (d.S - 1) * d.sbkt + (d.HKV - 1) * d.sbkh + d.D ≤ d.kb.len
  vb_len : 0 < d.S → (d.S - 1) * d.sbvt + (d.HKV - 1) * d.sbvh + d.D ≤ d.vb.len
  qo_len : d.batch + 1 ≤ d.qo.len
  kvp_len : d.batch + 1 ≤ d.kvp.len
  kvi_len : d.NI ≤ d.kvi.len
  cmask_len : d.cm = true → d.NM ≤ d.cmask.len
  mip_len : d.cm = true → d.batch + 1 ≤ d.mip.len
  wko_len : d.cm = true → 0 < d.sw → d.batch ≤ d.wko.len
  /-- `o_extend`'s elements are distinct: it is row-major in one order or the other
  (`torch.empty_like(q_extend)`: `q_extend`'s strides when it is dense, else contiguous). -/
  o_layout : (d.D ≤ d.soh ∧ d.H * d.soh ≤ d.sot) ∨ (d.D ≤ d.sot ∧ d.T * d.sot ≤ d.soh)
  /-- `o_extend` shares no byte with the inputs (a fresh allocation, line 736). -/
  disj : Disjoint d.o.bytes d.q.bytes ∧ Disjoint d.o.bytes d.k.bytes ∧
    Disjoint d.o.bytes d.v.bytes ∧ Disjoint d.o.bytes d.kb.bytes ∧
    Disjoint d.o.bytes d.vb.bytes ∧ Disjoint d.o.bytes d.qo.bytes ∧
    Disjoint d.o.bytes d.kvp.bytes ∧ Disjoint d.o.bytes d.kvi.bytes ∧
    (d.cm = true → Disjoint d.o.bytes d.cmask.bytes ∧ Disjoint d.o.bytes d.mip.bytes ∧
      (0 < d.sw → Disjoint d.o.bytes d.wko.bytes))

/-- The model of record: the machine translation of the kernel (`Translated`) at the instance's arguments. -/
def model (d : Inst) : Kernel :=
  Translated.Claims.ExtendAttn.fwd_kernel d.cm d.cm d.sw (d.q.ptr 0) (d.k.ptr 0) (d.v.ptr 0) (d.o.ptr 0) (d.kb.ptr 0)
    (d.vb.ptr 0) (d.qo.ptr 0) (d.kvp.ptr 0) (d.kvi.ptr 0) (d.cmask.ptr 0) (d.mip.ptr 0)
    (d.wko.ptr 0)
    (FloatV.hostF32 d.sm_scale) (FloatV.hostF32 one64) (FloatV.hostF32 one64) (IntV.ofNat (kvg d))
    (IntV.ofNat d.sqt) (IntV.ofNat d.sqh) (IntV.ofNat d.skt) (IntV.ofNat d.skh)
    (IntV.ofNat d.svt) (IntV.ofNat d.svh) (IntV.ofNat d.sot) (IntV.ofNat d.soh)
    (IntV.ofNat d.sbkt) (IntV.ofNat d.sbkh) (IntV.ofNat d.sbvt) (IntV.ofNat d.sbvh)
    d.D d.D d.BD d.BD d.BM BN BN

/-- Where the model of record is Triton's program: the translation's range assumptions at the instance's arguments (`translation_ok`: every covered launch). -/
def modelOk (d : Inst) : Prop :=
  Translated.Claims.ExtendAttn.fwd_kernel_ok d.cm d.cm d.sw (d.q.ptr 0) (d.k.ptr 0) (d.v.ptr 0) (d.o.ptr 0) (d.kb.ptr 0)
    (d.vb.ptr 0) (d.qo.ptr 0) (d.kvp.ptr 0) (d.kvi.ptr 0) (d.cmask.ptr 0) (d.mip.ptr 0)
    (d.wko.ptr 0)
    (FloatV.hostF32 d.sm_scale) (FloatV.hostF32 one64) (FloatV.hostF32 one64) (IntV.ofNat (kvg d))
    (IntV.ofNat d.sqt) (IntV.ofNat d.sqh) (IntV.ofNat d.skt) (IntV.ofNat d.skh)
    (IntV.ofNat d.svt) (IntV.ofNat d.svh) (IntV.ofNat d.sot) (IntV.ofNat d.soh)
    (IntV.ofNat d.sbkt) (IntV.ofNat d.sbkh) (IntV.ofNat d.sbvt) (IntV.ofNat d.sbvh)
    d.D d.D d.BD d.BD d.BM BN BN

/-- The host's launch (line 771): the grid `(batch, num_heads, cdiv(max_len_extend, BLOCK_M))`;
the source's block shapes (`[BM]`: `offs_m`, `mask_m`, `deno`, `e_max`, …; `[BD]`: `offs_d`,
`offs_dv`; `[64]`: `offs_n`, `offs_n_prefix`, `mask_n`, `offs_kv_loc`; `[BM, BD]`: `q`, `acc`,
`offs_o`; `[BD, 64]`: `k`; `[BM, 64]`: `qk`, `p`, the masks; `[64, BD]`: `v`; and the expanded
`[BM, 1]`, `[1, BD]`, `[1, 64]`, `[BD, 1]`, `[64, 1]`); `enable_fp_fusion` Triton's default
(`true`); `num_ctas = 1`, no `launch_pdl`, `debug = false`. `num_warps` and `num_stages = 1`
change no meaning. -/
def launch (d : Inst) : Launch :=
  { grid := ![d.batch, d.H, nBlocks d], fusion := true,
    blocks := [[d.BM], [d.BD], [BN], [d.BM, d.BD], [d.BD, BN], [d.BM, BN], [BN, d.BD],
      [d.BM, 1], [1, d.BD], [1, BN], [d.BD, 1], [BN, 1]] }

/-- The `bfloat16` value at element `i` of a buffer, if present. -/
def rdB (m : Mem) (b : Buf .bf16) (i : Nat) : Option BF16 := m.read .bf16 (b.ptr (i : Int)).addr

/-- Element `i` of a `bfloat16` buffer as a rational (`0` when absent). -/
def valB (m : Mem) (b : Buf .bf16) (i : Nat) : ℚ :=
  match rdB m b i with
  | some x => x.toRat
  | none => 0

/-- Element `i` of a `bfloat16` buffer is a finite value. -/
def finB (m : Mem) (b : Buf .bf16) (i : Nat) : Prop :=
  ∃ x : BF16, rdB m b i = some x ∧ x.isFinite = true

/-- Element `i` of an `int64` buffer as an integer (`0` when absent). -/
def val64 (m : Mem) (b : Buf .i64) (i : Nat) : Int :=
  match m.read .i64 (b.ptr (i : Int)).addr with
  | some x => x.toInt
  | none => 0

/-- Element `i` of an `int32` buffer as an integer (`0` when absent). -/
def val32 (m : Mem) (b : Buf .i32) (i : Nat) : Int :=
  match m.read .i32 (b.ptr (i : Int)).addr with
  | some x => x.toInt
  | none => 0

/-- An element of `qo_indptr`'s type as an integer. -/
def qoInt : (qo32 : Bool) → (qoD qo32).Val → Int
  | true, x => x.toInt
  | false, x => x.toInt

/-- Element `i` of `qo_indptr` (`int32` with the custom mask, else `int64`) as an integer, if
present. -/
def readQo (d : Inst) (m : Mem) (i : Nat) : Option Int :=
  (m.read (qoD d.cm) (d.qo.ptr (i : Int)).addr).map (qoInt d.cm)

/-- Element `i` of `qo_indptr` as an integer (`0` when absent). -/
def valQo (d : Inst) (m : Mem) (i : Nat) : Int := (readQo d m i).getD 0

/-- Request `b`'s first new token, `qo_indptr[b]`. -/
def qsOf (d : Inst) (m : Mem) (b : Nat) : Nat := (valQo d m b).toNat
/-- Request `b`'s number of new tokens, `qo_indptr[b + 1] - qo_indptr[b]`. -/
def extOf (d : Inst) (m : Mem) (b : Nat) : Nat := (valQo d m (b + 1) - valQo d m b).toNat
/-- Where request `b`'s prefix slots start in `kv_indices`, `kv_indptr[b]`. -/
def ksOf (d : Inst) (m : Mem) (b : Nat) : Nat := (val32 m d.kvp b).toNat
/-- Request `b`'s prefix length, `kv_indptr[b + 1] - kv_indptr[b]`. -/
def preOf (d : Inst) (m : Mem) (b : Nat) : Nat := (val32 m d.kvp (b + 1) - val32 m d.kvp b).toNat
/-- The cache slot of request `b`'s prefix token `j`, `kv_indices[kv_indptr[b] + j]`. -/
def slotOf (d : Inst) (m : Mem) (b j : Nat) : Nat := (val64 m d.kvi (ksOf d m b + j)).toNat

/-- Where request `b`'s block of the custom mask starts, `mask_indptr[b]`. -/
def mStart (d : Inst) (m : Mem) (b : Nat) : Nat := (val64 m d.mip b).toNat

/-- Request `b`'s window offset: `window_kv_offsets[b]` with a window, else `0` (the kernel's
`window_kv_offset = 0`). -/
def wOff (d : Inst) (m : Mem) (b : Nat) : Nat :=
  if 0 < d.sw then (val64 m d.wko b).toNat else 0

/-- The element of `custom_mask` for new token `i` of request `b` and its new token `j`: request
`b`'s block is row-major, `ext_b` rows of `pre_b + ext_b + wOff` (the window's offset, then the
prefix, then the new tokens). -/
def maskIdx (d : Inst) (m : Mem) (b i j : Nat) : Nat :=
  mStart d m b + i * (preOf d m b + extOf d m b + wOff d m b) + wOff d m b + preOf d m b + j

/-- That element (a `bool`; `false` when absent). -/
def maskBit (d : Inst) (m : Mem) (b i j : Nat) : Bool :=
  (m.read .i1 (d.cmask.ptr (maskIdx d m b i j : Int)).addr).getD false

/-- `sm_scale` as a real. -/
noncomputable def sig (d : Inst) : ℝ := (d.sm_scale.toRat : ℝ)

/-- Component `e` of the query of new token `i` of request `b`, head `h`. -/
def qv (d : Inst) (m : Mem) (b h i e : Nat) : ℚ := valB m d.q (qIdx d (qsOf d m b + i) h e)

/-- Component `e` of the key at sequence position `j` of request `b`, for query head `h`: the
cached prefix token `j` (`j < pre_b`, through `kv_indices`), or the new token `j − pre_b`. -/
def keyK (d : Inst) (m : Mem) (b h j e : Nat) : ℚ :=
  if j < preOf d m b then valB m d.kb (kbIdx d (slotOf d m b j) (kvh d h) e)
  else valB m d.k (kIdx d (qsOf d m b + (j - preOf d m b)) (kvh d h) e)

/-- Component `e` of the value at sequence position `j` of request `b`, for query head `h`. -/
def keyV (d : Inst) (m : Mem) (b h j e : Nat) : ℚ :=
  if j < preOf d m b then valB m d.vb (vbIdx d (slotOf d m b j) (kvh d h) e)
  else valB m d.v (vIdx d (qsOf d m b + (j - preOf d m b)) (kvh d h) e)

/-- **The exact score** of new token `i` (request `b`, head `h`) against sequence position `j`:
`sm_scale · Σ_e q·k`. -/
noncomputable def score (d : Inst) (m : Mem) (b h i j : Nat) : ℝ :=
  sig d * ∑ e ∈ Finset.range d.D, ((qv d m b h i e : ℚ) : ℝ) * ((keyK d m b h j e : ℚ) : ℝ)

/-- The score's magnitude, `sm_scale · Σ_e liftMag q · liftMag k` (`Device.liftMag`: a
subnormal counted at `2^-126`), the magnitude `Device.DotBF16`'s error is relative to. It is
at least `|score|`. -/
noncomputable def scoreMag (d : Inst) (m : Mem) (b h i j : Nat) : ℝ :=
  sig d * ∑ e ∈ Finset.range d.D,
    ((Device.liftMag .bf16 (qv d m b h i e) * Device.liftMag .bf16 (keyK d m b h j e) : ℚ) : ℝ)

/-- Whether new token `i` of request `b` attends its sequence position `j`: a prefix position
(`j < pre_b`; the kernel does not read the mask's prefix columns, `SKIP_PREFIX_CUSTOM_MASK`), or
a new token `j − pre_b` that is at most `i` (causal) or, with the custom mask, that its row of the
mask allows; with a window `W = sw > 0`, only if also `pre_b + i ≤ j + W`. -/
def attends (d : Inst) (m : Mem) (b i j : Nat) : Bool :=
  (decide (j < preOf d m b) ||
      (if d.cm then maskBit d m b i (j - preOf d m b) else decide (j ≤ preOf d m b + i))) &&
    (decide (d.sw = 0) || decide (preOf d m b + i ≤ j + d.sw))

/-- The positions new token `i` of request `b` attends, among its `pre_b + ext_b`. -/
def keys (d : Inst) (m : Mem) (b i : Nat) : Finset Nat :=
  (Finset.range (preOf d m b + extOf d m b)).filter fun j => attends d m b i j = true

/-- The row's score bound: the largest `scoreMag` over the positions it attends (and its own
position `pre_b + i`, which it attends on every covered input: `Pre`). -/
noncomputable def Xrow (d : Inst) (m : Mem) (b h i : Nat) : ℝ :=
  (insert (preOf d m b + i) (keys d m b i)).sup' (Finset.insert_nonempty _ _)
    fun j => scoreMag d m b h i j

/-- The requests (SETUP.md): for each `b < batch`, `qo_indptr[b] ≤ qo_indptr[b + 1]` within the
new tokens with at most `max_len_extend` new tokens, `kv_indptr[b] ≤ kv_indptr[b + 1]` within
`kv_indices`, a prefix and new tokens of at most `2^18` positions in all, and every prefix slot
`kv_indices[kv_indptr[b] + j]` (`j < pre_b`) a slot of the cache. -/
def ReqOk (d : Inst) (m : Mem) : Prop :=
  ∀ b, b < d.batch → ∃ (q0 q1 : Int) (k0 k1 : I32),
    readQo d m b = some q0 ∧ readQo d m (b + 1) = some q1 ∧
    m.read .i32 (d.kvp.ptr (b : Int)).addr = some k0 ∧
    m.read .i32 (d.kvp.ptr ((b + 1 : Nat) : Int)).addr = some k1 ∧
    0 ≤ q0 ∧ q0 ≤ q1 ∧ q1 ≤ d.T ∧ q1 - q0 ≤ d.maxExt ∧
    0 ≤ k0.toInt ∧ k0.toInt ≤ k1.toInt ∧ k1.toInt ≤ d.NI ∧
    (k1.toInt - k0.toInt) + (q1 - q0) ≤ 2 ^ 18 ∧
    ∀ j, j < preOf d m b → ∃ s : I64,
      m.read .i64 (d.kvi.ptr ((ksOf d m b + j : Nat) : Int)).addr = some s ∧
        0 ≤ s.toInt ∧ s.toInt < d.S

/-- The custom mask (with `cm`): for each request, `mask_indptr[b] ≥ 0` and, with a window,
`0 ≤ window_kv_offsets[b] ≤ 2^40`, its block within `custom_mask`
(`mask_indptr[b] + ext_b·(pre_b + ext_b + wOff) ≤ NM`), and its tree mask over the new tokens:
each new token attends itself and no later new token (target verification's tree mask: a draft
token sees its ancestors, which come before it). -/
def MaskOk (d : Inst) (m : Mem) : Prop :=
  d.cm = true → ∀ b, b < d.batch →
    (∃ s : I64, m.read .i64 (d.mip.ptr (b : Int)).addr = some s ∧ 0 ≤ s.toInt) ∧
    (0 < d.sw → ∃ w : I64, m.read .i64 (d.wko.ptr (b : Int)).addr = some w ∧
      0 ≤ w.toInt ∧ w.toInt ≤ 2 ^ 40) ∧
    mStart d m b + extOf d m b * (preOf d m b + extOf d m b + wOff d m b) ≤ d.NM ∧
    ∀ i, i < extOf d m b → maskBit d m b i i = true ∧
      ∀ j, i < j → j < extOf d m b → maskBit d m b i j = false

/-- The input values covered: in every request, every query, key and value component of its new
tokens and of its prefix slots is a finite `bfloat16`, every `|v| ≤ 2^100`, and every attended
pair has `scoreMag ≤ 2^12`. -/
def ValsOk (d : Inst) (m : Mem) : Prop :=
  ∀ b, b < d.batch →
    (∀ i h e, i < extOf d m b → h < d.H → e < d.D →
      finB m d.q (qIdx d (qsOf d m b + i) h e)) ∧
    (∀ i g e, i < extOf d m b → g < d.HKV → e < d.D →
      finB m d.k (kIdx d (qsOf d m b + i) g e) ∧ finB m d.v (vIdx d (qsOf d m b + i) g e) ∧
      |valB m d.v (vIdx d (qsOf d m b + i) g e)| ≤ 2 ^ 100) ∧
    (∀ j g e, j < preOf d m b → g < d.HKV → e < d.D →
      finB m d.kb (kbIdx d (slotOf d m b j) g e) ∧ finB m d.vb (vbIdx d (slotOf d m b j) g e) ∧
      |valB m d.vb (vbIdx d (slotOf d m b j) g e)| ≤ 2 ^ 100) ∧
    (∀ h i j, h < d.H → i < extOf d m b → j ∈ keys d m b i → scoreMag d m b h i j ≤ 2 ^ 12)

/-- The inputs covered: the nine buffers are valid (aligned, inside `[0, 2^64)`, every byte
present), and with the custom mask also `custom_mask`, `mask_indptr` and `window_kv_offsets`; the
requests well formed (`ReqOk`), the custom mask a tree mask (`MaskOk`), and their values covered
(`ValsOk`). -/
def Pre (d : Inst) (init : Mem) : Prop :=
  d.q.Valid init ∧ d.k.Valid init ∧ d.v.Valid init ∧ d.o.Valid init ∧ d.kb.Valid init ∧
    d.vb.Valid init ∧ d.qo.Valid init ∧ d.kvp.Valid init ∧ d.kvi.Valid init ∧
    (d.cm = true → d.cmask.Valid init ∧ d.mip.Valid init ∧ (0 < d.sw → d.wko.Valid init)) ∧
    ReqOk d init ∧ MaskOk d init ∧ ValsOk d init

/-! ## The specification -/

/-- **The exact attention** of new token `i` of request `b`, head `h`, component `e`: the
softmax-weighted mean `Σ_j e^{score_j}·v_j / Σ_j e^{score_j}` over the positions it attends. -/
noncomputable def attnRef (d : Inst) (m : Mem) (b h i e : Nat) : ℝ :=
  (∑ j ∈ keys d m b i, Real.exp (score d m b h i j) * ((keyV d m b h j e : ℚ) : ℝ)) /
    ∑ j ∈ keys d m b i, Real.exp (score d m b h i j)

/-- The same weighted mean of `|v|`, the scale of the tolerance (`≥ |attnRef|`). -/
noncomputable def attnAbs (d : Inst) (m : Mem) (b h i e : Nat) : ℝ :=
  (∑ j ∈ keys d m b i, Real.exp (score d m b h i j) * |((keyV d m b h j e : ℚ) : ℝ)|) /
    ∑ j ∈ keys d m b i, Real.exp (score d m b h i j)

/-- `Σ_j |v_j|` over the attended positions, the scale of the absolute floor. -/
noncomputable def vSum (d : Inst) (m : Mem) (b h i e : Nat) : ℝ :=
  ∑ j ∈ keys d m b i, |((keyV d m b h j e : ℚ) : ℝ)|

/-- The prefix trips of request `b`'s programs: `cdiv(pre_b, 64)`. -/
def tripsPre (d : Inst) (m : Mem) (b : Nat) : Nat := (preOf d m b + BN - 1) / BN

/-- The trips over the new tokens of new token `i`'s program:
`cdiv(min(ext_b, (i // BM + 1)·BM), 64)`. -/
def tripsExt (d : Inst) (m : Mem) (b i : Nat) : Nat :=
  (min (extOf d m b) ((i / d.BM + 1) * d.BM) + BN - 1) / BN

/-! ### The tolerances (README, "Tolerances")

`BD = BLOCK_DMODEL`, `Tp` and `Te` the row's prefix and new-token trips (`T = Tp + Te` in all), `X`
the row's score bound. -/

/-- The bound on each computed score's error: the score `tl.dot` (`(BD+2)·2^-22` of `scoreMag`),
the `float32` rounding of `sm_scale`, the products by it (and by `k_scale = 1`), and absolute
floors. -/
noncomputable def dlt (BD : Nat) (X : ℝ) : ℝ := ((BD : ℝ) + 8) * (1 / 2 ^ 22) * X + 1 / 2 ^ 40

/-- The bound on the relative error of each position's coefficient and of the normaliser `deno`:
one `bfloat16` rounding of `p` (`2^-8`), the `float32` roundings and `tl.exp`/`/` errors of each
trip (`2^-20` per trip) and of the row (`8·2^-20`), and `tl.exp`'s error that grows with its
argument (`2^-17·(X + dlt)`). -/
noncomputable def rho (BD T : Nat) (X : ℝ) : ℝ :=
  Real.exp (1 / 2 ^ 8 + ((T : ℝ) + 8) * (1 / 2 ^ 20) + (X + dlt BD X) * (1 / 2 ^ 17)) - 1

/-- The bound on the accumulated `p·v` `tl.dot` errors and the accumulator's roundings, relative
to the coefficients' weighted `|v|`: the prefix stage's dots (zero accumulators) `66·2^-22` once,
its roundings `2·2^-22` per prefix trip, and the new-token stage's `72·2^-22` per trip (`tl.dot`
with the accumulator), compounded. -/
noncomputable def gam (Tp Te : Nat) : ℝ :=
  Real.exp ((66 + 2 * (Tp : ℝ) + 72 * (Te : ℝ)) * (1 / 2 ^ 22)) - 1

/-- The bound on `|acc / deno − attnRef| / attnAbs` before the store. -/
noncomputable def errE (BD Tp Te : Nat) (X : ℝ) : ℝ :=
  Real.exp (2 * dlt BD X) * (rho BD (Tp + Te) X + gam Tp Te * (1 + rho BD (Tp + Te) X)) /
      (1 - rho BD (Tp + Te) X) +
    (Real.exp (2 * dlt BD X) - 1)

/-- **The output's tolerance relative to `attnAbs`**: the store's `bfloat16` rounding and
`errE`. -/
noncomputable def tolRel (BD Tp Te : Nat) (X : ℝ) : ℝ :=
  1 / 2 ^ 8 + (1 + 1 / 2 ^ 8) * errE BD Tp Te X

/-- **The output's absolute floor**: `2^-80·(1 + Σ|v|)` (subnormal and absolute terms). -/
noncomputable def tolAbs (vs : ℝ) : ℝ := (1 / 2 ^ 80) * (1 + vs)

/-- The elements of `o_extend` the launch writes: every new token of every request, every head,
every component. -/
def outElems (d : Inst) (m : Mem) : Set Nat :=
  {x | ∃ b i h e, b < d.batch ∧ i < extOf d m b ∧ h < d.H ∧ e < d.D ∧
    x = oIdx d (qsOf d m b + i) h e}

/-- What the launch leaves: every `o_extend[qo_indptr[b] + i, h, e]` (`b < batch`, `i < ext_b`,
`h < num_heads`, `e < D`) is a finite `bfloat16` within
`tolRel(BD, tripsPre, tripsExt, Xrow)·attnAbs + tolAbs(Σ|v|)` of the exact attention `attnRef`, over the
initial inputs; every byte outside these elements is unchanged. -/
def Post (d : Inst) (init fin : Mem) : Prop :=
  (∀ b i h e, b < d.batch → i < extOf d init b → h < d.H → e < d.D →
    ∃ c : BF16, rdB fin d.o (oIdx d (qsOf d init b + i) h e) = some c ∧ c.isFinite = true ∧
      |c.toReal - attnRef d init b h i e| ≤
        tolRel d.BD (tripsPre d init b) (tripsExt d init b i) (Xrow d init b h i) *
            attnAbs d init b h i e +
          tolAbs (vSum d init b h i e)) ∧
  ∀ z, z ∉ d.o.elems (outElems d init) → fin z = init z

/-! ## The claim -/

/-- **The claim**: every covered launch of `_fwd_kernel` ends normally with `Post`. -/
def claim : TVA.Claim where
  Inst := Inst
  ok := Inst.ok
  kernel := model
  launch := launch
  Pre := Pre
  Post := Post

/-! ## Not vacuous -/

/-! ## The host's layouts

`canon cm sw batch T S NI NM H HKV D BD BM maxExt sm` is the host's launch for those sizes:
contiguous `q_extend`, `k_extend`, `v_extend` (`[T, H, D]`, `[T, HKV, D]`),
`o_extend = empty_like(q_extend)`, a contiguous cache `k_buffer`, `v_buffer` (`[S, HKV, D]`),
`qo_indptr`, `kv_indptr` of `batch + 1` elements, `kv_indices` of `NI`, `custom_mask` of `NM`,
`mask_indptr` of `batch + 1` and `window_kv_offsets` of `batch`; the twelve storages at `2^40`,
`2·2^40`, …, `12·2^40`. -/

def canon (cm : Bool) (sw batch T S NI NM H HKV D BD BM maxExt : Nat) (sm : F64) : Inst where
  cm := cm
  sw := sw
  batch := batch
  T := T
  S := S
  NI := NI
  NM := NM
  H := H
  HKV := HKV
  D := D
  BD := BD
  BM := BM
  maxExt := maxExt
  sm_scale := sm
  sqt := H * D
  sqh := D
  skt := HKV * D
  skh := D
  svt := HKV * D
  svh := D
  sot := H * D
  soh := D
  sbkt := HKV * D
  sbkh := D
  sbvt := HKV * D
  sbvh := D
  q := ⟨2 ^ 40, T * H * D⟩
  k := ⟨2 * 2 ^ 40, T * HKV * D⟩
  v := ⟨3 * 2 ^ 40, T * HKV * D⟩
  o := ⟨4 * 2 ^ 40, T * H * D⟩
  kb := ⟨5 * 2 ^ 40, S * HKV * D⟩
  vb := ⟨6 * 2 ^ 40, S * HKV * D⟩
  qo := ⟨7 * 2 ^ 40, batch + 1⟩
  kvp := ⟨8 * 2 ^ 40, batch + 1⟩
  kvi := ⟨9 * 2 ^ 40, NI⟩
  cmask := ⟨10 * 2 ^ 40, NM⟩
  mip := ⟨11 * 2 ^ 40, batch + 1⟩
  wko := ⟨12 * 2 ^ 40, batch⟩

/-- Two buffers whose byte ranges do not meet are disjoint. -/
theorem bytes_disj {d1 d2 : DType} (b : Buf d1) (c : Buf d2)
    (h : b.base + b.len * d1.bytes ≤ c.base ∨ c.base + c.len * d2.bytes ≤ b.base) :
    Disjoint b.bytes c.bytes := by
  refine Set.disjoint_left.mpr fun x hx hy => ?_
  simp only [Buf.bytes, Set.mem_ofPred_eq] at hx hy
  omega

/-- The last element of a contiguous `[t, a, l]` tensor. -/
theorem last_idx (t a l : Nat) (ht : 0 < t) (ha : 0 < a) :
    (t - 1) * (a * l) + (a - 1) * l + l = t * a * l := by
  obtain ⟨t', rfl⟩ : ∃ t', t = t' + 1 := ⟨t - 1, by omega⟩
  obtain ⟨a', rfl⟩ : ∃ a', a = a' + 1 := ⟨a - 1, by omega⟩
  simp only [Nat.add_sub_cancel]
  ring

/-- **Every host launch at the code base's sizes is covered**: an extend batch or a target
verification (`cm`), with or without a window of up to `2^18` positions (`sw`), up to `8192`
requests whose grid has fewer than `2^31` programs, `2^20` new tokens, a cache of `2^22` slots, any
number of prefix indices and of mask elements, `1 … 128` heads with any
`num_kv_heads` dividing them, head dims up to `256` other than `192` with the H200's `BLOCK_M`,
`max_len_extend ≤ 2^18` (`≤ 2^12` with the custom mask, whose `T·H·D` is at most `2^31`), and an
`sm_scale` in `[2^-64, 2^64]`. -/
theorem canon_ok (cm : Bool) (sw batch T S NI NM H HKV D BD BM maxExt a : Nat) (sm : F64)
    (hsw : sw ≤ 2 ^ 18) (hb : batch < 2 ^ 31) (hT : T ≤ 2 ^ 20) (hS : S ≤ 2 ^ 22)
    (hH0 : 0 < H) (hH : H ≤ 128) (hkv0 : 0 < HKV) (hkv : HKV ∣ H)
    (hD0 : 0 < D) (hD : D ≤ BD) (hbd : BD = 2 ^ a) (hbd256 : BD ≤ 256)
    (hbm : BM = if D ≤ 128 then 128 else 64) (hm : maxExt ≤ 2 ^ 18)
    (hcm : cm = true → maxExt ≤ 2 ^ 12 ∧ T * H * D ≤ 2 ^ 31)
    (hgrid : batch * H * ((maxExt + BM - 1) / BM) < 2 ^ 31)
    (hsm : sm.isFinite = true ∧ (1 / 2 ^ 64 : ℚ) ≤ sm.toRat ∧ sm.toRat ≤ 2 ^ 64)
    (hD192 : D ≠ 192) (hbat : batch ≤ 8192) :
    (canon cm sw batch T S NI NM H HKV D BD BM maxExt sm).ok := by
  have hkvH : HKV ≤ H := Nat.le_of_dvd hH0 hkv
  have hD256 : D ≤ 256 := le_trans hD hbd256
  have hHD : H * D ≤ 128 * 256 := Nat.mul_le_mul hH hD256
  have hKD : HKV * D ≤ 128 * 256 := Nat.mul_le_mul (le_trans hkvH hH) hD256
  have hH1D : (H - 1) * D ≤ H * D := Nat.mul_le_mul_right _ (Nat.sub_le _ _)
  have hK1D : (HKV - 1) * D ≤ HKV * D := Nat.mul_le_mul_right _ (Nat.sub_le _ _)
  have hq : T * H * D ≤ 2 ^ 20 * 128 * 256 := by
    rw [Nat.mul_assoc, Nat.mul_assoc]; exact Nat.mul_le_mul hT hHD
  have hk : T * HKV * D ≤ 2 ^ 20 * 128 * 256 := by
    rw [Nat.mul_assoc, Nat.mul_assoc]; exact Nat.mul_le_mul hT hKD
  have hkq : T * HKV * D ≤ T * H * D :=
    Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ hkvH)
  have hkb : S * HKV * D ≤ 2 ^ 22 * 128 * 256 := by
    rw [Nat.mul_assoc, Nat.mul_assoc]; exact Nat.mul_le_mul hS hKD
  have hnb : (maxExt + BM - 1) / BM ≤ 4097 := by
    by_cases h : D ≤ 128 <;> simp only [h, ite_true, ite_false] at hbm <;> subst hbm <;> omega
  refine
    { batch_lt := by simp only [canon]; omega
      H_lt := by simp only [canon]; omega
      nb_lt := by simp only [canon, nBlocks]; omega
      grid_lt := by simp only [canon, nBlocks]; omega
      kv_pos := hkv0
      kv_dvd := hkv
      D_pos := hD0
      D_ne := hD192
      bd_pow2 := ⟨a, hbd⟩
      D_le := hD
      bd_le := hbd256
      bm := hbm
      maxExt_le := hm
      cm_maxExt := fun h => (hcm h).1
      T_le := by simp only [canon]; omega
      batch_le := hbat
      sw_le := hsw
      scale := hsm
      strides_lt := by simp only [canon]; omega
      heads_i32 := by simp only [canon]; omega
      cm_i32 := fun h h0 => by
        have h2 := (hcm h).2
        simp only [canon] at h0 ⊢
        rw [last_idx _ _ _ h0 hH0, last_idx _ _ _ h0 hkv0]
        omega
      q_len := fun h0 => by
        simp only [canon] at h0 ⊢; rw [last_idx _ _ _ h0 hH0]
      k_len := fun h0 => by
        simp only [canon] at h0 ⊢; rw [last_idx _ _ _ h0 hkv0]
      v_len := fun h0 => by
        simp only [canon] at h0 ⊢; rw [last_idx _ _ _ h0 hkv0]
      o_len := fun h0 => by
        simp only [canon] at h0 ⊢; rw [last_idx _ _ _ h0 hH0]
      kb_len := fun h0 => by
        simp only [canon] at h0 ⊢; rw [last_idx _ _ _ h0 hkv0]
      vb_len := fun h0 => by
        simp only [canon] at h0 ⊢; rw [last_idx _ _ _ h0 hkv0]
      qo_len := le_rfl
      kvp_len := le_rfl
      kvi_len := le_rfl
      cmask_len := fun _ => le_rfl
      mip_len := fun _ => le_rfl
      wko_len := fun _ _ => le_rfl
      o_layout := Or.inl ⟨le_rfl, le_rfl⟩
      disj := by
        refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, fun _ => ⟨?_, ?_, fun _ => ?_⟩⟩ <;>
          exact bytes_disj _ _ (by simp only [canon, DType.bytes]; omega) }

/-! ## Coverage: the code base's tests (`test_triton_attention_kernels.py:172-325, 533-643`),
SETUP.md's model shapes, sliding-window layers and target verification -/

/-- `1/sqrt(256) = 0.0625`, the host's default `sm_scale` at head dim 256. -/
def sm256 : F64 := FloatV.ofPat 0x3fb0000000000000
/-- `1/sqrt(128)` (the double `0x3fb6a09e667f3bcc`). -/
def sm128 : F64 := FloatV.ofPat 0x3fb6a09e667f3bcc
/-- `1/sqrt(96)`. -/
def sm96 : F64 := FloatV.ofPat 0x3fba20bd700c2c3f
/-- `1/sqrt(80)`. -/
def sm80 : F64 := FloatV.ofPat 0x3fbc9f25c5bfedd9
/-- `1/sqrt(64) = 0.125`. -/
def sm64 : F64 := FloatV.ofPat 0x3fc0000000000000
/-- `1/sqrt(13)`. -/
def sm13 : F64 := FloatV.ofPat 0x3fd1c01aa03be896
/-- `1/sqrt(16) = 0.25`. -/
def sm16 : F64 := FloatV.ofPat 0x3fd0000000000000

theorem sm256_ok : sm256.isFinite = true ∧ (1 / 2 ^ 64 : ℚ) ≤ sm256.toRat ∧ sm256.toRat ≤ 2 ^ 64 :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel⟩
theorem sm128_ok : sm128.isFinite = true ∧ (1 / 2 ^ 64 : ℚ) ≤ sm128.toRat ∧ sm128.toRat ≤ 2 ^ 64 :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel⟩
theorem sm96_ok : sm96.isFinite = true ∧ (1 / 2 ^ 64 : ℚ) ≤ sm96.toRat ∧ sm96.toRat ≤ 2 ^ 64 :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel⟩
theorem sm80_ok : sm80.isFinite = true ∧ (1 / 2 ^ 64 : ℚ) ≤ sm80.toRat ∧ sm80.toRat ≤ 2 ^ 64 :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel⟩
theorem sm64_ok : sm64.isFinite = true ∧ (1 / 2 ^ 64 : ℚ) ≤ sm64.toRat ∧ sm64.toRat ≤ 2 ^ 64 :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel⟩
theorem sm13_ok : sm13.isFinite = true ∧ (1 / 2 ^ 64 : ℚ) ≤ sm13.toRat ∧ sm13.toRat ≤ 2 ^ 64 :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel⟩
theorem sm16_ok : sm16.isFinite = true ∧ (1 / 2 ^ 64 : ℚ) ≤ sm16.toRat ∧ sm16.toRat ≤ 2 ^ 64 :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel⟩

/-- `canon_ok`'s numeric side conditions, discharged by `norm_num`. -/
macro "canon_tac" : tactic => `(tactic| first | norm_num | (intro h; norm_num at h ⊢) | rfl)

/-- The code base's test at its largest draw: 19 requests, 12 heads on 4 KV heads, prefix and
extend lengths up to `6164` each (`T = 19·6164` new tokens, a cache of `2·19·6164` slots,
`19·6164` prefix indices), head dim 256 (`BLOCK_DMODEL = 256`, `BLOCK_M = 64`). -/
def setup_test256 : Inst := canon false 0 19 117116 234232 117116 0 12 4 256 256 64 6164 sm256
theorem setup_test256_ok : setup_test256.ok :=
  canon_ok false 0 19 117116 234232 117116 0 12 4 256 256 64 6164 8 sm256
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) sm256_ok
    (by canon_tac) (by canon_tac)

/-- The same at head dim 128 (`BLOCK_M = 128`). -/
def setup_test128 : Inst := canon false 0 19 117116 234232 117116 0 12 4 128 128 128 6164 sm128
theorem setup_test128_ok : setup_test128.ok :=
  canon_ok false 0 19 117116 234232 117116 0 12 4 128 128 128 6164 7 sm128
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) sm128_ok
    (by canon_tac) (by canon_tac)

/-- The same at head dim 96 (`BLOCK_DMODEL = 128`). -/
def setup_test96 : Inst := canon false 0 19 117116 234232 117116 0 12 4 96 128 128 6164 sm96
theorem setup_test96_ok : setup_test96.ok :=
  canon_ok false 0 19 117116 234232 117116 0 12 4 96 128 128 6164 7 sm96
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) sm96_ok
    (by canon_tac) (by canon_tac)

/-- The same at head dim 80 (`BLOCK_DMODEL = 128`). -/
def setup_test80 : Inst := canon false 0 19 117116 234232 117116 0 12 4 80 128 128 6164 sm80
theorem setup_test80_ok : setup_test80.ok :=
  canon_ok false 0 19 117116 234232 117116 0 12 4 80 128 128 6164 7 sm80
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) sm80_ok
    (by canon_tac) (by canon_tac)

/-- The same at head dim 13 (`BLOCK_DMODEL = 16`). -/
def setup_test13 : Inst := canon false 0 19 117116 234232 117116 0 12 4 13 16 128 6164 sm13
theorem setup_test13_ok : setup_test13.ok :=
  canon_ok false 0 19 117116 234232 117116 0 12 4 13 16 128 6164 4 sm13
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) sm13_ok
    (by canon_tac) (by canon_tac)

/-- Llama-3-8B's heads (32 on 8 KV heads, head dim 128), a chunked-prefill batch of 8 requests,
8192 new tokens, a cache of `2^20` slots. -/
def setup_llama : Inst := canon false 0 8 8192 1048576 1048576 0 32 8 128 128 128 8192 sm128
theorem setup_llama_ok : setup_llama.ok :=
  canon_ok false 0 8 8192 1048576 1048576 0 32 8 128 128 128 8192 7 sm128
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) sm128_ok
    (by canon_tac) (by canon_tac)

/-- Qwen2.5-7B's heads (28 on 4, head dim 128), 4 requests, 16384 new tokens. -/
def setup_qwen : Inst := canon false 0 4 16384 2097152 1048576 0 28 4 128 128 128 16384 sm128
theorem setup_qwen_ok : setup_qwen.ok :=
  canon_ok false 0 4 16384 2097152 1048576 0 28 4 128 128 128 16384 7 sm128
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) sm128_ok
    (by canon_tac) (by canon_tac)

/-- Qwen2.5-0.5B's heads (14 on 2, head dim 64), 64 requests, 4096 new tokens. -/
def setup_h64 : Inst := canon false 0 64 4096 1048576 1048576 0 14 2 64 64 128 512 sm64
theorem setup_h64_ok : setup_h64.ok :=
  canon_ok false 0 64 4096 1048576 1048576 0 14 2 64 64 128 512 6 sm64
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) sm64_ok
    (by canon_tac) (by canon_tac)

/-- Gemma-3-12B's global layers (16 heads on 8, head dim 256), 8 requests, 8192 new tokens. -/
def setup_gemma : Inst := canon false 0 8 8192 1048576 1048576 0 16 8 256 256 64 8192 sm256
theorem setup_gemma_ok : setup_gemma.ok :=
  canon_ok false 0 8 8192 1048576 1048576 0 16 8 256 256 64 8192 8 sm256
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) sm256_ok
    (by canon_tac) (by canon_tac)

/-- One KV head per rank (Llama-3-70B at tensor parallelism 8: 8 heads on 1, head dim 128), 128
requests. -/
def setup_mqa : Inst := canon false 0 128 16384 1048576 1048576 0 8 1 128 128 128 1024 sm128
theorem setup_mqa_ok : setup_mqa.ok :=
  canon_ok false 0 128 16384 1048576 1048576 0 8 1 128 128 128 1024 7 sm128
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) sm128_ok
    (by canon_tac) (by canon_tac)

/-- A 128K context: a prefix of `2^17 − 8192` cached tokens and a chunk of 8192 new ones
(Llama-3-8B's heads). -/
def setup_long : Inst := canon false 0 1 8192 131072 131072 0 32 8 128 128 128 8192 sm128
theorem setup_long_ok : setup_long.ok :=
  canon_ok false 0 1 8192 131072 131072 0 32 8 128 128 128 8192 7 sm128
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) sm128_ok
    (by canon_tac) (by canon_tac)

/-- The longest covered request: a prefix of `2^18 − 8192` cached tokens and a chunk of 8192 new
ones (32 heads on 4, head dim 128: a 256K context of the Qwen3 family). -/
def setup_long256 : Inst := canon false 0 1 8192 262144 262144 0 32 4 128 128 128 8192 sm128
theorem setup_long256_ok : setup_long256.ok :=
  canon_ok false 0 1 8192 262144 262144 0 32 4 128 128 128 8192 7 sm128
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) sm128_ok
    (by canon_tac) (by canon_tac)

/-- The code base's sliding-window test (`test_triton_attention_kernels.py:533-643`) at its largest
draw: window 127, 19 requests, 64 heads on 8, head dim 128, prefix and extend lengths up to
`6164` (the whole prefix passed, the window masking it). -/
def setup_test_swa : Inst := canon false 127 19 117116 234232 117116 0 64 8 128 128 128 6164 sm128
theorem setup_test_swa_ok : setup_test_swa.ok :=
  canon_ok false 127 19 117116 234232 117116 0 64 8 128 128 128 6164 7 sm128
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) sm128_ok
    (by canon_tac) (by canon_tac)

/-- Gemma-3-12B's local layers (window `sliding_window - 1 = 1023`, 16 heads on 8, head dim 256):
8 requests, 8192 new tokens, each request's window prefix (`window_kv_indices`) up to 1023
slots. -/
def setup_gemma_local : Inst := canon false 1023 8 8192 1048576 8184 0 16 8 256 256 64 8192 sm256
theorem setup_gemma_local_ok : setup_gemma_local.ok :=
  canon_ok false 1023 8 8192 1048576 8184 0 16 8 256 256 64 8192 8 sm256
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) sm256_ok
    (by canon_tac) (by canon_tac)

/-- Target verification of Llama-3-8B (32 heads on 8, head dim 128) with EAGLE's 64 draft tokens
per request (`--speculative-num-draft-tokens 64`): 32 requests, `int32` `qo_indptr`, prefixes up
to `2^18 − 64`, a tree mask of up to `2^29` elements. -/
def setup_verify : Inst := canon true 0 32 2048 4194304 4194304 536870912 32 8 128 128 128 64 sm128
theorem setup_verify_ok : setup_verify.ok :=
  canon_ok true 0 32 2048 4194304 4194304 536870912 32 8 128 128 128 64 7 sm128
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) sm128_ok
    (by canon_tac) (by canon_tac)

/-- Target verification of a chain of 3 draft steps (4 tokens per request, EAGLE with top-k 1),
256 requests, Qwen2.5-7B's heads (28 on 4). -/
def setup_verify_chain : Inst := canon true 0 256 1024 4194304 4194304 268435456 28 4 128 128 128 4 sm128
theorem setup_verify_chain_ok : setup_verify_chain.ok :=
  canon_ok true 0 256 1024 4194304 4194304 268435456 28 4 128 128 128 4 7 sm128
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) sm128_ok
    (by canon_tac) (by canon_tac)

/-- Target verification on Gemma-3-12B's local layers: window 1023, 8 draft tokens per request,
16 requests, the windows' offsets in the tree mask. -/
def setup_verify_swa : Inst := canon true 1023 16 128 1048576 16368 67108864 16 8 256 256 64 8 sm256
theorem setup_verify_swa_ok : setup_verify_swa.ok :=
  canon_ok true 1023 16 128 1048576 16368 67108864 16 8 256 256 64 8 8 sm256
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) sm256_ok
    (by canon_tac) (by canon_tac)

/-! ## Satisfiable

One request with no prefix and one new token, one head, head dim 16 (`BLOCK_DMODEL = 16`, the
smallest that compiles: `tl.dot` needs `K ≥ 16`), an empty cache, every input `0`,
`qo_indptr = [0, 1]` and `kv_indptr = [0, 0]`. -/

def satInst : Inst := canon false 0 1 1 0 0 0 1 1 16 16 128 1 sm16

theorem satInst_ok : satInst.ok :=
  canon_ok false 0 1 1 0 0 0 1 1 16 16 128 1 4 sm16
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac)
    (by canon_tac) (by canon_tac) (by canon_tac) (by canon_tac) sm16_ok
    (by canon_tac) (by canon_tac)

/-- Every byte `0`, except the low byte of `qo_indptr[1]`, which is `1`. -/
def satMem : Mem := fun x => if x = 7 * 2 ^ 40 + 8 then some 1 else some 0

theorem satMem_qo0 : readQo satInst satMem 0 = some 0 := by
  decide +kernel

theorem satMem_qo1 : readQo satInst satMem (0 + 1) = some 1 := by
  decide +kernel

theorem satMem_kvp0 :
    satMem.read .i32 (satInst.kvp.ptr ((0 : Nat) : Int)).addr = some (IntV.ofInt 0) := by
  decide +kernel

theorem satMem_kvp1 :
    satMem.read .i32 (satInst.kvp.ptr ((0 + 1 : Nat) : Int)).addr = some (IntV.ofInt 0) := by
  decide +kernel

theorem satMem_read_bf16 {i : Int} (hi : 0 ≤ i) (hi' : i < 2 ^ 39) (b : Int)
    (hb : b = 2 ^ 40 ∨ b = 2 * 2 ^ 40 ∨ b = 3 * 2 ^ 40) :
    satMem.read .bf16 (b + i * 2) = some (FloatV.ofPat 0 : BF16) := by
  have h1 : ¬ (b + i * 2 = 7 * 2 ^ 40 + 8) := by rcases hb with rfl | rfl | rfl <;> omega
  have h2 : ¬ (b + i * 2 + 1 = 7 * 2 ^ 40 + 8) := by rcases hb with rfl | rfl | rfl <;> omega
  have hbytes : satMem.readBytes (b + i * 2) 2 = some [0, 0] := by
    simp only [Mem.readBytes, satMem, h1, h2, ite_false]
  have hal : Mem.Aligned .bf16 (b + i * 2) := by
    refine ⟨by rcases hb with rfl | rfl | rfl <;> omega, ?_, ?_⟩
    · simp only [DType.bytes]; rcases hb with rfl | rfl | rfl <;> omega
    · simp only [DType.bytes]; omega
  unfold Mem.read
  rw [show DType.bf16.bytes = 2 from rfl]
  simp only [hal, ite_true, hbytes]
  decide

theorem satB {b : Buf .bf16} (hb : b = satInst.q ∨ b = satInst.k ∨ b = satInst.v) {i : Nat}
    (hi : i < 16) : rdB satMem b i = some (FloatV.ofPat 0) := by
  simp only [rdB, Buf.ptr_addr]
  refine satMem_read_bf16 (by omega) (by omega) _ ?_
  rcases hb with rfl | rfl | rfl <;> simp [satInst, canon]

theorem satV {b : Buf .bf16} (hb : b = satInst.q ∨ b = satInst.k ∨ b = satInst.v) {i : Nat}
    (hi : i < 16) : valB satMem b i = 0 := by
  simp only [valB, satB hb hi]
  decide +kernel

theorem satQs : qsOf satInst satMem 0 = 0 := by
  simp only [qsOf, valQo, satMem_qo0]; decide

theorem satExt : extOf satInst satMem 0 = 1 := by
  simp only [extOf, valQo, satMem_qo0, satMem_qo1]; decide

theorem satPre : preOf satInst satMem 0 = 0 := by
  simp only [preOf, val32, satMem_kvp0, satMem_kvp1]; decide

theorem claim_satisfiable : claim.Satisfiable := by
  refine ⟨satInst, satMem, satInst_ok, ?_⟩
  have hv : ∀ {dt : DType} (b : Buf dt), 0 ≤ b.base → b.base + b.len * dt.bytes ≤ 2 ^ 64 →
      b.base % dt.bytes = 0 → b.Valid satMem := fun b h1 h2 h3 =>
    ⟨h1, h2, h3, fun x _ => by simp only [satMem]; split <;> simp⟩
  refine ⟨hv _ (by simp [satInst, canon]) (by simp [satInst, canon, DType.bytes, qoD])
      (by simp [satInst, canon, DType.bytes, qoD]),
    hv _ (by simp [satInst, canon]) (by simp [satInst, canon, DType.bytes, qoD])
      (by simp [satInst, canon, DType.bytes, qoD]),
    hv _ (by simp [satInst, canon]) (by simp [satInst, canon, DType.bytes, qoD])
      (by simp [satInst, canon, DType.bytes, qoD]),
    hv _ (by simp [satInst, canon]) (by simp [satInst, canon, DType.bytes, qoD])
      (by simp [satInst, canon, DType.bytes, qoD]),
    hv _ (by simp [satInst, canon]) (by simp [satInst, canon, DType.bytes, qoD])
      (by simp [satInst, canon, DType.bytes, qoD]),
    hv _ (by simp [satInst, canon]) (by simp [satInst, canon, DType.bytes, qoD])
      (by simp [satInst, canon, DType.bytes, qoD]),
    hv _ (by simp [satInst, canon]) (by simp [satInst, canon, DType.bytes, qoD])
      (by simp [satInst, canon, DType.bytes, qoD]),
    hv _ (by simp [satInst, canon]) (by simp [satInst, canon, DType.bytes, qoD])
      (by simp [satInst, canon, DType.bytes, qoD]),
    hv _ (by simp [satInst, canon]) (by simp [satInst, canon, DType.bytes, qoD])
      (by simp [satInst, canon, DType.bytes, qoD]), fun h => by simp [satInst, canon] at h, ?_,
    fun h => by simp [satInst, canon] at h, ?_⟩
  · intro b hb
    have hb0 : b = 0 := by simp [satInst, canon] at hb; omega
    subst hb0
    refine ⟨0, 1, IntV.ofInt 0, IntV.ofInt 0, satMem_qo0, satMem_qo1,
      satMem_kvp0, satMem_kvp1, by decide, by decide, by decide, by decide, by decide, by decide,
      by decide, by decide, fun j hj => ?_⟩
    rw [satPre] at hj; omega
  · intro b hb
    have hb0 : b = 0 := by simp [satInst, canon] at hb; omega
    subst hb0
    rw [satExt, satPre, satQs]
    have hD : satInst.D = 16 := rfl
    refine ⟨fun i h e hi hh he => ?_, fun i g e hi hg he => ?_, fun j g e hj _ _ => ?_,
      fun h i j hh hi hj => ?_⟩
    · have : i = 0 ∧ h = 0 ∧ e < 16 := by simp [satInst, canon] at hi hh he; omega
      obtain ⟨rfl, rfl, he'⟩ := this
      have hi : qIdx satInst (0 + 0) 0 e = e := by simp [qIdx]
      exact ⟨_, by rw [hi]; exact satB (Or.inl rfl) he', by decide⟩
    · have : i = 0 ∧ g = 0 ∧ e < 16 := by simp [satInst, canon] at hi hg he; omega
      obtain ⟨rfl, rfl, he'⟩ := this
      have hik : kIdx satInst (0 + 0) 0 e = e := by simp [kIdx]
      have hiv : vIdx satInst (0 + 0) 0 e = e := by simp [vIdx]
      refine ⟨⟨_, by rw [hik]; exact satB (Or.inr (Or.inl rfl)) he', by decide⟩,
        ⟨_, by rw [hiv]; exact satB (Or.inr (Or.inr rfl)) he', by decide⟩, ?_⟩
      rw [hiv, satV (Or.inr (Or.inr rfl)) he']; norm_num
    · omega
    · have hj' : j = 0 := by
        simp only [keys, satPre, satExt, Finset.mem_filter, Finset.mem_range] at hj; omega
      have : h = 0 ∧ i = 0 := by simp [satInst, canon] at hh hi; omega
      obtain ⟨rfl, rfl⟩ := this
      subst hj'
      have hqv : ∀ e ∈ Finset.range satInst.D, qv satInst satMem 0 0 0 e = 0 := by
        intro e he
        rw [hD, Finset.mem_range] at he
        simp only [qv, satQs]
        rw [show qIdx satInst (0 + 0) 0 e = e by simp [qIdx]]
        exact satV (Or.inl rfl) he
      have hsum : scoreMag satInst satMem 0 0 0 0 = 0 := by
        rw [scoreMag, Finset.sum_eq_zero fun e he => by
          rw [hqv e he]; simp [Device.liftMag]]
        ring
      rw [hsum]; norm_num

set_option linter.unusedTactic false in
set_option linter.unreachableTactic false in
set_option linter.unusedSimpArgs false in
/-- **The translation is Triton's program on every covered launch**: its range assumptions hold (`modelOk`), and every covered launch is at a translated signature. -/
theorem translation_ok (d : Inst) (h : Inst.ok d) : modelOk d := by
  have hBM : d.BM ≤ 128 := by rw [h.bm]; split <;> omega
  have hsw := h.sw_le
  have hD := h.D_le
  have hBD := h.bd_le
  cases h
  simp only [modelOk, Translated.Claims.ExtendAttn.fwd_kernel_ok, Translated.Claims.ExtendAttn.gen_fwd_kernel_qo_i32_ok, Translated.Claims.ExtendAttn.gen_fwd_kernel_qo_i64_ok]
  all_goals (try split)
  all_goals (try simp only [Translated.Claims.ExtendAttn.fwd_kernel_ok, Translated.Claims.ExtendAttn.gen_fwd_kernel_qo_i32_ok, Translated.Claims.ExtendAttn.gen_fwd_kernel_qo_i64_ok])
  all_goals (repeat' apply And.intro)
  all_goals first | omega | (simp only [BN]; omega) | (norm_num [BN] at *; omega)

end Claims.ExtendAttn
