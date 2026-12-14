import TVA

/-!
# `rotary_varlen_bf16`: rotary position embedding over variable-length batches, fla

The kernel is `rotary_embedding_kernel` of `source/rotary.py` (lines 63–154; it reads the
module-level names `triton` and `tl`, lines 59–60). Its host `rotary_embedding_fwd` (lines 200–272)
launches it on the `bfloat16` tensors `x`, `cos`, `sin` and a fresh `y`, over a padded batch
(`cu_seqlens = None`) or packed variable-length sequences (`cu_seqlens` and `chunk_indices`, `int32`
or `int64`), interleaved (GPT-J) or not (GPT-NeoX), with `seqlen_offsets` one integer or a tensor
of one offset per sequence (`int32` or `int64`, negative under left padding), and
`conjugate = False` (the forward of fla's `RotaryEmbedding`). `SETUP.md` lists the launches.

What is claimed: every covered launch ends normally; every rotated channel (`< 2 R`) of every head
of every token whose position (its index in its sequence plus the sequence's offset) is not
negative is a finite `bfloat16` within `2^-8·|ref| + 2^-22·(|x0·cos| + |x1·sin|) + 2^-132` of the
exact rotation `ref` of the initial `bfloat16` values at that position; the rotated channels of a
token at a negative position keep their bytes; every other byte is unchanged.

The conditions: the host's own asserts (`D ≤ 256`, `2 R ≤ D`, the tables hold every position read,
offsets tensors `int32` or `int64` with one entry per sequence); `BT`, `BD` powers of two with
`2 R ≤ BD`; the buffers hold their tensors and `y` shares no byte with an input; the packed
metadata is as `prepare_chunk_indices` builds it; the kernel's limits (grid axes, `int32`
sequence index); real-use bounds on the sizes (`T` and offsets at most `2^22`, batches at most
`8192`); inputs finite, `|x| ≤ 2^125` in the rotated channels, `|cos|, |sin| ≤ 1` in the table rows
read (README, Exclusions).

The kernel uses only operations that are exact up to NaN payload (`tl.mul`, `tl.addc`, `tl.subc`,
`tl.cvt`, `tl.convert`, integer arithmetic): the tolerance rests on no device fact (README,
Tolerances).
-/

namespace Claims.RotaryVarlen

open TVA

<<translation>>

namespace Claims.RotaryVarlen

open TVA

/-! ## The conditions -/

/-- One launch of `rotary_embedding_kernel` as `rotary_embedding_fwd` makes it. -/
structure Inst where
  /-- The dtype of `cu_seqlens` and `chunk_indices` (any value on the padded path, where both are
  `None`). -/
  idx : DType
  /-- `B = x.shape[0]`, the grid's axis 1 (`1` for a packed batch). -/
  B : Nat
  /-- `T = x.shape[1]`, the runtime scalar `T` (the packed batch's total tokens). -/
  T : Nat
  /-- `H = x.shape[2]`, the grid's axis 2. -/
  H : Nat
  /-- `D = x.shape[3]`. -/
  D : Nat
  /-- `R = cos.shape[1]`, the number of rotated pairs (`rotary_dim = 2 R`). -/
  R : Nat
  /-- `TR = cos.shape[0]`, the positions in the tables. -/
  TR : Nat
  /-- `BT`: tokens per program. -/
  BT : Nat
  /-- `BD = triton.next_power_of_2(2 R)`. -/
  BD : Nat
  /-- `N`, the packed sequences (`cu_seqlens.shape[0] - 1`; unused when padded). -/
  N : Nat
  /-- `NT = len(chunk_indices)`, the grid's axis 0 when packed (unused when padded). -/
  NT : Nat
  /-- `seqlen_offsets` when it is one `int` for every sequence (unused when `offT`). -/
  off : Nat
  /-- `IS_SEQLEN_OFFSETS_TENSOR = isinstance(seqlen_offsets, torch.Tensor)`: one offset per
  sequence, read from the tensor `offs`. -/
  offT : Bool
  /-- The dtype of the tensor `seqlen_offsets` (any value when `offT = false`). -/
  offD : DType
  /-- `IS_VARLEN = cu_seqlens is not None`. -/
  isVarlen : Bool
  /-- `INTERLEAVED` (GPT-J `true`, GPT-NeoX `false`). -/
  interleaved : Bool
  /-- `x`: contiguous `bfloat16` `[B, T, H, D]`. -/
  x : Buf .bf16
  /-- `cos`: contiguous `bfloat16` `[TR, R]`. -/
  cos : Buf .bf16
  /-- `sin`: contiguous `bfloat16` `[TR, R]`. -/
  sin : Buf .bf16
  /-- `y`: the fresh output, of `x`'s shape and dtype. -/
  y : Buf .bf16
  /-- `cu_seqlens`: `[N + 1]` (an empty buffer when padded). -/
  cu : Buf idx
  /-- `chunk_indices`: `[NT, 2]` (an empty buffer when padded). -/
  ci : Buf idx
  /-- `seqlen_offsets` as a tensor: `[N]` (`[B]` when padded); an empty buffer when `offT = false`. -/
  offs : Buf offD

/-- The tokens of `x` (`B · T`; `T` when packed, with `B = 1`). -/
def nTok (d : Inst) : Nat := if d.isVarlen then d.T else d.B * d.T

/-- The sequences: `B` padded, `N` packed (the host's `N`, line 213). -/
def nSeq (d : Inst) : Nat := if d.isVarlen then d.N else d.B

/-- The grid's axis 0 (source lines 245, 247): `len(chunk_indices)` packed, `cdiv(T, BT)` padded. -/
def g0 (d : Inst) : Nat := if d.isVarlen then d.NT else (d.T + d.BT - 1) / d.BT

/-- The instances covered. Every field is either the host's own requirement, a bound outside the
setup's real use, or a limit of the kernel (README, Exclusions). -/
structure Inst.ok (d : Inst) : Prop where
  /-- `cu_seqlens` (and `chunk_indices`) are `int32` or `int64` (SETUP.md). -/
  idx_ok : d.idx = .i32 ∨ d.idx = .i64
  /-- `BT` is a power of two (`triton.next_power_of_2`; `tl.arange`). -/
  bt_pow2 : ∃ e, d.BT = 2 ^ e
  /-- `BD` is a power of two (`triton.next_power_of_2`). -/
  bd_pow2 : ∃ e, d.BD = 2 ^ e
  /-- The tile has at most `2^20` elements (Triton's largest block; the host's are `≤ 128·256`). -/
  block_le : d.BT * d.BD ≤ 2 ^ 20
  /-- `R ≥ 1` (SETUP.md). -/
  r_pos : 1 ≤ d.R
  /-- `2 R ≤ BD` (`BD = next_power_of_2(2 R)`). -/
  r_bd : 2 * d.R ≤ d.BD
  /-- `2 R ≤ D` (the host's assert, line 218). -/
  r_d : 2 * d.R ≤ d.D
  /-- `D ≤ 256` (the host's assert, line 217). -/
  d_le : d.D ≤ 256
  /-- `T < 2^31`: `T` is an `int32` argument (beyond: a `[B, 2^31, H, D]` tensor, outside real use). -/
  t_lt : d.T < 2 ^ 31
  /-- `T` is a context length (a padded row's tokens, or the packed batch's): at most `2^22`. -/
  t_ctx : d.T ≤ 2 ^ 22
  /-- `seqlen_offsets < 2^31`: an `int32` argument (beyond: tables of `2^31` positions). -/
  off_lt : d.off < 2 ^ 31
  /-- An `int` `seqlen_offsets` (the cache's length in decoding) is a prefix length, a context
  length: at most `2^22`. -/
  off_ctx : d.off ≤ 2 ^ 22
  /-- `seqlen_offsets + T ≤ TR` for an `int` offset (the host's assert, line 234; a tensor of
  offsets is bounded in `Pre.offs_vals`, the host's `torch._assert_async`, lines 228–232). -/
  off_tr : d.offT = false → d.off + d.T ≤ d.TR
  /-- The tables' element indices stay far inside `int64` (tables below `2^63` bytes). -/
  tr_lt : d.TR * d.R < 2 ^ 62
  /-- `TR` (the rotary table's length, a `tl.constexpr`) fits an `int32`: Triton types a constexpr integer by its value, and the claim covers the launches where `TR` is an `int32` (`TR < 2^31`). -/
  tr_i32 : d.TR < 2 ^ 31
  /-- `x`'s element indices stay far inside `int64`. -/
  size_lt : nTok d * d.H * d.D < 2 ^ 62
  /-- `x` holds `[B, T, H, D]`. -/
  x_len : nTok d * d.H * d.D ≤ d.x.len
  /-- `y` holds `[B, T, H, D]`. -/
  y_len : nTok d * d.H * d.D ≤ d.y.len
  /-- `cos` holds `[TR, R]`. -/
  cos_len : d.TR * d.R ≤ d.cos.len
  /-- `sin` holds `[TR, R]`. -/
  sin_len : d.TR * d.R ≤ d.sin.len
  /-- A packed batch is `[1, T, H, D]` (SETUP.md). -/
  varlen_b : d.isVarlen = true → d.B = 1
  /-- `cu_seqlens` holds `N + 1` entries. -/
  cu_len : d.isVarlen = true → d.N + 1 ≤ d.cu.len
  /-- `chunk_indices` holds `[NT, 2]`. -/
  ci_len : d.isVarlen = true → 2 * d.NT ≤ d.ci.len
  /-- **Kernel limit**: fewer than `2^31` sequences (line 88 truncates the sequence index to
  `int32`). Not reached by real use (README, Exclusions). -/
  n_lt : d.isVarlen = true → d.N < 2 ^ 31
  /-- The grid's axis 0 is below CUDA's `2^31`. -/
  grid_t : g0 d < 2 ^ 31
  /-- **Kernel limit**: the grid's axis 1 is `B`, and CUDA allows at most `65535`: a padded
  batch of `65536` or more sequences fails to launch (README, Exclusions). -/
  grid_b : d.B < 2 ^ 16
  /-- **Kernel limit**: the grid's axis 2 is `H`, at most `65535` heads (README, Exclusions). -/
  grid_h : d.H < 2 ^ 16
  /-- Fewer than `2^31` programs (Triton's launcher; README, Exclusions). -/
  grid_size : g0 d * d.B * d.H < 2 ^ 31
  /-- `y` is fresh (`torch.zeros_like(x)`): it shares no byte with an input. -/
  y_x : Disjoint d.y.bytes d.x.bytes
  y_cos : Disjoint d.y.bytes d.cos.bytes
  y_sin : Disjoint d.y.bytes d.sin.bytes
  y_cu : Disjoint d.y.bytes d.cu.bytes
  y_ci : Disjoint d.y.bytes d.ci.bytes
  /-- A padded batch's `T ≤ TR` (the host's assert, line 220). -/
  tr_t : d.isVarlen = false → d.T ≤ d.TR
  /-- The tensor `seqlen_offsets` is `int32` or `int64` (the host's assert, line 227). -/
  offD_ok : d.offT = true → d.offD = .i32 ∨ d.offD = .i64
  /-- The tensor `seqlen_offsets` holds one offset per sequence (the host's assert, line 226). -/
  offs_len : d.offT = true → nSeq d ≤ d.offs.len
  y_offs : Disjoint d.y.bytes d.offs.bytes
  /-- `B`, a padded batch's sequences, is a batch size: at most `8192`. -/
  b_le : d.B ≤ 8192
  /-- `N`, a packed batch's sequences, is a batch size: at most `8192`. -/
  n_le : d.isVarlen = true → d.N ≤ 8192
  /-- When `seqlen_offsets` is one `int` (`offT` false), the offsets tensor `seq_offsets_t` is the
  unused `None`; its dtype `offD` is pinned to the translated signature of that path (`int32`). -/
  offs_i32 : d.offT = false → d.offD = .i32
  /-- When `seqlen_offsets` is a tensor (`offT`), the `int` offset `off` is unused and `0` (the
  translated signature of that path has no `int` offset argument). -/
  off_zero : d.offT = true → d.off = 0

/-- The model of record: the machine translation of the kernel (`Translated`) at the instance's arguments. -/
def model (d : Inst) : Kernel :=
  Translated.Claims.RotaryVarlen.rotary_embedding_kernel (sD := d.idx) (oD := d.offD) (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0)
    (d.y.ptr 0) (d.cu.ptr 0) (d.ci.ptr 0) (d.offs.ptr 0) (IntV.ofNat d.off) (IntV.ofNat d.T)
    d.B d.H d.D d.R d.TR d.BT d.BD d.offT d.isVarlen d.interleaved

/-- Where the model of record is Triton's program: the translation's range assumptions at the instance's arguments (`translation_ok`: every covered launch). -/
def modelOk (d : Inst) : Prop :=
  Translated.Claims.RotaryVarlen.rotary_embedding_kernel_ok (sD := d.idx) (oD := d.offD) (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0)
    (d.y.ptr 0) (d.cu.ptr 0) (d.ci.ptr 0) (d.offs.ptr 0) (IntV.ofNat d.off) (IntV.ofNat d.T)
    d.B d.H d.D d.R d.TR d.BT d.BD d.offT d.isVarlen d.interleaved

/-- The source's block shapes: `[BT]` (`o_t`, `o_cs`, `m_t`), `[BT, 1]` (`o_t[:, None]`), and
`[BD // 2]`, `[1, BD // 2]`, `[BT, BD // 2]` (not interleaved) or `[BD]`, `[1, BD]`, `[BT, BD]`
(interleaved). -/
def blockShapes (d : Inst) : List Shape :=
  if d.interleaved then [[d.BT], [d.BT, 1], [d.BD], [1, d.BD], [d.BT, d.BD]]
  else [[d.BT], [d.BT, 1], [d.BD / 2], [1, d.BD / 2], [d.BT, d.BD / 2]]

/-- The host's launch (lines 247–271): the grid `(NT, B, H)`; `enable_fp_fusion` at Triton's
default (`true`); `num_warps = 4`, `num_stages = 2` change no meaning; `num_ctas = 1`, no
`launch_pdl`, `debug = false`. -/
def launch (d : Inst) : Launch :=
  { grid := ![g0 d, d.B, d.H], fusion := true, blocks := blockShapes d }

/-- The integer an index element holds (`int32` or `int64`). -/
def idxVal : (d : DType) → d.Val → Int
  | .i32, v => v.toInt
  | .i64, v => v.toInt
  | _, _ => 0

/-- Element `j` of an index buffer, as an integer, when present. -/
def idxAt {dt : DType} (b : Buf dt) (m : Mem) (j : Nat) : Option Int :=
  (m.read dt (b.ptr (j : Int)).addr).map (idxVal dt)

/-- Element `j` of a `bfloat16` buffer. -/
def bfAt (b : Buf .bf16) (m : Mem) (j : Nat) : Option BF16 := m.read .bf16 (b.ptr (j : Int)).addr

/-- `cu_seqlens[n]` (as a natural number). -/
def cuN (d : Inst) (m : Mem) (n : Nat) : Nat := ((idxAt d.cu m n).getD 0).toNat

/-- The length of sequence `n`, `cu_seqlens[n + 1] - cu_seqlens[n]`. -/
def seqLen (d : Inst) (m : Mem) (n : Nat) : Nat := cuN d m (n + 1) - cuN d m n

/-- `chunk_indices[i, 0]`, the sequence of program `i`. -/
def chSeq (d : Inst) (m : Mem) (i : Nat) : Nat := ((idxAt d.ci m (2 * i)).getD 0).toNat

/-- `chunk_indices[i, 1]`, the chunk of program `i` in its sequence. -/
def chChunk (d : Inst) (m : Mem) (i : Nat) : Nat := ((idxAt d.ci m (2 * i + 1)).getD 0).toNat

/-- Sequence `n`'s offset: `seqlen_offsets[n]` from the tensor (`offT`), else the one `int`. -/
def offAt (d : Inst) (m : Mem) (n : Nat) : Int :=
  if d.offT then (idxAt d.offs m n).getD 0 else (d.off : Int)

/-- Sequence `n`'s length: `cu_seqlens[n + 1] - cu_seqlens[n]` packed, `T` padded. -/
def lenAt (d : Inst) (m : Mem) (n : Nat) : Nat := if d.isVarlen then seqLen d m n else d.T

/-- Sequence `n`'s first flat token: `cu_seqlens[n]` packed, `n · T` padded. -/
def bosAt (d : Inst) (m : Mem) (n : Nat) : Nat := if d.isVarlen then cuN d m n else n * d.T

/-- The packed batch's metadata, as fla passes it: `cu_seqlens` non-decreasing from `0` to `T`,
and `chunk_indices` listing every (sequence, chunk of `BT` tokens) pair exactly once, as
`prepare_chunk_indices` builds it (lines 189–197; any order). -/
structure SeqOk (d : Inst) (init : Mem) : Prop where
  cuv : d.cu.Valid init
  civ : d.ci.Valid init
  cu_some : ∀ n, n ≤ d.N → ∃ v, idxAt d.cu init n = some v ∧ 0 ≤ v
  cu_zero : cuN d init 0 = 0
  cu_last : cuN d init d.N = d.T
  cu_mono : ∀ n, n < d.N → cuN d init n ≤ cuN d init (n + 1)
  ci_some : ∀ i, i < 2 * d.NT → ∃ v, idxAt d.ci init i = some v ∧ 0 ≤ v
  ci_ok : ∀ i, i < d.NT → chSeq d init i < d.N ∧ chChunk d init i * d.BT < seqLen d init (chSeq d init i)
  ci_all : ∀ n j, n < d.N → j * d.BT < seqLen d init n →
    ∃ i, i < d.NT ∧ chSeq d init i = n ∧ chChunk d init i = j
  ci_once : ∀ i i', i < d.NT → i' < d.NT → chSeq d init i = chSeq d init i' →
    chChunk d init i = chChunk d init i' → i = i'

/-- An activation the claim covers: finite, `|v| ≤ 2^125` (so that the two `float32` products of a
rotation sum to at most `2^126`, and a rotated value stays inside `bfloat16`'s range). -/
def XOk (v : BF16) : Prop := v.isFinite = true ∧ |v.toRat| ≤ 2 ^ 125

/-- A table entry the claim covers: a finite cosine or sine, `|v| ≤ 1`. -/
def TabOk (v : BF16) : Prop := v.isFinite = true ∧ |v.toRat| ≤ 1

/-- The inputs covered. -/
structure Pre (d : Inst) (init : Mem) : Prop where
  xv : d.x.Valid init
  yv : d.y.Valid init
  cosv : d.cos.Valid init
  sinv : d.sin.Valid init
  /-- The rotated channels (`c < 2 R`) of every token and head of `x`; the channels from `2 R` on,
  which the kernel never reads, may hold anything. -/
  x_vals : ∀ j, j < nTok d * d.H * d.D → j % d.D < 2 * d.R → ∃ v, bfAt d.x init j = some v ∧ XOk v
  /-- The table rows the launch reads: token `l` of sequence `n` reads position
  `l + offAt n` when it is not negative; other rows may hold anything. -/
  cos_vals : ∀ n l k, n < nSeq d → l < lenAt d init n → 0 ≤ (l : Int) + offAt d init n → k < d.R →
    ∃ v, bfAt d.cos init (((l : Int) + offAt d init n).toNat * d.R + k) = some v ∧ TabOk v
  sin_vals : ∀ n l k, n < nSeq d → l < lenAt d init n → 0 ≤ (l : Int) + offAt d init n → k < d.R →
    ∃ v, bfAt d.sin init (((l : Int) + offAt d init n).toNat * d.R + k) = some v ∧ TabOk v
  seqs : d.isVarlen = true → SeqOk d init
  /-- A tensor of offsets: valid, and every sequence's offset `v` (negative under left padding)
  with `len + v ≤ TR` (the host's `torch._assert_async`, lines 228–232) and `v ≥ -2^31` (beyond:
  more than `2^31` padding tokens, outside real use). -/
  offs_vals : d.offT = true → d.offs.Valid init ∧ ∀ n, n < nSeq d →
    ∃ v, idxAt d.offs init n = some v ∧ -2 ^ 31 ≤ v ∧ (lenAt d init n : Int) + v ≤ d.TR
  /-- A tensor of offsets: every sequence's offset (the cache's length minus its left padding) is a
  prefix length, a context length: at most `2^22`. -/
  offs_ctx : d.offT = true → ∀ n, n < nSeq d → ∀ v, idxAt d.offs init n = some v → v ≤ 2 ^ 22

/-! ## The specification -/

/-- Element `(t, h, c)` of a contiguous `[·, H, D]` tensor, `t` the flat token (`b · T + l`). -/
def tokIdx (d : Inst) (t h c : Nat) : Nat := (t * d.H + h) * d.D + c

/-- The pair of rotated channel `c < 2 R`: `c // 2` (interleaved) or `c mod R`. -/
def pairOf (d : Inst) (c : Nat) : Nat :=
  if d.interleaved then c / 2 else if c < d.R then c else c - d.R

/-- The other channel of `c`'s pair: `c ± 1` by parity (interleaved), `c ± R` (not). -/
def partner (d : Inst) (c : Nat) : Nat :=
  if d.interleaved then (if c % 2 = 0 then c + 1 else c - 1)
  else if c < d.R then c + d.R else c - d.R

/-- Whether channel `c` is the first of its pair (`x0·cos − x1·sin`) or the second
(`x1·cos + x0·sin`). -/
def isFirst (d : Inst) (c : Nat) : Bool :=
  if d.interleaved then c % 2 = 0 else c < d.R

/-- The exact rotation of channel `c`: `a·cs − b·sn` (first) or `a·cs + b·sn` (second), with `a`
the channel's own value, `b` its partner's, `cs`, `sn` the table entries of its pair. -/
def rotRef (first : Bool) (a b cs sn : ℚ) : ℚ := if first then a * cs - b * sn else a * cs + b * sn

/-- The tolerance: one `bfloat16` rounding of the result (`2^-8·|ref|`), the `float32`
arithmetic before it (`2^-22·(|a·cs| + |b·sn|)`), and the subnormal floors (`2^-132`). -/
def tol (first : Bool) (a b cs sn : ℚ) : ℚ :=
  2 ^ (-8 : ℤ) * |rotRef first a b cs sn| + 2 ^ (-22 : ℤ) * (|a * cs| + |b * sn|) + 2 ^ (-132 : ℤ)

/-- Rotated channel `c` of flat token `t`, head `h`, at table position `pos`: the final `y` holds a
finite `bfloat16` within `tol` of the exact rotation of the initial `x`, `cos`, `sin`. -/
def CellOk (d : Inst) (init fin : Mem) (t h c pos : Nat) : Prop :=
  ∃ a b cs sn v : BF16,
    bfAt d.x init (tokIdx d t h c) = some a ∧
    bfAt d.x init (tokIdx d t h (partner d c)) = some b ∧
    bfAt d.cos init (pos * d.R + pairOf d c) = some cs ∧
    bfAt d.sin init (pos * d.R + pairOf d c) = some sn ∧
    bfAt d.y fin (tokIdx d t h c) = some v ∧
    v.isFinite = true ∧
    |v.toRat - rotRef (isFirst d c) a.toRat b.toRat cs.toRat sn.toRat| ≤
      tol (isFirst d c) a.toRat b.toRat cs.toRat sn.toRat

/-- The elements of `y` the launch may write: the rotated channels of every token and head. -/
def outSet (d : Inst) : Set Nat :=
  {k | ∃ t h c, t < nTok d ∧ h < d.H ∧ c < 2 * d.R ∧ k = tokIdx d t h c}

/-- What the launch leaves. Token `l` of sequence `n` (padded: batch entry `n`) is flat token
`bosAt n + l` (`n·T + l` padded, `cu_seqlens[n] + l` packed) at position `p = l + offAt n`. When
`p ≥ 0`, every rotated channel of every head of the token meets `CellOk` at `p`; when `p < 0` (a
left-padding token under a tensor of offsets), the kernel skips it and its rotated channels keep
their bytes (the host's `torch.zeros_like` made them `0`). Every byte outside the rotated
channels of `y` is unchanged (`y`'s channels from `2 R` on hold what the host put there). -/
def Post (d : Inst) (init fin : Mem) : Prop :=
  (∀ n l h c, n < nSeq d → l < lenAt d init n → h < d.H → c < 2 * d.R →
      (0 ≤ (l : Int) + offAt d init n →
        CellOk d init fin (bosAt d init n + l) h c ((l : Int) + offAt d init n).toNat) ∧
      ((l : Int) + offAt d init n < 0 →
        ∀ z, z ∈ d.y.elems {tokIdx d (bosAt d init n + l) h c} → fin z = init z)) ∧
  ∀ z, z ∉ d.y.elems (outSet d) → fin z = init z

/-! ## The claim -/

/-- **The claim**: every covered launch of `rotary_embedding_kernel` ends normally with `Post`. -/
def claim : TVA.Claim where
  Inst := Inst
  ok := Inst.ok
  kernel := model
  launch := launch
  Pre := Pre
  Post := Post

/-! ## Not vacuous -/

/-- Two buffers whose byte ranges do not meet are disjoint. -/
theorem bytes_disj {d₁ d₂ : DType} {b : Buf d₁} {c : Buf d₂}
    (h : c.base + c.len * d₂.bytes ≤ b.base ∨ b.base + b.len * d₁.bytes ≤ c.base) :
    Disjoint b.bytes c.bytes := by
  rw [Set.disjoint_left]
  intro z hb hc
  simp only [Buf.bytes, Set.mem_ofPred_eq] at hb hc
  omega

/-- A memory in which every byte is present and `0`. -/
def zeroMem : Mem := fun _ => some 0

theorem zeroMem_valid {dt : DType} {b : Buf dt} (h1 : 0 ≤ b.base)
    (h2 : b.base + b.len * dt.bytes ≤ 2 ^ 64) (h3 : b.base % dt.bytes = 0) : b.Valid zeroMem :=
  ⟨h1, h2, h3, fun _ _ => by simp [zeroMem]⟩

theorem zeroMem_read_bf16 {a : Int} (ha : Mem.Aligned .bf16 a) :
    zeroMem.read .bf16 a = some (FloatV.ofPat 0 : BF16) := by
  have hb : zeroMem.readBytes a DType.bf16.bytes = some [0, 0] := by
    show zeroMem.readBytes a 2 = some [0, 0]
    simp [Mem.readBytes, zeroMem]
  unfold Mem.read
  simp only [ha, ↓reduceIte, hb, Option.map_some]
  rfl

theorem zero_toRat : (FloatV.ofPat 0 : BF16).toRat = 0 := by decide +kernel

theorem zero_xok : XOk (FloatV.ofPat 0 : BF16) :=
  ⟨by decide +kernel, by rw [zero_toRat]; norm_num⟩

theorem zero_tabok : TabOk (FloatV.ofPat 0 : BF16) :=
  ⟨by decide +kernel, by rw [zero_toRat]; norm_num⟩

theorem zeroMem_bfAt {b : Buf .bf16} (hv : b.Valid zeroMem) {j : Nat} (hj : j < b.len) :
    bfAt b zeroMem j = some (FloatV.ofPat 0 : BF16) :=
  zeroMem_read_bf16 (Buf.aligned b hv hj)

/-! ## Coverage of the setup -/

/-- the host test case (source lines 323-337): `B = 2`, `T = 2048`, `H = 4`, `D = 128`, rotary_dim `128`, offset `0`, padded, GPT-NeoX; `BT = 16`, `BD = 128` (the host's formulas, 132 SMs). -/
def setup_neox_padded_b2_t2048_h4_d128_r128 : Inst where
  idx := .i32
  B := 2
  T := 2048
  H := 4
  D := 128
  R := 64
  TR := 2048
  BT := 16
  BD := 128
  N := 2
  NT := 128
  off := 0
  isVarlen := false
  interleaved := false
  x := ⟨1099511627776, 2097152⟩
  cos := ⟨2199023255552, 131072⟩
  sin := ⟨3298534883328, 131072⟩
  y := ⟨4398046511104, 2097152⟩
  cu := ⟨5497558138880, 0⟩
  ci := ⟨6597069766656, 0⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_neox_padded_b2_t2048_h4_d128_r128_ok : setup_neox_padded_b2_t2048_h4_d128_r128.ok :=
  ⟨Or.inl rfl,
    ⟨4, rfl⟩,
    ⟨7, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- the host test case (source lines 323-337): `B = 2`, `T = 4096`, `H = 4`, `D = 256`, rotary_dim `256`, offset `0`, padded, GPT-NeoX; `BT = 32`, `BD = 256` (the host's formulas, 132 SMs). -/
def setup_neox_padded_b2_t4096_h4_d256_r256 : Inst where
  idx := .i32
  B := 2
  T := 4096
  H := 4
  D := 256
  R := 128
  TR := 4096
  BT := 32
  BD := 256
  N := 2
  NT := 128
  off := 0
  isVarlen := false
  interleaved := false
  x := ⟨1099511627776, 8388608⟩
  cos := ⟨2199023255552, 524288⟩
  sin := ⟨3298534883328, 524288⟩
  y := ⟨4398046511104, 8388608⟩
  cu := ⟨5497558138880, 0⟩
  ci := ⟨6597069766656, 0⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_neox_padded_b2_t4096_h4_d256_r256_ok : setup_neox_padded_b2_t4096_h4_d256_r256.ok :=
  ⟨Or.inl rfl,
    ⟨5, rfl⟩,
    ⟨8, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- the host test case (source lines 323-337): `B = 1`, `T = 1`, `H = 1`, `D = 64`, rotary_dim `64`, offset `0`, padded, GPT-NeoX; `BT = 1`, `BD = 64` (the host's formulas, 132 SMs). -/
def setup_neox_padded_b1_t1_h1_d64_r64 : Inst where
  idx := .i32
  B := 1
  T := 1
  H := 1
  D := 64
  R := 32
  TR := 1
  BT := 1
  BD := 64
  N := 1
  NT := 1
  off := 0
  isVarlen := false
  interleaved := false
  x := ⟨1099511627776, 64⟩
  cos := ⟨2199023255552, 32⟩
  sin := ⟨3298534883328, 32⟩
  y := ⟨4398046511104, 64⟩
  cu := ⟨5497558138880, 0⟩
  ci := ⟨6597069766656, 0⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_neox_padded_b1_t1_h1_d64_r64_ok : setup_neox_padded_b1_t1_h1_d64_r64.ok :=
  ⟨Or.inl rfl,
    ⟨0, rfl⟩,
    ⟨6, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- the host test case (source lines 323-337): `B = 3`, `T = 1000`, `H = 8`, `D = 64`, rotary_dim `64`, offset `7`, padded, GPT-NeoX; `BT = 8`, `BD = 64` (the host's formulas, 132 SMs). -/
def setup_neox_padded_b3_t1000_h8_d64_r64_off7 : Inst where
  idx := .i32
  B := 3
  T := 1000
  H := 8
  D := 64
  R := 32
  TR := 1007
  BT := 8
  BD := 64
  N := 3
  NT := 125
  off := 7
  isVarlen := false
  interleaved := false
  x := ⟨1099511627776, 1536000⟩
  cos := ⟨2199023255552, 32224⟩
  sin := ⟨3298534883328, 32224⟩
  y := ⟨4398046511104, 1536000⟩
  cu := ⟨5497558138880, 0⟩
  ci := ⟨6597069766656, 0⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_neox_padded_b3_t1000_h8_d64_r64_off7_ok : setup_neox_padded_b3_t1000_h8_d64_r64_off7.ok :=
  ⟨Or.inl rfl,
    ⟨3, rfl⟩,
    ⟨6, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- the host test case (source lines 323-337): `B = 2`, `T = 256`, `H = 4`, `D = 128`, rotary_dim `64`, offset `0`, padded, GPT-NeoX; `BT = 2`, `BD = 64` (the host's formulas, 132 SMs). -/
def setup_neox_padded_b2_t256_h4_d128_r64 : Inst where
  idx := .i32
  B := 2
  T := 256
  H := 4
  D := 128
  R := 32
  TR := 256
  BT := 2
  BD := 64
  N := 2
  NT := 128
  off := 0
  isVarlen := false
  interleaved := false
  x := ⟨1099511627776, 262144⟩
  cos := ⟨2199023255552, 8192⟩
  sin := ⟨3298534883328, 8192⟩
  y := ⟨4398046511104, 262144⟩
  cu := ⟨5497558138880, 0⟩
  ci := ⟨6597069766656, 0⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_neox_padded_b2_t256_h4_d128_r64_ok : setup_neox_padded_b2_t256_h4_d128_r64.ok :=
  ⟨Or.inl rfl,
    ⟨1, rfl⟩,
    ⟨6, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- the host test case (source lines 323-337): `B = 1`, `T = 2048`, `H = 4`, `D = 128`, rotary_dim `128`, offset `0`, packed, `N = 4` sequences (`cu_seqlens` i64), `NT = 130` chunks, GPT-NeoX; `BT = 16`, `BD = 128` (the host's formulas, 132 SMs). -/
def setup_neox_packed_b1_t2048_h4_d128_r128_n4_i64 : Inst where
  idx := .i64
  B := 1
  T := 2048
  H := 4
  D := 128
  R := 64
  TR := 2048
  BT := 16
  BD := 128
  N := 4
  NT := 130
  off := 0
  isVarlen := true
  interleaved := false
  x := ⟨1099511627776, 1048576⟩
  cos := ⟨2199023255552, 131072⟩
  sin := ⟨3298534883328, 131072⟩
  y := ⟨4398046511104, 1048576⟩
  cu := ⟨5497558138880, 5⟩
  ci := ⟨6597069766656, 260⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_neox_packed_b1_t2048_h4_d128_r128_n4_i64_ok : setup_neox_packed_b1_t2048_h4_d128_r128_n4_i64.ok :=
  ⟨Or.inr rfl,
    ⟨4, rfl⟩,
    ⟨7, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- the host test case (source lines 323-337): `B = 1`, `T = 4096`, `H = 4`, `D = 256`, rotary_dim `256`, offset `0`, packed, `N = 4` sequences (`cu_seqlens` i32), `NT = 130` chunks, GPT-NeoX; `BT = 32`, `BD = 256` (the host's formulas, 132 SMs). -/
def setup_neox_packed_b1_t4096_h4_d256_r256_n4_i32 : Inst where
  idx := .i32
  B := 1
  T := 4096
  H := 4
  D := 256
  R := 128
  TR := 4096
  BT := 32
  BD := 256
  N := 4
  NT := 130
  off := 0
  isVarlen := true
  interleaved := false
  x := ⟨1099511627776, 4194304⟩
  cos := ⟨2199023255552, 524288⟩
  sin := ⟨3298534883328, 524288⟩
  y := ⟨4398046511104, 4194304⟩
  cu := ⟨5497558138880, 5⟩
  ci := ⟨6597069766656, 260⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_neox_packed_b1_t4096_h4_d256_r256_n4_i32_ok : setup_neox_packed_b1_t4096_h4_d256_r256_n4_i32.ok :=
  ⟨Or.inl rfl,
    ⟨5, rfl⟩,
    ⟨8, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- the host test case (source lines 323-337): `B = 1`, `T = 777`, `H = 2`, `D = 64`, rotary_dim `32`, offset `0`, packed, `N = 9` sequences (`cu_seqlens` i32), `NT = 101` chunks, GPT-NeoX; `BT = 8`, `BD = 32` (the host's formulas, 132 SMs). -/
def setup_neox_packed_b1_t777_h2_d64_r32_n9_i32 : Inst where
  idx := .i32
  B := 1
  T := 777
  H := 2
  D := 64
  R := 16
  TR := 777
  BT := 8
  BD := 32
  N := 9
  NT := 101
  off := 0
  isVarlen := true
  interleaved := false
  x := ⟨1099511627776, 99456⟩
  cos := ⟨2199023255552, 12432⟩
  sin := ⟨3298534883328, 12432⟩
  y := ⟨4398046511104, 99456⟩
  cu := ⟨5497558138880, 10⟩
  ci := ⟨6597069766656, 202⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_neox_packed_b1_t777_h2_d64_r32_n9_i32_ok : setup_neox_packed_b1_t777_h2_d64_r32_n9_i32.ok :=
  ⟨Or.inl rfl,
    ⟨3, rfl⟩,
    ⟨5, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- the host test case (source lines 323-337): `B = 1`, `T = 5`, `H = 2`, `D = 128`, rotary_dim `128`, offset `0`, packed, `N = 5` sequences (`cu_seqlens` i64), `NT = 5` chunks, GPT-NeoX; `BT = 1`, `BD = 128` (the host's formulas, 132 SMs). -/
def setup_neox_packed_b1_t5_h2_d128_r128_n5_i64 : Inst where
  idx := .i64
  B := 1
  T := 5
  H := 2
  D := 128
  R := 64
  TR := 5
  BT := 1
  BD := 128
  N := 5
  NT := 5
  off := 0
  isVarlen := true
  interleaved := false
  x := ⟨1099511627776, 1280⟩
  cos := ⟨2199023255552, 320⟩
  sin := ⟨3298534883328, 320⟩
  y := ⟨4398046511104, 1280⟩
  cu := ⟨5497558138880, 6⟩
  ci := ⟨6597069766656, 10⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_neox_packed_b1_t5_h2_d128_r128_n5_i64_ok : setup_neox_packed_b1_t5_h2_d128_r128_n5_i64.ok :=
  ⟨Or.inr rfl,
    ⟨0, rfl⟩,
    ⟨7, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- the host test case (source lines 323-337): `B = 4`, `T = 8192`, `H = 32`, `D = 128`, rotary_dim `128`, offset `0`, padded, GPT-NeoX; `BT = 64`, `BD = 128` (the host's formulas, 132 SMs). -/
def setup_neox_padded_b4_t8192_h32_d128_r128 : Inst where
  idx := .i32
  B := 4
  T := 8192
  H := 32
  D := 128
  R := 64
  TR := 8192
  BT := 64
  BD := 128
  N := 4
  NT := 128
  off := 0
  isVarlen := false
  interleaved := false
  x := ⟨1099511627776, 134217728⟩
  cos := ⟨2199023255552, 524288⟩
  sin := ⟨3298534883328, 524288⟩
  y := ⟨4398046511104, 134217728⟩
  cu := ⟨5497558138880, 0⟩
  ci := ⟨6597069766656, 0⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_neox_padded_b4_t8192_h32_d128_r128_ok : setup_neox_padded_b4_t8192_h32_d128_r128.ok :=
  ⟨Or.inl rfl,
    ⟨6, rfl⟩,
    ⟨7, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- the host test case (source lines 323-337): `B = 1`, `T = 32768`, `H = 32`, `D = 128`, rotary_dim `128`, offset `0`, packed, `N = 16` sequences (`cu_seqlens` i32), `NT = 263` chunks, GPT-NeoX; `BT = 128`, `BD = 128` (the host's formulas, 132 SMs). -/
def setup_neox_packed_b1_t32768_h32_d128_r128_n16_i32 : Inst where
  idx := .i32
  B := 1
  T := 32768
  H := 32
  D := 128
  R := 64
  TR := 32768
  BT := 128
  BD := 128
  N := 16
  NT := 263
  off := 0
  isVarlen := true
  interleaved := false
  x := ⟨1099511627776, 134217728⟩
  cos := ⟨2199023255552, 2097152⟩
  sin := ⟨3298534883328, 2097152⟩
  y := ⟨4398046511104, 134217728⟩
  cu := ⟨5497558138880, 17⟩
  ci := ⟨6597069766656, 526⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_neox_packed_b1_t32768_h32_d128_r128_n16_i32_ok : setup_neox_packed_b1_t32768_h32_d128_r128_n16_i32.ok :=
  ⟨Or.inl rfl,
    ⟨7, rfl⟩,
    ⟨7, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- the host test case (source lines 323-337): `B = 2`, `T = 2048`, `H = 4`, `D = 128`, rotary_dim `128`, offset `0`, padded, GPT-J; `BT = 16`, `BD = 128` (the host's formulas, 132 SMs). -/
def setup_gptj_padded_b2_t2048_h4_d128_r128 : Inst where
  idx := .i32
  B := 2
  T := 2048
  H := 4
  D := 128
  R := 64
  TR := 2048
  BT := 16
  BD := 128
  N := 2
  NT := 128
  off := 0
  isVarlen := false
  interleaved := true
  x := ⟨1099511627776, 2097152⟩
  cos := ⟨2199023255552, 131072⟩
  sin := ⟨3298534883328, 131072⟩
  y := ⟨4398046511104, 2097152⟩
  cu := ⟨5497558138880, 0⟩
  ci := ⟨6597069766656, 0⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_gptj_padded_b2_t2048_h4_d128_r128_ok : setup_gptj_padded_b2_t2048_h4_d128_r128.ok :=
  ⟨Or.inl rfl,
    ⟨4, rfl⟩,
    ⟨7, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- the host test case (source lines 323-337): `B = 2`, `T = 4096`, `H = 4`, `D = 256`, rotary_dim `256`, offset `0`, padded, GPT-J; `BT = 32`, `BD = 256` (the host's formulas, 132 SMs). -/
def setup_gptj_padded_b2_t4096_h4_d256_r256 : Inst where
  idx := .i32
  B := 2
  T := 4096
  H := 4
  D := 256
  R := 128
  TR := 4096
  BT := 32
  BD := 256
  N := 2
  NT := 128
  off := 0
  isVarlen := false
  interleaved := true
  x := ⟨1099511627776, 8388608⟩
  cos := ⟨2199023255552, 524288⟩
  sin := ⟨3298534883328, 524288⟩
  y := ⟨4398046511104, 8388608⟩
  cu := ⟨5497558138880, 0⟩
  ci := ⟨6597069766656, 0⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_gptj_padded_b2_t4096_h4_d256_r256_ok : setup_gptj_padded_b2_t4096_h4_d256_r256.ok :=
  ⟨Or.inl rfl,
    ⟨5, rfl⟩,
    ⟨8, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- the host test case (source lines 323-337): `B = 1`, `T = 1`, `H = 1`, `D = 64`, rotary_dim `64`, offset `0`, padded, GPT-J; `BT = 1`, `BD = 64` (the host's formulas, 132 SMs). -/
def setup_gptj_padded_b1_t1_h1_d64_r64 : Inst where
  idx := .i32
  B := 1
  T := 1
  H := 1
  D := 64
  R := 32
  TR := 1
  BT := 1
  BD := 64
  N := 1
  NT := 1
  off := 0
  isVarlen := false
  interleaved := true
  x := ⟨1099511627776, 64⟩
  cos := ⟨2199023255552, 32⟩
  sin := ⟨3298534883328, 32⟩
  y := ⟨4398046511104, 64⟩
  cu := ⟨5497558138880, 0⟩
  ci := ⟨6597069766656, 0⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_gptj_padded_b1_t1_h1_d64_r64_ok : setup_gptj_padded_b1_t1_h1_d64_r64.ok :=
  ⟨Or.inl rfl,
    ⟨0, rfl⟩,
    ⟨6, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- the host test case (source lines 323-337): `B = 3`, `T = 1000`, `H = 8`, `D = 64`, rotary_dim `64`, offset `7`, padded, GPT-J; `BT = 8`, `BD = 64` (the host's formulas, 132 SMs). -/
def setup_gptj_padded_b3_t1000_h8_d64_r64_off7 : Inst where
  idx := .i32
  B := 3
  T := 1000
  H := 8
  D := 64
  R := 32
  TR := 1007
  BT := 8
  BD := 64
  N := 3
  NT := 125
  off := 7
  isVarlen := false
  interleaved := true
  x := ⟨1099511627776, 1536000⟩
  cos := ⟨2199023255552, 32224⟩
  sin := ⟨3298534883328, 32224⟩
  y := ⟨4398046511104, 1536000⟩
  cu := ⟨5497558138880, 0⟩
  ci := ⟨6597069766656, 0⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_gptj_padded_b3_t1000_h8_d64_r64_off7_ok : setup_gptj_padded_b3_t1000_h8_d64_r64_off7.ok :=
  ⟨Or.inl rfl,
    ⟨3, rfl⟩,
    ⟨6, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- the host test case (source lines 323-337): `B = 2`, `T = 256`, `H = 4`, `D = 128`, rotary_dim `64`, offset `0`, padded, GPT-J; `BT = 2`, `BD = 64` (the host's formulas, 132 SMs). -/
def setup_gptj_padded_b2_t256_h4_d128_r64 : Inst where
  idx := .i32
  B := 2
  T := 256
  H := 4
  D := 128
  R := 32
  TR := 256
  BT := 2
  BD := 64
  N := 2
  NT := 128
  off := 0
  isVarlen := false
  interleaved := true
  x := ⟨1099511627776, 262144⟩
  cos := ⟨2199023255552, 8192⟩
  sin := ⟨3298534883328, 8192⟩
  y := ⟨4398046511104, 262144⟩
  cu := ⟨5497558138880, 0⟩
  ci := ⟨6597069766656, 0⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_gptj_padded_b2_t256_h4_d128_r64_ok : setup_gptj_padded_b2_t256_h4_d128_r64.ok :=
  ⟨Or.inl rfl,
    ⟨1, rfl⟩,
    ⟨6, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- the host test case (source lines 323-337): `B = 1`, `T = 2048`, `H = 4`, `D = 128`, rotary_dim `128`, offset `0`, packed, `N = 4` sequences (`cu_seqlens` i64), `NT = 130` chunks, GPT-J; `BT = 16`, `BD = 128` (the host's formulas, 132 SMs). -/
def setup_gptj_packed_b1_t2048_h4_d128_r128_n4_i64 : Inst where
  idx := .i64
  B := 1
  T := 2048
  H := 4
  D := 128
  R := 64
  TR := 2048
  BT := 16
  BD := 128
  N := 4
  NT := 130
  off := 0
  isVarlen := true
  interleaved := true
  x := ⟨1099511627776, 1048576⟩
  cos := ⟨2199023255552, 131072⟩
  sin := ⟨3298534883328, 131072⟩
  y := ⟨4398046511104, 1048576⟩
  cu := ⟨5497558138880, 5⟩
  ci := ⟨6597069766656, 260⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_gptj_packed_b1_t2048_h4_d128_r128_n4_i64_ok : setup_gptj_packed_b1_t2048_h4_d128_r128_n4_i64.ok :=
  ⟨Or.inr rfl,
    ⟨4, rfl⟩,
    ⟨7, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- the host test case (source lines 323-337): `B = 1`, `T = 4096`, `H = 4`, `D = 256`, rotary_dim `256`, offset `0`, packed, `N = 4` sequences (`cu_seqlens` i32), `NT = 129` chunks, GPT-J; `BT = 32`, `BD = 256` (the host's formulas, 132 SMs). -/
def setup_gptj_packed_b1_t4096_h4_d256_r256_n4_i32 : Inst where
  idx := .i32
  B := 1
  T := 4096
  H := 4
  D := 256
  R := 128
  TR := 4096
  BT := 32
  BD := 256
  N := 4
  NT := 129
  off := 0
  isVarlen := true
  interleaved := true
  x := ⟨1099511627776, 4194304⟩
  cos := ⟨2199023255552, 524288⟩
  sin := ⟨3298534883328, 524288⟩
  y := ⟨4398046511104, 4194304⟩
  cu := ⟨5497558138880, 5⟩
  ci := ⟨6597069766656, 258⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_gptj_packed_b1_t4096_h4_d256_r256_n4_i32_ok : setup_gptj_packed_b1_t4096_h4_d256_r256_n4_i32.ok :=
  ⟨Or.inl rfl,
    ⟨5, rfl⟩,
    ⟨8, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- the host test case (source lines 323-337): `B = 1`, `T = 777`, `H = 2`, `D = 64`, rotary_dim `32`, offset `0`, packed, `N = 9` sequences (`cu_seqlens` i32), `NT = 103` chunks, GPT-J; `BT = 8`, `BD = 32` (the host's formulas, 132 SMs). -/
def setup_gptj_packed_b1_t777_h2_d64_r32_n9_i32 : Inst where
  idx := .i32
  B := 1
  T := 777
  H := 2
  D := 64
  R := 16
  TR := 777
  BT := 8
  BD := 32
  N := 9
  NT := 103
  off := 0
  isVarlen := true
  interleaved := true
  x := ⟨1099511627776, 99456⟩
  cos := ⟨2199023255552, 12432⟩
  sin := ⟨3298534883328, 12432⟩
  y := ⟨4398046511104, 99456⟩
  cu := ⟨5497558138880, 10⟩
  ci := ⟨6597069766656, 206⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_gptj_packed_b1_t777_h2_d64_r32_n9_i32_ok : setup_gptj_packed_b1_t777_h2_d64_r32_n9_i32.ok :=
  ⟨Or.inl rfl,
    ⟨3, rfl⟩,
    ⟨5, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- the host test case (source lines 323-337): `B = 1`, `T = 5`, `H = 2`, `D = 128`, rotary_dim `128`, offset `0`, packed, `N = 5` sequences (`cu_seqlens` i64), `NT = 5` chunks, GPT-J; `BT = 1`, `BD = 128` (the host's formulas, 132 SMs). -/
def setup_gptj_packed_b1_t5_h2_d128_r128_n5_i64 : Inst where
  idx := .i64
  B := 1
  T := 5
  H := 2
  D := 128
  R := 64
  TR := 5
  BT := 1
  BD := 128
  N := 5
  NT := 5
  off := 0
  isVarlen := true
  interleaved := true
  x := ⟨1099511627776, 1280⟩
  cos := ⟨2199023255552, 320⟩
  sin := ⟨3298534883328, 320⟩
  y := ⟨4398046511104, 1280⟩
  cu := ⟨5497558138880, 6⟩
  ci := ⟨6597069766656, 10⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_gptj_packed_b1_t5_h2_d128_r128_n5_i64_ok : setup_gptj_packed_b1_t5_h2_d128_r128_n5_i64.ok :=
  ⟨Or.inr rfl,
    ⟨0, rfl⟩,
    ⟨7, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- the host test case (source lines 323-337): `B = 4`, `T = 8192`, `H = 32`, `D = 128`, rotary_dim `128`, offset `0`, padded, GPT-J; `BT = 64`, `BD = 128` (the host's formulas, 132 SMs). -/
def setup_gptj_padded_b4_t8192_h32_d128_r128 : Inst where
  idx := .i32
  B := 4
  T := 8192
  H := 32
  D := 128
  R := 64
  TR := 8192
  BT := 64
  BD := 128
  N := 4
  NT := 128
  off := 0
  isVarlen := false
  interleaved := true
  x := ⟨1099511627776, 134217728⟩
  cos := ⟨2199023255552, 524288⟩
  sin := ⟨3298534883328, 524288⟩
  y := ⟨4398046511104, 134217728⟩
  cu := ⟨5497558138880, 0⟩
  ci := ⟨6597069766656, 0⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_gptj_padded_b4_t8192_h32_d128_r128_ok : setup_gptj_padded_b4_t8192_h32_d128_r128.ok :=
  ⟨Or.inl rfl,
    ⟨6, rfl⟩,
    ⟨7, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- the host test case (source lines 323-337): `B = 1`, `T = 32768`, `H = 32`, `D = 128`, rotary_dim `128`, offset `0`, packed, `N = 16` sequences (`cu_seqlens` i32), `NT = 262` chunks, GPT-J; `BT = 128`, `BD = 128` (the host's formulas, 132 SMs). -/
def setup_gptj_packed_b1_t32768_h32_d128_r128_n16_i32 : Inst where
  idx := .i32
  B := 1
  T := 32768
  H := 32
  D := 128
  R := 64
  TR := 32768
  BT := 128
  BD := 128
  N := 16
  NT := 262
  off := 0
  isVarlen := true
  interleaved := true
  x := ⟨1099511627776, 134217728⟩
  cos := ⟨2199023255552, 2097152⟩
  sin := ⟨3298534883328, 2097152⟩
  y := ⟨4398046511104, 134217728⟩
  cu := ⟨5497558138880, 17⟩
  ci := ⟨6597069766656, 524⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_gptj_packed_b1_t32768_h32_d128_r128_n16_i32_ok : setup_gptj_packed_b1_t32768_h32_d128_r128_n16_i32.ok :=
  ⟨Or.inl rfl,
    ⟨7, rfl⟩,
    ⟨7, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- decoding: one token per sequence at the cache length 4095 (fla/layers/attn.py:113-115): `B = 8`, `T = 1`, `H = 32`, `D = 128`, rotary_dim `128`, offset `4095`, padded, GPT-NeoX; `BT = 1`, `BD = 128` (the host's formulas, 132 SMs). -/
def setup_neox_padded_b8_t1_h32_d128_r128_off4095 : Inst where
  idx := .i32
  B := 8
  T := 1
  H := 32
  D := 128
  R := 64
  TR := 4096
  BT := 1
  BD := 128
  N := 8
  NT := 1
  off := 4095
  isVarlen := false
  interleaved := false
  x := ⟨1099511627776, 32768⟩
  cos := ⟨2199023255552, 262144⟩
  sin := ⟨3298534883328, 262144⟩
  y := ⟨4398046511104, 32768⟩
  cu := ⟨5497558138880, 0⟩
  ci := ⟨6597069766656, 0⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_neox_padded_b8_t1_h32_d128_r128_off4095_ok : setup_neox_padded_b8_t1_h32_d128_r128_off4095.ok :=
  ⟨Or.inl rfl,
    ⟨0, rfl⟩,
    ⟨7, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- decoding, GPT-J: `B = 8`, `T = 1`, `H = 32`, `D = 128`, rotary_dim `128`, offset `4095`, padded, GPT-J; `BT = 1`, `BD = 128` (the host's formulas, 132 SMs). -/
def setup_gptj_padded_b8_t1_h32_d128_r128_off4095 : Inst where
  idx := .i32
  B := 8
  T := 1
  H := 32
  D := 128
  R := 64
  TR := 4096
  BT := 1
  BD := 128
  N := 8
  NT := 1
  off := 4095
  isVarlen := false
  interleaved := true
  x := ⟨1099511627776, 32768⟩
  cos := ⟨2199023255552, 262144⟩
  sin := ⟨3298534883328, 262144⟩
  y := ⟨4398046511104, 32768⟩
  cu := ⟨5497558138880, 0⟩
  ci := ⟨6597069766656, 0⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_gptj_padded_b8_t1_h32_d128_r128_off4095_ok : setup_gptj_padded_b8_t1_h32_d128_r128_off4095.ok :=
  ⟨Or.inl rfl,
    ⟨0, rfl⟩,
    ⟨7, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- fla's Transformer config: hidden 2048, 32 heads, head dim 64: `B = 4`, `T = 2048`, `H = 32`, `D = 64`, rotary_dim `64`, offset `0`, padded, GPT-NeoX; `BT = 16`, `BD = 64` (the host's formulas, 132 SMs). -/
def setup_neox_padded_b4_t2048_h32_d64_r64 : Inst where
  idx := .i32
  B := 4
  T := 2048
  H := 32
  D := 64
  R := 32
  TR := 2048
  BT := 16
  BD := 64
  N := 4
  NT := 128
  off := 0
  isVarlen := false
  interleaved := false
  x := ⟨1099511627776, 16777216⟩
  cos := ⟨2199023255552, 65536⟩
  sin := ⟨3298534883328, 65536⟩
  y := ⟨4398046511104, 16777216⟩
  cu := ⟨5497558138880, 0⟩
  ci := ⟨6597069766656, 0⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_neox_padded_b4_t2048_h32_d64_r64_ok : setup_neox_padded_b4_t2048_h32_d64_r64.ok :=
  ⟨Or.inl rfl,
    ⟨4, rfl⟩,
    ⟨6, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- one key head (tests: 1 key head): `B = 2`, `T = 2048`, `H = 1`, `D = 128`, rotary_dim `128`, offset `0`, padded, GPT-J; `BT = 16`, `BD = 128` (the host's formulas, 132 SMs). -/
def setup_gptj_padded_b2_t2048_h1_d128_r128 : Inst where
  idx := .i32
  B := 2
  T := 2048
  H := 1
  D := 128
  R := 64
  TR := 2048
  BT := 16
  BD := 128
  N := 2
  NT := 128
  off := 0
  isVarlen := false
  interleaved := true
  x := ⟨1099511627776, 524288⟩
  cos := ⟨2199023255552, 131072⟩
  sin := ⟨3298534883328, 131072⟩
  y := ⟨4398046511104, 524288⟩
  cu := ⟨5497558138880, 0⟩
  ci := ⟨6597069766656, 0⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_gptj_padded_b2_t2048_h1_d128_r128_ok : setup_gptj_padded_b2_t2048_h1_d128_r128.ok :=
  ⟨Or.inl rfl,
    ⟨4, rfl⟩,
    ⟨7, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- partial rotary, rotary_dim 64 of D 256 (tests/modules/test_rotary.py:165-172): `B = 2`, `T = 2048`, `H = 4`, `D = 256`, rotary_dim `64`, offset `0`, padded, GPT-NeoX; `BT = 16`, `BD = 64` (the host's formulas, 132 SMs). -/
def setup_neox_padded_b2_t2048_h4_d256_r64 : Inst where
  idx := .i32
  B := 2
  T := 2048
  H := 4
  D := 256
  R := 32
  TR := 2048
  BT := 16
  BD := 64
  N := 2
  NT := 128
  off := 0
  isVarlen := false
  interleaved := false
  x := ⟨1099511627776, 4194304⟩
  cos := ⟨2199023255552, 65536⟩
  sin := ⟨3298534883328, 65536⟩
  y := ⟨4398046511104, 4194304⟩
  cu := ⟨5497558138880, 0⟩
  ci := ⟨6597069766656, 0⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_neox_padded_b2_t2048_h4_d256_r64_ok : setup_neox_padded_b2_t2048_h4_d256_r64.ok :=
  ⟨Or.inl rfl,
    ⟨4, rfl⟩,
    ⟨6, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- partial rotary, GPT-J: `B = 2`, `T = 2048`, `H = 4`, `D = 256`, rotary_dim `64`, offset `0`, padded, GPT-J; `BT = 16`, `BD = 64` (the host's formulas, 132 SMs). -/
def setup_gptj_padded_b2_t2048_h4_d256_r64 : Inst where
  idx := .i32
  B := 2
  T := 2048
  H := 4
  D := 256
  R := 32
  TR := 2048
  BT := 16
  BD := 64
  N := 2
  NT := 128
  off := 0
  isVarlen := false
  interleaved := true
  x := ⟨1099511627776, 4194304⟩
  cos := ⟨2199023255552, 65536⟩
  sin := ⟨3298534883328, 65536⟩
  y := ⟨4398046511104, 4194304⟩
  cu := ⟨5497558138880, 0⟩
  ci := ⟨6597069766656, 0⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_gptj_padded_b2_t2048_h4_d256_r64_ok : setup_gptj_padded_b2_t2048_h4_d256_r64.ok :=
  ⟨Or.inl rfl,
    ⟨4, rfl⟩,
    ⟨6, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- one packed sequence, int64 cu_seqlens: `B = 1`, `T = 4096`, `H = 4`, `D = 128`, rotary_dim `128`, offset `0`, packed, `N = 1` sequences (`cu_seqlens` i64), `NT = 128` chunks, GPT-NeoX; `BT = 32`, `BD = 128` (the host's formulas, 132 SMs). -/
def setup_neox_packed_b1_t4096_h4_d128_r128_n1_i64 : Inst where
  idx := .i64
  B := 1
  T := 4096
  H := 4
  D := 128
  R := 64
  TR := 4096
  BT := 32
  BD := 128
  N := 1
  NT := 128
  off := 0
  isVarlen := true
  interleaved := false
  x := ⟨1099511627776, 2097152⟩
  cos := ⟨2199023255552, 262144⟩
  sin := ⟨3298534883328, 262144⟩
  y := ⟨4398046511104, 2097152⟩
  cu := ⟨5497558138880, 2⟩
  ci := ⟨6597069766656, 256⟩
  offT := false
  offD := .i32
  offs := ⟨7696581394432, 0⟩

theorem setup_neox_packed_b1_t4096_h4_d128_r128_n1_i64_ok : setup_neox_packed_b1_t4096_h4_d128_r128_n1_i64.ok :=
  ⟨Or.inr rfl,
    ⟨5, rfl⟩,
    ⟨7, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun h => absurd h (by decide),
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩
/-- batched generation's prefill under left padding (`fla/layers/attn.py:117-119`): `B = 4`, `T = 512`, `H = 32`, `D = 64`, rotary_dim `64`, a tensor of `int32` offsets (`-pad`, negative), `TR = 2048`, padded, GPT-NeoX; `BT = 4`, `BD = 64` (the host's formulas, 132 SMs). -/
def setup_neox_padded_b4_t512_h32_d64_r64_offt_i32 : Inst where
  idx := .i32
  B := 4
  T := 512
  H := 32
  D := 64
  R := 32
  TR := 2048
  BT := 4
  BD := 64
  N := 4
  NT := 128
  off := 0
  isVarlen := false
  interleaved := false
  x := ⟨1099511627776, 4194304⟩
  cos := ⟨2199023255552, 65536⟩
  sin := ⟨3298534883328, 65536⟩
  y := ⟨4398046511104, 4194304⟩
  cu := ⟨5497558138880, 0⟩
  ci := ⟨6597069766656, 0⟩
  offT := true
  offD := .i32
  offs := ⟨7696581394432, 4⟩

theorem setup_neox_padded_b4_t512_h32_d64_r64_offt_i32_ok : setup_neox_padded_b4_t512_h32_d64_r64_offt_i32.ok :=
  ⟨Or.inl rfl,
    ⟨2, rfl⟩,
    ⟨6, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun _ => Or.inl rfl,
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- batched generation's decoding step under left padding (`fla/layers/attn.py:117-119`): `B = 8`, `T = 1`, `H = 32`, `D = 64`, rotary_dim `64`, a tensor of `int32` offsets (the cache's length minus the padding), `TR = 2048`, padded, GPT-NeoX; `BT = 1`, `BD = 64` (the host's formulas, 132 SMs). -/
def setup_neox_padded_b8_t1_h32_d64_r64_offt_i32 : Inst where
  idx := .i32
  B := 8
  T := 1
  H := 32
  D := 64
  R := 32
  TR := 2048
  BT := 1
  BD := 64
  N := 8
  NT := 1
  off := 0
  isVarlen := false
  interleaved := false
  x := ⟨1099511627776, 16384⟩
  cos := ⟨2199023255552, 65536⟩
  sin := ⟨3298534883328, 65536⟩
  y := ⟨4398046511104, 16384⟩
  cu := ⟨5497558138880, 0⟩
  ci := ⟨6597069766656, 0⟩
  offT := true
  offD := .i32
  offs := ⟨7696581394432, 8⟩

theorem setup_neox_padded_b8_t1_h32_d64_r64_offt_i32_ok : setup_neox_padded_b8_t1_h32_d64_r64_offt_i32.ok :=
  ⟨Or.inl rfl,
    ⟨0, rfl⟩,
    ⟨6, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun _ => Or.inl rfl,
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- batched generation's prefill under left padding (`fla/layers/attn.py:117-119`): `B = 4`, `T = 512`, `H = 32`, `D = 64`, rotary_dim `64`, a tensor of `int32` offsets (`-pad`, negative), `TR = 2048`, padded, GPT-J; `BT = 4`, `BD = 64` (the host's formulas, 132 SMs). -/
def setup_gptj_padded_b4_t512_h32_d64_r64_offt_i32 : Inst where
  idx := .i32
  B := 4
  T := 512
  H := 32
  D := 64
  R := 32
  TR := 2048
  BT := 4
  BD := 64
  N := 4
  NT := 128
  off := 0
  isVarlen := false
  interleaved := true
  x := ⟨1099511627776, 4194304⟩
  cos := ⟨2199023255552, 65536⟩
  sin := ⟨3298534883328, 65536⟩
  y := ⟨4398046511104, 4194304⟩
  cu := ⟨5497558138880, 0⟩
  ci := ⟨6597069766656, 0⟩
  offT := true
  offD := .i32
  offs := ⟨7696581394432, 4⟩

theorem setup_gptj_padded_b4_t512_h32_d64_r64_offt_i32_ok : setup_gptj_padded_b4_t512_h32_d64_r64_offt_i32.ok :=
  ⟨Or.inl rfl,
    ⟨2, rfl⟩,
    ⟨6, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun _ => Or.inl rfl,
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- batched generation's decoding step under left padding (`fla/layers/attn.py:117-119`): `B = 8`, `T = 1`, `H = 32`, `D = 64`, rotary_dim `64`, a tensor of `int32` offsets (the cache's length minus the padding), `TR = 2048`, padded, GPT-J; `BT = 1`, `BD = 64` (the host's formulas, 132 SMs). -/
def setup_gptj_padded_b8_t1_h32_d64_r64_offt_i32 : Inst where
  idx := .i32
  B := 8
  T := 1
  H := 32
  D := 64
  R := 32
  TR := 2048
  BT := 1
  BD := 64
  N := 8
  NT := 1
  off := 0
  isVarlen := false
  interleaved := true
  x := ⟨1099511627776, 16384⟩
  cos := ⟨2199023255552, 65536⟩
  sin := ⟨3298534883328, 65536⟩
  y := ⟨4398046511104, 16384⟩
  cu := ⟨5497558138880, 0⟩
  ci := ⟨6597069766656, 0⟩
  offT := true
  offD := .i32
  offs := ⟨7696581394432, 8⟩

theorem setup_gptj_padded_b8_t1_h32_d64_r64_offt_i32_ok : setup_gptj_padded_b8_t1_h32_d64_r64_offt_i32.ok :=
  ⟨Or.inl rfl,
    ⟨0, rfl⟩,
    ⟨6, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun _ => Or.inl rfl,
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- a tensor of `int64` offsets (the host's other dtype, line 227): `B = 2`, `T = 2048`, `H = 4`, `D = 128`, rotary_dim `128`, `TR = 4096`, padded, GPT-NeoX; `BT = 16`, `BD = 128` (the host's formulas, 132 SMs). -/
def setup_neox_padded_b2_t2048_h4_d128_r128_offt_i64 : Inst where
  idx := .i32
  B := 2
  T := 2048
  H := 4
  D := 128
  R := 64
  TR := 4096
  BT := 16
  BD := 128
  N := 2
  NT := 128
  off := 0
  isVarlen := false
  interleaved := false
  x := ⟨1099511627776, 2097152⟩
  cos := ⟨2199023255552, 262144⟩
  sin := ⟨3298534883328, 262144⟩
  y := ⟨4398046511104, 2097152⟩
  cu := ⟨5497558138880, 0⟩
  ci := ⟨6597069766656, 0⟩
  offT := true
  offD := .i64
  offs := ⟨7696581394432, 2⟩

theorem setup_neox_padded_b2_t2048_h4_d128_r128_offt_i64_ok : setup_neox_padded_b2_t2048_h4_d128_r128_offt_i64.ok :=
  ⟨Or.inl rfl,
    ⟨4, rfl⟩,
    ⟨7, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun _ => Or.inr rfl,
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-- packed sequences with a tensor of `int64` offsets: `T = 777`, `H = 2`, `D = 64`, rotary_dim `32`, `cu_seqlens = [0, 100, 300, 777]` `int32`, `TR = 1024`, GPT-NeoX; `BT = 8`, `BD = 32` (the host's formulas, 132 SMs). -/
def setup_neox_packed_b1_t777_h2_d64_r32_n3_i32_offt_i64 : Inst where
  idx := .i32
  B := 1
  T := 777
  H := 2
  D := 64
  R := 16
  TR := 1024
  BT := 8
  BD := 32
  N := 3
  NT := 98
  off := 0
  isVarlen := true
  interleaved := false
  x := ⟨1099511627776, 99456⟩
  cos := ⟨2199023255552, 16384⟩
  sin := ⟨3298534883328, 16384⟩
  y := ⟨4398046511104, 99456⟩
  cu := ⟨5497558138880, 4⟩
  ci := ⟨6597069766656, 196⟩
  offT := true
  offD := .i64
  offs := ⟨7696581394432, 3⟩

theorem setup_neox_packed_b1_t777_h2_d64_r32_n3_i32_offt_i64_ok : setup_neox_packed_b1_t777_h2_d64_r32_n3_i32_offt_i64.ok :=
  ⟨Or.inl rfl,
    ⟨3, rfl⟩,
    ⟨5, rfl⟩,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    bytes_disj (by decide),
    by decide,
    fun _ => Or.inr rfl,
    by decide,
    bytes_disj (by decide),
    by decide,
    by decide,
    by decide,
    by decide⟩

/-! ## Satisfiable -/

/-- Some covered instance and input exist: the host's one-token case with every byte `0`. -/
theorem claim_satisfiable : claim.Satisfiable := by
  have hx : setup_neox_padded_b1_t1_h1_d64_r64.x.Valid zeroMem :=
    zeroMem_valid (by norm_num [setup_neox_padded_b1_t1_h1_d64_r64])
      (by norm_num [setup_neox_padded_b1_t1_h1_d64_r64, DType.bytes])
      (by norm_num [setup_neox_padded_b1_t1_h1_d64_r64, DType.bytes])
  have hy : setup_neox_padded_b1_t1_h1_d64_r64.y.Valid zeroMem :=
    zeroMem_valid (by norm_num [setup_neox_padded_b1_t1_h1_d64_r64])
      (by norm_num [setup_neox_padded_b1_t1_h1_d64_r64, DType.bytes])
      (by norm_num [setup_neox_padded_b1_t1_h1_d64_r64, DType.bytes])
  have hc : setup_neox_padded_b1_t1_h1_d64_r64.cos.Valid zeroMem :=
    zeroMem_valid (by norm_num [setup_neox_padded_b1_t1_h1_d64_r64])
      (by norm_num [setup_neox_padded_b1_t1_h1_d64_r64, DType.bytes])
      (by norm_num [setup_neox_padded_b1_t1_h1_d64_r64, DType.bytes])
  have hs : setup_neox_padded_b1_t1_h1_d64_r64.sin.Valid zeroMem :=
    zeroMem_valid (by norm_num [setup_neox_padded_b1_t1_h1_d64_r64])
      (by norm_num [setup_neox_padded_b1_t1_h1_d64_r64, DType.bytes])
      (by norm_num [setup_neox_padded_b1_t1_h1_d64_r64, DType.bytes])
  refine ⟨setup_neox_padded_b1_t1_h1_d64_r64, zeroMem, setup_neox_padded_b1_t1_h1_d64_r64_ok,
    ⟨hx, hy, hc, hs, ?_, ?_, ?_, fun h => absurd h (by decide), fun h => absurd h (by decide),
      fun h => absurd h (by decide)⟩⟩
  · intro j hj _
    exact ⟨_, zeroMem_bfAt hx (lt_of_lt_of_le hj setup_neox_padded_b1_t1_h1_d64_r64_ok.x_len), zero_xok⟩
  · intro n l k hn hl _ hk
    have h : ((l : Int) + offAt setup_neox_padded_b1_t1_h1_d64_r64 zeroMem n).toNat *
        setup_neox_padded_b1_t1_h1_d64_r64.R + k < setup_neox_padded_b1_t1_h1_d64_r64.cos.len := by
      simp only [setup_neox_padded_b1_t1_h1_d64_r64, offAt, lenAt, nSeq] at hn hl hk ⊢; simp at hl ⊢; omega
    exact ⟨_, zeroMem_bfAt hc h, zero_tabok⟩
  · intro n l k hn hl _ hk
    have h : ((l : Int) + offAt setup_neox_padded_b1_t1_h1_d64_r64 zeroMem n).toNat *
        setup_neox_padded_b1_t1_h1_d64_r64.R + k < setup_neox_padded_b1_t1_h1_d64_r64.sin.len := by
      simp only [setup_neox_padded_b1_t1_h1_d64_r64, offAt, lenAt, nSeq] at hn hl hk ⊢; simp at hl ⊢; omega
    exact ⟨_, zeroMem_bfAt hs h, zero_tabok⟩

set_option linter.unusedTactic false in
set_option linter.unreachableTactic false in
set_option linter.unusedSimpArgs false in
/-- **The translation is Triton's program on every covered launch**: its range assumptions hold (`modelOk`), and every covered launch is at a translated signature. -/
theorem translation_ok (d : Inst) (h : Inst.ok d) : modelOk d := by
  obtain ⟨e, he⟩ := h.bd_pow2
  have hBD : 1 ≤ d.BD := by rw [he]; exact Nat.one_le_two_pow
  have hBT := h.block_le
  have h1 : d.BT < 2 ^ 31 := by nlinarith
  have h2 : d.H < 2 ^ 16 := h.grid_h
  have h3 : d.D ≤ 256 := h.d_le
  have h4 : d.TR < 2 ^ 31 := h.tr_i32
  have h5 : 2 * d.R ≤ d.D := h.r_d
  have h6 := h.idx_ok
  have h7 := h.offs_i32
  have h8 := h.off_zero
  have h10 := h.offD_ok
  clear h he hBT
  obtain ⟨idx, B, T, H, D, R, TR, BT, BD, N, NT, off, offT, offD, vl, il, x, cos, sin, y, cu, ci, offs⟩ := d
  dsimp only at *
  have e0 : (IntV.ofNat 0 : I32) = { bits := 0#32 } := rfl
  rcases h6 with rfl | rfl <;> cases offT
  all_goals first
    | (have h9 := h7 rfl; subst h9; simp only [modelOk, Translated.Claims.RotaryVarlen.rotary_embedding_kernel_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i32_off_int_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i32_off_i32_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i32_off_i64_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i64_off_int_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i64_off_i32_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i64_off_i64_ok]; omega)
    | (have h9 := h8 rfl; subst h9; rcases h10 rfl with rfl | rfl <;> simp only [e0, modelOk, Translated.Claims.RotaryVarlen.rotary_embedding_kernel_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i32_off_int_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i32_off_i32_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i32_off_i64_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i64_off_int_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i64_off_i32_ok, Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i64_off_i64_ok] <;> omega)

end Claims.RotaryVarlen
