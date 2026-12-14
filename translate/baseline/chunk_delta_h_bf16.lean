import TVA

/-!
# `chunk_delta_h_bf16`: the chunked gated delta rule's state recurrence, forward, fla

The kernel is `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` of `source/chunk_delta_h.py`
(lines 58–349), which calls the `@triton.jit` helper `exp2` (lines 47–48); it reads the
module-level names `triton` and `tl` (lines 43–44). The host `chunk_gated_delta_rule_fwd_h`
(lines 398–467) launches it on `bfloat16` `k` (`[B, T, H, K]`), `w` (`[B, T, HV, K]`), `u`
(`[B, T, HV, V]`), an optional `float32` gate `g` (`[B, T, HV]`), an optional `float32` initial state
`h0` (`[N, HV, K, V]`), and writes `h` (`[B, NT, HV, K, V]`, `bfloat16`), `v_new` (like `u`) and,
when asked, the `float32` final state `ht` (`[N, HV, K, V]`), over fixed-length rows or a packed
variable-length batch (`cu_seqlens`), with `BT = 64`, `BV = 32` (`SETUP.md`). One program takes one
sequence, one value head and one block of `32` value columns, and runs over the sequence's chunks
of `64` tokens, carrying the `float32` state.

What is claimed: every covered launch ends normally; for every sequence `n`, value head `hv` and
value column `j`, every `v_new` element and every element of the stored states `h[t]` holds a
`bfloat16` value, and there are `float32` states `Y 0, …, Y (nch n)` such that `Y 0` is the initial
state (`0` without one), each stored state `h[t]` is the exact `bfloat16` rounding of `Y t`, `ht` is
the last of them, and each `Y (t + 1)` is within `errStep t` of one exact step `Step t` of the
recurrence from `Y t` (the new values computed from `h[t]`, which the kernel's `w` dots read); each
new value is within `tolV` of `vrefS`, `u − w·h[t]`. The numeric clauses hold when the inputs meet
`Vals` and the stored states of the chunk and of every earlier chunk meet `StOk`. Every byte outside
`h`, `v_new` and (when stored) `ht` is unchanged.

The conditions: `H` divides `HV`; `K ≤ 256`; the sizes, the grid and the `int32` arguments and
products within their ranges; `T ≤ 2^22` tokens and at most `8192` sequences and rows; fixed length
with `N = B`, or variable length with `B = 1` and `cu_seqlens` (`int32` or `int64`) from `0`,
nondecreasing, ending at `T`; the buffers hold their tensors; the outputs share no byte with each
other or with the inputs; on a variable-length launch `chunk_offsets` is what the host builds.

The tolerances rest on the device facts for `tl.dot` of `bfloat16` operands and for `tl.math.exp2`
on `float32` (`Device`).

* The model: `chunk_step`, `body_rest`, `fwd_kernel_h`, `model`, `launch`.
* The conditions: `Inst`, `Inst.ok`, `Pre` (with the host's `chunk_offsets`, `cbase`).
* The specification: `Post`.
* The claim: `claim`; the checks: `claim_satisfiable` and the covered instances of the setup
  (`setup_*_ok`).
-/

namespace Claims.ChunkDeltaH

open TVA

/-- `BT = chunk_size = 64` (the host's default, line 406) and `BV = 32` (the host's
configuration, line 436). -/
def BT : Nat := 64
def BV : Nat := 32

<<translation>>

namespace Claims.ChunkDeltaH

open TVA

/-! ## The conditions -/

/-- What the host chooses: one launch of `chunk_gated_delta_rule_fwd_h(k, w, u, g,
initial_state, output_final_state, cu_seqlens=…)` with `gk = None`, `chunk_size = 64`,
`save_new_value = True`, `g` given or `None`, `state_v_first` either way (`SETUP.md`). The tensors are contiguous, given
by their storage (`Buf`); `cu_seqlens`' entries are part of the instance. -/
structure Inst where
  /-- `IS_VARLEN = cu_seqlens is not None`. -/
  varlen : Bool
  /-- `USE_G = g is not None` (the gated delta rule passes the gate; the delta rule passes
  `g = None`). -/
  useG : Bool
  /-- `USE_INITIAL_STATE = initial_state is not None`. -/
  useH0 : Bool
  /-- `STORE_FINAL_STATE = output_final_state`. -/
  storeHt : Bool
  /-- `STATE_V_FIRST = state_v_first`: the state, `h`, `h0` and `ht` in the `[V, K]` layout. -/
  vf : Bool
  /-- `B, T, H, K = k.shape`; `HV = u.shape[2]`, `V = u.shape[3]`. -/
  B : Nat
  T : Nat
  H : Nat
  HV : Nat
  K : Nat
  V : Nat
  /-- Variable length: the number of sequences `N` (`cu_seqlens` has `N + 1` entries); fixed
  length: `N = B`. -/
  N : Nat
  /-- Variable length: `cu_seqlens`' dtype (`int32` or `int64`) and its entries. -/
  cuD : DType
  cuVal : Nat → cuD.Val
  /-- The storages: `k`, `w`, `u` (`bfloat16`), `g` (`float32`, when given), `h`, `v_new` (`bfloat16`,
  allocated by the host), `h0` (`float32`, when given), `ht` (`float32`, allocated by the host when
  asked), `cu_seqlens` and `chunk_offsets` (`int64`, built by the host) on a variable-length
  launch. -/
  k : Buf .bf16
  w : Buf .bf16
  u : Buf .bf16
  g : Buf .f32
  h : Buf .bf16
  vn : Buf .bf16
  h0 : Buf .f32
  ht : Buf .f32
  cu : Buf cuD
  co : Buf .i64

/-- An integer table entry (`int32`/`int64`) as an integer. -/
def entryInt : (dt : DType) → dt.Val → Int
  | .i32, x => x.toInt
  | .i64, x => x.toInt
  | _, _ => 0

/-- `cu_seqlens[i]`. -/
def cuAt (d : Inst) (i : Nat) : Nat := (entryInt d.cuD (d.cuVal i)).toNat

/-- Sequence `n`'s batch row, its first token in that row, and its length: row `n`, from `0`,
`T` tokens (fixed length); row `0`, from `cu_seqlens[n]` to `cu_seqlens[n+1]` (variable length). -/
def rowOf (d : Inst) (n : Nat) : Nat := if d.varlen then 0 else n
def startOf (d : Inst) (n : Nat) : Nat := if d.varlen then cuAt d n else 0
def lenOf (d : Inst) (n : Nat) : Nat := if d.varlen then cuAt d (n + 1) - cuAt d n else d.T

/-- The number of chunks of sequence `n`, `cdiv(len, 64)`. -/
def nch (d : Inst) (n : Nat) : Nat := (lenOf d n + BT - 1) / BT

/-- Sequence `n`'s first chunk in `h`: `n·cdiv(T, 64)` (fixed length), or the chunks of the
sequences before it (`prepare_chunk_offsets`, lines 391–395). -/
def cbase (d : Inst) (n : Nat) : Nat :=
  if d.varlen then ((List.range n).map (nch d)).sum else n * ((d.T + BT - 1) / BT)

/-- `h.shape[1]`: `cdiv(T, 64)` (fixed length) or `len(chunk_indices)`, all the chunks of the
batch (variable length). -/
def NTt (d : Inst) : Nat := if d.varlen then cbase d d.N else (d.T + BT - 1) / BT

/-- The grid's size, `triton.cdiv(V, BV) · N · HV` (line 437). -/
def gridN (d : Inst) : Nat := (d.V + BV - 1) / BV * d.N * d.HV

/-- Contiguous element indices: `k[b, t, hk, c]`, `w[b, t, hv, c]`, `u`/`v_new[b, t, hv, j]`,
`g[b, t, hv]`, `h[c₀, hv, c, j]` with `c₀` the flat chunk index (`b·NT + chunk`), and
`h0`/`ht[n, hv, c, j]`, for state row `c < K` and value column `j < V`; with `STATE_V_FIRST` the
last two axes of `h`, `h0`, `ht` are `[V, K]` (`h[c₀, hv, j, c]`). -/
def kIdx (d : Inst) (b t hk c : Nat) : Nat := ((b * d.T + t) * d.H + hk) * d.K + c
def wIdx (d : Inst) (b t hv c : Nat) : Nat := ((b * d.T + t) * d.HV + hv) * d.K + c
def uIdx (d : Inst) (b t hv j : Nat) : Nat := ((b * d.T + t) * d.HV + hv) * d.V + j
def gIdx (d : Inst) (b t hv : Nat) : Nat := (b * d.T + t) * d.HV + hv
def hIdx (d : Inst) (c₀ hv c j : Nat) : Nat :=
  if d.vf then ((c₀ * d.HV + hv) * d.V + j) * d.K + c else ((c₀ * d.HV + hv) * d.K + c) * d.V + j
def sIdx (d : Inst) (n hv c j : Nat) : Nat :=
  if d.vf then ((n * d.HV + hv) * d.V + j) * d.K + c else ((n * d.HV + hv) * d.K + c) * d.V + j

/-- The instances covered (README, Conditions). -/
structure Inst.ok (d : Inst) : Prop where
  /-- Heads: `1 ≤ H`, `H` divides `HV ≥ 1` (the code base's grouped value heads), the grid within
  CUDA's limits. -/
  H_pos : 0 < d.H
  HV_pos : 0 < d.HV
  H_dvd : d.H ∣ d.HV
  HV_lt : d.HV < 2 ^ 16
  /-- `1 ≤ K ≤ 256` (the host asserts `K ≤ 256`), `1 ≤ V < 2^16`. -/
  K_pos : 0 < d.K
  K_le : d.K ≤ 256
  V_pos : 0 < d.V
  V_lt : d.V < 2 ^ 16
  /-- The compile-time products `HV*V` (lines 238, 242) are `int32` constants (real use: at most
  `32·128`). -/
  HVV_lt : d.HV * d.V < 2 ^ 31
  /-- At least one sequence; the grid `(cdiv(V, 32)·N·HV,)` has fewer than `2^31` programs. -/
  N_pos : 0 < d.N
  grid_lt : gridN d < 2 ^ 31
  /-- `T` is an `int32` argument, and line 97's `T + 63` does not wrap. -/
  T_lt : d.T + BT < 2 ^ 31
  /-- `T` is a context length (a row's tokens, or a packed batch's): at most `2^22` (README,
  Exclusions). -/
  T_ctx : d.T ≤ 2 ^ 22
  /-- The number of sequences `N` and of batch rows `B` are batch sizes: at most `8192` (README,
  Exclusions). -/
  N_batch : d.N ≤ 8192 ∧ d.B ≤ 8192
  /-- With the gate, line 247's `int32` `last_idx·HV` does not wrap (without it line 247 does not
  run). -/
  THV_lt : d.useG = true → d.T * d.HV < 2 ^ 31
  /-- Fixed length: `N = B ≥ 1`. -/
  fixed_N : d.varlen = false → d.N = d.B
  /-- `cu_seqlens` is an `int32` or `int64` pointer (on a fixed-length launch the host passes `None`,
  which the kernel never reads; only these two pointer types are translated). -/
  cuD_int : d.cuD = .i32 ∨ d.cuD = .i64
  /-- Variable length: `B = 1`, `cu_seqlens` starting at `0`, nondecreasing, ending at `T` (every
  token belongs to a sequence). -/
  var_B : d.varlen = true → d.B = 1
  var_cu0 : d.varlen = true → entryInt d.cuD (d.cuVal 0) = 0
  var_mono : d.varlen = true → ∀ n, n < d.N →
    entryInt d.cuD (d.cuVal n) ≤ entryInt d.cuD (d.cuVal (n + 1))
  var_end : d.varlen = true → entryInt d.cuD (d.cuVal d.N) = d.T
  /-- The storages hold the tensors. -/
  k_len : d.B * d.T * d.H * d.K ≤ d.k.len
  w_len : d.B * d.T * d.HV * d.K ≤ d.w.len
  u_len : d.B * d.T * d.HV * d.V ≤ d.u.len
  g_len : d.useG = true → d.B * d.T * d.HV ≤ d.g.len
  h_len : d.B * NTt d * d.HV * d.K * d.V ≤ d.h.len
  vn_len : d.B * d.T * d.HV * d.V ≤ d.vn.len
  h0_len : d.useH0 = true → d.N * d.HV * d.K * d.V ≤ d.h0.len
  ht_len : d.storeHt = true → d.N * d.HV * d.K * d.V ≤ d.ht.len
  cu_len : d.varlen = true → d.N + 1 ≤ d.cu.len
  co_len : d.varlen = true → d.N + 1 ≤ d.co.len
  /-- The outputs `h`, `v_new`, `ht` (fresh allocations, lines 432–435) share no byte with each
  other or with the inputs. -/
  disj_h : Disjoint d.h.bytes d.k.bytes ∧ Disjoint d.h.bytes d.w.bytes ∧
    Disjoint d.h.bytes d.u.bytes ∧ Disjoint d.h.bytes d.g.bytes ∧ Disjoint d.h.bytes d.vn.bytes ∧
    Disjoint d.h.bytes d.h0.bytes ∧ Disjoint d.h.bytes d.ht.bytes ∧
    Disjoint d.h.bytes d.cu.bytes ∧ Disjoint d.h.bytes d.co.bytes
  disj_vn : Disjoint d.vn.bytes d.k.bytes ∧ Disjoint d.vn.bytes d.w.bytes ∧
    Disjoint d.vn.bytes d.u.bytes ∧ Disjoint d.vn.bytes d.g.bytes ∧
    Disjoint d.vn.bytes d.h0.bytes ∧ Disjoint d.vn.bytes d.ht.bytes ∧
    Disjoint d.vn.bytes d.cu.bytes ∧ Disjoint d.vn.bytes d.co.bytes
  disj_ht : Disjoint d.ht.bytes d.k.bytes ∧ Disjoint d.ht.bytes d.w.bytes ∧
    Disjoint d.ht.bytes d.u.bytes ∧ Disjoint d.ht.bytes d.g.bytes ∧
    Disjoint d.ht.bytes d.h0.bytes ∧ Disjoint d.ht.bytes d.cu.bytes ∧
    Disjoint d.ht.bytes d.co.bytes

/-- The model of record: the machine translation of the kernel (`Translated`) at the instance's arguments. -/
def model (d : Inst) : Kernel :=
  Translated.Claims.ChunkDeltaH.fwd_kernel_h (d.k.ptr 0) (d.u.ptr 0) (d.w.ptr 0) (d.vn.ptr 0) (d.g.ptr 0) (d.h.ptr 0)
    (d.h0.ptr 0) (d.ht.ptr 0) d.cuD (d.cu.ptr 0) (d.co.ptr 0) (IntV.ofNat d.T)
    d.H d.HV d.K d.V BT BV d.useG d.useH0 d.storeHt d.vf d.varlen

/-- Where the model of record is Triton's program: the translation's range assumptions at the instance's arguments (`translation_ok`: every covered launch). -/
def modelOk (d : Inst) : Prop :=
  Translated.Claims.ChunkDeltaH.fwd_kernel_h_ok (d.k.ptr 0) (d.u.ptr 0) (d.w.ptr 0) (d.vn.ptr 0) (d.g.ptr 0) (d.h.ptr 0)
    (d.h0.ptr 0) (d.ht.ptr 0) d.cuD (d.cu.ptr 0) (d.co.ptr 0) (IntV.ofNat d.T)
    d.H d.HV d.K d.V BT BV d.useG d.useH0 d.storeHt d.vf d.varlen

/-- The host's launch (lines 437–466): the grid `(cdiv(V, 32)·N·HV,)`; the source's block shapes
(`[32]`: `o_v`, `m_v`; `[64]`: `o_k*`, `m_k*`, `o_t`, `m_t`, `b_g`; `[64, 32]`: the state blocks,
`b_v`, the `h`, `h0`, `ht`, `u`, `v_new` tiles; `[32, 64]`: the state blocks and tiles with
`STATE_V_FIRST`; `[64, 64]`: `b_w`, `b_k`; and the expanded `[64, 1]`, `[1, 32]`, `[32, 1]`, `[1, 64]`);
`enable_fp_fusion` Triton's default (`true`); `num_ctas = 1`, no `launch_pdl`, `debug = false`.
`num_warps = 4` and `num_stages = 3` are performance-only. -/
def launch (d : Inst) : Launch :=
  { grid := ![gridN d, 1, 1], fusion := true,
    blocks := [[BV], [BT], [BT, BV], [BV, BT], [BT, BT], [BT, 1], [1, BV], [BV, 1], [1, BT]] }

/-- The inputs covered: the buffers the launch reads or writes are valid (aligned, present; `g`
when given), and on a variable-length launch `cu_seqlens` holds its entries and `chunk_offsets` is what the host
builds (`prepare_chunk_offsets`: `chunk_offsets[n] = cbase n`, `n ≤ N`). Any float values:
`Post` says what holds when they are covered (`Vals`). -/
def Pre (d : Inst) (init : Mem) : Prop :=
  d.k.Valid init ∧ d.w.Valid init ∧ d.u.Valid init ∧ (d.useG = true → d.g.Valid init) ∧ d.h.Valid init ∧
    d.vn.Valid init ∧ (d.useH0 = true → d.h0.Valid init) ∧ (d.storeHt = true → d.ht.Valid init) ∧
    (d.varlen = true → d.cu.Valid init ∧ d.co.Valid init ∧ d.cu.Holds init d.cuVal ∧
      ∀ n, n ≤ d.N → init.read .i64 (d.co.ptr (n : Int)).addr = some (IntV.ofNat (cbase d n)))

/-! ## The specification -/

/-! ### The inputs' values -/

/-- Element `i` of a `bfloat16` buffer, if present, and its value (`0` when absent). -/
def rdB (m : Mem) (b : Buf .bf16) (i : Nat) : Option BF16 := m.read .bf16 (b.ptr (i : Int)).addr
def valB (m : Mem) (b : Buf .bf16) (i : Nat) : ℚ :=
  match rdB m b i with
  | some x => x.toRat
  | none => 0

/-- Element `i` of a `float32` buffer, if present, and its value (`0` when absent). -/
def rdF (m : Mem) (b : Buf .f32) (i : Nat) : Option F32 := m.read .f32 (b.ptr (i : Int)).addr
def valF (m : Mem) (b : Buf .f32) (i : Nat) : ℚ :=
  match rdF m b i with
  | some x => x.toRat
  | none => 0

/-- The key head of value head `hv`: `hv // (HV // H)`. -/
def kHead (d : Inst) (hv : Nat) : Nat := hv / (d.HV / d.H)

/-- Token `s` of sequence `n` (`s < len n`): `k[s, c]` of the key head of `hv`, `w[s, c]`,
`u[s, j]` and `g[s]` of value head `hv`, as exact values of the initial memory. -/
def kq (m : Mem) (d : Inst) (n hv s c : Nat) : ℚ :=
  valB m d.k (kIdx d (rowOf d n) (startOf d n + s) (kHead d hv) c)
def wq (m : Mem) (d : Inst) (n hv s c : Nat) : ℚ :=
  valB m d.w (wIdx d (rowOf d n) (startOf d n + s) hv c)
def uq (m : Mem) (d : Inst) (n hv s j : Nat) : ℚ :=
  valB m d.u (uIdx d (rowOf d n) (startOf d n + s) hv j)
def gq (m : Mem) (d : Inst) (n hv s : Nat) : ℚ :=
  valF m d.g (gIdx d (rowOf d n) (startOf d n + s) hv)

/-! ### Chunks -/

/-- The number of tokens of chunk `t` of sequence `n`: `min(64, len − 64t)`. -/
def cl (d : Inst) (n t : Nat) : Nat := min BT (lenOf d n - BT * t)

/-- The gate at chunk `t`'s last token, `g_last` (line 247); `0` without the gate. -/
noncomputable def glast (m : Mem) (d : Inst) (n hv t : Nat) : ℝ :=
  if d.useG then (gq m d n hv (BT * t + cl d n t - 1) : ℝ) else 0

/-- The decay exponent of token `i` of chunk `t`, `g_last − g` (line 250); `0` without the
gate. -/
noncomputable def dgv (m : Mem) (d : Inst) (n hv t i : Nat) : ℝ :=
  if d.useG then glast m d n hv t - (gq m d n hv (BT * t + i) : ℝ) else 0

/-- The chunk's decay `2^g_last` and token `i`'s factor `2^(g_last − g)` (both `1` without the
gate). -/
noncomputable def gam (m : Mem) (d : Inst) (n hv t : Nat) : ℝ := Real.rpow 2 (glast m d n hv t)
noncomputable def Gam (m : Mem) (d : Inst) (n hv t i : Nat) : ℝ := Real.rpow 2 (dgv m d n hv t i)

/-- Token `i` of chunk `t`: `k`, `w`, `u` as reals. -/
noncomputable def kc (m : Mem) (d : Inst) (n hv t i c : Nat) : ℝ := (kq m d n hv (BT * t + i) c : ℝ)
noncomputable def wc (m : Mem) (d : Inst) (n hv t i c : Nat) : ℝ := (wq m d n hv (BT * t + i) c : ℝ)
noncomputable def uc (m : Mem) (d : Inst) (n hv t i j : Nat) : ℝ := (uq m d n hv (BT * t + i) j : ℝ)

/-! ### The stored states, read back -/

/-- Row `c` of column `j` of the stored state `h[cbase n + t, hv]` (chunk `t` of sequence `n`), as
an exact value of the final memory (`0` when absent). -/
noncomputable def Hs (fin : Mem) (d : Inst) (n hv j t c : Nat) : ℝ :=
  (valB fin d.h (hIdx d (cbase d n + t) hv c j) : ℝ)

/-- The initial state's column: `h0[n, hv, :, j]`, or `0` without an initial state. -/
noncomputable def h0v (m : Mem) (d : Inst) (n hv j c : Nat) : ℝ :=
  if d.useH0 then (valF m d.h0 (sIdx d n hv c j) : ℝ) else 0

/-! ### The reference: one exact step of the state -/

/-- The exact new value of token `i` of chunk `t` from the stored state `h[t]`:
`u[i, j] − Σ_c w[i, c]·h[t][c, j]`. -/
noncomputable def vrefS (m fin : Mem) (d : Inst) (n hv j t i : Nat) : ℝ :=
  uc m d n hv t i j - ∑ c ∈ Finset.range d.K, wc m d n hv t i c * Hs fin d n hv j t c

/-- **One exact step of the gated delta rule's chunked recurrence** of chunk `t` (sequence `n`,
value head `hv`, value column `j`) from the state `y` entering it, with the new values from the
stored state `h[t]`: row `c` of `2^g_last·y + Σ_i k[i]ᵀ·2^(g_last − g_i)·(u[i, j] − w[i]·h[t])` over
the chunk's tokens `i`. The arithmetic is exact, `2^x` the real power; the inputs are exact values
of the initial memory and `h[t]` an exact value of the final memory. -/
noncomputable def Step (m fin : Mem) (d : Inst) (n hv j t : Nat) (y : Nat → ℝ) (c : Nat) : ℝ :=
  gam m d n hv t * y c +
    ∑ i ∈ Finset.range (cl d n t), kc m d n hv t i c * Gam m d n hv t i * vrefS m fin d n hv j t i

/-! ### Norms -/

/-- The Euclidean norm of the first `n` entries of `x`. -/
noncomputable def colNorm (n : Nat) (x : Nat → ℝ) : ℝ := Real.sqrt (∑ i ∈ Finset.range n, x i ^ 2)

/-- The spectral norm of the `m × n` matrix `A` (the largest singular value): the least `c ≥ 0`
with `colNorm m (A x) ≤ c · colNorm n x` for every `x`. -/
noncomputable def specNorm (m n : Nat) (A : Nat → Nat → ℝ) : ℝ :=
  sInf {c : ℝ | 0 ≤ c ∧ ∀ x : Nat → ℝ,
    colNorm m (fun a => ∑ b ∈ Finset.range n, A a b * x b) ≤ c * colNorm n x}

/-! ### The tolerances

Simple bounds (README, Tolerances: derived from the device facts as a fine bound, then relaxed):
the new value's tolerance is `2^-8` of `vAbs`, its magnitude `|u − w·h[t]|` with `2^-5` of its
operands' magnitudes `|u| + ‖w‖·‖h[t]‖`; a step's tolerance is `2^-8` of the gated `vAbs` through
`‖kᵀ‖₂`, `2^-15` of the same through `‖k‖_F` and of the decayed state `2^g_last·‖h[t]‖`, and an
absolute floor. Each quantity is a function of the inputs of chunk `t` and of the stored state
`h[t]`; none is carried from one chunk to the next. -/

/-- The constants of the padded rows' bound (`padB`): `float32`'s unit and floor, `2^-126`, the
dot constants at `64`. -/
noncomputable def u32 : ℝ := 2 ^ (-24 : ℤ)
noncomputable def e32 : ℝ := 2 ^ (-150 : ℤ)
noncomputable def mu : ℝ := 2 ^ (-126 : ℤ)
noncomputable def rD : ℝ := (Device.relDot16 64 : ℝ)
noncomputable def aD : ℝ := (Device.absDot16 64 : ℝ)

section Tol

variable (m fin : Mem) (d : Inst) (n hv j t : Nat)

/-- `‖h[t]‖` and `‖liftMag h[t]‖` (column `j`; `liftMag`: a subnormal counted at `2^-126`). -/
noncomputable def hn : ℝ := colNorm d.K (Hs fin d n hv j t)
noncomputable def hl : ℝ :=
  colNorm d.K (fun c => (Device.liftMag .bf16 (valB fin d.h (hIdx d (cbase d n + t) hv c j)) : ℝ))

/-- `‖w[i]‖` under `liftMag`. -/
noncomputable def wl (i : Nat) : ℝ :=
  colNorm d.K (fun c => (Device.liftMag .bf16 (wq m d n hv (BT * t + i) c) : ℝ))

/-- The magnitude of token `i`'s new value for the tolerances: `|vrefS| + 2^-5·(|u| +
‖liftMag w‖·‖liftMag h[t]‖)`, the new value with `2^-5` of its operands' magnitudes. -/
noncomputable def vAbs (i : Nat) : ℝ :=
  |vrefS m fin d n hv j t i| +
    2 ^ (-5 : ℤ) * (|uc m d n hv t i j| + wl m d n hv t i * hl fin d n hv j t)

/-- **The tolerance of `v_new`** at token `i` of chunk `t`: `2^-8·vAbs + 2^-100` (the `w` dots,
the `-` of line 239 and the store's `bfloat16` rounding, line 243). -/
noncomputable def tolV (i : Nat) : ℝ := 2 ^ (-8 : ℤ) * vAbs m fin d n hv j t i + 2 ^ (-100 : ℤ)

/-- The decay `exp2(g_last)`'s error (line 251, `Device.Exp2F32`) and a bound on its result (`0` and
`2^g_last = 1` without the gate); `padB` uses them. -/
noncomputable def errE : ℝ := if d.useG then 2 ^ (-22 : ℤ) * gam m d n hv t + mu else 0
noncomputable def eB : ℝ := gam m d n hv t + errE m d n hv t

/-- `‖liftMag k‖_F` over the chunk's tokens, and `‖kᵀ‖₂` (`K × cl`). -/
noncomputable def kl : ℝ :=
  Real.sqrt (∑ i ∈ Finset.range (cl d n t), ∑ c ∈ Finset.range d.K,
    (Device.liftMag .bf16 (kq m d n hv (BT * t + i) c) : ℝ) ^ 2)
noncomputable def sKn : ℝ := specNorm d.K (cl d n t) (fun a i => kc m d n hv t i a)

/-- **The tolerance of one step of the kernel's `float32` state** (`Y t` entering chunk `t` to
`Y (t + 1)`, the state entering chunk `t + 1`, or `ht` after the last chunk):
`‖Y (t + 1) − Step t (Y t)‖ ≤ errStep t`, with `G = (2^(g_last − g_i)·vAbs i)_i` the gated
magnitudes: `2^-8·‖kᵀ‖₂·‖G‖` (the gated values' roundings through `kᵀ`), `2^-15·(‖k‖_F·‖G‖ +
2^g_last·‖h[t]‖)` (the `k` dot's error and the decay's and the scaling's roundings), and the floor
`2^-36`. -/
noncomputable def errStep : ℝ :=
  2 ^ (-8 : ℤ) * sKn m d n hv t *
      colNorm (cl d n t) (fun i => Gam m d n hv t i * vAbs m fin d n hv j t i) +
    2 ^ (-15 : ℤ) * (kl m d n hv t *
      colNorm (cl d n t) (fun i => Gam m d n hv t i * vAbs m fin d n hv j t i) +
        gam m d n hv t * hn fin d n hv j t) +
    2 ^ (-36 : ℤ)

end Tol

/-- **The bound on the padded state rows** (`K ≤ c < 64·cdiv(K, 64)`, when `64` does not divide
`K`), from the inputs alone: their true value is `0`, their initial value `0` (the masked load),
and each chunk scales them (line 252) and adds a `k` dot whose `k` rows are `0`, which the dot's
facts allow an absolute error `absDot16 64` (and with `STATE_V_FIRST` the fusable `+`'s rounding).
They are never stored, but feed the `w` dot (their `w` columns are `0`), whose fact needs them
finite. The kernel's padded rows entering chunk `t` are within `padB t` when every chunk before
`t` has its stored state in range (`StOk`, which keeps that chunk's gated values finite, so the
`k` dot's fact applies to the padded rows). -/
noncomputable def padB (m : Mem) (d : Inst) (n hv : Nat) : Nat → ℝ
  | 0 => 0
  | t + 1 => (1 + rD + 3 * u32) * (eB m d n hv t * (1 + u32) * padB m d n hv t + e32 + aD) + 4 * e32

/-- The inputs' values covered (README, Conditions; a hypothesis of `Post`'s numeric clauses):
every element of `k`, `w`, `u` (and of `h0` when given) is finite with magnitude at most `2^16`,
every element of `g` (when given) finite with magnitude at most `2^24`; in every chunk `g_last ≤ 8` and
`g_last − g ≤ 8` for each token (real use: `g` is a chunk-local cumulative sum of log decays,
nonincreasing and `≤ 0` up to rounding); and the padded state rows stay in range,
`padB t ≤ 2^100`. -/
def Vals (m : Mem) (d : Inst) : Prop :=
  (∀ i, i < d.B * d.T * d.H * d.K → ∃ x, rdB m d.k i = some x ∧ x.isFinite = true ∧
    |x.toRat| ≤ 2 ^ 16) ∧
  (∀ i, i < d.B * d.T * d.HV * d.K → ∃ x, rdB m d.w i = some x ∧ x.isFinite = true ∧
    |x.toRat| ≤ 2 ^ 16) ∧
  (∀ i, i < d.B * d.T * d.HV * d.V → ∃ x, rdB m d.u i = some x ∧ x.isFinite = true ∧
    |x.toRat| ≤ 2 ^ 16) ∧
  (d.useG = true → ∀ i, i < d.B * d.T * d.HV → ∃ x, rdF m d.g i = some x ∧ x.isFinite = true ∧
    |x.toRat| ≤ 2 ^ 24) ∧
  (d.useH0 = true → ∀ i, i < d.N * d.HV * d.K * d.V → ∃ x, rdF m d.h0 i = some x ∧
    x.isFinite = true ∧ |x.toRat| ≤ 2 ^ 16) ∧
  (∀ n hv t, n < d.N → hv < d.HV → t < nch d n →
    glast m d n hv t ≤ 8 ∧ ∀ i, i < cl d n t → dgv m d n hv t i ≤ 8) ∧
  (∀ n hv t, n < d.N → hv < d.HV → t ≤ nch d n → padB m d n hv t ≤ 2 ^ 100)

/-- **The stored state `h[t]` is in range** (column `j`; chunk `t`'s clauses assume it for `t` and
every earlier chunk): every element is a finite `bfloat16` value and `‖h[t]‖ ≤ 2^40`. -/
def StOk (fin : Mem) (d : Inst) (n hv j t : Nat) : Prop :=
  (∀ c, c < d.K → ∃ x, rdB fin d.h (hIdx d (cbase d n + t) hv c j) = some x ∧
    x.isFinite = true) ∧
  colNorm d.K (Hs fin d n hv j t) ≤ 2 ^ 40

/-- What the launch leaves, for every sequence `n`, value head `hv` and value column `j`:
* `v_new[token s of n, hv, j]` (`s < len n`, chunk `t = s / 64`, token `i = s % 64`): a `bfloat16`
  value; when `Vals` and `h[0]`, …, `h[t]` are in range (`StOk t'` for every `t' ≤ t`), finite
  and within `tolV t i` of `vrefS t i`;
* every element of `h[cbase n + t, hv, :, j]` (`t < nch n`) holds a `bfloat16` value;
* **the states**: there are `float32` states `Y 0, Y 1, …, Y (nch n)` (rows `c < K`; the kernel's
  `b_h`) such that
  - when `Vals`: `Y 0` is the initial state (`0` without one), finite;
  - **each stored state is the rounding of its state**: for `t < nch n`, a finite `Y t c` gives
    `h[t][c] = bf16(Y t c)` exactly (`FloatV.cvt`, nearest even);
  - **each state is one step from the previous one**: for `t < nch n`, when `Vals` and `StOk t'`
    for every `t' ≤ t`, `Y t` and `Y (t + 1)` are finite and
    `‖Y (t + 1) − Step t (Y t)‖ ≤ errStep t`;
  - with `STORE_FINAL_STATE`: `ht[n, hv, :, j]` is `Y (nch n)` exactly;
* every byte outside `h`'s, `v_new`'s and (with `STORE_FINAL_STATE`) `ht`'s elements is
  unchanged. -/
def Post (d : Inst) (init fin : Mem) : Prop :=
  (∀ n hv j, n < d.N → hv < d.HV → j < d.V →
    (∀ s, s < lenOf d n →
      ∃ x, rdB fin d.vn (uIdx d (rowOf d n) (startOf d n + s) hv j) = some x ∧
        (Vals init d → (∀ t', t' ≤ s / BT → StOk fin d n hv j t') → x.isFinite = true ∧
          |x.toReal - vrefS init fin d n hv j (s / BT) (s % BT)| ≤
            tolV init fin d n hv j (s / BT) (s % BT))) ∧
    (∀ t, t < nch d n → ∀ c, c < d.K → ∃ x, rdB fin d.h (hIdx d (cbase d n + t) hv c j) = some x) ∧
    ∃ Y : Nat → Nat → F32,
      (Vals init d → ∀ c, c < d.K → (Y 0 c).isFinite = true ∧ (Y 0 c).toReal = h0v init d n hv j c) ∧
      (∀ t, t < nch d n → ∀ c, c < d.K → (Y t c).isFinite = true →
        rdB fin d.h (hIdx d (cbase d n + t) hv c j) = some (FloatV.cvt (Y t c))) ∧
      (∀ t, t < nch d n → Vals init d → (∀ t', t' ≤ t → StOk fin d n hv j t') →
        (∀ c, c < d.K → (Y t c).isFinite = true ∧ (Y (t + 1) c).isFinite = true) ∧
        colNorm d.K (fun c => (Y (t + 1) c).toReal -
          Step init fin d n hv j t (fun c' => (Y t c').toReal) c) ≤ errStep init fin d n hv j t) ∧
      (d.storeHt = true → ∀ c, c < d.K → rdF fin d.ht (sIdx d n hv c j) = some (Y (nch d n) c))) ∧
  ∀ z, z ∉ d.h.elems {i | i < d.B * NTt d * d.HV * d.K * d.V} ∪
      d.vn.elems {i | i < d.B * d.T * d.HV * d.V} ∪
      (if d.storeHt then d.ht.elems {i | i < d.N * d.HV * d.K * d.V} else ∅) →
    fin z = init z

/-! ## The claim -/

/-- **The claim**: every covered launch of `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` ends
normally with `Post`. -/
def claim : TVA.Claim where
  Inst := Inst
  ok := Inst.ok
  kernel := model
  launch := launch
  Pre := Pre
  Post := Post

/-! ## Coverage of the setup

`mkF` is a fixed-length launch (`B` rows of `T` tokens) and `mkV` a variable-length one (the
sequences' lengths `lens`, `cu_seqlens` of dtype `dt`), each with `H`, `HV`, `K`, `V` and the two
flags; the ten storages are contiguous, at the byte addresses `i·2^40`, `i = 1 … 10` (`k`, `w`,
`u`, `g`, `h`, `v_new`, `h0`, `ht`, `cu_seqlens`, `chunk_offsets`), each exactly as long as its
tensor. The contents are not part of `Inst.ok`. -/

/-- `cu_seqlens[i] = Σ_{r<i} lens[r]`. -/
def cuOf (lens : List Nat) (i : Nat) : Nat := (lens.take i).sum

/-- The batch's chunks, `Σ cdiv(len, 64)` (`len(chunk_indices)`). -/
def nchSum (lens : List Nat) : Nat := (lens.map (fun l => (l + 63) / 64)).sum

def mkF (B T H HV K V : Nat) (useH0 storeHt vf : Bool) : Inst where
  varlen := false
  useG := true
  useH0 := useH0
  storeHt := storeHt
  vf := vf
  B := B
  T := T
  H := H
  HV := HV
  K := K
  V := V
  N := B
  cuD := .i64
  cuVal := fun _ => DType.i64.ofBits 0
  k := ⟨1 * 2 ^ 40, B * T * H * K⟩
  w := ⟨2 * 2 ^ 40, B * T * HV * K⟩
  u := ⟨3 * 2 ^ 40, B * T * HV * V⟩
  g := ⟨4 * 2 ^ 40, B * T * HV⟩
  h := ⟨5 * 2 ^ 40, B * ((T + 63) / 64) * HV * K * V⟩
  vn := ⟨6 * 2 ^ 40, B * T * HV * V⟩
  h0 := ⟨7 * 2 ^ 40, B * HV * K * V⟩
  ht := ⟨8 * 2 ^ 40, B * HV * K * V⟩
  cu := ⟨9 * 2 ^ 40, 0⟩
  co := ⟨10 * 2 ^ 40, 0⟩

def mkV (lens : List Nat) (H HV K V : Nat) (dt : DType) (useH0 storeHt vf : Bool) : Inst where
  varlen := true
  useG := true
  useH0 := useH0
  storeHt := storeHt
  vf := vf
  B := 1
  T := lens.sum
  H := H
  HV := HV
  K := K
  V := V
  N := lens.length
  cuD := dt
  cuVal := fun i => dt.ofBits (cuOf lens i)
  k := ⟨1 * 2 ^ 40, lens.sum * H * K⟩
  w := ⟨2 * 2 ^ 40, lens.sum * HV * K⟩
  u := ⟨3 * 2 ^ 40, lens.sum * HV * V⟩
  g := ⟨4 * 2 ^ 40, lens.sum * HV⟩
  h := ⟨5 * 2 ^ 40, nchSum lens * HV * K * V⟩
  vn := ⟨6 * 2 ^ 40, lens.sum * HV * V⟩
  h0 := ⟨7 * 2 ^ 40, lens.length * HV * K * V⟩
  ht := ⟨8 * 2 ^ 40, lens.length * HV * K * V⟩
  cu := ⟨9 * 2 ^ 40, lens.length + 1⟩
  co := ⟨10 * 2 ^ 40, lens.length + 1⟩

/-- Two buffers at disjoint byte ranges share no byte. -/
theorem bytes_disj {d1 d2 : DType} (b : Buf d1) (c : Buf d2)
    (h : b.base + b.len * d1.bytes ≤ c.base ∨ c.base + c.len * d2.bytes ≤ b.base) :
    Disjoint b.bytes c.bytes := by
  refine Set.disjoint_left.mpr fun x hx hy => ?_
  simp only [Buf.bytes, Set.mem_ofPred_eq] at hx hy
  omega

/-- Two buffers at `i·2^40` and `j·2^40`, `i ≠ j`, each at most `2^40` bytes long, share no
byte. -/
theorem disj_far {d1 d2 : DType} (b : Buf d1) (c : Buf d2) (i j : Nat)
    (hb : b.base = i * 2 ^ 40) (hc : c.base = j * 2 ^ 40)
    (hbl : b.len * d1.bytes ≤ 2 ^ 40) (hcl : c.len * d2.bytes ≤ 2 ^ 40) (hij : i ≠ j) :
    Disjoint b.bytes c.bytes := by
  apply bytes_disj
  rcases Nat.lt_or_gt_of_ne hij with h | h
  · left
    have : i * 2 ^ 40 + 2 ^ 40 ≤ j * 2 ^ 40 := by
      have := Nat.mul_le_mul_right (2 ^ 40) (Nat.succ_le_of_lt h); simpa [Nat.succ_mul] using this
    rw [hb, hc]; omega
  · right
    have : j * 2 ^ 40 + 2 ^ 40 ≤ i * 2 ^ 40 := by
      have := Nat.mul_le_mul_right (2 ^ 40) (Nat.succ_le_of_lt h); simpa [Nat.succ_mul] using this
    rw [hb, hc]; omega

/-- An instance whose sizes and tables satisfy the decidable conditions, with its ten storages at
`i·2^40` (in the order above) and each at most `2^40` bytes, is covered. -/
theorem ok_of (d : Inst)
    (hA : 0 < d.H ∧ 0 < d.HV ∧ d.H ∣ d.HV ∧ d.HV < 2 ^ 16 ∧ 0 < d.K ∧ d.K ≤ 256 ∧ 0 < d.V ∧
      d.V < 2 ^ 16 ∧ d.HV * d.V < 2 ^ 31 ∧ 0 < d.N ∧ gridN d < 2 ^ 31 ∧ d.T + BT < 2 ^ 31 ∧
      (d.useG = true → d.T * d.HV < 2 ^ 31) ∧ d.T ≤ 2 ^ 22 ∧ d.N ≤ 8192 ∧ d.B ≤ 8192)
    (hB : (d.varlen = false → d.N = d.B) ∧ (d.varlen = true → d.B = 1) ∧
      (d.cuD = .i32 ∨ d.cuD = .i64) ∧
      (d.varlen = true → entryInt d.cuD (d.cuVal 0) = 0) ∧
      (d.varlen = true → ∀ n, n < d.N →
        entryInt d.cuD (d.cuVal n) ≤ entryInt d.cuD (d.cuVal (n + 1))) ∧
      (d.varlen = true → entryInt d.cuD (d.cuVal d.N) = d.T))
    (hC : d.B * d.T * d.H * d.K ≤ d.k.len ∧ d.B * d.T * d.HV * d.K ≤ d.w.len ∧
      d.B * d.T * d.HV * d.V ≤ d.u.len ∧ (d.useG = true → d.B * d.T * d.HV ≤ d.g.len) ∧
      d.B * NTt d * d.HV * d.K * d.V ≤ d.h.len ∧ d.B * d.T * d.HV * d.V ≤ d.vn.len ∧
      (d.useH0 = true → d.N * d.HV * d.K * d.V ≤ d.h0.len) ∧
      (d.storeHt = true → d.N * d.HV * d.K * d.V ≤ d.ht.len) ∧
      (d.varlen = true → d.N + 1 ≤ d.cu.len) ∧ (d.varlen = true → d.N + 1 ≤ d.co.len))
    (hD : d.k.base = 1 * 2 ^ 40 ∧ d.w.base = 2 * 2 ^ 40 ∧ d.u.base = 3 * 2 ^ 40 ∧
      d.g.base = 4 * 2 ^ 40 ∧ d.h.base = 5 * 2 ^ 40 ∧ d.vn.base = 6 * 2 ^ 40 ∧
      d.h0.base = 7 * 2 ^ 40 ∧ d.ht.base = 8 * 2 ^ 40 ∧ d.cu.base = 9 * 2 ^ 40 ∧
      d.co.base = 10 * 2 ^ 40)
    (hE : d.k.len * 2 ≤ 2 ^ 40 ∧ d.w.len * 2 ≤ 2 ^ 40 ∧ d.u.len * 2 ≤ 2 ^ 40 ∧
      d.g.len * 4 ≤ 2 ^ 40 ∧ d.h.len * 2 ≤ 2 ^ 40 ∧ d.vn.len * 2 ≤ 2 ^ 40 ∧
      d.h0.len * 4 ≤ 2 ^ 40 ∧ d.ht.len * 4 ≤ 2 ^ 40 ∧ d.cu.len * d.cuD.bytes ≤ 2 ^ 40 ∧
      d.co.len * 8 ≤ 2 ^ 40) : d.ok := by
  obtain ⟨a1, a0, a2, a3, a4, a5, a6, a7, a12, a8, a9, a10, a11, a13, a14, a15⟩ := hA
  obtain ⟨b1, b2, b3, b4, b5, b6⟩ := hB
  obtain ⟨c1, c2, c3, c4, c5, c6, c7, c8, c9, c10⟩ := hC
  obtain ⟨dk, dw, du, dg, dh, dvn, dh0, dht, dcu, dco⟩ := hD
  obtain ⟨ek, ew, eu, eg, eh, evn, eh0, eht, ecu, eco⟩ := hE
  exact
    { H_pos := a1, HV_pos := a0, H_dvd := a2, HV_lt := a3, K_pos := a4, K_le := a5, V_pos := a6,
      V_lt := a7, HVV_lt := a12,
      N_pos := a8, grid_lt := a9, T_lt := a10, T_ctx := a13, N_batch := ⟨a14, a15⟩,
      THV_lt := a11, fixed_N := b1, var_B := b2,
      cuD_int := b3, var_cu0 := b4, var_mono := b5, var_end := b6,
      k_len := c1, w_len := c2, u_len := c3, g_len := c4, h_len := c5, vn_len := c6,
      h0_len := c7, ht_len := c8, cu_len := c9, co_len := c10,
      disj_h := ⟨disj_far _ _ 5 1 dh dk eh ek (by decide), disj_far _ _ 5 2 dh dw eh ew (by decide),
        disj_far _ _ 5 3 dh du eh eu (by decide), disj_far _ _ 5 4 dh dg eh eg (by decide),
        disj_far _ _ 5 6 dh dvn eh evn (by decide), disj_far _ _ 5 7 dh dh0 eh eh0 (by decide),
        disj_far _ _ 5 8 dh dht eh eht (by decide), disj_far _ _ 5 9 dh dcu eh ecu (by decide),
        disj_far _ _ 5 10 dh dco eh eco (by decide)⟩,
      disj_vn := ⟨disj_far _ _ 6 1 dvn dk evn ek (by decide),
        disj_far _ _ 6 2 dvn dw evn ew (by decide), disj_far _ _ 6 3 dvn du evn eu (by decide),
        disj_far _ _ 6 4 dvn dg evn eg (by decide), disj_far _ _ 6 7 dvn dh0 evn eh0 (by decide),
        disj_far _ _ 6 8 dvn dht evn eht (by decide), disj_far _ _ 6 9 dvn dcu evn ecu (by decide),
        disj_far _ _ 6 10 dvn dco evn eco (by decide)⟩,
      disj_ht := ⟨disj_far _ _ 8 1 dht dk eht ek (by decide),
        disj_far _ _ 8 2 dht dw eht ew (by decide), disj_far _ _ 8 3 dht du eht eu (by decide),
        disj_far _ _ 8 4 dht dg eht eg (by decide), disj_far _ _ 8 7 dht dh0 eht eh0 (by decide),
        disj_far _ _ 8 9 dht dcu eht ecu (by decide),
        disj_far _ _ 8 10 dht dco eht eco (by decide)⟩ }

/-! The covered instances. Fixed length (`mkF B T H HV K V useH0 storeHt`): the shapes of fla's
`test_chunk` (`tests/ops/test_gdn.py:149-169`) and `test_chunk_with_chunk_size` at chunk size 64,
in `bfloat16`, with an initial state and the final state (as the tests run them); Qwen3-Next's
heads (`H = 16`, `HV = 32`, `K = V = 128`) with the four flag combinations; fla's default
GatedDeltaNet layer (`H = HV = 6`, `K = 256`, `V = 512`). Variable length (`mkV lens H HV K V dt
useH0 storeHt`): the sequences of `test_chunk_varlen` (`test_gdn.py:752-771`) and
`test_chunk_varlen_prefill` (`test_gdn.py:848-863`), `int64` `cu_seqlens` (the tests') and
`int32` (fla's layers); Qwen3-Next's heads on a packed batch, with the four flag combinations. -/

def setup_f1 : Inst := mkF 4 1024 4 4 128 128 true true false
def setup_f2 : Inst := mkF 2 75 4 4 64 64 true true false
def setup_f3 : Inst := mkF 2 500 3 3 60 60 true true false
def setup_f4 : Inst := mkF 2 1000 3 3 64 64 true true false
def setup_f5 : Inst := mkF 3 1024 4 4 100 100 true true false
def setup_f6 : Inst := mkF 2 1500 4 4 128 128 true true false
def setup_f7 : Inst := mkF 4 2048 8 8 64 64 true true false
def setup_f8 : Inst := mkF 2 256 2 4 64 64 true true false
def setup_f9 : Inst := mkF 2 512 2 8 64 64 true true false
def setup_f10 : Inst := mkF 2 1024 4 8 128 128 true true false
def setup_f11 : Inst := mkF 1 64 2 4 32 32 true true false
def setup_qf_00 : Inst := mkF 2 4096 16 32 128 128 false false false
def setup_qf_01 : Inst := mkF 2 4096 16 32 128 128 false true false
def setup_qf_10 : Inst := mkF 2 4096 16 32 128 128 true false false
def setup_qf_11 : Inst := mkF 2 4096 16 32 128 128 true true false
def setup_gdn_f : Inst := mkF 2 2048 6 6 256 512 true true false

def setup_v1 : Inst := mkV [15] 4 4 60 60 .i64 true true false
def setup_v2 : Inst := mkV [256, 244, 500] 4 4 64 64 .i64 true true false
def setup_v3 : Inst := mkV [15, 85, 200, 900, 800] 4 4 100 100 .i64 true true false
def setup_v4 : Inst := mkV [256, 244, 500] 2 4 64 64 .i64 true true false
def setup_v5 : Inst := mkV [256, 244, 500] 2 8 64 64 .i64 true true false
def setup_v6 : Inst := mkV [8192] 4 4 60 60 .i64 true true false
def setup_v7 : Inst := mkV [256, 244, 500] 4 4 64 64 .i32 true true false
def setup_qv_00 : Inst := mkV [1000, 3000, 0, 1, 4096] 16 32 128 128 .i32 false false false
def setup_qv_01 : Inst := mkV [1000, 3000, 0, 1, 4096] 16 32 128 128 .i32 false true false
def setup_qv_10 : Inst := mkV [1000, 3000, 0, 1, 4096] 16 32 128 128 .i64 true false false
def setup_qv_11 : Inst := mkV [1000, 3000, 0, 1, 4096] 16 32 128 128 .i64 true true false
def setup_gdn_v : Inst := mkV [2000, 48, 2048] 6 6 256 512 .i32 true true false

/-! `STATE_V_FIRST` (`mkF … true`, `mkV … true`): `test_chunk_state_v_first`'s shapes
(`test_gdn.py:414-425`: `(B, T, H, D)` = `(1, 63, 1, 64)`, `(2, 500, 3, 60)`, `(3, 1024, 4, 128)`,
`(4, 2048, 8, 64)`); fla's GatedDeltaNet layer (`fla/layers/gated_deltanet.py:302-334`: 6 heads,
`K = 256`, `V = 512`) on a packed batch with the four flag combinations and on a fixed-length one;
Qwen3-Next's heads on a packed batch. -/
def setup_vf1 : Inst := mkF 1 63 1 1 64 64 true true true
def setup_vf2 : Inst := mkF 2 500 3 3 60 60 true true true
def setup_vf3 : Inst := mkF 3 1024 4 4 128 128 true true true
def setup_vf4 : Inst := mkF 4 2048 8 8 64 64 true true true
def setup_vf_gdn_00 : Inst := mkV [2000, 48, 2048] 6 6 256 512 .i32 false false true
def setup_vf_gdn_01 : Inst := mkV [2000, 48, 2048] 6 6 256 512 .i32 false true true
def setup_vf_gdn_10 : Inst := mkV [2000, 48, 2048] 6 6 256 512 .i32 true false true
def setup_vf_gdn_11 : Inst := mkV [2000, 48, 2048] 6 6 256 512 .i32 true true true
def setup_vf_gdn_f : Inst := mkF 2 2048 6 6 256 512 false true true
def setup_vf_qv : Inst := mkV [1000, 3000, 0, 1, 4096] 16 32 128 128 .i64 true true true

/-! Without the gate (`USE_G` false, `g = None`: the delta rule's forward,
`fla/ops/delta_rule/chunk.py:39-49`): `noG` of an instance. The shapes of fla's delta-rule
`test_chunk` (`tests/ops/test_delta.py:21-26`: `(B, T, H, D)` = `(1, 63, 1, 64)`, `(2, 100, 4, 60)`,
`(2, 1000, 3, 128)`, `(2, 1024, 4, 128)`, `(3, 2000, 4, 128)`, `(4, 2048, 8, 64)`) and
`test_chunk_with_chunk_size` at chunk size 64 (`(1, 64, 2, 32)`, `test_delta.py:95`); the sequences
of `test_chunk_varlen` (`test_delta.py:167-170`, `int32` `cu_seqlens`); fla's default DeltaNet
layer (`fla/models/delta_net/configuration_delta_net.py:26-35`: 16 heads, `K = V = 128`) fixed and
packed with the four flag combinations; grouped value heads; the `[V, K]` layout. -/
def noG (d : Inst) : Inst := { d with useG := false }

def setup_d1 : Inst := noG (mkF 1 63 1 1 64 64 true true false)
def setup_d2 : Inst := noG (mkF 2 100 4 4 60 60 true true false)
def setup_d3 : Inst := noG (mkF 2 1000 3 3 128 128 true true false)
def setup_d4 : Inst := noG (mkF 2 1024 4 4 128 128 true true false)
def setup_d5 : Inst := noG (mkF 3 2000 4 4 128 128 true true false)
def setup_d6 : Inst := noG (mkF 4 2048 8 8 64 64 true true false)
def setup_d7 : Inst := noG (mkF 1 64 2 2 32 32 true true false)
def setup_dv1 : Inst := noG (mkV [15] 2 2 64 64 .i32 true true false)
def setup_dv2 : Inst := noG (mkV [111, 389] 3 3 60 60 .i32 true true false)
def setup_dv3 : Inst := noG (mkV [256, 244, 400, 100] 3 3 64 64 .i32 true true false)
def setup_dv4 : Inst := noG (mkV [15, 85, 200, 900, 399, 201, 200] 4 4 100 100 .i32 true true false)
def setup_dn_f : Inst := noG (mkF 2 4096 16 16 128 128 false false false)
def setup_dn_00 : Inst := noG (mkV [1000, 3000, 0, 1, 4096] 16 16 128 128 .i32 false false false)
def setup_dn_01 : Inst := noG (mkV [1000, 3000, 0, 1, 4096] 16 16 128 128 .i32 false true false)
def setup_dn_10 : Inst := noG (mkV [1000, 3000, 0, 1, 4096] 16 16 128 128 .i64 true false false)
def setup_dn_11 : Inst := noG (mkV [1000, 3000, 0, 1, 4096] 16 16 128 128 .i32 true true false)
def setup_d_gv : Inst := noG (mkV [256, 244, 500] 2 4 64 64 .i64 true true false)
def setup_d_vf : Inst := noG (mkV [256, 244, 500] 2 4 64 64 .i64 true true true)

theorem setup_f1_ok : setup_f1.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_f2_ok : setup_f2.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_f3_ok : setup_f3.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_f4_ok : setup_f4.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_f5_ok : setup_f5.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_f6_ok : setup_f6.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_f7_ok : setup_f7.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_f8_ok : setup_f8.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_f9_ok : setup_f9.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_f10_ok : setup_f10.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_f11_ok : setup_f11.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_qf_00_ok : setup_qf_00.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_qf_01_ok : setup_qf_01.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_qf_10_ok : setup_qf_10.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_qf_11_ok : setup_qf_11.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_gdn_f_ok : setup_gdn_f.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_v1_ok : setup_v1.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_v2_ok : setup_v2.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_v3_ok : setup_v3.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_v4_ok : setup_v4.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_v5_ok : setup_v5.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_v6_ok : setup_v6.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_v7_ok : setup_v7.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_qv_00_ok : setup_qv_00.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_qv_01_ok : setup_qv_01.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_qv_10_ok : setup_qv_10.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_qv_11_ok : setup_qv_11.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_gdn_v_ok : setup_gdn_v.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)

theorem setup_vf1_ok : setup_vf1.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_vf2_ok : setup_vf2.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_vf3_ok : setup_vf3.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_vf4_ok : setup_vf4.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_vf_gdn_00_ok : setup_vf_gdn_00.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_vf_gdn_01_ok : setup_vf_gdn_01.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_vf_gdn_10_ok : setup_vf_gdn_10.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_vf_gdn_11_ok : setup_vf_gdn_11.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_vf_gdn_f_ok : setup_vf_gdn_f.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_vf_qv_ok : setup_vf_qv.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)

theorem setup_d1_ok : setup_d1.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_d2_ok : setup_d2.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_d3_ok : setup_d3.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_d4_ok : setup_d4.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_d5_ok : setup_d5.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_d6_ok : setup_d6.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_d7_ok : setup_d7.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_dv1_ok : setup_dv1.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_dv2_ok : setup_dv2.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_dv3_ok : setup_dv3.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_dv4_ok : setup_dv4.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_dn_f_ok : setup_dn_f.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_dn_00_ok : setup_dn_00.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_dn_01_ok : setup_dn_01.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_dn_10_ok : setup_dn_10.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_dn_11_ok : setup_dn_11.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_d_gv_ok : setup_d_gv.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)
theorem setup_d_vf_ok : setup_d_vf.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)

/-- A memory in which every byte is present (and `0`). -/
def zeroMem : Mem := fun _ => some 0

theorem valid_zero {dt : DType} (b : Buf dt) (hb : 0 ≤ b.base)
    (h2 : b.base + b.len * dt.bytes ≤ 2 ^ 64) (ha : b.base % dt.bytes = 0) : b.Valid zeroMem :=
  ⟨hb, h2, ha, fun _ _ => by simp [zeroMem]⟩

/-- The smallest fixed-length launch: one row of one token, one head, `K = V = 1`, no initial or
final state. -/
def setup_min : Inst := mkF 1 1 1 1 1 1 false false false

theorem setup_min_ok : setup_min.ok :=
  ok_of _ (by decide) (by decide) (by decide) ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩ (by decide)

theorem claim_satisfiable : claim.Satisfiable := by
  refine ⟨setup_min, zeroMem, setup_min_ok, ?_⟩
  show Pre setup_min zeroMem
  refine ⟨valid_zero _ (by decide) (by decide) (by decide), valid_zero _ (by decide) (by decide) (by decide),
    valid_zero _ (by decide) (by decide) (by decide), fun _ => valid_zero _ (by decide) (by decide) (by decide),
    valid_zero _ (by decide) (by decide) (by decide), valid_zero _ (by decide) (by decide) (by decide),
    fun h => by simp [setup_min, mkF] at h, fun h => by simp [setup_min, mkF] at h,
    fun h => by simp [setup_min, mkF] at h⟩

set_option linter.unusedTactic false in
set_option linter.unreachableTactic false in
set_option linter.unusedSimpArgs false in
/-- **The translation is Triton's program on every covered launch**: its range assumptions hold (`modelOk`), and every covered launch is at a translated signature. -/
theorem translation_ok (d : Inst) (h : Inst.ok d) : modelOk d := by
  have hH : d.H ≤ d.HV := Nat.le_of_dvd h.HV_pos h.H_dvd
  have hHV := h.HV_lt
  have hK := h.K_le
  have hV := h.V_lt
  have hcu := h.cuD_int
  have hHVK : d.HV * d.K ≤ 2 ^ 16 * 256 := Nat.mul_le_mul (by omega) hK
  have hHK : d.H * d.K ≤ 2 ^ 16 * 256 := Nat.mul_le_mul (by omega) hK
  have hdiv : d.HV / d.H ≤ d.HV := Nat.div_le_self _ _
  have hfd : tl.py.floordiv ((d.V : ℤ) + ((BV : ℤ) - 1)) (BV : ℤ) = ((d.V : ℤ) + 31) / 32 := by
    simp only [tl.py.floordiv, BV, Int.fdiv_eq_ediv]; norm_num
  cases h
  simp only [modelOk, Translated.Claims.ChunkDeltaH.fwd_kernel_h_ok, Translated.Claims.ChunkDeltaH.gen_fwd_kernel_h_cu32_ok, Translated.Claims.ChunkDeltaH.gen_fwd_kernel_h_cu64_ok]
  all_goals (try split)
  all_goals (try simp only [Translated.Claims.ChunkDeltaH.fwd_kernel_h_ok, Translated.Claims.ChunkDeltaH.gen_fwd_kernel_h_cu32_ok, Translated.Claims.ChunkDeltaH.gen_fwd_kernel_h_cu64_ok])
  all_goals (repeat' apply And.intro)
  all_goals first | omega | (rw [hfd]; omega) | (simp only [BT, BV] at *; omega) | (norm_num [BT, BV] at *; omega) | (rename_i h1 h2; rcases hcu with hc | hc; exacts [h1 _ hc (cast_heq (congrArg Ptr hc) _).symm, h2 _ hc (cast_heq (congrArg Ptr hc) _).symm])

end Claims.ChunkDeltaH
