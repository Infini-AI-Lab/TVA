import TVA

/-!
# `ssd_bmm_chunk_bf16`: Mamba-2 SSD per-chunk `C·Bᵀ`, SGLang

The kernel is `_bmm_chunk_fwd_kernel` of `source/ssd_bmm.py` (lines 80–190; it reads the
module-level names `triton` and `tl`, lines 57–58). The host `bmm_chunk_fwd` (lines 193–282)
launches it as Mamba-2's chunked scan does (`CB = _bmm_chunk_fwd(C, B, chunk_size,
seq_idx=seq_idx, output_dtype=torch.float32)`): `a = C`, `b = B`, both `[1, seqlen, ngroups,
dstate]` `bfloat16`; `seq_idx` `[1, seqlen]` `int32`; a fresh `float32` `out` `[1, nchunks,
ngroups, chunk_size, chunk_size]`; `IS_CAUSAL = False`, `HAS_SEQ_IDX = True`,
`dot_dtype = tl.bfloat16`; `BLOCK_SIZE_M = 64`, `BLOCK_SIZE_N = 128`, `BLOCK_SIZE_K = 32`,
`num_stages = 4`, `num_warps = 4` (`SETUP.md`); the grid `(cdiv(chunk_size, 64) ·
cdiv(chunk_size, 128), 1, nchunks · ngroups)`.

What is claimed: every covered launch ends normally; every element `(0, c, g, m, n)` of `out` holds
a `float32` value; when positions `m` and `n` of chunk `c` are tokens of one request (`sameReq`)
and the two rows are finite with `dotMag ≤ 2^120`, the value is finite and within
`tol = T·2^-16·dotMag + 2^-112` of the exact dot product of the two tokens' rows; otherwise it is
exactly `+0.0`; every byte outside `out` is unchanged.

The conditions: `seqlen`, `ngroups`, `dstate` positive; `chunk_size` a power of two `≥ 2`;
`dstate ≤ 2^10`; `seqlen ≤ 2^22`; the grid within CUDA's limits; the `int32` arguments and lane
offsets do not wrap (the batch strides may be `int64`); the buffers hold the tensors; `out` shares
no byte with the inputs; every `seq_idx` entry is a non-negative `int32`. Every `bfloat16` input is
covered.

The tolerance rests on the device fact for a `bfloat16` `tl.dot` into `float32`
(`Device.DotBF16`).
-/

namespace Claims.SsdBmm

open TVA

/-- A runtime integer argument as Triton types it by its value: an `int32` scalar for a value
in `[-2^31, 2^31)`, an `int64` one for a value in `[2^31, 2^63)`. The three batch strides `stride_a_batch`, `stride_b_batch`, `stride_out_batch`
are of either class on covered launches (`Inst.ok.aB_lt`, `bB_lt`, `oC_lt`). -/
abbrev IntArg := I32 ⊕ I64

/-- The class of a non-negative argument `n < 2^63`: `int32` below `2^31`, `int64` from `2^31`. -/
def intArg (n : Nat) : IntArg := if n < 2 ^ 31 then .inl (IntV.ofNat n) else .inr (IntV.ofNat n)

<<translation>>

namespace Claims.SsdBmm

open TVA

/-! ## The conditions -/

/-- What the host chooses: one launch of `bmm_chunk_fwd(C, B, chunk_size, seq_idx=seq_idx,
output_dtype=torch.float32)` with `a = C`, `b = B` (`[1, seqlen, ngroups, dstate]`, `bfloat16`,
any strides: contiguous, or the views of a packed `xBC` tensor), `seq_idx` `[1, seqlen]` `int32`
contiguous, and the fresh contiguous `out`. The buffers are given by their storage (`Buf`). -/
structure Inst where
  /-- `seqlen` (`a.shape[1]`): the packed prefill tokens. -/
  T : Nat
  /-- `ngroups` (`a.shape[2]`). -/
  G : Nat
  /-- `K = dstate` (`a.shape[3]`). -/
  K : Nat
  /-- `chunk_size`. -/
  C : Nat
  /-- `a.stride(0)`, `a.stride(1)`, `a.stride(2)`, `a.stride(3)`, in elements. -/
  aB : Nat
  aS : Nat
  aH : Nat
  aK : Nat
  /-- `b.stride(0)`, …, `b.stride(3)`, in elements. -/
  bB : Nat
  bS : Nat
  bH : Nat
  bK : Nat
  /-- The storage of `a` (`C`), `bfloat16`: element `(0, t, g, k)` is element
  `t·aS + g·aH + k·aK` of it. -/
  a : Buf .bf16
  /-- The storage of `b` (`B`), `bfloat16`. -/
  b : Buf .bf16
  /-- The storage of `seq_idx`, `int32`: element `(0, t)` is element `t`. -/
  seqIdx : Buf .i32
  /-- The storage of `out`, `float32` (allocated by the host). -/
  out : Buf .f32

/-- `BLOCK_SIZE_M`, `BLOCK_SIZE_N`, `BLOCK_SIZE_K` (the host's line 239). -/
def BM : Nat := 64

def BN : Nat := 128

def BK : Nat := 32

/-- `nchunks = ceil(seqlen / chunk_size)` (line 217). -/
def nch (d : Inst) : Nat := (d.T + d.C - 1) / d.C

/-- `out`'s strides (a contiguous `[1, nchunks, ngroups, chunk_size, chunk_size]`):
`stride(0) = nchunks·ngroups·C²`, `stride(1) = ngroups·C²`, `stride(2) = C²`, `stride(-2) = C`,
`stride(-1) = 1`. -/
def oB (d : Inst) : Nat := nch d * (d.G * (d.C * d.C))

def oC (d : Inst) : Nat := d.G * (d.C * d.C)

def oH (d : Inst) : Nat := d.C * d.C

/-- The grid's `x`: `cdiv(chunk_size, 64) · cdiv(chunk_size, 128)` (line 241). -/
def gx (d : Inst) : Nat := (d.C + BM - 1) / BM * ((d.C + BN - 1) / BN)

/-- The grid's `z`: `nchunks · ngroups` (line 243). -/
def gz (d : Inst) : Nat := nch d * d.G

/-- Element `(0, t, g, k)` of `a`, of `b`. -/
def aIdx (d : Inst) (t g k : Nat) : Nat := t * d.aS + g * d.aH + k * d.aK

def bIdx (d : Inst) (t g k : Nat) : Nat := t * d.bS + g * d.bH + k * d.bK

/-- Element `(0, c, g, m, n)` of `out`. -/
def oIdx (d : Inst) (c g m n : Nat) : Nat :=
  c * oC d + g * oH d + m * d.C + n

/-- The instances covered (README, Conditions). -/
structure Inst.ok (d : Inst) : Prop where
  /-- At least one token, one group, one state element. -/
  T_pos : 0 < d.T
  G_pos : 0 < d.G
  K_pos : 0 < d.K
  /-- `chunk_size` is a power of two (the code base asserts it, `ssd_combined.py:77`), at least `2`. -/
  C_pow2 : ∃ j, d.C = 2 ^ j
  C_ge : 2 ≤ d.C
  /-- `dstate ≤ 2^10`: at most `32` steps, so the tolerance stays below `2^-11` of the products'
  magnitudes; every Mamba-2 model's `dstate` is at most `256` (README, Exclusions). -/
  K_le : d.K ≤ 2 ^ 10
  /-- The grid's `z = nchunks · ngroups` is within CUDA's limit `2^16 − 1` (a kernel limit:
  README, Exclusions); with it `ngroups < 2^31`. -/
  gz_lt : gz d < 2 ^ 16
  /-- The number of programs `gx · gz` is below `2^31` (a kernel limit: README, Exclusions). -/
  grid_lt : gx d * gz d < 2 ^ 31
  /-- The `int32` arguments: `seqlen` (and `seq_idx.stride(0) = seqlen`); the strides of `a` and
  `b` other than `stride(0)`; `out.stride(1) = ngroups·C²` (the largest of `out`'s strides after
  `stride(0)`, and it bounds `chunk_size`, `C·C` and the store offsets `m·C + n < C²`). The batch
  strides `a.stride(0)`, `b.stride(0)` are `int32` or `int64` arguments (below `2^63`); so is
  `out.stride(0) = nchunks·oC`, below `2^47` by `gz_lt` and `oC_lt`. -/
  T_lt : d.T < 2 ^ 31
  /-- `seqlen`, the packed prefill tokens, is a context length: at most `2^22` tokens. -/
  T_le : d.T ≤ 2 ^ 22
  aB_lt : d.aB < 2 ^ 63
  aS_lt : d.aS < 2 ^ 31
  aH_lt : d.aH < 2 ^ 31
  aK_lt : d.aK < 2 ^ 31
  bB_lt : d.bB < 2 ^ 63
  bS_lt : d.bS < 2 ^ 31
  bH_lt : d.bH < 2 ^ 31
  bK_lt : d.bK < 2 ^ 31
  oC_lt : oC d < 2 ^ 31
  /-- The `int32` lane offsets of lines 143–144 do not wrap on the lanes the loads enable (rows
  and columns below `chunk_size`, `k`-lanes below `32`), nor does the step `32·stride` of lines
  162–163. -/
  a_fit : (d.C - 1) * d.aS + (BK - 1) * d.aK < 2 ^ 31
  b_fit : (BK - 1) * d.bK + (d.C - 1) * d.bS < 2 ^ 31
  aK_step : BK * d.aK < 2 ^ 31
  bK_step : BK * d.bK < 2 ^ 31
  /-- Every element of `a`, `b`, `seq_idx`, `out` lies in its storage. -/
  a_len : ∀ t g k, t < d.T → g < d.G → k < d.K → aIdx d t g k < d.a.len
  b_len : ∀ t g k, t < d.T → g < d.G → k < d.K → bIdx d t g k < d.b.len
  seq_len : d.T ≤ d.seqIdx.len
  out_len : oB d ≤ d.out.len
  /-- `out` shares no byte with the inputs (the host allocates it, lines 220–228). `a` and `b`
  may overlap each other (both are only read; the Mamba-2 mixer's `C` and `B` are views of one
  tensor). -/
  out_a : Disjoint d.out.bytes d.a.bytes
  out_b : Disjoint d.out.bytes d.b.bytes
  out_s : Disjoint d.out.bytes d.seqIdx.bytes

/-- The model of record: the machine translation of the kernel (`Translated`) at the instance's arguments. -/
def model (d : Inst) : Kernel :=
  Translated.Claims.SsdBmm.bmm_chunk_fwd_kernel (d.a.ptr 0) (d.b.ptr 0) (d.out.ptr 0) (d.seqIdx.ptr 0)
    (IntV.ofNat d.T) (IntV.ofNat d.C) (IntV.ofNat d.K) (IntV.ofNat d.G)
    (intArg d.aB) (IntV.ofNat d.aS) (IntV.ofNat d.aH) (IntV.ofNat d.aK)
    (intArg d.bB) (IntV.ofNat d.bS) (IntV.ofNat d.bH) (IntV.ofNat d.bK)
    (intArg (oB d)) (IntV.ofNat (oC d)) (IntV.ofNat (oH d)) (IntV.ofNat d.C) (IntV.ofNat 1)
    (IntV.ofNat d.T) (IntV.ofNat 1)
    BM BN BK

/-- Where the model of record is Triton's program: the translation's range assumptions at the instance's arguments (`translation_ok`: every covered launch). -/
def modelOk (d : Inst) : Prop :=
  Translated.Claims.SsdBmm.bmm_chunk_fwd_kernel_ok (d.a.ptr 0) (d.b.ptr 0) (d.out.ptr 0) (d.seqIdx.ptr 0)
    (IntV.ofNat d.T) (IntV.ofNat d.C) (IntV.ofNat d.K) (IntV.ofNat d.G)
    (intArg d.aB) (IntV.ofNat d.aS) (IntV.ofNat d.aH) (IntV.ofNat d.aK)
    (intArg d.bB) (IntV.ofNat d.bS) (IntV.ofNat d.bH) (IntV.ofNat d.bK)
    (intArg (oB d)) (IntV.ofNat (oC d)) (IntV.ofNat (oH d)) (IntV.ofNat d.C) (IntV.ofNat 1)
    (IntV.ofNat d.T) (IntV.ofNat 1)
    BM BN BK

/-- The host's launch (lines 239–281): the grid `(cdiv(C, 64)·cdiv(C, 128), 1, nchunks·ngroups)`;
the source's block shapes (`tl.arange`s, the loaded tiles, the accumulator); `enable_fp_fusion`
at Triton's default (`true`); `num_ctas = 1`, no `launch_pdl`, `debug = false`. `num_warps = 4`
and `num_stages = 4` are performance-only. -/
def launch (d : Inst) : Launch :=
  { grid := ![gx d, 1, gz d], fusion := true,
    blocks := [[BM], [BN], [BK], [BM, BK], [BK, BN], [BM, BN]] }

/-- The `int32` value at element `i` of an `int32` buffer in memory `m` (`0` when absent). -/
def val32 (m : Mem) (b : Buf .i32) (i : Nat) : Int :=
  match m.read .i32 (b.ptr (i : Int)).addr with
  | some v => v.toInt
  | none => 0

/-- The inputs covered: the four buffers are valid (aligned, inside `[0, 2^64)`, every byte
present), and every `seq_idx` entry is a non-negative `int32` (real use: the request of each
token, `0, 1, …`). Any `bfloat16` values in `a` and `b`, NaN and infinities included. -/
def Pre (d : Inst) (init : Mem) : Prop :=
  d.a.Valid init ∧ d.b.Valid init ∧ d.seqIdx.Valid init ∧ d.out.Valid init ∧
    ∀ t, t < d.T → ∃ v, init.read .i32 (d.seqIdx.ptr (t : Int)).addr = some v ∧ 0 ≤ v.toInt

/-! ## The specification -/

/-- The number of `tl.dot` steps of the loop (line 148): `cdiv(K, 32)`. -/
def steps (K : Nat) : Nat := (K + BK - 1) / BK

/-- The exact dot product of row values `va` and column values `vb` over `k < K`. -/
def dotSum (va vb : Nat → BF16) (K : Nat) : ℚ := ∑ k ∈ Finset.range K, (va k).toRat * (vb k).toRat

/-- The sum of the products' lifted magnitudes, `Σ liftMag (va k)·liftMag (vb k)` over `k < K`
(`Device.liftMag .bf16 q` is `|q|` for zero and normal values, `2^-126` for a nonzero
subnormal one). -/
def dotMag (va vb : Nat → BF16) (K : Nat) : ℚ :=
  ∑ k ∈ Finset.range K, Device.liftMag .bf16 (va k).toRat * Device.liftMag .bf16 (vb k).toRat

/-- **The tolerance of `Post`** for row values `va`, column values `vb` and `K`:
`T·2^-16·dotMag + 2^-112`, `T = steps K` the loop's steps. Each step (`acc += tl.dot(a, b)`,
line 161) errs by at most `ρ·(|acc| + L) + α` (`Device.DotBF16` with the separate `float32`
addition: `ρ = relDot16 32 + 3·2^-24·(1 + relDot16 32) < 2^-16`), which over `T ≤ 32` steps
stays within this bound (README, Tolerances). -/
def tol (va vb : Nat → BF16) (K : Nat) : ℚ := (steps K : ℚ) / 2 ^ 16 * dotMag va vb K + 1 / 2 ^ 112

/-- The two positions `(m, n)` of chunk `c` are tokens of the sequence (`tm = c·C + m < seqlen`,
`tn = c·C + n < seqlen`) of the same request: `seq_idx[0, tm] = seq_idx[0, tn]`. -/
def sameReq (d : Inst) (init : Mem) (c m n : Nat) : Bool :=
  decide (c * d.C + m < d.T) && decide (c * d.C + n < d.T) &&
    decide (val32 init d.seqIdx (c * d.C + m) = val32 init d.seqIdx (c * d.C + n))

/-- What the launch leaves in element `(0, c, g, m, n)` of `out`: a `float32` value `v`; if the
positions are tokens of one request (`sameReq`), then whenever row `tm` of `a` and row `tn` of
`b` (group `g`) hold finite values `va k`, `vb k` (`k < K`) and the products' lifted magnitudes
leave room in `float32` (`dotMag ≤ 2^120`), `v` is finite and within `tol` of the exact sum
`Σ_k va k · vb k`; otherwise `v` is the `float32` `+0.0`, for every input. -/
def OutElem (d : Inst) (init fin : Mem) (c g m n : Nat) : Prop :=
  ∃ v : F32, fin.read .f32 (d.out.ptr (oIdx d c g m n : Int)).addr = some v ∧
    if sameReq d init c m n then
      ∀ va vb : Nat → BF16,
        (∀ k, k < d.K → init.read .bf16 (d.a.ptr (aIdx d (c * d.C + m) g k : Int)).addr = some (va k) ∧
          (va k).isFinite = true) →
        (∀ k, k < d.K → init.read .bf16 (d.b.ptr (bIdx d (c * d.C + n) g k : Int)).addr = some (vb k) ∧
          (vb k).isFinite = true) →
        dotMag va vb d.K ≤ 2 ^ 120 →
        v.isFinite = true ∧ |v.toRat - dotSum va vb d.K| ≤ tol va vb d.K
    else
      FloatV.NaNEq (FloatV.ofPat 0) v

/-- What the launch leaves: every element of `out` (`nchunks × ngroups × C × C`) as `OutElem`
says; every byte outside `out`'s `nchunks·ngroups·C²` elements unchanged (`a`, `b`, `seq_idx`). -/
def Post (d : Inst) (init fin : Mem) : Prop :=
  (∀ c g m n, c < nch d → g < d.G → m < d.C → n < d.C → OutElem d init fin c g m n) ∧
    ∀ z, z ∉ d.out.elems {j | j < oB d} → fin z = init z

/-! ## The claim -/

/-- **The claim**: every covered launch of `_bmm_chunk_fwd_kernel` ends normally with `Post`. -/
def claim : TVA.Claim where
  Inst := Inst
  ok := Inst.ok
  kernel := model
  launch := launch
  Pre := Pre
  Post := Post

/-! ## Coverage: the launches `SETUP.md` names

`mk T G K C cd` is the instance the host builds for `seqlen = T`, `ngroups = G`, `dstate = K`,
`chunk_size = C`, with `C` and `B` of seqlen stride `cd`: `cd = G·K` for contiguous tensors (the
code base's tests), `cd = conv_dim` for the Mamba-2 mixer's views of its packed `xBC` tensor
(strides `(T·cd, cd, K, 1)`). The four buffers sit at the aligned addresses `k·2^36`
(`k = 1 … 4`); the claim covers any addresses `Inst.ok` allows, and these only witness the sizes. -/

/-- The host's instance for `(T, G, K, C, cd)`. -/
def mk (T G K C cd : Nat) : Inst where
  T := T
  G := G
  K := K
  C := C
  aB := T * cd
  aS := cd
  aH := K
  aK := 1
  bB := T * cd
  bS := cd
  bH := K
  bK := 1
  a := ⟨1 * 68719476736, T * cd⟩
  b := ⟨2 * 68719476736, T * cd⟩
  seqIdx := ⟨3 * 68719476736, T⟩
  out := ⟨4 * 68719476736, (T + C - 1) / C * (G * (C * C))⟩

/-- `t·X + x < T·X` for `t < T`, `x < X`. -/
theorem row_lt {t T X x : Nat} (ht : t < T) (hx : x < X) : t * X + x < T * X := by
  have h : (t + 1) * X ≤ T * X := Nat.mul_le_mul_right X ht
  rw [Nat.add_mul, Nat.one_mul] at h
  omega

/-- Two buffers whose byte ranges are in order share no byte. -/
theorem bytes_disjoint {d₁ d₂ : DType} {x : Buf d₁} {y : Buf d₂}
    (h : x.base + x.len * d₁.bytes ≤ y.base ∨ y.base + y.len * d₂.bytes ≤ x.base) :
    Disjoint x.bytes y.bytes := by
  rw [Set.disjoint_left]
  intro z hx hy
  simp only [Buf.bytes, Set.mem_ofPred_eq] at hx hy
  omega

/-- The host's instance is covered when its sizes meet `Inst.ok`'s numeric bounds, `G·K ≤ cd`,
and the buffers fit the address layout of `mk`. -/
theorem mk_ok {T G K C cd j : Nat} (hC : C = 2 ^ j)
    (h : 0 < T ∧ 0 < G ∧ 0 < K ∧ 2 ≤ C ∧ K ≤ 2 ^ 10 ∧ (T + C - 1) / C * G < 2 ^ 16 ∧
      T < 2 ^ 31 ∧ T * cd < 2 ^ 63 ∧ cd < 2 ^ 31 ∧ K < 2 ^ 31 ∧
      G * (C * C) < 2 ^ 31 ∧
      (C - 1) * cd + 31 < 2 ^ 31 ∧ G * K ≤ cd ∧
      T * cd * 2 ≤ 68719476736 ∧ T * 4 ≤ 68719476736 ∧
      (T + C - 1) / C * (G * (C * C)) * 4 ≤ 68719476736 ∧
      (C + 64 - 1) / 64 * ((C + 128 - 1) / 128) * ((T + C - 1) / C * G) < 2 ^ 31)
    (hT : T ≤ 2 ^ 22) :
    (mk T G K C cd).ok := by
  obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, hA, hS, hO, h14⟩ := h
  have hlen : ∀ t g k, t < T → g < G → k < K → t * cd + g * K + k * 1 < T * cd := by
    intro t g k ht hg hk
    have h1' : g * K + k < G * K := row_lt hg hk
    have h2' : t * cd + (g * K + k) < T * cd := row_lt ht (by omega)
    omega
  refine
    { T_pos := h1, G_pos := h2, K_pos := h3, C_pow2 := ⟨j, hC⟩, C_ge := h4, K_le := h5,
      gz_lt := h6, grid_lt := h14, T_lt := h7, T_le := hT, aB_lt := h8, aS_lt := h9, aH_lt := h10, aK_lt := by simp only [mk]; norm_num,
      bB_lt := h8, bS_lt := h9, bH_lt := h10, bK_lt := by simp only [mk]; norm_num, oC_lt := h11,
      a_fit := by simp only [mk, BK]; omega, b_fit := by simp only [mk, BK]; omega,
      aK_step := by simp only [mk, BK]; norm_num, bK_step := by simp only [mk, BK]; norm_num,
      a_len := hlen, b_len := hlen, seq_len := le_refl _, out_len := le_refl _,
      out_a := ?_, out_b := ?_, out_s := ?_ }
  all_goals
    refine bytes_disjoint ?_
    simp only [mk, DType.bytes]
    omega

/-- SGLang's single-example test (`test_mamba_ssm_ssd.py:228-286`): 112 tokens, chunks of 16,
`ngroups = n_heads ∈ {3, 32}`, `dstate = d_head ∈ {5, 128}`, one request, contiguous. -/
def setup_single_g3_k5 : Inst := mk 112 3 5 16 15
theorem setup_single_g3_k5_ok : setup_single_g3_k5.ok := mk_ok (j := 4) rfl (by norm_num) (by norm_num)

def setup_single_g32_k128 : Inst := mk 112 32 128 16 4096
theorem setup_single_g32_k128_ok : setup_single_g32_k128.ok := mk_ok (j := 4) rfl (by norm_num) (by norm_num)

/-- The single-example test's other sizes outside CI (`test_mamba_ssm_ssd.py:219-222`: 128 tokens
in chunks of 32, `ngroups` up to 32, `dstate` up to 128), and the intermediate-states test
(`test_mamba_ssm_ssd.py:632-692`: `bfloat16`, 128 tokens in chunks of 32 or 256 in chunks of 64,
`ngroups ∈ {4, 16}`, `dstate ∈ {32, 64}`). -/
def setup_single_g11_k19_c32 : Inst := mk 128 11 19 32 209
theorem setup_single_g11_k19_c32_ok : setup_single_g11_k19_c32.ok := mk_ok (j := 5) rfl (by norm_num) (by norm_num)

def setup_inter_g16_k64_c64 : Inst := mk 256 16 64 64 1024
theorem setup_inter_g16_k64_c64_ok : setup_inter_g16_k64_c64.ok := mk_ok (j := 6) rfl (by norm_num) (by norm_num)

/-- The continuous-batch test (`test_mamba_ssm_ssd.py:289-394`): 64 tokens in chunks of 8 or 256,
768 tokens in chunks of 128; `ngroups ∈ {4, 13}`, `dstate ∈ {5, 32}`. -/
def setup_cont_c8_g4_k5 : Inst := mk 64 4 5 8 20
theorem setup_cont_c8_g4_k5_ok : setup_cont_c8_g4_k5.ok := mk_ok (j := 3) rfl (by norm_num) (by norm_num)

def setup_cont_c256_g13_k32 : Inst := mk 64 13 32 256 416
theorem setup_cont_c256_g13_k32_ok : setup_cont_c256_g13_k32.ok := mk_ok (j := 8) rfl (by norm_num) (by norm_num)

def setup_cont_c128_g13_k32 : Inst := mk 768 13 32 128 416
theorem setup_cont_c128_g13_k32_ok : setup_cont_c128_g13_k32.ok := mk_ok (j := 7) rfl (by norm_num) (by norm_num)

/-- The prefill-chunking test (`test_mamba_ssm_ssd.py:397-529`): `ngroups = 16`, `dstate = 64`,
requests `(270, 88, 212, 203)` (773 tokens), chunks of 8 and 256. -/
def setup_chunking_c8 : Inst := mk 773 16 64 8 1024
theorem setup_chunking_c8_ok : setup_chunking_c8.ok := mk_ok (j := 3) rfl (by norm_num) (by norm_num)

def setup_chunking_c256 : Inst := mk 773 16 64 256 1024
theorem setup_chunking_c256_ok : setup_chunking_c256.ok := mk_ok (j := 8) rfl (by norm_num) (by norm_num)

/-- The Mamba-2 mixer at a 32768-token prefill: Codestral-Mamba / Nemotron-H-like layers at TP 1
(`ngroups = 8`, `dstate = 128`, `intermediate = 8192`, `conv_dim = 10240`), chunks of 256 and 128. -/
def setup_mamba2_g8_c256 : Inst := mk 32768 8 128 256 10240
theorem setup_mamba2_g8_c256_ok : setup_mamba2_g8_c256.ok := mk_ok (j := 8) rfl (by norm_num) (by norm_num)

def setup_mamba2_g8_c128 : Inst := mk 32768 8 128 128 10240
theorem setup_mamba2_g8_c128_ok : setup_mamba2_g8_c128.ok := mk_ok (j := 7) rfl (by norm_num) (by norm_num)

/-- One group per rank (`ngroups = 1`, or groups split across tensor-parallel ranks),
`dstate = 128` (Granite-4.0-H, Mamba-2 1-group layers) and `dstate = 256` (Falcon-H1), chunks of
256, 32768 tokens. -/
def setup_g1_k128 : Inst := mk 32768 1 128 256 4352
theorem setup_g1_k128_ok : setup_g1_k128.ok := mk_ok (j := 8) rfl (by norm_num) (by norm_num)

def setup_g1_k256 : Inst := mk 32768 1 256 256 4608
theorem setup_g1_k256_ok : setup_g1_k256.ok := mk_ok (j := 8) rfl (by norm_num) (by norm_num)

/-- A long prefill with chunked prefill disabled, through the Mamba-2 mixer (`ngroups = 8`,
`dstate = 128`, `conv_dim = 10240`, chunks of 256): 262,144 tokens, where `a.stride(0) =
b.stride(0) = seqlen·conv_dim ≈ 2.7·10^9` are `int64` arguments (`out.stride(0) = 2^29` is
`int32`); and 2,096,896 tokens (8191 chunks, the largest grid `z` below `2^16`), where
`out.stride(0) = nchunks·ngroups·C² ≈ 4.3·10^9` is `int64` too. -/
def setup_long_g8_c256 : Inst := mk 262144 8 128 256 10240
theorem setup_long_g8_c256_ok : setup_long_g8_c256.ok := mk_ok (j := 8) rfl (by norm_num) (by norm_num)

def setup_longest_g8_c256 : Inst := mk 2096896 8 128 256 10240
theorem setup_longest_g8_c256_ok : setup_longest_g8_c256.ok := mk_ok (j := 8) rfl (by norm_num) (by norm_num)

/-! ## Not vacuous: a covered instance and memory -/

/-- A memory in which every byte is present (and `0`). -/
def zeroMem : Mem := fun _ => some 0

/-- Every aligned `int32` read of `zeroMem` gives `0`. -/
theorem zero_i32 {a : Int} (ha : Mem.Aligned .i32 a) : zeroMem.read .i32 a = some (IntV.ofNat 0) := by
  have hb : zeroMem.readBytes a 4 = some [0, 0, 0, 0] := by simp [Mem.readBytes, zeroMem]
  unfold Mem.read
  rw [show DType.i32.bytes = 4 from rfl]
  simp only [ha, ↓reduceIte, hb, Option.map_some]
  rfl

theorem valid_zero {dt : DType} (b : Buf dt) (hb : 0 ≤ b.base)
    (h2 : b.base + b.len * dt.bytes ≤ 2 ^ 64) (ha : b.base % dt.bytes = 0) : b.Valid zeroMem :=
  ⟨hb, h2, ha, fun _ _ => by simp [zeroMem]⟩

theorem claim_satisfiable : claim.Satisfiable := by
  refine ⟨setup_single_g3_k5, zeroMem, setup_single_g3_k5_ok, ?_⟩
  refine ⟨valid_zero _ (by decide) (by decide) (by decide), valid_zero _ (by decide) (by decide) (by decide),
    valid_zero _ (by decide) (by decide) (by decide), valid_zero _ (by decide) (by decide) (by decide), ?_⟩
  intro t ht
  refine ⟨IntV.ofNat 0, zero_i32 ?_, ?_⟩
  · have ht' : t < 112 := ht
    show 0 ≤ _ ∧ _ ∧ _
    simp only [setup_single_g3_k5, mk, Buf.ptr, DType.bytes]
    omega
  · rw [IntV.I32.toInt_ofNat (by norm_num)]
    norm_num

set_option linter.unusedTactic false in
set_option linter.unreachableTactic false in
set_option linter.unusedSimpArgs false in
/-- **The translation is Triton's program on every covered launch**: its range assumptions hold (`modelOk`), and every covered launch is at a translated signature. -/
theorem translation_ok (d : Inst) (h : Inst.ok d) : modelOk d := by
  cases h
  simp only [modelOk, Translated.Claims.SsdBmm.bmm_chunk_fwd_kernel_ok, Translated.Claims.SsdBmm.gen_bmm_chunk_fwd_kernel_32_32_32_ok, Translated.Claims.SsdBmm.gen_bmm_chunk_fwd_kernel_32_32_64_ok, Translated.Claims.SsdBmm.gen_bmm_chunk_fwd_kernel_32_64_32_ok, Translated.Claims.SsdBmm.gen_bmm_chunk_fwd_kernel_32_64_64_ok, Translated.Claims.SsdBmm.gen_bmm_chunk_fwd_kernel_64_32_32_ok, Translated.Claims.SsdBmm.gen_bmm_chunk_fwd_kernel_64_32_64_ok, Translated.Claims.SsdBmm.gen_bmm_chunk_fwd_kernel_64_64_32_ok, Translated.Claims.SsdBmm.gen_bmm_chunk_fwd_kernel_64_64_64_ok]
  all_goals (try split)
  all_goals (try simp only [Translated.Claims.SsdBmm.bmm_chunk_fwd_kernel_ok, Translated.Claims.SsdBmm.gen_bmm_chunk_fwd_kernel_32_32_32_ok, Translated.Claims.SsdBmm.gen_bmm_chunk_fwd_kernel_32_32_64_ok, Translated.Claims.SsdBmm.gen_bmm_chunk_fwd_kernel_32_64_32_ok, Translated.Claims.SsdBmm.gen_bmm_chunk_fwd_kernel_32_64_64_ok, Translated.Claims.SsdBmm.gen_bmm_chunk_fwd_kernel_64_32_32_ok, Translated.Claims.SsdBmm.gen_bmm_chunk_fwd_kernel_64_32_64_ok, Translated.Claims.SsdBmm.gen_bmm_chunk_fwd_kernel_64_64_32_ok, Translated.Claims.SsdBmm.gen_bmm_chunk_fwd_kernel_64_64_64_ok])
  all_goals (repeat' apply And.intro)
  all_goals first | trivial | omega | (norm_num at *; done) | (norm_num at *; omega) | decide | (simp_all; done) | contradiction | (exfalso; simp_all; done) | (casesm* ∃ _, _ <;> simp_all [Nat.one_le_two_pow] <;> omega)

end Claims.SsdBmm
