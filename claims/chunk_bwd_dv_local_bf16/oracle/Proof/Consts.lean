import Claim
import TVA.Proof.Correct

/-!
# Constants of the source, and what the proof reads off the generated claim

The two constants the proof names: the kernel's `+0.0` (`other=0.0`, the `tl.where` value `0`) and the
`tl.dot` configuration. Both are the literals of the generated code, written once.

The rest is the bridge from the generated `Inst.ok` and `Pre` to the facts the walk uses: the values
the tensors hold (`Vv`, the witnesses of `Pre`'s `∃`, and `Rd`, the reads that name them), and lemmas
that turn the generated `Inst.ok` fields into the facts the arithmetic needs (`len_of_fits`, ...).
-/

namespace Claims.ChunkBwdDvLocal

open TVA

/-- The `float32` `+0` (`other=0.0`; the `tl.where` value `0` beside a `float32` block). -/
def zf32 : F32 := FloatV.litF32 (FloatV.ofPat 0)

/-- The `tl.dot` configuration of lines 136 and 148: `bfloat16` operands, the default `float32`
accumulator, the default `input_precision` (`tf32`; no effect on 16-bit operands) and the default
`max_num_imprecise_acc` (`0`, not an fp8 dot). -/
def cfgBF16 : DotCfg :=
  { a := .bf16, b := .bf16, acc := .f32, precision := .tf32, maxImpreciseAcc := 0 }

/-- The grid's `x` extent (the generated `nchunks`) and `y` extent. -/
abbrev nChunks (d : Inst) : Nat := nchunks d
abbrev nRows (d : Inst) : Nat := d.B * d.HV

/-! ## The values the tensors hold

`Pre` says that there are value functions `cu_seqlens`, `chunk_indices`, `q`, `k`, `dO`, `g` that the
initial memory holds and that satisfy `Assumes`. The proof unpacks them once (in `main`): `Vv` is
the tuple of those functions with the `Assumes` they satisfy, and `Rd` the reads that name them. -/

/-- The value functions of `Pre`'s `∃`, with the generated `Assumes` they satisfy. -/
structure Vv (d : Inst) where
  cu : Nat → d.idx_t.Val
  ci : Nat → Nat → d.idx_t.Val
  q : Nat → Nat → Nat → BF16
  k : Nat → Nat → Nat → BF16
  dO : Nat → Nat → Nat → BF16
  g : Nat → Nat → F32
  A : Assumes d cu ci q k dO g

/-- The reads of `Pre`'s `∃`: the initial memory holds those values. -/
structure Rd (d : Inst) (m0 : Mem) (V : Vv d) : Prop where
  cu : d.varlen = true → ∀ i0, i0 < (d.N + 1) →
    m0.read d.idx_t (d.cu_seqlens.ptr (cu_seqlensIdx d i0)).addr = some (V.cu i0)
  ci : d.varlen = true → ∀ i0 i1, i0 < d.NT → i1 < 2 →
    m0.read d.idx_t (d.chunk_indices.ptr (chunk_indicesIdx d i0 i1)).addr = some (V.ci i0 i1)
  q : ∀ i0 i1 i2, i0 < (d.B * d.T) → i1 < d.H → i2 < d.K →
    m0.read .bf16 (d.q.ptr (qIdx d i0 i1 i2)).addr = some (V.q i0 i1 i2)
  k : ∀ i0 i1 i2, i0 < (d.B * d.T) → i1 < d.H → i2 < d.K →
    m0.read .bf16 (d.k.ptr (kIdx d i0 i1 i2)).addr = some (V.k i0 i1 i2)
  dO : ∀ i0 i1 i2, i0 < (d.B * d.T) → i1 < d.HV → i2 < d.V →
    m0.read .bf16 (d.dO.ptr (dOIdx d i0 i1 i2)).addr = some (V.dO i0 i1 i2)
  g : d.useG = true → ∀ i0 i1, i0 < (d.B * d.T) → i1 < d.HV →
    m0.read .f32 (d.g.ptr (gIdx d i0 i1)).addr = some (V.g i0 i1)

/-! ## Facts from the generated `Inst.ok` -/

theorem Inst.ok.q_len {d : Inst} (hd : d.ok) : d.B * d.T * d.H * d.K ≤ d.q.len :=
  Nat.mul_le_of_fits3 hd.q_fits

theorem Inst.ok.k_len {d : Inst} (hd : d.ok) : d.B * d.T * d.H * d.K ≤ d.k.len :=
  Nat.mul_le_of_fits3 hd.k_fits

theorem Inst.ok.dO_len {d : Inst} (hd : d.ok) : d.B * d.T * d.HV * d.V ≤ d.dO.len :=
  Nat.mul_le_of_fits3 hd.dO_fits

theorem Inst.ok.dv_len {d : Inst} (hd : d.ok) : d.B * d.T * d.HV * d.V ≤ d.dv.len :=
  Nat.mul_le_of_fits3 hd.dv_fits

theorem Inst.ok.g_len {d : Inst} (hd : d.ok) (hG : d.useG = true) : d.B * d.T * d.HV ≤ d.g.len :=
  Nat.mul_le_of_fits2 (hd.g_fits hG)

theorem Inst.ok.K_pos {d : Inst} (hd : d.ok) : 0 < d.K := hd.K_ok.1
theorem Inst.ok.K_le {d : Inst} (hd : d.ok) : d.K ≤ 256 := hd.K_ok.2
theorem Inst.ok.T_lt {d : Inst} (hd : d.ok) : d.T < 2 ^ 31 := hd.T_int32
theorem Inst.ok.grid0_lt {d : Inst} (hd : d.ok) : nChunks d < 2 ^ 31 := hd.grid_x
theorem Inst.ok.grid_lt {d : Inst} (hd : d.ok) : nChunks d * nRows d < 2 ^ 31 := by
  have := hd.grid_size
  simpa using this
theorem Inst.ok.N_lt {d : Inst} (hd : d.ok) (h : d.varlen = true) : d.N < 2 ^ 31 := by
  have := hd.N_le h
  omega
theorem Inst.ok.bk_pow2 {d : Inst} (hd : d.ok) : ∃ a, d.BK = 2 ^ a := hd.bk_ok.1.1
theorem Inst.ok.bk_ge {d : Inst} (hd : d.ok) : 16 ≤ d.BK := hd.bk_ok.1.2
theorem Inst.ok.bk_le {d : Inst} (hd : d.ok) : d.BK ≤ 128 := hd.bk_ok.2
theorem Inst.ok.bv_pow2 {d : Inst} (hd : d.ok) : ∃ a, d.BV = 2 ^ a := hd.bv_ok.1.1
theorem Inst.ok.bv_ge {d : Inst} (hd : d.ok) : 16 ≤ d.BV := hd.bv_ok.1.2
theorem Inst.ok.bv_le {d : Inst} (hd : d.ok) : d.BV ≤ 128 := hd.bv_ok.2
theorem Inst.ok.bt3 {d : Inst} (hd : d.ok) : d.BT = 16 ∨ d.BT = 32 ∨ d.BT = 64 := by
  have := hd.bt_ok
  omega
theorem Inst.ok.idx_ok {d : Inst} (hd : d.ok) : d.idx_t = .i32 ∨ d.idx_t = .i64 := hd.idx_t_dtype
theorem Inst.ok.hv_dvd' {d : Inst} (hd : d.ok) : d.H ∣ d.HV := Nat.dvd_of_mod_eq_zero hd.hv_dvd

/-- `cu_seqlens` holds `N + 1` entries. -/
theorem Inst.ok.cu_len {d : Inst} (hd : d.ok) (h : d.varlen = true) : d.N + 1 ≤ d.cu_seqlens.len :=
  hd.cu_seqlens_fits h d.N (Nat.lt_succ_self _)

/-- `chunk_indices` holds `NT` rows of `2` entries. -/
theorem Inst.ok.ci_len {d : Inst} (hd : d.ok) (h : d.varlen = true) : 2 * d.NT ≤ d.chunk_indices.len := by
  rcases Nat.eq_zero_or_pos d.NT with h0 | h0
  · omega
  · have := hd.chunk_indices_fits h (d.NT - 1) 1 (by omega) (by omega)
    simp only [chunk_indicesIdx] at this
    omega

/-- The host's double `scale` is finite and in `[2^-32, 2^32]`, as a rational. -/
theorem Inst.ok.scale_rat {d : Inst} (hd : d.ok) :
    d.scale.isFinite = true ∧ (1 / 2 ^ 32 : ℚ) ≤ d.scale.toRat ∧ d.scale.toRat ≤ 2 ^ 32 := by
  obtain ⟨⟨hf, h1⟩, ⟨-, h2⟩⟩ := hd.scale_ok
  have e : ((2 ^ 32 : ℕ) : ℝ) = 2 ^ 32 := by norm_num
  rw [e] at h1 h2
  unfold FloatV.toReal at h1 h2
  refine ⟨hf, ?_, ?_⟩
  · exact (Rat.cast_le (K := ℝ)).mp (by push_cast; simpa using h1)
  · exact (Rat.cast_le (K := ℝ)).mp (by push_cast; simpa using h2)

/-- The host's scale as a real is in `[2^-32, 2^32]`. -/
theorem Inst.ok.sig_bounds {d : Inst} (hd : d.ok) : 1 / 2 ^ 32 ≤ sig d ∧ sig d ≤ 2 ^ 32 := by
  obtain ⟨⟨-, h1⟩, ⟨-, h2⟩⟩ := hd.scale_ok
  unfold sig
  have e : ((2 ^ 32 : ℕ) : ℝ) = 2 ^ 32 := by norm_num
  rw [e] at h1 h2
  exact ⟨h1, h2⟩

end Claims.ChunkBwdDvLocal
