import Claim
import TVA.Proof

namespace Claims.ChunkFwdO

open TVA

/-- The chunk size `64`, the literal of the generated code. -/
abbrev BT : Nat := 64

/-- The chunks of a fixed-length row, `cdiv(T, 64)`. -/
abbrev NTpad (d : Inst) : Nat := (d.T + 64 - 1) / 64

/-- The grid's `x` extent: `cdiv(V, bk) * nch`. -/
abbrev grid0 (d : Inst) : Nat := ((d.V + d.bk - 1) / d.bk) * nch d

/-! ## The values the tensors hold

`Pre` gives the tables' value functions; the other tensors' values are read from the initial
memory (`Vv.m0`), which holds them since each buffer is valid. -/

/-- The initial memory with the tables' values `Pre` names and the `Assumes` they satisfy. -/
structure Vv (d : Inst) where
  m0 : Mem
  cu : Nat → d.idxD.Val
  ci : Nat → Nat → d.idxD.Val
  hA : Assumes d cu ci
  /-- `Pre`'s reads of the tables: `cu_seqlens` and `chunk_indices` hold `cu`, `ci`. -/
  hcu : d.varlen = true → ∀ i0, i0 < (d.N + 1) → m0.read d.idxD (d.cu.ptr (cuIdx d i0)).addr = some (cu i0)
  hci : d.varlen = true → ∀ i0 i1, i0 < d.NT → i1 < 2 → m0.read d.idxD (d.ci.ptr (ciIdx d i0 i1)).addr = some (ci i0 i1)

/-- The value at flat element `i` of a buffer in the initial memory (`+0` if absent). -/
noncomputable def flatBF {d : Inst} (V : Vv d) (b : Buf .bf16) : Nat → BF16 :=
  fun i => (V.m0.read .bf16 (b.ptr i).addr).getD (FloatV.ofPat 0)
noncomputable def flatF32 {d : Inst} (V : Vv d) (b : Buf .f32) : Nat → F32 :=
  fun i => (V.m0.read .f32 (b.ptr i).addr).getD (FloatV.ofPat 0)

theorem flatBF_holds {d : Inst} (V : Vv d) {b : Buf .bf16} (hv : b.Valid V.m0) :
    b.Holds V.m0 (flatBF V b) := fun j hj => by
  obtain ⟨c, hc⟩ := b.read_some hv hj
  unfold flatBF; rw [hc]; rfl

theorem flatF32_holds {d : Inst} (V : Vv d) {b : Buf .f32} (hv : b.Valid V.m0) :
    b.Holds V.m0 (flatF32 V b) := fun j hj => by
  obtain ⟨c, hc⟩ := b.read_some hv hj
  unfold flatF32; rw [hc]; rfl

/-- Flat contents of `q`, `k`, `v`, `h`, `g`, `g_gamma`. -/
noncomputable abbrev Vv.qv {d : Inst} (V : Vv d) : Nat → BF16 := flatBF V d.q
noncomputable abbrev Vv.kv {d : Inst} (V : Vv d) : Nat → BF16 := flatBF V d.k
noncomputable abbrev Vv.vv {d : Inst} (V : Vv d) : Nat → BF16 := flatBF V d.v
noncomputable abbrev Vv.hv {d : Inst} (V : Vv d) : Nat → BF16 := flatBF V d.h
noncomputable abbrev Vv.gv {d : Inst} (V : Vv d) : Nat → F32 := flatF32 V d.g
noncomputable abbrev Vv.ggv {d : Inst} (V : Vv d) : Nat → F32 := flatF32 V d.gg

/-- The value functions in the form the generated claim names them (`qIdx`, ... layouts). -/
noncomputable def Vv.q {d : Inst} (V : Vv d) : Nat → Nat → Nat → BF16 :=
  fun i0 i1 i2 => V.qv (qIdx d i0 i1 i2)
noncomputable def Vv.k {d : Inst} (V : Vv d) : Nat → Nat → Nat → BF16 :=
  fun i0 i1 i2 => V.kv (kIdx d i0 i1 i2)
noncomputable def Vv.v {d : Inst} (V : Vv d) : Nat → Nat → Nat → BF16 :=
  fun i0 i1 i2 => V.vv (vIdx d i0 i1 i2)
noncomputable def Vv.h {d : Inst} (V : Vv d) : Nat → Nat → Nat → Nat → BF16 :=
  fun i0 i1 i2 i3 => V.hv (hIdx d i0 i1 i2 i3)
noncomputable def Vv.g {d : Inst} (V : Vv d) : Nat → Nat → F32 :=
  fun i0 i1 => V.gv (gIdx d i0 i1)
noncomputable def Vv.gg {d : Inst} (V : Vv d) : Nat → F32 :=
  fun i0 => V.ggv (ggIdx d i0)

/-- The tables' entries, the chunk geometry, as the generated claim names them. -/
abbrev Vv.cuAt {d : Inst} (V : Vv d) (i : Nat) : ℤ := Claims.ChunkFwdO.cuAt d V.cu i
abbrev Vv.seqAt {d : Inst} (V : Vv d) (r : Nat) : ℤ := Claims.ChunkFwdO.seqAt d V.ci r
abbrev Vv.chkAt {d : Inst} (V : Vv d) (r : Nat) : ℤ := Claims.ChunkFwdO.chkAt d V.ci r
abbrev Vv.rowLo {d : Inst} (V : Vv d) (r : Nat) : Nat := Claims.ChunkFwdO.rowLo d V.cu V.ci r
abbrev Vv.rowHi {d : Inst} (V : Vv d) (r : Nat) : Nat := Claims.ChunkFwdO.rowHi d V.cu V.ci r

/-! ## Facts from the generated `Inst.ok` -/

theorem len_of_fits3 {n a b len : Nat} (idx : Nat → Nat → Nat → Nat)
    (hid : ∀ i0 i1 i2, idx i0 i1 i2 = i0 * (a * b) + i1 * b + i2) (ha : 0 < a) (hb : 0 < b)
    (h : ∀ i0 i1 i2, i0 < n → i1 < a → i2 < b → idx i0 i1 i2 < len) : n * a * b ≤ len := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  · have := h (n - 1) (a - 1) (b - 1) (by omega) (by omega) (by omega)
    rw [hid] at this
    obtain ⟨n', rfl⟩ : ∃ n', n = n' + 1 := ⟨n - 1, by omega⟩
    obtain ⟨a', rfl⟩ : ∃ a', a = a' + 1 := ⟨a - 1, by omega⟩
    obtain ⟨b', rfl⟩ : ∃ b', b = b' + 1 := ⟨b - 1, by omega⟩
    simp only [Nat.add_sub_cancel] at this
    nlinarith

theorem Inst.ok.q_len {d : Inst} (hd : d.ok) : d.B * d.T * d.H * d.K ≤ d.q.len := by
  have := len_of_fits3 (n := d.B * d.T) (a := d.H) (b := d.K) (qIdx d) (fun _ _ _ => rfl)
    hd.H_pos hd.K_pos hd.q_fits
  simpa [Nat.mul_assoc] using this
theorem Inst.ok.k_len {d : Inst} (hd : d.ok) : d.B * d.T * d.H * d.K ≤ d.k.len := by
  have := len_of_fits3 (n := d.B * d.T) (a := d.H) (b := d.K) (kIdx d) (fun _ _ _ => rfl)
    hd.H_pos hd.K_pos hd.k_fits
  simpa [Nat.mul_assoc] using this
theorem Inst.ok.v_len {d : Inst} (hd : d.ok) : d.B * d.T * d.HV * d.V ≤ d.v.len := by
  have := len_of_fits3 (n := d.B * d.T) (a := d.HV) (b := d.V) (vIdx d) (fun _ _ _ => rfl)
    hd.HV_pos hd.V_pos hd.v_fits
  simpa [Nat.mul_assoc] using this
theorem Inst.ok.o_len {d : Inst} (hd : d.ok) : d.B * d.T * d.HV * d.V ≤ d.o.len := by
  have := len_of_fits3 (n := d.B * d.T) (a := d.HV) (b := d.V) (oIdx d) (fun _ _ _ => rfl)
    hd.HV_pos hd.V_pos hd.o_fits
  simpa [Nat.mul_assoc] using this

theorem Inst.ok.h_len {d : Inst} (hd : d.ok) : nrows d * d.HV * d.K * d.V ≤ d.h.len := by
  rcases Nat.eq_zero_or_pos (nrows d) with h0 | h0
  · simp [h0]
  have hf := hd.h_fits (nrows d - 1) (d.HV - 1)
    (if d.svf = true then d.V - 1 else d.K - 1) (if d.svf = true then d.K - 1 else d.V - 1)
    (by simp only [nrows] at h0 ⊢; split_ifs at h0 ⊢ <;> omega) (by have := hd.HV_pos; omega)
    (by have := hd.K_pos; have := hd.V_pos; split_ifs <;> omega)
    (by have := hd.K_pos; have := hd.V_pos; split_ifs <;> omega)
  have hK := hd.K_pos
  have hV := hd.V_pos
  have hH := hd.HV_pos
  obtain ⟨n', hn'⟩ : ∃ n', nrows d = n' + 1 := ⟨nrows d - 1, by omega⟩
  obtain ⟨a', ha'⟩ : ∃ a', d.HV = a' + 1 := ⟨d.HV - 1, by omega⟩
  obtain ⟨b', hb'⟩ : ∃ b', d.K = b' + 1 := ⟨d.K - 1, by omega⟩
  obtain ⟨c', hc'⟩ : ∃ c', d.V = c' + 1 := ⟨d.V - 1, by omega⟩
  unfold hIdx at hf
  rw [hn'] at hf ⊢
  rw [ha'] at hf ⊢
  by_cases hs : d.svf = true
  · simp only [hs, ↓reduceIte, hb', hc', ha'] at hf ⊢
    simp only [Nat.add_sub_cancel] at hf
    nlinarith
  · simp only [hs, Bool.false_eq_true, ↓reduceIte, hb', hc', ha'] at hf ⊢
    simp only [Nat.add_sub_cancel] at hf
    nlinarith

theorem Inst.ok.g_len {d : Inst} (hd : d.ok) (hG : d.useG = true) : d.B * d.T * d.HV ≤ d.g.len := by
  rcases Nat.eq_zero_or_pos (d.B * d.T) with h0 | h0
  · simp [h0]
  · have := hd.g_fits hG (d.B * d.T - 1) (d.HV - 1) (by omega) (by have := hd.HV_pos; omega)
    unfold gIdx at this
    obtain ⟨n', hn'⟩ : ∃ n', d.B * d.T = n' + 1 := ⟨d.B * d.T - 1, by omega⟩
    obtain ⟨a', ha'⟩ : ∃ a', d.HV = a' + 1 := ⟨d.HV - 1, by have := hd.HV_pos; omega⟩
    rw [hn', ha'] at this ⊢
    simp only [Nat.add_sub_cancel] at this
    nlinarith

theorem Inst.ok.gg_len {d : Inst} (hd : d.ok) (hG : d.useGamma = true) : d.HV ≤ d.gg.len := by
  have := hd.gg_fits hG (d.HV - 1) (by have := hd.HV_pos; omega)
  unfold ggIdx at this
  have := hd.HV_pos
  omega

theorem Inst.ok.cu_len {d : Inst} (hd : d.ok) (h : d.varlen = true) : d.N + 1 ≤ d.cu.len :=
  hd.cu_fits h d.N (Nat.lt_succ_self _)

theorem Inst.ok.ci_len {d : Inst} (hd : d.ok) (h : d.varlen = true) : 2 * d.NT ≤ d.ci.len := by
  rcases Nat.eq_zero_or_pos d.NT with h0 | h0
  · omega
  · have := hd.ci_fits h (d.NT - 1) 1 (by omega) (by omega)
    simp only [ciIdx] at this
    omega

theorem Inst.ok.bk3 {d : Inst} (hd : d.ok) : d.bk = 32 ∨ d.bk = 64 ∨ d.bk = 128 := by
  have := hd.bk_ok; omega
theorem Inst.ok.grid0_lt {d : Inst} (hd : d.ok) : grid0 d < 2 ^ 31 := hd.grid_x
theorem Inst.ok.grid1_lt {d : Inst} (hd : d.ok) : d.B * d.HV < 2 ^ 16 := hd.grid_y
theorem Inst.ok.size_lt {d : Inst} (hd : d.ok) : grid0 d * (d.B * d.HV) < 2 ^ 31 := by
  have := hd.grid_size; simpa using this
theorem Inst.ok.N_lt {d : Inst} (hd : d.ok) (h : d.varlen = true) : d.N < 2 ^ 31 := by
  have := hd.N_le h; omega
theorem Inst.ok.idx_ok' {d : Inst} (hd : d.ok) : d.idxD = .i32 ∨ d.idxD = .i64 := hd.idxD_dtype
theorem Inst.ok.hv_dvd' {d : Inst} (hd : d.ok) : d.H ∣ d.HV := Nat.dvd_of_mod_eq_zero hd.hv_dvd

/-- `h`'s value at chunk `r`, head `j`, key dim `x`, value dim `e` (the orientation `state_v_first` picks). -/
noncomputable def Vv.hh {d : Inst} (V : Vv d) (r j x e : Nat) : BF16 :=
  if d.svf = true then V.h r j e x else V.h r j x e

/-- `liftMag` of a `bfloat16` value (`Device.liftMag`: a subnormal counted at `2^-126`). -/
def L (x : ℚ) : ℚ := Device.liftMag .bf16 x

/-- The `float32` `+0` (`other=0.0`, the `tl.where` value `0` beside a `float32` tensor). -/
def zf32 : F32 := FloatV.litF32 (FloatV.ofPat 0)

/-- The `tl.dot` configuration of lines 154, 156, 158 and 180: `bfloat16` operands, the default
`float32` accumulator, the default `input_precision` (`tf32`; no effect on 16-bit operands) and
the default `max_num_imprecise_acc` (`0`, not an fp8 dot). -/
def cfgBF16 : DotCfg :=
  { a := .bf16, b := .bf16, acc := .f32, precision := .tf32, maxImpreciseAcc := 0 }

end Claims.ChunkFwdO
