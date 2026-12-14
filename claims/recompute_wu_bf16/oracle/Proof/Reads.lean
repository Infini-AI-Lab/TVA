import Proof.Cfg
import TVA.Proof

/-!
# Reading the instance's memory

The proof's value readers (`bfAt`, `f32At`, `idxAt`, ...), the value functions that the generated
`Pre` and `Post` quantify over (`kF`, `vF`, `betaF`, `cuF`, ...: each reads the initial memory at
the tensor's element), and the facts the generated `Inst.ok` and `Pre` give about the inputs, as
lemmas about those readers. `beta` is a buffer of the dtype `beta_t`; `betaf d` and `betab d` are
its views at `float32` and at `bfloat16`.
-/

namespace Claims.RecomputeWU

open TVA

/-! ## Readers -/

/-- The tokens of the batch. -/
def nTok (d : Inst) : Nat := d.B * d.T

/-- Element `j` of a `bfloat16` buffer. -/
def bfAt (b : Buf .bf16) (m : Mem) (j : Nat) : Option BF16 := m.read .bf16 (b.ptr (j : Int)).addr

/-- Element `j` of a `float32` buffer. -/
def f32At (b : Buf .f32) (m : Mem) (j : Nat) : Option F32 := m.read .f32 (b.ptr (j : Int)).addr

/-- Element `j` of a `bfloat16` buffer, `+0` when absent. -/
def bfV (b : Buf .bf16) (m : Mem) (j : Nat) : BF16 := (bfAt b m j).getD (FloatV.ofPat 0)

/-- Element `j` of a `float32` buffer, `+0` when absent. -/
def f32V (b : Buf .f32) (m : Mem) (j : Nat) : F32 := (f32At b m j).getD (FloatV.ofPat 0)

/-- Element `j` of an index buffer, as an integer, when present. -/
def idxAt {dt : DType} (b : Buf dt) (m : Mem) (j : Nat) : Option Int :=
  (m.read dt (b.ptr (j : Int)).addr).map idxInt

theorem bfV_of {b : Buf .bf16} {m : Mem} {j : Nat} {x : BF16} (h : bfAt b m j = some x) :
    bfV b m j = x := by
  unfold bfV; rw [h]; rfl

theorem f32V_of {b : Buf .f32} {m : Mem} {j : Nat} {x : F32} (h : f32At b m j = some x) :
    f32V b m j = x := by
  unfold f32V; rw [h]; rfl

/-- Element `(f, h)` of `beta` and of `g` (`[·, HV]`). -/
def hIdx (d : Inst) (f h : Nat) : Nat := f * d.HV + h

/-- `beta` as a `float32` buffer (for `beta_t = f32`). -/
def betaf (d : Inst) : Buf .f32 := ⟨d.beta.base, d.beta.len⟩

/-- `beta` as a `bfloat16` buffer (for `beta_t = bf16`). -/
def betab (d : Inst) : Buf .bf16 := ⟨d.beta.base, d.beta.len⟩

/-! ## The bounded input values -/

/-- A `k`, `v` value the walk meets: finite, `|x| ≤ 2^32`. -/
def KVOk (x : BF16) : Prop := x.isFinite = true ∧ |x.toRat| ≤ 2 ^ 32

/-- An `A` value: finite, `|x| ≤ 2^64`. -/
def AOk (x : BF16) : Prop := x.isFinite = true ∧ |x.toRat| ≤ 2 ^ 64

/-- A `float32` `beta` value: finite, `|x| ≤ 2^8`. -/
def BetaOk (x : F32) : Prop := x.isFinite = true ∧ |x.toRat| ≤ 2 ^ 8

/-- A `bfloat16` `beta` value: finite, `|x| ≤ 2^8`. -/
def BetaOkB (x : BF16) : Prop := x.isFinite = true ∧ |x.toRat| ≤ 2 ^ 8

/-- A `g` value: finite, `x ≤ 8`. -/
def GOk (x : F32) : Prop := x.isFinite = true ∧ x.toRat ≤ 8

/-! ## The value functions of the initial memory -/

/-- `k` read from the memory (the `k` of `Pre` and `Post`). -/
def kF (d : Inst) (m : Mem) : Nat → Nat → Nat → BF16 := fun f h c => bfV d.k m (kIdx d f h c)

/-- `v` read from the memory. -/
def vF (d : Inst) (m : Mem) : Nat → Nat → Nat → BF16 := fun f h c => bfV d.v m (vIdx d f h c)

/-- `A` read from the memory. -/
def AF (d : Inst) (m : Mem) : Nat → Nat → Nat → BF16 := fun f h j => bfV d.A m (AIdx d f h j)

/-- `g` read from the memory. -/
def gF (d : Inst) (m : Mem) : Nat → Nat → F32 := fun f h => f32V d.g m (gIdx d f h)

/-- `beta` read from the memory, at its dtype. -/
def betaF (d : Inst) (m : Mem) : Nat → Nat → d.beta_t.Val := fun f h =>
  (m.read d.beta_t (d.beta.ptr (betaIdx d f h)).addr).getD (DType.ofBits d.beta_t 0)

/-- `cu_seqlens` read from the memory, at its dtype. -/
def cuF (d : Inst) (m : Mem) : Nat → d.idx.Val := fun i =>
  (m.read d.idx (d.cu.ptr (cuIdx d i)).addr).getD (DType.ofBits d.idx 0)

/-- `chunk_indices` read from the memory, at its dtype. -/
def ciF (d : Inst) (m : Mem) : Nat → Nat → d.idx.Val := fun r s =>
  (m.read d.idx (d.ci.ptr (ciIdx d r s)).addr).getD (DType.ofBits d.idx 0)

/-- `cu_seqlens[n]` as a natural number. -/
def cuN (d : Inst) (m : Mem) (n : Nat) : Nat := Int.toNat (cuAt d (cuF d m) n)

/-- The length of sequence `n`, `cu_seqlens[n + 1] - cu_seqlens[n]`. -/
def seqLen (d : Inst) (m : Mem) (n : Nat) : Nat := cuN d m (n + 1) - cuN d m n

/-- `chunk_indices[i, 0]`, the sequence of program `i`. -/
def chSeq (d : Inst) (m : Mem) (i : Nat) : Nat := Int.toNat (seqAt d (ciF d m) i)

/-- `chunk_indices[i, 1]`, the chunk of program `i` in its sequence. -/
def chChunk (d : Inst) (m : Mem) (i : Nat) : Nat := Int.toNat (chkAt d (ciF d m) i)

/-- The operand `b_vb` of line 115 for `v[f, h, c]`, as the spec states it. -/
def vbE (d : Inst) (m : Mem) (f h c : Nat) : BF16 :=
  beta_tToBF16 (beta_tMul (beta_tCvt d.beta_t (vF d m f h c)) (betaF d m f h))

/-! ## Facts from `Inst.ok` -/

/-- `n·X·Y ≤ len` from the last element of an `[n, X, Y]` tensor being inside. -/
theorem len_of_fits3 {n X Y len : Nat} (hn : 0 < n) (hX : 0 < X) (hY : 0 < Y)
    (h : (n - 1) * (X * Y) + (X - 1) * Y + (Y - 1) < len) : n * X * Y ≤ len := by
  obtain ⟨a, rfl⟩ : ∃ a, n = a + 1 := ⟨n - 1, by omega⟩
  obtain ⟨b, rfl⟩ : ∃ b, X = b + 1 := ⟨X - 1, by omega⟩
  obtain ⟨c, rfl⟩ : ∃ c, Y = c + 1 := ⟨Y - 1, by omega⟩
  simp only [Nat.add_sub_cancel] at h
  have e : (a + 1) * (b + 1) * (c + 1) = a * ((b + 1) * (c + 1)) + b * (c + 1) + c + 1 := by ring
  omega

/-- `n·X ≤ len` from the last element of an `[n, X]` tensor being inside. -/
theorem len_of_fits2 {n X len : Nat} (hn : 0 < n) (hX : 0 < X)
    (h : (n - 1) * X + (X - 1) < len) : n * X ≤ len := by
  obtain ⟨a, rfl⟩ : ∃ a, n = a + 1 := ⟨n - 1, by omega⟩
  obtain ⟨b, rfl⟩ : ∃ b, X = b + 1 := ⟨X - 1, by omega⟩
  simp only [Nat.add_sub_cancel] at h
  have e : (a + 1) * (b + 1) = a * (b + 1) + b + 1 := by ring
  omega

/-- The offsets' bound, with `nTok`. -/
theorem Inst.ok.size_lt' {d : Inst} (hd : d.ok) :
    (nTok d + 64) * d.HV * (d.K + d.V + 64) < 2 ^ 62 := hd.size_lt

/-- `k` holds `[B, T, H, K]`. -/
theorem Inst.ok.k_len {d : Inst} (hd : d.ok) : nTok d * d.H * d.K ≤ d.k.len := by
  rcases Nat.eq_zero_or_pos (nTok d) with h0 | h0
  · rw [h0]; simp
  · have := hd.k_fits (nTok d - 1) (d.H - 1) (d.K - 1) (by unfold nTok at *; omega) (by have := hd.h_pos; omega)
      (by have := hd.k_pos; omega)
    unfold kIdx at this
    exact len_of_fits3 h0 hd.h_pos hd.k_pos (by nlinarith)

/-- `v` holds `[B, T, HV, V]`. -/
theorem Inst.ok.v_len {d : Inst} (hd : d.ok) : nTok d * d.HV * d.V ≤ d.v.len := by
  rcases Nat.eq_zero_or_pos (nTok d) with h0 | h0
  · rw [h0]; simp
  · have := hd.v_fits (nTok d - 1) (d.HV - 1) (d.V - 1) (by unfold nTok at *; omega) (by have := hd.hv_pos; omega)
      (by have := hd.v_pos; omega)
    unfold vIdx at this
    exact len_of_fits3 h0 hd.hv_pos hd.v_pos (by nlinarith)

/-- `A` holds `[B, T, HV, 64]`. -/
theorem Inst.ok.A_len {d : Inst} (hd : d.ok) : nTok d * d.HV * 64 ≤ d.A.len := by
  rcases Nat.eq_zero_or_pos (nTok d) with h0 | h0
  · rw [h0]; simp
  · have := hd.A_fits (nTok d - 1) (d.HV - 1) 63 (by unfold nTok at *; omega) (by have := hd.hv_pos; omega)
      (by norm_num)
    unfold AIdx at this
    exact len_of_fits3 h0 hd.hv_pos (by norm_num) (by nlinarith)

/-- `w` holds `[B, T, HV, K]`. -/
theorem Inst.ok.w_len {d : Inst} (hd : d.ok) : nTok d * d.HV * d.K ≤ d.w.len := by
  rcases Nat.eq_zero_or_pos (nTok d) with h0 | h0
  · rw [h0]; simp
  · have := hd.w_fits (nTok d - 1) (d.HV - 1) (d.K - 1) (by unfold nTok at *; omega) (by have := hd.hv_pos; omega)
      (by have := hd.k_pos; omega)
    unfold wIdx at this
    exact len_of_fits3 h0 hd.hv_pos hd.k_pos (by nlinarith)

/-- `u` holds `[B, T, HV, V]`. -/
theorem Inst.ok.u_len {d : Inst} (hd : d.ok) : nTok d * d.HV * d.V ≤ d.u.len := by
  rcases Nat.eq_zero_or_pos (nTok d) with h0 | h0
  · rw [h0]; simp
  · have := hd.u_fits (nTok d - 1) (d.HV - 1) (d.V - 1) (by unfold nTok at *; omega) (by have := hd.hv_pos; omega)
      (by have := hd.v_pos; omega)
    unfold uIdx at this
    exact len_of_fits3 h0 hd.hv_pos hd.v_pos (by nlinarith)

/-- `beta` holds `[B, T, HV]`. -/
theorem Inst.ok.beta_len {d : Inst} (hd : d.ok) : nTok d * d.HV ≤ d.beta.len := by
  rcases Nat.eq_zero_or_pos (nTok d) with h0 | h0
  · rw [h0]; simp
  · have := hd.beta_fits (nTok d - 1) (d.HV - 1) (by unfold nTok at *; omega) (by have := hd.hv_pos; omega)
    unfold betaIdx at this
    exact len_of_fits2 h0 hd.hv_pos (by nlinarith)

/-- `g` holds `[B, T, HV]`. -/
theorem Inst.ok.g_len {d : Inst} (hd : d.ok) : nTok d * d.HV ≤ d.g.len := by
  rcases Nat.eq_zero_or_pos (nTok d) with h0 | h0
  · rw [h0]; simp
  · have := hd.g_fits (nTok d - 1) (d.HV - 1) (by unfold nTok at *; omega) (by have := hd.hv_pos; omega)
    unfold gIdx at this
    exact len_of_fits2 h0 hd.hv_pos (by nlinarith)

/-- A packed batch's `cu_seqlens` holds `N + 1` entries. -/
theorem Inst.ok.cu_len {d : Inst} (hd : d.ok) (hv : d.isVarlen = true) : d.N + 1 ≤ d.cu.len := by
  have := hd.cu_fits hv d.N (by omega)
  unfold cuIdx at this; omega

/-- A packed batch's `chunk_indices` holds `NT` rows. -/
theorem Inst.ok.ci_len {d : Inst} (hd : d.ok) (hv : d.isVarlen = true) : 2 * d.NT ≤ d.ci.len := by
  rcases Nat.eq_zero_or_pos d.NT with h0 | h0
  · omega
  · have := hd.ci_fits hv (d.NT - 1) 1 (by omega) (by omega)
    unfold ciIdx at this; omega


/-! ## Facts from `Pre` -/

theorem Pre.kv {d : Inst} {init : Mem} (h : Pre d init) : d.k.Valid init := by
  unfold Pre at h; exact h.1

theorem Pre.vv {d : Inst} {init : Mem} (h : Pre d init) : d.v.Valid init := by
  unfold Pre at h; exact h.2.1

theorem Pre.betav {d : Inst} {init : Mem} (h : Pre d init) : d.beta.Valid init := by
  unfold Pre at h; exact h.2.2.1

theorem Pre.Av {d : Inst} {init : Mem} (h : Pre d init) : d.A.Valid init := by
  unfold Pre at h; exact h.2.2.2.1

theorem Pre.gv {d : Inst} {init : Mem} (h : Pre d init) : d.g.Valid init := by
  unfold Pre at h; exact h.2.2.2.2.1

theorem Pre.wv {d : Inst} {init : Mem} (h : Pre d init) : d.w.Valid init := by
  unfold Pre at h; exact h.2.2.2.2.2.1

theorem Pre.uv {d : Inst} {init : Mem} (h : Pre d init) : d.u.Valid init := by
  unfold Pre at h; exact h.2.2.2.2.2.2.1

theorem Pre.cuv {d : Inst} {init : Mem} (h : Pre d init) (hv : d.isVarlen = true) :
    d.cu.Valid init := by
  unfold Pre at h; exact h.2.2.2.2.2.2.2.1 hv

theorem Pre.civ {d : Inst} {init : Mem} (h : Pre d init) (hv : d.isVarlen = true) :
    d.ci.Valid init := by
  unfold Pre at h; exact h.2.2.2.2.2.2.2.2.1 hv

/-- A covered `k` element is finite and at most `2^32`. -/
theorem Pre.k_vals {d : Inst} {init : Mem} (hpre : Pre d init) {f h c : Nat} (hf : f < nTok d)
    (hh : h < d.H) (hc : c < d.K) : ∃ x, bfAt d.k init (kIdx d f h c) = some x ∧ KVOk x := by
  unfold Pre at hpre
  obtain ⟨-, -, -, -, -, -, -, -, -, k, v, beta, g, A, cu, ci, hk, hv, hb, hg, hA, hcu, hci, ha⟩ := hpre
  refine ⟨k f h c, hk f h c hf hh hc, ?_⟩
  have := (ha.vals_k f hf h hh c hc).2
  exact ⟨this.1, by have := this.2; unfold FloatV.toReal at this; exact_mod_cast this⟩

/-- A covered `v` element is finite and at most `2^32`. -/
theorem Pre.v_vals {d : Inst} {init : Mem} (hpre : Pre d init) {f h c : Nat} (hf : f < nTok d)
    (hh : h < d.HV) (hc : c < d.V) : ∃ x, bfAt d.v init (vIdx d f h c) = some x ∧ KVOk x := by
  unfold Pre at hpre
  obtain ⟨-, -, -, -, -, -, -, -, -, k, v, beta, g, A, cu, ci, hk, hv, hb, hg, hA, hcu, hci, ha⟩ := hpre
  refine ⟨v f h c, hv f h c hf hh hc, ?_⟩
  have := (ha.vals_v f hf h hh c hc).2
  exact ⟨this.1, by have := this.2; unfold FloatV.toReal at this; exact_mod_cast this⟩

/-- A covered `A` element is finite and at most `2^64`. -/
theorem Pre.A_vals {d : Inst} {init : Mem} (hpre : Pre d init) {f h j : Nat} (hf : f < nTok d)
    (hh : h < d.HV) (hj : j < 64) : ∃ x, bfAt d.A init (AIdx d f h j) = some x ∧ AOk x := by
  unfold Pre at hpre
  obtain ⟨-, -, -, -, -, -, -, -, -, k, v, beta, g, A, cu, ci, hk, hv, hb, hg, hA, hcu, hci, ha⟩ := hpre
  refine ⟨A f h j, hA f h j hf hh hj, ?_⟩
  have := (ha.vals_A f hf h hh j hj).2
  exact ⟨this.1, by have := this.2; unfold FloatV.toReal at this; exact_mod_cast this⟩

/-- A covered `g` element is finite and at most `8`. -/
theorem Pre.g_vals {d : Inst} {init : Mem} (hpre : Pre d init) {f h : Nat} (hf : f < nTok d)
    (hh : h < d.HV) : ∃ x, f32At d.g init (gIdx d f h) = some x ∧ GOk x := by
  unfold Pre at hpre
  obtain ⟨-, -, -, -, -, -, -, -, -, k, v, beta, g, A, cu, ci, hk, hv, hb, hg, hA, hcu, hci, ha⟩ := hpre
  refine ⟨g f h, hg f h hf hh, ?_⟩
  have := (ha.vals_g f hf h hh).2
  exact ⟨this.1, by have := this.2; unfold FloatV.toReal at this; exact_mod_cast this⟩

/-- A covered `float32` `beta` element is finite and at most `2^8`. -/
theorem Pre.beta_vals32 {d : Inst} {init : Mem} (hpre : Pre d init) (hbt : d.beta_t = .f32)
    {f h : Nat} (hf : f < nTok d) (hh : h < d.HV) :
    ∃ x : F32, f32At (betaf d) init (hIdx d f h) = some x ∧ BetaOk x := by
  obtain ⟨isV, bt, idx, B, T, H, HV, K, V, N, NT, k, v, beta, A, g, w, u, cu, ci⟩ := d
  simp only at hbt
  subst hbt
  unfold Pre at hpre
  obtain ⟨-, -, -, -, -, -, -, -, -, k', v', beta', g', A', cu', ci', hk, hv, hb, hg, hA, hcu, hci, ha⟩ := hpre
  refine ⟨beta' f h, ?_, ?_⟩
  · simpa [f32At, betaf, hIdx, betaIdx, Buf.ptr] using hb f h hf hh
  · have := (ha.vals_beta f hf h hh).2
    simp only [beta_tFin, beta_tReal] at this
    exact ⟨this.1, by have := this.2; unfold FloatV.toReal at this; exact_mod_cast this⟩

/-- A covered `bfloat16` `beta` element is finite and at most `2^8`. -/
theorem Pre.beta_vals16 {d : Inst} {init : Mem} (hpre : Pre d init) (hbt : d.beta_t = .bf16)
    {f h : Nat} (hf : f < nTok d) (hh : h < d.HV) :
    ∃ x : BF16, bfAt (betab d) init (hIdx d f h) = some x ∧ BetaOkB x := by
  obtain ⟨isV, bt, idx, B, T, H, HV, K, V, N, NT, k, v, beta, A, g, w, u, cu, ci⟩ := d
  simp only at hbt
  subst hbt
  unfold Pre at hpre
  obtain ⟨-, -, -, -, -, -, -, -, -, k', v', beta', g', A', cu', ci', hk, hv, hb, hg, hA, hcu, hci, ha⟩ := hpre
  refine ⟨beta' f h, ?_, ?_⟩
  · simpa [bfAt, betab, hIdx, betaIdx, Buf.ptr] using hb f h hf hh
  · have := (ha.vals_beta f hf h hh).2
    simp only [beta_tFin, beta_tReal] at this
    exact ⟨this.1, by have := this.2; unfold FloatV.toReal at this; exact_mod_cast this⟩


/-! ## The packed batch's tables -/

/-- The tables' entries as the readers see them, and the assumptions on them. -/
theorem Pre.tabs {d : Inst} {init : Mem} (hpre : Pre d init) (hv : d.isVarlen = true) :
    ∃ (k : Nat → Nat → Nat → BF16) (v : Nat → Nat → Nat → BF16) (beta : Nat → Nat → d.beta_t.Val)
      (g : Nat → Nat → F32) (A : Nat → Nat → Nat → BF16) (cu : Nat → d.idx.Val)
      (ci : Nat → Nat → d.idx.Val), Assumes d k v beta g A cu ci ∧
      (∀ i, i < d.N + 1 → init.read d.idx (d.cu.ptr (cuIdx d i)).addr = some (cu i)) ∧
      (∀ r s, r < d.NT → s < 2 → init.read d.idx (d.ci.ptr (ciIdx d r s)).addr = some (ci r s)) := by
  unfold Pre at hpre
  obtain ⟨-, -, -, -, -, -, -, -, -, k, v, beta, g, A, cu, ci, hk, hv', hb, hg, hA, hcu, hci, ha⟩ := hpre
  exact ⟨k, v, beta, g, A, cu, ci, ha, hcu hv, hci hv⟩

theorem cuF_of_read {d : Inst} {init : Mem} {cu : Nat → d.idx.Val} {i : Nat}
    (h : init.read d.idx (d.cu.ptr (cuIdx d i)).addr = some (cu i)) : cuF d init i = cu i := by
  simp only [cuF]; rw [h]; rfl

theorem ciF_of_read {d : Inst} {init : Mem} {ci : Nat → Nat → d.idx.Val} {r s : Nat}
    (h : init.read d.idx (d.ci.ptr (ciIdx d r s)).addr = some (ci r s)) : ciF d init r s = ci r s := by
  simp only [ciF]; rw [h]; rfl

/-- `cu_seqlens[0] = 0`. -/
theorem Pre.cu_zero {d : Inst} {init : Mem} (hpre : Pre d init) (hv : d.isVarlen = true) :
    cuAt d (cuF d init) 0 = 0 := by
  obtain ⟨k, v, beta, g, A, cu, ci, ha, hc, hi⟩ := hpre.tabs hv
  have t := ha.tables hv
  unfold cuAt; rw [cuF_of_read (hc 0 (by omega))]; exact t.1.1.1.1.1

/-- `cu_seqlens[N] = T`. -/
theorem Pre.cu_last_int {d : Inst} {init : Mem} (hpre : Pre d init) (hv : d.isVarlen = true) :
    cuAt d (cuF d init) d.N = (d.T : ℤ) := by
  obtain ⟨k, v, beta, g, A, cu, ci, ha, hc, hi⟩ := hpre.tabs hv
  have t := ha.tables hv
  unfold cuAt; rw [cuF_of_read (hc d.N (by omega))]; exact t.1.1.1.1.2

/-- `cu_seqlens` is non-decreasing. -/
theorem Pre.cu_mono_int {d : Inst} {init : Mem} (hpre : Pre d init) (hv : d.isVarlen = true) :
    ∀ i, i < d.N → cuAt d (cuF d init) i ≤ cuAt d (cuF d init) (i + 1) := by
  obtain ⟨k, v, beta, g, A, cu, ci, ha, hc, hi⟩ := hpre.tabs hv
  have t := ha.tables hv
  intro i hi'
  unfold cuAt
  rw [cuF_of_read (hc i (by omega)), cuF_of_read (hc (i + 1) (by omega))]
  exact t.1.1.1.2 i hi'

/-- Every `cu_seqlens` entry up to `N` is non-negative. -/
theorem Pre.cu_nonneg {d : Inst} {init : Mem} (hpre : Pre d init) (hv : d.isVarlen = true) :
    ∀ i, i ≤ d.N → 0 ≤ cuAt d (cuF d init) i := by
  intro i
  induction i with
  | zero => intro _; rw [hpre.cu_zero hv]
  | succ i ih => intro h; exact (ih (by omega)).trans (hpre.cu_mono_int hv i (by omega))

/-- `cu_seqlens[n]` is present, as the natural number `cuN`. -/
theorem Pre.idxAt_cu {d : Inst} {init : Mem} (hpre : Pre d init) (hv : d.isVarlen = true)
    {n : Nat} (hn : n ≤ d.N) : idxAt d.cu init n = some ((cuN d init n : Nat) : Int) := by
  obtain ⟨k, v, beta, g, A, cu, ci, ha, hc, hi⟩ := hpre.tabs hv
  have h0 := hpre.cu_nonneg hv n hn
  have hrd : init.read d.idx (d.cu.ptr (n : Int)).addr = some (cu n) := hc n (by omega)
  unfold idxAt
  rw [hrd]
  simp only [Option.map_some]
  congr 1
  unfold cuN
  rw [Int.toNat_of_nonneg h0]
  unfold cuAt
  rw [cuF_of_read (hc n (by omega))]

/-- The sequence's end is inside the batch. -/
theorem Pre.cuN_le {d : Inst} {init : Mem} (hpre : Pre d init) (hv : d.isVarlen = true)
    {n : Nat} (hn : n ≤ d.N) : cuN d init n ≤ d.T := by
  have h1 : ∀ k, k + n ≤ d.N → cuAt d (cuF d init) n ≤ cuAt d (cuF d init) (n + k) := by
    intro k
    induction k with
    | zero => intro _; simp
    | succ k ih =>
      intro h
      exact (ih (by omega)).trans (hpre.cu_mono_int hv (n + k) (by omega))
  have := h1 (d.N - n) (by omega)
  rw [show n + (d.N - n) = d.N by omega, hpre.cu_last_int hv] at this
  unfold cuN
  omega

/-- `cu_seqlens` is non-decreasing (naturals). -/
theorem Pre.cu_mono {d : Inst} {init : Mem} (hpre : Pre d init) (hv : d.isVarlen = true)
    {n : Nat} (hn : n < d.N) : cuN d init n ≤ cuN d init (n + 1) := by
  have := hpre.cu_mono_int hv n hn
  unfold cuN; omega

/-- `cu_seqlens[N] = T` (naturals). -/
theorem Pre.cu_last {d : Inst} {init : Mem} (hpre : Pre d init) (hv : d.isVarlen = true) :
    cuN d init d.N = d.T := by
  have := hpre.cu_last_int hv
  unfold cuN; omega

/-- `cu_seqlens` is non-decreasing from `n` to `n'`. -/
theorem Pre.cu_mono' {d : Inst} {init : Mem} (hpre : Pre d init) (hv : d.isVarlen = true) :
    ∀ n n', n ≤ n' → n' ≤ d.N → cuN d init n ≤ cuN d init n' := by
  intro n n' hn
  induction n', hn using Nat.le_induction with
  | base => intro _; exact le_rfl
  | succ n' hn ih =>
    intro h
    exact (ih (by omega)).trans (hpre.cu_mono hv (by omega))

/-- Each row of `chunk_indices` names a sequence and one of its chunks. -/
theorem Pre.ci_ok {d : Inst} {init : Mem} (hpre : Pre d init) (hv : d.isVarlen = true) :
    ∀ i, i < d.NT → chSeq d init i < d.N ∧ chChunk d init i * 64 < seqLen d init (chSeq d init i) := by
  obtain ⟨k, v, beta, g, A, cu, ci, ha, hc, hi⟩ := hpre.tabs hv
  have t := ha.tables hv
  intro r hr
  obtain ⟨⟨⟨h0, hN⟩, hc0⟩, hlt⟩ := t.1.1.2 r hr
  have e1 : seqAt d (ciF d init) r = seqAt d ci r := by
    unfold seqAt; rw [ciF_of_read (hi r 0 hr (by omega))]
  have e2 : chkAt d (ciF d init) r = chkAt d ci r := by
    unfold chkAt; rw [ciF_of_read (hi r 1 hr (by omega))]
  have hsN : (seqAt d ci r).toNat < d.N := by omega
  have e3 : cuAt d (cuF d init) ((seqAt d ci r).toNat + 1) = cuAt d cu ((seqAt d ci r).toNat + 1) := by
    unfold cuAt; rw [cuF_of_read (hc _ (by omega))]
  have e4 : cuAt d (cuF d init) ((seqAt d ci r).toNat) = cuAt d cu ((seqAt d ci r).toNat) := by
    unfold cuAt; rw [cuF_of_read (hc _ (by omega))]
  have hmono := hpre.cu_mono hv hsN
  unfold chSeq chChunk seqLen cuN
  rw [e1, e2, e3, e4]
  refine ⟨hsN, ?_⟩
  have h5 := hpre.cu_nonneg hv ((seqAt d ci r).toNat) (by omega)
  have h6 := hpre.cu_mono_int hv ((seqAt d ci r).toNat) hsN
  rw [e4] at h5 h6; rw [e3] at h6
  omega

/-- `chunk_indices` lists each (sequence, chunk) once. -/
theorem Pre.ci_once {d : Inst} {init : Mem} (hpre : Pre d init) (hv : d.isVarlen = true) :
    ∀ i i', i < d.NT → i' < d.NT → chSeq d init i = chSeq d init i' →
      chChunk d init i = chChunk d init i' → i = i' := by
  obtain ⟨k, v, beta, g, A, cu, ci, ha, hc, hi⟩ := hpre.tabs hv
  have t := ha.tables hv
  intro r r' hr hr' hs hch
  by_contra hne
  have e : ∀ x, x < d.NT → seqAt d (ciF d init) x = seqAt d ci x ∧ chkAt d (ciF d init) x = chkAt d ci x := by
    intro x hx
    exact ⟨by unfold seqAt; rw [ciF_of_read (hi x 0 hx (by omega))],
      by unfold chkAt; rw [ciF_of_read (hi x 1 hx (by omega))]⟩
  have ⟨a1, a2⟩ := e r hr
  have ⟨b1, b2⟩ := e r' hr'
  obtain ⟨⟨⟨h0, hN⟩, hc0⟩, hlt⟩ := t.1.1.2 r hr
  obtain ⟨⟨⟨h0', hN'⟩, hc0'⟩, hlt'⟩ := t.1.1.2 r' hr'
  have hs' : seqAt d ci r = seqAt d ci r' := by
    unfold chSeq at hs; rw [a1, b1] at hs; omega
  have hch' : chkAt d ci r = chkAt d ci r' := by
    unfold chChunk at hch; rw [a2, b2] at hch; omega
  exact t.1.2 r hr r' hr' hne ⟨hs', hch'⟩

/-- Every chunk of every sequence is a row of `chunk_indices`. -/
theorem Pre.ci_all {d : Inst} {init : Mem} (hpre : Pre d init) (hv : d.isVarlen = true) :
    ∀ n j, n < d.N → j * 64 < seqLen d init n →
      ∃ i, i < d.NT ∧ chSeq d init i = n ∧ chChunk d init i = j := by
  obtain ⟨k, v, beta, g, A, cu, ci, ha, hc, hi⟩ := hpre.tabs hv
  have t := ha.tables hv
  intro n j hn hj
  have e3 : cuAt d (cuF d init) (n + 1) = cuAt d cu (n + 1) := by
    unfold cuAt; rw [cuF_of_read (hc _ (by omega))]
  have e4 : cuAt d (cuF d init) n = cuAt d cu n := by
    unfold cuAt; rw [cuF_of_read (hc _ (by omega))]
  have hmono := hpre.cu_mono hv hn
  have hjT : j < d.T := by
    have := hpre.cuN_le hv (n := n + 1) (by omega)
    unfold seqLen at hj; omega
  have hj' : ((j * 64 : ℕ) : ℤ) < cuAt d cu (n + 1) - cuAt d cu n := by
    unfold seqLen cuN at hj
    rw [e3, e4] at hj
    have h5 := hpre.cu_nonneg hv n (by omega)
    have h6 := hpre.cu_mono_int hv n hn
    rw [e4] at h5 h6; rw [e3] at h6
    omega
  obtain ⟨r, hr, hr1, hr2⟩ := t.2 n hn j hjT hj'
  refine ⟨r, hr, ?_, ?_⟩
  · unfold chSeq; rw [show seqAt d (ciF d init) r = seqAt d ci r by
      unfold seqAt; rw [ciF_of_read (hi r 0 hr (by omega))]]; omega
  · unfold chChunk; rw [show chkAt d (ciF d init) r = chkAt d ci r by
      unfold chkAt; rw [ciF_of_read (hi r 1 hr (by omega))]]; omega

/-- A `chunk_indices` entry is present and non-negative. -/
theorem Pre.idxAt_ci {d : Inst} {init : Mem} (hpre : Pre d init) (hv : d.isVarlen = true)
    {j : Nat} (hj : j < 2 * d.NT) :
    idxAt d.ci init j = some (((idxAt d.ci init j).getD 0).toNat : Int) := by
  obtain ⟨k, v, beta, g, A, cu, ci, ha, hc, hi⟩ := hpre.tabs hv
  have t := ha.tables hv
  have hr : j / 2 < d.NT := by omega
  have hs : j % 2 < 2 := Nat.mod_lt _ (by norm_num)
  have hrd := hi (j / 2) (j % 2) hr hs
  have hidx : ciIdx d (j / 2) (j % 2) = j := by unfold ciIdx; omega
  rw [hidx] at hrd
  obtain ⟨⟨⟨h0, hN⟩, hc0⟩, hlt⟩ := t.1.1.2 (j / 2) hr
  unfold idxAt
  rw [hrd]
  simp only [Option.map_some, Option.getD_some]
  congr 1
  rw [Int.toNat_of_nonneg]
  rcases Nat.mod_two_eq_zero_or_one j with h | h
  · rw [h]; exact h0
  · rw [h]; exact hc0

/-- `chunk_indices[r, 0]` is present, as the natural number `chSeq`. -/
theorem Pre.idxAt_ci_seq {d : Inst} {init : Mem} (hpre : Pre d init) (hv : d.isVarlen = true)
    {r : Nat} (hr : r < d.NT) : idxAt d.ci init (2 * r) = some ((chSeq d init r : Nat) : Int) := by
  obtain ⟨k, v, beta, g, A, cu, ci, ha, hc, hi⟩ := hpre.tabs hv
  have t := ha.tables hv
  obtain ⟨⟨⟨h0, hN⟩, hc0⟩, hlt⟩ := t.1.1.2 r hr
  have hrd : init.read d.idx (d.ci.ptr ((2 * r : Nat) : Int)).addr = some (ci r 0) := by
    have e : ciIdx d r 0 = 2 * r := by unfold ciIdx; omega
    have := hi r 0 hr (by omega)
    rw [e] at this
    exact this
  unfold idxAt
  rw [hrd]
  simp only [Option.map_some]
  congr 1
  unfold chSeq
  rw [show seqAt d (ciF d init) r = seqAt d ci r by
    unfold seqAt; rw [ciF_of_read (hi r 0 hr (by omega))]]
  exact (Int.toNat_of_nonneg h0).symm

/-- `chunk_indices[r, 1]` is present, as the natural number `chChunk`. -/
theorem Pre.idxAt_ci_chunk {d : Inst} {init : Mem} (hpre : Pre d init) (hv : d.isVarlen = true)
    {r : Nat} (hr : r < d.NT) :
    idxAt d.ci init (2 * r + 1) = some ((chChunk d init r : Nat) : Int) := by
  obtain ⟨k, v, beta, g, A, cu, ci, ha, hc, hi⟩ := hpre.tabs hv
  have t := ha.tables hv
  obtain ⟨⟨⟨h0, hN⟩, hc0⟩, hlt⟩ := t.1.1.2 r hr
  have hrd : init.read d.idx (d.ci.ptr ((2 * r + 1 : Nat) : Int)).addr = some (ci r 1) := by
    have e : ciIdx d r 1 = 2 * r + 1 := by unfold ciIdx; omega
    have := hi r 1 hr (by omega)
    rw [e] at this
    exact this
  unfold idxAt
  rw [hrd]
  simp only [Option.map_some]
  congr 1
  unfold chChunk
  rw [show chkAt d (ciF d init) r = chkAt d ci r by
    unfold chkAt; rw [ciF_of_read (hi r 1 hr (by omega))]]
  exact (Int.toNat_of_nonneg hc0).symm

/-- The model at a `float32` `beta`. -/
theorem model_f32 {d : Inst} (hbt : d.beta_t = .f32) :
    model d = Translated.Claims.RecomputeWU.recompute_w_u_fwd_kernel (dt_beta_t := .f32)
      (dt_idx := d.idx) (d.k.ptr 0) (d.v.ptr 0) ((betaf d).ptr 0) (d.w.ptr 0) (d.u.ptr 0)
      (d.A.ptr 0) (d.g.ptr 0) (d.cu.ptr 0) (d.ci.ptr 0) (IntV.ofNat d.T) d.H d.HV d.K d.V
      d.isVarlen := by
  obtain ⟨isV, bt, idx, B, T, H, HV, K, V, N, NT, k, v, beta, A, g, w, u, cu, ci⟩ := d
  simp only at hbt
  subst hbt
  rfl

/-- The model at a `bfloat16` `beta`. -/
theorem model_bf16 {d : Inst} (hbt : d.beta_t = .bf16) :
    model d = Translated.Claims.RecomputeWU.recompute_w_u_fwd_kernel (dt_beta_t := .bf16)
      (dt_idx := d.idx) (d.k.ptr 0) (d.v.ptr 0) ((betab d).ptr 0) (d.w.ptr 0) (d.u.ptr 0)
      (d.A.ptr 0) (d.g.ptr 0) (d.cu.ptr 0) (d.ci.ptr 0) (IntV.ofNat d.T) d.H d.HV d.K d.V
      d.isVarlen := by
  obtain ⟨isV, bt, idx, B, T, H, HV, K, V, N, NT, k, v, beta, A, g, w, u, cu, ci⟩ := d
  simp only at hbt
  subst hbt
  rfl

/-! ## The value functions read the initial values back -/

theorem Pre.k_read {d : Inst} {init : Mem} (hpre : Pre d init) {f h c : Nat} (hf : f < nTok d)
    (hh : h < d.H) (hc : c < d.K) :
    init.read .bf16 (d.k.ptr (kIdx d f h c)).addr = some (kF d init f h c) := by
  obtain ⟨x, hx, -⟩ := hpre.k_vals hf hh hc
  unfold kF; rw [bfV_of hx]; exact hx

theorem Pre.v_read {d : Inst} {init : Mem} (hpre : Pre d init) {f h c : Nat} (hf : f < nTok d)
    (hh : h < d.HV) (hc : c < d.V) :
    init.read .bf16 (d.v.ptr (vIdx d f h c)).addr = some (vF d init f h c) := by
  obtain ⟨x, hx, -⟩ := hpre.v_vals hf hh hc
  unfold vF; rw [bfV_of hx]; exact hx

theorem Pre.A_read {d : Inst} {init : Mem} (hpre : Pre d init) {f h j : Nat} (hf : f < nTok d)
    (hh : h < d.HV) (hj : j < 64) :
    init.read .bf16 (d.A.ptr (AIdx d f h j)).addr = some (AF d init f h j) := by
  obtain ⟨x, hx, -⟩ := hpre.A_vals hf hh hj
  unfold AF; rw [bfV_of hx]; exact hx

theorem Pre.g_read {d : Inst} {init : Mem} (hpre : Pre d init) {f h : Nat} (hf : f < nTok d)
    (hh : h < d.HV) :
    init.read .f32 (d.g.ptr (gIdx d f h)).addr = some (gF d init f h) := by
  obtain ⟨x, hx, -⟩ := hpre.g_vals hf hh
  unfold gF; rw [f32V_of hx]; exact hx

theorem Pre.beta_read {d : Inst} {init : Mem} (hpre : Pre d init) {f h : Nat} (hf : f < nTok d)
    (hh : h < d.HV) :
    init.read d.beta_t (d.beta.ptr (betaIdx d f h)).addr = some (betaF d init f h) := by
  unfold Pre at hpre
  obtain ⟨-, -, -, -, -, -, -, -, -, k, v, beta, g, A, cu, ci, hk, hv, hb, hg, hA, hcu, hci, ha⟩ := hpre
  have := hb f h hf hh
  unfold betaF; rw [this]; rfl

theorem Pre.cu_read {d : Inst} {init : Mem} (hpre : Pre d init) (hv : d.isVarlen = true) {i : Nat}
    (hi : i < d.N + 1) : init.read d.idx (d.cu.ptr (cuIdx d i)).addr = some (cuF d init i) := by
  obtain ⟨k, v, beta, g, A, cu, ci, ha, hc, hi'⟩ := hpre.tabs hv
  rw [cuF_of_read (hc i hi)]; exact hc i hi

end Claims.RecomputeWU
