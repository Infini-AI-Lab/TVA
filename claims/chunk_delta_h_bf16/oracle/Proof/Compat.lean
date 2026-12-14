import Proof.NumDefs
import Proof.NumUtil

/-!
# `chunk_delta_h_bf16`: the proof's view of the generated claim

The generated claim states `Post` about value functions `k w u g h vn hin ht` (the tensors'
elements) and its quantities (`vrefS`, `Step`, `tolV`, `errStep`, `Vals`, `StOk`, ...) take those
functions. The proof reads the values of a memory with the readers `kV m d`, `wV m d`, ... (the
element a tensor's index names, `default` where nothing is read) and states its facts with the
generated quantities at those readers: the wrappers below are the generated definitions applied to
the readers, under the names the proof uses (`vrefS init fin d n hv j t i`, ...). The numeric
shapes of the generated `hn`, `hl`, ... (a square root of a sum) are shown to be `colNorm`.

Also here: the index maps in the form the proof computes with (`kIdx`, ... , equal to the
generated ones), the sizes of the launch, and the facts of `Inst.ok` that the walk uses.
-/

set_option maxHeartbeats 800000

namespace Claims.ChunkDeltaH.P

open TVA

/-! ## Sizes of the launch -/

/-- An entry of `cu_seqlens` as an integer (the generated `cuDInt`). -/
abbrev entryInt (D : DType) (x : D.Val) : Int := Claims.ChunkDeltaH.cuDInt x

/-- `h.shape[1]`: `cdiv(T, 64)` (fixed length) or `len(chunk_indices)` (variable length). -/
def NTt (d : Inst) : Nat := if d.varlen then d.cb d.N else (d.T + BT - 1) / BT

/-- The grid's size, `cdiv(V, 32) · N · HV`. -/
def gridN (d : Inst) : Nat := (d.V + BV - 1) / BV * d.N * d.HV

/-- `cu_seqlens[i]` and the first chunk of sequence `n` (the instance's host functions). -/
abbrev cuAt (d : Inst) (i : Nat) : Nat := d.cuAt i
abbrev cbase (d : Inst) (n : Nat) : Nat := d.cb n

/-! ## Index maps, as the proof computes with them -/

def kIdx (d : Inst) (b t hk c : Nat) : Nat := ((b * d.T + t) * d.H + hk) * d.K + c
def wIdx (d : Inst) (b t hv c : Nat) : Nat := ((b * d.T + t) * d.HV + hv) * d.K + c
def uIdx (d : Inst) (b t hv j : Nat) : Nat := ((b * d.T + t) * d.HV + hv) * d.V + j
def gIdx (d : Inst) (b t hv : Nat) : Nat := (b * d.T + t) * d.HV + hv
/-- `h[c₀, hv, c, j]`, with `c₀` the flat chunk index; with `STATE_V_FIRST` the last two axes are `[V, K]`. -/
def hIdx (d : Inst) (c₀ hv c j : Nat) : Nat :=
  if d.vf then ((c₀ * d.HV + hv) * d.V + j) * d.K + c else ((c₀ * d.HV + hv) * d.K + c) * d.V + j
/-- `h0[n, hv, c, j]` and `ht[n, hv, c, j]`. -/
def sIdx (d : Inst) (n hv c j : Nat) : Nat :=
  if d.vf then ((n * d.HV + hv) * d.V + j) * d.K + c else ((n * d.HV + hv) * d.K + c) * d.V + j

theorem kIdx_eq (d : Inst) (b t hk c : Nat) : kIdx d b t hk c = Claims.ChunkDeltaH.kIdx d b t hk c := by
  unfold kIdx Claims.ChunkDeltaH.kIdx; ring
theorem wIdx_eq (d : Inst) (b t hv c : Nat) : wIdx d b t hv c = Claims.ChunkDeltaH.wIdx d b t hv c := by
  unfold wIdx Claims.ChunkDeltaH.wIdx; ring
theorem uIdx_eq (d : Inst) (b t hv j : Nat) : uIdx d b t hv j = Claims.ChunkDeltaH.uIdx d b t hv j := by
  unfold uIdx Claims.ChunkDeltaH.uIdx; ring
theorem vnIdx_eq (d : Inst) (b t hv j : Nat) : uIdx d b t hv j = Claims.ChunkDeltaH.vnIdx d b t hv j := by
  unfold uIdx Claims.ChunkDeltaH.vnIdx; ring
theorem gIdx_eq (d : Inst) (b t hv : Nat) : gIdx d b t hv = Claims.ChunkDeltaH.gIdx d b t hv := by
  unfold gIdx Claims.ChunkDeltaH.gIdx; ring
theorem hIdx_eq (d : Inst) (c₀ hv c j : Nat) : hIdx d c₀ hv c j = Claims.ChunkDeltaH.hIdx d c₀ hv c j := by
  unfold hIdx Claims.ChunkDeltaH.hIdx
  by_cases h : d.vf = true <;> simp [h] <;> ring
theorem hinIdx_eq (d : Inst) (n hv c j : Nat) : sIdx d n hv c j = Claims.ChunkDeltaH.hinIdx d n hv c j := by
  unfold sIdx Claims.ChunkDeltaH.hinIdx
  by_cases h : d.vf = true <;> simp [h] <;> ring
theorem htIdx_eq (d : Inst) (n hv c j : Nat) : sIdx d n hv c j = Claims.ChunkDeltaH.htIdx d n hv c j := by
  unfold sIdx Claims.ChunkDeltaH.htIdx
  by_cases h : d.vf = true <;> simp [h] <;> ring

/-- The tokens of a chunk, with the subtraction on `ℕ`. -/
theorem cl_eq' (d : Inst) (n t : Nat) : cl d n t = min BT (lenOf d n - BT * t) := by
  unfold cl BT; omega

/-! ## Facts of `Inst.ok` -/

theorem _root_.Claims.ChunkDeltaH.Inst.ok.H_dvd' {d : Inst} (hd : d.ok) : d.H ∣ d.HV :=
  Nat.dvd_of_mod_eq_zero hd.H_dvd

theorem _root_.Claims.ChunkDeltaH.Inst.ok.grid_lt {d : Inst} (hd : d.ok) : gridN d < 2 ^ 31 := hd.grid_x

theorem _root_.Claims.ChunkDeltaH.Inst.ok.cuD_int {d : Inst} (hd : d.ok) : d.cuD = .i32 ∨ d.cuD = .i64 :=
  hd.cuD_dtype

/-- A four-digit mixed-radix number: the last one is below `len` only if the product is at most `len`. -/
theorem len_of_last4 {len A B C D : Nat}
    (h : ∀ a b c e, a < A → b < B → c < C → e < D → ((a * B + b) * C + c) * D + e < len) :
    A * B * C * D ≤ len := by
  by_cases hA : A = 0
  · subst hA; simp
  by_cases hB : B = 0
  · subst hB; simp
  by_cases hC : C = 0
  · subst hC; simp
  by_cases hD : D = 0
  · subst hD; simp
  obtain ⟨a, rfl⟩ : ∃ a, A = a + 1 := ⟨A - 1, by omega⟩
  obtain ⟨b, rfl⟩ : ∃ b, B = b + 1 := ⟨B - 1, by omega⟩
  obtain ⟨c, rfl⟩ : ∃ c, C = c + 1 := ⟨C - 1, by omega⟩
  obtain ⟨e, rfl⟩ : ∃ e, D = e + 1 := ⟨D - 1, by omega⟩
  have := h a b c e (by omega) (by omega) (by omega) (by omega)
  have e1 : (a + 1) * (b + 1) * (c + 1) * (e + 1) = ((a * (b + 1) + b) * (c + 1) + c) * (e + 1) + e + 1 := by
    ring
  omega

theorem len_of_last3 {len A B C : Nat}
    (h : ∀ a b c, a < A → b < B → c < C → (a * B + b) * C + c < len) : A * B * C ≤ len := by
  have := len_of_last4 (len := len) (A := A) (B := B) (C := C) (D := 1)
    (fun a b c e ha hb hc he => by
      have : e = 0 := by omega
      subst this; simpa using h a b c ha hb hc)
  simpa using this

theorem _root_.Claims.ChunkDeltaH.Inst.ok.k_len {d : Inst} (hd : d.ok) : d.B * d.T * d.H * d.K ≤ d.k.len :=
  len_of_last4 fun a b c e ha hb hc he => by
    have h := hd.k_fits a b c e ha hb hc he
    rw [← kIdx_eq] at h; exact h

theorem _root_.Claims.ChunkDeltaH.Inst.ok.w_len {d : Inst} (hd : d.ok) : d.B * d.T * d.HV * d.K ≤ d.w.len :=
  len_of_last4 fun a b c e ha hb hc he => by
    have h := hd.w_fits a b c e ha hb hc he
    rw [← wIdx_eq] at h; exact h

theorem _root_.Claims.ChunkDeltaH.Inst.ok.u_len {d : Inst} (hd : d.ok) : d.B * d.T * d.HV * d.V ≤ d.u.len :=
  len_of_last4 fun a b c e ha hb hc he => by
    have h := hd.u_fits a b c e ha hb hc he
    rw [← uIdx_eq] at h; exact h

theorem _root_.Claims.ChunkDeltaH.Inst.ok.vn_len {d : Inst} (hd : d.ok) : d.B * d.T * d.HV * d.V ≤ d.vn.len :=
  len_of_last4 fun a b c e ha hb hc he => by
    have h := hd.vn_fits a b c e ha hb hc he
    rw [← vnIdx_eq] at h; exact h

theorem _root_.Claims.ChunkDeltaH.Inst.ok.g_len {d : Inst} (hd : d.ok) (hg : d.useG = true) :
    d.B * d.T * d.HV ≤ d.g.len :=
  len_of_last3 fun a b c ha hb hc => by
    have h := hd.g_fits hg a b c ha hb hc
    rw [← gIdx_eq] at h; exact h

theorem _root_.Claims.ChunkDeltaH.Inst.ok.h_len {d : Inst} (hd : d.ok) :
    d.B * NTt d * d.HV * d.K * d.V ≤ d.h.len := by
  have key : ∀ a b c e, a < d.B * NTt d → b < d.HV → c < d.K → e < d.V →
      hIdx d a b c e < d.h.len := fun a b c e ha hb hc he => by
    have h := hd.h_fits a b c e (by simpa [NTt, BT] using ha) hb hc he
    rw [← hIdx_eq] at h; exact h
  by_cases hv : d.vf = true
  · have := len_of_last4 (A := d.B * NTt d) (B := d.HV) (C := d.V) (D := d.K) (len := d.h.len)
      fun a b c e ha hb hc he => by
        have := key a b e c ha hb he hc
        simpa [hIdx, hv] using this
    calc d.B * NTt d * d.HV * d.K * d.V = d.B * NTt d * d.HV * d.V * d.K := by ring
      _ ≤ _ := this
  · exact len_of_last4 fun a b c e ha hb hc he => by
      have := key a b c e ha hb hc he
      simpa [hIdx, hv] using this

theorem sIdx_len {d : Inst} {len : Nat} (key : ∀ a b c e, a < d.N → b < d.HV → c < d.K → e < d.V →
    sIdx d a b c e < len) : d.N * d.HV * d.K * d.V ≤ len := by
  by_cases hv : d.vf = true
  · have := len_of_last4 (A := d.N) (B := d.HV) (C := d.V) (D := d.K) (len := len)
      fun a b c e ha hb hc he => by
        have := key a b e c ha hb he hc
        simpa [sIdx, hv] using this
    calc d.N * d.HV * d.K * d.V = d.N * d.HV * d.V * d.K := by ring
      _ ≤ _ := this
  · exact len_of_last4 fun a b c e ha hb hc he => by
      have := key a b c e ha hb hc he
      simpa [sIdx, hv] using this

theorem _root_.Claims.ChunkDeltaH.Inst.ok.ht_len {d : Inst} (hd : d.ok) (hst : d.storeHt = true) :
    d.N * d.HV * d.K * d.V ≤ d.ht.len :=
  sIdx_len fun a b c e ha hb hc he => by
    have h := hd.ht_fits hst a b c e ha hb hc he
    rw [← htIdx_eq] at h; exact h

theorem _root_.Claims.ChunkDeltaH.Inst.ok.h0_len {d : Inst} (hd : d.ok) (hU : d.useH0 = true) :
    d.N * d.HV * d.K * d.V ≤ d.hin.len :=
  sIdx_len fun a b c e ha hb hc he => by
    have h := hd.hin_fits hU a b c e ha hb hc he
    rw [← hinIdx_eq] at h; exact h

theorem _root_.Claims.ChunkDeltaH.Inst.ok.cu_len {d : Inst} (hd : d.ok) (hv : d.varlen = true) :
    d.N + 1 ≤ d.cu.len := by
  have := hd.cu_fits hv d.N (by omega)
  simpa [Claims.ChunkDeltaH.cuIdx] using this

theorem _root_.Claims.ChunkDeltaH.Inst.ok.co_len {d : Inst} (hd : d.ok) (hv : d.varlen = true) :
    d.N + 1 ≤ d.co.len := by
  have := hd.co_fits hv d.N (by omega)
  simpa [Claims.ChunkDeltaH.coIdx] using this

/-! ## Reading a memory -/

/-- Element `i` of a `bfloat16` / `float32` buffer, if present. -/
def rdB (m : Mem) (b : Buf .bf16) (i : Nat) : Option BF16 := m.read .bf16 (b.ptr (i : Int)).addr
def rdF (m : Mem) (b : Buf .f32) (i : Nat) : Option F32 := m.read .f32 (b.ptr (i : Int)).addr

/-- The value read (`default` where nothing is read: the inputs and outputs the claim covers are
present, which `Pre` and `MemOk` give). -/
def bV (m : Mem) (b : Buf .bf16) (i : Nat) : BF16 := (rdB m b i).getD default
def fV (m : Mem) (b : Buf .f32) (i : Nat) : F32 := (rdF m b i).getD default

theorem bV_of_rd {m : Mem} {b : Buf .bf16} {i : Nat} {x : BF16} (h : rdB m b i = some x) :
    bV m b i = x := by simp [bV, h]
theorem fV_of_rd {m : Mem} {b : Buf .f32} {i : Nat} {x : F32} (h : rdF m b i = some x) :
    fV m b i = x := by simp [fV, h]

/-- A read of an element depends only on the element's bytes. -/
theorem rdB_congr {m m' : Mem} {b : Buf .bf16} {i : Nat}
    (h : ∀ x ∈ Mem.span .bf16 (b.ptr (i : Int)).addr, m' x = m x) : rdB m' b i = rdB m b i :=
  Mem.read_congr h
theorem rdF_congr {m m' : Mem} {b : Buf .f32} {i : Nat}
    (h : ∀ x ∈ Mem.span .f32 (b.ptr (i : Int)).addr, m' x = m x) : rdF m' b i = rdF m b i :=
  Mem.read_congr h

/-- The value functions of a memory: the tensors' elements. -/
def kV (m : Mem) (d : Inst) : Nat → Nat → Nat → Nat → BF16 := fun b t hk c => bV m d.k (kIdx d b t hk c)
def wV (m : Mem) (d : Inst) : Nat → Nat → Nat → Nat → BF16 := fun b t hv c => bV m d.w (wIdx d b t hv c)
def uV (m : Mem) (d : Inst) : Nat → Nat → Nat → Nat → BF16 := fun b t hv j => bV m d.u (uIdx d b t hv j)
def gV (m : Mem) (d : Inst) : Nat → Nat → Nat → F32 := fun b t hv => fV m d.g (gIdx d b t hv)
def hV (m : Mem) (d : Inst) : Nat → Nat → Nat → Nat → BF16 := fun c₀ hv c j => bV m d.h (hIdx d c₀ hv c j)
def vnV (m : Mem) (d : Inst) : Nat → Nat → Nat → Nat → BF16 := fun b t hv j => bV m d.vn (uIdx d b t hv j)
def hinV (m : Mem) (d : Inst) : Nat → Nat → Nat → Nat → F32 := fun n hv c j => fV m d.hin (sIdx d n hv c j)
def htV (m : Mem) (d : Inst) : Nat → Nat → Nat → Nat → F32 := fun n hv c j => fV m d.ht (sIdx d n hv c j)

/-! ## The generated quantities at the readers -/

section Wrappers

open Claims.ChunkDeltaH (colNorm specNorm)

noncomputable abbrev kc (m : Mem) (d : Inst) (n hv t i c : Nat) : ℝ := Claims.ChunkDeltaH.kc d (kV m d) n hv t i c
noncomputable abbrev wc (m : Mem) (d : Inst) (n hv t i c : Nat) : ℝ := Claims.ChunkDeltaH.wc d (wV m d) n hv t i c
noncomputable abbrev uc (m : Mem) (d : Inst) (n hv t i j : Nat) : ℝ := Claims.ChunkDeltaH.uc d (uV m d) n hv t i j
noncomputable abbrev gq (m : Mem) (d : Inst) (n hv s : Nat) : ℝ := Claims.ChunkDeltaH.gq d (gV m d) n hv s
noncomputable abbrev glast (m : Mem) (d : Inst) (n hv t : Nat) : ℝ := Claims.ChunkDeltaH.glast d (gV m d) n hv t
noncomputable abbrev dgv (m : Mem) (d : Inst) (n hv t i : Nat) : ℝ := Claims.ChunkDeltaH.dgv d (gV m d) n hv t i
noncomputable abbrev gam (m : Mem) (d : Inst) (n hv t : Nat) : ℝ := Claims.ChunkDeltaH.gam d (gV m d) n hv t
noncomputable abbrev Gam (m : Mem) (d : Inst) (n hv t i : Nat) : ℝ := Claims.ChunkDeltaH.Gam d (gV m d) n hv t i
noncomputable abbrev Hs (fin : Mem) (d : Inst) (n hv j t c : Nat) : ℝ := Claims.ChunkDeltaH.Hs d (hV fin d) n hv j t c
noncomputable abbrev h0v (m : Mem) (d : Inst) (n hv j c : Nat) : ℝ := Claims.ChunkDeltaH.h0v d (hinV m d) n hv j c
noncomputable abbrev vrefS (m fin : Mem) (d : Inst) (n hv j t i : Nat) : ℝ :=
  Claims.ChunkDeltaH.vrefS d (wV m d) (uV m d) (hV fin d) n hv j t i
/-- One exact step of the recurrence from the states `Y` (only `Y t` is used). -/
noncomputable abbrev Step (m fin : Mem) (d : Inst) (n hv j t : Nat) (Y : Nat → Nat → F32) (c : Nat) : ℝ :=
  Claims.ChunkDeltaH.Step d (kV m d) (wV m d) (uV m d) (gV m d) (hV fin d) n hv j t Y c
noncomputable abbrev hn (fin : Mem) (d : Inst) (n hv j t : Nat) : ℝ := Claims.ChunkDeltaH.hn d (hV fin d) n hv j t
noncomputable abbrev hl (fin : Mem) (d : Inst) (n hv j t : Nat) : ℝ := Claims.ChunkDeltaH.hl d (hV fin d) n hv j t
noncomputable abbrev wl (m : Mem) (d : Inst) (n hv t i : Nat) : ℝ := Claims.ChunkDeltaH.wl d (wV m d) n hv t i
noncomputable abbrev vAbs (m fin : Mem) (d : Inst) (n hv j t i : Nat) : ℝ :=
  Claims.ChunkDeltaH.vAbs d (wV m d) (uV m d) (hV fin d) n hv j t i
noncomputable abbrev tolV (m fin : Mem) (d : Inst) (n hv j t i : Nat) : ℝ :=
  Claims.ChunkDeltaH.tolV d (wV m d) (uV m d) (hV fin d) n hv j t i
noncomputable abbrev kl (m : Mem) (d : Inst) (n hv t : Nat) : ℝ := Claims.ChunkDeltaH.kl d (kV m d) n hv t
noncomputable abbrev sKn (m : Mem) (d : Inst) (n hv t : Nat) : ℝ := Claims.ChunkDeltaH.sKn d (kV m d) n hv t
noncomputable abbrev errStep (m fin : Mem) (d : Inst) (n hv j t : Nat) : ℝ :=
  Claims.ChunkDeltaH.errStep d (kV m d) (wV m d) (uV m d) (gV m d) (hV fin d) n hv j t
noncomputable abbrev errE (m : Mem) (d : Inst) (n hv t : Nat) : ℝ := Claims.ChunkDeltaH.errE d (gV m d) n hv t
noncomputable abbrev eB (m : Mem) (d : Inst) (n hv t : Nat) : ℝ := Claims.ChunkDeltaH.eB d (gV m d) n hv t
noncomputable abbrev padB (m : Mem) (d : Inst) (n hv t : Nat) : ℝ := Claims.ChunkDeltaH.padB d (gV m d) n hv t
abbrev Vals (m : Mem) (d : Inst) : Prop :=
  Claims.ChunkDeltaH.Vals d (kV m d) (wV m d) (uV m d) (gV m d) (hinV m d)
abbrev StOk (fin : Mem) (d : Inst) (n hv j t : Nat) : Prop := Claims.ChunkDeltaH.StOk d (hV fin d) n hv j t

end Wrappers

/-- A step depends on the state `Y t` only. -/
theorem Step_congr_Y {init m : Mem} {d : Inst} {n hv j t c : Nat} {Y Y' : Nat → Nat → F32}
    (h : Y t c = Y' t c) : Step init m d n hv j t Y c = Step init m d n hv j t Y' c := by
  simp only [Step, Claims.ChunkDeltaH.Step, h]

/-! ## The generated norms are `colNorm` -/

theorem hn_eq (fin : Mem) (d : Inst) (n hv j t : Nat) :
    hn fin d n hv j t = colNorm d.K (Hs fin d n hv j t) := by
  simp only [Claims.ChunkDeltaH.hn, colNorm, zpow_ofNat]

/-- `‖liftMag h[t]‖` in terms of `lmB`. -/
theorem hl_eq (fin : Mem) (d : Inst) (n hv j t : Nat) :
    hl fin d n hv j t = colNorm d.K (fun c => lmB (hV fin d (d.cb n + t) hv c j)) := by
  simp only [Claims.ChunkDeltaH.hl, colNorm, lmB, zpow_ofNat]

theorem wl_eq (m : Mem) (d : Inst) (n hv t i : Nat) :
    wl m d n hv t i =
      colNorm d.K (fun c => lmB (wV m d (rowOf d n) (startOf d n + 64 * t + i) hv c)) := by
  simp only [Claims.ChunkDeltaH.wl, colNorm, lmB, zpow_ofNat]

theorem kl_eq (m : Mem) (d : Inst) (n hv t : Nat) :
    kl m d n hv t = Real.sqrt (∑ i ∈ Finset.range (cl d n t), ∑ c ∈ Finset.range d.K,
      lmB (kV m d (rowOf d n) (startOf d n + 64 * t + i) (kHead d hv) c) ^ 2) := by
  simp only [Claims.ChunkDeltaH.kl, lmB, zpow_ofNat]

theorem errStep_eq (init m : Mem) (d : Inst) (n hv j t : Nat) :
    errStep init m d n hv j t =
      2 ^ (-8 : ℤ) * sKn init d n hv t *
          colNorm (cl d n t) (fun i => Gam init d n hv t i * vAbs init m d n hv j t i) +
        2 ^ (-15 : ℤ) * (kl init d n hv t *
          colNorm (cl d n t) (fun i => Gam init d n hv t i * vAbs init m d n hv j t i) +
            gam init d n hv t * hn m d n hv j t) +
        2 ^ (-36 : ℤ) := by
  simp only [errStep, Claims.ChunkDeltaH.errStep, Claims.ChunkDeltaH.gnorm, colNorm, zpow_ofNat]

theorem StOk_fin {fin : Mem} {d : Inst} {n hv j t : Nat} (h : StOk fin d n hv j t) :
    ∀ c, c < d.K → (hV fin d (d.cb n + t) hv c j).isFinite = true := h.1

theorem StOk_norm {fin : Mem} {d : Inst} {n hv j t : Nat} (h : StOk fin d n hv j t) :
    colNorm d.K (Hs fin d n hv j t) ≤ 2 ^ 40 := by
  rw [← hn_eq]; exact_mod_cast h.2.2

theorem padB_zero (init : Mem) (d : Inst) (n hv : Nat) : padB init d n hv 0 = 0 := by
  simp [padB, Claims.ChunkDeltaH.padB]

theorem padB_succ (init : Mem) (d : Inst) (n hv t : Nat) :
    padB init d n hv (t + 1) =
      (1 + rD + 3 * u32) * (eB init d n hv t * (1 + u32) * padB init d n hv t + e32 + aD) + 4 * e32 := by
  simp only [padB, Claims.ChunkDeltaH.padB, rD, aD, u32, e32]
  simp

end Claims.ChunkDeltaH.P
