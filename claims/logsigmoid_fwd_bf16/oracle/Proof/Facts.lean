import Claim
import TVA.Proof

/-!
# `logsigmoid_fwd_bf16`: facts the proof reads off the generated claim

The element count `Tn d = N·D`, the index of the flattened element `k` of `x` (`xk`), the
`Inst.ok` fields in the shapes the proof uses them, the exact log-sigmoid `lsRef` and the
tolerance `yTol` as functions of the input `v` and the temperature `t`, and the runtime integer
arguments as Triton passes them (`intArg`).
-/

namespace Claims.LogsigmoidFwd

open TVA

/-- The number of elements `T = N·D` of the flattened tensor. -/
def Tn (d : Inst) : Nat := d.N * d.D

/-- The element of `x`'s storage of the flattened element `k`: row `k / D`, column `k % D`. -/
def xk (d : Inst) (k : Nat) : Nat := k / d.D * d.sxn + k % d.D

/-- Flattened element `i·D + j` (`j < D`) is element `[i, j]`. -/
theorem xk_eq {d : Inst} {i j : Nat} (hj : j < d.D) : xk d (i * d.D + j) = xIdx d i j := by
  have h1 : (i * d.D + j) / d.D = i := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega : 0 < d.D), Nat.div_eq_of_lt hj, Nat.zero_add]
  have h2 : (i * d.D + j) % d.D = j := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hj]
  simp only [xk, xIdx, h1, h2]

/-- The exact log-sigmoid, `-log(1 + e^-v)`. -/
noncomputable def lsRef (v : ℝ) : ℝ := -Real.log (1 + Real.exp (-v))

/-- The tolerance of `y` at input `v` and temperature `t`. -/
noncomputable def yTol (v t : ℝ) : ℝ :=
  (2 ^ (-8 : ℤ) + 2 ^ (-19 : ℤ)) * |lsRef v / t| + 2 ^ (-23 : ℤ) / |t| + 2 ^ (-133 : ℤ)

/-- The generated `ls` is `lsRef`. -/
theorem ls_eq (d : Inst) (v : ℝ) : ls d v = lsRef v := rfl

/-! ## The fields of `Inst.ok` -/

theorem Inst.ok.block_pow2 {d : Inst} (hd : d.ok) : ∃ e, d.B = 2 ^ e :=
  (Shape.tritonOk_single.mp (hd.blocks [d.B] (by simp [blockShapes]))).1

theorem Inst.ok.block_le {d : Inst} (hd : d.ok) : d.B ≤ 2 ^ 20 :=
  (Shape.tritonOk_single.mp (hd.blocks [d.B] (by simp [blockShapes]))).2

theorem Inst.ok.grid_lt {d : Inst} (hd : d.ok) : (Tn d + d.B - 1) / d.B < 2 ^ 31 := hd.grid_x

theorem Inst.ok.t_fin {d : Inst} (hd : d.ok) : d.temperature.isFinite = true := hd.t_lo.1

theorem Inst.ok.t_lo' {d : Inst} (hd : d.ok) : (2 : ℝ) ^ (-126 : ℤ) ≤ |d.temperature.toReal| := hd.t_lo.2

theorem Inst.ok.t_hi' {d : Inst} (hd : d.ok) : |d.temperature.toReal| ≤ 2 ^ 127 := by
  have h := hd.t_hi.2
  have e : ((2 ^ 127 : ℕ) : ℝ) = 2 ^ 127 := by norm_num
  rwa [e] at h

/-- The row stride, a natural number below `2^63`. -/
theorem Inst.ok.sx_lt {d : Inst} (hd : d.ok) : d.sxn < 2 ^ 63 := by
  have h := hd.sx_pyint.2
  rw [hd.sx_def] at h
  exact_mod_cast h

/-- Every element `k < T` of the flattened tensor is in `x`'s storage. -/
theorem xk_lt {d : Inst} (hd : d.ok) {k : Nat} (hk : k < Tn d) : xk d k < d.x.len := by
  have hD : 0 < d.D := by
    rcases Nat.eq_zero_or_pos d.D with h | h
    · simp [Tn, h] at hk
    · exact h
  have hr : k / d.D < d.N := (Nat.div_lt_iff_lt_mul hD).mpr (by simpa [Tn] using hk)
  exact hd.x_fits (k / d.D) (k % d.D) hr (Nat.mod_lt k hD)

/-- Every element `k < T` of the flattened tensor is in `y`'s storage. -/
theorem yk_lt {d : Inst} (hd : d.ok) {k : Nat} (hk : k < Tn d) : k < d.y.len := by
  have hD : 0 < d.D := by
    rcases Nat.eq_zero_or_pos d.D with h | h
    · simp [Tn, h] at hk
    · exact h
  have hr : k / d.D < d.N := (Nat.div_lt_iff_lt_mul hD).mpr (by simpa [Tn] using hk)
  have := hd.y_fits (k / d.D) (k % d.D) hr (Nat.mod_lt k hD)
  have h1 : k / d.D * d.D + k % d.D = k := by rw [mul_comm]; exact Nat.div_add_mod k d.D
  simpa only [yIdx, h1] using this

/-- What `Pre` gives on the flattened element `k < T`: a finite input with room below `2^126` for the
quotient by the temperature. -/
theorem pre_k {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) :
    ∀ k, k < Tn d → ∃ v : BF16, init.read .bf16 (d.x.ptr (xk d k)).addr = some v ∧
      v.isFinite = true ∧ |v.toReal| + 1 ≤ 2 ^ 125 * |d.temperature.toReal| := by
  obtain ⟨-, -, x, hx, hA⟩ := hpre
  intro k hk
  have hD : 0 < d.D := by
    rcases Nat.eq_zero_or_pos d.D with h | h
    · simp [Tn, h] at hk
    · exact h
  have hr : k / d.D < d.N := (Nat.div_lt_iff_lt_mul hD).mpr (by simpa [Tn] using hk)
  have h := hA.x_range (k / d.D) hr (k % d.D) (Nat.mod_lt k hD)
  have e : ((2 ^ 125 : ℕ) : ℝ) = 2 ^ 125 := by norm_num
  rw [e] at h
  exact ⟨x (k / d.D) (k % d.D), hx (k / d.D) (k % d.D) hr (Nat.mod_lt k hD), h.1, h.2.2.2⟩

/-! ## The runtime integer arguments -/

/-- A runtime integer argument of value `n` as Triton passes it: an `int32` below `2^31`, an
`int64` from `2^31`. -/
def intArg (n : Nat) : Sum I32 I64 :=
  if n < 2 ^ 31 then Sum.inl (IntV.ofNat n) else Sum.inr (IntV.ofNat n)

/-- The model, with each runtime integer argument as `intArg` of its natural value. -/
theorem model_eq {d : Inst} (hd : d.ok) :
    model d = Translated.Claims.LogsigmoidFwd.logsigmoid_fwd_kernel (d.x.ptr 0) (d.y.ptr 0)
      (intArg d.sxn) (intArg d.D) (FloatV.hostF32 d.temperature) (intArg (Tn d)) d.D d.B := by
  have hs := hd.sx_def
  have hr := hd.dr_def
  have ht := hd.t_def
  have key : ∀ (z : ℤ) (n : Nat), z = (n : ℤ) →
      (if -(2 ^ 31 : ℤ) ≤ z ∧ z < 2 ^ 31 then (Sum.inl (IntV.ofInt z) : Sum I32 I64)
        else Sum.inr (IntV.ofInt z)) = intArg n := by
    intro z n hz
    subst hz
    unfold intArg
    by_cases h : n < 2 ^ 31
    · rw [ite_eq_left ⟨by omega, by omega⟩, ite_eq_left h, IntV.ofInt_natCast]
    · rw [ite_eq_right (fun h' => h (by omega)), ite_eq_right h, IntV.ofInt_natCast]
  unfold model
  rw [key _ _ hs, key _ _ hr, key _ _ ht]
  rfl

end Claims.LogsigmoidFwd
