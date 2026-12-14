import TVA.Proof
import Claim

/-!
# The proof's own quantities

The exact quantities the proof's per-element and per-program invariants are stated in (in `ℚ`), and accessors for the generated conditions.
-/

namespace Claims.PersistentMatmul

open TVA

/-- The number of `tl.dot` steps of the inner loop (line 338): `cdiv(K, 64)`. -/
def stepsK (K : Nat) : Nat := (K + 63) / 64

/-- The per-step relative constant: `relDot16 64 = 66·2^-22`, the library's constant for one fp16
`tl.dot` of `K = 64` (`Device.DotF16`). -/
def rho : ℚ := Device.relDot16 64

/-- The per-step absolute constant: `absDot16 64 = 66·2^-126`. -/
def alpha : ℚ := Device.absDot16 64

/-- The growth factor `(1 + ρ)^T` of the steps' bound on covered instances (`K ≤ 2^13`,
`Inst.ok.K_le`): below `1 + 0.21%`. It bounds the step-by-step error by `tol` (README,
Tolerances). -/
theorem tol_rel_lt {K : Nat} (hK : K ≤ 2 ^ 13) :
    (1 + rho) ^ stepsK K - 1 < 21 / 10000 := by
  have hT : stepsK K ≤ 128 := by unfold stepsK; omega
  have h1 : (1 : ℚ) ≤ 1 + rho := by unfold rho Device.relDot16; norm_num
  have h2 := pow_le_pow_right₀ h1 hT
  have h3 : (1 + rho) ^ 128 < 1 + 21 / 10000 := by
    unfold rho Device.relDot16; norm_num
  linarith

/-- The exact dot product of row values `va` and column values `vb` over `k < K`. -/
def dotSum (va vb : Nat → F16) (K : Nat) : ℚ := ∑ k ∈ Finset.range K, (va k).toRat * (vb k).toRat

/-- Product `e` of the reduction: `va e · vb e` for `e < K`, and `0` from `K` on (the lanes the
masks of lines 343–344 disable, loaded as `+0`). -/
def prodV (va vb : Nat → F16) (K e : Nat) : ℚ := if e < K then (va e).toRat * (vb e).toRat else 0

/-- The lifted magnitude of product `e`: `liftMag (va e) · liftMag (vb e)` for `e < K`, `0` from `K`
on. `Device.liftMag .f16 q` is `|q|` for zero and normal values and `2^-14` (the smallest normal
magnitude) for a nonzero subnormal one: the magnitude by which the tensor core aligns an operand,
which `Device.DotF16` counts by. -/
def liftV (va vb : Nat → F16) (K e : Nat) : ℚ :=
  if e < K then Device.liftMag .f16 (va e).toRat * Device.liftMag .f16 (vb e).toRat else 0

/-- The exact partial sum before step `t` of a sequence of products `p`: `p e` for `e < 64·t`. -/
def partSum (p : Nat → ℚ) (t : Nat) : ℚ := ∑ e ∈ Finset.range (64 * t), p e

/-- The lifted magnitude of step `t`: `Σ q e` for `64·t ≤ e < 64·t + 64`. -/
def stepMag (q : Nat → ℚ) (t : Nat) : ℚ := ∑ k : Fin 64, q (64 * t + k)

/-- The magnitude the accumulator passes through: `Σ_{t < T} (|S t| + L t)` over the inner loop's
`T = stepsK K` steps, with `S t = partSum (prodV …) t` the exact partial sum before step `t` and
`L t = stepMag (liftV …) t` the step's lifted magnitude. It is the sum of all the products' lifted
magnitudes plus the partial sums' magnitudes at the steps' starts; it is at least `|dotSum|`. -/
def accMag (va vb : Nat → F16) (K : Nat) : ℚ :=
  ∑ t ∈ Finset.range (stepsK K), (|partSum (prodV va vb K) t| + stepMag (liftV va vb K) t)

/-- **The tolerance of `Post`** for row values `va`, column values `vb` and the reduction length
`K`: `2^-15·accMag + 2^-112`. It is explicit and computable from the inputs. -/
def tolQ (va vb : Nat → F16) (K : Nat) : ℚ := 2 ^ (-15 : ℤ) * accMag va vb K + 2 ^ (-112 : ℤ)

/-- What the launch leaves in element `(i, j)` of `c`: some `float16` value `c`; and when row `i` of
`a` and column `j` of `b` hold finite values `va k`, `vb k` (`k < K`) in the initial memory, `c` is
the `float16` rounding (to nearest even, up to NaN payload) of a finite `float32` value `v` within
`E = tolQ va vb K` of the exact sum `S = Σ va k · vb k`; and when there is room in `float16`
(`|S| + E ≤ 65504`), `c` is finite and within `E` plus one `float16` rounding
(`(|S| + E)·2^-11 + 2^-25`) of `S`. -/
def ElemFacts (d : Inst) (init fin : Mem) (i j : Nat) : Prop :=
  ∃ c : F16, fin.read .f16 (d.c.ptr ↑(i * d.stride_cm + j * d.stride_cn)).addr = some c ∧
    ∀ va vb : Nat → F16,
      (∀ k, k < d.K → init.read .f16 (d.a.ptr ↑(i * d.stride_am + k * d.stride_ak)).addr = some (va k) ∧
        (va k).isFinite = true) →
      (∀ k, k < d.K → init.read .f16 (d.b.ptr ↑(k * d.stride_bk + j * d.stride_bn)).addr = some (vb k) ∧
        (vb k).isFinite = true) →
      ∃ v : F32, v.isFinite = true ∧
        |v.toRat - dotSum va vb d.K| ≤ tolQ va vb d.K ∧
        FloatV.NaNEq (FloatV.cvt v) c ∧
        (|dotSum va vb d.K| + tolQ va vb d.K ≤ Format.binary16.maxVal →
          c.isFinite = true ∧
          |c.toRat - dotSum va vb d.K| ≤ tolQ va vb d.K +
            (|dotSum va vb d.K| + tolQ va vb d.K) * Format.binary16.u + Format.binary16.eta)


theorem Inst.ok.am {d : Inst} (hd : d.ok) : d.stride_am < 2 ^ 31 := hd.stride_am_int32
theorem Inst.ok.ak {d : Inst} (hd : d.ok) : d.stride_ak < 2 ^ 31 := hd.stride_ak_int32
theorem Inst.ok.bk {d : Inst} (hd : d.ok) : d.stride_bk < 2 ^ 31 := hd.stride_bk_int32
theorem Inst.ok.bn {d : Inst} (hd : d.ok) : d.stride_bn < 2 ^ 31 := hd.stride_bn_int32
theorem Inst.ok.cm {d : Inst} (hd : d.ok) : d.stride_cm < 2 ^ 31 := hd.stride_cm_int32
theorem Inst.ok.cn {d : Inst} (hd : d.ok) : d.stride_cn < 2 ^ 31 := hd.stride_cn_int32
theorem Inst.ok.N_dim' {d : Inst} (hd : d.ok) : 0 < d.N ∧ d.N % 128 = 0 ∧ d.N ≤ 2 ^ 17 :=
  ⟨hd.N_dim.1.1, hd.N_dim.1.2, hd.N_dim.2⟩
theorem Inst.ok.K_dim' {d : Inst} (hd : d.ok) : 0 < d.K ∧ d.K % 128 = 0 ∧ d.K ≤ 2 ^ 17 :=
  ⟨hd.K_dim.1.1, hd.K_dim.1.2, hd.K_dim.2⟩
theorem Inst.ok.a_len {d : Inst} (hd : d.ok) :
    ∀ i k, i < d.M → k < d.K → i * d.stride_am + k * d.stride_ak < d.a.len := hd.a_fits
theorem Inst.ok.b_len {d : Inst} (hd : d.ok) :
    ∀ k j, k < d.K → j < d.N → k * d.stride_bk + j * d.stride_bn < d.b.len := hd.b_fits
theorem Inst.ok.c_len {d : Inst} (hd : d.ok) :
    ∀ i j, i < d.M → j < d.N → i * d.stride_cm + j * d.stride_cn < d.c.len := hd.c_fits
theorem Inst.ok.c_a {d : Inst} (hd : d.ok) : Disjoint (d.c.elems (cElems d)) (d.a.elems (aElems d)) :=
  hd.c_a_disj
theorem Inst.ok.c_b {d : Inst} (hd : d.ok) : Disjoint (d.c.elems (cElems d)) (d.b.elems (bElems d)) :=
  hd.c_b_disj
/-- `a_fit` with `M > 0` (the claim states it in `ℤ`). -/
theorem Inst.ok.a_fit' {d : Inst} (hd : d.ok) (hM : 0 < d.M) :
    (d.M - 1) * d.stride_am + (d.K - 1) * d.stride_ak < 2 ^ 31 := by
  have h := hd.a_fit
  have h1 : ((d.M - 1 : ℕ) : ℤ) = (d.M : ℤ) - 1 := by omega
  have h2 : ((d.K - 1 : ℕ) : ℤ) = (d.K : ℤ) - 1 := by have := hd.K_dim.1.1; omega
  rw [← h1, ← h2] at h
  exact_mod_cast h
theorem Inst.ok.b_fit' {d : Inst} (hd : d.ok) :
    (d.K - 1) * d.stride_bk + (d.N - 1) * d.stride_bn < 2 ^ 31 := by
  have h := hd.b_fit
  have h1 : ((d.N - 1 : ℕ) : ℤ) = (d.N : ℤ) - 1 := by have := hd.N_dim.1.1; omega
  have h2 : ((d.K - 1 : ℕ) : ℤ) = (d.K : ℤ) - 1 := by have := hd.K_dim.1.1; omega
  rw [← h1, ← h2] at h
  exact_mod_cast h
theorem Inst.ok.cm_fit' {d : Inst} (hd : d.ok) : (d.M - 1) * d.stride_cm < 2 ^ 31 := by
  have h := hd.cm_fit
  rcases Nat.eq_zero_or_pos d.M with h0 | h0
  · simp [h0]
  · have h1 : ((d.M - 1 : ℕ) : ℤ) = (d.M : ℤ) - 1 := by omega
    rw [← h1] at h
    exact_mod_cast h
theorem Inst.ok.cn_fit' {d : Inst} (hd : d.ok) : (d.N - 1) * d.stride_cn < 2 ^ 31 := by
  have h := hd.cn_fit
  have h1 : ((d.N - 1 : ℕ) : ℤ) = (d.N : ℤ) - 1 := by have := hd.N_dim.1.1; omega
  rw [← h1] at h
  exact_mod_cast h

end Claims.PersistentMatmul
