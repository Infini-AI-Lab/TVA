import TVA.Proof
import Claim

/-!
# The proof's own quantities

The exact quantities the proof's per-element and per-program invariants are stated in (in `ℚ`), and accessors for the generated conditions.
-/

namespace Claims.Matmul

open TVA

/-- The number of `tl.dot` steps of the loop (line 294): `cdiv(K, 64)`. -/
def stepsK (K : Nat) : Nat := (K + 63) / 64

/-- The exact dot product of row values `va` and column values `vb` over `k < K`. -/
def dotSum (va vb : Nat → F16) (K : Nat) : ℚ := ∑ k ∈ Finset.range K, (va k).toRat * (vb k).toRat

/-- Product `e` of the reduction: `va e · vb e` for `e < K`, and `0` from `K` on (the lanes the
masks of lines 297–298 disable, loaded as `+0`). -/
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

/-- **The magnitude the tolerance scales with**, for row values `va`, column values `vb` and the
reduction length `K`: `Σ_{t < T} (|S t| + L t)` over the loop's `T = stepsK K` steps, with
`S t = partSum (prodV va vb K) t` the exact partial sum before step `t` (the products `e < 64·t`) and
`L t = stepMag (liftV va vb K) t` the lifted magnitude of step `t`'s `64` products. It is what each
step's `tl.dot` scales its error by (`Device.DotF16`: the accumulator's magnitude, close to
`|S t|`, plus the step's products), summed over the steps; it is at least `|Σ va k · vb k|`. -/
def pathMag (va vb : Nat → F16) (K : Nat) : ℚ :=
  ∑ t ∈ Finset.range (stepsK K), (|partSum (prodV va vb K) t| + stepMag (liftV va vb K) t)

/-- **The tolerance of `Post`** for row values `va`, column values `vb` and the reduction length
`K`: `2^-15 · pathMag va vb K + 2^-100`. It is explicit and computable from the inputs. -/
def tolQ (va vb : Nat → F16) (K : Nat) : ℚ := 2 ^ (-15 : ℤ) * pathMag va vb K + 2 ^ (-100 : ℤ)

/-- What the launch leaves in element `(i, j)` of `c`: some `float16` value `c`; and when row `i` of
`a` and column `j` of `b` hold finite values `va k`, `vb k` (`k < K`) in the initial memory, `c` is
the `float16` rounding (to nearest even, up to NaN payload) of a finite `float32` value `v` within
`E = tolQ va vb K` of the exact sum `S = Σ va k · vb k`; and when there is room in `float16`
(`|S| + E ≤ 65504`), `c` is finite and within `2^-11·|S| + 2^-15·M + 2^-24` of `S`
(`M = pathMag va vb K`: the accumulation's tolerance and one `float16` rounding). -/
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
          |c.toRat - dotSum va vb d.K| ≤
            2 ^ (-11 : ℤ) * |dotSum va vb d.K| + 2 ^ (-15 : ℤ) * pathMag va vb d.K + 2 ^ (-24 : ℤ))


/-! ## The generated conditions, under the names the proof uses -/

theorem Inst.ok.am {d : Inst} (hd : d.ok) : 0 < d.stride_am ∧ d.stride_am < 2 ^ 31 :=
  ⟨hd.strides_pos.1.1.1.1.1, hd.stride_am_int32⟩
theorem Inst.ok.ak {d : Inst} (hd : d.ok) : 0 < d.stride_ak ∧ d.stride_ak < 2 ^ 31 :=
  ⟨hd.strides_pos.1.1.1.1.2, hd.stride_ak_int32⟩
theorem Inst.ok.bk {d : Inst} (hd : d.ok) : 0 < d.stride_bk ∧ d.stride_bk < 2 ^ 31 :=
  ⟨hd.strides_pos.1.1.1.2, hd.stride_bk_int32⟩
theorem Inst.ok.bn {d : Inst} (hd : d.ok) : 0 < d.stride_bn ∧ d.stride_bn < 2 ^ 31 :=
  ⟨hd.strides_pos.1.1.2, hd.stride_bn_int32⟩
theorem Inst.ok.cm {d : Inst} (hd : d.ok) : 0 < d.stride_cm ∧ d.stride_cm < 2 ^ 31 :=
  ⟨hd.strides_pos.1.2, hd.stride_cm_int32⟩
theorem Inst.ok.cn {d : Inst} (hd : d.ok) : 0 < d.stride_cn ∧ d.stride_cn < 2 ^ 31 :=
  ⟨hd.strides_pos.2, hd.stride_cn_int32⟩
theorem Inst.ok.grid_lt {d : Inst} (hd : d.ok) :
    (d.M + 127) / 128 * ((d.N + 255) / 256) < 2 ^ 31 := hd.grid_x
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

theorem Inst.ok.N_dim' {d : Inst} (hd : d.ok) : 0 < d.N ∧ d.N % 128 = 0 ∧ d.N ≤ 2 ^ 17 :=
  ⟨hd.N_dim.1.1, hd.N_dim.1.2, hd.N_dim.2⟩
theorem Inst.ok.K_dim' {d : Inst} (hd : d.ok) : 0 < d.K ∧ d.K % 128 = 0 ∧ d.K ≤ 2 ^ 17 :=
  ⟨hd.K_dim.1.1, hd.K_dim.1.2, hd.K_dim.2⟩
/-- `a_fit` on the rows below `M` (the claim states it in `ℤ`). -/
theorem Inst.ok.a_fit' {d : Inst} (hd : d.ok) (hM : 0 < d.M) :
    (d.M - 1) * d.stride_am + 64 * d.stride_ak < 2 ^ 31 := by
  have h := hd.a_fit
  have h1 : ((d.M - 1 : ℕ) : ℤ) = (d.M : ℤ) - 1 := by omega
  rw [← h1] at h
  exact_mod_cast h
theorem Inst.ok.b_fit' {d : Inst} (hd : d.ok) :
    64 * d.stride_bk + (d.N - 1) * d.stride_bn < 2 ^ 31 := by
  have h := hd.b_fit
  have h1 : ((d.N - 1 : ℕ) : ℤ) = (d.N : ℤ) - 1 := by have := hd.N_dim.1.1; omega
  rw [← h1] at h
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

end Claims.Matmul
