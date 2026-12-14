import TVA.Proof
import Claim

/-!
# The proof's rational bookkeeping

The tensor core's error recurrence over the loop's chunks, in exact rationals: the proof's own
working definitions (`errAt` over the products `prodV`, one chunk at a time), with the arithmetic
lemmas the loop's invariants use. The claim's tolerance `tolQ` is the same recurrence over the real
numbers, `Proof/Bridge.lean` identifies the two.
-/

namespace Claims.MatmulE5m2

open TVA
open scoped BigOperators

/-- The number of `tl.dot` steps of the loop (line 294): `cdiv(K, 64)`. Each step's `tl.dot` of
`K = 64` adds two chunks of `32` products (`Device.DotE5m2ChunkLoss`), so the loop adds
`2·stepsQ K` chunks: chunk `j` holds the products `32·j ≤ e < 32·j + 32`. -/
def stepsQ (K : Nat) : Nat := (K + 63) / 64

/-- Product `e` of the reduction of row values `va` by column values `vb`: `va e · vb e` for
`e < K`, and `0` from `K` on (the lanes the masks disable). -/
def prodV (va vb : Nat → F8E5) (K e : Nat) : ℚ := if e < K then (va e).toRat * (vb e).toRat else 0

/-- The lifted magnitude of product `e`: `liftMag (va e) · liftMag (vb e)` for `e < K`, and `0`
from `K` on. `Device.liftMag` is `|x|` for a normal `float8e5` value or a zero, and `2^-14` (the
smallest normal magnitude) for a subnormal one: the magnitude by which the tensor core aligns the
product (`Device.DotE5m2ChunkLoss`). It is `|prodV va vb K e|` when neither operand is subnormal. -/
def liftV (va vb : Nat → F8E5) (K e : Nat) : ℚ :=
  if e < K then Device.liftMag .f8e5 (va e).toRat * Device.liftMag .f8e5 (vb e).toRat else 0

/-- The exact partial sum after `j` chunks of a sequence of products `p`: `p e` for `e < 32·j`. -/
def partSum (p : Nat → ℚ) (j : Nat) : ℚ := ∑ e ∈ Finset.range (32 * j), p e

/-- The largest value of `q` on chunk `j`: `q e` for `32·j ≤ e < 32·j + 32`. -/
def cMaxQ (q : Nat → ℚ) (j : Nat) : ℚ :=
  Finset.univ.sup' Finset.univ_nonempty fun k : Fin 32 => q (32 * j + k)

/-- The exact magnitude of chunk `j`: `Σ |p e|` for `32·j ≤ e < 32·j + 32`, the products' own
magnitudes (not lifted). -/
def cAbsQ (p : Nat → ℚ) (j : Nat) : ℚ := ∑ k : Fin 32, |p (32 * j + k)|

/-- **The error bound after `j` chunks**, from the exact partial sums: `E 0 = 0` and
`E (j + 1) = (1 + σ)·E j + min(ρ·(X j + E j), κ·A j + ρ'·(X j + E j)) + σ·|S (j + 1)| + α`, with
`S j = partSum p j` the exact partial sum before chunk `j`, `X j = max(|S j|, m j)`,
`m j = cMaxQ q j` the largest lifted product of chunk `j`, `A j = cAbsQ p j` the chunk's
exact `Σ|p e|`, and the device fact's constants for one chunk (`Device.DotE5m2ChunkLoss`):
`ρ = rhoChunk8 = 2^-7`, `σ = sigmaChunk8 = 2^-12`, `α = alphaChunk8 = 2^-126`,
`κ = kappaChunk8 = 2`, `ρ' = rhoLossChunk8 = 2^-12`. It is what the fact gives chunk by chunk
(`Dot8Chunk.errM` on the loop's chunks): chunk `j` adds its exact sum `c` to an accumulator `s`
within `E j` of `S j`, up to `min(ρ·M, κ·A j + ρ'·M) + σ·|s + c| + α` for every `M` at least `|s|`
and the chunk's lifted products; here `M = max(|S j| + E j, m j) ≤ X j + E j`, and
`|s + c| ≤ |S (j + 1)| + E j`. Its first arm alone is the bound of
`Device.DotE5m2Chunk` (`errAt_succ_le_acc`). -/
def errAt (p q : Nat → ℚ) : Nat → ℚ
  | 0 => 0
  | j + 1 => (1 + Device.sigmaChunk8) * errAt p q j +
      min (Device.rhoChunk8 * (max |partSum p j| (cMaxQ q j) + errAt p q j))
        (Device.kappaChunk8 * cAbsQ p j +
          Device.rhoLossChunk8 * (max |partSum p j| (cMaxQ q j) + errAt p q j)) +
      Device.sigmaChunk8 * |partSum p (j + 1)| + Device.alphaChunk8

/-- **The tolerance of `Post`** for row values `va`, column values `vb` and the reduction length
`K`: the error bound after the loop's `2·stepsQ K` chunks,
`errAt (prodV va vb K) (liftV va vb K) (2 * stepsQ K)`. It is explicit and computable from the
inputs, and depends on the order of the products (through the partial sums at each chunk of `32`),
on each chunk's largest lifted product and on each chunk's exact magnitude. It is never above
`tolA K (dotLift va vb K)`. -/
def tolQ (va vb : Nat → F8E5) (K : Nat) : ℚ := errAt (prodV va vb K) (liftV va vb K) (2 * stepsQ K)

/-- The bound in terms of one magnitude `L` (the sum of the lifted products, `dotLift`, will do):
`DotLoop.bound (ρ + σ) α n L = ((1 + ρ + σ)^n − 1)·L + n·(1 + ρ + σ)^n·α`, `n = 2·stepsQ K`, the
first arm of `errAt` composed alone. `tolQ` is never above it. Its relative part
`(1 + 2^-7 + 2^-12)^n − 1` is about `0.137` at `K = 512` and `0.671` at `K = 2048`, below `0.7` on
covered instances (`tolA_rel_lt`, `tolA_le`). Where the partial sums stay large next to the
chunks' magnitudes the second arm makes `tolQ` far smaller (README, Specification). -/
def tolA (K : Nat) (L : ℚ) : ℚ :=
  DotLoop.bound (Device.rhoChunk8 + Device.sigmaChunk8) Device.alphaChunk8 (2 * stepsQ K) L

theorem rho_eq : Device.rhoChunk8 = 1 / 128 := by unfold Device.rhoChunk8; norm_num

theorem sigma_eq : Device.sigmaChunk8 = 1 / 4096 := by unfold Device.sigmaChunk8; norm_num

theorem alpha_eq : Device.alphaChunk8 = 1 / 2 ^ 126 := by unfold Device.alphaChunk8; norm_num

theorem kappa_eq : Device.kappaChunk8 = 2 := rfl

theorem rhoL_eq : Device.rhoLossChunk8 = 1 / 4096 := by unfold Device.rhoLossChunk8; norm_num

/-- `1 + ρ + σ = 1 + 2^-7 + 2^-12 = 4129/4096`. -/
theorem q_eq : (1 : ℚ) + (Device.rhoChunk8 + Device.sigmaChunk8) = 4129 / 4096 := by
  rw [rho_eq, sigma_eq]; norm_num

theorem errAt_succ (p q : Nat → ℚ) (j : Nat) :
    errAt p q (j + 1) = (1 + Device.sigmaChunk8) * errAt p q j +
      min (Device.rhoChunk8 * (max |partSum p j| (cMaxQ q j) + errAt p q j))
        (Device.kappaChunk8 * cAbsQ p j +
          Device.rhoLossChunk8 * (max |partSum p j| (cMaxQ q j) + errAt p q j)) +
      Device.sigmaChunk8 * |partSum p (j + 1)| + Device.alphaChunk8 := rfl

theorem cAbsQ_nonneg (p : Nat → ℚ) (j : Nat) : 0 ≤ cAbsQ p j :=
  Finset.sum_nonneg fun _ _ => abs_nonneg _

theorem errAt_nonneg (p q : Nat → ℚ) : ∀ j, 0 ≤ errAt p q j
  | 0 => le_rfl
  | j + 1 => by
    have h := errAt_nonneg p q j
    have hm : 0 ≤ max |partSum p j| (cMaxQ q j) := (abs_nonneg _).trans (le_max_left _ _)
    have hS := abs_nonneg (partSum p (j + 1))
    have hA := cAbsQ_nonneg p j
    rw [errAt_succ, rho_eq, sigma_eq, alpha_eq, kappa_eq, rhoL_eq]
    have h1 : 0 ≤ min (1 / 128 * (max |partSum p j| (cMaxQ q j) + errAt p q j))
        (2 * cAbsQ p j + 1 / 4096 * (max |partSum p j| (cMaxQ q j) + errAt p q j)) :=
      le_min (by linarith) (by linarith)
    have : (0 : ℚ) < 1 / 2 ^ 126 := by norm_num
    linarith

/-- **The first arm alone**: one chunk adds at most `(1 + ρ + σ)·E j + ρ·X j + σ·|S (j + 1)| + α`,
the bound of `Device.DotE5m2Chunk`. -/
theorem errAt_succ_le_acc (p q : Nat → ℚ) (j : Nat) :
    errAt p q (j + 1) ≤ (1 + Device.rhoChunk8 + Device.sigmaChunk8) * errAt p q j +
      Device.rhoChunk8 * max |partSum p j| (cMaxQ q j) +
      Device.sigmaChunk8 * |partSum p (j + 1)| + Device.alphaChunk8 := by
  rw [errAt_succ]
  have := min_le_left (Device.rhoChunk8 * (max |partSum p j| (cMaxQ q j) + errAt p q j))
    (Device.kappaChunk8 * cAbsQ p j +
      Device.rhoLossChunk8 * (max |partSum p j| (cMaxQ q j) + errAt p q j))
  linarith

/-- **The second arm alone**: one chunk adds at most
`(1 + ρ' + σ)·E j + κ·A j + ρ'·X j + σ·|S (j + 1)| + α`. -/
theorem errAt_succ_le_loss (p q : Nat → ℚ) (j : Nat) :
    errAt p q (j + 1) ≤ (1 + Device.rhoLossChunk8 + Device.sigmaChunk8) * errAt p q j +
      Device.kappaChunk8 * cAbsQ p j + Device.rhoLossChunk8 * max |partSum p j| (cMaxQ q j) +
      Device.sigmaChunk8 * |partSum p (j + 1)| + Device.alphaChunk8 := by
  rw [errAt_succ]
  have := min_le_right (Device.rhoChunk8 * (max |partSum p j| (cMaxQ q j) + errAt p q j))
    (Device.kappaChunk8 * cAbsQ p j +
      Device.rhoLossChunk8 * (max |partSum p j| (cMaxQ q j) + errAt p q j))
  linarith

theorem partSum_succ (p : Nat → ℚ) (j : Nat) :
    partSum p (j + 1) = partSum p j + ∑ k : Fin 32, p (32 * j + k) := by
  unfold partSum
  rw [show 32 * (j + 1) = 32 * j + 32 by ring, Finset.sum_range_add,
    Fin.sum_univ_eq_sum_range (fun k => p (32 * j + k)) 32]

theorem le_cMaxQ (q : Nat → ℚ) (j : Nat) (k : Fin 32) : q (32 * j + k) ≤ cMaxQ q j :=
  Finset.le_sup' (fun k : Fin 32 => q (32 * j + k)) (Finset.mem_univ k)

theorem cMaxQ_le {q : Nat → ℚ} {j : Nat} {M : ℚ} (h : ∀ k : Fin 32, q (32 * j + k) ≤ M) :
    cMaxQ q j ≤ M :=
  Finset.sup'_le _ _ fun k _ => h k

/-- The error bound is never above the bound in terms of a magnitude `L` that bounds every
partial sum and every chunk's largest lifted product up to chunk `n` (the first arm alone). -/
theorem errAt_le_bound (p q : Nat → ℚ) {L : ℚ} {n : Nat} (hS : ∀ j ≤ n, |partSum p j| ≤ L)
    (hq : ∀ j < n, cMaxQ q j ≤ L) : ∀ j ≤ n,
    errAt p q j ≤ DotLoop.bound (Device.rhoChunk8 + Device.sigmaChunk8) Device.alphaChunk8 j L
  | 0, _ => by simp [errAt, DotLoop.bound]
  | j + 1, hj => by
    have ih := errAt_le_bound p q hS hq j (by omega)
    have hL : 0 ≤ L := (abs_nonneg _).trans (hS 0 (Nat.zero_le _))
    have hm : max |partSum p j| (cMaxQ q j) ≤ L := max_le (hS j (by omega)) (hq j (by omega))
    have hS1 := hS (j + 1) hj
    have hacc := errAt_succ_le_acc p q j
    rw [rho_eq, sigma_eq, alpha_eq] at hacc
    refine hacc.trans ?_
    unfold DotLoop.bound at ih ⊢
    rw [q_eq, alpha_eq] at ih ⊢
    rw [pow_succ (4129 / 4096 : ℚ) j]
    push_cast
    have hP1 : (1 : ℚ) ≤ (4129 / 4096) ^ j := one_le_pow₀ (by norm_num)
    have h1 := mul_le_mul_of_nonneg_left ih (show (0 : ℚ) ≤ 4129 / 4096 by norm_num)
    have h2 : (1 / 2 ^ 126 : ℚ) ≤ (4129 / 4096) ^ j * (4129 / 4096) * (1 / 2 ^ 126) := by
      have : (1 : ℚ) ≤ (4129 / 4096) ^ j * (4129 / 4096) := by linarith
      linarith
    linarith

/-- The relative part of `tolA` on covered instances (`K ≤ 2048`, `Inst.ok.K_le`): below `0.7`. -/
theorem tolA_rel_lt {K : Nat} (hK : K ≤ 2 ^ 11) :
    (1 + (Device.rhoChunk8 + Device.sigmaChunk8)) ^ (2 * stepsQ K) - 1 < 7 / 10 := by
  have hT : 2 * stepsQ K ≤ 64 := by unfold stepsQ; omega
  rw [q_eq]
  have h2 := pow_le_pow_right₀ (show (1 : ℚ) ≤ 4129 / 4096 by norm_num) hT
  have h3 : (4129 / 4096 : ℚ) ^ 64 < 1 + 7 / 10 := by norm_num
  linarith

/-- On covered instances `tolA K L` is at most `0.7·L + 10^-35`. -/
theorem tolA_le {K : Nat} (hK : K ≤ 2 ^ 11) {L : ℚ} (hL : 0 ≤ L) :
    tolA K L ≤ 7 / 10 * L + 1 / 10 ^ 35 := by
  have hr := tolA_rel_lt hK
  have hT : 2 * stepsQ K ≤ 64 := by unfold stepsQ; omega
  unfold tolA DotLoop.bound
  rw [q_eq] at hr ⊢
  rw [alpha_eq]
  have h2 := pow_le_pow_right₀ (show (1 : ℚ) ≤ 4129 / 4096 by norm_num) hT
  have h3 : (4129 / 4096 : ℚ) ^ 64 < 2 := by norm_num
  have hT' : ((2 * stepsQ K : Nat) : ℚ) ≤ 64 := by exact_mod_cast hT
  have hP : 0 ≤ (4129 / 4096 : ℚ) ^ (2 * stepsQ K) := by positivity
  have e1 : ((4129 / 4096 : ℚ) ^ (2 * stepsQ K) - 1) * L ≤ 7 / 10 * L :=
    mul_le_mul_of_nonneg_right hr.le hL
  have e2 : ((2 * stepsQ K : Nat) : ℚ) * (4129 / 4096) ^ (2 * stepsQ K) ≤ 64 * 2 :=
    mul_le_mul hT' (by linarith) hP (by norm_num)
  have e3 : ((2 * stepsQ K : Nat) : ℚ) * (4129 / 4096) ^ (2 * stepsQ K) * (1 / 2 ^ 126) ≤
      64 * 2 * (1 / 2 ^ 126) := mul_le_mul_of_nonneg_right e2 (by norm_num)
  have e4 : (64 * 2 * (1 / 2 ^ 126) : ℚ) ≤ 1 / 10 ^ 35 := by norm_num
  linarith

/-- The exact dot product of row values `va` and column values `vb` over `k < K`. -/
def dotSum (va vb : Nat → F8E5) (K : Nat) : ℚ := ∑ k ∈ Finset.range K, (va k).toRat * (vb k).toRat

/-- The sum of the products' lifted magnitudes, `Σ liftMag (va k) · liftMag (vb k)` over `k < K`:
`Σ|va k · vb k|` when no operand is subnormal. -/
def dotLift (va vb : Nat → F8E5) (K : Nat) : ℚ :=
  ∑ k ∈ Finset.range K, Device.liftMag .f8e5 (va k).toRat * Device.liftMag .f8e5 (vb k).toRat


end Claims.MatmulE5m2
