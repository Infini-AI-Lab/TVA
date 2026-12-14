import TVA.Proof
import Claim

/-!
# The proof's own quantities

The exact quantities the proof's per-element and per-program invariants are stated in (in `ℚ`), and accessors for the generated conditions.
-/

namespace Claims.MoeSumReduce

open TVA

/-- The scale as the host passes it: the double. -/
abbrev sigma (d : Inst) : F64 := d.routed_scaling_factor

/-- The scale as the kernel multiplies by it: the `float32` the launcher passes for the constexpr. -/
abbrev sigma32 (d : Inst) : F32 := FloatV.hostF32 d.routed_scaling_factor

/-- Input `(t, k, j)`: what the initial memory `m` holds at that element of `input`. -/
def xv (d : Inst) (m : Mem) (t k j : Nat) : BF16 :=
  (m.read .bf16 (d.input.ptr (inputIdx d t k j)).addr).getD default

/-- The exact sum over the token's expert rows: `Σ_k input[t, k, j]`. -/
def refSum (d : Inst) (m : Mem) (t j : Nat) : ℚ := ∑ k ∈ Finset.range d.K, (xv d m t k j).toRat

/-- The sum of their magnitudes, `Σ_k |input[t, k, j]|`. -/
def absSum (d : Inst) (m : Mem) (t j : Nat) : ℚ := ∑ k ∈ Finset.range d.K, |(xv d m t k j).toRat|

/-- The element is in range: its inputs and the scale are finite, and the magnitudes leave room
in `float32` and `bfloat16` (`Σ|x| ≤ 2^126` and `|σ₃₂|·Σ|x| ≤ 2^126`; both formats overflow
near `2^128`). -/
def InRange (d : Inst) (m : Mem) (t j : Nat) : Prop :=
  (∀ k, k < d.K → (xv d m t k j).isFinite = true) ∧ (sigma d).isFinite = true ∧
    (sigma32 d).isFinite = true ∧ absSum d m t j ≤ 2 ^ 126 ∧
    |(sigma32 d).toRat| * absSum d m t j ≤ 2 ^ 126

/-- **The tolerance** of an output element, from `S = Σx` (exact), `A = Σ|x|` and `σ` (the
host's double): one `bfloat16` rounding of the result, `2^-8·|σ·S|`, plus `K·2^-22` of
`(|σ| + 2^-126)·(A + 2^-126)` (the `float32` accumulation, product and the scale's own `float32`
conversion, with the magnitudes floored at `float32`'s smallest normal `2^-126`), plus `2^-133`
(README, Tolerances). -/
def tolQ (K : Nat) (S A σ : ℚ) : ℚ :=
  2 ^ (-8 : ℤ) * |σ * S| + (K : ℚ) * 2 ^ (-22 : ℤ) * ((|σ| + 2 ^ (-126 : ℤ)) * (A + 2 ^ (-126 : ℤ))) +
    2 ^ (-133 : ℤ)


/-! ## The generated conditions, under the names the proof uses -/

theorem Inst.ok.bm_pow2 {d : Inst} (hd : d.ok) : ∃ e, d.BLOCK_M = 2 ^ e :=
  (hd.blocks [d.BLOCK_M] (by simp [blockShapes])).1 d.BLOCK_M (by simp)
theorem Inst.ok.bd_pow2 {d : Inst} (hd : d.ok) : ∃ e, d.BLOCK_DIM = 2 ^ e :=
  (hd.blocks [d.BLOCK_DIM] (by simp [blockShapes])).1 d.BLOCK_DIM (by simp)
theorem Inst.ok.block_le {d : Inst} (hd : d.ok) : d.BLOCK_M * d.BLOCK_DIM ≤ 2 ^ 20 := by
  have h := (hd.blocks [d.BLOCK_M, d.BLOCK_DIM] (by simp [blockShapes])).2
  simpa using h
theorem Inst.ok.T_lt {d : Inst} (hd : d.ok) : d.T < 2 ^ 31 := hd.T_int32
theorem Inst.ok.K_lt {d : Inst} (hd : d.ok) : d.K < 2 ^ 31 := hd.K_int32
theorem Inst.ok.D_lt {d : Inst} (hd : d.ok) : d.D < 2 ^ 31 := hd.D_int32
theorem Inst.ok.T_pos' {d : Inst} (hd : d.ok) : 0 < d.T := hd.T_pos.1.1
theorem Inst.ok.K_pos {d : Inst} (hd : d.ok) : 0 < d.K := hd.T_pos.1.2
theorem Inst.ok.D_pos {d : Inst} (hd : d.ok) : 0 < d.D := hd.T_pos.2
theorem Inst.ok.grid1_lt {d : Inst} (hd : d.ok) : (d.D + d.BLOCK_DIM - 1) / d.BLOCK_DIM < 2 ^ 16 :=
  hd.grid_y
theorem Inst.ok.grid_size_lt {d : Inst} (hd : d.ok) :
    (d.T + d.BLOCK_M - 1) / d.BLOCK_M * ((d.D + d.BLOCK_DIM - 1) / d.BLOCK_DIM) < 2 ^ 31 := by
  have h := hd.grid_size
  simpa using h

end Claims.MoeSumReduce
