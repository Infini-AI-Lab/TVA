import Claim

/-!
# Constants and integer-type helpers of the proof

The `float32` constants the translated kernel builds, the `tl.dot` configuration, and the element type of `qo_indptr` (`QI`, with the scalar load `loadQo`).
-/

namespace Claims.ExtendAttn

open TVA

/-! ## Constants of the source -/

/-- The double `1.0`, the host's `k_scale` and `v_scale` (Python `float`s, the literal launch arguments `1.0`). -/
def one64 : F64 := FloatV.ofPat 0x3FF0000000000000

/-- `sm_scale` as a real. -/
noncomputable abbrev sig (d : Inst) : ℝ := (d.sm_scale.toRat : ℝ)

/-- The grid's third axis, `cdiv(max_len_extend, BLOCK_M)` (the generated `launch`'s expression). -/
def nBlocks (d : Inst) : Nat := (d.maxExt + d.BM - 1) / d.BM

/-- The element type of `qo_indptr` as a function of the custom-mask flag: `int32` with the custom mask
(a target verification), `int64` without (the claim's `qo_cm`). -/
def qoD : Bool → DType
  | true => .i32
  | false => .i64

/-- An element of `qo_indptr`'s type as an integer. -/
def qoInt : (qo32 : Bool) → (qoD qo32).Val → Int
  | true, x => x.toInt
  | false, x => x.toInt

/-- The `float32` `+0` (`other=0.0`; `deno == 0.0`, line 607). -/
def zf32 : F32 := FloatV.litF32 (FloatV.ofPat 0)

/-- The `float32` `+∞` (`float("inf")` of line 265, in an arithmetic operation on `float32`). -/
def pinf32 : F32 := FloatV.litF32 (FloatV.ofPat 0x7FF0000000000000)

/-- The `float32` `−∞` (`float("-inf")` of lines 395, 398, 561, 564: a `tl.where` value and a
comparison operand). -/
def ninf32 : F32 := FloatV.litF32 (FloatV.ofPat 0xFFF0000000000000)

/-- The `float32` of `-1e20` (the double `0xc415af1d78b58c40`; a `tl.where` value, lines 398,
564). -/
def neg1e20 : F32 := FloatV.litF32 (FloatV.ofPat 0xC415AF1D78B58C40)

/-- The `float32` `1.0` (a `tl.where` value, line 626). -/
def one32 : F32 := FloatV.litF32 (FloatV.ofPat 0x3FF0000000000000)

/-- The `tl.dot` configuration of lines 344, 437, 520 and 593: `bfloat16` operands, the
`float32` accumulator (the default, and `out_dtype=tl.float32` at line 520), the default
`input_precision` (`tf32`; no effect on 16-bit operands) and the default
`max_num_imprecise_acc` (`0`, not an fp8 dot). -/
def cfgBF16 : DotCfg :=
  { a := .bf16, b := .bf16, acc := .f32, precision := .tf32, maxImpreciseAcc := 0 }

/-! ## The types of `qo_indptr`

An extend batch passes an `int64` `qo_indptr`, a target verification an `int32` one
(`SETUP.md`). Triton compiles the kernel for the pointer's element type, and the values computed
from it (`cur_seq_extend_start_idx`, `cur_seq_len_extend`, and every offset and bound built from
them) have that type. `qo32` selects it; `qoD`, `QI`, `loadQo` give the type and
the operations of each case. -/

/-- Its width in bits. -/
def qoW : Bool → Nat
  | true => 32
  | false => 64

/-- The integers of `qo_indptr`'s element type (`I32` or `I64`). -/
abbrev QI (qo32 : Bool) : Type := IntV true (qoW qo32)

/-- A scalar load of `qo_indptr` (`tl.load1`), its element an integer of `QI`. -/
def loadQo : (qo32 : Bool) → Ptr (qoD qo32) → Prog (QI qo32)
  | true, p => tl.load1 p
  | false, p => tl.load1 p

/-- The start of the integer `tl.max` folds (`Tensor.foldRows`, `Tensor.foldAll` with
`IntV.max`): the `int32` minimum, below every element, so each fold is the maximum of its
(nonempty) axis. -/
def imin32 : I32 := IntV.ofInt (-2 ^ 31)
/-! ## The tolerance functions in the forms the analysis uses -/

theorem dlt_def (d : Inst) (X : ℝ) :
    dlt d X = ((d.BD : ℝ) + 8) * (1 / 2 ^ 22) * X + 1 / 2 ^ 40 := by
  unfold dlt; simp only [Nat.cast_pow, Nat.cast_ofNat]

theorem rho_def (d : Inst) (T : Nat) (X : ℝ) :
    rho d T X = Real.exp (1 / 2 ^ 8 + ((T : ℝ) + 8) * (1 / 2 ^ 20) + (X + dlt d X) * (1 / 2 ^ 17)) - 1 := by
  unfold rho; simp only [Nat.cast_pow, Nat.cast_ofNat]

theorem gam_def (d : Inst) (Tp Te : Nat) :
    gam d Tp Te = Real.exp ((66 + 2 * (Tp : ℝ) + 72 * (Te : ℝ)) * (1 / 2 ^ 22)) - 1 := by
  unfold gam; simp only [Nat.cast_pow, Nat.cast_ofNat]

theorem errE_def (d : Inst) (Tp Te : Nat) (X : ℝ) :
    errE d Tp Te X = Real.exp (2 * dlt d X) * (rho d (Tp + Te) X + gam d Tp Te * (1 + rho d (Tp + Te) X)) /
        (1 - rho d (Tp + Te) X) + (Real.exp (2 * dlt d X) - 1) := rfl

theorem tolrel_def (d : Inst) (Tp Te : Nat) (X : ℝ) :
    tolrel d Tp Te X = 1 / 2 ^ 8 + (1 + 1 / 2 ^ 8) * errE d Tp Te X := by
  unfold tolrel; simp only [Nat.cast_pow, Nat.cast_ofNat]

theorem tolabs_def (d : Inst) (vs : ℝ) : tolabs d vs = (1 / 2 ^ 80) * (1 + vs) := by
  unfold tolabs; simp only [Nat.cast_pow, Nat.cast_ofNat]

end Claims.ExtendAttn
