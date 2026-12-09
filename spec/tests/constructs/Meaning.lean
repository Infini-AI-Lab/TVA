/-! The meaning of each construct (`spec/README.md`, "Expressions" and "Floats"), checked against
the Lean `tva-spec` generates for `spec.tvs`: each `example` holds by `rfl` (or `Iff.rfl`), so a
change of the translation breaks this file. -/

namespace Spec.Constructs
open TVA Classical

variable (d : Inst) (x y : Nat → F32)

-- `a - b` on naturals is an integer subtraction (no truncation)
example (a b : Nat) : sub_nat d a b = (a : ℤ) - (b : ℤ) := rfl
-- `/` is real division; `//` and `%` are Lean's on naturals
example (a b : Nat) : div_real d a b = (a : ℝ) / (b : ℝ) := rfl
example (a b : Nat) : div_int d a b = a / b := rfl
example (a b : Nat) : mod_int d a b = a % b := rfl
-- `2^-17` is a real power with an integer exponent
example (a : Nat) : pow_neg d a = (2 : ℝ) ^ (-17 : ℤ) * (a : ℝ) := rfl
example (a : Nat) : pow_nat d a = 2 ^ a := rfl
-- `sum(k < m: e)` is `∑ k ∈ range m, e`, and the parentheses delimit it; an expression is
-- computed at its operands' type, then widened (here a natural number, then a real)
example (m : Nat) : sum_prec d m = (((∑ k ∈ Finset.range m, k) + 1 : ℕ) : ℝ) := rfl
example (m : Nat) : sum_body d m = ∑ k ∈ Finset.range m, ((k + 1 : ℕ) : ℝ) := rfl
-- `//` stays integer division when the result is widened to a real
example (a : Nat) : wide_div d a = ((a / 2 : ℕ) : ℝ) * ((3 : ℝ) / 2) := rfl
-- `max(k < m: e)` is a supremum over `Fin m`, `0` when `m = 0`
example (m : Nat) : max_range d m = ⨆ k : Fin m, ((k.val : ℕ) : ℝ) := rfl
example : max_range d 0 = 0 := Real.iSup_of_isEmpty _
-- comparison chains, bounded quantifiers, real quantifiers
example (a b c : Nat) : chain d a b c ↔ a ≤ b ∧ b < c := Iff.rfl
example (m : Nat) : all_lt d m ↔ ∀ i, i < m → i < 5 := Iff.rfl
example (m : Nat) : some_lt d m ↔ ∃ i, i < m ∧ i < 5 := Iff.rfl
example (a : ℝ) : real_ex d a ↔ ∃ s : ℝ, |s - a| ≤ 1 := Iff.rfl
-- `nat(e)` is `Int.toNat` (`0` below `0`); `cdiv`
example (a : ℤ) : to_nat d a = a.toNat := rfl
example (a b : Nat) : cdiv_ d a b = (a + b - 1) / b := rfl
example (a : Nat) : ite d a = if a < 3 then a else 3 := rfl
example (a b : Nat) : imp d a b ↔ (a < b → b < 10) := Iff.rfl
-- a float element used as a number: finite, and its exact value
example (i : Nat) : float_le d x i ↔ (x i).isFinite = true ∧ (x i).toReal ≤ 3 := Iff.rfl
-- under a `sum`, finite over the range
example (m : Nat) : float_sum d x m ↔
    (∀ k, k < m → (x k).isFinite = true) ∧ ∑ k ∈ Finset.range m, (x k).toReal ≤ 3 := Iff.rfl
-- under an `if`, finite where the branch that uses it is taken
example (i : Nat) : float_ite d x i ↔
    (¬(x i = FloatV.negInf) → (x i).isFinite = true) ∧
      (if x i = FloatV.negInf then (0 : ℝ) else (x i).toReal) ≤ 3 := Iff.rfl
-- `==` of float elements: equal up to NaN payload; `identical`: the same bits
example (i : Nat) : float_eq d x y i ↔ FloatV.NaNEq (x i) (y i) := Iff.rfl
example (i : Nat) : float_bits d x y i ↔ x i = y i := Iff.rfl
example (i : Nat) : float_ops d x y i ↔
    FloatV.NaNEq (y i) (FloatV.add (x i) (FloatV.mul (x i) (x i))) := Iff.rfl
example (i : Nat) : float_class d x i ↔
    ((x i).isFinite = true ∨ (x i).isNaN = true) ∨ x i = FloatV.posInf := Iff.rfl
-- a real `def` that uses elements carries `_ok`, which a comparison using it includes
example (i : Nat) : real_of_ok d x i ↔ (x i).isFinite = true := Iff.rfl
example (i : Nat) : uses_real_of d x i ↔ real_of_ok d x i ∧ real_of d x i ≤ 1 := Iff.rfl
-- `wrap(i32, x)`: the `int32` with the same low 32 bits (two's complement); `wrap(u8, x)`
example (a : ℤ) : wrap_i32 d a = Int.bmod a (2 ^ 32) := rfl
example (a : ℤ) : wrap_u8 d a = a % (2 ^ 8) := rfl
-- a `bool` (`i1`) element is a condition, and `1` or `0` as a number
example (m : Nat → Bool) (i : Nat) : bool_cond d m i ↔ m i = true ∧ i < 3 := Iff.rfl
example (m : Nat → Bool) (i : Nat) : bool_num d m i = (if m i then (1 : ℤ) else 0) + 1 := rfl
-- a `bool` param is a condition
example (i : Nat) : flag_or d i ↔ d.flag = true ∨ i < 3 := Iff.rfl
-- Lean's total operations, which the test evaluates the same way
example : (1 : ℝ) / 0 = 0 := div_zero 1
example : Real.log 0 = 0 := Real.log_zero

end Spec.Constructs
