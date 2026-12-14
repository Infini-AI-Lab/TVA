/-! The meaning of each construct (`spec/README.md`, "Expressions" and "Floats"), checked against
the Lean `tva-spec` generates for `spec.tvs`: each `example` holds by `rfl` (or `Iff.rfl`), so a
change of the translation breaks this file. -/

namespace Spec.Constructs
open TVA Classical

variable (d : Inst) (x y : Nat → F32) (fam : Nat → Nat → Nat → F32) (idx : Nat → d.idx_t.Val)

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

-- the host double: `eps` is the double's value, `f32(eps)` the value of the `float32` Triton passes, which
-- a comparison needs finite
example : eps_real d = d.eps.toReal := rfl
example : eps_f32 d = (FloatV.hostF32 d.eps).toReal := rfl
example : eps_le d ↔ (FloatV.hostF32 d.eps).isFinite = true ∧ (FloatV.hostF32 d.eps).toReal ≤ 1 := Iff.rfl
-- a double used as a number must be finite there (no generated `eps_finite` condition)
example : dbl_ok d ↔ d.eps.isFinite = true ∧ d.eps.toReal ≤ 1 := Iff.rfl
example : eps_real_ok d ↔ d.eps.isFinite = true := Iff.rfl
example : eps_f32_ok d ↔ (FloatV.hostF32 d.eps).isFinite = true := Iff.rfl
-- a dtype parameter: a condition that it is one of the listed dtypes, a test, and elements read as
-- integers (here)
example (h : d.ok) : d.idx_t = DType.i32 ∨ d.idx_t = DType.i64 := h.idx_t_dtype
example : idx_is64 d ↔ d.idx_t = DType.i64 := Iff.rfl
example (i : Nat) : idx_int d idx i = idx_tInt (idx i) := rfl
example (i : Nat) : idx_lt d idx i ↔ idx_tInt (idx i) < 3 := Iff.rfl
example (i : Nat) : idx_same d idx i ↔ idx i = idx (i + 1) := Iff.rfl
example : idx_tInt (dt := DType.i32) (IntV.ofInt (-5)) = -5 := by decide
example : idx_tInt (dt := DType.i64) (IntV.ofInt 7) = 7 := by decide
-- the value-width integers: `T` (a Python int) is an `ℤ` in `[-2^63, 2^63)`; Triton passes it as an `int32`
-- when it fits (the model's argument), else as an `int64`; `S`, `W` have one width
example : t_plus d = d.T + 1 := rfl
example (h : d.ok) : -(2 ^ 63 : ℤ) ≤ d.T ∧ d.T < 2 ^ 63 := h.T_pyint
example (h : d.ok) : -(2 ^ 31 : ℤ) ≤ d.S ∧ d.S < 2 ^ 31 := h.S_sint32
example (h : d.ok) : -(2 ^ 63 : ℤ) ≤ d.W ∧ d.W < 2 ^ 63 := h.W_sint64
example : model d = Translated.Spec.Constructs.noop_kernel (d.x.ptr 0) (d.y.ptr 0) (IntV.ofNat d.n)
    (FloatV.hostF32 d.eps)
    (if -(2 ^ 31 : ℤ) ≤ d.T ∧ d.T < 2 ^ 31 then Sum.inl (IntV.ofInt d.T) else Sum.inr (IntV.ofInt d.T))
    (d.idx.ptr 0) (IntV.ofInt d.S) (IntV.ofInt d.W) (dt_idx_t := d.idx_t) := rfl
-- math: the real functions, the natural-number logarithms
example (a : ℝ) : exp2_ d a = Real.rpow 2 a := rfl
example (a : ℝ) : exp2_ d a = (2 : ℝ) ^ a := rfl
example (a : ℝ) : log2_ d a = Real.log a / Real.log 2 := rfl
example (a : ℝ) : tanh_ d a = Real.tanh a := rfl
example (a b : ℝ) : pow_ d a b = Real.rpow a b := rfl
example (a : Nat) : clog_ d a = Nat.clog 2 a := rfl
example (a : Nat) : flog_ d a = Nat.log 2 a := rfl
example : Nat.clog 2 5 = 3 ∧ Nat.clog 2 4 = 2 ∧ Nat.clog 2 1 = 0 ∧ Nat.clog 2 0 = 0 := by decide
example : Nat.log 2 5 = 2 ∧ Nat.log 2 8 = 3 ∧ Nat.log 2 0 = 0 := by decide
-- sums and products over `a..b` are over `a ≤ k < b`; `max`/`min` over it are `0` when it is empty
example (a b : Nat) : sum_range d a b = ∑ k ∈ Finset.Ico a b, k := rfl
example (m : Nat) : prod_lt d m = ∏ k ∈ Finset.range m, (k + 1) := rfl
example (a b : Nat) : prod_range d a b = ∏ k ∈ Finset.Ico a b, k := rfl
example (a b : Nat) : max_in d a b = ⨆ k_ : Fin (b - a), ((a + k_.val : ℕ) : ℝ) := rfl
example (a b : Nat) : min_in d a b = ⨅ k_ : Fin (b - a), ((a + k_.val : ℕ) : ℝ) := rfl
example (a : Nat) : max_in d a a = 0 := by
  have : IsEmpty (Fin (a - a)) := by rw [Nat.sub_self]; infer_instance
  exact Real.iSup_of_isEmpty _
example (a b : Nat) : all_in d a b ↔ ∀ k, a ≤ k → k < b → k < 5 := Iff.rfl
example (a b : Nat) : some_in d a b ↔ ∃ k, a ≤ k ∧ k < b ∧ k ≥ 5 := Iff.rfl
-- quantifiers over all reals / all integers
example (a : ℝ) : all_real d a ↔ ∀ s : ℝ, s - s ≤ a := Iff.rfl
example (a : ℤ) : some_int d a ↔ ∃ v : ℤ, v + 1 = a := Iff.rfl
-- an address: `base(t)` is the storage's base address (an integer; `Pre` makes it non-negative)
example : x_base d = d.x.base := rfl
example (h : d.ok) : d.x.base % 16 = 0 := h.x_aligned
example (h : d.ok) : d.y.base ≠ 0 := h.y_set
-- a tensor passed `when` a condition holds (an output too): its storage conditions, its reads and its
-- frame apply only then
example (h : d.ok) : d.flag = true → ∀ i0, i0 < d.n → o2Idx d i0 < d.o2.len := h.o2_fits
example (h : d.ok) : (d.n > 4 ∧ ¬d.flag = true) → ∀ i0, i0 < d.n → s2Idx d i0 < d.s2.len := h.s2_fits
example (h : d.ok) : d.flag = true → Disjoint (d.o2.elems (o2Elems d)) (d.x.elems (xElems d)) := h.o2_x_disj
-- `Pre`: the storages are valid (a family's members too, each at the address its table entry holds), and the `assume`s hold of the *initial* values (an `inout` tensor's too: `init(io[i])`
-- reads `io_init`, pinned to the initial memory)
example (init : Mem) : Pre d init ↔ d.x.Valid init ∧ d.y.Valid init ∧ d.m.Valid init ∧ d.idx.Valid init ∧
    d.io.Valid init ∧ (d.flag = true → d.o2.Valid init) ∧ (d.n > 4 ∧ ¬d.flag = true → d.s2.Valid init) ∧
    d.tab.Valid init ∧ (∀ g, g < d.n → (d.fam g).Valid init) ∧
    (∀ g, g < d.n → init.read .u64 (d.tab.ptr (tabIdx d g)).addr = some (IntV.ofInt (d.fam g).base)) ∧
    ∃ (io_init : Nat → F32),
      (∀ i0, i0 < d.n → init.read .f32 (d.io.ptr (ioIdx d i0)).addr = some (io_init i0)) ∧ Assumes d io_init := Iff.rfl
example (io_init : Nat → F32) : Assumes d io_init ↔ ∀ i, i < d.n → (io_init i).isFinite = true ∧ |(io_init i).toReal| ≤ 1 :=
  ⟨fun h => h.io_small, fun h => ⟨h⟩⟩
example (init fin : Mem) : Post d init fin ↔
    ∃ (x : Nat → F32) (y : Nat → F32) (io : Nat → F32) (o2 : Nat → F32),
      (∀ i0, i0 < d.n → init.read .f32 (d.x.ptr (xIdx d i0)).addr = some (x i0)) ∧
      (∀ i0, i0 < d.n → fin.read .f32 (d.y.ptr (yIdx d i0)).addr = some (y i0)) ∧
      (∀ i0, i0 < d.n → fin.read .f32 (d.io.ptr (ioIdx d i0)).addr = some (io i0)) ∧
      (d.flag = true → ∀ i0, i0 < d.n → fin.read .f32 (d.o2.ptr (o2Idx d i0)).addr = some (o2 i0)) ∧
      Ensures d x y io o2 ∧
      (∀ z, z ∉ d.y.elems (yElems d) ∪ d.io.elems (ioElems d) ∪ (if d.flag = true then d.o2.elems (o2Elems d) else ∅) →
        fin z = init z) := Iff.rfl

-- batch 2. A recursive def is structural on its `nat` argument (`n` in the step is `n' + 1`, `f(n - 1)` is `f n'`)
example : rec_sum d 0 = 0 := rfl
example (k : Nat) : rec_sum d (k + 1) = rec_sum d k + (1 : ℝ) / 2 := rfl
example (k : Nat) : rec_x_ok d x (k + 1) 0 ↔ rec_x_ok d x k 0 := Iff.rfl
-- `device.<fact>(..)` is the TVA.Device definition, as a real
example (k : Nat) : dev_rel d k = ((Device.relDot16 k : ℚ) : ℝ) + ((Device.absDot16 k : ℚ) : ℝ) := rfl
example (k : Nat) : dev_step d k =
    ((DotLoop.stepRel Device.relDot16 k : ℚ) : ℝ) + ((DotLoop.stepAbs Device.absDot16 k : ℚ) : ℝ) := rfl
example : dev_c d = ((Device.rhoChunk8 : ℚ) : ℝ) + ((Device.sigmaChunk8 : ℚ) : ℝ) + ((Device.alphaChunk8 : ℚ) : ℝ) +
    ((Device.kappaChunk8 : ℚ) : ℝ) + ((Device.rhoLossChunk8 : ℚ) : ℝ) := rfl
example : dev_u d = ((Format.binary16.u : ℚ) : ℝ) + ((Format.bfloat16.eta : ℚ) : ℝ) := rfl
example (b : Nat) (q : ℝ) : dev_dom d b q ↔ Device.e8m0Dom b ∧ ∃ r : ℚ, (r : ℝ) = q ∧ Device.scaledDomBF16 r := Iff.rfl
-- an integer exponent of a real power is a zpow
example (e : ℤ) : zpow d e = (2 : ℝ) ^ e := rfl
-- bit patterns and the formats' decoding
example (i : Nat) : bits_f d x i = (x i).bits.toNat := rfl
example (n : Nat) : fval4 d n = ((Format.e2m1.toRat n : ℚ) : ℝ) := rfl
example (n : Nat) : ffin8 d n ↔ Format.e4m3.isFinite n = true := Iff.rfl
-- IEEE comparisons of float elements: `FloatV.lt`, `FloatV.le`, `FloatV.eq` (false on a NaN, infinities compare)
example (i : Nat) : ord_lt d x y i ↔ FloatV.lt (x i) (y i) = true := Iff.rfl
example (i : Nat) : ord_le d x y i ↔ FloatV.le (x i) (y i) = true := Iff.rfl
example (i : Nat) : ord_gt d x y i ↔ FloatV.lt (y i) (x i) = true := Iff.rfl
example (i : Nat) : ord_eq d x y i ↔ FloatV.eq (x i) (y i) = true := Iff.rfl
example (i : Nat) : ord_inf d x i ↔ FloatV.le FloatV.negInf (x i) = true ∧ FloatV.lt (x i) FloatV.posInf = true := Iff.rfl
-- saturating and plain conversion into fp8
example : sat_big d ↔ FloatV.NaNEq (FloatV.cvtSat .rn (FloatV.ofRat (1000 : ℚ) : F32) : F8E4) (FloatV.ofRat (448 : ℚ) : F8E4) := Iff.rfl
example : cvt_big d ↔ ((FloatV.ofRat (1000 : ℚ) : F32).cvt : F8E4).isNaN = true := Iff.rfl
example : filt_sum d 5 = ∑ k ∈ (Finset.range 5).filter (fun k => k % 2 = 0), k := rfl
example (m : Nat) : filt_max d m = ⨆ k_ : {k : Nat // k < m ∧ k % 2 = 0}, ((k_.val : ℕ) : ℝ) := rfl
example (a b : Nat) : filt_in d a b = ∑ k ∈ (Finset.Ico a b).filter (fun k => k > 2), k := rfl
-- `rand(seed, j)` is `randF32` (Philox 4x32-10)
example (s : ℤ) (j : Nat) : rand_u d s j = (randF32 s j).toReal := rfl
-- function-valued binders, and real and integer quantifiers
example (C : Nat → ℝ) (j : Nat) : fnc d C j = C j + 1 := rfl
example : fn_ex d ↔ ∃ C : ℕ → ℝ, fnc d C 0 = 1 := Iff.rfl
example (h : ℝ) : real_cont d h ↔ ∀ X : ℝ, X ≤ h → (∀ k, k < 3 → (k : ℝ) ≤ X) → 2 ≤ X := Iff.rfl
example (a : ℤ) : int_ex d a ↔ ∃ v : ℤ, 2 * v = a := Iff.rfl
-- an integer to a float: the nearest value of the format (`FloatV.ofRat`, round to nearest even)
example (a : ℤ) : itof_f32 d a = (FloatV.ofRat ((a : ℤ) : ℚ) : F32).toReal := rfl
-- `real(e)` is the number as a real; `finite(p)` of a double param
example (a b : Nat) : real_cast d a b = max (a : ℝ) ((b : ℝ) + (0 : ℝ)) := rfl
example : eps_finite d ↔ d.eps.isFinite = true := Iff.rfl

-- a `host` function is an `Inst` field, applied to its argument
example (i : Nat) : host_f d i = d.hostf i + 1 := rfl
example (i : Nat) : host_i d i = ((d.hosti i : ℤ) : ℤ) := rfl
-- a family: the member index is the first index, each member has its own storage, shape and strides
example (g i j : Nat) : famIdx d g i j = i * 2 + j := rfl
example (g : Nat) : famElems d g = {e | ∃ i0 i1, i0 < d.hostf g + 1 ∧ i1 < 2 ∧ e = famIdx d g i0 i1} := rfl
example (g i : Nat) : fam_elem d fam g i ↔ (fam g i 0).isFinite = true ∧ (fam g i 0).toReal ≤ 3 := Iff.rfl
-- `specnorm(A, m, n)`: the spectral norm, a def named alone or applied to its leading arguments
example (m : Nat) : spec_n d x m = specNorm m 2 (norm_a d x) := rfl
example (k m : Nat) : spec_q d x k m = specNorm m 2 (norm_p d x k) := rfl
example (m n : Nat) (A : Nat → Nat → ℝ) : specNorm m n A = sInf {c : ℝ | 0 ≤ c ∧ ∀ x : Nat → ℝ,
    colNorm m (fun a => ∑ b ∈ Finset.range n, A a b * x b) ≤ c * colNorm n x} := rfl
example (n : Nat) (x : Nat → ℝ) : colNorm n x = Real.sqrt (∑ i ∈ Finset.range n, x i ^ 2) := rfl

end Spec.Constructs
