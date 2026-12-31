# TVA specs: what a kernel promises, written once

A **spec** (`spec.tvs`) says what a Triton kernel promises: which launches it covers (the
conditions), what it may assume about its inputs, and what it leaves in memory. It is written by
whoever writes the kernel (a person or an agent), handed to anyone else as one short file, and
checked two ways:

- **proved**: `tva-spec lean` turns it into a TVA claim (`Claim.lean`, the form of
  `docs/DESIGN.md`), which a prover proves (`theorem main : claim.Holds`) or refutes
  (`theorem refute : ¬ claim.Holds`), and Lean checks;
- **tested**: `tva-spec test` runs the kernel on the GPU on the spec's instances and evaluates the
  same spec on what it leaves, so a wrong spec (or a wrong kernel) shows up before anyone proves
  anything.

There is one meaning. The Lean that `tva-spec lean` writes **is** the spec's meaning: every
construct below has one translation (the table "What each construct means"), the generated file is
ordinary TVA Lean that anyone can read, and the test evaluates the same translation (with Lean's
conventions: `x / 0 = 0`, `log 0 = 0`, an empty `max` is `0`, ...). Nothing in the spec is left to
the reader's interpretation: a reader who disagrees with the Lean disagrees with the spec.

```
kernel.py ──┬─ the author writes ──► spec.tvs
            │                           │
            │          tva-spec lean ───┼──► Claim.lean ──► a prover: main / refute (Lean checks)
            │            (the model:    │      (translate.json: ttir_check.py checks the model
            │             translate/)   │       against Triton's TTIR)
            │          tva-spec test ───┴──► the kernel on the GPU against the spec
```

The model is not written by hand: `tva-spec lean` translates the kernel (`translate/`, the translator of
`docs/WORKFLOW.md`) at the signature the spec's `launch` gives (each tensor a pointer of its dtype, each `int32` /
`int64` / `sint32` / `sint64` param an integer argument of that width, a `pyint` param an `int32` or an `int64`
argument (one signature each, chosen by the value), a `double` param a `float32` argument, each `const` / `bool` /
`int` param a `tl.constexpr`, a literal a fixed constexpr, `if c then some(t) else none` one signature with the
pointer and one without, a tensor of a `dtype` param one signature per listed dtype; the Python call's other
arguments from `python (…)`; `translate style …` selects the translator's options), writes the translation into the claim (`namespace Translated.<ns>`, each loop body
its own definition), and the translator's input next to the spec (`translate.json`), which
`translate/ttir_check.py translate.json` checks against Triton's own TTIR. `Inst.ok` gets one more generated
condition, `translated`: the translation's range assumptions (each symbolic `tl.constexpr` integer fits the dtype
Triton builds it in; Triton rejects any other launch). The claim is about the model, and the compiler is trusted to
compile the kernel as the model says (`lean/TVA/Claim.lean`).

## Quick start

```
cd spec
python -m tvaspec lean ../claims/vec_add_f32/spec.tvs -o ../claims/vec_add_f32/Claim.lean
(cd ../lean && lake env lean ../claims/vec_add_f32/Claim.lean)              # the claim builds
CUDA_VISIBLE_DEVICES=1 python -m tvaspec test ../claims/vec_add_f32/spec.tvs  # the kernel meets it
```

(`python` is `~/fpv/tva/.venv/bin/python`: numpy, torch, Triton 3.8.0.)

The test checks the spec's exact math in float64 numpy, so an instance at a benchmark's size (attention at 16K tokens,
a 1M-token context) can take far longer than its kernel. Each instance has a budget: `--max-elems` (default `2^28`:
no array of the check past that many elements) and `--max-seconds` (default 600). An instance past it, or one whose
storages do not fit in the GPU's memory, is reported `NOT TESTED` and counted apart in the summary, not as a
failure. `--mem-limit-gb N` runs each instance in a process of its own under that memory limit (`systemd-run --user`),
which also bounds a `gen` hint's numpy; an instance stopped past it is not tested either. `--instance NAME` with a
larger budget (`0`: no limit) runs any instance, a `notest` one too.

The whole spec of the vector addition of Triton's tutorial 01:

```
spec vec_add_f32
title "vector addition, Triton tutorial 01"
namespace Spec.VecAdd
source "source/01-vector-add.py" lines "29-54"
param n : int32            "`n_elements` (the host passes `output.numel()`)"
param BLOCK_SIZE : const   "the host passes `1024`"

tensor x : f32[n] in
tensor y : f32[n] in
tensor output : f32[n] out

launch add_kernel(x, y, output, n, BLOCK_SIZE)
  grid (cdiv(n, BLOCK_SIZE))
  blocks [[BLOCK_SIZE]]

ensure sum : forall j < n: output[j] == fadd(x[j], y[j])
  "the IEEE `float32` sum, round to nearest even, up to NaN payload"

instance test { n = 98432, BLOCK_SIZE = 1024 }
```

Every claim in `claims/` and `claims-false/` is written this way: its `spec.tvs` is the source, and its
`Claim.lean` and `translate.json` are the tool's output (`check.sh` regenerates all of them and compares).

## What the tool adds for you

The conditions that every kernel needs and authors forget are generated, each with its own name in
`Inst.ok` (so a prover can cite it and a reader can see it):

| Generated | From | Says |
|---|---|---|
| `<p>_int32`, `<p>_int64` | `param p : int32` | `p < 2^31` (`2^63`): the host passes it as that integer |
| `<p>_sint32`, `<p>_sint64`, `<p>_pyint` | `param p : sint32` / `sint64` / `pyint` | `-2^31 ≤ p < 2^31` (`2^63`; a `pyint`: `2^63`): a signed runtime integer |
| `<p>_dtype` | `param p : dtype {a, b}` | `p` is one of the listed dtypes |
| `<t>_desc` | a `tdesc(t, ...)` launch argument | the host's `TensorDescriptor` is valid (`TensorDesc.Valid`: rank, positive `int32` shape, 16-byte-aligned base and strides, last stride `1`) |
| `dtypes` | `only (p, q) in {...}` | the dtype params are one of the listed combinations |
| `<t>_fits` | every `tensor` | the storage holds every element of the tensor's view (a tensor `when c`: if `c` holds) |
| `<t>_inj` | a written tensor with explicit `strides` | distinct elements are distinct storage elements |
| `<t>_<u>_disj` | each written tensor `t`, every other `u` | `t`'s elements share no byte with `u`'s (for tensors `when c`: if `c` holds) |
| `grid_x`, `grid_y`, `grid_z`, `grid_size` | `grid (...)` | CUDA's limits (`2^31`, `2^16`, fewer than `2^31` programs) |
| `blocks` | `blocks [...]` | every block shape is a power of two per dimension, at most `2^20` elements |
| the frame | `out` / `inout` / `writes` | every byte outside the elements the launch may write is unchanged (an output `when c` writes nothing unless `c` holds) |
| storage validity | every tensor | `Pre`: each storage aligned, inside `[0, 2^64)`, every byte present |
| finiteness guards | a float element used as a number | see "Floats" below |

And for each `instance`: `inst_<name>` (an `Inst` with each storage at its own address),
`inst_<name>_ok` (proved: the instance is covered), and `claim_satisfiable` (the claim covers a
launch) when the spec has no `assume`.

## The language

A spec is a list of statements. A statement starts at column 0; an indented line continues it; `#`
starts a comment. Any statement may end with string literals: its documentation, which becomes the
docstring of what it generates.

### Statements

| Statement | Meaning |
|---|---|
| `spec <name> "doc"` | the spec's name and summary (first statement) |
| `title "..."`, `namespace A.B` | the claim's title and Lean namespace |
| `source "file.py" lines "a-b" kernel "name"` | the kernel's source (`kernel`: its Python name, when it differs from the model's `launch` name) |
| `param a, b : <type> "doc"` | what the host chooses: `int32`, `int64` (a runtime integer argument, `0 ≤ a < 2^31` / `2^63`), `const` (a `tl.constexpr`, a `Nat`), `int` (a `tl.constexpr` that may be negative, an `ℤ`), `nat` (a number that is not an argument, e.g. the grid size or a tensor's length), `bool` (a flag: a boolean `tl.constexpr`, or whether an optional argument is passed; a condition in expressions; `true`/`false` in an `instance`), a float dtype (`f32`, ...: a float scalar argument), `double` (a Python `float`, see below), `pyint` (a Python `int` argument that may be negative, see below), `upyint` (as `pyint`, and up to `2^64`: Triton passes `2^63 ≤ v < 2^64` as a `uint64`), `sint32` / `sint64` (a signed runtime integer of that width, an `ℤ` in `[-2^31, 2^31)` / `[-2^63, 2^63)`), or `dtype {i32, i64}` (a dtype the host chooses among those listed, see below) |
| `tensor t : <dtype>[d0, d1, ...] strides [s0, s1, ...] <role> [when c] "doc"` | a tensor argument: its dtype (or a `dtype` param), shape, strides in elements (default: contiguous, row-major), and role: `in` (read), `out` (written at every element of the view), `inout` (read, and written at some or all elements: an output written only in places, whose other elements keep their initial value `init(t[i])`, is `inout`), `extra` (passed only to the Python call, e.g. a pointer the covered launches never read: allocated by the test, not part of the claim). `when c` (an input or an output; `c` a proposition about the params, e.g. a `bool` param or `mode > 0`): the tensor is passed only when `c` holds, and what the claim says about its *storage* holds under `c`: `Valid`, `<t>_fits`, the disjointness, the reads in `Pre` / `Post`, and the frame (an absent output writes nothing). The `assume`/`ensure` clauses that read it are not guarded for you: write `c -> ...` where the clause is about the tensor alone. A shape `[]` is a scalar (one element) |
| `launch k(args...) grid (gx[, gy[, gz]]) blocks [[...], ...] [python (...)] [fusion = false] [num_warps = 8 ...]` | the kernel `k` and its arguments (a tensor passes a pointer to its storage's element `0`; `some(t)` / `none` for a model argument of type `Option (Ptr _)`, or `if c then some(t) else none` with `c` a proposition about the params (usually the tensor's `when`); an `int32`/`int64` param its integer; a `sint32`/`sint64`/`pyint` param its integer (see below); a `double` param the `float32` Triton passes for it (`FloatV.hostF32`); a `dtype` param, passed as the kernel's `tl.constexpr` dtype, or through a tensor of that dtype; a `const` its number; a literal like `128` that number), the grid, the source's block shapes (`blocks []` for a kernel with no block value; `[]` inside the list is the scalar shape), and launch options passed to the GPU test (`num_warps = 8`, or a string: `ACTIVATION = ""`; `fusion` is `enable_fp_fusion`, default `true`). `python (a, b, None, MODE = False)` gives the Python kernel's arguments when they differ from the model's (extra pointers the model does not read, `None`, `True`/`False`, strings, keywords) |
| `host f : nat -> nat` (or `-> int`) | host-held data: a function of `Inst` (`f : Nat → Nat`), usable in every expression as `f(e)` (a `require`, a shape, a def), **not** a kernel argument and with no storage. An instance gives it as a list, `f = [0, 5, 17]` (`0` beyond the list), and `gen` hints see the list by name. Pin metadata tensors to it with `assume` (a recursive def that mirrors the host's loop, `qsl(r) % cs != 0`, ...) |
| `family f : <dtype>[dims] for g < G via tab [strides [...]] [when c] "doc"` | a pointer table's targets: `G` buffers `f g` (`Inst.f : Nat → Buf`), member `g` of shape `dims` (which may use `g`, params and `host` functions), whose base address the table `tab[g]` holds (`tab` is a one-dimensional `u64` or `i64` tensor, an input). `when c` (c may use `g`): the member exists, is valid and is pinned only where `c` holds (a pointer the kernel never follows). An element is `f[g][i, j]` (the member, then its indices); a member is a launch argument as `f[0]` (a pointer to its element `0`). Generated: `<f>_fits` (every member holds its view), `<f>_table` (the table has an entry per member), `<t>_<f>_disj` (each written tensor shares no byte with any member), and in `Pre` each member valid and `init.read .u64 (tab.ptr (tabIdx d g)).addr = some (IntV.ofInt (d.f g).base)`. A family is an input |
| `let n := e "doc"` | a named quantity of the instance (a number or a proposition) |
| `def f(a : nat, b : real) : real := e "doc"` | a helper: `nat`, `int`, `real` or `prop`, which may read tensor elements |
| `require name : φ "doc"` | a condition on the instance (`Inst.ok`): no tensor element may appear |
| `assume name : φ "doc"` | a condition on the inputs' initial values (`Pre`) |
| `ensure name : φ "doc"` | what the launch leaves (`Post`): inputs are their initial values, outputs their final ones (`init(t[i])` for an `inout`'s initial value) |
| `writes t[i, j] for b0 < n0, b1 < n1 if φ "doc"` | for an output written at some elements only (a scatter): the elements it may write; every other element of its storage is unchanged |
| `instance name { a = 1, b = 2 } [notest] "doc"` | a covered launch: tested on the GPU, proved covered in Lean (`notest`: a launch too big for the numpy evaluator: its `inst_<name>_ok` is still proved, the GPU test skips it with a printed note, and `--instance name` runs it anyway; a `double` as a decimal, `eps = 0.000001`, or `1e-6`: the nearest Python float; a `dtype` param as the dtype's name, `idx_t = i64`) |
| `witness <instance>` | for a spec with `assume`: generates `claim_satisfiable` at that instance with the **all-zero memory** (`testMem`, every byte `0`): every input element is `DType.ofBits dt 0`, the valid-storage conditions are proved as for a spec without `assume`, the reads by a lemma the claim proves (`testMem_read`: an aligned read of the all-zero memory is `DType.ofBits d 0`; plain `simp` and induction, no axiom), and the `assume` clauses by `decide +kernel` / `simp` / `norm_num`. If the zeros do not meet the `assume`s (or the spec has a `family`, whose pointer table cannot be zero), Lean reports the error: the spec then states no witness. Without `witness` a spec with `assume` has no `claim_satisfiable` |
| `witness <instance> unfold` | the same, with more alternatives for the `assume` clauses (tried only after the plain ones, so the plain text is unchanged): `simp` with every `def` of the spec and its `_ok` guard, `Finset.sum_const_zero` and the float formats' limits (`Format.maxVal` ...). It makes the zero memory enough for assumes about real bound defs (`row_sum_ok`, `ExpRoom`, ...), a host table (`reqOf`, `hostIdx`) and `in_added` on literals |
| `witness <instance> [unfold] { t = v, ... }` | `claim_satisfiable` at a memory built from given element values, for a spec whose `assume` clauses are false at zero, and for a spec with a `family`. A value is a literal (`127`, `-1`, `1.5`: a float literal must be exactly representable in the tensor's dtype), a list `[a, b, c]` (element `j` is the `j`-th item, `0` beyond), `rep(n, [a, b])` (element `j` is item `j % n`) or `(e => ...)`, a formula of the element index (`+ - * // %`, comparisons, `and`, `or`, `not`, `if`; integer formula for an integer dtype, a tree of `if`s with float literals as leaves for a float dtype). Every tensor an `assume` reads (and every listed one) gets a region of the memory `wMem` (a tensor not listed holds `0`); every other byte is `0`; an output cannot be listed. The memory construction is proved in the claim (`wByte`, `wReadBytes`, `wRead`, `wMem_read_<tensor>`: no axiom). With a `family`, the table (`via`) is filled with the members' base addresses (it cannot be listed), the members hold `0` (`wMem_read_fam_<family>`), and the members' validity and the table pins are proved by a case split on the member. The proof of the `assume`s is `decide +kernel`, `simp_all`/`norm_num` with the values (`wf_<tensor>`, one finiteness and value fact per float pattern), and with `unfold` also a case split (`interval_cases`) on up to three bounded quantifier variables, then (last) the same case split with the spec's defs unfolded by `simp only`, each `Finset.range` sum written out term by term (`Finset.sum_range_succ`), the values by `norm_num` and what is left by `decide` (a spread over a small row: `gelu_and_mul_sparse_bf16`'s `RowOk` at a 1x2 instance). Pinned in `tests/witness_values`, `tests/witness_sum` (built by `check.sh`) and `tests/test_eval.py` |
| `omit name "doc"` | **leaves one generated condition out of `Inst.ok`** (`omit x_fits`, `omit out_x_disj`, ... any name in the table above, except `translated`). It exists to state a *deliberately false* claim (a covered launch the kernel gets wrong because the condition does not hold), as the claims of `claims-false/` do. The tool prints a warning; the generated files (`Claim.lean`, the README's copy of the spec) do not mention the `omit`, so the claim reads like any other (its answer key is the folder's `oracle/MUTATION.md`). A claim with an `omit` is not a claim to prove |
| `translate style key = "value", ...` | options of the translator (`translate/corpus/README.md`, "Style": `int_conv`, `float_conv`, `other_conv`, `itof`, `same_dtype`, `loop_order`, `if_value`, `pieces`, `range_split`), written to `translate.json`'s `style`. They change only **how the generated code is written** (`tl.convert` or its narrower part, a `do` or a term `if`, ...), never what it computes: each style is checked against Triton's TTIR like the default (`ttir_check.py`). Use one only when the proof is easier on that form |
| `gen t := "python"` | test data for a tensor (numpy; `rng`, `shape`, the params, and the tensors declared earlier, by name, in scope); default: normal floats, integers in `[0, 16)`, an `out` tensor a NaN sentinel |

### Expressions

Types: `nat`, `int`, `real`, `prop`, and tensor elements (`f32`, `i64`, ...). Numbers widen one way,
`nat → int → real`; nothing narrows silently (`nat(e)` is `Int.toNat`, `0` below `0`). An
expression is computed at its operands' type and then widened: `(n // 2) * 1.5` halves `n` by
integer division, then multiplies the real result.

| Syntax | Meaning (Lean) |
|---|---|
| `a + b`, `a * b` | at the wider type |
| `a - b` | **integer** subtraction (`nat - nat` is an `int`: no truncation at `0`) |
| `a / b` | real division (`x / 0 = 0`) |
| `a // b`, `a % b` | integer division and remainder (Lean's; floor for a positive divisor) |
| `cdiv(a, b)` | `(a + b - 1) / b` |
| `a ^ k` | power; `2^-17` is a real |
| `\|e\|`, `min(a, b)`, `max(a, b)`, `exp`, `log`, `sqrt` | `Real.exp` etc. (`log 0 = 0`, `log x = log \|x\|`, `sqrt x = 0` below 0) |
| `exp2(x)`, `log2(x)`, `tanh(x)` | `Real.rpow 2 x` (`= 2 ^ x`), `Real.logb 2 x` (`= log x / log 2`, `0` at `0`), `Real.tanh x` |
| `pow(x, y)` | `Real.rpow x y`: `x ^ y` for `x > 0`; `0 ^ 0 = 1`, `0 ^ y = 0`; for `x < 0` Lean's `exp (log \|x\| * y) * cos (y * π)` (use `x ^ k` for an integer power) |
| `clog2(n)`, `flog2(n)` | `Nat.clog 2 n` (the least `k` with `n ≤ 2^k`), `Nat.log 2 n` (the greatest `k` with `2^k ≤ n`); both `0` for `n = 0`; `n` and the result are `nat` |
| `sum(k < n: e)` | `∑ k ∈ Finset.range n, e` (the parentheses are required) |
| `sum(k in a..b: e)` | `∑ k ∈ Finset.Ico a b, e`: `a ≤ k < b`, empty when `b ≤ a` (`a`, `b` are `nat`) |
| `prod(k < n: e)`, `prod(k in a..b: e)` | `∏ k ∈ Finset.range n, e`, `∏ k ∈ Finset.Ico a b, e` (`1` for an empty range) |
| `max(k < n: e)`, `min(k < n: e)` | `⨆ k : Fin n, e` / `⨅` (`0` for `n = 0`) |
| `max(k in a..b: e)`, `min(k in a..b: e)` | `⨆ k : Fin (b - a), e[a + k]` / `⨅` (`0` when `b ≤ a`) |
| `if c then a else b` | `if c then a else b` |
| `forall i < n, j < m: φ` | `∀ i, i < n → ∀ j, j < m → φ` |
| `forall k in a..b: φ` | `∀ k, a ≤ k → k < b → φ` |
| `exists k < n: φ`, `exists k in a..b: φ` | `∃ k, k < n ∧ φ`, `∃ k, a ≤ k ∧ k < b ∧ φ` |
| `forall s in real: φ`, `exists s in real: φ`, `exists v in f32: φ` | `∀ s : ℝ, φ`, `∃ s : ℝ, φ`, `∃ v : F32, φ` (any value of the format, NaN and infinities included) |
| `forall x in int: φ`, `exists x in int: φ` | `∀ x : ℤ, φ`, `∃ x : ℤ, φ` |
| `and`, `or`, `not`, `->`, `<->` (or `∧ ∨ ¬ → ↔`) | the connectives; `forall`/`exists` extend as far right as possible |
| `a <= b < c` | `a ≤ b ∧ b < c` |
| `t[i, j]` | the element (`Nat` indices) |
| `init(t[i])` | an `inout` tensor's initial element |
| `pow2(n)` | `∃ e, n = 2 ^ e` |
| `base(t)` | `d.t.base`: the storage's base address, an `int` (`Pre` makes it `≥ 0`). An address predicate: `require a16 : base(a) % 16 == 0`, `base(bias) != 0`. The test evaluates it on the allocated storage (its `require`s run after the allocation) |
| `eps` (a `double` param) | `d.eps.toReal`: the Python float's exact value, a `real`. Like a float element it must be finite where it is used as a number: a comparison using it is read as `d.eps.isFinite = true ∧ ...` (there is no blanket `eps_finite` condition; write `require e : finite(eps)` for one). `finite(eps)`, `isnan(eps)`, `isinf(eps)` test it |
| `f32(eps)` | `(FloatV.hostF32 d.eps).toReal`: the value of the `float32` Triton passes for `eps` (nearest even; an overflow is not finite, so a comparison using it fails there) |
| `idx_t == i64`, `idx_t != f32` | `d.idx_t = DType.i64`: a `dtype` param compared with a dtype name |
| `real(e)`, `int(e)`, `nat(e)` | the number as a real, an integer, a natural number (`nat` is `Int.toNat`) |
| `cvt(f32, e)` for an integer `e` | `(FloatV.ofRat ((e : ℤ) : ℚ) : F32)`: the nearest `float32` to the integer, round to nearest even (what `.to(tl.float32)` of an integer gives); the test rounds exactly (no double rounding) |
| `specnorm(A, m, n)` | `specNorm m n (A d ...)`: the spectral norm of the `m × n` matrix `A(a, b)`, a def of `nat` arguments returning a `real`, named alone or applied to its leading arguments (`specnorm(kmat(n, hv, t), K, cl)`; the last two are the row and column). The claim defines `colNorm` and `specNorm` once: `specNorm m n A = sInf {c | 0 ≤ c ∧ ∀ x, colNorm m (fun a => ∑ b ∈ range n, A a b * x b) ≤ c * colNorm n x}`. If `A` reads floats, `A`'s finiteness holds over the `m × n` entries. The test evaluates the largest singular value (`np.linalg.norm(A, 2)`) |
| `"swish"` (a string) | in `python (ACTIVATION = if swish then "swish" else "sigmoid")` or as a launch argument: the string a `tl.constexpr` takes, one translator signature per value; a `bool` param that only selects it is a dispatcher argument (`Inst.swish`) |
| `wrap(i32, x)` | the `int32` with `x`'s low 32 bits, two's complement (`Int.bmod x (2^32)`: what `.to(tl.int32)` of a wider integer gives); `wrap(u8, x)` is `x % 2^8` |

### What the host passes: Python floats, Python ints, dtypes

| Param | `Inst` field | Passed to the kernel as | Conditions generated |
|---|---|---|---|
| `eps : double` | `eps : F64` | `FloatV.hostF32 d.eps`: Triton passes a Python `float` as a `float32` (translator spec `f32`) | none (used as a number, it must be finite there) |
| `T : pyint` | `T : ℤ` | an `int32` (`IntV.ofInt`) when `-2^31 ≤ T < 2^31`, else an `int64`: the model's argument is `Sum.inl` / `Sum.inr` of it, and the translator makes one signature per width | `T_pyint`: `-2^63 ≤ T < 2^63` |
| `S : sint32`, `W : sint64` | `ℤ` | `IntV.ofInt` at that width | `S_sint32`, `W_sint64`: the range of the width |
| `idx_t : dtype {i32, i64}` | `idx_t : DType` | nothing by itself: it is the dtype of the tensors that name it (`Buf idx_t`), and a `tl.constexpr` dtype if the launch passes it; the translator makes one signature per listed dtype (all tensors naming one param take the same one), and the dispatcher takes `{dt_idx_t : DType}` | `idx_t_dtype`: it is one of the list |

*Triton's rule for a Python `int`* (Triton 3.8.0, `triton/runtime/jit.py` `mangle_type`, which calls the native
`native_specialize_impl`): `-2^31 ≤ v < 2^31` is `i32`, `2^31 ≤ v < 2^63` and `-2^63 ≤ v < -2^31` are `i64`, `2^63 ≤ v < 2^64`
is `u64` (not covered: `T_pyint` excludes it), anything else is an error. The value `1` also gets a constexpr
specialization (a kernel without `do_not_specialize` is compiled for `T = 1` as a constant; the same program, which
the model covers), and a multiple of 16 an alignment attribute (not a semantic difference).

A tensor of a `dtype` param: `tensor idx : idx_t[n] in`. Its elements read as integers (`idx[i]`, an `int`) when
every listed dtype is an integer dtype, and as reals (finite elements only, as for a float dtype) when every one is
a float dtype; a list that mixes them (or `i1`) is rejected for a tensor. Two elements of the same dtype param
compare with `identical(x, y)` (bit for bit); `==` of two float elements of a dtype param, `cvt`, `fadd`, ... are not
available on them. A test of the dtype is `idx_t == i64`. The generated claim defines the readers for each such
param (`idx_tInt`, or `idx_tReal` and `idx_tFin`).

### Elements

| Dtype | An element is | As a number |
|---|---|---|
| `f16`, `bf16`, `f32`, `f64`, `f8e5`, `f8e4nv` | a float of that format (`FloatV`) | its exact value, a `real` (finite only: see below) |
| `i8`, `i16`, `i32`, `i64` | a signed integer (`IntV`) | its value, an `int`, `-2^(w-1)` to `2^(w-1) - 1` |
| `u8`, `u16`, `u32`, `u64` | an unsigned integer | its value, an `int`, `0` to `2^w - 1` |
| `i1` | a `bool` (a byte, `true` when non-zero) | a condition; `1` or `0` as a number |

An index is a `nat`: write `t[nat(r - 1)]` for an index computed as an `int`.

### Floats

| Syntax | Meaning |
|---|---|
| `x == y` (two float elements) | equal up to NaN payload (`FloatV.NaNEq`): same bits, or both NaN; `+0 ≠ -0` |
| `identical(x, y)` | the same bits (NaN payload included) |
| `x == -inf`, `x == inf` | that infinity |
| `finite(x)`, `isnan(x)`, `isinf(x)` | the element's class |
| `fadd(x, y)`, `fsub`, `fmul`, `fdiv`, `ffma(x, y, z)`, `fneg(x)` | the IEEE operation in the elements' format, round to nearest even |
| `cvt(f16, x)` | the conversion, round to nearest even |
| `lit(bf16, 0)` | the number rounded to that format (`+0` here) |
| `maxval(f16)` | the format's largest finite value (`65504`) |
| `liftmag(f16, x)` | the magnitude a tensor core aligns `x` by (`Device.liftMag`: `\|x\|`, or the smallest normal magnitude for a subnormal, `0` for `0`); for `tl.dot` tolerances |
| a float element in arithmetic | its exact value (`FloatV.toReal`) |

**The finiteness rule.** The exact value of a NaN or an infinity is meaningless (Lean's `toReal`
gives an arbitrary number for them), so a comparison that uses a float element as a number holds
**only where that element is finite**: `|y[i] - r| <= t` means `finite(y[i]) and |y[i] - r| <= t`.
Elements under a `sum`/`max`/`min` must be finite over its range; in `if c then a else b`, only
those of the branch taken; a `def` of type `real` carries its own requirement (`<def>_ok` in the
Lean), which every comparison using it includes. So `y[i] <= 3` is false for a NaN, and a spec
cannot be satisfied by a NaN that happens to read as `0`. To state something about non-finite
elements, use `finite`, `isnan`, `== inf`, `==` between elements.

## Batch 2 constructs

| Construct | Syntax | Lean meaning (`Claim.lean`) | Test (`evalnp`) |
|---|---|---|---|
| **device facts** | `device.relDot16(K)`, `device.absDot16(K)`, `device.stepRel(K)`, `device.stepAbs(K)`, `device.u(f16)`, `device.eta(f16)`, `device.rhoChunk8` (also `sigmaChunk8`, `alphaChunk8`, `kappaChunk8`, `rhoLossChunk8`, and the same five with `Chunk16`), `device.relChunk16(K)`, `device.absChunk16(K)`, `device.e8m0Dom(b)`, `device.scaledDomBF16(x)` | the `TVA.Device` definition as a real: `((Device.relDot16 K : ℚ) : ℝ)`; `stepRel`/`stepAbs` are `DotLoop.stepRel Device.relDot16 K` / `DotLoop.stepAbs Device.absDot16 K`; `u`/`eta` are `Format.<fmt>.u/eta` (`eta(f16)` is `2^-25`); `e8m0Dom(b)` is `Device.e8m0Dom b`; `scaledDomBF16(x)` is `∃ q : ℚ, (q : ℝ) = x ∧ Device.scaledDomBF16 q` (`x` is a rational) | the same numbers in float64 |
| **float literal launch argument** | `launch k(..., 1.0, ...)` | a runtime scalar parameter gets `FloatV.hostF32 (FloatV.ofPat 0x3FF0...)` (the Python float as a `float32`, translator spec `f32`); a `tl.constexpr` parameter gets that fixed value (`= 1.0`) | `float(1.0)` |
| **bool literal / constexpr selectors** | `launch k(..., False, ...)`; `if cd == f8e4nv then True else False` (a constexpr that follows a dtype param or a condition) | a fixed constexpr; one translator signature per value of the selector | the value |
| **tdesc** | `tdesc(t, block=[BM, D])` (`, padding=nan`) | the host's `TensorDescriptor`: `⟨d.t.ptr 0, [shape], [strides], [block], .zero⟩ : TensorDesc .<dtype>` with the tensor's shape and strides, and the generated condition `<t>_desc : TensorDesc.Valid ...`. The translator signature is `desc <dtype> [block]` (block entries: numbers, params passed to the kernel, `+ - * //`) | `TensorDescriptor(view, shape, strides, block)` |
| **dtype params, int and float mixed** | `param dt : dtype {f32, i32}` | a tensor of it has elements read as reals (floats: the exact value; integers: their value) with the finiteness guard (`dtReal`, `dtFin`); `bits(x)`, `identical`, `finite` work on them | the instance's dtype |
| **float dtype params as targets** | `cvt(cd, x)`, `cvtsat(cd, x)`, `fadd/fsub/fmul/fdiv/ffma/fneg`, `flt/fle/feq` on elements of a float-only dtype param; `cvt(f32, x)` of such an element | generated helpers `<p>Cvt`, `<p>CvtSat`, `<p>Add`, ..., `<p>To<Fmt>`: a match on the dtype | the instance's dtype |
| **`cvtsat`** | `cvtsat(f8e4nv, x)` | `FloatV.cvtSat .rn x` (saturating: beyond the range and `±∞` give `±maxVal`) | clip to the format's largest value |
| **correlated dtypes** | `only (kd, cd) in {(bf16, bf16), (bf16, f8e4nv)}` | the condition `dtypes`; the translator makes only those signatures | the instance must list one |
| **IEEE comparisons** | `flt(x, y)`, `fle`, `fgt`, `fge`, `feq` (float elements of one dtype, either may be `inf` / `-inf`) | `FloatV.lt x y = true`, `FloatV.le`, `FloatV.eq` (ordered: false when a NaN is involved; `-0 = +0`; infinities compare) | numpy `<` `<=` `==` |
| **infinity elements** | `lit(f32, -inf)`, `lit(bf16, inf)` | `(FloatV.negInf : F32)` | `-inf` |
| **recursive def** | `def f(n : nat, ...) : T := if n == 0 then A else B` with `f(n - 1)` in `B` | structural: `match n with \| 0 => A \| n' + 1 => B` (`n` in `B` is `n' + 1`, `f(n - 1)` is `f n'`); `f_ok` likewise | scalar arguments: lazy; arrays: once per distinct argument tuple |
| **filtered reductions** | `sum(k < n where φ: e)`, `prod`, `max`, `min` (also `k in a..b where φ`) | `∑ k ∈ (Finset.range n).filter (fun k => φ), e`; `max`/`min`: `⨆ k_ : {k : Nat // k < n ∧ φ}, e` (`0` when empty, like the other `max`) | a mask |
| **function-valued binders** | `exists C : nat -> real: φ`, a def argument `C : nat -> real`, `C(e)` | `∃ C : ℕ → ℝ, φ`; `C e` | `NOT TESTED` |
| **block shapes by param** | `blocks if BINS == 0 then [[B]] else [[B], [BINS]]` | `def blockShapes d := if ... then ... else ...` | not used |
| **fp4 / bit patterns** | `bits(x)` (the bit pattern of an element, a `nat`), `fval(e2m1, n)`, `ffin(e4m3, n)`, `2^e` with an integer `e` | `x.bits.toNat`; `((Format.e2m1.toRat n : ℚ) : ℝ)`; `Format.e4m3.isFinite n = true`; `(2 : ℝ) ^ (e : ℤ)` | decoding in numpy |
| **Philox** | `rand(seed, j)` (`seed` an `int`, `j` a `nat`): an `f32` element | the generated `randF32 seed j`: Philox 4x32-10, the counter `(j, 0, 0, 0)`, the key `(seed mod 2^32, (seed mod 2^64) / 2^32)`, the first word made non-negative, rounded to `float32` and multiplied by `Philox.scale32` (one IEEE product) | numpy `uint64` |
| **correlated launch variants** | `if c then some(t) else none`, `python (K = if c then True else False)`, a bool param passed as a constexpr, `if not c ...` | one selector per condition (a bool param by its name, `not c` swaps the values, a dtype test `p == i64` by the dtype); the translator makes one signature per selector value | the value |
| **`forall x in real` / `exists x in int`** | `forall X in real: X <= H -> (forall t < n: s_t <= X) -> concl(X)` | `∀ X : ℝ, ...` | premises give an interval of `X`, the conclusion another (linear in `X`): contained, or not |

**Reading a double**: see "Expressions" (`eps`). **Bool constexprs**: every `bool` param passed to the kernel (as an argument) is a `tl.constexpr`: Triton compiles one program per value, so the translator makes one signature per value (`= True` / `= False`) and the dispatcher matches on it; int constexprs stay symbolic. **Lean keywords**: a tensor or param named like a Lean keyword (`do`, `at`, ...) is `do_` in the claim. **`param p : T when c`**: the conditions generated for `p` hold only when `c` does.

Generated-text changes of this batch (an old spec regenerates differently): no `<p>_finite` for a `double` (its uses are guarded); a `let` that uses a double or a float element gets a `<let>_ok`; the instance proofs use `Bool.false_eq_true, ↓reduceIte` (a shape with an `if`), `tl.py.floordiv, Int.fdiv_eq_ediv` (the `translated` proof), `decide +kernel` for a `forall` or a double or `pow2` in a `require` (and `pow2_small`), and every claim with instances sets the three linter options; `max`/`min` of a reduction is typed `real`; bool constexprs choose a signature (the dispatcher matches on `Bool`).

## What each construct means

The generated `Claim.lean`, section by section (`claims/*/Claim.lean` are complete instances):

| Spec | `Claim.lean` |
|---|---|
| `param`s, `tensor`s | `structure Inst`: one field per param (`Nat`, `ℤ`, a float, `F64` for a `double`, `DType` for a `dtype`), one `Buf <dtype>` per tensor (`Buf idx_t` for a tensor of a `dtype` param) |
| a tensor's view | `def <t>Idx (d) (i0 ...) : Nat` (`Σ i_k * stride_k`), `def <t>Elems (d) : Set Nat` |
| `let`, `def` | `def <name> (d : Inst) [value functions] (args) : T`; `def <name>_ok` for a real def that needs finite elements |
| `require`s and the generated conditions | `structure Inst.ok (d : Inst) : Prop`, one field each |
| `launch` | `def model (d) : Kernel` (the model applied to the arguments: a `double` as `FloatV.hostF32 d.eps`, a `pyint` as `if -2^31 ≤ d.T ∧ d.T < 2^31 then Sum.inl (IntV.ofInt d.T) else Sum.inr (IntV.ofInt d.T)`, a dtype param as the named `(dt_<p> := d.<p>)`), `def blockShapes`, `def launch (d) : Launch` |
| storage validity, `assume`s | `def Pre (d) (init) : Prop := Valid ∧ ... ∧ ∃ values, reads ∧ Assumes d values` |
| `ensure`s, `writes`, the frame | `structure Ensures (d) (values) : Prop`; `def Post (d) (init fin) := ∃ values, reads ∧ Ensures d values ∧ frame` |
| | `def claim : TVA.Claim` |
| `instance`s | `def inst_<n> : Inst`, `theorem inst_<n>_ok`, `theorem claim_satisfiable` |

Tensor values enter `Pre` and `Post` as functions (`x : Nat → Nat → F32`) with the reads that pin
them: `∀ i0 i1, i0 < d.n_rows → i1 < d.n_cols → init.read .f32 (d.x.ptr (xIdx d i0 i1)).addr = some (x i0 i1)`.
An input's values are read from the initial memory, an output's from the final one (and an
`inout`'s initial values from the initial one, `t_init`).

## The test

`tva-spec test spec.tvs [--instance name] [--trials k] [--seed s]` (with `CUDA_VISIBLE_DEVICES`),
for each instance:

1. evaluates the `require`s (an instance they reject is reported as not covered);
2. allocates each tensor's storage (exactly its view, strides as declared, plus a guard of 64
   elements on each side, filled with a NaN sentinel), fills the inputs (`gen` or random), and
   checks the `assume`s on them;
3. launches the kernel directly, `kernel[grid](args...)`;
4. evaluates every `ensure` on the results and checks the frame bit for bit (guards, gaps between
   strided rows, inputs, unwritten elements); prints the first failing index, and for the
   comparisons, how much of its tolerance the tightest one used. The failing index lists the
   values of the variables bound at the failure, outermost first: `[1, 1, 0]` for
   `forall r, c: ... forall k < c: ...` is `r = 1, c = 1, k = 0`.

The evaluation is the Lean meaning computed with numpy (float64 for reals, exact integers).
`forall s in real` with premises and a conclusion linear in `s` (`P(s) -> Q(s)`, each an interval of `s`) is decided by containment; `exists x in int` is an interval of integers, or else a witness is searched in `[-8, 4096)` (found: true; not found: `NOT TESTED`). A very large instance is evaluated in chunks of the outermost `forall` so that no array exceeds `2^24` elements; a def of scalar arguments is evaluated once per argument tuple. `exists s in real` is decided when `s` enters linearly (`|A + B*s| <= T`: the set of `s` is an
interval, intersected over the clause), which covers "one common factor per row" specs;
`exists v in f32` the same way, with `c == cvt(f16, v)` read as "`v` lies in the interval that
rounds to `c`" (ties and `v`'s own format are approximated: a test, not the definition). Other
uses are reported `NOT TESTED`: `exists x in int` with no witness in the window, a function-valued quantifier, and `forall x in real` unless its body
does not depend on `x` or holds for every `x` as one interval of the kind above (so a bound like `forall X in real:
X <= H -> (...) -> |c - ref| <= tol(X)` is proved, not tested). A tensor passed `when c` is allocated always; the
test passes `None` when `c` is false (the launch's `if c then some(t) else none`) and expects every byte of it
unchanged. A `require` that uses `base(t)` is checked after the storages are allocated. The test also reports, per instance, each `if` branch and `->`
premise its data never exercised: a clause that passes only because its premise never held has
not been tested (a small instance may miss a branch by chance; the instances together should not).

## Handing a spec to a prover

`sandbox/make_task.py` makes the same Harbor task from a spec folder as from a fixed claim
(`sandbox/README.md`): give it the folder instead of a kernel name.

```
python3 sandbox/make_task.py claims/rejection_greedy_i32 --out <tasks> --runs <runs> [--harness ds ...]
```

writes `<tasks>/tva3-spec-rejection_greedy_i32/`: the claim is the `Claim.lean` that `tva-spec lean`
generates from `spec.tvs` (a `Claim.lean` already in the folder must be that file), the prover's
"Your claim" section is the spec itself with how to read it, and `claim.json` records the spec's
sha256. The prover proves `main` or `refute` as for any claim, and `tva-check` grades it. A spec
folder with `oracle/Proof.lean` (a proof of its claim, `import Claim`) can be run with `--oracle`
(`claims/vec_add_f32/oracle/`).

## Writing a spec (for an agent that writes a kernel)

1. **Params**: every argument of the kernel and every number the host chooses (grid sizes too).
   Integer runtime arguments are `int32` (Triton passes `int` arguments below `2^31` as `int32`)
   or `int64`, `sint32` / `sint64` when they may be negative, or `pyint` for a Python `int` whose width Triton
   picks by value (`T` of fla's kernels); `tl.constexpr` arguments are `const` (or `int` when negative values
   occur); a Python `float` argument is a `double`; a dtype the host chooses (an index table in `int32` or `int64`,
   the output dtype) is a `dtype {...}` param that the tensors name.
2. **Tensors**: each pointer argument, with the shape and strides of the view the kernel uses.
   Name the strides as params when the kernel takes them.
3. **Launch**: the arguments in the kernel's order; the grid as the host computes it; every block
   shape the source makes (`tl.arange`, tiles, accumulators).
4. **Modes**: a flag of the kernel (a boolean `tl.constexpr`, an optional pointer) is a `bool`
   param; cover every mode the host uses in one spec, with `when` and `if b then ... else ...`.
5. **Requires**: the conditions under which the kernel is correct that the tool does not generate:
   the sizes the kernel was written for (block size holds a row, `K % BLOCK_K == 0`, ...), and the
   integer ranges under which its `int32` index arithmetic does not wrap (look at every product of
   an index and a stride). A condition that real launches meet is better than a narrower one: a
   claim that excludes a real launch misses that launch's bugs.
6. **Assumes**: what the inputs must satisfy (indices in range, distinct slots, sorted offsets).
   Leave values free otherwise: NaN and infinities in float inputs are covered unless excluded.
7. **Ensures**: what each output holds, element by element. Exact (`==`, `identical`) where the
   kernel computes exactly (copies, integer arithmetic, a single IEEE operation); otherwise a
   bound against the exact real result, with a tolerance that the device facts can justify
   (`lean/TVA/Device`: `exp`, division, `tl.dot`, sums along a tree of depth `log2(BLOCK)`).
8. **Instances** for the host's real launches, and `tva-spec test` until it passes; then
   `tva-spec lean` and build the claim. A tolerance the test shows is used at more than ~50% is
   probably too tight to prove; one used at `1e-6` is probably too loose to be useful.

## Layout

```
spec/
  README.md            this file
  tvaspec/             the tool: syntax.py (parser), lean.py (the meaning), evalnp.py (evaluation),
                       gpu.py (the test), __main__.py (`python -m tvaspec lean|test`)
  tvaspec/translated.py  the spec's signature for the translator
  tests/constructs/    a spec using every construct (and source/noop.py, the kernel it launches), and
                       Meaning.lean: its Lean, checked by `rfl` against the tables above
  tests/instances/, tests/witness/, tests/witness_values/, tests/witness_sum/
                       small specs whose generated proofs `check.sh` builds (instance proofs, witnesses)
  tests/test_eval.py   the test's evaluation of the same constructs, against the same meaning
  check.sh             regenerate every committed spec (claims/, claims-false/) and compare, build
                       a few small claims, the construct checks (`GPU=<n>`: and their GPU tests)
```

## Batch 3

| Construct | Lean | Test |
|---|---|---|
| `host f : nat -> nat` | `Inst.f : Nat → Nat`; `f(e)` is `d.f e`; an instance gives `f := fun i => ([0, 5, 17] : List Nat).getD i 0` | the list, `0` beyond |
| `family f : dt[dims] for g < G via tab` | `Inst.f : Nat → Buf .dt`; `fIdx d g i1 .. : Nat`, `fElems d g : Set Nat`; `f_fits`, `f_table`, `<t>_f_disj` in `Inst.ok`; each member valid and its table entry in `Pre`; `f[g][i, j]` is the value function `f g i j` (pinned by the reads like a tensor's); an instance puts member `g` at `(slot + g) * 2^34` | each member its own storage with a guard; the table filled with `data_ptr()`s; every member checked unchanged |
| `specnorm(A, m, n)` | as above | `np.linalg.norm(A, 2)`, once per distinct argument tuple |
| `upyint` | the signatures `i32`, `i64`, `u64`; `Sum I32 (Sum I64 U64)`; `T_upyint : -2^63 ≤ T < 2^64` | the Python int |
| a string constexpr chosen by a bool | one signature per string (named by it); the bool is the dispatcher's last argument | the string |
| launch argument `if c then <tensor> else <int param>` | one sum-typed model argument `Sum (Ptr dt) I32` (`I64` for an `int64`/`sint64` param): the model gets `if c then Sum.inl (d.t.ptr 0) else Sum.inr (IntV.ofNat d.p)`; one translator signature per value of `c` (and per dtype of a tensor of a dtype param); a constexpr that follows `c` (the same bool param) agrees by the selector | the tensor, or the scalar |
| `real(e)`, `-1.0` and `1e-3` in `python (...)` | as above | as above |
| `cvt(f32, e)` of an integer | `FloatV.ofRat` | exact rounding |

Instance proofs: a `require` that uses `f32(p)` of a `double` param gets two lemmas per instance (`<inst>_<p>_f32_toReal`, `<inst>_<p>_f32_fin`: the exact value of the `float32` Triton passes, by `decide +kernel`); a `require` that calls a def about a `double` unfolds it and decides the finiteness; a `require` on `base(t)` of a tensor whose dtype is a param falls back to `simp` / `decide +kernel`; an `assume` that reads no tensor value is a plain `Assumes d` in `Pre` (no existential).

Evaluation: `exists v in f32` is now decided through `cvt` and `cvtsat` inside `identical`, through `fmul`/`fadd`/`fsub` with the variable (the operation's own rounding to the format is not applied: a test), and pinned by an equation (`f32(p) == P`); a function the variable cannot be an argument of (`cdiv(n, E)`) falls back to the witness search. `writes ... if exists p < m: ...` evaluates its binders as the evaluator binds variables.

More of batch 3 (from the ports): a quantifier's bound may use the binders before it (`forall n < N, t < nch(n): ...`); `base(f[g])` is member `g`'s base address (`require a16 : forall g < G: base(f[g]) % 16 == 0`); `translate ttir BLOCK_K = 32, SLICE_NUM = 2` gives `ttir_check.py` the values of symbolic constexprs (written to each signature's `ttir`); an instance's storages are `2^34` bytes apart, or `2^k` apart (the least `k` that holds its largest storage); the index proofs unfold the `let`s a shape uses and, with `host` functions or families, `List.getD` (a family's member variable is cased with `interval_cases`); the `translated` proof gets `set_option maxHeartbeats 8000000` with more than 24 signatures; a `require` with a big operator is decided by the kernel; a nat/int/prop def with an `if` on a def or a quantifier is `noncomputable`. The test prints the ratio "tightest bound used" only over the elements the clause tested (premises, `if` branches and bound variables' ranges mask it; the comparisons inside a premise or an `if` condition are not tested bounds and do not count), and a clause that holds with a ratio above 1 is reported `INCONSISTENT` and fails. `np`, `rng` and `shape` cannot be names in a spec with `gen`.

Batch 4: a `tdesc(t, block=[...])` of a tensor whose dtype is a `dtype` param is one signature per listed dtype (the descriptor `TensorDesc dt_<p>`, in the claim `(… : TensorDesc d.<p>)`); `translate ttir K = <expr>` may be an expression of the signature's selectors, `translate ttir ELEM_PER_BYTE_B = if bdt == u8 then 2 else 1` (a `dtype` param is the dtype the signature fixes, a `bool` param true/false; `==`, `!=`, `and`, `or`, `not`, `if`), evaluated per signature into `translate.json`; `instance name {...} notest` (see the statement table); `witness <instance>` (statement table); the evaluator evaluates a recursive scalar def once per argument tuple (`tol(i, j, t - 1)` twice is one evaluation). The translator's reshape size proof tries `simp [Shape.dim]` and `decide` after the permuted-tensor case (only a proof term; a reshape of a `Tensor.permute` term). Pinned in `tests/witness` (built by `check.sh`) and `tests/test_eval.py`.

Batch 4: `param BSD : const {16, 32, 64, 128}` is a `tl.constexpr` from a finite set: `Inst.BSD : Nat`, the generated condition `BSD_const` (it is one of the listed), one translator signature per value (the dispatcher matches on the literal), so `ttir_check.py` sees a concrete value. A launch argument `if c then <tensor> else <tensor | f[e]>` of two different pointee types is `Sum (Ptr dt1) (Ptr dt2)` (`if c then Sum.inl (d.t.ptr 0) else Sum.inr (d.u.ptr 0)`), one signature per value of `c`.

`exists Y : nat -> nat -> f32` (any number of `nat ->`, then `real`, `int`, `nat` or a float dtype) is `∃ Y : ℕ → ℕ → F32, ...`; `Y(a, b)` is an element of that format (finiteness guards as for a tensor's), and a def may take such a function (`def f(Y : nat->nat->f32, k : nat)`). The test reports it `NOT TESTED`.

### Reserved names (hygiene)

The generated Lean binds `d`, `init`, `fin`, the set variable `e` (the `writes` sets and `pow2`), `z` (the frame), the index variables `i0 ..`/`j0 ..`/`h0 ..`, `q_dev`, and `<k>_` for a `max`/`min` binder `k`. A name the spec chooses must not capture, or be captured by, one of them, so **`tva-spec` rejects, with an error, a spec that uses** as a bound variable, `let`, `def`, def argument, tensor or `host` function: `d`, `init`, `fin`, `q_dev`, `Nat`, `Int`, `Fin`, `Finset`, `Real`, `Set`, `Bool`, `Prop`, `Type`, `Sort`, `Sum`, `True`, `False`, `Mem`, `Inst`, `Buf`, `abs`, `id`, `max`, `min`; `i0`/`j2`/`h1` (a letter `i`, `j` or `h` and digits); any name ending in `_init`; Lean's keywords (except a tensor or param, which is renamed `do_`); `colNorm` and `specNorm` when `specnorm` is used. A **bound variable** may not end in `_` nor be a name whose `<name>_` is a tensor or def. **`e`** is rejected as a bound variable, def or tensor name inside a `writes` clause or a `pow2` argument (and as a tensor/def name in a spec that has either); **`z`** as a tensor name when the spec has `writes`. A param is exempt (always `d.<name>`).

With more than 32 signatures (the largest committed spec has 32; `TVASPEC_MANY_SIGNATURES` lowers the limit for tests), the `translated` instance proof unfolds the dispatcher first (`dsimp only [inst, <dispatcher>_ok]`, then `norm_num` with the `gen_<sig>_ok`; one `norm_num` with every `gen_<sig>_ok` exceeds the whnf heartbeat limit, which `maxHeartbeats` does not lift), and the translation section gets, for each signature, `theorem <dispatcher>_eq_gen_<sig> ... : <dispatcher> args = gen_<sig> args := rfl` (the dispatcher at that signature's selector values; for the model and for `_ok`), so a proof about one instance rewrites with the lemma instead of unfolding a `match` over every signature. `check.sh` builds `tests/instances` with the limit at 0.

Batch 5. (3) A shape or stride with an `if` on an ordering of literal params (`tensor wko : i64[if sw > 0 then NW else 0]`): the index proofs add `Nat.reduceGT`, `Nat.reduceLT` and the `Int` ones to their `simp only`, so the `if` on the instance's numerals is decided before `omega` (a flag `if varlen then ...` needed nothing). (4) A negative integer literal as a launch argument (`-1`) is a fixed argument of the model call, as `0` is (`= -1` in the signature). (5) `translate facts SLICE_NUM >= 2` (kernel parameter names, positive integer bounds) keeps a constexpr symbolic under a fact: a launch argument `if S == 1 then 1 else S` gives two signatures, one with the constant `1` (a literal row of the dispatcher) and one with `SLICE_NUM` symbolic, the translation assuming `2 <= SLICE_NUM`; the dispatcher's row is the pattern `SLICE_NUM + 2`, so exactly the launches with `S >= 2` reach it and the model is called with the real `S`; `translate ttir SLICE_NUM = 2` is the value `ttir_check.py` samples. A plain param passed as a constexpr (`S`) under a fact is one symbolic signature. (6) An instance gives a host function by a formula, `tIdx = (i => i)`, `tIdx = identity` or `tIdx = (i => 2 * i // 2 + M)`: numbers, the variable, the instance's integer params, `+ * // %` (`-` for an integer function) and `min`/`max`; the instance's field is `fun i => <body>` (no list, so no length limit on the proof), the evaluator and a `gen` hint (`tIdx[:M]`) evaluate the body.

Batch 6 (witness). `witness <instance> unfold` (more `simp` alternatives for the `assume`s, after the plain ones: the spec's defs, then also the float formats' limits), `witness <instance> [unfold] { tensor = value, ... }` (a memory of given element values, proved in the claim: `wMem`; a family's table filled with its members' base addresses), and the generated lemma `testMem_read` of the all-zero witness keeps its name (an oracle proof names its own lemma otherwise, e.g. `oracleMem_read`). Pinned in `tests/witness_values` (built by `check.sh`) and `tests/test_eval.py`. A spec whose zero memory leaves goals that need case splits over large ranges or a closed form of a real sum states no witness at zero; it can give values at a small instance (2026-12-15: `gelu_and_mul_sparse_bf16`, whose `RowOk` bounds a sum under a square root, has `witness setup_witness_1x2 unfold { x = [1, -1, 0, 0] }`; the `unfold` proof's last alternative writes the sums out, pinned in `tests/witness_sum`).
