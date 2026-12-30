# The translator's structure

`tvatrans` maps a `@triton.jit` kernel to a Lean model written in a small Triton DSL. The translation is
structural: each layer below is closed and checked on its own.

## 1. The DSL (`tvatrans/dsl.py`, `DSL.md`)

The Lean constructs a model may use: 146 names (`tl.load`, `tl.dot_add`, `tl.reshape_any`, `Tensor.broadcastTo`,
`IntV.ofInt`, ...), grouped by role. `dsl_check.py` checks that each exists in the library and writes `DSL.md`
(its Lean type and its docstring, which cites the Triton source it models). The registry is closed twice:

- **terms** (`tvatrans/term.py`): `App(fn, *args)` is the only way the translator builds an application, and it
  refuses an `fn` the registry lacks;
- **lines**: every emitted line is scanned for library names when it is made (`Out.check_dsl`).

## 1b. Sources

A kernel's file and the files it imports: `Translator(source, resolve=..., aliases=...)` loads each imported source
file into its own namespace (Python's rule: a helper sees its own module's names), and `aliases` names packages that
re-export triton (vLLM's `vllm.triton_utils.tl`). A kernel reads only `tl.constexpr(..)` globals (and dtypes, modules,
jit functions): a plain `X = 2` is rejected outside a parameter default, as Triton's `global_lookup` does.

## 1c. Faithfulness details found on vLLM/SGLang (2026-12-29)

- **Binder hygiene.** A helper's body is inlined into the caller's `do` block. Each inlined call is a frame
  (`bname`): a helper local whose name another frame already bound gets a fresh name (`a_1`), so it cannot
  capture the kernel's binder or an earlier call's pending value (`h(v) - h(v + 1)`). The kernel keeps its own
  names, and `unrename` gives a fresh name its source name back wherever that captures nothing. A tuple
  assignment binds a value that reads an earlier target's binder to a temporary first (`a, b = b, a`). DSL names
  (`bc`, `tl`, `ctx`, type names) used as source names get a prime.
- **Annotated assignments.** `x: T = e` with a non-constexpr annotation evaluates `e` twice, as Triton's
  `visit_AnnAssign` → `visit_Assign` does (an atomic there runs twice). A constexpr cannot be re-bound.
- **Trivial loops.** A `range` with constant bounds and 0 or 1 trip is removed or inlined (`trivial_loop`), as
  make_ttir's canonicaliser does before the dot-add combine; the loop is still translated once, unused, for
  `visit_For`'s checks. The TTIR check treats such `scf.for`s the same way.
- **Memory-op shapes.** A load takes the common shape of pointers, mask and `other`; a store or atomic rejects a
  value or mask larger than its pointers; `atomic_cas` takes `cmp`/`val` with no broadcast or conversion.
- **Symbolic `tl.static_range` bounds** (2026-12-29): `tl.staticRange` (Loop.lean), the body translated once for
  every copy, under the conditions README.md lists (else rejected); the body is translated a second time with the
  names an earlier copy leaves bound, and the two texts must be equal. `ttir_check.py` unrolls such a translation
  at each value set (`sym` results).
- **Rejected as Triton rejects:** empty or non-power-of-2 `arange`, non-boolean masks and `while` conditions,
  int32 → pointer casts, `tl.full` constants outside int64/uint64, unknown cache modifiers and eviction
  policies, incompatible broadcast dimensions, reading a non-constexpr global.

Open: Triton specialises an integer argument equal to 1 as a constant; a loop bound that becomes constant then
may be inlined and enable a dot-add fold that the model (a runtime bound) does not make.

## 2. Rules (`RULES.md`)

One handler per Triton construct: `tl_*` for a Triton function (bound with Triton's own signature, every argument
either modelled or rejected), `ev_*`/`exec_*` for Python syntax (`code_generator.visit_*`). Each mirrors the
front end's checks: what Triton rejects, the translator rejects (`Triton rejects ...`). `rule_check.py` runs the
rule tests (`rule_tests/`) with the translator instrumented and writes `RULES.md`: per rule, its Triton signature,
the tests that exercise it, the rejections it mirrors and the negative tests that hit them.

## 3. Statements (`tvatrans/stmt.py`)

A model's `do` block is a list of `Line`s, each a kind with fields, its nesting its indentation: `let`/`bind`/`act`/
`pure` statements (name, type, term), `if`/`else` (condition, the names an `if` binds), `for` (the range term,
induction variable and type, carried pattern, names and types, source line), `while`/`while_body`/`while_end`. A line
prints as its text; its fields are what everything after translation reads. A block's last statement is marked
`tail` (printed without `let name ←`, its value the block's).

## 4. Passes: Triton's own rewrites, then naming

Run on the statements after a kernel is translated:

- `fuse_muls`: LLVM's contraction of `a * b + c` (`tl.mul_add` or `tl.addc`, per addition);
- `combine_dots`: Triton's `CombineDotAddPattern` (`add(dot(a, b, 0), c)` -> `tl.dot_add`, rebuilt at the addition);
  a dot added to on some paths only is refused (the fold depends on Triton's canonicaliser);
- `pieces.lift_kernel`: each loop body becomes its own definition (`<def>_L<line>`), taking the names it uses from
  the scope the statements bind (lambda lifting). `pieces_check.py` proves, per claim signature, that the lifted
  model equals the inline one by `rfl`.

## 5. Checks and gates

| check | what it guarantees |
|---|---|
| `dsl_check.py` | every construct a translation uses is registered and exists in Lean |
| `rule_check.py` | every rule is exercised; positive tests match TTIR and elaborate; negative tests are rejected |
| `ttir_check.py` | a translation's events (memory, conversions, rounding float ops, reductions and scans with axis and shape, dots with their input precision, loops) equal Triton's TTIR, or differ only by named moves of pure operations: within the same memory events, or across memory events but never across a loop boundary. Unreachable TTIR blocks (code after an early `return`) have no events; a conversion of a constant is optional on either side (Triton folds it) |
| `pieces_check.py` | per claim signature: the model with loop bodies as pieces is the inline model, by `rfl` |
| `golden.py` | refactoring gate: every translation (claims, rule tests, TritonBench-G) byte for byte |
| `spec/check.sh` (first part) | the claims regenerate byte for byte |

TritonBench-G (`tva-runs/tritonbench`): `tools/ttir_sweep.sh G` compares each kernel with its TTIR,
`tools/tb_lean.py` elaborates each accepted model in Lean (pieces = inline by `rfl`), and `tools/conformance.py`
gives every kernel one verdict; DIFFERS, UNSOUND-ACCEPT, CRASH and ILL-TYPED must be 0.

Rule tests are positive (TTIR match + Lean elaboration), negative (Triton and the translator both reject) or
`unmodelled` (Triton accepts, the translator refuses with its reason: a deliberate coverage gap).
