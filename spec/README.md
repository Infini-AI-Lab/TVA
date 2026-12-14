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
`int64` param an integer argument of that width, each `const` / `bool` / `int` param a `tl.constexpr`, a literal a
fixed constexpr, `if b then some(t) else none` one signature with the pointer and one without; the Python call's
other arguments from `python (…)`), writes the translation into the claim (`namespace Translated.<ns>`, each loop body
its own definition), and the translator's input next to the spec (`translate.json`), which
`translate/ttir_check.py translate.json` checks against Triton's own TTIR. `Inst.ok` gets one more generated
condition, `translated`: the translation's range assumptions (each symbolic `tl.constexpr` integer fits the dtype
Triton builds it in; Triton rejects any other launch). The claim is about the model, and the compiler is trusted to
compile the kernel as the model says (`lean/TVA/Claim.lean`).

## Quick start

```
cd spec
python -m tvaspec lean examples/vec_add_f32/spec.tvs -o examples/vec_add_f32/Claim.lean
(cd ../lean && lake env lean ../spec/examples/vec_add_f32/Claim.lean)       # the claim builds
CUDA_VISIBLE_DEVICES=1 python -m tvaspec test examples/vec_add_f32/spec.tvs  # the kernel meets it
```

(`python` is `~/fpv/tva/.venv/bin/python`: numpy, torch, Triton 3.8.0.)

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

Its claim is proved equivalent to the hand-written `claims/vec_add_f32/Claim.lean`
(`examples/vec_add_f32/EquivProof.lean`): the 25-line spec means exactly what the 215-line claim
says.

## What the tool adds for you

The conditions that every kernel needs and authors forget are generated, each with its own name in
`Inst.ok` (so a prover can cite it and a reader can see it):

| Generated | From | Says |
|---|---|---|
| `<p>_int32`, `<p>_int64` | `param p : int32` | `p < 2^31` (`2^63`): the host passes it as that integer |
| `<t>_fits` | every `tensor` | the storage holds every element of the tensor's view |
| `<t>_inj` | a written tensor with explicit `strides` | distinct elements are distinct storage elements |
| `<t>_<u>_disj` | each written tensor `t`, every other `u` | `t`'s elements share no byte with `u`'s |
| `grid_x`, `grid_y`, `grid_z`, `grid_size` | `grid (...)` | CUDA's limits (`2^31`, `2^16`, fewer than `2^31` programs) |
| `blocks` | `blocks [...]` | every block shape is a power of two per dimension, at most `2^20` elements |
| the frame | `out` / `inout` / `writes` | every byte outside the elements the launch may write is unchanged |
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
| `param a, b : <type> "doc"` | what the host chooses: `int32`, `int64` (a runtime integer argument, `0 ≤ a < 2^31` / `2^63`), `const` (a `tl.constexpr`, a `Nat`), `int` (a `tl.constexpr` that may be negative, an `ℤ`), `nat` (a number that is not an argument, e.g. the grid size or a tensor's length), `bool` (a flag: a boolean `tl.constexpr`, or whether an optional argument is passed; a condition in expressions; `true`/`false` in an `instance`), or a float dtype (`f32`, ...: a float scalar argument) |
| `tensor t : <dtype>[d0, d1, ...] strides [s0, s1, ...] <role> [when b] "doc"` | a tensor argument: its dtype, shape, strides in elements (default: contiguous, row-major), and role: `in` (read), `out` (written at every element of the view), `inout` (read, and written at some or all elements: an output written only in places, whose other elements keep their initial value `init(t[i])`, is `inout`), `extra` (passed only to the Python call, e.g. a pointer the covered launches never read: allocated by the test, not part of the claim). `when b` (an input, `b` a `bool` param): the tensor is passed only when `b` holds, and every statement about it (its storage, its values) holds under `b`. A shape `[]` is a scalar (one element) |
| `launch k(args...) grid (gx[, gy[, gz]]) blocks [[...], ...] [python (...)] [fusion = false] [num_warps = 8 ...]` | the kernel `k` and its arguments (a tensor passes a pointer to its storage's element `0`; `some(t)` / `none` for a model argument of type `Option (Ptr _)`, or `if b then some(t) else none` with `b` a `bool` param; an `int32`/`int64` param its integer; a `const` its number; a literal like `128` that number), the grid, the source's block shapes (`blocks []` for a kernel with no block value; `[]` inside the list is the scalar shape), and launch options passed to the GPU test (`num_warps = 8`, or a string: `ACTIVATION = ""`; `fusion` is `enable_fp_fusion`, default `true`). `python (a, b, None, MODE = False)` gives the Python kernel's arguments when they differ from the model's (extra pointers the model does not read, `None`, `True`/`False`, strings, keywords) |
| `let n := e "doc"` | a named quantity of the instance (a number or a proposition) |
| `def f(a : nat, b : real) : real := e "doc"` | a helper: `nat`, `int`, `real` or `prop`, which may read tensor elements |
| `require name : φ "doc"` | a condition on the instance (`Inst.ok`): no tensor element may appear |
| `assume name : φ "doc"` | a condition on the inputs' initial values (`Pre`) |
| `ensure name : φ "doc"` | what the launch leaves (`Post`): inputs are their initial values, outputs their final ones (`init(t[i])` for an `inout`'s initial value) |
| `writes t[i, j] for b0 < n0, b1 < n1 if φ "doc"` | for an output written at some elements only (a scatter): the elements it may write; every other element of its storage is unchanged |
| `instance name { a = 1, b = 2 } "doc"` | a covered launch: tested on the GPU, proved covered in Lean |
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
| `sum(k < n: e)` | `∑ k ∈ Finset.range n, e` (the parentheses are required) |
| `max(k < n: e)`, `min(k < n: e)` | `⨆ k : Fin n, e` / `⨅` (`0` for `n = 0`) |
| `if c then a else b` | `if c then a else b` |
| `forall i < n, j < m: φ` | `∀ i, i < n → ∀ j, j < m → φ` |
| `exists k < n: φ`, `exists s in real: φ`, `exists v in f32: φ` | `∃ k, k < n ∧ φ`, `∃ s : ℝ, φ`, `∃ v : F32, φ` (any value of the format, NaN and infinities included) |
| `and`, `or`, `not`, `->`, `<->` (or `∧ ∨ ¬ → ↔`) | the connectives; `forall`/`exists` extend as far right as possible |
| `a <= b < c` | `a ≤ b ∧ b < c` |
| `t[i, j]` | the element (`Nat` indices) |
| `init(t[i])` | an `inout` tensor's initial element |
| `pow2(n)` | `∃ e, n = 2 ^ e` |
| `wrap(i32, x)` | the `int32` with `x`'s low 32 bits, two's complement (`Int.bmod x (2^32)`: what `.to(tl.int32)` of a wider integer gives); `wrap(u8, x)` is `x % 2^8` |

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

## What each construct means

The generated `Claim.lean`, section by section (`examples/*/Claim.lean` are complete instances):

| Spec | `Claim.lean` |
|---|---|
| `param`s, `tensor`s | `structure Inst`: one field per param (`Nat`, `ℤ` or a float), one `Buf <dtype>` per tensor |
| a tensor's view | `def <t>Idx (d) (i0 ...) : Nat` (`Σ i_k * stride_k`), `def <t>Elems (d) : Set Nat` |
| `let`, `def` | `def <name> (d : Inst) [value functions] (args) : T`; `def <name>_ok` for a real def that needs finite elements |
| `require`s and the generated conditions | `structure Inst.ok (d : Inst) : Prop`, one field each |
| `launch` | `def model (d) : Kernel` (the model applied to the arguments), `def blockShapes`, `def launch (d) : Launch` |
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
`exists s in real` is decided when `s` enters linearly (`|A + B*s| <= T`: the set of `s` is an
interval, intersected over the clause), which covers "one common factor per row" specs;
`exists v in f32` the same way, with `c == cvt(f16, v)` read as "`v` lies in the interval that
rounds to `c`" (ties and `v`'s own format are approximated: a test, not the definition). Other
uses are reported `NOT TESTED`. The test also reports, per instance, each `if` branch and `->`
premise its data never exercised: a clause that passes only because its premise never held has
not been tested (a small instance may miss a branch by chance; the instances together should not).

## Handing a spec to a prover

`sandbox/make_task.py` makes the same Harbor task from a spec folder as from a fixed claim
(`sandbox/README.md`): give it the folder instead of a kernel name.

```
python3 sandbox/make_task.py spec/examples/rejection_greedy_i32 --out <tasks> --runs <runs> [--harness ds ...]
```

writes `<tasks>/tva3-spec-rejection_greedy_i32/`: the claim is the `Claim.lean` that `tva-spec lean`
generates from `spec.tvs` (a `Claim.lean` already in the folder must be that file), the prover's
"Your claim" section is the spec itself with how to read it, and `claim.json` records the spec's
sha256. The prover proves `main` or `refute` as for any claim, and `tva-check` grades it. A spec
folder with `oracle/Proof.lean` (a proof of its claim, `import Claim`) can be run with `--oracle`
(`examples/vec_add_f32/oracle/`: the hand-written claim, its oracle proof and the equivalence).

## Writing a spec (for an agent that writes a kernel)

1. **Params**: every argument of the kernel and every number the host chooses (grid sizes too).
   Integer runtime arguments are `int32` (Triton passes `int` arguments below `2^31` as `int32`)
   or `int64`; `tl.constexpr` arguments are `const` (or `int` when negative values occur).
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
  examples/<k>/        spec.tvs, source/, the generated Claim.lean and translate.json
  tvaspec/translated.py  the spec's signature for the translator
  equiv/               assemble.py and Common.lean: proofs that a spec's claim equals a
                       hand-written claim (examples/<k>/EquivProof.lean)
  tests/constructs/    a spec using every construct, and Meaning.lean: its Lean, checked by `rfl`
                       against the tables above
  tests/test_eval.py   the test's evaluation of the same constructs, against the same meaning
  check.sh             regenerate and build every example, the equivalences, the construct
                       checks (`GPU=<n>`: and the GPU tests)
```
