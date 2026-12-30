# tvatrans: a static translator from Triton source to TVA's model

A claim's model (`Claim.lean`, `def <kernel> … : Kernel where body ctx := do …`) is the kernel's source in
TVA's `tl.*` vocabulary (docs/SEMANTICS.md). Written by hand, it is a transcription a reader has to trust or
check line by line. `tvatrans` writes it by machine: an abstract interpreter of the `@triton.jit` function's
Python source that does what Triton 3.8.0's front end does (`code_generator.py`, `semantic.py`) and emits, for
each operation the front end would emit, TVA's model of it.

```
~/fpv/tva/.venv/bin/python -m tvatrans SOURCE KERNEL 'x_ptr:ptr f32' 'n_elements:i32' 'BLOCK_SIZE:nat' …
```

prints the Lean definition of the model of `KERNEL` at that signature.

## What it does

- **One signature at a time**, as Triton compiles: each pointer's dtype, each integer argument's width
  (`int32`, `int64`, …), each `tl.constexpr` either fixed (`= 1024`, `= ""`) or kept symbolic (a Lean `Nat`,
  `Int` or `Bool` parameter of the model). The signature is the input, not something translated: it is
  the claim's choice of which launches it covers (`corpus/README.md` lists the forms).
- **Compile-time values are evaluated**, or kept as Lean expressions of the symbolic constexprs: Python
  arithmetic (`B - 1` in `Nat` only when the facts make it exact: a constexpr used as a block dimension is at
  least 1, since Triton rejects the kernel otherwise), comparisons (Lean propositions), `tl.static_range`,
  `x is None`, `isinstance`, dtype queries, helper arguments and defaults.
- **Compile-time `if` on a symbolic condition** becomes a Lean `if` on the parameters. The names a branch
  assigns are joined when both branches leave them with one type; a branch that only defines new names as pure
  values is hoisted; otherwise each branch continues with the rest of the block. Inside a branch its condition
  is known (path conditions), so a later test of the same condition is decided.
- **Promotion** is `TVA.Triton.Promote`, ported line by line (`dtypes.py`): the computation dtype of every
  operator, Python numbers built in it (`Operand.constIn?`) or first made tensors of their own dtype
  (`Operand.ownType?`), every implicit conversion written at the point the front end performs it.
- **Every runtime operation in evaluation order**: an operation that may round, be undefined or touch memory is
  a `Prog` bound with `←`; an exact one is a pure Lean expression. Scalars of the program are Lean scalars
  (`I32`, `F32`), lifted to rank-0 tensors (`Tensor.scalar … .item`) for operations defined on tensors.
- **Fusion** (docs/SEMANTICS.md, floats): every runtime value carries whether a product may feed it (`*`,
  `tl.dot`, `tl.rand`, a `float32` `/`, `tl.sigmoid` of `float32`, through names, broadcasts and loop-carried
  state, by a fixpoint); an addition or subtraction with such an operand is `tl.addc`/`tl.subc`, an inline
  `a * b + c` is `tl.mul_add a b c`, `tl.dot(a, b) + c` is `tl.dot_add`, a sum of products `tl.sumc`, and when a
  compile-time condition decides it, `if c then tl.subc … else tl.sub …`.
- **Helpers are inlined** (the source's `@triton.jit` functions and Triton's own `standard.py`), loops carry
  the names defined before them that the body assigns (`tl.forRange`, `tl.whileLoop`), runtime `if`s join the
  names both branches leave, hints are emitted where the value is defined and dropped on parameters and
  induction variables, an atomic whose result is unused is the `_unused` form.
- **`tl.static_range`** with known bounds is unrolled: the copies, each with its Python int, then the rest of the
  block. With a bound the signature leaves symbolic it is `tl.staticRange lo hi step init fun (i : Int) state => …`
  (Loop.lean: the body run on each value of Python's `range`, the copies in sequence), the body translated once
  with `i` a symbolic Python int (`static_fold`). That one body is every copy's translation only under conditions
  the translator checks, rejecting the kernel otherwise (never an approximation): a known nonzero step; a state
  (the names defined before the loop that the body assigns) of runtime values whose dtype and shape the body
  keeps, and that no product feeds (LLVM contracts a product into an addition across the unrolled copies, which
  `fuse_muls` cannot see through the state); a compile-time value the body assigns left as it was; no `tl.dot` in
  a body with a state (with one copy, a zero-accumulator dot reaches an addition after the loop and Triton's
  combine folds it); no read of an outer value a product feeds (its number of uses depends on the trip count);
  no hint on an outer value; no assignment to `i`, no `return`, no `for … else`. Triton's copies share one scope,
  so a name first bound in the body and still bound at its end is seen by the next copy: the body is translated a
  second time with such names bound to opaque values of their types, and the two texts must be equal (a read of
  the earlier copy's value, a hoisted one-sided `if`, a runtime `if` that would join it, all differ). After the
  loop, `i` and the names first bound in the body are unusable (EXCLUSIONS P5). Each range assumption the body adds
  holds for every copy: `∀ i ∈ tl.pyRange lo hi step, …` in `gen_<sig>_ok`. Known bounds keep the unrolled
  form, so a fixed claim's translation does not change.

## The translation as the claim's model

A claim's `Claim.lean` holds the translation in its section `namespace Translated.<ns>` (docs/WORKFLOW.md):
`gen_<sig>` for each signature the spec's `launch` selects (listed in the claim's `translate.json`), its range
assumptions `gen_<sig>_ok`, and the dispatcher `<kernel>` / `<kernel>_ok` (the undefined program on arguments no
signature covers). `tva-spec` (spec/) calls the translator and writes the whole file; nothing in it is edited by hand:

```
cd ../spec && ~/fpv/tva/.venv/bin/python -m tvaspec folder ../claims/CLAIM   # write it (after a translator change)
~/fpv/tva/.venv/bin/python gate.py CLAIM…                                    # the whole claim (gate.py's docstring)
```

`corpus/<claim>.json` keeps each claim's signatures for the translator's own regression checks over all claims
(`pieces_check.py`, `ttir_check.py` with no argument); `adopt.py`, `check.py` and `migrate.py` are the tools of the
history below.

**Named pieces.** Each loop body is its own definition, `gen_<sig>_L<source line>` (`tvatrans/pieces.py`: lambda
lifting; the loop's induction variable, carried names and the names it reads from its scope are its arguments), so a
proof can state a lemma about one loop. `pieces_check.py` checks the lifting: for every corpus signature, the
translation with its pieces is the inline translation (style `"pieces": false`), by `rfl`; `ttir_check.py` follows
each piece call, so the TTIR check is of the pieces form itself.

**History.** The claims were written with hand-written models; the translator was first checked against them
(`check.py`: hand model = translation, by `rfl`, at every signature; all 75 matched). `migrate.py` then made the
translation the only model in `Claim.lean` and moved each hand model into its proof (`oracle/Proof/Hand.lean`), with
the lemmas that the translation is the hand model where its range assumptions hold.

## Checking the translator against Triton itself (soundness)

Agreement with a hand-written model shows that two transcriptions agree, not that either is Triton's program.
`ttir_check.py` compares each translation with what Triton 3.8.0 itself emits for the same signature: the TTIR of
`ASTSource.make_ir` (the front end's output, before any optimisation), with every compile-time value concrete
(the corpus spec's `"ttir"` values, else 64 for block dimensions and 2 otherwise; every Bool combination, or
all-true and all-false beyond three), user helpers inlined.

```
~/fpv/tva/.venv/bin/python ttir_check.py [CLAIM…] [-v]      # results in out_ttir/results.json
```

Compared, in program order: every load, store and atomic (dtype and shape), every conversion (source dtype,
destination dtype, shape), every float operation that rounds (`+ - * /`, `max`/`min`, math functions), integer
`//`, `%` and shifts, float reductions and scans (combine, dtype), dots, loop boundaries. Exact operations
(integer `+ - *`, comparisons, `where`, broadcasts, pointer arithmetic, constants) are not compared; Lean's type
checker pins their dtypes. The verdicts:

- `same`: the two event sequences are equal;
- `reordered`: the memory operations and loop boundaries are equal and in order, and between two of them the pure
  operations are the same multiset. The one source is SEMANTICS.md's `tl.mul_add a b c` for `a * b + c`: one
  operation at the addition, so `c` (a sum, a conversion, a dot) is evaluated before the product. Pure operations
  commute, so the programs are equal.

A translation with `tl.staticRange` (a spec that leaves a `tl.static_range` bound symbolic) is also checked itself
(results tagged `sym`): at each value set (`"ttir"`, `"ttir_more"`) `unroll` writes it as Triton compiles it there,
each `tl.staticRange` replaced by its copies (the body at each value of the range, from the bounds evaluated by
`lean_eval`, Lean's meaning of the compile-time terms) and each compile-time `if` (`--@ev @cif` in the trace) by
the branch the values choose; its events are compared with the TTIR's as above. A term outside `lean_eval`'s subset
makes the result `differs`.

Tolerated, with the reason: an integer constant widened by TTIR (`arith.extsi` of an `arith.constant`, e.g. a
loop bound `0` next to an `int64` bound) may be written directly in the wider type (exact); a conversion to
`int1` is `x != 0` (`Convert/Rel.lean`), TTIR's `arith.cmpi`; `tl.sigmoid` and `tl.rand` are compared as one
library operation (the library's definition against Triton's `standard.py`/`random.py` is a separate question).

What it found in the translator (all fixed): Triton evaluates a call's keyword arguments before its positional
ones (`visit_Call`; a `for`'s `range(...)` is the other way round); `other=` of an `int1` load is cast through
`int8` (a truncation) before `!= 0`. What the hand-model comparison found: symbolic constexpr arithmetic lost its
parentheses (`A - (B - C)`); a sum (or cumsum) of products over an axis that may have length 1 is itself a
product, so an addition it feeds is fusable (`tl.addc`, not `tl.add`).

Limits: one concrete instance per signature and Bool combination (the symbolic translation shares the code but
not the numbers); exact integer operations are checked only by typing; runtime `if`s are not marked as regions.

## SSA passes on the translation (Triton's IR is SSA; source shape does not decide)

Two decisions Triton and LLVM make on SSA values are made on the finished translation text, with each name's
uses counted in its Lean scope (`tvatrans/translator.py`, end of file):

* `combine_dots`: Triton's combine pass (`make_ttir`: inliner, canonicaliser, combine) folds `add(d, dot(a, b, 0))`
  into `dot(a, b, d)` when the dot's result has one use and `maxNumImpreciseAcc` is 0 (so not the fp8 default).
  A dot with a zero accumulator and one use, that use a `tl.add`/`tl.addc`, becomes `tl.dot_add cfg a b d`
  at the addition, whether or not the source names the dot. Cases the pass cannot decide (an integer `+` it does
  not bind, a dead extra use the canonicaliser would drop) stop the translation. `ttir_check.py` runs Triton's
  passes and requires the same number of folded additions.
* `fuse_muls`: a product `m ← tl.mul p q` whose only use is an addition with a non-product `c` is
  `tl.mul_add p q c` there (the two roundings or one fma: LLVM's contraction), the `tl.mul` line removed, when
  `p`, `q` mean the same at the addition. Products on both sides: `tl.addc` (either may fuse), in source order.
